//! BLS12-381's ceremony seams on CUDA: [`BlsMsmBackend`] behind `groth16 setup` and `zkey
//! verify`, [`BlsGroupFft`] behind `ptau prepare` and `ptau convert`, [`BlsKeyScale`] behind
//! every contribute and beacon command. The BN254 twin is `crate::ceremony`, which has no
//! apply-key kernel.
//!
//! Both run on the prover's unit (`kernels/bls12_381/{msm,fft}.cu`), so a box that has
//! proved a BLS key loads it from the caches:
//!
//! * **The multiexp** is the prover's Pippenger over host slices: the bases packed and
//!   uploaded per call (setup never repeats a base vector), the scalars in standard form as
//!   one dense plan with the window sized for the widest scalar, so `ptau verify`'s 32-bit
//!   ones take three windows. Runs of at most [`MAX_RUN`] points, their sums added on the
//!   host. No GLV, so a base outside the subgroup gets the group's answer, as the CPU's
//!   literal fallback gives it.
//! * **The group FFT** loads a block bit-reversed into XYZZ, runs `log n` passes of one
//!   butterfly a thread and reads the block back, every point held to the readback checks
//!   (reduced coordinates, on the curve), then normalises it to affine in one batch on the
//!   host. Affine is canonical, so the bytes are the CPU's.
//! * **The products** (the key scale's `P_i * first * inc^i` and setup's slot sums) are the
//!   group FFT's ladder, a point and its scalar a thread (`bls_cer_mul_*`), in slabs of
//!   [`SLAB`] points: every product held to the readback checks, the key scale's
//!   normalised to affine in one batch, the slot sums added per slot on the host first.
//!
//! The ceremony runs its subgroup check before any engine (see `snarkrs_msm::bls12_381::accel`),
//! so only checked points reach these; none uses GLV or folds scalars mod r, so all are
//! also right on any point of the curve, which `bls12_381_cuda` holds them to.
//!
//! A contribution's secret key does not take those products: [`secret`] has the key scale
//! whose threads follow nothing of the scalar, on kernels and a unit of its own.
//!
//! A readback that fails its checks is a device fault, and the call is re-run once from the
//! caller's slices, which nothing on the device wrote. Calls are serialised: `setup` calls
//! the multiexp from every rayon worker.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ark_ec::short_weierstrass::{Affine, Projective};
use cudarc::driver::PushKernelArg;
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, LaunchConfig};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::Xyzz;
use snarkrs_field::bls12_381::{
    g1, g2, Bls12_381, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
};
use snarkrs_field::{BigInteger, CurveGroup, DomainOf, PrimeField};
use snarkrs_field::{Field, One, Zero};
use snarkrs_gpu_layout::bls12_381::{PackedG1Affine, PackedG2Affine, PackedScalar};
use snarkrs_groth16::ProveError;
use snarkrs_msm::bls12_381::accel::check_terms;
use snarkrs_msm::bls12_381::{BlsGroupFft, BlsKeyScale, BlsMsmBackend};
use snarkrs_msm::AccelError;

use super::backend::{BlsCudaBackend, Gpu};
use super::msm::{
    alloc, combine, launch_plan, read_partials, read_points, AccSet, Bases, Group, GroupOf, Plan,
    PlanScratch, Points,
};
use super::stages::upload;
use super::{dptr, drv, NAME};
use crate::as_words;

pub mod secret;
pub use secret::SecretDispatch;

/// Attempts a call gets when a readback fails its checks.
const ATTEMPTS: usize = 2;

/// The longest multiexp run one launch set takes: 2^21 G2 bases are 256 MiB packed, and
/// the plan's entries another 2^21 per window.
pub const MAX_RUN: usize = 1 << 21;

/// Bases below which a multiexp stays on the CPU. Not measured on a T4; BN254's crossover,
/// `crate::ceremony`'s `MSM_MIN_POINTS`. `G16_CUDA_CER_MSM_MIN` overrides it, as it does
/// there.
const MSM_MIN_POINTS: usize = 1 << 12;

/// Points below which a group FFT block stays on the CPU. `G16_BLS_CUDA_FFT_MIN` overrides
/// it.
const FFT_MIN_BLOCK: usize = 1 << 10;

/// Threads a block of the FFT kernels: the G2 ladder keeps a 6 KiB table per thread.
const FFT_THREADS: u32 = 64;

/// Points a product attempt takes (the key scale's or the slot sums' terms); a longer
/// input is several. 2^20 G2 points are 192 MiB affine in and 384 MiB XYZZ out.
pub const SLAB: usize = 1 << 20;

/// Terms setup gathers before each [`BlsMsmBackend::mul_sums_g1`]: Metal's
/// `BATCH_TERMS`, a quarter of a slab.
const BATCH_TERMS: usize = 1 << 18;

/// Mirrors `BlsGfftParams` in fft.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct GfftParams {
    log_n: u32,
    e: u32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(core::mem::size_of::<GfftParams>() == 16);
// SAFETY: `repr(C)`, four `u32`s, the layout fft.cu asserts.
unsafe impl DeviceRepr for GfftParams {}

/// The FFT kernels of one group, and its ceremony products.
pub(crate) struct FftGroupFns {
    load: CudaFunction,
    pass: CudaFunction,
    scale: CudaFunction,
    mul: CudaFunction,
}

/// The FFT kernels, from the backend's one module; G2's only when the unit has G2.
pub(crate) struct FftFns {
    g1: FftGroupFns,
    g2: Option<FftGroupFns>,
}

impl FftFns {
    pub(crate) fn new(module: &Arc<CudaModule>, g2: bool) -> Result<Self, ProveError> {
        let f = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| drv(&format!("load {name}"), e))
        };
        let group = |s: &str| -> Result<FftGroupFns, ProveError> {
            Ok(FftGroupFns {
                load: f(&format!("bls_gfft_load_{s}"))?,
                pass: f(&format!("bls_gfft_pass_{s}"))?,
                scale: f(&format!("bls_gfft_scale_{s}"))?,
                mul: f(&format!("bls_cer_mul_{s}"))?,
            })
        };
        Ok(Self {
            g1: group("g1")?,
            g2: g2.then(|| group("g2")).transpose()?,
        })
    }
}

/// A group the ceremony seams run in: its affine packing and its kernels.
trait CeremonyGroup: GroupOf<Packed: Send + Sync> {
    const GROUP: Group;
    fn pack(points: &[Affine<Self>]) -> Vec<u32>;
    fn fft(fns: &FftFns) -> Option<&FftGroupFns>;
}

impl CeremonyGroup for g1::Config {
    const GROUP: Group = Group::G1;
    fn pack(points: &[G1Affine]) -> Vec<u32> {
        let mut packed = vec![PackedG1Affine::default(); points.len()];
        packed
            .par_chunks_mut(1 << 12)
            .zip(points.par_chunks(1 << 12))
            .for_each(|(d, s)| PackedG1Affine::pack_into(s, d));
        as_words(&packed).to_vec()
    }
    fn fft(fns: &FftFns) -> Option<&FftGroupFns> {
        Some(&fns.g1)
    }
}

impl CeremonyGroup for g2::Config {
    const GROUP: Group = Group::G2;
    fn pack(points: &[G2Affine]) -> Vec<u32> {
        let mut packed = vec![PackedG2Affine::default(); points.len()];
        packed
            .par_chunks_mut(1 << 12)
            .zip(points.par_chunks(1 << 12))
            .for_each(|(d, s)| PackedG2Affine::pack_into(s, d));
        as_words(&packed).to_vec()
    }
    fn fft(fns: &FftFns) -> Option<&FftGroupFns> {
        fns.g2.as_ref()
    }
}

/// Where a command's calls went, printed when it drops under `G16_CUDA_TIME=1`.
#[derive(Default)]
struct Tally {
    msm_calls: AtomicU64,
    msm_points: AtomicU64,
    msm_us: AtomicU64,
    fft_calls: AtomicU64,
    fft_points: AtomicU64,
    fft_us: AtomicU64,
    mul_calls: AtomicU64,
    mul_points: AtomicU64,
    mul_us: AtomicU64,
}

impl Drop for Tally {
    fn drop(&mut self) {
        if !crate::context::time_enabled() {
            return;
        }
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        eprintln!(
            "bls-cuda ceremony: msm {} calls of {} points in {:.3} s, fft {} blocks of {} \
             points in {:.3} s, products {} calls of {} points in {:.3} s",
            get(&self.msm_calls),
            get(&self.msm_points),
            get(&self.msm_us) as f64 / 1e6,
            get(&self.fft_calls),
            get(&self.fft_points),
            get(&self.fft_us) as f64 / 1e6,
            get(&self.mul_calls),
            get(&self.mul_points),
            get(&self.mul_us) as f64 / 1e6,
        );
    }
}

/// The BLS12-381 ceremony engine on CUDA: both seams on one context and the prover's
/// unit. Device 0, or the ordinal in `G16_CUDA_DEVICE`; no device is an error, never a
/// quiet CPU run.
pub struct BlsCudaCeremony {
    gpu: Arc<Gpu>,
    min_points: usize,
    min_block: usize,
    one: Mutex<()>,
    tally: Tally,
}

fn env_count(key: &str, default: usize) -> Result<usize, ProveError> {
    match std::env::var(key) {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .map_err(|e| super::bad(format!("{key}={v:?} is not a count: {e}"))),
        Err(_) => Ok(default),
    }
}

impl BlsCudaCeremony {
    pub fn new() -> Result<Self, ProveError> {
        Self::with_backend(&BlsCudaBackend::new()?)
    }

    /// The seams on `backend`'s context and unit.
    pub fn with_backend(backend: &BlsCudaBackend) -> Result<Self, ProveError> {
        Ok(Self {
            gpu: backend.gpu(),
            min_points: env_count("G16_CUDA_CER_MSM_MIN", MSM_MIN_POINTS)?,
            min_block: env_count("G16_BLS_CUDA_FFT_MIN", FFT_MIN_BLOCK)?,
            one: Mutex::new(()),
            tally: Tally::default(),
        })
    }

    /// Sends multiexps of at least `n` bases to the device, `G16_CUDA_CER_MSM_MIN`'s knob.
    pub fn with_min_points(mut self, n: usize) -> Self {
        self.min_points = n;
        self
    }

    /// Sends group FFT blocks of at least `n` points to the device, `G16_BLS_CUDA_FFT_MIN`'s
    /// knob.
    pub fn with_min_block(mut self, n: usize) -> Self {
        self.min_block = n;
        self
    }

    fn stream(&self) -> &Arc<CudaStream> {
        self.gpu.stream()
    }

    /// `f` under the one-call lock, re-run while it fails with a device error, up to
    /// [`ATTEMPTS`] in all.
    fn on_device<T>(&self, mut f: impl FnMut() -> Result<T, ProveError>) -> Result<T, ProveError> {
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        let mut last = None;
        for _ in 0..ATTEMPTS {
            match f() {
                Err(e @ ProveError::Device { .. }) => last = Some(e),
                other => return other,
            }
        }
        Err(last.expect("at least one attempt"))
    }

    fn msm<P: CeremonyGroup>(
        &self,
        op: &'static str,
        bases: &[Affine<P>],
        scalars: &[Fr],
    ) -> Result<Projective<P>, AccelError> {
        if bases.len() != scalars.len() {
            return Err(AccelError::Shape {
                op,
                reason: format!("{} bases but {} scalars", bases.len(), scalars.len()),
            });
        }
        if P::GROUP == Group::G2 && !self.gpu.has_g2() {
            return Err(unimplemented_g2());
        }
        let t = Instant::now();
        let mut sum = Projective::<P>::default();
        for (b, s) in bases.chunks(MAX_RUN).zip(scalars.chunks(MAX_RUN)) {
            sum += self
                .on_device(|| self.msm_run(b, s))
                .map_err(|e| accel(op, e))?;
        }
        let tl = &self.tally;
        tl.msm_calls.fetch_add(1, Ordering::Relaxed);
        tl.msm_points
            .fetch_add(bases.len() as u64, Ordering::Relaxed);
        tl.msm_us
            .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(sum)
    }

    /// One run: bases and scalars up, one dense plan, the partials down and added.
    fn msm_run<P: CeremonyGroup>(
        &self,
        bases: &[Affine<P>],
        scalars: &[Fr],
    ) -> Result<Projective<P>, ProveError> {
        let s = self.stream();
        let packed: Vec<PackedScalar> = scalars.par_iter().map(PackedScalar::from_fr).collect();
        let bits = scalars
            .par_iter()
            .map(|k| k.into_bigint().num_bits())
            .max()
            .unwrap_or(0);
        if bits == 0 {
            return Ok(Projective::<P>::default());
        }
        let b = upload(s, &P::pack(bases))?;
        let k = upload(s, as_words(&packed))?;
        let plan = Plan::with(self.gpu.tuning(), bases.len(), 0, bits);
        let ps = PlanScratch::new(s, &plan, &[(P::GROUP, 1)])?;
        let points = Points {
            scalars: dptr(s, &k),
            scalar_off: 0,
            // A dense plan reads no index; any valid address will do.
            idx: dptr(s, &k),
            idx_add: 0,
        };
        let set = AccSet {
            bases: Bases::affine(dptr(s, &b), 0, P::GROUP),
            n: 1,
            stride: 0,
        };
        launch_plan(self.gpu.msm_fns(), s, &plan, points, &[set], &ps)?;
        let pts = read_partials::<P>(s, &plan, &ps, 0)?;
        Ok(P::projective(&combine::<P>(&plan, &pts, 0)))
    }

    fn lagrange<P: CeremonyGroup>(
        &self,
        op: &'static str,
        points: &[Affine<P>],
    ) -> Result<Vec<Affine<P>>, AccelError> {
        let n = points.len();
        if !n.is_power_of_two() {
            return Err(AccelError::Shape {
                op,
                reason: format!("block length {n} is not a power of two"),
            });
        }
        let Some(fns) = P::fft(self.gpu.fft_fns()) else {
            return Err(unimplemented_g2());
        };
        if n == 1 {
            return Ok(points.to_vec());
        }
        let t = Instant::now();
        let domain = DomainOf::<Bls12_381>::new(n).map_err(|e| AccelError::Shape {
            op,
            reason: e.to_string(),
        })?;
        let tw: Vec<PackedScalar> = domain
            .twiddles_inv()
            .par_iter()
            .map(PackedScalar::from_fr)
            .collect();
        let input = P::pack(points);
        let out = self
            .on_device(|| {
                let out = self.lagrange_run::<P>(fns, n, &input, &tw, domain.size_inv())?;
                match sums_to(&out, &points[0]) {
                    true => Ok(out),
                    false => Err(super::msm::wrong(
                        "group FFT block",
                        "the outputs do not sum to the first input",
                    )),
                }
            })
            .map_err(|e| accel(op, e))?;
        let tl = &self.tally;
        tl.fft_calls.fetch_add(1, Ordering::Relaxed);
        tl.fft_points.fetch_add(n as u64, Ordering::Relaxed);
        tl.fft_us
            .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(out)
    }

    fn lagrange_run<P: CeremonyGroup>(
        &self,
        fns: &FftGroupFns,
        n: usize,
        input: &[u32],
        tw: &[PackedScalar],
        size_inv: Fr,
    ) -> Result<Vec<Affine<P>>, ProveError> {
        let s = self.stream();
        let log_n = n.trailing_zeros();
        let src = upload(s, input)?;
        let tw = upload(s, as_words(tw))?;
        let scale = upload(s, as_words(&[PackedScalar::from_fr(&size_inv)]))?;
        let block: CudaSlice<u32> = alloc(s, n * P::GROUP.xyzz() / 4)?;
        let (src_p, block_p) = (dptr(s, &src), dptr(s, &block));
        let grid = |threads: usize| LaunchConfig {
            grid_dim: ((threads as u32).div_ceil(FFT_THREADS).max(1), 1, 1),
            block_dim: (FFT_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut lb = s.launch_builder(&fns.load);
        lb.arg(&src_p).arg(&block_p).arg(&log_n);
        // SAFETY: the three parameters match `bls_gfft_load_*` in order and type; `src`
        // holds `n` packed affines and `block` `n` XYZZ points, and the kernel guards its
        // tail block.
        unsafe { lb.launch(grid(n)) }.map_err(|e| drv("launch bls_gfft_load", e))?;
        let (table, scale_p) = (dptr(s, &tw), dptr(s, &scale));
        for e in 1..=log_n {
            let prm = GfftParams {
                log_n,
                e,
                pad0: 0,
                pad1: 0,
            };
            let mut lb = s.launch_builder(&fns.pass);
            lb.arg(&block_p).arg(&table).arg(&prm);
            // SAFETY: the three parameters match `bls_gfft_pass_*` in order and type, `prm`
            // the 16-byte block it expects; `block` holds `n` points, the table `n / 2`
            // scalars, every index the kernel forms is below those, and it guards its tail.
            unsafe { lb.launch(grid(n / 2)) }.map_err(|e| drv("launch bls_gfft_pass", e))?;
        }
        let n32 = n as u32;
        let mut lb = s.launch_builder(&fns.scale);
        lb.arg(&block_p).arg(&scale_p).arg(&n32);
        // SAFETY: the three parameters match `bls_gfft_scale_*` in order and type; `block`
        // holds `n` points, `scale` one scalar, and the kernel guards its tail block.
        unsafe { lb.launch(grid(n)) }.map_err(|e| drv("launch bls_gfft_scale", e))?;
        read_affine::<P>(s, &block, n)
    }
}

impl BlsCudaCeremony {
    /// `[k_i] P_i` for every point, on the device a slab at a time, each slab re-run once
    /// when its readback fails the checks. `out` gets each slab's checked readback, and
    /// `zero` says which of its products is the identity: one is refused where its point
    /// is not and its scalar is not zero.
    fn products<P: CeremonyGroup, T>(
        &self,
        op: &'static str,
        points: &[Affine<P>],
        scalars: &[Fr],
        out: impl Fn(&Arc<CudaStream>, &CudaSlice<u32>, usize) -> Result<Vec<T>, ProveError>,
        zero: impl Fn(&T) -> bool + Sync,
    ) -> Result<Vec<T>, AccelError>
    where
        T: Sync,
    {
        let Some(fns) = P::fft(self.gpu.fft_fns()) else {
            return Err(unimplemented_g2());
        };
        let t = Instant::now();
        let mut all = Vec::with_capacity(points.len());
        for (p, k) in points.chunks(SLAB).zip(scalars.chunks(SLAB)) {
            let input = P::pack(p);
            let ks: Vec<PackedScalar> = k.par_iter().map(PackedScalar::from_fr).collect();
            let got = self
                .on_device(|| {
                    let s = self.stream();
                    let n = p.len();
                    let src = upload(s, &input)?;
                    let kb = upload(s, as_words(&ks))?;
                    let dst: CudaSlice<u32> = alloc(s, n * P::GROUP.xyzz() / 4)?;
                    let (src_p, k_p, dst_p, n32) =
                        (dptr(s, &src), dptr(s, &kb), dptr(s, &dst), n as u32);
                    let cfg = LaunchConfig {
                        grid_dim: (n32.div_ceil(FFT_THREADS).max(1), 1, 1),
                        block_dim: (FFT_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut lb = s.launch_builder(&fns.mul);
                    lb.arg(&src_p).arg(&k_p).arg(&dst_p).arg(&n32);
                    // SAFETY: the four parameters match `bls_cer_mul_*` in order and type;
                    // `src` holds `n` packed affines, `kb` `n` scalars of eight words, `dst`
                    // `n` XYZZ points, and the kernel guards its tail block.
                    unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bls_cer_mul", e))?;
                    let got = out(s, &dst, n)?;
                    let lost = got
                        .par_iter()
                        .zip(p)
                        .zip(k)
                        .any(|((g, a), k)| zero(g) && !a.infinity && !k.is_zero());
                    if lost {
                        return Err(super::msm::wrong(
                            "ceremony products",
                            "a product of a point and a nonzero scalar is the identity",
                        ));
                    }
                    Ok(got)
                })
                .map_err(|e| accel(op, e))?;
            all.extend(got);
        }
        let tl = &self.tally;
        tl.mul_calls.fetch_add(1, Ordering::Relaxed);
        tl.mul_points
            .fetch_add(points.len() as u64, Ordering::Relaxed);
        tl.mul_us
            .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(all)
    }

    /// `P_i *= first * inc^i` in place, affine, `batchApplyKey`.
    fn apply_key<P: CeremonyGroup>(
        &self,
        op: &'static str,
        points: &mut [Affine<P>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        let scalars = geometric(first, inc, points.len());
        let got = self.products(op, points, &scalars, read_affine::<P>, |a| a.infinity)?;
        points.copy_from_slice(&got);
        Ok(())
    }

    /// `out[i] = sum_t scalars[t] * points[t]` over `ends`' ranges: the products on the
    /// device, the sums on the host, affine.
    fn mul_sums<P: CeremonyGroup>(
        &self,
        op: &'static str,
        points: &[Affine<P>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<Affine<P>>, AccelError> {
        check_terms(op, points.len(), scalars.len(), ends)?;
        let prods = self.products(
            op,
            points,
            scalars,
            |s, buf, n| read_points::<P>(s, buf, n, "ceremony products"),
            Xyzz::is_zero,
        )?;
        let sums: Vec<Projective<P>> = (0..ends.len())
            .into_par_iter()
            .map(|i| {
                let lo = if i == 0 { 0 } else { ends[i - 1] };
                let mut acc = Xyzz::<P::F>::ZERO;
                for p in &prods[lo..ends[i]] {
                    acc.add_assign(p);
                }
                P::projective(&acc)
            })
            .collect();
        Ok(Projective::<P>::normalize_batch(&sums))
    }
}

/// `first * inc^i` for `i < n`, in parallel runs.
fn geometric(first: Fr, inc: Fr, n: usize) -> Vec<Fr> {
    const RUN: usize = 1 << 12;
    let mut v = vec![Fr::one(); n];
    v.par_chunks_mut(RUN).enumerate().for_each(|(c, run)| {
        let mut t = first * inc.pow([(c * RUN) as u64]);
        for x in run {
            *x = t;
            t *= inc;
        }
    });
    v
}

/// The first `n` XYZZ points of `buf` as affines, downloaded once the stream has drained,
/// each coordinate held to a reduced residue and each point to the curve: a failure is a
/// device error, which the attempt loop re-runs.
fn read_affine<P: CeremonyGroup>(
    stream: &Arc<CudaStream>,
    buf: &CudaSlice<u32>,
    n: usize,
) -> Result<Vec<Affine<P>>, ProveError> {
    let per = core::mem::size_of::<P::Packed>() / 4;
    let mut words = stream
        .clone_dtoh(&buf.slice(..n * per))
        .map_err(|e| drv("download the transformed block", e))?;
    stream
        .synchronize()
        .map_err(|e| drv("synchronize the group FFT", e))?;
    crate::fault::stored(&mut words);
    let what = "group FFT block";
    let packed: Vec<P::Packed> =
        crate::from_words(&words).ok_or_else(|| super::msm::wrong(what, "length"))?;
    if !packed.par_iter().all(P::reduced) {
        return Err(super::msm::wrong(
            what,
            "a coordinate is not a reduced residue",
        ));
    }
    let proj: Vec<Projective<P>> = packed
        .par_iter()
        .map(|p| P::projective(&P::raw(p)))
        .collect();
    let affine = Projective::<P>::normalize_batch(&proj);
    if !affine.par_iter().all(|a| a.is_on_curve()) {
        return Err(super::msm::wrong(what, "a point is off the curve"));
    }
    Ok(affine)
}

/// Whether a group FFT block's outputs `out`, `(1/n) sum_k P_k w^(-jk)` for each `j`, sum
/// to its first input `P_0`, as they do for points of the subgroup since `sum_j w^(-jk)`
/// is `n` at `k = 0` and zero elsewhere. `n` additions on the host that see every output:
/// an output the device left as the identity, or as an earlier pass's point, moves the
/// sum, where the curve check passes both.
fn sums_to<P: CeremonyGroup>(out: &[Affine<P>], first: &Affine<P>) -> bool {
    let sum = out
        .par_iter()
        .fold(Projective::<P>::default, |acc, p| acc + p)
        .reduce(Projective::<P>::default, |a, b| a + b);
    sum == Projective::<P>::from(*first)
}

fn unimplemented_g2() -> AccelError {
    AccelError::Unimplemented {
        backend: NAME,
        reason: "the unit was built without G2 (G16_BLS_CUDA_G2=cpu)",
    }
}

fn accel(op: &'static str, e: ProveError) -> AccelError {
    AccelError::device(NAME, op, e.to_string())
}

impl BlsMsmBackend for BlsCudaCeremony {
    fn name(&self) -> &'static str {
        "cuda"
    }
    fn min_points(&self) -> usize {
        self.min_points
    }
    fn msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> Result<G1Projective, AccelError> {
        self.msm("msm_g1", bases, scalars)
    }
    fn msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> Result<G2Projective, AccelError> {
        self.msm("msm_g2", bases, scalars)
    }
    fn mul_sums_g1(
        &self,
        points: &[G1Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G1Affine>, AccelError> {
        self.mul_sums("mul_sums_g1", points, scalars, ends)
    }
    fn mul_sums_g2(
        &self,
        points: &[G2Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G2Affine>, AccelError> {
        self.mul_sums("mul_sums_g2", points, scalars, ends)
    }
    fn batch_terms(&self) -> usize {
        BATCH_TERMS
    }
}

impl BlsKeyScale for BlsCudaCeremony {
    fn name(&self) -> &'static str {
        "cuda"
    }
    fn min_points(&self) -> usize {
        self.min_points
    }
    fn apply_key_g1(&self, points: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        self.apply_key("apply_key_g1", points, first, inc)
    }
    fn apply_key_g2(&self, points: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        self.apply_key("apply_key_g2", points, first, inc)
    }
    fn apply_secret_key_g1(
        &self,
        points: &mut [G1Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        self.apply_secret_key("apply_secret_key_g1", points, first, inc)
            .map(|_| ())
    }
    fn apply_secret_key_g2(
        &self,
        points: &mut [G2Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        self.apply_secret_key("apply_secret_key_g2", points, first, inc)
            .map(|_| ())
    }
}

impl BlsGroupFft for BlsCudaCeremony {
    fn name(&self) -> &'static str {
        "cuda"
    }
    fn min_block(&self) -> usize {
        self.min_block
    }
    fn lagrange_g1(&self, points: &[G1Affine]) -> Result<Vec<G1Affine>, AccelError> {
        self.lagrange("lagrange_g1", points)
    }
    fn lagrange_g2(&self, points: &[G2Affine]) -> Result<Vec<G2Affine>, AccelError> {
        self.lagrange("lagrange_g2", points)
    }
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn f<T: Send + Sync>() {}
    f::<BlsCudaCeremony>();
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::{PrimeGroup, Zero};

    /// `bfft_mul` on the host: the 4-bit fixed window over the packed scalar's words.
    fn model_mul<P: CeremonyGroup>(p: Projective<P>, k: &PackedScalar) -> Projective<P> {
        let mut table = [Projective::<P>::zero(); 16];
        for i in 1..16 {
            table[i] = table[i - 1] + p;
        }
        let mut acc = Projective::<P>::zero();
        for w in (0..64usize).rev() {
            if w != 63 {
                for _ in 0..4 {
                    acc = acc + acc;
                }
            }
            let digit = (k.v[w >> 3] >> ((w & 7) * 4)) & 15;
            acc += table[digit as usize];
        }
        acc
    }

    /// `bls_gfft_load`, the passes and the scale of [`BlsCudaCeremony::lagrange_run`] on the host, the
    /// kernels' index algebra and tables as they are, against the CPU's transform.
    fn model<P: CeremonyGroup + snarkrs_msm::bls12_381::batch::BatchCurve>(
        points: &[Affine<P>],
    ) -> Vec<Affine<P>> {
        let n = points.len();
        let log_n = n.trailing_zeros();
        let domain = DomainOf::<Bls12_381>::new(n).unwrap();
        let tw: Vec<PackedScalar> = domain
            .twiddles_inv()
            .iter()
            .map(PackedScalar::from_fr)
            .collect();
        let s = PackedScalar::from_fr(&domain.size_inv());
        let mut a: Vec<Projective<P>> = (0..n)
            .map(|g| {
                let src = if log_n == 0 {
                    0
                } else {
                    (g as u32).reverse_bits() >> (32 - log_n)
                };
                points[src as usize].into()
            })
            .collect();
        for e in 1..=log_n {
            for gid in 0..n / 2 {
                let h = 1usize << (e - 1);
                let j = gid & (h - 1);
                let i0 = ((gid >> (e - 1)) << e) | j;
                let i1 = i0 + h;
                let k = j << (log_n - e);
                let (u, mut t) = (a[i0], a[i1]);
                if k != 0 {
                    t = model_mul(t, &tw[k]);
                }
                a[i0] = u + t;
                a[i1] = u - t;
            }
        }
        a.iter_mut().for_each(|x| *x = model_mul(*x, &s));
        Projective::normalize_batch(&a)
    }

    /// The CPU's transform sums to its first input, the identity among the inputs and
    /// outputs; an output left as the identity, or as another output, does not.
    #[test]
    fn a_wrong_fft_output_is_off_the_checksum() {
        fn check<P: CeremonyGroup + snarkrs_msm::bls12_381::BlsAccelGroup>(bits: u32) {
            let g = Projective::<P>::generator();
            let mut v: Vec<Projective<P>> = (0..1usize << bits)
                .map(|i| g * Fr::from(5 * i as u64 + 2))
                .collect();
            v[1] = Projective::zero();
            let x = Projective::normalize_batch(&v);
            let mut out = snarkrs_ceremony::bls::lagrange_evaluations(&x).unwrap();
            assert!(sums_to(&out, &x[0]), "bits={bits}");
            let kept = out[2];
            out[2] = Affine::<P>::identity();
            assert!(!sums_to(&out, &x[0]), "bits={bits} identity");
            out[2] = out[3];
            assert!(!sums_to(&out, &x[0]), "bits={bits} repeat");
            out[2] = kept;
            let none = vec![Affine::<P>::identity(); 1 << bits];
            assert!(sums_to(&none, &none[0]), "bits={bits} all identity");
        }
        for bits in [2, 5, 8] {
            check::<g1::Config>(bits);
        }
        check::<g2::Config>(4);
    }

    #[test]
    fn the_kernels_algebra_is_the_cpu_transform() {
        /// Multiples of the generator with the identity, a repeat and a negation, and with
        /// `outside` a point of the curve off the subgroup, where the CPU takes its literal
        /// path and scalars folded mod r would give another answer.
        fn inputs<P: CeremonyGroup>(n: usize, outside: bool) -> Vec<Affine<P>> {
            use snarkrs_field::{AffineRepr, Field};
            let g = Projective::<P>::generator();
            let mut v: Vec<Projective<P>> = (0..n)
                .map(|i| g * P::ScalarField::from(7 * i as u64 + 3))
                .collect();
            if n >= 8 {
                v[n - 1] = Projective::zero();
                v[2] = v[1];
                v[5] = -v[4];
            }
            if outside && n >= 4 {
                let mut x = P::BaseField::ONE;
                let t = loop {
                    if let Some(p) = Affine::<P>::get_point_from_x_unchecked(x, false) {
                        if !p.is_in_correct_subgroup_assuming_on_curve() {
                            break p;
                        }
                    }
                    x += P::BaseField::ONE;
                };
                v[3] = t.into_group();
            }
            Projective::normalize_batch(&v)
        }
        for outside in [false, true] {
            for bits in 1..8 {
                let x = inputs::<g1::Config>(1 << bits, outside);
                assert_eq!(
                    model(&x),
                    snarkrs_ceremony::bls::lagrange_evaluations(&x).unwrap(),
                    "G1 bits={bits} outside {outside}"
                );
            }
            for bits in 1..5 {
                let x = inputs::<g2::Config>(1 << bits, outside);
                assert_eq!(
                    model(&x),
                    snarkrs_ceremony::bls::lagrange_evaluations(&x).unwrap(),
                    "G2 bits={bits} outside {outside}"
                );
            }
        }
    }
}
