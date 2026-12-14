//! The BLS12-381 ceremony on Metal: many points times many scalars, and the inverse FFT
//! over G1 and G2, over the kernels of `shaders/bls12_381/ceremony.metal`.
//!
//! Every product is a GLV one on the device (`k = k1 + k2 lambda` split on the host, both
//! halves under 2^128, one table of `P .. 8P` shared by the two halves through the
//! endomorphism), so every input point must be in the prime-order subgroup; the ceremony
//! checks that before it calls here, as it does for the CPU's GLV ladders. Results come
//! back in XYZZ and are normalised on the host with one inversion a chunk, so every output
//! is the affine point the CPU computes, and the bytes a ceremony file gets are the same.
//!
//! The library is its own (the emitted field, G1 and G2, these kernels and the seal), not
//! the prover's: a ceremony command needs none of the MSM, and the prover none of this.
//! Work goes out in command buffers of about [`BUDGET`] G1 product-equivalents, each
//! sealed, so macOS can preempt between them; an attempt is re-runnable whole, since no
//! kernel writes what it reads ([`crate::cb::with_retry`]). The inverse FFT ping-pongs
//! between two buffers, a pass an attempt, so a killed pass is re-run from its input.

use objc2::rc::autoreleasepool;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::{batch_invert, BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{BlsField, RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr, G1Affine, G2Affine};
use snarkrs_field::{BigInteger, DomainOf, Field, One, PrimeField};
use snarkrs_gpu_layout::bls12_381::emit::{self, Dialect, Group as EmitGroup, Options};
use snarkrs_gpu_layout::bls12_381::{
    PackedFq, PackedFq2, PackedG1Affine, PackedG1Xyzz, PackedG2Affine, PackedG2Xyzz,
};
use snarkrs_groth16::ProveError;

use snarkrs_field::bls12_381::{G1Projective, G2Projective};
use snarkrs_gpu_layout::bls12_381::PackedScalar;
use snarkrs_msm::bls12_381::accel::check_terms;
use snarkrs_msm::bls12_381::accel::cpu_mul_sums;
use snarkrs_msm::bls12_381::batch::{self, BatchCurve};
use snarkrs_msm::bls12_381::BlsAccelGroup;
use snarkrs_msm::bls12_381::{BlsGroupFft, BlsKeyScale, BlsMsmBackend};
use snarkrs_msm::AccelError;
use std::sync::OnceLock;

use super::msm::{
    combine, encode_plan, upload_g1, upload_g2, AccSet, Bases, Group as MsmGroup, GroupOf,
    MsmPipes, Plan, PlanScratch, Points, Pool, Submit, Words,
};
use crate::cb::{Queue, Seal};
use crate::enc::set_params;
use crate::mtl::{self, Buffer, ComputePipelineState, Device, DeviceRef};

pub mod secret;
pub use secret::SecretDispatch;

/// The ceremony kernels. Need the emitted field, G1 and G2 preludes in front.
pub const CEREMONY_MSL: &str = include_str!("../shaders/bls12_381/ceremony.metal");

/// The name the ceremony seams report, `--backend metal`'s spelling.
pub const NAME: &str = "metal";

/// G1 products a command buffer may hold, a G2 one counting [`CerGroup::WEIGHT`]: about
/// 15 ms of G1 and 27 ms of G2 on the M2 Max. macOS kills a buffer that holds the GPU too
/// long ("Impacting Interactivity"): at 2^16 (120 ms) a 2^20 prepare lost a pass to it
/// every few seconds and ran 532 s against 697 on the CPU, and 2^15 still lost one in a
/// 2^18 transform. Under 2^14 the device idles at each buffer's tail (430 k/s G1 against
/// 550), a price the retries cost many times over.
const BUDGET: usize = 1 << 13;

/// [`BUDGET`], or `G16_BLS_CER_BUDGET`, in `G`'s products: the threads of a command buffer
/// of the public kernels. The secret key scale's are its own (`secret::BUFFER_THREADS`).
fn budget<G: CerGroup>() -> usize {
    (env_usize("G16_BLS_CER_BUDGET", BUDGET) / G::WEIGHT).max(1)
}

/// Points a key-scale or multiplication attempt takes; a longer input is several.
const SLAB: usize = 1 << 20;

/// Smallest block worth the device in the inverse FFT; shorter ones stay on the CPU.
pub const MIN_BLOCK: usize = 1 << 10;

/// Threads of the device side's host work.
const HOST_THREADS: usize = 4;

/// Fewest points a key scale, bases a multiexp or terms a batch of slot sums the ceremony
/// sends here: under it the CPU's batched ladders finish before a submission would come
/// back.
pub const MIN_POINTS: usize = 256;

/// Terms setup gathers before each [`BlsMsmBackend::mul_sums_g1`]: about a second of the device's
/// G1 products, and 36 MB of G1 terms.
const BATCH_TERMS: usize = 1 << 18;

/// Most bases one device multiexp takes; a longer one is several, added.
const MSM_CHUNK: usize = 1 << 22;

fn bad(reason: impl Into<String>) -> ProveError {
    ProveError::Backend {
        backend: NAME,
        reason: reason.into(),
    }
}

/// Mirrors `BlsCerParams` in ceremony.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CerParams {
    n: u32,
    first: u32,
    span: u32,
    tw_off: u32,
    scaled: u32,
    pad: [u32; 3],
}
const _: () = assert!(core::mem::size_of::<CerParams>() == 32);

/// A scalar as the kernels read it: the group's [`BatchCurve::split`], little-endian
/// words. On G1 two 128-bit GLV halves, four words each; on G2 four base-z digits below
/// 2^64, two words each, their signs implied (the odd ones negated).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Split([u32; 8]);

impl Split {
    fn of<G: BatchCurve>(k: &Fr) -> Self {
        let parts = G::split(k);
        let per = 8 / G::DIMS;
        let mut w = [0u32; 8];
        for (d, (v, neg)) in parts.iter().take(G::DIMS).enumerate() {
            debug_assert_eq!(
                *neg,
                G::DIMS == 4 && d % 2 == 1,
                "the sign the kernel implies"
            );
            for i in 0..per {
                w[per * d + i] = (v >> (32 * i)) as u32;
            }
        }
        Split(w)
    }
}

/// Mirrors `BlsCerConsts` in ceremony.metal: G1's GLV `beta`, and `psi`'s `cx` (of
/// `cx u`) and `cy` on G2.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CerConsts {
    beta: PackedFq,
    cx: PackedFq,
    cy: PackedFq2,
}
const _: () = assert!(core::mem::size_of::<CerConsts>() == 192);

// SAFETY: three packed field elements, all `u32` words, no padding (asserted above), and
// every bit pattern is a value.
unsafe impl crate::layout::Packed for CerConsts {}

impl CerConsts {
    fn new() -> Self {
        // psi(u, 1) = (conj(u) cx u, cy) = (cx, cy).
        let u = RawFq2 {
            c0: RawFq::ZERO,
            c1: RawFq::ONE,
        };
        let [x, y] = snarkrs_field::bls12_381::point::psi([u, RawFq2::ONE]);
        debug_assert!(x.c1.is_zero());
        CerConsts {
            beta: PackedFq::from_raw(&g1::Config::glv_beta()),
            cx: PackedFq::from_raw(&x.c0),
            cy: PackedFq2::from_raw(&y),
        }
    }
}

/// One group's side of the kernels.
pub(crate) trait CerGroup: GroupOf + BlsAccelGroup {
    /// The affine point as the kernels read it.
    type Aff: Copy + Default + Send + Sync;
    /// The XYZZ point as the kernels read and write it.
    type X: Copy + Default + Send + Sync;
    /// Which of the two pipelines of a kind.
    const INDEX: usize;
    /// A product's share of [`BUDGET`], in G1 products: a G2 product costs about four, but
    /// a G2 buffer of a quarter of the threads leaves the device short of work.
    const WEIGHT: usize;
    /// The group as the prover's MSM kernels name it.
    const MSM: MsmGroup;
    /// Permille of a key scale's points and a batch's slot-sum terms the CPU's ladders take
    /// beside the device, from the front: about the CPU's share of the two's throughput.
    const CPU_SHARE: usize;
    const SHARE_VAR: &'static str;
    fn upload(
        device: &DeviceRef,
        bases: &[ark_ec::short_weierstrass::Affine<Self>],
    ) -> Result<Buffer, ProveError>;
    fn pack_affine(p: &ark_ec::short_weierstrass::Affine<Self>) -> Self::Aff;
    fn pack_x(p: &Xyzz<Self::F>) -> Self::X;
    fn unpack_x(p: &Self::X) -> Xyzz<Self::F>;
}

impl CerGroup for g1::Config {
    type Aff = PackedG1Affine;
    type X = PackedG1Xyzz;
    const INDEX: usize = 0;
    const WEIGHT: usize = 1;
    const MSM: MsmGroup = MsmGroup::G1;
    const CPU_SHARE: usize = 200;
    const SHARE_VAR: &'static str = "G16_BLS_METAL_CPU_SHARE_G1";
    fn upload(device: &DeviceRef, bases: &[G1Affine]) -> Result<Buffer, ProveError> {
        upload_g1(device, &[bases])
    }
    fn pack_affine(p: &G1Affine) -> PackedG1Affine {
        PackedG1Affine::from_affine(p)
    }
    fn pack_x(p: &Xyzz<RawFq>) -> PackedG1Xyzz {
        PackedG1Xyzz::from_raw(p)
    }
    fn unpack_x(p: &PackedG1Xyzz) -> Xyzz<RawFq> {
        p.to_raw()
    }
}

impl CerGroup for g2::Config {
    type Aff = PackedG2Affine;
    type X = PackedG2Xyzz;
    const INDEX: usize = 1;
    const WEIGHT: usize = 2;
    const MSM: MsmGroup = MsmGroup::G2;
    const CPU_SHARE: usize = 350;
    const SHARE_VAR: &'static str = "G16_BLS_METAL_CPU_SHARE_G2";
    fn upload(device: &DeviceRef, bases: &[G2Affine]) -> Result<Buffer, ProveError> {
        upload_g2(device, bases)
    }
    fn pack_affine(p: &G2Affine) -> PackedG2Affine {
        PackedG2Affine::from_affine(p)
    }
    fn pack_x(p: &Xyzz<RawFq2>) -> PackedG2Xyzz {
        PackedG2Xyzz::from_raw(p)
    }
    fn unpack_x(p: &PackedG2Xyzz) -> Xyzz<RawFq2> {
        p.to_raw()
    }
}

/// The whole library as one translation unit.
pub fn source(o: &Options) -> String {
    let mut s = emit::field(Dialect::Msl, o);
    s.push_str(&emit::curve(Dialect::Msl, o, EmitGroup::G1));
    s.push_str(&emit::curve(Dialect::Msl, o, EmitGroup::G2));
    format!("{s}\n{CEREMONY_MSL}\n{}\n", crate::kernels::SEAL_MSL)
}

/// The device, its queue and seal, and the four pipelines. Compiling the library takes a
/// few seconds the first time on a machine and is cached by the OS after, so build it
/// once per command.
pub struct BlsMetalCeremony {
    device: Device,
    queue: Queue,
    /// The ceremony library, built the first time work reaches the device: a command whose
    /// inputs all stay under the crossovers never pays its compile.
    kernels: OnceLock<Result<Kernels, String>>,
    /// The secret key scale's library, built the first time a contribution's key reaches
    /// the device.
    secret: OnceLock<Result<secret::SecretKernels, String>>,
    min_block: usize,
    /// Fewer points than this are scaled, and fewer terms than this summed, on the CPU.
    min_points: usize,
    /// The prover's MSM kernels, built the first time a multiexp asks.
    msm: OnceLock<Result<MsmGpu, String>>,
    /// The device side's host work (packing, twiddles, normalising), on threads of its own:
    /// beside a CPU share on the global pool, a device call waiting on stolen CPU work let
    /// a 2^19 G1 block take 46 s where the 2^20 one alone took 27.
    host: rayon::ThreadPool,
}

/// The ceremony library's pipelines, its seal and the endomorphisms' constants.
struct Kernels {
    seal: Seal,
    mul: [ComputePipelineState; 2],
    pass: [ComputePipelineState; 2],
    /// [`CerConsts`].
    consts: Buffer,
}

/// The prover's library, for the multiexps: its Pippenger, pool and seal.
struct MsmGpu {
    pipes: MsmPipes,
    pool: Pool,
    seal: Seal,
}

impl BlsMetalCeremony {
    /// The system default device, or an error on a machine without one. Cheap: the
    /// kernels compile on first use.
    pub fn new() -> Result<Self, ProveError> {
        let device = mtl::system_default().ok_or_else(|| {
            bad("no Metal device on this machine, so the metal backend cannot run")
        })?;
        Self::with_device(device)
    }

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        Ok(Self {
            queue: Queue::new(&device),
            kernels: OnceLock::new(),
            secret: OnceLock::new(),
            min_block: env_usize("G16_BLS_METAL_FFT_MIN_BLOCK", MIN_BLOCK),
            min_points: env_usize("G16_BLS_METAL_MIN_POINTS", MIN_POINTS),
            msm: OnceLock::new(),
            host: rayon::ThreadPoolBuilder::new()
                .num_threads(env_usize("G16_BLS_METAL_HOST_THREADS", HOST_THREADS))
                .thread_name(|i| format!("bls-metal-host-{i}"))
                .build()
                .map_err(|e| bad(format!("host thread pool: {e}")))?,
            device,
        })
    }

    /// The ceremony library, compiled once; an error from a failed compile, every time.
    fn kernels(&self) -> Result<&Kernels, ProveError> {
        self.kernels
            .get_or_init(|| {
                let device = &self.device;
                let o = Options::from_env(Dialect::Msl);
                let library = mtl::library(device, &source(&o))
                    .map_err(|e| format!("MSL compile failed:\n{e}"))?;
                let pso = |name: &str| -> Result<ComputePipelineState, String> {
                    let f = mtl::function(&library, name).map_err(|e| format!("{name}: {e}"))?;
                    mtl::pipeline(device, &f).map_err(|e| format!("pipeline {name}: {e}"))
                };
                Ok(Kernels {
                    seal: Seal::new(device, &library).map_err(|e| e.to_string())?,
                    mul: [pso("bls_cer_mul_g1")?, pso("bls_cer_mul_g2")?],
                    pass: [pso("bls_cer_pass_g1")?, pso("bls_cer_pass_g2")?],
                    consts: crate::enc::buffer(device, &[CerConsts::new()])
                        .map_err(|e| e.to_string())?,
                })
            })
            .as_ref()
            .map_err(|e| bad(e.clone()))
    }

    pub fn device(&self) -> &DeviceRef {
        &self.device
    }

    /// Blocks shorter than this go to the CPU transform.
    pub fn min_block(&self) -> usize {
        self.min_block
    }

    /// The same device and kernels with another crossover, for tests.
    pub fn with_min_block(mut self, n: usize) -> Self {
        self.min_block = n.max(1);
        self
    }

    /// The same with another [`MIN_POINTS`], for tests: 1 sends everything to the device.
    pub fn with_min_points(mut self, n: usize) -> Self {
        self.min_points = n;
        self
    }

    /// `scalars[i] * points[i]` for every `i`, in XYZZ. Every point must be in the
    /// prime-order subgroup.
    pub(crate) fn mul<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<G::F>>, ProveError> {
        if points.len() != scalars.len() {
            return Err(bad(format!(
                "{} points but {} scalars",
                points.len(),
                scalars.len()
            )));
        }
        let mut out = Vec::with_capacity(points.len());
        for (p, k) in points.chunks(SLAB).zip(scalars.chunks(SLAB)) {
            out.extend(self.mul_slab::<G>(p, k)?);
        }
        Ok(out)
    }

    fn mul_slab<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<G::F>>, ProveError> {
        let n = points.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let k = self.kernels()?;
        let pts = self.packed(points, G::pack_affine)?;
        let ks = self.packed(scalars, Split::of::<G>)?;
        let out = crate::alloc::shared(
            &self.device,
            crate::alloc::bytes(&[n, core::mem::size_of::<G::X>()])?,
        )?;
        let per = budget::<G>();
        autoreleasepool(|_| {
            crate::cb::with_retry(&self.queue, |queue| {
                let mut sub = Submit::new(queue, &k.seal);
                let mut first = 0;
                while first < n {
                    let len = per.min(n - first);
                    let enc = sub.enc("bls ceremony products");
                    enc.setComputePipelineState(&k.mul[G::INDEX]);
                    mtl::set_buffer(&enc, 0, &pts, 0);
                    mtl::set_buffer(&enc, 1, &ks, 0);
                    mtl::set_buffer(&enc, 2, &out, 0);
                    let p = CerParams {
                        n: len as u32,
                        first: first as u32,
                        ..CerParams::default()
                    };
                    set_params(&enc, 3, &p);
                    mtl::set_buffer(&enc, 4, &k.consts, 0);
                    crate::enc::dispatch_1d(&enc, &k.mul[G::INDEX], len, 64);
                    sub.cut();
                    first += len;
                }
                sub.finish()
            })
        })?;
        // SAFETY: `n` points written by the completed submission.
        let got = unsafe { core::slice::from_raw_parts(out.contents().as_ptr() as *const G::X, n) };
        Ok(got.par_iter().map(G::unpack_x).collect())
    }

    /// `P_i *= first * inc^i` in place, affine. Every point must be in the prime-order
    /// subgroup.
    pub(crate) fn apply_key<G: CerGroup>(
        &self,
        points: &mut [ark_ec::short_weierstrass::Affine<G>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), ProveError> {
        for (s, slab) in points.chunks_mut(SLAB).enumerate() {
            let start = first * inc.pow([(s * SLAB) as u64]);
            let scalars = geometric(start, inc, slab.len());
            let cut = slab.len() * cpu_share::<G>() / 1000;
            let (head, tail) = slab.split_at_mut(cut);
            let (ks_head, ks_tail) = scalars.split_at(cut);
            let (_, prod) = rayon::join(
                || {
                    head.par_chunks_mut(CPU_TASK)
                        .zip(ks_head.par_chunks(CPU_TASK))
                        .for_each(|(p, k)| G::with_state(|st| batch::scale_in::<G>(st, p, k)))
                },
                || self.host.install(|| self.mul_slab::<G>(tail, ks_tail)),
            );
            tail.copy_from_slice(&to_affine::<G>(&prod?));
        }
        Ok(())
    }

    /// `G.lagrangeEvaluations` of one block, `(1/n) sum_k P_k w^(-jk)` over snarkjs' roots
    /// of the block's length, affine. Every point must be in the prime-order subgroup, and
    /// the length a power of two.
    pub(crate) fn lagrange<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
    ) -> Result<Vec<ark_ec::short_weierstrass::Affine<G>>, ProveError> {
        let n = points.len();
        if !n.is_power_of_two() {
            return Err(bad(format!("a group FFT block of {n} points")));
        }
        let bits = n.trailing_zeros();
        if bits > 31 {
            return Err(bad(format!("a group FFT block of 2^{bits} points")));
        }
        if n == 1 {
            return Ok(points.to_vec());
        }
        let k = self.kernels()?;
        let t0 = std::time::Instant::now();
        let domain = DomainOf::<Bls12_381>::new(n).map_err(|e| bad(e.to_string()))?;
        let (table, offsets) = twiddles(domain.group_gen_inv(), domain.size_inv(), bits);
        let ks = self.packed(&table, Split::of::<G>)?;
        let xbytes = crate::alloc::bytes(&[n, core::mem::size_of::<G::X>()])?;
        let bufs = [
            crate::alloc::shared(&self.device, xbytes)?,
            crate::alloc::shared(&self.device, xbytes)?,
        ];
        {
            // SAFETY: room for `n` packed points, and nothing is encoded against it yet.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(bufs[0].contents().as_ptr() as *mut G::X, n)
            };
            let log = bits;
            dst.par_iter_mut().enumerate().for_each(|(i, d)| {
                let j = (i as u32).reverse_bits() >> (32 - log);
                let p = &points[j as usize];
                *d = if p.infinity {
                    G::pack_x(&Xyzz::ZERO)
                } else {
                    let [x, y] = G::raw_xy(p);
                    G::pack_x(&Xyzz::from_affine(x, y))
                };
            });
        }
        let butterflies = n / 2;
        let per = budget::<G>();
        for e in 1..=bits {
            let (src, dst) = (&bufs[(e as usize - 1) % 2], &bufs[e as usize % 2]);
            let half = 1usize << (e - 1);
            let scaled = e == bits;
            // A scaled butterfly is two products.
            let per = if scaled { (per / 2).max(1) } else { per };
            autoreleasepool(|_| {
                crate::cb::with_retry(&self.queue, |queue| {
                    let mut sub = Submit::new(queue, &k.seal);
                    let mut first = 0;
                    while first < butterflies {
                        let len = per.min(butterflies - first);
                        let enc = sub.enc("bls ceremony group fft pass");
                        enc.setComputePipelineState(&k.pass[G::INDEX]);
                        mtl::set_buffer(&enc, 0, src, 0);
                        mtl::set_buffer(&enc, 1, &ks, 0);
                        mtl::set_buffer(&enc, 2, dst, 0);
                        let p = CerParams {
                            n: len as u32,
                            first: first as u32,
                            span: half as u32,
                            tw_off: offsets[e as usize - 1] as u32,
                            scaled: u32::from(scaled),
                            pad: [0; 3],
                        };
                        set_params(&enc, 3, &p);
                        mtl::set_buffer(&enc, 4, &k.consts, 0);
                        crate::enc::dispatch_1d(&enc, &k.pass[G::INDEX], len, 64);
                        sub.cut();
                        first += len;
                    }
                    sub.finish()
                })
            })?;
        }
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            eprintln!(
                "[bls-metal ceremony] group fft 2^{bits} of {} bytes a point in {:.1} ms",
                core::mem::size_of::<G::X>(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        let last = &bufs[bits as usize % 2];
        // SAFETY: `n` points written by the last completed pass.
        let got =
            unsafe { core::slice::from_raw_parts(last.contents().as_ptr() as *const G::X, n) };
        let raw: Vec<Xyzz<G::F>> = got.par_iter().map(G::unpack_x).collect();
        Ok(to_affine::<G>(&raw))
    }

    /// The prover's MSM kernels, compiled once.
    fn msm_gpu(&self) -> Result<&MsmGpu, ProveError> {
        self.msm
            .get_or_init(|| {
                let o = Options::from_env(Dialect::Msl);
                let library = mtl::library(&self.device, &super::source(&o, true))
                    .map_err(|e| format!("MSL compile failed:\n{e}"))?;
                Ok(MsmGpu {
                    pipes: MsmPipes::new(&self.device, &library, true)
                        .map_err(|e| e.to_string())?,
                    pool: Pool::new(self.device.clone()),
                    seal: Seal::new(&self.device, &library).map_err(|e| e.to_string())?,
                })
            })
            .as_ref()
            .map_err(|e| bad(e.clone()))
    }

    /// `sum_i scalars[i] * bases[i]` on the prover's Pippenger, a chunk of at most
    /// [`MSM_CHUNK`] bases a submission.
    pub(crate) fn msm<G: CerGroup>(
        &self,
        bases: &[ark_ec::short_weierstrass::Affine<G>],
        scalars: &[Fr],
    ) -> Result<Xyzz<G::F>, ProveError> {
        if bases.len() != scalars.len() {
            return Err(bad(format!(
                "{} bases but {} scalars",
                bases.len(),
                scalars.len()
            )));
        }
        let gpu = self.msm_gpu()?;
        let mut total = Xyzz::<G::F>::ZERO;
        for (b, k) in bases.chunks(MSM_CHUNK).zip(scalars.chunks(MSM_CHUNK)) {
            let bits = k
                .par_iter()
                .map(|x| x.into_bigint().num_bits())
                .max()
                .unwrap_or(0);
            if bits == 0 {
                continue;
            }
            let base_buf = G::upload(&self.device, b)?;
            let sc = self.packed(k, PackedScalar::from_fr)?;
            let plan = Plan::new(b.len(), 0, bits);
            let ps = PlanScratch::take(&gpu.pool, &plan, &[(G::MSM, 1)])?;
            let points = Points {
                scalars: &sc,
                scalar_off: 0,
                idx: Words { buf: &sc, off: 0 },
                idx_add: 0,
            };
            let set = AccSet {
                bases: Bases::affine(&base_buf, 0, G::MSM),
                n: 1,
                stride: 0,
            };
            let r = autoreleasepool(|_| {
                crate::cb::with_retry(&self.queue, |queue| {
                    let mut sub = Submit::new(queue, &gpu.seal);
                    encode_plan(&gpu.pipes, &mut sub, &plan, points, &[set], &ps);
                    sub.finish()
                })
            });
            if r.is_ok() {
                total.add_assign(&combine::<G>(&plan, &ps, 0, 0));
            }
            ps.give(&gpu.pool);
            r?;
        }
        Ok(total)
    }

    /// `out[i] = sum_t scalars[t] * points[t]` over `ends`' ranges: the products on the
    /// device, the sums on the host.
    pub(crate) fn mul_sums<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<ark_ec::short_weierstrass::Affine<G>>, ProveError> {
        // The CPU takes the sums ending before its share of the terms.
        let want = points.len() * cpu_share::<G>() / 1000;
        let cut = ends.partition_point(|&e| e <= want);
        let at = if cut == 0 { 0 } else { ends[cut - 1] };
        let start = std::time::Instant::now();
        let (head, tail) = rayon::join(
            || -> Result<Vec<_>, ProveError> {
                // Runs of sums of about CPU_TASK terms, a ladder batch each.
                let mut runs = Vec::new();
                let mut from = 0;
                while from < cut {
                    let base = if from == 0 { 0 } else { ends[from - 1] };
                    let to = from
                        + ends[from..cut]
                            .partition_point(|&e| e - base < CPU_TASK)
                            .max(1);
                    let to = to.min(cut);
                    runs.push((from, to));
                    from = to;
                }
                let parts: Vec<Vec<_>> = runs
                    .into_par_iter()
                    .map(|(from, to)| {
                        let base = if from == 0 { 0 } else { ends[from - 1] };
                        let local: Vec<usize> = ends[from..to].iter().map(|e| e - base).collect();
                        let end = ends[to - 1];
                        cpu_mul_sums("mul_sums", &points[base..end], &scalars[base..end], &local)
                            .map_err(|e| bad(e.to_string()))
                    })
                    .collect::<Result<_, _>>()?;
                Ok(parts.into_iter().flatten().collect())
            },
            || -> Result<Vec<Xyzz<G::F>>, ProveError> {
                let prods = self
                    .host
                    .install(|| self.mul::<G>(&points[at..], &scalars[at..]))?;
                Ok((cut..ends.len())
                    .into_par_iter()
                    .map(|i| {
                        let lo = if i == 0 { 0 } else { ends[i - 1] } - at;
                        let mut acc = Xyzz::<G::F>::ZERO;
                        for p in &prods[lo..ends[i] - at] {
                            acc.add_assign(p);
                        }
                        acc
                    })
                    .collect())
            },
        );
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            eprintln!(
                "[bls-metal ceremony] {} products ({} sums, {at} on the cpu) of {} bytes a point in {:.1} ms",
                points.len(),
                ends.len(),
                core::mem::size_of::<G::X>(),
                start.elapsed().as_secs_f64() * 1e3
            );
        }
        let mut out = head?;
        out.extend(to_affine::<G>(&tail?));
        Ok(out)
    }

    /// A shared buffer of `items` packed by `pack`, in parallel.
    fn packed<T: Sync, P: Copy + Default + Send>(
        &self,
        items: &[T],
        pack: impl Fn(&T) -> P + Sync,
    ) -> Result<Buffer, ProveError> {
        let n = items.len();
        let buf = crate::alloc::shared(
            &self.device,
            crate::alloc::bytes(&[n.max(1), core::mem::size_of::<P>()])?,
        )?;
        // SAFETY: room for `n` values of `P`, and nothing is encoded against it yet.
        let dst = unsafe { core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut P, n) };
        dst.par_iter_mut()
            .zip(items.par_iter())
            .for_each(|(d, s)| *d = pack(s));
        Ok(buf)
    }
}

/// A device failure as the seams report it.
fn dev(op: &'static str) -> impl Fn(ProveError) -> AccelError {
    move |e| AccelError::device(NAME, op, e.to_string())
}

fn shape(op: &'static str, points: usize, scalars: usize) -> Result<(), AccelError> {
    if points != scalars {
        return Err(AccelError::Shape {
            op,
            reason: format!("{points} points but {scalars} scalars"),
        });
    }
    Ok(())
}

impl BlsKeyScale for BlsMetalCeremony {
    fn name(&self) -> &'static str {
        NAME
    }
    fn min_points(&self) -> usize {
        self.min_points
    }
    fn apply_key_g1(&self, points: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        self.apply_key(points, first, inc)
            .map_err(dev("apply_key_g1"))
    }
    fn apply_key_g2(&self, points: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        self.apply_key(points, first, inc)
            .map_err(dev("apply_key_g2"))
    }
    fn apply_secret_key_g1(
        &self,
        points: &mut [G1Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        self.apply_secret_key(points, first, inc)
            .map(|_| ())
            .map_err(dev("apply_secret_key_g1"))
    }
    fn apply_secret_key_g2(
        &self,
        points: &mut [G2Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        self.apply_secret_key(points, first, inc)
            .map(|_| ())
            .map_err(dev("apply_secret_key_g2"))
    }
}

impl BlsGroupFft for BlsMetalCeremony {
    fn name(&self) -> &'static str {
        NAME
    }
    fn min_block(&self) -> usize {
        self.min_block
    }
    /// The CPU's group FFT against this one's on the M2 Max: a 2^18 G1 block 15.2 s
    /// against 5.5 s; G2 as its products, 89 k/s against 148 k/s.
    fn cpu_rate_g1(&self) -> usize {
        env_usize("G16_BLS_METAL_FFT_CPU_RATE_G1", 350)
    }
    fn cpu_rate_g2(&self) -> usize {
        env_usize("G16_BLS_METAL_FFT_CPU_RATE_G2", 600)
    }
    fn lagrange_g1(&self, points: &[G1Affine]) -> Result<Vec<G1Affine>, AccelError> {
        self.host
            .install(|| self.lagrange(points))
            .map_err(dev("lagrange_g1"))
    }
    fn lagrange_g2(&self, points: &[G2Affine]) -> Result<Vec<G2Affine>, AccelError> {
        self.host
            .install(|| self.lagrange(points))
            .map_err(dev("lagrange_g2"))
    }
}

impl BlsMsmBackend for BlsMetalCeremony {
    fn name(&self) -> &'static str {
        NAME
    }
    fn min_points(&self) -> usize {
        self.min_points
    }
    fn msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> Result<G1Projective, AccelError> {
        shape("msm_g1", bases.len(), scalars.len())?;
        let sum = self
            .msm::<g1::Config>(bases, scalars)
            .map_err(dev("msm_g1"))?;
        Ok(g1::Config::projective(&sum))
    }
    fn msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> Result<G2Projective, AccelError> {
        shape("msm_g2", bases.len(), scalars.len())?;
        let sum = self
            .msm::<g2::Config>(bases, scalars)
            .map_err(dev("msm_g2"))?;
        Ok(g2::Config::projective(&sum))
    }
    fn mul_sums_g1(
        &self,
        points: &[G1Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G1Affine>, AccelError> {
        check_terms("mul_sums_g1", points.len(), scalars.len(), ends)?;
        self.mul_sums(points, scalars, ends)
            .map_err(dev("mul_sums_g1"))
    }
    fn mul_sums_g2(
        &self,
        points: &[G2Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G2Affine>, AccelError> {
        check_terms("mul_sums_g2", points.len(), scalars.len(), ends)?;
        self.mul_sums(points, scalars, ends)
            .map_err(dev("mul_sums_g2"))
    }
    fn batch_terms(&self) -> usize {
        BATCH_TERMS
    }
}

/// `start * inc^i` for `i < n`, in parallel runs.
fn geometric(start: Fr, inc: Fr, n: usize) -> Vec<Fr> {
    const RUN: usize = 1 << 12;
    let mut v = vec![Fr::one(); n];
    v.par_chunks_mut(RUN).enumerate().for_each(|(c, run)| {
        let mut t = start * inc.pow([(c * RUN) as u64]);
        for x in run {
            *x = t;
            t *= inc;
        }
    });
    v
}

/// Every pass's twiddles in one table, and where each pass's start: pass `e` (from 1)
/// takes `w_e^t` for `t < 2^(e-1)`, `w_e` the inverse primitive `2^e`-th root; the last
/// pass takes them times `s = 1/n`, then `s` itself.
fn twiddles(w_inv: Fr, size_inv: Fr, bits: u32) -> (Vec<Fr>, Vec<usize>) {
    let mut roots = vec![Fr::one(); bits as usize + 1];
    roots[bits as usize] = w_inv;
    for e in (1..bits as usize).rev() {
        roots[e] = roots[e + 1].square();
    }
    let mut table = Vec::with_capacity(1usize << bits);
    let mut offsets = Vec::with_capacity(bits as usize);
    for e in 1..=bits {
        offsets.push(table.len());
        let half = 1usize << (e - 1);
        let start = if e == bits { size_inv } else { Fr::one() };
        table.extend(geometric(start, roots[e as usize], half));
        if e == bits {
            table.push(size_inv);
        }
    }
    (table, offsets)
}

/// XYZZ to affine, one inversion of `ZZ ZZZ` per chunk: `1/ZZ = t ZZZ` and
/// `1/ZZZ = t ZZ` for `t = 1/(ZZ ZZZ)`.
pub fn to_affine<P: BlsCurve>(v: &[Xyzz<P::F>]) -> Vec<ark_ec::short_weierstrass::Affine<P>> {
    v.par_chunks(1024)
        .flat_map_iter(|c| {
            let mut d: Vec<P::F> = c
                .iter()
                .filter(|p| !p.is_zero())
                .map(|p| p.zz.mul(p.zzz))
                .collect();
            let mut scratch = Vec::new();
            if !d.is_empty() {
                batch_invert(&mut d, &mut scratch);
            }
            let mut inv = d.into_iter();
            c.iter()
                .map(|p| {
                    if p.is_zero() {
                        return P::affine(None);
                    }
                    let t = inv.next().expect("one inverse per finite point");
                    P::affine(Some([p.x.mul(t.mul(p.zzz)), p.y.mul(t.mul(p.zz))]))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Points or terms per CPU task of the share the CPU takes beside the device.
const CPU_TASK: usize = 4096;

/// [`CerGroup::CPU_SHARE`], or its environment override, permille.
fn cpu_share<G: CerGroup>() -> usize {
    env_usize(G::SHARE_VAR, G::CPU_SHARE).min(1000)
}

fn env_usize(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{CurveGroup, PrimeGroup};
    use snarkrs_field::bls12_381::{G1Projective, G2Projective};

    /// The engine, or `None` on a machine with no Metal device; a device whose library
    /// does not build fails the test.
    fn engine() -> Option<BlsMetalCeremony> {
        let Some(device) = mtl::system_default() else {
            eprintln!("skipping: no Metal device");
            return None;
        };
        Some(BlsMetalCeremony::with_device(device).unwrap())
    }

    fn scalars(n: usize, seed: u64) -> Vec<Fr> {
        let mut x = seed;
        (0..n)
            .map(|i| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                match i % 9 {
                    0 => Fr::from(0u64),
                    1 => Fr::from(1u64),
                    2 => -Fr::from(1u64),
                    3 => Fr::from(x),
                    4 => Fr::from(snarkrs_field::bls12_381::point::GLV_LAMBDA),
                    5 => Fr::from(snarkrs_field::bls12_381::point::GLV_LAMBDA) - Fr::one(),
                    _ => Fr::from(x) * Fr::from(x.rotate_left(17)) * Fr::from(x ^ 0x55),
                }
            })
            .collect()
    }

    fn points<P: CerGroup>(n: usize) -> Vec<ark_ec::short_weierstrass::Affine<P>>
    where
        ark_ec::short_weierstrass::Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let g = ark_ec::short_weierstrass::Projective::<P>::generator();
        let mut v: Vec<_> = (0..n).map(|i| g * Fr::from(3 * i as u64 + 7)).collect();
        if n > 8 {
            v[5] = ark_ec::short_weierstrass::Projective::<P>::default();
            v[6] = v[7];
        }
        ark_ec::short_weierstrass::Projective::<P>::normalize_batch(&v)
    }

    #[test]
    fn products_match_ark() {
        let Some(e) = engine() else { return };
        let p1 = points::<g1::Config>(3000);
        let k1 = scalars(3000, 1);
        let got = to_affine::<g1::Config>(&e.mul(&p1, &k1).unwrap());
        let want: Vec<G1Affine> = p1
            .iter()
            .zip(&k1)
            .map(|(p, k)| (G1Projective::from(*p) * k).into_affine())
            .collect();
        assert_eq!(got, want);
        let p2 = points::<g2::Config>(700);
        let k2 = scalars(700, 2);
        let got = to_affine::<g2::Config>(&e.mul(&p2, &k2).unwrap());
        let want: Vec<G2Affine> = p2
            .iter()
            .zip(&k2)
            .map(|(p, k)| (G2Projective::from(*p) * k).into_affine())
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn lagrange_matches_the_ceremony_cpu() {
        let Some(e) = engine() else { return };
        for bits in [1, 2, 3, 5, 8, 11] {
            let p = points::<g1::Config>(1 << bits);
            assert_eq!(
                e.lagrange(&p).unwrap(),
                snarkrs_ceremony::bls::lagrange_evaluations(&p).unwrap(),
                "G1 2^{bits}"
            );
        }
        for bits in [1, 4, 7] {
            let p = points::<g2::Config>(1 << bits);
            assert_eq!(
                e.lagrange(&p).unwrap(),
                snarkrs_ceremony::bls::lagrange_evaluations(&p).unwrap(),
                "G2 2^{bits}"
            );
        }
    }

    #[test]
    fn apply_key_matches_the_ceremony_cpu() {
        let Some(e) = engine() else { return };
        let (first, inc) = (Fr::from(5u64), Fr::from(1234567u64).inverse().unwrap());
        let mut a = points::<g1::Config>(5000);
        let mut b = a.clone();
        e.apply_key(&mut a, first, inc).unwrap();
        snarkrs_ceremony::bls::apply_key(&mut b, first, inc);
        assert_eq!(a, b);
        let mut a = points::<g2::Config>(600);
        let mut b = a.clone();
        e.apply_key(&mut a, first, Fr::one()).unwrap();
        snarkrs_ceremony::bls::apply_key(&mut b, first, Fr::one());
        assert_eq!(a, b);
    }

    /// Key scaling on the device against the CPU's batched ladders, products a second:
    /// `G16_BLS_CER_BENCH_LOG=17` sets the G1 count (G2 is a quarter). Timing only.
    #[test]
    #[ignore]
    fn throughput() {
        let Some(e) = engine() else { return };
        let log = env_usize("G16_BLS_CER_BENCH_LOG", 17);
        let (first, inc) = (Fr::from(5u64), Fr::from(1234567u64).inverse().unwrap());
        fn rate(n: usize, f: impl FnOnce()) -> f64 {
            let t = std::time::Instant::now();
            f();
            n as f64 / t.elapsed().as_secs_f64()
        }
        let p = points::<g1::Config>(1 << log);
        let q = points::<g2::Config>(1 << (log - 2));
        for round in 0..3 {
            let (mut a, mut b) = (p.clone(), p.clone());
            let gpu = rate(a.len(), || e.apply_key(&mut a, first, inc).unwrap());
            let cpu = rate(b.len(), || {
                snarkrs_ceremony::bls::apply_key(&mut b, first, inc)
            });
            assert_eq!(a, b);
            let (mut c, mut d) = (q.clone(), q.clone());
            let gpu2 = rate(c.len(), || e.apply_key(&mut c, first, inc).unwrap());
            let cpu2 = rate(d.len(), || {
                snarkrs_ceremony::bls::apply_key(&mut d, first, inc)
            });
            assert_eq!(c, d);
            eprintln!(
                "round {round}: G1 metal {:.0} k/s cpu {:.0} k/s; G2 metal {:.0} k/s cpu {:.0} k/s",
                gpu / 1e3,
                cpu / 1e3,
                gpu2 / 1e3,
                cpu2 / 1e3
            );
        }
        let blk = points::<g1::Config>(1 << (log - 1));
        for round in 0..2 {
            let t = std::time::Instant::now();
            let a = e.lagrange(&blk).unwrap();
            let gpu = t.elapsed();
            let t = std::time::Instant::now();
            let b = snarkrs_ceremony::bls::lagrange_evaluations(&blk).unwrap();
            let cpu = t.elapsed();
            assert_eq!(a, b);
            eprintln!(
                "round {round}: G1 ifft 2^{} metal {gpu:?} cpu {cpu:?}",
                log - 1
            );
        }
    }
}
