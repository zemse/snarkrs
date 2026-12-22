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
//! sealed, so macOS can preempt between them; an attempt is re-runnable whole, since it
//! starts from inputs no kernel writes ([`crate::cb::with_retry`]). A piece of more products
//! than that is cut in time ([`cuts`]): every thread of it in each buffer, for a run of
//! the product's windows. The inverse FFT ping-pongs between two buffers, a pass an
//! attempt, so a killed pass is re-run from its input; a pass's products are cut in time
//! the same way, a piece of its butterflies at a time.
//!
//! A key scale's points and a batch's slot sums go to both sides at once ([`Sides`]), as
//! the secret key scale's do: the CPU's ladders take runs from the front and the device
//! pieces from the back until they meet, each side's part of what is left following the
//! two rates of the call so far, so a pool the machine has taken away leaves its terms to
//! the device and a short call stays off a device that could not finish a buffer in time.

use objc2::rc::autoreleasepool;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::{batch_invert, BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{BlsField, RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr, G1Affine, G2Affine};
use snarkrs_field::{BigInteger, DomainOf, Field, One, PrimeField, Zero};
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
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::msm::{
    combine, encode_plan, upload_g1, upload_g2, AccSet, Bases, Group as MsmGroup, GroupOf,
    MsmPipes, MsmTuning, Plan, PlanScratch, Points, Pool, Submit, Words,
};
use crate::cb::{Queue, Seal};
use crate::enc::set_params;
use crate::env_parse;
use crate::mtl::{self, Buffer, ComputePipelineState, Device, DeviceRef};

pub mod secret;
pub use secret::SecretDispatch;

/// The ceremony kernels. Need the emitted field, G1 and G2 preludes in front.
pub const CEREMONY_MSL: &str = include_str!("../shaders/bls12_381/ceremony.metal");

/// The name the ceremony seams report, `--backend metal`'s spelling.
pub const NAME: &str = "metal";

/// G1 products a command buffer may hold, a G2 one counting [`CerGroup::WEIGHT`], whole or
/// as that many times a product's windows: 18 ms of G1 and 23 to 30 of G2 on the M2 Max.
/// macOS kills a buffer that holds the GPU too long ("Impacting Interactivity"): at 2^16
/// (120 ms) a 2^20 prepare lost a pass to it every few seconds and ran 532 s against 697
/// on the CPU, and 2^15 still lost one in a 2^18 transform. Under 2^14 the device idles at
/// each buffer's tail (430 k/s G1 against 550), a price the retries cost many times over.
const BUDGET: usize = 1 << 13;

/// [`BUDGET`], or `G16_BLS_CER_BUDGET`, in `G`'s products: the threads of a command buffer
/// of the public kernels' whole products or butterflies. The secret key scale's are its
/// own (`secret::BUFFER_THREADS`).
fn budget<G: CerGroup>() -> usize {
    (env_parse::<usize>("G16_BLS_CER_BUDGET").unwrap_or(BUDGET) / G::WEIGHT).max(1)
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
    /// A product's windows in this dispatch, `lo..hi`.
    hi: u32,
    lo: u32,
    /// Which product of a pass's butterfly: 0 the twiddle's, 1 the scale's.
    side: u32,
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
    /// Permille of a batch's slot-sum terms the CPU's ladders take beside the device, from
    /// the front, until a call has measured its own: about the CPU's share of the two's
    /// throughput on the M2 Max with the device's pieces a buffer wide, which is what a
    /// call too short to measure anything gets. The variable fixes it, for sums and key
    /// scales alike.
    const SUMS_CPU_SHARE: usize;
    /// [`Self::SUMS_CPU_SHARE`] for a key scale's points, whose ladders share no doublings.
    const SCALE_CPU_SHARE: usize;
    const SHARE_VAR: &'static str;
    /// Windows of a product, `BLS_CER_WINDOWS` or `BLS_CER_WINDOWS_G2` in ceremony.metal.
    const WINDOWS: usize;
    /// Most of them a dispatch runs: a chain of all of G2's is 40 ms at any width.
    const CUT_WINDOWS: usize;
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
    const SUMS_CPU_SHARE: usize = 500;
    const SCALE_CPU_SHARE: usize = 330;
    const SHARE_VAR: &'static str = "G16_BLS_METAL_CPU_SHARE_G1";
    const WINDOWS: usize = 33;
    const CUT_WINDOWS: usize = 33;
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
    const SUMS_CPU_SHARE: usize = 700;
    const SCALE_CPU_SHARE: usize = 600;
    const SHARE_VAR: &'static str = "G16_BLS_METAL_CPU_SHARE_G2";
    const WINDOWS: usize = 17;
    const CUT_WINDOWS: usize = 9;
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
    /// Scratch between calls, a group's its own: a setup is tens of calls, and a piece's
    /// buffers are 10 MB to map and fault in.
    idle: [Mutex<Vec<Scratch>>; 2],
    /// The tables of pieces cut in time ([`cuts`]), a group's its own: a worker's for as
    /// long as its piece is on the device.
    tabs: [Mutex<Vec<Buffer>>; 2],
}

/// The prover's library, for the multiexps: its Pippenger, pool and seal.
struct MsmGpu {
    pipes: MsmPipes,
    pool: Pool,
    seal: Seal,
    /// The planner's overrides, read when the kernels are built.
    tuning: MsmTuning,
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
            min_block: env_parse::<usize>("G16_BLS_METAL_FFT_MIN_BLOCK").unwrap_or(MIN_BLOCK),
            min_points: env_parse::<usize>("G16_BLS_METAL_MIN_POINTS").unwrap_or(MIN_POINTS),
            msm: OnceLock::new(),
            host: rayon::ThreadPoolBuilder::new()
                .num_threads(
                    env_parse::<usize>("G16_BLS_METAL_HOST_THREADS").unwrap_or(HOST_THREADS),
                )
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
                    idle: Default::default(),
                    tabs: Default::default(),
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

    /// Room for a piece of `n` products.
    fn scratch<G: CerGroup>(&self, n: usize) -> Result<Scratch, ProveError> {
        let shared = |size: usize| {
            crate::alloc::shared(&self.device, crate::alloc::bytes(&[n.max(1), size])?)
        };
        Ok(Scratch {
            pts: shared(core::mem::size_of::<G::Aff>())?,
            ks: shared(core::mem::size_of::<Split>())?,
            out: shared(core::mem::size_of::<G::X>())?,
            cap: n,
        })
    }

    /// A table for the pieces of a call of `threads` at most, off [`Kernels::tabs`] or new:
    /// `P .. 8P` a thread, which only the device reads and writes.
    fn table<G: CerGroup>(&self, k: &Kernels, threads: usize) -> Result<Buffer, ProveError> {
        let bytes = crate::alloc::bytes(&[threads.max(1), 8, core::mem::size_of::<G::X>()])?;
        let mut tabs = k.tabs[G::INDEX].lock().expect("no panic");
        tabs.retain(|t| t.length() >= bytes);
        match tabs.pop() {
            Some(tab) => Ok(tab),
            None => {
                drop(tabs);
                crate::alloc::shared(&self.device, bytes)
            }
        }
    }

    /// One sealed submission of a piece: `ks[i] * pts[i]` for `i < n` into `out`, in XYZZ,
    /// re-run whole when a command buffer is killed. A run of at most `wide` products goes
    /// through [`cuts`]' dispatches, a command buffer each and every thread in each, so a
    /// buffer holds about `per` products of work whatever its width, with a table of
    /// [`Kernels::tabs`] for `wide` threads where a run is cut: a device that only runs
    /// whole products is not handed the 100 MB. A dispatch below the top reads the sums it
    /// writes, which the top one writes from the points alone, so the attempt is still
    /// re-runnable from its start.
    fn products<G: CerGroup>(
        &self,
        k: &Kernels,
        s: &Scratch,
        n: usize,
        (per, wide): (usize, usize),
    ) -> Result<(), ProveError> {
        if n == 0 {
            return Ok(());
        }
        let tab = match cuts::<G>(wide.min(n), per).len() {
            1 => None,
            _ => Some(self.table::<G>(k, wide)?),
        };
        let ran = self.submit::<G>(k, s, tab.as_ref(), n, (per, wide));
        if let Some(tab) = tab {
            k.tabs[G::INDEX].lock().expect("no panic").push(tab);
        }
        ran
    }

    /// [`Self::products`]' submission; a whole product touches no table, so without one
    /// the kernel is handed its output in that place.
    fn submit<G: CerGroup>(
        &self,
        k: &Kernels,
        s: &Scratch,
        tab: Option<&Buffer>,
        n: usize,
        (per, wide): (usize, usize),
    ) -> Result<(), ProveError> {
        autoreleasepool(|_| {
            crate::cb::with_retry(&self.queue, |queue| {
                let mut sub = Submit::new(queue, &k.seal);
                let mut first = 0;
                while first < n {
                    let len = wide.min(n - first);
                    for (hi, lo) in cuts::<G>(len, per) {
                        let enc = sub.enc("bls ceremony products");
                        enc.setComputePipelineState(&k.mul[G::INDEX]);
                        mtl::set_buffer(&enc, 0, &s.pts, 0);
                        mtl::set_buffer(&enc, 1, &s.ks, 0);
                        mtl::set_buffer(&enc, 2, &s.out, 0);
                        let p = CerParams {
                            n: len as u32,
                            first: first as u32,
                            hi: hi as u32,
                            lo: lo as u32,
                            ..CerParams::default()
                        };
                        set_params(&enc, 3, &p);
                        mtl::set_buffer(&enc, 4, &k.consts, 0);
                        mtl::set_buffer(&enc, 5, tab.unwrap_or(&s.out), 0);
                        #[cfg(test)]
                        let len = tests::short(len);
                        crate::enc::dispatch_1d(&enc, &k.mul[G::INDEX], len, 64);
                        sub.cut();
                    }
                    first += len;
                }
                sub.finish()
            })
        })
    }

    /// `scalars[i] * points[i]` for every `i`, all on the device, affine. Every point must
    /// be in the prime-order subgroup.
    #[cfg(test)]
    pub(crate) fn mul<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
        scalars: &[Fr],
    ) -> Result<Vec<ark_ec::short_weierstrass::Affine<G>>, ProveError> {
        let ends: Vec<usize> = (1..=points.len()).collect();
        self.mul_sums_with(points, scalars, &ends, Share::Fixed(0))
    }

    /// `P_i *= first * inc^i` in place, affine. Every point must be in the prime-order
    /// subgroup.
    pub(crate) fn apply_key<G: CerGroup>(
        &self,
        points: &mut [ark_ec::short_weierstrass::Affine<G>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), ProveError> {
        let share = Share::of::<G>(G::SCALE_CPU_SHARE);
        for (s, slab) in points.chunks_mut(SLAB).enumerate() {
            let start = first * inc.pow([(s * SLAB) as u64]);
            let scalars = geometric(start, inc, slab.len());
            // A sum a point.
            let ends: Vec<usize> = (1..=slab.len()).collect();
            let scaled = self.mul_sums_with::<G>(slab, &scalars, &ends, share)?;
            slab.copy_from_slice(&scaled);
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
        let per = budget::<G>();
        self.lagrange_with(points, (per, per * PIECE_BUDGETS))
    }

    /// [`Self::lagrange`] with a command buffer of `per` products of work and a piece of
    /// `wide` butterflies at most. A pass goes a piece at a time, a piece's products cut
    /// in time as [`Self::products`] cuts them: every butterfly of the piece in each
    /// dispatch for a run of windows, a command buffer a dispatch, the sum so far in the
    /// pass's output between two and the tables in one of [`Kernels::tabs`]. The scaled
    /// pass runs its two products one after the other, `s lo` first. A pass is an attempt:
    /// the top dispatch of a product reads the pass's input alone. The readback is held to
    /// [`sums_to`], and the transform run once more from `points` when it fails.
    fn lagrange_with<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
        (per, wide): (usize, usize),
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
        let butterflies = n / 2;
        let wide = wide.clamp(1, butterflies);
        let tab = match cuts::<G>(wide, per).len() {
            1 => None,
            _ => Some(self.table::<G>(k, wide)?),
        };
        // One attempt at the transform from `points`: the input packed, the passes, and the
        // last pass's output read back and held to the transform's checksum.
        let run = || {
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
            (1..=bits).try_for_each(|e| {
                let (src, dst) = (&bufs[(e as usize - 1) % 2], &bufs[e as usize % 2]);
                let half = 1usize << (e - 1);
                let scaled = e == bits;
                // A scaled butterfly is two products: `s lo` first, then `w hi` onto it.
                let sides: &[u32] = if scaled { &[1, 0] } else { &[0] };
                autoreleasepool(|_| {
                    crate::cb::with_retry(&self.queue, |queue| {
                        let mut sub = Submit::new(queue, &k.seal);
                        let mut first = 0;
                        while first < butterflies {
                            let len = wide.min(butterflies - first);
                            for &side in sides {
                                // The first pass multiplies nothing: one dispatch writes it.
                                let whole = [(G::WINDOWS, 0)];
                                let runs = match e {
                                    1 if !scaled => whole.to_vec(),
                                    _ => cuts::<G>(len, per),
                                };
                                for (hi, lo) in runs {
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
                                        hi: hi as u32,
                                        lo: lo as u32,
                                        side,
                                    };
                                    set_params(&enc, 3, &p);
                                    mtl::set_buffer(&enc, 4, &k.consts, 0);
                                    mtl::set_buffer(&enc, 5, tab.as_ref().unwrap_or(dst), 0);
                                    crate::enc::dispatch_1d(&enc, &k.pass[G::INDEX], len, 64);
                                    sub.cut();
                                }
                            }
                            first += len;
                        }
                        sub.finish()
                    })
                })
            })?;
            let last = &bufs[bits as usize % 2];
            let size = core::mem::size_of::<G::X>();
            crate::cb::stored(last);
            crate::cb::stored_zero(last, size, size);
            // SAFETY: `n` points written by the last completed pass.
            let got =
                unsafe { core::slice::from_raw_parts(last.contents().as_ptr() as *const G::X, n) };
            let raw: Vec<Xyzz<G::F>> = got.par_iter().map(G::unpack_x).collect();
            let lost = !sums_to::<G>(&raw, &points[0]);
            Ok::<_, ProveError>((raw, lost))
        };
        // A readback off the checksum is run once more.
        let ran = match run() {
            Ok((_, true)) => run(),
            r => r,
        };
        if let Some(tab) = tab {
            k.tabs[G::INDEX].lock().expect("no panic").push(tab);
        }
        let raw = match ran? {
            (_, true) => {
                return Err(ProveError::Device {
                    backend: NAME,
                    reason: "ceremony group fft readback: the outputs do not sum to the \
                             first input"
                        .into(),
                })
            }
            (raw, false) => raw,
        };
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            eprintln!(
                "[bls-metal ceremony] group fft 2^{bits} of {} bytes a point in {:.1} ms",
                core::mem::size_of::<G::X>(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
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
                    tuning: super::msm::tuning_from_env(),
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
            let plan = Plan::with(gpu.tuning, b.len(), 0, bits);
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
                    sub.finish()?;
                    combine::<G>(&plan, &ps, 0, 0)
                })
            });
            ps.give(&gpu.pool);
            total.add_assign(&r?);
        }
        Ok(total)
    }

    /// `out[i] = sum_t scalars[t] * points[t]` over `ends`' ranges.
    pub(crate) fn mul_sums<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<ark_ec::short_weierstrass::Affine<G>>, ProveError> {
        self.mul_sums_with(points, scalars, ends, Share::of::<G>(G::SUMS_CPU_SHARE))
    }

    /// [`Self::mul_sums`] with the two sides' shares as `share` says: the CPU's ladders on
    /// the pool, a run of sums a task, beside [`WORKERS`] threads of the host pool that each
    /// take a piece, pack it, submit it and wait, so the device has one's piece to run while
    /// the other packs, and leave its sums to the pool's other threads. The device's are the
    /// products, summed on the host.
    pub(crate) fn mul_sums_with<G: CerGroup>(
        &self,
        points: &[ark_ec::short_weierstrass::Affine<G>],
        scalars: &[Fr],
        ends: &[usize],
        share: Share,
    ) -> Result<Vec<ark_ec::short_weierstrass::Affine<G>>, ProveError> {
        if points.len() != scalars.len() || ends.last().map_or(0, |&e| e) != points.len() {
            return Err(bad(format!(
                "{} points, {} scalars and sums of {} terms",
                points.len(),
                scalars.len(),
                ends.last().map_or(0, |&e| e)
            )));
        }
        let t0 = std::time::Instant::now();
        let now = || t0.elapsed().as_micros() as u64;
        let per = budget::<G>();
        let piece = per * PIECE_BUDGETS;
        let cap = piece.min(points.len());
        let threads = rayon::current_num_threads();
        let queue = Mutex::new(Sides::new(ends, share, (per, piece), (threads, WORKERS)));
        let last = Last::default();
        // The sums of each run and piece, by its first sum.
        let done = Mutex::new(Vec::new());
        let failed: Mutex<Option<ProveError>> = Mutex::new(None);
        let fail = |e: ProveError| {
            failed.lock().expect("no panic").get_or_insert(e);
        };
        // Scratch between pieces: a worker's next one, once a readback is through it.
        let free: Mutex<Vec<Scratch>> = Mutex::new(Vec::new());
        // Not `kernels`: the first call's compile is the workers', beside the CPU.
        if let Some(Ok(k)) = self.kernels.get() {
            let mut idle = k.idle[G::INDEX].lock().expect("no panic");
            idle.retain(|s| s.cap >= cap);
            free.lock().expect("no panic").append(&mut idle);
        }
        let terms = |run: &Range<usize>| start_of(ends, run.start)..start_of(ends, run.end);
        let cpu_sums = |run: Range<usize>| {
            let at = terms(&run);
            let local: Vec<usize> = ends[run.clone()].iter().map(|e| e - at.start).collect();
            match cpu_mul_sums("mul_sums", &points[at.clone()], &scalars[at], &local) {
                Ok(sums) => done.lock().expect("no panic").push((run.start, sums)),
                Err(e) => fail(bad(e.to_string())),
            }
        };

        let on_cpu = || {
            (0..threads).into_par_iter().for_each(|_| {
                while failed.lock().expect("no panic").is_none() {
                    let got = queue.lock().expect("no panic").front();
                    let Some(run) = got else { break };
                    let (n, took) = (terms(&run).len(), now());
                    cpu_sums(run);
                    let took = now() - took;
                    (queue.lock().expect("no panic")).cpu_finished(n, took);
                    last.cpu.fetch_max(now(), Ordering::Relaxed);
                }
            });
        };
        let on_device = || {
            self.host.scope(|scope| {
                for _ in 0..WORKERS {
                    scope.spawn(|scope| {
                        while failed.lock().expect("no panic").is_none() {
                            let got = queue.lock().expect("no panic").back();
                            let Some(run) = got else { break };
                            let at = terms(&run);
                            let n = at.len();
                            let made = self.kernels().and_then(|k| {
                                let mut free = free.lock().expect("no panic");
                                let s = free.pop_if(|s| s.cap >= n);
                                drop(free);
                                Ok((k, s.map_or_else(|| self.scratch::<G>(cap.max(n)), Ok)?))
                            });
                            let (k, s) = match made {
                                Ok(m) => m,
                                Err(e) => return fail(e),
                            };
                            let (pts, ks) = (&points[at.clone()], &scalars[at.clone()]);
                            let ran = self.piece::<G>(k, &s, pts, ks, (per, cap));
                            (queue.lock().expect("no panic")).dev_finished(n, now());
                            last.device.fetch_max(now(), Ordering::Relaxed);
                            let (free, done, fail, last) = (&free, &done, &fail, &last);
                            scope.spawn(move |_| {
                                match ran {
                                    Ok(()) => {
                                        let sums = sums_of::<G>(&s, &ends[run.clone()], at.start);
                                        done.lock().expect("no panic").push((run.start, sums));
                                    }
                                    Err(e) => fail(e),
                                }
                                free.lock().expect("no panic").push(s);
                                last.read.fetch_max(now(), Ordering::Relaxed);
                            });
                        }
                    });
                }
            })
        };
        rayon::join(on_cpu, on_device);
        if let Some(Ok(k)) = self.kernels.get() {
            let mut idle = k.idle[G::INDEX].lock().expect("no panic");
            idle.append(&mut free.into_inner().expect("no panic"));
        }
        let q = queue.into_inner().expect("no panic");
        if failed.lock().expect("no panic").is_none() && q.lo < q.hi {
            debug_assert!(false, "sums {}..{} left by both sides", q.lo, q.hi);
            cpu_sums(q.lo..q.hi);
        }
        if let Some(e) = failed.into_inner().expect("no panic") {
            return Err(e);
        }
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            eprintln!(
                "[bls-metal ceremony] {} products ({} sums, {} on the cpu) of {} bytes a point in {:.1} ms (the cpu's last batch at {:.1}, the device's last buffer at {:.1}, the last readback at {:.1})",
                points.len(),
                ends.len(),
                q.cpu_done,
                core::mem::size_of::<G::X>(),
                t0.elapsed().as_secs_f64() * 1e3,
                last.cpu.load(Ordering::Relaxed) as f64 / 1e3,
                last.device.load(Ordering::Relaxed) as f64 / 1e3,
                last.read.load(Ordering::Relaxed) as f64 / 1e3,
            );
        }
        let mut done = done.into_inner().expect("no panic");
        done.sort_unstable_by_key(|d| d.0);
        Ok(done.into_iter().flat_map(|d| d.1).collect())
    }

    /// One piece of [`Self::mul_sums_with`]: `ks[i] * pts[i]` into `s`, refused when the
    /// readback lost a product and run once more first. The output is zeroed before each
    /// run, so a product the kernel never stored reads back as the identity, which
    /// [`products_lost`] sees, and not as an earlier piece's product, which it cannot.
    fn piece<G: CerGroup>(
        &self,
        k: &Kernels,
        s: &Scratch,
        pts: &[ark_ec::short_weierstrass::Affine<G>],
        ks: &[Fr],
        (per, cap): (usize, usize),
    ) -> Result<(), ProveError> {
        let n = pts.len();
        fill(&s.pts, pts, G::pack_affine);
        fill(&s.ks, ks, Split::of::<G>);
        let read = || {
            clear::<G::X>(&s.out, n);
            self.products::<G>(k, s, n, (per, cap))
                .map(|()| products_lost::<G>(s, pts, ks))
        };
        match read() {
            Ok(true) => read(),
            r => r,
        }
        .and_then(|lost| match lost {
            true => Err(ProveError::Device {
                backend: NAME,
                reason: "ceremony products readback: a product of a point and a nonzero \
                         scalar is the identity"
                    .into(),
            }),
            false => Ok(()),
        })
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
        fill(&buf, items, pack);
        Ok(buf)
    }
}

/// `items` packed by `pack` into the front of `buf`, in parallel.
fn fill<T: Sync, P: Send>(buf: &Buffer, items: &[T], pack: impl Fn(&T) -> P + Sync) {
    debug_assert!(buf.length() >= items.len() * core::mem::size_of::<P>());
    // SAFETY: room for `items.len()` values of `P` (the callers size the buffer by the
    // piece), and no command buffer that reads or writes it is in flight.
    let dst =
        unsafe { core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut P, items.len()) };
    dst.par_iter_mut()
        .zip(items.par_iter())
        .for_each(|(d, s)| *d = pack(s));
}

/// Whether a group FFT block's outputs `out`, `(1/n) sum_k P_k w^(-jk)` for each `j`, sum
/// to its first input `P_0`, as they do since `sum_j w^(-jk)` is `n` at `k = 0` and zero
/// elsewhere. `n` additions on the host that see every output: an output the device left
/// as the identity, or as an earlier pass's point, or with a wrong word, moves the sum.
fn sums_to<G: CerGroup>(out: &[Xyzz<G::F>], first: &ark_ec::short_weierstrass::Affine<G>) -> bool {
    let sum = out
        .par_iter()
        .fold(
            || Xyzz::<G::F>::ZERO,
            |mut acc, p| {
                acc.add_assign(p);
                acc
            },
        )
        .reduce(
            || Xyzz::<G::F>::ZERO,
            |mut a, b| {
                a.add_assign(&b);
                a
            },
        );
    to_affine::<G>(&[sum])[0] == *first
}

/// The first `n` values of `P` in `buf` zeroed, in parallel.
fn clear<P>(buf: &Buffer, n: usize) {
    let bytes = n * core::mem::size_of::<P>();
    debug_assert!(buf.length() >= bytes);
    // SAFETY: room for `n` values of `P`, and no command buffer that reads or writes it is
    // in flight.
    let dst = unsafe { core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut u8, bytes) };
    dst.par_chunks_mut(1 << 16).for_each(|c| c.fill(0));
}

/// A piece's three buffers, one piece's after another's.
struct Scratch {
    pts: Buffer,
    ks: Buffer,
    out: Buffer,
    /// Products it has room for.
    cap: usize,
}

/// The dispatches of `n` products cut in time, each the windows `lo..hi` of all of them,
/// from the top down: as many windows a dispatch as keep it at `per` products of work and
/// at most [`CerGroup::CUT_WINDOWS`], then spread evenly. One dispatch is the whole product.
fn cuts<G: CerGroup>(n: usize, per: usize) -> Vec<(usize, usize)> {
    let most = (G::WINDOWS * per / n.max(1)).clamp(1, G::CUT_WINDOWS);
    let parts = G::WINDOWS.div_ceil(most);
    let mut hi = G::WINDOWS;
    (0..parts)
        .map(|i| {
            let lo = hi - (G::WINDOWS / parts + usize::from(i < G::WINDOWS % parts));
            (core::mem::replace(&mut hi, lo), lo)
        })
        .collect()
}

/// A read piece's products summed over `ends`' ranges, the first from term `base`, which is
/// the piece's first: affine.
fn sums_of<G: CerGroup>(
    s: &Scratch,
    ends: &[usize],
    base: usize,
) -> Vec<ark_ec::short_weierstrass::Affine<G>> {
    let n = ends.last().map_or(0, |&e| e - base);
    // SAFETY: `n` points written by the completed submission.
    let got = unsafe { core::slice::from_raw_parts(s.out.contents().as_ptr() as *const G::X, n) };
    let sums: Vec<Xyzz<G::F>> = (0..ends.len())
        .into_par_iter()
        .map(|i| {
            let lo = if i == 0 { 0 } else { ends[i - 1] - base };
            let mut acc = Xyzz::<G::F>::ZERO;
            for p in &got[lo..ends[i] - base] {
                acc.add_assign(&G::unpack_x(p));
            }
            acc
        })
        .collect();
    to_affine::<G>(&sums)
}

/// Whether a piece's readback holds the identity for a product whose point is not the
/// identity and whose scalar is not zero: a store the kernel never made, in scratch that
/// was zero or held an earlier piece's identity.
fn products_lost<G: CerGroup>(
    s: &Scratch,
    points: &[ark_ec::short_weierstrass::Affine<G>],
    scalars: &[Fr],
) -> bool {
    // SAFETY: `points.len()` points written by the completed submission.
    let got = unsafe {
        core::slice::from_raw_parts(s.out.contents().as_ptr() as *const G::X, points.len())
    };
    got.par_iter()
        .zip(points)
        .zip(scalars)
        .any(|((g, p), k)| G::unpack_x(g).is_zero() && !p.infinity && !k.is_zero())
}

/// The term sum `i` starts at.
fn start_of(ends: &[usize], i: usize) -> usize {
    if i == 0 {
        0
    } else {
        ends[i - 1]
    }
}

/// When each side of a call was last done with something, microseconds into the call:
/// what `G16_BLS_METAL_PROFILE` prints beside the call's time.
#[derive(Default)]
struct Last {
    cpu: AtomicU64,
    device: AtomicU64,
    read: AtomicU64,
}

/// How a call's terms go to the two sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Share {
    /// The CPU's ladders take the sums from the front and the device's from the back
    /// until they meet, each its part by the rates of the call so far, from this permille
    /// to the CPU before either has finished anything.
    Measured(usize),
    /// This permille to the CPU, from the front, whatever the rates.
    Fixed(usize),
}

impl Share {
    /// [`Share::Fixed`] at [`CerGroup::SHARE_VAR`] when it is set, measured from `first`
    /// otherwise.
    fn of<G: CerGroup>(first: usize) -> Self {
        match std::env::var(G::SHARE_VAR)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(s) => Share::Fixed(s.min(1000)),
            None => Share::Measured(first),
        }
    }
}

/// A call's sums nobody has taken yet, and what the two sides have finished of it, in
/// terms: the secret key scale's `Queue` over sums, a side taking whole ones.
///
/// With the shares measured, every term left is one side's to take at any moment: the
/// device's are what leaves both sides done together at the rates so far, in whole
/// command buffers, and the CPU's the rest. A side whose part is empty leaves, and the
/// last one there takes whatever is left, so the sums run out whatever the rates do.
struct Sides<'a> {
    ends: &'a [usize],
    /// The sums nobody has taken, `lo..hi`.
    lo: usize,
    hi: usize,
    /// Under [`Share::Fixed`], the sum the CPU stops at and the device starts from.
    fixed: Option<usize>,
    /// The CPU's permille until both sides have finished something.
    first: usize,
    /// Products a command buffer holds whole, the most a piece is, and the pieces taken.
    per: usize,
    piece: usize,
    pieces: usize,
    /// Threads of each side still taking sums.
    cpu_live: usize,
    dev_live: usize,
    /// Terms each side has taken and not finished.
    cpu_flight: usize,
    dev_flight: usize,
    cpu_done: usize,
    dev_done: usize,
    /// Microseconds the CPU's threads spent on `cpu_done`, summed, and how far into the
    /// call the device finished `dev_done`.
    cpu_micros: u64,
    dev_micros: u64,
    /// Threads of the CPU's at the start.
    threads: usize,
}

impl<'a> Sides<'a> {
    /// The sums of `ends` for `cpu_live` threads of the CPU's and `dev_live` of the
    /// device's, which takes pieces of at most `piece` products in command buffers of `per`.
    fn new(
        ends: &'a [usize],
        share: Share,
        (per, piece): (usize, usize),
        (cpu_live, dev_live): (usize, usize),
    ) -> Self {
        let n = ends.last().map_or(0, |&e| e);
        let (fixed, first) = match share {
            Share::Measured(first) => (None, first.min(1000)),
            // The CPU takes the sums ending before its share of the terms.
            Share::Fixed(s) => (Some(ends.partition_point(|&e| e <= n * s / 1000)), s),
        };
        Sides {
            ends,
            lo: 0,
            hi: ends.len(),
            fixed,
            first,
            per,
            piece,
            pieces: 0,
            cpu_live,
            dev_live,
            cpu_flight: 0,
            dev_flight: 0,
            cpu_done: 0,
            dev_done: 0,
            cpu_micros: 0,
            dev_micros: 0,
            threads: cpu_live,
        }
    }

    /// Terms of the sums `run`.
    fn terms(&self, run: Range<usize>) -> usize {
        start_of(self.ends, run.end) - start_of(self.ends, run.start)
    }

    /// The CPU's part of the two sides' rate, as a fraction: its threads' terms a second
    /// over those and the device's, by the clock of what each has finished of this call,
    /// and `first` until both have finished something. Counts would not do: a side's
    /// first terms are done long after it took them.
    fn cpu_rate(&self) -> (usize, usize) {
        if self.cpu_done == 0 || self.dev_done == 0 {
            return (self.first, 1000);
        }
        // Terms a second, in units that keep the products below in a u128.
        let cpu = self.cpu_done as u128 * self.threads as u128 * self.dev_micros as u128;
        let dev = self.dev_done as u128 * self.cpu_micros as u128;
        let unit = ((cpu + dev) >> 20).max(1);
        ((cpu / unit) as usize, ((cpu + dev) / unit) as usize)
    }

    /// How many of the terms left are the device's, from the back.
    fn device_part(&self) -> usize {
        let room = self.terms(self.lo..self.hi);
        if let Some(cut) = self.fixed {
            return self.terms(cut.clamp(self.lo, self.hi)..self.hi);
        }
        if self.cpu_live == 0 || self.dev_live == 0 {
            return if self.dev_live == 0 { 0 } else { room };
        }
        // What leaves both sides done together: the device has its unfinished pieces
        // ahead of these terms, the CPU its runs in flight, counted whole, since a term
        // too many on the CPU costs several times one too many on the device.
        let (cpu, all) = self.cpu_rate();
        let left = room + self.cpu_flight;
        let fair = ((left * (all - cpu)).saturating_sub(self.dev_flight * cpu) / all).min(room);
        // In whole buffers, since a buffer's time is a thread's however few its threads:
        // one more for the odd terms when the device is through it before the CPU would
        // be through them.
        let odd = usize::from((fair % self.per) * all > self.per * cpu);
        ((fair / self.per + odd) * self.per).min(room)
    }

    /// The CPU's next run of sums, from the front, or nothing when its part is empty,
    /// which is this thread's leave to go: [`CPU_TASK`] terms while a thread has four
    /// times that many of its own left to do, fewer after, so the runs in flight end
    /// before the device's last piece does. Sums of no terms left over are the CPU's.
    fn front(&mut self) -> Option<Range<usize>> {
        let left = self.terms(self.lo..self.hi);
        let room = left - self.device_part();
        if self.lo == self.hi || (room == 0 && left != 0) {
            self.cpu_live -= 1;
            return None;
        }
        let mine = if self.fixed.is_none() {
            let (cpu, all) = self.cpu_rate();
            (left + self.dev_flight) * cpu / all
        } else {
            room
        };
        let len = (mine / (4 * self.threads.max(1)))
            .clamp(CPU_MIN, CPU_TASK)
            .min(room);
        let base = start_of(self.ends, self.lo);
        let whole = self.ends[self.lo..self.hi].partition_point(|&e| e - base <= len);
        let run = self.lo..self.lo + whole.max(1);
        self.lo = run.end;
        self.cpu_flight += self.terms(run.clone());
        Some(run)
    }

    /// The device's next piece, from the back, or nothing when its part is empty, which
    /// is this thread's leave to go: in whole buffers, at most half of its part until the
    /// call has rates of its own, so that what it takes is not the whole of a wrong guess,
    /// and all of it after, since a piece runs the faster the wider it is; and a call's
    /// first piece two buffers and its second eight, so that the device is not idle for
    /// as long as the whole of a piece takes to pack.
    fn back(&mut self) -> Option<Range<usize>> {
        let part = self.device_part();
        let halves = if self.cpu_done > 0 && self.dev_done > 0 {
            1
        } else {
            2
        };
        let want = (part.div_ceil(halves * self.per) * self.per)
            .min(self.piece)
            .min(self.per << (2 * self.pieces + 1).min(16))
            .min(part);
        if want == 0 {
            // Sums of no terms the CPU left behind.
            if self.cpu_live == 0 && self.lo < self.hi {
                let run = self.lo..self.hi;
                self.hi = self.lo;
                return Some(run);
            }
            self.dev_live -= 1;
            return None;
        }
        let stop = start_of(self.ends, self.hi) - want;
        let mut from = if start_of(self.ends, self.lo) >= stop {
            self.lo
        } else {
            self.lo + self.ends[self.lo..self.hi].partition_point(|&e| e < stop) + 1
        };
        // A sum longer than the piece goes whole.
        from = from.min(self.hi - 1);
        while from > self.lo && self.terms(from..self.hi) == 0 {
            from -= 1;
        }
        let run = from..self.hi;
        self.hi = from;
        self.pieces += 1;
        self.dev_flight += self.terms(run.clone());
        Some(run)
    }

    /// A run of the CPU's is done, `micros` after its thread took it.
    fn cpu_finished(&mut self, n: usize, micros: u64) {
        self.cpu_flight -= n;
        self.cpu_done += n;
        self.cpu_micros += micros.max(1);
    }

    /// A piece of the device's is, `micros` into the call.
    fn dev_finished(&mut self, n: usize, micros: u64) {
        self.dev_flight -= n;
        self.dev_done += n;
        self.dev_micros = micros.max(1);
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
    /// The CPU's group FFT against this one's on the M2 Max, a butterfly of a 2^18 G1
    /// block and of a 2^17 G2 one: 3.88 us against 1.66, and 5.54 against 6.10.
    fn cpu_rate_g1(&self) -> usize {
        env_parse::<usize>("G16_BLS_METAL_FFT_CPU_RATE_G1").unwrap_or(430)
    }
    fn cpu_rate_g2(&self) -> usize {
        env_parse::<usize>("G16_BLS_METAL_FFT_CPU_RATE_G2").unwrap_or(1100)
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

/// Most terms a run of the CPU's ladders takes beside the device, the batch they share an
/// inversion across.
const CPU_TASK: usize = 1024;

/// The fewest, at a call's end, where a run is sized to be done before the device is.
const CPU_MIN: usize = 64;

/// Command buffers' worth of products a piece of the device's is at most, what a worker
/// submits at a time: 2^16 G1 products and 2^15 G2 ones, which the device runs in 1.65 and
/// 6.1 us each cut in time ([`cuts`]) where a buffer of whole ones is 2.2 and 11.4 (the
/// `cut_widths` test). Twice that is 1.61 and 5.5, for tables of 200 MB.
const PIECE_BUDGETS: usize = 8;

/// Threads that each keep a piece on the device.
const WORKERS: usize = 2;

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
        let got = e.mul(&p1, &k1).unwrap();
        let want: Vec<G1Affine> = p1
            .iter()
            .zip(&k1)
            .map(|(p, k)| (G1Projective::from(*p) * k).into_affine())
            .collect();
        assert_eq!(got, want);
        let p2 = points::<g2::Config>(700);
        let k2 = scalars(700, 2);
        let got = e.mul(&p2, &k2).unwrap();
        let want: Vec<G2Affine> = p2
            .iter()
            .zip(&k2)
            .map(|(p, k)| (G2Projective::from(*p) * k).into_affine())
            .collect();
        assert_eq!(got, want);
    }

    thread_local! {
        /// Dispatches of [`BlsMetalCeremony::submit`] still to be encoded one thread short
        /// on this thread, the last product of each never stored and the token intact.
        static SHORT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// `len`, or one less while [`SHORT`] has dispatches left.
    pub(super) fn short(len: usize) -> usize {
        match SHORT.get() {
            0 => len,
            left => {
                SHORT.set(left - 1);
                len - 1
            }
        }
    }

    /// A piece the device runs short, its last product never stored, into scratch that
    /// holds an earlier piece's products: run once more to the right products, and refused
    /// when every run is short.
    #[test]
    fn a_short_piece_over_an_earlier_one_is_run_again() {
        let Some(e) = engine() else { return };
        // The last scalar is one of `scalars`' seeded ones, so the two pieces differ there.
        let n = 103;
        let k = e.kernels().unwrap();
        let s = e.scratch::<g1::Config>(n).unwrap();
        let pts = points::<g1::Config>(n);
        let (a, b) = (scalars(n, 4), scalars(n, 5));
        assert_ne!(a[n - 1], b[n - 1]);
        let per = budget::<g1::Config>();
        let dispatches = cuts::<g1::Config>(n, per).len() as u32;
        e.piece::<g1::Config>(k, &s, &pts, &a, (per, n)).unwrap();
        SHORT.set(dispatches);
        e.piece::<g1::Config>(k, &s, &pts, &b, (per, n)).unwrap();
        assert_eq!(SHORT.get(), 0, "the short dispatches were not reached");
        let want: Vec<G1Affine> = pts
            .iter()
            .zip(&b)
            .map(|(p, k)| (G1Projective::from(*p) * k).into_affine())
            .collect();
        let ends: Vec<usize> = (1..=n).collect();
        assert_eq!(sums_of::<g1::Config>(&s, &ends, 0), want);
        e.piece::<g1::Config>(k, &s, &pts, &a, (per, n)).unwrap();
        SHORT.set(2 * dispatches);
        let got = e.piece::<g1::Config>(k, &s, &pts, &b, (per, n));
        SHORT.set(0);
        assert!(matches!(got, Err(ProveError::Device { .. })), "{got:?}");
    }

    /// A transformed block read back with a wrong word, or with an output left as zeroed
    /// scratch, is run once more to the CPU's answer, and refused when every readback is.
    #[test]
    fn a_wrong_fft_readback_is_run_again() {
        use crate::cb::inject::{self, Fault};
        fn check<P: CerGroup>(e: &BlsMetalCeremony, bits: u32) {
            let p = points::<P>(1 << bits);
            let want = snarkrs_ceremony::bls::lagrange_evaluations(&p).unwrap();
            for fault in [Fault::WrongStore, Fault::ZeroStore] {
                inject::arm_with(Some((0, fault)), false);
                let got = e.lagrange(&p);
                assert!(inject::fired(), "{fault:?} never fired");
                assert_eq!(got.unwrap(), want, "2^{bits} {fault:?}");
                inject::arm_with(Some((0, fault)), true);
                let got = e.lagrange(&p);
                inject::arm(None);
                assert!(
                    matches!(got, Err(ProveError::Device { .. })),
                    "2^{bits} {fault:?}: {got:?}"
                );
                assert_eq!(e.lagrange(&p).unwrap(), want, "2^{bits} after {fault:?}");
            }
        }
        let Some(e) = engine() else { return };
        check::<g1::Config>(&e, 3);
        check::<g1::Config>(&e, 9);
        check::<g2::Config>(&e, 4);
    }

    /// A readback left as zeroed scratch loses every product of a point and a nonzero
    /// scalar, and a real one loses none, the identity products among them.
    #[test]
    fn an_unwritten_readback_loses_its_products() {
        let Some(e) = engine() else { return };
        let n = 100;
        let pts = points::<g1::Config>(n);
        let ks = scalars(n, 3);
        let s = e.scratch::<g1::Config>(n).unwrap();
        assert!(products_lost::<g1::Config>(&s, &pts, &ks));
        let mut lone = vec![G1Affine::identity(); n];
        lone[n - 2] = pts[n - 2];
        assert!(products_lost::<g1::Config>(&s, &lone, &ks));
        assert!(!products_lost::<g1::Config>(
            &s,
            &vec![G1Affine::identity(); n],
            &ks
        ));
        assert!(!products_lost::<g1::Config>(&s, &pts, &vec![Fr::zero(); n]));
        let k = e.kernels().unwrap();
        fill(&s.pts, &pts, g1::Config::pack_affine);
        fill(&s.ks, &ks, Split::of::<g1::Config>);
        e.products::<g1::Config>(k, &s, n, (budget::<g1::Config>(), n))
            .unwrap();
        assert!(!products_lost::<g1::Config>(&s, &pts, &ks));
    }

    /// Sums of 0 to 40 terms, the ends of `n` terms.
    fn ragged(n: usize, seed: u64) -> Vec<usize> {
        let (mut x, mut at, mut ends) = (seed, 0, vec![0, 0]);
        while at < n {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = match (x >> 33) % 16 {
                0 => 0,
                1 => 40,
                l => l as usize,
            };
            at = (at + len).min(n);
            ends.push(at);
        }
        ends.extend([n, n]);
        ends
    }

    #[test]
    fn slot_sums_match_the_cpu_at_every_share() {
        let Some(e) = engine() else { return };
        fn check<P: CerGroup>(e: &BlsMetalCeremony, n: usize, seed: u64) {
            let (p, k, ends) = (points::<P>(n), scalars(n, seed), ragged(n, seed));
            let want = cpu_mul_sums("mul_sums", &p, &k, &ends).unwrap();
            for share in [
                Share::Measured(500),
                Share::Measured(0),
                Share::Measured(1000),
                Share::Fixed(0),
                Share::Fixed(350),
                Share::Fixed(1000),
            ] {
                let got = e.mul_sums_with(&p, &k, &ends, share).unwrap();
                assert!(got == want, "{n} terms at {share:?}");
            }
        }
        // Several pieces on the device.
        check::<g1::Config>(&e, 40000, 3);
        check::<g2::Config>(&e, 10000, 4);
        check::<g1::Config>(&e, 1, 5);
        check::<g1::Config>(&e, 0, 6);
    }

    /// A sum longer than the widest piece goes to the device whole, in runs of that width
    /// through one table.
    #[test]
    fn a_long_sum_matches_the_cpu() {
        let Some(e) = engine() else { return };
        fn check<P: CerGroup>(e: &BlsMetalCeremony, seed: u64) {
            let n = 2 * budget::<P>() * PIECE_BUDGETS + 777;
            let few = points::<P>(64);
            let p: Vec<_> = (0..n).map(|i| few[(7 * i + i / 64) % 64]).collect();
            let (k, ends) = (scalars(n, seed), [5, n - 3, n]);
            let want = cpu_mul_sums("mul_sums", &p, &k, &ends).unwrap();
            let got = e.mul_sums_with(&p, &k, &ends, Share::Fixed(0)).unwrap();
            assert!(got == want);
        }
        check::<g1::Config>(&e, 7);
        check::<g2::Config>(&e, 8);
    }

    /// A piece's dispatches take every window once, from the top down, a dispatch holds
    /// `per` products of work or a window, and a piece of `per` or fewer is one dispatch
    /// where the group allows a whole product.
    #[test]
    fn cuts_cover_every_window_once() {
        fn check<G: CerGroup>() {
            for per in [1, 100, 4096, 8192] {
                for n in [0, 1, per - 1, per, per + 1, 3 * per, 8 * per, 40 * per] {
                    let c = cuts::<G>(n, per);
                    let mut at = G::WINDOWS;
                    for &(hi, lo) in &c {
                        assert!(hi == at && lo < hi, "{n} of {per}: {c:?}");
                        let w = hi - lo;
                        assert!(w <= G::CUT_WINDOWS && (w == 1 || w * n <= G::WINDOWS * per));
                        at = lo;
                    }
                    assert_eq!(at, 0, "{n} of {per}: {c:?}");
                    let (most, least) = (c[0].0 - c[0].1, c[c.len() - 1].0 - c[c.len() - 1].1);
                    assert!(most - least <= 1);
                    if n <= per && G::CUT_WINDOWS == G::WINDOWS {
                        assert_eq!(c, [(G::WINDOWS, 0)]);
                    }
                }
            }
        }
        check::<g1::Config>();
        check::<g2::Config>();
        assert_eq!(
            cuts::<g2::Config>(1 << 14, 1 << 12),
            [(17, 13), (13, 9), (9, 6), (6, 3), (3, 0)]
        );
    }

    /// Whatever the clocks say and whoever asks next, every sum is one side's once, the
    /// device's from the back, and under a fixed share the cut is where it was put.
    #[test]
    fn sides_hand_out_every_sum_once() {
        for (n, per) in [(0, 64), (1, 64), (50, 64), (3000, 64), (20000, 512)] {
            let ends = ragged(n, n as u64 + 9);
            for share in [
                Share::Measured(0),
                Share::Measured(300),
                Share::Measured(1000),
                Share::Fixed(0),
                Share::Fixed(350),
                Share::Fixed(1000),
            ] {
                for seed in 0..8u64 {
                    let mut q = Sides::new(&ends, share, (per, 4 * per), (3, 2));
                    let cut = q.fixed;
                    let (mut x, mut clock) = (seed, 0u64);
                    let (mut cpu, mut dev): (Vec<Range<usize>>, Vec<Range<usize>>) =
                        (Vec::new(), Vec::new());
                    let (mut cpu_open, mut dev_open) = (Vec::new(), Vec::new());
                    while q.cpu_live + q.dev_live > 0
                        || !cpu_open.is_empty()
                        || !dev_open.is_empty()
                    {
                        x = x
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        clock += 1 + (x >> 40) % 5000;
                        match (x >> 33) % 4 {
                            0 if q.cpu_live > 0 && cpu_open.len() < 3 => {
                                if let Some(run) = q.front() {
                                    cpu_open.push(run);
                                }
                            }
                            1 if q.dev_live > 0 && dev_open.len() < 2 => {
                                if let Some(run) = q.back() {
                                    dev_open.push(run);
                                }
                            }
                            2 if !cpu_open.is_empty() => {
                                let run: Range<usize> = cpu_open.remove(0);
                                q.cpu_finished(q.terms(run.clone()), 1 + (x >> 20) % 9000);
                                cpu.push(run);
                            }
                            3 if !dev_open.is_empty() => {
                                let run: Range<usize> = dev_open.remove(0);
                                q.dev_finished(q.terms(run.clone()), clock);
                                dev.push(run);
                            }
                            _ => {}
                        }
                    }
                    assert_eq!(q.lo, q.hi, "{n} terms at {share:?}: sums left");
                    assert_eq!((q.cpu_flight, q.dev_flight), (0, 0));
                    assert_eq!(q.cpu_done + q.dev_done, n);
                    cpu.sort_by_key(|r| r.start);
                    dev.sort_by_key(|r| r.start);
                    let mut at = 0;
                    for run in cpu.iter().chain(&dev) {
                        assert_eq!(run.start, at, "{n} terms at {share:?}");
                        assert!(run.end > run.start);
                        at = run.end;
                    }
                    assert_eq!(at, ends.len());
                    if let Some(cut) = cut {
                        assert_eq!(q.dev_done, q.terms(cut..ends.len()), "{share:?}");
                    }
                }
            }
        }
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

    /// The passes cut in time: buffers of a few products, so that a pass is several
    /// pieces, a piece several dispatches of a window or a few, and the scaled pass its two
    /// products each cut, against the CPU's transform and the whole passes'.
    #[test]
    fn lagrange_cut_in_time_matches_the_ceremony_cpu() {
        fn check<P: CerGroup>(e: &BlsMetalCeremony, bits: &[u32]) {
            for &bits in bits {
                let mut p = points::<P>(1 << bits);
                // A point at infinity in each half, as tau's top block ends in one.
                p[0] = ark_ec::short_weierstrass::Affine::<P>::identity();
                let last = p.len() - 1;
                p[last] = ark_ec::short_weierstrass::Affine::<P>::identity();
                let want = snarkrs_ceremony::bls::lagrange_evaluations(&p).unwrap();
                let cuts = [
                    (1, 1),
                    (1, 8),
                    (3, 40),
                    (16, 128),
                    (64, 512),
                    (1 << 13, 1 << 16),
                ];
                // A buffer a butterfly is thousands of them on the larger blocks.
                for cut in cuts.into_iter().skip(if bits > 5 { 2 } else { 0 }) {
                    assert_eq!(
                        e.lagrange_with(&p, cut).unwrap(),
                        want,
                        "2^{bits} at {cut:?}"
                    );
                }
            }
        }
        let Some(e) = engine() else { return };
        check::<g1::Config>(&e, &[1, 2, 5, 9]);
        check::<g2::Config>(&e, &[1, 3, 8]);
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
        let log = env_parse::<usize>("G16_BLS_CER_BENCH_LOG").unwrap_or(17);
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

    /// The device's products by width and by cut, no host work in the clock: GPU ms of a
    /// piece of 2^`G16_BLS_CER_BENCH_LOG` and fewer threads (default 16, down to 2^10)
    /// whole and cut into dispatches of
    /// 1, 2, 3, 4, 6, 9 and 17 windows, where a buffer is expected under 45 ms, every scalar
    /// full width. `G16_BLS_CER_BENCH_G1=1`
    /// for G1. Timing only.
    #[test]
    #[ignore]
    fn cut_widths() {
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};
        let Some(e) = engine() else { return };
        fn run<G: CerGroup>(e: &BlsMetalCeremony)
        where
            ark_ec::short_weierstrass::Projective<G>: PrimeGroup<ScalarField = Fr>,
        {
            let k = e.kernels().unwrap();
            let max = env_parse::<usize>("G16_BLS_CER_BENCH_LOG").unwrap_or(16);
            let n_max = 1usize << max;
            let base = points::<G>(1024);
            let pts: Vec<_> = (0..n_max).map(|i| base[(i + 6) % 1024]).collect();
            let ks: Vec<Fr> = (0..n_max as u64)
                .map(|i| Fr::from(i + 3).pow([5]) + Fr::from(7u64).pow([i + 300]))
                .collect();
            let (s, whole) = (
                e.scratch::<G>(n_max).unwrap(),
                e.scratch::<G>(n_max).unwrap(),
            );
            fill(&s.pts, &pts, G::pack_affine);
            fill(&s.ks, &ks, Split::of::<G>);
            let tab = e.table::<G>(k, n_max).unwrap();
            // One command buffer of one dispatch: its GPU ms.
            let one = |dst: &Buffer, n: usize, (hi, lo): (usize, usize)| -> f64 {
                autoreleasepool(|_| {
                    let q = e.queue.get();
                    let cb = crate::cb::command_buffer(&q);
                    let enc = mtl::encoder(&cb);
                    enc.setComputePipelineState(&k.mul[G::INDEX]);
                    mtl::set_buffer(&enc, 0, &s.pts, 0);
                    mtl::set_buffer(&enc, 1, &s.ks, 0);
                    mtl::set_buffer(&enc, 2, dst, 0);
                    let p = CerParams {
                        n: n as u32,
                        hi: hi as u32,
                        lo: lo as u32,
                        ..CerParams::default()
                    };
                    set_params(&enc, 3, &p);
                    mtl::set_buffer(&enc, 4, &k.consts, 0);
                    mtl::set_buffer(&enc, 5, &tab, 0);
                    crate::enc::dispatch_1d(&enc, &k.mul[G::INDEX], n, 64);
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3
                })
            };
            let read = |b: &Buffer, n: usize| -> Vec<Xyzz<G::F>> {
                // SAFETY: `n` points written by the completed buffers.
                let got =
                    unsafe { core::slice::from_raw_parts(b.contents().as_ptr() as *const G::X, n) };
                got.iter().map(G::unpack_x).collect()
            };
            // A product's GPU us on a full device, a guess that keeps a buffer short.
            let unit = if G::WINDOWS == 17 { 8.0 } else { 2.2 };
            for log in 10..=max {
                let n = 1usize << log;
                let fits = |w: usize| n as f64 * unit * w as f64 / G::WINDOWS as f64 <= 4.5e4;
                let want = fits(G::WINDOWS).then(|| {
                    let mut t: Vec<f64> = (0..3)
                        .map(|_| one(&whole.out, n, (G::WINDOWS, 0)))
                        .collect();
                    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    eprintln!(
                        "2^{log} whole: {:.2} ms, {:.3} us a product",
                        t[1],
                        t[1] * 1e3 / n as f64
                    );
                    to_affine::<G>(&read(&whole.out, n))
                });
                for w in [1, 2, 3, 4, 6, 9, 17] {
                    if w >= G::WINDOWS || !fits(w) {
                        continue;
                    }
                    let mut runs: Vec<(f64, f64)> = (0..3)
                        .map(|_| {
                            let (mut sum, mut longest, mut hi) = (0.0, 0f64, G::WINDOWS);
                            while hi > 0 {
                                let lo = hi.saturating_sub(w);
                                let t = one(&s.out, n, (hi, lo));
                                (sum, longest, hi) = (sum + t, longest.max(t), lo);
                            }
                            (sum, longest)
                        })
                        .collect();
                    runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let (sum, longest) = runs[1];
                    eprintln!(
                        "2^{log} in {} buffers of {w} windows: {sum:.2} ms, {:.3} us a product, the longest {longest:.2} ms",
                        G::WINDOWS.div_ceil(w),
                        sum * 1e3 / n as f64
                    );
                    if let Some(want) = &want {
                        assert!(to_affine::<G>(&read(&s.out, n)) == *want);
                    }
                }
            }
        }
        if std::env::var_os("G16_BLS_CER_BENCH_G1").is_some() {
            run::<g1::Config>(&e);
        } else {
            run::<g2::Config>(&e);
        }
    }
}
