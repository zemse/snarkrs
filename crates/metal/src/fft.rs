//! The group inverse FFT behind `ptau prepare`, the slowest command in the project.
//!
//! `shaders/fft.metal` and this file are one unit and must be changed together, the same
//! contract `layout.rs` states for the wire structs. What lives here is the shape of the
//! submission, the twiddle table, and the two permutations that a kernel deliberately does
//! not do.
//!
//! The CPU twin is `snarkrs_ceremony::prepare::ifft` (prepare.rs), and the reason only that
//! one function is ported is that a profile of the command put 99.2% of it inside
//! `point_times_fr` (prepare.rs). `batch_to_affine` is 0.07% and the file I/O is
//! 0.05%, so both stay on the host permanently; moving `batch_to_affine` would buy 0.07%
//! and force a device field inversion into the design for it.
//!
//! The result agrees with the CPU as a curve point, not limb for limb, because the ladder
//! here is GLV over a fixed signed window and the ladder there is two interleaved 127-bit
//! wNAF ones (`glv::mul`), and XYZZ is projective on top of that. The
//! ceremony's byte-identity survives that for one reason: `lagrange_evaluations`
//! (prepare.rs) ends every path in `batch_to_affine`, and affine is canonical. So
//! `cmp` of a `--backend cpu` output against a `--backend metal` one is a total check on
//! this file and there is nothing to keep in step.

use std::ptr::NonNull;
use std::sync::Mutex;

use ark_ec::scalar_mul::glv::GLVConfig;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDispatchType,
    MTLResource,
};
use rayon::prelude::*;
use snarkrs_field::raw::{RawField, RawFq, RawFq2};
use snarkrs_field::{FftField, Field, Fr};
use snarkrs_gpu_layout::glv::twiddle_table;
use snarkrs_groth16::ProveError;
use snarkrs_msm::glv;
use snarkrs_msm::xyzz::Xyzz;

use crate::ceremony::{cer_err, env_window, window_index, CER_WINDOWS};
use crate::check::{self, CurveField, Reduced};
use crate::enc::{dispatch_1d, read_back, set_params};
use crate::env_parse;
use crate::kernels::{CEREMONY_MSL, FFT_MSL, FR_MSL, MSM_MSL, SEAL_MSL};
use crate::layout::{Packed, PackedFq, PackedFq2, PackedGlv};
use crate::msm::{PackedXyzzG1, PackedXyzzG2};
use crate::mtl::{self, Buffer, ComputePipelineState, Device};

/// Ladder window for G1, and one wider than the ceremony ladders take.
///
/// `ceremony::WINDOW_G1` is 4, off a sweep of isolated multiplications that `WINDOW_G2`
/// there says cannot be quoted. This one is swept through a whole `ptau prepare` on
/// `ppot_0080_16.ptau`, which is what the constant is for, and it was re-swept when the
/// ladder became GLV, because that is a different shape: half the doublings, two additions
/// a window instead of one, and one table serving both halves. Medians of four warm runs
/// on this M2 Max, round-robin over the widths so drift hits each of them equally:
///
/// | c | wall s |
/// |---|---:|
/// | 2 | 6.97 |
/// | 3 | 5.16 |
/// | 4 | 4.54 |
/// | 5 | **4.37** |
///
/// Crossing the two widths separately, medians of three: (g1, g2) of (4,5) is 4.416,
/// (5,4) 4.429, (5,5) 4.335. Both groups want 5 and neither is carrying the other, and
/// that reads more cleanly than the pre-GLV sweep did: the crossed pair separates from
/// (5,5) by about 2% against a 0.7% spread within (5,5).
///
/// GLV not moving the optimum is the useful part of this. The table is `2^(c-1)` multiples
/// either way, since the endomorphism side reads the same one, so what a width costs in
/// registers is unchanged and only the ratio of doublings to additions moved. c=6 is still
/// not compiled: `CER_WINDOWS` stops at 5, and 32 entries of a 192-byte `Jac<Fq2>` is 6 KB
/// a thread on G2.
const FFT_WINDOW_G1: u32 = 5;
/// See [`FFT_WINDOW_G1`]; G2 wants the same width and gains about as much from it.
const FFT_WINDOW_G2: u32 = 5;

/// The product kernels' windows, G1 then G2: `G16_METAL_FFT_C_G1` and `_G2` over the
/// defaults. One reader, so [`FftKernels`] and [`ProductKernels`] name the same pipelines.
fn fft_windows() -> (u32, u32) {
    (
        env_window("G16_METAL_FFT_C_G1", FFT_WINDOW_G1),
        env_window("G16_METAL_FFT_C_G2", FFT_WINDOW_G2),
    )
}

/// Blocks shorter than this go back to the CPU.
///
/// Not a crossover measurement, and deliberately not tuned to one. On paper the GPU is
/// still ahead of the CPU at 2^10, and what the paper leaves out is the buffer
/// allocation, the pipeline binding and the repack, each tens of microseconds, plus a
/// 2^9-thread dispatch not filling 38 cores. The reason to stop caring at 2^12 is the
/// distribution rather than the crossover: a section's work is concentrated in its top
/// two blocks, the blocks under 2^12 are the same twelve at every power, and since
/// `process_section` (prepare.rs) gives them their own worker thread they no longer
/// serialize with the device at all. The threshold's only real job is to keep the GPU
/// path from being embarrassing on a power-8 test file. [`FftKernels::with_min_block`]
/// moves it, which is how the test suite forces the device path onto blocks a real ptau
/// would route home, and `G16_METAL_FFT_MIN_BLOCK` moves it from outside the process,
/// which is how the crossover is swept from the CLI without a rebuild.
const MIN_BLOCK: usize = 1 << 12;

/// Nanoseconds of ladders one command buffer may hold, by [`FftGroup::LADDER_NS`]. A
/// batch over it is cut in time ([`FftKernels::dispatch_cut`]) into dispatches of this
/// much.
const CUT_NS: usize = 20_000_000;

/// Threads per threadgroup asked for, clamped by [`dispatch_1d`] to what the pipeline
/// reports. Same preference the ceremony ladders use: the kernel is one long dependent
/// chain per thread, so occupancy comes from the grid, not the group.
const THREADGROUP: usize = 64;

/// Mirrors `struct FftParams` in `shaders/fft.metal`. Passed by `setBytes`, which copies
/// at encode time, so a re-submitted command buffer carries its own values rather than
/// whatever the next piece of the pass overwrote them with.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct FftParams {
    n: u32,
    span: u32,
    log_span: u32,
    tw_shift: u32,
    gid_off: u32,
}

const _: () = {
    assert!(core::mem::size_of::<FftParams>() == 20);
    assert!(core::mem::align_of::<FftParams>() == 4);
};

/// Mirrors `struct FftCutParams` in `shaders/fft.metal`: a dispatch of a pass cut in time.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct FftCutParams {
    n: u32,
    span: u32,
    log_span: u32,
    tw_shift: u32,
    gid_off: u32,
    w_lo: u32,
    w_hi: u32,
    side: u32,
    scaled: u32,
    tab_off: u32,
}

const _: () = {
    assert!(core::mem::size_of::<FftCutParams>() == 40);
    assert!(core::mem::align_of::<FftCutParams>() == 4);
};

/// Bits a magnitude of a twiddle is recoded over: `GLV_RECODE_BITS` in `shaders/fft.metal`,
/// which a test below greps for.
const GLV_RECODE_BITS: u32 = 128;

/// One block's pass in a round: what [`FftKernels::run_round`] batches into command
/// buffers, split across several if the round is bigger than the budget. `third` is the
/// round's shared twiddle table for a mix pass and the block's own `1/n`-scaled table
/// for the fused final pass. `ladders_per_thread` is what a thread of the pass costs: 1
/// for a mix pass, 2 for the fused one and 0 for the first, which multiplies nothing.
struct Pass<'a> {
    pso: &'a ComputePipelineState,
    src: &'a Buffer,
    dst: &'a Buffer,
    third: &'a Buffer,
    params: FftParams,
    threads: usize,
    ladders_per_thread: usize,
    /// The root whose powers `third` tabulates: the primitive `2^exp`-th root for a mix
    /// pass, the block's own `2^bits`-th for the fused one. For the host's recompute of a
    /// butterfly ([`probe`]).
    root: Fr,
    /// `1/n` for the fused pass, which scales both inputs; `None` for a mix pass.
    scale: Option<Fr>,
}

/// One block's live state across the lockstep rounds of [`FftKernels::ifft_many`]: its
/// ping-pong pair, its own `1/n`-scaled twiddle table, and where in the caller's slice
/// of blocks it came from.
struct Block {
    idx: usize,
    n: usize,
    bits: u32,
    size_inv: Fr,
    src: Buffer,
    dst: Buffer,
    stw: Buffer,
}

/// The pipelines for one group, parallel to [`CER_WINDOWS`].
struct FftPipelines {
    mix: Vec<ComputePipelineState>,
    mix_scale: Vec<ComputePipelineState>,
    cut: Vec<ComputePipelineState>,
}

/// What the two kernels need to know about a group, so the submission code is written
/// once.
///
/// A second, smaller twin of `ceremony::CerGroup` rather than a use of it. The two overlap
/// only in the packing, and keeping this module's marker types here is what lets the whole
/// FFT be added without touching the ladder and apply-key code it shares a crate with.
trait FftGroup {
    type Raw: CurveField;
    type PackedPoint: Packed + Default + Reduced + Send + Sync;
    /// The curve whose GLV lattice a twiddle of this group decomposes against. The two
    /// groups share one `beta` and take different eigenvalues, so they take different
    /// lattices too; see item 4 of `shaders/fft.metal`.
    type Cfg: GLVConfig<ScalarField = Fr>;

    /// Names this group in an error, in the spelling [`snarkrs_msm::AccelError`] uses.
    const OP: &'static str;
    /// Threads one batch of a round may hold, summed across its pieces: the width of a
    /// command buffer. See [`FftKernels::run_round`].
    ///
    /// A batch is as long as its ladders are and is cut in time when that is over
    /// [`CUT_NS`] ([`FftKernels::dispatch_cut`]), so the width is no longer what keeps a
    /// buffer short, as it was while a buffer held whole ladders (2^18 G1 and 2^16 G2
    /// ladders a buffer were 146 and 131 ms on the M2 Max, and macOS killed them). What
    /// the width costs is the ladder's own latency once a batch, 4 ms over G1 however
    /// few its threads, and what it takes is the batch's window tables, 1,536 bytes a
    /// G1 thread and 3,072 a G2 one at a window of 5. One block of 2^18 G1 points or
    /// 2^16 G2 ones on that device, GPU time of all its buffers:
    ///
    /// | width | G1 2^18, ms | G2 2^16, ms |
    /// |---|---:|---:|
    /// | whole ladders, 2^17 and 2^15 | 1,280 | 1,284 |
    /// | cut, 2^17 and 2^15 | 1,258 | 1,074 |
    /// | cut, G2 3 * 2^12 | | 1,117 |
    ///
    /// and three G1 blocks of 2^17 side by side 1,843 ms at 2^16, 1,794 at 2^17 and
    /// 1,746 at 2^18, whose tables are 400 MB.
    const BUDGET: usize;
    /// Nanoseconds of the device a ladder of this group takes in a dispatch wide enough
    /// to fill it, for [`CUT_NS`].
    const LADDER_NS: usize;
    /// Bytes one packed point takes, for the ping-pong scratch allocation.
    const SCRATCH: usize;
    /// Products a command buffer of [`ProductKernels`] may hold: about 30 ms of either
    /// group on the M2 Max, under what macOS kills a buffer for.
    const PRODUCTS: usize;
    /// This group's place in [`ProductKernels`]' pipelines and scratch.
    const INDEX: usize;

    /// `k` through this group's lattice as `pt_mul_glv` reads it, by the CPU ladder's
    /// own [`glv::decompose`], whose eigenvalue is G1's.
    fn split(k: &Fr) -> PackedGlv;

    fn pack(p: &Xyzz<Self::Raw>) -> Self::PackedPoint;
    fn unpack(p: &Self::PackedPoint) -> Xyzz<Self::Raw>;
    fn pipelines(k: &FftKernels) -> &FftPipelines;
    fn window(k: &FftKernels) -> u32;
    fn budget(k: &FftKernels) -> Option<usize>;
}

struct FftG1;
struct FftG2;

impl FftGroup for FftG1 {
    type Raw = RawFq;
    type PackedPoint = PackedXyzzG1;
    type Cfg = snarkrs_field::g1::Config;

    const OP: &'static str = "G1";
    // Tables of 201 MB.
    const BUDGET: usize = 1 << 17;
    const LADDER_NS: usize = 560;
    const SCRATCH: usize = core::mem::size_of::<PackedXyzzG1>();
    const PRODUCTS: usize = 3 << 14;
    const INDEX: usize = 0;

    fn split(k: &Fr) -> PackedGlv {
        let (k1, k2) = glv::decompose(k);
        packed_glv(k1, k2)
    }

    fn pack(p: &Xyzz<RawFq>) -> PackedXyzzG1 {
        PackedXyzzG1 {
            x: PackedFq::from_fq(&p.x.to_fq()),
            y: PackedFq::from_fq(&p.y.to_fq()),
            zz: PackedFq::from_fq(&p.zz.to_fq()),
            zzz: PackedFq::from_fq(&p.zzz.to_fq()),
        }
    }

    fn unpack(p: &PackedXyzzG1) -> Xyzz<RawFq> {
        Xyzz {
            x: RawFq::from_fq(&p.x.to_fq()),
            y: RawFq::from_fq(&p.y.to_fq()),
            zz: RawFq::from_fq(&p.zz.to_fq()),
            zzz: RawFq::from_fq(&p.zzz.to_fq()),
        }
    }

    fn pipelines(k: &FftKernels) -> &FftPipelines {
        &k.g1
    }

    fn window(k: &FftKernels) -> u32 {
        k.window_g1
    }

    fn budget(k: &FftKernels) -> Option<usize> {
        k.budget_g1
    }
}

impl FftGroup for FftG2 {
    type Raw = RawFq2;
    type PackedPoint = PackedXyzzG2;
    type Cfg = snarkrs_field::g2::Config;

    const OP: &'static str = "G2";
    // Tables of 101 MB.
    const BUDGET: usize = 1 << 15;
    const LADDER_NS: usize = 2200;
    const SCRATCH: usize = core::mem::size_of::<PackedXyzzG2>();
    const PRODUCTS: usize = 3 << 12;
    const INDEX: usize = 1;

    // On G2 `phi` is `[lambda^2]`: `k lambda = c1 + c2 lambda` is `k = c2 + c1 lambda^2`,
    // `lambda` being a cube root of one.
    fn split(k: &Fr) -> PackedGlv {
        let (c1, c2) = glv::decompose(&(*k * glv::LAMBDA));
        packed_glv(c2, c1)
    }

    fn pack(p: &Xyzz<RawFq2>) -> PackedXyzzG2 {
        PackedXyzzG2 {
            x: PackedFq2::from_fq2(&p.x.to_fq2()),
            y: PackedFq2::from_fq2(&p.y.to_fq2()),
            zz: PackedFq2::from_fq2(&p.zz.to_fq2()),
            zzz: PackedFq2::from_fq2(&p.zzz.to_fq2()),
        }
    }

    fn unpack(p: &PackedXyzzG2) -> Xyzz<RawFq2> {
        Xyzz {
            x: RawFq2::from_fq2(&p.x.to_fq2()),
            y: RawFq2::from_fq2(&p.y.to_fq2()),
            zz: RawFq2::from_fq2(&p.zz.to_fq2()),
            zzz: RawFq2::from_fq2(&p.zzz.to_fq2()),
        }
    }

    fn pipelines(k: &FftKernels) -> &FftPipelines {
        &k.g2
    }

    fn window(k: &FftKernels) -> u32 {
        k.window_g2
    }

    fn budget(k: &FftKernels) -> Option<usize> {
        k.budget_g2
    }
}

/// The two FFT kernels, compiled once.
///
/// Compiling the library is the expensive call (runtime MSL compilation plus 16 pipelines)
/// and it belongs once at the top of a command, exactly as [`crate::msm::MetalMsm::new`]
/// and [`crate::ceremony::CeremonyKernels::new`] do. Nothing here holds per-block state,
/// so one instance serves a whole `ptau prepare`.
pub struct FftKernels {
    device: Device,
    queue: crate::cb::Queue,
    seal: crate::cb::Seal,
    g1: FftPipelines,
    g2: FftPipelines,
    window_g1: u32,
    window_g2: u32,
    min_block: usize,
    budget_g1: Option<usize>,
    budget_g2: Option<usize>,
    /// Nanoseconds of ladders a command buffer may hold. See [`CUT_NS`].
    cut_ns: usize,
    /// Runs every piece with a ladder is cut into, for the tests.
    runs: Option<usize>,
    /// A group's window tables for a batch cut in time, one for each caller that has a
    /// batch in flight, the idle ones kept.
    tabs: [Mutex<Vec<Buffer>>; 2],
}

impl FftKernels {
    pub fn new() -> Result<Self, ProveError> {
        let device = mtl::system_default()
            .ok_or_else(|| cer_err("no Metal device; this machine cannot run the metal backend"))?;
        Self::with_device(device)
    }

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        // One translation unit, in dependency order: the `Fr` prelude, the point
        // arithmetic, the ladder, then this file. Each has its own header guard, so the
        // concatenation is the include, and `fft.metal` adds no curve math of its own.
        let source = format!("{FR_MSL}\n{MSM_MSL}\n{CEREMONY_MSL}\n{FFT_MSL}\n{SEAL_MSL}\n");
        let library = mtl::library(&device, &source)
            .map_err(|e| cer_err(format!("MSL compilation failed: {e}")))?;

        let pso = |name: &str| -> Result<ComputePipelineState, ProveError> {
            let f = mtl::function(&library, name)
                .map_err(|e| cer_err(format!("kernel {name} not found: {e}")))?;
            mtl::pipeline(&device, &f).map_err(|e| cer_err(format!("pipeline {name}: {e}")))
        };

        let group = |g: &str| -> Result<FftPipelines, ProveError> {
            let mut mix = Vec::with_capacity(CER_WINDOWS.len());
            let mut mix_scale = Vec::with_capacity(CER_WINDOWS.len());
            let mut cut = Vec::with_capacity(CER_WINDOWS.len());
            for c in CER_WINDOWS {
                mix.push(pso(&format!("fft_mix_{g}_c{c}"))?);
                mix_scale.push(pso(&format!("fft_mix_scale_{g}_c{c}"))?);
                cut.push(pso(&format!("fft_cut_{g}_c{c}"))?);
            }
            Ok(FftPipelines {
                mix,
                mix_scale,
                cut,
            })
        };

        let g1 = group("g1")?;
        let g2 = group("g2")?;
        let queue = crate::cb::Queue::new(&device);
        let seal = crate::cb::Seal::new(&device, &library)?;
        let (window_g1, window_g2) = fft_windows();
        Ok(Self {
            device,
            queue,
            seal,
            g1,
            g2,
            window_g1,
            window_g2,
            min_block: env_min_block(),
            budget_g1: env_budget("G16_METAL_FFT_BUDGET_G1"),
            budget_g2: env_budget("G16_METAL_FFT_BUDGET_G2"),
            cut_ns: env_parse::<usize>("G16_METAL_FFT_CUT_MS")
                .map_or(CUT_NS, |ms| ms.saturating_mul(1_000_000))
                .max(1),
            runs: None,
            tabs: Default::default(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Shortest block this instance will run on the device. See `MIN_BLOCK`.
    pub fn min_block(&self) -> usize {
        self.min_block
    }

    /// Moves the crossover. `crates/ceremony/tests/prepare_metal.rs` passes 1 so that a
    /// power-10 file, whose largest block is 2^11, reaches the device at all, and
    /// `usize::MAX` to hold the same file to the host fallback; a measurement passes a
    /// sweep. Consuming rather than a setter because the pipelines are already built and
    /// nothing else about the instance changes.
    pub fn with_min_block(mut self, n: usize) -> Self {
        self.min_block = n;
        self
    }

    /// Overrides `FftGroup::BUDGET`, the threads one batch may hold.
    ///
    /// Both groups at once, which is what a test wants and a sweep does not; a sweep uses
    /// the two `env_budget` variables. The tests set it small because the shipped budget
    /// is 2^17 threads on G1, so a block big enough to split a pass across batches on its
    /// own is a block too big to put in a unit test, and the `gid_off` arithmetic would
    /// go untested at every size the suite can afford to run.
    pub fn with_budget(mut self, threads: usize) -> Self {
        self.budget_g1 = Some(threads.max(1));
        self.budget_g2 = Some(threads.max(1));
        self
    }

    /// Every piece with a ladder cut in time into `runs` dispatches of its windows (as
    /// many as there are windows at most), whatever its size: the shipped cut is by a
    /// piece's duration, which no block a unit test can afford reaches.
    pub fn with_runs(mut self, runs: usize) -> Self {
        self.runs = Some(runs.max(1));
        self
    }

    /// The ladder window this instance uses for G1. See `FFT_WINDOW_G1`.
    pub fn window_g1(&self) -> u32 {
        self.window_g1
    }

    pub fn window_g2(&self) -> u32 {
        self.window_g2
    }

    /// In-place inverse FFT over G1, the whole of what `prepare::ifft` (prepare.rs)
    /// does and in the same order.
    pub fn ifft_g1(&self, a: &mut [Xyzz<RawFq>]) -> Result<(), ProveError> {
        self.ifft_many::<FftG1>(&mut [a])
    }

    /// [`Self::ifft_g1`] over G2, which is 44% of `ptau prepare` on 20% of its scalar
    /// multiplications.
    pub fn ifft_g2(&self, a: &mut [Xyzz<RawFq2>]) -> Result<(), ProveError> {
        self.ifft_many::<FftG2>(&mut [a])
    }

    /// [`Self::ifft_g1`] over several independent blocks, their passes co-dispatched.
    pub fn ifft_g1_many(&self, blocks: &mut [&mut [Xyzz<RawFq>]]) -> Result<(), ProveError> {
        self.ifft_many::<FftG1>(blocks)
    }

    pub fn ifft_g2_many(&self, blocks: &mut [&mut [Xyzz<RawFq2>]]) -> Result<(), ProveError> {
        self.ifft_many::<FftG2>(blocks)
    }

    /// The transform over one or more independent blocks, in lockstep rounds: round `exp`
    /// is pass `exp` of every block still deep enough to have one, and a block's own
    /// depth `exp == bits` is its fused mix+scale pass, so each block retires in its own
    /// last round and no scaling round follows.
    ///
    /// Co-dispatching is where the rounds pay. A ptau section is one block per power, so
    /// no pass of a power-15 section dispatches more than 33k threads and most dispatch
    /// far fewer, on a device that does not near peak until several times that are in
    /// flight; one block at a time leaves it mostly idle at exactly the powers where the
    /// CPU fallback does not already cover the loss. A round holds one pass of every
    /// block, and co-dispatch alone (before the dense grid and the fused pass) was a
    /// whole ppot_0080_15 prepare in 3.61 s against 4.78 s (medians of 3, M2 Max).
    /// Blocks of different depths co-exist because the rounds align on the pass
    /// exponent: a block joins every round up to its own depth and then waits, finished,
    /// in its `src` buffer while the deeper blocks run on.
    fn ifft_many<G: FftGroup>(&self, blocks: &mut [&mut [Xyzz<G::Raw>]]) -> Result<(), ProveError> {
        for a in blocks.iter() {
            let n = a.len();
            if n <= 1 {
                continue;
            }
            if !n.is_power_of_two() {
                return Err(cer_err(format!(
                    "group ifft over {}: {n} points is not a power of two",
                    G::OP
                )));
            }
            if n.trailing_zeros() > Fr::TWO_ADICITY {
                return Err(cer_err(format!(
                    "group ifft over {}: 2^{} is past the {}-bit two-adic subgroup",
                    G::OP,
                    n.trailing_zeros(),
                    Fr::TWO_ADICITY
                )));
            }
        }

        let pipelines = G::pipelines(self);
        let idx = window_index(G::window(self));
        let mix = &pipelines.mix[idx];
        let mix_scale = &pipelines.mix_scale[idx];

        // Per-block ping-pong. `src` holds the input of the pass about to run and is
        // never written by it, which is the whole reason a killed command buffer can
        // simply be re-run; `dst` is scratch and its contents after a failure are not
        // looked at.
        let mut live: Vec<Block> = Vec::with_capacity(blocks.len());
        for (bi, a) in blocks.iter().enumerate() {
            let n = a.len();
            if n <= 1 {
                continue;
            }
            let bits = n.trailing_zeros();
            let src = self.scratch(&[n, G::SCRATCH])?;
            let dst = self.scratch(&[n, G::SCRATCH])?;
            let size_inv = Fr::from(n as u64)
                .inverse()
                .expect("a power of two is a unit mod r");
            // The `1/n` scaling rides the block's last mix pass (see
            // `fft_mix_scale_impl`), which reads a second table with `s = 1/n` folded
            // into every entry, `stw[0]` doubling as the plain `[s]` the `lo` side
            // needs. `s` differs per block, so unlike `tw` this table cannot be shared
            // across a round; it costs 16 bytes a point next to the ping-pong pair's
            // 256 or 512.
            let stw = self.buffer(&twiddle_table::<G::Cfg>(bits, size_inv))?;
            live.push(Block {
                idx: bi,
                n,
                bits,
                size_inv,
                src,
                dst,
                stw,
            });
        }
        let Some(max_bits) = live.iter().map(|b| b.bits).max() else {
            return Ok(());
        };

        // One plain table serves every mix pass of every block. Pass `exp` wants
        // `roots[exp]^j`, and `roots[exp] == W^(2^(max_bits - exp))` for `W` the
        // primitive `2^max_bits`-th root whatever the block's own depth is, so
        // `tw_shift = max_bits - exp` reads the deepest block's table at the right
        // stride for all of them and no block carries its own. Only the fused final
        // passes read their per-block `stw` instead.
        let tw = self.buffer(&twiddle_table::<G::Cfg>(max_bits, Fr::ONE))?;
        let curve_b = G::Raw::b();

        // The input goes straight into the buffer rather than into a `Vec` that is then
        // copied in. Metal buffers here are `StorageModeShared`, so the two
        // are the same memory and the copy would be a second 268 MB of traffic per block
        // at power 20 for nothing.
        //
        // `bit_reverse` (prepare.rs) is folded into that write, in gather form so
        // the loop splits over the pool: the permutation is an involution, so
        // `src[rev(i)] = a[i]` and `src[j] = a[rev(j)]` are the same map. Only this
        // direction is applied, and the rotation at the bottom is the one that is NOT
        // an involution.
        let fill = |b: &Block, a: &[Xyzz<G::Raw>]| {
            // SAFETY: the buffer has room for `n` of this type and every dispatch
            // encoded against it has been waited on, so nothing is reading it.
            let slots: &mut [G::PackedPoint] =
                unsafe { core::slice::from_raw_parts_mut(b.src.contents().cast().as_ptr(), b.n) };
            slots
                .par_iter_mut()
                .enumerate()
                .for_each(|(j, s)| *s = G::pack(&a[bit_reverse_index(j, b.bits)]));
        };

        // The rounds, then every block's points held to the curve once, at the end.
        //
        // Not once per pass, where the MSM and the ceremony ladders check: a pass over a
        // 2^20-point G2 block is a million six-multiplication checks against a GPU pass
        // of about a second, so twenty of them on one host thread would cost half the
        // transform, and the pool is busy with the sub-crossover blocks meanwhile. Once
        // is a twentieth of that, and it loses nothing: a wrong word anywhere makes a
        // point off the curve, the butterflies are rational maps, so the next pass
        // carries it into two points, the one after into four, and the last into at
        // least one output. What the scan cannot see, a destination left holding the
        // previous pass's points, is on the curve; `probe` catches that at the
        // dispatch, from the pass's own source. A failed scan re-runs the whole call
        // from `blocks`, which nothing has written yet, after the backoff a refused
        // submission takes.
        for attempt in 0..crate::cb::RETRIES {
            for b in &live {
                fill(b, &*blocks[b.idx]);
            }
            for exp in 1..=max_bits {
                let round: Vec<Pass> = live
                    .iter()
                    .filter(|b| b.bits >= exp)
                    .map(|b| {
                        if b.bits == exp {
                            // The block's last pass: the mix with `1/n` fused in (see
                            // `fft_mix_scale_impl`), dense over all `n/2` butterflies
                            // at two ladders each, on the block's own scaled table.
                            Pass {
                                pso: mix_scale,
                                src: &b.src,
                                dst: &b.dst,
                                third: &b.stw,
                                params: FftParams {
                                    n: b.n as u32,
                                    ..Default::default()
                                },
                                threads: b.n / 2,
                                ladders_per_thread: 2,
                                root: primitive_root(b.bits),
                                scale: Some(b.size_inv),
                            }
                        } else {
                            // The mix grid is dense over the `j != 0` butterflies (see
                            // `fft_mix_impl`): `groups * (span - 1)` ladder threads,
                            // except at `exp == 1`, where every butterfly is `j == 0`
                            // and the pass is all of them.
                            let threads = if exp == 1 {
                                b.n / 2
                            } else {
                                b.n / 2 - (b.n >> exp)
                            };
                            Pass {
                                pso: mix,
                                src: &b.src,
                                dst: &b.dst,
                                third: &tw,
                                params: FftParams {
                                    n: b.n as u32,
                                    span: 1 << (exp - 1),
                                    log_span: exp - 1,
                                    tw_shift: max_bits - exp,
                                    gid_off: 0,
                                },
                                threads,
                                ladders_per_thread: usize::from(exp != 1),
                                root: primitive_root(exp),
                                scale: None,
                            }
                        }
                    })
                    .collect();
                self.run_round::<G>(&round, curve_b)?;
                for b in live.iter_mut().filter(|b| b.bits >= exp) {
                    core::mem::swap(&mut b.src, &mut b.dst);
                }
            }
            match blocks_on_curve::<G>(&live, curve_b) {
                Ok(()) => break,
                Err(e) if attempt + 1 < crate::cb::RETRIES => {
                    let thread = std::thread::current();
                    eprintln!(
                        "metal: attempt {} of {} failed on thread {}: {e}; re-running the transform",
                        attempt + 1,
                        crate::cb::RETRIES,
                        thread.name().unwrap_or("unnamed"),
                    );
                    std::thread::sleep(crate::cb::backoff(attempt + 1));
                }
                Err(e) => return Err(e),
            }
        }

        for b in &live {
            // SAFETY: the command buffer completed, `n` points of this type is exactly
            // what the last pass wrote into what is now `src`, and `PackedPoint` is
            // `Packed`, so every bit pattern is valid.
            let got: &[G::PackedPoint] = unsafe { read_back(&b.src, b.n) };

            // The `a[1..].reverse()` that finishes the inverse (prepare.rs), folded
            // into the read back: `ifft(a)[0] = X[0]/n` and `ifft(a)[i] = X[n-i]/n`.
            // Splitting this off from the scaling gives an answer that is a rotation away
            // from correct and still looks plausible, which is why the module doc there
            // says so twice.
            let a = &mut *blocks[b.idx];
            a[0] = G::unpack(&got[0]);
            let n = b.n;
            a[1..].par_iter_mut().enumerate().for_each(|(i, out)| {
                *out = G::unpack(&got[n - 1 - i]);
            });
        }
        Ok(())
    }

    /// Run one round, each pass `src` to `dst`, and retry what macOS kills.
    ///
    /// The obvious design was one command buffer for a whole block: consecutive
    /// dispatches on a serial compute encoder are already ordered with an implicit
    /// barrier, so one commit-and-wait per block rather than one per budget piece was
    /// there for the taking. macOS took it back. A submission that keeps the GPU busy
    /// while the GPU is also driving a display returns
    /// `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`, and it is NOT a duration
    /// limit that a smaller buffer stays under. Measured on this M2 Max: the same
    /// 2^19-point G2 block was killed 6.8 s into a run, and finished in 16.6 s with
    /// exactly the same command-buffer split when the machine was quiet; a power-20 run
    /// died on buffers an order of magnitude smaller still. The trigger is contention with
    /// whatever else wants the GPU, so this survives the kill instead of trying to avoid
    /// it.
    ///
    /// Surviving it is what fixes the round boundary in place. Every `src` in the round
    /// is read-only for the whole round and every `dst` is scratch, so a killed command
    /// buffer has damaged only destinations and re-running it is exact. Two passes of one
    /// block in one command buffer would not be, because the second has already
    /// overwritten the first one's input; one pass each of several blocks is, because the
    /// pairs are disjoint.
    ///
    /// [`FftGroup::BUDGET`] splits a round into batches of at most that many threads,
    /// equal ones, a pass bigger than a batch splitting on `gid_off`. A batch whose
    /// ladders are under [`CUT_NS`] is one command buffer; a longer one is cut in time
    /// ([`Self::dispatch_cut`]), since the buffers of whole ladders this used to submit,
    /// 125 ms at the median and 250 at most in a power-17 prepare, were the ones macOS
    /// killed: 22 times in 10 such prepares on this M2 Max with a video wallpaper on its
    /// display, and not once in 20 at 18 ms. Narrow buffers are not the way to short
    /// ones: at 1,024 ladders a command buffer a 2^19-point G2 block takes 138 s against
    /// 16.6 s, because a dispatch that small does not fill the device.
    ///
    /// Every commit checks both status and a completion seal. A faulted buffer that went
    /// unnoticed would leave the previous pass's points in a `dst`, which is a wrong
    /// point in a file that is otherwise perfectly formed.
    fn run_round<G: FftGroup>(&self, round: &[Pass], curve_b: G::Raw) -> Result<(), ProveError> {
        let budget = G::budget(self).unwrap_or(G::BUDGET);
        let mut batch: Vec<(&Pass, FftParams, usize)> = Vec::new();
        let mut used = 0usize;
        // A round over the budget goes in equal batches, so none is a narrow one left
        // over.
        let all: usize = round.iter().map(|pass| pass.threads).sum();
        let budget = all.div_ceil(all.div_ceil(budget).max(1)).max(1);
        for pass in round {
            let mut done = 0usize;
            while done < pass.threads {
                let take = (budget - used).min(pass.threads - done);
                let p = FftParams {
                    gid_off: done as u32,
                    ..pass.params
                };
                batch.push((pass, p, take));
                used += take;
                done += take;
                if used >= budget {
                    self.dispatch_with_retry::<G>(&batch, curve_b)?;
                    batch.clear();
                    used = 0;
                }
            }
        }
        if !batch.is_empty() {
            self.dispatch_with_retry::<G>(&batch, curve_b)?;
        }
        Ok(())
    }

    /// One round's pieces, re-submitted from unchanged source buffers on a refusal, or
    /// on a piece whose probed butterfly is not what the host computes from that source.
    /// Destinations are disjoint from sources and every attempt is waited on before
    /// the next one writes them; `cb::with_retry` also replaces an ignored queue.
    fn dispatch_with_retry<G: FftGroup>(
        &self,
        batch: &[(&Pass, FftParams, usize)],
        curve_b: G::Raw,
    ) -> Result<(), ProveError> {
        // What the batch is in ladders, and the threads that run one.
        let ladders: usize = (batch.iter())
            .map(|(pass, _, threads)| threads * pass.ladders_per_thread)
            .sum();
        let wide: usize = (batch.iter())
            .filter(|(pass, _, _)| pass.ladders_per_thread != 0)
            .map(|(_, _, threads)| *threads)
            .sum();
        let runs = match self.runs {
            Some(runs) if wide != 0 => runs,
            None if ladders * G::LADDER_NS > self.cut_ns => {
                (ladders * G::LADDER_NS).div_ceil(self.cut_ns)
            }
            _ => 0,
        };
        if runs != 0 {
            return autoreleasepool(|_| self.dispatch_cut::<G>(batch, runs, wide, curve_b));
        }
        let outputs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = batch
            .iter()
            .map(|(pass, _, _)| NonNull::from(ProtocolObject::from_ref(&**pass.dst)))
            .collect();
        crate::cb::with_retry(&self.queue, |queue| {
            let cb = crate::cb::command_buffer(queue);
            // Concurrent rather than the serial default: the pieces touch disjoint
            // buffer pairs, or disjoint index ranges of one pair, so there is no hazard
            // for the implicit serial barrier to protect, and with the barrier in place
            // the co-dispatched blocks would run one after another, which is exactly the
            // underfill co-dispatching exists to remove.
            let enc = mtl::encoder_with(&cb, MTLDispatchType::Concurrent);
            for (pass, p, threads) in batch {
                enc.setComputePipelineState(pass.pso);
                mtl::set_buffer(&enc, 0, pass.src, 0);
                mtl::set_buffer(&enc, 1, pass.dst, 0);
                mtl::set_buffer(&enc, 2, pass.third, 0);
                set_params(&enc, 3, p);
                dispatch_1d(&enc, pass.pso, *threads, THREADGROUP);
            }
            // All concurrent pieces must complete before the token in this encoder.
            // SAFETY: `outputs` holds `outputs.len()` buffers, which `batch` keeps alive.
            unsafe {
                enc.memoryBarrierWithResources_count(
                    NonNull::from(outputs.as_slice()).cast(),
                    outputs.len(),
                )
            };
            let token = self.seal.encode(&enc);
            enc.endEncoding();
            cb.commit();
            self.seal.wait(&cb, token, GROUP_IFFT)?;
            crate::cb::stored(batch[0].0.dst);
            for (pass, p, take) in batch {
                probe::<G>(pass, p, *take, curve_b)?;
            }
            Ok(())
        })
    }

    /// [`Self::dispatch_with_retry`] for a batch too long for one command buffer: its
    /// ladders cut in time (`fft_cut_impl`), `runs` dispatches of a ladder's windows from
    /// the top down, every thread of the batch in each and a command buffer a dispatch,
    /// all committed at once and waited on in order. A fused piece runs its two ladders
    /// one after the other, each in half the dispatches (so there are two at least with
    /// one in the batch); a piece with no ladder goes whole in the first. `wide` is the
    /// threads with a ladder.
    ///
    /// The retry is of the batch from its top dispatch: a later one adds to the sums the
    /// one before left in the destinations, so it cannot be run twice.
    fn dispatch_cut<G: FftGroup>(
        &self,
        batch: &[(&Pass, FftParams, usize)],
        runs: usize,
        wide: usize,
        curve_b: G::Raw,
    ) -> Result<(), ProveError> {
        let c = G::window(self);
        let cut = &G::pipelines(self).cut[window_index(c)];
        let fused = batch.iter().any(|(pass, _, _)| pass.scale.is_some());
        let whole = window_runs(c, runs.max(1 + usize::from(fused)));
        let runs = whole.len() - 1;
        // A fused piece's `[s] lo` in the first `first` dispatches, then its
        // `[s w^j] hi`.
        let first = runs.div_ceil(2);
        let halves = [window_runs(c, runs - first), window_runs(c, first)];

        // A Jacobian point is three of an XYZZ one's four coordinates.
        let need = crate::alloc::bytes(&[wide, 1 << (c - 1), G::SCRATCH / 4 * 3])?;
        let idle = || {
            self.tabs[G::INDEX]
                .lock()
                .unwrap_or_else(|p| p.into_inner())
        };
        let kept = {
            let mut idle = idle();
            let at = idle.iter().position(|t| t.length() >= need);
            at.map(|at| idle.swap_remove(at)).or_else(|| idle.pop())
        };
        // The largest one too small is dropped for one that has the room.
        let tab = match kept {
            Some(tab) if tab.length() >= need => tab,
            _ => crate::alloc::shared(&self.device, need)?,
        };

        let outputs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = batch
            .iter()
            .map(|(pass, _, _)| NonNull::from(ProtocolObject::from_ref(&**pass.dst)))
            .chain([NonNull::from(ProtocolObject::from_ref(&*tab))])
            .collect();
        let ran = crate::cb::with_retry(&self.queue, |queue| {
            let mut waits = Vec::with_capacity(runs);
            for run in 0..runs {
                let cb = crate::cb::command_buffer(queue);
                let enc = mtl::encoder_with(&cb, MTLDispatchType::Concurrent);
                let mut tab_off = 0usize;
                for (pass, p, threads) in batch {
                    if pass.ladders_per_thread == 0 {
                        if run == 0 {
                            enc.setComputePipelineState(pass.pso);
                            mtl::set_buffer(&enc, 0, pass.src, 0);
                            mtl::set_buffer(&enc, 1, pass.dst, 0);
                            mtl::set_buffer(&enc, 2, pass.third, 0);
                            set_params(&enc, 3, p);
                            dispatch_1d(&enc, pass.pso, *threads, THREADGROUP);
                        }
                        continue;
                    }
                    let at = tab_off;
                    tab_off += threads;
                    let (side, w) = match pass.scale {
                        None => (0, &whole[run..]),
                        Some(_) if run < first => (1, &halves[1][run..]),
                        Some(_) => (0, &halves[0][run - first..]),
                    };
                    let cp = FftCutParams {
                        n: p.n,
                        span: p.span,
                        log_span: p.log_span,
                        tw_shift: p.tw_shift,
                        gid_off: p.gid_off,
                        w_lo: w[0],
                        w_hi: w[1],
                        side,
                        scaled: u32::from(pass.scale.is_some()),
                        tab_off: at as u32,
                    };
                    enc.setComputePipelineState(cut);
                    mtl::set_buffer(&enc, 0, pass.src, 0);
                    mtl::set_buffer(&enc, 1, pass.dst, 0);
                    mtl::set_buffer(&enc, 2, pass.third, 0);
                    set_params(&enc, 3, &cp);
                    mtl::set_buffer(&enc, 4, &tab, 0);
                    dispatch_1d(&enc, cut, *threads, THREADGROUP);
                }
                // SAFETY: `outputs` holds `outputs.len()` buffers, which `batch` and
                // `tab` keep alive.
                unsafe {
                    enc.memoryBarrierWithResources_count(
                        NonNull::from(outputs.as_slice()).cast(),
                        outputs.len(),
                    )
                };
                let token = self.seal.encode(&enc);
                enc.endEncoding();
                cb.commit();
                waits.push((cb, token));
            }
            // Every buffer is waited on whatever the ones before it said, so none of a
            // failed attempt is still writing when the next one encodes.
            let mut ran = Ok(());
            for (cb, token) in &waits {
                let waited = self.seal.wait(cb, *token, GROUP_IFFT);
                if ran.is_ok() {
                    ran = waited;
                }
            }
            ran?;
            crate::cb::stored(batch[0].0.dst);
            for (pass, p, take) in batch {
                probe::<G>(pass, p, *take, curve_b)?;
            }
            Ok(())
        });
        idle().push(tab);
        ran
    }

    fn scratch(&self, factors: &[usize]) -> Result<Buffer, ProveError> {
        crate::alloc::shared(&self.device, crate::alloc::bytes(factors)?.max(1))
    }

    fn buffer<T: Packed>(&self, items: &[T]) -> Result<Buffer, ProveError> {
        crate::enc::buffer(&self.device, items)
    }
}

/// The windows each of `runs` dispatches of a ladder cut in time takes at window `c`, as
/// `runs + 1` bounds from 0 to the window count: equal shares of the ladder's work, the
/// first dispatch's with the table in it, a window at least each, so `runs` is at most
/// the windows there are.
fn window_runs(c: u32, runs: usize) -> Vec<u32> {
    let nw = GLV_RECODE_BITS.div_ceil(c) as usize;
    let runs = runs.clamp(1, nw);
    // The table's `2^(c-1) - 1` point operations in windows: one is `c` doublings of 7
    // multiplies and two additions of 16, a table entry 12 or so.
    let table = (((1usize << (c - 1)) - 1) * 12).div_ceil(7 * c as usize + 32);
    (0..=runs)
        .map(|i| match i {
            0 => 0,
            i if i == runs => nw as u32,
            i => (i * (nw + table))
                .div_ceil(runs)
                .saturating_sub(table)
                .clamp(i, nw - (runs - i)) as u32,
        })
        .collect()
}

const GROUP_IFFT: &str = "ceremony group inverse fft";
const PRODUCTS: &str = "ceremony products";

/// `k1 + lambda k2` as the two magnitudes and the sign word of a [`PackedGlv`].
fn packed_glv(k1: i128, k2: i128) -> PackedGlv {
    let mut out = PackedGlv {
        k: [0; 8],
        sign: u32::from(k1 < 0) | (u32::from(k2 < 0) << 1),
    };
    for (half, mag) in [(0, k1.unsigned_abs()), (4, k2.unsigned_abs())] {
        for i in 0..4 {
            out.k[half + i] = (mag >> (32 * i)) as u32;
        }
    }
    out
}

/// A piece's three buffers in [`ProductKernels`], one piece's after another's.
struct ProductScratch {
    src: Buffer,
    ks: Buffer,
    dst: Buffer,
    /// Products it has room for.
    cap: usize,
}

/// The ladders of `groth16 setup`'s compose on the device: `fft_product`, the group
/// FFT's GLV ladder a thread, on scalars the host has put through the lattice.
///
/// Its own library and two pipelines rather than [`FftKernels`]' sixteen: setup holds no
/// transform, and the pool composes while this compiles. Every readback is checked as
/// [`crate::ceremony::CeremonyKernels::point_mul_g1`]'s is, each point against the curve
/// and one of the piece against the host's ladder, on the calling thread: the pool is
/// busy with the ladders it kept.
pub struct ProductKernels {
    device: Device,
    queue: crate::cb::Queue,
    seal: crate::cb::Seal,
    pso: [ComputePipelineState; 2],
    /// Products a command buffer holds, by group.
    piece: [usize; 2],
    idle: [Mutex<Vec<ProductScratch>>; 2],
}

impl ProductKernels {
    pub fn new() -> Result<Self, ProveError> {
        let device = mtl::system_default()
            .ok_or_else(|| cer_err("no Metal device; this machine cannot run the metal backend"))?;
        Self::with_device(device)
    }

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        let source = format!("{FR_MSL}\n{MSM_MSL}\n{CEREMONY_MSL}\n{FFT_MSL}\n{SEAL_MSL}\n");
        let library = mtl::library(&device, &source)
            .map_err(|e| cer_err(format!("MSL compilation failed: {e}")))?;
        let pso = |name: String| -> Result<ComputePipelineState, ProveError> {
            let f = mtl::function(&library, &name)
                .map_err(|e| cer_err(format!("kernel {name} not found: {e}")))?;
            mtl::pipeline(&device, &f).map_err(|e| cer_err(format!("pipeline {name}: {e}")))
        };
        let (c1, c2) = fft_windows();
        let pso = [
            pso(format!("fft_product_g1_c{c1}"))?,
            pso(format!("fft_product_g2_c{c2}"))?,
        ];
        let queue = crate::cb::Queue::new(&device);
        let seal = crate::cb::Seal::new(&device, &library)?;
        Ok(Self {
            device,
            queue,
            seal,
            pso,
            piece: [product_budget::<FftG1>(), product_budget::<FftG2>()],
            idle: Default::default(),
        })
    }

    /// Products a command buffer, both groups: the tests', which cross it with a few.
    #[cfg(test)]
    pub(crate) fn with_piece(mut self, products: usize) -> Self {
        self.piece = [products.max(1); 2];
        self
    }

    /// Products a call of [`Self::products_g1`] runs in one command buffer.
    pub fn piece_g1(&self) -> usize {
        self.piece[0]
    }

    pub fn piece_g2(&self) -> usize {
        self.piece[1]
    }

    /// `out[i] = [scalars[i]] points[i]`, as a curve point and not limb for limb: the
    /// caller's sums end affine.
    pub fn products_g1(
        &self,
        points: &[Xyzz<RawFq>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq>>, ProveError> {
        self.products::<FftG1>(points, scalars)
    }

    pub fn products_g2(
        &self,
        points: &[Xyzz<RawFq2>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq2>>, ProveError> {
        self.products::<FftG2>(points, scalars)
    }

    fn products<G: FftGroup>(
        &self,
        points: &[Xyzz<G::Raw>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<G::Raw>>, ProveError>
    where
        G::Raw: glv::GlvField,
    {
        if points.len() != scalars.len() {
            return Err(cer_err(format!(
                "products over {}: {} points against {} scalars",
                G::OP,
                points.len(),
                scalars.len()
            )));
        }
        let per = self.piece[G::INDEX];
        let pso = &self.pso[G::INDEX];
        let b = G::Raw::b();
        let mut out = Vec::with_capacity(points.len());
        for (ci, (pts, scs)) in points.chunks(per).zip(scalars.chunks(per)).enumerate() {
            let n = pts.len();
            let s = self.scratch::<G>(n.max(per.min(points.len())))?;
            // SAFETY: room for `n` of each (`ProductScratch::cap`), and no command
            // buffer that reads or writes the scratch is in flight: it is this call's.
            let (src, ks) = unsafe {
                (
                    core::slice::from_raw_parts_mut(
                        s.src.contents().cast::<G::PackedPoint>().as_ptr(),
                        n,
                    ),
                    core::slice::from_raw_parts_mut(
                        s.ks.contents().cast::<PackedGlv>().as_ptr(),
                        n,
                    ),
                )
            };
            for (d, p) in src.iter_mut().zip(pts) {
                *d = G::pack(p);
            }
            for (d, k) in ks.iter_mut().zip(scs) {
                *d = G::split(k);
            }
            let p = FftParams {
                n: n as u32,
                ..Default::default()
            };
            // One product of the piece on the host, to hold the readback to.
            let at = check::spot(n, ci as u64 ^ (n as u64) << 32);
            let want = glv::mul(&pts[at], &scs[at]);
            let ran = autoreleasepool(|_| {
                crate::cb::with_retry(&self.queue, |queue| {
                    let cb = crate::cb::command_buffer(queue);
                    let enc = mtl::encoder(&cb);
                    enc.setComputePipelineState(pso);
                    mtl::set_buffer(&enc, 0, &s.src, 0);
                    mtl::set_buffer(&enc, 1, &s.dst, 0);
                    mtl::set_buffer(&enc, 2, &s.ks, 0);
                    set_params(&enc, 3, &p);
                    dispatch_1d(&enc, pso, n, THREADGROUP);
                    let token = self.seal.encode(&enc);
                    enc.endEncoding();
                    cb.commit();
                    self.seal.wait(&cb, token, PRODUCTS)?;
                    crate::cb::stored(&s.dst);
                    // SAFETY: the command buffer completed, and `n` points of this type
                    // is exactly what the kernel wrote.
                    let got: &[G::PackedPoint] = unsafe { read_back(&s.dst, n) };
                    let start = out.len();
                    for (i, g) in got.iter().enumerate() {
                        let q = G::unpack(g);
                        if !g.reduced() || !check::xyzz_on_curve(&q, b) {
                            out.truncate(start);
                            return Err(check::wrong(
                                PRODUCTS,
                                format!("product {i} is not on the curve"),
                            ));
                        }
                        out.push(q);
                    }
                    if !check::same_point(&out[start + at], &want) {
                        out.truncate(start);
                        return Err(check::wrong(
                            PRODUCTS,
                            format!("product {at} is not the host ladder's"),
                        ));
                    }
                    Ok(())
                })
            });
            self.idle[G::INDEX]
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(s);
            ran?;
        }
        Ok(out)
    }

    /// Scratch for `n` products: an idle one that has the room, or a new one.
    fn scratch<G: FftGroup>(&self, n: usize) -> Result<ProductScratch, ProveError> {
        let mut idle = self.idle[G::INDEX]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(at) = idle.iter().position(|s| s.cap >= n) {
            return Ok(idle.swap_remove(at));
        }
        drop(idle);
        let buf = |size: usize| {
            crate::alloc::shared(&self.device, crate::alloc::bytes(&[n.max(1), size])?)
        };
        Ok(ProductScratch {
            src: buf(G::SCRATCH)?,
            ks: buf(core::mem::size_of::<PackedGlv>())?,
            dst: buf(G::SCRATCH)?,
            cap: n,
        })
    }
}

/// [`FftGroup::PRODUCTS`], or `G16_METAL_PRODUCTS_G1` and `_G2` for a sweep.
fn product_budget<G: FftGroup>() -> usize {
    env_parse::<usize>(["G16_METAL_PRODUCTS_G1", "G16_METAL_PRODUCTS_G2"][G::INDEX])
        .unwrap_or(G::PRODUCTS)
        .max(1)
}

/// The primitive `2^bits`-th root of unity, the one `twiddle_table` raises to its powers.
fn primitive_root(bits: u32) -> Fr {
    let mut root = Fr::TWO_ADIC_ROOT_OF_UNITY;
    for _ in bits..Fr::TWO_ADICITY {
        root.square_in_place();
    }
    root
}

/// One thread of a piece, recomputed on the host and held to what the piece wrote.
///
/// The thread is [`check::spot`] of the piece's parameters, so every piece of a run
/// probes a fixed position and consecutive pieces probe different ones. Its butterflies
/// are the ones `fft_mix_impl` or `fft_mix_scale_impl` gives that thread, index for
/// index, computed from the piece's source with the host ladder and compared as points,
/// since the two ladders reach different representatives. What this catches that a
/// curve check cannot: a destination the GPU reported written and left holding the
/// previous pass's points, which are on the curve.
///
/// An input off the curve is an earlier pass's wrong store, not this piece's; the probe
/// stands aside and the scan over the finished blocks refuses it, so the re-run is of
/// the whole transform rather than eight of a piece that cannot come out right.
fn probe<G: FftGroup>(
    pass: &Pass,
    p: &FftParams,
    take: usize,
    curve_b: G::Raw,
) -> Result<(), ProveError> {
    let n = p.n as usize;
    // SAFETY: both buffers hold `n` points of this type; the source is read-only for the
    // round and the command buffer that wrote the destination has completed. `Packed`,
    // so every bit pattern is a value.
    let src: &[G::PackedPoint] = unsafe { read_back(pass.src, n) };
    let dst: &[G::PackedPoint] = unsafe { read_back(pass.dst, n) };
    let salt = (u64::from(p.n) << 40) ^ (u64::from(p.span) << 32) ^ u64::from(p.gid_off);
    let d = p.gid_off as usize + check::spot(take, salt);
    let half = n / 2;

    // `(lo, hi, twiddle on hi)`, in the kernels' index arithmetic.
    let mut butterflies: Vec<(usize, usize, Option<Fr>)> = Vec::with_capacity(2);
    if let Some(s) = pass.scale {
        butterflies.push((d, d + half, Some(s * pass.root.pow([d as u64]))));
    } else if p.span == 1 {
        butterflies.push((2 * d, 2 * d + 1, None));
    } else {
        let span = p.span as usize;
        let groups = half >> p.log_span;
        let g = d / (span - 1);
        let j = 1 + (d - g * (span - 1));
        let lo = (g << (p.log_span + 1)) + j;
        butterflies.push((lo, lo + span, Some(pass.root.pow([j as u64]))));
        if d < groups {
            let lo0 = d << (p.log_span + 1);
            butterflies.push((lo0, lo0 + span, None));
        }
    }

    for (lo, hi, w) in butterflies {
        if !src[lo].reduced() || !src[hi].reduced() {
            return Ok(());
        }
        let (u, t) = (G::unpack(&src[lo]), G::unpack(&src[hi]));
        if !check::xyzz_on_curve(&u, curve_b) || !check::xyzz_on_curve(&t, curve_b) {
            return Ok(());
        }
        let t = match w {
            Some(w) => glv::mul(&t, &w),
            None => t,
        };
        let u = match pass.scale {
            Some(s) => glv::mul(&u, &s),
            None => u,
        };
        let mut sum = u;
        sum.add_assign(&t);
        let mut diff = u;
        diff.add_assign(&Xyzz { y: t.y.neg(), ..t });
        for (i, want) in [(lo, sum), (hi, diff)] {
            if !dst[i].reduced() || !check::same_point(&G::unpack(&dst[i]), &want) {
                return Err(check::wrong(
                    GROUP_IFFT,
                    format!("point {i} of a {n}-point block is not the host butterfly's"),
                ));
            }
        }
    }
    Ok(())
}

/// Every point of every finished block, held to the curve. See the note on the attempt
/// loop in [`FftKernels::ifft_many`] for why once, at the end.
fn blocks_on_curve<G: FftGroup>(live: &[Block], curve_b: G::Raw) -> Result<(), ProveError> {
    for b in live {
        // SAFETY: the last round completed, and `n` points of this type is exactly what
        // its pass wrote into what is now `src`.
        let got: &[G::PackedPoint] = unsafe { read_back(&b.src, b.n) };
        let bad = got
            .par_iter()
            .position_any(|p| !p.reduced() || !check::xyzz_on_curve(&G::unpack(p), curve_b));
        if let Some(i) = bad {
            return Err(check::wrong(
                GROUP_IFFT,
                format!("point {i} of a {}-point block is not on the curve", b.n),
            ));
        }
    }
    Ok(())
}

/// `i` with its low `bits` bits reversed, the permutation `bit_reverse` (prepare.rs)
/// applies by swapping in place.
#[inline]
fn bit_reverse_index(i: usize, bits: u32) -> usize {
    ((i as u32).reverse_bits() >> (u32::BITS - bits)) as usize
}

/// `G16_METAL_FFT_MIN_BLOCK` overrides [`MIN_BLOCK`] for a sweep from the CLI. Nothing in
/// the workspace sets it: the tests move the crossover through
/// [`FftKernels::with_min_block`] instead.
fn env_min_block() -> usize {
    env_parse::<usize>("G16_METAL_FFT_MIN_BLOCK").unwrap_or(MIN_BLOCK)
}

/// `G16_METAL_FFT_BUDGET_G1` and `_G2` override [`FftGroup::BUDGET`] for one group and
/// `G16_METAL_FFT_BUDGET` overrides both, which is how the two were crossed from the CLI
/// without a rebuild. Split the same way and for the same reason as `G16_METAL_FFT_C_G1`:
/// the two groups do not have to move together, and the sweep in [`FftGroup::BUDGET`]
/// holds one of them still while the other moves. Floored at 1, since `run_round` advances
/// by at most the budget and a budget of 0 would hang the command.
fn env_budget(var: &str) -> Option<usize> {
    env_parse::<usize>(var)
        .or_else(|| env_parse::<usize>("G16_METAL_FFT_BUDGET"))
        .map(|n| n.max(1))
}

#[cfg(test)]
mod tests {
    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    use super::*;
    use crate::layout::PackedGlv;
    use snarkrs_ceremony::prepare::batch_to_affine;
    use snarkrs_ceremony::CpuGroupFft;
    use snarkrs_field::{AffineRepr, CurveGroup, Fq, G1Affine, G2Affine};
    use snarkrs_msm::GroupFft;

    /// Every width in [`CER_WINDOWS`] has a kernel pair, and both defaults are among them.
    /// Construction would catch a missing kernel, but only on a machine with a device;
    /// this runs anywhere.
    #[test]
    fn every_compiled_window_has_a_kernel_pair() {
        for c in CER_WINDOWS {
            for g in ["g1", "g2"] {
                assert!(
                    FFT_MSL.contains(&format!("FFT_KERNELS({g}_c{c},")),
                    "shaders/fft.metal has no FFT_KERNELS line for {g} c={c}, so \
                     fft_mix_{g}_c{c} does not exist and the pipeline will not build"
                );
            }
        }
        assert!(CER_WINDOWS.contains(&FFT_WINDOW_G1));
        assert!(CER_WINDOWS.contains(&FFT_WINDOW_G2));
    }

    /// The GLV constants live in two languages. `beta` is the one that can be wrong
    /// silently: a table entry decomposed against arkworks' lattice and a kernel that
    /// multiplies X by some other cube root of one still produces a point on the curve,
    /// in the right subgroup, and wrong.
    #[test]
    fn msl_declares_the_same_glv_constants() {
        let beta = <snarkrs_field::g1::Config as GLVConfig>::ENDO_COEFFS[0];
        let want = format!(
            "constant uint FQ_BETA[8] = {{ {} }};",
            PackedFq::from_fq(&beta)
                .v
                .iter()
                .map(|l| format!("0x{l:08x}u"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        assert!(
            FFT_MSL.contains(&want),
            "shaders/fft.metal does not contain the line:\n{want}"
        );
        for (name, want) in [
            ("GLV_WORDS", core::mem::size_of::<PackedGlv>() / 4),
            ("GLV_RECODE_BITS", 128),
        ] {
            let line = format!("#define {name} {want}");
            assert!(
                FFT_MSL.contains(&line),
                "shaders/fft.metal does not contain the line:\n{line}"
            );
        }
    }

    /// Deterministic draws, so a failure is reproducible without a seed to record. Same
    /// generator and same reason as `ceremony::tests::Lcg`.
    struct Lcg(u64);

    impl Lcg {
        fn word(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn fr(&mut self) -> Fr {
            let a = Fr::from(self.word());
            let b = Fr::from(self.word());
            let c = Fr::from(self.word());
            a * b + c
        }
    }

    /// `[k] G` in XYZZ with a deliberately non-trivial `ZZ`, so the butterflies see the
    /// spread of representatives a real transform hands them rather than a vector that is
    /// entirely `ZZ == 1`. `ZZ = u^2`, `ZZZ = u^3` keeps the `ZZ^3 == ZZZ^2` invariant.
    fn scaled_g1(k: Fr, u: u64) -> Xyzz<RawFq> {
        let p = (G1Affine::generator() * k).into_affine();
        let u = RawFq::from_fq(&Fq::from(u | 1));
        let zz = u.sqr();
        let zzz = zz.mul(u);
        Xyzz {
            x: RawFq::from_fq(&p.x).mul(zz),
            y: RawFq::from_fq(&p.y).mul(zzz),
            zz,
            zzz,
        }
    }

    fn scaled_g2(k: Fr, u: u64) -> Xyzz<RawFq2> {
        let p = (G2Affine::generator() * k).into_affine();
        let u = RawFq2 {
            c0: RawFq::from_fq(&Fq::from(u | 1)),
            c1: RawFq::ONE,
        };
        let zz = u.sqr();
        let zzz = zz.mul(u);
        Xyzz {
            x: RawFq2::from_fq2(&p.x).mul(zz),
            y: RawFq2::from_fq2(&p.y).mul(zzz),
            zz,
            zzz,
        }
    }

    /// `n` points with every fourth one the point at infinity.
    ///
    /// Infinity is a live input, not a defensive one: ptau section 12's `power+1` block is
    /// padded with it (prepare.rs), and after one butterfly it is also what a
    /// cancellation leaves behind, so it has to survive the ladder, the addition and the
    /// scaling pass.
    fn block_g1(seed: u64, n: usize) -> Vec<Xyzz<RawFq>> {
        let mut rng = Lcg(seed);
        (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    Xyzz::ZERO
                } else {
                    scaled_g1(rng.fr(), rng.word())
                }
            })
            .collect()
    }

    fn block_g2(seed: u64, n: usize) -> Vec<Xyzz<RawFq2>> {
        let mut rng = Lcg(seed);
        (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    Xyzz::ZERO
                } else {
                    scaled_g2(rng.fr(), rng.word())
                }
            })
            .collect()
    }

    /// `n` points with none at infinity, for the test that corrupts point 0 of a
    /// destination: a wrong word beside a zero `ZZ` is still the identity, so on
    /// `block_g1`'s inputs, where point 0 of a pass is often one, the fault would be
    /// harmless and nothing would need to notice it.
    fn dense_g1(seed: u64, n: usize) -> Vec<Xyzz<RawFq>> {
        let mut rng = Lcg(seed);
        (0..n).map(|_| scaled_g1(rng.fr(), rng.word())).collect()
    }

    fn kernels() -> Option<FftKernels> {
        // No device on a headless builder is a skip, not a failure, the same way the
        // artifact-gated tests in `msm.rs` skip.
        if mtl::system_default().is_none() {
            resources::skip("fft kernels: no Metal device");
            return None;
        }
        Some(FftKernels::new().expect("fft kernels"))
    }

    /// The comparison the byte-identity claim rests on: affine, which is canonical, and
    /// which is what `lagrange_evaluations` (prepare.rs) writes to the file.
    fn same_g1(got: &[Xyzz<RawFq>], want: &[Xyzz<RawFq>]) -> bool {
        batch_to_affine::<snarkrs_field::g1::Config>(got)
            == batch_to_affine::<snarkrs_field::g1::Config>(want)
    }

    fn same_g2(got: &[Xyzz<RawFq2>], want: &[Xyzz<RawFq2>]) -> bool {
        batch_to_affine::<snarkrs_field::g2::Config>(got)
            == batch_to_affine::<snarkrs_field::g2::Config>(want)
    }

    fn check_sealed_fft<G: FftGroup, A: PartialEq + std::fmt::Debug>(
        base: Vec<Vec<Xyzz<G::Raw>>>,
        normalize: fn(&[Xyzz<G::Raw>]) -> Vec<A>,
        want: Vec<Vec<A>>,
    ) {
        let k = FftKernels::new()
            .expect("native Metal replay test requires a device")
            .with_min_block(1)
            .with_budget(7);
        let original: Vec<_> = base.iter().map(|p| normalize(p)).collect();
        crate::cb::inject::check_replay(
            &k.queue,
            || {
                let mut got = base.clone();
                let result = k
                    .ifft_many::<G>(&mut got.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>());
                let normalized: Vec<_> = got.iter().map(|p| normalize(p)).collect();
                if result.is_err() {
                    assert_eq!(
                        normalized, original,
                        "failed FFT must not copy back partial results"
                    );
                }
                result.map(|_| normalized)
            },
            &want,
        );
    }

    #[test]
    fn sealed_replay_g1_concurrent_and_split_fft() {
        let base: Vec<_> = [4, 8, 16]
            .into_iter()
            .map(|n| block_g1(0x5eed_2910 + n as u64, n))
            .collect();
        let mut want = base.clone();
        for block in &mut want {
            CpuGroupFft.ifft_g1(block).unwrap();
        }
        let normalize = batch_to_affine::<snarkrs_field::g1::Config>;
        check_sealed_fft::<FftG1, _>(base, normalize, want.iter().map(|p| normalize(p)).collect());
    }

    #[test]
    fn sealed_replay_g2_concurrent_and_split_fft() {
        let base: Vec<_> = [4, 8, 16]
            .into_iter()
            .map(|n| block_g2(0x5eed_2920 + n as u64, n))
            .collect();
        let mut want = base.clone();
        for block in &mut want {
            CpuGroupFft.ifft_g2(block).unwrap();
        }
        let normalize = batch_to_affine::<snarkrs_field::g2::Config>;
        check_sealed_fft::<FftG2, _>(base, normalize, want.iter().map(|p| normalize(p)).collect());
    }

    /// Every submission can be replayed without advancing the round's source buffers.
    #[test]
    fn fft_submissions_recover_from_refusals() {
        use crate::cb::inject::{self, Fault};
        let Some(k) = kernels() else { return };
        let k = k.with_min_block(1);
        let pts = block_g1(0x5eed_2900, 16);
        let mut want = pts.clone();
        CpuGroupFft.ifft_g1(&mut want).unwrap();
        inject::arm(None);
        let mut got = pts.clone();
        k.ifft_g1(&mut got).unwrap();
        let calls = inject::calls();
        assert!(calls > 0);
        for fault in [Fault::Status, Fault::Ignored] {
            for at in 0..calls {
                let queue = k.queue.get();
                inject::arm_with(Some((at, fault)), false);
                let mut got = pts.clone();
                k.ifft_g1(&mut got).unwrap();
                assert!(inject::fired());
                assert_eq!(inject::calls(), calls + 1);
                assert!(same_g1(&got, &want));
                assert_eq!(
                    !std::ptr::eq(&*queue, &*k.queue.get()),
                    fault == Fault::Ignored
                );
                inject::arm(None);
            }
        }
        inject::arm_with(Some((0, Fault::Ignored)), true);
        let mut got = pts.clone();
        assert!(matches!(
            k.ifft_g1(&mut got),
            Err(ProveError::Device { .. })
        ));
        assert_eq!(inject::calls(), crate::cb::RETRIES);
        inject::arm(None);
        let mut got = pts;
        k.ifft_g1(&mut got).unwrap();
        assert!(same_g1(&got, &want));
    }

    /// A wrong store under a good token is refused and re-run: by the piece's probe when
    /// the probed thread wrote the wrong word, which costs one more wait, otherwise by
    /// the scan over the finished blocks, which re-runs the transform. Either way the
    /// answer is the CPU's. Wrong on every attempt, the call fails and the caller's
    /// points are as they were. No point at infinity in the inputs (see `dense_g1`);
    /// `an_all_infinity_block_stays_infinity` covers those.
    #[test]
    fn a_wrong_store_is_retried_by_the_fft() {
        use crate::cb::inject::{self, Fault};
        let Some(k) = kernels() else { return };
        let k = k.with_min_block(1).with_budget(7);
        let base: Vec<Vec<_>> = [4usize, 8, 16]
            .into_iter()
            .map(|n| dense_g1(0x5eed_2930 + n as u64, n))
            .collect();
        let mut want = base.clone();
        for block in &mut want {
            CpuGroupFft.ifft_g1(block).unwrap();
        }
        let run = |got: &mut Vec<Vec<Xyzz<RawFq>>>| {
            k.ifft_g1_many(&mut got.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>())
        };
        inject::arm(None);
        let mut got = base.clone();
        run(&mut got).unwrap();
        let calls = inject::calls();
        assert!(calls > 0);
        let (mut by_probe, mut by_scan) = (0, 0);
        for at in 0..calls {
            inject::arm_with(Some((at, Fault::WrongStore)), false);
            let mut got = base.clone();
            run(&mut got).unwrap();
            assert!(inject::fired(), "wait {at}");
            assert!(inject::calls() > calls, "wait {at}: no retry");
            if inject::calls() == calls + 1 {
                by_probe += 1;
            } else {
                by_scan += 1;
            }
            for (g, w) in got.iter().zip(&want) {
                assert!(same_g1(g, w), "wait {at}");
            }
            inject::arm(None);
        }
        eprintln!(
            "{calls} waits: {by_probe} wrong stores caught by the probe, {by_scan} by the scan"
        );

        inject::arm_with(Some((0, Fault::WrongStore)), true);
        let mut got = base.clone();
        assert!(matches!(run(&mut got), Err(ProveError::Device { .. })));
        assert!(inject::fired());
        for (g, b) in got.iter().zip(&base) {
            assert!(same_g1(g, b), "a failed call wrote its points");
        }
        inject::arm(None);
        let mut got = base.clone();
        run(&mut got).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!(same_g1(g, w));
        }
    }

    /// Every block size from 2^0 to 2^12, which is every size a ptau file below power 12
    /// contains and the shape of every pass count from zero to thirteen.
    fn product_kernels() -> Option<ProductKernels> {
        if mtl::system_default().is_none() {
            resources::skip("product kernels: no Metal device");
            return None;
        }
        Some(ProductKernels::new().expect("product kernels"))
    }

    /// The scalars the products run: the corners of the recoding and of the lattice, then
    /// `extra` of the whole field.
    fn product_scalars(seed: u64, extra: usize) -> Vec<Fr> {
        use ark_ff::UniformRand;
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let l = glv::LAMBDA;
        let mut v = vec![
            Fr::from(0u64),
            Fr::ONE,
            Fr::from(2u64),
            Fr::from(3u64),
            -Fr::ONE,
            -Fr::from(2u64),
            l,
            -l,
            l * l,
            l + Fr::ONE,
            Fr::from(u64::MAX),
            Fr::from(u128::MAX),
        ];
        v.extend((0..extra).map(|_| Fr::rand(&mut rng)));
        v
    }

    /// [`ProductKernels`] against the CPU's ladder in both groups: scalars of the whole
    /// field and the corners, a point at infinity every fifth, representatives that are
    /// not affine, in one command buffer and across several.
    #[test]
    fn products_match_the_cpu_ladder() {
        let Some(k) = product_kernels() else { return };
        let ks = product_scalars(0x5eed_4100, 90);
        let mut rng = Lcg(0x5eed_4101);
        let p1: Vec<Xyzz<RawFq>> = (0..ks.len())
            .map(|i| match i % 5 {
                4 => Xyzz::ZERO,
                _ => scaled_g1(rng.fr(), rng.word()),
            })
            .collect();
        let p2: Vec<Xyzz<RawFq2>> = (0..ks.len())
            .map(|i| match i % 5 {
                4 => Xyzz::ZERO,
                _ => scaled_g2(rng.fr(), rng.word()),
            })
            .collect();
        let want1: Vec<_> = p1.iter().zip(&ks).map(|(p, s)| glv::mul(p, s)).collect();
        let want2: Vec<_> = p2.iter().zip(&ks).map(|(p, s)| glv::mul(p, s)).collect();
        let mut k = k;
        for piece in [1 << 15, 7, 1] {
            k = k.with_piece(piece);
            assert!(
                same_g1(&k.products_g1(&p1, &ks).unwrap(), &want1),
                "{piece}"
            );
            assert!(
                same_g2(&k.products_g2(&p2, &ks).unwrap(), &want2),
                "{piece}"
            );
        }
        assert!(k.products_g1(&[], &[]).unwrap().is_empty());
        assert!(k.products_g2(&p2[..2], &ks[..3]).is_err());
    }

    /// A refused submission of [`ProductKernels`] is re-run from its inputs, on a new
    /// queue after an ignored one, and a store the device reported and did not make is
    /// refused by the readback's checks and re-run; wrong on every attempt, the call fails.
    #[test]
    fn product_submissions_recover() {
        use crate::cb::inject::{self, Fault};
        let Some(k) = product_kernels() else { return };
        let pts = vec![scaled_g1(Fr::from(7u64), 3), scaled_g1(Fr::from(9u64), 5)];
        let ks = &[Fr::from(11u64), product_scalars(0x5eed_4200, 1)[12]];
        let want: Vec<_> = pts.iter().zip(ks).map(|(p, s)| glv::mul(p, s)).collect();
        for fault in [Fault::Status, Fault::Ignored, Fault::WrongStore] {
            let queue = k.queue.get();
            inject::arm_with(Some((0, fault)), false);
            let got = k.products_g1(&pts, ks).unwrap();
            assert!(inject::fired());
            assert_eq!(inject::calls(), 2);
            assert!(same_g1(&got, &want));
            assert_eq!(
                !std::ptr::eq(&*queue, &*k.queue.get()),
                fault == Fault::Ignored
            );
            inject::arm(None);
        }
        for fault in [Fault::Ignored, Fault::WrongStore] {
            inject::arm_with(Some((0, fault)), true);
            assert!(matches!(
                k.products_g1(&pts, ks),
                Err(ProveError::Device { .. })
            ));
            assert_eq!(inject::calls(), crate::cb::RETRIES);
            inject::arm(None);
        }
        assert!(same_g1(&k.products_g1(&pts, ks).unwrap(), &want));
    }

    #[test]
    fn ifft_g1_matches_the_cpu_at_every_block_size() {
        let Some(k) = kernels() else { return };
        for bits in 0..=12u32 {
            let n = 1usize << bits;
            let mut got = block_g1(0x5eed_1000 + u64::from(bits), n);
            let mut want = got.clone();
            k.ifft_g1(&mut got).expect("ifft_g1");
            CpuGroupFft.ifft_g1(&mut want).expect("cpu ifft_g1");
            assert!(same_g1(&got, &want), "G1 block of 2^{bits} disagrees");
        }
    }

    #[test]
    fn ifft_g2_matches_the_cpu_at_every_block_size() {
        let Some(k) = kernels() else { return };
        for bits in 0..=10u32 {
            let n = 1usize << bits;
            let mut got = block_g2(0x5eed_2000 + u64::from(bits), n);
            let mut want = got.clone();
            k.ifft_g2(&mut got).expect("ifft_g2");
            CpuGroupFft.ifft_g2(&mut want).expect("cpu ifft_g2");
            assert!(same_g2(&got, &want), "G2 block of 2^{bits} disagrees");
        }
    }

    /// A block that is entirely the point at infinity, which is what `ptau new` produces
    /// before any contribution: `tau == 1` makes every input the generator and most
    /// outputs the identity. A ladder that starts its accumulator anywhere but infinity,
    /// or a butterfly that reads a zero `ZZ` as a real coordinate, fails here and nowhere
    /// else.
    #[test]
    fn an_all_infinity_block_stays_infinity() {
        let Some(k) = kernels() else { return };
        let n = 256;
        let mut got = vec![Xyzz::<RawFq>::ZERO; n];
        k.ifft_g1(&mut got).expect("ifft_g1");
        assert!(got.iter().all(|p| p.is_zero()), "infinity did not survive");
    }

    /// Every compiled window reaches the same points. The ladder is free to use any
    /// window because the exit is affine and canonical, and this is the assertion that
    /// says so rather than assuming it, which is also what makes a sweep of
    /// `G16_METAL_FFT_C_G1` a measurement rather than a correctness gamble.
    #[test]
    fn every_window_gives_the_same_points() {
        let Some(_) = kernels() else { return };
        let device = mtl::system_default().expect("device");
        let n = 512;
        let base_g1 = block_g1(0x5eed_3001, n);
        let base_g2 = block_g2(0x5eed_3002, n);

        let mut want_g1 = base_g1.clone();
        let mut want_g2 = base_g2.clone();
        CpuGroupFft.ifft_g1(&mut want_g1).expect("cpu ifft_g1");
        CpuGroupFft.ifft_g2(&mut want_g2).expect("cpu ifft_g2");

        for c in CER_WINDOWS {
            let mut k = FftKernels::with_device(device.clone()).expect("fft kernels");
            k.window_g1 = c;
            k.window_g2 = c;
            let mut got_g1 = base_g1.clone();
            let mut got_g2 = base_g2.clone();
            k.ifft_g1(&mut got_g1).expect("ifft_g1");
            k.ifft_g2(&mut got_g2).expect("ifft_g2");
            assert!(same_g1(&got_g1, &want_g1), "G1 disagrees at c={c}");
            assert!(same_g2(&got_g2, &want_g2), "G2 disagrees at c={c}");
        }
    }

    /// The `gid_off` split, which no block a unit test can afford to run would reach on
    /// its own: the shipped budget is 2^17 threads and the largest block here is 2^12
    /// points, so without [`FftKernels::with_budget`] every pass fits in one command
    /// buffer and the offset is always zero.
    ///
    /// 7 and 100 are deliberately not divisors of anything: they split every pass at a
    /// different point inside its groups, so a `gid_off` applied to the wrong side of the
    /// group/position split, or a piece that silently re-runs the butterflies the previous
    /// one already did, comes out as a wrong point rather than as luck.
    #[test]
    fn a_pass_split_across_command_buffers_agrees() {
        let Some(_) = kernels() else { return };
        let device = mtl::system_default().expect("device");
        // 2^10 rather than the 2^12 the size sweep uses, because a budget of 1 means one
        // command buffer per butterfly and 2^12 would be 30,000 of them.
        let n = 1 << 10;
        let base = block_g1(0x5eed_5000, n);
        let mut want = base.clone();
        CpuGroupFft.ifft_g1(&mut want).expect("cpu ifft_g1");

        for budget in [1usize, 7, 100, 1 << 9] {
            let k = FftKernels::with_device(device.clone())
                .expect("fft kernels")
                .with_budget(budget);
            let mut got = base.clone();
            k.ifft_g1(&mut got).expect("ifft_g1");
            assert!(same_g1(&got, &want), "budget {budget} disagrees");
        }
    }

    /// Every way [`window_runs`] cuts a ladder covers each window once, in order, a
    /// window at least a dispatch.
    #[test]
    fn window_runs_cover_every_window_once() {
        for c in CER_WINDOWS {
            let nw = GLV_RECODE_BITS.div_ceil(c);
            for runs in 1..=nw as usize + 3 {
                let bounds = window_runs(c, runs);
                assert_eq!(bounds.len(), runs.min(nw as usize) + 1, "c={c} runs={runs}");
                assert_eq!((bounds[0], *bounds.last().unwrap()), (0, nw));
                assert!(bounds.windows(2).all(|w| w[0] < w[1]), "{bounds:?}");
            }
        }
    }

    /// A pass cut in time (`fft_cut_impl`, [`FftKernels::dispatch_cut`]) against the CPU,
    /// which no block a unit test can afford reaches on its own: both groups, blocks of
    /// 1 to 2^9 points side by side with points at infinity among them (the first of each
    /// and every fourth), so a batch holds a pass with no ladder, mix passes and a fused
    /// one; cut into one dispatch (the whole ladder through the cut kernel), two, three,
    /// five and a window each; and under budgets that put a block's pass in a batch, split
    /// it across several and leave a thread a batch.
    #[test]
    fn a_pass_cut_in_time_matches_the_cpu() {
        let Some(_) = kernels() else { return };
        let device = mtl::system_default().expect("device");
        let sizes_g1 = [1usize, 2, 4, 8, 64, 512];
        let sizes_g2 = [1usize, 2, 4, 16, 128];
        let base_g1: Vec<_> = (sizes_g1.iter())
            .map(|&n| block_g1(0x5eed_6000 + n as u64, n))
            .collect();
        let base_g2: Vec<_> = (sizes_g2.iter())
            .map(|&n| block_g2(0x5eed_6100 + n as u64, n))
            .collect();
        let mut want_g1 = base_g1.clone();
        let mut want_g2 = base_g2.clone();
        for b in &mut want_g1 {
            CpuGroupFft.ifft_g1(b).expect("cpu ifft_g1");
        }
        for b in &mut want_g2 {
            CpuGroupFft.ifft_g2(b).expect("cpu ifft_g2");
        }
        for (runs, budget) in [
            (1usize, None),
            (2, None),
            (3, Some(100usize)),
            (5, Some(7)),
            (usize::MAX, None),
            (2, Some(1)),
        ] {
            let mut k = FftKernels::with_device(device.clone())
                .expect("fft kernels")
                .with_min_block(1)
                .with_runs(runs);
            if let Some(budget) = budget {
                k = k.with_budget(budget);
            }
            let mut got = base_g1.clone();
            k.ifft_g1_many(&mut got.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>())
                .expect("ifft_g1_many");
            for (g, w) in got.iter().zip(&want_g1) {
                assert!(same_g1(g, w), "G1 2^{} at {runs} runs", g.len().ilog2());
            }
            // A buffer a butterfly of G2 is a long test and adds nothing to G1's.
            if budget == Some(1) {
                continue;
            }
            let mut got = base_g2.clone();
            k.ifft_g2_many(&mut got.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>())
                .expect("ifft_g2_many");
            for (g, w) in got.iter().zip(&want_g2) {
                assert!(same_g2(g, w), "G2 2^{} at {runs} runs", g.len().ilog2());
            }
        }
        // Every compiled window's cut kernel, each with its own window count.
        for c in CER_WINDOWS {
            let mut k = FftKernels::with_device(device.clone())
                .expect("fft kernels")
                .with_runs(3);
            k.window_g1 = c;
            k.window_g2 = c;
            let (mut got_g1, mut got_g2) = (base_g1[5].clone(), base_g2[4].clone());
            k.ifft_g1(&mut got_g1).expect("ifft_g1");
            k.ifft_g2(&mut got_g2).expect("ifft_g2");
            assert!(same_g1(&got_g1, &want_g1[5]), "G1 disagrees at c={c}");
            assert!(same_g2(&got_g2, &want_g2[4]), "G2 disagrees at c={c}");
        }
    }

    /// A batch cut in time is run again from its top dispatch when any of its command
    /// buffers is refused, comes back without its token or has a dispatch dropped, and
    /// when a store under a good token is wrong: a later dispatch adds to what the one
    /// before left, so nothing less than the batch can be repeated. Refused every time,
    /// the call fails and the caller's points are as they were.
    #[test]
    fn a_cut_batch_is_run_again_from_its_top() {
        use crate::cb::inject::{self, Fault, Rest};
        let Some(k) = kernels() else { return };
        let k = k.with_min_block(1).with_runs(3);
        let base: Vec<Vec<_>> = [4usize, 8, 32]
            .into_iter()
            .map(|n| dense_g1(0x5eed_6200 + n as u64, n))
            .collect();
        let mut want = base.clone();
        for block in &mut want {
            CpuGroupFft.ifft_g1(block).unwrap();
        }
        let run = |got: &mut Vec<Vec<Xyzz<RawFq>>>| {
            k.ifft_g1_many(&mut got.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>())
        };
        let same = |got: &[Vec<Xyzz<RawFq>>], want: &[Vec<Xyzz<RawFq>>]| {
            got.iter().zip(want).all(|(g, w)| same_g1(g, w))
        };
        inject::arm(None);
        let mut got = base.clone();
        run(&mut got).unwrap();
        assert!(same(&got, &want));
        let (calls, dispatches) = (inject::calls(), inject::dispatches());
        // Five rounds, the first with one batch of one buffer (a fused pass alone takes
        // two) and the rest with three each.
        assert!(calls >= 13, "{calls} waits");
        for fault in [
            Fault::Status,
            Fault::Ignored,
            Fault::Stale,
            Fault::MissingToken,
            Fault::WrongStore,
        ] {
            for at in 0..calls {
                inject::arm_with(Some((at, fault)), false);
                let mut got = base.clone();
                run(&mut got).unwrap();
                // A token goes missing at its encode, by the waits made before it, and a
                // batch encodes all of its buffers before it waits on one: only its
                // first's can. The dropped dispatches below take the token of the others.
                let fired = inject::fired();
                assert!(
                    fired || fault == Fault::MissingToken,
                    "wait {at}, {fault:?}"
                );
                assert!(
                    !fired || inject::calls() > calls,
                    "wait {at}, {fault:?}: no retry"
                );
                assert!(same(&got, &want), "wait {at}, {fault:?}");
                inject::arm(None);
            }
        }
        for rest in [Rest::Buffer, Rest::Attempt] {
            for at in 0..dispatches {
                inject::arm_cut(at, rest);
                let mut got = base.clone();
                run(&mut got).unwrap();
                assert!(inject::fired(), "dispatch {at}, {rest:?}");
                assert!(inject::calls() > calls, "dispatch {at}, {rest:?}: no retry");
                assert!(same(&got, &want), "dispatch {at}, {rest:?}");
                inject::arm(None);
            }
        }
        inject::arm_with(Some((0, Fault::Status)), true);
        let mut got = base.clone();
        assert!(matches!(run(&mut got), Err(ProveError::Device { .. })));
        assert!(same(&got, &base), "a failed call wrote its points");
        inject::arm(None);
        let mut got = base.clone();
        run(&mut got).unwrap();
        assert!(same(&got, &want));
    }

    /// A block that is not a power of two, and one past the two-adic subgroup, are refused
    /// rather than transformed into something plausible. `lagrange_evaluations` checks both
    /// before it gets here, so this is the backend refusing to trust its caller.
    #[test]
    fn a_bad_block_length_is_refused() {
        let Some(k) = kernels() else { return };
        let mut a = block_g1(0x5eed_4000, 3);
        assert!(k.ifft_g1(&mut a).is_err(), "3 points is not a power of two");
    }
}
