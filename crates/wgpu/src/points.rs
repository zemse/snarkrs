//! Stages 5 to 9, back half: the five point kernels of one curve, their buffers, and the
//! host tail.
//!
//! [`crate::gen::points`] is the WGSL and carries the algorithm. This file owns the shapes:
//! how big a bucket array is, where the spill slots live, how many `ones` groups to run, and
//! the Horner combination the device deliberately does not do.
//!
//! # One implementation, two groups
//!
//! [`MsmPointsG1`] and [`MsmPointsG2`] are two instantiations of [`MsmPoints`], not two
//! copies of it. The only things that differ are the WGSL the generator emits, the byte
//! strides that come with it, and the arkworks projective type the readback decodes into,
//! which is what [`PointCurve`] carries. Four of a proof's five MSMs are G1 (A, B-G1, L and
//! H) and one is G2, so a bug fixed in one place is a bug fixed for all five.
//!
//! # What the device does and what the host does
//!
//! On the device: bucket accumulation over fixed-length slices, the spill merge, the
//! per-window reduction and the sum of the bases whose scalar is 1. On the host: the Horner
//! combination of `n_windows` points and the sum of at most 218 `ones` partials
//! ([`ones_groups_for`]), so `n_windows - 1 + ones_groups` additions, at most 302 against
//! tens of millions on the device. It is where ZPrize, heliax and `snarkrs-metal` all
//! independently left the window tail, for the same reason: compiling a shader containing
//! `add_points` at the tail costs more than the readback plus the additions.
//!
//! # One readback, and G2's 256-byte point makes it free
//!
//! `msm_reduce_*` writes `n_windows` points and `msm_ones_*` writes `ones_groups` points, and
//! both go into **one** buffer, so the whole result of an MSM is one `copy_buffer_to_buffer`
//! and one `mapAsync`. One MSM is therefore `n_windows * reduce_groups + ones_groups` points,
//! and at most [`SUB_MSM_READBACK_G1`] or [`SUB_MSM_READBACK_G2`] bytes: 237 KiB for a proof
//! whose five MSMs are one sub-MSM each. Design §3's 64 KiB per-proof budget does not hold
//! and is not the bound;
//! `tests/proof.rs::a_whole_proof_submits_once_for_h_then_per_msm_slab_and_the_readback_is_bounded`
//! derives the two constants from the planners and asserts every artifact's readback
//! against them.
//!
//! The two bindings are windows into that one buffer at different offsets, and a storage
//! binding offset must be a multiple of `minStorageBufferOffsetAlignment`, which is **256** in
//! every browser and never improves. An `Xyzz<Fq2>` is exactly 256 bytes, so
//! `n_windows * 256` is aligned for free. It is not free for G1, whose point is 128 bytes, so
//! [`PointBuffers::new`] rounds the offset up rather than relying on the coincidence.
//!
//! # Nothing here trusts a buffer to be the right size
//!
//! WebGPU returns zero for an out-of-range storage read and drops an out-of-range storage
//! write, both silently, so a short bucket array is a wrong point and not an error. Every
//! bind function checks every buffer against the plan it was built from, and
//! `tests/msm_g1.rs` and `tests/msm_g2.rs` pre-fill every output with a sentinel and assert
//! the slack survives.

use std::marker::PhantomData;
use std::ops::Range;

use ark_ff::AdditiveGroup;
use snarkrs_field::{AffineRepr, CurveGroup, Fq, Fq2, G1Projective, G2Projective, Zero};
use snarkrs_gpu_layout::{PackedFq, PackedFq2, LIMBS};
use snarkrs_groth16::{json, ProveError};

use crate::device::{bad, WgpuBackend};
use crate::gather::storage_entry;
use crate::gen::field::Variant;
use crate::gen::msm::BIND_PARAMS;
use crate::gen::points as wgsl;
use crate::msm::{storage_buffer, DigitPlan, MsmParams, Work, RECODE_BITS};
use crate::params::ParamRing;
use crate::pipelines::Kernels;

/// `u32` words in one `Xyzz<Fq>`: four `Fq` of eight limbs, 128 bytes.
const XYZZ_G1_WORDS: usize = 4 * LIMBS;
/// `u32` words in one `Xyzz<Fq2>`: four `Fq2` of two `Fq` of eight limbs, 256 bytes.
const XYZZ_G2_WORDS: usize = 4 * 2 * LIMBS;

/// A storage binding offset must be a multiple of this, in every browser, at every tier,
/// forever. The design calls it physics.
const BINDING_ALIGN: u64 = 256;

// ---------------------------------------------------------------------------
// Slice length and ones groups
// ---------------------------------------------------------------------------

// The slice length's constants live on `gen::points::Curve`, because they are measured per
// curve and a plan that took one curve's against another curve's module would be a silently
// wrong point rather than an error. `Curve::slice_len` carries both sweeps.

/// The shortest slice [`slice_len_for`] gives. Each halving doubles the spill slots and
/// the merge's walk over a bucket's slices, and at 16 a chain is already 1.3 ms over G1 and
/// 4.6 over G2, less than the reduce behind it. A floor of 32 measured `js_1x1_d8` at 53.6
/// ms against 45.8 and `rsa2048` at 160.6 against 168.3: `rsa2048`'s witness has 474 of
/// its 5,254 general scalars within 2^128 of the modulus, which share one bucket in every
/// window but the lowest, and the merge walks that bucket's slices in one lane. The floor
/// stays at 16 for the witnesses that have no such run; a witness loses to the fixed 128
/// only where more than about 15% of its general scalars share a bucket.
const SLICE_MIN: u32 = 16;

/// Entries one thread of `msm_segmented_*` owns on a plan of `n_windows` windows of `cap`
/// entries: the shortest slice that keeps the pass at the first of
/// [`wgsl::Curve::chains`] it can without passing [`wgsl::Curve::slice_max`], no shorter
/// than `SLICE_MIN`, and [`wgsl::Curve::slice_len`] where none can.
///
/// A thread is one serial chain of `slice_len` mixed additions, so a pass the device runs
/// side by side costs its chain and not its entries, and the shortest chain is the one
/// that just fits. A few hundred threads over and the device runs a second chain behind
/// the first: the rule this replaced halved the slice from 128 while the pass had fewer
/// threads than `fill`, which left a G2 pass anywhere from 8,250 to 16,500 threads against
/// a step near 11,600, and a G1 one from 14,000 to 28,000 against a step near 23,200. B's
/// G2 accumulation under both rules, and the whole proof, whose G1 jobs move with it,
/// Chrome 157 on an M2 Max, both builds interleaved in both orders, milliseconds:
///
/// ```text
///                   entries       halving              this rule
/// circuit          a window   slice  threads  proof   slice  threads  proof
/// js_2x2_d16          6,483      16   12,992   61.4      20   10,400   57.5
/// js_2x2_d32         11,571      32   11,584  72|79      36   10,304   71.7
/// tornado            18,172      64    9,088   92.2      56   10,400   87.0
/// railgun-13x01      42,846      64   13,400  205.0      83   10,340  190.4
/// js_8x8_d32         45,393      64   14,200  171.7      88   10,320  159.9
/// js_16x16_d32       90,489     128   14,140  265.5     101   17,920  249.1
/// ```
///
/// `js_16x16_d32`'s is the one here too long for one chain, and runs in two; its row is
/// the lower quartile, the sessions at load 8 to 13.
///
/// A function of the plan alone, so under [`Work::Constant`] it follows the key.
pub fn slice_len_for(curve: wgsl::Curve, n_windows: u32, cap: u32) -> u32 {
    for &chain in curve.chains {
        // Slices a window may have for the pass to stay at `chain` threads.
        let slices = (chain / n_windows.max(1)).max(1);
        let l = cap.div_ceil(slices);
        if l <= curve.slice_max {
            return l.max(SLICE_MIN);
        }
    }
    curve.slice_len
}

/// Spill slots the merge clears per chain step once it fills the device: 43 to 46 ns a slot
/// over G1 and 134 to 136 over G2 on plans of 139,000 to 277,000 slots.
const MERGE_FILL: f64 = 2000.0;

/// Chain steps a reduce thread owes per bucket of its segment, beside the `12 + c` of its
/// `pt_mul_small` and tree at window width `c`. The reduce does not depend on the scalar
/// count: 2.30 ms over G1 at c = 8 (two buckets a thread), 2.86 at 9, 3.86 at 10, 6.52 at
/// 13 (16, four groups a window) and 18.9 at 16 (64, eight groups), 3.3 times each over G2.
const REDUCE_STEPS_PER_BUCKET: f64 = 3.1;

/// Chain steps of the `ones` pass: 0.6 to 0.8 ms over G1 and 1.9 to 2.7 over G2 on a
/// witness with few ones. The same at every width, so it moves no choice of one.
const ONES_STEPS: f64 = 8.0;

/// Estimated microseconds of one job's point stage over `m` general scalars at window
/// width `c`: the accumulation at [`slice_len_for`]'s length, the merge, the reduce and the
/// ones pass. What [`crate::msm::window_size_for`] minimises over `c`.
///
/// Every term is a count of chain steps of [`wgsl::Curve::step_us`], because every one of
/// the four kernels is latency bound until its pass fills the device:
///
/// * accumulation: `slice_len * hypot(1, threads / fill)`, see [`wgsl::Curve::fill`], and
///   no more than [`wgsl::Curve::chain_us`] a step on a pass [`slice_len_for`] kept at
///   the first of [`wgsl::Curve::chains`], which the fit read through the step.
/// * merge: the longer of the walk over the fattest bucket's slices, two additions each,
///   and its slots over `MERGE_FILL`. The fattest bucket of uniform digits is one of the
///   top window's, which has only `RECODE_BITS - (W - 1) * c` bits: two buckets holding
///   half the scalars each at c = 11, the cliff the model exists to stay off.
/// * reduce: `REDUCE_STEPS_PER_BUCKET` and [`reduce_groups_for`]'s segment.
///
/// Against the timed passes it was fitted to, five circuits from 2^12 to 2^17 at widths 5,
/// 8, 13 and 16 and slices 16 to 128: the accumulation within 7% RMS over 219 G1 passes
/// and 10% over 61 G2 ones, the reduce within 5% and 8%, the merge within 35% and 42%
/// (it is the one term that follows the witness). Summed over the five jobs it reads the
/// whole stage 10% high in the median, the timed passes overlapping on the device, and
/// between 17% low and 24% high over 81 (circuit, width, slice) points.
///
/// Fitted to variable work and used for both. A constant-work reduce is dearer than this
/// says, 7.6, 18.7 and 52 ms over G1 at c = 8, 13 and 16 on `js_8x8_d32` (27, 27 and 76
/// over G2), which puts a lone G1 job's move from 13 to 16 nearer 825,000 scalars than
/// the 524,288 it gets; no artifact here has a plan between the two.
pub fn stage_us(curve: wgsl::Curve, m: usize, c: u32) -> f64 {
    let w = RECODE_BITS.div_ceil(c);
    let top_bits = RECODE_BITS - (w - 1) * c;
    let top_buckets = (1u64 << (top_bits.min(c) - 1)) as f64;
    let n_buckets = 1u32 << (c - 1);
    let cap = u32::try_from(m).unwrap_or(u32::MAX).max(1);
    let l = slice_len_for(curve, w, cap);
    let threads = f64::from(w) * f64::from(cap.div_ceil(l));
    let mut per_step = 1f64.hypot(threads / f64::from(curve.fill));
    if threads <= f64::from(curve.chains[0]) {
        per_step = per_step.min(f64::from(curve.chain_us) / f64::from(curve.step_us));
    }
    let accumulate = f64::from(l) * per_step;
    let merge =
        (2.0 * (m as f64 / top_buckets / f64::from(l) + 1.0)).max(2.0 * threads / MERGE_FILL);
    let tg = curve.wg.tg;
    let segment = f64::from(n_buckets) / f64::from(tg * reduce_groups_for(w, n_buckets, tg));
    let reduce = 12.0 + f64::from(c) + REDUCE_STEPS_PER_BUCKET * segment;
    f64::from(curve.step_us) * (accumulate + merge + reduce + ONES_STEPS)
}

/// Scalars a thread of `msm_ones_*` scans on a range short enough to leave the device
/// threads to spare. Its chain is the ones among them and then the six additions of the
/// workgroup's tree, so fewer shorten nothing that shows and every group is a point the
/// host adds: `sha256` (59,170 wires, 42% ones) proves in 63.1 ms at 64, 47.7 at 16, 45.2
/// at 8 and 44.8 at 4, Chrome 157 on an M2 Max.
const ONES_SCAN: u32 = 8;

/// Workgroups in `msm_ones_*`: [`ONES_SCAN`] scalars a thread until the pass has
/// [`wgsl::Curve::fill`] threads, and then as many as the range leaves each.
///
/// The pass is latency bound like the other four, and its chain is the ones a thread
/// meets: at 64 scalars a thread and 64 groups a bit-heavy witness had every thread add
/// about thirty bases in series on a device a quarter full. `keccak256`'s four passes
/// (240,257 wires, 45% ones) with every job at one count, each in a timed pass of its
/// own, milliseconds, and what the host then spends adding the partials:
///
/// ```text
/// groups a job        59     118     235     470     939
/// A, G1             5.09    3.34    2.52    3.49    4.50
/// B, G2            12.33    8.91   10.03   13.72   19.22
/// B, G1             4.04    2.85    1.94    2.71    3.87
/// L, G1             6.09    3.47    2.48    4.62    4.69
/// host combine      0.72    1.17    2.03    3.79    7.23
/// ```
///
/// Each curve is best where its threads are about its `fill`, 218 groups over G1 and 128
/// over G2, and past it the pass costs its entries. The whole proof at that cap, at three
/// quarters of it and at one and a half times: 93.9, 94.3 and 98.8 ms on `keccak256`
/// against 103.7 at 64 groups, 129.1, 130.3 and 135.4 on `rsa2048` against 148.8.
///
/// What a thread runs without a break is its scan, and that has a ceiling which is not
/// about speed, as the accumulation's slice has ([`wgsl::Curve::slice_max`]): macOS cuts
/// short a submission that holds the GPU too long and loses the device to a thread that
/// does. The scan is `n` over the pass's threads, and this rule never gives fewer threads
/// than the 64 groups of 64 scalars a thread it replaced, at any `n` (`tests/msm_g1.rs`
/// holds it to that), so no thread scans more than it did: 79 scalars over G1 and 134
/// over G2 on `anon-aadhaar`'s 1,101,048 wires where both scanned 269. Every submission
/// of every artifact is as long as it was or shorter, native wgpu, median of nine, old
/// rule and new in one binary: `anon-aadhaar` 220, 124 and 124 ms to 160, 124 and 124,
/// `rsa2048` 118 to 97, `keccak256` 75 to 65, `sha256` 48 to 29, `railgun-13x01` 160 to
/// 154, `js_16x16_d32` 164 and 44 to 158 and 44. It is not `slice_max`'s bound: past
/// 1,048,576 positions over G2 (3,571,712 over G1) a thread scans more than the 128 (256)
/// an accumulation slice may hold, and on a range of nothing but ones adds that many.
///
/// Floored at 1 because a dispatch of zero workgroups writes nothing and the host would
/// then read a stale slot. Zero where the plan has no ones pass
/// ([`DigitPlan::ones_pass`]): the pass is not dispatched, has no window in the results
/// buffer and is never read. Public so the readback ceiling in `tests/proof.rs` can be
/// derived from it rather than retyped.
pub fn ones_groups_for(n: u32, curve: wgsl::Curve, tg: u32, ones_pass: bool) -> u32 {
    if !ones_pass {
        return 0;
    }
    n.div_ceil(tg * ONES_SCAN)
        .clamp(1, (curve.fill / tg).max(1))
}

/// Spill slots one thread of `msm_fold_*` takes per level: the constant-work merge, whose
/// shape follows the key rather than which buckets the digits landed in.
///
/// `snarkrs-metal` swept 4, 8, 16 and 32 at 2^18 and 8 tied 4 with two fewer levels. Here
/// `tests/constant_work.rs::constant_work_phase_occupancy` under `G16_WGPU_MSM_FOLD` read
/// the G1 fold at 2^18 as 24.0 to 26.9 ms over six levels of 8 and 26.8 to 28.3 over four
/// of 16, and the G2 fold at 103 either way, so 8 stays. The override must be at least 4,
/// so every level shrinks the slot count: at 2 or 3 a level of `m` slots can emit `m`
/// again and the tree never ends.
const FOLD_LEN: u32 = 8;

fn fold_len() -> u32 {
    std::env::var("G16_WGPU_MSM_FOLD")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|v| *v >= 4)
        .unwrap_or(FOLD_LEN)
}

/// Workgroups the reduce's dispatch grows towards by splitting each window across several.
///
/// One workgroup per window is 20 workgroups at c = 13 on a device of 38 cores, each
/// thread a dependent chain of 64 full additions and then a seven-level tree: latency, not
/// work. `tests/msm_trace.rs` read the reduce of a 2^19 piece at 11.7 ms in G1 and 57 in
/// G2 (161 before `fq2_mul` went through one call site), flat in `n` from 2^18 up, and a
/// 2^22 proof at the floor runs 36 of them. `snarkrs-metal`'s `reduce_groups` is the same
/// split. Each window's buckets are cut into `reduce_groups` contiguous chunks, a
/// workgroup each, every thread's segment indexed from the window's first bucket so the
/// `P + lo * Q` identity holds, and the host adds a window's partials before its Horner
/// step. Swept on that piece under `G16_WGPU_MSM_RG`, milliseconds per reduce:
///
/// ```text
/// groups per window      1      2      4      8     16     32
/// msm_reduce_g1       11.8    8.2    6.8   11.2   17.0   25.7
/// msm_reduce_g2       54.6   32.9   22.3   31.6   39.7   58.6
/// ```
///
/// Both curves bottom at 4, which is 80 workgroups, about two per core, and both climb
/// from there: every extra group costs each of its threads the `pt_mul_small` by its
/// segment's start and the host one addition, so past the point where the cores are busy
/// more groups is more tax. A target in threads (Metal's 8,192) puts the G2 reduce at 8
/// and the G1 at 4 here, because their widths differ; the target is therefore in
/// workgroups, which is what the measurement is about. Groups double until the next
/// doubling would pass this many or leave a thread under [`REDUCE_MIN_SEGMENT`] buckets,
/// so a small key (c = 8, 128 buckets) stays at one group. The whole 2^22 stage at the
/// floor: 5,035 ms at 1 group, 4,593 at 4. `G16_WGPU_MSM_RG` forces the count.
const REDUCE_TARGET_GROUPS: u32 = 128;

/// Buckets a reduce thread keeps at least, whatever the group count. The table above
/// bottoms at 8 buckets a thread over G1 (then 128 threads a workgroup) and 16 over G2,
/// and both climb one halving later, where the `pt_mul_small` by the segment's start is
/// most of what a thread does. Metal floors at 2.
const REDUCE_MIN_SEGMENT: u32 = 8;

/// Bytes one G1 sub-MSM reads back at most: the most window partials any `c` in
/// [`crate::msm::window_size`]'s range gives (16 windows of 8 groups at c = 16), rounded up
/// to the binding alignment, plus [`ones_groups_for`]'s most, 218 partials, at 128 bytes a
/// point. A small key's c = 3 gives 85 partials and stays under it.
pub const SUB_MSM_READBACK_G1: u64 = 16 * 1024 + 218 * 128;

/// The G2 twin of [`SUB_MSM_READBACK_G1`], at 256 bytes a point and 128 ones partials.
pub const SUB_MSM_READBACK_G2: u64 = 64 * 1024;

/// Workgroups per window in `msm_reduce_*` for a plan of `n_windows` by `n_buckets` at
/// `tg` threads a workgroup. Public so the readback ceiling in `tests/proof.rs` can be
/// derived from it rather than retyped.
pub fn reduce_groups_for(n_windows: u32, n_buckets: u32, tg: u32) -> u32 {
    if let Some(g) = std::env::var("G16_WGPU_MSM_RG")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|g| *g > 0)
    {
        return g.min(n_buckets.max(1));
    }
    let mut g = 1u32;
    while n_buckets / (2 * g) >= REDUCE_MIN_SEGMENT * tg
        && n_windows * 2 * g <= REDUCE_TARGET_GROUPS
    {
        g *= 2;
    }
    g
}

// ---------------------------------------------------------------------------
// The shape of one MSM's point stages
// ---------------------------------------------------------------------------

/// Everything the point kernels need that the [`DigitPlan`] does not already say.
///
/// Derived once from the digit plan and the base offset, so the five kernels, the five
/// allocations and the host tail cannot disagree about `slices` in particular, which appears
/// in the segmented pass's thread count, the spill array's length and the merge's slot
/// arithmetic. Getting it wrong in one of the three is a silently wrong point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointPlan {
    base_off: u32,
    slice_len: u32,
    slices: u32,
    ones_groups: u32,
    tg: u32,
    /// Slots per `msm_fold_*` thread under [`Work::Constant`], 0 under [`Work::Variable`],
    /// whose merge is `msm_merge_*`. On the plan so a pooled scratch built at one fold
    /// length is not reused at another.
    fold_len: u32,
    /// Workgroups per window in the reduce, [`reduce_groups_for`]. On the plan for the
    /// same reason as `fold_len`: it sizes the results buffer.
    reduce_groups: u32,
    /// The digit plan's work mode, which picks the accumulation kernel: `msm_segmented_*`
    /// on a variable plan, `msm_segmented_constant_*` on a constant one.
    work: Work,
}

impl PointPlan {
    /// Plans the point stages for `digits`, reading bases from `base_off`, at
    /// [`slice_len_for`]'s slice length.
    ///
    /// `tg` is the reduction workgroup size, which sets `ones_groups` with the curve's
    /// `fill`. It must be the `tg` the module was generated at; [`MsmPoints::plan_points`]
    /// passes its own and its own curve, so a caller who goes through the module cannot get
    /// either pair wrong.
    pub fn new(
        digits: &DigitPlan,
        base_off: u32,
        tg: u32,
        curve: wgsl::Curve,
    ) -> Result<Self, ProveError> {
        let slice_len = slice_len_for(curve, digits.n_windows(), digits.cap());
        Self::with_slice_len(digits, base_off, tg, curve, slice_len)
    }

    /// Same, at a forced slice length. For the sweeps in `tests/msm_g1.rs`.
    pub fn with_slice_len(
        digits: &DigitPlan,
        base_off: u32,
        tg: u32,
        curve: wgsl::Curve,
        slice_len: u32,
    ) -> Result<Self, ProveError> {
        if slice_len == 0 {
            return Err(bad(
                "slice_len 0 would give every thread no work and no bound",
            ));
        }
        if tg == 0 {
            return Err(bad("a reduction workgroup of 0 threads is not a thing"));
        }
        // At least one slice per window even when the window is empty: the segmented pass
        // tags its spill slots before it tests for an empty window, and a window with no
        // slices would leave the merge reading whatever the pool last put there.
        let slices = digits.cap().div_ceil(slice_len).max(1);
        // The spill array is indexed by `2 * (w * slices + k)`, so this product has to fit a
        // u32 before anything downstream can size a buffer from it.
        let slots = u64::from(digits.n_windows()) * u64::from(slices) * 2;
        if slots > u64::from(u32::MAX) {
            return Err(bad(format!(
                "{} windows x {slices} slices x 2 spill slots overflows a u32 index; \
                 slice_len {slice_len} is too small for a cap of {}",
                digits.n_windows(),
                digits.cap()
            )));
        }
        Ok(Self {
            base_off,
            slice_len,
            slices,
            ones_groups: ones_groups_for(digits.span(), curve, tg, digits.ones_pass()),
            tg,
            fold_len: match digits.work() {
                Work::Constant => fold_len(),
                Work::Variable => 0,
            },
            reduce_groups: reduce_groups_for(digits.n_windows(), digits.n_buckets(), tg),
            work: digits.work(),
        })
    }

    pub fn base_off(&self) -> u32 {
        self.base_off
    }
    pub fn slice_len(&self) -> u32 {
        self.slice_len
    }
    pub fn slices(&self) -> u32 {
        self.slices
    }
    pub fn ones_groups(&self) -> u32 {
        self.ones_groups
    }
    pub fn tg(&self) -> u32 {
        self.tg
    }
    pub fn fold_len(&self) -> u32 {
        self.fold_len
    }
    pub fn reduce_groups(&self) -> u32 {
        self.reduce_groups
    }
    pub fn work(&self) -> Work {
        self.work
    }

    /// Points `msm_reduce_*` writes: one partial per window per group.
    pub fn sum_points(&self, digits: &DigitPlan) -> u32 {
        digits.n_windows() * self.reduce_groups
    }

    /// The constant-work merge's levels, as (spill slots per window in, groups per window
    /// out), from the segmented pass's two slots per slice down to one group; empty on a
    /// variable plan, which merges with `msm_merge_*`. A function of `slices` and the fold
    /// length alone, so the same tree runs on every witness.
    pub fn fold_levels(&self) -> Vec<(u32, u32)> {
        if self.fold_len == 0 {
            return Vec::new();
        }
        let mut levels = Vec::new();
        let mut m = 2 * self.slices;
        loop {
            let groups = m.div_ceil(self.fold_len);
            levels.push((m, groups));
            if groups == 1 {
                return levels;
            }
            m = 2 * groups;
        }
    }

    /// Slots in each of the fold's two output buffers: two per group of the first level,
    /// which is the widest output any level has. Zero on a variable plan.
    pub fn fold_slots(&self, digits: &DigitPlan) -> u32 {
        match self.fold_levels().first() {
            Some(&(_, groups)) => 2 * digits.n_windows() * groups,
            None => 0,
        }
    }

    /// Threads the segmented pass dispatches: one per slice per window.
    pub fn seg_threads(&self, digits: &DigitPlan) -> u32 {
        digits.n_windows() * self.slices
    }

    /// Spill slots: two per slice per window, because at most one run of a slice continues
    /// backwards and at most one continues forwards.
    pub fn spill_slots(&self, digits: &DigitPlan) -> u32 {
        2 * self.seg_threads(digits)
    }

    /// Byte offset of the `ones` partials inside the results buffer: the window partials,
    /// rounded up to the storage binding alignment. See the module docs for why G1 needs
    /// the rounding and G2 gets it for free.
    pub fn ones_offset(&self, digits: &DigitPlan, curve: wgsl::Curve) -> u64 {
        let sums = u64::from(self.sum_points(digits)) * curve.point_bytes;
        sums.div_ceil(BINDING_ALIGN) * BINDING_ALIGN
    }

    /// Bytes the host reads back for one MSM of this shape: the window sums, the padding
    /// and the `ones` partials.
    pub fn results_bytes(&self, digits: &DigitPlan, curve: wgsl::Curve) -> u64 {
        self.ones_offset(digits, curve) + u64::from(self.ones_groups) * curve.point_bytes
    }

    /// The largest storage binding [`PointBuffers::new`] would make for this plan, in bytes.
    /// The bucket array or the spill points, depending on `c`: at c = 13 over 2^19 general
    /// scalars the G2 buckets are 21 MB and the spill points 42 MB.
    pub fn largest_binding(&self, digits: &DigitPlan, curve: wgsl::Curve) -> u64 {
        let pt = curve.point_bytes;
        let rows = u64::from(digits.rows());
        let slots = u64::from(self.spill_slots(digits));
        (rows * pt)
            .max(slots * pt)
            .max(slots * 4)
            .max(self.results_bytes(digits, curve))
    }

    /// The full parameter block, digit fields and point fields together.
    ///
    /// `n` is the element count the *dispatching* kernel's guard uses, and `lo` is where this
    /// dispatch starts. Only `msm_ones_*` reads `n`; the other four compute their own domain
    /// from `n_windows`, `n_buckets` and `slices`, exactly as the Metal originals do.
    pub fn params(&self, digits: &DigitPlan, lo: u32) -> MsmParams {
        MsmParams {
            base_off: self.base_off,
            ones_groups: self.ones_groups,
            slice_len: self.slice_len,
            slices: self.slices,
            reduce_groups: self.reduce_groups,
            ..digits.params(digits.n(), lo)
        }
    }

    /// The block `msm_ones_*` reads, whose `n` is every position of the range: over a live
    /// index the sort's `n` is the run's length, and a scalar of 1 is added wherever it is.
    pub fn params_ones(&self, digits: &DigitPlan) -> MsmParams {
        MsmParams {
            n: digits.span(),
            ..self.params(digits, 0)
        }
    }

    /// The same block with the window count lowered to `windows`, so a clear, segmented,
    /// merge or fold dispatch that starts at `lo` stops at the end of window `windows - 1`:
    /// all four guard on `n_windows * n_buckets`, `n_windows * slices` or `n_windows *
    /// fold_groups` and read nothing else from it. What lets one point stage be encoded as
    /// several window slabs ([`MsmPoints::plan_slabs`]) with no kernel knowing.
    pub fn params_to_window(&self, digits: &DigitPlan, lo: u32, windows: u32) -> MsmParams {
        MsmParams {
            n_windows: windows,
            ..self.params(digits, lo)
        }
    }

    /// [`Self::params_to_window`] for level `level` of the fold, which is `(m_in, groups)`
    /// of [`Self::fold_levels`].
    fn params_fold(
        &self,
        digits: &DigitPlan,
        lo: u32,
        windows: u32,
        level: (u32, u32),
    ) -> MsmParams {
        MsmParams {
            fold_in: level.0,
            fold_groups: level.1,
            fold_len: self.fold_len,
            ..self.params_to_window(digits, lo, windows)
        }
    }
}

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

/// A debug label carrying the curve, so a validation error or a capture names the right one
/// of the two MSM families.
fn label(curve: wgsl::Curve, what: &str) -> String {
    format!("g16 msm {what} {}", curve.suffix)
}

/// The four device allocations one MSM's point stages need, six under [`Work::Constant`].
///
/// `results` is one buffer holding both outputs, because that makes the whole readback one
/// copy. See the module docs for why the offset is aligned rather than assumed aligned.
pub struct PointBuffers {
    pub buckets: wgpu::Buffer,
    pub spill_pts: wgpu::Buffer,
    pub spill_rows: wgpu::Buffer,
    pub results: wgpu::Buffer,
    /// The other half of the constant-work fold's ping-pong, sized for its first level's
    /// output; the spill buffers are the first half. `None` on a variable plan.
    pub fold: Option<(wgpu::Buffer, wgpu::Buffer)>,
    /// Byte offset of the `ones` partials inside [`Self::results`].
    ones_off: u64,
    ones_groups: u32,
}

impl PointBuffers {
    /// Allocates for `(digits, points)`, plus `slack` extra elements on every output.
    ///
    /// `slack` exists for one reason and it is a test: every output here is exactly the size
    /// the kernel should write, and WebGPU drops an out-of-range storage write in silence, so
    /// without slack an over-run is *unobservable*. `tests/msm_g1.rs` and `tests/msm_g2.rs`
    /// allocate it and check it survives; the prover passes 0.
    pub fn new(
        backend: &WgpuBackend,
        digits: &DigitPlan,
        points: &PointPlan,
        slack: u32,
        curve: wgsl::Curve,
    ) -> Result<Self, ProveError> {
        Self::sized(backend, digits, points, slack, curve, &|b| b)
    }

    /// [`Self::new`] with every buffer's byte length passed through `size`.
    fn sized(
        backend: &WgpuBackend,
        digits: &DigitPlan,
        points: &PointPlan,
        slack: u32,
        curve: wgsl::Curve,
        size: &dyn Fn(u64) -> u64,
    ) -> Result<Self, ProveError> {
        let pt = curve.point_bytes;
        let rows = u64::from(digits.rows() + slack);
        let slots = u64::from(points.spill_slots(digits) + slack);
        let ones_groups = points.ones_groups;

        // The one error a caller can hit that is about the curve rather than about being
        // greedy: G2's 256-byte accumulators halve the window width the floor's storage
        // binding allows. c = 16 is 16 x 32768 x 256 = 134.2 MB against a 128 MiB binding,
        // where the same c over G1 is 67.1 MB and fits with room to spare.
        let bucket_bytes = rows * pt;
        let limit = backend.granted_limits().max_storage_buffer_binding_size;
        if bucket_bytes > limit {
            return Err(bad(format!(
                "a {} window x {} bucket array of {pt}-byte {} accumulators is {bucket_bytes} \
                 bytes, over the {limit} byte storage binding limit. c = {} is too wide for \
                 this curve; {}.",
                digits.n_windows(),
                digits.n_buckets(),
                curve.pt,
                digits.c(),
                curve.headroom
            )));
        }

        let ones_off = points.ones_offset(digits, curve);
        let results_bytes = ones_off + u64::from(ones_groups + slack) * pt;
        let fold_slots = u64::from(points.fold_slots(digits));
        let fold = if fold_slots == 0 {
            None
        } else {
            let fold_slots = fold_slots + u64::from(slack);
            Some((
                storage_buffer(backend, &label(curve, "fold points"), size(fold_slots * pt))?,
                storage_buffer(backend, &label(curve, "fold rows"), size(fold_slots * 4))?,
            ))
        };

        Ok(Self {
            buckets: storage_buffer(backend, &label(curve, "buckets"), size(bucket_bytes))?,
            spill_pts: storage_buffer(backend, &label(curve, "spill points"), size(slots * pt))?,
            spill_rows: storage_buffer(backend, &label(curve, "spill rows"), size(slots * 4))?,
            results: storage_buffer(backend, &label(curve, "results"), size(results_bytes))?,
            fold,
            ones_off,
            ones_groups,
        })
    }

    /// Total device bytes, for a report.
    pub fn bytes(&self) -> u64 {
        self.buckets.size()
            + self.spill_pts.size()
            + self.spill_rows.size()
            + self.results.size()
            + self.fold.as_ref().map_or(0, |(p, r)| p.size() + r.size())
    }

    /// Allocates for `(digits, points)` with [`crate::msm::roomy`] sizes, which is what the
    /// prover's pool holds; see [`Self::grow_to`].
    pub fn with_room(
        backend: &WgpuBackend,
        digits: &DigitPlan,
        points: &PointPlan,
        curve: wgsl::Curve,
    ) -> Result<Self, ProveError> {
        Self::sized(backend, digits, points, 0, curve, &|b| {
            crate::msm::roomy(backend, b)
        })
    }

    /// Replaces every buffer too small for `(digits, points)` with one of
    /// [`crate::msm::roomy`] size, and returns how many it replaced.
    ///
    /// A pooled set allocated for one plan then serves any plan it is large enough for,
    /// which is what lets the next witness of a circuit reuse it: a witness's general and
    /// ones counts set `cap`, often `c`, the slice length and the ones pass, so two
    /// witnesses almost never have equal plans. Nothing reads a layout from the buffers:
    /// [`MsmPoints::bind_all`] and [`MsmPoints::combine`] take the `ones` offset and the
    /// readback length from the plan being run, and every kernel addresses that plan's rows
    /// and slots only.
    pub fn grow_to(
        &mut self,
        backend: &WgpuBackend,
        digits: &DigitPlan,
        points: &PointPlan,
        curve: wgsl::Curve,
    ) -> Result<u32, ProveError> {
        use crate::msm::grow;
        let pt = curve.point_bytes;
        let rows = u64::from(digits.rows());
        let slots = u64::from(points.spill_slots(digits));
        let mut made = 0;
        made += grow(
            backend,
            &mut self.buckets,
            &label(curve, "buckets"),
            rows * pt,
        )?;
        made += grow(
            backend,
            &mut self.spill_pts,
            &label(curve, "spill points"),
            slots * pt,
        )?;
        made += grow(
            backend,
            &mut self.spill_rows,
            &label(curve, "spill rows"),
            slots * 4,
        )?;
        made += grow(
            backend,
            &mut self.results,
            &label(curve, "results"),
            points.results_bytes(digits, curve),
        )?;
        let fold_slots = u64::from(points.fold_slots(digits));
        if fold_slots > 0 {
            match &mut self.fold {
                Some((fp, fr)) => {
                    made += grow(backend, fp, &label(curve, "fold points"), fold_slots * pt)?;
                    made += grow(backend, fr, &label(curve, "fold rows"), fold_slots * 4)?;
                }
                None => {
                    self.fold = Some((
                        storage_buffer(
                            backend,
                            &label(curve, "fold points"),
                            crate::msm::roomy(backend, fold_slots * pt),
                        )?,
                        storage_buffer(
                            backend,
                            &label(curve, "fold rows"),
                            crate::msm::roomy(backend, fold_slots * 4),
                        )?,
                    ));
                    made += 2;
                }
            }
        }
        Ok(made)
    }

    /// Byte offset of the `ones` partials inside [`Self::results`], for the plan these
    /// buffers were allocated for by [`Self::new`].
    pub fn ones_offset(&self) -> u64 {
        self.ones_off
    }

    /// Bytes the host has to read back: both outputs, in one range starting at zero. For
    /// the plan these buffers were allocated for by [`Self::new`];
    /// [`PointPlan::results_bytes`] is the one for any other.
    pub fn results_bytes(&self, curve: wgsl::Curve) -> u64 {
        self.ones_off + u64::from(self.ones_groups) * curve.point_bytes
    }
}

// ---------------------------------------------------------------------------
// The pipelines
// ---------------------------------------------------------------------------

/// Which BN254 group an [`MsmPoints`] is over: the WGSL shape, and the arkworks type the
/// readback decodes into.
///
/// A trait rather than a runtime enum because [`MsmPoints::combine`] has to *return* the
/// right projective type. A runtime curve field would make that `Result<Either<..>>` at every
/// call site in the prover, and the whole point of one implementation is that the prover's
/// four G1 MSMs and its one G2 MSM read identically.
pub trait PointCurve {
    /// The generated WGSL's shape and this curve's measured constants.
    const WGSL: wgsl::Curve;
    /// The arkworks projective type one window sum decodes into.
    type Projective: AdditiveGroup;
    /// One `Xyzz<F>` as the kernel wrote it to a projective point, with no field inversion.
    fn from_xyzz_bytes(raw: &[u8]) -> Result<Self::Projective, ProveError>;
    /// One window sum rendered for the [`WINDOW_DEBUG`] log: whether its affine form is on
    /// the curve, then the coordinates in decimal, the rendering `snarkrs_groth16::trace` uses.
    fn debug_point(p: &Self::Projective) -> String;
}

/// BN254's G1: the A, B-G1, L and H MSMs, four of a proof's five.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G1Curve {}

/// BN254's G2: the B-G2 MSM, one of a proof's five and the expensive one per point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G2Curve {}

impl PointCurve for G1Curve {
    const WGSL: wgsl::Curve = wgsl::G1;
    type Projective = G1Projective;
    fn from_xyzz_bytes(raw: &[u8]) -> Result<G1Projective, ProveError> {
        xyzz_g1_from_bytes(raw)
    }
    fn debug_point(p: &G1Projective) -> String {
        let a = p.into_affine();
        let tag = if a.is_on_curve() { "on " } else { "OFF" };
        match a.xy() {
            Some((x, y)) => format!("{tag} {} {}", json::dec(x), json::dec(y)),
            None => format!("{tag} infinity"),
        }
    }
}

impl PointCurve for G2Curve {
    const WGSL: wgsl::Curve = wgsl::G2;
    type Projective = G2Projective;
    fn from_xyzz_bytes(raw: &[u8]) -> Result<G2Projective, ProveError> {
        xyzz_g2_from_bytes(raw)
    }
    fn debug_point(p: &G2Projective) -> String {
        let a = p.into_affine();
        let tag = if a.is_on_curve() { "on " } else { "OFF" };
        match a.xy() {
            Some((x, y)) => format!(
                "{tag} {} {} {} {}",
                json::dec(x.c0),
                json::dec(x.c1),
                json::dec(y.c0),
                json::dec(y.c1)
            ),
            None => format!("{tag} infinity"),
        }
    }
}

/// One curve's seven point entry points, their bind group layouts and their pipelines.
///
/// One shader module, six pipeline layouts (the two reduces share one), one bind group
/// layout per layout. One module because U8 measured the split and it costs 17% cold for
/// five entry points of the same shape; one layout per entry point because giving them all
/// the union of their bindings would put every kernel at the widest one's set of six and
/// make the count meaningless as a check against the browser floor's eight.
pub struct MsmPoints<C: PointCurve> {
    kernels: Kernels,
    curve: wgsl::Curve,
    /// The eight entry point names, `msm_clear_g1` and so on, built once from the suffix.
    /// Owned rather than `&'static str` because they are derived from the curve and not
    /// written out, which is what stopped the generator being G2-only.
    names: [String; 8],
    wg: wgsl::Workgroups,
    /// `msm_segmented_*` alone at [`wgsl::Wide::segmented`], for a variable-work pass whose
    /// thread count [`wgsl::Wide::covers`], built from the same generator.
    wide: Option<(wgsl::Wide, Kernels)>,
    workgroups_per_dispatch: u32,
    bgl_clear: wgpu::BindGroupLayout,
    bgl_segmented: wgpu::BindGroupLayout,
    bgl_merge: wgpu::BindGroupLayout,
    bgl_reduce: wgpu::BindGroupLayout,
    bgl_ones: wgpu::BindGroupLayout,
    bgl_fold: wgpu::BindGroupLayout,
    _layouts: Vec<wgpu::PipelineLayout>,
    source_len: usize,
    _curve: PhantomData<C>,
}

/// The G1 point stages: the A, B-G1, L and H MSMs.
pub type MsmPointsG1 = MsmPoints<G1Curve>;
/// The G2 point stages: the B-G2 MSM.
pub type MsmPointsG2 = MsmPoints<G2Curve>;

/// Indices into [`MsmPoints::names`], in dispatch order.
const CLEAR: usize = 0;
const SEGMENTED: usize = 1;
const MERGE: usize = 2;
const REDUCE: usize = 3;
const ONES: usize = 4;
const FOLD: usize = 5;
const REDUCE_CONSTANT: usize = 6;
const SEGMENTED_CONSTANT: usize = 7;

/// Overrides the reduction width for every curve, or 0 to use each curve's measured one.
///
/// A knob rather than a constant because the shipped width is a measurement taken on one
/// class of GPU and it does not travel. An iPhone 15 Pro loses its WebGPU device inside the
/// G2 MSM alone, on the smallest circuit in the ladder, while all four G1 MSMs and stages 0
/// to 4 complete; the shipped G2 reduction holds `array<Pt, 64>` at 256 bytes a point, which
/// is exactly the 16384 byte workgroup storage that device grants, with nothing spare.
///
/// A global rather than a parameter because the browser has no environment to read and the
/// pipelines are built long before any query string reaches this crate. Set through
/// `set_reduce_tg` in the wasm bindings.
pub static REDUCE_TG_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Stop a point MSM after the nth kernel, or 0 to run all five. 1 is clear, 2 segmented,
/// 3 merge, 4 reduce, 5 ones. See [`MsmPoints::encode`] for why: they share one pass, so a
/// lost device names none of them.
pub static STOP_AFTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Record every window sum and `ones` partial that [`MsmPoints::combine`] folds, or 0 to
/// record nothing. Drained by [`window_log_take`]; the wasm trace entry point appends the
/// lines to the trace text, where the diff tools treat them as ordinary rows.
///
/// The iPhone above still computes the G2 MSM wrong under every knob so far: `?tg=1` leaves
/// no `workgroupBarrier` in the module, `?split=2` submits every dispatch on the spot,
/// `?upto=4` excludes `ones` and `?mergebody=1` excludes `merge`, and the answer still
/// varies between runs. The wrong point is not on the curve, so a coordinate is being
/// corrupted rather than a contribution lost. Nothing in the trace looks between the bucket
/// array and the final point, and that is the gap this fills: one corrupt window against all
/// of them corrupt is the difference between a stray write and a broken kernel.
pub static WINDOW_DEBUG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Lines recorded under [`WINDOW_DEBUG`]. A `Mutex` rather than a cell because the native
/// tests prove from several threads; the browser has one and never contends.
static WINDOW_LOG: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Appends to the [`WINDOW_DEBUG`] log. `batch.rs` writes it after each `combine`.
pub(crate) fn window_log(text: &str) {
    WINDOW_LOG
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_str(text);
}

/// Takes everything recorded since the last take. The trace entry point drains this once
/// per run, so one run's lines cannot leak into the next one's text.
pub fn window_log_take() -> String {
    std::mem::take(&mut *WINDOW_LOG.lock().unwrap_or_else(|e| e.into_inner()))
}

impl<C: PointCurve> MsmPoints<C> {
    /// Compiles at this curve's measured shape and this device's workgroup-per-dimension
    /// limit.
    pub fn new(backend: &WgpuBackend) -> Result<Self, ProveError> {
        let mut max_wg = backend
            .granted_limits()
            .max_compute_workgroups_per_dimension;
        // `G16_WGPU_MSM_DISPATCH_WG` caps the workgroups one dispatch holds, so a point
        // stage's long kernels run as several shorter dispatches in the same pass. A
        // diagnostic for BUG-32, where the question was whether macOS's interactivity kill
        // is triggered by a long dispatch or a long command buffer.
        if let Some(cap) = std::env::var("G16_WGPU_MSM_DISPATCH_WG")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|c| *c > 0)
        {
            max_wg = max_wg.min(cap);
        }
        let mut wg = C::WGSL.wg;
        // Clamped to what the curve can hold, so an override cannot ask for a workgroup
        // array larger than the floor guarantees and turn a diagnostic into a build failure.
        let forced = REDUCE_TG_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if forced > 0 {
            wg.tg = forced.min(C::WGSL.max_tg());
        }
        Self::with_wide(backend, wg, max_wg, C::WGSL.wide)
    }

    /// Same, with the workgroup sizes and the per-dispatch workgroup cap forced.
    ///
    /// Public for the tests that cannot be written otherwise: the workgroup sweep, the `tg`
    /// sweep that made [`wgsl::Workgroups::tg`]'s table, and the multi-dispatch path, which no
    /// artifact reaches because one dispatch covers 8.4M rows at 128 threads. A code path no
    /// test can reach is a code path that ships untested.
    pub fn with_shape(
        backend: &WgpuBackend,
        wg: wgsl::Workgroups,
        workgroups_per_dispatch: u32,
    ) -> Result<Self, ProveError> {
        Self::with_wide(backend, wg, workgroups_per_dispatch, None)
    }

    /// Same, with the wide accumulation as well. [`Self::with_shape`] leaves it out, so a
    /// sweep that forces `segmented` measures that size at every thread count.
    pub fn with_wide(
        backend: &WgpuBackend,
        wg: wgsl::Workgroups,
        workgroups_per_dispatch: u32,
        wide: Option<wgsl::Wide>,
    ) -> Result<Self, ProveError> {
        let curve = C::WGSL;
        let limits = backend.granted_limits();
        // The browser floor, not the granted limit; see `WgpuBackend::ceiling_invocations`.
        let max_inv = backend.ceiling_invocations();
        for (name, n) in [
            ("clear", wg.clear),
            ("segmented", wg.segmented),
            ("merge", wg.merge),
            ("tg", wg.tg),
            ("wide segmented", wide.map_or(1, |w| w.segmented)),
        ] {
            if n == 0 || n > max_inv {
                return Err(bad(format!(
                    "{name} workgroup size {n} is outside 1..={max_inv}"
                )));
            }
        }
        let max_wg = limits.max_compute_workgroups_per_dimension;
        if workgroups_per_dispatch == 0 || workgroups_per_dispatch > max_wg {
            return Err(bad(format!(
                "workgroups_per_dispatch {workgroups_per_dispatch} is outside 1..={max_wg}"
            )));
        }
        // The check the accumulator width makes interesting: `array<Pt, tg>` at 256 bytes a
        // point over G2 and 128 over G1, so the same tg costs the two curves different
        // budgets and G1 can afford twice the reduction width. Reported here against the
        // *granted* limit and by the generator against the floor, which are 32768 and 16384
        // on this adapter, so a `Raised` device would otherwise pass this and then panic
        // inside the generator.
        let shared = curve.workgroup_bytes(wg.tg);
        let ceiling = backend.ceiling_workgroup_bytes();
        if shared > ceiling {
            return Err(bad(format!(
                "{} at {} threads holds {shared} bytes of workgroup storage, over the \
                 {ceiling} byte ceiling (the smaller of this device's {} and the browser \
                 floor's {})",
                curve.entry_reduce(),
                wg.tg,
                limits.max_compute_workgroup_storage_size,
                wgsl::FLOOR_WORKGROUP_BYTES
            )));
        }

        let device = backend.device();
        let mk_bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let names = curve.entries();
        let bgl_clear = mk_bgl(&names[CLEAR], &Self::clear_entries());
        let bgl_segmented = mk_bgl(&names[SEGMENTED], &Self::segmented_entries());
        let bgl_merge = mk_bgl(&names[MERGE], &Self::merge_entries());
        let bgl_reduce = mk_bgl(&names[REDUCE], &Self::reduce_entries());
        let bgl_ones = mk_bgl(&names[ONES], &Self::ones_entries());
        let bgl_fold = mk_bgl(&names[FOLD], &Self::fold_entries());

        let mk_layout = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let l_clear = mk_layout(&names[CLEAR], &bgl_clear);
        let l_segmented = mk_layout(&names[SEGMENTED], &bgl_segmented);
        let l_merge = mk_layout(&names[MERGE], &bgl_merge);
        let l_reduce = mk_layout(&names[REDUCE], &bgl_reduce);
        let l_ones = mk_layout(&names[ONES], &bgl_ones);
        let l_fold = mk_layout(&names[FOLD], &bgl_fold);

        let src = wgsl::points_module_at(Variant::default(), curve, wg);
        let source_len = src.len();
        let kernels = Kernels::build_with_layouts(
            backend,
            &format!("msm_points_{}", curve.suffix),
            &src,
            &[
                (names[CLEAR].as_str(), &l_clear),
                (names[SEGMENTED].as_str(), &l_segmented),
                (names[MERGE].as_str(), &l_merge),
                (names[REDUCE].as_str(), &l_reduce),
                (names[ONES].as_str(), &l_ones),
                (names[FOLD].as_str(), &l_fold),
                (names[REDUCE_CONSTANT].as_str(), &l_reduce),
                // The segmented pass's layout: a pipeline layout may declare a binding
                // the shader ignores, and this one ignores the cursor.
                (names[SEGMENTED_CONSTANT].as_str(), &l_segmented),
            ],
        )?;
        let wide = match wide {
            Some(w) => {
                let src = wgsl::points_module_at(
                    Variant::default(),
                    curve,
                    wgsl::Workgroups {
                        segmented: w.segmented,
                        ..wg
                    },
                );
                let k = Kernels::build_with_layouts(
                    backend,
                    &format!("msm_points_{}_wide", curve.suffix),
                    &src,
                    &[(names[SEGMENTED].as_str(), &l_segmented)],
                )?;
                Some((w, k))
            }
            None => None,
        };

        Ok(Self {
            kernels,
            curve,
            names,
            wg,
            wide,
            workgroups_per_dispatch,
            bgl_clear,
            bgl_segmented,
            bgl_merge,
            bgl_reduce,
            bgl_ones,
            bgl_fold,
            _layouts: vec![l_clear, l_segmented, l_merge, l_reduce, l_ones, l_fold],
            source_len,
            _curve: PhantomData,
        })
    }

    // ---- bind group layouts, as data, so a test can count what the device enforces ----

    /// This curve's one shader module. Public for the same reason as
    /// [`crate::msm::MsmDigits::modules`].
    pub fn kernels(&self) -> &Kernels {
        &self.kernels
    }

    pub fn clear_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
        [
            ParamRing::layout_entry(BIND_PARAMS),
            storage_entry(wgsl::BIND_BUCKETS, false),
        ]
    }
    pub fn segmented_entries() -> [wgpu::BindGroupLayoutEntry; 7] {
        [
            ParamRing::layout_entry(BIND_PARAMS),
            storage_entry(wgsl::BIND_ENTRIES, true),
            storage_entry(wgsl::BIND_BASES, true),
            storage_entry(wgsl::BIND_CURSOR, true),
            storage_entry(wgsl::BIND_BUCKETS, false),
            storage_entry(wgsl::BIND_SPILL_PTS, false),
            storage_entry(wgsl::BIND_SPILL_ROWS, false),
        ]
    }
    /// Five, and the two spill bindings are declared writable although the kernel only reads
    /// them: one WGSL declaration serves both entry points and its access mode is fixed at
    /// module scope, so the layout has to match the declaration and not the use.
    pub fn merge_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
        [
            ParamRing::layout_entry(BIND_PARAMS),
            storage_entry(wgsl::BIND_BUCKETS, false),
            storage_entry(wgsl::BIND_SPILL_PTS, false),
            storage_entry(wgsl::BIND_SPILL_ROWS, false),
            storage_entry(wgsl::BIND_COUNTS, true),
            storage_entry(wgsl::BIND_CURSOR, true),
        ]
    }
    pub fn reduce_entries() -> [wgpu::BindGroupLayoutEntry; 3] {
        [
            ParamRing::layout_entry(BIND_PARAMS),
            storage_entry(wgsl::BIND_BUCKETS, false),
            storage_entry(wgsl::BIND_WSUMS, false),
        ]
    }
    pub fn ones_entries() -> [wgpu::BindGroupLayoutEntry; 4] {
        [
            ParamRing::layout_entry(BIND_PARAMS),
            storage_entry(wgsl::BIND_SCALARS, true),
            storage_entry(wgsl::BIND_BASES, true),
            storage_entry(wgsl::BIND_ONES, false),
        ]
    }
    /// Five: the level's input through the spill bindings, its output through the fold
    /// ones, and the buckets. The spill pair is writable for the reason on
    /// [`Self::merge_entries`].
    pub fn fold_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
        [
            ParamRing::layout_entry(BIND_PARAMS),
            storage_entry(wgsl::BIND_BUCKETS, false),
            storage_entry(wgsl::BIND_SPILL_PTS, false),
            storage_entry(wgsl::BIND_SPILL_ROWS, false),
            storage_entry(wgsl::BIND_FOLD_PTS, false),
            storage_entry(wgsl::BIND_FOLD_ROWS, false),
        ]
    }

    /// Storage buffers each entry point's pipeline layout declares, counted from the lists
    /// above rather than from a duplicate. All eight must be at most 8, the browser floor.
    ///
    /// Curve-independent by construction: the bindings are the same thirteen resources over
    /// either group, only their element type changes. It is still reported per instantiation
    /// so a test names the entry point it is talking about.
    pub fn storage_buffer_counts() -> [(String, u32); 8] {
        fn count(entries: &[wgpu::BindGroupLayoutEntry]) -> u32 {
            entries
                .iter()
                .filter(|e| {
                    matches!(
                        e.ty,
                        wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { .. },
                            ..
                        }
                    )
                })
                .count() as u32
        }
        [
            (C::WGSL.entry_clear(), count(&Self::clear_entries())),
            (C::WGSL.entry_segmented(), count(&Self::segmented_entries())),
            (C::WGSL.entry_merge(), count(&Self::merge_entries())),
            (C::WGSL.entry_reduce(), count(&Self::reduce_entries())),
            (C::WGSL.entry_ones(), count(&Self::ones_entries())),
            (C::WGSL.entry_fold(), count(&Self::fold_entries())),
            (
                C::WGSL.entry_reduce_constant(),
                count(&Self::reduce_entries()),
            ),
            (
                C::WGSL.entry_segmented_constant(),
                count(&Self::segmented_entries()),
            ),
        ]
    }

    // ---- bind groups ----

    fn bind(
        &self,
        backend: &WgpuBackend,
        label: &str,
        bgl: &wgpu::BindGroupLayout,
        ring: &ParamRing,
        res: Vec<(u32, wgpu::BindingResource<'_>)>,
    ) -> wgpu::BindGroup {
        let mut entries = Vec::with_capacity(res.len() + 1);
        entries.push(wgpu::BindGroupEntry {
            binding: BIND_PARAMS,
            resource: wgpu::BindingResource::Buffer(ring.binding()),
        });
        for (binding, resource) in res {
            entries.push(wgpu::BindGroupEntry { binding, resource });
        }
        backend
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: bgl,
                entries: &entries,
            })
    }

    /// The five bind groups one MSM dispatches through, every buffer length checked.
    ///
    /// One function rather than five, because the checks are the interesting part and a
    /// caller that can build four of five bind groups is a caller that can forget the fifth.
    /// That is also why it takes nine arguments: splitting it to satisfy the lint would put
    /// the length checks somewhere a caller can skip.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_all(
        &self,
        backend: &WgpuBackend,
        ring: &ParamRing,
        digits: &DigitPlan,
        points: &PointPlan,
        scalars: &wgpu::Buffer,
        bases: &wgpu::Buffer,
        sort: &crate::msm::DigitBuffers,
        bufs: &PointBuffers,
    ) -> Result<PointBinds, ProveError> {
        if points.tg != self.wg.tg {
            return Err(bad(format!(
                "this plan was built for a {}-thread reduction and the module was generated \
                 at {}; ones_groups would not match the stride the kernel walks",
                points.tg, self.wg.tg
            )));
        }
        let pt = self.curve.point_bytes;
        let need = |what: &str, buf: &wgpu::Buffer, want: u64| -> Result<(), ProveError> {
            if buf.size() < want {
                return Err(bad(format!(
                    "{what} is {} bytes, this plan needs {want}",
                    buf.size()
                )));
            }
            Ok(())
        };
        let rows = u64::from(digits.rows());
        let slots = u64::from(points.spill_slots(digits));
        need("the bucket array", &bufs.buckets, rows * pt)?;
        need("the spill point array", &bufs.spill_pts, slots * pt)?;
        need("the spill row array", &bufs.spill_rows, slots * 4)?;
        let fold_slots = u64::from(points.fold_slots(digits));
        // A pooled set that once ran a constant plan keeps its fold pair through a variable
        // one, which does not bind it.
        let fold = match (&bufs.fold, fold_slots) {
            (_, 0) => None,
            (Some((fp, fr)), n) => {
                need("the fold point array", fp, n * pt)?;
                need("the fold row array", fr, n * 4)?;
                Some((fp, fr))
            }
            (None, _) => {
                return Err(bad(
                    "this plan merges with a fold and these buffers have no fold arrays",
                ))
            }
        };
        let ones_off = points.ones_offset(digits, self.curve);
        need(
            "the entry array",
            &sort.entries,
            u64::from(digits.entries()) * 8,
        )?;
        need("the counts array", &sort.counts, rows * 4)?;
        need("the cursor array", &sort.cursor, rows * 4)?;
        need(
            "the results buffer",
            &bufs.results,
            points.results_bytes(digits, self.curve),
        )?;
        // The base range this MSM reads. `msm_ones_g2` walks base_off .. base_off + n and the
        // segmented pass reads base_off + (entry >> 1), whose largest value is base_off + n - 1
        // because msm_scatter stores the index within this MSM.
        let base_end = u64::from(points.base_off) + u64::from(digits.span());
        need("the base vector", bases, base_end * self.curve.base_bytes)?;
        need(
            "the scalar buffer",
            scalars,
            u64::from(digits.scalar_off() + digits.span()) * (LIMBS as u64) * 4,
        )?;

        fn whole(b: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
            b.as_entire_binding()
        }
        fn window(b: &wgpu::Buffer, off: u64, len: u64) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: b,
                offset: off,
                size: std::num::NonZeroU64::new(len),
            })
        }

        Ok(PointBinds {
            clear: self.bind(
                backend,
                &self.names[CLEAR],
                &self.bgl_clear,
                ring,
                vec![(wgsl::BIND_BUCKETS, whole(&bufs.buckets))],
            ),
            segmented: self.bind(
                backend,
                &self.names[SEGMENTED],
                &self.bgl_segmented,
                ring,
                vec![
                    (wgsl::BIND_ENTRIES, whole(&sort.entries)),
                    (wgsl::BIND_BASES, whole(bases)),
                    (wgsl::BIND_CURSOR, whole(&sort.cursor)),
                    (wgsl::BIND_BUCKETS, whole(&bufs.buckets)),
                    (wgsl::BIND_SPILL_PTS, whole(&bufs.spill_pts)),
                    (wgsl::BIND_SPILL_ROWS, whole(&bufs.spill_rows)),
                ],
            ),
            merge: self.bind(
                backend,
                &self.names[MERGE],
                &self.bgl_merge,
                ring,
                vec![
                    (wgsl::BIND_BUCKETS, whole(&bufs.buckets)),
                    (wgsl::BIND_SPILL_PTS, whole(&bufs.spill_pts)),
                    (wgsl::BIND_SPILL_ROWS, whole(&bufs.spill_rows)),
                    (wgsl::BIND_COUNTS, whole(&sort.counts)),
                    (wgsl::BIND_CURSOR, whole(&sort.cursor)),
                ],
            ),
            // Two windows into one buffer. The kernel indexes each from zero, so the offsets
            // are what keep the two outputs apart, and they are 256-byte aligned by
            // construction. See the module docs.
            reduce: self.bind(
                backend,
                &self.names[REDUCE],
                &self.bgl_reduce,
                ring,
                vec![
                    (wgsl::BIND_BUCKETS, whole(&bufs.buckets)),
                    (
                        wgsl::BIND_WSUMS,
                        window(&bufs.results, 0, u64::from(points.sum_points(digits)) * pt),
                    ),
                ],
            ),
            // None under constant work: the pass is not dispatched and its window would be
            // an empty binding, which WebGPU refuses.
            ones: (points.ones_groups > 0).then(|| {
                self.bind(
                    backend,
                    &self.names[ONES],
                    &self.bgl_ones,
                    ring,
                    vec![
                        (wgsl::BIND_SCALARS, whole(scalars)),
                        (wgsl::BIND_BASES, whole(bases)),
                        (
                            wgsl::BIND_ONES,
                            window(&bufs.results, ones_off, u64::from(points.ones_groups) * pt),
                        ),
                    ],
                )
            }),
            // The fold's two levels of binding: even levels read the spill pair and write
            // the fold pair, odd levels the other way round, through the same two pairs of
            // binding numbers.
            fold: fold.map(|(fp, fr)| {
                let spill = (&bufs.spill_pts, &bufs.spill_rows);
                [(spill, (fp, fr)), ((fp, fr), spill)].map(|(src, dst)| {
                    self.bind(
                        backend,
                        &self.names[FOLD],
                        &self.bgl_fold,
                        ring,
                        vec![
                            (wgsl::BIND_BUCKETS, whole(&bufs.buckets)),
                            (wgsl::BIND_SPILL_PTS, whole(src.0)),
                            (wgsl::BIND_SPILL_ROWS, whole(src.1)),
                            (wgsl::BIND_FOLD_PTS, whole(dst.0)),
                            (wgsl::BIND_FOLD_ROWS, whole(dst.1)),
                        ],
                    )
                })
            }),
        })
    }

    // ---- parameter blocks ----

    /// The point plan for this module: this curve's slice length for the plan's size and
    /// this module's reduction width, so the two things [`PointPlan`] cannot check for itself
    /// come from the module that will run it.
    pub fn plan_points(&self, digits: &DigitPlan, base_off: u32) -> Result<PointPlan, ProveError> {
        PointPlan::new(digits, base_off, self.wg.tg, self.curve)
    }

    fn dispatches(&self, n: u32, wg: u32) -> u32 {
        n.div_ceil(wg * self.workgroups_per_dispatch).max(1)
    }

    fn span(&self, wg: u32) -> u32 {
        wg * self.workgroups_per_dispatch
    }

    /// Parameter blocks for the whole point stage, in dispatch order, as one slab.
    ///
    /// Separate from [`Self::encode`] because design §3 writes every parameter block for the
    /// whole proof in one `write_buffer` before encoding starts, so the pushes have to happen
    /// before the compute pass exists.
    pub fn plan(
        &self,
        digits: &DigitPlan,
        points: &PointPlan,
        ring: &mut ParamRing,
    ) -> Result<PointOffsets, ProveError> {
        self.plan_slabs(
            digits,
            points,
            ring,
            std::slice::from_ref(&(0..digits.n_windows())),
        )
    }

    /// Same, with the clear, segmented pass and merge cut into one slab per range of
    /// `slabs`, which must be contiguous, in order, and cover `0..n_windows` exactly. The
    /// reduction and the ones pass are planned once, for after the last slab. A
    /// constant-work plan's merge is its fold levels, each a dispatch of its own per slab.
    pub fn plan_slabs(
        &self,
        digits: &DigitPlan,
        points: &PointPlan,
        ring: &mut ParamRing,
        slabs: &[Range<u32>],
    ) -> Result<PointOffsets, ProveError> {
        let mut next = 0u32;
        let mut out = Vec::with_capacity(slabs.len());
        let levels = points.fold_levels();
        for s in slabs {
            if s.start != next || s.end <= s.start {
                return Err(bad(format!(
                    "window slab {}..{} does not follow window {next}",
                    s.start, s.end
                )));
            }
            next = s.end;
            let nb = digits.n_buckets();
            let mut fold = Vec::with_capacity(levels.len());
            for &level in &levels {
                let span = self.span(self.wg.merge);
                let (lo, hi) = (s.start * level.1, s.end * level.1);
                let mut offsets =
                    Vec::with_capacity(self.dispatches(hi - lo, self.wg.merge) as usize);
                let mut at = lo;
                loop {
                    offsets.push(ring.push(&points.params_fold(digits, at, s.end, level))?);
                    at = at.saturating_add(span);
                    if at >= hi {
                        break;
                    }
                }
                fold.push(FoldLevel {
                    groups: level.1,
                    offsets,
                });
            }
            out.push(SlabOffsets {
                windows: s.clone(),
                clear: self.push_range(
                    ring,
                    digits,
                    points,
                    s.start * nb,
                    s.end * nb,
                    s.end,
                    self.wg.clear,
                )?,
                segmented: self.push_range(
                    ring,
                    digits,
                    points,
                    s.start * points.slices,
                    s.end * points.slices,
                    s.end,
                    self.segmented_at(points, (s.end - s.start) * points.slices)
                        .1,
                )?,
                merge: if levels.is_empty() {
                    self.push_range(
                        ring,
                        digits,
                        points,
                        s.start * nb,
                        s.end * nb,
                        s.end,
                        self.wg.merge,
                    )?
                } else {
                    Vec::new()
                },
                fold,
            });
        }
        if next != digits.n_windows() {
            return Err(bad(format!(
                "the window slabs end at window {next} of {}",
                digits.n_windows()
            )));
        }
        Ok(PointOffsets {
            slabs: out,
            // One workgroup per window and group, and per ones group, always one dispatch:
            // `sum_points` and ones_groups are a few hundred at most, against a 65535
            // limit.
            reduce: ring.push(&points.params(digits, 0))?,
            ones: ring.push(&points.params_ones(digits))?,
        })
    }

    /// One block per dispatch over elements `lo..hi`, each guarded at window `windows`.
    #[allow(clippy::too_many_arguments)]
    fn push_range(
        &self,
        ring: &mut ParamRing,
        digits: &DigitPlan,
        points: &PointPlan,
        lo: u32,
        hi: u32,
        windows: u32,
        wg: u32,
    ) -> Result<Vec<u32>, ProveError> {
        let span = self.span(wg);
        let mut offsets = Vec::with_capacity(self.dispatches(hi - lo, wg) as usize);
        let mut at = lo;
        loop {
            offsets.push(ring.push(&points.params_to_window(digits, at, windows))?);
            at = at.saturating_add(span);
            if at >= hi {
                break;
            }
        }
        Ok(offsets)
    }

    /// Ring slots the point stage consumes for this plan, which is also its dispatch count.
    /// Five at every shape any artifact reaches.
    pub fn slots(&self, digits: &DigitPlan, points: &PointPlan) -> u32 {
        self.slots_slabs(
            digits,
            points,
            std::slice::from_ref(&(0..digits.n_windows())),
        )
    }

    /// Same, for a point stage encoded in window slabs. Each slab's clear, segmented pass
    /// and merge cover its own rows, so the count is the same for one slab or for many
    /// unless a slab boundary splits a dispatch.
    pub fn slots_slabs(&self, digits: &DigitPlan, points: &PointPlan, slabs: &[Range<u32>]) -> u32 {
        let mut n = 2;
        let levels = points.fold_levels();
        for s in slabs {
            let rows = (s.end - s.start) * digits.n_buckets();
            let threads = (s.end - s.start) * points.slices;
            n += self.dispatches(rows, self.wg.clear)
                + self.dispatches(threads, self.segmented_at(points, threads).1);
            if levels.is_empty() {
                n += self.dispatches(rows, self.wg.merge);
            }
            for &(_, groups) in &levels {
                n += self.dispatches((s.end - s.start) * groups, self.wg.merge);
            }
        }
        n
    }

    // ---- encoding ----

    /// All five dispatches into one pass, in order.
    ///
    /// WebGPU orders dispatches inside a compute pass and makes each one's writes visible to
    /// the next with no explicit barrier, which is what lets clear, segmented, merge, reduce
    /// and ones share a pass with the counting sort that feeds them. Metal needs an explicit
    /// `memoryBarrier` for the same thing.
    pub fn encode(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        points: &PointPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
    ) -> Result<(), ProveError> {
        for k in 0..offsets.slabs.len() {
            self.encode_slab(pass, digits, points, binds, offsets, k)?;
        }
        self.encode_tail(pass, digits, points, binds, offsets)
    }

    /// The bisection gate `encode` and its halves share, and normally not one: `stop` is 0
    /// unless something has set it. The five kernels share one pass, so when the device
    /// dies there is nothing to say which of them killed it. Encoding a prefix and stopping
    /// produces a wrong answer on purpose; the only question it answers is whether the GPU
    /// is still alive, which is the question when it is not.
    fn run_kernel(n: u32) -> bool {
        let stop = STOP_AFTER.load(std::sync::atomic::Ordering::Relaxed);
        stop == 0 || n <= stop
    }

    /// Slab `k` of the point stage: the clear, segmented pass and merge of its windows.
    /// Complete on its own from the clear, so a submission holding one slab can be run
    /// again from the start if the GPU cuts it short (`crate::batch`), and independent of
    /// every other slab: each touches only its own windows' rows and spill slots.
    pub fn encode_slab(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        points: &PointPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
        k: usize,
    ) -> Result<(), ProveError> {
        let slab = offsets.slabs.get(k).ok_or_else(|| {
            bad(format!(
                "slab {k} of a point stage planned in {} slabs",
                offsets.slabs.len()
            ))
        })?;
        self.clear_slab(pass, digits, binds, slab)?;
        if !Self::run_kernel(2) {
            return Ok(());
        }
        self.segmented_slab(pass, points, binds, slab)?;
        if !Self::run_kernel(3) {
            return Ok(());
        }
        self.merge_slab(pass, digits, binds, slab)
    }

    /// The reduction and the ones pass, over every window, after the last slab.
    pub fn encode_tail(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        points: &PointPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
    ) -> Result<(), ProveError> {
        if !Self::run_kernel(4) {
            return Ok(());
        }
        self.encode_reduce(pass, digits, points, binds, offsets)?;
        if !Self::run_kernel(5) {
            return Ok(());
        }
        self.encode_ones(pass, points, binds, offsets)
    }

    /// The five separately, so a test can run four of them and look at what the fourth wrote.
    /// Reading the bucket array after the merge is the only way to tell a correct segmented
    /// pass from a wrong one whose spills the merge happens to undo. Each covers every slab.
    pub fn encode_clear(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
    ) -> Result<(), ProveError> {
        for slab in &offsets.slabs {
            self.clear_slab(pass, digits, binds, slab)?;
        }
        Ok(())
    }

    pub fn encode_segmented(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        points: &PointPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
    ) -> Result<(), ProveError> {
        for slab in &offsets.slabs {
            self.segmented_slab(pass, points, binds, slab)?;
        }
        Ok(())
    }

    pub fn encode_merge(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
    ) -> Result<(), ProveError> {
        for slab in &offsets.slabs {
            self.merge_slab(pass, digits, binds, slab)?;
        }
        Ok(())
    }

    fn clear_slab(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        binds: &PointBinds,
        slab: &SlabOffsets,
    ) -> Result<(), ProveError> {
        self.encode_range(
            pass,
            &self.names[CLEAR],
            &binds.clear,
            (slab.windows.end - slab.windows.start) * digits.n_buckets(),
            self.wg.clear,
            &slab.clear,
        )
    }

    /// The accumulation of one slab: `msm_segmented_*`, or `msm_segmented_constant_*` on a
    /// constant-work plan, over the same threads and the same bind group.
    fn segmented_slab(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        points: &PointPlan,
        binds: &PointBinds,
        slab: &SlabOffsets,
    ) -> Result<(), ProveError> {
        let which = match points.work {
            Work::Constant => SEGMENTED_CONSTANT,
            Work::Variable => SEGMENTED,
        };
        let threads = (slab.windows.end - slab.windows.start) * points.slices;
        let (kernels, wg) = self.segmented_at(points, threads);
        self.encode_range_in(
            pass,
            kernels,
            &self.names[which],
            &binds.segmented,
            threads,
            wg,
            &slab.segmented,
        )
    }

    /// The module and workgroup size one segmented dispatch of `threads` threads runs at:
    /// the wide one on a variable-work pass inside [`wgsl::Wide`]'s band. The plan, the slot
    /// count and the encode all ask this, so they cannot disagree about the dispatch count.
    fn segmented_at(&self, points: &PointPlan, threads: u32) -> (&Kernels, u32) {
        match &self.wide {
            Some((w, k)) if points.work == Work::Variable && w.covers(threads) => (k, w.segmented),
            _ => (&self.kernels, self.wg.segmented),
        }
    }

    /// The merge of one slab: `msm_merge_*` over its rows, or under constant work every
    /// level of `msm_fold_*` over its windows, in order. The compute pass orders the levels
    /// and makes each one's writes visible to the next, so the ping-pong needs no barrier.
    fn merge_slab(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        binds: &PointBinds,
        slab: &SlabOffsets,
    ) -> Result<(), ProveError> {
        let windows = slab.windows.end - slab.windows.start;
        if slab.fold.is_empty() {
            return self.encode_range(
                pass,
                &self.names[MERGE],
                &binds.merge,
                windows * digits.n_buckets(),
                self.wg.merge,
                &slab.merge,
            );
        }
        let fold = binds
            .fold
            .as_ref()
            .ok_or_else(|| bad("a fold plan was bound without its fold buffers"))?;
        for (k, level) in slab.fold.iter().enumerate() {
            self.encode_range(
                pass,
                &self.names[FOLD],
                &fold[k % 2],
                windows * level.groups,
                self.wg.merge,
                &level.offsets,
            )?;
        }
        Ok(())
    }

    /// `reduce_groups` workgroups per window: `msm_reduce_*`, or `msm_reduce_constant_*`
    /// for a plan with dummy rows, over the same bind group.
    pub fn encode_reduce(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        digits: &DigitPlan,
        points: &PointPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
    ) -> Result<(), ProveError> {
        let which = if digits.dummy_rows() > 0 {
            REDUCE_CONSTANT
        } else {
            REDUCE
        };
        pass.set_pipeline(self.kernels.get(&self.names[which])?);
        pass.set_bind_group(0, &binds.reduce, &[offsets.reduce]);
        crate::readback::dispatch(pass, points.sum_points(digits));
        Ok(())
    }

    /// One workgroup per ones group, and nothing under constant work, which has none.
    pub fn encode_ones(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        points: &PointPlan,
        binds: &PointBinds,
        offsets: &PointOffsets,
    ) -> Result<(), ProveError> {
        let Some(ones) = &binds.ones else {
            if points.ones_groups == 0 {
                return Ok(());
            }
            return Err(bad(
                "a plan with ones groups was bound without its ones pass",
            ));
        };
        pass.set_pipeline(self.kernels.get(&self.names[ONES])?);
        pass.set_bind_group(0, ones, &[offsets.ones]);
        crate::readback::dispatch(pass, points.ones_groups);
        Ok(())
    }

    fn encode_range(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        what: &str,
        bind: &wgpu::BindGroup,
        n: u32,
        wg: u32,
        offsets: &[u32],
    ) -> Result<(), ProveError> {
        self.encode_range_in(pass, &self.kernels, what, bind, n, wg, offsets)
    }

    /// Same, with the pipeline taken from `kernels`.
    #[allow(clippy::too_many_arguments)]
    fn encode_range_in(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        kernels: &Kernels,
        what: &str,
        bind: &wgpu::BindGroup,
        n: u32,
        wg: u32,
        offsets: &[u32],
    ) -> Result<(), ProveError> {
        let want = self.dispatches(n, wg) as usize;
        if offsets.len() != want {
            return Err(bad(format!(
                "{what} over {n} elements needs {want} dispatches, got {} parameter offsets",
                offsets.len()
            )));
        }
        pass.set_pipeline(kernels.get(what)?);
        let span = self.span(wg);
        let mut lo = 0u32;
        for &off in offsets {
            let hi = lo.saturating_add(span).min(n);
            pass.set_bind_group(0, bind, &[off]);
            crate::readback::dispatch(pass, hi.saturating_sub(lo).div_ceil(wg).max(1));
            lo = hi;
        }
        Ok(())
    }

    // ---- the host tail ----

    /// The Horner combination of the window sums plus the `ones` partials.
    ///
    /// `raw` is [`PointBuffers::results`] read back over `points`' own
    /// [`PointPlan::results_bytes`], so this is `n_windows` groups of `reduce_groups`
    /// partials followed by padding followed by `ones_groups` points. A
    /// window's partials add to its sum, then high window to low, `c` doublings between
    /// each, which is the same order `snarkrs-msm` uses on the CPU, so the two agree bit for
    /// bit and not merely up to the group law.
    pub fn combine(
        &self,
        raw: &[u8],
        digits: &DigitPlan,
        points: &PointPlan,
    ) -> Result<C::Projective, ProveError> {
        let pt = self.curve.point_bytes as usize;
        let want = points.results_bytes(digits, self.curve) as usize;
        if raw.len() < want {
            return Err(bad(format!(
                "the readback is {} bytes, {} windows x {} groups plus {} ones groups need \
                 {want}",
                raw.len(),
                digits.n_windows(),
                points.reduce_groups,
                points.ones_groups
            )));
        }
        let at =
            |i: usize| -> Result<C::Projective, ProveError> { C::from_xyzz_bytes(&raw[i..i + pt]) };
        let groups = points.reduce_groups as usize;
        let window = |k: usize| -> Result<C::Projective, ProveError> {
            let mut sum = at(k * groups * pt)?;
            for g in 1..groups {
                sum += at((k * groups + g) * pt)?;
            }
            Ok(sum)
        };
        let last = digits.n_windows() as usize - 1;
        let mut acc = window(last)?;
        for k in (0..last).rev() {
            for _ in 0..digits.c() {
                acc.double_in_place();
            }
            acc += window(k)?;
        }
        let ones = points.ones_offset(digits, self.curve) as usize;
        for g in 0..points.ones_groups as usize {
            acc += at(ones + g * pt)?;
        }
        Ok(acc)
    }

    /// The same readback [`combine`](Self::combine) folds, one line per window sum and
    /// `ones` partial, for the [`WINDOW_DEBUG`] log.
    ///
    /// Affine and decimal, the discipline `snarkrs_groth16::trace` uses for the five MSM outputs:
    /// the buckets accumulate in XYZZ through an atomically built scatter, so the projective
    /// coordinates are not stable even between two correct runs, and affine is the only form
    /// two machines can be held to. The on-curve flag is the sharper signal, because the
    /// wrong `msm_b_g2` this exists for is off the curve, which correct group arithmetic
    /// over curve points cannot produce.
    ///
    /// Runs after `combine` over the same slice, so its length check has already passed.
    pub fn debug_windows(
        &self,
        label: &str,
        raw: &[u8],
        digits: &DigitPlan,
        points: &PointPlan,
    ) -> Result<String, ProveError> {
        let pt = self.curve.point_bytes as usize;
        let mut out = String::new();
        let groups = points.reduce_groups as usize;
        for k in 0..digits.n_windows() as usize {
            for g in 0..groups {
                let i = k * groups + g;
                let p = C::from_xyzz_bytes(&raw[i * pt..(i + 1) * pt])?;
                out.push_str(&format!(
                    "{:<16} {}\n",
                    format!("{label}_w{k:02}g{g}"),
                    C::debug_point(&p)
                ));
            }
        }
        let ones = points.ones_offset(digits, self.curve) as usize;
        for g in 0..points.ones_groups as usize {
            let p = C::from_xyzz_bytes(&raw[ones + g * pt..ones + (g + 1) * pt])?;
            out.push_str(&format!(
                "{:<16} {}\n",
                format!("{label}_o{g:02}"),
                C::debug_point(&p)
            ));
        }
        Ok(out)
    }

    // ---- reporting ----

    pub fn workgroups(&self) -> wgsl::Workgroups {
        self.wg
    }

    pub fn curve(&self) -> wgsl::Curve {
        self.curve
    }

    /// Generated WGSL, in bytes.
    pub fn source_len(&self) -> usize {
        self.source_len
    }

    pub fn cost(&self) -> crate::pipelines::PrepareCost {
        let mut c = self.kernels.cost();
        if let Some((_, k)) = &self.wide {
            c.add(k.cost());
        }
        c
    }

    /// The wide accumulation this module runs mid-sized passes at, if any.
    pub fn wide(&self) -> Option<wgsl::Wide> {
        self.wide.as_ref().map(|(w, _)| *w)
    }

    pub fn summary(&self) -> String {
        match &self.wide {
            Some((_, k)) => format!("{}; {}", self.kernels.summary(), k.summary()),
            None => self.kernels.summary(),
        }
    }
}

/// The bind groups one MSM's point stages dispatch through: five on a variable plan, and
/// on a constant-work one the fold's two levels of binding in place of the ones pass.
pub struct PointBinds {
    pub clear: wgpu::BindGroup,
    pub segmented: wgpu::BindGroup,
    pub merge: wgpu::BindGroup,
    pub reduce: wgpu::BindGroup,
    /// `None` under constant work, which dispatches no ones pass.
    pub ones: Option<wgpu::BindGroup>,
    /// Even and odd fold levels, which read and write the spill and fold pairs the other
    /// way round. `None` on a variable plan.
    pub fold: Option<[wgpu::BindGroup; 2]>,
}

/// One level of a constant-work merge inside a slab: how many groups per window it
/// dispatches, and one offset per dispatch.
#[derive(Clone, Debug, Default)]
pub struct FoldLevel {
    pub groups: u32,
    pub offsets: Vec<u32>,
}

/// Dynamic offsets for one window slab of a point stage: the clear, the segmented pass and
/// the merge over the windows in `windows`, one offset per dispatch. `merge` is the
/// per-bucket kernel's and `fold` the constant-work tree's; a slab has one or the other.
#[derive(Clone, Debug, Default)]
pub struct SlabOffsets {
    pub windows: Range<u32>,
    pub clear: Vec<u32>,
    pub segmented: Vec<u32>,
    pub merge: Vec<u32>,
    pub fold: Vec<FoldLevel>,
}

/// Dynamic offsets for one point stage: its window slabs, then the reduction and the ones
/// pass, which run once over every window after the last slab. One slab covering every
/// window is the stage as [`MsmPoints::plan`] lays it out.
#[derive(Clone, Debug, Default)]
pub struct PointOffsets {
    pub slabs: Vec<SlabOffsets>,
    pub reduce: u32,
    pub ones: u32,
}

impl PointOffsets {
    pub fn total(&self) -> usize {
        self.slabs
            .iter()
            .map(|s| {
                s.clear.len()
                    + s.segmented.len()
                    + s.merge.len()
                    + s.fold.iter().map(|l| l.offsets.len()).sum::<usize>()
            })
            .sum::<usize>()
            + 2
    }
}

// ---------------------------------------------------------------------------
// XYZZ to arkworks, with no field inversion
// ---------------------------------------------------------------------------

/// Limb group `j` of a flattened point: eight little-endian `u32` starting at word `8 * j`.
///
/// Exactly `snarkrs_gpu_layout::PackedFq`, which is what makes these decoders the inverse of the
/// packing the bases went out in rather than a second opinion about the wire format.
fn limb_at(raw: &[u8], j: usize) -> PackedFq {
    let mut v = [0u32; LIMBS];
    for (k, word) in v.iter_mut().enumerate() {
        let at = (j * LIMBS + k) * 4;
        *word = u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
    }
    PackedFq { v }
}

/// One `Xyzz<Fq>` as the kernel wrote it, 128 bytes, to a projective point.
///
/// # Why there is no inversion
///
/// XYZZ carries the invariant `ZZ^3 = ZZZ^2`, so setting the Jacobian `Z = ZZZ` gives
/// `Z^2 = ZZ^3` and the point `(X * ZZ^2, Y * ZZ^3, ZZZ)` has `x = X*ZZ^2 / ZZ^3 = X/ZZ` and
/// `y = Y*ZZ^3 / ZZZ^3 = Y/ZZZ`, which is exactly the XYZZ point. Four multiplications
/// against two inversions through affine, and there are `n_windows + ones_groups` of these
/// per MSM, at most 149.
///
/// `new_unchecked` is deliberate. These come back from a kernel that was handed on-curve
/// inputs, and re-checking the curve equation on every window sum would cost a subgroup check
/// per point for no information: a bug in the kernel shows up as a wrong MSM, which every
/// test here compares against the CPU Pippenger.
pub fn xyzz_g1_from_bytes(raw: &[u8]) -> Result<G1Projective, ProveError> {
    if raw.len() < XYZZ_G1_WORDS * 4 {
        return Err(bad(format!(
            "an Xyzz<Fq> is {} bytes and this slice is {}",
            XYZZ_G1_WORDS * 4,
            raw.len()
        )));
    }
    // x, y, zz, zzz, each eight little-endian u32 of Montgomery Fq.
    let coord = |i: usize| -> Fq { limb_at(raw, i).to_fq() };
    let (x, y, zz, zzz) = (coord(0), coord(1), coord(2), coord(3));
    if zz.is_zero() {
        return Ok(G1Projective::zero());
    }
    let zz2 = zz * zz;
    Ok(G1Projective::new_unchecked(x * zz2, y * zz2 * zz, zzz))
}

/// One `Xyzz<Fq2>` as the kernel wrote it, 256 bytes, to a projective point.
///
/// See [`xyzz_g1_from_bytes`] for why there is no inversion here and no curve check; the only
/// difference is that each coordinate is two `Fq` rather than one.
pub fn xyzz_g2_from_bytes(raw: &[u8]) -> Result<G2Projective, ProveError> {
    if raw.len() < XYZZ_G2_WORDS * 4 {
        return Err(bad(format!(
            "an Xyzz<Fq2> is {} bytes and this slice is {}",
            XYZZ_G2_WORDS * 4,
            raw.len()
        )));
    }
    // The flattened 32-word point is x.c0, x.c1, y.c0, y.c1, zz.c0, zz.c1, zzz.c0, zzz.c1.
    let coord = |i: usize| -> Fq2 {
        PackedFq2 {
            c0: limb_at(raw, i * 2),
            c1: limb_at(raw, i * 2 + 1),
        }
        .to_fq2()
    };
    let (x, y, zz, zzz) = (coord(0), coord(1), coord(2), coord(3));
    if zz.is_zero() {
        return Ok(G2Projective::zero());
    }
    let zz2 = zz * zz;
    Ok(G2Projective::new_unchecked(x * zz2, y * zz2 * zz, zzz))
}
