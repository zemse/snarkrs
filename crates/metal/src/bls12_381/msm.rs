//! BLS12-381 G1 multi-scalar multiplication on the GPU: the planner, the submission and
//! the host's end of the reduction.
//!
//! The kernels are `shaders/bls12_381/msm.metal`; this file decides their shapes. What is
//! re-derived for this curve rather than copied from BN254's `crate::msm`:
//!
//! - **The window.** Per window, the accumulation is one mixed addition per entry and the
//!   reduction two full additions per bucket. On this curve a full addition (add-2008-s,
//!   12M + 2S over 12 limbs) costs about 1.4 mixed additions, as on BN254, but both are
//!   ~2.1x BN254's (`metal/tests/bls12_381_field.rs`), and a bucket is 192 bytes rather
//!   than 128, so the bucket array's traffic weighs more. [`Plan::new`] minimises
//!   `windows * (m + BUCKET_WEIGHT * 2^(c-1))` over `c`, with the window count taken from
//!   the widest scalar the plan holds (`bits + 1`, the signed recoding's carry).
//! - **The reduction ends on the device**, split over threadgroups (see msm.metal), so the
//!   host adds `windows * reduce_groups` partials rather than walking buckets.
//! - **Point sets.** A plan runs over points `[0, dense)` then `idx`, so H's dense scalars
//!   need no list and a plain witness MSM lists only the scalars that are neither 0 nor 1.
//!   Every MSM over one plan's scalars shares its counting sort, and the accumulations of
//!   one group go out as one wide dispatch per step ([`AccSet`]): A, B-in-G1 and L over the
//!   grouped witness are one plan of three.
//! - **The top window.** Its digits hold only the scalars' last few bits, so at H's size a
//!   handful of its buckets take every entry and thousands of slices' spills; those rows
//!   are merged by a threadgroup each (`bls_msm_merge_fat_*`), 42 ms to 3 on js_16x16_d32.
//! - **Command buffers.** The accumulation is split across command buffers of at most
//!   [`SPLIT_BUDGET`] mixed additions, about 10 ms on the M2 Max, so macOS can preempt
//!   between them (BN254's interactivity kills); every buffer is sealed. A long one is cut
//!   in time: a dispatch runs a few entries of every slice of the plan (see
//!   [`dispatches`]).

use std::sync::Mutex;

use objc2::rc::Retained;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder};
use snarkrs_field::bls12_381::point::{BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, G1Affine, G1Projective, G2Affine, G2Projective};
use snarkrs_field::CurveGroup;
use snarkrs_gpu_layout::bls12_381::{PackedG1Affine, PackedG1Xyzz, PackedG2Affine, PackedG2Xyzz};
use snarkrs_gpu_layout::Reduced;
use snarkrs_groth16::ProveError;

pub use snarkrs_msm::bls12_381::device::MsmTuning;

use super::{bad, NAME};
use crate::cb::{Seal, Token};
use crate::enc::set_params;
use crate::env_parse;
use crate::mtl::{
    self, Buffer, CommandBuffer, CommandQueueRef, ComputeCommandEncoder, ComputePipelineState,
    Device, DeviceRef, Library,
};

/// Widest window: 2^15 buckets of 192 bytes a window.
const MAX_WINDOW: u32 = 16;
/// A bucket's share of a window's cost, in mixed additions: the reduction's two full
/// additions (about 1.4 each), the clear and the merge's read.
const BUCKET_WEIGHT: u64 = 3;
/// Entries a thread of the accumulation owns, before small plans trade it for threads.
const SLICE_LEN: usize = 64;
/// Accumulation threads a plan aims for at least; below it slices shorten.
const SEG_TARGET_THREADS: usize = 8192;
/// Reduction threads a plan aims for at least; above it a thread takes more buckets.
const REDUCE_TARGET_THREADS: usize = 4096;
/// The same for the G1 accumulations of a plan together ([`Plan::over`]). A lane's chain
/// is two additions a bucket and then a double and add of its first bucket's index, 13
/// doublings and up to 13 additions whatever the lane holds, so few lanes are long chains
/// and many are mostly that tail: at 2^18 on the M2 Max H's 155,648 buckets reduce in 11.5
/// ms over 2,432 lanes of 64, 7.9 over 4,864, 5.6 over 9,728 and 7.9 over 19,456, and the
/// grouped witness's 73,728 in 6.2 over 2,304, 4.4 over 4,608, 3.5 over 9,216, 5.3 over
/// 18,432 and 7.9 over 36,864.
const REDUCE_LANES: usize = 6144;
/// Threads per threadgroup in the reduction and the ones sum. Must equal `BLS_REDUCE_TG`.
const REDUCE_TG: usize = 64;
/// The reduction's threadgroup: one SIMD group, whose lanes fold by shuffles.
const SIMD: usize = 32;
/// Most ones-sum threadgroups.
const ONES_GROUPS: usize = 64;
/// Threads of the prefix sum. Must equal `BLS_SCAN_TG`.
const SCAN_TG: usize = 256;
/// A G2 addition in G1 ones, for the command buffer budget. The chains in
/// `metal/tests/bls12_381_field.rs` say 4 (41-45 M/s against 157-167); 8 is from when 4
/// gave G2 buffers of 22-25 ms against G1's 11, half of each a piece of one slice that the
/// accumulation no longer cuts, and is not measured again.
const G2_WEIGHT: usize = 8;
/// Budgets one piece of a G2 accumulation takes, in a buffer of its own. A G2 slice's chain
/// of 64 is 11 ms however few slices run beside it: 2,048 slices of mixed additions take
/// 11.8 ms, 4,096 14.1, 7,783 17.2 and 11,118 22.1. So 4, the ceremony's product buffers'
/// 17 ms.
const G2_PIECE: usize = 4;
/// Mixed additions one command buffer may hold.
pub(crate) const SPLIT_BUDGET: usize = 1 << 20;
/// Entries of a slice one dispatch of a long accumulation runs, at least and at most. The
/// M2 Max runs about 13,000 threads of whole slices at once and the rest after them, 146 M
/// mixed additions a second however the slices are cut into pieces of that width (H at
/// 2^18: 34.2 ms in 6 pieces of 64, in 5 of 77, 4 of 128 or 3 of 192), where every thread
/// of the plan in one dispatch of chains this short runs 166 to 176 M/s (31.1 ms at 32
/// entries, 30.0 at 16, 28.3 at 8, as slices of those lengths). `G16_BLS_METAL_CUT` forces
/// the length.
const CUT_MIN: usize = 8;
const CUT_MAX: usize = 16;
/// Threads a cut accumulation aims for at least, three times what the M2 Max runs at once;
/// below it slices shorten ([`Plan::over`]). Every dispatch of one ends with the threads
/// past the last full 13,000, which take a chain's time however few they are: the grouped
/// witness's 27,000 slices of 64 at 2^18 are 13.8 ms of accumulation and 2.3 of merge cut
/// in time where its 54,000 of 32 are 11.2 and 3.4 and 108,000 of 16 are 10.5 and 2.5,
/// while H's 77,824 of 64 are 32.0 and 2.6 against 31.8 and 4.4 at 32 and 30.3 and 7.1 at
/// 16: past three times, the merge's spills cost what the wider dispatch saves.
const WIDE: usize = 3 * 12_288;
/// Sentinel of an empty spill slot, `BLS_NO_ROW`.
#[cfg(test)]
const NO_ROW: u32 = u32::MAX;

/// Mirrors `BlsMsmParams` in msm.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MsmParams {
    c: u32,
    n_windows: u32,
    n_buckets: u32,
    dense: u32,
    n_idx: u32,
    n_points: u32,
    scalar_off: u32,
    base_off: u32,
    slice_len: u32,
    slices: u32,
    reduce_len: u32,
    reduce_groups: u32,
    seg_first: u32,
    /// Added to every `idx` entry, wrapping.
    idx_add: u32,
    n_acc: u32,
    base_stride: u32,
    dummy_rows: u32,
    /// The entries of every slice an accumulation dispatch runs, from the slice's first.
    cut_lo: u32,
    cut_hi: u32,
    pad: u32,
}
const _: () = assert!(core::mem::size_of::<MsmParams>() == 80);

/// Dummy rows per window under constant work, after every real bucket: where the zero
/// digits go, so every point puts one entry in every window. A power of two (a thread's
/// row is its index masked), several only to spread the atomics; BN254's `DUMMY_ROWS`.
const DUMMY_ROWS: usize = 64;
const _: () = assert!(DUMMY_ROWS.is_power_of_two());
/// Spill slots one thread of `bls_msm_fold_*` takes per level, BN254's `FOLD_LEN`: the
/// longer the group the longer each thread's dependent chain, the shorter the more levels.
const FOLD_LEN: usize = 8;

/// The most points, and witness entries, a plan's kernels address: a point's scalar words
/// are at `8 * point` and its entry carries `point << 1`, both in `u32`.
pub(crate) const MAX_POINTS: usize = 1 << 29;

/// The shape of one Pippenger: its point set, window and dispatch geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub c: u32,
    pub n_windows: usize,
    pub n_buckets: usize,
    pub dense: usize,
    pub n_idx: usize,
    pub slice_len: usize,
    pub slices: usize,
    pub reduce_len: usize,
    pub reduce_groups: usize,
    /// [`DUMMY_ROWS`] on a constant-work plan ([`Self::constant`]), 0 otherwise.
    pub dummy_rows: usize,
    /// What [`Self::over`], [`Self::reduce_len_for`] and [`dispatches`] plan with.
    tuning: MsmTuning,
}

/// The planner's overrides as the environment gives them: `G16_BLS_METAL_C` the window,
/// `G16_BLS_METAL_L` the slice length, `G16_BLS_METAL_REDUCE_THREADS` the reduction's
/// thread target and `G16_BLS_METAL_CUT` the entries a cut accumulation dispatch runs. A
/// backend reads them once, when it is built.
pub fn tuning_from_env() -> MsmTuning {
    MsmTuning {
        c: env_parse("G16_BLS_METAL_C"),
        slice_len: env_parse("G16_BLS_METAL_L"),
        seg_threads: None,
        reduce_threads: env_parse("G16_BLS_METAL_REDUCE_THREADS"),
        cut: env_parse("G16_BLS_METAL_CUT"),
    }
}

impl Plan {
    /// `n` dense points under constant work: every scalar planned at 255 bits whatever
    /// its value, a zero digit counted, scattered and accumulated into a dummy row, so
    /// the window, the entry count (`n` a window), every buffer and every dispatch follow
    /// `n` alone. The accumulation is `bls_msm_segmented_constant_*`, the merge the fixed
    /// tree of `bls_msm_fold_*` ([`Self::fold_levels`]) and the reduce
    /// `bls_msm_reduce_constant_*`, all on the complete formulas.
    pub fn constant(n: usize) -> Self {
        Self::constant_with(tuning_from_env(), n)
    }

    /// [`Self::constant`] with the overrides a backend read when it was built.
    pub fn constant_with(tuning: MsmTuning, n: usize) -> Self {
        Self {
            dummy_rows: DUMMY_ROWS,
            ..Self::with(tuning, n, 0, 255)
        }
    }

    /// `dense + n_idx` points whose scalars are below `2^bits`, with the overrides the
    /// environment gives now ([`tuning_from_env`]).
    pub fn new(dense: usize, n_idx: usize, bits: u32) -> Self {
        Self::with(tuning_from_env(), dense, n_idx, bits)
    }

    /// [`Self::new`] with the overrides a backend read when it was built.
    pub fn with(tuning: MsmTuning, dense: usize, n_idx: usize, bits: u32) -> Self {
        let m = dense + n_idx;
        let need = bits as usize + 1;
        let forced = tuning.c.filter(|c| (2..=MAX_WINDOW).contains(c));
        let c = forced.unwrap_or_else(|| {
            (2..=MAX_WINDOW)
                .min_by_key(|&c| {
                    let w = need.div_ceil(c as usize) as u64;
                    w * (m as u64 + BUCKET_WEIGHT * (1u64 << (c - 1)))
                })
                .expect("a non-empty range")
        });
        let n_windows = need.div_ceil(c as usize);
        let n_buckets = 1usize << (c - 1);
        let mut slice_len = tuning.slice_len.filter(|&l| l > 0).unwrap_or(SLICE_LEN);
        while slice_len > 8 && n_windows * m.div_ceil(slice_len) < SEG_TARGET_THREADS {
            slice_len /= 2;
        }
        let slices = m.div_ceil(slice_len).max(1);
        let reduce_len = reduce_len(
            n_windows * n_buckets,
            tuning.reduce_threads.unwrap_or(REDUCE_TARGET_THREADS),
        );
        let reduce_groups = n_buckets.div_ceil(SIMD * reduce_len);
        Self {
            c,
            n_windows,
            n_buckets,
            dense,
            n_idx,
            slice_len,
            slices,
            reduce_len,
            reduce_groups,
            dummy_rows: 0,
            tuning,
        }
    }

    /// The plan as `accs` accumulations in G1 run it at once (A, B-in-G1 and L over the
    /// grouped witness are three): slices halve, down to [`CUT_MAX`], while an accumulation
    /// that is cut in time (see [`dispatches`]) would be under [`WIDE`] threads, and the
    /// reduction's lanes are counted over all of them ([`REDUCE_LANES`]). Constant work
    /// keeps its slices and lanes, and so does an accumulation in G2 that shares the plan
    /// ([`Self::reduce_len_for`]).
    pub fn over(mut self, accs: usize) -> Self {
        if self.dummy_rows > 0 {
            return self;
        }
        if self.tuning.reduce_threads.is_none() {
            self.reduce_len = reduce_len(accs * self.n_windows * self.n_buckets, REDUCE_LANES);
            self.reduce_groups = self.n_buckets.div_ceil(SIMD * self.reduce_len);
        }
        let m = self.n_points();
        while self.slice_len > CUT_MAX
            && accs * self.n_windows * self.slices < WIDE
            && accs * self.n_windows * self.slices * self.slice_len > SPLIT_BUDGET
        {
            self.slice_len /= 2;
            self.slices = m.div_ceil(self.slice_len).max(1);
        }
        self
    }

    /// Buckets a lane of the reduction takes in `group`: the plan's in G1, and in G2 what
    /// one accumulation alone has, which [`Self::over`] leaves.
    pub(crate) fn reduce_len_for(&self, group: Group) -> usize {
        match group {
            Group::G1 => self.reduce_len,
            Group::G2 => reduce_len(
                self.n_windows * self.n_buckets,
                self.tuning.reduce_threads.unwrap_or(REDUCE_TARGET_THREADS),
            ),
        }
    }

    /// Reduction threadgroups (SIMD groups) a window of one accumulation takes.
    pub(crate) fn reduce_groups_for(&self, group: Group) -> usize {
        self.n_buckets.div_ceil(SIMD * self.reduce_len_for(group))
    }

    pub fn n_points(&self) -> usize {
        self.dense + self.n_idx
    }

    /// Refuses a plan whose kernels would compute an index past `u32`: window `w` owns the
    /// entries from `w * n_points`, so the last window's run to `n_windows * n_points`, and
    /// a dense point past [`MAX_POINTS`] has its scalar's words past it.
    pub(crate) fn check_indices(&self) -> Result<(), ProveError> {
        let np = self.n_points();
        match self.n_windows.checked_mul(np) {
            Some(e) if e <= u32::MAX as usize && np <= MAX_POINTS => Ok(()),
            _ => Err(bad(format!(
                "{} windows of {np} points are past what the kernels index in u32",
                self.n_windows
            ))),
        }
    }

    #[cfg(test)]
    fn rows(&self) -> usize {
        self.n_windows * self.n_buckets
    }

    /// Bucket rows an accumulation owns: the real ones, then the dummy ones.
    fn stride(&self) -> usize {
        self.n_windows * (self.n_buckets + self.dummy_rows)
    }

    /// Spill slots a slice writes: its head run's, and under constant work its last run's
    /// too, since there the fold rather than the accumulation finishes a bucket.
    fn spill_per_slice(&self) -> usize {
        if self.dummy_rows > 0 {
            2
        } else {
            1
        }
    }

    /// The constant-work fold's levels, `(slots per window in, groups per window)`, the
    /// last spanning each window in one group; empty on any other plan.
    pub(crate) fn fold_levels(&self) -> Vec<(usize, usize)> {
        if self.dummy_rows == 0 {
            return Vec::new();
        }
        let mut levels = Vec::new();
        let mut m = 2 * self.slices;
        loop {
            let groups = m.div_ceil(FOLD_LEN);
            levels.push((m, groups));
            if groups == 1 {
                return levels;
            }
            m = 2 * groups;
        }
    }

    fn params(&self) -> MsmParams {
        MsmParams {
            c: self.c,
            n_windows: self.n_windows as u32,
            n_buckets: self.n_buckets as u32,
            dense: self.dense as u32,
            n_idx: self.n_idx as u32,
            n_points: self.n_points() as u32,
            slice_len: self.slice_len as u32,
            slices: self.slices as u32,
            reduce_len: self.reduce_len as u32,
            reduce_groups: self.reduce_groups as u32,
            dummy_rows: self.dummy_rows as u32,
            ..MsmParams::default()
        }
    }
}

/// Buckets a lane of a reduction over `rows` bucket rows takes: the least power of two, 64
/// at most, that leaves under twice `target` lanes.
fn reduce_len(rows: usize, target: usize) -> usize {
    let mut len = 1;
    while len < 64 && rows / (2 * len) >= target {
        len *= 2;
    }
    len
}

/// Which group a plan accumulates in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    G1,
    G2,
}

impl Group {
    /// Bytes of one XYZZ point.
    pub(crate) fn xyzz(self) -> usize {
        match self {
            Group::G1 => core::mem::size_of::<PackedG1Xyzz>(),
            Group::G2 => core::mem::size_of::<PackedG2Xyzz>(),
        }
    }

    /// An addition in G1 ones, for the command buffer budget.
    fn weight(self) -> usize {
        match self {
            Group::G1 => 1,
            Group::G2 => G2_WEIGHT,
        }
    }
}

#[cfg(test)]
thread_local! {
    /// A test's own `(threads a dispatch, entries of a slice a dispatch)` for every
    /// accumulation this thread plans and encodes, in place of [`dispatches`]' choice.
    static FORCED: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// Sets this thread's forced dispatch shape, `None` for [`dispatches`]' own.
#[cfg(test)]
pub(crate) fn force_dispatches(shape: Option<(usize, usize)>) {
    FORCED.set(shape);
}

/// How an accumulation over `threads` slices of `plan` goes out, as `(threads a dispatch,
/// entries of a slice a dispatch)`; `weight` is an entry's cost in half mixed additions.
/// One that fits a buffer's budget is one dispatch of whole slices. A longer one is cut in
/// time and not in width: every dispatch runs the next [`CUT_MIN`] to [`CUT_MAX`] entries
/// of every slice, as many as the budget holds, a thread's open run kept in its state slot
/// between two, and only a plan too wide for the budget at `CUT_MIN` goes in equal pieces
/// of its slices as well. Constant work is not cut in time: its dispatches are equal
/// pieces of whole slices, as many as the budget holds.
fn dispatches(plan: &Plan, group: Group, weight: usize, threads: usize) -> (usize, usize) {
    let budget = match group {
        Group::G1 => SPLIT_BUDGET,
        Group::G2 => G2_PIECE * SPLIT_BUDGET,
    };
    // Entries a dispatch may hold.
    let fit = 2 * budget / weight;
    let len = plan.slice_len;
    let equal = |fit: usize| threads.div_ceil(threads.div_ceil(fit.max(1)).max(1)).max(1);
    if plan.dummy_rows > 0 {
        return (equal(fit / len), len);
    }
    #[cfg(test)]
    if let Some((each, cut)) = FORCED.get() {
        return (each.clamp(1, threads.max(1)), cut.clamp(1, len));
    }
    if threads * len <= fit {
        return (threads.max(1), len);
    }
    let cut = plan
        .tuning
        .cut
        .filter(|&l| l > 0)
        .unwrap_or((fit / threads).clamp(CUT_MIN, CUT_MAX))
        .min(len);
    // Equal cuts, the last no shorter than the rest by more than one.
    let cut = len.div_ceil(len.div_ceil(cut));
    (equal(fit / cut), cut)
}

/// One group's accumulation, merge, reduction and ones-sum pipelines.
struct GroupPipes {
    clear: ComputePipelineState,
    segmented: ComputePipelineState,
    segmented_x: ComputePipelineState,
    presum: ComputePipelineState,
    merge_fat: ComputePipelineState,
    merge: ComputePipelineState,
    reduce: ComputePipelineState,
    ones: ComputePipelineState,
    segmented_constant: ComputePipelineState,
    fold: ComputePipelineState,
    reduce_constant: ComputePipelineState,
}

/// The MSM pipelines, from the backend's one library. `g2` when it was compiled with G2.
pub(crate) struct MsmPipes {
    zero: ComputePipelineState,
    count: ComputePipelineState,
    scan: ComputePipelineState,
    scatter: ComputePipelineState,
    g1: GroupPipes,
    g2: Option<GroupPipes>,
}

impl MsmPipes {
    pub(crate) fn new(device: &DeviceRef, library: &Library, g2: bool) -> Result<Self, ProveError> {
        let pso = |name: &str| -> Result<ComputePipelineState, ProveError> {
            let f = mtl::function(library, name).map_err(|e| bad(format!("{name}: {e}")))?;
            mtl::pipeline(device, &f).map_err(|e| bad(format!("pipeline {name}: {e}")))
        };
        let group = |g: &str| -> Result<GroupPipes, ProveError> {
            let reduce = pso(&format!("bls_msm_reduce_{g}"))?;
            // Its threadgroups are one SIMD group, folded by lane shuffles.
            let width = objc2_metal::MTLComputePipelineState::threadExecutionWidth(&*reduce);
            if width != SIMD {
                return Err(bad(format!(
                    "SIMD width {width}, the reduction needs {SIMD}"
                )));
            }
            Ok(GroupPipes {
                clear: pso(&format!("bls_msm_clear_{g}"))?,
                segmented: pso(&format!("bls_msm_segmented_{g}"))?,
                segmented_x: pso(&format!("bls_msm_segmented_x_{g}"))?,
                presum: pso(&format!("bls_msm_presum_{g}"))?,
                merge_fat: pso(&format!("bls_msm_merge_fat_{g}"))?,
                merge: pso(&format!("bls_msm_merge_{g}"))?,
                reduce,
                ones: pso(&format!("bls_msm_ones_{g}"))?,
                segmented_constant: pso(&format!("bls_msm_segmented_constant_{g}"))?,
                fold: pso(&format!("bls_msm_fold_{g}"))?,
                reduce_constant: pso(&format!("bls_msm_reduce_constant_{g}"))?,
            })
        };
        Ok(Self {
            zero: pso("bls_msm_zero")?,
            count: pso("bls_msm_count")?,
            scan: pso("bls_msm_scan")?,
            scatter: pso("bls_msm_scatter")?,
            g1: group("g1")?,
            g2: g2.then(|| group("g2")).transpose()?,
        })
    }

    pub(crate) fn has_g2(&self) -> bool {
        self.g2.is_some()
    }

    fn group(&self, g: Group) -> &GroupPipes {
        match g {
            Group::G1 => &self.g1,
            Group::G2 => self.g2.as_ref().expect("a G2 plan on a library without G2"),
        }
    }
}

// ---------------------------------------------------------------------------
// Submission
// ---------------------------------------------------------------------------

/// Command buffers committed back to back on one queue, each ending with its seal, and
/// waited on together. [`Self::enc`] gives the open encoder; [`Self::cut`] ends the buffer
/// so the next encoder starts a new one; [`Self::charge`] cuts first when the buffer
/// already holds [`SPLIT_BUDGET`] mixed additions.
pub(crate) struct Submit<'a> {
    queue: &'a CommandQueueRef,
    seal: &'a Seal,
    done: Vec<(&'static str, CommandBuffer, Token)>,
    /// Buffers of `done` already waited on, by [`Self::wait_committed`].
    waited: usize,
    open: Option<(&'static str, CommandBuffer, ComputeCommandEncoder)>,
    spent: usize,
}

impl<'a> Submit<'a> {
    pub(crate) fn new(queue: &'a CommandQueueRef, seal: &'a Seal) -> Self {
        Self {
            queue,
            seal,
            done: Vec::new(),
            waited: 0,
            open: None,
            spent: 0,
        }
    }

    /// The open encoder, opening a command buffer labelled `label` if none is.
    pub(crate) fn enc(&mut self, label: &'static str) -> ComputeCommandEncoder {
        if self.open.is_none() {
            let cb = crate::cb::command_buffer(self.queue);
            let enc = mtl::encoder(&cb);
            mtl::set_label(&enc, label);
            self.open = Some((label, cb, enc));
        }
        Retained::clone(&self.open.as_ref().expect("just opened").2)
    }

    /// Seals and commits the open buffer, if any.
    pub(crate) fn cut(&mut self) {
        if let Some((label, cb, enc)) = self.open.take() {
            let token = self.seal.encode(&enc);
            enc.endEncoding();
            cb.commit();
            self.done.push((label, cb, token));
        }
        self.spent = 0;
    }

    /// Room for `cost` more mixed additions in the open buffer: cuts it first when it would
    /// pass the budget and already holds something.
    fn charge(&mut self, cost: usize) {
        if self.spent > 0 && self.spent + cost > SPLIT_BUDGET {
            self.cut();
        }
        self.spent += cost;
    }

    /// Commits what is open and gives the count of buffers committed so far, for
    /// [`Self::wait_committed`].
    pub(crate) fn mark(&mut self) -> usize {
        self.cut();
        self.done.len()
    }

    /// Commits what is open and waits on the first `mark` buffers in order, so the host can
    /// read what they wrote while the ones committed behind them run. More may be encoded
    /// after it.
    pub(crate) fn wait_committed(&mut self, mark: usize) -> Result<(), ProveError> {
        self.cut();
        while self.waited < mark {
            let (label, cb, token) = &self.done[self.waited];
            self.waited += 1;
            self.seal.wait(cb, *token, label)?;
        }
        Ok(())
    }

    /// Commits what is open and waits on the buffers in order, refusing at the first that
    /// failed. The rest are still waited on, by `Drop`, before this returns, so nothing of
    /// this attempt is running when a retry encodes against the same scratch.
    pub(crate) fn finish(mut self) -> Result<(), ProveError> {
        let all = self.mark();
        self.wait_committed(all)
    }
}

impl Drop for Submit<'_> {
    /// A submission dropped on an error path still waits on what it committed.
    fn drop(&mut self) {
        if let Some((_, cb, enc)) = self.open.take() {
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
        }
        for (_, cb, _) in &self.done {
            cb.waitUntilCompleted();
        }
    }
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// Shared buffers kept between proofs: a fresh one faults its pages in on first touch.
pub(crate) struct Pool {
    device: Device,
    free: Mutex<Vec<Buffer>>,
}

impl Pool {
    pub(crate) fn new(device: Device) -> Self {
        Self {
            device,
            free: Mutex::new(Vec::new()),
        }
    }

    /// The smallest pooled buffer of at least `bytes` and at most a quarter more, or a new
    /// one.
    pub(crate) fn take(&self, bytes: usize) -> Result<Buffer, ProveError> {
        let bytes = bytes.max(4);
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let best = free
            .iter()
            .enumerate()
            .filter(|(_, b)| b.length() >= bytes && b.length() - bytes <= bytes / 4)
            .min_by_key(|(_, b)| b.length())
            .map(|(i, _)| i);
        if let Some(i) = best {
            return Ok(free.swap_remove(i));
        }
        drop(free);
        crate::alloc::shared(&self.device, bytes)
    }

    /// Back into the pool, zeroed: each held witness digits, buckets or partial sums.
    pub(crate) fn give(&self, bufs: impl IntoIterator<Item = Buffer>) {
        let bufs: Vec<Buffer> = bufs.into_iter().collect();
        crate::alloc::scrub_on_device(&bufs.iter().collect::<Vec<_>>());
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.extend(bufs);
        if free.len() > 48 {
            free.sort_by_key(|b| std::cmp::Reverse(b.length()));
            free.truncate(48);
        }
    }
}

/// Spill counts above which a row is merged by a threadgroup. Must equal `BLS_FAT_SPILLS`.
const FAT_SPILLS: usize = 32;

/// One set of accumulations' device scratch: `n` bucket arrays, spill slots and partials,
/// back to back, and the merge's list of fat rows.
struct SetScratch {
    group: Group,
    n: usize,
    buckets: Buffer,
    spill_pts: Buffer,
    spill_rows: Buffer,
    partials: Buffer,
    fat_count: Buffer,
    fat: Buffer,
    /// The constant-work fold's other side, points and rows: its levels ping-pong between
    /// these and the spill slots.
    fold: Option<(Buffer, Buffer)>,
    /// A slot a slice for the open run's sum and row between two dispatches of an
    /// accumulation cut in time (see [`dispatches`]); `None` when none of the set's is.
    state: Option<(Buffer, Buffer)>,
}

/// One plan's device scratch: its counting sort, and one [`SetScratch`] per set of
/// accumulations over it.
pub(crate) struct PlanScratch {
    counts: Buffer,
    cursor: Buffer,
    entries: Buffer,
    sets: Vec<SetScratch>,
}

impl PlanScratch {
    /// For accumulation sets of `(group, accumulations)`, in the order they are encoded.
    pub(crate) fn take(
        pool: &Pool,
        plan: &Plan,
        sets: &[(Group, usize)],
    ) -> Result<Self, ProveError> {
        plan.check_indices()?;
        let b = crate::alloc::bytes;
        let rows = plan.stride();
        let spills = plan.n_windows * plan.slices;
        let slots = spills * plan.spill_per_slice();
        // The fold's first level writes the most: two slots a group.
        let fold = plan
            .fold_levels()
            .first()
            .map(|&(_, groups)| 2 * plan.n_windows * groups);
        Ok(Self {
            counts: pool.take(b(&[rows, 4])?)?,
            cursor: pool.take(b(&[rows, 4])?)?,
            entries: pool.take(b(&[plan.n_windows, plan.n_points().max(1), 8])?)?,
            sets: sets
                .iter()
                .map(|&(group, n)| {
                    let xyzz = group.xyzz();
                    // At a full addition's weight, the heavier of the two a set may have.
                    let (_, cut) = dispatches(plan, group, 3 * group.weight(), n * spills);
                    Ok(SetScratch {
                        group,
                        n,
                        buckets: pool.take(b(&[n, rows, xyzz])?)?,
                        spill_pts: pool.take(b(&[n, slots, xyzz])?)?,
                        spill_rows: pool.take(b(&[n, slots, 4])?)?,
                        partials: pool.take(b(&[
                            n,
                            plan.n_windows,
                            plan.reduce_groups_for(group),
                            xyzz,
                        ])?)?,
                        fat_count: pool.take(4)?,
                        fat: pool.take(b(&[n * spills / FAT_SPILLS + 1, 4])?)?,
                        fold: fold
                            .map(|f| -> Result<_, ProveError> {
                                Ok((pool.take(b(&[n, f, xyzz])?)?, pool.take(b(&[n, f, 4])?)?))
                            })
                            .transpose()?,
                        state: (cut < plan.slice_len)
                            .then(|| -> Result<_, ProveError> {
                                Ok((
                                    pool.take(b(&[n, spills, xyzz])?)?,
                                    pool.take(b(&[n, spills, 4])?)?,
                                ))
                            })
                            .transpose()?,
                    })
                })
                .collect::<Result<_, ProveError>>()?,
        })
    }

    pub(crate) fn give(self, pool: &Pool) {
        let Self {
            counts,
            cursor,
            entries,
            sets,
        } = self;
        pool.give(
            [counts, cursor, entries]
                .into_iter()
                .chain(sets.into_iter().flat_map(|k| {
                    [
                        k.buckets,
                        k.spill_pts,
                        k.spill_rows,
                        k.partials,
                        k.fat_count,
                        k.fat,
                    ]
                    .into_iter()
                    .chain(k.fold.into_iter().flat_map(|(p, r)| [p, r]))
                    .chain(k.state.into_iter().flat_map(|(p, r)| [p, r]))
                })),
        );
    }
}

/// A run of `u32`s on the device: a buffer and the byte offset it starts at.
#[derive(Clone, Copy)]
pub(crate) struct Words<'a> {
    pub buf: &'a Buffer,
    pub off: usize,
}

/// Where one plan's points come from.
#[derive(Clone, Copy)]
pub(crate) struct Points<'a> {
    /// Standard-form scalars, 8 `u32` each; a point's is at `scalar_off + point`.
    pub scalars: &'a Buffer,
    pub scalar_off: u32,
    /// The listed points after the dense ones, each plus `idx_add`.
    pub idx: Words<'a>,
    pub idx_add: u32,
}

/// Bases: a buffer, the offset a point's base is at (wrapping), their group, and whether
/// they are pre-summed XYZZ points rather than affine ones.
#[derive(Clone, Copy)]
pub(crate) struct Bases<'a> {
    pub buf: &'a Buffer,
    pub off: u32,
    pub group: Group,
    pub xyzz: bool,
}

impl<'a> Bases<'a> {
    /// Affine bases of `group` from `off`.
    pub(crate) fn affine(buf: &'a Buffer, off: u32, group: Group) -> Self {
        Self {
            buf,
            off,
            group,
            xyzz: false,
        }
    }
}

/// `n` accumulations over one plan in one group: accumulation `a` reads its bases from
/// `bases.off + a * stride`.
#[derive(Clone, Copy)]
pub(crate) struct AccSet<'a> {
    pub bases: Bases<'a>,
    pub n: usize,
    pub stride: u32,
}

/// Whether `G16_BLS_METAL_PROFILE` is set: every kernel family then gets command buffers
/// of its own.
fn profile() -> bool {
    std::env::var_os("G16_BLS_METAL_PROFILE").is_some()
}

/// Encodes one plan: its counting sort, then for each set its accumulations (one wide
/// dispatch for all of a set's), merge and reduction. `scratch` must have been taken for
/// the same sets, in order.
pub(crate) fn encode_plan(
    pipes: &MsmPipes,
    sub: &mut Submit<'_>,
    plan: &Plan,
    points: Points<'_>,
    sets: &[AccSet<'_>],
    scratch: &PlanScratch,
) {
    let mut p = plan.params();
    p.scalar_off = points.scalar_off;
    p.idx_add = points.idx_add;
    let rows = plan.stride();
    let np = plan.n_points();
    let constant = plan.dummy_rows > 0;

    // `G16_BLS_METAL_PROFILE=1` gives the counting sort, each set's accumulation, its merge
    // and its reduction buffers of their own, so `G16_METAL_CB_TIMES=1` times each.
    let profile = profile();
    if profile {
        sub.cut();
    }
    // The counting sort: a few scalar reads and atomics per point and window, charged as
    // a tenth of a mixed addition each.
    sub.charge(np * plan.n_windows / 10);
    let enc = sub.enc("bls msm digits");
    enc.setComputePipelineState(&pipes.zero);
    mtl::set_buffer(&enc, 0, &scratch.counts, 0);
    set_params(&enc, 1, &(rows as u32));
    crate::enc::dispatch_1d(&enc, &pipes.zero, rows, 256);

    enc.setComputePipelineState(&pipes.count);
    mtl::set_buffer(&enc, 0, points.scalars, 0);
    mtl::set_buffer(&enc, 1, points.idx.buf, points.idx.off);
    mtl::set_buffer(&enc, 2, &scratch.counts, 0);
    set_params(&enc, 3, &p);
    crate::enc::dispatch_1d(&enc, &pipes.count, np, 256);

    enc.setComputePipelineState(&pipes.scan);
    mtl::set_buffer(&enc, 0, &scratch.counts, 0);
    mtl::set_buffer(&enc, 1, &scratch.cursor, 0);
    set_params(&enc, 2, &p);
    let scan_tg = SCAN_TG
        .min(objc2_metal::MTLComputePipelineState::maxTotalThreadsPerThreadgroup(&*pipes.scan));
    crate::cb::dispatch_thread_groups(&enc, mtl::size(plan.n_windows), mtl::size(scan_tg));

    enc.setComputePipelineState(&pipes.scatter);
    mtl::set_buffer(&enc, 0, points.scalars, 0);
    mtl::set_buffer(&enc, 1, points.idx.buf, points.idx.off);
    mtl::set_buffer(&enc, 2, &scratch.cursor, 0);
    mtl::set_buffer(&enc, 3, &scratch.entries, 0);
    set_params(&enc, 4, &p);
    crate::enc::dispatch_1d(&enc, &pipes.scatter, np, 256);

    for (set, k) in sets.iter().zip(&scratch.sets) {
        debug_assert_eq!((set.bases.group, set.n), (k.group, k.n));
        if profile {
            sub.cut();
        }
        let b = set.bases;
        let gp = pipes.group(b.group);
        // In half mixed additions: a full addition is about 1.5 mixed ones, and so is a
        // complete one.
        let weight = b.group.weight() * if b.xyzz || constant { 3 } else { 2 };
        let segmented = if constant {
            assert!(!b.xyzz, "a constant-work plan over pre-summed bases");
            &gp.segmented_constant
        } else if b.xyzz {
            &gp.segmented_x
        } else {
            &gp.segmented
        };
        let mut p = p;
        p.base_off = b.off;
        p.n_acc = set.n as u32;
        p.base_stride = set.stride;
        p.reduce_len = plan.reduce_len_for(b.group) as u32;
        p.reduce_groups = plan.reduce_groups_for(b.group) as u32;
        let all_rows = set.n * rows;
        sub.charge(weight * all_rows / 8);
        let enc = sub.enc("bls msm accumulate");
        enc.setComputePipelineState(&gp.clear);
        mtl::set_buffer(&enc, 0, &k.buckets, 0);
        set_params(&enc, 1, &p);
        crate::enc::dispatch_1d(&enc, &gp.clear, all_rows, 256);

        // The accumulation: every slice's next few entries a dispatch, or whole slices in
        // equal pieces (see `dispatches`). A dispatch the open buffer has no room for
        // starts the next.
        let total = set.n * plan.n_windows * plan.slices;
        let (each, cut) = dispatches(plan, b.group, weight, total);
        // Read only past a slice's first cut: an accumulation in one dispatch has none.
        debug_assert!(cut == plan.slice_len || k.state.is_some());
        let (state_pts, state_rows) = match &k.state {
            Some((pts, rows)) => (pts, rows),
            None => (&k.spill_pts, &k.spill_rows),
        };
        let mut first = 0;
        while first < total {
            let n = each.min(total - first);
            p.seg_first = first as u32;
            let mut lo = 0;
            while lo < plan.slice_len {
                let hi = (lo + cut).min(plan.slice_len);
                (p.cut_lo, p.cut_hi) = (lo as u32, hi as u32);
                sub.charge(weight * n * (hi - lo) / 2);
                let enc = sub.enc("bls msm accumulate");
                enc.setComputePipelineState(segmented);
                if constant {
                    // Reads no cursor: the region is full and the slice bounds follow `n`.
                    mtl::set_buffer(&enc, 0, &scratch.entries, 0);
                    mtl::set_buffer(&enc, 1, b.buf, 0);
                    mtl::set_buffer(&enc, 2, &k.buckets, 0);
                    mtl::set_buffer(&enc, 3, &k.spill_pts, 0);
                    mtl::set_buffer(&enc, 4, &k.spill_rows, 0);
                    set_params(&enc, 5, &p);
                } else {
                    mtl::set_buffer(&enc, 0, &scratch.entries, 0);
                    mtl::set_buffer(&enc, 1, b.buf, 0);
                    mtl::set_buffer(&enc, 2, &scratch.cursor, 0);
                    mtl::set_buffer(&enc, 3, &k.buckets, 0);
                    mtl::set_buffer(&enc, 4, &k.spill_pts, 0);
                    mtl::set_buffer(&enc, 5, &k.spill_rows, 0);
                    mtl::set_buffer(&enc, 6, state_pts, 0);
                    mtl::set_buffer(&enc, 7, state_rows, 0);
                    set_params(&enc, 8, &p);
                }
                crate::enc::dispatch_1d(&enc, segmented, n, 64);
                lo = hi;
            }
            first += n;
        }
        p.seg_first = 0;

        if constant {
            encode_fold(gp, sub, plan, &p, set.n, weight, k, profile);
            if b.group == Group::G2 {
                sub.cut();
            }
            let enc = sub.enc("bls msm reduce");
            enc.setComputePipelineState(&gp.reduce_constant);
            mtl::set_buffer(&enc, 0, &k.buckets, 0);
            mtl::set_buffer(&enc, 1, &k.partials, 0);
            set_params(&enc, 2, &p);
            crate::cb::dispatch_thread_groups(
                &enc,
                mtl::size(set.n * plan.n_windows * plan.reduce_groups_for(b.group)),
                mtl::size(SIMD),
            );
            continue;
        }

        if profile {
            sub.cut();
        }
        sub.charge(weight * 3 * all_rows / 2);
        let enc = sub.enc("bls msm merge");
        enc.setComputePipelineState(&pipes.zero);
        mtl::set_buffer(&enc, 0, &k.fat_count, 0);
        set_params(&enc, 1, &1u32);
        crate::enc::dispatch_1d(&enc, &pipes.zero, 1, 1);
        enc.setComputePipelineState(&gp.merge);
        mtl::set_buffer(&enc, 0, &k.buckets, 0);
        mtl::set_buffer(&enc, 1, &scratch.counts, 0);
        mtl::set_buffer(&enc, 2, &scratch.cursor, 0);
        mtl::set_buffer(&enc, 3, &k.spill_pts, 0);
        mtl::set_buffer(&enc, 4, &k.spill_rows, 0);
        mtl::set_buffer(&enc, 5, &k.fat_count, 0);
        mtl::set_buffer(&enc, 6, &k.fat, 0);
        set_params(&enc, 7, &p);
        crate::enc::dispatch_1d(&enc, &gp.merge, all_rows, 64);
        // Every row the merge listed as fat, a threadgroup each; the rest exit at once.
        enc.setComputePipelineState(&gp.merge_fat);
        crate::cb::dispatch_thread_groups(
            &enc,
            mtl::size(set.n * plan.n_windows * plan.slices / FAT_SPILLS + 1),
            mtl::size(REDUCE_TG),
        );

        // A G2 reduction is its lanes' chains, 14 to 31 ms, and its merge 7 to 10.
        if profile || b.group == Group::G2 {
            sub.cut();
        }
        let enc = sub.enc("bls msm reduce");
        enc.setComputePipelineState(&gp.reduce);
        mtl::set_buffer(&enc, 0, &k.buckets, 0);
        mtl::set_buffer(&enc, 1, &k.partials, 0);
        set_params(&enc, 2, &p);
        crate::cb::dispatch_thread_groups(
            &enc,
            mtl::size(set.n * plan.n_windows * plan.reduce_groups_for(b.group)),
            mtl::size(SIMD),
        );
    }
}

/// The constant-work merge: every level of `bls_msm_fold_*` over `n` accumulations,
/// ping-ponging between the spill slots and the fold buffers, each level a dispatch of its
/// own so the next reads what it wrote.
#[allow(clippy::too_many_arguments)]
fn encode_fold(
    gp: &GroupPipes,
    sub: &mut Submit<'_>,
    plan: &Plan,
    p: &MsmParams,
    n: usize,
    weight: usize,
    k: &SetScratch,
    profile: bool,
) {
    let (fold_pts, fold_rows) = k.fold.as_ref().expect("a constant plan has fold buffers");
    let levels = plan.fold_levels();
    if profile {
        sub.cut();
    }
    for (level, &(m_in, groups)) in levels.iter().enumerate() {
        let spill = (&k.spill_pts, &k.spill_rows);
        let (src, dst) = if level % 2 == 0 {
            (spill, (fold_pts, fold_rows))
        } else {
            ((fold_pts, fold_rows), spill)
        };
        let last = level + 1 == levels.len();
        let f: [u32; 4] = [m_in as u32, groups as u32, FOLD_LEN as u32, last as u32];
        let threads = n * plan.n_windows * groups;
        sub.charge(weight * threads * FOLD_LEN / 2);
        let enc = sub.enc("bls msm fold");
        enc.setComputePipelineState(&gp.fold);
        mtl::set_buffer(&enc, 0, src.0, 0);
        mtl::set_buffer(&enc, 1, src.1, 0);
        mtl::set_buffer(&enc, 2, dst.0, 0);
        mtl::set_buffer(&enc, 3, dst.1, 0);
        mtl::set_buffer(&enc, 4, &k.buckets, 0);
        set_params(&enc, 5, p);
        set_params(&enc, 6, &f);
        crate::enc::dispatch_1d(&enc, &gp.fold, threads, 64);
    }
    if profile {
        sub.cut();
    }
}

/// Threadgroups the ones sum over `n` bases uses.
pub(crate) fn ones_groups(n: usize) -> usize {
    n.div_ceil(REDUCE_TG * 32).clamp(1, ONES_GROUPS)
}

/// Encodes the sum of `n` bases listed in `ones` (each at `bases.off + entry`) into
/// `partials`, [`ones_groups`] of them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_ones(
    pipes: &MsmPipes,
    group: Group,
    sub: &mut Submit<'_>,
    ones: Words<'_>,
    n: usize,
    bases: Bases<'_>,
    partials: &Buffer,
) {
    if n == 0 {
        return;
    }
    let gp = pipes.group(group);
    if profile() {
        sub.cut();
    }
    sub.charge(n * if group == Group::G2 { G2_WEIGHT } else { 1 });
    let enc = sub.enc("bls msm ones");
    enc.setComputePipelineState(&gp.ones);
    mtl::set_buffer(&enc, 0, ones.buf, ones.off);
    mtl::set_buffer(&enc, 1, bases.buf, 0);
    mtl::set_buffer(&enc, 2, partials, 0);
    set_params(&enc, 3, &[n as u32, bases.off]);
    crate::cb::dispatch_thread_groups(&enc, mtl::size(ones_groups(n)), mtl::size(REDUCE_TG));
}

/// Mirrors `BlsPresumSet` in msm.metal.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PresumSet {
    lo: u32,
    hi: u32,
    base_off: u32,
    pad: u32,
}

/// Mirrors `BlsPresumParams` in msm.metal.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PresumParams {
    groups: u32,
    sets: u32,
    pad0: u32,
    pad1: u32,
    set: [PresumSet; 4],
}

/// The witness entries grouped by value: `members` lists the entries of group `g` at
/// `start[g] .. start[g + 1]`.
#[derive(Clone, Copy)]
pub(crate) struct Groups<'a> {
    pub members: &'a Buffer,
    pub start: &'a Buffer,
    pub groups: usize,
    pub entries: usize,
}

/// Encodes, for each `(lo, hi, base_off)` of `sets` (at most four), the pre-sum of every
/// group into `out` (set `i`'s group `g` at `i * groups + g`): the affine `bases` of its
/// members in `lo..hi`, member `m`'s at `base_off + m`.
pub(crate) fn encode_presum(
    pipes: &MsmPipes,
    sub: &mut Submit<'_>,
    g: Groups<'_>,
    sets: &[(u32, u32, u32)],
    group: Group,
    bases: &Buffer,
    out: &Buffer,
) {
    if g.groups == 0 || sets.is_empty() {
        return;
    }
    assert!(sets.len() <= 4, "at most four pre-sum sets a dispatch");
    let gp = pipes.group(group);
    let weight = if group == Group::G2 { G2_WEIGHT } else { 1 };
    if profile() {
        sub.cut();
    }
    sub.charge(sets.len() * g.entries * weight);
    let enc = sub.enc("bls msm presum");
    enc.setComputePipelineState(&gp.presum);
    mtl::set_buffer(&enc, 0, g.members, 0);
    mtl::set_buffer(&enc, 1, g.start, 0);
    mtl::set_buffer(&enc, 2, bases, 0);
    mtl::set_buffer(&enc, 3, out, 0);
    let mut p = PresumParams {
        groups: g.groups as u32,
        sets: sets.len() as u32,
        ..Default::default()
    };
    for (d, &(lo, hi, base_off)) in p.set.iter_mut().zip(sets) {
        *d = PresumSet {
            lo,
            hi,
            base_off,
            pad: 0,
        };
    }
    set_params(&enc, 4, &p);
    crate::enc::dispatch_1d(&enc, &gp.presum, sets.len() * g.groups, 64);
}

// ---------------------------------------------------------------------------
// The host's end
// ---------------------------------------------------------------------------

/// A group's packed XYZZ point and its host accumulator.
pub(crate) trait GroupOf: BlsCurve {
    type Packed: Copy + Reduced;
    fn raw(p: &Self::Packed) -> Xyzz<Self::F>;
    /// Whether every point is the identity or on the curve.
    fn all_on_curve(ps: &[Xyzz<Self::F>]) -> bool;
}

impl GroupOf for g1::Config {
    type Packed = PackedG1Xyzz;
    fn raw(p: &PackedG1Xyzz) -> Xyzz<RawFq> {
        p.to_raw()
    }
    fn all_on_curve(ps: &[Xyzz<RawFq>]) -> bool {
        let proj: Vec<G1Projective> = ps.iter().map(g1::Config::projective).collect();
        G1Projective::normalize_batch(&proj)
            .iter()
            .all(|a| a.is_on_curve())
    }
}

impl GroupOf for g2::Config {
    type Packed = PackedG2Xyzz;
    fn raw(p: &PackedG2Xyzz) -> Xyzz<RawFq2> {
        p.to_raw()
    }
    fn all_on_curve(ps: &[Xyzz<RawFq2>]) -> bool {
        let proj: Vec<G2Projective> = ps.iter().map(g2::Config::projective).collect();
        G2Projective::normalize_batch(&proj)
            .iter()
            .all(|a| a.is_on_curve())
    }
}

/// Points `start..start + count` of a shared buffer a completed submission wrote, held
/// to the readback checks CUDA's are: every coordinate a reduced residue, every point
/// the identity or on the curve. A failure is a device fault, which the attempt's
/// `with_retry` re-runs, as BN254's on-curve check of the combined sums is.
fn read_points<P: GroupOf>(
    buf: &Buffer,
    start: usize,
    count: usize,
    what: &str,
) -> Result<Vec<Xyzz<P::F>>, ProveError> {
    // SAFETY: the buffer holds at least `start + count` packed points in shared storage
    // and every command buffer that wrote it has completed.
    let s = || unsafe {
        core::slice::from_raw_parts(
            (buf.contents().as_ptr() as *const P::Packed).add(start),
            count,
        )
    };
    stored_points::<P>(buf, start, s());
    let s = s();
    if !s.iter().all(P::Packed::reduced) {
        return Err(wrong(what, "a coordinate is not a reduced residue"));
    }
    let pts: Vec<Xyzz<P::F>> = s.iter().map(P::raw).collect();
    if !P::all_on_curve(&pts) {
        return Err(wrong(what, "a point is off the curve"));
    }
    Ok(pts)
}

/// [`crate::cb::stored`] for the points `s` that `buf` holds from `start`, on a byte their
/// reader's checks see. Outside tests and the `fault-inject` feature it is nothing.
fn stored_points<P: GroupOf>(buf: &Buffer, start: usize, s: &[P::Packed]) {
    #[cfg(any(test, feature = "fault-inject"))]
    if !s.is_empty() {
        let size = core::mem::size_of::<P::Packed>();
        match s.iter().position(|p| !P::raw(p).is_zero()) {
            // The first point the sum adds that is not the identity, whose flip is a fault.
            Some(i) => crate::cb::stored_at(buf, (start + i) * size),
            // Every one is the identity, whose x the sum never reads: the top byte of the
            // first one's x, xored with 0xff, is above the modulus's (0x1a) whatever it held.
            None => crate::cb::stored_xor(buf, start * size + 47, 0xff),
        }
    }
    #[cfg(not(any(test, feature = "fault-inject")))]
    let _ = (buf, start, s);
}

/// Points a task of [`normalize_g1`] takes: one inversion each.
const NORMALIZE_CHUNK: usize = 1024;

/// The first `count` XYZZ points of `src`, which a completed submission wrote, as affine
/// ones in `dst`, the identity as all zeros: the witness's pre-sums, so the accumulation
/// over them is mixed additions. On the pool, an inversion a chunk, and held to
/// [`read_points`]'s checks first: every coordinate a reduced residue, every point the
/// identity or on the curve.
pub(crate) fn normalize_g1(src: &Buffer, dst: &Buffer, count: usize) -> Result<(), ProveError> {
    use rayon::prelude::*;
    let what = "witness pre-sums";
    // SAFETY: `src` holds at least `count` packed points in shared storage and every
    // command buffer that wrote it has completed; `dst` has room for `count` affine ones
    // and nothing committed reads or writes it.
    let (s, d) = unsafe {
        (
            core::slice::from_raw_parts(src.contents().as_ptr() as *const PackedG1Xyzz, count),
            core::slice::from_raw_parts_mut(dst.contents().as_ptr() as *mut PackedG1Affine, count),
        )
    };
    stored_points::<g1::Config>(src, 0, s);
    s.par_chunks(NORMALIZE_CHUNK)
        .zip(d.par_chunks_mut(NORMALIZE_CHUNK))
        .try_for_each(|(s, d)| {
            if !s.iter().all(PackedG1Xyzz::reduced) {
                return Err(wrong(what, "a coordinate is not a reduced residue"));
            }
            let proj: Vec<G1Projective> = s.iter().map(|p| projective(&p.to_raw())).collect();
            let affine = G1Projective::normalize_batch(&proj);
            if !affine.iter().all(|a| a.is_on_curve()) {
                return Err(wrong(what, "a point is off the curve"));
            }
            PackedG1Affine::pack_into(&affine, d);
            Ok(())
        })
}

/// A readback that fails a check: a device fault, which the attempt's retry re-runs.
pub(crate) fn wrong(what: &str, why: &str) -> ProveError {
    ProveError::Device {
        backend: NAME,
        reason: format!("{what}: {why}: a value read back is not one the GPU wrote"),
    }
}

/// The MSM's value from accumulation `i` of set `set` of `plan`: each window's partials
/// summed, then Horner from the top window.
pub(crate) fn combine<P: GroupOf>(
    plan: &Plan,
    scratch: &PlanScratch,
    set: usize,
    i: usize,
) -> Result<Xyzz<P::F>, ProveError> {
    let groups = plan.reduce_groups_for(scratch.sets[set].group);
    let per = plan.n_windows * groups;
    let pts = read_points::<P>(&scratch.sets[set].partials, i * per, per, "MSM partials")?;
    let mut acc = Xyzz::<P::F>::ZERO;
    for w in (0..plan.n_windows).rev() {
        if w + 1 < plan.n_windows {
            for _ in 0..plan.c {
                acc = acc.dbl();
            }
        }
        for p in &pts[w * groups..(w + 1) * groups] {
            acc.add_assign(p);
        }
    }
    Ok(acc)
}

/// The ones sum's partials, added.
pub(crate) fn combine_ones<P: GroupOf>(
    partials: &Buffer,
    n: usize,
) -> Result<Xyzz<P::F>, ProveError> {
    let mut acc = Xyzz::<P::F>::ZERO;
    if n == 0 {
        return Ok(acc);
    }
    for p in read_points::<P>(partials, 0, ones_groups(n), "ones partials")? {
        acc.add_assign(&p);
    }
    Ok(acc)
}

pub(crate) fn projective(p: &Xyzz<RawFq>) -> G1Projective {
    g1::Config::projective(p)
}

pub(crate) fn projective_g2(p: &Xyzz<RawFq2>) -> G2Projective {
    g2::Config::projective(p)
}

/// G2 bases packed into a fresh shared buffer, infinity as all zeros.
pub(crate) fn upload_g2(device: &DeviceRef, bases: &[G2Affine]) -> Result<Buffer, ProveError> {
    use rayon::prelude::*;
    let n = bases.len();
    let buf = crate::alloc::shared(
        device,
        crate::alloc::bytes(&[n.max(1), core::mem::size_of::<PackedG2Affine>()])?,
    )?;
    // SAFETY: room for `n` packed affines, and nothing is encoded against it yet.
    let dst = unsafe {
        core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut PackedG2Affine, n)
    };
    dst.par_chunks_mut(1 << 12)
        .zip(bases.par_chunks(1 << 12))
        .for_each(|(d, s)| PackedG2Affine::pack_into(s, d));
    Ok(buf)
}

/// G1 bases packed straight into a fresh shared buffer, infinity as all zeros.
pub(crate) fn upload_g1(device: &DeviceRef, parts: &[&[G1Affine]]) -> Result<Buffer, ProveError> {
    use rayon::prelude::*;
    let n: usize = parts.iter().map(|p| p.len()).sum();
    let buf = crate::alloc::shared(
        device,
        crate::alloc::bytes(&[n.max(1), core::mem::size_of::<PackedG1Affine>()])?,
    )?;
    // SAFETY: room for `n` packed affines, and nothing is encoded against it yet.
    let mut dst = unsafe {
        core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut PackedG1Affine, n)
    };
    for part in parts {
        let (head, rest) = dst.split_at_mut(part.len());
        head.par_chunks_mut(1 << 12)
            .zip(part.par_chunks(1 << 12))
            .for_each(|(d, s)| PackedG1Affine::pack_into(s, d));
        dst = rest;
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wrong store on a range whose every point is the identity, the partials of a sum
    /// over nothing but zero digits: the injection lands on a byte the checks read, so the
    /// readback is refused as a device fault, as on a range with a point in it.
    #[test]
    fn a_wrong_store_among_identities_is_refused() {
        use crate::cb::inject;
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};
        let device = crate::mtl::system_default().expect("no Metal device");
        let queue = crate::mtl::command_queue(&device).unwrap();
        let wait = || {
            let cb = crate::cb::command_buffer(&queue);
            crate::mtl::encoder(&cb).endEncoding();
            cb.commit();
            crate::cb::wait_ok(&cb, "empty").unwrap();
        };
        fn check<P: GroupOf>(device: &DeviceRef, wait: &dyn Fn()) {
            let n = 5;
            for (start, count) in [(0, n), (2, 3), (n - 1, 1)] {
                let buf =
                    crate::alloc::shared(device, n * core::mem::size_of::<P::Packed>()).unwrap();
                inject::arm(None);
                wait();
                read_points::<P>(&buf, start, count, "test")
                    .unwrap_or_else(|e| panic!("{start}..+{count}: {e}"));
                assert!(!inject::fired());
                inject::arm_with(Some((0, inject::Fault::WrongStore)), false);
                wait();
                let err = read_points::<P>(&buf, start, count, "test").unwrap_err();
                assert!(inject::fired(), "{start}..+{count}: never reached");
                assert!(err.is_device_fault(), "{err}");
            }
        }
        check::<g1::Config>(&device, &wait);
        check::<g2::Config>(&device, &wait);
        inject::arm(None);
    }

    /// The pre-sums' way to affine: the CPU's points for sums with a `zz` of their own,
    /// the identity among them (whatever its other coordinates hold) and alone, at counts
    /// of 1, 2 and across a chunk's end; and a wrong store, a coordinate at the modulus and
    /// a point off the curve each refused as a device fault.
    #[test]
    fn normalize_g1_is_the_cpu_and_refuses_what_the_gpu_did_not_write() {
        use crate::cb::inject;
        use ark_std::UniformRand;
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};
        use snarkrs_field::bls12_381::Fr;
        use snarkrs_field::PrimeGroup;
        use snarkrs_gpu_layout::bls12_381::PackedFq;

        let Some(device) = mtl::system_default() else {
            return;
        };
        let queue = crate::mtl::command_queue(&device).unwrap();
        let wait = || {
            let cb = crate::cb::command_buffer(&queue);
            crate::mtl::encoder(&cb).endEncoding();
            cb.commit();
            crate::cb::wait_ok(&cb, "empty").unwrap();
        };
        let mut rng = ark_std::test_rng();
        let size = core::mem::size_of::<PackedG1Xyzz>();
        let buffers = |n: usize| {
            (
                crate::alloc::shared(&device, n * size).unwrap(),
                crate::alloc::shared(&device, n * size / 2).unwrap(),
            )
        };
        let write = |buf: &Buffer, pts: &[PackedG1Xyzz]| {
            // SAFETY: the test's own buffer, sized for `pts`, with nothing encoded on it.
            unsafe {
                core::slice::from_raw_parts_mut(
                    buf.contents().as_ptr() as *mut PackedG1Xyzz,
                    pts.len(),
                )
            }
            .copy_from_slice(pts);
        };
        let read = |buf: &Buffer, n: usize| -> Vec<PackedG1Affine> {
            // SAFETY: `n` affine points the call under test wrote.
            unsafe {
                core::slice::from_raw_parts(buf.contents().as_ptr() as *const PackedG1Affine, n)
            }
            .to_vec()
        };
        inject::arm(None);
        for n in [1, 2, 7, NORMALIZE_CHUNK - 1, NORMALIZE_CHUNK + 3] {
            for identities in [false, true] {
                let proj: Vec<G1Projective> = (0..n)
                    .map(|i| match (identities, i % 5) {
                        (true, _) | (_, 3) => G1Projective::default(),
                        // A product's `zz` is not one.
                        _ => G1Projective::generator() * Fr::rand(&mut rng),
                    })
                    .collect();
                let mut packed: Vec<PackedG1Xyzz> = proj
                    .iter()
                    .map(|p| PackedG1Xyzz::from_raw(&g1::Config::from_projective(p)))
                    .collect();
                // An identity as a kernel may leave it: `zz` zero, the rest anything reduced.
                for p in packed.iter_mut().filter(|p| p.is_zero()).step_by(2) {
                    p.x = PackedFq::from_fq(&7u64.into());
                    p.y = PackedFq::from_fq(&9u64.into());
                }
                let (src, dst) = buffers(n);
                write(&src, &packed);
                wait();
                normalize_g1(&src, &dst, n).unwrap_or_else(|e| panic!("{n}: {e}"));
                assert!(!inject::fired());
                let want = PackedG1Affine::pack_slice(&G1Projective::normalize_batch(&proj));
                assert_eq!(read(&dst, n), want, "{n} points, identities {identities}");

                inject::arm_with(Some((0, inject::Fault::WrongStore)), false);
                wait();
                let err = normalize_g1(&src, &dst, n).unwrap_err();
                assert!(inject::fired(), "{n}: never reached");
                assert!(err.is_device_fault(), "{err}");
                inject::arm(None);
            }
        }
        let n = NORMALIZE_CHUNK + 3;
        let good = PackedG1Xyzz::from_raw(&g1::Config::from_projective(
            &(G1Projective::generator() * Fr::from(5u64)),
        ));
        let (src, dst) = buffers(n);
        for at in [0, NORMALIZE_CHUNK - 1, n - 1] {
            let mut high = vec![good; n];
            high[at].y = PackedFq {
                v: snarkrs_gpu_layout::bls12_381::FQ_MODULUS,
            };
            let mut off = vec![good; n];
            off[at].y = good.x;
            for (bad, why) in [(high, "not a reduced residue"), (off, "off the curve")] {
                write(&src, &bad);
                let err = normalize_g1(&src, &dst, n).unwrap_err();
                assert!(err.is_device_fault(), "{err}");
                assert!(err.to_string().contains(why), "point {at}: {err}");
            }
        }
    }

    #[test]
    fn plans_cover_the_carry_and_fill_the_machine() {
        for (dense, n_idx, bits) in [
            (1 << 18, 70_000, 255),
            (1 << 14, 3_000, 255),
            (0, 300, 64),
            (0, 1, 1),
            (1 << 20, 0, 255),
        ] {
            let p = Plan::new(dense, n_idx, bits);
            assert!(p.n_windows * p.c as usize > bits as usize, "{p:?}");
            assert!(p.c <= MAX_WINDOW);
            assert_eq!(p.n_buckets, 1 << (p.c - 1));
            assert!(p.slices * p.slice_len >= p.n_points(), "{p:?}");
            assert!(
                p.reduce_groups * SIMD * p.reduce_len >= p.n_buckets,
                "{p:?}"
            );
        }
        assert_eq!(NO_ROW, u32::MAX);
    }

    /// The planner reads no environment: a plan follows the overrides it is handed, an
    /// override it refuses is none, and the reduction lanes of [`Plan::over`] and of a G2
    /// accumulation follow the reduction's override too.
    #[test]
    fn plans_follow_the_tuning_they_are_given() {
        let none = MsmTuning::default();
        let base = Plan::with(none, 1 << 14, 0, 255);
        let c = Plan::with(MsmTuning { c: Some(7), ..none }, 1 << 14, 0, 255);
        assert_eq!((c.c, c.n_buckets), (7, 64));
        for bad in [0, 1, MAX_WINDOW + 1] {
            let p = Plan::with(
                MsmTuning {
                    c: Some(bad),
                    ..none
                },
                1 << 14,
                0,
                255,
            );
            assert_eq!(p.c, base.c);
        }
        let l = Plan::with(
            MsmTuning {
                slice_len: Some(0),
                ..none
            },
            1 << 14,
            0,
            255,
        );
        assert_eq!(l.slice_len, base.slice_len);
        let r = MsmTuning {
            reduce_threads: Some(1),
            ..none
        };
        let p = Plan::with(r, 1 << 14, 0, 255).over(3);
        assert_eq!(p.reduce_len, 64);
        assert_eq!(p.reduce_len_for(Group::G2), 64);
        assert_eq!(Plan::constant_with(none, 300).dummy_rows, DUMMY_ROWS);
    }

    /// An accumulation cut in time against the CPU's sums, in both groups and over XYZZ
    /// bases: 1, 2 and 3,000 points in slices of the plan's own length and of 64, whole
    /// (what a plan this small gets), cut at every entry, at 3, 5, 13 and 16, and in pieces
    /// of 7 and 100 threads as well. The bases hold the identity, a point beside itself and
    /// beside its negative, so with one value for every scalar a run adds a point to
    /// itself and back to the identity, across a cut when the cut is at every entry.
    #[test]
    fn an_accumulation_cut_in_time_is_the_cpus_sum() {
        use ark_std::UniformRand;
        use snarkrs_field::bls12_381::Fr;
        use snarkrs_field::{CurveGroup, PrimeGroup};
        use snarkrs_gpu_layout::bls12_381::emit::{Dialect, Options};
        use snarkrs_gpu_layout::bls12_381::PackedScalar;

        struct Unforce;
        impl Drop for Unforce {
            fn drop(&mut self) {
                force_dispatches(None);
            }
        }
        let _unforce = Unforce;
        let Some(device) = mtl::system_default() else {
            return;
        };
        let library = mtl::library(
            &device,
            &super::super::source(&Options::default_for(Dialect::Msl), true),
        )
        .expect("BLS library");
        let pipes = MsmPipes::new(&device, &library, true).unwrap();
        let seal = Seal::new(&device, &library).unwrap();
        let queue = crate::cb::Queue::new(&device);
        let pool = Pool::new(device.clone());
        let mut rng = ark_std::test_rng();
        for n in [1usize, 2, 3000] {
            // Point i: the identity, the point before it, that point's negative, or new.
            let mut g1: Vec<G1Affine> = Vec::with_capacity(3 * n);
            for i in 0..3 * n {
                g1.push(match (i % 97, i % 7, i % 11) {
                    (5, _, _) => G1Affine::identity(),
                    (_, 3, _) if i > 0 => g1[i - 1],
                    (_, _, 5) if i > 0 => -g1[i - 1],
                    _ => (G1Projective::generator() * Fr::rand(&mut rng)).into_affine(),
                });
            }
            let mut g2: Vec<G2Affine> = Vec::with_capacity(n);
            for i in 0..n {
                g2.push(match (i % 89, i % 5, i % 13) {
                    (7, _, _) => G2Affine::identity(),
                    (_, 2, _) if i > 0 => g2[i - 1],
                    (_, _, 6) if i > 0 => -g2[i - 1],
                    _ => (G2Projective::generator() * Fr::rand(&mut rng)).into_affine(),
                });
            }
            // The last `n` of G1 as XYZZ points with a `zz` of their own.
            let q = G1Projective::generator() * Fr::rand(&mut rng);
            let xs: Vec<PackedG1Xyzz> = g1[2 * n..]
                .iter()
                .map(|p| PackedG1Xyzz::from_raw(&g1::Config::from_projective(&(*p + q - q))))
                .collect();
            let bx =
                crate::alloc::shared(&device, n * core::mem::size_of::<PackedG1Xyzz>()).unwrap();
            // SAFETY: room for `n` points, and nothing is encoded against it yet.
            unsafe {
                core::slice::from_raw_parts_mut(bx.contents().as_ptr() as *mut PackedG1Xyzz, n)
            }
            .copy_from_slice(&xs);
            let (b1, b2) = (
                upload_g1(&device, &[&g1[..2 * n]]).unwrap(),
                upload_g2(&device, &g2).unwrap(),
            );
            let v = Fr::rand(&mut rng);
            let patterns: [(&str, Vec<Fr>); 3] = [
                ("dense", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
                ("one value", vec![v; n]),
                ("small", (0..n).map(|i| Fr::from((i % 5) as u64)).collect()),
            ];
            let own = Plan::new(n, 0, 255);
            // And G1's lanes of four buckets beside G2's own, as a shared plan has them.
            let long = Plan {
                slice_len: SLICE_LEN,
                slices: n.div_ceil(SLICE_LEN),
                reduce_len: 4,
                reduce_groups: own.n_buckets.div_ceil(SIMD * 4),
                ..own
            };
            assert_ne!(long.reduce_len_for(Group::G2), 4);
            let sets = [(Group::G1, 2), (Group::G1, 1), (Group::G2, 1)];
            for (name, scalars) in &patterns {
                let sb = crate::alloc::shared(&device, n * 32).unwrap();
                // SAFETY: room for `n` scalars, and nothing is encoded against it yet.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(sb.contents().as_ptr() as *mut PackedScalar, n)
                };
                PackedScalar::pack_into(scalars, dst);
                let msm = |bases: &[G1Affine]| snarkrs_msm::bls12_381::msm_affine(bases, scalars);
                let want = (msm(&g1[..n]), msm(&g1[n..2 * n]), msm(&g1[2 * n..]));
                let want_g2 = snarkrs_msm::bls12_381::msm_affine(&g2, scalars);
                let all = usize::MAX;
                for plan in [own, long] {
                    for forced in [
                        None,
                        Some((all, 1)),
                        Some((all, 3)),
                        Some((all, 5)),
                        Some((all, 13)),
                        Some((all, 16)),
                        Some((7, 2)),
                        Some((100, 13)),
                    ] {
                        force_dispatches(forced);
                        let ps = PlanScratch::take(&pool, &plan, &sets).unwrap();
                        let cut = forced.is_some_and(|(_, cut)| cut < plan.slice_len);
                        assert!(ps.sets.iter().all(|k| k.state.is_some() == cut));
                        let points = Points {
                            scalars: &sb,
                            scalar_off: 0,
                            idx: Words { buf: &sb, off: 0 },
                            idx_add: 0,
                        };
                        let acc = [
                            AccSet {
                                bases: Bases::affine(&b1, 0, Group::G1),
                                n: 2,
                                stride: n as u32,
                            },
                            AccSet {
                                bases: Bases {
                                    buf: &bx,
                                    off: 0,
                                    group: Group::G1,
                                    xyzz: true,
                                },
                                n: 1,
                                stride: 0,
                            },
                            AccSet {
                                bases: Bases::affine(&b2, 0, Group::G2),
                                n: 1,
                                stride: 0,
                            },
                        ];
                        let q = queue.get();
                        let mut sub = Submit::new(&q, &seal);
                        encode_plan(&pipes, &mut sub, &plan, points, &acc, &ps);
                        sub.finish().unwrap();
                        let what = format!("{n} points, {name}, {plan:?}, {forced:?}");
                        let g = |set, i| {
                            projective(&combine::<g1::Config>(&plan, &ps, set, i).unwrap())
                        };
                        assert_eq!((g(0, 0), g(0, 1), g(1, 0)), want, "{what}");
                        assert_eq!(
                            projective_g2(&combine::<g2::Config>(&plan, &ps, 2, 0).unwrap()),
                            want_g2,
                            "{what}"
                        );
                        ps.give(&pool);
                    }
                }
                pool.give([sb]);
            }
        }
    }

    /// The shape [`dispatches`] gives: one dispatch of whole slices for what fits a buffer,
    /// cuts of 8 to 16 entries as wide as the plan past that, pieces of threads only where
    /// a cut of 8 is over the budget, and whole slices in equal pieces under constant work.
    #[test]
    fn a_long_accumulation_is_cut_in_time_and_a_short_one_is_not() {
        let entries = |(each, cut): (usize, usize)| each * cut;
        for (n, accs) in [
            (1usize << 18, 1usize),
            (1 << 17, 1),
            (23_994, 3),
            (1 << 20, 1),
            (3000, 2),
        ] {
            let plan = Plan::new(n, 0, 255).over(accs);
            let threads = accs * plan.n_windows * plan.slices;
            for (group, weight) in [
                (Group::G1, 2),
                (Group::G1, 3),
                (Group::G2, 16),
                (Group::G2, 24),
            ] {
                let fit = 2 * match group {
                    Group::G1 => SPLIT_BUDGET,
                    Group::G2 => G2_PIECE * SPLIT_BUDGET,
                } / weight;
                let (each, cut) = dispatches(&plan, group, weight, threads);
                let what = format!("{plan:?} {group:?} {weight}: {each} x {cut}");
                assert!(
                    (1..=threads).contains(&each) && (1..=plan.slice_len).contains(&cut),
                    "{what}"
                );
                if threads * plan.slice_len <= fit {
                    assert_eq!((each, cut), (threads, plan.slice_len), "{what}");
                    continue;
                }
                assert!(
                    cut <= CUT_MAX && cut >= CUT_MIN.min(plan.slice_len),
                    "{what}"
                );
                // A dispatch holds the budget, give or take the rounding of an equal cut.
                assert!(entries((each, cut - 1)) <= fit, "{what}");
                assert!(each == threads || cut <= CUT_MIN + 1, "{what}");
                let constant = Plan {
                    dummy_rows: DUMMY_ROWS,
                    ..plan
                };
                let (each, cut) = dispatches(&constant, group, weight, threads);
                assert_eq!(cut, plan.slice_len, "{what}");
                assert!(entries((each, cut)) <= fit + plan.slice_len, "{what}");
            }
        }
        // H at 2^18 on the M2 Max: every slice in each of five dispatches.
        let h = Plan::new(1 << 18, 0, 255).over(1);
        assert_eq!(
            dispatches(&h, Group::G1, 2, h.n_windows * h.slices),
            (77_824, 13)
        );
        // The grouped witness there: slices of 32, so 54,000 threads and not 27,000.
        let w = Plan::new(23_994, 0, 255).over(3);
        assert_eq!((w.slice_len, 3 * w.n_windows * w.slices), (32, 54_000));
    }

    /// The reduction's lanes are counted over the G1 accumulations that share a plan, a
    /// G2 one beside them and a constant-work plan keep what one accumulation alone has,
    /// and the partials cover every bucket either way.
    #[test]
    fn reduction_lanes_follow_the_accumulations_in_g1() {
        for (n, accs, len) in [
            (1usize << 18, 1usize, 16usize),
            (23_994, 3, 8),
            (1 << 17, 1, 8),
        ] {
            let alone = Plan::new(n, 0, 255);
            let plan = alone.over(accs);
            assert_eq!(plan.reduce_len, len, "{plan:?}");
            let lanes = accs * plan.n_windows * plan.n_buckets / plan.reduce_len;
            assert!(
                (REDUCE_LANES..2 * REDUCE_LANES).contains(&lanes),
                "{plan:?}"
            );
            assert_eq!(plan.reduce_len_for(Group::G1), len);
            assert_eq!(plan.reduce_len_for(Group::G2), alone.reduce_len);
            for g in [Group::G1, Group::G2] {
                assert!(
                    plan.reduce_groups_for(g) * SIMD * plan.reduce_len_for(g) >= plan.n_buckets,
                    "{plan:?}"
                );
            }
            assert_eq!(plan.reduce_groups, plan.reduce_groups_for(Group::G1));
            let constant = Plan::constant(n);
            assert_eq!(constant.over(accs), constant);
        }
        // Few buckets: a lane each, as before.
        assert_eq!(Plan::new(0, 300, 64).over(2).reduce_len, 1);
    }

    /// A plan's entries run to `n_windows * n_points` and a dense point's scalar words to
    /// `8 * n_points`, both in `u32`: from 2^28 points at 255 bits the entries wrap, and past
    /// [`MAX_POINTS`] the scalar words do whatever the windows. Plans only, nothing allocated.
    #[test]
    fn plans_past_u32_indices_are_refused() {
        for n in [
            1usize,
            1 << 20,
            (1 << 28) - 1,
            1 << 28,
            1 << 29,
            (1 << 29) + 1,
        ] {
            let p = Plan::new(n, 0, 255);
            let fits = p.n_windows * n <= u32::MAX as usize && n <= MAX_POINTS;
            assert_eq!(p.check_indices().is_ok(), fits, "{n} points");
        }
        assert!(Plan::new(1 << 28, 0, 255).check_indices().is_err());
        assert!(Plan::constant(1 << 28).check_indices().is_err());
        assert!(Plan::new(0, 1 << 28, 255).check_indices().is_err());
        // One window: the entries fit and the scalar words do not.
        let p = Plan::new(MAX_POINTS + 1, 0, 1);
        assert_eq!(p.n_windows, 1);
        assert!(p.check_indices().is_err());
        assert!(Plan::new(MAX_POINTS, 0, 1).check_indices().is_ok());
    }

    /// Constant work's promise, checked where it is decided: plans over scalars of every
    /// pattern (zeros, ones, bits, dense, one value) have one shape and take the same
    /// buffers, and the counting sort puts every point in every window exactly once, in a
    /// real row or a dummy one, so every window's region is full; the sums are the CPU's.
    /// Two accumulations over G1, bases at infinity included, and one over G2.
    #[test]
    fn constant_work_geometry_ignores_the_scalars() {
        use ark_std::UniformRand;
        use snarkrs_field::bls12_381::Fr;
        use snarkrs_field::{CurveGroup, PrimeGroup};
        use snarkrs_gpu_layout::bls12_381::emit::{Dialect, Options};
        use snarkrs_gpu_layout::bls12_381::PackedScalar;

        let Some(device) = mtl::system_default() else {
            return;
        };
        let library = mtl::library(
            &device,
            &super::super::source(&Options::default_for(Dialect::Msl), true),
        )
        .expect("BLS library");
        let pipes = MsmPipes::new(&device, &library, true).unwrap();
        let seal = Seal::new(&device, &library).unwrap();
        let queue = crate::cb::Queue::new(&device);
        let pool = Pool::new(device.clone());
        let mut rng = ark_std::test_rng();
        let n = 3000;
        let g1: Vec<G1Affine> = (0..2 * n)
            .map(|i| match i % 97 {
                5 => G1Affine::identity(),
                _ => (G1Projective::generator() * Fr::rand(&mut rng)).into_affine(),
            })
            .collect();
        let g2: Vec<G2Affine> = (0..n)
            .map(|i| match i % 89 {
                7 => G2Affine::identity(),
                _ => (G2Projective::generator() * Fr::rand(&mut rng)).into_affine(),
            })
            .collect();
        let (b1, b2) = (
            upload_g1(&device, &[&g1]).unwrap(),
            upload_g2(&device, &g2).unwrap(),
        );
        let v = Fr::rand(&mut rng);
        let patterns: [(&str, Vec<Fr>); 5] = [
            ("zeros", vec![Fr::from(0u64); n]),
            ("ones", vec![Fr::from(1u64); n]),
            ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
            ("dense", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
            ("one value", vec![v; n]),
        ];
        let plan = Plan::constant(n);
        // Sized from `n` and the full 255 bits alone: the variable plan of that shape.
        assert!(plan.n_windows * plan.c as usize > 255);
        assert_eq!(plan.dummy_rows, DUMMY_ROWS);
        assert_eq!(
            Plan {
                dummy_rows: 0,
                ..plan
            },
            Plan::new(n, 0, 255)
        );
        let sets = [(Group::G1, 2), (Group::G2, 1)];
        let mut seen = Vec::new();
        for (name, scalars) in &patterns {
            let sb = crate::alloc::shared(&device, n * 32).unwrap();
            // SAFETY: room for `n` scalars, and nothing is encoded against it yet.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(sb.contents().as_ptr() as *mut PackedScalar, n)
            };
            PackedScalar::pack_into(scalars, dst);
            let ps = PlanScratch::take(&pool, &plan, &sets).unwrap();
            let points = Points {
                scalars: &sb,
                scalar_off: 0,
                idx: Words { buf: &sb, off: 0 },
                idx_add: 0,
            };
            let acc = [
                AccSet {
                    bases: Bases::affine(&b1, 0, Group::G1),
                    n: 2,
                    stride: n as u32,
                },
                AccSet {
                    bases: Bases::affine(&b2, 0, Group::G2),
                    n: 1,
                    stride: 0,
                },
            ];
            let q = queue.get();
            let mut sub = Submit::new(&q, &seal);
            encode_plan(&pipes, &mut sub, &plan, points, &acc, &ps);
            sub.finish().unwrap();

            let want = |bases: &[G1Affine]| snarkrs_msm::bls12_381::msm_affine(bases, scalars);
            assert_eq!(
                projective(&combine::<g1::Config>(&plan, &ps, 0, 0).unwrap()),
                want(&g1[..n]),
                "{name} a"
            );
            assert_eq!(
                projective(&combine::<g1::Config>(&plan, &ps, 0, 1).unwrap()),
                want(&g1[n..]),
                "{name} b"
            );
            assert_eq!(
                projective_g2(&combine::<g2::Config>(&plan, &ps, 1, 0).unwrap()),
                snarkrs_msm::bls12_381::msm_affine(&g2, scalars),
                "{name} g2"
            );

            crate::cb::stored(&ps.counts);
            // SAFETY: both hold `stride` u32s, written by the completed submission.
            let (counts, cursor) = unsafe {
                (
                    core::slice::from_raw_parts(
                        ps.counts.contents().as_ptr() as *const u32,
                        plan.stride(),
                    ),
                    core::slice::from_raw_parts(
                        ps.cursor.contents().as_ptr() as *const u32,
                        plan.stride(),
                    ),
                )
            };
            let (real, d) = (plan.rows(), plan.dummy_rows);
            let mut in_real = 0;
            for w in 0..plan.n_windows {
                let r: u32 = counts[w * plan.n_buckets..(w + 1) * plan.n_buckets]
                    .iter()
                    .sum();
                let z: u32 = counts[real + w * d..real + (w + 1) * d].iter().sum();
                assert_eq!((r + z) as usize, n, "{name} window {w}");
                assert_eq!(
                    cursor[real + (w + 1) * d - 1] as usize,
                    (w + 1) * n,
                    "{name} window {w}"
                );
                in_real += r as usize;
            }
            let bytes: Vec<usize> = [&ps.counts, &ps.cursor, &ps.entries]
                .into_iter()
                .chain(ps.sets.iter().flat_map(|k| {
                    [&k.buckets, &k.spill_pts, &k.spill_rows, &k.partials]
                        .into_iter()
                        .chain(k.fold.iter().flat_map(|(p, r)| [p, r]))
                }))
                .map(|b| b.length())
                .collect();
            seen.push((bytes, in_real));
            ps.give(&pool);
            pool.give([sb]);
        }
        for (bytes, _) in &seen[1..] {
            assert_eq!(&seen[0].0, bytes, "scratch follows the scalars");
        }
        // What does change is where the entries go, which no bucket layout hides.
        assert_ne!(seen[0].1, seen[3].1);
        assert_eq!(seen[0].1, 0);
    }
}
