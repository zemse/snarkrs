//! BLS12-381 multi-scalar multiplication on the GPU: the planner, the launches and the
//! host's end of the reduction.
//!
//! The kernels are `kernels/bls12_381/msm.cu`, the BLS Metal backend's kernel for kernel;
//! this file decides their shapes, as `snarkrs_metal::bls12_381::msm` does:
//!
//! - **The window.** Per window the accumulation is one mixed addition per entry and the
//!   reduction two full additions per bucket, so [`Plan::new`] minimises
//!   `windows * (m + BUCKET_WEIGHT * 2^(c-1))` over `c`, the window count taken from the
//!   widest scalar the plan holds (`bits + 1`, the signed recoding's carry).
//! - **The reduction ends on the device**, split over warps folded by lane shuffles, so the
//!   host adds `windows * reduce_groups` partials rather than walking buckets.
//! - **Point sets.** A plan runs over points `[0, dense)` then `idx`, so H's dense scalars
//!   need no list and a plain witness MSM lists only the scalars that are neither 0 nor 1.
//!   Every MSM over one plan's scalars shares its counting sort, and the accumulations of one
//!   group go out as one wide launch per step ([`AccSet`]).
//! - **The top window's fat buckets** are merged by a block each.
//!
//! What Metal needs and CUDA does not: command buffer budgets and seals. A Linux T4 has no
//! display watchdog to kill a long launch, and a launch the driver accepted either runs or
//! fails the stream with an error code [`crate::context::drv`] maps, so everything of a
//! proof goes to one stream back to back. What CUDA needs and Metal does not: every buffer
//! a kernel reads before it writes is zeroed, because device memory comes back dirty.

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
};
use snarkrs_field::bls12_381::point::{BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, G1Affine, G1Projective, G2Affine, G2Projective};
use snarkrs_field::CurveGroup;
use snarkrs_gpu_layout::bls12_381::{PackedG1Affine, PackedG1Xyzz, PackedG2Affine, PackedG2Xyzz};
use snarkrs_gpu_layout::{Packed, Reduced};
use snarkrs_groth16::ProveError;

use super::{dptr, drv, NAME};

/// Widest window: 2^15 buckets of 192 bytes a window.
const MAX_WINDOW: u32 = 16;
/// A bucket's share of a window's cost, in mixed additions: the reduction's two full
/// additions (about 1.4 each), the clear and the merge's read.
const BUCKET_WEIGHT: u64 = 3;
/// Entries a thread of the accumulation owns, before small plans trade it for threads.
const SLICE_LEN: usize = 64;
/// Accumulation threads a plan aims for at least; below it slices shorten. A T4 holds
/// 40 SMs of 1024 threads, and a point formula's registers leave a quarter of that resident.
const SEG_TARGET_THREADS: usize = 8192;
/// Reduction lanes a plan aims for at least; above it a lane takes more buckets.
const REDUCE_TARGET_THREADS: usize = 4096;
/// Threads per block of the merge of fat rows and of the ones sum. Must equal
/// `BLS_REDUCE_TG`.
const REDUCE_TG: u32 = 64;
/// The reduction's block: one warp, whose lanes fold by shuffles.
const WARP: usize = 32;
/// Most ones-sum blocks.
const ONES_GROUPS: usize = 64;
/// Threads of the prefix sum. Must equal `BLS_SCAN_TG`.
const SCAN_TG: u32 = 256;
/// Threads per block of the one-thread-per-item kernels.
const THREADS: u32 = 256;
/// Threads per block of the point kernels: few, since each holds a few hundred bytes of
/// point state.
const POINT_THREADS: u32 = 64;
/// Sentinel of an empty spill slot, `BLS_NO_ROW`.
#[cfg(test)]
const NO_ROW: u32 = u32::MAX;

/// Mirrors `BlsMsmParams` in msm.cu.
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
    pad: [u32; 3],
}
const _: () = assert!(core::mem::size_of::<MsmParams>() == 80);
// SAFETY: `repr(C)`, twenty `u32`s, the layout msm.cu asserts.
unsafe impl DeviceRepr for MsmParams {}

/// Dummy rows per window under constant work, after every real bucket: where the zero
/// digits go, so every point puts one entry in every window. A power of two (a thread's
/// row is its index masked), several only to spread the atomics; BN254's `DUMMY_ROWS`.
const DUMMY_ROWS: usize = 64;
const _: () = assert!(DUMMY_ROWS.is_power_of_two());
/// Spill slots one thread of `bls_msm_fold_*` takes per level, BN254's `FOLD_LEN`: the
/// longer the group the longer each thread's dependent chain, the shorter the more levels.
const FOLD_LEN: usize = 8;

/// Mirrors `BlsFoldParams` in msm.cu: slots per window in, groups per window, slots per
/// group, last level.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FoldParams([u32; 4]);
// SAFETY: `repr(C)`, four `u32`s, the layout msm.cu asserts.
unsafe impl DeviceRepr for FoldParams {}

/// The most points, and witness entries, a plan's kernels address: a point's scalar words
/// are at `8 * point` and its entry carries `point << 1`, both in `u32`.
pub(crate) const MAX_POINTS: usize = 1 << 29;

pub use snarkrs_msm::bls12_381::device::MsmTuning;

/// The planner's overrides as the environment gives them: `G16_BLS_CUDA_C` the window,
/// `G16_BLS_CUDA_L` the slice length, `G16_BLS_CUDA_SEG_THREADS` the accumulation's thread
/// target and `G16_BLS_CUDA_REDUCE_THREADS` the reduction's lane target. A backend reads
/// them once, when it is built.
pub fn tuning_from_env() -> MsmTuning {
    let env = |k: &str| crate::env_parse::<usize>(k);
    MsmTuning {
        c: env("G16_BLS_CUDA_C").map(|c| c as u32),
        slice_len: env("G16_BLS_CUDA_L"),
        seg_threads: env("G16_BLS_CUDA_SEG_THREADS"),
        reduce_threads: env("G16_BLS_CUDA_REDUCE_THREADS"),
        cut: None,
    }
}

/// The shape of one Pippenger: its point set, window and launch geometry.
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
}

impl Plan {
    /// `n` dense points under constant work: every scalar planned at 255 bits whatever
    /// its value, a zero digit counted, scattered and accumulated into a dummy row, so
    /// the window, the entry count (`n` a window), every buffer and every launch follow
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
        let seg_target = tuning.seg_threads.unwrap_or(SEG_TARGET_THREADS);
        while slice_len > 8 && n_windows * m.div_ceil(slice_len) < seg_target {
            slice_len /= 2;
        }
        let slices = m.div_ceil(slice_len).max(1);
        let mut reduce_len = 1;
        let reduce_target = tuning.reduce_threads.unwrap_or(REDUCE_TARGET_THREADS);
        while reduce_len < 64 && n_windows * n_buckets / (2 * reduce_len) >= reduce_target {
            reduce_len *= 2;
        }
        let reduce_groups = n_buckets.div_ceil(WARP * reduce_len);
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
        }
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
            _ => Err(super::bad(format!(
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
}

/// One group's accumulation, merge, reduction and ones-sum kernels.
struct GroupFns {
    clear: CudaFunction,
    segmented: CudaFunction,
    segmented_x: CudaFunction,
    presum: CudaFunction,
    merge_fat: CudaFunction,
    merge: CudaFunction,
    reduce: CudaFunction,
    ones: CudaFunction,
    /// The constant-work kernels, when the module is the constant-work unit.
    constant: Option<ConstantFns>,
}

/// One group's constant-work clear, accumulation, fold and reduce.
struct ConstantFns {
    clear: CudaFunction,
    segmented: CudaFunction,
    fold: CudaFunction,
    reduce: CudaFunction,
}

/// The MSM kernels, from the backend's one module. `g2` when it was compiled with G2.
pub(crate) struct MsmFns {
    zero: CudaFunction,
    count: CudaFunction,
    scan: CudaFunction,
    scatter: CudaFunction,
    g1: GroupFns,
    g2: Option<GroupFns>,
}

impl MsmFns {
    /// `constant` when the module is the constant-work unit
    /// ([`super::source_with`]), whose extra kernels are then loaded too.
    pub(crate) fn new(
        module: &Arc<CudaModule>,
        g2: bool,
        constant: bool,
    ) -> Result<Self, ProveError> {
        let f = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| drv(&format!("load {name}"), e))
        };
        let group = |g: &str| -> Result<GroupFns, ProveError> {
            Ok(GroupFns {
                clear: f(&format!("bls_msm_clear_{g}"))?,
                segmented: f(&format!("bls_msm_segmented_{g}"))?,
                segmented_x: f(&format!("bls_msm_segmented_x_{g}"))?,
                presum: f(&format!("bls_msm_presum_{g}"))?,
                merge_fat: f(&format!("bls_msm_merge_fat_{g}"))?,
                merge: f(&format!("bls_msm_merge_{g}"))?,
                reduce: f(&format!("bls_msm_reduce_{g}"))?,
                ones: f(&format!("bls_msm_ones_{g}"))?,
                constant: constant
                    .then(|| -> Result<_, ProveError> {
                        Ok(ConstantFns {
                            clear: f(&format!("bls_msm_clear_constant_{g}"))?,
                            segmented: f(&format!("bls_msm_segmented_constant_{g}"))?,
                            fold: f(&format!("bls_msm_fold_{g}"))?,
                            reduce: f(&format!("bls_msm_reduce_constant_{g}"))?,
                        })
                    })
                    .transpose()?,
            })
        };
        Ok(Self {
            zero: f("bls_msm_zero")?,
            count: f("bls_msm_count")?,
            scan: f("bls_msm_scan")?,
            scatter: f("bls_msm_scatter")?,
            g1: group("g1")?,
            g2: g2.then(|| group("g2")).transpose()?,
        })
    }

    pub(crate) fn has_g2(&self) -> bool {
        self.g2.is_some()
    }

    fn group(&self, g: Group) -> &GroupFns {
        match g {
            Group::G1 => &self.g1,
            Group::G2 => self.g2.as_ref().expect("a G2 plan on a module without G2"),
        }
    }
}

// ---------------------------------------------------------------------------
// Launch helpers
// ---------------------------------------------------------------------------

/// A 1-D launch of `items` threads in blocks of `block`.
fn cfg_1d(items: usize, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((items as u32).div_ceil(block).max(1), 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `blocks` blocks of `threads`.
fn cfg_blocks(blocks: usize, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks.max(1) as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Launches `f` with device pointers `ptrs` and then the by-value `tail` argument.
///
/// # Safety
///
/// `ptrs` then `tail` must be `f`'s parameters in order and type, every pointer live and
/// sized for what the kernel indexes under `tail`.
unsafe fn launch<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    f: &CudaFunction,
    cfg: LaunchConfig,
    ptrs: &[u64],
    tail: &T,
    what: &str,
) -> Result<(), ProveError> {
    #[cfg(test)]
    launches::count(&cfg);
    let mut lb = stream.launch_builder(f);
    for p in ptrs {
        lb.arg(p);
    }
    lb.arg(tail);
    // SAFETY: the caller's contract.
    unsafe { lb.launch(cfg) }.map_err(|e| drv(&format!("launch {what}"), e))?;
    Ok(())
}

/// The MSM launches made on this thread and the threads they asked for, so a test can
/// hold constant work to the same launches on every witness.
#[cfg(test)]
pub(crate) mod launches {
    use std::cell::Cell;

    thread_local! {
        static LAUNCHES: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }

    pub(crate) fn count(cfg: &cudarc::driver::LaunchConfig) {
        let threads = u64::from(cfg.grid_dim.0) * u64::from(cfg.block_dim.0);
        LAUNCHES.set((LAUNCHES.get().0 + 1, LAUNCHES.get().1 + threads));
    }

    /// `(launches, threads)` since the last call, which starts the count again.
    pub(crate) fn take() -> (u64, u64) {
        LAUNCHES.replace((0, 0))
    }
}

/// `words` device words, uninitialised: for buffers a kernel writes before any reads.
pub(crate) fn alloc(stream: &Arc<CudaStream>, words: usize) -> Result<CudaSlice<u32>, ProveError> {
    // SAFETY: `u32` has no invalid bit patterns, and every caller's kernels write what they
    // later read.
    unsafe { stream.alloc::<u32>(words.max(1)) }.map_err(|e| drv("allocate device scratch", e))
}

/// `words` device words, zeroed.
pub(crate) fn alloc_zeros(
    stream: &Arc<CudaStream>,
    words: usize,
) -> Result<CudaSlice<u32>, ProveError> {
    stream
        .alloc_zeros::<u32>(words.max(1))
        .map_err(|e| drv("allocate device scratch", e))
}

// ---------------------------------------------------------------------------
// Scratch
// ---------------------------------------------------------------------------

/// Spill counts above which a row is merged by a block. Must equal `BLS_FAT_SPILLS`.
const FAT_SPILLS: usize = 32;

/// One set of accumulations' device scratch: `n` bucket arrays, spill slots and partials,
/// back to back, and the merge's list of fat rows.
struct SetScratch {
    group: Group,
    n: usize,
    buckets: CudaSlice<u32>,
    spill_pts: CudaSlice<u32>,
    spill_rows: CudaSlice<u32>,
    partials: CudaSlice<u32>,
    fat_count: CudaSlice<u32>,
    fat: CudaSlice<u32>,
    /// The constant-work fold's other side, points and rows: its levels ping-pong between
    /// these and the spill slots.
    fold: Option<(CudaSlice<u32>, CudaSlice<u32>)>,
}

/// One plan's device scratch: its counting sort, and one [`SetScratch`] per set of
/// accumulations over it.
pub(crate) struct PlanScratch {
    counts: CudaSlice<u32>,
    cursor: CudaSlice<u32>,
    entries: CudaSlice<u32>,
    sets: Vec<SetScratch>,
}

impl PlanScratch {
    /// For accumulation sets of `(group, accumulations)`, in the order they are launched.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        plan: &Plan,
        sets: &[(Group, usize)],
    ) -> Result<Self, ProveError> {
        plan.check_indices()?;
        let rows = plan.stride();
        let spills = plan.n_windows * plan.slices;
        let slots = spills * plan.spill_per_slice();
        // The fold's first level writes the most: two slots a group.
        let fold = plan
            .fold_levels()
            .first()
            .map(|&(_, groups)| 2 * plan.n_windows * groups);
        let words = |parts: &[usize]| -> Result<usize, ProveError> {
            parts
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or_else(|| super::bad("an MSM scratch size overflows"))
        };
        Ok(Self {
            counts: alloc(stream, rows)?,
            cursor: alloc(stream, rows)?,
            entries: alloc(stream, words(&[plan.n_windows, plan.n_points().max(1), 2])?)?,
            sets: sets
                .iter()
                .map(|&(group, n)| {
                    let pw = group.xyzz() / 4;
                    Ok(SetScratch {
                        group,
                        n,
                        buckets: alloc(stream, words(&[n, rows, pw])?)?,
                        spill_pts: alloc(stream, words(&[n, slots, pw])?)?,
                        spill_rows: alloc(stream, words(&[n, slots])?)?,
                        partials: alloc(
                            stream,
                            words(&[n, plan.n_windows, plan.reduce_groups, pw])?,
                        )?,
                        fat_count: alloc(stream, 1)?,
                        fat: alloc(stream, n * spills / FAT_SPILLS + 1)?,
                        fold: fold
                            .map(|f| -> Result<_, ProveError> {
                                Ok((
                                    alloc(stream, words(&[n, f, pw])?)?,
                                    alloc(stream, words(&[n, f])?)?,
                                ))
                            })
                            .transpose()?,
                    })
                })
                .collect::<Result<_, ProveError>>()?,
        })
    }
}

/// Where one plan's points come from.
#[derive(Clone, Copy)]
pub(crate) struct Points {
    /// Standard-form scalars, 8 words each; a point's is at `scalar_off + point`.
    pub scalars: u64,
    pub scalar_off: u32,
    /// The listed points after the dense ones, each plus `idx_add`.
    pub idx: u64,
    pub idx_add: u32,
}

/// Bases: a device address, the offset a point's base is at (wrapping), their group, and
/// whether they are pre-summed XYZZ points rather than affine ones.
#[derive(Clone, Copy)]
pub(crate) struct Bases {
    pub buf: u64,
    pub off: u32,
    pub group: Group,
    pub xyzz: bool,
}

impl Bases {
    /// Affine bases of `group` from `off`.
    pub(crate) fn affine(buf: u64, off: u32, group: Group) -> Self {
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
pub(crate) struct AccSet {
    pub bases: Bases,
    pub n: usize,
    pub stride: u32,
}

/// Launches one plan: its counting sort, then for each set its accumulations (one wide
/// launch for all of a set's), merge and reduction. `scratch` must have been made for the
/// same sets, in order.
pub(crate) fn launch_plan(
    fns: &MsmFns,
    stream: &Arc<CudaStream>,
    plan: &Plan,
    points: Points,
    sets: &[AccSet],
    scratch: &PlanScratch,
) -> Result<(), ProveError> {
    let mut p = plan.params();
    p.scalar_off = points.scalar_off;
    p.idx_add = points.idx_add;
    let rows = plan.stride();
    let np = plan.n_points();
    let constant = plan.dummy_rows > 0;
    let d = |b: &CudaSlice<u32>| dptr(stream, b);
    let (counts, cursor, entries) = (d(&scratch.counts), d(&scratch.cursor), d(&scratch.entries));

    // SAFETY (every launch below): the pointers and the by-value block are the kernel's
    // parameters in order and type, and each buffer was sized by `PlanScratch::new` for
    // this plan and these sets, or by the caller for `n_points` scalars and `n_idx` indices.
    unsafe {
        launch(
            stream,
            &fns.zero,
            cfg_1d(rows, THREADS),
            &[counts],
            &(rows as u32),
            "bls_msm_zero",
        )?;
        launch(
            stream,
            &fns.count,
            cfg_1d(np, THREADS),
            &[points.scalars, points.idx, counts],
            &p,
            "bls_msm_count",
        )?;
        launch(
            stream,
            &fns.scan,
            cfg_blocks(plan.n_windows, SCAN_TG),
            &[counts, cursor],
            &p,
            "bls_msm_scan",
        )?;
        launch(
            stream,
            &fns.scatter,
            cfg_1d(np, THREADS),
            &[points.scalars, points.idx, cursor, entries],
            &p,
            "bls_msm_scatter",
        )?;
    }

    for (set, k) in sets.iter().zip(&scratch.sets) {
        debug_assert_eq!((set.bases.group, set.n), (k.group, k.n));
        let b = set.bases;
        let gf = fns.group(b.group);
        if constant {
            assert!(!b.xyzz, "a constant-work plan over pre-summed bases");
            let cf = gf
                .constant
                .as_ref()
                .ok_or_else(|| super::bad("a constant-work plan on the variable unit"))?;
            let mut p = p;
            p.base_off = b.off;
            p.n_acc = set.n as u32;
            p.base_stride = set.stride;
            launch_constant(stream, cf, plan, &p, set.n, entries, b.buf, k)?;
            continue;
        }
        let segmented = if b.xyzz {
            &gf.segmented_x
        } else {
            &gf.segmented
        };
        let mut p = p;
        p.base_off = b.off;
        p.n_acc = set.n as u32;
        p.base_stride = set.stride;
        let all_rows = set.n * rows;
        let (buckets, spill_pts, spill_rows, partials, fat_count, fat) = (
            d(&k.buckets),
            d(&k.spill_pts),
            d(&k.spill_rows),
            d(&k.partials),
            d(&k.fat_count),
            d(&k.fat),
        );
        let slices = set.n * plan.n_windows * plan.slices;
        // SAFETY: as above.
        unsafe {
            launch(
                stream,
                &gf.clear,
                cfg_1d(all_rows, THREADS),
                &[buckets],
                &p,
                "bls_msm_clear",
            )?;
            launch(
                stream,
                segmented,
                cfg_1d(slices, POINT_THREADS),
                &[entries, b.buf, cursor, buckets, spill_pts, spill_rows],
                &p,
                "bls_msm_segmented",
            )?;
            launch(
                stream,
                &fns.zero,
                cfg_1d(1, 32),
                &[fat_count],
                &1u32,
                "bls_msm_zero",
            )?;
            launch(
                stream,
                &gf.merge,
                cfg_1d(all_rows, POINT_THREADS),
                &[
                    buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat,
                ],
                &p,
                "bls_msm_merge",
            )?;
            // Every row the merge listed as fat, a block each; the rest exit at once.
            launch(
                stream,
                &gf.merge_fat,
                cfg_blocks(slices / FAT_SPILLS + 1, REDUCE_TG),
                &[
                    buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat,
                ],
                &p,
                "bls_msm_merge_fat",
            )?;
            launch(
                stream,
                &gf.reduce,
                cfg_blocks(set.n * plan.n_windows * plan.reduce_groups, WARP as u32),
                &[buckets, partials],
                &p,
                "bls_msm_reduce",
            )?;
        }
    }
    Ok(())
}

/// One constant-work set: the clear, the accumulation (reading no cursor: the region is
/// full and the slice bounds follow `n_points`), every level of the fold, ping-ponging
/// between the spill slots and the fold buffers, and the reduce.
#[allow(clippy::too_many_arguments)]
fn launch_constant(
    stream: &Arc<CudaStream>,
    cf: &ConstantFns,
    plan: &Plan,
    p: &MsmParams,
    n: usize,
    entries: u64,
    bases: u64,
    k: &SetScratch,
) -> Result<(), ProveError> {
    let d = |b: &CudaSlice<u32>| dptr(stream, b);
    let (fold_pts, fold_rows) = k.fold.as_ref().expect("a constant plan has fold buffers");
    let (buckets, partials) = (d(&k.buckets), d(&k.partials));
    let spill = (d(&k.spill_pts), d(&k.spill_rows));
    let fold = (d(fold_pts), d(fold_rows));
    let slices = n * plan.n_windows * plan.slices;
    // SAFETY (every launch below): the pointers and the by-value blocks are the kernel's
    // parameters in order and type, and each buffer was sized by `PlanScratch::new` for
    // this constant plan and set: `n` strides of buckets, two spill slots a slice, fold
    // buffers for the first level's two slots a group, which every later level fits.
    unsafe {
        launch(
            stream,
            &cf.clear,
            cfg_1d(n * plan.stride(), THREADS),
            &[buckets],
            p,
            "bls_msm_clear_constant",
        )?;
        launch(
            stream,
            &cf.segmented,
            cfg_1d(slices, POINT_THREADS),
            &[entries, bases, buckets, spill.0, spill.1],
            p,
            "bls_msm_segmented_constant",
        )?;
        let levels = plan.fold_levels();
        for (level, &(m_in, groups)) in levels.iter().enumerate() {
            let (src, dst) = if level % 2 == 0 {
                (spill, fold)
            } else {
                (fold, spill)
            };
            let last = level + 1 == levels.len();
            let f = FoldParams([m_in as u32, groups as u32, FOLD_LEN as u32, last as u32]);
            let ptrs = [src.0, src.1, dst.0, dst.1, buckets];
            let mut lb = stream.launch_builder(&cf.fold);
            for a in &ptrs {
                lb.arg(a);
            }
            lb.arg(p).arg(&f);
            let cfg = cfg_1d(n * plan.n_windows * groups, POINT_THREADS);
            #[cfg(test)]
            launches::count(&cfg);
            lb.launch(cfg).map_err(|e| drv("launch bls_msm_fold", e))?;
        }
        launch(
            stream,
            &cf.reduce,
            cfg_blocks(n * plan.n_windows * plan.reduce_groups, WARP as u32),
            &[buckets, partials],
            p,
            "bls_msm_reduce_constant",
        )?;
    }
    Ok(())
}

/// Blocks the ones sum over `n` bases uses.
pub(crate) fn ones_groups(n: usize) -> usize {
    n.div_ceil(REDUCE_TG as usize * 32).clamp(1, ONES_GROUPS)
}

/// Launches the sum of `n` bases listed at `ones` (each at `bases.off + entry`) into
/// `partials`, [`ones_groups`] of them.
pub(crate) fn launch_ones(
    fns: &MsmFns,
    stream: &Arc<CudaStream>,
    group: Group,
    ones: u64,
    n: usize,
    bases: Bases,
    partials: u64,
) -> Result<(), ProveError> {
    if n == 0 {
        return Ok(());
    }
    let gf = fns.group(group);
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct U2([u32; 2]);
    // SAFETY: two `u32`s, the `uint2` the kernel takes.
    unsafe impl DeviceRepr for U2 {}
    // SAFETY: `ones` lists `n` entries, `bases` holds every listed base past its offset,
    // `partials` has room for `ones_groups(n)` points, and the launch is that many blocks.
    unsafe {
        launch(
            stream,
            &gf.ones,
            cfg_blocks(ones_groups(n), REDUCE_TG),
            &[ones, bases.buf, partials],
            &U2([n as u32, bases.off]),
            "bls_msm_ones",
        )
    }
}

/// Mirrors `BlsPresumSet` in msm.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PresumSet {
    lo: u32,
    hi: u32,
    base_off: u32,
    pad: u32,
}

/// Mirrors `BlsPresumParams` in msm.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PresumParams {
    groups: u32,
    sets: u32,
    pad0: u32,
    pad1: u32,
    set: [PresumSet; 4],
}
const _: () = assert!(core::mem::size_of::<PresumParams>() == 80);
// SAFETY: `repr(C)`, twenty `u32`s, the layout msm.cu asserts.
unsafe impl DeviceRepr for PresumParams {}

/// The witness entries grouped by value: `members` lists the entries of group `g` at
/// `start[g] .. start[g + 1]`.
#[derive(Clone, Copy)]
pub(crate) struct Groups {
    pub members: u64,
    pub start: u64,
    pub groups: usize,
}

/// Launches, for each `(lo, hi, base_off)` of `sets` (at most four), the pre-sum of every
/// group into `out` (set `i`'s group `g` at `i * groups + g`): the affine `bases` of its
/// members in `lo..hi`, member `m`'s at `base_off + m`.
pub(crate) fn launch_presum(
    fns: &MsmFns,
    stream: &Arc<CudaStream>,
    g: Groups,
    sets: &[(u32, u32, u32)],
    group: Group,
    bases: u64,
    out: u64,
) -> Result<(), ProveError> {
    if g.groups == 0 || sets.is_empty() {
        return Ok(());
    }
    assert!(sets.len() <= 4, "at most four pre-sum sets a launch");
    let gf = fns.group(group);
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
    // SAFETY: `members` and `start` describe `groups` groups over members whose bases
    // `bases` holds past each offset, and `out` has room for `sets * groups` points.
    unsafe {
        launch(
            stream,
            &gf.presum,
            cfg_1d(sets.len() * g.groups, POINT_THREADS),
            &[g.members, g.start, bases, out],
            &p,
            "bls_msm_presum",
        )
    }
}

// ---------------------------------------------------------------------------
// The host's end
// ---------------------------------------------------------------------------

/// A group's packed XYZZ point and its host accumulator.
pub(crate) trait GroupOf: BlsCurve {
    type Packed: Packed + Default + Copy;
    fn raw(p: &Self::Packed) -> Xyzz<Self::F>;
    fn reduced(p: &Self::Packed) -> bool;
    /// Whether every point is the identity or on the curve.
    fn all_on_curve(ps: &[Xyzz<Self::F>]) -> bool;
}

impl GroupOf for g1::Config {
    type Packed = PackedG1Xyzz;
    fn raw(p: &PackedG1Xyzz) -> Xyzz<RawFq> {
        p.to_raw()
    }
    fn reduced(p: &PackedG1Xyzz) -> bool {
        p.x.reduced() && p.y.reduced() && p.zz.reduced() && p.zzz.reduced()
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
    fn reduced(p: &PackedG2Xyzz) -> bool {
        p.x.reduced() && p.y.reduced() && p.zz.reduced() && p.zzz.reduced()
    }
    fn all_on_curve(ps: &[Xyzz<RawFq2>]) -> bool {
        let proj: Vec<G2Projective> = ps.iter().map(g2::Config::projective).collect();
        G2Projective::normalize_batch(&proj)
            .iter()
            .all(|a| a.is_on_curve())
    }
}

/// The first `count` XYZZ points of `buf`, downloaded once the stream has drained, each
/// held to the readback checks: every coordinate a reduced residue, every point on the
/// curve. A failure is a device error, the kind a retry re-runs.
pub(crate) fn read_points<P: GroupOf>(
    stream: &Arc<CudaStream>,
    buf: &CudaSlice<u32>,
    count: usize,
    what: &str,
) -> Result<Vec<Xyzz<P::F>>, ProveError> {
    let per = core::mem::size_of::<P::Packed>() / 4;
    let mut words = stream
        .clone_dtoh(&buf.slice(..count * per))
        .map_err(|e| drv(&format!("download {what}"), e))?;
    stream
        .synchronize()
        .map_err(|e| drv(&format!("synchronize {what} readback"), e))?;
    crate::fault::stored(&mut words);
    let packed: Vec<P::Packed> = crate::from_words(&words).ok_or_else(|| wrong(what, "length"))?;
    if !packed.iter().all(P::reduced) {
        return Err(wrong(what, "a coordinate is not a reduced residue"));
    }
    let pts: Vec<Xyzz<P::F>> = packed.iter().map(P::raw).collect();
    if !P::all_on_curve(&pts) {
        return Err(wrong(what, "a point is off the curve"));
    }
    Ok(pts)
}

/// A readback that fails a check: a device fault, which the backend's attempt loop re-runs.
pub(crate) fn wrong(what: &str, why: &str) -> ProveError {
    ProveError::Device {
        backend: NAME,
        reason: format!("{what}: {why}: a value read back is not one the GPU wrote"),
    }
}

/// Partials of one plan's set, downloaded and checked: every accumulation's, in order.
pub(crate) fn read_partials<P: GroupOf>(
    stream: &Arc<CudaStream>,
    plan: &Plan,
    scratch: &PlanScratch,
    set: usize,
) -> Result<Vec<Xyzz<P::F>>, ProveError> {
    let k = &scratch.sets[set];
    read_points::<P>(
        stream,
        &k.partials,
        k.n * plan.n_windows * plan.reduce_groups,
        "MSM partials",
    )
}

/// The MSM's value from accumulation `i` of the partials of one set: each window's partials
/// summed, then Horner from the top window.
pub(crate) fn combine<P: GroupOf>(plan: &Plan, all: &[Xyzz<P::F>], i: usize) -> Xyzz<P::F> {
    let groups = plan.reduce_groups;
    let per = plan.n_windows * groups;
    let pts = &all[i * per..(i + 1) * per];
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
    acc
}

/// The ones sum's partials, added.
pub(crate) fn combine_ones<P: GroupOf>(pts: &[Xyzz<P::F>]) -> Xyzz<P::F> {
    let mut acc = Xyzz::<P::F>::ZERO;
    for p in pts {
        acc.add_assign(p);
    }
    acc
}

pub(crate) fn projective(p: &Xyzz<RawFq>) -> G1Projective {
    g1::Config::projective(p)
}

pub(crate) fn projective_g2(p: &Xyzz<RawFq2>) -> G2Projective {
    g2::Config::projective(p)
}

/// G1 bases packed and uploaded back to back, infinity as all zeros.
pub(crate) fn upload_g1(
    stream: &Arc<CudaStream>,
    parts: &[&[G1Affine]],
) -> Result<CudaSlice<u32>, ProveError> {
    use rayon::prelude::*;
    let n: usize = parts.iter().map(|p| p.len()).sum();
    let mut packed = vec![PackedG1Affine::default(); n];
    let mut dst = &mut packed[..];
    for part in parts {
        let (head, rest) = dst.split_at_mut(part.len());
        head.par_chunks_mut(1 << 12)
            .zip(part.par_chunks(1 << 12))
            .for_each(|(d, s)| PackedG1Affine::pack_into(s, d));
        dst = rest;
    }
    super::stages::upload(stream, crate::as_words(&packed))
}

/// G2 bases packed and uploaded, infinity as all zeros.
pub(crate) fn upload_g2(
    stream: &Arc<CudaStream>,
    bases: &[G2Affine],
) -> Result<CudaSlice<u32>, ProveError> {
    use rayon::prelude::*;
    let mut packed = vec![PackedG2Affine::default(); bases.len()];
    packed
        .par_chunks_mut(1 << 12)
        .zip(bases.par_chunks(1 << 12))
        .for_each(|(d, s)| PackedG2Affine::pack_into(s, d));
    super::stages::upload(stream, crate::as_words(&packed))
}

#[cfg(test)]
mod tests {
    use super::*;

    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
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
                p.reduce_groups * WARP * p.reduce_len >= p.n_buckets,
                "{p:?}"
            );
        }
        assert_eq!(NO_ROW, u32::MAX);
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
        use snarkrs_field::PrimeGroup;
        use snarkrs_gpu_layout::bls12_381::PackedScalar;

        let backend = match super::super::BlsCudaBackend::constant_work() {
            Ok(b) => b,
            Err(e) => {
                resources::skip(format_args!("bls-cuda MSM test, no usable device: {e}"));
                return;
            }
        };
        let gpu = backend.gpu();
        let (fns, stream) = (gpu.msm_fns(), gpu.stream());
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
            upload_g1(stream, &[&g1]).unwrap(),
            upload_g2(stream, &g2).unwrap(),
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
            let packed: Vec<PackedScalar> = scalars.iter().map(PackedScalar::from_fr).collect();
            let sb = super::super::stages::upload(stream, crate::as_words(&packed)).unwrap();
            let ps = PlanScratch::new(stream, &plan, &sets).unwrap();
            let points = Points {
                scalars: dptr(stream, &sb),
                scalar_off: 0,
                idx: dptr(stream, &sb),
                idx_add: 0,
            };
            let acc = [
                AccSet {
                    bases: Bases::affine(dptr(stream, &b1), 0, Group::G1),
                    n: 2,
                    stride: n as u32,
                },
                AccSet {
                    bases: Bases::affine(dptr(stream, &b2), 0, Group::G2),
                    n: 1,
                    stride: 0,
                },
            ];
            launches::take();
            launch_plan(fns, stream, &plan, points, &acc, &ps).unwrap();
            let launched = launches::take();

            let want = |bases: &[G1Affine]| snarkrs_msm::bls12_381::msm_affine(bases, scalars);
            let p1 = read_partials::<g1::Config>(stream, &plan, &ps, 0).unwrap();
            assert_eq!(
                projective(&combine::<g1::Config>(&plan, &p1, 0)),
                want(&g1[..n]),
                "{name} a"
            );
            assert_eq!(
                projective(&combine::<g1::Config>(&plan, &p1, 1)),
                want(&g1[n..]),
                "{name} b"
            );
            let p2 = read_partials::<g2::Config>(stream, &plan, &ps, 1).unwrap();
            assert_eq!(
                projective_g2(&combine::<g2::Config>(&plan, &p2, 0)),
                snarkrs_msm::bls12_381::msm_affine(&g2, scalars),
                "{name} g2"
            );

            let counts = stream.clone_dtoh(&ps.counts).unwrap();
            let cursor = stream.clone_dtoh(&ps.cursor).unwrap();
            stream.synchronize().unwrap();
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
            let words: Vec<usize> = [&ps.counts, &ps.cursor, &ps.entries]
                .into_iter()
                .chain(ps.sets.iter().flat_map(|k| {
                    [&k.buckets, &k.spill_pts, &k.spill_rows, &k.partials]
                        .into_iter()
                        .chain(k.fold.iter().flat_map(|(p, r)| [p, r]))
                }))
                .map(|b| b.len())
                .collect();
            seen.push((words, launched, in_real));
        }
        for (words, launched, _) in &seen[1..] {
            assert_eq!(&seen[0].0, words, "scratch follows the scalars");
            assert_eq!(seen[0].1, *launched, "launches follow the scalars");
        }
        // What does change is where the entries go, which no bucket layout hides.
        assert_ne!(seen[0].2, seen[3].2);
        assert_eq!(seen[0].2, 0);
    }
}
