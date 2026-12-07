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
//!   between them (BN254's interactivity kills); every buffer is sealed.

use std::sync::Mutex;

use objc2::rc::Retained;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder};
use snarkrs_field::bls12_381::point::{BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, G1Affine, G1Projective, G2Affine, G2Projective};
use snarkrs_gpu_layout::bls12_381::{PackedG1Affine, PackedG1Xyzz, PackedG2Affine, PackedG2Xyzz};
use snarkrs_groth16::ProveError;

use super::bad;
use crate::cb::{Seal, Token};
use crate::enc::set_params;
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
/// Threads per threadgroup in the reduction and the ones sum. Must equal `BLS_REDUCE_TG`.
const REDUCE_TG: usize = 64;
/// The reduction's threadgroup: one SIMD group, whose lanes fold by shuffles.
const SIMD: usize = 32;
/// Most ones-sum threadgroups.
const ONES_GROUPS: usize = 64;
/// Threads of the prefix sum. Must equal `BLS_SCAN_TG`.
const SCAN_TG: usize = 256;
/// A G2 addition in G1 ones, for the command buffer budget. The chains in
/// `metal/tests/bls12_381_field.rs` say 4 (41-45 M/s against 157-167), but in the
/// accumulation 4 let G2 buffers run 22-25 ms against G1's 11, so 8.
const G2_WEIGHT: usize = 8;
/// Mixed additions one command buffer may hold.
pub(crate) const SPLIT_BUDGET: usize = 1 << 20;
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
}
const _: () = assert!(core::mem::size_of::<MsmParams>() == 64);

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
}

impl Plan {
    /// `dense + n_idx` points whose scalars are below `2^bits`.
    pub fn new(dense: usize, n_idx: usize, bits: u32) -> Self {
        let m = dense + n_idx;
        let need = bits as usize + 1;
        let forced = std::env::var("G16_BLS_METAL_C")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|c| (2..=MAX_WINDOW).contains(c));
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
        let mut slice_len = std::env::var("G16_BLS_METAL_L")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&l| l > 0)
            .unwrap_or(SLICE_LEN);
        while slice_len > 8 && n_windows * m.div_ceil(slice_len) < SEG_TARGET_THREADS {
            slice_len /= 2;
        }
        let slices = m.div_ceil(slice_len).max(1);
        let mut reduce_len = 1;
        let reduce_target = std::env::var("G16_BLS_METAL_REDUCE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(REDUCE_TARGET_THREADS);
        while reduce_len < 64 && n_windows * n_buckets / (2 * reduce_len) >= reduce_target {
            reduce_len *= 2;
        }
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
        }
    }

    /// Reduction threadgroups (SIMD groups) a window of one accumulation takes.
    pub(crate) fn reduce_groups_for(&self, _: Group) -> usize {
        self.n_buckets.div_ceil(SIMD * self.reduce_len)
    }

    pub fn n_points(&self) -> usize {
        self.dense + self.n_idx
    }

    fn rows(&self) -> usize {
        self.n_windows * self.n_buckets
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
    open: Option<(&'static str, CommandBuffer, ComputeCommandEncoder)>,
    spent: usize,
}

impl<'a> Submit<'a> {
    pub(crate) fn new(queue: &'a CommandQueueRef, seal: &'a Seal) -> Self {
        Self {
            queue,
            seal,
            done: Vec::new(),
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

    /// Mixed additions the open buffer has room for before the budget.
    fn room(&self) -> usize {
        SPLIT_BUDGET.saturating_sub(self.spent)
    }

    /// Commits what is open and waits on the buffers in order, refusing at the first that
    /// failed. The rest are still waited on, by `Drop`, before this returns, so nothing of
    /// this attempt is running when a retry encodes against the same scratch.
    pub(crate) fn finish(mut self) -> Result<(), ProveError> {
        self.cut();
        for (label, cb, token) in &self.done {
            self.seal.wait(cb, *token, label)?;
        }
        Ok(())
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
        for b in &bufs {
            crate::alloc::scrub(b);
        }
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
        let b = crate::alloc::bytes;
        let rows = plan.rows();
        let spills = plan.n_windows * plan.slices;
        Ok(Self {
            counts: pool.take(b(&[rows, 4])?)?,
            cursor: pool.take(b(&[rows, 4])?)?,
            entries: pool.take(b(&[plan.n_windows, plan.n_points().max(1), 8])?)?,
            sets: sets
                .iter()
                .map(|&(group, n)| {
                    let xyzz = group.xyzz();
                    Ok(SetScratch {
                        group,
                        n,
                        buckets: pool.take(b(&[n, rows, xyzz])?)?,
                        spill_pts: pool.take(b(&[n, spills, xyzz])?)?,
                        spill_rows: pool.take(b(&[n, spills, 4])?)?,
                        partials: pool.take(b(&[
                            n,
                            plan.n_windows,
                            plan.reduce_groups_for(group),
                            xyzz,
                        ])?)?,
                        fat_count: pool.take(4)?,
                        fat: pool.take(b(&[n * spills / FAT_SPILLS + 1, 4])?)?,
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
    let rows = plan.rows();
    let np = plan.n_points();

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

    let profile = std::env::var_os("G16_BLS_METAL_PROFILE").is_some();
    for (set, k) in sets.iter().zip(&scratch.sets) {
        debug_assert_eq!((set.bases.group, set.n), (k.group, k.n));
        let b = set.bases;
        let gp = pipes.group(b.group);
        // A full addition is about 1.5 mixed ones.
        let weight = match b.group {
            Group::G1 => 1,
            Group::G2 => G2_WEIGHT,
        } * if b.xyzz { 3 } else { 2 }
            / 2;
        let segmented = if b.xyzz {
            &gp.segmented_x
        } else {
            &gp.segmented
        };
        let mut p = p;
        p.base_off = b.off;
        p.n_acc = set.n as u32;
        p.base_stride = set.stride;
        let all_rows = set.n * rows;
        sub.charge(weight * all_rows / 4);
        let enc = sub.enc("bls msm accumulate");
        enc.setComputePipelineState(&gp.clear);
        mtl::set_buffer(&enc, 0, &k.buckets, 0);
        set_params(&enc, 1, &p);
        crate::enc::dispatch_1d(&enc, &gp.clear, all_rows, 256);

        // The accumulation, cut into pieces of at most a buffer's room of slices.
        let total = set.n * plan.n_windows * plan.slices;
        let mut first = 0;
        while first < total {
            let fit = (sub.room() / (weight * plan.slice_len)).max(1);
            let n = fit.min(total - first);
            sub.charge(weight * n * plan.slice_len);
            let enc = sub.enc("bls msm accumulate");
            p.seg_first = first as u32;
            enc.setComputePipelineState(segmented);
            mtl::set_buffer(&enc, 0, &scratch.entries, 0);
            mtl::set_buffer(&enc, 1, b.buf, 0);
            mtl::set_buffer(&enc, 2, &scratch.cursor, 0);
            mtl::set_buffer(&enc, 3, &k.buckets, 0);
            mtl::set_buffer(&enc, 4, &k.spill_pts, 0);
            mtl::set_buffer(&enc, 5, &k.spill_rows, 0);
            set_params(&enc, 6, &p);
            crate::enc::dispatch_1d(&enc, segmented, n, 64);
            first += n;
        }
        p.seg_first = 0;

        // `G16_BLS_METAL_PROFILE=1` gives the merge and the reduction buffers of their own,
        // so `G16_METAL_CB_TIMES=1` times each.
        if profile {
            sub.cut();
        }
        sub.charge(weight * 3 * all_rows);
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

        if profile {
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
    type Packed: Copy;
    fn raw(p: &Self::Packed) -> Xyzz<Self::F>;
}

impl GroupOf for g1::Config {
    type Packed = PackedG1Xyzz;
    fn raw(p: &PackedG1Xyzz) -> Xyzz<RawFq> {
        p.to_raw()
    }
}

impl GroupOf for g2::Config {
    type Packed = PackedG2Xyzz;
    fn raw(p: &PackedG2Xyzz) -> Xyzz<RawFq2> {
        p.to_raw()
    }
}

/// `count` XYZZ points from a shared buffer a completed submission wrote.
fn read_points<P: GroupOf>(buf: &Buffer, count: usize) -> Vec<Xyzz<P::F>> {
    crate::cb::stored(buf);
    // SAFETY: the buffer holds at least `count` packed points in shared storage and every
    // command buffer that wrote it has completed.
    let s =
        unsafe { core::slice::from_raw_parts(buf.contents().as_ptr() as *const P::Packed, count) };
    s.iter().map(P::raw).collect()
}

/// The MSM's value from accumulation `i` of set `set` of `plan`: each window's partials
/// summed, then Horner from the top window.
pub(crate) fn combine<P: GroupOf>(
    plan: &Plan,
    scratch: &PlanScratch,
    set: usize,
    i: usize,
) -> Xyzz<P::F> {
    let groups = plan.reduce_groups_for(scratch.sets[set].group);
    let per = plan.n_windows * groups;
    let all = read_points::<P>(&scratch.sets[set].partials, (i + 1) * per);
    let pts = &all[i * per..];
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
pub(crate) fn combine_ones<P: GroupOf>(partials: &Buffer, n: usize) -> Xyzz<P::F> {
    let mut acc = Xyzz::<P::F>::ZERO;
    if n == 0 {
        return acc;
    }
    for p in read_points::<P>(partials, ones_groups(n)) {
        acc.add_assign(&p);
    }
    acc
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
}
