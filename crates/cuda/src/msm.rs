//! Stages 5 to 9: the five Pippenger multi-scalar multiplications, on CUDA.
//!
//! Host twin of `crates/metal/src/msm.rs`, driving `kernels/msm.cu`. The algorithm and
//! every decision behind it are documented at the top of that kernel file, and it is
//! deliberately identical to the Metal one: a counting sort by bucket index built from
//! 32-bit atomics on plain counters, so no bucket is ever written by two threads; a
//! segmented accumulation that gives every thread a fixed-length slice of the sorted
//! entries, so per-thread work is uniform even when one bucket holds a tenth of the input;
//! and a block-level reduction that hands the host one point per window. Two backends
//! running two different MSMs would measure nothing, which is why nothing here is
//! "improved".
//!
//! # What this file owns, and where it differs from the Metal twin
//!
//! The Metal host has the shape it does because a Metal command buffer costs 0.16 ms to
//! commit and wait on and does not get cheaper with less work in it, so all five MSMs and
//! their 37 dispatches go into ONE command buffer with one wait. CUDA has no such object.
//! A launch on a warm stream is a few microseconds of host time and is asynchronous, so the
//! same 37 launches queue up without the host blocking and the only wait is the single
//! `synchronize` before the readback. The thing to avoid here is not a submission, it is a
//! *synchronize* in the middle, and there is none.
//!
//! Two consequences follow, and both are simplifications rather than losses:
//!
//! * There is no scratch pool. The Metal one exists because a `memcpy` into a freshly
//!   allocated shared buffer runs at 15.2 GB/s against 54.8 GB/s into one already touched,
//!   so the first-touch page faults had to be paid once rather than per proof. `cudarc`'s
//!   `CudaStream::alloc` calls `cuMemAllocAsync` where the driver supports it, which is the
//!   driver's own stream-ordered memory pool: the second proof's allocation is served out
//!   of the first proof's freed blocks with no trip to the OS. That holds only because
//!   `context::keep_pool` raises the pool's release threshold. At the driver's default of
//!   zero the pool unmaps every free block at the next synchronize, which is the next
//!   proof's wait for H, and the MSM then maps its scratch again. Reimplementing the pool
//!   in Rust would be slower and would add a way to hand a live buffer to a second proof.
//! * `MsmParams` reaches the kernel by value through the parameter space, so there is no
//!   buffer index to keep in sync with the kernel's `[[buffer(n)]]` attributes and none of
//!   that class of mistake is expressible.
//!
//! # cudaMalloc does not zero, and this is where that bites
//!
//! On Apple silicon a fresh `MTLBuffer` is zero-filled and the Metal MSM leans on it: the
//! all-zero encoding is the point at infinity, so a fresh bucket array is already an array
//! of identities and a fresh counter array is already zero. `cudaMalloc` hands back
//! whatever the last tenant left. An uninitialised `ZZ` limb array is a perfectly plausible
//! looking field element, so the failure mode is a proof that does not verify, with no
//! crash and nothing to point at, on some witnesses and not others.
//!
//! Two kernels guard that here, and nothing else does: `CudaMsm::scratch` hands out
//! uninitialised memory, a fresh block or a reused one. The count histogram is cleared by
//! `zero_u32` before `msm_count` accumulates onto it, and every bucket array is run through
//! `msm_clear_g1`/`msm_clear_g2` before an accumulation writes into it (all of a
//! constant-work plan's packed projective identity, `zz` alone otherwise). The opt-in
//! `G16_CUDA_MSM_FULL_CLEAR=1` uses `zero_u32` for all active variable-work bucket words
//! instead. Every other buffer is written before it is read: `msm_scan` writes every cursor
//! row, the scatter fills each window's entries up to where the accumulation stops reading,
//! and every spill,
//! fold, window-sum and ones slot a later kernel reads is stored first, or carries a
//! `MSM_NO_ROW` tag that keeps its point from being used. `G16_CUDA_MSM_POISON=1` fills
//! every scratch buffer with `0xa5` bytes instead of leaving it, which is how the device
//! suites hold that claim.
//!
//! # Timings
//!
//! [`StageTimings::msm_us`] is filled from a CUDA event pair spanning every launch, plus
//! the host-side scalar pack and upload and what of the readback and Horner pass runs
//! past the device's span, both on a wall clock. Host time spent *issuing* launches is deliberately not added: the launches are
//! asynchronous, so that time overlaps the device work the event pair already counted.
//! [`CudaMsm::last_device_us`] exposes the device half on its own, which is a number the
//! Metal backend cannot produce at all.
//!
//! An event measures the *stream*, not the call. Two proofs in flight on one circuit share
//! the stream, so each one's events also span whatever the other queued in between. The
//! results stay correct, because launches on a stream execute in issue order and the two
//! proofs own disjoint allocations, but the timings are only meaningful when proofs are run
//! serially. Same caveat and same reason as `stages::CudaStages::compute_h`.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ark_ff::{AdditiveGroup, One, Zero};
use cudarc::driver::{
    sys, CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView,
    DevicePtr, DevicePtrMut, DeviceRepr, HostSlice, LaunchConfig, PinnedHostSlice, PushKernelArg,
};

use snarkrs_field::raw::{RawFq, RawFq2};
use snarkrs_field::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use snarkrs_formats::ProvingKey;
use snarkrs_gpu_layout::{
    Packed, PackedFq, PackedFq2, PackedG1Affine, PackedG2Affine, PackedScalar,
};
use snarkrs_groth16::{HPoly, MsmOutputs, ProveError, StageTimings};
use snarkrs_msm::xyzz::Xyzz;

use crate::context::{
    bad, drv, elapsed_us, memory_trace_enabled, plan_lock, pool_bytes, trace_memory, upload_words,
};
use crate::stages::{HHandle, Staging, TAG};
use crate::{as_words, from_words, kernels, Cuda};

// ---------------------------------------------------------------------------
// Window sizing
// ---------------------------------------------------------------------------

/// Bits the signed recoding is laid out over: 254 for BN254's `Fr`, plus one so the carry
/// out of the top window is provably zero. Must match `snarkrs_msm::RECODE_BITS` and the
/// arithmetic in `sc_signed_digit`.
const RECODE_BITS: usize = 255;
const _: () = assert!(RECODE_BITS == snarkrs_msm::RECODE_BITS);

/// Caps the bucket array at 2^15 points per window.
const MAX_WINDOW: u32 = 16;

/// Threads per block in the reduction and the ones kernel. Must be **at most** `REDUCE_TG`
/// in `kernels/msm.cu`, which is the size of the `__shared__` point array those kernels
/// index by `threadIdx.x`. A wider block writes past the end of shared memory: no compile
/// error, no launch error, just wrong points and a proof that fails to verify. The Metal
/// twin proved that experimentally, by setting the host constant to 128 with the shader
/// left at 64 and watching `H` stay bit-exact while all five MSM outputs went wrong.
/// Guarded by [`tests::the_kernel_declares_the_same_block_sizes`].
const REDUCE_TG: u32 = 64;

/// Shared array size of the prefix-sum kernel. Same contract as [`REDUCE_TG`].
const SCAN_TG: u32 = 256;

/// Shared array size of the wide merge. Same contract as [`REDUCE_TG`].
const MERGE_TG: u32 = 64;

/// Most blocks of the wide merge: four fills of a T4 at the four G2 blocks an SM its shared
/// array allows. The blocks stride the listed rows, so this only caps how many run at once.
const WIDE_MERGE_BLOCKS: usize = 640;

/// Entries one thread of the segmented accumulation owns.
///
/// Accumulation costs `SLICE_LEN` mixed additions per thread and the merge costs
/// `max_bucket_count / SLICE_LEN` full additions for the fattest bucket, so the balance
/// point is near the square root of the worst occupancy, which is a few hundred on these
/// artifacts. 64 sits under that on purpose: it also keeps the thread count high enough to
/// fill the machine at the smaller domains, where there are only a few thousand slices to
/// begin with. That argument is about the algorithm rather than about Apple silicon, which
/// is why the constant carries over unchanged. Sweep it with `G16_CUDA_MSM_L`. A
/// variable-work plan takes it as the longest slice of a G1 pass and cuts the pass to
/// the card from there; see [`variable_slice_len`].
const SLICE_LEN: usize = 64;

/// Whether scalar values may change the MSM schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Work {
    /// Classify zeros and ones and size the plan for the general scalars.
    #[default]
    Variable,
    /// Port of Metal/WebGPU constant work: every scalar emits in every window,
    /// zero digits accumulate into dummy rows, and a fixed complete-addition tree
    /// folds spills. No separate ones pass or host classification is performed. The
    /// accumulation is `msm_segmented_constant_*`, which decides nothing by branching on
    /// an entry (a run boundary, a padded iteration, a base at infinity and a digit's sign
    /// are all selects) and adds with the complete formulas; the fold is written the same
    /// way and the reduce adds with the complete formulas too, so every thread's
    /// instruction stream, loads, stores and field products are the key's. See
    /// [`CudaMsm::constant_work`] for what that leaves and what it costs.
    ///
    /// This is not constant time. Which bucket a digit names still follows its value, so
    /// the digit pipeline's atomics contend by occupancy and the accumulation's and fold's
    /// stores land on witness-chosen addresses; the host combine tests for the identity.
    Constant,
}

const DUMMY_ROWS: usize = 64;

/// Spill slots one thread of `msm_fold_*` adds per level, at most: a level over fewer
/// slots takes that many, which is the same public `n`'s choice.
///
/// Each level is one dependent chain of `len` complete additions per thread on a grid
/// that shrinks by `len / 2` a level, so the fold's critical path is about
/// `len * log(slots) / log(len / 2)` additions and a longer group only lengthens it.
/// Swept on a Tesla T4 by `constant_work_phase_flatness` (dense scalars, medians of 8,
/// fold phase in ms, G1 / G2):
///
/// ```text
///   n        len 64        len 4         len 8         len 16
///   4096     1.96 / 6.57   0.93 / 2.99   0.90 / 2.92   1.12 / 3.66
///   65536    3.92 / 12.6   1.84 / 6.44   1.50 / 5.28   1.80 / 5.62
///   262144   4.67 / 14.6   3.17 / 11.5   2.60 / 8.88   2.76 / 9.05
/// ```
///
/// (64 at slice 64 throughout, the others at [`slice_len_for`]'s.) 8 is the fastest at
/// every length, as on the Metal twin (`FOLD_LEN` in crates/metal/src/msm/window.rs).
/// Override with `G16_CUDA_MSM_FOLD` (at least 3, so every level shrinks the slot count).
const FOLD_LEN: usize = 8;
const _: () = assert!(DUMMY_ROWS.is_power_of_two() && FOLD_LEN > 2);

fn fold_len() -> usize {
    std::env::var("G16_CUDA_MSM_FOLD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 2)
        .unwrap_or(FOLD_LEN)
}

/// Threads a constant-work accumulation is given before its slices stop shortening;
/// see [`slice_len_for`]. Override with `G16_CUDA_MSM_SEG_THREADS`.
const SEG_TARGET_THREADS: usize = 4096;

/// The shortest slice [`slice_len_for`] halves to. Override with `G16_CUDA_MSM_SEG_MIN`.
const SEG_MIN_LEN: usize = 8;

/// Slice length a plan of `n` scalars at width `c` runs at, `n` being the general
/// scalars under variable work, shared by `mix` jobs.
///
/// A constant-work accumulation runs every one of a slice's iterations as a dependent
/// chain of complete additions, so at a small `n` a window of a few slices is a few
/// threads each owing [`SLICE_LEN`] additions while the card idles: the slice halves
/// while the halved grid stays within [`SEG_TARGET_THREADS`], down to [`SEG_MIN_LEN`],
/// the Metal twin's `slice_len_for` without its overshoot. Each slice owns two spill
/// slots, so overshooting doubles the spill: a 2048-point witness batch at slice 16
/// needs 9.7 MB against H's 7.8 MB, and `fit_run` could then never cut it under a
/// budget, where at 32 it needs 6.4. A function of `n` and `c` alone, which the key
/// fixes. `G16_CUDA_MSM_L` forces one length for both.
///
/// Measured on a Tesla T4 by `constant_work_phase_flatness`, accumulation plus fold in
/// ms, G1 / G2: at n = 8 (c = 3) slice 64 reads 1.77 / 6.14 and the halving to 8 reads
/// 0.29 / 1.13; at 512 (c = 6) 2.34 / 7.88 against 1.05 / 3.51; at 4096 (c = 8)
/// 3.89 / 13.0 against 2.05 / 6.57. A target of 16384 threads halves 4096 to slice 8
/// and moves the cost into the fold (1.85 / 7.12); a floor of 2 does the same at n = 8
/// (0.32 / 1.18). From 2^16 up the plan keeps slice 64.
///
/// Variable work is [`variable_slice_len`].
#[cfg_attr(not(test), allow(dead_code))]
fn slice_len_for(n: usize, c: u32, mix: Mix, work: Work) -> usize {
    slice_len_on(T4_SMS, n, c, mix, work)
}

/// [`slice_len_for`] on a card of `sms` SMs.
fn slice_len_on(sms: usize, n: usize, c: u32, mix: Mix, work: Work) -> usize {
    if let Some(l) = forced_slice_len() {
        return l;
    }
    if work == Work::Variable {
        return variable_slice_on(sms, n, c, mix);
    }
    let num = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(default)
    };
    let (target, min) = (
        num("G16_CUDA_MSM_SEG_THREADS", SEG_TARGET_THREADS),
        num("G16_CUDA_MSM_SEG_MIN", SEG_MIN_LEN),
    );
    let n_windows = RECODE_BITS.div_ceil(c as usize);
    let mut l = SLICE_LEN;
    while l > min && n_windows * n.max(1).div_ceil(l / 2) <= target {
        l /= 2;
    }
    l
}

/// SMs on the Tesla T4 every fill and cost constant here was fitted on. A card with
/// another count scales the fills and thread targets by its own (see [`Shapes`]); the
/// per-step costs stay the T4's, as nothing else was measured.
pub(crate) const T4_SMS: usize = 40;

/// Threads of `msm_segmented_g1` a T4 runs side by side before a pass costs more a
/// step: two blocks of [`POINT_BLOCK`] on each of its 40 SMs. Half of it is the grain,
/// one block an SM.
#[cfg_attr(not(test), allow(dead_code))]
const FILL_THREADS: usize = 2 * FILL_GRAIN;
#[cfg_attr(not(test), allow(dead_code))]
const FILL_GRAIN: usize = T4_SMS * POINT_BLOCK as usize;

/// The same of `msm_segmented_g2`, which the kernel bounds to three blocks an SM
/// (`SEG_SM_BLOCKS`): what a plan with a G2 job fills.
#[cfg_attr(not(test), allow(dead_code))]
const G2_FILL_THREADS: usize = 3 * FILL_GRAIN;

/// [`FILL_GRAIN`] on a card of `sms` SMs.
fn fill_grain(sms: usize) -> usize {
    sms * POINT_BLOCK as usize
}

/// The shortest slice of a variable-work plan, and the longest of one with a G2 job.
const FILL_MIN_LEN: usize = 8;
const FILL_MAX_LEN: usize = 2 * SLICE_LEN;

/// The shortest slice that keeps a variable-work pass of `general` scalars at width `c`
/// within a whole number of fills of `fill` threads, taking the fewest fills a slice of
/// at most `max` reaches.
fn fill_slice_len(general: usize, c: u32, max: usize, fill: usize) -> usize {
    let windows = RECODE_BITS.div_ceil(c as usize);
    let general = general.max(1);
    let mut fills = 1;
    loop {
        let l = general.div_ceil((fills * fill / windows).max(1));
        if l <= max {
            return l.max(FILL_MIN_LEN);
        }
        fills += 1;
    }
}

/// Slice length of a variable-work plan of `general` scalars at width `c`:
/// [`fill_slice_len`] within [`SLICE_LEN`], or, for a plan with a G2 job, within
/// [`FILL_MAX_LEN`] where [`plan_cost_on`] prices that no higher.
///
/// A thread is one dependent chain of `slice_len` mixed additions, and a T4 runs the
/// chains of a pass side by side up to a count its registers set, so a pass costs its
/// steps times what a step costs at that count, and the count moves in whole blocks an
/// SM. `msm_segmented_g2` is bounded to the registers that let an SM hold three blocks
/// of 128 threads, 15,360 threads on 40 SMs; one more block and that SM runs it behind
/// the others. Microseconds a step of a pass against its blocks an SM, every slice
/// length forced in turn on seven circuits (`G16_CUDA_MSM_L`), every proof verified:
///
/// ```text
///   blocks an SM       1       2        3         4         5         6
///   G2 us a step      51   75-92   92-121   146-178   182-207   193-243
///   G1 us a step      20      21       29        37
/// ```
///
/// (A G2 pass reads 268 to 330 at eight an SM, 278 to 358 at nine and 383 to 476 at
/// twelve. As the template instantiated the kernel, 255 registers and two blocks an SM,
/// the same passes read 50, 78 to 86, 142 to 165 and 154 to 169.) The fixed slice of 64
/// left js_2x2_d32's B pass, 11,571 entries a window in 32 windows, at 5,792 threads,
/// 46 blocks, paying two blocks' step for little more than one block's work. It reads
/// 3.0 ms at a slice of 37 and 79 blocks under the two-block kernel and 2.3 under this
/// one at a slice of 25 and 116. A plan below a fill is where it shows most. js_1x1_d8's four plans, 2,118 to
/// 4,096 scalars, ran 1,734 to 3,264 threads through 64 steps, 3.8 ms a G2 pass and
/// 1.24 a G1 one, and read 1.07 and 0.25 to 0.44 at slices of 11 to 21.
///
/// G1 holds fewer registers: its step is flat to two blocks an SM, where G2's nearly
/// doubles, and past a few fills a G1 pass is bound by its entries (2.5 to 2.7 ns each
/// at any slice), so a G1 plan only needs keeping off the counts just past a step:
/// sha256's H pass at 64 is 208 blocks, 5.2 an SM, and the slice of 56 that makes it
/// 238 reads 0.5 ms less.
///
/// The longer slice is a G2 plan's. A slice of 81 puts railgun-13x01's B pass in one
/// fill where 41 takes two, the same accumulation to within 0.1 ms, and halves the
/// spill slots the merge walks: its B merges read 2.48 ms at 41 and 1.64 at 81. But
/// [`MERGE_WIDE_MIN_SPAN`] counts slices, so a longer slice raises the count a row
/// needs to merge wide, and at a width of 10 js_8x8_d32's half-filled top bucket, wide
/// at 39, walks its slices of 77 in one thread: 3.5 ms of merges against 1.9.
/// [`plan_cost_on`] prices exactly that row, so the pick is its.
///
/// Each slice owns two spill slots, and a pass is at most its fills of threads, so a
/// plan's spill is bounded by the card and not by a short slice.
#[cfg_attr(not(test), allow(dead_code))]
fn variable_slice_len(general: usize, c: u32, mix: Mix) -> usize {
    variable_slice_on(T4_SMS, general, c, mix)
}

/// [`variable_slice_len`] on a card of `sms` SMs.
fn variable_slice_on(sms: usize, general: usize, c: u32, mix: Mix) -> usize {
    // A width no plan can take is the geometry's to refuse.
    if !(2..=MAX_WINDOW).contains(&c) {
        return SLICE_LEN;
    }
    if mix.g2 == 0 {
        return fill_slice_len(general, c, SLICE_LEN, 2 * fill_grain(sms));
    }
    let short = fill_slice_len(general, c, SLICE_LEN, 3 * fill_grain(sms));
    let long = fill_slice_len(general, c, FILL_MAX_LEN, 3 * fill_grain(sms));
    if plan_cost_on(sms, c, general, mix, long) <= plan_cost_on(sms, c, general, mix, short) {
        long
    } else {
        short
    }
}

/// Checked without allocating, before any kernel can index a scalar or point range.
fn kernel_range(off: usize, n: usize, words: usize) -> Result<(), ProveError> {
    let end = off
        .checked_add(n)
        .ok_or_else(|| bad("MSM range overflows"))?;
    checked_words(end, words)?;
    Ok(())
}

fn checked_words(items: usize, words: usize) -> Result<usize, ProveError> {
    let len = items
        .checked_mul(words)
        .ok_or_else(|| bad("MSM allocation overflows"))?;
    // Kernel offsets and products are u32, including scalar limb offsets.
    if len > u32::MAX as usize
        || len
            .checked_mul(4)
            .filter(|b| *b <= isize::MAX as usize)
            .is_none()
    {
        return Err(bad("MSM allocation exceeds kernel indexing limits"));
    }
    Ok(len)
}

// Point kernels index typed points, not their u32 limbs. The record index must
// fit u32; a G2 allocation may contain more than u32::MAX words.
fn checked_point_words(points: usize, words: usize) -> Result<usize, ProveError> {
    if points > u32::MAX as usize {
        return Err(bad("MSM point slots exceed u32"));
    }
    let len = points
        .checked_mul(words)
        .ok_or_else(|| bad("MSM point allocation overflows"))?;
    allocation_words(len)?;
    Ok(len)
}

fn allocation_words(words: usize) -> Result<(), ProveError> {
    words
        .checked_mul(4)
        .filter(|b| *b <= isize::MAX as usize)
        .ok_or_else(|| bad("MSM allocation byte size overflows"))?;
    Ok(())
}

/// Public-shape planning, independent of device handles and allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    n: usize,
    scalar_off: usize,
    c: u32,
    n_windows: usize,
    n_buckets: usize,
    cap: usize,
    slice_len: usize,
    slices: usize,
    dummy_rows: usize,
    /// Longest fold group; see [`FOLD_LEN`].
    fold_len: usize,
    /// Entries at or above which a bucket merges in `msm_merge_wide_*` instead of
    /// `msm_merge_*`, 0 when no bucket can; see [`merge_wide_min_for`].
    merge_wide_min: usize,
    /// Blocks per window in the reduce; see [`reduce_groups_for`].
    reduce_groups: usize,
    /// Blocks of the ones scan, 0 under constant work; see [`ones_groups_for`].
    ones_groups: usize,
    /// Whether the digit pipeline keeps ones as digits, over [`Scalars::dense`] scalars;
    /// `ones_groups` is then 0.
    ones_in_buckets: bool,
}

impl Geometry {
    /// [`Self::with_shapes`] at the shipped shapes.
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(
        n: usize,
        scalar_off: usize,
        general: usize,
        c: u32,
        slice_len: usize,
        work: Work,
    ) -> Result<Self, ProveError> {
        Self::with_shapes(
            n,
            scalar_off,
            general,
            c,
            slice_len,
            work,
            Shapes::default(),
        )
    }

    fn with_shapes(
        n: usize,
        scalar_off: usize,
        general: usize,
        c: u32,
        slice_len: usize,
        work: Work,
        shapes: Shapes,
    ) -> Result<Self, ProveError> {
        if !(2..=MAX_WINDOW).contains(&c) || slice_len == 0 || slice_len > u32::MAX as usize {
            return Err(bad("invalid MSM window or slice width"));
        }
        // The low bit holds the sign; the remaining 31 bits hold the point index.
        if n > (1usize << 31) {
            return Err(bad("MSM point index exceeds packed 31-bit range"));
        }
        kernel_range(scalar_off, n, SCALAR_WORDS)?;
        let general = if work == Work::Constant { n } else { general };
        if general > n {
            return Err(bad("MSM general count exceeds scalar count"));
        }
        let cap = general.max(1);
        let n_windows = RECODE_BITS.div_ceil(c as usize);
        let n_buckets = 1usize << (c - 1);
        let g = Self {
            n,
            scalar_off,
            c,
            n_windows,
            n_buckets,
            cap,
            slice_len,
            slices: cap.div_ceil(slice_len),
            dummy_rows: if work == Work::Constant {
                DUMMY_ROWS
            } else {
                0
            },
            fold_len: fold_len(),
            merge_wide_min: merge_wide_min_for(general, slice_len, shapes.wide_span),
            reduce_groups: shapes.reduce_groups.map_or_else(
                || reduce_groups_on(shapes.sms, n_windows, n_buckets),
                |g| g.clamp(1, n_buckets),
            ),
            ones_groups: if work == Work::Constant {
                0
            } else {
                ones_groups_for(n)
            },
            ones_in_buckets: false,
        };
        checked_words(g.rows(), G2_WORDS)?;
        checked_words(
            g.n_windows
                .checked_mul(cap)
                .ok_or_else(|| bad("MSM entries overflow"))?,
            ENTRY_WORDS,
        )?;
        let slots = g
            .n_windows
            .checked_mul(g.slices)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| bad("MSM spill slots overflow"))?;
        checked_point_words(slots, G2_WORDS)?;
        checked_words(g.window_sums(), G2_WORDS)?;
        checked_words(g.slices, slice_len)?;
        for level in g.fold_levels() {
            checked_point_words(g.n_windows * level.groups as usize * 2, G2_WORDS)?;
            checked_words(level.groups as usize, level.len as usize)?;
        }
        Ok(g)
    }

    fn rows(&self) -> usize {
        self.n_windows * (self.n_buckets + self.dummy_rows)
    }

    /// Rows `msm_scan` can list for `msm_merge_wide_*`: a window's entries are at most
    /// `cap`, so at most `cap / merge_wide_min` of its rows reach the count.
    fn wide_rows(&self) -> usize {
        match self.merge_wide_min {
            0 => 0,
            m => self.n_windows * (self.cap / m),
        }
    }

    /// Words of the counts buffer: the histogram, then the number of rows `msm_scan`
    /// listed wide, then that list.
    fn count_words(&self) -> usize {
        self.rows() + 1 + self.wide_rows()
    }

    fn spill_slots(&self) -> usize {
        2 * self.n_windows * self.slices
    }

    /// Points the reduce writes: `reduce_groups` partials a window.
    fn window_sums(&self) -> usize {
        self.n_windows * self.reduce_groups
    }

    fn fold_levels(&self) -> impl Iterator<Item = FoldParams> {
        let mut slots = (self.dummy_rows != 0).then_some(2 * self.slices);
        let fold_len = self.fold_len;
        std::iter::from_fn(move || {
            let m = slots?;
            let len = fold_len.min(m);
            let groups = m.div_ceil(len);
            slots = (groups > 1).then_some(2 * groups);
            Some(FoldParams {
                slots: m as u32,
                groups: groups as u32,
                len: len as u32,
                last: (groups == 1) as u32,
            })
        })
    }
}

/// Mirrors the Metal fold's uint4, passed by value to CUDA.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FoldParams {
    slots: u32,
    groups: u32,
    len: u32,
    last: u32,
}

// SAFETY: repr(C), four u32 fields with no padding or invalid bit patterns.
unsafe impl DeviceRepr for FoldParams {}

fn forced_slice_len() -> Option<usize> {
    std::env::var("G16_CUDA_MSM_L")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
}

/// `G16_CUDA_MSM_POISON=1` fills every MSM scratch buffer with [`POISON`] bytes before
/// handing it out, so a kernel that reads a word nothing wrote reads a value no zeroed or
/// recycled buffer would supply. A test hook; it costs a memset per buffer.
fn poison() -> bool {
    std::env::var("G16_CUDA_MSM_POISON").as_deref() == Ok("1")
}

/// The byte [`poison`] fills with: `0xa5a5a5a5` limbs are no reduced field element, and
/// a row of them is no valid tag.
const POISON: u8 = 0xa5;

/// `G16_CUDA_MSM_LEGACY_ACC=1` swaps the segmented accumulation for the simple
/// one-thread-per-bucket kernel. Kept only so the load-imbalance claim at the top of
/// `kernels/msm.cu` can be reproduced on NVIDIA rather than taken on trust from an M2 Max.
fn legacy_accumulate() -> bool {
    std::env::var("G16_CUDA_MSM_LEGACY_ACC").as_deref() == Ok("1")
}

/// How many of a plan's jobs run in each group.
///
/// Every job of a plan pays its own accumulation, merge and reduce at the plan's width,
/// and a G2 job pays four to five times a G1 job's, so the width that suits a plan
/// follows from which jobs share it as well as from how many scalars it sorts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mix {
    pub(crate) g1: usize,
    pub(crate) g2: usize,
}

impl Mix {
    /// One G1 job: A under a live index, L and H.
    pub(crate) const G1: Self = Self { g1: 1, g2: 0 };

    pub(crate) fn of(groups: &[Group]) -> Self {
        let mut mix = Self::default();
        for group in groups {
            mix.add(*group);
        }
        mix
    }

    pub(crate) fn add(&mut self, group: Group) {
        match group {
            Group::G1 => self.g1 += 1,
            Group::G2 => self.g2 += 1,
        }
    }
}

/// What one job costs a plan, in microseconds on a Tesla T4; see [`window_size_for`].
struct JobCost {
    /// One point operation of a dependent chain, a thread waiting on its own last one.
    chain_us: f64,
    /// One entry of the segmented accumulation at full occupancy.
    entry_us: f64,
    /// One step of the segmented accumulation with this many blocks on an SM; see
    /// [`variable_slice_len`].
    step_us: fn(usize) -> f64,
    /// One bucket row's share of the clear and the merge.
    row_us: f64,
    /// One operation of one reduce thread, as throughput.
    reduce_us: f64,
    /// One reduce partial read back and added on the host.
    partial_us: f64,
}

const G1_COST: JobCost = JobCost {
    chain_us: 14.5,
    entry_us: 0.00217,
    step_us: g1_step_us,
    row_us: 0.0063,
    reduce_us: 0.00466,
    partial_us: 0.7,
};

const G2_COST: JobCost = JobCost {
    chain_us: 44.4,
    entry_us: 0.0111,
    step_us: g2_step_us,
    row_us: 0.0278,
    reduce_us: 0.0182,
    partial_us: 2.4,
};

/// A G1 step: flat to two blocks an SM, and each block past them adds.
fn g1_step_us(blocks: usize) -> f64 {
    match blocks {
        0 | 1 => 20.0,
        _ => 20.5 + 8.4 * (blocks - 2) as f64,
    }
}

/// A G2 step: each three blocks an SM run side by side, and one or two more run behind
/// them.
fn g2_step_us(blocks: usize) -> f64 {
    G2_STEP_FILL_US * (blocks / 3) as f64 + [0.0, 55.0, 88.0][blocks % 3]
}

const G2_STEP_FILL_US: f64 = 110.0;

/// One entry through count and scatter, microseconds, and what a scatter store adds per
/// square root of the window's buckets as the rows spread past the caches.
const DIGIT_US: f64 = 0.000195;
const SCATTER_US: f64 = 0.00000225;

/// Reduce threads a T4 keeps resident at once, 256 an SM; a grid past it runs its chain
/// again.
const RESIDENT_THREADS: usize = T4_SMS * 256;

/// The widest window [`window_size_for`] picks. `MAX_WINDOW` is what the kernels can
/// address; no plan measured faster at 16 than at 15, and it doubles the buckets.
const MODEL_MAX_WINDOW: u32 = 15;

/// Bits 192..=255 of the scalar field's modulus, which bound the top window's digits.
const MODULUS_TOP: u64 = 0x30644e72e131a029;

/// Modelled cost in microseconds of one plan over `m` general scalars at width `c`,
/// shared by `mix` jobs, at the slice length it runs at; see [`window_size_for`] for
/// the terms.
fn plan_cost_us(sms: usize, c: u32, m: usize, mix: Mix) -> f64 {
    plan_cost_on(sms, c, m, mix, slice_len_on(sms, m, c, mix, Work::Variable))
}

/// [`plan_cost_us`] at a given slice length, on a card of `sms` SMs: the fills and the
/// resident threads are the card's, every cost a step or an operation the T4's.
fn plan_cost_on(sms: usize, c: u32, m: usize, mix: Mix, slice_len: usize) -> f64 {
    let windows = RECODE_BITS.div_ceil(c as usize);
    let buckets = 1usize << (c - 1);
    let entries = (windows * m) as f64;

    // The reduce as the launch shapes it: `chain` operations a thread, on `threads`.
    // The ladder's doublings run beside its additions, which takes half of the `c - 1`
    // bits off the 14 a thread owed past its segment and the tree.
    let groups = reduce_groups_on(sms, windows, buckets);
    let block = buckets
        .div_ceil(groups)
        .next_power_of_two()
        .clamp(REDUCE_MIN_THREADS as usize, REDUCE_TG as usize);
    let chain = 2 * (buckets / (groups * block)).max(1) + block.trailing_zeros() as usize + 14
        - (c as usize - 1) / 2;
    let threads = windows * groups * block;
    let reduce_chain = (chain * threads.div_ceil(RESIDENT_THREADS * sms / T4_SMS)) as f64;

    // The merge's chain is its fattest bucket's. A scalar is below the modulus, so the
    // top window's digits stop at `top`: its buckets hold `m / top` entries each, and
    // the last two the carry reaches hold less.
    let top = MODULUS_TOP as f64 / (1u64 << ((windows - 1) * c as usize - 192)) as f64;
    let (m_f, last) = (m as f64, top.fract());
    let wide_min = (MERGE_WIDE_MIN_SPAN * slice_len) as f64;
    let (mut narrow, mut wide) = (0.0f64, 0.0f64);
    for count in [
        m_f / buckets as f64,
        m_f / top,
        m_f * (1.0 + last) / (2.0 * top),
        m_f * last / (2.0 * top),
    ] {
        if count < wide_min {
            narrow = narrow.max(count);
        } else {
            wide = wide.max(count);
        }
    }
    let slice = slice_len as f64;
    let mut merge_chain = 2.0 * (narrow / slice).ceil() + 3.0;
    if wide > 0.0 {
        merge_chain += 2.0 * wide / slice / MERGE_TG as f64 + 11.0;
    }

    // The accumulation: `slice_len` steps at what a step costs with this many blocks an
    // SM, and a G1 pass no less than its entries.
    let grains = (windows * m.max(1).div_ceil(slice_len)).div_ceil(fill_grain(sms));
    let rows = (windows * buckets.min(m)) as f64;
    let partials = (windows * groups) as f64;
    let mut us = (DIGIT_US + SCATTER_US * (buckets as f64).sqrt()) * entries;
    for (jobs, k, floor) in [(mix.g1, &G1_COST, true), (mix.g2, &G2_COST, false)] {
        let mut accumulate = slice * (k.step_us)(grains.max(1));
        if floor {
            accumulate = accumulate.max(k.entry_us * entries);
        }
        us += jobs as f64
            * (accumulate
                + k.chain_us * (merge_chain + reduce_chain)
                + k.row_us * rows
                + k.reduce_us * (threads * chain) as f64
                + k.partial_us * partials);
    }
    us
}

/// Window width for a plan of `m` general scalars shared by one G1 job; see
/// [`window_size_for`].
pub fn window_size(m: usize) -> u32 {
    window_size_for(m, Mix::G1)
}

/// Window width for a plan of `m` scalars that actually reach the buckets, shared by
/// `mix` jobs.
///
/// `m` is the general-scalar count, not the input length. That distinction matters
/// enormously: a 140k-long witness with 2k general scalars is a 2k problem, and sizing the
/// window for 140k would allocate 16384 buckets per window and spend half a million point
/// additions reducing buckets that 34k additions filled.
///
/// # The model
///
/// The width is the cheapest of 3..=[`MODEL_MAX_WINDOW`] under [`plan_cost_us`], which
/// prices a plan as its digit pipeline plus, for each job, with `W = ceil(255 / c)`
/// windows of `B = 2^(c-1)` buckets:
///
/// * the accumulation, its slice's steps at what a step costs with the pass's blocks
///   an SM ([`variable_slice_len`], which picks the slice by this same price), and for
///   a G1 job no less than `entry_us * W * m`;
/// * the merge's chain, the walk of its fattest bucket: two operations a slice below
///   [`MERGE_WIDE_MIN_SPAN`] slices and one block's strided pass above it. The fattest
///   buckets are the top window's, whose digits the modulus stops at 3 for c = 9 and 12
///   for c = 10, and the bucket the carry half fills is the one that falls below the
///   wide threshold: at c = 10 it walks 30 slices serially at 42,846 general scalars
///   (3.1 ms in G2, measured) and merges wide at 45,393 (0.8 ms);
/// * the reduce, a chain of `2 * buckets a thread + log2(block) + 14 - (c - 1) / 2`
///   operations that runs once per [`RESIDENT_THREADS`] of its grid (c = 11 launches
///   12,288 threads and read 1.35 ms a G1 job where c = 10's 6,656 read 0.75 on the
///   same chain, under the reduce that owed the whole 14), plus `reduce_us` per thread
///   operation;
/// * `row_us * W * B` for the clear and the merge's pass over the rows, and
///   `partial_us` per reduce partial the host adds.
///
/// The Metal twin's model has the same shape with an M2 Max's constants. These are a
/// T4's: a least-squares fit of the per-phase device times of the plans of eleven
/// circuits, every plan of a proof forced to each width in 4..=16, 5 to 7 warm proofs a
/// width, every proof verified. The chain constants land at 14.5 and 44.4 us an
/// operation (a 64-addition slice alone reads 1.25 and 3.8 ms) and the entry constants
/// at 2.17 and 11.1 ns, against the probe's 1.98 ns G1 and 6.01 ns G2 mixed addition.
/// Plan time in ms at each width, the pick starred:
///
/// ```text
///   plan (general, jobs)        c=5     c=8     c=9    c=10    c=13    c=15
///   js_1x1_d8 B (2,118, G2+G1)  8.26*   8.74   10.14   10.30   16.89   35.55
///   js_2x2_d32 B (11,571)      11.71   11.04*  11.71   11.72   18.54   35.81
///   js_2x2_d32 H (32,768, G1)   6.23    3.54*   3.26    3.93    4.19    7.71
///   railgun-13x01 B (42,846)   44.76   27.82   23.74*  26.93   28.60   46.24
///   js_8x8_d32 B (45,393)      42.89   27.03   23.08   23.86*  28.06   44.70
///   sha256 H (65,536, G1)      10.05    6.69    6.20    6.27*   6.54   10.25
///   js_8x8_d32 A (68,777, G1)  12.32    7.27    7.18    6.78*   8.50   10.42
///   js_16x16_d32 B (90,489)    72.28   47.79   41.03   41.43*  42.33   58.84
///   js_8x8_d32 H (131,072)     21.32   13.97   12.76   11.40*  10.94   13.81
///   js_16x16_d32 A (137,105)   20.12   14.66   14.93   12.52*  13.08   14.79
///   js_16x16_d32 H (262,144)   34.19   29.04   25.30   23.45   19.54*  20.98
///   anon-aadhaar H (2^21)     280.86  191.66  196.79  179.40  145.25  130.64*
/// ```
///
/// The pick was the measured best or within 0.5 ms of it on every plan above 5,000
/// general scalars but js_8x8_d32's B (0.8) and anon-aadhaar's witness plans, whose
/// ones pass over 489k to 1.1M positions moves more between runs than between widths.
///
/// That table is the sweep's, every slice at 64 and the reduce a ladder longer, so a
/// small plan reads its slice's chain at every width (a 64-addition slice alone read
/// 1.25 and 3.8 ms) and a G2 pass reads whichever side of a thread step its width put
/// it (a plan of 18,172 read 6.3 ms to 9,088 threads and 9.2 from 10,508). The slice
/// now follows the plan, the accumulation term prices it, and the picks moved where
/// the widths re-measured under it did: js_1x1_d8's four plans take 8, 8.1 ms of MSM
/// against 10.8 at 5 with the same slices and 13.5 before them, and a G1 plan of
/// 131,072 to 140,000 takes 13 (js_16x16_d32's A reads 11.8 ms at 13 and 12.2 at 10).
/// What the model does not see: a witness plan's scalars are not all full width, so
/// its top window holds fewer entries than `m` says. Below about a thousand general
/// scalars every width reads the same to within the run's noise.
///
/// # What it replaced
///
/// A cap at 8 below 2^17 general scalars and 13 from there, set by sweeps that forced
/// one width on every plan of a proof before A and B were sorted apart over the key's
/// live index. js_16x16_d32's B plan, 90,489 general scalars under that threshold, ran
/// its G2 job at 32 windows of 128 buckets where 26 of 512 is 6.4 ms faster, and
/// anon-aadhaar's H ran at 13 where 15 is 14.6 ms faster.
///
/// Override with `G16_CUDA_MSM_C` to sweep it.
pub(crate) fn window_size_for(m: usize, mix: Mix) -> u32 {
    window_size_on(T4_SMS, m, mix)
}

/// [`window_size_for`] on a card of `sms` SMs.
fn window_size_on(sms: usize, m: usize, mix: Mix) -> u32 {
    if let Ok(v) = std::env::var("G16_CUDA_MSM_C") {
        if let Ok(c) = v.parse::<u32>() {
            return c.clamp(2, MAX_WINDOW);
        }
    }
    let mut best = (3, plan_cost_us(sms, 3, m, mix));
    for c in 4..=MODEL_MAX_WINDOW {
        let us = plan_cost_us(sms, c, m, mix);
        if us < best.1 {
            best = (c, us);
        }
    }
    best.0
}

/// The width a plan actually runs at: [`CudaMsm::with_window`] when set, else the
/// model's (and its `G16_CUDA_MSM_C` override) for `general` scalars shared by `mix`
/// jobs. A constant-work plan's width follows from its length alone.
#[cfg_attr(not(test), allow(dead_code))]
fn pick_window(forced: Option<u32>, general: usize, mix: Mix, work: Work) -> u32 {
    pick_window_on(T4_SMS, forced, general, mix, work)
}

/// [`pick_window`] on a card of `sms` SMs.
fn pick_window_on(sms: usize, forced: Option<u32>, general: usize, mix: Mix, work: Work) -> u32 {
    forced.unwrap_or_else(|| match work {
        Work::Variable => window_size_on(sms, general, mix),
        Work::Constant => constant_window_size(general),
    })
}

/// Bits below `log2(n)` a constant-work plan's window sits; see [`constant_window_size`].
const CONSTANT_WINDOW_OFFSET: u32 = 4;

/// Window width of a constant-work plan over `n` scalars: `floor(log2(n)) - 4`, clamped
/// to 3..=16.
///
/// A constant-work entry costs a complete addition and a store in every window whatever
/// its digit, and its fold follows the slices, not the buckets, so neither the fat top
/// buckets nor the accumulation floor that [`window_size_for`] prices apply: fewer
/// windows is fewer entries, paid for in clear and reduce per bucket. `G16_CUDA_MSM_C`
/// forces a width as for variable work; `G16_CUDA_MSM_CW` moves the offset.
///
/// Swept on a Tesla T4, warm `snarkrs bench --constant-work`, 2 rounds, prove ms at
/// offsets 4 / 5 / 6, against the variable-work pick of the day in the same session: sha256
/// 61.6-61.8 / 61.7-61.8 / 69.3-69.5 (74.6), keccak256 208.5-209.0 / 215.0-215.3 /
/// 214.0-215.5 (232), rsa2048 241.8-242.0 / 259.2-260.2 / 260.7-261.1 (240),
/// anon-aadhaar 839.6-839.7 / 842.9-847.0 / 875.8-877.7 (871). Forcing one width on
/// every plan before the key's live index read 91.8 ms at c = 10 on sha256 against
/// 108.6 at its pick of 8, and 1168 on anon-aadhaar at 15 against 1294 at 13.
fn constant_window_size(n: usize) -> u32 {
    if let Ok(v) = std::env::var("G16_CUDA_MSM_C") {
        if let Ok(c) = v.parse::<u32>() {
            return c.clamp(2, MAX_WINDOW);
        }
    }
    let offset = std::env::var("G16_CUDA_MSM_CW")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(CONSTANT_WINDOW_OFFSET);
    let log = usize::BITS - 1 - n.max(1).leading_zeros();
    log.saturating_sub(offset).clamp(3, MAX_WINDOW)
}

/// Blocks in the ones kernel: `ONES_SPT` scalars a thread, at most 256 blocks.
///
/// The scan is a *dependent* chain, a thread waiting on its own previous mixed addition,
/// so the old 64 scalars a thread, capped at 64 blocks, launched 64 blocks of 64 threads
/// at 2^18, one or two a SM on a T4, and the ones scans were latency-bound. The Metal
/// twin found the same and moved to 8 and 256. Swept on a Tesla T4 with
/// `G16_CUDA_MSM_ONES_SPT` at 4, 8, 16, 32 and 64, then 16 and 32 against the old shape,
/// warm, 4 interleaved rounds x 10 reps, round medians in ms (old / 16 / 32): sha256
/// 17.7-18.0 / 14.3-14.6 / 15.6-15.8, rsa2048 65.6-65.9 / 62.5-63.1 / 62.1-62.4,
/// keccak256 52.6-52.8 / 52.4-52.7 / 51.4-51.5, anon-aadhaar 412.6-417.2 / 407.8-410.1 /
/// 407.5-409.4, railgun-01x01 23.3-23.4 / 22.8-22.9 / 22.9; tornado and railgun-13x01
/// flat at both. 32 is the one no circuit reads slower at. The host adds the at most 256
/// partials, a few hundred additions.
fn ones_groups_for(n: usize) -> usize {
    let spt = std::env::var("G16_CUDA_MSM_ONES_SPT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(ONES_SPT);
    n.div_ceil(REDUCE_TG as usize * spt).clamp(1, 256)
}

/// Scalars a thread of the ones kernel scans; see [`ones_groups_for`].
const ONES_SPT: usize = 32;

/// Blocks per window in the reduce, the Metal twin's rule (`reduce_groups_for` in
/// crates/metal/src/msm/window.rs): groups double until the grid reaches
/// [`REDUCE_TARGET_THREADS`], floored so every thread keeps at least two buckets a group.
///
/// At c = 8 a window is 128 buckets, which the floor leaves at one group: a thread then
/// owns two buckets, and halving that into one a lane saves two additions while every
/// block still owes its tree and ladder; the T4 measured that split flat under the
/// reduce that multiplied on every lane (TASKS.local.md, OPT-07). The rule bites from
/// c = 9 up, where one block a window leaves most of the card idle on a dependent
/// chain. More groups, 16 and 32 a window where the rule gives 4 at c = 10 and 8 at
/// c = 13, read slower under the ladder as under the multiply: a 2^18 proof's five
/// reduces 4.8 ms at the rule's, 11.5 at 16 and 23.5 at 32, the host adding the
/// partials in 1.4, 2.9 and 5.0. Override with `G16_CUDA_MSM_RG` to sweep it.
const REDUCE_TARGET_THREADS: usize = 8192;

#[cfg_attr(not(test), allow(dead_code))]
fn reduce_groups_for(n_windows: usize, n_buckets: usize) -> usize {
    reduce_groups_on(T4_SMS, n_windows, n_buckets)
}

/// [`reduce_groups_for`] on a card of `sms` SMs, the thread target scaled to it.
fn reduce_groups_on(sms: usize, n_windows: usize, n_buckets: usize) -> usize {
    let mut g = 1;
    while n_buckets / (2 * g) >= 2 * REDUCE_TG as usize
        && n_windows * g * (REDUCE_TG as usize) < REDUCE_TARGET_THREADS * sms / T4_SMS
    {
        g *= 2;
    }
    g
}

/// Threads a reduce block runs: one per bucket of its chunk, rounded up to a power of two,
/// at least [`REDUCE_MIN_THREADS`] and at most [`REDUCE_TG`].
///
/// Every thread of the block takes part in the closing tree, `log2(threads)` levels of
/// serial additions, whether or not its segment held a bucket. At c = 3 a window is four
/// buckets, and 64 threads paid six levels for them where eight pay three. A function of
/// `c` and the reduce groups alone, so the same for every witness.
fn reduce_threads(g: &Geometry) -> u32 {
    let chunk = g.n_buckets.div_ceil(g.reduce_groups.max(1));
    (chunk.next_power_of_two() as u32).clamp(REDUCE_MIN_THREADS, REDUCE_TG)
}

/// The smallest block `msm_reduce_*` runs: its closing ladder seats two adding threads
/// and `log2(threads) + 1` doubling ones, which four threads cannot.
const REDUCE_MIN_THREADS: u32 = 8;

/// Which MSMs a batch of [`CudaMsm::msms_resident`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resident {
    /// A, B in G2 and B in G1 over one run of the witness, sharing a plan.
    Witness,
    /// L over one run of the private witness.
    L,
    /// H over one run of `H`.
    H,
}

/// The batches [`CudaMsm::msms_resident`] runs, in order, as the MSMs and the run of points
/// (offset into the bases, length) each covers.
pub(crate) fn resident_schedule(
    n_vars: usize,
    l_len: usize,
    h_len: usize,
    chunk: usize,
) -> Result<Vec<(Resident, usize, usize)>, ProveError> {
    if chunk == 0 {
        return Err(bad("an MSM run of zero points"));
    }
    let mut out = Vec::new();
    for (stage, len) in [
        (Resident::Witness, n_vars),
        (Resident::L, l_len),
        (Resident::H, h_len),
    ] {
        out.extend(
            (0..len)
                .step_by(chunk)
                .map(|off| (stage, off, chunk.min(len - off))),
        );
    }
    Ok(out)
}

/// The words each buffer of one batch allocates, in no particular order: `groups[i]` is
/// job `i`'s group, and the jobs share one plan over `n` scalars, every one of them
/// general. Mirrors `Plan::new` and `Outputs::new`, so a reservation sized from it is
/// what the batch draws.
pub(crate) fn batch_words(
    n: usize,
    groups: &[Group],
    window: Option<u32>,
    work: Work,
    sms: usize,
) -> Result<Vec<usize>, ProveError> {
    let mix = Mix::of(groups);
    let c = pick_window_on(sms, window, n, mix, work);
    let shapes = Shapes {
        sms,
        ..Shapes::default()
    };
    let g = Geometry::with_shapes(n, 0, n, c, slice_len_on(sms, n, c, mix, work), work, shapes)?;
    let mut words = plan_words(&g)?.to_vec();
    for group in groups {
        words.extend(output_words(&g, group.words())?);
    }
    Ok(words)
}

/// The words `Plan::new` allocates for `g`: counts, cursors, entries.
fn plan_words(g: &Geometry) -> Result<[usize; 3], ProveError> {
    Ok([
        g.count_words(),
        g.rows(),
        checked_words(g.n_windows * g.cap, ENTRY_WORDS)?,
    ])
}

/// The words `Outputs::new` allocates for one job of `pw`-word points on a plan of `g`.
fn output_words(g: &Geometry, pw: usize) -> Result<Vec<usize>, ProveError> {
    let mut words = Vec::new();
    for level in g.fold_levels() {
        let slots = 2 * g.n_windows * level.groups as usize;
        words.extend([checked_point_words(slots, pw)?, slots]);
    }
    words.extend([
        g.rows() * pw,
        checked_point_words(g.spill_slots(), pw)?,
        g.spill_slots(),
        g.window_sums() * pw,
    ]);
    if g.ones_groups != 0 {
        words.push(g.ones_groups * pw);
    }
    Ok(words)
}

/// Free device memory an MSM batch leaves alone: the stream-ordered pool's rounding, which
/// on a T4 took at most 12.7 MiB past the plan at 2^16 to 2^22, cold or warm, in 32 MiB steps.
const VRAM_HEADROOM: u64 = 64 << 20;

/// `G16_CUDA_VRAM_RESERVE`, extra bytes each memory plan leaves free.
pub(crate) fn env_vram_reserve() -> Result<u64, ProveError> {
    parse_vram_reserve(std::env::var_os("G16_CUDA_VRAM_RESERVE").as_deref())
}

fn parse_vram_reserve(value: Option<&std::ffi::OsStr>) -> Result<u64, ProveError> {
    match value {
        None => Ok(0),
        Some(v) => v
            .to_str()
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| bad(format!("G16_CUDA_VRAM_RESERVE={v:?} is not a byte count"))),
    }
}

fn budget_bytes(free: u64, limit: Option<u64>, reserve: u64) -> u64 {
    let budget = free.saturating_sub(VRAM_HEADROOM).saturating_sub(reserve);
    limit.map_or(budget, |l| l.min(budget))
}

/// Bytes an allocation may take now: the free device memory and what the pool holds idle,
/// less [`VRAM_HEADROOM`] and `G16_CUDA_VRAM_RESERVE`, capped by `limit`. Preparation,
/// stage scratch and MSMs ask here.
pub(crate) fn device_budget(
    ctx: &CudaContext,
    stream: &CudaStream,
    limit: Option<u64>,
) -> Result<u64, ProveError> {
    let reserve = env_vram_reserve()?;
    // A dropped buffer is a `cuMemFreeAsync`, which the pool counts idle only once the
    // stream reaches it; without a synchronize the last batch's scratch still reads as in
    // use.
    stream
        .synchronize()
        .map_err(|e| drv("synchronize before the memory query", e))?;
    let (free, total) = ctx
        .mem_get_info()
        .map_err(|e| drv("query device memory", e))?;
    // What the pool holds idle is not free to the driver's count, and is to an allocation
    // here: the last proof's scratch, which the next one is about to take again.
    let (reserved, used) = pool_bytes(ctx).map_err(|e| drv("query the memory pool", e))?;
    let idle = reserved.saturating_sub(used);
    let budget = budget_bytes((free as u64).saturating_add(idle), limit, reserve);
    if memory_trace_enabled() {
        eprintln!(
            "cuda memory budget: free {free}, pool idle {idle}, total {total}, reserve {reserve}, limit {limit:?}, available {budget} bytes"
        );
    }
    Ok(budget)
}

/// Shortest run [`CudaMsm::fit_runs`] cuts an MSM into before it refuses. A run of 2^10
/// points needs a few megabytes of scratch, so a budget below it is a device with nothing
/// free rather than a key too large.
pub(crate) const MIN_RUN: usize = 1 << 10;

/// The bytes buffers of `words` take, each at least the one word `alloc_words` asks for.
fn vram_bytes(words: &[usize]) -> u64 {
    words.iter().map(|w| (*w.max(&1) as u64) * 4).sum()
}

/// The refusal of a batch that does not fit, before anything is allocated. A
/// [`ProveError::DeviceMemory`] rather than a fault: nothing ran, the same key may fit when
/// another process lets go of the card, and the CPU proves it either way.
pub(crate) fn too_big(need: u64, budget: u64, what: &str) -> ProveError {
    ProveError::DeviceMemory {
        backend: crate::context::BACKEND,
        reason: format!(
            "{what} needs {need} bytes of device memory and {budget} are available to it"
        ),
    }
}

/// The longest run, `cap` or `cap` halved until it is, whose largest batch `need` says fits
/// in `budget`; `None` when even a run of [`MIN_RUN`] does not.
fn fit_run(
    cap: usize,
    budget: u64,
    need: impl Fn(usize) -> Result<u64, ProveError>,
) -> Result<Result<usize, u64>, ProveError> {
    let mut run = cap.max(1);
    loop {
        let bytes = need(run)?;
        if bytes <= budget {
            return Ok(Ok(run));
        }
        if run <= MIN_RUN {
            return Ok(Err(bytes));
        }
        run = (run / 2).max(MIN_RUN);
    }
}

/// What [`CudaMsm::with_arena`] must reserve for every batch of [`resident_schedule`] to be
/// served from it: each batch's buffers sorted largest first, then the largest at each
/// rank across batches. Any one batch then fits rank for rank, which is what the arena's
/// smallest-fit draw needs. Sized per batch rather than for the largest run alone, because
/// a short run can pick a narrower window, more windows and so a larger entry array.
pub(crate) fn resident_scratch(
    n_vars: usize,
    l_len: usize,
    h_len: usize,
    chunk: usize,
    window: Option<u32>,
    sms: usize,
) -> Result<Vec<usize>, ProveError> {
    let mut envelope: Vec<usize> = Vec::new();
    for (stage, _, n) in resident_schedule(n_vars, l_len, h_len, chunk)? {
        let groups: &[Group] = match stage {
            Resident::Witness => &[Group::G1, Group::G2, Group::G1],
            Resident::L | Resident::H => &[Group::G1],
        };
        let mut words = batch_words(n, groups, window, Work::Variable, sms)?;
        words.sort_unstable_by(|a, b| b.cmp(a));
        if words.len() > envelope.len() {
            envelope.resize(words.len(), 0);
        }
        for (e, w) in envelope.iter_mut().zip(words) {
            *e = (*e).max(w);
        }
    }
    Ok(envelope)
}

/// Slices a bucket's run has to span, by its own count, for its merge to move to
/// `msm_merge_wide_*`, one block per bucket instead of one thread.
///
/// `msm_merge_*` walks a bucket's slice range serially, so a bucket whose run spans
/// dozens of slices holds the whole merge launch open in a single lane while the rest of
/// the machine waits. The Metal twin meets that only in its top window, at widths up to
/// 15 bits, and points its wide kernel at a row range picked from the expected span;
/// here [`window_size`] ran at 8 below 2^17 general scalars and at 13 above, so at
/// 2^16 every bucket of a uniformly filled window spanned 8 slices and the merge was a
/// large stage of the MSM, and at 13 the top window's 128 live buckets are the fat ones.
/// The wide kernel strides the range across [`MERGE_TG`] threads and folds a tree.
///
/// What is fat, MEASURED on a Tesla T4 (g4dn.xlarge). `variable_work_phase_timings`
/// puts a fifth of its scalars at -1, which lands 52k of 2^18 entries in one bucket a
/// window, a run of 820 slices; one thread a bucket read that merge at 23.2 ms in G1
/// and 71.0 in G2, one block a bucket on every row 3.9 and 12.5. A uniformly filled row
/// is not fat: at 2^18 it spans 32 slices, and whole proofs with every such row wide
/// lost. Warm `snarkrs bench` against main, 2 rounds x 6, prove ms at a per-row span of
/// 4 / 16 / 32 against base: sha256 (H at 2^16) 17.7 / 15.5 / 15.7 against 15.7,
/// keccak256 (2^18) 52.2 / 52.3 / 51.3 against 50.3, rsa2048 (2^18) 62.5 / 63.5 / 62.6
/// against 61.2, railgun-01x01 24.1 / 22.8 / 22.8 against 22.8, tornado 32.1 / 31.2 /
/// 31.0 against 31.3, anon-aadhaar (2^21) 369.8 / 368.5 / 370.8 against 396.6. At 64 /
/// 128 / 256: sha256 15.6 / 15.6 / 15.6, keccak256 48.6 / 49.6 / 49.8, rsa2048 59.3 /
/// 60.9 / 60.7, railgun 22.7 / 22.8 / 22.6, tornado 31.1 / 31.1 / 30.9, anon-aadhaar
/// 370.4 / 383.0 / 379.0 (round 1; round 2 within 0.5). 64 is the span no circuit
/// reads slower at and the two 2^18 circuits and anon-aadhaar read faster at; what
/// goes wide there is anon-aadhaar's H rows (16k entries) and the witness rows that a
/// value shared by thousands of signals fills. The split is per row, by the row's own
/// count in `counts`, which both kernels read: at or above `MERGE_WIDE_MIN_SPAN *
/// slice_len` entries a row merges wide, below it narrow, so a plan mixing both kinds
/// pays each kernel only for its own rows. A whole-plan range picked from the expected
/// span, the twin's shape, lost 1.2 to 2 ms on every mid circuit at span 4 for the
/// same reason.
///
/// That sweep ran every plan at c = 8, where a uniformly filled 2^18 row spans exactly
/// 32 slices and span 32 sent every H row wide. Those plans then moved to c = 13
/// ([`window_size`]), where a uniform row is one slice and the fat rows are the top
/// window's 128 live buckets, 32 slices at 2^18, which span 64 left to the narrow
/// kernel: `variable_work_phase_timings` at c = 13, 2^18 dense, read the merge at
/// 2.9 ms G1 / 7.0 G2 at span 64 and 1.9 / 4.2 at span 32 (16 the same), the mixed set
/// flat. Warm `snarkrs bench`, 2 rounds x 6, span 64 -> 32, prove ms: keccak256 42.9 /
/// 42.6 -> 41.5 / 41.5, rsa2048 53.7 / 53.6 -> 52.4 / 52.8, anon-aadhaar 313.2 / 313.8
/// -> 312.9 / 313.7, the four smaller circuits and every constant-work circuit within
/// 0.3. Below 2^17 general scalars the plans stayed at c = 8 with rows of at most 8
/// slices at 2^16, which neither span reaches; [`window_size_for`] prices the span it
/// leaves at each width since. Override with `G16_CUDA_MSM_WIDE`; 0
/// disables the wide path.
const MERGE_WIDE_MIN_SPAN: usize = 32;

/// Entries at or above which a bucket merges wide, or 0 when no bucket of the plan can
/// reach that count, which is when the host skips the wide launch altogether.
fn merge_wide_min_for(general: usize, slice_len: usize, wide_span: usize) -> usize {
    let min = wide_span.saturating_mul(slice_len);
    if wide_span > 0 && general >= min {
        min
    } else {
        0
    }
}

/// The launch shapes a [`CudaMsm`] plans with, read once from the environment and
/// overridable per object so a test can hold two in one process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shapes {
    /// [`merge_wide_min_for`]'s span; 0 disables the wide merge.
    wide_span: usize,
    /// `Some` forces every plan's `reduce_groups`; `None` leaves it to [`reduce_groups_for`].
    reduce_groups: Option<usize>,
    /// Bucket rows one scatter launch may cover; see [`scatter_rows_for`].
    scatter_rows: usize,
    /// The card's SMs, which the fills and thread targets scale by; see [`T4_SMS`].
    sms: usize,
}

impl Default for Shapes {
    /// The shipped shapes on a card with [`L2_BYTES_ASSUMED`] of L2.
    fn default() -> Self {
        Self {
            wide_span: MERGE_WIDE_MIN_SPAN,
            reduce_groups: None,
            scatter_rows: scatter_rows_for(L2_BYTES_ASSUMED),
            sms: T4_SMS,
        }
    }
}

impl Shapes {
    /// `G16_CUDA_MSM_WIDE`, `G16_CUDA_MSM_RG` and `G16_CUDA_MSM_SCATTER_SPLIT`, each
    /// falling back to the shipped shape; the scatter split's shipped shape follows the
    /// device's L2 size, the fills its `sms`.
    fn from_env(l2_bytes: usize, sms: usize) -> Self {
        let num = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        };
        Self {
            wide_span: num("G16_CUDA_MSM_WIDE").unwrap_or(MERGE_WIDE_MIN_SPAN),
            reduce_groups: num("G16_CUDA_MSM_RG").filter(|g| *g > 0),
            scatter_rows: match num("G16_CUDA_MSM_SCATTER_SPLIT") {
                Some(0) => usize::MAX,
                Some(rows) => rows,
                None => scatter_rows_for(l2_bytes),
            },
            sms: sms.max(1),
        }
    }
}

/// Bucket rows one `msm_scatter` launch covers on a card with `l2_bytes` of L2: the
/// rows whose run tails fit half of it, at one [`L2_LINE_BYTES`] line each.
///
/// Every scatter store lands on the line holding its run's tail, so a launch keeps one
/// line per row of the windows it covers live; past the L2 those partial lines are
/// written back and refetched under the stores. MEASURED on a Tesla T4 (4 MB L2) by
/// `variable_work_phase_timings` at 2^18 dense scalars, the whole digit pipeline:
/// 1.9 ms at c = 8 through 10 (at most 7,936 rows), 3.3 at c = 11 (24,576 rows), 4.8
/// at c = 12 (45,056), 5.8 at c = 13 (81,920 rows, 10 MB of tails). The Metal twin
/// splits at a fixed `SCATTER_SPLIT_ROWS` into halves; here the launches are as many
/// as it takes for each to fit, since the second and later ones only re-read the
/// scalars, 8 MB at 2^18 against a 320 GB/s bus. Override with
/// `G16_CUDA_MSM_SCATTER_SPLIT` (rows a launch; 0 keeps every plan in one launch).
fn scatter_rows_for(l2_bytes: usize) -> usize {
    (l2_bytes / 2 / L2_LINE_BYTES).max(1)
}

/// Windows one scatter launch covers: as many as keep its rows at or under
/// `scatter_rows`, at least one, at most all of them.
fn scatter_windows(scatter_rows: usize, rows_per_window: usize, n_windows: usize) -> usize {
    (scatter_rows / rows_per_window.max(1)).clamp(1, n_windows.max(1))
}

/// What [`Shapes::default`] sizes the scatter split for: the T4's L2, the card the
/// split was measured on. A live object reads the real attribute.
const L2_BYTES_ASSUMED: usize = 4 << 20;

/// An L2 line on every NVIDIA card since Fermi.
const L2_LINE_BYTES: usize = 128;

// ---------------------------------------------------------------------------
// Device-side structs
// ---------------------------------------------------------------------------

/// The [`Live`] positions of a key's A query and of its B queries, a position live in B
/// when its base is not at infinity in either group (snarkjs puts both at infinity
/// together). `None` when nothing is at infinity, or for B when the two lengths differ,
/// which `with_bases`' shape check refuses anyway.
fn key_live(pk: &ProvingKey) -> (Option<Vec<u32>>, Option<Vec<u32>>) {
    let a = live_positions(pk.a_query.iter().map(|p| p.infinity));
    let b = (pk.b_g1_query.len() == pk.b_g2_query.len())
        .then(|| {
            live_positions(
                pk.b_g1_query
                    .iter()
                    .zip(&pk.b_g2_query)
                    .map(|(p, q)| p.infinity && q.infinity),
            )
        })
        .flatten();
    (a, b)
}

/// Mirrors `struct MsmParams` in `kernels/msm.cu`: thirteen `u32`, 52 bytes, no padding on
/// either side.
///
/// Passed **by value**. The driver copies these 52 bytes into the kernel's parameter space
/// verbatim, so the Rust layout has to match byte for byte; a field inserted on one side
/// only is read as some other field's value, not as a type error.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct MsmParams {
    n: u32,
    c: u32,
    n_windows: u32,
    n_buckets: u32,
    cap: u32,
    scalar_off: u32,
    base_off: u32,
    ones_groups: u32,
    slice_len: u32,
    slices: u32,
    dummy_rows: u32,
    merge_wide_min: u32,
    reduce_groups: u32,
}

// SAFETY: `DeviceRepr` marks a type that may be handed to a kernel as a by-value argument.
// `MsmParams` is `repr(C)`, is thirteen `u32` with no padding and no invalid bit patterns, and
// its size is asserted below to be the 52 bytes the kernel's parameter slot expects.
unsafe impl DeviceRepr for MsmParams {}

/// Mirrors `struct MsmEntry` in `kernels/msm.cu`, which is MSL's `uint2` in the twin. The
/// host never reads or writes one; this exists so the entry array is sized from the
/// kernel's own record layout rather than from a hardcoded 8.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct MsmEntry {
    row: u32,
    point_and_sign: u32,
}

/// A G1 point in extended Jacobian coordinates, as the kernels write it: 128 bytes,
/// `x`, `y`, `zz`, `zzz`, with `x/zz` and `y/zzz` the affine coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PackedXyzzG1 {
    pub x: PackedFq,
    pub y: PackedFq,
    pub zz: PackedFq,
    pub zzz: PackedFq,
}

/// The G2 twin, 256 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PackedXyzzG2 {
    pub x: PackedFq2,
    pub y: PackedFq2,
    pub zz: PackedFq2,
    pub zzz: PackedFq2,
}

const _: () = {
    assert!(core::mem::size_of::<MsmParams>() == 52);
    assert!(core::mem::size_of::<FoldParams>() == 16);
    assert!(core::mem::size_of::<MsmEntry>() == 8);
    assert!(core::mem::size_of::<PackedXyzzG1>() == 128);
    assert!(core::mem::size_of::<PackedXyzzG2>() == 256);
};

// SAFETY: both are `repr(C)` aggregates of `PackedFq`, itself eight `u32` with no padding
// and every bit pattern valid, so each is a whole number of `u32` and any word sequence off
// the device is a legal value.
unsafe impl Packed for PackedXyzzG1 {}
unsafe impl Packed for PackedXyzzG2 {}

/// XYZZ to arkworks' Jacobian, with no field inversion.
///
/// XYZZ carries the invariant `ZZ^3 = ZZZ^2`, so setting the Jacobian `Z = ZZZ` gives
/// `Z^2 = ZZ^3` and the point `(X * ZZ^2, Y * ZZ^3, ZZZ)` has `x = X*ZZ^2 / ZZ^3 = X/ZZ`
/// and `y = Y*ZZ^3 / ZZZ^3 = Y/ZZZ`, which is exactly the XYZZ point. Three
/// multiplications, versus two inversions if this went through affine, and there are
/// hundreds of these per proof.
// `&self` rather than `self`, against clippy's `wrong_self_convention`, for two reasons:
// these are 128 and 256 byte values, so a reference is what you want at the call site
// anyway, and the Metal twin declares the identical signature, which keeps the two files a
// readable diff.
#[allow(clippy::wrong_self_convention)]
impl PackedXyzzG1 {
    pub fn to_projective(&self) -> G1Projective {
        let zz = self.zz.to_fq();
        if zz.is_zero() {
            return G1Projective::zero();
        }
        let x = self.x.to_fq();
        let y = self.y.to_fq();
        let zzz = self.zzz.to_fq();
        let zz2 = zz * zz;
        G1Projective::new_unchecked(x * zz2, y * zz2 * zz, zzz)
    }
}

#[allow(clippy::wrong_self_convention)]
impl PackedXyzzG2 {
    pub fn to_projective(&self) -> G2Projective {
        let zz = self.zz.to_fq2();
        if zz.is_zero() {
            return G2Projective::zero();
        }
        let x = self.x.to_fq2();
        let y = self.y.to_fq2();
        let zzz = self.zzz.to_fq2();
        let zz2 = zz * zz;
        G2Projective::new_unchecked(x * zz2, y * zz2 * zz, zzz)
    }
}

const G1_WORDS: usize = core::mem::size_of::<PackedXyzzG1>() / 4;
const G2_WORDS: usize = core::mem::size_of::<PackedXyzzG2>() / 4;
const ENTRY_WORDS: usize = core::mem::size_of::<MsmEntry>() / 4;
const SCALAR_WORDS: usize = core::mem::size_of::<PackedScalar>() / 4;

/// [`scalar_prefix`] and, from the same pass, the ascending positions whose scalar is 1:
/// the list a job's ones pass gathers its bases through instead of scanning every scalar.
pub(crate) fn scalar_classes(scalars: &[Fr], work: Work) -> Option<(Vec<u32>, Vec<u32>)> {
    if work == Work::Constant {
        return None;
    }
    let mut prefix = Vec::with_capacity(scalars.len() + 1);
    let mut ones = Vec::new();
    let mut general = 0;
    prefix.push(0);
    for (i, s) in scalars.iter().enumerate() {
        if s.is_one() {
            ones.push(i as u32);
        } else if !s.is_zero() {
            general += 1;
        }
        prefix.push(general);
    }
    Some((prefix, ones))
}

pub(crate) fn scalar_prefix(scalars: &[Fr], work: Work) -> Option<Vec<u32>> {
    if work == Work::Constant {
        return None;
    }
    let mut prefix = Vec::with_capacity(scalars.len() + 1);
    let mut general = 0;
    prefix.push(0);
    for s in scalars {
        if !(s.is_zero() || s.is_one()) {
            general += 1;
        }
        prefix.push(general);
    }
    Some(prefix)
}

// ---------------------------------------------------------------------------
// Resident inputs
// ---------------------------------------------------------------------------

/// A G1 base vector, repacked and resident on the device.
///
/// Built once per key in `prepare` and never per proof. The repack is not optional: on this
/// arkworks `G1Affine` is 72 bytes and carries an infinity flag, so a byte cast would hand
/// the kernel a 72-byte stride where it reads 64 and every point after the first would be
/// garbage. [`PackedG1Affine::from_affine`] reads the flag and maps infinity onto the
/// all-zero encoding that `aff_is_inf` tests for; snarkjs zkeys really do contain points at
/// infinity in the query vectors, so that is a live path and not a defensive one.
pub struct G1Bases {
    buf: CudaSlice<u32>,
    len: usize,
}

/// The G2 twin. `G2Affine` is 136 bytes against the 128 the kernel reads, same argument.
pub struct G2Bases {
    buf: CudaSlice<u32>,
    len: usize,
}

impl G1Bases {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// `len` points already packed into `buf` by the caller, [`PackedG1Affine`] each.
    pub(crate) fn from_device(buf: CudaSlice<u32>, len: usize) -> Result<Self, ProveError> {
        let words = checked_point_words(len, core::mem::size_of::<PackedG1Affine>() / 4)?;
        if buf.len() < words.max(1) {
            return Err(bad(format!(
                "{len} G1 bases need {words} words, the buffer holds {}",
                buf.len()
            )));
        }
        Ok(Self { buf, len })
    }
}

impl G2Bases {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The G2 twin of [`G1Bases::from_device`].
    pub(crate) fn from_device(buf: CudaSlice<u32>, len: usize) -> Result<Self, ProveError> {
        let words = checked_point_words(len, core::mem::size_of::<PackedG2Affine>() / 4)?;
        if buf.len() < words.max(1) {
            return Err(bad(format!(
                "{len} G2 bases need {words} words, the buffer holds {}",
                buf.len()
            )));
        }
        Ok(Self { buf, len })
    }
}

/// Scalars in **standard** form (see `snarkrs_gpu_layout`'s module docs for why not
/// Montgomery), owned and resident on the device.
///
/// `general_prefix[i]` is how many of the first `i` scalars are neither 0 nor 1. It is
/// built during the pack, which already walks every scalar, so it is free, and it is what
/// lets the batch size the window and the entry array for the work that actually reaches
/// the buckets rather than for the input length. A witness is typically over 99% zeros and
/// ones, so the difference is two orders of magnitude.
pub struct ScalarBuf {
    buf: CudaSlice<u32>,
    len: usize,
    general_prefix: Option<Vec<u32>>,
}

impl ScalarBuf {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// A borrowed view, which is what a [`Job`] takes.
    pub fn as_scalars(&self) -> Scalars<'_> {
        Scalars {
            buf: &self.buf,
            len: self.len,
            general_prefix: self.general_prefix.as_deref(),
            index: None,
            ones: None,
            dense: false,
        }
    }
}

/// Standard-form scalars on the device, borrowed rather than owned.
///
/// The point of the borrow is stage 9. `H` comes out of the stages lane already on the
/// device and already converted to standard form (`stages::HHandle::h_std`), so copying it
/// down to the host to pack and upload it again would be a PCIe round trip in both
/// directions for a buffer that is already exactly right. [`HPoly`] exists to avoid that,
/// and this type is what consumes it.
#[derive(Clone, Copy)]
pub struct Scalars<'a> {
    buf: &'a CudaSlice<u32>,
    len: usize,
    general_prefix: Option<&'a [u32]>,
    /// The positions a job over these scalars reads, when not every one; see [`Live`].
    index: Option<Index<'a>>,
    /// Where the scalars equal to 1 are, when the producer classified them; see [`Ones`].
    ones: Option<Ones<'a>>,
    /// Whether ones are rare enough to take a bucket like any digit rather than a pass of
    /// their own; see [`Scalars::dense`].
    dense: bool,
}

/// The ascending positions of a scalar buffer whose scalar is 1, on the host and on the
/// device. A job's ones pass then adds exactly its ones' bases, read through its run of
/// the list, instead of loading every scalar of the job to find them.
#[derive(Clone, Copy)]
struct Ones<'a> {
    host: &'a [u32],
    dev: &'a CudaSlice<u32>,
}

/// Ascending positions of a base vector that are not the point at infinity, kept on the
/// device beside it. A job over the witness reads only these: a base at infinity adds
/// nothing whatever its scalar, and which bases are at infinity is the key's, so under
/// constant work the plan's length and every loop it sizes stay the key's too. The CPU
/// backend drops the same bases (`prescan` in snarkrs-msm). Built at [`CudaMsm::with_key`]
/// only when some base is at infinity.
///
/// Variable work skips a base at infinity in `pt_madd`, but its warp still waits out the
/// other lanes' additions, so a general scalar there cost a full addition a window; on
/// railgun-13x01 69% of the general scalars of B sit at such positions. Reading through
/// the index took the T4's warm variable proof from 116.9 to 80.5 ms there, tornado from
/// 31.4 to 26.2, anon-aadhaar from 312.1 to 298.8 and sha256 from 15.8 to 14.7.
struct Live {
    buf: CudaSlice<u32>,
    positions: Vec<u32>,
}

/// A run of a [`Live`]: `positions` is `buf[off..off + positions.len()]` on the host,
/// `general` how many of them hold a general scalar (all of them when unclassified), and
/// `span` the length of the run of the vector they were picked from.
#[derive(Clone, Copy)]
struct Index<'a> {
    buf: &'a CudaSlice<u32>,
    off: usize,
    positions: &'a [u32],
    general: usize,
    span: usize,
    /// The first position of the run of the vector they were picked from.
    start: usize,
}

/// The positions of `infinity` that are false, or `None` when none is true.
fn live_positions(infinity: impl ExactSizeIterator<Item = bool>) -> Option<Vec<u32>> {
    let n = infinity.len();
    let live: Vec<u32> = infinity
        .enumerate()
        .filter(|(_, inf)| !inf)
        .map(|(i, _)| i as u32)
        .collect();
    (live.len() < n).then_some(live)
}

fn selected_metadata(
    positions: &[u32],
    prefix: Option<&[u32]>,
    range: &Range<usize>,
) -> (usize, usize, usize) {
    let lo = positions.partition_point(|&p| (p as usize) < range.start);
    let hi = positions.partition_point(|&p| (p as usize) < range.end);
    let general = match prefix {
        Some(p) => positions[lo..hi]
            .iter()
            .map(|&i| (p[i as usize + 1] - p[i as usize]) as usize)
            .sum(),
        None => hi - lo,
    };
    (lo, hi, general)
}

impl<'a> Scalars<'a> {
    /// Wraps a device buffer that already holds `len` standard-form scalars.
    ///
    /// Errors rather than truncates on a buffer too short for `len`. A kernel reading past
    /// the end of a `CudaSlice` is undefined and, because the allocation is very likely
    /// still mapped, would show up as a wrong proof rather than as a fault.
    ///
    /// No host classification is possible without reading the values back, so a buffer
    /// wrapped here reports every scalar as general. That is exactly right for `H`, whose
    /// evaluations are dense; for anything else it only oversizes the entry array and the
    /// window, which is safe in both directions.
    pub fn device_std(buf: &'a CudaSlice<u32>, len: usize) -> Result<Self, ProveError> {
        kernel_range(0, len, SCALAR_WORDS)?;
        if buf.len() < len * SCALAR_WORDS {
            return Err(bad(format!(
                "device scalar buffer holds {} words; {len} scalars need {}",
                buf.len(),
                len * SCALAR_WORDS
            )));
        }
        Ok(Self {
            buf,
            len,
            general_prefix: None,
            index: None,
            ones: None,
            dense: false,
        })
    }

    /// These scalars with the positions of their ones, `host` on the host and `dev` its
    /// copy on the device.
    pub(crate) fn with_ones(self, host: &'a [u32], dev: &'a CudaSlice<u32>) -> Self {
        Self {
            ones: Some(Ones { host, dev }),
            ..self
        }
    }

    /// These scalars marked dense, like `H`, whose entries are uniform field elements: a
    /// variable-work plan over them keeps a one in bucket 1 of window 0 with the other
    /// digits and has no ones pass, so no ones launch, readback or host sum either. Only
    /// for an unclassified buffer, whose plan counts every scalar general.
    pub(crate) fn dense(self) -> Self {
        Self {
            dense: self.general_prefix.is_none() && self.index.is_none(),
            ..self
        }
    }

    /// Like [`Self::device_std`], but with the host-side zero/one classification the
    /// producer built while it still had the scalars in hand. This is the witness-reuse
    /// entry point: `compute_h` uploads the witness once, converts it to standard form on
    /// device, and hands both the buffer and the prefix here through `stages::HHandle`.
    pub fn device_std_with_prefix(
        buf: &'a CudaSlice<u32>,
        len: usize,
        prefix: &'a [u32],
    ) -> Result<Self, ProveError> {
        kernel_range(0, len, SCALAR_WORDS)?;
        if prefix.len() != len + 1 {
            return Err(bad(format!(
                "general prefix holds {} entries; {len} scalars need {}",
                prefix.len(),
                len + 1
            )));
        }
        let mut s = Self::device_std(buf, len)?;
        s.general_prefix = Some(prefix);
        Ok(s)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The job over positions `range` of these scalars and the bases: these scalars read
    /// through `live`'s positions inside `range`, with the job's length and both offsets
    /// (0, as the positions are absolute), or without `live` the plain run.
    fn select(self, live: Option<&'a Live>, range: Range<usize>) -> (Self, usize, usize) {
        let Some(live) = live else {
            return (self, range.len(), range.start);
        };
        let (lo, hi, general) = selected_metadata(&live.positions, self.general_prefix, &range);
        let positions = &live.positions[lo..hi];
        let index = Index {
            buf: &live.buf,
            off: lo,
            positions,
            general,
            span: range.len(),
            start: range.start,
        };
        let s = Self {
            index: Some(index),
            general_prefix: None,
            ..self
        };
        (s, hi - lo, 0)
    }

    /// General scalars in `range`, or the whole range's length when the buffer came from the
    /// device and was never classified on the host. Overestimating is safe. Under an index
    /// `range` is its whole run, the only range a job reads through it.
    fn general_in(&self, range: &Range<usize>) -> usize {
        match (self.index, self.general_prefix) {
            (Some(i), _) => i.general,
            (None, Some(p)) => (p[range.end] - p[range.start]) as usize,
            (None, None) => range.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

/// One MSM. `scalar_off` and `base_off` exist so the L MSM, whose scalars are the private
/// suffix of the witness, can share the witness buffer with the A and B MSMs instead of
/// uploading a second copy of 140k scalars across PCIe.
pub struct JobG1<'a> {
    pub bases: &'a G1Bases,
    pub base_off: usize,
    pub scalars: Scalars<'a>,
    pub scalar_off: usize,
    pub n: usize,
}

pub struct JobG2<'a> {
    pub bases: &'a G2Bases,
    pub base_off: usize,
    pub scalars: Scalars<'a>,
    pub scalar_off: usize,
    pub n: usize,
}

pub enum Job<'a> {
    G1(JobG1<'a>),
    G2(JobG2<'a>),
}

/// Which group a job's points are in, for the code that does not need their type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    G1,
    G2,
}

impl Group {
    /// Words one XYZZ point of this group takes on the device.
    fn words(self) -> usize {
        match self {
            Group::G1 => G1_WORDS,
            Group::G2 => G2_WORDS,
        }
    }
}

/// The fields the batch reads off a job, the same whichever group it is in.
impl<'a> Job<'a> {
    fn group(&self) -> Group {
        match self {
            Job::G1(_) => Group::G1,
            Job::G2(_) => Group::G2,
        }
    }

    /// The scalar buffer, the offset into it and the length.
    fn scalars(&self) -> (Scalars<'a>, usize, usize) {
        match *self {
            Job::G1(ref j) => (j.scalars, j.scalar_off, j.n),
            Job::G2(ref j) => (j.scalars, j.scalar_off, j.n),
        }
    }

    /// The packed base buffer, the bases it holds and the offset into it.
    fn bases(&self) -> (&'a CudaSlice<u32>, usize, usize) {
        match *self {
            Job::G1(ref j) => (&j.bases.buf, j.bases.len, j.base_off),
            Job::G2(ref j) => (&j.bases.buf, j.bases.len, j.base_off),
        }
    }
}

/// What makes two jobs share a digit plan: the same scalar handle over the same range,
/// read through the same index run if any.
fn plan_key(scalars: &Scalars<'_>, soff: usize, n: usize) -> (usize, usize, usize, usize, usize) {
    let (ix, ix_off) = scalars
        .index
        .map_or((0, 0), |i| (i.buf as *const CudaSlice<u32> as usize, i.off));
    plan_identity(
        scalars.buf as *const CudaSlice<u32> as usize,
        soff,
        n,
        ix,
        ix_off,
    )
}

fn plan_identity(
    buf: usize,
    soff: usize,
    n: usize,
    index: usize,
    index_off: usize,
) -> (usize, usize, usize, usize, usize) {
    (buf, soff, n, index, index_off)
}

/// The jobs sharing each digit plan of a batch, by [`plan_key`].
fn plan_mixes(jobs: &[Job<'_>]) -> HashMap<(usize, usize, usize, usize, usize), Mix> {
    let mut mixes: HashMap<_, Mix> = HashMap::new();
    for job in jobs {
        let (scalars, soff, n) = job.scalars();
        mixes
            .entry(plan_key(&scalars, soff, n))
            .or_default()
            .add(job.group());
    }
    mixes
}

/// Positions a job reaches past its offsets: its length, or under an index the last
/// position it names plus one.
fn job_span(scalars: &Scalars<'_>, n: usize) -> Result<usize, ProveError> {
    match scalars.index {
        None => Ok(n),
        Some(i) if i.positions.len() != n => Err(bad("MSM index run does not match the job")),
        Some(i) => Ok(i.positions.last().map_or(0, |&p| p as usize + 1)),
    }
}

fn validate_job_ranges(
    soff: usize,
    n: usize,
    scalars_len: usize,
    boff: usize,
    bases_len: usize,
) -> Result<(), ProveError> {
    let scalar_end = soff.checked_add(n).ok_or_else(|| {
        bad(format!(
            "scalar range offset {soff} + length {n} overflows usize"
        ))
    })?;
    if scalar_end > scalars_len {
        return Err(bad(format!(
            "scalar range {soff}..{scalar_end} exceeds the {scalars_len} scalars available"
        )));
    }
    let base_end = boff.checked_add(n).ok_or_else(|| {
        bad(format!(
            "base range offset {boff} + length {n} overflows usize"
        ))
    })?;
    if base_end > bases_len {
        return Err(bad(format!(
            "base range {boff}..{base_end} exceeds the {bases_len} bases uploaded"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub enum MsmResult {
    G1(G1Projective),
    G2(G2Projective),
}

impl MsmResult {
    pub fn g1(self) -> Result<G1Projective, ProveError> {
        match self {
            MsmResult::G1(p) => Ok(p),
            MsmResult::G2(_) => Err(bad("expected a G1 MSM result, got G2")),
        }
    }
    pub fn g2(self) -> Result<G2Projective, ProveError> {
        match self {
            MsmResult::G2(p) => Ok(p),
            MsmResult::G1(_) => Err(bad("expected a G2 MSM result, got G1")),
        }
    }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

/// A loaded kernel plus the largest block the driver will accept for it.
///
/// The CUDA analogue of Metal's `maxTotalThreadsPerThreadgroup`, queried for the same
/// reason: never hardcode 1024. A launch whose `blockDim.x * registers_per_thread` exceeds
/// the SM's 65536-register file is rejected at launch with
/// `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`, and the G2 kernels here sit at the 255-register
/// ceiling, which puts their limit at 256 threads. That is above every block size this file
/// asks for, so the clamp does not bind today; it is here so that it still does not bind on
/// a card or a CUDA version where the compiler spends registers differently.
pub(crate) struct Kernel {
    pub(crate) f: CudaFunction,
    max_block: u32,
}

impl Kernel {
    pub(crate) fn load(module: &Arc<CudaModule>, name: &'static str) -> Result<Self, ProveError> {
        let f = module
            .load_function(name)
            .map_err(|e| drv(&format!("kernel {name} missing"), e))?;
        let max_block = f
            .max_threads_per_block()
            .map_err(|e| drv(&format!("query max block size of {name}"), e))?
            .max(1) as u32;
        Ok(Self { f, max_block })
    }

    /// One thread per item, `prefer` threads a block, clamped by what the kernel accepts.
    ///
    /// The grid is rounded up and floored at one block. Every kernel this is used with
    /// guards on its own `gid`, so the surplus threads of the last block, and the whole
    /// block launched for an empty MSM, return without touching memory. That is cheaper
    /// than special-casing `items == 0` at five call sites, and a `grid_dim` of zero is a
    /// launch error rather than a no-op.
    pub(crate) fn cfg_1d(&self, items: usize, prefer: u32) -> LaunchConfig {
        let block = prefer.min(self.max_block).max(1);
        let grid = (items as u64).div_ceil(block as u64).max(1) as u32;
        LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// One block per group, for the three kernels that reduce inside a block. `threads` must
    /// not exceed the kernel's own `__shared__` array length; see [`REDUCE_TG`].
    fn cfg_blocks(&self, groups: usize, threads: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (groups.max(1) as u32, 1, 1),
            block_dim: (threads.min(self.max_block).max(1), 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

struct Kernels {
    zero_u32: Kernel,
    mont_to_std: Kernel,
    count: Kernel,
    scan: Kernel,
    scatter: Kernel,
    g1: GroupKernels,
    g2: GroupKernels,
}

/// The point kernels of one group, `msm_*_g1` or `msm_*_g2`.
struct GroupKernels {
    clear: Kernel,
    accumulate: Kernel,
    segmented: Kernel,
    merge: Kernel,
    merge_wide: Kernel,
    reduce: Kernel,
    ones: Kernel,
    /// Present only in a module from [`CudaMsm::compile_with`] with [`Work::Constant`].
    constant: Option<ConstantKernels>,
}

/// The kernels only a constant-work plan launches, compiled only into its unit.
struct ConstantKernels {
    /// The accumulation for plans with dummy rows: selects instead of branches and the
    /// complete formulas; see `msm_segmented_constant_impl` in `kernels/msm.cu`.
    segmented: Kernel,
    fold: Kernel,
}

impl Kernels {
    fn group(&self, g: Group) -> &GroupKernels {
        match g {
            Group::G1 => &self.g1,
            Group::G2 => &self.g2,
        }
    }
}

/// Threads a block for the trivial kernels. `zero_u32` and the two bucket clears take six
/// registers each and are pure stores, so all that matters is having enough warps in flight
/// to saturate the memory system.
const WIDE_BLOCK: u32 = 256;

/// Threads a block for the point kernels.
///
/// Measured on a T4 at `-O3` by the kernel lane: `msm_count` 28 registers, `msm_scatter` 30,
/// the G1 point kernels 122 to 217, and every G2 one pinned at the 255 ceiling with a small
/// stack spill. At 255 registers an SM holds 8 warps out of 32 however the blocks are
/// shaped, so this number cannot buy occupancy back. 128 is picked because four warps a
/// block gives the scheduler more independent blocks to interleave across the tail of a
/// ragged dispatch than 256 would, at no cost. Swept on a Tesla T4 for the segmented
/// accumulation at 64, 128 and 256 by `variable_work_phase_timings` (c = 8, 2^18 and
/// 2^20, both scalar sets, both groups): flat within 1-3%, every pair inside the run
/// spread, e.g. G2 at 2^20 dense 284.6 / 284.6 / 285.7 ms. Not a lever.
const POINT_BLOCK: u32 = 128;

fn full_clear_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

/// The existing zero kernel indexes u32 words; larger typed-point buffers keep the
/// original clear. Arena capacity is deliberately not part of the launch length.
fn full_clear_words(enabled: bool, geometry: &Geometry, group: Group) -> Option<u32> {
    if !enabled || geometry.dummy_rows != 0 {
        return None;
    }
    geometry
        .rows()
        .checked_mul(group.words())
        .and_then(|words| u32::try_from(words).ok())
}

// ---------------------------------------------------------------------------
// The backend object
// ---------------------------------------------------------------------------

/// Stages 5 to 9, with every base vector of one proving key resident on the device.
///
/// Built once, in `prepare`. That is not a style preference. NVRTC only emits PTX, and the
/// driver runs the same ptxas at `cuModuleLoad`, so the JIT cost lands inside this call:
/// the kernel lane measured about 4m50s on a T4, essentially all of it in the fully inlined
/// `Fq2` curve arithmetic (`msm_reduce_g2` 85.6 s, `msm_merge_g2` 24.8 s, `msm_ones_g2`
/// 16.6 s, against 4.7 ms for `msm_scan`). A prover that constructs this per proof is
/// measuring ptxas; one that constructs it inside a benchmark's timed region is measuring
/// nothing at all. The header of `kernels/msm.cu` records the two candidate fixes, both of
/// which are benchmarks rather than obvious wins.
pub struct CudaMsm {
    #[cfg(test)]
    activity: TestActivity,
    work: Work,
    /// A forced window width, see [`Self::with_window`]. `None` leaves it to [`window_size`].
    window: Option<u32>,
    /// The launch shapes every plan of this object takes; see [`Shapes`].
    shapes: Shapes,
    /// Experimental contiguous clear of variable-work buckets only.
    full_bucket_clear: bool,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// Kept alive explicitly. `CudaFunction` holds an `Arc<CudaModule>` internally, so this
    /// field documents the ownership rather than being what keeps the module loaded.
    #[allow(dead_code)]
    module: Arc<CudaModule>,
    k: Kernels,

    /// The five base vectors, stages 5 to 9 in order.
    a: G1Bases,
    b_g2: G2Bases,
    b_g1: G1Bases,
    l: G1Bases,
    h: G1Bases,

    n_vars: usize,
    n_public: usize,
    /// The key's [`Live`] positions of A and of B (both groups), which A and B read through.
    a_live: Option<Live>,
    b_live: Option<Live>,
    /// Bound as the index argument of a plan without one.
    no_index: CudaSlice<u32>,

    last_device_us: AtomicU64,
    last_combine_us: AtomicU64,
    /// Batches the last [`Self::msms`] or `msms_resident` ran: one when nothing was cut.
    last_runs: AtomicU64,
    /// A cap on the device memory one batch may allocate, below what the driver says is
    /// free; see [`Self::with_vram_limit`].
    vram_limit: Option<u64>,
    /// Scratch reserved once by [`Self::with_arena`], which every batch then draws from and
    /// hands back instead of allocating. `None`, the default, allocates per batch.
    arena: Option<Mutex<Vec<CudaSlice<u32>>>>,
    /// Page-locked host buffers the reduce partials are read back into, kept between
    /// batches: page-locking one is milliseconds, and a copy into pageable memory would
    /// hold the host until the stream drains.
    pinned: Mutex<Vec<Pinned>>,
    /// [`Cuda::plan_memory`]: held without an arena from an MSM call's first memory query
    /// until its last batch's scratch is freed, so concurrent proofs run their MSMs one at a
    /// time, each against the memory the last one gave back.
    memory: Arc<Mutex<()>>,
}

#[cfg(test)]
#[derive(Default)]
struct TestActivity {
    /// Bytes of planned scratch allocated and not yet freed, over every thread, and the
    /// most that ever was.
    in_flight: AtomicU64,
    peak_in_flight: AtomicU64,
    ones_allocations: AtomicU64,
    ones_launches: AtomicU64,
    ones_readbacks: AtomicU64,
    legacy_launches: AtomicU64,
    segmented_launches: AtomicU64,
    constant_launches: AtomicU64,
    fold_launches: AtomicU64,
}

/// One batch's planned bytes counted in [`TestActivity::in_flight`] until it drops, after
/// the batch's own scratch.
#[cfg(test)]
struct InFlight<'a> {
    activity: &'a TestActivity,
    bytes: u64,
}

#[cfg(test)]
impl<'a> InFlight<'a> {
    fn new(activity: &'a TestActivity, bytes: u64) -> Self {
        let now = activity.in_flight.fetch_add(bytes, Ordering::SeqCst) + bytes;
        activity.peak_in_flight.fetch_max(now, Ordering::SeqCst);
        Self { activity, bytes }
    }
}

#[cfg(test)]
impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.activity
            .in_flight
            .fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

impl CudaMsm {
    /// Opt in to the fixed schedule before uploading scalars or proving. The object must
    /// be bound to a module from [`Self::compile_with`] with [`Work::Constant`]; on any
    /// other the first MSM is refused.
    ///
    /// What stays witness dependent, on the device: which bucket a digit lands in. That
    /// is the digit pipeline's atomics, which contend by occupancy, and the addresses the
    /// accumulation's and the fold's loads and stores touch. Every other decision in the
    /// accumulation (`msm_segmented_constant_*`), the fold (`msm_fold_*`) and the reduce
    /// is a select on the entry rather than a branch, and every addition is a complete
    /// one (`Proj` in msm.cu), so the instruction stream and the field products of every
    /// thread are the key's. On the host: the identity tests inside the combine's few
    /// hundred curve additions, as on the CPU backend.
    ///
    /// Measured on a Tesla T4 (g4dn.xlarge, clocks locked at 1590 MHz, the 70 W cap
    /// active), `constant_work_phase_flatness` at 2^18, c=8, 32 windows, 4096 slices a
    /// window, medians of 12 interleaved reps after 2 warm, with the accumulation on the
    /// complete mixed addition (`pt_add_mixed`, 11M plus two products by 3b an entry).
    /// G2: the accumulation reads 195.0 to 198.5 ms across zeros, ones, bits, dense,
    /// one-value and small witnesses (ranges within 1 ms), the fold 21.1 to 22.8, the
    /// reduce 2.32 to 2.34, the digit pipeline 1.26 to 1.67 (the atomics). G1: the
    /// accumulation reads 34.7 to 36.0 across all six, the fold 9.0 to 9.4, the reduce
    /// 0.90 to 0.93. With the projective addition (`c7f5dcc`, 12M plus two products by
    /// 3b) the G2 accumulation read 204.0 to 207.1 and the G1 one 36.2 to 38.9 on zeros,
    /// ones, bits and small but 49.2 to 51.3 on dense and one-value, a split that the
    /// 16 MB G1 base vector not fitting the 4 MB L2 explains (at 2^16, where it does,
    /// the six read 10.4 to 13.3): a dense or one-value window reads its bases in sort
    /// order, a zero-heavy one near thread order. That address residual is still the
    /// loads' to carry; it was not visible at 2^18 on this kernel in the same probe on
    /// the same box, and why is not established: occupancy did not move (ptxas, sm_75:
    /// `msm_segmented_constant_g1` 154 registers against 160, the same 160-register
    /// allocation; the G2 kernel 255 either way, with 144 bytes of stack against 176).
    ///
    /// Priced warm on the same box, keccak256, 10 reps x 4 rounds interleaved against
    /// `c7f5dcc`: 416 to 419 ms (MSM stage 393 to 395) against 450 to 451 (429 to 430),
    /// and 52.2 to 52.5 (36.9 to 37.1) against 52.1 to 52.5 (36.8 to 37.1) on the
    /// variable path, whose kernels neither change touches; anon-aadhaar, 3 reps x 2
    /// rounds, 1978 to 1990 (1846 to 1850) against 2184 to 2187 (2041), variable 412 to
    /// 413 (292 to 293). The shortcut accumulation (`pt_madd`, 7M + 2S with its identity
    /// and equality branches) priced keccak256 at 236 to 237 ms before `c7f5dcc`; what
    /// remains of the gap is the one addition an entry regardless of its digit, the
    /// packed store an iteration, and no shortcut on the zero digits the dummy rows hold.
    ///
    /// A and B read the witness only at the positions whose bases are not at infinity,
    /// which the key fixes (`Live`), so such a base costs nothing rather than an addition
    /// kept away by select in every window: on the shipped keys 30 to 40% of A and 49 to
    /// 64% of B (both groups) on sha256, keccak256 and anon-aadhaar, 3% on rsa2048. A and
    /// B then plan separately, as they do under variable work. Warm on a T4 that took
    /// sha256 from 109.4 to 75.0 ms, keccak256 from 277.9 to 232.7 and anon-aadhaar from
    /// 1310 to 898.
    pub fn constant_work(mut self) -> Self {
        self.work = Work::Constant;
        self
    }

    /// Run every plan at window width `c` instead of [`window_size`]'s pick.
    ///
    /// The per-object form of `G16_CUDA_MSM_C`, for a sweep or a test that wants two
    /// widths in one process: the environment is process-global, so a test that set it
    /// would race every other test in the binary. Not clamped. A width outside
    /// `2..=MAX_WINDOW` is refused by the plan, as an error from the MSM rather than a
    /// silently substituted width.
    pub fn with_window(mut self, c: u32) -> Self {
        self.window = Some(c);
        self
    }

    /// Allocate at most `bytes` of scratch for one batch, or what the driver reports free
    /// less a headroom when that is less. A proof whose single batch does not fit is cut
    /// into runs that do (see [`Self::msms`]), and a batch that cannot fit at all is
    /// refused before anything is allocated. Without an arena the free memory is queried
    /// either way; this only lowers it, which is how a test reaches that path on a small
    /// circuit.
    pub fn with_vram_limit(mut self, bytes: u64) -> Self {
        self.vram_limit = Some(bytes);
        self
    }

    /// Move every bucket's merge to `msm_merge_wide_*` once an ordinary bucket's expected
    /// slice span reaches `span`: the per-object form of `G16_CUDA_MSM_WIDE`, for the same
    /// reason as [`Self::with_window`]. 0 keeps every row on `msm_merge_*`.
    pub fn with_merge_wide_span(mut self, span: usize) -> Self {
        self.shapes.wide_span = span;
        self
    }

    /// Run every plan's reduce at `groups` blocks a window instead of
    /// `reduce_groups_for`'s pick: the per-object form of `G16_CUDA_MSM_RG`, for the
    /// same reason as [`Self::with_window`]. Clamped to `1..=n_buckets` by the plan.
    pub fn with_reduce_groups(mut self, groups: usize) -> Self {
        self.shapes.reduce_groups = Some(groups.max(1));
        self
    }

    /// Opt in to clearing every active variable-work bucket word with `zero_u32`.
    ///
    /// The per-object form of `G16_CUDA_MSM_FULL_CLEAR=1`. Off by default and unmeasured:
    /// the extra stores may hurt later phases. Constant-work projective identities and
    /// the legacy accumulation path are unchanged.
    pub fn with_full_bucket_clear(mut self, enabled: bool) -> Self {
        self.full_bucket_clear = enabled;
        self
    }

    /// Compiles `kernels::unit_msm()` and uploads all five repacked base vectors.
    pub fn new(cuda: &Cuda, pk: &ProvingKey) -> Result<Self, ProveError> {
        Self::without_key(cuda)?.with_key(pk)
    }

    /// The same object with no key attached: the kernels are compiled and uploads work, but
    /// the five resident vectors are empty, so [`Self::msms`] has nothing to run against.
    ///
    /// This is what a caller with its own base vectors uses, and what the tests below use so
    /// that the point arithmetic can be checked against a naive sum without a hundred
    /// megabytes of zkey. It still pays the full ptxas cost; see the type's docs.
    pub fn without_key(cuda: &Cuda) -> Result<Self, ProveError> {
        Self::from_module(cuda, Self::compile(cuda)?)
    }

    /// Compile the MSM translation unit on its own.
    ///
    /// Split out of the constructor so a process that prepares more than one key pays
    /// NVRTC and ptxas once rather than once per key. This is not a micro-optimisation:
    /// the type's own docs record minutes, not milliseconds, for the G2 curve arithmetic,
    /// and [`crate::backend::CudaBackend`] compiles here exactly once and hands the same
    /// module to every circuit it prepares.
    pub fn compile(cuda: &Cuda) -> Result<Arc<CudaModule>, ProveError> {
        Self::compile_with(cuda, Work::Variable)
    }

    /// [`Self::compile`] for `work`. Only a [`Work::Constant`] module carries the
    /// constant-work kernels (see [`kernels::unit_msm_with`]), and [`Self::constant_work`]
    /// on an object bound to any other is refused at the first MSM. That module still runs
    /// variable work, so one object of each can share it.
    pub fn compile_with(cuda: &Cuda, work: Work) -> Result<Arc<CudaModule>, ProveError> {
        let constant = work == Work::Constant;
        let unit = if constant { "msm-constant" } else { "msm" };
        cuda.compile(unit, &kernels::unit_msm_with(constant))
            .map_err(ProveError::from)
    }

    /// Bind the nineteen kernel handles out of an already-compiled module. No bases yet.
    ///
    /// `module` must have come from [`Self::compile`] against this same [`Cuda`]. A module
    /// belongs to the context that loaded it, and a function pulled out of one context and
    /// launched on another context's stream is an invalid-handle failure at launch, not at
    /// bind, which is a long way from the mistake.
    pub fn from_module(cuda: &Cuda, module: Arc<CudaModule>) -> Result<Self, ProveError> {
        // A variable-work unit has no such entry, and that absence is the whole test:
        // the reduce's constant branch is compiled under the same define.
        let has_constant = module.load_function("msm_fold_g1").is_ok();
        let constant = |segmented, fold| -> Result<_, ProveError> {
            if !has_constant {
                return Ok(None);
            }
            Ok(Some(ConstantKernels {
                segmented: Kernel::load(&module, segmented)?,
                fold: Kernel::load(&module, fold)?,
            }))
        };
        let k = Kernels {
            zero_u32: Kernel::load(&module, "zero_u32")?,
            mont_to_std: Kernel::load(&module, "msm_mont_to_std")?,
            count: Kernel::load(&module, "msm_count")?,
            scan: Kernel::load(&module, "msm_scan")?,
            scatter: Kernel::load(&module, "msm_scatter")?,
            g1: GroupKernels {
                clear: Kernel::load(&module, "msm_clear_g1")?,
                accumulate: Kernel::load(&module, "msm_accumulate_g1")?,
                segmented: Kernel::load(&module, "msm_segmented_g1")?,
                merge: Kernel::load(&module, "msm_merge_g1")?,
                merge_wide: Kernel::load(&module, "msm_merge_wide_g1")?,
                reduce: Kernel::load(&module, "msm_reduce_g1")?,
                ones: Kernel::load(&module, "msm_ones_g1")?,
                constant: constant("msm_segmented_constant_g1", "msm_fold_g1")?,
            },
            g2: GroupKernels {
                clear: Kernel::load(&module, "msm_clear_g2")?,
                accumulate: Kernel::load(&module, "msm_accumulate_g2")?,
                segmented: Kernel::load(&module, "msm_segmented_g2")?,
                merge: Kernel::load(&module, "msm_merge_g2")?,
                merge_wide: Kernel::load(&module, "msm_merge_wide_g2")?,
                reduce: Kernel::load(&module, "msm_reduce_g2")?,
                ones: Kernel::load(&module, "msm_ones_g2")?,
                constant: constant("msm_segmented_constant_g2", "msm_fold_g2")?,
            },
        };

        let ctx = cuda.context().clone();
        let stream = cuda.stream().clone();

        Ok(Self {
            #[cfg(test)]
            activity: TestActivity::default(),
            memory: cuda.plan_memory(),
            work: Work::Variable,
            window: None,
            shapes: Shapes::from_env(l2_bytes(&ctx), cuda.sm_count().max(1) as usize),
            full_bucket_clear: full_clear_enabled(
                std::env::var_os("G16_CUDA_MSM_FULL_CLEAR").as_deref(),
            ),
            a: G1Bases::from_device(upload_words(&stream, &[])?, 0)?,
            b_g2: G2Bases::from_device(upload_words(&stream, &[])?, 0)?,
            b_g1: G1Bases::from_device(upload_words(&stream, &[])?, 0)?,
            l: G1Bases::from_device(upload_words(&stream, &[])?, 0)?,
            h: G1Bases::from_device(upload_words(&stream, &[])?, 0)?,
            no_index: upload_words(&stream, &[])?,
            ctx,
            stream,
            module,
            k,
            n_vars: 0,
            n_public: 0,
            a_live: None,
            b_live: None,
            last_device_us: AtomicU64::new(0),
            last_combine_us: AtomicU64::new(0),
            last_runs: AtomicU64::new(0),
            vram_limit: None,
            arena: None,
            pinned: Mutex::new(Vec::new()),
        })
    }

    /// Make one key resident. Consumes and returns `self` so a half-uploaded object is not
    /// reachable: an error here drops every vector that did make it across.
    ///
    /// Sections 5 to 9 of the zkey. Four `n_vars`-long G1 vectors at 64 bytes a point plus
    /// one G2 vector at 128, so tens to hundreds of megabytes across PCIe. Once, at prepare
    /// time, never per proof. Each is packed straight into one pinned staging pair, so the
    /// packed vectors never exist on the host.
    pub fn with_key(mut self, pk: &ProvingKey) -> Result<Self, ProveError> {
        let longest = [&pk.a_query, &pk.b_g1_query, &pk.l_query, &pk.h_query]
            .map(|q| q.len() * G1_BASE_WORDS)
            .into_iter()
            .chain([pk.b_g2_query.len() * G2_BASE_WORDS])
            .max()
            .unwrap_or(0);
        let mut staging = Staging::for_key(&self.ctx, longest)?;
        let stream = &self.stream;
        self.a = upload_g1(stream, &mut staging, &pk.a_query)?;
        self.b_g2 = upload_g2(stream, &mut staging, &pk.b_g2_query)?;
        self.b_g1 = upload_g1(stream, &mut staging, &pk.b_g1_query)?;
        self.l = upload_g1(stream, &mut staging, &pk.l_query)?;
        self.h = upload_g1(stream, &mut staging, &pk.h_query)?;
        drop(staging);
        let live = |positions: Option<Vec<u32>>| -> Result<Option<Live>, ProveError> {
            positions
                .map(|positions| {
                    Ok(Live {
                        buf: upload_words(stream, &positions)?,
                        positions,
                    })
                })
                .transpose()
        };
        let (a_live, b_live) = key_live(pk);
        self.a_live = live(a_live)?;
        self.b_live = live(b_live)?;
        stream
            .synchronize()
            .map_err(|e| drv("synchronize key upload", e))?;
        self.n_vars = pk.n_vars;
        self.n_public = pk.n_public;
        Ok(self)
    }

    /// The device buffers [`Self::with_key`] allocates for `pk`, in bytes: the five base
    /// vectors, each at least the one word an empty one takes.
    pub(crate) fn key_buffers(pk: &ProvingKey) -> Vec<u64> {
        let words = |w: usize| w.max(1) as u64 * 4;
        let mut out: Vec<u64> = [&pk.a_query, &pk.b_g1_query, &pk.l_query, &pk.h_query]
            .map(|q| words(q.len() * G1_BASE_WORDS))
            .into();
        out.push(words(pk.b_g2_query.len() * G2_BASE_WORDS));
        let (a_live, b_live) = key_live(pk);
        out.extend(
            [a_live, b_live]
                .into_iter()
                .flatten()
                .map(|l| words(l.len())),
        );
        out
    }

    /// [`Self::with_key`] for bases already on the device, in stage order, so a caller that
    /// streamed them there never builds the host vectors. Each length is checked against
    /// the key's shape the way `CudaCircuit` checks a zkey's.
    pub(crate) fn with_bases(
        mut self,
        bases: (G1Bases, G2Bases, G1Bases, G1Bases, G1Bases),
        n_vars: usize,
        n_public: usize,
    ) -> Result<Self, ProveError> {
        let (a, b_g2, b_g1, l, h) = bases;
        let want_l = n_vars.checked_sub(n_public + 1);
        if a.len != n_vars || b_g2.len != n_vars || b_g1.len != n_vars || Some(l.len) != want_l {
            return Err(bad(format!(
                "resident bases A {}, B2 {}, B1 {}, L {} do not fit n_vars {n_vars} and \
                 n_public {n_public}",
                a.len, b_g2.len, b_g1.len, l.len
            )));
        }
        (self.a, self.b_g2, self.b_g1, self.l, self.h) = (a, b_g2, b_g1, l, h);
        self.n_vars = n_vars;
        self.n_public = n_public;
        Ok(self)
    }

    /// Reserve every buffer `words` names now, and from here on serve each batch's scratch
    /// out of them: a batch then allocates nothing, so a proof cannot run out of device
    /// memory halfway through. `words` is what [`resident_scratch`] returns for the batches
    /// this object will run; a batch that asks for more than the reservation holds is
    /// refused with an error rather than allocated.
    ///
    /// Each request takes the smallest free buffer that holds it. Requests in a batch no
    /// larger, one for one, than the reserved ones always fit that way: if a request takes
    /// a buffer another request was reserved for, that one's own buffer is at least as
    /// large and still free.
    pub(crate) fn with_arena(mut self, words: &[usize]) -> Result<Self, ProveError> {
        for &w in words {
            allocation_words(w)?;
        }
        let memory = self.memory.clone();
        let _plan = plan_lock(&memory);
        let need = vram_bytes(words);
        let budget = device_budget(&self.ctx, &self.stream, self.vram_limit)?;
        if need > budget {
            return Err(too_big(need, budget, "reserved MSM scratch"));
        }
        let mut bufs = Vec::with_capacity(words.len());
        for &w in words {
            bufs.push(
                self.stream
                    .alloc_zeros::<u32>(w.max(1))
                    .map_err(|e| drv("reserve MSM scratch", e))?,
            );
        }
        self.stream
            .synchronize()
            .map_err(|e| drv("synchronize MSM reservation", e))?;
        self.arena = Some(Mutex::new(bufs));
        Ok(self)
    }

    /// The stream every launch here is issued on. The stages lane uses the same one, which
    /// is what orders stage 4's write of `H` before stage 9's read of it with no event.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Stage 5's bases, and so on. Public so a caller can build its own [`Job`] against a
    /// resident vector instead of re-uploading one.
    pub fn a_bases(&self) -> &G1Bases {
        &self.a
    }
    pub fn b_g2_bases(&self) -> &G2Bases {
        &self.b_g2
    }
    pub fn b_g1_bases(&self) -> &G1Bases {
        &self.b_g1
    }
    pub fn l_bases(&self) -> &G1Bases {
        &self.l
    }
    pub fn h_bases(&self) -> &G1Bases {
        &self.h
    }

    /// GPU time, from a CUDA event pair, spanning every launch of the last
    /// [`Self::msm_batch`]. Excludes the host scalar pack, the upload and the readback.
    pub fn last_device_us(&self) -> u64 {
        self.last_device_us.load(Ordering::Relaxed)
    }

    /// Wall clock of what the last batch's readback and Horner pass ran past its device
    /// span: each job's partials are read and summed while the device is on the next job.
    pub fn last_combine_us(&self) -> u64 {
        self.last_combine_us.load(Ordering::Relaxed)
    }

    /// Batches the last [`Self::msms`] ran: one when the five MSMs fit the device memory
    /// at once, more when they were cut into runs.
    pub fn last_runs(&self) -> u64 {
        self.last_runs.load(Ordering::Relaxed)
    }

    /// [`Self::memory`] held, or nothing with an arena, whose batches allocate nothing.
    fn plan_guard(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        self.arena.is_none().then(|| plan_lock(&self.memory))
    }

    /// Bytes a batch may allocate now, [`device_budget`] under [`Self::with_vram_limit`].
    /// `None` with an arena, whose batches allocate nothing.
    fn vram_budget(&self) -> Result<Option<u64>, ProveError> {
        if self.arena.is_some() {
            return Ok(None);
        }
        device_budget(&self.ctx, &self.stream, self.vram_limit).map(Some)
    }

    /// What `jobs` allocate as one batch, in bytes, from the same geometry `Plan::new` and
    /// `Outputs::new` size their buffers from.
    pub(crate) fn batch_bytes(&self, jobs: &[Job<'_>]) -> Result<u64, ProveError> {
        let mixes = plan_mixes(jobs);
        let mut plans: HashMap<(usize, usize, usize, usize, usize), Geometry> = HashMap::new();
        let mut words = Vec::new();
        for job in jobs {
            let (scalars, soff, n) = job.scalars();
            let key = plan_key(&scalars, soff, n);
            let g = match plans.get(&key) {
                Some(g) => *g,
                None => {
                    let g = Plan::geometry(self, scalars, soff, n, mixes[&key])?;
                    words.extend(plan_words(&g)?);
                    plans.insert(key, g);
                    g
                }
            };
            words.extend(output_words(&g, job.group().words())?);
        }
        Ok(vram_bytes(&words))
    }

    // -----------------------------------------------------------------------
    // Uploads
    // -----------------------------------------------------------------------

    /// Repacks and uploads a G1 base vector. See [`G1Bases`] for why the repack is not
    /// optional.
    pub fn upload_g1_bases(&self, bases: &[G1Affine]) -> Result<G1Bases, ProveError> {
        let mut staging = Staging::for_key(&self.ctx, bases.len() * G1_BASE_WORDS)?;
        let out = upload_g1(&self.stream, &mut staging, bases)?;
        drop(staging);
        self.stream
            .synchronize()
            .map_err(|e| drv("synchronize base upload", e))?;
        Ok(out)
    }

    pub fn upload_g2_bases(&self, bases: &[G2Affine]) -> Result<G2Bases, ProveError> {
        let mut staging = Staging::for_key(&self.ctx, bases.len() * G2_BASE_WORDS)?;
        let out = upload_g2(&self.stream, &mut staging, bases)?;
        drop(staging);
        self.stream
            .synchronize()
            .map_err(|e| drv("synchronize base upload", e))?;
        Ok(out)
    }

    /// Packs scalars into standard form and uploads them. Variable work classifies
    /// zeros and ones; constant work does not inspect either class.
    pub fn upload_scalars(&self, scalars: &[Fr]) -> Result<ScalarBuf, ProveError> {
        kernel_range(0, scalars.len(), SCALAR_WORDS)?;
        let prefix = scalar_prefix(scalars, self.work);
        let packed = PackedScalar::pack_slice(scalars);
        Ok(ScalarBuf {
            buf: upload_words(&self.stream, as_words(&packed))?,
            len: scalars.len(),
            general_prefix: prefix,
        })
    }

    /// Converts a device-resident Montgomery `Fr` buffer into standard-form scalars.
    ///
    /// The stages lane already produces both forms, so the proving path should read
    /// `HHandle::h_std` through [`Scalars::device_std`] rather than call this. It exists for
    /// a caller that only has the Montgomery buffer, and to make the asymmetry impossible to
    /// miss: feeding Montgomery limbs to the window decomposition yields a proof wrong by a
    /// factor of R, which fails verification with no other symptom.
    pub fn scalars_from_device_mont(
        &self,
        mont: &CudaSlice<u32>,
        len: usize,
    ) -> Result<ScalarBuf, ProveError> {
        kernel_range(0, len, SCALAR_WORDS)?;
        if mont.len() < len * SCALAR_WORDS {
            return Err(bad(format!(
                "Montgomery buffer holds {} words; {len} elements need {}",
                mont.len(),
                len * SCALAR_WORDS
            )));
        }
        let out = self.alloc_words(len.max(1) * SCALAR_WORDS)?;
        let n = len as u32;
        let cfg = self.k.mont_to_std.cfg_1d(len, WIDE_BLOCK);
        let mut lb = self.stream.launch_builder(&self.k.mont_to_std.f);
        lb.arg(mont).arg(&out).arg(&n);
        // SAFETY: three parameters bound in order and with matching types; `mont` was
        // checked above to hold at least `len` elements and `out` was allocated with exactly
        // that many; the kernel's `gid < len` guard covers the tail block.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_mont_to_std", e))?;
        self.stream
            .synchronize()
            .map_err(|e| drv("synchronize msm_mont_to_std", e))?;
        Ok(ScalarBuf {
            buf: out,
            len,
            general_prefix: None,
        })
    }

    /// Every allocation in this module goes through here, and none of it is zeroed.
    ///
    /// `cudaMalloc` hands back the previous tenant's bytes, so whatever reads a buffer has
    /// to have written it first; the module docs list who writes what. The two buffers an
    /// algorithm needs to start at zero, the count histogram and the buckets, are cleared by
    /// their own kernels, which an allocator's zeroing would only duplicate. The `max(1)` is
    /// because `cuMemAlloc` of zero bytes is documented to fail with
    /// `CUDA_ERROR_INVALID_VALUE`, and an empty MSM reaches here.
    ///
    /// With an arena ([`Self::with_arena`]) the buffer is a reserved one, possibly longer
    /// than `words`; every kernel is bounded by the plan rather than by the buffer, and
    /// [`Self::msm_batch`] hands it back.
    fn scratch(&self, words: usize) -> Result<CudaSlice<u32>, ProveError> {
        let mut buf = match &self.arena {
            None => self.alloc_words(words)?,
            Some(arena) => {
                allocation_words(words)?;
                let want = words.max(1);
                let mut bufs = arena.lock().unwrap_or_else(|e| e.into_inner());
                let fit = bufs
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.len() >= want)
                    .min_by_key(|(_, b)| b.len())
                    .map(|(i, _)| i)
                    .ok_or_else(|| {
                        bad(format!(
                            "MSM scratch: a batch asked for {want} words, which no buffer \
                             reserved at construction holds"
                        ))
                    })?;
                bufs.swap_remove(fit)
            }
        };
        if poison() {
            let bytes = buf.len() * 4;
            let (ptr, _record) = buf.device_ptr_mut(&self.stream);
            // SAFETY: `ptr` is `buf`'s own allocation, live for this call, `bytes` long, and
            // issued on the stream every kernel that reads it runs on. Any byte pattern is a
            // valid `u32`.
            unsafe {
                cudarc::driver::result::memset_d8_async(ptr, POISON, bytes, self.stream.cu_stream())
            }
            .map_err(|e| drv("poison MSM scratch", e))?;
        }
        Ok(buf)
    }

    fn alloc_words(&self, words: usize) -> Result<CudaSlice<u32>, ProveError> {
        allocation_words(words)?;
        // SAFETY: the memory is uninitialised, which `scratch`'s contract allows: every
        // buffer is written by a kernel before one reads it.
        unsafe { self.stream.alloc::<u32>(words.max(1)) }
            .map_err(|e| drv("allocate MSM scratch", e))
    }

    /// Queue a copy of the first `words` of `buf` into a page-locked buffer of
    /// [`Self::pinned`], the smallest that holds them or a new one. The copy is
    /// asynchronous because its destination is page-locked, and the event recorded
    /// behind it says when it has run.
    fn read_back(&self, buf: &CudaSlice<u32>, words: usize) -> Result<PinnedWords, ProveError> {
        if words > buf.len() {
            return Err(bad(format!(
                "readback of {words} words from a buffer of {}",
                buf.len()
            )));
        }
        let fit = {
            let mut pool = self.pinned.lock().unwrap_or_else(|e| e.into_inner());
            pool.iter()
                .enumerate()
                .filter(|(_, p)| p.buf.len() >= words)
                .min_by_key(|(_, p)| p.buf.len())
                .map(|(i, _)| i)
                .map(|i| pool.swap_remove(i))
        };
        let mut pinned = match fit {
            Some(p) => p,
            None => Pinned {
                // SAFETY: the memory is uninitialised and any byte pattern is a valid
                // `u32`; nothing reads past the words a copy wrote.
                buf: unsafe {
                    self.ctx
                        .alloc_pinned::<u32>(words.next_power_of_two().max(PINNED_MIN_WORDS))
                }
                .map_err(|e| drv("allocate pinned MSM readback", e))?,
                copied: self
                    .ctx
                    .new_event(None)
                    .map_err(|e| drv("create MSM readback event", e))?,
            },
        };
        if words != 0 {
            let view = buf.slice(..words);
            let (src, _record_src) = view.device_ptr(&self.stream);
            // SAFETY: the buffer is used with this stream alone.
            let (dst, _record_dst) = unsafe { pinned.buf.stream_synced_mut_slice(&self.stream) };
            // `CudaStream::memcpy_dtoh` copies the destination's length, not the source's,
            // and a pooled buffer is longer than the prefix asked for.
            // SAFETY: `src` is `words` words of `buf`'s live allocation and `dst` holds at
            // least as many, page-locked until the pool drops it.
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(
                    &mut dst[..words],
                    src,
                    self.stream.cu_stream(),
                )
            }
            .map_err(|e| drv("download MSM points", e))?;
            // The buffer's own event is recorded only on a context with several streams.
            pinned
                .copied
                .record(&self.stream)
                .map_err(|e| drv("record MSM readback event", e))?;
        }
        Ok(PinnedWords { pinned, words })
    }

    /// A finished batch's buffers back into the arena, or freed without one.
    fn recycle(&self, plans: Vec<Plan<'_>>, outs: Vec<Outputs>) {
        let Some(arena) = &self.arena else {
            return;
        };
        let mut bufs = arena.lock().unwrap_or_else(|e| e.into_inner());
        for p in plans {
            bufs.extend([p.counts, p.cursor, p.entries]);
        }
        for o in outs {
            for f in o.folds {
                bufs.extend([f.pts, f.rows]);
            }
            bufs.extend([o.buckets, o.spill_pts, o.spill_rows, o.window_sums]);
            bufs.extend(o.ones);
        }
    }

    // -----------------------------------------------------------------------
    // Running MSMs
    // -----------------------------------------------------------------------

    /// One MSM. Convenience wrapper over [`Self::msm_batch`]; the proving path should use
    /// the batch, which shares one digit pipeline across the three MSMs that read the whole
    /// witness.
    pub fn msm(&self, job: Job<'_>) -> Result<MsmResult, ProveError> {
        let out = self.msm_batch(std::slice::from_ref(&job))?;
        out.into_iter()
            .next()
            .ok_or_else(|| bad("msm_batch returned no result for one job"))
    }

    /// The constant-work kernels, or why this object cannot run a constant-work plan.
    /// Checked before anything is queued: the reduce of a module without them has no
    /// projective branch, so a plan that reached it would be combined as XYZZ.
    fn constant_kernels(&self, g: Group) -> Result<&ConstantKernels, ProveError> {
        self.k.group(g).constant.as_ref().ok_or_else(|| {
            bad("constant work needs a module from CudaMsm::compile_with(.., Work::Constant)")
        })
    }

    /// Every MSM in one stream, one synchronize, a readback a job behind its launches.
    ///
    /// Jobs that share a scalar buffer, offset and length share their digit pipeline: the A,
    /// B-in-G2 and B-in-G1 MSMs all run over the whole witness, so the counting sort runs
    /// once for the three of them and only the point stages repeat. `launch_digits`
    /// issues four launches a plan, so five unshared jobs would be twenty and three plans
    /// are twelve: that removes eight of the twenty digit launches and, more to the point,
    /// two thirds of the scatter's memory traffic.
    pub fn msm_batch(&self, jobs: &[Job<'_>]) -> Result<Vec<MsmResult>, ProveError> {
        let _plan = self.plan_guard();
        self.batch(jobs)
    }

    /// [`Self::msm_batch`] under a [`Self::plan_guard`] the caller holds.
    fn batch(&self, jobs: &[Job<'_>]) -> Result<Vec<MsmResult>, ProveError> {
        self.batch_then(jobs, self.vram_budget()?, &mut || ())
    }

    /// [`Self::batch`] against `budget`, a [`Self::vram_budget`] taken under the same plan
    /// guard, with `queued` run on the host once every launch is queued and before the
    /// wait, so beside the device's work rather than ahead of it.
    fn batch_then(
        &self,
        jobs: &[Job<'_>],
        budget: Option<u64>,
        queued: &mut dyn FnMut(),
    ) -> Result<Vec<MsmResult>, ProveError> {
        // Owned out here so the scratch goes back to an arena on every return, an error
        // included.
        let (mut plans, mut outs) = (Vec::new(), Vec::new());
        let result = self.run_batch(jobs, budget, &mut plans, &mut outs, queued);
        self.recycle(plans, outs);
        let out = result?;
        trace_memory(&self.ctx, &self.stream, "after MSM scratch recycle")
            .map_err(|e| drv("trace recycled MSM memory", e))?;
        Ok(out)
    }

    fn run_batch<'a>(
        &self,
        jobs: &[Job<'a>],
        budget: Option<u64>,
        plans: &mut Vec<Plan<'a>>,
        outs: &mut Vec<Outputs>,
        queued: &mut dyn FnMut(),
    ) -> Result<Vec<MsmResult>, ProveError> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        if self.work == Work::Constant {
            self.constant_kernels(Group::G1)?;
        }

        for job in jobs {
            let (scalars, soff, n) = job.scalars();
            let (_, bases_len, boff) = job.bases();
            let span = job_span(&scalars, n)?;
            validate_job_ranges(soff, span, scalars.len, boff, bases_len)?;
            kernel_range(soff, span, SCALAR_WORDS)?;
            kernel_range(boff, span, G2_WORDS)?;
            if n > (1usize << 31) {
                return Err(bad("MSM point index exceeds packed 31-bit range"));
            }
        }

        if memory_trace_enabled() {
            eprintln!(
                "cuda memory MSM batch: jobs {}, requested {} bytes, arena {}",
                jobs.len(),
                self.batch_bytes(jobs)?,
                self.arena.is_some(),
            );
        }
        if let Some(budget) = budget {
            let need = self.batch_bytes(jobs)?;
            if need > budget {
                return Err(too_big(need, budget, "an MSM batch"));
            }
        }
        #[cfg(test)]
        let _flight = match self.arena {
            None => InFlight::new(&self.activity, self.batch_bytes(jobs)?),
            Some(_) => InFlight::new(&self.activity, 0),
        };

        // The start event is recorded before anything is allocated, so a stream-ordered
        // allocation that waits on the pool is inside the span rather than hidden.
        //
        // The events are created per call rather than kept on `self`. Two concurrent proofs
        // sharing one `CudaMsm` would otherwise record into the same pair and read each
        // other's numbers; `cuEventCreate` is far cheaper than a single MSM, so the
        // allocation is not worth pooling at this granularity. `CU_EVENT_DEFAULT`, not
        // `new_event(None)`, whose default is `CU_EVENT_DISABLE_TIMING`: such an event
        // records fine and then fails at `elapsed_ms`, turning a measurement into an error
        // at the end of an otherwise correct proof.
        let ev = |what: &str| {
            self.ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(|e| drv(what, e))
        };
        let start = ev("create MSM start event")?;
        let end = ev("create MSM end event")?;

        start
            .record(&self.stream)
            .map_err(|e| drv("record MSM start event", e))?;
        let t_start = Instant::now();

        // ---- plan ----
        let mixes = plan_mixes(jobs);
        let mut by_key: HashMap<(usize, usize, usize, usize, usize), usize> = HashMap::new();
        let mut job_plan = Vec::with_capacity(jobs.len());

        for job in jobs {
            let (scalars, soff, n) = job.scalars();
            // Identity of the borrowed `CudaSlice` handle, not of its contents and not of
            // the device allocation underneath it: two `Scalars` borrowing distinct handles
            // onto one allocation get separate plans, which is a missed share and never a
            // wrong answer. Two jobs share a plan exactly when they name the same handle
            // over the same range, through the same index run.
            let key = plan_key(&scalars, soff, n);
            let idx = match by_key.get(&key) {
                Some(&i) => i,
                None => {
                    let i = plans.len();
                    plans.push(Plan::new(self, scalars, soff, n, mixes[&key])?);
                    by_key.insert(key, i);
                    i
                }
            };
            job_plan.push(idx);
        }

        outs.reserve(jobs.len());
        for (i, job) in jobs.iter().enumerate() {
            outs.push(Outputs::new(self, job, &plans[job_plan[i]])?);
        }

        if memory_trace_enabled() {
            for (i, plan) in plans.iter().enumerate() {
                eprintln!(
                    "cuda memory MSM plan {i}: {:?}, buffers {:?} words",
                    plan.geometry,
                    [plan.counts.len(), plan.cursor.len(), plan.entries.len()],
                );
            }
            for (i, (job, out)) in jobs.iter().zip(outs.iter()).enumerate() {
                let plan = &plans[job_plan[i]];
                let mut allocated = Vec::new();
                for fold in &out.folds {
                    allocated.extend([fold.pts.len(), fold.rows.len()]);
                }
                allocated.extend([
                    out.buckets.len(),
                    out.spill_pts.len(),
                    out.spill_rows.len(),
                    out.window_sums.len(),
                ]);
                if let Some(ones) = &out.ones {
                    allocated.push(ones.len());
                }
                eprintln!(
                    "cuda memory MSM job {i}: plan {}, group {:?}, requested {:?}, allocated {allocated:?} words",
                    job_plan[i], job.group(), output_words(plan, job.group().words())?,
                );
            }
            trace_memory(&self.ctx, &self.stream, "after MSM batch allocation")
                .map_err(|e| drv("trace MSM batch memory", e))?;
        }

        // ---- launch ----
        for p in plans.iter() {
            self.launch_digits(p)?;
        }
        // Each job's partials are copied out behind its own launches, so the host has
        // them while the device is still on the jobs after it.
        let mut readbacks = Readbacks {
            msm: self,
            bufs: Vec::with_capacity(jobs.len()),
        };
        for (i, (job, out)) in jobs.iter().zip(outs.iter()).enumerate() {
            let plan = &plans[job_plan[i]];
            self.launch_points(job, out, plan)?;
            readbacks.bufs.push(out.queue_readback(self, plan)?);
        }
        end.record(&self.stream)
            .map_err(|e| drv("record MSM end event", e))?;
        queued();

        // ---- combine ----
        // A job's partials are waited for one job at a time, and its Horner pass runs
        // beside the device's work on the next job.
        let combined: Result<Vec<MsmResult>, ProveError> = outs
            .iter()
            .zip(&readbacks.bufs)
            .enumerate()
            .map(|(i, (out, readback))| out.combine(&plans[job_plan[i]], readback))
            .collect();

        // The one wait on the stream, which the last job's partials already were. It stays
        // ahead of every return from here, so no scratch is handed back under a kernel.
        self.stream
            .synchronize()
            .map_err(|e| drv("synchronize stages 5-9", e))?;
        let results = combined?;
        let device_us = elapsed_us(&start, &end)?;
        self.last_device_us.store(device_us, Ordering::Relaxed);
        // What the host spent past the device's span, the last job's Horner pass above all.
        self.last_combine_us.store(
            (t_start.elapsed().as_micros() as u64).saturating_sub(device_us),
            Ordering::Relaxed,
        );

        Ok(results)
    }

    /// Stages 5 to 9 for one proof, in the order [`MsmOutputs`] declares them.
    ///
    /// `h` must be what this circuit's `compute_h` returned. A [`HPoly::Device`] tagged for
    /// this backend is read in place, which is the whole reason the stage boundary carries a
    /// handle instead of a `Vec<Fr>`: `H` is `domain_size` scalars, up to 8 MB at 2^18, and
    /// pulling it down only to push it back up is two PCIe crossings for nothing. A handle
    /// tagged for a different backend is an error rather than a panic, because the caller
    /// mixing two backends is a recoverable mistake and dereferencing another backend's
    /// pointer is not.
    ///
    /// The five MSMs are one batch when its scratch fits the device memory free now (see
    /// [`Self::with_vram_limit`]). When it does not, they run as the batches of
    /// `resident_schedule` in the longest runs that fit, and the runs' results are summed;
    /// when not even a run of 1024 points fits, the proof is refused before anything is
    /// allocated.
    pub fn msms(
        &self,
        witness: &[Fr],
        h: &HPoly,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        self.msms_reserved(witness, h, t, self.reserve()?)
    }

    /// The plan guard and the memory budget a batch is sized against, taken together so
    /// no other batch allocates between the query and the allocation. Taken with the
    /// stream idle, since the query waits for it; [`Self::msms_reserved`] then plans and
    /// queues without another wait.
    pub(crate) fn reserve(&self) -> Result<Reservation<'_>, ProveError> {
        let plan = self.plan_guard();
        let budget = self.vram_budget()?;
        Ok(Reservation {
            _plan: plan,
            budget,
        })
    }

    /// [`Self::msms`] under `reserved`. `h` may still be in flight on this stream: every
    /// launch here is queued behind it, and the host waits only for the results.
    pub(crate) fn msms_reserved(
        &self,
        witness: &[Fr],
        h: &HPoly,
        t: &mut StageTimings,
        reserved: Reservation<'_>,
    ) -> Result<MsmOutputs, ProveError> {
        if witness.len() != self.n_vars {
            return Err(ProveError::WitnessLength {
                got: witness.len(),
                want: self.n_vars,
            });
        }
        let Reservation { _plan, budget } = reserved;

        let t0 = Instant::now();
        // Held only so the borrow in `h_scalars` outlives the batch.
        let h_owned: Option<ScalarBuf>;
        let h_scalars = match h.require_handle::<HHandle>(TAG)? {
            None => {
                let HPoly::Host(v) = h else {
                    unreachable!("require_handle returns None only for a host vector")
                };
                h_owned = Some(self.upload_scalars(v)?);
                h_owned.as_ref().expect("just assigned Some").as_scalars()
            }
            Some(handle) => {
                // `h_std`, never `h_mont`. A window digit of a Montgomery representative is
                // a digit of `a*R mod r`, a different number, and the proof would be wrong
                // by a factor of R with nothing else to go on.
                Scalars::device_std(handle.h_std(), h.len())?.dense()
            }
        };
        let h_upload_us = t0.elapsed().as_micros() as u64;

        let n = witness.len();
        let l_off = self.n_public + 1;
        let l_n = self.l.len();
        // Not clamped to `h_query.len()`. A domain size that disagrees with section 9 is a
        // key or a stage-4 bug, and `msm_batch`'s bounds check names both lengths; silently
        // truncating would drop the tail of `H` and produce a proof that only fails at
        // verification.
        let h_n = h_scalars.len();
        // The five MSMs over the witness scalars `w`, `queued` as in `batch_then`.
        let run = |w: Scalars<'_>,
                   budget: Option<u64>,
                   queued: &mut dyn FnMut()|
         -> Result<MsmOutputs, ProveError> {
            let (wa, a_n, _) = w.select(self.a_live.as_ref(), 0..n);
            let (wb, b_n, _) = w.select(self.b_live.as_ref(), 0..n);
            let jobs = vec![
                Job::G1(JobG1 {
                    bases: &self.a,
                    base_off: 0,
                    scalars: wa,
                    scalar_off: 0,
                    n: a_n,
                }),
                Job::G2(JobG2 {
                    bases: &self.b_g2,
                    base_off: 0,
                    scalars: wb,
                    scalar_off: 0,
                    n: b_n,
                }),
                Job::G1(JobG1 {
                    bases: &self.b_g1,
                    base_off: 0,
                    scalars: wb,
                    scalar_off: 0,
                    n: b_n,
                }),
                Job::G1(JobG1 {
                    bases: &self.l,
                    base_off: 0,
                    scalars: w,
                    scalar_off: l_off,
                    n: l_n,
                }),
                Job::G1(JobG1 {
                    bases: &self.h,
                    base_off: 0,
                    scalars: h_scalars,
                    scalar_off: 0,
                    n: h_n,
                }),
            ];
            // One batch when the five fit the device memory, which is every key the
            // benchmarks run; otherwise the batches `resident_schedule` lists, in the
            // longest runs that fit.
            match budget {
                Some(b) if self.batch_bytes(&jobs)? > b => {
                    let len = self.fit_runs(w, h_scalars, h_n, n.max(h_n), b)?;
                    self.run_schedule(w, h_scalars, h_n, len)
                }
                _ => {
                    let out = self.batch_then(&jobs, budget, queued)?;
                    self.last_runs.store(1, Ordering::Relaxed);
                    Ok(MsmOutputs {
                        a_g1: out[0].g1()?,
                        b_g2: out[1].g2()?,
                        b_g1: out[2].g1()?,
                        l_g1: out[3].g1()?,
                        h_g1: out[4].g1()?,
                    })
                }
            }
        };
        // The fallback: the witness packed and uploaded again, when the handle cannot
        // vouch for the copy it holds.
        let upload = || -> Result<(MsmOutputs, u64), ProveError> {
            let t0 = Instant::now();
            let owned = self.upload_scalars(witness)?;
            let upload_us = t0.elapsed().as_micros() as u64;
            // Asked again: the refused batch has freed its scratch and this upload is new.
            Ok((
                run(owned.as_scalars(), self.vram_budget()?, &mut || ())?,
                upload_us,
            ))
        };

        // The witness the gather already uploaded is reused when `h` is our own device
        // handle and can vouch (length + limb fold) that it was computed from this very
        // witness; then the standard-form copy `compute_h` converted on device serves
        // stages 5-8 with no second PCIe transfer and no host-side re-pack. The fold is a
        // pass over the whole witness, so it is taken once the batch is queued, beside the
        // device's work, and a batch over a copy it then refuses is thrown away and run
        // again from the plain upload, as any other doubt is.
        // `G16_CUDA_WITNESS_REUSE=0` forces the fallback.
        let claim = h
            .device_handle::<HHandle>(TAG)
            .and_then(|hd| Some((hd, hd.witness_std_claim(witness.len())?)));
        let ones_dev;
        let (out, upload_us) = match claim {
            Some((hd, (buf, prefix, ones))) => {
                let w = match ones {
                    _ if self.work == Work::Constant => Scalars::device_std(buf, witness.len())?,
                    // A few kilobytes beside the batch, outside the budget it was sized by.
                    Some(ones) => {
                        ones_dev = if ones.is_empty() {
                            self.stream.alloc_zeros::<u32>(1)
                        } else {
                            self.stream.clone_htod(ones)
                        }
                        .map_err(|e| drv("upload the witness's ones", e))?;
                        Scalars::device_std_with_prefix(buf, witness.len(), prefix)?
                            .with_ones(ones, &ones_dev)
                    }
                    // A constant-work handle did not look for ones; the ones pass scans.
                    None => Scalars::device_std_with_prefix(buf, witness.len(), prefix)?,
                };
                let ones_bytes = ones.map_or(0, |o| 4 * o.len() as u64);
                let budget = budget.map(|b| b.saturating_sub(ones_bytes));
                let mut held = None;
                let out = run(w, budget, &mut || held = Some(hd.holds(witness)))?;
                if held.unwrap_or_else(|| hd.holds(witness)) {
                    (out, 0)
                } else {
                    upload()?
                }
            }
            None => upload()?,
        };

        // Host launch time is not added: the launches are asynchronous, so it overlaps the
        // device work the event pair already counted. What is added is the two things that
        // genuinely happen with the device idle. One event pair over each batch, so
        // `msm_split` stays `None`.
        t.msm_us += h_upload_us + upload_us + self.last_device_us() + self.last_combine_us();

        Ok(out)
    }

    /// The longest run of at most `cap` points whose every batch in [`resident_schedule`]
    /// fits `budget`, or the refusal when even [`MIN_RUN`] does not.
    fn fit_runs(
        &self,
        w: Scalars<'_>,
        h: Scalars<'_>,
        h_len: usize,
        cap: usize,
        budget: u64,
    ) -> Result<usize, ProveError> {
        let need = |run: usize| -> Result<u64, ProveError> {
            let mut most = 0;
            for (stage, off, n) in resident_schedule(self.n_vars, self.l.len(), h_len, run)? {
                most = most.max(self.batch_bytes(&self.run_jobs(stage, off, n, w, h))?);
            }
            Ok(most)
        };
        let run = fit_run(cap, budget, need)?.map_err(|need| {
            too_big(
                need,
                budget,
                &format!("an MSM cut into runs of {MIN_RUN} points"),
            )
        })?;
        if memory_trace_enabled() {
            eprintln!("cuda memory MSM selected run: cap {cap}, run {run}, budget {budget} bytes");
        }
        Ok(run)
    }

    /// The jobs of one batch of [`resident_schedule`]: a run of the witness is A and both B,
    /// both B sharing their digit plan and A too when the key has no [`Live`] index; L and
    /// H are a batch a run.
    fn run_jobs<'a>(
        &'a self,
        stage: Resident,
        off: usize,
        n: usize,
        w: Scalars<'a>,
        h: Scalars<'a>,
    ) -> Vec<Job<'a>> {
        let g1 = |bases, scalars, scalar_off| {
            Job::G1(JobG1 {
                bases,
                base_off: off,
                scalars,
                scalar_off,
                n,
            })
        };
        let (wa, a_n, a_off) = w.select(self.a_live.as_ref(), off..off + n);
        let (wb, b_n, b_off) = w.select(self.b_live.as_ref(), off..off + n);
        let g1_live = |bases, scalars, off, n| {
            Job::G1(JobG1 {
                bases,
                base_off: off,
                scalars,
                scalar_off: off,
                n,
            })
        };
        match stage {
            Resident::Witness => vec![
                g1_live(&self.a, wa, a_off, a_n),
                Job::G2(JobG2 {
                    bases: &self.b_g2,
                    base_off: b_off,
                    scalars: wb,
                    scalar_off: b_off,
                    n: b_n,
                }),
                g1_live(&self.b_g1, wb, b_off, b_n),
            ],
            Resident::L => vec![g1(&self.l, w, self.n_public + 1 + off)],
            Resident::H => vec![g1(&self.h, h, off)],
        }
    }

    /// The batches [`resident_schedule`] lists for runs of `run` points, one after another,
    /// each run's result added into the total.
    fn run_schedule(
        &self,
        w: Scalars<'_>,
        h: Scalars<'_>,
        h_len: usize,
        run: usize,
    ) -> Result<MsmOutputs, ProveError> {
        let mut out = MsmOutputs {
            a_g1: G1Projective::zero(),
            b_g2: G2Projective::zero(),
            b_g1: G1Projective::zero(),
            l_g1: G1Projective::zero(),
            h_g1: G1Projective::zero(),
        };
        let (mut device_us, mut combine_us, mut runs) = (0, 0, 0);
        for (stage, off, n) in resident_schedule(self.n_vars, self.l.len(), h_len, run)? {
            let r = self.batch(&self.run_jobs(stage, off, n, w, h))?;
            match stage {
                Resident::Witness => {
                    out.a_g1 += r[0].g1()?;
                    out.b_g2 += r[1].g2()?;
                    out.b_g1 += r[2].g1()?;
                }
                Resident::L => out.l_g1 += r[0].g1()?,
                Resident::H => out.h_g1 += r[0].g1()?,
            }
            device_us += self.last_device_us();
            combine_us += self.last_combine_us();
            runs += 1;
        }
        self.last_device_us.store(device_us, Ordering::Relaxed);
        self.last_combine_us.store(combine_us, Ordering::Relaxed);
        self.last_runs.store(runs, Ordering::Relaxed);
        Ok(out)
    }

    /// Stages 5 to 9 when the standard-form witness and `H` are already on the device, every
    /// MSM cut into runs of at most `chunk` points: the batches [`resident_schedule`] lists,
    /// run one after another. A run of the witness is one batch of A and both B, planned as
    /// [`Self::msms`] plans them; L and H are a batch a run.
    ///
    /// A batch's scratch is then bounded by the run rather than by the key. Unchunked, a
    /// 2^24 key's five MSMs ask for about 25 GB of entries and spill slots at once; in runs
    /// of 2^22 the largest batch asks for 3 GB, which [`resident_scratch`] reserves.
    ///
    /// Nothing is classified on the host, so every scalar counts as general and the plans
    /// are the same for every witness of this shape. That costs no work, as the digit
    /// pipeline drops zeros and the ones pass takes ones whatever the plan's size, and it is
    /// what makes a reservation made before any witness exists exact.
    pub(crate) fn msms_resident(
        &self,
        witness_std: &CudaSlice<u32>,
        h_std: &CudaSlice<u32>,
        h_len: usize,
        chunk: usize,
    ) -> Result<MsmOutputs, ProveError> {
        let w = Scalars::device_std(witness_std, self.n_vars)?;
        let h = Scalars::device_std(h_std, h_len)?.dense();
        let _plan = self.plan_guard();
        // With an arena the runs are the ones it was sized for. Without one, `chunk` is a cap
        // and a device with less free cuts shorter runs.
        let run = match self.vram_budget()? {
            None => chunk,
            Some(b) => self.fit_runs(w, h, h_len, chunk, b)?,
        };
        self.run_schedule(w, h, h_len, run)
    }

    // -----------------------------------------------------------------------
    // Launches
    // -----------------------------------------------------------------------

    /// Everything that depends only on the scalars: clear the histogram, count, scan,
    /// scatter. Shared by every job that reads the same scalar range.
    ///
    /// Buffers the kernels *write* are bound as shared references, not `&mut`. `cudarc`'s
    /// `&mut CudaSlice` argument form exists only to record read/write events, and those are
    /// recorded only when the context is in multi-stream mode; everything here is issued in
    /// order on one stream, which is what actually orders it. The Metal encoder binds the
    /// same way (`set_buffer` takes `&Buffer` for both directions), and taking `&mut` would
    /// make the plan sharing inexpressible, since three jobs read one plan's `cursor` while
    /// their own kernels write their own buckets.
    fn launch_digits(&self, p: &Plan<'_>) -> Result<(), ProveError> {
        self.launch_count(p)?;
        self.launch_scan(p)?;
        self.launch_scatter(p)
    }

    /// Zero the histogram and count every digit into it.
    fn launch_count(&self, p: &Plan<'_>) -> Result<(), ProveError> {
        let params = p.params();
        let rows = p.rows();

        // `msm_count` accumulates onto the histogram with `atomicAdd`, so it must start at
        // zero, and the allocation is not zeroed: this is the only thing that zeroes it.
        // So does `msm_scan` onto the wide-row count after it.
        let len = (rows + 1) as u32;
        let cfg = self.k.zero_u32.cfg_1d(rows + 1, WIDE_BLOCK);
        let mut lb = self.stream.launch_builder(&self.k.zero_u32.f);
        lb.arg(&p.counts).arg(&len);
        // SAFETY: two parameters in order; `counts` was allocated with at least `rows + 1`
        // words and the kernel guards `gid < len`.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch zero_u32", e))?;

        let cfg = self.k.count.cfg_1d(p.n, POINT_BLOCK);
        let (live, indexed) = self.live_arg(p);
        let mut lb = self.stream.launch_builder(&self.k.count.f);
        lb.arg(p.scalars)
            .arg(&p.counts)
            .arg(&params)
            .arg(&live)
            .arg(&indexed);
        // SAFETY: five parameters in order; the scalar range, through the index when there
        // is one, was bounds checked in `msm_batch`, and an index run holds `n` positions;
        // real and dummy row indices are bounded by the checked geometry, and `counts`
        // holds exactly `rows` words.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_count", e))?;
        Ok(())
    }

    /// One block per window, and at most `SCAN_TG` threads because that is the length of
    /// the kernel's shared array.
    fn launch_scan(&self, p: &Plan<'_>) -> Result<(), ProveError> {
        let params = p.params();
        let cfg = self.k.scan.cfg_blocks(p.n_windows, SCAN_TG);
        let mut lb = self.stream.launch_builder(&self.k.scan.f);
        lb.arg(&p.counts).arg(&p.cursor).arg(&params);
        // SAFETY: three parameters in order; the grid is exactly `n_windows` blocks, which
        // is what the kernel's `blockIdx.x` indexes, and both arrays hold
        // `rows` words, including the constant-work dummy rows.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_scan", e))?;
        Ok(())
    }

    /// The windows in as many serial launches as keep each one's rows under the
    /// scatter split (see [`scatter_rows_for`]); one launch when they all fit.
    fn launch_scatter(&self, p: &Plan<'_>) -> Result<(), ProveError> {
        let params = p.params();
        let windows = scatter_windows(
            self.shapes.scatter_rows,
            p.n_buckets + p.dummy_rows,
            p.n_windows,
        );
        let cfg = self.k.scatter.cfg_1d(p.n, POINT_BLOCK);
        let (live, indexed) = self.live_arg(p);
        for w_lo in (0..p.n_windows).step_by(windows) {
            let (w_lo, w_hi) = (w_lo as u32, (w_lo + windows).min(p.n_windows) as u32);
            let mut lb = self.stream.launch_builder(&self.k.scatter.f);
            lb.arg(p.scalars)
                .arg(&p.cursor)
                .arg(&p.entries)
                .arg(&params)
                .arg(&w_lo)
                .arg(&w_hi)
                .arg(&live)
                .arg(&indexed);
            // SAFETY: eight parameters in order. `entries` holds `n_windows * cap` records
            // and `cap` bounds each window: variable work emits at most one per general
            // scalar, constant work exactly one per scalar, including zero digits. The
            // window ranges tile `0..n_windows` exactly once.
            unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_scatter", e))?;
        }
        Ok(())
    }

    /// The index arguments of `msm_count`, `msm_scatter` and `msm_ones_*`: the plan's index
    /// run and 1,
    /// or a one-word buffer the kernels never read and 0.
    fn live_arg<'b>(&'b self, p: &Plan<'b>) -> (CudaView<'b, u32>, u32) {
        match p.index {
            Some(i) if !i.positions.is_empty() => (i.buf.slice(i.off..), 1),
            _ => (self.no_index.slice(0..), 0),
        }
    }

    /// The point stages of one job: clear, accumulate, merge, reduce, ones.
    ///
    /// Split into one method per phase so the flatness probe in the tests can time each on
    /// its own; a proof runs them back to back on the stream with no wait between.
    fn launch_points(&self, job: &Job<'_>, out: &Outputs, p: &Plan<'_>) -> Result<(), ProveError> {
        let params = self.point_params(out, p);
        // A legacy override never weakens a constant-work plan.
        if p.dummy_rows == 0 && legacy_accumulate() {
            self.launch_legacy(job, out, p, &params)?;
        } else {
            self.launch_clear(job, out, p, &params)?;
            self.launch_accumulate(job, out, p, &params)?;
            self.launch_merge(job, out, p, &params)?;
        }
        self.launch_reduce(job, out, p, &params)?;
        self.launch_ones(job, out, p, &params)
    }

    fn point_params(&self, out: &Outputs, p: &Plan<'_>) -> MsmParams {
        let mut params = p.params();
        params.base_off = out.base_off as u32;
        params.ones_groups = out.ones_groups as u32;
        params
    }

    /// `G16_CUDA_MSM_LEGACY_ACC=1` on a variable-work plan: one thread per bucket, no
    /// clear and no merge, since every bucket is written in full.
    fn launch_legacy(
        &self,
        job: &Job<'_>,
        out: &Outputs,
        p: &Plan<'_>,
        params: &MsmParams,
    ) -> Result<(), ProveError> {
        let acc = &self.k.group(job.group()).accumulate;
        let cfg = acc.cfg_1d(p.rows(), POINT_BLOCK);
        let mut lb = self.stream.launch_builder(&acc.f);
        lb.arg(&p.entries)
            .arg(job.bases().0)
            .arg(&p.counts)
            .arg(&p.cursor)
            .arg(&out.buckets)
            .arg(params);
        // SAFETY: six parameters in order; one thread owns one bucket row exclusively,
        // and the kernel guards `row < n_windows * n_buckets`.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_accumulate", e))?;
        #[cfg(test)]
        self.activity
            .legacy_launches
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// A bucket that no slice writes directly still has to read as the identity, which on
    /// the XYZZ encoding means `zz == 0` and on a constant-work plan's packed projective
    /// one means (0 : 1 : 0). The allocation is not zeroed, so this is the only thing that
    /// makes it so.
    fn launch_clear(
        &self,
        job: &Job<'_>,
        out: &Outputs,
        p: &Plan<'_>,
        params: &MsmParams,
    ) -> Result<(), ProveError> {
        if let Some(len) = full_clear_words(self.full_bucket_clear, p, job.group()) {
            if len == 0 {
                return Ok(());
            }
            let zero = &self.k.zero_u32;
            let cfg = zero.cfg_1d(len as usize, WIDE_BLOCK);
            let mut lb = self.stream.launch_builder(&zero.f);
            lb.arg(&out.buckets).arg(&len);
            // SAFETY: two parameters in order; buckets holds at least the active words,
            // len fits u32, and zero_u32 guards gid < len. Same stream as every phase.
            unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bucket zero_u32", e))?;
            return Ok(());
        }
        // A variable-work plan's merges write every row the accumulation does not.
        if p.dummy_rows == 0 {
            return Ok(());
        }
        let clear = &self.k.group(job.group()).clear;
        let cfg = clear.cfg_1d(p.rows(), WIDE_BLOCK);
        let mut lb = self.stream.launch_builder(&clear.f);
        lb.arg(&out.buckets).arg(params);
        // SAFETY: two parameters in order; `buckets` holds `rows` points and the kernel
        // guards `gid < rows`.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_clear", e))?;
        Ok(())
    }

    /// One thread per slice, `gid = w * slices + k`. The surplus threads of the last block
    /// self-guard on `w >= n_windows`. A constant-work plan runs the select-only kernel,
    /// which reads no cursor: the region is full and the slice bounds follow `n`.
    fn launch_accumulate(
        &self,
        job: &Job<'_>,
        out: &Outputs,
        p: &Plan<'_>,
        params: &MsmParams,
    ) -> Result<(), ProveError> {
        let threads = p.n_windows * p.slices;
        let (bases, ..) = job.bases();
        if p.dummy_rows != 0 {
            let seg = &self.constant_kernels(job.group())?.segmented;
            let cfg = seg.cfg_1d(threads, POINT_BLOCK);
            let mut lb = self.stream.launch_builder(&seg.f);
            lb.arg(&p.entries)
                .arg(bases)
                .arg(&out.buckets)
                .arg(&out.spill_pts)
                .arg(&out.spill_rows)
                .arg(params);
            // SAFETY: six parameters in order; the spill arrays hold two slots per slice,
            // which is the maximum one thread writes, and both of a slice's row tags are
            // written on every path. `cap == n` on this plan, so every entry a thread reads
            // is inside its window's region.
            unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_segmented_constant", e))?;
            #[cfg(test)]
            self.activity
                .constant_launches
                .fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let seg = &self.k.group(job.group()).segmented;
        let cfg = seg.cfg_1d(threads, POINT_BLOCK);
        let mut lb = self.stream.launch_builder(&seg.f);
        lb.arg(&p.entries)
            .arg(bases)
            .arg(&p.cursor)
            .arg(&out.buckets)
            .arg(&out.spill_pts)
            .arg(&out.spill_rows)
            .arg(params);
        // SAFETY: seven parameters in order; the spill arrays hold two slots per slice,
        // which is the maximum one thread writes. Every row tag is initialized before
        // an early return; point slots are not zeroed, and the merges read a slot only
        // under a tag that marks it written.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_segmented", e))?;
        #[cfg(test)]
        self.activity
            .segmented_launches
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// The spills back into their buckets: the fixed fold tree on a constant-work plan,
    /// the occupancy-walking merge otherwise.
    fn launch_merge(
        &self,
        job: &Job<'_>,
        out: &Outputs,
        p: &Plan<'_>,
        params: &MsmParams,
    ) -> Result<(), ProveError> {
        let group = job.group();
        if p.dummy_rows != 0 {
            let fold = &self.constant_kernels(group)?.fold;
            let mut in_pts = &out.spill_pts;
            let mut in_rows = &out.spill_rows;
            for level in &out.folds {
                let cfg = fold.cfg_1d(p.n_windows * level.params.groups as usize, POINT_BLOCK);
                let mut lb = self.stream.launch_builder(&fold.f);
                lb.arg(in_pts)
                    .arg(in_rows)
                    .arg(&level.pts)
                    .arg(&level.rows)
                    .arg(&out.buckets)
                    .arg(params)
                    .arg(&level.params);
                // SAFETY: seven arguments match msm_fold_*; checked geometry sizes the slot
                // arrays, the last level included (it sinks its stores there), and every
                // level is ordered on the same stream.
                unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_fold", e))?;
                #[cfg(test)]
                self.activity.fold_launches.fetch_add(1, Ordering::Relaxed);
                in_pts = &level.pts;
                in_rows = &level.rows;
            }
            return Ok(());
        }
        let merge = &self.k.group(group).merge;
        let cfg = merge.cfg_1d(p.rows(), POINT_BLOCK);
        let mut lb = self.stream.launch_builder(&merge.f);
        lb.arg(&out.buckets)
            .arg(&out.spill_pts)
            .arg(&out.spill_rows)
            .arg(&p.counts)
            .arg(&p.cursor)
            .arg(params);
        // SAFETY: six parameters in order; one thread owns one bucket row and only reads
        // the spill slots of the slices its own run overlaps, which are inside the
        // `2 * n_windows * slices` allocated.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_merge", e))?;
        if p.merge_wide_min == 0 {
            return Ok(());
        }
        // A block per row the scan can list, up to a few fills of the card, at most
        // `MERGE_TG` threads, the kernel's shared array. Independent of the launch above:
        // a row's count sends it to exactly one of the two kernels, so they touch disjoint
        // rows of every array they share.
        let wide = &self.k.group(group).merge_wide;
        let cfg = wide.cfg_blocks(p.wide_rows().clamp(1, WIDE_MERGE_BLOCKS), MERGE_TG);
        let mut lb = self.stream.launch_builder(&wide.f);
        lb.arg(&out.buckets)
            .arg(&out.spill_pts)
            .arg(&out.spill_rows)
            .arg(&p.counts)
            .arg(&p.cursor)
            .arg(params);
        // SAFETY: six parameters in order; the blocks stride the scan's list, which holds
        // at most `wide_rows` real rows inside the counts buffer, each with at least
        // `merge_wide_min` entries, and every slot a thread reads is inside the slice range
        // of its row's run.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_merge_wide", e))?;
        Ok(())
    }

    /// `reduce_groups` blocks per window, at most `REDUCE_TG` threads. See `REDUCE_TG`: a
    /// wider block indexes past the end of the kernel's shared array with no diagnostic at
    /// all. Fewer when a block owns fewer buckets; see [`reduce_threads`].
    fn launch_reduce(
        &self,
        job: &Job<'_>,
        out: &Outputs,
        p: &Plan<'_>,
        params: &MsmParams,
    ) -> Result<(), ProveError> {
        let reduce = &self.k.group(job.group()).reduce;
        let cfg = reduce.cfg_blocks(p.window_sums(), reduce_threads(p));
        let mut lb = self.stream.launch_builder(&reduce.f);
        lb.arg(&out.buckets).arg(&out.window_sums).arg(params);
        // SAFETY: three parameters in order; the grid is exactly `n_windows *
        // reduce_groups` blocks, which is what `blockIdx.x` indexes into `window_sums`.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_reduce", e))?;
        Ok(())
    }

    /// Constant work has no ones allocation, launch or readback. In variable work this is
    /// not optional: `msm_count` and `msm_scatter` deliberately drop every scalar equal to
    /// 1, so without this kernel those terms are simply missing from the proof.
    fn launch_ones(
        &self,
        job: &Job<'_>,
        out: &Outputs,
        p: &Plan<'_>,
        params: &MsmParams,
    ) -> Result<(), ProveError> {
        let Some(ones_out) = &out.ones else {
            return Ok(());
        };
        let (ones, (bases, ..)) = (&self.k.group(job.group()).ones, job.bases());
        let cfg = ones.cfg_blocks(out.ones_groups, REDUCE_TG);
        let mut params = *params;
        let (live, indexed) = match (&out.ones_run, job.scalars().0.ones) {
            (Some(run), Some(list)) => {
                params.n = run.len() as u32;
                (list.dev.slice(run.clone()), 2)
            }
            _ => self.live_arg(p),
        };
        let mut lb = self.stream.launch_builder(&ones.f);
        lb.arg(p.scalars)
            .arg(bases)
            .arg(ones_out)
            .arg(&params)
            .arg(&live)
            .arg(&indexed);
        // SAFETY: six parameters in order; the grid is exactly `ones_groups` blocks, which
        // is what `blockIdx.x` indexes into `ones`, and the grid-stride loop is bounded by
        // `p.n`, itself bounds checked against both the scalar and the base vector, through
        // the index when there is one, whose run holds `n` positions. A gather run holds
        // `p.n` positions, each inside the job's checked range.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch msm_ones", e))?;
        #[cfg(test)]
        self.activity.ones_launches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// [`CudaMsm::reserve`]'s plan guard and budget, held for one proof's MSMs.
pub(crate) struct Reservation<'m> {
    _plan: Option<std::sync::MutexGuard<'m, ()>>,
    budget: Option<u64>,
}

// ---------------------------------------------------------------------------
// A digit pipeline: everything that depends only on the scalars.
// ---------------------------------------------------------------------------

struct Plan<'a> {
    geometry: Geometry,
    scalars: &'a CudaSlice<u32>,
    index: Option<Index<'a>>,
    counts: CudaSlice<u32>,
    cursor: CudaSlice<u32>,
    entries: CudaSlice<u32>,
}

impl std::ops::Deref for Plan<'_> {
    type Target = Geometry;
    fn deref(&self) -> &Geometry {
        &self.geometry
    }
}

#[allow(clippy::too_many_arguments)]
fn geometry_for_metadata(
    n: usize,
    scalar_off: usize,
    general: usize,
    index_span: Option<usize>,
    c: u32,
    mix: Mix,
    work: Work,
    shapes: Shapes,
) -> Result<Geometry, ProveError> {
    let sliced = if work == Work::Constant { n } else { general };
    let mut g = Geometry::with_shapes(
        n,
        scalar_off,
        general,
        c,
        slice_len_on(shapes.sms, sliced, c, mix, work),
        work,
        shapes,
    )?;
    // The indexed ones grid follows the original span, not the selected point count.
    if let (Some(span), true) = (index_span, g.ones_groups != 0) {
        g.ones_groups = ones_groups_for(span);
    }
    Ok(g)
}

#[cfg(test)]
#[path = "msm_count_probe.rs"]
pub(crate) mod count_probe;

impl<'a> Plan<'a> {
    /// The shape a plan over `n` scalars from `scalar_off` takes when `mix` jobs share
    /// it, before anything is allocated for it.
    fn geometry(
        msm: &CudaMsm,
        scalars: Scalars<'_>,
        scalar_off: usize,
        n: usize,
        mix: Mix,
    ) -> Result<Geometry, ProveError> {
        kernel_range(scalar_off, n, SCALAR_WORDS)?;
        let general = if msm.work == Work::Constant {
            n
        } else {
            scalars.general_in(&(scalar_off..scalar_off + n))
        };
        let mut g = geometry_for_metadata(
            n,
            scalar_off,
            general,
            scalars.index.map(|i| i.span),
            pick_window_on(msm.shapes.sms, msm.window, general, mix, msm.work),
            mix,
            msm.work,
            msm.shapes,
        )?;
        // Every scalar of a dense buffer counts as general, so the entries hold its ones.
        if msm.work == Work::Variable && scalars.dense && general == n {
            g.ones_in_buckets = true;
            g.ones_groups = 0;
        }
        Ok(g)
    }

    fn new(
        msm: &CudaMsm,
        scalars: Scalars<'a>,
        scalar_off: usize,
        n: usize,
        mix: Mix,
    ) -> Result<Self, ProveError> {
        let geometry = Self::geometry(msm, scalars, scalar_off, n, mix)?;
        Ok(Self {
            counts: msm.scratch(geometry.count_words())?,
            cursor: msm.scratch(geometry.rows())?,
            entries: msm.scratch(checked_words(
                geometry.n_windows * geometry.cap,
                ENTRY_WORDS,
            )?)?,
            geometry,
            scalars: scalars.buf,
            index: scalars.index,
        })
    }
}

impl Geometry {
    /// The kernel's view of this geometry; `base_off` and `ones_groups` are the job's.
    fn params(&self) -> MsmParams {
        MsmParams {
            n: self.n as u32,
            c: self.c,
            n_windows: self.n_windows as u32,
            n_buckets: self.n_buckets as u32,
            cap: self.cap as u32,
            scalar_off: self.scalar_off as u32,
            base_off: 0,
            // The digit kernels read this as whether they drop ones; the point kernels
            // get the job's block count in its place.
            ones_groups: if self.ones_in_buckets { 0 } else { 1 },
            slice_len: self.slice_len as u32,
            slices: self.slices as u32,
            dummy_rows: self.dummy_rows as u32,
            merge_wide_min: self.merge_wide_min as u32,
            reduce_groups: self.reduce_groups as u32,
        }
    }
}

// ---------------------------------------------------------------------------
// A single MSM's point stages and its readback.
// ---------------------------------------------------------------------------

struct FoldScratch {
    params: FoldParams,
    pts: CudaSlice<u32>,
    rows: CudaSlice<u32>,
}

struct Outputs {
    buckets: CudaSlice<u32>,
    spill_pts: CudaSlice<u32>,
    spill_rows: CudaSlice<u32>,
    window_sums: CudaSlice<u32>,
    ones: Option<CudaSlice<u32>>,
    folds: Vec<FoldScratch>,
    ones_groups: usize,
    /// The job's run of its scalars' [`Ones`] list, which its ones pass gathers through,
    /// or `None` when that pass scans every scalar.
    ones_run: Option<Range<usize>>,
    base_off: usize,
    group: Group,
}

impl Outputs {
    fn new(msm: &CudaMsm, job: &Job<'_>, plan: &Plan<'_>) -> Result<Self, ProveError> {
        let (group, (_, _, base_off)) = (job.group(), job.bases());
        let point_words = group.words();
        let (scalars, soff, n) = job.scalars();
        // Under an index the positions are the vector's own, in the run it was picked from,
        // and none past its last live one has a base to add.
        let range = match scalars.index {
            Some(i) => i.start..i.positions.last().map_or(i.start, |&p| p as usize + 1),
            None => soff..soff + n,
        };
        let ones_run = match scalars.ones {
            Some(ones) if plan.ones_groups != 0 && plan.dummy_rows == 0 => {
                let lo = ones.host.partition_point(|&p| (p as usize) < range.start);
                let hi = ones.host.partition_point(|&p| (p as usize) < range.end);
                Some(lo..hi)
            }
            _ => None,
        };
        let ones_groups = match &ones_run {
            Some(r) if r.is_empty() => 0,
            Some(r) => ones_groups_for(r.len()),
            None => plan.ones_groups,
        };
        let rows = plan.rows();
        let mut folds = Vec::new();
        for params in plan.fold_levels() {
            let slots = 2 * plan.n_windows * params.groups as usize;
            folds.push(FoldScratch {
                params,
                pts: msm.scratch(checked_point_words(slots, point_words)?)?,
                rows: msm.scratch(slots)?,
            });
        }
        // Two spill slots per slice: at most one run of a slice continues backwards and at
        // most one continues forwards.
        let spill_slots = plan.spill_slots();
        Ok(Self {
            buckets: msm.scratch(rows * point_words)?,
            spill_pts: msm.scratch(checked_point_words(spill_slots, point_words)?)?,
            spill_rows: msm.scratch(spill_slots)?,
            window_sums: msm.scratch(plan.window_sums() * point_words)?,
            ones: if ones_groups == 0 {
                None
            } else {
                let buf = msm.scratch(ones_groups * point_words)?;
                #[cfg(test)]
                msm.activity
                    .ones_allocations
                    .fetch_add(1, Ordering::Relaxed);
                Some(buf)
            },
            folds,
            ones_groups,
            ones_run,
            base_off,
            group,
        })
    }

    /// Read back `n_windows * reduce_groups + ones_groups` points and finish on the host.
    ///
    /// Each window's partials add first, then Horner over the windows, high to low, `c`
    /// doublings between each. Same order as the CPU backend, so the two agree bit for
    /// bit and not just up to the group law. A few hundred curve additions per proof,
    /// against tens of millions on the device: moving this to the GPU would cost more in
    /// launches than it saves, which is the same place the Metal twin and zkonduit's
    /// Metal MSM both stop.
    /// Queue the copy of this job's reduce partials, and of its ones partials, into
    /// page-locked host memory. Only the words the plan wrote: a buffer from an arena may
    /// be longer.
    fn queue_readback(&self, msm: &CudaMsm, plan: &Plan<'_>) -> Result<Readback, ProveError> {
        let pw = self.group.words();
        let sums = msm.read_back(&self.window_sums, plan.window_sums() * pw)?;
        let ones = match &self.ones {
            Some(ones) => {
                let words = msm.read_back(ones, self.ones_groups * pw)?;
                #[cfg(test)]
                msm.activity.ones_readbacks.fetch_add(1, Ordering::Relaxed);
                Some(words)
            }
            None => None,
        };
        Ok(Readback { sums, ones })
    }

    /// Wait for this job's partials and add them up on the host.
    fn combine(&self, plan: &Plan<'_>, readback: &Readback) -> Result<MsmResult, ProveError> {
        let w = readback.sums.words()?;
        let o = match &readback.ones {
            Some(ones) => ones.words()?,
            None => &[],
        };
        Ok(match self.group {
            Group::G1 => MsmResult::G1(horner(w, o, plan, "G1", PackedXyzzG1::to_projective)?),
            Group::G2 => MsmResult::G2(horner(w, o, plan, "G2", PackedXyzzG2::to_projective)?),
        })
    }
}

/// The smallest page-locked readback buffer, in words: 16 KiB, a G2 job's partials at
/// most widths.
const PINNED_MIN_WORDS: usize = 4096;

/// One device buffer's prefix on its way to the host.
struct PinnedWords {
    pinned: Pinned,
    words: usize,
}

/// A page-locked host buffer and the event behind the last copy into it.
struct Pinned {
    buf: PinnedHostSlice<u32>,
    copied: CudaEvent,
}

impl PinnedWords {
    /// The words, once the copy that fills them has run.
    fn words(&self) -> Result<&[u32], ProveError> {
        if self.words == 0 {
            return Ok(&[]);
        }
        self.pinned
            .copied
            .synchronize()
            .map_err(|e| drv("wait for MSM points", e))?;
        let all = self
            .pinned
            .buf
            .as_slice()
            .map_err(|e| drv("read MSM points", e))?;
        Ok(&all[..self.words])
    }
}

/// What one job reads back: its reduce partials and, with a ones pass, that pass's.
struct Readback {
    sums: PinnedWords,
    ones: Option<PinnedWords>,
}

/// A batch's readbacks, whose buffers go back to [`CudaMsm::pinned`] on every return.
struct Readbacks<'a> {
    msm: &'a CudaMsm,
    bufs: Vec<Readback>,
}

impl Drop for Readbacks<'_> {
    fn drop(&mut self) {
        let mut pool = self.msm.pinned.lock().unwrap_or_else(|e| e.into_inner());
        for r in self.bufs.drain(..) {
            pool.push(r.sums.pinned);
            pool.extend(r.ones.map(|o| o.pinned));
        }
    }
}

/// A partial sum as [`horner`] reads it, for its readback check.
trait Partial: Packed + Default + crate::check::Reduced {
    type F: crate::check::CurveField;
    /// `ZZ` is zero in every word, the identity whatever the other words hold.
    fn at_infinity(&self) -> bool;
    /// The raw-field point. Only after [`crate::check::Reduced::reduced`].
    fn raw(&self) -> Xyzz<Self::F>;
}

impl Partial for PackedXyzzG1 {
    type F = RawFq;
    fn at_infinity(&self) -> bool {
        self.zz.v.iter().all(|&w| w == 0)
    }
    fn raw(&self) -> Xyzz<RawFq> {
        Xyzz {
            x: RawFq::from_fq(&self.x.to_fq()),
            y: RawFq::from_fq(&self.y.to_fq()),
            zz: RawFq::from_fq(&self.zz.to_fq()),
            zzz: RawFq::from_fq(&self.zzz.to_fq()),
        }
    }
}

impl Partial for PackedXyzzG2 {
    type F = RawFq2;
    fn at_infinity(&self) -> bool {
        self.zz.c0.v.iter().chain(&self.zz.c1.v).all(|&w| w == 0)
    }
    fn raw(&self) -> Xyzz<RawFq2> {
        Xyzz {
            x: RawFq2::from_fq2(&self.x.to_fq2()),
            y: RawFq2::from_fq2(&self.y.to_fq2()),
            zz: RawFq2::from_fq2(&self.zz.to_fq2()),
            zzz: RawFq2::from_fq2(&self.zzz.to_fq2()),
        }
    }
}

/// What is wrong with the first partial sum read back that fails, if any does: a point
/// that is not the identity with a coordinate past the modulus, which the field's multiply
/// takes on trust, or off the curve. An identity's other words go unread: the clear and
/// the merge zero a bucket's `ZZ` alone and the reduce passes such a bucket on as it is.
fn partials_fault<P: Partial>(pts: &[P]) -> Option<&'static str> {
    let b = <P::F as crate::check::CurveField>::b();
    pts.iter().find_map(|p| {
        if p.at_infinity() {
            None
        } else if !p.reduced() {
            Some("a partial sum's coordinate is not a reduced residue")
        } else if !crate::check::xyzz_on_curve(&p.raw(), b) {
            Some("a partial sum is off the curve")
        } else {
            None
        }
    })
}

/// The host half of [`Outputs::combine`] for points of one group, `op` naming it in an error.
fn horner<P: Partial, G: AdditiveGroup>(
    w_words: &[u32],
    o_words: &[u32],
    plan: &Plan<'_>,
    op: &str,
    to_projective: impl Fn(&P) -> G,
) -> Result<G, ProveError> {
    let partials = from_words::<P>(w_words)
        .ok_or_else(|| bad(format!("{op} window sums are not a whole number of points")))?;
    let o = from_words::<P>(o_words).ok_or_else(|| {
        bad(format!(
            "{op} ones partials are not a whole number of points"
        ))
    })?;
    if partials.len() != plan.window_sums() {
        return Err(bad(format!(
            "{op} window sums are not one point a reduce block"
        )));
    }
    if let Some(what) = partials_fault(&partials).or_else(|| partials_fault(&o)) {
        return Err(crate::check::wrong(&format!("MSM {op}"), what));
    }
    let w: Vec<G> = partials
        .chunks(plan.reduce_groups)
        .map(|g| g.iter().map(&to_projective).fold(G::zero(), |a, p| a + p))
        .collect();
    let mut acc = w[plan.n_windows - 1];
    for k in (0..plan.n_windows - 1).rev() {
        for _ in 0..plan.c {
            acc.double_in_place();
        }
        acc += w[k];
    }
    for x in &o {
        acc += to_projective(x);
    }
    Ok(acc)
}

// ---------------------------------------------------------------------------
// Transfer helpers
// ---------------------------------------------------------------------------

/// The device's L2 in bytes, [`L2_BYTES_ASSUMED`] when the driver will not say.
fn l2_bytes(ctx: &Arc<CudaContext>) -> usize {
    ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
        .ok()
        .filter(|b| *b > 0)
        .map_or(L2_BYTES_ASSUMED, |b| b as usize)
}

/// Words in a packed G1 and G2 base.
const G1_BASE_WORDS: usize = core::mem::size_of::<PackedG1Affine>() / 4;
const G2_BASE_WORDS: usize = core::mem::size_of::<PackedG2Affine>() / 4;

/// `bases` packed through `staging` into a new device vector. The last copy may still be
/// in flight on return, ordered before anything queued after it on `stream`.
fn upload_g1(
    stream: &Arc<CudaStream>,
    staging: &mut Staging,
    bases: &[G1Affine],
) -> Result<G1Bases, ProveError> {
    kernel_range(0, bases.len(), G1_BASE_WORDS)?;
    Ok(G1Bases {
        buf: staging.upload_packed(stream, bases, PackedG1Affine::pack_into)?,
        len: bases.len(),
    })
}

fn upload_g2(
    stream: &Arc<CudaStream>,
    staging: &mut Staging,
    bases: &[G2Affine],
) -> Result<G2Bases, ProveError> {
    kernel_range(0, bases.len(), G2_BASE_WORDS)?;
    Ok(G2Bases {
        buf: staging.upload_packed(stream, bases, PackedG2Affine::pack_into)?,
        len: bases.len(),
    })
}

// ---------------------------------------------------------------------------
// Thread safety
// ---------------------------------------------------------------------------

/// `PreparedCircuit` must be `Send + Sync`, so anything a CUDA backend stores on one has to
/// be too. Checked rather than assumed. `cudarc` declares `CudaContext`, `CudaStream`,
/// `CudaSlice` and `CudaEvent` `Send + Sync`, and the driver API is documented thread safe;
/// what actually makes two concurrent proofs correct here is that a stream executes its
/// launches in issue order and that the two proofs own disjoint allocations.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CudaMsm>();
    assert_send_sync::<G1Bases>();
    assert_send_sync::<G2Bases>();
    assert_send_sync::<ScalarBuf>();
};

#[cfg(test)]
mod tests {
    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    use super::*;
    use crate::context::download;
    use snarkrs_gpu_layout::{FQ_MODULUS, FQ_N0};

    /// A partial sum read back is refused for a coordinate past the modulus and for a point
    /// off the curve, in both groups; any representative of a point passes, and so does an
    /// identity whatever its other words hold, as a bucket cleared by `ZZ` alone leaves them.
    /// On the host: no device runs.
    #[test]
    fn a_partial_sum_past_the_modulus_or_off_the_curve_is_refused() {
        use snarkrs_field::{CurveGroup, Fq, Fq2, PrimeGroup};
        let p = (G1Projective::generator() * Fr::from(12_345u64)).into_affine();
        let u = Fq::from(77u64);
        let (zz, zzz) = (u * u, u * u * u);
        let g1 = PackedXyzzG1 {
            x: PackedFq::from_fq(&(p.x * zz)),
            y: PackedFq::from_fq(&(p.y * zzz)),
            zz: PackedFq::from_fq(&zz),
            zzz: PackedFq::from_fq(&zzz),
        };
        let mut stale = g1;
        stale.zz = PackedFq::default();
        stale.x.v[7] = 0xff00_0000;
        assert_eq!(partials_fault(&[g1, PackedXyzzG1::default(), stale]), None);
        let mut past = g1;
        past.zzz.v[7] = 0xff00_0000;
        assert!(partials_fault(&[g1, past]).is_some());
        let off = PackedXyzzG1 {
            x: PackedFq::from_fq(&(p.x * zz + Fq::from(1u64))),
            ..g1
        };
        assert!(partials_fault(&[off]).is_some());

        let q = (G2Projective::generator() * Fr::from(54_321u64)).into_affine();
        let u = Fq2::new(Fq::from(5u64), Fq::from(9u64));
        let (zz, zzz) = (u * u, u * u * u);
        let g2 = PackedXyzzG2 {
            x: PackedFq2::from_fq2(&(q.x * zz)),
            y: PackedFq2::from_fq2(&(q.y * zzz)),
            zz: PackedFq2::from_fq2(&zz),
            zzz: PackedFq2::from_fq2(&zzz),
        };
        let mut stale = g2;
        stale.zz = PackedFq2::default();
        assert_eq!(partials_fault(&[g2, PackedXyzzG2::default(), stale]), None);
        let mut past = g2;
        past.x.c1.v[7] = 0xff00_0000;
        assert!(partials_fault(&[past]).is_some());
        let off = PackedXyzzG2 {
            y: PackedFq2::from_fq2(&(q.y * zzz + Fq2::one())),
            ..g2
        };
        assert!(partials_fault(&[off]).is_some());
    }

    #[test]
    fn extra_vram_reserve_parses_bytes_without_changing_the_environment() {
        use std::ffi::OsStr;

        assert_eq!(parse_vram_reserve(None).unwrap(), 0);
        for (value, bytes) in [
            ("0", 0),
            ("1610612736", 1536 << 20),
            ("18446744073709551615", u64::MAX),
        ] {
            assert_eq!(parse_vram_reserve(Some(OsStr::new(value))).unwrap(), bytes);
        }
        for value in ["", "-1", "1MiB", " 1", "18446744073709551616"] {
            assert!(parse_vram_reserve(Some(OsStr::new(value))).is_err());
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(parse_vram_reserve(Some(OsStr::from_bytes(b"\xff"))).is_err());
        }
    }

    #[test]
    fn memory_budget_leaves_the_extra_reserve_and_existing_headroom() {
        let total = 15360 << 20;
        let reserve = total / 10;
        assert_eq!(budget_bytes(total, None, 0), total - VRAM_HEADROOM);
        assert_eq!(
            budget_bytes(total, None, reserve),
            (13824 << 20) - VRAM_HEADROOM
        );
        assert_eq!(
            budget_bytes(total - (10133 << 20), None, reserve),
            (3691 << 20) - VRAM_HEADROOM
        );
        assert_eq!(budget_bytes(total, Some(1 << 30), reserve), 1 << 30);
        assert_eq!(
            budget_bytes(total, Some(u64::MAX), reserve),
            (13824 << 20) - VRAM_HEADROOM
        );
        for free in [0, 1, VRAM_HEADROOM - 1, VRAM_HEADROOM, total, u64::MAX] {
            assert_eq!(budget_bytes(free, None, u64::MAX), 0);
            assert_eq!(budget_bytes(free, Some(0), reserve), 0);
            assert!(budget_bytes(free, None, reserve) <= budget_bytes(free, None, 0));
        }
    }

    #[test]
    fn a_run_is_halved_until_its_batches_fit() {
        // Need proportional to the run: 1 KB a point.
        let need = |run: usize| Ok(run as u64 * 1024);
        assert_eq!(fit_run(1 << 20, u64::MAX, need).unwrap(), Ok(1 << 20));
        assert_eq!(fit_run(1 << 20, (1 << 30) - 1, need).unwrap(), Ok(1 << 19));
        assert_eq!(fit_run(1 << 20, 1 << 24, need).unwrap(), Ok(1 << 14));
        // A cap that is not a power of two halves through odd lengths and lands on MIN_RUN.
        assert_eq!(
            fit_run(3000, MIN_RUN as u64 * 1024, need).unwrap(),
            Ok(MIN_RUN)
        );
        // Below MIN_RUN's need the refusal carries that need, and stops there.
        let asked = std::cell::Cell::new(0usize);
        let counting = |run: usize| {
            asked.set(asked.get() + 1);
            assert!(run >= MIN_RUN, "asked for a run of {run}");
            need(run)
        };
        assert_eq!(
            fit_run(1 << 20, 1000, counting).unwrap(),
            Err(MIN_RUN as u64 * 1024)
        );
        assert_eq!(asked.get(), 11);
        // A cap already below MIN_RUN is tried as it is, once.
        assert_eq!(fit_run(5, 0, need).unwrap(), Err(5 * 1024));
        assert_eq!(fit_run(0, u64::MAX, need).unwrap(), Ok(1));
    }

    #[test]
    fn an_oversized_batch_is_refused_as_too_little_memory_not_a_fault() {
        let e = too_big(10, 9, "an MSM batch");
        assert!(matches!(e, ProveError::DeviceMemory { .. }), "{e}");
        assert!(!e.is_device_fault(), "{e}");
        assert!(e.to_string().contains("10 bytes"), "{e}");
        assert!(e.to_string().contains("9 are available"), "{e}");
    }

    #[test]
    fn batch_words_counts_one_plan_and_each_job() {
        let n = 1 << 12;
        let one = batch_words(n, &[Group::G1], None, Work::Variable, T4_SMS).unwrap();
        let three = batch_words(
            n,
            &[Group::G1, Group::G2, Group::G1],
            None,
            Work::Variable,
            T4_SMS,
        )
        .unwrap();
        let geometry = |groups: &[Group]| {
            let c = pick_window(None, n, Mix::of(groups), Work::Variable);
            Geometry::new(
                n,
                0,
                n,
                c,
                slice_len_for(n, c, Mix::of(groups), Work::Variable),
                Work::Variable,
            )
            .unwrap()
        };
        let g = geometry(&[Group::G1]);
        assert_eq!(one.len(), 3 + output_words(&g, G1_WORDS).unwrap().len());
        let g = geometry(&[Group::G1, Group::G2, Group::G1]);
        assert_eq!(
            vram_bytes(&three),
            vram_bytes(&plan_words(&g).unwrap())
                + 2 * vram_bytes(&output_words(&g, G1_WORDS).unwrap())
                + vram_bytes(&output_words(&g, G2_WORDS).unwrap())
        );
        // An empty buffer still costs the word `alloc_words` pads it to.
        assert_eq!(vram_bytes(&[0, 1, 2]), 4 + 4 + 8);
    }

    #[test]
    fn output_words_reserve_every_reduce_partial() {
        for work in [Work::Variable, Work::Constant] {
            for groups in [1, 2, 8, 32] {
                let g = Geometry::with_shapes(
                    1 << 16,
                    0,
                    1 << 16,
                    13,
                    SLICE_LEN,
                    work,
                    Shapes {
                        reduce_groups: Some(groups),
                        ..Shapes::default()
                    },
                )
                .unwrap();
                for pw in [G1_WORDS, G2_WORDS] {
                    let words = output_words(&g, pw).unwrap();
                    let window_slot = 2 * g.fold_levels().count() + 3;
                    assert_eq!(words[window_slot], g.n_windows * groups * pw);
                }
            }
        }
    }

    #[test]
    fn constant_geometry_ignores_classification() {
        let n = 129;
        let inputs = [
            vec![Fr::zero(); n],
            vec![Fr::one(); n],
            (0..n).map(|i| Fr::from((i % 2) as u64)).collect(),
            (0..n).map(|i| Fr::from((i == 64) as u64 * 7)).collect(),
            (0..n).map(|i| Fr::from(i as u64 + 2)).collect(),
            vec![-Fr::one(); n],
        ];
        let want = Geometry::new(n, 3, n, window_size(n), 64, Work::Constant).unwrap();
        for values in inputs {
            assert!(scalar_prefix(&values, Work::Constant).is_none());
            let prefix = scalar_prefix(&values, Work::Variable).unwrap();
            let general = values
                .iter()
                .filter(|s| !s.is_zero() && !s.is_one())
                .count();
            assert_eq!(prefix[n] as usize, general);
            let got = Geometry::new(n, 3, general, window_size(n), 64, Work::Constant).unwrap();
            assert_eq!(got, want);
            assert_eq!(got.cap, n);
            assert_eq!(got.n_windows, 255usize.div_ceil(got.c as usize));
            let variable =
                Geometry::new(n, 3, general, window_size(general), 64, Work::Variable).unwrap();
            assert_eq!(variable.cap, general.max(1));
            assert_eq!(variable.dummy_rows, 0);
            assert_eq!(variable.fold_levels().count(), 0);
        }
        // Even unusable metadata cannot shrink a constant plan.
        assert_eq!(
            Geometry::new(n, 3, usize::MAX, window_size(n), 64, Work::Constant).unwrap(),
            want
        );
    }

    #[test]
    fn constant_slices_shorten_within_the_thread_target() {
        for n in [0, 1, 8, 512, 1024, 2048, 4096, 1 << 15, 1 << 20] {
            for c in 2..=MAX_WINDOW {
                let l = slice_len_for(n, c, Mix::G1, Work::Constant);
                let w = RECODE_BITS.div_ceil(c as usize);
                assert!(l.is_power_of_two() && (SEG_MIN_LEN..=SLICE_LEN).contains(&l));
                let grid = w * n.max(1).div_ceil(l);
                assert!(l == SLICE_LEN || grid <= SEG_TARGET_THREADS, "n={n} c={c}");
                assert!(
                    l == SEG_MIN_LEN || w * n.max(1).div_ceil(l / 2) > SEG_TARGET_THREADS,
                    "n={n} c={c}"
                );
            }
        }
        assert_eq!(slice_len_for(8, 3, Mix::G1, Work::Constant), SEG_MIN_LEN);
        assert_eq!(slice_len_for(2048, 7, Mix::G1, Work::Constant), 32);
        assert_eq!(
            slice_len_for(1 << 15, 11, Mix::G1, Work::Constant),
            SLICE_LEN
        );
    }

    /// A variable-work pass is a whole number of fills, the fewest its longest slice
    /// reaches, and one entry shorter is over them.
    #[test]
    fn variable_slices_cut_a_pass_to_whole_fills() {
        let b = Mix { g1: 1, g2: 1 };
        for general in [
            0usize,
            1,
            7,
            100,
            2_118,
            11_571,
            45_393,
            90_489,
            1 << 18,
            1 << 21,
        ] {
            for c in 3..=MAX_WINDOW {
                let w = RECODE_BITS.div_ceil(c as usize);
                let fills = |l: usize, fill: usize| (w * general.max(1).div_ceil(l)).div_ceil(fill);
                for fill in [FILL_THREADS, G2_FILL_THREADS] {
                    for max in [SLICE_LEN, FILL_MAX_LEN] {
                        let l = fill_slice_len(general, c, max, fill);
                        assert!((FILL_MIN_LEN..=max).contains(&l));
                        assert_eq!(
                            fills(l, fill),
                            fills(max, fill),
                            "general = {general}, c = {c}"
                        );
                        assert!(l == FILL_MIN_LEN || fills(l - 1, fill) > fills(l, fill));
                    }
                }
                let (short, long) = (
                    fill_slice_len(general, c, SLICE_LEN, G2_FILL_THREADS),
                    fill_slice_len(general, c, FILL_MAX_LEN, G2_FILL_THREADS),
                );
                assert_eq!(
                    variable_slice_len(general, c, Mix::G1),
                    fill_slice_len(general, c, SLICE_LEN, FILL_THREADS)
                );
                assert!([short, long].contains(&variable_slice_len(general, c, b)));
            }
        }
        // js_2x2_d32's B plan, 46 blocks at 64, runs 116; js_1x1_d8's 2,118 run 67.
        assert_eq!(variable_slice_len(11_571, 8, b), 25);
        assert_eq!(32 * 11_571usize.div_ceil(25), 14_816);
        assert_eq!(variable_slice_len(2_118, 8, b), 8);
        // At 10, js_8x8_d32's B plan takes two fills at 39, where 77 leaves its
        // half-filled top bucket to one thread; js_16x16_d32's takes two at 77, one
        // being a slice of 154.
        assert_eq!(variable_slice_len(45_393, 10, b), 39);
        assert_eq!(variable_slice_len(90_489, 10, b), 77);
        // sha256's H, 208 blocks at 64, runs 238, and a 2^18 H keeps 64.
        assert_eq!(variable_slice_len(65_536, 10, Mix::G1), 56);
        assert_eq!(variable_slice_len(1 << 18, 13, Mix::G1), SLICE_LEN);
    }

    #[test]
    fn reduce_threads_cover_each_chunk_up_to_the_block() {
        for c in 2..=MAX_WINDOW {
            for work in [Work::Variable, Work::Constant] {
                let g = Geometry::new(1000, 0, 1000, c, 64, work).unwrap();
                let t = reduce_threads(&g) as usize;
                let chunk = g.n_buckets.div_ceil(g.reduce_groups);
                assert!(t.is_power_of_two() && t <= REDUCE_TG as usize);
                assert!(t >= chunk.min(REDUCE_TG as usize));
                assert!(t < 2 * chunk || t == REDUCE_MIN_THREADS as usize);
                // The kernel's ladder: threads 0 and 1 add, `t / 2..=t / 2 + log2(t)`
                // double.
                assert!(t >= 8 && t / 2 + (t.trailing_zeros() as usize) < t);
            }
        }
        let g = Geometry::new(8, 0, 8, 3, 8, Work::Constant).unwrap();
        assert_eq!(reduce_threads(&g), REDUCE_MIN_THREADS);
        let g = Geometry::new(8, 0, 8, 8, 8, Work::Constant).unwrap();
        assert_eq!(reduce_threads(&g), REDUCE_TG);
    }

    /// `msm_reduce_*` on integers: the kernel's segments, tree and ladder, one loop over
    /// the block's threads per interval between two barriers, at every width and under
    /// forced reduce groups. A slot a thread writes in an interval is touched by no other
    /// thread in it, which is what lets the kernel go without a barrier there.
    #[test]
    fn the_reduce_tree_and_ladder_sum_a_window() {
        struct Slots {
            v: Vec<u64>,
            read: Vec<Vec<usize>>,
            wrote: Vec<Option<usize>>,
        }
        impl Slots {
            fn rd(&mut self, tid: usize, i: usize) -> u64 {
                assert!(
                    self.wrote[i].is_none_or(|t| t == tid),
                    "slot {i} read after a write"
                );
                self.read[i].push(tid);
                self.v[i]
            }
            fn wr(&mut self, tid: usize, i: usize, v: u64) {
                assert!(self.wrote[i].is_none(), "slot {i} written twice");
                assert!(
                    self.read[i].iter().all(|t| *t == tid),
                    "slot {i} written after a read"
                );
                self.wrote[i] = Some(tid);
                self.v[i] = v;
            }
            fn sync(&mut self) {
                self.read.iter_mut().for_each(Vec::clear);
                self.wrote.fill(None);
            }
        }
        let hibit = |k: usize| k.ilog2() as usize;
        let block = |buckets: &[u64], groups: usize, g: usize, t: usize| -> u64 {
            let chunk = buckets.len().div_ceil(groups);
            let tg_lo = g * chunk;
            let tg_hi = (tg_lo + chunk).min(buckets.len());
            let per = chunk.div_ceil(t);
            let sh = if per > 1 { hibit(per - 1) + 1 } else { 0 };
            let (mut x, mut z) = (vec![0u64; t], vec![0u64; t]);
            for tid in 0..t {
                let lo = tg_lo + (tid << sh);
                for j in (lo..(lo + (1 << sh)).min(tg_hi)).rev() {
                    z[tid] = z[tid].wrapping_add(buckets[j]);
                    x[tid] = x[tid].wrapping_add(z[tid]);
                }
            }
            let mut s = Slots {
                v: vec![0; t],
                read: vec![Vec::new(); t],
                wrote: vec![None; t],
            };
            let levels = hibit(t);
            let mut v = vec![0u64; t];
            for ph in 0..levels {
                let m = 2usize << ph;
                for tid in 0..t {
                    let i = tid & (m - 1);
                    if ph == 0 {
                        s.wr(tid, tid, if i == 1 { x[tid] } else { z[tid] });
                    } else if ph == 1 && i != 0 {
                        s.wr(tid, tid, if i == 1 { z[tid] } else { x[tid] });
                    }
                }
                if ph < 2 {
                    s.sync();
                }
                for tid in 0..t {
                    let i = tid & (m - 1);
                    let (add, src) = match ph {
                        0 => (true, tid ^ 1),
                        1 if i == 3 => (true, tid - 2),
                        1 => (i != 2, if i == 2 { tid } else { tid + 2 }),
                        _ if i <= ph + 1 => (true, tid - i + m / 2 + i),
                        _ if i == ph + 2 => (false, tid - i + m / 2 + 1),
                        _ => (false, tid),
                    };
                    v[tid] = s.rd(tid, src);
                    if add {
                        let aux = (ph == 0 && i == 1) || (ph == 1 && i == 3);
                        let own = match ph {
                            0 | 1 if aux => z[tid],
                            0 | 1 => x[tid],
                            _ => s.rd(tid, tid),
                        };
                        v[tid] = own.wrapping_add(v[tid]);
                    }
                }
                s.sync();
                for tid in 0..t {
                    let i = tid & (m - 1);
                    match ph {
                        0 => x[tid] = v[tid],
                        1 if i != 2 => s.wr(tid, if i == 3 { tid - 1 } else { tid }, v[tid]),
                        1 => {}
                        _ if i <= ph + 2 => s.wr(tid, tid, v[tid]),
                        _ => {}
                    }
                }
                if ph != 0 {
                    s.sync();
                }
            }
            let bits = if tg_lo != 0 { hibit(tg_lo) + 1 } else { 0 };
            let rounds = (levels + sh).max(bits);
            let last = rounds + usize::from(tg_lo != 0);
            let mut acc = vec![0u64; t];
            for (tid, acc) in acc.iter_mut().enumerate() {
                let k = tid.wrapping_sub(t / 2);
                if tid == 0 {
                    *acc = s.rd(tid, 0);
                } else if k < levels {
                    *acc = s.rd(tid, 2 + k);
                } else if k == levels {
                    *acc = s.rd(tid, 1);
                }
            }
            s.sync();
            for it in 0..=last {
                for (tid, acc) in acc.iter_mut().enumerate() {
                    let k = tid.wrapping_sub(t / 2);
                    let (mut dbl, mut add, mut get, mut put) = (false, false, 0, None);
                    if k < levels {
                        dbl = it != 0 && it <= k + sh;
                        put = (it == k + sh).then_some(2 + k);
                    } else if k == levels {
                        dbl = it != 0 && it < bits;
                        put = (it < bits && (tg_lo >> it) & 1 != 0).then_some(it & 1);
                    } else if tid == 0 {
                        add = it == rounds + 1 || (it > sh && it - 1 - sh < levels);
                        get = if it == rounds + 1 {
                            levels + 2
                        } else {
                            (1 + it).wrapping_sub(sh)
                        };
                    } else if tid == 1 {
                        add = it != 0 && it <= rounds && (tg_lo >> (it - 1)) & 1 != 0;
                        get = it.wrapping_sub(1) & 1;
                        put = (it == rounds).then_some(levels + 2);
                    }
                    if dbl {
                        *acc = acc.wrapping_mul(2);
                    }
                    if add {
                        *acc = acc.wrapping_add(s.rd(tid, get));
                    }
                    if let Some(put) = put {
                        s.wr(tid, put, *acc);
                    }
                }
                s.sync();
            }
            acc[0]
        };
        for c in 2..=MAX_WINDOW {
            let n_buckets = 1usize << (c - 1);
            let buckets: Vec<u64> = (0..n_buckets as u64)
                .map(|j| (j + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
                .collect();
            let want = buckets
                .iter()
                .zip(1u64..)
                .fold(0u64, |s, (b, j)| s.wrapping_add(b.wrapping_mul(j)));
            let shipped = reduce_groups_for(RECODE_BITS.div_ceil(c as usize), n_buckets);
            for groups in [shipped, 1, 2, 3, 5, 8, n_buckets] {
                if groups > n_buckets {
                    continue;
                }
                let g = Geometry::with_shapes(
                    1000,
                    0,
                    1000,
                    c,
                    64,
                    Work::Variable,
                    Shapes {
                        reduce_groups: Some(groups),
                        ..Shapes::default()
                    },
                )
                .unwrap();
                let t = reduce_threads(&g) as usize;
                let got =
                    (0..groups).fold(0u64, |s, k| s.wrapping_add(block(&buckets, groups, k, t)));
                assert_eq!(got, want, "c = {c}, {groups} groups of {t} threads");
            }
        }
    }

    #[test]
    fn live_positions_drop_exactly_the_bases_at_infinity() {
        assert_eq!(live_positions([false, false].into_iter()), None);
        assert_eq!(live_positions(std::iter::empty()), None);
        assert_eq!(
            live_positions([true, false, true, false].into_iter()),
            Some(vec![1, 3])
        );
        assert_eq!(live_positions([true, true].into_iter()), Some(vec![]));
    }

    #[test]
    fn checked_geometry_bounds_every_dummy_slice_and_fold() {
        for n in [0, 1, 63, 64, 65, 2048, 2049, 65537, 1 << 18] {
            for c in 2..=MAX_WINDOW {
                for len in [1, 3, 64, 257] {
                    let g = Geometry::new(n, 7, 0, c, len, Work::Constant).unwrap();
                    assert!(g.slices * len >= g.cap);
                    assert!((g.slices - 1) * len < g.cap);
                    for w in 0..g.n_windows {
                        let first = g.n_windows * g.n_buckets + w * g.dummy_rows;
                        assert!(first >= g.n_windows * g.n_buckets);
                        assert!(first + g.dummy_rows <= g.rows());
                        for i in [0, 63, 64, n.saturating_sub(1)] {
                            assert!(first + (i & (g.dummy_rows - 1)) < g.rows());
                        }
                    }
                    let levels: Vec<_> = g.fold_levels().collect();
                    assert!(!levels.is_empty());
                    let mut slots = 2 * g.slices;
                    for f in levels {
                        let len = FOLD_LEN.min(slots);
                        assert_eq!(f.slots as usize, slots);
                        assert_eq!(f.groups as usize, slots.div_ceil(len));
                        assert_eq!(f.len as usize, len);
                        assert!(f.len > 1);
                        assert_eq!(f.last != 0, f.groups == 1);
                        assert!((f.groups as usize - 1) * len < slots);
                        assert!(f.groups as usize * len >= slots);
                        if f.last == 0 {
                            assert!(2 * (f.groups as usize) < slots);
                        }
                        slots = 2 * f.groups as usize;
                    }
                    assert_eq!(slots, 2);
                }
            }
        }
    }

    #[test]
    fn geometry_rejects_overflow_before_allocating() {
        for (n, off, c, len) in [
            (usize::MAX, 0, 8, 64),
            (1usize << 31, 0, 8, 64),
            ((1usize << 31) + 1, 0, 8, 64),
            (1, usize::MAX, 8, 64),
            (1, u32::MAX as usize / 8, 8, 64),
            (1, 0, 1, 64),
            (1, 0, 17, 64),
            (1, 0, 8, 0),
            (u32::MAX as usize / 8, 0, 2, 1),
        ] {
            assert!(Geometry::new(n, off, n, c, len, Work::Constant).is_err());
        }
        assert!(checked_words(usize::MAX, 2).is_err());
        assert!(checked_words(u32::MAX as usize, 2).is_err());
        assert!(kernel_range(usize::MAX, 1, 1).is_err());
        assert!(kernel_range(0, u32::MAX as usize / 8, 8).is_ok());
        assert!(Geometry::new(10, 0, 11, 8, 64, Work::Variable).is_err());
    }

    #[test]
    fn segmented_fixed_fold_preserves_every_run_including_dummy_rows() {
        // Integer sums model the group law and expose dropped or duplicate spills.
        // Every bucket must have exactly one final writer, including dummy buckets.
        for n in [0, 1, 63, 64, 65, 2049, 4097, 65537] {
            let g = Geometry::new(n, 0, 0, 3, 64, Work::Constant).unwrap();
            for run_width in [1, 2, 17, 64, 65, n.max(1)] {
                let mut entries: Vec<_> = (0..n)
                    .map(|i| {
                        let row = (i / run_width) % (g.n_buckets + g.dummy_rows);
                        let row = if row < g.n_buckets {
                            row
                        } else {
                            g.n_windows * g.n_buckets + row - g.n_buckets
                        };
                        (row, (i % 7) as i64 - 3)
                    })
                    .collect();
                entries.sort_by_key(|e| e.0);
                let mut want = HashMap::<usize, i64>::new();
                for &(row, value) in &entries {
                    *want.entry(row).or_default() += value;
                }
                let mut buckets = HashMap::new();
                let mut input = vec![None; 2 * g.slices];
                for (k, slice) in entries.chunks(g.slice_len).enumerate() {
                    let mut runs = Vec::<(usize, i64)>::new();
                    for &(row, value) in slice {
                        match runs.last_mut() {
                            Some((r, sum)) if *r == row => *sum += value,
                            _ => runs.push((row, value)),
                        }
                    }
                    for (i, &run) in runs.iter().enumerate() {
                        if i == 0 {
                            input[2 * k] = Some(run);
                        } else if i + 1 == runs.len() {
                            input[2 * k + 1] = Some(run);
                        } else {
                            assert!(buckets.insert(run.0, run.1).is_none());
                        }
                    }
                }
                for f in g.fold_levels() {
                    assert_eq!(input.len(), f.slots as usize);
                    let mut output = vec![None; 2 * f.groups as usize];
                    for group in 0..f.groups as usize {
                        let mut cur = None;
                        let mut acc = 0;
                        let mut first = true;
                        for i in 0..f.len as usize {
                            let slot = input.get(group * f.len as usize + i).copied().flatten();
                            if let Some((row, _)) = slot {
                                if cur != Some(row) {
                                    if let Some(old) = cur {
                                        if first && f.last == 0 {
                                            output[2 * group] = Some((old, acc));
                                        } else {
                                            assert!(buckets.insert(old, acc).is_none());
                                        }
                                        first = false;
                                    }
                                    acc = 0;
                                    cur = Some(row);
                                }
                            }
                            // Every slot adds, including an empty/padded identity.
                            acc += slot.map_or(0, |(_, value)| value);
                        }
                        if let Some(row) = cur {
                            if f.last != 0 {
                                assert!(buckets.insert(row, acc).is_none());
                            } else {
                                output[2 * group + usize::from(!first)] = Some((row, acc));
                            }
                        }
                    }
                    input = output;
                }
                assert_eq!(buckets, want, "n={n}, run_width={run_width}");
            }
        }
    }

    #[test]
    fn parameter_abi_and_constant_routing_match_the_host() {
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<MsmParams>(), 52);
        assert_eq!(offset_of!(MsmParams, dummy_rows), 40);
        assert_eq!(offset_of!(MsmParams, merge_wide_min), 44);
        assert_eq!(offset_of!(MsmParams, reduce_groups), 48);
        assert_eq!(size_of::<FoldParams>(), 16);
        assert_eq!(offset_of!(FoldParams, last), 12);
        let src = kernels::MSM_CU;
        let fields = src
            .split("struct MsmParams {")
            .nth(1)
            .unwrap()
            .split("};")
            .next()
            .unwrap();
        let names: Vec<_> = fields
            .lines()
            .filter_map(|l| l.trim().strip_prefix("u32 "))
            .map(|l| l.split(';').next().unwrap().trim())
            .collect();
        assert_eq!(
            names,
            [
                "n",
                "c",
                "n_windows",
                "n_buckets",
                "cap",
                "scalar_off",
                "base_off",
                "ones_groups",
                "slice_len",
                "slices",
                "dummy_rows",
                "merge_wide_min",
                "reduce_groups"
            ]
        );
        assert!(src.contains("static_assert(sizeof(MsmParams) == 52"));
        assert!(src.contains("static_assert(sizeof(FoldParams) == 16"));
        let fold_fields = src
            .split("struct FoldParams {")
            .nth(1)
            .unwrap()
            .split("};")
            .next()
            .unwrap();
        let fold_names: Vec<_> = fold_fields
            .lines()
            .filter_map(|l| l.trim().strip_prefix("u32 "))
            .map(|l| l.split(';').next().unwrap().trim())
            .collect();
        assert_eq!(fold_names, ["slots", "groups", "len", "last"]);
        assert_eq!(
            src.matches(
                "p.dummy_rows == 0u && (sc_is_zero(s) || (p.ones_groups != 0u && sc_is_one(s)))"
            )
            .count(),
            2
        );
        assert_eq!(src.matches("row = msm_dummy_row(p, w, gid);").count(), 2);
        // Count, scatter and the ones scan read a scalar, and the scatter names its base,
        // through the key's live index when there is one.
        assert_eq!(src.matches("msm_source(live, indexed, gid)").count(), 3);
        assert!(src.contains("e.y = (src << 1) | (neg ? 1u : 0u);"));
        assert!(src.contains("u32 used = cursor[last] - base;"));
        assert!(src.contains("msm_reduce_impl<Fq, ProjG1>"));
        assert!(src.contains("msm_reduce_impl<Fq2, ProjG2>"));
        assert!(src.contains("for (u32 i = lo; i < lo + len; i++)"));
        // The constant-work accumulation reads no cursor and runs every iteration.
        assert!(src.contains("msm_segmented_constant_impl<Fq>("));
        assert!(src.contains("msm_segmented_constant_impl<Fq2>("));
        assert!(src.contains("for (u32 i = lo; i < lo + p.slice_len; i++)"));
        let constant = src
            .split("void msm_segmented_constant_impl(")
            .nth(1)
            .unwrap()
            .split("extern \"C\" __global__ void msm_segmented_constant_g1")
            .next()
            .unwrap();
        assert!(!constant.contains("cursor"));
        // One point-op call site in the loop, the mixed complete addition; the padded
        // iteration and the base at infinity are selects on its result.
        assert_eq!(constant.matches("pt_add_mixed(").count(), 1);
        assert_eq!(constant.matches("pt_add(").count(), 0);
        assert!(!constant.contains("pt_madd("));
        assert!(constant.contains("acc = proj_select(keep, acc, sum);"));
    }

    // Interpret the ported straight-line formula source over arkworks fields. This
    // checks the actual expressions, not a second handwritten formula, but is not
    // NVRTC compilation or device arithmetic validation.
    fn formula_body<'a>(src: &'a str, signature: &str) -> &'a str {
        src.split(signature)
            .nth(1)
            .unwrap()
            .split('{')
            .nth(1)
            .unwrap()
            .split("return r;")
            .next()
            .unwrap()
    }

    fn eval<F: ark_ff::Field>(expr: &str, vars: &HashMap<String, F>, b3: F) -> F {
        let expr = expr.trim();
        let Some((op, args)) = expr.split_once('(') else {
            return vars[expr];
        };
        let args = args.strip_suffix(')').unwrap();
        let mut depth = 0;
        let comma = args.char_indices().find_map(|(i, ch)| {
            match ch {
                '(' => depth += 1,
                ')' => depth -= 1,
                ',' if depth == 0 => return Some(i),
                _ => {}
            }
            None
        });
        let (a, b) = match comma {
            Some(i) => (&args[..i], Some(&args[i + 1..])),
            None => (args, None),
        };
        let a = eval(a, vars, b3);
        match op {
            "f_sqr" => a.square(),
            "f_mul_b3" => a * b3,
            "f_add" => a + eval(b.unwrap(), vars, b3),
            "f_sub" => a - eval(b.unwrap(), vars, b3),
            "f_mul" => a * eval(b.unwrap(), vars, b3),
            _ => panic!("unexpected formula operation {op}"),
        }
    }

    fn formula<F: ark_ff::Field>(signature: &str, points: &[(&str, [F; 3])], b3: F) -> [F; 3] {
        let mut vars = HashMap::new();
        for (name, coords) in points {
            for (coord, value) in ["x", "y", "z"].into_iter().zip(coords) {
                vars.insert(format!("{name}.{coord}"), *value);
            }
        }
        for line in formula_body(kernels::MSM_CU, signature).lines() {
            let line = line.split("//").next().unwrap().trim();
            if let Some((name, rhs)) = line.split_once(" = ") {
                let name = name.strip_prefix("F ").unwrap_or(name);
                let value = eval(rhs.trim_end_matches(';'), &vars, b3);
                vars.insert(name.into(), value);
            }
        }
        [vars["r.x"], vars["r.y"], vars["r.z"]]
    }

    fn check_complete<C: ark_ec::short_weierstrass::SWCurveConfig>() {
        use ark_ec::short_weierstrass::Affine;
        use ark_ec::{AffineRepr, CurveGroup};
        let gen = Affine::<C>::generator();
        let points = [
            Affine::<C>::zero(),
            gen,
            -gen,
            (gen * C::ScalarField::from(2u64)).into_affine(),
            (gen * C::ScalarField::from(13u64)).into_affine(),
        ];
        let b3 = C::COEFF_B * C::BaseField::from(3u64);
        let homogeneous = |p: Affine<C>, scale: C::BaseField| {
            if p.is_zero() {
                [C::BaseField::ZERO, scale, C::BaseField::ZERO]
            } else {
                [p.x * scale, p.y * scale, scale]
            }
        };
        let check = |p: [C::BaseField; 3], want: Affine<C>| {
            if want.is_zero() {
                assert!(p[0].is_zero() && p[2].is_zero() && !p[1].is_zero());
            } else {
                assert!(!p[2].is_zero());
                assert_eq!(p[0], want.x * p[2]);
                assert_eq!(p[1], want.y * p[2]);
            }
        };
        for a in points {
            for scale in [1, 7, 23] {
                let aa = homogeneous(a, C::BaseField::from(scale));
                check(
                    formula("pt_dbl(Proj<F> p)", &[("p", aa)], b3),
                    (a + a).into_affine(),
                );
                for b in points {
                    let bb = homogeneous(b, C::BaseField::from(11u64));
                    check(
                        formula("pt_add(Proj<F> a, Proj<F> b)", &[("a", aa), ("b", bb)], b3),
                        (a + b).into_affine(),
                    );
                    // The mixed addition takes `b` affine, so never the identity: that
                    // case is the kernel's select. `a` runs over every point including
                    // the identity, so `a == b` (doubling) and `a == -b` (cancelling)
                    // are both here.
                    if !b.is_zero() {
                        let affine = [b.x, b.y, C::BaseField::ZERO];
                        check(
                            formula(
                                "pt_add_mixed(Proj<F> a, Aff<F> b)",
                                &[("a", aa), ("b", affine)],
                                b3,
                            ),
                            (a + b).into_affine(),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn complete_helpers_and_fixed_fold_are_mechanical_metal_ports() {
        let metal = include_str!("../../metal/src/shaders/msm.metal");
        let normalize = |s: &str| {
            let s = s
                .lines()
                .map(|l| l.split("//").next().unwrap())
                .collect::<Vec<_>>()
                .join("\n");
            s.replace("__device__ __forceinline__ ", "")
                .replace("inline ", "")
                // MSL's address-space qualifier on a pointer; CUDA's global memory is
                // unqualified.
                .replace("device ", "")
                .replace("__constant__", "constant")
                .replace("u32", "uint")
                .replace("31u - clz(k)", "msm_hibit(k)")
                .replace(
                    "select(b.v[i], a.v[i], take_a)",
                    "(take_a ? a.v[i] : b.v[i])",
                )
                .replace("msm_min(", "min(")
                .replace("f.slots", "f.x")
                .replace("f.groups", "f.y")
                .replace("f.len", "f.z")
                .replace("f.last", "f.w")
                .split_whitespace()
                .collect::<String>()
        };
        let helpers = |s: &'static str| {
            s.split("template <typename F>\nstruct Proj {")
            .nth(1).unwrap().split("// ---------------------------------------------------------------------------").next().unwrap()
        };
        assert_eq!(
            normalize(helpers(kernels::MSM_CU)),
            normalize(helpers(metal))
        );
        let cuda_fold = kernels::MSM_CU
            .split("u32 m_in = f.slots;")
            .nth(1)
            .unwrap()
            .split("extern \"C\" __global__ void msm_fold_g1")
            .next()
            .unwrap();
        let metal_fold = metal
            .split("uint m_in = f.x;")
            .nth(1)
            .unwrap()
            .split("kernel void msm_fold_g1")
            .next()
            .unwrap();
        assert_eq!(normalize(cuda_fold), normalize(metal_fold));
    }

    #[test]
    fn complete_formulas_match_arkworks_and_the_validated_metal_source() {
        use ark_ec::short_weierstrass::SWCurveConfig;
        use snarkrs_field::{g1, g2, Fq};
        check_complete::<g1::Config>();
        check_complete::<g2::Config>();
        let b3 = g2::Config::COEFF_B * snarkrs_field::Fq2::from(3u64);
        let packed = PackedFq2::from_fq2(&b3);
        for (name, fq) in [("FQ2_G2_B3_C0", packed.c0), ("FQ2_G2_B3_C1", packed.c1)] {
            let words = as_words(std::slice::from_ref(&fq));
            let values = words
                .iter()
                .map(|w| format!("0x{w:08x}u"))
                .collect::<Vec<_>>()
                .join(", ");
            assert!(kernels::MSM_CU.contains(&format!("{name}[8] = {{ {values} }};")));
        }
        assert_eq!(g1::Config::COEFF_B * Fq::from(3u64), Fq::from(9u64));
        let metal = include_str!("../../metal/src/shaders/msm.metal");
        for signature in ["pt_add(Proj<F> a, Proj<F> b)", "pt_dbl(Proj<F> p)"] {
            assert_eq!(
                formula_body(kernels::MSM_CU, signature),
                formula_body(metal, signature)
            );
        }
        // The mixed addition is CUDA's alone, outside the block the port test compares,
        // and `check_complete` above is what pins it. When the Metal twin grows one, add
        // its signature to the loop.
        assert!(!metal.contains("pt_add_mixed("));
        assert!(kernels::MSM_CU.contains("Proj<F> pt_add_mixed(Proj<F> a, Aff<F> b)"));
    }

    #[test]
    fn job_ranges_reject_scalar_overflow() {
        for (off, n) in [(usize::MAX, 1), (1, usize::MAX), (usize::MAX, 2)] {
            assert!(matches!(
                validate_job_ranges(off, n, usize::MAX, 0, usize::MAX),
                Err(ProveError::Backend {
                    backend: "cuda",
                    ..
                })
            ));
        }
    }

    #[test]
    fn job_ranges_reject_base_overflow() {
        for (off, n) in [(usize::MAX, 1), (1, usize::MAX), (usize::MAX, 2)] {
            assert!(matches!(
                validate_job_ranges(0, n, usize::MAX, off, usize::MAX),
                Err(ProveError::Backend {
                    backend: "cuda",
                    ..
                })
            ));
        }
    }

    #[test]
    fn job_ranges_reject_out_of_bounds() {
        for (soff, n, slen, boff, blen) in [
            (3, 2, 4, 0, 4),
            (0, 2, 4, 3, 4),
            (5, 0, 4, 0, 4),
            (0, 0, 4, 5, 4),
            (0, 1, 0, 0, 1),
            (0, 1, 1, 0, 0),
        ] {
            assert!(matches!(
                validate_job_ranges(soff, n, slen, boff, blen),
                Err(ProveError::Backend {
                    backend: "cuda",
                    ..
                })
            ));
        }
    }

    #[test]
    fn job_ranges_accept_empty_and_exact_end() {
        for (soff, n, slen, boff, blen) in [
            (0, 0, 0, 0, 0),
            (0, 0, 4, 0, 4),
            (4, 0, 4, 7, 7),
            (1, 3, 4, 2, 5),
            (0, 4, 4, 0, 4),
            (usize::MAX, 0, usize::MAX, usize::MAX, usize::MAX),
            (usize::MAX - 1, 1, usize::MAX, usize::MAX - 1, usize::MAX),
        ] {
            assert!(validate_job_ranges(soff, n, slen, boff, blen).is_ok());
        }
    }

    /// The drift guard for the two block sizes, which is the failure this file can cause
    /// most easily and diagnose least easily.
    ///
    /// `REDUCE_TG` and `SCAN_TG` are the lengths of the `__shared__` scratch arrays in
    /// `msm_reduce_*`, `msm_ones_*` and `msm_scan`, and the host launches that many threads
    /// a block. Raising either on the Rust side alone makes every thread above the kernel's
    /// array length index out of bounds in shared memory: no compile error, no launch error,
    /// just wrong points. Measured on the Metal twin rather than assumed: setting the host
    /// constant to 128 with the shader left at 64 leaves `H` bit-exact and turns all five
    /// MSM outputs wrong, so the proof stops verifying with nothing to point at.
    #[test]
    fn the_kernel_declares_the_same_block_sizes() {
        for (name, want) in [
            ("REDUCE_TG", REDUCE_TG),
            ("SCAN_TG", SCAN_TG),
            ("MERGE_TG", MERGE_TG),
            ("SEG_TG", POINT_BLOCK),
        ] {
            let line = format!("#define {name} {want}");
            assert!(
                kernels::MSM_CU.contains(&line),
                "kernels/msm.cu does not contain the line:\n{line}\n\
                 The host launches {want} threads a block and the kernel sizes its shared \
                 array from its own #define; if they disagree the reduction writes out of \
                 bounds and the MSM answers are silently wrong."
            );
        }
    }

    /// The `Fq` twin of `crate::tests::cuda_declares_the_same_constants`: the base field
    /// modulus and `N0` live in two languages and must be edited together. The kernel's own
    /// header says a Rust test greps for these exact lines; this is that test.
    #[test]
    fn the_kernel_declares_the_same_fq_constants() {
        let want_n = format!(
            "__constant__ u32 FQ_N[8] = {{ {} }};",
            FQ_MODULUS
                .iter()
                .map(|l| format!("0x{l:08x}u"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        assert!(
            kernels::CURVE_CUH.contains(&want_n),
            "kernels/bn254_curve.cuh does not contain the line:\n{want_n}"
        );
        let want_n0 = format!("__constant__ u32 FQ_N0 = 0x{FQ_N0:08x}u;");
        assert!(
            kernels::CURVE_CUH.contains(&want_n0),
            "kernels/bn254_curve.cuh does not contain the line:\n{want_n0}"
        );
        kernels::assert_carry_chains(kernels::CURVE_CUH, &FQ_MODULUS);
    }

    /// Every entry point this host loads must be present in the source, and `extern "C"`.
    /// Without the `extern "C"` NVRTC mangles the name and `load_function` fails at run
    /// time, on a GPU box, minutes into a ptxas run.
    #[test]
    fn every_kernel_this_host_loads_is_declared_extern_c() {
        for name in [
            "zero_u32",
            "msm_mont_to_std",
            "msm_count",
            "msm_scan",
            "msm_scatter",
            "msm_clear_g1",
            "msm_clear_g2",
            "msm_accumulate_g1",
            "msm_accumulate_g2",
            "msm_segmented_g1",
            "msm_segmented_g2",
            "msm_segmented_constant_g1",
            "msm_segmented_constant_g2",
            "msm_merge_g1",
            "msm_merge_g2",
            "msm_merge_wide_g1",
            "msm_merge_wide_g2",
            "msm_fold_g1",
            "msm_fold_g2",
            "msm_reduce_g1",
            "msm_reduce_g2",
            "msm_ones_g1",
            "msm_ones_g2",
        ] {
            let want = format!("extern \"C\" __global__ void {name}(");
            let bounded = format!(
                "extern \"C\" __global__ void __launch_bounds__(SEG_TG, SEG_SM_BLOCKS)\n{name}("
            );
            assert!(
                kernels::MSM_CU.contains(&want) || kernels::MSM_CU.contains(&bounded),
                "kernels/msm.cu has no entry point declared as:\n{want}"
            );
        }
    }

    /// The recoding uses `2^(c-1)` buckets, not `2^(c-1) + 1`. That extra bucket is a real
    /// bug already found and fixed once in the CPU code: never written, but still walked by
    /// the running-sum reduction, which shifts every coefficient by one.
    #[test]
    fn every_window_width_keeps_its_digits_inside_its_buckets() {
        for c in 3..=MAX_WINDOW {
            let w = RECODE_BITS.div_ceil(c as usize);
            assert!(
                (w - 1) * (c as usize) < RECODE_BITS,
                "c = {c} wastes a window"
            );
            assert!(w * c as usize >= RECODE_BITS, "c = {c} loses the top bits");
        }
    }

    /// The window sizes this ships with, written down so a change to [`window_size_for`]
    /// shows up as a diff here rather than as a silent 2x in a benchmark nobody reran.
    ///
    /// The plans are the ones the T4 sweep measured, so this test pins behaviour, not
    /// optimality.
    #[test]
    fn the_default_window_sizes_are_what_we_think_they_are() {
        let b = Mix { g1: 1, g2: 1 };
        // (general scalars, the pick of a G1 plan, the pick of B's plan)
        for (m, g1, g2) in [
            // js_1x1_d8: its slices cut to the card, the accumulation is its entries',
            // and 8 has fewer of them than 5.
            (2_118, 8, 8),
            (4_096, 8, 8),
            // js_2x2_d32, tornado and railgun-01x01 keep 8, and a 2^15 H takes 9.
            (11_571, 8, 8),
            (17_531, 8, 8),
            (32_768, 9, 9),
            // The B plans of railgun-13x01 and js_8x8_d32: one fill of the G2 pass at 9,
            // where 10 is two or leaves the top window's last bucket to one thread.
            (42_846, 9, 9),
            (45_393, 10, 9),
            // sha256's H, js_8x8_d32's A and H, js_16x16_d32's B and A.
            (65_536, 10, 9),
            (68_777, 10, 10),
            (90_489, 10, 10),
            (131_072, 13, 10),
            (137_105, 13, 13),
            // A 2^18 H, and anon-aadhaar's 2^21 one.
            (262_144, 13, 13),
            (2_097_152, 15, 15),
        ] {
            assert_eq!(window_size(m), g1, "G1 plan of {m}");
            assert_eq!(window_size_for(m, b), g2, "B plan of {m}");
        }
        // A plan A shares with both B jobs, as on a key with no live index, is priced
        // with all three.
        let shared = Mix::of(&[Group::G1, Group::G2, Group::G1]);
        assert_eq!(shared, Mix { g1: 2, g2: 1 });
        assert_eq!(window_size_for(90_489, shared), 10);
        // Small inputs clamp rather than underflow.
        assert_eq!(window_size(0), 4);
        assert_eq!(window_size(1), 4);
        assert_eq!(window_size(64), 5);
        // And nothing leaves the widths the sweep covered.
        for m in [0usize, 1, 7, 1000, 1 << 20, 1 << 26, 1 << 30] {
            for mix in [Mix::G1, b, shared, Mix { g1: 0, g2: 1 }] {
                let c = window_size_for(m, mix);
                assert!((3..=MODEL_MAX_WINDOW).contains(&c), "m = {m} gave c = {c}");
            }
        }
    }

    /// A forced width wins over the heuristic and is passed through untouched, so the
    /// plan's own range check is what rejects a bad one.
    #[test]
    fn a_forced_window_overrides_the_heuristic() {
        let b = Mix { g1: 1, g2: 1 };
        assert_eq!(
            pick_window(None, 1500, Mix::G1, Work::Variable),
            window_size(1500)
        );
        assert_eq!(
            pick_window(None, 45_393, b, Work::Variable),
            window_size_for(45_393, b)
        );
        // A constant-work width is its length's, whatever shares the plan.
        for mix in [Mix::G1, b] {
            assert_eq!(
                pick_window(None, 1500, mix, Work::Constant),
                constant_window_size(1500)
            );
            assert_eq!(
                pick_window(None, 45_393, mix, Work::Constant),
                constant_window_size(45_393)
            );
        }
        for c in [1u32, 2, 3, 12, 14, MAX_WINDOW, MAX_WINDOW + 1] {
            for work in [Work::Variable, Work::Constant] {
                assert_eq!(pick_window(Some(c), 1500, b, work), c);
                assert_eq!(pick_window(Some(c), 1 << 18, Mix::G1, work), c);
            }
        }
        assert!(Geometry::new(65, 0, 65, 1, 64, Work::Variable).is_err());
        assert!(Geometry::new(65, 0, 65, MAX_WINDOW + 1, 64, Work::Variable).is_err());
        assert!(Geometry::new(65, 0, 65, MAX_WINDOW, 64, Work::Variable).is_ok());
    }

    /// `slices` and `cap` must bound what the kernels index, for every window width. The
    /// segmented accumulation launches `n_windows * slices` threads and each owns
    /// `slice_len` entries, so `slices * slice_len >= cap` or the tail of a window's entry
    /// run is never accumulated and the proof is quietly short a few points.
    #[test]
    fn the_slice_plan_covers_every_entry() {
        for general in [0usize, 1, 63, 64, 65, 4095, 140_261, 1 << 18] {
            let cap = general.max(1);
            let slices = cap.div_ceil(SLICE_LEN).max(1);
            assert!(
                slices * SLICE_LEN >= cap,
                "general = {general} leaves {} entries unaccumulated",
                cap - slices * SLICE_LEN
            );
        }
    }

    #[test]
    fn fills_scale_with_the_card_and_a_t4_keeps_its_own() {
        assert_eq!(Shapes::default().sms, T4_SMS);
        assert_eq!(RESIDENT_THREADS, 10240);
        assert_eq!(FILL_GRAIN, fill_grain(T4_SMS));
        for general in [2_118, 11_571, 45_393, 90_489, 1 << 18] {
            for c in [8, 10, 13] {
                for mix in [Mix::G1, Mix::of(&[Group::G1, Group::G2, Group::G1])] {
                    let t4 = variable_slice_len(general, c, mix);
                    assert_eq!(variable_slice_on(T4_SMS, general, c, mix), t4);
                    // Twice the SMs fill with twice the threads, so never a longer slice.
                    assert!(variable_slice_on(2 * T4_SMS, general, c, mix) <= t4);
                }
            }
        }
        assert_eq!(
            reduce_groups_on(T4_SMS, 20, 4096),
            reduce_groups_for(20, 4096)
        );
        assert_eq!(reduce_groups_on(2 * T4_SMS, 20, 4096), 16);
    }

    /// One block a window at the shipped c = 8 (the floor keeps two buckets a thread),
    /// more from c = 9 up, never past the thread target; a forced count is clamped to
    /// the bucket count and carried to the kernel.
    #[test]
    fn reduce_groups_follow_the_twin_rule() {
        for c in 2..=8u32 {
            let n_windows = RECODE_BITS.div_ceil(c as usize);
            assert_eq!(reduce_groups_for(n_windows, 1 << (c - 1)), 1, "c = {c}");
        }
        for c in 9..=MAX_WINDOW {
            let n_windows = RECODE_BITS.div_ceil(c as usize);
            let n_buckets = 1usize << (c - 1);
            let g = reduce_groups_for(n_windows, n_buckets);
            assert!(g >= 2 && g.is_power_of_two(), "c = {c} gave {g}");
            assert!(n_buckets / g >= 2 * REDUCE_TG as usize, "c = {c} gave {g}");
            assert!(n_windows * (g / 2) * (REDUCE_TG as usize) < REDUCE_TARGET_THREADS);
        }
        assert_eq!(reduce_groups_for(20, 4096), 8);
        let forced = |groups| Shapes {
            reduce_groups: Some(groups),
            ..Shapes::default()
        };
        let g = Geometry::with_shapes(1000, 0, 1000, 3, 64, Work::Variable, forced(1000)).unwrap();
        assert_eq!(g.reduce_groups, 4);
        assert_eq!(g.params().reduce_groups, 4);
        assert_eq!(g.window_sums(), 4 * g.n_windows);
        let g = Geometry::with_shapes(1000, 0, 1000, 8, 64, Work::Variable, forced(2)).unwrap();
        assert_eq!(g.params().reduce_groups, 2);
        let g = Geometry::new(1 << 18, 0, 1 << 18, 13, 64, Work::Variable).unwrap();
        assert_eq!(g.reduce_groups, 8);
        assert_eq!(g.window_sums(), 160);
    }

    /// The scatter's launches tile the windows exactly once, each under the row budget
    /// unless a single window already exceeds it; the budget is half the L2 in lines.
    #[test]
    fn the_scatter_split_tiles_the_windows() {
        assert_eq!(scatter_rows_for(4 << 20), 16384);
        assert_eq!(scatter_rows_for(0), 1);
        assert_eq!(Shapes::default().scatter_rows, 16384);
        for (c, n_windows) in (2..=MAX_WINDOW).map(|c| (c, RECODE_BITS.div_ceil(c as usize))) {
            let per = 1usize << (c - 1);
            for rows in [1usize, 16384, usize::MAX] {
                let windows = scatter_windows(rows, per, n_windows);
                assert!((1..=n_windows).contains(&windows), "c = {c}");
                assert!(
                    windows * per <= rows || windows == 1,
                    "c = {c}, rows = {rows}"
                );
                let covered: usize = (0..n_windows)
                    .step_by(windows)
                    .map(|lo| (lo + windows).min(n_windows) - lo)
                    .sum();
                assert_eq!(covered, n_windows);
            }
        }
        // c = 8 through 10 fit one launch on the T4; c = 13's 20 windows of 4096 take 5.
        assert_eq!(scatter_windows(16384, 128, 32), 32);
        assert_eq!(scatter_windows(16384, 512, 26), 26);
        assert_eq!(scatter_windows(16384, 4096, 20), 4);
        assert_eq!(scatter_windows(usize::MAX, 4096, 20), 20);
    }

    /// `ones_groups` is what both the kernel's grid and the host's tail sum are sized from.
    #[test]
    fn ones_groups_stay_in_range() {
        for n in [0usize, 1, 1000, 1 << 18, 1 << 24] {
            let g = ones_groups_for(n);
            assert!((1..=256).contains(&g), "n = {n} gave {g} groups");
        }
    }

    /// The wide count is `span * slice_len` whenever some bucket of the plan can hold
    /// that many entries, and 0 (no wide launch) below that or with the path disabled;
    /// the geometry carries it to the kernel.
    #[test]
    fn merge_wide_min_follows_the_span_and_the_general_count() {
        assert_eq!(merge_wide_min_for(1 << 18, 64, 4), 256);
        assert_eq!(merge_wide_min_for(256, 64, 4), 256);
        assert_eq!(merge_wide_min_for(255, 64, 4), 0);
        assert_eq!(merge_wide_min_for(1 << 18, 64, 0), 0);
        assert_eq!(merge_wide_min_for(1 << 18, 64, 32), 2048);
        assert_eq!(merge_wide_min_for(1 << 18, 64, 1 << 13), 0);
        assert_eq!(merge_wide_min_for(1 << 18, 64, usize::MAX), 0);
        assert_eq!(merge_wide_min_for(6007, 64, 4), 256);
        for (general, want) in [(1 << 18, 256), (1000, 256), (100, 0)] {
            let g = Geometry::with_shapes(
                general,
                0,
                general,
                8,
                64,
                Work::Variable,
                Shapes {
                    wide_span: 4,
                    ..Shapes::default()
                },
            )
            .unwrap();
            assert_eq!(g.merge_wide_min, want);
            assert_eq!(g.params().merge_wide_min, want as u32);
        }
        let g = Geometry::with_shapes(
            1 << 18,
            0,
            1 << 18,
            8,
            64,
            Work::Variable,
            Shapes {
                wide_span: 0,
                ..Shapes::default()
            },
        )
        .unwrap();
        assert_eq!(g.params().merge_wide_min, 0);
        assert_eq!(
            Geometry::new(1 << 18, 0, 1 << 18, 8, 64, Work::Variable)
                .unwrap()
                .merge_wide_min,
            MERGE_WIDE_MIN_SPAN * 64
        );
    }

    // -----------------------------------------------------------------------
    // The older optional on-device checks skip loudly without NVIDIA. The mandatory
    // constant-work gates fail instead: a Rust build does not validate NVRTC/PTX or math.
    // Run the two configurations in separate processes, without changing global state:
    // G16_CUDA_MSM_LEGACY_ACC=0 cargo test -p snarkrs-cuda --features cuda --lib msm::tests::constant_work_device_ -- --ignored --test-threads=1 --nocapture
    // G16_CUDA_MSM_LEGACY_ACC=1 cargo test -p snarkrs-cuda --features cuda --lib msm::tests::constant_work_legacy_override_gate -- --ignored --exact --test-threads=1 --nocapture
    // All device tests remain ignored by default. The CPU oracles below need no device.
    // -----------------------------------------------------------------------

    // CPU oracle for the same independent-window recoding as snarkrs_msm::signed_digit.
    fn gate_digits(s: Fr, c: u32) -> Vec<i32> {
        use snarkrs_field::{BigInteger, PrimeField};
        let bits = s.into_bigint();
        (0..RECODE_BITS.div_ceil(c as usize))
            .map(|w| {
                let off = w * c as usize;
                let raw = (0..c).fold(0, |v, bit| {
                    v | ((bits.get_bit(off + bit as usize) as i32) << bit)
                });
                let carry = i32::from(off != 0 && bits.get_bit(off - 1));
                raw - i32::from(raw >= 1 << (c - 1)) * (1 << c) + carry
            })
            .collect()
    }

    fn gate_carry_scalars(c: u32) -> Vec<Fr> {
        use snarkrs_field::Field;
        let mut values = vec![Fr::zero(), Fr::one(), -Fr::one(), -Fr::from(2u64)];
        for bit in [c - 1, c, 2 * c - 1, 2 * c, 253] {
            let value = Fr::from(2u64).pow([u64::from(bit)]);
            values.extend([value - Fr::one(), value, value + Fr::one()]);
        }
        values
    }

    #[test]
    fn full_clear_opt_in_is_exact() {
        use std::ffi::OsStr;
        assert!(!full_clear_enabled(None));
        for value in ["", "0", "true", "01", "1 ", "2"] {
            assert!(!full_clear_enabled(Some(OsStr::new(value))));
        }
        assert!(full_clear_enabled(Some(OsStr::new("1"))));
    }

    #[test]
    fn full_clear_active_words_all_widths_and_work_modes() {
        for c in 2..=MAX_WINDOW {
            for n in [0, 1, 2, 65, 65536] {
                for work in [Work::Variable, Work::Constant] {
                    let g = Geometry::new(n, 0, n, c, 64, work).unwrap();
                    for group in [Group::G1, Group::G2] {
                        assert_eq!(full_clear_words(false, &g, group), None);
                        let words = full_clear_words(true, &g, group);
                        if work == Work::Constant {
                            assert_eq!(words, None);
                        } else {
                            let active = g.n_windows * g.n_buckets * group.words();
                            assert_eq!(words, Some(u32::try_from(active).unwrap()));
                            if c == 13 {
                                assert_eq!(g.rows(), 81920);
                                assert_eq!(
                                    active,
                                    if group == Group::G1 { 2621440 } else { 5242880 }
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn full_clear_word_index_limit_keeps_typed_point_path() {
        let mut g = Geometry::new(2, 0, 2, 16, 64, Work::Variable).unwrap();
        // Synthetic larger geometry: the old clear indexes points, not words.
        g.n_windows = (u32::MAX as usize / g.n_buckets / G2_WORDS) + 1;
        assert!(g.rows() < u32::MAX as usize);
        assert!(full_clear_words(true, &g, Group::G1).is_some());
        assert_eq!(full_clear_words(true, &g, Group::G2), None);
        g.n_windows *= 2;
        assert_eq!(full_clear_words(true, &g, Group::G1), None);
    }

    #[test]
    fn gate_recoding_oracle_reconstructs_carry_boundaries() {
        use snarkrs_field::Field;
        for c in [2, 3, 8, 13, 16] {
            for scalar in gate_carry_scalars(c) {
                let digits = gate_digits(scalar, c);
                assert_eq!(digits.len(), RECODE_BITS.div_ceil(c as usize));
                let mut reconstructed = Fr::zero();
                let mut weight = Fr::one();
                for digit in digits {
                    assert!(digit.unsigned_abs() <= 1 << (c - 1));
                    let term = Fr::from(u64::from(digit.unsigned_abs())) * weight;
                    reconstructed += if digit < 0 { -term } else { term };
                    weight *= Fr::from(2u64).pow([u64::from(c)]);
                }
                assert_eq!(reconstructed, scalar);
            }
        }
    }

    #[test]
    fn gate_fold_cases_straddle_the_first_three_level_boundaries() {
        for (n, want) in [
            (256, 1),
            (257, 2),
            (1024, 2),
            (1025, 3),
            (4096, 3),
            (4097, 4),
        ] {
            let geometry = Geometry::new(n, 0, n, 8, 64, Work::Constant).unwrap();
            assert_eq!(geometry.fold_levels().count(), want, "n={n}");
        }
    }

    fn gate_activity(m: &CudaMsm) -> [u64; 7] {
        let a = &m.activity;
        [
            &a.ones_allocations,
            &a.ones_launches,
            &a.ones_readbacks,
            &a.legacy_launches,
            &a.segmented_launches,
            &a.constant_launches,
            &a.fold_launches,
        ]
        .map(|v| v.load(Ordering::Relaxed))
    }

    /// A constant-work bucket as the device holds it: a projective point packed into the
    /// XYZZ slot (`proj_pack` in `kernels/msm.cu`), X, Y, Z and an unused fourth
    /// coordinate. (X : Y : Z) is the Jacobian (X Z, Y Z^2, Z); Z = 0 is the identity.
    fn packed_proj_g1(p: &PackedXyzzG1) -> G1Projective {
        let z = p.zz.to_fq();
        if z.is_zero() {
            return G1Projective::zero();
        }
        G1Projective::new_unchecked(p.x.to_fq() * z, p.y.to_fq() * z * z, z)
    }

    fn packed_proj_g2(p: &PackedXyzzG2) -> G2Projective {
        let z = p.zz.to_fq2();
        if z.is_zero() {
            return G2Projective::zero();
        }
        G2Projective::new_unchecked(p.x.to_fq2() * z, p.y.to_fq2() * z * z, z)
    }

    fn gate_plan<'a>(
        m: &CudaMsm,
        scalars: Scalars<'a>,
        off: usize,
        n: usize,
        c: u32,
        len: usize,
    ) -> Plan<'a> {
        let general = if m.work == Work::Constant {
            n
        } else {
            scalars.general_in(&(off..off + n))
        };
        let geometry = Geometry::new(n, off, general, c, len, m.work).unwrap();
        // Same checked allocations as Plan::new, with explicit public geometry instead
        // of process-wide window/slice environment overrides.
        Plan {
            counts: m.scratch(geometry.count_words()).unwrap(),
            cursor: m.scratch(geometry.rows()).unwrap(),
            entries: m
                .scratch(geometry.n_windows * geometry.cap * ENTRY_WORDS)
                .unwrap(),
            geometry,
            scalars: scalars.buf,
            index: scalars.index,
        }
    }

    fn gate_base_weight(index: usize) -> i64 {
        if index < 3 {
            return 101 + index as i64;
        }
        match index % 7 {
            0 => 0,
            1 | 2 => -1,
            _ => 1,
        }
    }

    fn gate_signed_scalar(value: i64) -> Fr {
        let scalar = Fr::from(value.unsigned_abs());
        if value < 0 {
            -scalar
        } else {
            scalar
        }
    }

    fn gate_inspect_digits(m: &CudaMsm, p: &Plan<'_>, values: &[Fr]) -> Vec<i64> {
        m.launch_digits(p).unwrap();
        let counts = download(&m.stream, &p.counts, "counts").unwrap();
        let cursors = download(&m.stream, &p.cursor, "cursor").unwrap();
        let entries = download(&m.stream, &p.entries, "entries").unwrap();
        let digits: Vec<_> = values.iter().map(|s| gate_digits(*s, p.c)).collect();
        let mut expected_counts = vec![0u32; p.rows()];
        let mut dummy_sums = vec![0i64; p.n_windows * p.dummy_rows];
        let real_rows = p.n_windows * p.n_buckets;
        #[allow(clippy::needless_range_loop)]
        for w in 0..p.n_windows {
            for (i, scalar) in values.iter().enumerate() {
                let digit = digits[i][w];
                if m.work == Work::Variable && (scalar.is_zero() || scalar.is_one() || digit == 0) {
                    continue;
                }
                let row = if digit == 0 {
                    let dummy = w * p.dummy_rows + (i & (p.dummy_rows - 1));
                    dummy_sums[dummy] += gate_base_weight(3 + i);
                    real_rows + dummy
                } else {
                    w * p.n_buckets + digit.unsigned_abs() as usize - 1
                };
                expected_counts[row] += 1;
            }
            let mut seen = vec![0; values.len()];
            let mut cursor = w * p.cap;
            let rows = (w * p.n_buckets..(w + 1) * p.n_buckets)
                .chain(real_rows + w * p.dummy_rows..real_rows + (w + 1) * p.dummy_rows);
            for row in rows {
                assert_eq!(counts[row], expected_counts[row], "window {w}, row {row}");
                let end = cursor + counts[row] as usize;
                assert_eq!(cursors[row] as usize, end);
                assert!(end <= (w + 1) * p.cap);
                for slot in cursor..end {
                    assert_eq!(entries[2 * slot] as usize, row);
                    let packed = entries[2 * slot + 1];
                    let index = (packed >> 1) as usize;
                    assert!(index < p.n);
                    seen[index] += 1;
                    let digit = digits[index][w];
                    assert_eq!(packed & 1, u32::from(digit < 0));
                    let want_row = if digit == 0 {
                        assert_eq!(m.work, Work::Constant);
                        real_rows + w * p.dummy_rows + (index & (p.dummy_rows - 1))
                    } else {
                        w * p.n_buckets + digit.unsigned_abs() as usize - 1
                    };
                    assert_eq!(row, want_row);
                }
                cursor = end;
            }
            for (i, scalar) in values.iter().enumerate() {
                let active = m.work == Work::Constant
                    || (!scalar.is_zero() && !scalar.is_one() && digits[i][w] != 0);
                assert_eq!(seen[i], usize::from(active), "window {w}, scalar {i}");
            }
            if m.work == Work::Constant {
                assert_eq!(cursor - w * p.cap, p.n);
            }
        }
        if p.n != 0 && m.work == Work::Constant {
            assert!(
                dummy_sums.iter().any(|sum| *sum != 0),
                "dummy arithmetic must be observable"
            );
        }
        dummy_sums
    }

    fn gate_device_case(m: &CudaMsm, values: &[Fr], c: u32, len: usize, legacy: bool) {
        use snarkrs_field::{CurveGroup, PrimeGroup};
        eprintln!(
            "CUDA work gate: {:?}, n={}, c={c}, slice={len}, legacy={legacy}",
            m.work,
            values.len()
        );
        let mut padded = vec![Fr::from(123u64), -Fr::one()];
        padded.extend_from_slice(values);
        let scalars = m.upload_scalars(&padded).unwrap();
        let p = gate_plan(m, scalars.as_scalars(), 2, values.len(), c, len);
        let dummy_sums = gate_inspect_digits(m, &p, values);
        let g1 = G1Projective::generator();
        let g2 = G2Projective::generator();
        let a1 = g1.into_affine();
        let a2 = g2.into_affine();
        let b1: Vec<_> = (0..values.len() + 3)
            .map(|i| match gate_base_weight(i) {
                0 => G1Affine::identity(),
                1 => a1,
                -1 => -a1,
                weight => (g1 * gate_signed_scalar(weight)).into_affine(),
            })
            .collect();
        let b2: Vec<_> = (0..values.len() + 3)
            .map(|i| match gate_base_weight(i) {
                0 => G2Affine::identity(),
                1 => a2,
                -1 => -a2,
                weight => (g2 * gate_signed_scalar(weight)).into_affine(),
            })
            .collect();
        let db1 = m.upload_g1_bases(&b1).unwrap();
        let db2 = m.upload_g2_bases(&b2).unwrap();
        // Independently weighted Fr sum and one generator multiplication per group.
        let want = values.iter().enumerate().fold(Fr::zero(), |sum, (i, s)| {
            sum + *s * gate_signed_scalar(gate_base_weight(3 + i))
        });
        for job in [
            Job::G1(JobG1 {
                bases: &db1,
                base_off: 3,
                scalars: scalars.as_scalars(),
                scalar_off: 2,
                n: values.len(),
            }),
            Job::G2(JobG2 {
                bases: &db2,
                base_off: 3,
                scalars: scalars.as_scalars(),
                scalar_off: 2,
                n: values.len(),
            }),
        ] {
            let before = gate_activity(m);
            let out = Outputs::new(m, &job, &p).unwrap();
            assert_eq!(out.ones.is_none(), m.work == Work::Constant);
            assert_eq!(
                out.ones_groups,
                if m.work == Work::Constant {
                    0
                } else {
                    ones_groups_for(values.len())
                }
            );
            m.launch_points(&job, &out, &p).unwrap();
            m.stream.synchronize().unwrap();
            let result = out
                .combine(&p, &out.queue_readback(m, &p).unwrap())
                .unwrap();
            if out.group == Group::G2 {
                assert_eq!(result.g2().unwrap(), g2 * want);
            } else {
                assert_eq!(result.g1().unwrap(), g1 * want);
            }
            if p.dummy_rows != 0 {
                // Read the actual accumulated dummy buckets, not only the reduced MSM. On a
                // constant-work plan they are packed projective points.
                let words = out.group.words();
                let view = out.buckets.slice(p.n_windows * p.n_buckets * words..);
                let stored = m.stream.clone_dtoh(&view).unwrap();
                m.stream.synchronize().unwrap();
                if out.group == Group::G2 {
                    let points = from_words::<PackedXyzzG2>(&stored).unwrap();
                    assert_eq!(points.len(), dummy_sums.len());
                    for (point, sum) in points.iter().zip(&dummy_sums) {
                        let positive = g2 * Fr::from(sum.unsigned_abs());
                        assert_eq!(
                            packed_proj_g2(point),
                            if *sum < 0 { -positive } else { positive }
                        );
                    }
                } else {
                    let points = from_words::<PackedXyzzG1>(&stored).unwrap();
                    assert_eq!(points.len(), dummy_sums.len());
                    for (point, sum) in points.iter().zip(&dummy_sums) {
                        let positive = g1 * Fr::from(sum.unsigned_abs());
                        assert_eq!(
                            packed_proj_g1(point),
                            if *sum < 0 { -positive } else { positive }
                        );
                    }
                }
            }
            let after = gate_activity(m);
            let delta: Vec<_> = after.iter().zip(before).map(|(a, b)| a - b).collect();
            let expected = if m.work == Work::Constant {
                [0, 0, 0, 0, 0, 1, p.fold_levels().count() as u64]
            } else if legacy {
                [1, 1, 1, 1, 0, 0, 0]
            } else {
                [1, 1, 1, 0, 1, 0, 0]
            };
            assert_eq!(delta, expected, "allocation/launch/readback accounting");
        }
    }

    #[test]
    #[ignore = "opt-in NVIDIA full-clear scope gate; fails without device"]
    fn full_clear_device_poisoned_scope() {
        use snarkrs_field::{Fq, Fq2};
        assert!(full_clear_enabled(
            std::env::var_os("G16_CUDA_MSM_FULL_CLEAR").as_deref()
        ));
        let cuda = Cuda::new(0).expect("NVIDIA full-clear gate requires CUDA");
        let module = CudaMsm::compile_with(&cuda, Work::Constant).unwrap();
        let mut m = CudaMsm::from_module(&cuda, module).unwrap();
        assert!(m.full_bucket_clear, "constructor must receive the opt-in");
        let scalars = m.upload_scalars(&[Fr::from(7u64); 2]).unwrap();
        let b1 = m.upload_g1_bases(&[G1Affine::identity(); 2]).unwrap();
        let b2 = m.upload_g2_bases(&[G2Affine::identity(); 2]).unwrap();
        for c in 2..=MAX_WINDOW {
            for work in [Work::Variable, Work::Constant] {
                m.work = work;
                let p = gate_plan(&m, scalars.as_scalars(), 0, 2, c, 64);
                for job in [
                    Job::G1(JobG1 {
                        bases: &b1,
                        base_off: 0,
                        scalars: scalars.as_scalars(),
                        scalar_off: 0,
                        n: 2,
                    }),
                    Job::G2(JobG2 {
                        bases: &b2,
                        base_off: 0,
                        scalars: scalars.as_scalars(),
                        scalar_off: 0,
                        n: 2,
                    }),
                ] {
                    let mut out = Outputs::new(&m, &job, &p).unwrap();
                    let pw = job.group().words();
                    let active = p.rows() * pw;
                    // Oversized reused storage, including a non-point-aligned tail.
                    out.buckets = m.alloc_words(active + 3 * pw + 17).unwrap();
                    let identity = match job.group() {
                        Group::G1 => as_words(&[PackedXyzzG1 {
                            y: PackedFq::from_fq(&Fq::one()),
                            ..Default::default()
                        }])
                        .to_vec(),
                        Group::G2 => as_words(&[PackedXyzzG2 {
                            y: PackedFq2::from_fq2(&Fq2::one()),
                            ..Default::default()
                        }])
                        .to_vec(),
                    };
                    for enabled in [false, true] {
                        m = m.with_full_bucket_clear(enabled);
                        for byte in [0xa5u8, 0x3c] {
                            let bytes = out.buckets.len() * 4;
                            {
                                let (ptr, _record) = out.buckets.device_ptr_mut(&m.stream);
                                // SAFETY: the allocation owns bytes bytes, and poison and clear
                                // are ordered on the same stream, including on buffer reuse.
                                unsafe {
                                    cudarc::driver::result::memset_d8_async(
                                        ptr,
                                        byte,
                                        bytes,
                                        m.stream.cu_stream(),
                                    )
                                }
                                .unwrap();
                            }
                            let params = m.point_params(&out, &p);
                            m.launch_clear(&job, &out, &p, &params).unwrap();
                            let words = download(&m.stream, &out.buckets, "full clear").unwrap();
                            let poison = u32::from_ne_bytes([byte; 4]);
                            assert!(words[active..].iter().all(|w| *w == poison));
                            let mut want = vec![poison; pw];
                            if work == Work::Constant {
                                want.copy_from_slice(&identity);
                            } else if enabled {
                                want.fill(0);
                            }
                            // Without the opt-in a variable plan is not cleared at all: its
                            // merges write every row the accumulation did not.
                            for row in words[..active].chunks_exact(pw) {
                                assert_eq!(row, want, "c={c}, work={work:?}, enabled={enabled}");
                            }
                        }
                    }
                }
            }
        }
    }

    fn full_clear_gate_scalars(kind: &str, work: Work) -> Vec<Fr> {
        let mut values = review_scalars(65, kind);
        if work == Work::Constant {
            // Indices 0 and 64 share dummy row 0 and both have base weight +1.
            values[64] = Fr::zero();
        }
        values
    }

    #[test]
    fn full_clear_gate_fixtures_exercise_dummy_arithmetic() {
        for kind in ["uniform", "mixed"] {
            let original = review_scalars(65, kind);
            for work in [Work::Variable, Work::Constant] {
                let values = full_clear_gate_scalars(kind, work);
                assert_eq!(values.len(), 65);
                if work == Work::Variable {
                    assert_eq!(values, original);
                } else {
                    assert_eq!(values[..64], original[..64]);
                }
                for c in 2..=MAX_WINDOW {
                    let general = values
                        .iter()
                        .filter(|s| !s.is_zero() && !s.is_one())
                        .count();
                    let g = Geometry::new(65, 2, general, c, 64, work).unwrap();
                    let digits: Vec<_> = values.iter().map(|s| gate_digits(*s, c)).collect();
                    let mut dummy_sums = vec![0i64; g.n_windows * g.dummy_rows];
                    let mut emitted = 0;
                    let mut nonzero_general = 0;
                    for w in 0..g.n_windows {
                        for (i, scalar) in values.iter().enumerate() {
                            let digit = digits[i][w];
                            if !scalar.is_zero() && !scalar.is_one() && digit != 0 {
                                nonzero_general += 1;
                            }
                            if work == Work::Variable
                                && (scalar.is_zero() || scalar.is_one() || digit == 0)
                            {
                                continue;
                            }
                            emitted += 1;
                            if digit == 0 {
                                dummy_sums[w * g.dummy_rows + (i & (g.dummy_rows - 1))] +=
                                    gate_base_weight(3 + i);
                            }
                        }
                        if work == Work::Constant {
                            assert_eq!(g.dummy_rows, 64);
                            assert!(
                                (1..=2).contains(&dummy_sums[w * g.dummy_rows]),
                                "kind={kind}, work={work:?}, c={c}, window={w}"
                            );
                        }
                    }
                    if work == Work::Constant {
                        assert_eq!(emitted, 65 * g.n_windows);
                        assert!(values[64].is_zero());
                    } else {
                        assert_eq!(g.dummy_rows, 0);
                        assert!(dummy_sums.is_empty());
                        assert_eq!(emitted, nonzero_general);
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "opt-in NVIDIA full-clear MSM gate; requires poisoned scratch"]
    fn full_clear_device_msms() {
        assert!(full_clear_enabled(
            std::env::var_os("G16_CUDA_MSM_FULL_CLEAR").as_deref()
        ));
        assert!(poison(), "run with G16_CUDA_MSM_POISON=1");
        assert!(!legacy_accumulate(), "run with G16_CUDA_MSM_LEGACY_ACC=0");
        let cuda = Cuda::new(0).expect("NVIDIA full-clear gate requires CUDA");
        let module = CudaMsm::compile_with(&cuda, Work::Constant).unwrap();
        let mut m = CudaMsm::from_module(&cuda, module).unwrap();
        assert!(m.full_bucket_clear, "constructor must receive the opt-in");
        for work in [Work::Variable, Work::Constant] {
            m.work = work;
            for c in 2..=MAX_WINDOW {
                for values in [
                    vec![],
                    vec![Fr::from(7u64)],
                    vec![Fr::from(7u64), -Fr::from(7u64)],
                ] {
                    gate_device_case(&m, &values, c, 64, false);
                }
            }
            for c in [2, 3, 8, 13, 16] {
                let carry: Vec<_> = gate_carry_scalars(c).into_iter().cycle().take(65).collect();
                for values in [
                    vec![Fr::zero(); 65],
                    vec![Fr::one(); 65],
                    carry,
                    full_clear_gate_scalars("uniform", work),
                    full_clear_gate_scalars("mixed", work),
                ] {
                    gate_device_case(&m, &values, c, 64, false);
                }
            }
        }
    }

    #[test]
    #[ignore = "mandatory NVIDIA work-property gate; fails without device"]
    fn constant_work_device_accounting() {
        use snarkrs_field::PrimeField;
        assert!(
            !legacy_accumulate(),
            "run this gate with G16_CUDA_MSM_LEGACY_ACC=0"
        );
        let cuda = Cuda::new(0).expect("NVIDIA work gate requires CUDA");
        let variable = CudaMsm::from_module(&cuda, CudaMsm::compile(&cuda).unwrap()).unwrap();
        let module = CudaMsm::compile_with(&cuda, Work::Constant).unwrap();
        let constant = CudaMsm::from_module(&cuda, module).unwrap().constant_work();
        let mut seed = 19u64;
        let n = 129;
        let cases = [
            vec![Fr::zero(); n],
            vec![Fr::one(); n],
            (0..n).map(|i| Fr::from((i % 2) as u64)).collect(),
            (0..n)
                .map(|i| if i % 64 == 0 { -Fr::one() } else { Fr::zero() })
                .collect(),
            (0..n)
                .map(|_| {
                    let mut bytes = [0u8; 32];
                    for chunk in bytes.chunks_mut(8) {
                        chunk.copy_from_slice(&splitmix(&mut seed).to_le_bytes());
                    }
                    Fr::from_le_bytes_mod_order(&bytes)
                })
                .collect(),
        ];
        for values in cases {
            gate_device_case(&constant, &values, 3, 3, false);
            gate_device_case(&variable, &values, 3, 3, false);
        }
    }

    #[test]
    #[ignore = "mandatory NVIDIA fold/recoding boundary gate; fails without device"]
    fn constant_work_device_boundaries() {
        assert!(
            !legacy_accumulate(),
            "run this gate with G16_CUDA_MSM_LEGACY_ACC=0"
        );
        let cuda = Cuda::new(0).expect("NVIDIA boundary gate requires CUDA");
        let variable = CudaMsm::from_module(&cuda, CudaMsm::compile(&cuda).unwrap()).unwrap();
        let module = CudaMsm::compile_with(&cuda, Work::Constant).unwrap();
        let constant = CudaMsm::from_module(&cuda, module).unwrap().constant_work();
        for (n, c, len) in [
            (0, 2, 3),
            (65, 2, 3),
            (65, 16, 65),
            (256, 8, 64),
            (257, 8, 64),
            (1024, 8, 64),
            (1025, 8, 64),
            (4096, 8, 64),
            (4097, 8, 64),
            (65537, 8, 64),
        ] {
            let corpus = gate_carry_scalars(c);
            let values: Vec<_> = corpus.into_iter().cycle().take(n).collect();
            gate_device_case(&constant, &values, c, len, false);
            gate_device_case(&variable, &values, c, len, false);
        }
    }

    #[test]
    #[ignore = "mandatory separate-process G16_CUDA_MSM_LEGACY_ACC=1 NVIDIA gate"]
    fn constant_work_legacy_override_gate() {
        // The environment is supplied to this process, never mutated by a test.
        assert!(
            legacy_accumulate(),
            "run this gate with G16_CUDA_MSM_LEGACY_ACC=1"
        );
        let cuda = Cuda::new(0).expect("NVIDIA legacy override gate requires CUDA");
        let variable = CudaMsm::from_module(&cuda, CudaMsm::compile(&cuda).unwrap()).unwrap();
        let module = CudaMsm::compile_with(&cuda, Work::Constant).unwrap();
        let constant = CudaMsm::from_module(&cuda, module).unwrap().constant_work();
        let values: Vec<_> = gate_carry_scalars(3)
            .into_iter()
            .cycle()
            .take(129)
            .collect();
        gate_device_case(&constant, &values, 3, 3, true);
        gate_device_case(&variable, &values, 3, 3, true);
    }

    fn device() -> Option<Cuda> {
        match Cuda::new(0) {
            Ok(c) => {
                let (major, minor) = c.compute_capability();
                eprintln!(
                    "cuda device: {} (sm_{major}{minor}, {} SMs)",
                    c.device_name(),
                    c.sm_count()
                );
                Some(c)
            }
            Err(e) => {
                resources::skip(format_args!("cuda MSM test, no usable device: {e}"));
                None
            }
        }
    }

    /// Two proofs' MSMs on one key at once, under a limit that holds one batch of them and
    /// not two: both run whole and right, and the two batches are never allocated together.
    /// Without the plan lock both read the same free memory, both plan a whole batch, and
    /// both allocate it.
    #[test]
    #[ignore = "requires a CUDA device and sha256/circuit.zkey under G16_ARTIFACTS or bench/artifacts"]
    fn concurrent_msms_plan_their_memory_one_at_a_time() {
        let Some(cuda) = device() else { return };
        let path = std::env::var_os("G16_ARTIFACTS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts")
            })
            .join("sha256/circuit.zkey");
        let pk = ProvingKey::load(&path).expect("sha256 key");
        let mut seed = 0x0C0C_0C0Cu64;
        let mut fr = || Fr::from(splitmix(&mut seed));
        let witness: Vec<Fr> = (0..pk.n_vars).map(|_| fr()).collect();
        let h = HPoly::Host((0..pk.domain_size).map(|_| fr()).collect());
        let mut msm = CudaMsm::new(&cuda, &pk).unwrap();
        let alone = msm
            .msms(&witness, &h, &mut StageTimings::default())
            .unwrap();
        assert_eq!(msm.last_runs(), 1);
        let one = msm.activity.peak_in_flight.load(Ordering::SeqCst);
        assert!(one > 0, "no batch was counted");

        msm.vram_limit = Some(one + one / 2);
        msm.activity.peak_in_flight.store(0, Ordering::SeqCst);
        let both = std::sync::Barrier::new(2);
        for _ in 0..4 {
            std::thread::scope(|s| {
                let proofs = [0, 1].map(|_| {
                    s.spawn(|| {
                        both.wait();
                        msm.msms(&witness, &h, &mut StageTimings::default())
                    })
                });
                for p in proofs {
                    assert_eq!(p.join().unwrap().unwrap(), alone);
                }
            });
        }
        assert_eq!(
            msm.activity.peak_in_flight.load(Ordering::SeqCst),
            one,
            "two MSM batches of {one} bytes were allocated at once under a limit of {}",
            one + one / 2
        );
    }

    /// Variable and constant work on the sha256 key, whose A and B queries are 36% and 64%
    /// at infinity, read only the live positions, in one batch and cut into runs that do
    /// not line up with them, and agree with variable work without the index, which reads
    /// every position.
    #[test]
    #[ignore = "requires a CUDA device and sha256/circuit.zkey under G16_ARTIFACTS or bench/artifacts"]
    fn both_works_read_only_the_live_bases_whole_and_in_runs() {
        let Some(cuda) = device() else { return };
        let path = std::env::var_os("G16_ARTIFACTS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts")
            })
            .join("sha256/circuit.zkey");
        let pk = ProvingKey::load(&path).expect("sha256 key");
        let mut seed = 0x11FE_0000_0000_0001u64;
        let mut fr = || match splitmix(&mut seed) % 4 {
            0 => Fr::zero(),
            1 => Fr::one(),
            v => Fr::from(splitmix(&mut seed)) * Fr::from(v),
        };
        let witness: Vec<Fr> = (0..pk.n_vars).map(|_| fr()).collect();
        let h_host: Vec<Fr> = (0..pk.domain_size).map(|_| fr()).collect();
        let h = HPoly::Host(h_host.clone());
        let mut every = CudaMsm::new(&cuda, &pk).unwrap();
        (every.a_live, every.b_live) = (None, None);
        let want = every
            .msms(&witness, &h, &mut StageTimings::default())
            .unwrap();
        let module = CudaMsm::compile_with(&cuda, Work::Constant).unwrap();
        let constant = CudaMsm::from_module(&cuda, module)
            .unwrap()
            .with_key(&pk)
            .unwrap()
            .constant_work();
        for m in [CudaMsm::new(&cuda, &pk).unwrap(), constant] {
            let work = m.work;
            let (a, b) = (m.a_live.as_ref().unwrap(), m.b_live.as_ref().unwrap());
            assert_eq!(a.positions.len(), 59170 - 21041);
            assert_eq!(b.positions.len(), 59170 - 37586);
            let got = m.msms(&witness, &h, &mut StageTimings::default()).unwrap();
            assert_eq!(m.last_runs(), 1);
            assert_eq!(got, want, "{work:?}");
            let w = m.upload_scalars(&witness).unwrap();
            let hs = m.upload_scalars(&h_host).unwrap();
            for run in [1000, 1 << 14] {
                let got = m
                    .run_schedule(w.as_scalars(), hs.as_scalars(), h_host.len(), run)
                    .unwrap();
                assert!(m.last_runs() > 3, "{work:?} run {run}");
                assert_eq!(got, want, "{work:?} run {run}");
            }
            // Unclassified, as `msms_resident` reads the witness.
            let wd = Scalars::device_std(&w.buf, witness.len()).unwrap();
            let got = m
                .run_schedule(wd, hs.as_scalars(), h_host.len(), 1 << 14)
                .unwrap();
            assert_eq!(got, want, "{work:?} unclassified");
        }
    }

    fn splitmix(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A handful of scalars against a naive sum, before anything the size of a real circuit.
    ///
    /// This is the test that isolates the point arithmetic and the launch geometry: if the
    /// digit recoding, `pt_madd`, the block sizes or the zeroing are wrong, it fails here
    /// rather than 140,000 points later inside a proof that merely does not verify. The
    /// scalars are deliberately dense in 0 and 1, which is what a witness looks like and
    /// what the kernels take a different path for.
    #[test]
    #[ignore = "needs an NVIDIA device"]
    fn small_g1_msm_matches_a_naive_sum() {
        use snarkrs_field::{CurveGroup, PrimeField, PrimeGroup};
        let Some(cuda) = device() else { return };
        let m = CudaMsm::without_key(&cuda).expect("compile MSM unit");
        let mut seed = 0x1234_5678_9abc_def0u64;
        for n in [1usize, 2, 3, 31, 32, 33, 257, 1000] {
            let mut bases = Vec::with_capacity(n);
            let mut scalars = Vec::with_capacity(n);
            let mut cur = G1Projective::generator();
            for i in 0..n {
                cur += G1Projective::generator();
                bases.push(cur.into_affine());
                scalars.push(match i % 4 {
                    0 => Fr::zero(),
                    1 => Fr::one(),
                    _ => {
                        let mut b = [0u8; 32];
                        for c in b.chunks_mut(8) {
                            c.copy_from_slice(&splitmix(&mut seed).to_le_bytes());
                        }
                        Fr::from_le_bytes_mod_order(&b)
                    }
                });
            }
            let want = bases
                .iter()
                .zip(&scalars)
                .fold(G1Projective::zero(), |a, (b, s)| a + *b * s);
            let db = m.upload_g1_bases(&bases).expect("upload bases");
            let ds = m.upload_scalars(&scalars).expect("upload scalars");
            let got = m
                .msm(Job::G1(JobG1 {
                    bases: &db,
                    base_off: 0,
                    scalars: ds.as_scalars(),
                    scalar_off: 0,
                    n,
                }))
                .expect("msm")
                .g1()
                .expect("G1 result");
            assert_eq!(got.into_affine(), want.into_affine(), "n = {n}");
        }
    }

    /// The same for G2, which is a different field, different kernels, and the ones that sit
    /// at the 255-register ceiling.
    #[test]
    #[ignore = "needs an NVIDIA device"]
    fn small_g2_msm_matches_a_naive_sum() {
        use snarkrs_field::{CurveGroup, PrimeGroup};
        let Some(cuda) = device() else { return };
        let m = CudaMsm::without_key(&cuda).expect("compile MSM unit");
        let n = 200usize;
        let mut bases = Vec::with_capacity(n);
        let mut scalars = Vec::with_capacity(n);
        let mut cur = G2Projective::generator();
        for i in 0..n {
            cur += G2Projective::generator();
            bases.push(cur.into_affine());
            scalars.push(Fr::from((i as u64) * 7919 + 3));
        }
        scalars[0] = Fr::zero();
        scalars[1] = Fr::one();
        let want = bases
            .iter()
            .zip(&scalars)
            .fold(G2Projective::zero(), |a, (b, s)| a + *b * s);
        let db = m.upload_g2_bases(&bases).expect("upload bases");
        let ds = m.upload_scalars(&scalars).expect("upload scalars");
        let got = m
            .msm(Job::G2(JobG2 {
                bases: &db,
                base_off: 0,
                scalars: ds.as_scalars(),
                scalar_off: 0,
                n,
            }))
            .expect("msm")
            .g2()
            .expect("G2 result");
        assert_eq!(got.into_affine(), want.into_affine());
    }

    /// The path stage 9 actually takes: scalars that are already a device buffer, never
    /// copied to the host. Checked against the host-packed path on the same values, because
    /// the Montgomery-versus-standard asymmetry silently costs a factor of R if it is got
    /// wrong and there is no other symptom.
    #[test]
    #[ignore = "needs an NVIDIA device"]
    fn device_resident_scalars_agree_with_host_packing() {
        use snarkrs_field::{CurveGroup, PrimeGroup};
        let Some(cuda) = device() else { return };
        let m = CudaMsm::without_key(&cuda).expect("compile MSM unit");
        let n = 512usize;
        let mut bases = Vec::with_capacity(n);
        let mut scalars = Vec::with_capacity(n);
        let mut cur = G1Projective::generator();
        for i in 0..n {
            cur += G1Projective::generator();
            bases.push(cur.into_affine());
            scalars.push(Fr::from((i as u64) * 104_729 + 17));
        }
        let want = bases
            .iter()
            .zip(&scalars)
            .fold(G1Projective::zero(), |a, (b, s)| a + *b * s);
        let db = m.upload_g1_bases(&bases).expect("upload bases");

        let host = m.upload_scalars(&scalars).expect("upload scalars");
        let run = |sc: Scalars<'_>| {
            m.msm(Job::G1(JobG1 {
                bases: &db,
                base_off: 0,
                scalars: sc,
                scalar_off: 0,
                n,
            }))
            .expect("msm")
            .g1()
            .expect("G1 result")
        };
        assert_eq!(run(host.as_scalars()).into_affine(), want.into_affine());

        // Now the same values as a Montgomery buffer on the device, converted in place, the
        // way `stages` leaves H behind.
        let packed = snarkrs_gpu_layout::PackedFr::pack_slice(&scalars);
        let mont = upload_words(m.stream(), as_words(&packed)).expect("upload Montgomery H");
        let std = m
            .scalars_from_device_mont(&mont, n)
            .expect("convert to standard form");
        assert_eq!(run(std.as_scalars()).into_affine(), want.into_affine());
    }

    /// A device handle from another backend must come back as an error, not as a panic and
    /// certainly not as a dereferenced foreign pointer.
    #[test]
    #[ignore = "needs an NVIDIA device"]
    fn an_h_handle_from_another_backend_is_refused() {
        let Some(cuda) = device() else { return };
        let m = CudaMsm::without_key(&cuda).expect("compile MSM unit");
        let h = HPoly::Device {
            tag: "metal",
            len: 8,
            data: std::sync::Arc::new(()),
        };
        let msg = m
            .msms(&[], &h, &mut StageTimings::default())
            .expect_err("a foreign device handle must be refused, not read")
            .to_string();
        assert!(msg.contains("metal"), "unhelpful message: {msg}");
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    }

    /// The constant-work MSM's phases across scalar classes at each `n`, interleaved so a
    /// drift in the machine lands on every class alike: zeros, ones, bits, dense random,
    /// one dense value everywhere (every entry of a window in one bucket) and small values
    /// (window zero only). Every rep times each class's digit pipeline, clear,
    /// accumulation, fold and reduce between an event pair on the stream; medians and
    /// ranges over the reps after the warm-up. `G16_REVIEW_N` is a comma-separated list of
    /// lengths (2^18 by default), `G16_REVIEW_SET` picks classes by name (all six by
    /// default) and `G16_REVIEW_REPS` sets the reps (12). The Metal twin is
    /// `constant_work_phase_flatness` in msm_gpu_probes.rs.
    #[test]
    #[ignore = "GPU measurement; run explicitly on the measurement machine"]
    fn constant_work_phase_flatness() {
        use snarkrs_field::{CurveGroup, PrimeField, PrimeGroup};
        let lengths: Vec<usize> = std::env::var("G16_REVIEW_N")
            .ok()
            .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| vec![1 << 18]);
        let pick: Option<Vec<String>> = std::env::var("G16_REVIEW_SET")
            .ok()
            .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
        let reps: usize = std::env::var("G16_REVIEW_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);
        let warm = 2;
        let cuda = Cuda::new(0).expect("GPU measurement requires CUDA");
        let module = CudaMsm::compile_with(&cuda, Work::Constant).expect("compile MSM unit");
        let m = CudaMsm::from_module(&cuda, module)
            .expect("bind the MSM kernels")
            .constant_work();
        let n_max = *lengths.iter().max().unwrap();
        // Every seventh base at infinity, as the tests' `bases_with_infinity`.
        let mut p1 = G1Projective::generator();
        let mut p2 = G2Projective::generator();
        let (mut g1, mut g2) = (Vec::with_capacity(n_max), Vec::with_capacity(n_max));
        for _ in 0..n_max {
            p1 += G1Projective::generator();
            p2 += G2Projective::generator();
            g1.push(p1);
            g2.push(p2);
        }
        let mut g1 = G1Projective::normalize_batch(&g1);
        let mut g2 = G2Projective::normalize_batch(&g2);
        for i in (3..n_max).step_by(7) {
            g1[i] = G1Affine::identity();
            g2[i] = G2Affine::identity();
        }
        let b1 = m.upload_g1_bases(&g1).unwrap();
        let b2 = m.upload_g2_bases(&g2).unwrap();
        for &n in &lengths {
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let bits: Vec<Fr> = (0..n).map(|_| Fr::from(next() & 1)).collect();
            let dense: Vec<Fr> = (0..n)
                .map(|_| {
                    let mut bytes = [0u8; 32];
                    for b in &mut bytes {
                        *b = next() as u8;
                    }
                    Fr::from_le_bytes_mod_order(&bytes)
                })
                .collect();
            let one_value = -Fr::from(0x7f3a_19c5_d02b_6e41u64);
            let sets = [
                ("zeros", vec![Fr::from(0u64); n]),
                ("ones", vec![Fr::from(1u64); n]),
                ("bits", bits),
                ("dense", dense),
                ("onevalue", vec![one_value; n]),
                ("small", (0..n).map(|i| Fr::from((i % 5) as u64)).collect()),
            ];
            let sets: Vec<_> = sets
                .into_iter()
                .filter(|(name, _)| pick.as_ref().is_none_or(|p| p.iter().any(|q| q == name)))
                .collect();
            let time = |f: &dyn Fn() -> Result<(), ProveError>| -> f64 {
                let ev = || {
                    m.ctx
                        .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                        .unwrap()
                };
                let (start, end) = (ev(), ev());
                start.record(&m.stream).unwrap();
                f().unwrap();
                end.record(&m.stream).unwrap();
                m.stream.synchronize().unwrap();
                elapsed_us(&start, &end).unwrap() as f64 / 1e3
            };
            let phases = ["digits", "clear", "accum", "fold", "reduce"];
            for group in ["g1", "g2"] {
                let scalars: Vec<ScalarBuf> = sets
                    .iter()
                    .map(|(_, s)| m.upload_scalars(s).unwrap())
                    .collect();
                let jobs: Vec<Job<'_>> = scalars
                    .iter()
                    .map(|s| {
                        if group == "g1" {
                            Job::G1(JobG1 {
                                bases: &b1,
                                base_off: 0,
                                scalars: s.as_scalars(),
                                scalar_off: 0,
                                n,
                            })
                        } else {
                            Job::G2(JobG2 {
                                bases: &b2,
                                base_off: 0,
                                scalars: s.as_scalars(),
                                scalar_off: 0,
                                n,
                            })
                        }
                    })
                    .collect();
                let plans: Vec<Plan<'_>> = scalars
                    .iter()
                    .map(|s| Plan::new(&m, s.as_scalars(), 0, n, Mix::G1).unwrap())
                    .collect();
                let outs: Vec<Outputs> = jobs
                    .iter()
                    .zip(&plans)
                    .map(|(job, plan)| Outputs::new(&m, job, plan).unwrap())
                    .collect();
                let mut t: Vec<[Vec<f64>; 5]> = sets.iter().map(|_| Default::default()).collect();
                for rep in 0..warm + reps {
                    for (i, ((job, plan), out)) in jobs.iter().zip(&plans).zip(&outs).enumerate() {
                        let params = m.point_params(out, plan);
                        let d = time(&|| m.launch_digits(plan));
                        let c = time(&|| m.launch_clear(job, out, plan, &params));
                        let a = time(&|| m.launch_accumulate(job, out, plan, &params));
                        let g = time(&|| m.launch_merge(job, out, plan, &params));
                        let r = time(&|| m.launch_reduce(job, out, plan, &params));
                        if rep >= warm {
                            for (v, x) in t[i].iter_mut().zip([d, c, a, g, r]) {
                                v.push(x);
                            }
                        }
                    }
                }
                println!(
                "flatness {group} n={n} c={} w={} slice={} slices/window={} folds={} reps={reps} (median, min-max, ms)",
                plans[0].c, plans[0].n_windows, plans[0].slice_len, plans[0].slices, plans[0].fold_levels().map(|f| f.len.to_string()).collect::<Vec<_>>().join("+")
            );
                for (i, (label, _)) in sets.iter().enumerate() {
                    let mut line = format!("  {label:<9}");
                    for (name, v) in phases.iter().zip(&t[i]) {
                        let mut s = v.clone();
                        s.sort_by(f64::total_cmp);
                        line += &format!(
                            "  {name} {:.2} ({:.2}-{:.2})",
                            median(v.clone()),
                            s[0],
                            s[s.len() - 1]
                        );
                    }
                    println!("{line}");
                }
            }
        }
    }

    /// The wide merge off and on every row, forced per object, against a naive sum in
    /// both groups, at a width where buckets are fat (c = 3) and at the shipped cap
    /// (c = 8), on lengths that leave a window's last slice partial. Scalars are dense in
    /// 0 and 1, as a witness is. The window-width sweep in adversarial_gpu.rs covers the
    /// chooser's own picks; this pins both shapes at every width here.
    #[test]
    #[ignore = "needs an NVIDIA device"]
    fn the_wide_merge_agrees_with_the_narrow_one_and_a_naive_sum() {
        use snarkrs_field::{CurveGroup, PrimeField, PrimeGroup};
        let Some(cuda) = device() else { return };
        let module = CudaMsm::compile(&cuda).expect("compile MSM unit");
        let mut seed = 0x5ca1_ab1e_0000_0042u64;
        for n in [1000usize, 6007, 20_000] {
            let mut b1 = Vec::with_capacity(n);
            let mut b2 = Vec::with_capacity(n);
            let mut scalars = Vec::with_capacity(n);
            let mut cur1 = G1Projective::generator();
            let mut cur2 = G2Projective::generator();
            for i in 0..n {
                cur1 += G1Projective::generator();
                cur2 += G2Projective::generator();
                b1.push(cur1);
                b2.push(cur2);
                scalars.push(match i % 5 {
                    0 => Fr::zero(),
                    1 => Fr::one(),
                    2 => -Fr::one(),
                    _ => {
                        let mut b = [0u8; 32];
                        for c in b.chunks_mut(8) {
                            c.copy_from_slice(&splitmix(&mut seed).to_le_bytes());
                        }
                        Fr::from_le_bytes_mod_order(&b)
                    }
                });
            }
            let b1 = G1Projective::normalize_batch(&b1);
            let b2 = G2Projective::normalize_batch(&b2);
            let want1 = b1
                .iter()
                .zip(&scalars)
                .fold(G1Projective::zero(), |a, (b, s)| a + *b * s)
                .into_affine();
            let want2 = b2
                .iter()
                .zip(&scalars)
                .fold(G2Projective::zero(), |a, (b, s)| a + *b * s)
                .into_affine();
            for c in [3u32, 8] {
                for wide in [0usize, 1] {
                    let m = CudaMsm::from_module(&cuda, module.clone())
                        .expect("bind the MSM kernels")
                        .with_window(c)
                        .with_merge_wide_span(wide);
                    let label = format!("n = {n}, c = {c}, wide {wide}");
                    let db1 = m.upload_g1_bases(&b1).expect("upload bases");
                    let db2 = m.upload_g2_bases(&b2).expect("upload bases");
                    let ds = m.upload_scalars(&scalars).expect("upload scalars");
                    let got = m
                        .msm_batch(&[
                            Job::G1(JobG1 {
                                bases: &db1,
                                base_off: 0,
                                scalars: ds.as_scalars(),
                                scalar_off: 0,
                                n,
                            }),
                            Job::G2(JobG2 {
                                bases: &db2,
                                base_off: 0,
                                scalars: ds.as_scalars(),
                                scalar_off: 0,
                                n,
                            }),
                        ])
                        .expect("msm batch");
                    assert_eq!(got[0].g1().unwrap().into_affine(), want1, "G1 {label}");
                    assert_eq!(got[1].g2().unwrap().into_affine(), want2, "G2 {label}");
                }
            }
            eprintln!("  n = {n}: both merges agree in both groups");
        }
    }

    /// The variable-work MSM's phases at a few lengths, for a launch-shape A/B: every rep
    /// times each job's digit pipeline, clear, accumulation, merge, reduce and ones scan
    /// between an event pair on the stream, then the host combine on the wall clock;
    /// medians and ranges over the reps after the warm-up. `G16_REVIEW_N` is a
    /// comma-separated list of lengths (2^14, 2^16 and 2^18 by default), `G16_REVIEW_REPS`
    /// the reps (10). The shapes come from the environment, as in a proof, and are
    /// printed. Two scalar sets, `G16_REVIEW_SET` picking one or both (`mixed,uniform`):
    /// `mixed` is dense random scalars with a fifth each of 0, 1 and -1, so the ones scan
    /// and the recoding's sign both do work, and the -1 fifth lands a fifth of every
    /// window's entries in one bucket, so its merge phase is that one fat row's (see
    /// [`MERGE_WIDE_MIN_SPAN`]); `uniform` is every scalar dense and random, which is
    /// what the H MSM sees, so its rows fill evenly and its merge is a uniform one's. The
    /// constant-work twin is `constant_work_phase_flatness` above. Every repetition is
    /// checked against the CPU outside the clocks. `batch_device` and `batch_wall` run
    /// the normal allocating batch with resident inputs, without per-phase waits.
    #[test]
    #[ignore = "GPU measurement; run explicitly on the measurement machine"]
    fn variable_work_phase_timings() {
        use snarkrs_field::{CurveGroup, PrimeGroup};
        let lengths: Vec<usize> = std::env::var("G16_REVIEW_N")
            .ok()
            .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| vec![1 << 14, 1 << 16, 1 << 18]);
        let reps: usize = std::env::var("G16_REVIEW_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        assert!(reps > 0, "G16_REVIEW_REPS must be positive");
        assert!(
            !memory_trace_enabled(),
            "disable memory tracing for timings"
        );
        let sets: Vec<String> = std::env::var("G16_REVIEW_SET")
            .ok()
            .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| vec!["mixed".into(), "uniform".into()]);
        let warm = 2;
        let cuda = Cuda::new(0).expect("GPU measurement requires CUDA");
        let m = CudaMsm::without_key(&cuda).expect("compile MSM unit");
        println!("shapes {:?}", m.shapes);
        let n_max = *lengths.iter().max().unwrap();
        let mut p1 = G1Projective::generator();
        let mut p2 = G2Projective::generator();
        let (mut g1, mut g2) = (Vec::with_capacity(n_max), Vec::with_capacity(n_max));
        for _ in 0..n_max {
            p1 += G1Projective::generator();
            p2 += G2Projective::generator();
            g1.push(p1);
            g2.push(p2);
        }
        let g1 = G1Projective::normalize_batch(&g1);
        let g2 = G2Projective::normalize_batch(&g2);
        let b1 = m.upload_g1_bases(&g1).unwrap();
        let b2 = m.upload_g2_bases(&g2).unwrap();
        for set in &sets {
            let scalars = review_scalars(n_max, set);
            phase_timings_over(&m, set, &scalars, &lengths, &b1, &b2, &g1, &g2, warm, reps);
        }
    }

    fn review_scalars(n: usize, set: &str) -> Vec<Fr> {
        use snarkrs_field::PrimeField;
        let mut seed = 0x7e57_0000_0000_0001u64;
        let mut random = || {
            let mut b = [0u8; 32];
            for c in b.chunks_mut(8) {
                c.copy_from_slice(&splitmix(&mut seed).to_le_bytes());
            }
            Fr::from_le_bytes_mod_order(&b)
        };
        (0..n)
            .map(|i| match (set, i % 5) {
                ("uniform", _) => random(),
                ("mixed", 0) => Fr::zero(),
                ("mixed", 1) => Fr::one(),
                ("mixed", 2) => -Fr::one(),
                ("mixed", _) => random(),
                _ => panic!("G16_REVIEW_SET names {set}; mixed and uniform exist"),
            })
            .collect()
    }

    /// CPU-only structural counts for the c13 timing inputs, no device or timings.
    /// Entry capacity is an upper bound, not the emitted digit count. Add calls are the
    /// segments', the trees' and the ladders'; identities and equal points change their
    /// arithmetic.
    #[test]
    #[ignore = "prints structural counts; no CUDA device required"]
    fn variable_work_operation_counts() {
        let shapes = Shapes::default();
        println!("counts set,n,zero,one,general,windows,buckets,slices,spill_slots,entry_capacity,l2_assumed_bytes,kernel_launches,reduce_blocks,reduce_threads,reduce_add_calls,offset_ladders,barriers_per_block,g2_clear_store_bytes,g2_clear_span_bytes,g2_download_bytes");
        for n in [1 << 16, 1 << 18] {
            for set in ["uniform", "mixed"] {
                let scalars = review_scalars(n, set);
                let zero = scalars.iter().filter(|s| s.is_zero()).count();
                let one = scalars.iter().filter(|s| s.is_one()).count();
                let general = n - zero - one;
                let g = Geometry::new(n, 0, general, 13, SLICE_LEN, Work::Variable).unwrap();
                let threads = reduce_threads(&g) as usize;
                let blocks = g.window_sums();
                let ladders = blocks;
                assert_eq!(g.n_buckets % (g.reduce_groups * threads), 0);
                // A ladder adds a T_k a tree level, and a block past the first its Q once
                // a set bit of its first bucket and their sum.
                let chunk = g.n_buckets / g.reduce_groups;
                let ladder_adds: usize = (0..g.reduce_groups)
                    .map(|k| match k * chunk {
                        0 => threads.ilog2() as usize,
                        lo => (threads.ilog2() + lo.count_ones() + 1) as usize,
                    })
                    .sum();
                let reduce_add_calls =
                    2 * g.rows() + blocks * reduce_tree_adds(threads) + g.n_windows * ladder_adds;
                // The window's last block, whose ladder is the longest.
                let (levels, top) = (threads.ilog2(), (g.reduce_groups - 1) * chunk);
                let rounds = (levels + (chunk / threads).ilog2())
                    .max(top.checked_ilog2().map_or(0, |b| b + 1));
                let barriers = 2 * levels + 3 + rounds + u32::from(top != 0);
                let scatter = g.n_windows.div_ceil(scatter_windows(
                    shapes.scatter_rows,
                    g.n_buckets,
                    g.n_windows,
                ));
                let launches = 2 + 1 + scatter + 1 + 1 + 2 + 1 + 1;
                let clear_bytes = g.rows() * std::mem::size_of::<PackedFq2>();
                let span_bytes = g.rows() * std::mem::size_of::<PackedXyzzG2>();
                let download_bytes = (blocks + g.ones_groups) * std::mem::size_of::<PackedXyzzG2>();
                assert_eq!(reduce_add_calls, 194460);
                assert_eq!(clear_bytes, 5 << 20);
                assert_eq!(span_bytes, 20 << 20);
                assert_eq!(launches, 14);
                println!(
                    "counts {set},{n},{zero},{one},{general},{},{},{},{},{},{},{launches},{blocks},{threads},{reduce_add_calls},{ladders},{},{clear_bytes},{span_bytes},{download_bytes}",
                    g.n_windows, g.n_buckets, g.slices, g.spill_slots(),
                    g.n_windows * g.cap, L2_BYTES_ASSUMED, barriers,
                );
            }
        }
    }

    // Mathematical source branches, not physical warp instructions or a timing floor.
    #[derive(Default, Debug)]
    struct ReduceCounts {
        // First identity guard (including both zero), right identity, equal, cancel, generic.
        adds: [u64; 5],
        ladder_doubles: [u64; 2],
        ladder_adds: u64,
        ladders: u64,
    }

    impl ReduceCounts {
        fn add(&mut self, a: i64, b: i64) -> i64 {
            let kind = if a == 0 {
                0
            } else if b == 0 {
                1
            } else if a == b {
                2
            } else if a == b.checked_neg().unwrap() {
                3
            } else {
                4
            };
            self.adds[kind] += 1;
            a.checked_add(b).unwrap()
        }

        fn dbl(&mut self, p: i64) -> i64 {
            self.ladder_doubles[usize::from(p != 0)] += 1;
            p.checked_mul(2).unwrap()
        }

        /// A block's closing ladder: `p + sum_k (t[k] << (k + sh)) + lo * q`, each
        /// term doubled on a thread of its own and added as it lands.
        fn ladder(&mut self, p: i64, q: i64, t: &[i64], sh: usize, lo: usize) -> i64 {
            self.ladders += 1;
            let mut acc = p;
            for (k, &term) in t.iter().enumerate() {
                let term = (0..k + sh).fold(term, |d, _| self.dbl(d));
                self.ladder_adds += 1;
                acc = self.add(acc, term);
            }
            if lo != 0 {
                let (mut d, mut sum) = (q, 0i64);
                for bit in 0..=lo.ilog2() {
                    if bit != 0 {
                        d = self.dbl(d);
                    }
                    if (lo >> bit) & 1 != 0 {
                        self.ladder_adds += 1;
                        sum = self.add(sum, d);
                    }
                }
                self.ladder_adds += 1;
                acc = self.add(acc, sum);
            }
            acc
        }

        fn fq2(&self) -> (u64, u64) {
            let [_, _, equal, cancel, generic] = self.adds;
            let dbl = self.ladder_doubles[1] + equal;
            (
                4 * (equal + cancel) + 12 * generic + 6 * dbl,
                2 * generic + 3 * dbl,
            )
        }
    }

    /// Additions of one block's tree: a join of two nodes of `2^(l-1)` threads adds
    /// their P, their Q and their `l - 1` T_k.
    fn reduce_tree_adds(threads: usize) -> usize {
        (1..=threads.ilog2() as usize)
            .map(|l| (threads >> l) * (l + 1))
            .sum()
    }

    fn reduce_geometry(n: usize, general: usize, c: u32, rg: usize) -> Geometry {
        Geometry::with_shapes(
            n,
            0,
            general,
            c,
            64,
            Work::Variable,
            Shapes {
                reduce_groups: Some(rg),
                ..Shapes::default()
            },
        )
        .unwrap()
    }

    fn reduce_coefficient_bound(n: usize, c: u32) -> i64 {
        use snarkrs_field::{BigInteger, PrimeField};
        assert!(n <= 262144 && (2..=13).contains(&c));
        // Sum of base weights 2..n+1, times the largest bucket weight.
        let n = i64::try_from(n).unwrap();
        let bound = n.checked_mul(n.checked_add(3).unwrap()).unwrap() / 2;
        let bound = bound.checked_mul(1i64 << (c - 1)).unwrap();
        assert!(Fr::MODULUS.num_bits() > 64);
        bound
    }

    fn reduce_coefficients(values: &[Fr], c: u32) -> (Vec<Vec<i64>>, u64) {
        let bound = reduce_coefficient_bound(values.len(), c);
        let mut buckets = vec![vec![0i64; 1 << (c - 1)]; RECODE_BITS.div_ceil(c as usize)];
        let mut emitted = 0;
        for (i, &s) in values.iter().enumerate() {
            if s.is_zero() || s.is_one() {
                continue;
            }
            for (w, digit) in gate_digits(s, c).into_iter().enumerate() {
                if digit == 0 {
                    continue;
                }
                emitted += 1;
                let b = &mut buckets[w][digit.unsigned_abs() as usize - 1];
                let weight = i64::try_from(i).unwrap().checked_add(2).unwrap();
                *b = b
                    .checked_add(weight.checked_mul(i64::from(digit.signum())).unwrap())
                    .unwrap();
                assert!(b.unsigned_abs() <= bound as u64);
            }
        }
        (buckets, emitted)
    }

    fn reduce_replay(buckets: &[Vec<i64>], g: &Geometry) -> (Vec<i64>, ReduceCounts) {
        let mut counts = ReduceCounts::default();
        let threads = reduce_threads(g) as usize;
        assert!(threads.is_power_of_two());
        assert_eq!(buckets.len(), g.n_windows);
        let chunk = g.n_buckets.div_ceil(g.reduce_groups);
        let sh = chunk.div_ceil(threads).next_power_of_two().ilog2() as usize;
        let mut windows = Vec::new();
        for row in buckets {
            assert_eq!(row.len(), g.n_buckets);
            let mut window = 0i64;
            for group in 0..g.reduce_groups {
                let start = group * chunk;
                let end = (start + chunk).min(g.n_buckets);
                // A node is its P, its Q and its T_k, a thread's segment to begin with.
                let mut nodes = Vec::with_capacity(threads);
                for tid in 0..threads {
                    let lo = start + (tid << sh);
                    let (mut run, mut tot) = (0, 0);
                    for j in (lo..(lo + (1 << sh)).min(end)).rev() {
                        run = counts.add(run, row[j]);
                        tot = counts.add(tot, run);
                    }
                    nodes.push((tot, run, Vec::new()));
                }
                // The kernel's pairs add their Q, and its quads their T_0, right operand
                // first; every other join is left first.
                let mut level = 0;
                while nodes.len() > 1 {
                    level += 1;
                    nodes = nodes
                        .chunks(2)
                        .map(|pair| {
                            let (l, r) = (&pair[0], &pair[1]);
                            let p = counts.add(l.0, r.0);
                            let q = match level {
                                1 => counts.add(r.1, l.1),
                                _ => counts.add(l.1, r.1),
                            };
                            let mut t: Vec<i64> = std::iter::zip(&l.2, &r.2)
                                .map(|(&a, &b)| match level {
                                    2 => counts.add(b, a),
                                    _ => counts.add(a, b),
                                })
                                .collect();
                            t.push(r.1);
                            (p, q, t)
                        })
                        .collect();
                }
                let (p, q, t) = &nodes[0];
                // Host group folding is not a CUDA reduce call.
                window = window
                    .checked_add(counts.ladder(*p, *q, t, sh, start))
                    .unwrap();
            }
            let direct = row.iter().enumerate().fold(0i64, |sum, (j, b)| {
                sum.checked_add(b.checked_mul((j + 1) as i64).unwrap())
                    .unwrap()
            });
            assert_eq!(window, direct);
            windows.push(window);
        }
        let fixed = 2 * g.rows() + g.window_sums() * reduce_tree_adds(threads);
        assert_eq!(counts.ladders as usize, g.window_sums());
        assert_eq!(
            counts.adds.iter().sum::<u64>(),
            fixed as u64 + counts.ladder_adds
        );
        (windows, counts)
    }

    #[test]
    fn reduce_count_branches_and_ladders() {
        let mut c = ReduceCounts::default();
        for (a, b, want) in [
            (0, 0, 0),
            (0, 3, 3),
            (3, 0, 3),
            (3, 3, 6),
            (3, -3, 0),
            (3, 4, 7),
        ] {
            assert_eq!(c.add(a, b), want);
        }
        assert_eq!(c.adds, [2, 1, 1, 1, 1]);
        assert_eq!(c.fq2(), (26, 5));
        // 5 + (3 << 1) + (0 << 2) + 13 * 7, the last through the bits of 13.
        let mut c = ReduceCounts::default();
        assert_eq!(c.ladder(5, 7, &[3, 0], 1, 13), 102);
        assert_eq!(c.ladder_doubles, [2, 4]);
        assert_eq!(c.ladder_adds, 6);
        assert_eq!(c.adds, [1, 1, 0, 0, 4]);
        assert_eq!(c.ladder(5, 7, &[], 0, 0), 5);
        assert_eq!((c.ladders, c.ladder_adds), (2, 6));
        assert_eq!(reduce_tree_adds(8), 18);
        assert_eq!(reduce_tree_adds(64), 183);
    }

    #[test]
    fn reduce_count_bounds_and_cpu_oracles() {
        use snarkrs_field::{CurveGroup, PrimeGroup};
        use snarkrs_msm::{CpuMsm, MsmBackend};
        assert_eq!(reduce_coefficient_bound(262144, 13), 140739098968064);
        for c in [2, 3, 13] {
            let mut values = gate_carry_scalars(c);
            values.extend(review_scalars(19, "mixed"));
            values.extend([Fr::zero(), Fr::one(), -Fr::one()]);
            let (buckets, _) = reduce_coefficients(&values, c);
            let bases: Vec<_> = (0..values.len())
                .map(|i| (G2Projective::generator() * Fr::from((i + 2) as u64)).into_affine())
                .collect();
            let want = values.iter().enumerate().fold(Fr::zero(), |sum, (i, s)| {
                sum + *s * Fr::from((i + 2) as u64)
            });
            for rg in [1, 4, 8, 16, 32] {
                let g = reduce_geometry(values.len(), values.len(), c, rg);
                let (windows, _) = reduce_replay(&buckets, &g);
                let mut result = windows.iter().rev().fold(Fr::zero(), |sum, &w| {
                    sum * Fr::from(1u64 << c) + gate_signed_scalar(w)
                });
                for (i, s) in values.iter().enumerate() {
                    if s.is_one() {
                        result += Fr::from((i + 2) as u64);
                    }
                }
                assert_eq!(result, want);
                assert_eq!(
                    G2Projective::generator() * result,
                    CpuMsm::new().msm_g2(&bases, &values)
                );
            }
        }
    }

    #[test]
    #[ignore = "prints source branch counts; no CUDA device required"]
    fn variable_work_reduce_counts() {
        println!("reduce_counts set,n,c,slice,windows,buckets,rg,threads,blocks,emitted,nonzero_buckets,ladders,ladder_adds,left_identity,right_identity,equal,cancel,generic,ladder_double_identity,ladder_double_generic,fq2_m,fq2_s,fq_m_equivalent");
        for n in [65536, 262144] {
            for set in ["uniform", "mixed"] {
                let values = review_scalars(n, set);
                let general = values
                    .iter()
                    .filter(|s| !s.is_zero() && !s.is_one())
                    .count();
                let (buckets, emitted) = reduce_coefficients(&values, 13);
                let nonzero = buckets.iter().flatten().filter(|&&b| b != 0).count();
                for rg in [4, 8, 16, 32] {
                    let g = reduce_geometry(n, general, 13, rg);
                    let (_, c) = reduce_replay(&buckets, &g);
                    let (m, s) = c.fq2();
                    let [left, right, equal, cancel, generic] = c.adds;
                    println!("reduce_counts {set},{n},13,{},{},{},{rg},{},{},{emitted},{nonzero},{},{},{left},{right},{equal},{cancel},{generic},{},{},{m},{s},{}",
                        g.slice_len, g.n_windows, g.n_buckets, reduce_threads(&g), g.window_sums(),
                        c.ladders, c.ladder_adds, c.ladder_doubles[0], c.ladder_doubles[1], 3*m+2*s);
                }
            }
        }
    }

    /// One scalar set of [`variable_work_phase_timings`]: every length in both groups.
    #[allow(clippy::too_many_arguments)]
    fn phase_timings_over(
        m: &CudaMsm,
        set: &str,
        scalars: &[Fr],
        lengths: &[usize],
        b1: &G1Bases,
        b2: &G2Bases,
        g1: &[G1Affine],
        g2: &[G2Affine],
        warm: usize,
        reps: usize,
    ) {
        use snarkrs_field::CurveGroup;
        use snarkrs_msm::{CpuMsm, MsmBackend};
        assert!(reps > 0, "phase timings need measured repetitions");
        assert!(
            !memory_trace_enabled(),
            "disable memory tracing for timings"
        );
        let ds = m.upload_scalars(scalars).unwrap();
        let time = |f: &dyn Fn() -> Result<(), ProveError>| -> f64 {
            let ev = || {
                m.ctx
                    .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                    .unwrap()
            };
            let (start, end) = (ev(), ev());
            start.record(&m.stream).unwrap();
            f().unwrap();
            end.record(&m.stream).unwrap();
            m.stream.synchronize().unwrap();
            elapsed_us(&start, &end).unwrap() as f64 / 1e3
        };
        let phases = [
            "count",
            "scan",
            "scatter",
            "clear",
            "accum",
            "merge",
            "reduce",
            "ones",
            "combine",
            "batch_device",
            "batch_wall",
        ];
        for &n in lengths {
            for group in ["g1", "g2"] {
                let job = if group == "g1" {
                    Job::G1(JobG1 {
                        bases: b1,
                        base_off: 0,
                        scalars: ds.as_scalars(),
                        scalar_off: 0,
                        n,
                    })
                } else {
                    Job::G2(JobG2 {
                        bases: b2,
                        base_off: 0,
                        scalars: ds.as_scalars(),
                        scalar_off: 0,
                        n,
                    })
                };
                let s = &scalars[..n];
                let want = if group == "g1" {
                    MsmResult::G1(CpuMsm::new().msm_g1(&g1[..n], s))
                } else {
                    MsmResult::G2(CpuMsm::new().msm_g2(&g2[..n], s))
                };
                let check = |got: MsmResult, rep: usize, scope: &str| {
                    if group == "g1" {
                        assert_eq!(
                            got.g1().unwrap().into_affine(),
                            want.g1().unwrap().into_affine(),
                            "{scope} {set} {group} n={n} rep={rep}",
                        );
                    } else {
                        assert_eq!(
                            got.g2().unwrap().into_affine(),
                            want.g2().unwrap().into_affine(),
                            "{scope} {set} {group} n={n} rep={rep}",
                        );
                    }
                };
                let plan = Plan::new(m, ds.as_scalars(), 0, n, Mix::G1).unwrap();
                let geometry = plan.geometry;
                let out = Outputs::new(m, &job, &plan).unwrap();
                let params = m.point_params(&out, &plan);
                let mut t: [Vec<f64>; 11] = Default::default();
                for rep in 0..warm + reps {
                    let d0 = time(&|| m.launch_count(&plan));
                    let d1 = time(&|| m.launch_scan(&plan));
                    let d2 = time(&|| m.launch_scatter(&plan));
                    let c = time(&|| m.launch_clear(&job, &out, &plan, &params));
                    let a = time(&|| m.launch_accumulate(&job, &out, &plan, &params));
                    let g = time(&|| m.launch_merge(&job, &out, &plan, &params));
                    let r = time(&|| m.launch_reduce(&job, &out, &plan, &params));
                    let o = time(&|| m.launch_ones(&job, &out, &plan, &params));
                    let t0 = Instant::now();
                    let got = out
                        .combine(&plan, &out.queue_readback(m, &plan).unwrap())
                        .unwrap();
                    let h = t0.elapsed().as_secs_f64() * 1e3;
                    check(got, rep, "isolated");
                    if rep >= warm {
                        for (v, x) in t.iter_mut().zip([d0, d1, d2, c, a, g, r, o, h]) {
                            v.push(x);
                        }
                    }
                }
                drop(out);
                drop(plan);
                for rep in 0..warm + reps {
                    let start = Instant::now();
                    let got = m.msm_batch(std::slice::from_ref(&job)).unwrap()[0];
                    let wall = start.elapsed().as_secs_f64() * 1e3;
                    let device = m.last_device_us() as f64 / 1e3;
                    check(got, rep, "batch");
                    if rep >= warm {
                        t[9].push(device);
                        t[10].push(wall);
                    }
                }
                let mut line = format!(
                    "phases {set} {group} n={n} c={} w={} wide={} rg={} split={} reps={reps} (ms)",
                    geometry.c,
                    geometry.n_windows,
                    geometry.merge_wide_min,
                    geometry.reduce_groups,
                    m.shapes.scatter_rows
                );
                for (name, v) in phases.iter().zip(&t) {
                    assert_eq!(v.len(), reps);
                    println!(
                        "phase_samples {set} {group} n={n} c={} phase={name} ms={v:?}",
                        geometry.c,
                    );
                    let mut s = v.clone();
                    s.sort_by(f64::total_cmp);
                    line += &format!(
                        "  {name} {:.3} ({:.3}-{:.3})",
                        median(v.clone()),
                        s[0],
                        s[s.len() - 1]
                    );
                }
                println!("{line}");
            }
        }
    }
}
