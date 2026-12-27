//! The key scale for a contribution's secret scalars: `P_i *= first * inc^i` with `first`
//! and `inc` the toxic waste, over the kernels of `shaders/ceremony_secret.metal`.
//!
//! `CeremonyKernels::apply_key`'s kernel follows its scalar: it skips zero digits,
//! indexes its table by the digit and adds with formulas that branch on the identity and
//! on equal inputs, which is why `cbe46892` took a contribution's key off the device.
//! This one is the CPU's constant-time ladder (`snarkrs_msm::glv::secret`) a thread: the
//! same split, every digit odd and nonzero, the table read by a masked scan, the complete
//! projective formulas, so a thread's instructions, loads and stores are a function of
//! its position alone. On the host the powers are raw-layer products, the split is
//! fixed-length arithmetic and the way back to affine one constant-time inversion a chunk
//! (`snarkrs_msm::glv::secret::device`); the scalars, their split and the device's
//! projective results are zeroed once read. `bls12_381::ceremony::secret` on BN254.
//!
//! The library is its own, compiled the first time a secret key reaches the device: the
//! public commands never pay for it. Submissions are cut and sealed as the BLS12-381
//! engine's are, so a killed command buffer is re-run whole.
//!
//! A call's points go to both sides at once (`Share`): the CPU's ladders take batches
//! from the front and the device pieces from the back until they meet, each side's part
//! of what is left following the two rates of the call so far (`Queue`), so neither
//! waits on the other whatever else the machine is doing. `WORKERS` threads that are
//! not the pool's keep a piece each on the device: one packs, submits, waits and reads its
//! piece back on itself, since the pool's threads are in the CPU's ladders and look at a
//! job queued from outside last. They join the queue once the library is compiled, so the
//! CPU's ladders have the whole call until then. A piece's readback is held to reduced
//! coordinates and to the curve, and a point in 1024 at random to the CPU's ladder. A piece
//! that fails the first two is run once more, then reported; one with a wrong product is
//! reported at once, and the contribution writes nothing.
//!
//! What a piece sends is a function of its point count and the group, and which points
//! are whose a function of the count and of the two sides' clocks, or of the count alone
//! under `Share::Fixed`: [`SecretDispatch`]. No scalar enters either, and both sides'
//! ladders take the same time whatever the scalar, so the clocks carry none.

use std::sync::atomic::{AtomicU64, Ordering};

use ark_ec::short_weierstrass::{Affine, SWCurveConfig};
use objc2_metal::MTLBuffer;
use snarkrs_field::raw::RawFr;
use snarkrs_field::secmem;
use snarkrs_field::{g1, g2};
use snarkrs_msm::glv::secret::{device as host, scale_secret, scale_secret_in, SecretState};
use snarkrs_msm::xyzz::RawCurve;

use super::*;
use snarkrs_msm::check::Refused;

use crate::alloc::Locked;
use crate::bls12_381::msm::Submit;
use crate::kernels::CEREMONY_SECRET_MSL;

/// Most points a task of the CPU's ladders takes, the batch they share an inversion
/// across: half of the CPU engine's own, so that a thread the machine has taken away
/// holds up half as much of a call.
const CPU_TASK: usize = 512;

/// The fewest, at a slab's end, where a batch is sized to be done before the device is.
const CPU_MIN: usize = 128;

/// Points a call computes its powers for at a time.
const SLAB: usize = 1 << 20;

/// Command buffers a piece of the device's is at most, [`SecGroup::BUFFER_THREADS`]
/// threads each: what a worker submits at a time, and what a failed readback runs again.
const PIECE_BUFFERS: usize = 2;

/// Threads that each keep a piece on the device.
const WORKERS: usize = 3;

/// What a call keeps in locked memory past the CPU ladders' own, at most: its scalars, a
/// few pieces' splits and results, and the stacks of the threads that drive the device.
pub(super) const LOCKED_BYTES: usize = 64 << 20;

/// Attempts a piece gets when its readback fails the checks.
const ATTEMPTS: usize = 2;

/// Below this many points in one call the CPU's ladders take it all: a piece is a
/// command buffer's latency however few its threads, 6 ms of G1 ladder and 25 of G2,
/// which the pool is through 2,048 points in. `G16_METAL_SECRET_MIN` overrides it.
pub(super) const MIN_POINTS: usize = 2048;

const SECRET_PRODUCTS: &str = "ceremony secret products";

/// Mirrors `SecParams` in ceremony_secret.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SecParams {
    n: u32,
    first: u32,
    from: i32,
    until: i32,
}
const _: () = assert!(core::mem::size_of::<SecParams>() == 16);

/// Mirrors `SecConsts` in ceremony_secret.metal: `phi`'s factor on `x` in G1 and in G2,
/// and `psi`'s on `x` and `y`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SecConsts {
    beta: PackedFq,
    beta2: PackedFq,
    psi_x: PackedFq2,
    psi_y: PackedFq2,
}
const _: () = assert!(core::mem::size_of::<SecConsts>() == 192);

// SAFETY: six packed field elements, all `u32` words, no padding (asserted above), and
// every bit pattern is a value.
unsafe impl Packed for SecConsts {}

impl SecConsts {
    /// From the CPU ladder's own endomorphisms, at `(1, 1)`.
    fn new() -> Self {
        let fq = |x: RawFq| PackedFq::from_fq(&x.to_fq());
        let fq2 = |x: RawFq2| PackedFq2::from_fq2(&x.to_fq2());
        let (beta, y) = RawFq::endo_j(1, RawFq::ONE, RawFq::ONE);
        assert!(y == RawFq::ONE, "phi is not (beta x, y)");
        let (beta2, y) = RawFq2::endo_j(1, RawFq2::ONE, RawFq2::ONE);
        assert!(
            beta2.c1.is_zero() && y == RawFq2::ONE,
            "phi is not (beta x, y) on G2"
        );
        let (psi_x, psi_y) = RawFq2::endo_j(2, RawFq2::ONE, RawFq2::ONE);
        SecConsts {
            beta: fq(beta),
            beta2: fq(beta2.c0),
            psi_x: fq2(psi_x),
            psi_y: fq2(psi_y),
        }
    }
}

/// One group's side of the secret kernels.
pub(crate) trait SecGroup: RawCurve + SWCurveConfig<ScalarField = Fr> {
    /// An affine point and a coordinate as the kernels read and write them.
    type Aff: Packed + Send;
    type Co: Copy + Send + Sync + Reduced;
    fn pack(p: &Affine<Self>) -> Self::Aff;
    fn co(c: &Self::Co) -> Self::RF;
    const INDEX: usize;
    const KERNEL: &'static str;
    /// The CPU's part of a call's points, permille: what a call goes by until it has
    /// measured its own, and the variable fixes.
    const SECRET_CPU_SHARE: usize;
    const SECRET_SHARE_VAR: &'static str;
    /// Threads a command buffer of the secret kernel holds.
    const BUFFER_THREADS: usize;
    const BUFFER_THREADS_VAR: &'static str;
    /// Dispatches a ladder is cut into, each its own command buffer.
    const SECRET_PHASES: usize;
    const SECRET_PHASES_VAR: &'static str;
}

/// [`SecGroup::BUFFER_THREADS`], or its environment override.
fn buffer_threads<G: SecGroup>() -> usize {
    env_parse::<usize>(G::BUFFER_THREADS_VAR)
        .unwrap_or(G::BUFFER_THREADS)
        .max(1)
}

/// [`SecGroup::SECRET_PHASES`], or its environment override.
fn phases<G: SecGroup>() -> usize {
    env_parse::<usize>(G::SECRET_PHASES_VAR)
        .unwrap_or(G::SECRET_PHASES)
        .max(1)
}

impl SecGroup for g1::Config {
    type Aff = PackedG1Affine;
    type Co = PackedFq;
    fn pack(p: &G1Affine) -> PackedG1Affine {
        PackedG1Affine::from_affine(p)
    }
    fn co(c: &PackedFq) -> RawFq {
        RawFq::from_fq(&c.to_fq())
    }
    const INDEX: usize = 0;
    const KERNEL: &'static str = "cer_sec_mul_g1";
    const SECRET_CPU_SHARE: usize = 300;
    const SECRET_SHARE_VAR: &'static str = "G16_METAL_SECRET_CPU_SHARE_G1";
    const BUFFER_THREADS: usize = 3 << 13;
    const BUFFER_THREADS_VAR: &'static str = "G16_METAL_SECRET_THREADS_G1";
    const SECRET_PHASES: usize = 1;
    const SECRET_PHASES_VAR: &'static str = "G16_METAL_SECRET_PHASES_G1";
}

impl SecGroup for g2::Config {
    type Aff = PackedG2Affine;
    type Co = PackedFq2;
    fn pack(p: &G2Affine) -> PackedG2Affine {
        PackedG2Affine::from_affine(p)
    }
    fn co(c: &PackedFq2) -> RawFq2 {
        RawFq2::from_fq2(&c.to_fq2())
    }
    const INDEX: usize = 1;
    const KERNEL: &'static str = "cer_sec_mul_g2";
    const SECRET_CPU_SHARE: usize = 300;
    const SECRET_SHARE_VAR: &'static str = "G16_METAL_SECRET_CPU_SHARE_G2";
    const BUFFER_THREADS: usize = 1 << 13;
    const BUFFER_THREADS_VAR: &'static str = "G16_METAL_SECRET_THREADS_G2";
    const SECRET_PHASES: usize = 2;
    const SECRET_PHASES_VAR: &'static str = "G16_METAL_SECRET_PHASES_G2";
}

/// Words a scalar's split takes on the wire.
fn scalar_words<G: SecGroup>() -> usize {
    <G::RF as GlvField>::DIMS * host::part_words::<G::RF>()
}

/// The secret library as one translation unit.
pub fn source() -> String {
    format!("{FR_MSL}\n{MSM_MSL}\n{CEREMONY_SECRET_MSL}\n{SEAL_MSL}\n")
}

/// The secret library's pipelines, its seal and the endomorphisms' constants.
pub(super) struct SecretKernels {
    seal: crate::cb::Seal,
    mul: [ComputePipelineState; 2],
    /// [`SecConsts`].
    consts: Buffer,
    /// Scratch between calls, a group's its own, zeroed: a contribution is tens of calls.
    idle: [Mutex<Vec<Scratch>>; 2],
}

/// What a secret key scale sent to the device: a function of the point count, the group,
/// the engine's knobs and, with the shares measured, how fast each side ran, never of a
/// scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecretDispatch {
    /// Points the CPU's constant-time ladders took.
    pub cpu_points: u64,
    /// Points the device took, a thread each.
    pub threads: u64,
    /// Submissions: the device's pieces, each one attempt unless a readback failed.
    pub pieces: u64,
    pub dispatches: u64,
    /// Bytes a piece's three buffers hold of it, summed over the pieces.
    pub point_bytes: u64,
    pub scalar_bytes: u64,
    pub out_bytes: u64,
    /// Pieces run again after a failed readback: a device fault, not a scalar.
    pub retried: u64,
}

impl SecretDispatch {
    fn add(&mut self, o: &Self) {
        self.cpu_points += o.cpu_points;
        self.threads += o.threads;
        self.pieces += o.pieces;
        self.dispatches += o.dispatches;
        self.point_bytes += o.point_bytes;
        self.scalar_bytes += o.scalar_bytes;
        self.out_bytes += o.out_bytes;
        self.retried += o.retried;
    }
}

/// When each side of a call was last done with something, microseconds into the call:
/// what `G16_METAL_SECRET_PROFILE` prints beside the call's time.
#[derive(Default)]
struct Ends {
    cpu: AtomicU64,
    device: AtomicU64,
    read: AtomicU64,
}

/// How a call's points, or sums, go to the two sides: this module's secret key scale, the
/// BLS12-381 one, and the BLS12-381 ceremony's weighted sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Share {
    /// The CPU's ladders take the points from the front and the device's from the back
    /// until they meet, each its part by the rates of the call so far, from this permille
    /// to the CPU before either has finished anything.
    Measured(usize),
    /// This permille to the CPU, from the front, whatever the rates.
    Fixed(usize),
}

impl Share {
    /// [`Share::Fixed`] at `var` when it is set, measured from `first` otherwise.
    pub(crate) fn of(var: &str, first: usize) -> Self {
        match env_parse::<usize>(var) {
            Some(s) => Share::Fixed(s.min(1000)),
            None => Share::Measured(first),
        }
    }
}

/// One batch of the CPU's constant-time ladders, on this thread.
fn cpu_batch<G: SecGroup>(
    st: &mut SecretState<G::RF>,
    points: &mut [Affine<G>],
    scalars: &[RawFr],
) {
    let ks = secmem::Locked::from_fn(scalars.len(), |i| scalars[i].to_fr());
    scale_secret_in(st, points, &ks);
}

/// The digits of each of `phases` dispatches of a ladder whose top digit is `top`, first
/// and last, the corrections digit -1: as even as they go, the longer ones first.
fn spans(top: i32, phases: usize) -> Vec<(i32, i32)> {
    let rounds = top as usize + 2;
    let phases = phases.clamp(1, rounds);
    let mut from = top;
    (0..phases)
        .map(|j| {
            let len = rounds / phases + usize::from(j < rounds % phases);
            let span = (from, from - len as i32 + 1);
            from -= len as i32;
            span
        })
        .collect()
}

/// A slab's points nobody has taken yet, and what the two sides have finished of it: the
/// queue of this module's secret key scale and of the BLS12-381 one, over any point type.
///
/// With the shares measured, every point left is one side's to take at any moment: the
/// device's are what leaves both sides done together at the rates so far, in whole
/// command buffers, and the CPU's the rest. A side whose part is empty leaves, and the
/// last one there takes whatever is left, so the points run out whatever the rates do.
pub(crate) struct Queue<'a, T> {
    pub(crate) rest: &'a mut [T],
    /// Index of `rest`'s first point in the slab.
    lo: usize,
    /// Under [`Share::Fixed`], the index the CPU stops at and the device starts from.
    fixed: Option<usize>,
    /// The CPU's part, permille, until both sides have a rate.
    share: usize,
    /// Threads a command buffer holds, the most a piece is, and the pieces taken.
    per: usize,
    piece: usize,
    pieces: usize,
    /// Threads the device's part is whole multiples of: `per`, or fewer ([`Self::grained`]).
    grain: usize,
    /// The fewest and the most points a batch of the CPU's takes.
    cpu_min: usize,
    cpu_task: usize,
    /// Threads of each side still taking points. The device's join once its library is
    /// compiled.
    pub(crate) cpu_live: usize,
    pub(crate) dev_live: usize,
    /// Points each side has taken and not finished.
    pub(crate) cpu_flight: usize,
    pub(crate) dev_flight: usize,
    pub(crate) cpu_done: usize,
    dev_done: usize,
    /// Microseconds the CPU's threads spent on `cpu_done`, summed, and how far into its
    /// run the device finished `dev_done`.
    cpu_micros: u64,
    dev_micros: u64,
    /// Threads of the CPU's at the start.
    threads: usize,
}

impl<'a, T> Queue<'a, T> {
    /// `slab` for `cpu_live` threads of the CPU's, whose batches are `cpu_min` to
    /// `cpu_task` points, and a device that takes pieces of at most `piece` points in
    /// command buffers of `per` once its threads [`Self::join`].
    pub(crate) fn new(
        slab: &'a mut [T],
        share: Share,
        (per, piece): (usize, usize),
        (cpu_min, cpu_task): (usize, usize),
        cpu_live: usize,
    ) -> Self {
        let n = slab.len();
        let (fixed, share) = match share {
            Share::Measured(first) => (None, first.min(1000)),
            Share::Fixed(s) => (Some(n * s / 1000), s),
        };
        Queue {
            rest: slab,
            lo: 0,
            fixed,
            share,
            per,
            piece,
            pieces: 0,
            grain: per,
            cpu_min,
            cpu_task,
            cpu_live,
            dev_live: 0,
            cpu_flight: 0,
            dev_flight: 0,
            cpu_done: 0,
            dev_done: 0,
            cpu_micros: 0,
            dev_micros: 0,
            threads: cpu_live,
        }
    }

    /// The CPU's part of the two sides' rate, as a fraction: its threads' points a second
    /// over those and the device's, by the clock of what each has finished of this slab,
    /// and `share` until both have finished something. Counts would not do: a side's
    /// first points are done long after it took them.
    fn cpu_rate(&self) -> (usize, usize) {
        if self.cpu_micros == 0 || self.dev_micros == 0 {
            return (self.share, 1000);
        }
        // Points a second, in units that keep the products below in a u128.
        let cpu = self.cpu_done as u128 * self.threads as u128 * self.dev_micros as u128;
        let dev = self.dev_done as u128 * self.cpu_micros as u128;
        let unit = ((cpu + dev) >> 20).max(1);
        ((cpu / unit) as usize, ((cpu + dev) / unit) as usize)
    }

    /// How many of the points left are the device's, from the back.
    fn device_part(&self) -> usize {
        let room = self.rest.len();
        if let Some(cut) = self.fixed {
            return room.min((self.lo + room).saturating_sub(cut));
        }
        if self.cpu_live == 0 || self.dev_live == 0 {
            return if self.dev_live == 0 { 0 } else { room };
        }
        // What leaves both sides done together: the device has its unfinished pieces
        // ahead of these points, the CPU its batches in flight, counted whole, since a
        // point too many on the CPU costs several times one too many on the device.
        let (cpu, all) = self.cpu_rate();
        let left = room + self.cpu_flight;
        let fair = ((left * (all - cpu)).saturating_sub(self.dev_flight * cpu) / all).min(room);
        // In whole buffers, since a buffer's time is a thread's however few its threads:
        // one more for the odd points when the device is through it before the CPU would
        // be through them.
        let odd = usize::from((fair % self.grain) * all > self.grain * cpu);
        ((fair / self.grain + odd) * self.grain).min(room)
    }

    /// The next batch of the CPU's, from the front, and its index, or nothing when its
    /// part is empty, which is this thread's leave to go: `cpu_task` points while a thread
    /// has four times that many of its own left to do, fewer after, so the batches in
    /// flight end before the device's last piece does.
    pub(crate) fn front(&mut self) -> Option<(usize, &'a mut [T])> {
        let room = self.rest.len() - self.device_part();
        if room == 0 {
            self.cpu_live -= 1;
            return None;
        }
        let mine = if self.fixed.is_none() && self.dev_live > 0 {
            let (cpu, all) = self.cpu_rate();
            (self.rest.len() + self.dev_flight) * cpu / all
        } else {
            room
        };
        let len = (mine / (4 * self.threads.max(1)))
            .clamp(self.cpu_min, self.cpu_task)
            .min(room);
        let (head, rest) = core::mem::take(&mut self.rest).split_at_mut(len);
        self.rest = rest;
        let at = self.lo;
        self.lo += len;
        self.cpu_flight += len;
        Some((at, head))
    }

    /// A thread of the device's is ready to take pieces.
    pub(crate) fn join(&mut self) {
        self.dev_live += 1;
    }

    /// The queue with the device's part in whole multiples of `grain` threads where a
    /// command buffer holds more: one wider than the device runs at once takes it its
    /// threads' time, so a part of one is no buffer wasted.
    pub(crate) fn grained(mut self, grain: usize) -> Self {
        self.grain = grain.clamp(1, self.per);
        self
    }

    /// The queue with `n` threads of the device's already joined.
    pub(crate) fn joined(mut self, n: usize) -> Self {
        self.dev_live += n;
        self
    }

    /// The device's next piece, from the back, and its index, or nothing when its part is
    /// empty, which is this thread's leave to go: at most half of its part, in whole
    /// buffers, a slab's first piece one buffer and its second two, so that what it takes
    /// before a slab has rates of its own is not the whole of a short one. The first is no
    /// more than a grain, which is packed and with the device sooner than a wide buffer.
    pub(crate) fn back(&mut self) -> Option<(usize, &'a mut [T])> {
        let part = self.device_part();
        let want = (part.div_ceil(2 * self.per) * self.per)
            .min(self.piece)
            .min(match self.pieces {
                0 => self.grain,
                p => self.per << p.min(16),
            })
            .min(part);
        if want == 0 {
            self.dev_live -= 1;
            return None;
        }
        let keep = self.rest.len() - want;
        let (rest, tail) = core::mem::take(&mut self.rest).split_at_mut(keep);
        self.rest = rest;
        self.pieces += 1;
        self.dev_flight += want;
        Some((self.lo + keep, tail))
    }

    /// A batch of the CPU's is done, `micros` after its thread took it.
    pub(crate) fn cpu_finished(&mut self, n: usize, micros: u64) {
        self.cpu_flight -= n;
        self.cpu_done += n;
        self.cpu_micros += micros.max(1);
    }

    /// A piece of the device's is, `micros` into its run: after its first thread joined
    /// here, from the slab's start on BLS12-381.
    pub(crate) fn dev_finished(&mut self, n: usize, micros: u64) {
        self.dev_flight -= n;
        self.dev_done += n;
        self.dev_micros = micros.max(1);
    }
}

/// A piece's three buffers, one piece's after another's. The split is the key and a
/// result's representative followed it, so both are zeroed as soon as a piece is read
/// back ([`Scratch::scrub`]), before the next piece or the next call takes them.
struct Scratch {
    pts: Buffer,
    ks: Locked,
    out: Locked,
    /// Points it has room for.
    cap: usize,
}

impl Scratch {
    /// On this thread: [`crate::alloc::scrub`] goes through the pool, whose threads are
    /// in the CPU's ladders.
    fn scrub(&self) {
        for b in [&self.ks, &self.out] {
            // SAFETY: `contents` of a shared buffer is host-visible and `length` bytes
            // long, and no command buffer holds it: a piece's submission was waited on
            // before its scratch came here.
            unsafe { core::ptr::write_bytes(b.contents().cast::<u8>().as_ptr(), 0, b.length()) };
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

impl Drop for Scratch {
    /// Again, for the one a panic or an error path let go of unread.
    fn drop(&mut self) {
        self.scrub();
    }
}

/// `items` packed into `buf`, on this thread.
fn fill<T, P>(buf: &Buffer, items: &[T], pack: impl Fn(&T) -> P) {
    debug_assert!(buf.length() >= items.len() * size_of::<P>());
    // SAFETY: room for `items.len()` values of `P` (the callers size the buffer by the
    // piece), and no command buffer that reads or writes it is in flight.
    let dst =
        unsafe { core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut P, items.len()) };
    for (d, s) in dst.iter_mut().zip(items) {
        *d = pack(s);
    }
}

/// Every scalar's split into `buf`, on this thread.
fn fill_split<G: SecGroup>(buf: &Buffer, scalars: &[RawFr]) {
    let words = scalar_words::<G>();
    debug_assert!(buf.length() >= scalars.len() * words * 4);
    // SAFETY: as in `fill`, `words` words a scalar.
    let dst = unsafe {
        core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut u32, scalars.len() * words)
    };
    for (w, k) in dst.chunks_exact_mut(words).zip(scalars) {
        host::split_words::<G::RF>(k, w);
    }
}

impl MetalKeyScale {
    /// `P_i *= first * inc^i` in place, affine, `first` and `inc` a contribution's secret
    /// scalars: the CPU's constant-time ladders alone under the crossover, and beside the
    /// device's from there. Every point must be in the prime-order subgroup.
    pub(crate) fn apply_secret_key<G: SecGroup>(
        &self,
        points: &mut [Affine<G>],
        first: Fr,
        inc: Fr,
    ) -> Result<SecretDispatch, ProveError> {
        if points.len() < self.secret_min_points {
            scale_secret(points, first, inc);
            return Ok(SecretDispatch {
                cpu_points: points.len() as u64,
                ..SecretDispatch::default()
            });
        }
        let share = self.secret_cpu_share.map_or_else(
            || Share::of(G::SECRET_SHARE_VAR, G::SECRET_CPU_SHARE),
            Share::Fixed,
        );
        self.kernels
            .apply_secret_key_with(points, first, inc, share)
    }
}

impl CeremonyKernels {
    /// The secret library, compiled once; an error from a failed compile, every time.
    fn secret_kernels(&self) -> Result<&SecretKernels, ProveError> {
        self.secret
            .get_or_init(|| {
                let device = &self.device;
                let library = mtl::library(device, &source())
                    .map_err(|e| format!("MSL compilation failed: {e}"))?;
                let pso = |name: &str| -> Result<ComputePipelineState, String> {
                    let f = mtl::function(&library, name)
                        .map_err(|e| format!("kernel {name} not found: {e}"))?;
                    mtl::pipeline(device, &f).map_err(|e| format!("pipeline {name}: {e}"))
                };
                Ok(SecretKernels {
                    seal: crate::cb::Seal::new(device, &library).map_err(|e| e.to_string())?,
                    mul: [
                        pso(<g1::Config as SecGroup>::KERNEL)?,
                        pso(<g2::Config as SecGroup>::KERNEL)?,
                    ],
                    consts: crate::enc::buffer(device, &[SecConsts::new()])
                        .map_err(|e| e.to_string())?,
                    idle: Default::default(),
                })
            })
            .as_ref()
            .map_err(|e| cer_err(e.clone()))
    }

    /// `P_i *= first * inc^i` in place, affine, `first` and `inc` a contribution's secret
    /// scalars, between the CPU's ladders and the device's as `share` says. Every point
    /// must be in the prime-order subgroup.
    pub(crate) fn apply_secret_key_with<G: SecGroup>(
        &self,
        points: &mut [Affine<G>],
        first: Fr,
        inc: Fr,
        share: Share,
    ) -> Result<SecretDispatch, ProveError> {
        let mut work = SecretDispatch::default();
        let t0 = std::time::Instant::now();
        let ends = Ends::default();
        let n = points.len();
        for (s, slab) in points.chunks_mut(SLAB).enumerate() {
            let scalars = host::powers(first, inc, s * SLAB, slab.len());
            let sent = self.secret_shared::<G>(slab, &scalars, share, (t0, &ends));
            drop(scalars);
            work.add(&sent?);
        }
        if std::env::var_os("G16_METAL_SECRET_PROFILE").is_some() {
            eprintln!(
                "[metal ceremony] secret key scale of {n} points of {} bytes, {} on the cpu and \
                 {} in {} pieces on the device, in {:.1} ms (the cpu's last batch at {:.1}, the \
                 device's last buffer at {:.1}, the last readback at {:.1})",
                core::mem::size_of::<G::Aff>(),
                work.cpu_points,
                work.threads,
                work.pieces,
                t0.elapsed().as_secs_f64() * 1e3,
                ends.cpu.load(Ordering::Relaxed) as f64 / 1e3,
                ends.device.load(Ordering::Relaxed) as f64 / 1e3,
                ends.read.load(Ordering::Relaxed) as f64 / 1e3,
            );
        }
        Ok(work)
    }

    /// One slab between the CPU's ladders, on the pool, and the device's: [`WORKERS`]
    /// threads of their own that each compile or find the library, then take a piece,
    /// pack it, submit it, wait and read it back.
    fn secret_shared<G: SecGroup>(
        &self,
        slab: &mut [Affine<G>],
        scalars: &[RawFr],
        share: Share,
        (t0, ends): (std::time::Instant, &Ends),
    ) -> Result<SecretDispatch, ProveError> {
        let now = || t0.elapsed().as_micros() as u64;
        let per = buffer_threads::<G>();
        let spans = spans(host::part_digits::<G::RF>() as i32 - 1, phases::<G>());
        let piece = per * PIECE_BUFFERS;
        let cap = piece.min(slab.len());
        let threads = rayon::current_num_threads();
        let workers = env_parse::<usize>("G16_METAL_SECRET_WORKERS")
            .unwrap_or(WORKERS)
            .max(1);
        let queue = Mutex::new(Queue::new(
            slab,
            share,
            (per, piece),
            (CPU_MIN, CPU_TASK),
            threads,
        ));
        let sent = Mutex::new(SecretDispatch::default());
        let failed: Mutex<Option<ProveError>> = Mutex::new(None);
        let fail = |e: ProveError| {
            failed.lock().expect("no panic").get_or_insert(e);
        };
        // When the device's first thread joined the queue: its rate is from there.
        let joined = AtomicU64::new(u64::MAX);
        // A test's fault for the device's side, which is not this thread: one worker
        // adopts it and is then the only one, so the fault's place is a piece's.
        #[cfg(any(test, feature = "fault-inject"))]
        let handoff = Mutex::new(crate::cb::inject::handoff());
        #[cfg(any(test, feature = "fault-inject"))]
        let workers = match &*handoff.lock().expect("no panic") {
            Some(_) => 1,
            None => workers,
        };
        let spans = &spans[..];

        let on_cpu = || {
            (0..threads)
                .into_par_iter()
                .for_each_init(SecretState::<G::RF>::default, |st, _| {
                    while failed.lock().expect("no panic").is_none() {
                        let got = queue.lock().expect("no panic").front();
                        let Some((at, batch)) = got else { break };
                        let took = now();
                        cpu_batch::<G>(st, batch, &scalars[at..at + batch.len()]);
                        let took = now() - took;
                        (queue.lock().expect("no panic")).cpu_finished(batch.len(), took);
                        ends.cpu.fetch_max(now(), Ordering::Relaxed);
                    }
                });
        };
        let on_device = || {
            #[cfg(any(test, feature = "fault-inject"))]
            let _adopted =
                crate::cb::inject::Handoff::adopt(handoff.lock().expect("no panic").take());
            let k = match self.secret_kernels() {
                Ok(k) => k,
                Err(e) => return fail(e),
            };
            let at = now();
            let began = joined.fetch_min(at, Ordering::Relaxed).min(at);
            queue.lock().expect("no panic").join();
            let mut st = SecretState::<G::RF>::default();
            let mut scratch: Option<Scratch> = None;
            while failed.lock().expect("no panic").is_none() {
                let got = queue.lock().expect("no panic").back();
                let Some((at, tail)) = got else { break };
                let n = tail.len();
                let ks = &scalars[at..at + n];
                let s = match scratch.take().or_else(|| {
                    let mut idle = k.idle[G::INDEX].lock().expect("no panic");
                    let at = idle.iter().position(|s| s.cap >= cap)?;
                    Some(idle.swap_remove(at))
                }) {
                    Some(s) => s,
                    None => match self.secret_scratch::<G>(cap) {
                        Ok(s) => s,
                        Err(e) => return fail(e),
                    },
                };
                fill(&s.pts, tail, G::pack);
                fill_split::<G>(&s.ks, ks);
                let ran = self.secret_submit::<G>(k, &s, n, per, spans);
                ends.device.fetch_max(now(), Ordering::Relaxed);
                let read = self.secret_read::<G>(k, &s, ran, tail, ks, per, spans, &mut st);
                s.scrub();
                scratch = Some(s);
                match read {
                    Ok(work) => sent.lock().expect("no panic").add(&work),
                    Err(e) => return fail(e),
                }
                (queue.lock().expect("no panic")).dev_finished(n, now() - began);
                ends.read.fetch_max(now(), Ordering::Relaxed);
            }
            if let Some(s) = scratch {
                k.idle[G::INDEX].lock().expect("no panic").push(s);
            }
        };
        let host = secmem::pool("metal-secret", workers)
            .map_err(|e| cer_err(format!("secret key scale threads: {e}")))?;
        host.in_place_scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|_| on_device());
            }
            on_cpu();
        });
        if let Some(e) = failed.into_inner().expect("no panic") {
            return Err(e);
        }
        let q = queue.into_inner().expect("no panic");
        let mut work = sent.into_inner().expect("no panic");
        work.cpu_points = q.cpu_done as u64;
        if !q.rest.is_empty() {
            // The device's threads left with points theirs to take: every one of them
            // failed before it joined, which `failed` has reported.
            return Err(cer_err("secret key scale left points unscaled"));
        }
        debug_assert!(q.dev_flight == 0 && q.cpu_flight == 0);
        Ok(work)
    }

    /// Room for a piece of `n` points.
    fn secret_scratch<G: SecGroup>(&self, n: usize) -> Result<Scratch, ProveError> {
        let shared = |size: usize| {
            crate::alloc::shared(&self.device, crate::alloc::bytes(&[n.max(1), size])?)
        };
        let locked = |size: usize| {
            crate::alloc::locked(&self.device, crate::alloc::bytes(&[n.max(1), size])?)
        };
        Ok(Scratch {
            pts: shared(core::mem::size_of::<G::Aff>())?,
            ks: locked(4 * scalar_words::<G>())?,
            out: locked(core::mem::size_of::<[G::Co; 3]>())?,
            cap: n,
        })
    }

    /// `scalars[i] * points[i]` for every `i` on the device, affine, checked: a piece of
    /// its own.
    #[cfg(test)]
    fn secret_products<G: SecGroup>(
        &self,
        points: &[Affine<G>],
        scalars: &[RawFr],
    ) -> Result<(Vec<Affine<G>>, SecretDispatch), ProveError> {
        if points.is_empty() {
            return Ok((Vec::new(), SecretDispatch::default()));
        }
        let k = self.secret_kernels()?;
        let s = self.secret_scratch::<G>(points.len())?;
        let per = buffer_threads::<G>();
        let spans = spans(host::part_digits::<G::RF>() as i32 - 1, phases::<G>());
        let mut got = points.to_vec();
        fill(&s.pts, points, G::pack);
        fill_split::<G>(&s.ks, scalars);
        let ran = self.secret_submit::<G>(k, &s, points.len(), per, &spans);
        let mut st = SecretState::default();
        let read = self.secret_read::<G>(k, &s, ran, &mut got, scalars, per, &spans, &mut st);
        s.scrub();
        read.map(|work| (got, work))
    }

    /// A submitted piece's products over its `points`, checked, the submission run once
    /// more when it or its readback failed.
    #[allow(clippy::too_many_arguments)]
    fn secret_read<G: SecGroup>(
        &self,
        k: &SecretKernels,
        s: &Scratch,
        mut ran: Result<(), ProveError>,
        points: &mut [Affine<G>],
        scalars: &[RawFr],
        per: usize,
        spans: &[(i32, i32)],
        st: &mut SecretState<G::RF>,
    ) -> Result<SecretDispatch, ProveError> {
        let n = points.len();
        let mut work = SecretDispatch {
            threads: n as u64,
            pieces: 1,
            dispatches: (n.div_ceil(per) * spans.len()) as u64,
            point_bytes: (n * core::mem::size_of::<G::Aff>()) as u64,
            scalar_bytes: (n * 4 * scalar_words::<G>()) as u64,
            out_bytes: (n * core::mem::size_of::<[G::Co; 3]>()) as u64,
            ..SecretDispatch::default()
        };
        let mut attempt = 0;
        loop {
            let read = ran
                .map_err(Refused::Broken)
                .and_then(|()| self.secret_checked::<G>(&s.out, points, scalars, st));
            match read {
                Ok(affine) => {
                    points.copy_from_slice(&affine);
                    work.retried = attempt as u64;
                    return Ok(work);
                }
                Err(Refused::Wrong(e)) => return Err(e),
                Err(Refused::Broken(e)) if attempt + 1 == ATTEMPTS => return Err(e),
                Err(Refused::Broken(_)) => {}
            }
            attempt += 1;
            ran = self.secret_submit::<G>(k, s, n, per, spans);
        }
    }

    /// One sealed submission of the piece, re-run whole when a command buffer is killed:
    /// every thread's digits of `spans[0]`, a command buffer `per` threads, then every
    /// thread's of the next. A buffer after the first span reads the accumulators the
    /// buffers before it left in `out`, which the queue ran first, and a re-run starts
    /// again from the first span, which reads none.
    fn secret_submit<G: SecGroup>(
        &self,
        k: &SecretKernels,
        s: &Scratch,
        n: usize,
        per: usize,
        spans: &[(i32, i32)],
    ) -> Result<(), ProveError> {
        autoreleasepool(|_| {
            crate::cb::with_retry(&self.queue, |queue| {
                let mut sub = Submit::new(queue, &k.seal);
                for &(from, until) in spans {
                    let mut first = 0;
                    while first < n {
                        let len = per.min(n - first);
                        let enc = sub.enc(SECRET_PRODUCTS);
                        enc.setComputePipelineState(&k.mul[G::INDEX]);
                        mtl::set_buffer(&enc, 0, &s.pts, 0);
                        mtl::set_buffer(&enc, 1, &s.ks, 0);
                        mtl::set_buffer(&enc, 2, &s.out, 0);
                        let p = SecParams {
                            n: len as u32,
                            first: first as u32,
                            from,
                            until,
                        };
                        set_params(&enc, 3, &p);
                        mtl::set_buffer(&enc, 4, &k.consts, 0);
                        dispatch_1d(&enc, &k.mul[G::INDEX], len, 64);
                        sub.cut();
                        first += len;
                    }
                }
                sub.finish()
            })
        })
    }

    /// The piece's results as affines: every coordinate a reduced residue, every point on
    /// the curve, none the identity but where its point is or its scalar is zero, and those
    /// of [`snarkrs_msm::check::sample`] the CPU ladder's.
    fn secret_checked<G: SecGroup>(
        &self,
        out: &Buffer,
        points: &[Affine<G>],
        scalars: &[RawFr],
        st: &mut SecretState<G::RF>,
    ) -> Result<Vec<Affine<G>>, Refused<ProveError>> {
        let wrong = |what| check::wrong(SECRET_PRODUCTS, what);
        let broken = |what| Err(Refused::Broken(wrong(what)));
        let n = points.len();
        crate::cb::stored(out);
        let size = core::mem::size_of::<[G::Co; 3]>();
        crate::cb::stored_zero(out, size, size);
        crate::cb::stored_other(out, size);
        // SAFETY: `n` points written by the completed submission, three coordinates each.
        let got =
            unsafe { core::slice::from_raw_parts(out.contents().as_ptr() as *const [G::Co; 3], n) };
        if !got.iter().all(|p| p.iter().all(Reduced::reduced)) {
            return broken("a coordinate is not a reduced residue");
        }
        let raw = secmem::Locked::<[G::RF; 3]>::from_fn(n, |i| got[i].map(|c| G::co(&c)));
        let affine = host::normalize::<G>(&raw);
        drop(raw);
        if !affine.iter().all(|a| a.is_zero() || a.is_on_curve()) {
            return broken("a point is off the curve");
        }
        let lost = affine
            .iter()
            .zip(points)
            .zip(scalars)
            .fold(false, |l, ((a, p), k)| {
                l | check::lost(a.is_zero(), p.is_zero(), &k.0)
            });
        if lost {
            return broken("a product of a point and a nonzero scalar is the identity");
        }
        let at = snarkrs_msm::check::sample(n);
        let mut want: Vec<Affine<G>> = at.iter().map(|&i| points[i]).collect();
        let pick = secmem::Locked::from_fn(at.len(), |i| scalars[at[i]]);
        cpu_batch::<G>(st, &mut want, &pick);
        if at.iter().zip(&want).any(|(&i, w)| affine[i] != *w) {
            return Err(Refused::Wrong(wrong("a product is not the CPU ladder's")));
        }
        Ok(affine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::short_weierstrass::Projective;
    use ark_ec::PrimeGroup;
    use ark_ff::PrimeField;
    use snarkrs_msm::glv::{LAMBDA, MU};

    fn engine() -> Option<CeremonyKernels> {
        let Some(device) = mtl::system_default() else {
            eprintln!("skipping: no Metal device");
            return None;
        };
        Some(CeremonyKernels::with_device(device).unwrap())
    }

    fn rand(x: &mut u64) -> Fr {
        let mut next = || {
            *x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *x
        };
        Fr::from(next()) * Fr::from(next()) * Fr::from(next()) * Fr::from(next()) + Fr::from(next())
    }

    /// The scalar families of the CPU ladder's own test: small, near `r`, random, every
    /// digit the largest, and the values around the splits' edges, zero among them.
    fn families(n: usize) -> Vec<(&'static str, Vec<Fr>)> {
        let (l, m) = (LAMBDA, MU);
        let mut x = 99u64;
        let top = Fr::from(u128::MAX >> 3) + Fr::from(u128::MAX >> 3) * l;
        let top4 = (0..4).fold(Fr::from(0u64), |a, j| {
            let e = [Fr::from(1u64), l, m, l * m][j];
            a + Fr::from((1u128 << 66) - 1) * e
        });
        vec![
            ("small", (0..n).map(|i| Fr::from(1u64 << (i % 7))).collect()),
            (
                "near r",
                (0..n)
                    .map(|i| -Fr::from(1u64) - Fr::from(i as u64))
                    .collect(),
            ),
            ("random", (0..n).map(|_| rand(&mut x)).collect()),
            (
                "dense",
                (0..n)
                    .map(|i| {
                        let t = if i % 2 == 0 { top } else { top4 };
                        t - Fr::from(16 * i as u64)
                    })
                    .collect(),
            ),
            (
                "edges",
                (0..n)
                    .map(|i| match i % 12 {
                        0 => l,
                        1 => l * l,
                        2 => l + Fr::from(1u64),
                        3 => m,
                        4 => m * l,
                        5 => m * m - Fr::from(1u64),
                        6 => Fr::from(2u64),
                        7 => -l,
                        8 => Fr::from(0u64),
                        9 => Fr::from(1u64),
                        10 => -m - Fr::from(1u64),
                        _ => Fr::from(u64::MAX),
                    })
                    .collect(),
            ),
        ]
    }

    fn points<P: SecGroup>(n: usize) -> Vec<Affine<P>>
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let g = Projective::<P>::generator();
        let mut v: Vec<_> = (0..n).map(|i| g * Fr::from(3 * i as u64 + 7)).collect();
        if n > 8 {
            v[5] = Projective::<P>::default();
            v[6] = v[7];
        }
        Projective::<P>::normalize_batch(&v)
    }

    /// The device's products for scalars the caller picks, a piece's worth of plumbing.
    fn device<P: SecGroup>(
        e: &CeremonyKernels,
        pts: &[Affine<P>],
        ks: &[Fr],
    ) -> (Vec<Affine<P>>, SecretDispatch) {
        let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
        e.secret_products::<P>(pts, &raw).unwrap()
    }

    fn case<P: SecGroup>(e: &CeremonyKernels, n: usize)
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let pts = points::<P>(n);
        let mut sent = Vec::new();
        for (name, ks) in families(n) {
            let (got, work) = device::<P>(e, &pts, &ks);
            // The CPU's constant-time ladder, bit for bit, and ark's double-and-add.
            let mut cpu_got = pts.clone();
            scale_secret_in(&mut SecretState::default(), &mut cpu_got, &ks);
            assert_eq!(got, cpu_got, "{name} n {n}");
            for (i, ((g, p), k)) in got.iter().zip(&pts).zip(&ks).enumerate() {
                let want =
                    ark_ec::scalar_mul::double_and_add_affine(p, k.into_bigint()).into_affine();
                assert_eq!(*g, want, "{name} n {n} i {i}");
            }
            assert_eq!(work.retried, 0, "{name} n {n}");
            sent.push((name, work));
        }
        // The same submission whatever the scalars.
        for (name, w) in &sent {
            assert_eq!(*w, sent[0].1, "{name} against {} n {n}", sent[0].0);
        }
        let w = sent[0].1;
        assert_eq!(w.threads, n as u64);
        assert_eq!(
            w.dispatches,
            (n.div_ceil(buffer_threads::<P>()) * phases::<P>()) as u64
        );
        assert_eq!(w.scalar_bytes, (4 * scalar_words::<P>() * n) as u64);
        assert_eq!(w.out_bytes, (3 * core::mem::size_of::<P::Co>() * n) as u64);
        assert_eq!(w.point_bytes, (core::mem::size_of::<P::Aff>() * n) as u64);
    }

    #[test]
    fn secret_products_are_the_cpu_ladders_g1() {
        let Some(e) = engine() else { return };
        for n in [1, 2, 65, 3000, g1::Config::BUFFER_THREADS + 77] {
            case::<g1::Config>(&e, n);
        }
    }

    #[test]
    fn secret_products_are_the_cpu_ladders_g2() {
        let Some(e) = engine() else { return };
        for n in [1, 3, 700, g2::Config::BUFFER_THREADS / 2 + 5] {
            case::<g2::Config>(&e, n);
        }
    }

    /// The whole seam, both sides and their pieces included, against the CPU engine's
    /// secret path: with the shares measured, where the two sides' clocks cut the points,
    /// and fixed, where two unlike keys make the same dispatch.
    #[test]
    fn apply_secret_key_matches_the_cpu() {
        let Some(e) = engine() else { return };
        let keys = [
            (Fr::from(5u64), Fr::from(1234567u64).inverse().unwrap()),
            (-Fr::from(1u64), LAMBDA),
            (Fr::from(1u64), Fr::from(1u64)),
        ];
        let n1 = 5 * g1::Config::BUFFER_THREADS + 3000;
        let n2 = g2::Config::BUFFER_THREADS + 600;
        let mut sent = Vec::new();
        for (first, inc) in keys {
            for fixed in [None, Some(300)] {
                let share = |first| fixed.map_or(Share::Measured(first), Share::Fixed);
                let mut a = points::<g1::Config>(n1);
                let mut b = a.clone();
                let share1 = share(g1::Config::SECRET_CPU_SHARE);
                let w1 = e.apply_secret_key_with(&mut a, first, inc, share1).unwrap();
                scale_secret(&mut b, first, inc);
                assert_eq!(a, b);
                assert_eq!(w1.cpu_points + w1.threads, n1 as u64);
                let mut a = points::<g2::Config>(n2);
                let mut b = a.clone();
                let share2 = share(g2::Config::SECRET_CPU_SHARE);
                let w2 = e.apply_secret_key_with(&mut a, first, inc, share2).unwrap();
                scale_secret(&mut b, first, inc);
                assert_eq!(a, b);
                assert_eq!(w2.cpu_points + w2.threads, n2 as u64);
                if fixed.is_some() {
                    sent.push((w1, w2));
                }
            }
        }
        assert!(sent.iter().all(|w| *w == sent[0]));
        assert_eq!(sent[0].0.cpu_points, (n1 * 300 / 1000) as u64);
        assert_eq!(sent[0].1.cpu_points, (n2 * 300 / 1000) as u64);
        // Under the crossover the CPU's ladders take it all, and a call of a few points
        // is the device's when the engine is told so.
        let key = MetalKeyScale::from_kernels(e);
        let mut a = points::<g1::Config>(100);
        let mut b = a.clone();
        let w = key.apply_secret_key(&mut a, keys[0].0, keys[0].1).unwrap();
        scale_secret(&mut b, keys[0].0, keys[0].1);
        assert_eq!(a, b);
        assert_eq!((w.cpu_points, w.threads), (100, 0));
        let key = key.with_secret(1, 0);
        for n in [1, 19, 100] {
            let mut a = points::<g2::Config>(n);
            let mut b = a.clone();
            let w = key.apply_secret_key(&mut a, keys[0].0, keys[0].1).unwrap();
            scale_secret(&mut b, keys[0].0, keys[0].1);
            assert_eq!(a, b);
            assert_eq!((w.cpu_points, w.threads), (0, n as u64));
        }
    }

    /// A fault behind any wait of a piece, or a cut at any of its dispatches, is run again
    /// and the products are the unfaulted ones: a G2 piece of two command buffers a span
    /// and two spans, whose second reads the accumulators the first left. A store the
    /// device reported and did not make is the readback's to catch, a wrong byte or a
    /// product left as zeroed scratch where no spot check reads.
    #[test]
    fn a_faulted_piece_is_run_again() {
        use crate::cb::inject::{self, Fault, Rest};
        let Some(e) = engine() else { return };
        let n = g2::Config::BUFFER_THREADS + 9;
        let pts = points::<g2::Config>(n);
        let ks = &families(n)[2].1;
        inject::arm(None);
        let (want, work) = device::<g2::Config>(&e, &pts, ks);
        let (waits, dispatches) = (inject::calls(), inject::dispatches());
        assert_eq!(u64::from(waits), work.dispatches);
        assert_eq!(dispatches, waits);
        inject::quick_retries(true);
        for at in 0..waits {
            for fault in [
                Fault::Status,
                Fault::Ignored,
                Fault::Stale,
                Fault::MissingToken,
                Fault::WrongStore,
                Fault::ZeroStore,
            ] {
                // A token is left out when it is encoded, and a piece's buffers are all
                // encoded before its first wait.
                if fault == Fault::MissingToken && at > 0 {
                    continue;
                }
                inject::arm_with(Some((at, fault)), false);
                let (got, work) = device::<g2::Config>(&e, &pts, ks);
                assert!(inject::fired(), "{fault:?} at wait {at} never fired");
                assert_eq!(got, want, "{fault:?} at wait {at}");
                let read = matches!(fault, Fault::WrongStore | Fault::ZeroStore);
                assert_eq!(work.retried, u64::from(read));
            }
            for rest in [Rest::Buffer, Rest::Attempt] {
                inject::arm_cut(at, rest);
                let (got, _) = device::<g2::Config>(&e, &pts, ks);
                assert!(inject::fired(), "{rest:?} at dispatch {at} never fired");
                assert_eq!(got, want, "{rest:?} at dispatch {at}");
            }
        }
        // Wrong products that are points of the curve are not run again: the sample refuses
        // the piece.
        inject::arm_with(Some((0, Fault::OtherProduct)), false);
        let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
        let refused = e.secret_products::<g2::Config>(&pts, &raw).unwrap_err();
        assert!(inject::fired(), "the wrong products never fired");
        assert!(
            refused.to_string().contains("not the CPU ladder's"),
            "{refused}"
        );
        inject::arm(None);
        inject::quick_retries(false);
    }

    #[test]
    fn spans_cover_every_digit_once() {
        assert_eq!(spans(32, 1), [(32, -1)]);
        assert_eq!(spans(17, 2), [(17, 8), (7, -1)]);
        assert_eq!(spans(16, 4), [(16, 12), (11, 7), (6, 3), (2, -1)]);
        assert_eq!(spans(1, 9), [(1, 1), (0, 0), (-1, -1)]);
        assert_eq!(spans(16, 0), [(16, -1)]);
    }

    /// The queue hands every point out once, the CPU's from the front and the device's
    /// from the back, in whole command buffers but for a slab's last points, whatever the
    /// order its threads come and go in and however late the device's join, and whichever
    /// side is left takes the rest.
    #[test]
    fn queue_hands_every_point_out_once() {
        let per = 1usize << 13;
        let piece = 2 * per;
        for (n, share, cpus, devs, late) in [
            (5 * per + 777, Share::Measured(300), 3, 2, 0),
            (5 * per + 777, Share::Measured(300), 3, 2, 40),
            (5 * per + 777, Share::Fixed(200), 3, 2, 0),
            (5 * per + 777, Share::Fixed(200), 3, 2, 500),
            (20 * per + 1, Share::Measured(300), 12, 2, 7),
            (per / 2, Share::Measured(300), 3, 2, 0),
            (700, Share::Measured(300), 3, 2, 0),
            (700, Share::Measured(300), 3, 2, 100_000),
            (700, Share::Fixed(0), 3, 2, 3),
            (700, Share::Fixed(1000), 3, 2, 0),
            (3 * per, Share::Measured(300), 0, 2, 0),
            (3 * per, Share::Measured(300), 3, 0, 0),
        ] {
            let mut slab = vec![0u8; n];
            let mut q = Queue::new(&mut slab, share, (per, piece), (CPU_MIN, CPU_TASK), cpus);
            let mut seen = vec![0u8; n];
            let (mut cpu, mut dev) = (0, 0);
            // A thread a slot, the device's first: what it holds, and whether it has left.
            // The device's are slow to come back, as a piece is long against a batch.
            let mut held = vec![0usize; devs + cpus];
            let mut gone = vec![false; devs + cpus];
            let mut joined = vec![false; devs];
            let (mut turn, mut clock) = (0usize, 0u64);
            while gone.iter().any(|g| !g) {
                turn += 1;
                let t = turn % (devs + cpus);
                if gone[t] || (t < devs && (turn / (devs + cpus)) % 3 != 0) {
                    continue;
                }
                if t < devs && !joined[t] {
                    if turn < late {
                        continue;
                    }
                    joined[t] = true;
                    q.join();
                }
                if held[t] > 0 {
                    // A thread of the CPU's at 8 points a millisecond, the device at 400.
                    if t < devs {
                        clock += held[t] as u64 * 1000 / 400;
                        q.dev_finished(held[t], clock);
                    } else {
                        q.cpu_finished(held[t], held[t] as u64 * 1000 / 8);
                    }
                    held[t] = 0;
                }
                let got = if t < devs { q.back() } else { q.front() };
                let Some((at, part)) = got else {
                    gone[t] = true;
                    continue;
                };
                let len = part.len();
                assert!(len > 0);
                seen[at..at + len].iter_mut().for_each(|x| *x += 1);
                held[t] = len;
                if t < devs {
                    dev += len;
                    assert!(len <= piece);
                    if matches!(share, Share::Measured(_)) && len % per != 0 {
                        assert!(q.rest.is_empty());
                    }
                } else {
                    cpu += len;
                    assert!(len <= CPU_TASK);
                }
            }
            assert!(seen.iter().all(|&x| x == 1), "n {n} {share:?}");
            assert_eq!(cpu + dev, n);
            assert_eq!((q.cpu_live, q.dev_live), (0, 0));
            if let Share::Fixed(s) = share {
                assert_eq!(cpu, n * s / 1000, "n {n}");
            }
            if cpus == 0 || devs == 0 {
                assert_eq!((cpu, dev), if cpus == 0 { (0, n) } else { (n, 0) });
            }
        }
    }

    /// The device's wall time over scalar families at one size, `G16_METAL_SECRET_BENCH_LOG`
    /// (G2 a quarter), three rounds, beside the CPU's constant-time ladders. Timing only.
    #[test]
    #[ignore]
    fn secret_throughput() {
        let Some(e) = engine() else { return };
        let log = env_parse::<usize>("G16_METAL_SECRET_BENCH_LOG").unwrap_or(17);
        fn run<P: SecGroup>(e: &CeremonyKernels, n: usize)
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let pts = points::<P>(n);
            let fams = families(n);
            // Compile and page in.
            let _ = device::<P>(e, &pts[..n.min(4096)], &fams[0].1[..n.min(4096)]);
            for round in 0..3 {
                let mut line = format!("{} n {n} round {round}:", P::KERNEL);
                for (name, ks) in &fams {
                    let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
                    let t = std::time::Instant::now();
                    e.secret_products::<P>(&pts, &raw).unwrap();
                    let secret = t.elapsed().as_secs_f64();
                    line.push_str(&format!(" {name} {:.0} k/s", n as f64 / secret / 1e3));
                }
                let mut c = pts.clone();
                let t = std::time::Instant::now();
                scale_secret(&mut c, fams[2].1[0], fams[2].1[1]);
                line.push_str(&format!(
                    "; cpu ladders {:.0} k/s",
                    n as f64 / t.elapsed().as_secs_f64() / 1e3
                ));
                eprintln!("{line}");
            }
        }
        run::<g1::Config>(&e, 1 << log);
        run::<g2::Config>(&e, 1 << (log - 2));
    }

    /// The device alone against the size of a command buffer and the dispatches a ladder
    /// is cut into: 2^`G16_METAL_SECRET_BENCH_LOG` products (G2 a quarter) cut into
    /// buffers of each size, the best of five, and the longest buffer's share. Timing only.
    #[test]
    #[ignore]
    fn secret_buffer_sizes() {
        let Some(e) = engine() else { return };
        let log = env_parse::<usize>("G16_METAL_SECRET_BENCH_LOG").unwrap_or(17);
        fn run<P: SecGroup>(e: &CeremonyKernels, log: usize)
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let n = 1usize << log;
            let pts = points::<P>(n);
            let raw: Vec<RawFr> = families(n)[2].1.iter().map(RawFr::from_fr).collect();
            let k = e.secret_kernels().unwrap();
            let s = e.secret_scratch::<P>(n).unwrap();
            fill(&s.pts, &pts, P::pack);
            fill_split::<P>(&s.ks, &raw);
            let top = host::part_digits::<P::RF>() as i32 - 1;
            let best = |m: usize, per: usize, phases: usize| {
                let spans = spans(top, phases);
                (0..5)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        e.secret_submit::<P>(k, &s, m, per, &spans).unwrap();
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::MAX, f64::min)
            };
            best(n.min(4096), 4096, 1);
            for l in 10..=log {
                let m = 1usize << l;
                let mut line = format!("{} buffer 2^{l}:", P::KERNEL);
                for ph in [1, 2, 3, 4] {
                    let (one, cut) = (best(m, m, ph), best(n, m, ph));
                    line.push_str(&format!(
                        " {ph} phases alone {:.1} ms a buffer, 2^{log} cut so {:.0} k/s;",
                        one * 1e3 / ph as f64,
                        n as f64 / cut / 1e3
                    ));
                }
                eprintln!("{line}");
            }
        }
        run::<g1::Config>(&e, log);
        run::<g2::Config>(&e, log - 2);
    }
}
