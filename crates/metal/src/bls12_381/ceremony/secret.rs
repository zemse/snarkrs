//! The key scale for a contribution's secret scalars: `P_i *= first * inc^i` with `first`
//! and `inc` the toxic waste, over the kernels of `shaders/bls12_381/ceremony_secret.metal`.
//!
//! `super::BlsMetalCeremony::apply_key`'s kernel follows its scalar: it skips zero
//! digits, indexes its table by the digit and adds with formulas that branch on the
//! identity and on equal inputs. This one is the CPU's constant-time ladder
//! (`snarkrs_msm::bls12_381::batch::secret`) a thread: the same split, every digit odd
//! and nonzero, the table read by a masked scan, the complete projective formulas, so a
//! thread's instructions, loads and stores are a function of its position alone. On the
//! host the powers are raw-layer products, a piece's or a batch's at a time on the thread
//! that takes it, the split is fixed-length arithmetic and the
//! way back to affine one fixed-chain inversion a chunk
//! (`snarkrs_msm::bls12_381::accel::secret`); the scalars, their split and the device's
//! projective results are zeroed once read.
//!
//! The library is its own, compiled the first time a secret key reaches the device: the
//! public commands never pay for it. Submissions are cut and sealed as the public
//! products are, so a killed command buffer is re-run whole.
//!
//! A call's points go to both sides at once (`Share`): the CPU's ladders take batches
//! from the front and the device pieces from the back until they meet, each side's part
//! of what is left following the two rates of the call so far (`Queue`), so neither
//! waits on the other whatever else the machine is doing. Two threads keep a piece each
//! on the device (`WORKERS`), so it runs one's while the other packs its next, and a
//! piece's readback is the host pool's other threads'. A piece is a few command buffers
//! of `BUFFER_THREADS` threads: a buffer takes a thread's time whatever its thread count
//! until the device is full (G1 2^11 threads 14.7 ms, 2^13 18.5; G2 33.5 and 47), so G2,
//! whose buffers were 2^12 threads, ran at 112 k/s where 2^13 give 150. Its ladder is cut
//! into two dispatches (`SecGroup::SHAPES`) to keep a buffer under 30 ms, at 143
//! k/s. The M2 Max's GPU is full at 12,288 threads, where a G1 product takes it 1.94 us
//! for 2.26 and a G2 one in three dispatches 5.16 for 6.03 with buffers of 24 and 21 ms,
//! and a device gets those once its own clock has shown it runs them as well (`Width`).
//! A cut ladder's table stays on the device between its dispatches
//! (`SecretKernels::tables`), where each one built it again: 4.77 us a G2 product for 5.29.
//! So a buffer can be wider than the device runs at once and still short: G1's third shape
//! is 65,536 threads with the ladder in six, buffers of 18 to 22 ms that take the M2 Max
//! 1.58 us a product for 1.84, where the whole ladder of that many threads holds it 114 ms,
//! and G2's 36,864 with the ladder in ten.
//! A piece's readback is held to reduced
//! coordinates and to the curve, and a point in 1024 at random to the CPU's ladder. A piece
//! that fails the first two is run once more, then reported; one with a wrong product is
//! reported at once, and the contribution writes nothing.
//!
//! What a piece sends is a function of its point count, the group and how long the device
//! took over buffers before it, and which points are whose a function of the count and of
//! the two sides' clocks; both of the count alone under `Share::Fixed`:
//! [`SecretDispatch`]. No scalar enters either.

use ark_ec::short_weierstrass::Affine;
use snarkrs_field::bls12_381::raw::RawFr;
use snarkrs_field::ct::Dit;
use snarkrs_field::secmem::{self, Buf};
use snarkrs_gpu_layout::bls12_381::emit::complete;
use snarkrs_gpu_layout::Reduced;
use snarkrs_msm::bls12_381::accel::scale_secret;
use snarkrs_msm::bls12_381::accel::secret as host;
use snarkrs_msm::bls12_381::batch::{fr_mul, fr_pow};
use snarkrs_msm::check::Refused;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

use super::*;
use crate::alloc::Locked;
use crate::ceremony::secret::Queue;

/// The secret key scale's kernels. Need the emitted field, both curves and both groups'
/// complete formulas in front.
pub const SECRET_MSL: &str = include_str!("../../shaders/bls12_381/ceremony_secret.metal");

/// Most points a task of the CPU's ladders takes, the batch they share an inversion
/// across: a quarter of the CPU engine's own, so that a thread the machine has taken away
/// holds up a quarter as much of a call (0.1 s of ladders at 1024 on a quiet machine and
/// several times that on a busy one, which the device would spend idle).
const CPU_TASK: usize = 256;

/// The fewest, at a slab's end, where a batch is sized to be done before the device is.
const CPU_MIN: usize = 64;

/// Threads a command buffer of the secret kernels holds, in either group, on a device that
/// has not shown it runs wider ones well ([`Width`]): unlike the public kernels' [`BUDGET`],
/// a G2 product counts one.
const BUFFER_THREADS: usize = 1 << 13;

/// Threads that fill the M2 Max's GPU, about: a buffer of no more takes a thread's time
/// however few its threads, and a wider one its threads'.
const FULL_THREADS: usize = 3 << 12;

/// The longest a command buffer of a wider shape may take the device for that shape to be
/// kept, nanoseconds: macOS kills buffers that hold the GPU ([`BUDGET`]).
const BUFFER_NANOS: u64 = 30_000_000;

/// The longest one may be expected to take for a device to be tried on them.
const TRIAL_NANOS: u64 = 36_000_000;

/// Pieces of a wider shape a device is tried on. A call's first buffer takes half again as
/// long as the ones behind it, and the fastest of these is what counts.
const TRIALS: u64 = 4;

/// The threads of a command buffer as the environment fixes them: `G`'s own variable, or
/// `G16_BLS_CER_SECRET_THREADS` for both groups.
fn fixed_threads<G: SecGroup>() -> Option<usize> {
    env_parse::<usize>(G::BUFFER_THREADS_VAR)
        .or_else(|| env_parse::<usize>("G16_BLS_CER_SECRET_THREADS"))
        .map(|t| t.max(1))
}

/// [`BUFFER_THREADS`], or its environment override.
#[cfg(test)]
fn buffer_threads<G: SecGroup>() -> usize {
    fixed_threads::<G>().unwrap_or(BUFFER_THREADS)
}

/// Which of a group's shapes of command buffer the device gets ([`SecGroup::SHAPES`]), by
/// its own clock: the first until a buffer of it shows that one of the next would be through
/// in [`TRIAL_NANOS`] at the same time a thread and a digit, then the next for [`TRIALS`]
/// pieces, and from there whichever took the device less a product, the wider one only if
/// its buffers are through in [`BUFFER_NANOS`]; a shape that is kept is the one the next is
/// tried from, and one that is dropped ends the trials for good. 12,288 threads fill the
/// M2 Max's GPU and 14,336 take it 1.3 times as long a product, so a smaller device stays
/// where it was or comes back to it. A thread's time is the same whatever its scalar, so
/// the clock carries none.
#[derive(Default)]
struct Width {
    /// Twice the shape in use, and one more while it is on trial.
    state: AtomicU8,
    /// A shape was dropped: the one in use stays.
    settled: AtomicBool,
    trials: AtomicU64,
    /// The fastest full buffer of the span that took longest, nanoseconds, a shape, 0
    /// before one ran.
    longest: [AtomicU64; SHAPES],
    /// The fastest full buffer of each span, summed: a product's time by the threads.
    product: [AtomicU64; SHAPES],
}

/// The most shapes a group has.
const SHAPES: usize = 3;

impl Width {
    /// The shape in use.
    fn shape(&self) -> usize {
        usize::from(self.state.load(Ordering::Relaxed) / 2)
    }

    /// A piece of `G`'s in shape `shape` with a full buffer came back: `took` its
    /// [`Self::longest`] and [`Self::product`].
    fn ran<G: SecGroup>(&self, shape: usize, took: [u64; 2]) {
        if took[0] == 0 {
            return;
        }
        let least = |best: &AtomicU64, x: u64| {
            let _ = best.compare_exchange(0, x, Ordering::Relaxed, Ordering::Relaxed);
            best.fetch_min(x, Ordering::Relaxed).min(x)
        };
        let longest = least(&self.longest[shape], took[0]) as u128;
        least(&self.product[shape], took[1]);
        let state = self.state.load(Ordering::Relaxed);
        let trial = state % 2 == 1;
        if shape != usize::from(state / 2) {
            return;
        }
        let (threads, phases) = G::SHAPES[shape];
        if trial {
            if self.trials.fetch_add(1, Ordering::Relaxed) + 1 >= TRIALS {
                let product = |at: usize| self.product[at].load(Ordering::Relaxed) as u128;
                let narrow = G::SHAPES[shape - 1].0;
                let faster =
                    product(shape) * (narrow as u128) < product(shape - 1) * threads as u128;
                let keep = faster && longest <= BUFFER_NANOS as u128;
                self.settled.fetch_or(!keep, Ordering::Relaxed);
                let next = if keep { shape } else { shape - 1 };
                self.state.store(2 * next as u8, Ordering::Relaxed);
            }
        } else if let Some(&(wide, cut)) = G::SHAPES.get(shape + 1) {
            // At this buffer's time a thread and a digit, which is the most a wider one
            // takes: a buffer's time grows slower than its threads until the device is full.
            let expect = longest * wide as u128 * phases as u128;
            let most = TRIAL_NANOS as u128 * threads as u128 * cut as u128;
            if expect <= most && !self.settled.load(Ordering::Relaxed) {
                self.trials.store(0, Ordering::Relaxed);
                self.state.store(2 * shape as u8 + 3, Ordering::Relaxed);
            }
        }
    }
}

/// Threads' dispatches a piece of the device's is, about, in whole command buffers: what a
/// worker submits at a time, and what a failed readback runs again.
const PIECE_THREADS: usize = 4 * BUFFER_THREADS;

/// Pieces a call has scratch for, on the device or in a readback: a worker with a piece to
/// send waits for a readback while there are this many.
const SCRATCHES: usize = WORKERS + 2;

/// Threads that each keep a piece on the device.
const WORKERS: usize = 2;

/// What a call keeps in locked memory past the CPU ladders' own, at most: [`SCRATCHES`]
/// pieces' scalars, splits and results (13.6 MB a piece of G1's 65,536 points at 208 bytes
/// each, the most of any shape), and the stacks and scratch of the threads that drive the
/// device, a spot check's ladders or a readback's chunk of residues ([`READ`]).
pub(super) const LOCKED_BYTES: usize = 64 << 20;

/// Megabytes of points a phase 1 contribution brings a call
/// ([`KeyScale::secret_megabytes`]): the device has nothing while one call's last readback
/// and the next one's first piece are the host's.
pub(super) const CALL_MEGABYTES: usize = 64;

/// The most that is one slab: 1 MB is 10,922 G1 points.
pub(super) const CALL_MEGABYTES_MAX: usize = SLAB / 10_923;

/// Attempts a piece gets when its readback fails the checks.
const ATTEMPTS: usize = 2;

/// Points a thread of a readback unpacks and normalises at a time, one inversion's worth
/// (`host::normalize`): 0.3 MB of G2's residues.
const READ: usize = 1024;

/// Mirrors `BlsSecParams` in ceremony_secret.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SecParams {
    n: u32,
    first: u32,
    from: i32,
    until: i32,
}
const _: () = assert!(core::mem::size_of::<SecParams>() == 16);

/// Mirrors `BlsSecConsts` in ceremony_secret.metal: [`CerConsts`] and the factor of
/// `psi^2` on `x`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SecConsts {
    beta: PackedFq,
    cx: PackedFq,
    cy: PackedFq2,
    psi2: PackedFq,
}
const _: () = assert!(core::mem::size_of::<SecConsts>() == 240);

// SAFETY: five packed field elements, all `u32` words, no padding (asserted above), and
// every bit pattern is a value.
unsafe impl crate::layout::Packed for SecConsts {}

impl SecConsts {
    fn new() -> Self {
        let c = CerConsts::new();
        // psi(1, 1) = (cx u, cy), so psi^2 (x, y) = (N(cx u) x, N(cy) y) = (cx^2 x, -y).
        let one = [RawFq2::ONE, RawFq2::ONE];
        let [x, y] =
            snarkrs_field::bls12_381::point::psi(snarkrs_field::bls12_381::point::psi(one));
        assert!(
            x.c1.is_zero() && y == RawFq2::ONE.neg(),
            "psi^2 is not (c x, -y)"
        );
        SecConsts {
            beta: c.beta,
            cx: c.cx,
            cy: c.cy,
            psi2: PackedFq::from_raw(&x.c0),
        }
    }
}

/// One group's side of the secret kernels.
pub(crate) trait SecGroup: CerGroup {
    /// A coordinate as the kernels write it.
    type Co: Copy + Default + Send + Sync + Reduced;
    fn co(c: &Self::Co) -> Self::F;
    /// [`CerGroup::SCALE_CPU_SHARE`] for the constant-time ladders on both sides, permille:
    /// what a call goes by until it has measured its own, and the variable fixes.
    const SECRET_CPU_SHARE: usize;
    const SECRET_SHARE_VAR: &'static str;
    /// The threads of a command buffer and the dispatches a ladder is cut into, from the
    /// shape every device gets to the ones for a device that runs them well ([`Width`]).
    /// [`BUFFER_THREADS`] first, G2's ladder in two so that a buffer stays near 20 ms (a
    /// thread's ladder is 14 ms on G1 and 32 on G2 on the M2 Max); then what fills the M2
    /// Max's GPU, G2's ladder in three so that its buffers are 21 ms, where two are 30.
    const SHAPES: &'static [(usize, usize)];
    const SECRET_PHASES_VAR: &'static str;
    const BUFFER_THREADS_VAR: &'static str;
}

/// The dispatches of a ladder in the first of [`SecGroup::SHAPES`], or their environment
/// override.
fn phases<G: SecGroup>() -> usize {
    env_parse::<usize>(G::SECRET_PHASES_VAR)
        .unwrap_or(G::SHAPES[0].1)
        .max(1)
}

impl SecGroup for g1::Config {
    type Co = PackedFq;
    fn co(c: &PackedFq) -> RawFq {
        c.to_raw()
    }
    const SECRET_CPU_SHARE: usize = 320;
    const SECRET_SHARE_VAR: &'static str = "G16_BLS_METAL_SECRET_CPU_SHARE_G1";
    // The last: 65,536 threads a buffer with the ladder in six, each of them 18 to 22 ms on
    // the M2 Max, where a product takes it 1.58 us for the 1.84 of 12,288 threads.
    const SHAPES: &'static [(usize, usize)] =
        &[(BUFFER_THREADS, 1), (FULL_THREADS, 1), (1 << 16, 6)];
    const SECRET_PHASES_VAR: &'static str = "G16_BLS_METAL_SECRET_PHASES_G1";
    const BUFFER_THREADS_VAR: &'static str = "G16_BLS_CER_SECRET_THREADS_G1";
}

impl SecGroup for g2::Config {
    type Co = PackedFq2;
    fn co(c: &PackedFq2) -> RawFq2 {
        c.to_raw()
    }
    const SECRET_CPU_SHARE: usize = 250;
    const SECRET_SHARE_VAR: &'static str = "G16_BLS_METAL_SECRET_CPU_SHARE_G2";
    // The last: 36,864 threads a buffer with the ladder in ten, 4.34 to 4.43 us a product
    // for 4.59. 40,960 threads take the M2 Max longer a product than 12,288, and a piece of
    // 49,152 (4.33) or 65,536 (4.22) is more than four of them may lock.
    const SHAPES: &'static [(usize, usize)] = &[
        (BUFFER_THREADS, 2),
        (FULL_THREADS, 3),
        (3 * FULL_THREADS, 10),
    ];
    const SECRET_PHASES_VAR: &'static str = "G16_BLS_METAL_SECRET_PHASES_G2";
    const BUFFER_THREADS_VAR: &'static str = "G16_BLS_CER_SECRET_THREADS_G2";
}

/// The secret library as one translation unit.
pub fn source(o: &Options) -> String {
    let mut s = emit::field(Dialect::Msl, o);
    for g in [EmitGroup::G1, EmitGroup::G2] {
        s.push_str(&emit::curve(Dialect::Msl, o, g));
        s.push_str(&complete::emit(Dialect::Msl, g));
    }
    format!("{s}\n{SECRET_MSL}\n{}\n", crate::kernels::SEAL_MSL)
}

/// The secret library's pipelines, its seal and the endomorphisms' constants.
pub(super) struct SecretKernels {
    seal: Seal,
    mul: [ComputePipelineState; 2],
    /// [`SecConsts`].
    consts: Buffer,
    /// Scratch between calls, a group's its own, zeroed: a contribution is tens of calls,
    /// and a piece's buffers are 9 MB to map and fault in.
    idle: [Mutex<Vec<Scratch>>; 2],
    /// Tables of ladders cut into several dispatches, a group's its own, and the points
    /// each has room for: one a piece on the device, [`WORKERS`] kept between pieces.
    tables: [Mutex<Vec<(Buffer, usize)>>; 2],
    width: [Width; 2],
}

/// What a secret key scale sent to the device: a function of the point count, the group,
/// the engine's knobs and, with the shares measured, how fast each side ran and how long
/// the device's buffers took, never of a scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecretDispatch {
    /// Points the CPU's constant-time ladders took.
    pub cpu_points: u64,
    /// Points the device took, a thread each.
    pub threads: u64,
    /// Submissions: the device's pieces, each one attempt unless a readback failed.
    pub slabs: u64,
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
        self.slabs += o.slabs;
        self.dispatches += o.dispatches;
        self.point_bytes += o.point_bytes;
        self.scalar_bytes += o.scalar_bytes;
        self.out_bytes += o.out_bytes;
        self.retried += o.retried;
    }
}

/// Wall time of a secret key scale's stages, nanoseconds summed over the calls of the
/// process: what `G16_BLS_METAL_PROFILE` prints a call of. Stages of the device side run
/// beside the CPU's share, so they do not add up to a call's time.
pub mod stage {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub const NAMES: [&str; 9] = [
        "powers",
        "cpu share",
        "pack",
        "split",
        "device",
        "unpack",
        "normalize",
        "on curve",
        "spot check",
    ];
    pub(super) const POWERS: usize = 0;
    pub(super) const CPU: usize = 1;
    pub(super) const PACK: usize = 2;
    pub(super) const SPLIT: usize = 3;
    pub(super) const DEVICE: usize = 4;
    pub(super) const UNPACK: usize = 5;
    pub(super) const NORMALIZE: usize = 6;
    pub(super) const CURVE: usize = 7;
    pub(super) const SPOT: usize = 8;

    static NS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

    /// `f`'s wall time added to stage `at`.
    pub(super) fn time<R>(at: usize, f: impl FnOnce() -> R) -> R {
        let t = std::time::Instant::now();
        let r = f();
        NS[at].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        r
    }

    /// The sums so far, in [`NAMES`]' order.
    pub fn totals() -> [u64; 9] {
        core::array::from_fn(|i| NS[i].load(Ordering::Relaxed))
    }
}

/// When each side of a call was last done with something, microseconds into the call,
/// and when the device was first given something: what `G16_BLS_METAL_PROFILE` prints
/// beside the call's time.
#[derive(Default)]
struct Ends {
    first: AtomicU64,
    cpu: AtomicU64,
    device: AtomicU64,
    read: AtomicU64,
}

/// The CPU's constant-time ladders over `points` for scalars the caller has, a batch a
/// task.
#[cfg(test)]
fn cpu<G: SecGroup>(points: &mut [Affine<G>], scalars: &[RawFr]) {
    points
        .par_chunks_mut(CPU_TASK)
        .zip(scalars.par_chunks(CPU_TASK))
        .for_each(|(p, k)| cpu_batch::<G>(p, k));
}

/// One batch of the CPU's constant-time ladders, on this thread.
fn cpu_batch<G: SecGroup>(points: &mut [Affine<G>], scalars: &[RawFr]) {
    let ks = secmem::Locked::from_fn(scalars.len(), |i| scalars[i].to_fr());
    G::with_state(|st| batch::scale_secret_in::<G>(st, points, &ks));
}

/// Points of a piece whose command buffers are `per` threads and whose ladders are `spans`
/// dispatches: the whole buffers nearest [`PIECE_THREADS`], one at least.
fn piece_threads(per: usize, spans: usize) -> usize {
    per * ((PIECE_THREADS + per * spans / 2) / (per * spans)).max(1)
}

/// The digits of each of `phases` dispatches of a ladder whose top digit is `top`, first
/// and last, the corrections digit -1: as even as they go, the longer ones last, the
/// first having the table to build.
fn spans(top: i32, phases: usize) -> Vec<(i32, i32)> {
    let rounds = top as usize + 2;
    let phases = phases.clamp(1, rounds);
    let mut from = top;
    (0..phases)
        .map(|j| {
            let len = rounds / phases + usize::from(j >= phases - rounds % phases);
            let span = (from, from - len as i32 + 1);
            from -= len as i32;
            span
        })
        .collect()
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
    fn scrub(&self) {
        crate::alloc::scrub(&self.ks);
        crate::alloc::scrub(&self.out);
    }
}

impl Drop for Scratch {
    /// Again, for the one a panic or an error path let go of unread.
    fn drop(&mut self) {
        self.scrub();
    }
}

impl BlsMetalCeremony {
    /// The secret library, compiled once; an error from a failed compile, every time.
    fn secret_kernels(&self) -> Result<&SecretKernels, ProveError> {
        self.secret
            .get_or_init(|| {
                let device = &self.device;
                let o = Options::from_env(Dialect::Msl);
                let library = mtl::library(device, &source(&o))
                    .map_err(|e| format!("MSL compile failed:\n{e}"))?;
                let pso = |name: &str| -> Result<ComputePipelineState, String> {
                    let f = mtl::function(&library, name).map_err(|e| format!("{name}: {e}"))?;
                    mtl::pipeline(device, &f).map_err(|e| format!("pipeline {name}: {e}"))
                };
                Ok(SecretKernels {
                    seal: Seal::new(device, &library).map_err(|e| e.to_string())?,
                    mul: [pso("bls_sec_mul_g1")?, pso("bls_sec_mul_g2")?],
                    consts: crate::enc::buffer(device, &[SecConsts::new()])
                        .map_err(|e| e.to_string())?,
                    idle: Default::default(),
                    tables: Default::default(),
                    width: Default::default(),
                })
            })
            .as_ref()
            .map_err(|e| bad(e.clone()))
    }

    /// `P_i *= first * inc^i` in place, affine, `first` and `inc` a contribution's secret
    /// scalars. Every point must be in the prime-order subgroup.
    pub(crate) fn apply_secret_key<G: SecGroup>(
        &self,
        points: &mut [Affine<G>],
        first: Fr,
        inc: Fr,
    ) -> Result<SecretDispatch, ProveError> {
        let share = Share::of(G::SECRET_SHARE_VAR, G::SECRET_CPU_SHARE);
        self.apply_secret_key_with(points, first, inc, share)
    }

    /// [`Self::apply_secret_key`] with the two sides' shares as `share` says.
    pub(crate) fn apply_secret_key_with<G: SecGroup>(
        &self,
        points: &mut [Affine<G>],
        first: Fr,
        inc: Fr,
        share: Share,
    ) -> Result<SecretDispatch, ProveError> {
        let mut work = SecretDispatch::default();
        if points.len() < self.min_points {
            scale_secret(points, first, inc);
            work.cpu_points = points.len() as u64;
            return Ok(work);
        }
        let (t0, before) = (std::time::Instant::now(), stage::totals());
        let ends = Ends::default();
        let n = points.len();
        for (s, slab) in points.chunks_mut(SLAB).enumerate() {
            let key = (&first, &inc, s * SLAB);
            work.add(&self.secret_shared::<G>(slab, key, share, (t0, &ends))?);
        }
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            let after = stage::totals();
            let mut line = format!(
                "[bls-metal ceremony] secret key scale of {n} points of {} bytes, {} on the cpu \
                 and {} pieces on the device, in {:.1} ms (the device's first piece at {:.1}, \
                 the cpu's last batch at {:.1}, the device's last buffer at {:.1}, the last \
                 readback at {:.1}); thread ms:",
                core::mem::size_of::<G::Aff>(),
                work.cpu_points,
                work.slabs,
                t0.elapsed().as_secs_f64() * 1e3,
                ends.first.load(Ordering::Relaxed) as f64 / 1e3,
                ends.cpu.load(Ordering::Relaxed) as f64 / 1e3,
                ends.device.load(Ordering::Relaxed) as f64 / 1e3,
                ends.read.load(Ordering::Relaxed) as f64 / 1e3,
            );
            for (i, name) in stage::NAMES.iter().enumerate() {
                line.push_str(&format!(
                    " {name} {:.1}",
                    (after[i] - before[i]) as f64 / 1e6
                ));
            }
            eprintln!("{line}");
        }
        Ok(work)
    }

    /// One slab between the CPU's ladders, on the pool, and the device's: [`WORKERS`]
    /// threads of a pool on locked stacks that each take a piece, pack it, submit it and wait, so
    /// the device has one's piece to run while the other packs, and leave its readback to
    /// the pool's other threads. Point `i` of the slab is multiplied by `first * inc^(from +
    /// i)`, and each side makes the powers of what it takes: a call's worth at once is 3 ms
    /// before either side has anything, and locked pages by the call's size.
    fn secret_shared<G: SecGroup>(
        &self,
        slab: &mut [Affine<G>],
        (first, inc, from): (&Fr, &Fr, usize),
        share: Share,
        (t0, ends): (std::time::Instant, &Ends),
    ) -> Result<SecretDispatch, ProveError> {
        let now = || t0.elapsed().as_micros() as u64;
        let began = now();
        let (per, phases, shape) = self.secret_shape::<G>(share);
        let spans = spans(host::part_digits::<G>() as i32 - 1, phases);
        let piece = piece_threads(per, spans.len());
        let cap = piece.min(slab.len());
        let threads = rayon::current_num_threads();
        let workers = env_parse::<usize>("G16_BLS_METAL_SECRET_WORKERS")
            .unwrap_or(WORKERS)
            .max(1);
        let queue = Queue::new(slab, share, (per, piece), (CPU_MIN, CPU_TASK), threads);
        let queue = Mutex::new(queue.grained(FULL_THREADS).joined(workers));
        let sent = Mutex::new(SecretDispatch::default());
        let failed: Mutex<Option<ProveError>> = Mutex::new(None);
        let fail = |e: ProveError| {
            failed.lock().expect("no panic").get_or_insert(e);
        };
        // Scratch between pieces, a worker's next one once a readback is through it, and
        // how many there are, here or with a piece.
        let free: Mutex<(Vec<Scratch>, usize)> = Mutex::new((Vec::new(), 0));
        // Not `secret_kernels`: the first call's compile is the workers', beside the CPU.
        if let Some(Ok(k)) = self.secret.get() {
            // The other group's would be locked beside this one's.
            k.idle[1 - G::INDEX].lock().expect("no panic").clear();
            k.tables[1 - G::INDEX].lock().expect("no panic").clear();
            let mut idle = k.idle[G::INDEX].lock().expect("no panic");
            idle.retain(|s| s.cap >= cap);
            idle.truncate(SCRATCHES);
            let mut free = free.lock().expect("no panic");
            free.0.append(&mut idle);
            free.1 = free.0.len();
        }
        // A worker's scratch: a free one, a new one while there are fewer than
        // `SCRATCHES`, or the next a readback gives back, on this thread if no other has
        // taken it.
        let scratch = || loop {
            let mut held = free.lock().expect("no panic");
            if let Some(s) = held.0.pop() {
                return Ok(s);
            }
            if held.1 < SCRATCHES {
                held.1 += 1;
                drop(held);
                let made = self.secret_scratch::<G>(cap);
                if made.is_err() {
                    free.lock().expect("no panic").1 -= 1;
                }
                return made;
            }
            drop(held);
            if rayon::yield_now() != Some(rayon::Yield::Executed) {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        };
        let spans = &spans[..];

        let on_cpu = || {
            (0..threads).into_par_iter().for_each(|_| {
                let mut ks = secmem::Locked::new();
                while failed.lock().expect("no panic").is_none() {
                    let got = queue.lock().expect("no panic").front();
                    let Some((at, batch)) = got else { break };
                    let took = now();
                    stage::time(stage::CPU, || {
                        let _dit = Dit::on();
                        let mut t = fr_mul(first, &fr_pow(inc, &[(from + at) as u64]));
                        ks.refill((0..batch.len()).map(|_| {
                            let k = t;
                            t = fr_mul(&t, inc);
                            k
                        }));
                        G::with_state(|st| batch::scale_secret_in::<G>(st, batch, &ks));
                    });
                    let took = now() - took;
                    (queue.lock().expect("no panic")).cpu_finished(batch.len(), took);
                    ends.cpu.fetch_max(now(), Ordering::Relaxed);
                }
            });
        };
        // Not `self.host`: its threads outlive the contribution, and what these leave on
        // their stacks must not.
        let host = secmem::pool("bls-metal-secret", self.host.current_num_threads())
            .map_err(|e| bad(format!("host thread pool: {e}")))?;
        let on_device = || {
            host.scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|scope| {
                        while failed.lock().expect("no panic").is_none() {
                            let got = queue.lock().expect("no panic").back();
                            let Some((at, tail)) = got else { break };
                            let n = tail.len();
                            let made = self.secret_kernels().and_then(|k| Ok((k, scratch()?)));
                            let (k, s) = match made {
                                Ok(m) => m,
                                Err(e) => return fail(e),
                            };
                            let ks = stage::time(stage::POWERS, || {
                                host::powers(*first, *inc, from + at, n)
                            });
                            stage::time(stage::PACK, || fill(&s.pts, tail, G::pack_affine));
                            stage::time(stage::SPLIT, || fill(&s.ks, &ks, host::split_words::<G>));
                            let _ = ends.first.compare_exchange(
                                0,
                                now().max(1),
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            );
                            let took = [AtomicU64::new(0), AtomicU64::new(0)];
                            let ran = stage::time(stage::DEVICE, || {
                                self.secret_submit::<G>(k, &s, n, per, spans, &took)
                            });
                            if let Some(shape) = shape {
                                k.width[G::INDEX].ran::<G>(shape, took.map(AtomicU64::into_inner));
                            }
                            (queue.lock().expect("no panic")).dev_finished(n, now() - began);
                            ends.device.fetch_max(now(), Ordering::Relaxed);
                            let (free, sent, fail) = (&free, &sent, &fail);
                            // The closure goes to the heap whole. A `Result` with room for an
                            // error it does not hold takes along whatever this stack had there,
                            // which has been the key; a pointer has no such room.
                            let ran = ran.map_err(Box::new);
                            scope.spawn(move |_| {
                                let ran = ran.map_err(|e| *e);
                                match self.secret_read::<G>(k, &s, ran, tail, &ks, per, spans) {
                                    Ok(work) => sent.lock().expect("no panic").add(&work),
                                    Err(e) => fail(e),
                                }
                                drop(ks);
                                s.scrub();
                                free.lock().expect("no panic").0.push(s);
                                ends.read.fetch_max(now(), Ordering::Relaxed);
                            });
                        }
                    });
                }
            })
        };
        rayon::join(on_cpu, on_device);
        if let Some(Ok(k)) = self.secret.get() {
            let mut idle = k.idle[G::INDEX].lock().expect("no panic");
            idle.append(&mut free.into_inner().expect("no panic").0);
        }
        if let Some(e) = failed.into_inner().expect("no panic") {
            return Err(e);
        }
        let q = queue.into_inner().expect("no panic");
        let mut work = sent.into_inner().expect("no panic");
        work.cpu_points = q.cpu_done as u64;
        debug_assert!(q.rest.is_empty() && q.dev_flight == 0 && q.cpu_flight == 0);
        debug_assert!(q.cpu_live == 0 && q.dev_live == 0);
        Ok(work)
    }

    /// The threads of a command buffer of a call's, the dispatches of its ladders, and
    /// which of [`SecGroup::SHAPES`] that is where the device's clock chose ([`Width`]). The
    /// environment's fix them, and so does a call whose shares are fixed, which sends what
    /// its point count says.
    fn secret_shape<G: SecGroup>(&self, share: Share) -> (usize, usize, Option<usize>) {
        let fixed = (
            fixed_threads::<G>(),
            env_parse::<usize>(G::SECRET_PHASES_VAR),
        );
        if fixed != (None, None) || matches!(share, Share::Fixed(_)) {
            return (fixed.0.unwrap_or(BUFFER_THREADS), phases::<G>(), None);
        }
        let shape = match self.secret.get() {
            Some(Ok(k)) => k.width[G::INDEX].shape(),
            _ => 0,
        };
        let (per, phases) = G::SHAPES[shape];
        (per, phases, Some(shape))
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
            ks: locked(core::mem::size_of::<[u32; 8]>())?,
            out: locked(core::mem::size_of::<[G::Co; 3]>())?,
            cap: n,
        })
    }

    /// Room for the tables of a piece of `n` points: one of [`SecretKernels::tables`] or a
    /// new one. The odd multiples of the points, which no scalar reaches, so neither locked
    /// nor zeroed.
    fn secret_table<G: SecGroup>(&self, k: &SecretKernels, n: usize) -> Result<Buffer, ProveError> {
        let mut free = k.tables[G::INDEX].lock().expect("no panic");
        free.retain(|t| t.1 >= n);
        if let Some((table, _)) = free.pop() {
            return Ok(table);
        }
        drop(free);
        let size = core::mem::size_of::<[[G::Co; 3]; 8]>();
        crate::alloc::shared(&self.device, crate::alloc::bytes(&[n.max(1), size])?)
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
        let spans = spans(host::part_digits::<G>() as i32 - 1, phases::<G>());
        let mut got = points.to_vec();
        self.host
            .install(|| {
                fill(&s.pts, points, G::pack_affine);
                fill(&s.ks, scalars, host::split_words::<G>);
                let ran =
                    self.secret_submit::<G>(k, &s, points.len(), per, &spans, &Default::default());
                let read = self.secret_read::<G>(k, &s, ran, &mut got, scalars, per, &spans);
                s.scrub();
                read
            })
            .map(|work| (got, work))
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
    ) -> Result<SecretDispatch, ProveError> {
        let n = points.len();
        let mut work = SecretDispatch {
            threads: n as u64,
            slabs: 1,
            dispatches: (n.div_ceil(per) * spans.len()) as u64,
            point_bytes: (n * core::mem::size_of::<G::Aff>()) as u64,
            scalar_bytes: (n * core::mem::size_of::<[u32; 8]>()) as u64,
            out_bytes: (n * core::mem::size_of::<[G::Co; 3]>()) as u64,
            ..SecretDispatch::default()
        };
        let mut attempt = 0;
        loop {
            let read = ran
                .map_err(Refused::Broken)
                .and_then(|()| self.secret_checked::<G>(&s.out, points, scalars));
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
            ran = stage::time(stage::DEVICE, || {
                self.secret_submit::<G>(k, s, n, per, spans, &Default::default())
            });
        }
    }

    /// One sealed submission of the piece, re-run whole when a command buffer is killed:
    /// every thread's digits of `spans[0]`, a command buffer `per` threads, then every
    /// thread's of the next. A buffer after the first span reads the accumulators the
    /// buffers before it left in `out` and the tables the first span's left in a buffer of
    /// [`Self::secret_table`], which the queue ran first, and a re-run starts again from the
    /// first span, which reads neither. `took` gets what [`Width::ran`] takes, of the
    /// buffers of `per` threads, when the piece has one that full.
    fn secret_submit<G: SecGroup>(
        &self,
        k: &SecretKernels,
        s: &Scratch,
        n: usize,
        per: usize,
        spans: &[(i32, i32)],
        took: &[AtomicU64; 2],
    ) -> Result<(), ProveError> {
        // A ladder in one dispatch touches no table and has the points bound in its place.
        let table = match spans.len() {
            1 => None,
            _ => Some(self.secret_table::<G>(k, s.cap)?),
        };
        let tab = table.as_ref().unwrap_or(&s.pts);
        let ran = autoreleasepool(|_| {
            crate::cb::with_retry(&self.queue, |queue| {
                let mut sub = Submit::new(queue, &k.seal);
                for &(from, until) in spans {
                    let mut first = 0;
                    while first < n {
                        let len = per.min(n - first);
                        let enc = sub.enc("bls ceremony secret products");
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
                        mtl::set_buffer(&enc, 5, tab, 0);
                        crate::enc::dispatch_1d(&enc, &k.mul[G::INDEX], len, 64);
                        sub.cut();
                        first += len;
                    }
                }
                let times = sub.finish_timed()?;
                let (buffers, full) = (n.div_ceil(per), n / per);
                let span = |j: usize| {
                    let of = &times[j * buffers..j * buffers + full];
                    of.iter().copied().fold(f64::MAX, f64::min)
                };
                if full > 0 {
                    let longest = (0..spans.len()).map(span).fold(0.0, f64::max);
                    let product: f64 = (0..spans.len()).map(span).sum();
                    took[0].store((longest * 1e9) as u64, Ordering::Relaxed);
                    took[1].store((product * 1e9) as u64, Ordering::Relaxed);
                }
                Ok(())
            })
        });
        if let Some(table) = table {
            let mut free = k.tables[G::INDEX].lock().expect("no panic");
            if free.len() < WORKERS {
                free.push((table, s.cap));
            }
        }
        ran
    }

    /// The piece's results as affines: every coordinate a reduced residue, every point on
    /// the curve, none the identity but where its point is or its scalar is zero, and those
    /// of [`snarkrs_msm::check::sample`] the CPU ladder's.
    fn secret_checked<G: SecGroup>(
        &self,
        out: &Buffer,
        points: &[Affine<G>],
        scalars: &[RawFr],
    ) -> Result<Vec<Affine<G>>, Refused<ProveError>> {
        let broken = |what| Err(Refused::Broken(wrong(what)));
        let n = points.len();
        crate::cb::stored(out);
        let size = core::mem::size_of::<[G::Co; 3]>();
        crate::cb::stored_zero(out, size, size);
        crate::cb::stored_other(out, size);
        // SAFETY: `n` points written by the completed submission, three coordinates each.
        let got =
            unsafe { core::slice::from_raw_parts(out.contents().as_ptr() as *const [G::Co; 3], n) };
        // A chunk at a time, so that what is locked of the residues is a thread's chunk and
        // not the piece once more.
        let mut affine = vec![Affine::<G>::identity(); n];
        let reduced = got
            .par_chunks(READ)
            .zip(affine.par_chunks_mut(READ))
            .map_init(
                || secmem::Locked::<[G::F; 3]>::zeroed(READ),
                |raw, (got, affine)| {
                    let raw = &mut raw[..got.len()];
                    let reduced = stage::time(stage::UNPACK, || {
                        got.iter().zip(raw.iter_mut()).all(|(p, r)| {
                            let reduced = p.iter().all(Reduced::reduced);
                            if reduced {
                                *r = p.map(|c| G::co(&c));
                            }
                            reduced
                        })
                    });
                    if reduced {
                        stage::time(stage::NORMALIZE, || {
                            affine.copy_from_slice(&host::normalize::<G>(raw))
                        });
                    }
                    reduced
                },
            )
            .reduce(|| true, |a, b| a & b);
        if !reduced {
            return broken("a coordinate is not a reduced residue");
        }
        if !stage::time(stage::CURVE, || {
            affine.par_iter().all(|a| a.is_zero() || a.is_on_curve())
        }) {
            return broken("a point is off the curve");
        }
        let lost = affine
            .iter()
            .zip(points)
            .zip(scalars)
            .fold(false, |l, ((a, p), k)| {
                l | snarkrs_msm::check::lost(a.is_zero(), p.is_zero(), &k.0)
            });
        if lost {
            return broken("a product of a point and a nonzero scalar is the identity");
        }
        let at = snarkrs_msm::check::sample(n);
        let mut want: Vec<Affine<G>> = at.iter().map(|&i| points[i]).collect();
        let pick = secmem::Locked::from_fn(at.len(), |i| scalars[at[i]]);
        stage::time(stage::SPOT, || cpu_batch::<G>(&mut want, &pick));
        if at.iter().zip(&want).any(|(&i, w)| affine[i] != *w) {
            return Err(Refused::Wrong(wrong("a product is not the CPU ladder's")));
        }
        Ok(affine)
    }
}

/// A readback that failed its checks.
fn wrong(what: &str) -> ProveError {
    ProveError::device(
        NAME,
        snarkrs_groth16::FaultKind::BadReadback,
        format!("secret key scale readback: {what}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::short_weierstrass::Projective;
    use ark_ec::{CurveGroup, PrimeGroup};
    use snarkrs_field::bls12_381::point::GLV_LAMBDA;

    /// |z|, the base of G2's split.
    const Z: u64 = 0xd201_0000_0001_0000;

    fn engine() -> Option<BlsMetalCeremony> {
        let Some(device) = mtl::system_default() else {
            eprintln!("skipping: no Metal device");
            return None;
        };
        Some(BlsMetalCeremony::with_device(device).unwrap())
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
        let l = Fr::from(GLV_LAMBDA);
        let z = Fr::from(Z);
        let mut x = 99u64;
        let top = Fr::from(u128::MAX >> 2) + Fr::from(u128::MAX >> 2) * l;
        let top_z = (0..4).fold(Fr::from(0u64), |a, _| a * z + Fr::from(u64::MAX >> 1));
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
                        let t = if i % 2 == 0 { top } else { top_z };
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
                        2 => l + Fr::one(),
                        3 => z,
                        4 => z * z * z,
                        5 => z * z - Fr::one(),
                        6 => Fr::from(2u64),
                        7 => -l,
                        8 => Fr::from(0u64),
                        9 => Fr::one(),
                        10 => -l - Fr::one(),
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

    /// The device's products for scalars the caller picks, a slab's worth of plumbing.
    fn device<P: SecGroup>(
        e: &BlsMetalCeremony,
        pts: &[Affine<P>],
        ks: &[Fr],
    ) -> (Vec<Affine<P>>, SecretDispatch) {
        let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
        e.secret_products::<P>(pts, &raw).unwrap()
    }

    fn case<P: SecGroup>(e: &BlsMetalCeremony, n: usize)
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let pts = points::<P>(n);
        let mut sent = Vec::new();
        for (name, ks) in families(n) {
            let (got, work) = device::<P>(e, &pts, &ks);
            // The CPU's constant-time ladder, bit for bit, and ark's double-and-add.
            let mut cpu_got = pts.clone();
            cpu::<P>(
                &mut cpu_got,
                &ks.iter().map(RawFr::from_fr).collect::<Vec<_>>(),
            );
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
        assert_eq!(w.scalar_bytes, 32 * n as u64);
        assert_eq!(w.out_bytes, (3 * core::mem::size_of::<P::Co>() * n) as u64);
        assert_eq!(w.point_bytes, (core::mem::size_of::<P::Aff>() * n) as u64);
    }

    #[test]
    fn secret_products_are_the_cpu_ladders_g1() {
        let Some(e) = engine() else { return };
        for n in [1, 2, 65, 3000, BUFFER_THREADS + 77] {
            case::<g1::Config>(&e, n);
        }
    }

    #[test]
    fn secret_products_are_the_cpu_ladders_g2() {
        let Some(e) = engine() else { return };
        for n in [1, 3, 700, BUFFER_THREADS / 2 + 5] {
            case::<g2::Config>(&e, n);
        }
    }

    /// A store the device reported and did not make is caught by the readback and the
    /// piece run once more: a wrong byte, or a product left as zeroed scratch where no
    /// spot check reads.
    #[test]
    fn a_wrong_store_is_run_again() {
        use crate::cb::inject::{self, Fault};
        let Some(e) = engine() else { return };
        let n = BUFFER_THREADS + 9;
        let pts = points::<g1::Config>(n);
        let ks = &families(n)[2].1;
        // The injector is per thread and the piece runs on the host pool: from inside it
        // the piece runs on the thread that armed.
        e.host.install(|| {
            inject::arm(None);
            let (want, _) = device::<g1::Config>(&e, &pts, ks);
            for fault in [Fault::WrongStore, Fault::ZeroStore] {
                inject::arm_with(Some((0, fault)), false);
                let (got, work) = device::<g1::Config>(&e, &pts, ks);
                assert!(inject::fired(), "{fault:?} never fired");
                assert_eq!(got, want, "{fault:?}");
                assert_eq!(work.retried, 1, "{fault:?}");
            }
            // Wrong products that are points of the curve are not run again: the sample
            // refuses the piece.
            inject::arm_with(Some((0, Fault::OtherProduct)), false);
            let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
            let refused = e.secret_products::<g1::Config>(&pts, &raw).unwrap_err();
            assert!(inject::fired(), "the wrong products never fired");
            assert!(
                refused.to_string().contains("not the CPU ladder's"),
                "{refused}"
            );
            inject::arm(None);
        });
    }

    /// A ladder in the widest shape's dispatches, any of them lost or cut short, beside a
    /// table that another piece's points left: run again from the first, which builds its own.
    fn replay_cut<P: SecGroup>(e: &BlsMetalCeremony)
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        use crate::cb::inject::{self, Fault, Rest};
        let (n, per) = (150, 64);
        let phases = P::SHAPES.last().unwrap().1;
        let spans = spans(host::part_digits::<P>() as i32 - 1, phases);
        let all = points::<P>(2 * n);
        let (others, pts) = all.split_at(n);
        let raw: Vec<RawFr> = families(n)[2].1.iter().map(RawFr::from_fr).collect();
        let k = e.secret_kernels().unwrap();
        let s = e.secret_scratch::<P>(n).unwrap();
        let run = |points: &[Affine<P>]| {
            // Zeroed, or a lost dispatch would read what the run before it stored.
            s.scrub();
            fill(&s.pts, points, P::pack_affine);
            fill(&s.ks, &raw, host::split_words::<P>);
            e.secret_submit::<P>(k, &s, n, per, &spans, &Default::default())?;
            e.secret_checked::<P>(&s.out, points, &raw)
                .map_err(|r| match r {
                    Refused::Broken(e) | Refused::Wrong(e) => e,
                })
        };
        let bytes = n * core::mem::size_of::<[[P::Co; 3]; 8]>();
        // SAFETY: a table of `n` points, which nothing on the device reads by now.
        let table = |t: &Buffer| unsafe {
            core::slice::from_raw_parts_mut(t.contents().as_ptr() as *mut u8, bytes)
        };
        run(others).unwrap();
        let left = table(&k.tables[P::INDEX].lock().unwrap()[0].0).to_vec();
        let mut want = pts.to_vec();
        cpu::<P>(&mut want, &raw);
        let faulted = |what: &str| {
            {
                let free = k.tables[P::INDEX].lock().unwrap();
                assert_eq!(free.len(), 1);
                table(&free[0].0).copy_from_slice(&left);
            }
            assert_eq!(run(pts).unwrap(), want, "{what}");
        };
        inject::arm(None);
        faulted("no fault");
        let (waits, launches) = (inject::calls(), inject::dispatches());
        assert_eq!(launches as usize, n.div_ceil(per) * phases);
        for fault in [Fault::Status, Fault::Stale] {
            for at in 0..waits {
                inject::arm_with(Some((at, fault)), false);
                faulted(&format!("wait {at}, {fault:?}"));
                assert!(inject::fired(), "wait {at}, {fault:?}");
            }
        }
        for rest in [Rest::Buffer, Rest::Attempt] {
            for at in 0..launches {
                inject::arm_cut(at, rest);
                faulted(&format!("dispatch {at}, {rest:?}"));
                assert!(inject::fired(), "dispatch {at}, {rest:?}");
            }
        }
        inject::arm(None);
        s.scrub();
    }

    #[test]
    fn a_cut_ladder_is_run_again_from_its_first_dispatch() {
        use crate::cb::inject;
        let Some(e) = engine() else { return };
        // On the thread that armed, as above.
        e.host.install(|| {
            inject::quick_retries(true);
            replay_cut::<g1::Config>(&e);
            replay_cut::<g2::Config>(&e);
            inject::quick_retries(false);
        });
    }

    /// The whole seam, both sides and their pieces included, against the CPU engine's
    /// secret path: with the shares measured, where the two sides' clocks cut the points,
    /// and fixed, where two unlike keys make the same dispatch.
    #[test]
    fn apply_secret_key_matches_the_cpu() {
        let Some(e) = engine() else { return };
        let keys = [
            (Fr::from(5u64), Fr::from(1234567u64).inverse().unwrap()),
            (-Fr::from(1u64), Fr::from(GLV_LAMBDA)),
            (Fr::from(1u64), Fr::from(1u64)),
        ];
        let (n1, n2) = (5 * BUFFER_THREADS + 3000, BUFFER_THREADS + 600);
        let mut sent = Vec::new();
        for (first, inc) in keys {
            for fixed in [None, Some(300)] {
                let share = |first| fixed.map_or(Share::Measured(first), Share::Fixed);
                let mut a = points::<g1::Config>(n1);
                let mut b = a.clone();
                let share1 = share(<g1::Config as SecGroup>::SECRET_CPU_SHARE);
                let w1 = e.apply_secret_key_with(&mut a, first, inc, share1).unwrap();
                scale_secret(&mut b, first, inc);
                assert_eq!(a, b);
                assert_eq!(w1.cpu_points + w1.threads, n1 as u64);
                let mut a = points::<g2::Config>(n2);
                let mut b = a.clone();
                let share2 = share(<g2::Config as SecGroup>::SECRET_CPU_SHARE);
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
        // Under the crossover the CPU's ladders take it all.
        let mut a = points::<g1::Config>(100);
        let mut b = a.clone();
        let w = e.apply_secret_key(&mut a, keys[0].0, keys[0].1).unwrap();
        scale_secret(&mut b, keys[0].0, keys[0].1);
        assert_eq!(a, b);
        assert_eq!((w.cpu_points, w.threads), (100, 0));
    }

    /// A device is tried on the next shape once a buffer of the one it has says its
    /// buffers would be short, and keeps it when they came back short and took it less a
    /// product.
    #[test]
    fn width_follows_the_devices_clock() {
        let ms = |a: f64, b: f64| [(a * 1e6) as u64, (b * 1e6) as u64];
        let state = |w: &Width| w.state.load(Ordering::Relaxed);
        // The shapes' times in turn, each run until the rule has moved on from it or for
        // one piece more than a trial.
        let tried = |g2: bool, took: &[[u64; 2]]| {
            let w = Width::default();
            for (shape, &took) in took.iter().enumerate() {
                for _ in 0..=TRIALS {
                    if w.shape() == shape {
                        match g2 {
                            true => w.ran::<g2::Config>(shape, took),
                            false => w.ran::<g1::Config>(shape, took),
                        }
                    }
                }
            }
            state(&w)
        };
        // The M2 Max, whose first buffer of a call is slow and tries nothing.
        let w = Width::default();
        w.ran::<g1::Config>(0, ms(27.0, 27.0));
        w.ran::<g1::Config>(0, [0, 0]);
        assert_eq!(state(&w), 0);
        w.ran::<g1::Config>(0, ms(18.4, 18.4));
        assert_eq!(state(&w), 3);
        w.ran::<g1::Config>(1, ms(32.9, 32.9));
        for _ in 1..TRIALS {
            assert_eq!(state(&w), 3);
            w.ran::<g1::Config>(1, ms(21.7, 21.7));
        }
        assert_eq!(state(&w), 2);
        // A piece of the shape before coming back late moves nothing.
        w.ran::<g1::Config>(0, ms(18.4, 18.4));
        assert_eq!(state(&w), 2);
        w.ran::<g1::Config>(1, ms(40.0, 40.0));
        assert_eq!(state(&w), 5);
        for _ in 0..TRIALS {
            assert_eq!(state(&w), 5);
            w.ran::<g1::Config>(2, ms(21.5, 104.0));
        }
        assert_eq!((state(&w), w.shape()), (4, 2));
        w.ran::<g1::Config>(2, ms(45.0, 200.0));
        assert_eq!(state(&w), 4);
        let m2 = [ms(18.4, 18.4), ms(21.7, 21.7)];
        assert_eq!(tried(false, &[m2[0], m2[1], ms(21.5, 104.0)]), 4);
        assert_eq!(tried(false, &[m2[0], m2[1]]), 5);
        let g2 = [ms(24.5, 49.0), ms(21.0, 63.0)];
        assert_eq!(tried(true, &[g2[0], g2[1], ms(20.0, 160.0)]), 4);
        assert_eq!(tried(true, &[g2[0], g2[1], ms(20.0, 190.0)]), 2);
        // A device too slow to try, one the wide buffers do not fit, and one they are too
        // long on.
        assert_eq!(tried(false, &[ms(30.0, 30.0), ms(1.0, 1.0)]), 0);
        assert_eq!(tried(false, &[ms(18.4, 18.4), ms(28.0, 28.0)]), 0);
        assert_eq!(tried(false, &[ms(23.0, 23.0), ms(31.0, 31.0)]), 0);
        assert_eq!(tried(true, &[ms(24.5, 49.0), ms(24.6, 73.8)]), 0);
        // One that keeps the wide buffers and is slower a product on the widest, or too
        // long, and stays there.
        assert_eq!(tried(false, &[m2[0], m2[1], ms(24.0, 120.0)]), 2);
        assert_eq!(tried(false, &[m2[0], m2[1], ms(31.0, 100.0)]), 2);
        // Once a shape is dropped nothing is tried again.
        let w = Width::default();
        w.ran::<g1::Config>(0, ms(18.4, 18.4));
        for _ in 0..TRIALS {
            w.ran::<g1::Config>(1, ms(28.0, 28.0));
        }
        w.ran::<g1::Config>(0, ms(18.0, 18.0));
        assert_eq!(state(&w), 0);
    }

    /// A piece is about four narrow buffers' thread-dispatches in every shape, and the
    /// most a call holds of them is within what the engine says it locks.
    #[test]
    fn pieces_fit_the_locked_bytes() {
        assert_eq!(piece_threads(BUFFER_THREADS, 1), 4 * BUFFER_THREADS);
        assert_eq!(piece_threads(BUFFER_THREADS, 2), 2 * BUFFER_THREADS);
        assert_eq!(piece_threads(3 << 12, 1), 9 << 12);
        assert_eq!(piece_threads(3 << 12, 3), 3 << 12);
        assert_eq!(piece_threads(1 << 16, 6), 1 << 16);
        assert_eq!(piece_threads(9 << 12, 10), 9 << 12);
        assert_eq!(piece_threads(1 << 20, 2), 1 << 20);
        // A point's scalar and its split, and its result as the device left it.
        fn bytes<G: SecGroup>() -> usize {
            let point = 2 * 32 + core::mem::size_of::<[G::Co; 3]>();
            let shapes = G::SHAPES.iter();
            point
                * shapes
                    .map(|&(per, cut)| piece_threads(per, cut))
                    .max()
                    .unwrap()
        }
        let pieces = SCRATCHES * bytes::<g1::Config>().max(bytes::<g2::Config>());
        // The host's threads: their stacks and a spot check's ladders, which a readback's
        // chunk and its inversion's products are within.
        assert!(READ * (core::mem::size_of::<[RawFq2; 3]>() + 48) <= 704 << 10);
        let threads = HOST_THREADS * (secmem::STACK + (704 << 10));
        assert!(pieces + threads <= LOCKED_BYTES, "{pieces} and {threads}");
    }

    #[test]
    fn spans_cover_every_digit_once() {
        assert_eq!(spans(32, 1), [(32, -1)]);
        assert_eq!(spans(16, 2), [(16, 8), (7, -1)]);
        assert_eq!(spans(16, 4), [(16, 13), (12, 9), (8, 4), (3, -1)]);
        assert_eq!(
            spans(32, 6),
            [(32, 28), (27, 23), (22, 17), (16, 11), (10, 5), (4, -1)]
        );
        assert_eq!(spans(1, 9), [(1, 1), (0, 0), (-1, -1)]);
        assert_eq!(spans(16, 0), [(16, -1)]);
    }

    /// The queue hands every point out once, the CPU's from the front and the device's
    /// from the back, in whole command buffers but for a slab's last points, or in whole
    /// multiples of what fills the device where a buffer is wider, whatever the order its
    /// threads come and go in, and whichever side is left takes the rest.
    #[test]
    fn queue_hands_every_point_out_once() {
        const G1_SHARE: usize = <g1::Config as SecGroup>::SECRET_CPU_SHARE;
        let (narrow, broad) = (BUFFER_THREADS, 1 << 16);
        for (per, n, share, cpus, devs) in [
            (broad, 12 * broad + 777, Share::Measured(G1_SHARE), 12, 2),
            (broad, 3 * broad / 2, Share::Measured(G1_SHARE), 3, 2),
            (broad, 2 * broad + 5, Share::Fixed(200), 3, 2),
            (
                narrow,
                5 * BUFFER_THREADS + 777,
                Share::Measured(G1_SHARE),
                3,
                2,
            ),
            (narrow, 5 * BUFFER_THREADS + 777, Share::Fixed(200), 3, 2),
            (
                narrow,
                20 * BUFFER_THREADS + 1,
                Share::Measured(G1_SHARE),
                12,
                2,
            ),
            (narrow, BUFFER_THREADS / 2, Share::Measured(G1_SHARE), 3, 2),
            (narrow, 700, Share::Measured(G1_SHARE), 3, 2),
            (narrow, 700, Share::Fixed(0), 3, 2),
            (narrow, 700, Share::Fixed(1000), 3, 2),
            (narrow, 3 * BUFFER_THREADS, Share::Measured(G1_SHARE), 0, 2),
            (narrow, 3 * BUFFER_THREADS, Share::Measured(G1_SHARE), 3, 0),
        ] {
            let piece = (4 * BUFFER_THREADS).max(per);
            let grain = per.min(FULL_THREADS);
            let mut slab = vec![G1Affine::identity(); n];
            let q = Queue::new(&mut slab, share, (per, piece), (CPU_MIN, CPU_TASK), cpus);
            let mut q = q.grained(FULL_THREADS).joined(devs);
            let mut seen = vec![0u8; n];
            let (mut cpu, mut dev) = (0, 0);
            // A thread a slot, the device's first: what it holds, and whether it has left.
            // The device's are slow to come back, as a piece is long against a batch.
            let mut held = vec![0usize; devs + cpus];
            let mut gone = vec![false; devs + cpus];
            let (mut turn, mut clock) = (0usize, 0u64);
            while gone.iter().any(|g| !g) {
                turn += 1;
                let t = turn % (devs + cpus);
                if gone[t] || (t < devs && (turn / (devs + cpus)) % 3 != 0) {
                    continue;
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
                    let whole = len % per == 0 || len % grain == 0;
                    if matches!(share, Share::Measured(_)) && !whole {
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

    /// The device's wall time over scalar families at one size, `G16_BLS_CER_BENCH_LOG`
    /// (G2 a quarter), three rounds interleaved, beside the variable-time kernel and the
    /// CPU's constant-time ladders. Timing only.
    #[test]
    #[ignore]
    fn secret_throughput() {
        let Some(e) = engine() else { return };
        let log = env_parse::<usize>("G16_BLS_CER_BENCH_LOG").unwrap_or(17);
        fn run<P: SecGroup>(e: &BlsMetalCeremony, n: usize)
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let pts = points::<P>(n);
            let fams = families(n);
            // Compile and page in.
            let _ = device::<P>(e, &pts[..n.min(4096)], &fams[0].1[..n.min(4096)]);
            let _ = e.mul::<P>(&pts[..n.min(4096)], &fams[0].1[..n.min(4096)]);
            for round in 0..3 {
                let mut line = format!(
                    "{} n {n} round {round}:",
                    core::any::type_name::<P>()
                        .rsplit("::")
                        .nth(1)
                        .unwrap_or("")
                );
                for (name, ks) in &fams {
                    let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
                    let t = std::time::Instant::now();
                    e.secret_products::<P>(&pts, &raw).unwrap();
                    let secret = t.elapsed().as_secs_f64();
                    let t = std::time::Instant::now();
                    e.mul::<P>(&pts, ks).unwrap();
                    let variable = t.elapsed().as_secs_f64();
                    line.push_str(&format!(
                        " {name} {:.0} k/s (variable {:.0})",
                        n as f64 / secret / 1e3,
                        n as f64 / variable / 1e3
                    ));
                }
                let raw: Vec<RawFr> = fams[2].1.iter().map(RawFr::from_fr).collect();
                let mut c = pts.clone();
                let t = std::time::Instant::now();
                cpu::<P>(&mut c, &raw);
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

    /// The device alone against the size of a command buffer: one buffer of `n` products
    /// for `n` up to 2^`G16_BLS_CER_BENCH_LOG`, then that many products cut into buffers
    /// of each size, the best of five. Timing only.
    #[test]
    #[ignore]
    fn secret_buffer_sizes() {
        let Some(e) = engine() else { return };
        let log = env_parse::<usize>("G16_BLS_CER_BENCH_LOG").unwrap_or(17);
        fn run<P: SecGroup>(e: &BlsMetalCeremony, log: usize)
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let n = 1usize << log;
            let pts = points::<P>(n);
            let raw: Vec<RawFr> = families(n)[2].1.iter().map(RawFr::from_fr).collect();
            let k = e.secret_kernels().unwrap();
            let s = e.secret_scratch::<P>(n).unwrap();
            fill(&s.pts, &pts, P::pack_affine);
            fill(&s.ks, &raw, host::split_words::<P>);
            let spans = spans(host::part_digits::<P>() as i32 - 1, phases::<P>());
            let best = |m: usize, per: usize| {
                (0..5)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        e.secret_submit::<P>(k, &s, m, per, &spans, &Default::default())
                            .unwrap();
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::MAX, f64::min)
            };
            best(n.min(4096), 4096);
            let name = core::any::type_name::<P>();
            let sizes: Vec<usize> = match std::env::var("G16_BLS_CER_BENCH_SIZES") {
                Ok(v) => v.split(',').map(|x| x.parse().unwrap()).collect(),
                Err(_) => (6..=log).map(|l| 1usize << l).collect(),
            };
            for m in sizes {
                let l = m.ilog2();
                // A submission's buffers each take a slot of the seal.
                let (one, cut) = (best(m, m), best(n.min(m << 8), m));
                eprintln!(
                    "{name} buffer {m} (2^{l}): alone {:.2} ms ({:.0} k/s), 2^{log} cut so {:.1} ms \
                     ({:.0} k/s)",
                    one * 1e3,
                    m as f64 / one / 1e3,
                    cut * 1e3,
                    n.min(m << 8) as f64 / cut / 1e3
                );
            }
        }
        run::<g1::Config>(&e, log);
        run::<g2::Config>(&e, log - 2);
    }
}
