//! The key scale for a contribution's secret scalars: `P_i *= first * inc^i` with `first`
//! and `inc` the toxic waste, over the kernels of `shaders/bls12_381/ceremony_secret.metal`.
//!
//! [`super::BlsMetalCeremony::apply_key`]'s kernel follows its scalar: it skips zero
//! digits, indexes its table by the digit and adds with formulas that branch on the
//! identity and on equal inputs. This one is the CPU's constant-time ladder
//! (`snarkrs_msm::bls12_381::batch::secret`) a thread: the same split, every digit odd
//! and nonzero, the table read by a masked scan, the complete projective formulas, so a
//! thread's instructions, loads and stores are a function of its position alone. On the
//! host the powers are raw-layer products, the split is fixed-length arithmetic and the
//! way back to affine one fixed-chain inversion a chunk
//! (`snarkrs_msm::bls12_381::accel::secret`); the scalars, their split and the device's
//! projective results are zeroed once read.
//!
//! The library is its own, compiled the first time a secret key reaches the device: the
//! public commands never pay for it. Submissions are cut and sealed as the public
//! products are, so a killed command buffer is re-run whole.
//!
//! A call's points go to both sides at once ([`Share`]): the CPU's ladders take batches
//! from the front and the device pieces from the back until they meet, each side's part
//! of what is left following the two rates of the call so far ([`Queue`]), so neither
//! waits on the other whatever else the machine is doing. Two threads keep a piece each
//! on the device ([`WORKERS`]), so it runs one's while the other packs its next, and a
//! piece's readback is the host pool's other threads'. A piece is a few command buffers
//! of [`BUFFER_THREADS`] threads, the count that fills the M2 Max's GPU: a buffer takes a
//! thread's time whatever its thread count up to there (G1 2^11 threads 14.7 ms, 2^13
//! 18.5; G2 33.5 and 47), so G2, whose buffers were 2^12 threads, ran at 112 k/s where
//! 2^13 give 150. Its ladder is cut into two dispatches ([`SecGroup::SECRET_PHASES`]) to
//! keep a buffer under 30 ms, at 143 k/s. A piece's readback is held to reduced
//! coordinates and to the curve, and three of its points to the CPU's ladder; a piece that
//! fails is run once more, then reported.
//!
//! What a piece sends is a function of its point count and the group, and which points
//! are whose a function of the count and of the two sides' clocks, or of the count alone
//! under [`Share::Fixed`]: [`SecretDispatch`]. No scalar enters either.

use ark_ec::short_weierstrass::Affine;
use snarkrs_field::bls12_381::raw::RawFr;
use snarkrs_gpu_layout::bls12_381::emit::complete;
use snarkrs_gpu_layout::Reduced;
use snarkrs_msm::bls12_381::accel::scale_secret;
use snarkrs_msm::bls12_381::accel::secret as host;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use super::*;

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

/// Threads a command buffer of the secret kernels holds, in either group: unlike the public
/// kernels' [`BUDGET`], a G2 product counts one. `G16_BLS_CER_SECRET_THREADS` overrides it.
const BUFFER_THREADS: usize = 1 << 13;

/// [`BUFFER_THREADS`], or its environment override.
fn buffer_threads() -> usize {
    env_parse::<usize>("G16_BLS_CER_SECRET_THREADS")
        .unwrap_or(BUFFER_THREADS)
        .max(1)
}

/// Command buffers a piece of the device's is, [`BUFFER_THREADS`] threads each: what a worker
/// submits at a time, and what a failed readback runs again.
const PIECE_BUFFERS: usize = 4;

/// Threads that each keep a piece on the device.
const WORKERS: usize = 2;

/// Attempts a piece gets when its readback fails the checks.
const ATTEMPTS: usize = 2;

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
    /// Dispatches a ladder is cut into, so that a command buffer of [`BUFFER_THREADS`] threads,
    /// which is what fills the device, stays near 20 ms: a thread's ladder is 14 ms on G1
    /// and 32 on G2 on the M2 Max.
    const SECRET_PHASES: usize;
    const SECRET_PHASES_VAR: &'static str;
}

/// [`SecGroup::SECRET_PHASES`], or its environment override.
fn phases<G: SecGroup>() -> usize {
    env_parse::<usize>(G::SECRET_PHASES_VAR)
        .unwrap_or(G::SECRET_PHASES)
        .max(1)
}

impl SecGroup for g1::Config {
    type Co = PackedFq;
    fn co(c: &PackedFq) -> RawFq {
        c.to_raw()
    }
    const SECRET_CPU_SHARE: usize = 320;
    const SECRET_SHARE_VAR: &'static str = "G16_BLS_METAL_SECRET_CPU_SHARE_G1";
    const SECRET_PHASES: usize = 1;
    const SECRET_PHASES_VAR: &'static str = "G16_BLS_METAL_SECRET_PHASES_G1";
}

impl SecGroup for g2::Config {
    type Co = PackedFq2;
    fn co(c: &PackedFq2) -> RawFq2 {
        c.to_raw()
    }
    const SECRET_CPU_SHARE: usize = 250;
    const SECRET_SHARE_VAR: &'static str = "G16_BLS_METAL_SECRET_CPU_SHARE_G2";
    const SECRET_PHASES: usize = 2;
    const SECRET_PHASES_VAR: &'static str = "G16_BLS_METAL_SECRET_PHASES_G2";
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

/// When each side of a call was last done with something, microseconds into the call:
/// what `G16_BLS_METAL_PROFILE` prints beside the call's time.
#[derive(Default)]
struct Ends {
    cpu: AtomicU64,
    device: AtomicU64,
    read: AtomicU64,
}

/// How a call's points go to the two sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Share {
    /// The CPU's ladders take the points from the front and the device's from the back
    /// until they meet, each its part by the rates of the call so far, from
    /// [`SecGroup::SECRET_CPU_SHARE`] before either has finished anything.
    Measured,
    /// This permille to the CPU, from the front, whatever the rates.
    Fixed(usize),
}

impl Share {
    /// [`Share::Fixed`] at [`SecGroup::SECRET_SHARE_VAR`] when it is set, measured otherwise.
    fn of<G: SecGroup>() -> Self {
        match std::env::var(G::SECRET_SHARE_VAR)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(s) => Share::Fixed(s.min(1000)),
            None => Share::Measured,
        }
    }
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
    let mut ks: Vec<Fr> = scalars.iter().map(|x| x.to_fr()).collect();
    G::with_state(|st| batch::scale_secret_in::<G>(st, points, &ks));
    ks.fill(Fr::from(0u64));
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

/// A slab's points nobody has taken yet, and what the two sides have finished of it.
///
/// With the shares measured, every point left is one side's to take at any moment: the
/// device's are what leaves both sides done together at the rates so far, in whole
/// command buffers, and the CPU's the rest. A side whose part is empty leaves, and the
/// last one there takes whatever is left, so the points run out whatever the rates do.
struct Queue<'a, G: SecGroup> {
    rest: &'a mut [Affine<G>],
    /// Index of `rest`'s first point in the slab.
    lo: usize,
    /// Under [`Share::Fixed`], the index the CPU stops at and the device starts from.
    fixed: Option<usize>,
    /// Threads a command buffer holds, the most a piece is, and the pieces taken.
    per: usize,
    piece: usize,
    pieces: usize,
    /// Threads of each side still taking points.
    cpu_live: usize,
    dev_live: usize,
    /// Points each side has taken and not finished.
    cpu_flight: usize,
    dev_flight: usize,
    cpu_done: usize,
    dev_done: usize,
    /// Microseconds the CPU's threads spent on `cpu_done`, summed, and how far into the
    /// slab the device finished `dev_done`.
    cpu_micros: u64,
    dev_micros: u64,
    /// Threads of the CPU's at the start.
    threads: usize,
}

impl<'a, G: SecGroup> Queue<'a, G> {
    /// `slab` for `cpu_live` threads of the CPU's and `dev_live` of the device's, which
    /// takes pieces of at most `piece` points in command buffers of `per`.
    fn new(
        slab: &'a mut [Affine<G>],
        share: Share,
        (per, piece): (usize, usize),
        (cpu_live, dev_live): (usize, usize),
    ) -> Self {
        let n = slab.len();
        Queue {
            rest: slab,
            lo: 0,
            fixed: match share {
                Share::Measured => None,
                Share::Fixed(s) => Some(n * s / 1000),
            },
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

    /// The CPU's part of the two sides' rate, as a fraction: its threads' points a second
    /// over those and the device's, by the clock of what each has finished of this slab,
    /// and [`SecGroup::SECRET_CPU_SHARE`] until both have finished something. Counts
    /// would not do: a side's first points are done long after it took them.
    fn cpu_rate(&self) -> (usize, usize) {
        if self.cpu_micros == 0 || self.dev_micros == 0 {
            return (G::SECRET_CPU_SHARE, 1000);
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
        let odd = usize::from((fair % self.per) * all > self.per * cpu);
        ((fair / self.per + odd) * self.per).min(room)
    }

    /// The next batch of the CPU's, from the front, and its index, or nothing when its
    /// part is empty, which is this thread's leave to go: [`CPU_TASK`] points while a
    /// thread has four times that many of its own left to do, fewer after, so the batches
    /// in flight end before the device's last piece does.
    fn front(&mut self) -> Option<(usize, &'a mut [Affine<G>])> {
        let room = self.rest.len() - self.device_part();
        if room == 0 {
            self.cpu_live -= 1;
            return None;
        }
        let mine = if self.fixed.is_none() {
            let (cpu, all) = self.cpu_rate();
            (self.rest.len() + self.dev_flight) * cpu / all
        } else {
            room
        };
        let len = (mine / (4 * self.threads.max(1)))
            .clamp(CPU_MIN, CPU_TASK)
            .min(room);
        let (head, rest) = core::mem::take(&mut self.rest).split_at_mut(len);
        self.rest = rest;
        let at = self.lo;
        self.lo += len;
        self.cpu_flight += len;
        Some((at, head))
    }

    /// The device's next piece, from the back, and its index, or nothing when its part is
    /// empty, which is this thread's leave to go: at most half of its part, in whole
    /// buffers, a slab's first piece one buffer and its second two, so that what it takes
    /// before a slab has rates of its own is not the whole of a short one.
    fn back(&mut self) -> Option<(usize, &'a mut [Affine<G>])> {
        let part = self.device_part();
        let want = (part.div_ceil(2 * self.per) * self.per)
            .min(self.piece)
            .min(self.per << self.pieces.min(16))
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
    fn cpu_finished(&mut self, n: usize, micros: u64) {
        self.cpu_flight -= n;
        self.cpu_done += n;
        self.cpu_micros += micros.max(1);
    }

    /// A piece of the device's is, `micros` into the slab.
    fn dev_finished(&mut self, n: usize, micros: u64) {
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
    ks: Buffer,
    out: Buffer,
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
        self.apply_secret_key_with(points, first, inc, Share::of::<G>())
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
            let mut scalars = stage::time(stage::POWERS, || {
                host::powers(first, inc, s * SLAB, slab.len())
            });
            let sent = self.secret_shared::<G>(slab, &scalars, share, (t0, &ends));
            scalars.fill(RawFr::ZERO);
            work.add(&sent?);
        }
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            let after = stage::totals();
            let mut line = format!(
                "[bls-metal ceremony] secret key scale of {n} points of {} bytes, {} on the cpu \
                 and {} pieces on the device, in {:.1} ms (the cpu's last batch at {:.1}, the \
                 device's last buffer at {:.1}, the last readback at {:.1}); thread ms:",
                core::mem::size_of::<G::Aff>(),
                work.cpu_points,
                work.slabs,
                t0.elapsed().as_secs_f64() * 1e3,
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
    /// threads of the host pool that each take a piece, pack it, submit it and wait, so
    /// the device has one's piece to run while the other packs, and leave its readback to
    /// the pool's other threads.
    fn secret_shared<G: SecGroup>(
        &self,
        slab: &mut [Affine<G>],
        scalars: &[RawFr],
        share: Share,
        (t0, ends): (std::time::Instant, &Ends),
    ) -> Result<SecretDispatch, ProveError> {
        let now = || t0.elapsed().as_micros() as u64;
        let began = now();
        let per = buffer_threads();
        let spans = spans(host::part_digits::<G>() as i32 - 1, phases::<G>());
        let piece = per * (PIECE_BUFFERS / spans.len()).max(1);
        let cap = piece.min(slab.len());
        let threads = rayon::current_num_threads();
        let workers = env_parse::<usize>("G16_BLS_METAL_SECRET_WORKERS")
            .unwrap_or(WORKERS)
            .max(1);
        let queue = Mutex::new(Queue::<G>::new(
            slab,
            share,
            (per, piece),
            (threads, workers),
        ));
        let sent = Mutex::new(SecretDispatch::default());
        let failed: Mutex<Option<ProveError>> = Mutex::new(None);
        let fail = |e: ProveError| {
            failed.lock().expect("no panic").get_or_insert(e);
        };
        // Scratch between pieces: a worker's next one, once a readback is through it.
        let free: Mutex<Vec<Scratch>> = Mutex::new(Vec::new());
        // Not `secret_kernels`: the first call's compile is the workers', beside the CPU.
        if let Some(Ok(k)) = self.secret.get() {
            let mut idle = k.idle[G::INDEX].lock().expect("no panic");
            idle.retain(|s| s.cap >= cap);
            free.lock().expect("no panic").append(&mut idle);
        }
        let spans = &spans[..];

        let on_cpu = || {
            (0..threads).into_par_iter().for_each(|_| {
                while failed.lock().expect("no panic").is_none() {
                    let got = queue.lock().expect("no panic").front();
                    let Some((at, batch)) = got else { break };
                    let took = now();
                    stage::time(stage::CPU, || {
                        cpu_batch::<G>(batch, &scalars[at..at + batch.len()])
                    });
                    let took = now() - took;
                    (queue.lock().expect("no panic")).cpu_finished(batch.len(), took);
                    ends.cpu.fetch_max(now(), Ordering::Relaxed);
                }
            });
        };
        let on_device = || {
            self.host.scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|scope| {
                        while failed.lock().expect("no panic").is_none() {
                            let got = queue.lock().expect("no panic").back();
                            let Some((at, tail)) = got else { break };
                            let n = tail.len();
                            let ks = &scalars[at..at + n];
                            let made = self.secret_kernels().and_then(|k| {
                                let s = free.lock().expect("no panic").pop();
                                Ok((k, s.map_or_else(|| self.secret_scratch::<G>(cap), Ok)?))
                            });
                            let (k, s) = match made {
                                Ok(m) => m,
                                Err(e) => return fail(e),
                            };
                            stage::time(stage::PACK, || fill(&s.pts, tail, G::pack_affine));
                            stage::time(stage::SPLIT, || fill(&s.ks, ks, host::split_words::<G>));
                            let ran = stage::time(stage::DEVICE, || {
                                self.secret_submit::<G>(k, &s, n, per, spans)
                            });
                            (queue.lock().expect("no panic")).dev_finished(n, now() - began);
                            ends.device.fetch_max(now(), Ordering::Relaxed);
                            let (free, sent, fail) = (&free, &sent, &fail);
                            scope.spawn(move |_| {
                                match self.secret_read::<G>(k, &s, ran, tail, ks, per, spans) {
                                    Ok(work) => sent.lock().expect("no panic").add(&work),
                                    Err(e) => fail(e),
                                }
                                s.scrub();
                                free.lock().expect("no panic").push(s);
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
            idle.append(&mut free.into_inner().expect("no panic"));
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

    /// Room for a piece of `n` points.
    fn secret_scratch<G: SecGroup>(&self, n: usize) -> Result<Scratch, ProveError> {
        let shared = |size: usize| {
            crate::alloc::shared(&self.device, crate::alloc::bytes(&[n.max(1), size])?)
        };
        Ok(Scratch {
            pts: shared(core::mem::size_of::<G::Aff>())?,
            ks: shared(core::mem::size_of::<[u32; 8]>())?,
            out: shared(core::mem::size_of::<[G::Co; 3]>())?,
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
        let per = buffer_threads();
        let spans = spans(host::part_digits::<G>() as i32 - 1, phases::<G>());
        let mut got = points.to_vec();
        self.host
            .install(|| {
                fill(&s.pts, points, G::pack_affine);
                fill(&s.ks, scalars, host::split_words::<G>);
                let ran = self.secret_submit::<G>(k, &s, points.len(), per, &spans);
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
            match ran.and_then(|()| self.secret_checked::<G>(&s.out, points, scalars)) {
                Ok(affine) => {
                    points.copy_from_slice(&affine);
                    work.retried = attempt as u64;
                    return Ok(work);
                }
                Err(e) if attempt + 1 == ATTEMPTS => return Err(e),
                Err(_) => {}
            }
            attempt += 1;
            ran = stage::time(stage::DEVICE, || {
                self.secret_submit::<G>(k, s, n, per, spans)
            });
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
                        crate::enc::dispatch_1d(&enc, &k.mul[G::INDEX], len, 64);
                        sub.cut();
                        first += len;
                    }
                }
                sub.finish()
            })
        })
    }

    /// The piece's results as affines: every coordinate a reduced residue, every point on
    /// the curve, none the identity but where its point is or its scalar is zero, and the
    /// first, middle and last the CPU ladder's.
    fn secret_checked<G: SecGroup>(
        &self,
        out: &Buffer,
        points: &[Affine<G>],
        scalars: &[RawFr],
    ) -> Result<Vec<Affine<G>>, ProveError> {
        let n = points.len();
        crate::cb::stored(out);
        let size = core::mem::size_of::<[G::Co; 3]>();
        crate::cb::stored_zero(out, size, size);
        // SAFETY: `n` points written by the completed submission, three coordinates each.
        let got =
            unsafe { core::slice::from_raw_parts(out.contents().as_ptr() as *const [G::Co; 3], n) };
        let raw = stage::time(stage::UNPACK, || {
            got.par_iter()
                .all(|p| p.iter().all(Reduced::reduced))
                .then(|| got.par_iter().map(|p| p.map(|c| G::co(&c))).collect())
        });
        let Some(mut raw): Option<Vec<[G::F; 3]>> = raw else {
            return Err(wrong("a coordinate is not a reduced residue"));
        };
        let affine = stage::time(stage::NORMALIZE, || host::normalize::<G>(&raw));
        raw.fill([G::F::ZERO; 3]);
        if !stage::time(stage::CURVE, || {
            affine.par_iter().all(|a| a.infinity || a.is_on_curve())
        }) {
            return Err(wrong("a point is off the curve"));
        }
        let lost = affine
            .iter()
            .zip(points)
            .zip(scalars)
            .fold(false, |l, ((a, p), k)| {
                l | snarkrs_msm::check::lost(a.infinity, p.infinity, &k.0)
            });
        if lost {
            return Err(wrong(
                "a product of a point and a nonzero scalar is the identity",
            ));
        }
        let mut at = vec![0, n / 2, n - 1];
        at.dedup();
        let mut want: Vec<Affine<G>> = at.iter().map(|&i| points[i]).collect();
        let mut pick: Vec<RawFr> = at.iter().map(|&i| scalars[i]).collect();
        stage::time(stage::SPOT, || cpu_batch::<G>(&mut want, &pick));
        pick.fill(RawFr::ZERO);
        if at.iter().zip(&want).any(|(&i, w)| affine[i] != *w) {
            return Err(wrong("a product is not the CPU ladder's"));
        }
        Ok(affine)
    }
}

/// A readback that failed its checks.
fn wrong(what: &str) -> ProveError {
    ProveError::Device {
        backend: NAME,
        reason: format!("secret key scale readback: {what}"),
    }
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
                    ark_ec::scalar_mul::sw_double_and_add_affine(p, k.into_bigint()).into_affine();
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
            (n.div_ceil(BUFFER_THREADS) * phases::<P>()) as u64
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
            inject::arm(None);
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
            for share in [Share::Measured, Share::Fixed(300)] {
                let mut a = points::<g1::Config>(n1);
                let mut b = a.clone();
                let w1 = e.apply_secret_key_with(&mut a, first, inc, share).unwrap();
                scale_secret(&mut b, first, inc);
                assert_eq!(a, b);
                assert_eq!(w1.cpu_points + w1.threads, n1 as u64);
                let mut a = points::<g2::Config>(n2);
                let mut b = a.clone();
                let w2 = e.apply_secret_key_with(&mut a, first, inc, share).unwrap();
                scale_secret(&mut b, first, inc);
                assert_eq!(a, b);
                assert_eq!(w2.cpu_points + w2.threads, n2 as u64);
                if share != Share::Measured {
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

    #[test]
    fn spans_cover_every_digit_once() {
        assert_eq!(spans(32, 1), [(32, -1)]);
        assert_eq!(spans(16, 2), [(16, 8), (7, -1)]);
        assert_eq!(spans(16, 4), [(16, 12), (11, 7), (6, 3), (2, -1)]);
        assert_eq!(spans(1, 9), [(1, 1), (0, 0), (-1, -1)]);
        assert_eq!(spans(16, 0), [(16, -1)]);
    }

    /// The queue hands every point out once, the CPU's from the front and the device's
    /// from the back, in whole command buffers but for a slab's last points, whatever the
    /// order its threads come and go in, and whichever side is left takes the rest.
    #[test]
    fn queue_hands_every_point_out_once() {
        let (per, piece) = (BUFFER_THREADS, 4 * BUFFER_THREADS);
        for (n, share, cpus, devs) in [
            (5 * BUFFER_THREADS + 777, Share::Measured, 3, 2),
            (5 * BUFFER_THREADS + 777, Share::Fixed(200), 3, 2),
            (20 * BUFFER_THREADS + 1, Share::Measured, 12, 2),
            (BUFFER_THREADS / 2, Share::Measured, 3, 2),
            (700, Share::Measured, 3, 2),
            (700, Share::Fixed(0), 3, 2),
            (700, Share::Fixed(1000), 3, 2),
            (3 * BUFFER_THREADS, Share::Measured, 0, 2),
            (3 * BUFFER_THREADS, Share::Measured, 3, 0),
        ] {
            let mut slab = vec![G1Affine::identity(); n];
            let mut q = Queue::<g1::Config>::new(&mut slab, share, (per, piece), (cpus, devs));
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
                    if share == Share::Measured && len % per != 0 {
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
                        e.secret_submit::<P>(k, &s, m, per, &spans).unwrap();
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
