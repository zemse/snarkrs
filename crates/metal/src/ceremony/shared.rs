//! The key scale for public scalars, a beacon's: `P_i *= first * inc^i` with the pool's
//! ladders beside the device's.
//!
//! [`CeremonyKernels::apply_key`] alone put a call's points in one command buffer, 221 to
//! 363 ms of ladders for the 2^18 a phase 1 beacon hands over at a time, and left the pool
//! idle for it. Here a call's points go to both sides at once, as a secret call's do
//! ([`super::secret`]): the pool's threads take batches from the front, the CPU engine's
//! own GLV ladders (`snarkrs_msm::glv::mul_batch_in`), and [`WORKERS`] threads that are
//! not the pool's take pieces from the back until the two meet, each piece a command
//! buffer of ladders and one of the way back to affine, checked and retried by
//! [`CeremonyKernels::apply_key`] as a whole call's was.
//!
//! There is no clock: a piece is at most half of what is left ([`Ends::back`]), so the
//! device's share follows what the pool has eaten meanwhile, and neither side waits on
//! the other for more than its last piece. A scalar here is public, a beacon's hash
//! chain, so which side a point lands on carries nothing.
//!
//! A worker's piece runs on [`MetalKeyScale`]'s own threads, three a worker, since the
//! checks of a readback are parallel and the pool's threads are in the pool's ladders,
//! which look at a job queued from outside last.

use ark_ec::short_weierstrass::Affine;
use snarkrs_field::{g1, g2};
use snarkrs_msm::xyzz::RawCurve;

use super::*;

/// Most points a task of the pool's ladders takes, the batch they share an inversion
/// across.
const CPU_TASK: usize = 1024;

/// The fewest, at a call's end, so the batches in flight end near the device's last
/// piece.
const CPU_MIN: usize = 128;

/// Threads that each keep a piece on the device: one's ladders run while the others pack
/// their points, check a readback or build the seeds between their two command buffers.
/// With the pool on every core a thread that wakes from a wait is a scheduler's quantum
/// late, several times a piece, so two left the device idle half of a call.
pub(super) const WORKERS: usize = 4;

/// What the shared key scale needs of a group beyond [`CerGroup`].
pub(super) trait Beside: CerGroup<Affine = Affine<Self::Curve>> {
    type Curve: RawCurve<RF: GlvField>;
    /// Points a piece of the device's is at most: a command buffer of some 25 ms of
    /// ladders on the M2 Max, at 0.97 us a G1 one and 3.7 a G2 one.
    const PIECE: usize;

    /// `P_i *= k` for one scalar, where the CPU has a kernel for that; `false`, with
    /// the points untouched, where it has none.
    fn fixed(_points: &mut [Self::Affine], _k: &Fr) -> bool {
        false
    }
}

impl Beside for CerG1 {
    type Curve = g1::Config;
    const PIECE: usize = 3 << 13;

    fn fixed(points: &mut [G1Affine], k: &Fr) -> bool {
        glv::mul_fixed_g1(points, k)
    }
}

impl Beside for CerG2 {
    type Curve = g2::Config;
    const PIECE: usize = 3 << 11;
}

/// The points of a call nobody has taken: the pool's batches come off the front and the
/// device's pieces off the back.
struct Ends<'a, T> {
    rest: &'a mut [T],
    /// Index of `rest`'s first point in the call.
    lo: usize,
    /// The most a piece of the device's is.
    piece: usize,
    /// Threads of the pool's.
    threads: usize,
}

impl<'a, T> Ends<'a, T> {
    /// The pool's next batch and its index: [`CPU_TASK`] points while every thread has
    /// two such batches left to take, fewer after, [`CPU_MIN`] at least.
    fn front(&mut self) -> Option<(usize, &'a mut [T])> {
        let room = self.rest.len();
        if room == 0 {
            return None;
        }
        let len = (room / (2 * self.threads.max(1)))
            .clamp(CPU_MIN, CPU_TASK)
            .min(room);
        let (head, rest) = core::mem::take(&mut self.rest).split_at_mut(len);
        self.rest = rest;
        let at = self.lo;
        self.lo += len;
        Some((at, head))
    }

    /// The device's next piece and its index: half of what is left at most, and nothing
    /// once that is under half a piece, which the pool is through before a command
    /// buffer of any width is.
    fn back(&mut self) -> Option<(usize, &'a mut [T])> {
        let want = self.piece.min(self.rest.len() / 2);
        if want == 0 || want < self.piece / 2 {
            return None;
        }
        let keep = self.rest.len() - want;
        let (rest, tail) = core::mem::take(&mut self.rest).split_at_mut(keep);
        self.rest = rest;
        Some((self.lo + keep, tail))
    }
}

impl MetalKeyScale {
    /// `P_i *= first * inc^i` in place, affine, for public `first` and `inc`: the pool's
    /// ladders and the device's side by side ([`self`]). The points the device scaled.
    ///
    /// On error the points of the batches and pieces that finished are scaled and the
    /// rest are as they were, as after [`CeremonyKernels::apply_key`].
    pub(super) fn apply_key_beside<G: Beside>(
        &self,
        points: &mut [G::Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<usize, ProveError> {
        self.apply_key_beside_with::<G>(points, first, inc, G::PIECE)
    }

    /// [`Self::apply_key_beside`] with the device's pieces of `piece` points at most.
    fn apply_key_beside_with<G: Beside>(
        &self,
        points: &mut [G::Affine],
        first: Fr,
        inc: Fr,
        piece: usize,
    ) -> Result<usize, ProveError> {
        let t0 = std::time::Instant::now();
        let n = points.len();
        let threads = rayon::current_num_threads();
        let ends = Mutex::new(Ends {
            rest: points,
            lo: 0,
            piece: piece.max(2),
            threads,
        });
        let failed: Mutex<Option<ProveError>> = Mutex::new(None);
        let ok = || failed.lock().expect("no panic").is_none();
        let sent = std::sync::atomic::AtomicUsize::new(0);
        let host = self.host()?;

        let on_cpu = || {
            (0..threads)
                .into_par_iter()
                .for_each_init(glv::BatchState::default, |st, _| {
                    while ok() {
                        let got = ends.lock().expect("no panic").front();
                        let Some((at, batch)) = got else { break };
                        if inc == Fr::ONE && G::fixed(batch, &first) {
                            continue;
                        }
                        let mut t = first * inc.pow([at as u64]);
                        let scalars: Vec<Fr> = (0..batch.len())
                            .map(|_| {
                                let s = t;
                                t *= inc;
                                s
                            })
                            .collect();
                        let input = batch.to_vec();
                        glv::mul_batch_in::<G::Curve>(st, &input, &scalars, batch);
                    }
                });
        };
        let on_device = || {
            while ok() {
                let got = ends.lock().expect("no panic").back();
                let Some((at, tail)) = got else { break };
                let k = first * inc.pow([at as u64]);
                match host.install(|| self.kernels.apply_key::<G>(tail, k, inc)) {
                    Ok(()) => {
                        sent.fetch_add(tail.len(), std::sync::atomic::Ordering::Relaxed);
                    }
                    Err(e) => {
                        failed.lock().expect("no panic").get_or_insert(e);
                    }
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                scope.spawn(on_device);
            }
            on_cpu();
        });
        if let Some(e) = failed.into_inner().expect("no panic") {
            return Err(e);
        }
        let sent = sent.into_inner();
        if std::env::var_os("G16_METAL_KEY_PROFILE").is_some() {
            eprintln!(
                "[metal ceremony] key scale of {n} points over {}, {sent} on the device, in \
                 {:.1} ms",
                G::OP,
                t0.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok(sent)
    }

    /// The threads a device piece's host work runs on.
    fn host(&self) -> Result<&rayon::ThreadPool, ProveError> {
        if let Some(host) = self.host.get() {
            return Ok(host);
        }
        let host = rayon::ThreadPoolBuilder::new()
            .num_threads(3 * WORKERS)
            .thread_name(|i| format!("ceremony-key-{i}"))
            .build()
            .map_err(|e| cer_err(format!("key scale threads: {e}")))?;
        Ok(self.host.get_or_init(|| host))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::short_weierstrass::Projective;
    use ark_ec::PrimeGroup;

    /// Whatever the order the two sides come in, every point of a call is handed out
    /// once, a piece of the device's is half of what was left at most and never under
    /// half a piece, and the pool takes what the device leaves.
    #[test]
    fn ends_hand_every_point_out_once() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for (n, piece, threads) in [
            (0usize, 8usize, 4usize),
            (1, 8, 4),
            (7, 2, 1),
            (1000, 64, 3),
            (5000, 512, 12),
            (1 << 16, 3 << 11, 12),
            (300_000, 3 << 13, 10),
        ] {
            let mut slots = vec![0u8; n];
            let mut ends = Ends {
                rest: &mut slots,
                lo: 0,
                piece,
                threads,
            };
            let (mut pool, mut device) = (true, true);
            while pool || device {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let (lo, left) = (ends.lo, ends.rest.len());
                let got = if pool && (!device || !seed.is_multiple_of(3)) {
                    let got = ends.front();
                    pool = got.is_some();
                    if let Some((at, batch)) = &got {
                        assert_eq!(*at, lo, "the pool's are from the front");
                        assert!(batch.len() <= CPU_TASK);
                    }
                    got
                } else {
                    let got = ends.back();
                    device = got.is_some();
                    if let Some((at, tail)) = &got {
                        assert_eq!(at + tail.len(), lo + left, "the device's from the back");
                        assert!(tail.len() <= piece.min(left / 2));
                        assert!(tail.len() >= piece / 2);
                    }
                    got
                };
                if let Some((_, taken)) = got {
                    taken.iter_mut().for_each(|s| *s += 1);
                }
            }
            assert!(
                slots.iter().all(|&s| s == 1),
                "{n} points, pieces of {piece}"
            );
        }
        // A whole piece off the back of a long call, half of a call of one piece, and
        // nothing of a shorter one.
        let piece = CerG1::PIECE;
        let ends = |slots: &'static mut [u8]| Ends {
            rest: slots,
            lo: 0,
            piece,
            threads: 12,
        };
        let got = ends(vec![0u8; 300_000].leak()).back().unwrap();
        assert_eq!((got.0, got.1.len()), (300_000 - piece, piece));
        let got = ends(vec![0u8; piece].leak()).back().unwrap();
        assert_eq!((got.0, got.1.len()), (piece / 2, piece / 2));
        assert!(ends(vec![0u8; piece - 1].leak()).back().is_none());
    }

    fn points<P: RawCurve>(n: usize) -> Vec<Affine<P>>
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let g = Projective::<P>::generator();
        let mut v: Vec<_> = (0..n).map(|i| g * Fr::from(3 * i as u64 + 7)).collect();
        if n > 8 {
            v[5] = Projective::<P>::default();
            v[6] = v[7];
            v[n - 1] = Projective::<P>::default();
        }
        Projective::<P>::normalize_batch(&v)
    }

    fn case<G: Beside>(key: &MetalKeyScale, n: usize, piece: usize, first: Fr, inc: Fr)
    where
        Projective<G::Curve>: PrimeGroup<ScalarField = Fr>,
    {
        let base = points::<G::Curve>(n);
        let mut want = Vec::with_capacity(n);
        let mut t = first;
        for p in &base {
            want.push(Projective::<G::Curve>::from(*p) * t);
            t *= inc;
        }
        let want = Projective::<G::Curve>::normalize_batch(&want);
        let mut got = base;
        let sent = key
            .apply_key_beside_with::<G>(&mut got, first, inc, piece)
            .unwrap();
        assert!(
            got == want,
            "{} points over {}, pieces of {piece}",
            n,
            G::OP
        );
        // The device's threads are at the queue before the pool is through a call of
        // more than a few batches a thread.
        assert!(sent > 0 || n < 2 * piece + 2 * CPU_TASK * rayon::current_num_threads());
    }

    /// The shared key scale against arkworks, both groups: a geometric key and the one
    /// scalar a zkey's beacon has, calls the pool takes whole, calls of a few pieces and
    /// calls of many, with the point at infinity at both ends of one and a repeated
    /// point.
    #[test]
    fn apply_key_beside_matches_the_cpu() {
        let Ok(key) = MetalKeyScale::new() else {
            eprintln!("skipping: no Metal device");
            return;
        };
        let first = Fr::from(0x1234_5678_9abc_def1u64).pow([5]);
        let inc = Fr::from(0xfeed_face_cafe_beefu64).pow([7]);
        for inc in [inc, Fr::ONE] {
            for (n, piece) in [
                (1usize, 8usize),
                (9, 2),
                (300, 64),
                (5000, 512),
                (40_000, 512),
            ] {
                case::<CerG1>(&key, n, piece, first, inc);
            }
            for (n, piece) in [(1usize, 8usize), (9, 2), (300, 64), (9000, 256)] {
                case::<CerG2>(&key, n, piece, first, inc);
            }
        }
        // The shipped pieces, a call long enough for a few of each.
        case::<CerG1>(&key, 100_000, CerG1::PIECE, first, inc);
        case::<CerG2>(&key, 30_000, CerG2::PIECE, first, inc);
    }
}
