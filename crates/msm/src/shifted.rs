//! Fixed-base Pippenger: a query's bases with every window's shift applied once per key.
//!
//! The ordinary MSM runs `W = ceil(255 / c)` windows, each its own bucket set, reduces each
//! one and folds them together with `c` doublings a window. With `2^(j c) P_i` stored for
//! every window `j`, digit `j` of scalar `i` lands on `2^(j c) P_i` in one shared bucket
//! set instead: the same `W m` bucket visits, one reduction instead of `W`, no Horner,
//! and a wider window becomes affordable. What it costs is `W - 1` more copies of the
//! query, built at prepare, which is why [`ShiftedBases::bytes`] exists and why the caller
//! decides whether to build one.

use super::*;
use ark_ec::CurveGroup;

/// `bases` shifted for every window of a `c`-bit Pippenger.
pub struct ShiftedBases<P: SWCurveConfig> {
    c: u32,
    /// `tables[j - 1][i] = 2^(j c) bases[i]` for windows 1 up; window 0 is `bases` itself.
    tables: Vec<Vec<Affine<P>>>,
}

pub type ShiftedG1 = ShiftedBases<snarkrs_field::g1::Config>;
pub type ShiftedG2 = ShiftedBases<snarkrs_field::g2::Config>;

/// Widest window a shifted MSM picks. A fill's buckets are `2^(c-1)` affine points per
/// thread, and every thread's fill is merged into one at the end.
const MAX_SHIFTED_WINDOW: u32 = 18;

impl<P: SWCurveConfig> ShiftedBases<P> {
    /// The window for `n` bases on `threads` threads: `W n` visits plus, per bucket, one
    /// addition for each thread's fill merged in and the reduction's two, weighted as
    /// [`window_size`] weighs them.
    pub fn window(n: usize, threads: usize) -> u32 {
        let mut best = 9;
        let mut best_cost = u128::MAX;
        for c in 9..=MAX_SHIFTED_WINDOW {
            let windows = RECODE_BITS.div_ceil(c as usize) as u128;
            let per_bucket = threads.max(1) as u128 + 6;
            let cost = windows * n as u128 + per_bucket * (1u128 << (c - 1));
            if cost < best_cost {
                best_cost = cost;
                best = c;
            }
        }
        best
    }

    /// Bytes [`ShiftedBases::new`] allocates for `n` bases at window `c`.
    pub fn bytes(n: usize, c: u32) -> usize {
        (RECODE_BITS.div_ceil(c as usize) - 1) * n * size_of::<Affine<P>>()
    }

    pub fn window_bits(&self) -> u32 {
        self.c
    }

    /// The table for `bases` at window `c`, built on the global pool: `c` doublings per
    /// point per window, normalised a chunk at a time.
    pub fn new(bases: &[Affine<P>], c: u32) -> Self
    where
        P::BaseField: Send + Sync,
    {
        let n_windows = RECODE_BITS.div_ceil(c as usize);
        let mut tables: Vec<Vec<Affine<P>>> = Vec::with_capacity(n_windows - 1);
        for _ in 1..n_windows {
            let prev = tables.last().map_or(bases, |t| &t[..]);
            let mut next = vec![Affine::<P>::identity(); bases.len()];
            next.par_chunks_mut(SCAN_CHUNK)
                .zip(prev.par_chunks(SCAN_CHUNK))
                .for_each(|(out, inp)| {
                    let shifted: Vec<Projective<P>> = inp
                        .iter()
                        .map(|p| {
                            let mut q = Projective::<P>::from(*p);
                            for _ in 0..c {
                                q.double_in_place();
                            }
                            q
                        })
                        .collect();
                    out.copy_from_slice(&Projective::normalize_batch(&shifted));
                });
            tables.push(next);
        }
        ShiftedBases { c, tables }
    }

    fn table<'a>(&'a self, bases: &'a [Affine<P>], window: usize) -> &'a [Affine<P>] {
        if window == 0 {
            bases
        } else {
            &self.tables[window - 1]
        }
    }
}

/// [`pippenger_scanned`] through `shifted` when its cost model says the table pays for
/// itself on the scalars that reached the buckets, which a bit-heavy witness can make
/// false; the ordinary path otherwise. The x86 IFMA fill keeps the ordinary path.
pub(crate) fn pippenger_shifted<P: FastFill>(
    bases: &[Affine<P>],
    shifted: &ShiftedBases<P>,
    scan: Prescan<'_, P>,
    threads: usize,
    work: Work,
) -> Projective<P>
where
    P::BaseField: Send + Sync,
{
    assert!(
        shifted.tables.iter().all(|t| t.len() == bases.len()),
        "shifted bases built for another query"
    );
    let m = scan.idx.len();
    if m == 0 {
        return scan.ones_sum;
    }
    let c = shifted.c;
    let n_buckets = 1usize << (c - 1);
    let n_windows = RECODE_BITS.div_ceil(c as usize);
    let plain_c = window_size(m);
    let plain = RECODE_BITS.div_ceil(plain_c as usize) * (m + 3 * (1usize << (plain_c - 1)));
    let fixed = n_windows * m + (threads.max(1) + 6) * n_buckets;
    // `ones` is the cheap probe for the x86 fill: it is there exactly when that is.
    if fixed >= plain || P::ones().is_some() {
        return pippenger_windowed(bases, scan, plain_c, None, threads, work);
    }
    fixed_base(bases, shifted, scan, threads, work)
}

/// The shifted MSM itself, `scan` nonempty.
fn fixed_base<P: RawCurve>(
    bases: &[Affine<P>],
    shifted: &ShiftedBases<P>,
    scan: Prescan<'_, P>,
    threads: usize,
    work: Work,
) -> Projective<P>
where
    P::BaseField: Send + Sync,
{
    let m = scan.idx.len();
    let c = shifted.c;
    let n_buckets = 1usize << (c - 1);
    let n_windows = RECODE_BITS.div_ceil(c as usize);

    // One bucket set: pieces of every window are claimed in turn by whichever thread is
    // free, each thread into a fill of its own, and the fills are merged once at the end.
    let grain = split_grain(n_buckets);
    let per_window = m.div_ceil(grain);
    let pieces = n_windows * per_window;
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<BatchFill<P>>> = Mutex::new(Vec::new());
    let run = || {
        let mut fill = None;
        loop {
            let p = next.fetch_add(1, Ordering::Relaxed);
            if p >= pieces {
                break;
            }
            let (w, piece) = (p / per_window, p % per_window);
            let fill = fill.get_or_insert_with(|| BatchFill::new(n_buckets, batch_size(n_buckets)));
            let range = piece * grain..((piece + 1) * grain).min(m);
            window_fill(fill, shifted.table(bases, w), &scan, range, w, c, work);
        }
        done.lock().unwrap().extend(fill);
    };
    rayon::scope(|s| {
        for _ in 1..threads.max(1) {
            s.spawn(|_| run());
        }
        run();
    });
    let mut fills = done.into_inner().unwrap();
    merge_fills(&mut fills);
    let sum = fills.first().map_or(Xyzz::ZERO, |fill| {
        chunked_running_sum::<P>(&fill.xy, &fill.occupied)
    });
    to_projective(&sum) + scan.ones_sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::VariableBaseMSM;
    use ark_std::{test_rng, UniformRand};

    fn check<P: FastFill<ScalarField = Fr>>(n: usize, c: u32, threads: usize)
    where
        P::BaseField: Send + Sync,
    {
        let mut rng = test_rng();
        let mut bases: Vec<Affine<P>> = (0..n)
            .map(|_| Projective::<P>::rand(&mut rng).into_affine())
            .collect();
        bases[3] = Affine::identity();
        let mut scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
        // The cases the prescan sorts out, and the top of the range.
        scalars[0] = Fr::zero();
        scalars[1] = Fr::one();
        scalars[2] = -Fr::one();
        let want = Projective::<P>::msm(&bases, &scalars).unwrap();
        let shifted = ShiftedBases::new(&bases, c);
        assert_eq!(
            shifted.tables.iter().map(Vec::len).sum::<usize>() * size_of::<Affine<P>>(),
            ShiftedBases::<P>::bytes(n, c)
        );
        for work in [Work::Variable, Work::Constant] {
            let scan = prescan(&bases, &scalars, n, work);
            assert_eq!(
                fixed_base(&bases, &shifted, scan, threads, work),
                want,
                "c {c}"
            );
            let scan = prescan(&bases, &scalars, n, work);
            assert_eq!(
                pippenger_shifted(&bases, &shifted, scan, threads, work),
                want,
                "c {c}"
            );
        }
    }

    #[test]
    fn shifted_g1_matches_arkworks() {
        for (n, c, threads) in [(3000, 9, 1), (5000, 10, 4), (20000, 12, 8)] {
            check::<snarkrs_field::g1::Config>(n, c, threads);
        }
    }

    #[test]
    fn shifted_g2_matches_arkworks() {
        check::<snarkrs_field::g2::Config>(3000, 9, 3);
    }
}
