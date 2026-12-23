//! Fixed-base Pippenger: a query's bases with every window's shift applied once per key, as
//! BN254's `ShiftedBases`.
//!
//! [`msm`] runs nine or ten windows over the GLV halves, each window and point range its
//! own bucket set with its own reduction, folded together by Horner. With `2^(j c) P_i`
//! stored for every window `j`, digit `j` of scalar `i` lands on `2^(j c) P_i` in one
//! shared bucket set: one reduction, no Horner, and a window as wide as the whole MSM's
//! entries pay for. The scalars are not split: a table row is a base, so the 16 windows of
//! a 255-bit scalar at `c = 16` are no more bucket visits than its two halves make, and the
//! GLV image is never made. What it costs is a copy of the query a window, built at
//! prepare, which is why [`ShiftedBases::bytes`] exists and why the caller decides whether
//! to build one.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use snarkrs_field::bls12_381::point::batch_invert;
use snarkrs_field::bls12_381::raw::RawFq;

use super::*;

/// `bases` shifted for every window of a `c`-bit Pippenger over whole scalars.
pub struct ShiftedBases<P: BlsCurve> {
    c: u32,
    /// `tables[j - 1][i] = 2^(j c) bases[i]` for windows 1 up, zeros for a base at
    /// infinity; window 0 is the bases themselves.
    tables: Vec<Vec<[P::F; 2]>>,
}

pub type ShiftedG1 = ShiftedBases<g1::Config>;

/// Bits the signed recoding of a whole scalar is laid out over: the scalars are below
/// `2^255`, and one more bit absorbs the top window's carry.
const SCALAR_BITS: usize = 256;

/// Narrowest and widest window a shifted MSM picks. A fill's buckets are `2^(c-1)` affine
/// points a thread, 3 MiB of G1 at 16, and every thread's fill is merged into one sum.
const MIN_SHIFTED_WINDOW: u32 = 8;
const MAX_SHIFTED_WINDOW: u32 = 16;

/// Scalars a piece of a window: what a thread claims at a time.
const PIECE: usize = 1 << 12;

/// Buckets a task of the reduction: every fill's buckets of that range added up and
/// reduced.
const REDUCE_PART: usize = 1 << 10;

/// Bases a task of [`ShiftedBases::new`].
const SHIFT_CHUNK: usize = 1 << 10;

fn windows(c: u32) -> usize {
    SCALAR_BITS.div_ceil(c as usize)
}

impl<P: BlsCurve> ShiftedBases<P> {
    /// The window for `n` bases on `threads` threads: `W n` visits plus, per bucket, the
    /// reduction's [`BUCKET_WEIGHT`] and an addition for each thread's fill merged in.
    pub fn window(n: usize, threads: usize) -> u32 {
        let mut best = (MIN_SHIFTED_WINDOW, u128::MAX);
        for c in MIN_SHIFTED_WINDOW..=MAX_SHIFTED_WINDOW {
            let per_bucket = BUCKET_WEIGHT + threads.max(1) as u128;
            let cost = windows(c) as u128 * n as u128 + per_bucket * (1u128 << (c - 1));
            if cost < best.1 {
                best = (c, cost);
            }
        }
        best.0
    }

    /// Bytes [`ShiftedBases::new`] allocates for `n` bases at window `c`.
    pub fn bytes(n: usize, c: u32) -> usize {
        (windows(c) - 1) * n * core::mem::size_of::<[P::F; 2]>()
    }

    pub fn window_bits(&self) -> u32 {
        self.c
    }

    /// Bytes held.
    pub fn bytes_held(&self) -> usize {
        self.tables
            .iter()
            .map(|t| t.len() * core::mem::size_of::<[P::F; 2]>())
            .sum()
    }

    /// The table for `bases` at window `c`, or `None` where they are held as the IFMA
    /// fill's rows, which has no fixed-base path. Built on the global pool a chunk of bases
    /// a task: each chunk runs every window, `c` Jacobian doublings a point and then one
    /// inversion for the whole chunk to write the window's table rows.
    pub fn new(bases: BasesView<'_, P>, c: u32) -> Option<Self> {
        if !bases.rows.is_empty() {
            return None;
        }
        let n = bases.len();
        let n_windows = windows(c);
        let mut tables: Vec<Vec<[P::F; 2]>> =
            (1..n_windows).map(|_| vec![[P::F::ZERO; 2]; n]).collect();
        let mut rows: Vec<Vec<&mut [[P::F; 2]]>> = (0..n.div_ceil(SHIFT_CHUNK))
            .map(|_| Vec::with_capacity(n_windows - 1))
            .collect();
        for table in &mut tables {
            for (row, part) in rows.iter_mut().zip(table.chunks_mut(SHIFT_CHUNK)) {
                row.push(part);
            }
        }
        rows.into_par_iter()
            .enumerate()
            .for_each(|(k, outs)| shift_chunk(bases, k * SHIFT_CHUNK, outs, c));
        Some(ShiftedBases { c, tables })
    }

    /// Base `i` shifted for `window`.
    #[inline(always)]
    fn row(&self, bases: &BasesView<'_, P>, window: usize, i: usize) -> [P::F; 2] {
        if window == 0 {
            bases.slot(2 * i)
        } else {
            self.tables[window - 1][i]
        }
    }
}

/// The bases from `from` on, as many as a row of `outs` holds, doubled `c` times per
/// window into `outs[j - 1]`, `2^(j c)` times in all. The doublings go a pass over the
/// chunk at a time, so consecutive ones are independent. A base at infinity keeps its
/// zeros.
fn shift_chunk<P: BlsCurve>(
    bases: BasesView<'_, P>,
    from: usize,
    outs: Vec<&mut [[P::F; 2]]>,
    c: u32,
) {
    let len = outs.first().map_or(0, |o| o.len());
    let live: Vec<usize> = (0..len).filter(|&i| !bases.infinity[from + i]).collect();
    let k = live.len();
    let mut pts: Vec<[P::F; 3]> = live
        .iter()
        .map(|&i| {
            let [x, y] = bases.slot(2 * (from + i));
            [x, y, P::F::ONE]
        })
        .collect();
    let mut inv = vec![P::F::ONE; k];
    let mut scratch = Vec::with_capacity(k);
    for out in outs {
        for _ in 0..c {
            for p in pts.iter_mut() {
                *p = jacobian_dbl(*p);
            }
        }
        // The subgroup has odd order, so no doubling of a finite point has `Z = 0`.
        for (z, p) in inv.iter_mut().zip(&pts) {
            *z = p[2];
        }
        batch_invert(&mut inv, &mut scratch);
        for ((p, &zi), &i) in pts.iter_mut().zip(&inv).zip(&live) {
            let zi2 = zi.sqr();
            *p = [p[0].mul(zi2), p[1].mul(zi2.mul(zi)), P::F::ONE];
            out[i] = [p[0], p[1]];
        }
    }
}

/// dbl-2009-l with `a = 0`, 2M + 5S.
#[inline(always)]
fn jacobian_dbl<F: MontField<Norm = RawFq>>([x, y, z]: [F; 3]) -> [F; 3] {
    let dbl = |v: F| v.add(v);
    let a = x.sqr();
    let b = y.sqr();
    let cc = b.sqr();
    let d = dbl(x.add(b).sqr().sub(a).sub(cc));
    let e = dbl(a).add(a);
    let x3 = e.sqr().sub(dbl(d));
    let y3 = e.mul(d.sub(x3)).sub(dbl(dbl(dbl(cc))));
    [x3, y3, dbl(y.mul(z))]
}

/// Digit `w` of the width-`c` signed recoding of the 256-bit `v`, as [`signed_digit`].
#[inline(always)]
fn signed_digit_wide(v: &[u64; 4], w: usize, c: u32) -> i32 {
    let off = w * c as usize;
    // The window with the bit below it under it.
    let x = if off == 0 {
        v[0] << 1
    } else {
        let (limb, shift) = ((off - 1) / 64, (off - 1) % 64);
        let mut x = v.get(limb).map_or(0, |l| l >> shift);
        if shift != 0 {
            x |= v.get(limb + 1).map_or(0, |l| l << (64 - shift));
        }
        x
    } & ((2 << c) - 1);
    let b = (x >> 1) as i32;
    b - ((b >> (c - 1)) << c) + (x & 1) as i32
}

/// The scalars that reach the buckets, whole: `idx[k]` is the base `val[k]` multiplies.
/// Bases at infinity are already gone, and under [`Work::Variable`] zero scalars too.
struct WideScan {
    idx: Wiped<u32>,
    val: Wiped<[u64; 4]>,
}

fn prescan_wide<P: BlsCurve>(bases: BasesView<'_, P>, scalars: &[Fr], work: Work) -> WideScan {
    assert_eq!(
        bases.len(),
        scalars.len(),
        "MSM length mismatch: {} bases, {} scalars",
        bases.len(),
        scalars.len()
    );
    assert!(
        bases.len() <= u32::MAX as usize,
        "too many bases for 32-bit indices"
    );
    let parts: Vec<(Wiped<u32>, Wiped<[u64; 4]>)> = scalars
        .par_chunks(SCAN_CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            let base = c * SCAN_CHUNK;
            let mut idx = Wiped::with_capacity(chunk.len());
            let mut val = Wiped::with_capacity(chunk.len());
            for (j, s) in chunk.iter().enumerate() {
                let i = base + j;
                if bases.infinity[i] || (work == Work::Variable && s.is_zero()) {
                    continue;
                }
                idx.push(i as u32);
                val.push(s.into_bigint().0);
            }
            (idx, val)
        })
        .collect();
    let total = parts.iter().map(|p| p.0.len()).sum();
    let mut idx = Wiped::with_capacity(total);
    let mut val = Wiped::with_capacity(total);
    for (i, v) in &parts {
        idx.extend_from_slice(i);
        val.extend_from_slice(v);
    }
    // Each part wipes its chunk as it drops; in parallel, not inside the serial merge.
    parts.into_par_iter().for_each(drop);
    WideScan { idx, val }
}

/// `sum_i scalars[i] * bases[i]` through `shifted`, which must be [`ShiftedBases::new`] of
/// these bases. Under [`Work::Constant`] every scalar whose base is not at infinity visits
/// a bucket in every window, a zero digit as a mixed addition nobody reads, so the entry
/// count, the window and every allocation are the key's; see [`Work`] for what still
/// follows the scalars.
pub fn msm_shifted<P: BlsCurve>(
    bases: BasesView<'_, P>,
    shifted: &ShiftedBases<P>,
    scalars: &[Fr],
    work: Work,
) -> Projective<P> {
    assert!(
        bases.rows.is_empty() && shifted.tables.iter().all(|t| t.len() == bases.len()),
        "shifted bases built for another query"
    );
    let scan = prescan_wide(bases, scalars, work);
    let m = scan.idx.len();
    if m == 0 {
        return Projective::zero();
    }
    let c = shifted.c;
    let n_buckets = 1usize << (c - 1);
    let n_windows = windows(c);

    // One bucket set: pieces of every window are claimed in turn by whichever thread is
    // free, each thread into a fill of its own, and the fills are added up a bucket range
    // at a time as they are reduced.
    let per_window = m.div_ceil(PIECE);
    let pieces = n_windows * per_window;
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<BucketFill<P>>> = Mutex::new(Vec::new());
    let run = || {
        let mut fill: Option<BucketFill<P>> = None;
        // Where a zero digit's addition goes under `Work::Constant`, as in `window_range`.
        let mut dummy = Xyzz::<P::F>::ZERO;
        loop {
            let p = next.fetch_add(1, Ordering::Relaxed);
            if p >= pieces {
                break;
            }
            let (w, piece) = (p / per_window, p % per_window);
            let fill =
                fill.get_or_insert_with(|| BucketFill::new(n_buckets, BATCH.min(n_buckets / 2)));
            for k in piece * PIECE..((piece + 1) * PIECE).min(m) {
                let d = signed_digit_wide(&scan.val[k], w, c);
                if d == 0 {
                    if work == Work::Constant {
                        let [x, y] = shifted.row(&bases, w, scan.idx[k] as usize);
                        dummy.madd(x, y);
                    }
                    continue;
                }
                let [x, y] = shifted.row(&bases, w, scan.idx[k] as usize);
                let b = d.unsigned_abs() as usize - 1;
                if d > 0 {
                    fill.insert(b, [x, y]);
                } else {
                    fill.insert(b, [x, y.neg()]);
                }
            }
        }
        core::hint::black_box(&dummy);
        if let Some(mut fill) = fill {
            fill.settle_affine();
            done.lock().unwrap().push(fill);
        }
    };
    rayon::scope(|s| {
        for _ in 1..rayon::current_num_threads() {
            s.spawn(|_| run());
        }
        run();
    });
    let fills = done.into_inner().unwrap();

    // Buckets `[lo, hi)` of every fill into one small fill, the first of a bucket for
    // nothing: `sum_j (j - lo + 1) B_j`, and `sum_j B_j`, which the range owes `lo` times.
    let part = REDUCE_PART.min(n_buckets);
    let parts: Vec<[Xyzz<P::F>; 2]> = (0..n_buckets / part)
        .into_par_iter()
        .map(|p| {
            let lo = p * part;
            let mut sum = BucketFill::<P>::new(part, BATCH.min(part / 2));
            for fill in &fills {
                for b in 0..part {
                    if let (Some(xy), _) = fill.bucket(lo + b) {
                        sum.insert(b, xy);
                    }
                }
            }
            let (weighted, plain) = sum.running_sums();
            [weighted, plain]
        })
        .collect();
    let parts = Wiped::from(parts);
    // `sum_p p S_p` by its own running sum, then times the range's length.
    let mut total = Xyzz::<P::F>::ZERO;
    let mut running = Xyzz::<P::F>::ZERO;
    let mut owed = Xyzz::<P::F>::ZERO;
    for (p, [weighted, plain]) in parts.iter().enumerate().rev() {
        total.add_assign(weighted);
        if p > 0 {
            running.add_assign(plain);
            owed.add_assign(&running);
        }
    }
    for _ in 0..part.trailing_zeros() {
        owed = owed.dbl();
    }
    total.add_assign(&owed);
    // Each fill wipes its buckets as it drops, on the pool rather than this thread.
    fills.into_par_iter().for_each(drop);
    P::projective(&total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup, VariableBaseMSM};
    use ark_ff::{One, UniformRand};
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
    use snarkrs_field::bls12_381::G1Projective;

    fn rand_points<P: BlsCurve>(n: usize, rng: &mut impl Rng) -> Vec<Affine<P>>
    where
        P::ScalarField: UniformRand,
    {
        let v: Vec<Projective<P>> = (0..n).map(|_| Projective::<P>::rand(rng)).collect();
        Projective::normalize_batch(&v)
    }

    #[test]
    fn wide_digits_rebuild_the_value() {
        let mut rng = StdRng::seed_from_u64(11);
        let top = (1u64 << 63) - 1;
        let vals: Vec<[u64; 4]> = [
            [0; 4],
            [1, 0, 0, 0],
            [u64::MAX, u64::MAX, u64::MAX, top],
            [0, 0, 0, 1 << 62],
            (-Fr::one()).into_bigint().0,
        ]
        .into_iter()
        .chain((0..2000).map(|_| [rng.gen(), rng.gen(), rng.gen(), rng.gen::<u64>() & top]))
        .collect();
        for c in 2..=MAX_SHIFTED_WINDOW {
            for v in &vals {
                // Horner over the digits, modulo 2^256.
                let mut r = [0u64; 4];
                for w in (0..windows(c)).rev() {
                    let d = signed_digit_wide(v, w, c);
                    assert!(d.abs() <= 1 << (c - 1), "c {c} w {w}");
                    let mut carry = 0u64;
                    for l in r.iter_mut() {
                        let s = (*l << c) | carry;
                        carry = *l >> (64 - c);
                        *l = s;
                    }
                    let mut add = d as i64 as u64;
                    let ext = if d < 0 { u64::MAX } else { 0 };
                    let mut cy = false;
                    for l in r.iter_mut() {
                        let (s, c1) = l.overflowing_add(add);
                        let (s, c2) = s.overflowing_add(cy as u64);
                        (*l, cy, add) = (s, c1 || c2, ext);
                    }
                }
                assert_eq!(&r, v, "c {c}");
                assert!(signed_digit_wide(v, windows(c) - 1, c) >= 0);
            }
        }
    }

    /// Every table row against ark's own doublings, a base at infinity and a chunk
    /// boundary included.
    fn tables_match<P: MsmCurve>(n: usize, c: u32)
    where
        P::ScalarField: UniformRand,
    {
        let mut rng = StdRng::seed_from_u64(12);
        let mut points = rand_points::<P>(n, &mut rng);
        points[1] = Affine::identity();
        let bases = Bases::<P>::build(&[&points], false, n.is_multiple_of(2));
        let shifted = ShiftedBases::new(bases.all(), c).unwrap();
        assert_eq!(shifted.bytes_held(), ShiftedBases::<P>::bytes(n, c));
        let mut want: Vec<Projective<P>> = points.iter().map(|p| (*p).into()).collect();
        for table in &shifted.tables {
            for p in &mut want {
                for _ in 0..c {
                    p.double_in_place();
                }
            }
            for (i, (got, want)) in table
                .iter()
                .zip(Projective::normalize_batch(&want))
                .enumerate()
            {
                if want.is_zero() {
                    assert!(got[0].is_zero() && got[1].is_zero(), "c {c} base {i}");
                } else {
                    assert_eq!(*got, P::raw_xy(&want), "c {c} base {i}");
                }
            }
        }
    }

    #[test]
    fn shifted_tables_are_the_doubled_bases() {
        tables_match::<g1::Config>(SHIFT_CHUNK + 5, 13);
        tables_match::<g2::Config>(300, 16);
    }

    fn check<P: MsmCurve<ScalarField = Fr>>(n: usize, c: u32, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut points = rand_points::<P>(n, &mut rng);
        points[3] = Affine::identity();
        // A base twice and beside its negative: a doubling and a cancellation in a bucket.
        points[5] = points[4];
        points[7] = (-points[6].into_group()).into_affine();
        let mut scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
        scalars[0] = Fr::zero();
        scalars[1] = Fr::one();
        scalars[2] = -Fr::one();
        scalars[5] = scalars[4];
        scalars[7] = scalars[6];
        let want = Projective::<P>::msm(&points, &scalars).unwrap();
        for images in [true, false] {
            let bases = Bases::<P>::build(&[&points], false, images);
            let shifted = ShiftedBases::new(bases.all(), c).unwrap();
            for work in [Work::Variable, Work::Constant] {
                assert_eq!(
                    msm_shifted(bases.all(), &shifted, &scalars, work),
                    want,
                    "n {n} c {c} images {images} {work:?}"
                );
            }
        }
    }

    #[test]
    fn shifted_g1_matches_arkworks() {
        for (n, c) in [(20, 8), (3000, 9), (5000, 12), (20000, 13)] {
            check::<g1::Config>(n, c, n as u64);
        }
    }

    #[test]
    fn shifted_g2_matches_arkworks() {
        check::<g2::Config>(3000, 10, 5);
    }

    /// One bucket taking every entry goes through the side buckets and still sums right,
    /// and scalars of zero leave nothing to reduce.
    #[test]
    fn shifted_handles_one_bucket_and_no_entries() {
        let mut rng = StdRng::seed_from_u64(13);
        let points = rand_points::<g1::Config>(600, &mut rng);
        let bases = Bases::<g1::Config>::build(&[&points], false, true);
        let shifted = ShiftedBases::new(bases.all(), 9).unwrap();
        let ones = vec![Fr::one(); 600];
        let want = G1Projective::msm(&points, &ones).unwrap();
        assert_eq!(
            msm_shifted(bases.all(), &shifted, &ones, Work::Variable),
            want
        );
        let zeros = vec![Fr::zero(); 600];
        assert!(msm_shifted(bases.all(), &shifted, &zeros, Work::Variable).is_zero());
    }

    #[test]
    fn window_follows_the_size() {
        assert_eq!(ShiftedG1::window(1 << 18, 12), 16);
        assert!(ShiftedG1::window(1 << 10, 12) < 12);
        assert_eq!(ShiftedG1::bytes(1 << 18, 16), (15 * 96) << 18);
    }
}
