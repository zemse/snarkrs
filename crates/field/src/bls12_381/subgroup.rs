//! Batched prime-order subgroup checks for BLS12-381 G1 and G2 points: a bucket test with
//! random 0/1 coefficients, about six affine additions a point in place of the ~127
//! doublings a single-point endomorphism test costs.
//!
//! # The test
//!
//! The curve group is `E = G ⊕ T` with `G` of prime order `r` and `T` of order the cofactor
//! (coprime to `r`), so every point is `P_i = G_i + T_i` and the projection to `T` is a
//! homomorphism. Draw `K` independent uniform bits `b_ki` per point and form the subset sums
//! `S_k = sum_i b_ki P_i`. Every `S_k` is in `G` exactly when `sum_i b_ki T_i = 0` for every
//! `k`. If some `T_j != 0`, fix every bit but `b_kj`: of its two values at most one makes
//! the sum zero, so each `k` passes with probability at most 1/2 whatever the group
//! structure of `T`, and all `K` pass with probability at most `2^-K`. `K` here is at least
//! 64. Each `S_k` is then checked with ark's single-point test.
//!
//! Random-scalar linear combinations are not used because they are unsound here: the G1
//! cofactor has a factor 3, so a 64-bit random combination misses an order-3 component
//! with probability 1/3. Bits cannot cancel a nonzero component.
//!
//! # Cost
//!
//! The `K` subset sums are a Pippenger without the window recombination: `K / c` windows,
//! each `n` bucket additions into `2^c` buckets indexed by `c` of each point's bits, then
//! the `c` bit-plane sums of the buckets in `2^(c+1)` additions by folding the top bit away.
//! The bucket additions are batched affine ([`super::fill`]). A window of a chunk is the
//! whole of the arithmetic, so [`check_on`] takes it as a function: `snarkrs_msm` runs it on
//! its AVX-512 IFMA fill, which this crate cannot reach.
//!
//! The bits must be unpredictable to whoever produced the points: the caller's RNG seeds a
//! ChaCha stream per chunk.
//!
//! Points at infinity are in the subgroup and contribute nothing. Points must be on the
//! curve for the group law to mean anything, so [`check_g1`] and [`check_g2`] test that
//! first, per point.

use super::fill::BucketFill;
use super::point::{BlsCurve, Xyzz};
use super::{g1, g2, G1Affine, G2Affine};
use ark_ec::short_weierstrass::Affine;
use ark_ec::{AffineRepr, CurveGroup};
use ark_std::rand::{rngs::StdRng, RngCore, SeedableRng};
use rayon::prelude::*;

/// Independent bits per point, the soundness exponent before rounding up to whole windows.
pub const SECURITY_BITS: usize = 64;

/// Why a batch was refused: the first point that is not on the curve, or the first that is
/// on it but outside the prime-order subgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SubgroupError {
    #[error("point {0} is not on the curve")]
    NotOnCurve(usize),
    #[error("point {0} is not in the prime-order subgroup")]
    NotInSubgroup(usize),
}

impl SubgroupError {
    pub fn index(self) -> usize {
        match self {
            SubgroupError::NotOnCurve(i) | SubgroupError::NotInSubgroup(i) => i,
        }
    }

    /// The error for a batch that starts `by` points into the caller's.
    pub fn offset(self, by: usize) -> Self {
        match self {
            SubgroupError::NotOnCurve(i) => SubgroupError::NotOnCurve(i + by),
            SubgroupError::NotInSubgroup(i) => SubgroupError::NotInSubgroup(i + by),
        }
    }
}

/// Every point of `points` on G1 and in its prime-order subgroup, or the first that is not.
/// See the module doc for the test and its `2^-64` soundness bound. `rng` must be
/// unpredictable to whoever produced the points.
pub fn check_g1<R: RngCore + ?Sized>(
    points: &[G1Affine],
    rng: &mut R,
) -> Result<(), SubgroupError> {
    check::<g1::Config, R>(points, rng)
}

/// [`check_g1`] on G2.
pub fn check_g2<R: RngCore + ?Sized>(
    points: &[G2Affine],
    rng: &mut R,
) -> Result<(), SubgroupError> {
    check::<g2::Config, R>(points, rng)
}

/// A ChaCha stream seeded with 32 bytes from the OS (`getrandom`: `getrandom(2)`,
/// `getentropy`, `BCryptGenRandom` and the like).
///
/// Panics rather than fall back when there is no OS entropy: the subgroup test is only as
/// sound as the bits are unpredictable, and a predictable seed lets whoever wrote the points
/// pick ones that pass. On wasm32-unknown-unknown there is no source at all, so it always
/// panics there; nothing in the browser packages calls it.
pub fn os_rng() -> StdRng {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        let mut seed = [0u8; 32];
        if let Err(e) = getrandom::fill(&mut seed) {
            panic!("no OS entropy for the subgroup check: {e}");
        }
        StdRng::from_seed(seed)
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    panic!("no OS entropy for the subgroup check on wasm32-unknown-unknown")
}

/// Points a chunk of the on-curve pass covers.
const CURVE_CHUNK: usize = 1 << 12;

/// One window of one chunk, the arithmetic of the check: the `c` bit-plane sums of the
/// points from `from` on, one point an entry of `bits`. Point `from + i` goes to bucket
/// `bits[i]`, which is below `2^c`, and sum `j` is over the buckets with bit `j` set. A
/// point at infinity is skipped. Every finite point is on the curve.
pub type WindowSums<'a, P> =
    dyn Fn(usize, &[u16], u32) -> Vec<Xyzz<<P as BlsCurve>::F>> + Sync + 'a;

/// [`check_g1`] and [`check_g2`] for either group, for code generic over [`BlsCurve`].
pub fn check<P: BlsCurve, R: RngCore + ?Sized>(
    points: &[Affine<P>],
    rng: &mut R,
) -> Result<(), SubgroupError> {
    // On the curve, per point.
    let off = points
        .par_chunks(CURVE_CHUNK)
        .enumerate()
        .filter_map(|(k, chunk)| {
            chunk
                .iter()
                .position(|p| !p.is_zero() && !P::on_curve(P::raw_xy(p)))
                .map(|i| k * CURVE_CHUNK + i)
        })
        .min();
    if let Some(i) = off {
        return Err(SubgroupError::NotOnCurve(i));
    }
    let shape = shape(points.len(), rayon::current_num_threads().max(1));
    check_on(points, rng, shape, &|from, bits, c| {
        window_bit_sums::<P>(&points[from..from + bits.len()], bits, c)
    })
}

/// [`check`] past its on-curve pass, with the windows summed by `sums`, which must give
/// the points [`WindowSums`] says: the caller has tested every finite point of `points` on
/// the curve. `shape` is the window width, 1 to 16 bits, and the chunks the points are cut
/// into, which only set the cost: every point gets a whole number of windows covering
/// [`SECURITY_BITS`] whatever they are. The coins, the test of each subset sum and so the
/// `2^-64` bound are the same whatever computes the sums.
pub fn check_on<P: BlsCurve, R: RngCore + ?Sized>(
    points: &[Affine<P>],
    rng: &mut R,
    shape: (u32, usize),
    sums: &WindowSums<'_, P>,
) -> Result<(), SubgroupError> {
    assert!((1..=16).contains(&shape.0) && shape.1 >= 1);
    if points.iter().all(|p| p.is_zero()) {
        return Ok(());
    }
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    if subset_sums_in_subgroup::<P>(points, seed, shape, sums) {
        return Ok(());
    }
    // Some point is outside: find the first, per point.
    let bad = points
        .par_iter()
        .position_first(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        .expect("a subset sum left the subgroup, so some point is outside it");
    Err(SubgroupError::NotInSubgroup(bad))
}

/// Tasks the windows and chunks are cut into, per pool thread.
const TASKS_PER_THREAD: usize = 2;

/// Window width and chunk count for `n` points: minimise the total work, `windows *
/// (n fills + chunks * 2^(c+1) reduction additions)`, a reduction addition weighted as two
/// fills (XYZZ 12M + 2S against about 5M + 1S).
fn shape(n: usize, threads: usize) -> (u32, usize) {
    let mut best = (8, 1, u128::MAX);
    for c in 6..=16u32 {
        let windows = SECURITY_BITS.div_ceil(c as usize);
        let chunks = (TASKS_PER_THREAD * threads)
            .div_ceil(windows)
            .clamp(1, n.div_ceil(1 << c).max(1));
        let cost = windows as u128 * (n as u128 + chunks as u128 * 2 * (2u128 << c));
        if cost < best.2 {
            best = (c, chunks, cost);
        }
    }
    (best.0, best.1)
}

/// Whether every one of the `windows * c` subset sums is in the subgroup.
fn subset_sums_in_subgroup<P: BlsCurve>(
    points: &[Affine<P>],
    seed: [u8; 32],
    (c, chunks): (u32, usize),
    sums: &WindowSums<'_, P>,
) -> bool {
    let windows = SECURITY_BITS.div_ceil(c as usize);
    let per = points.len().div_ceil(chunks);
    // Each chunk's bits: `windows * c` of them per point, from the chunk's own stream.
    let tasks: Vec<(usize, usize)> = (0..points.len().div_ceil(per))
        .flat_map(|k| (0..windows).map(move |w| (k, w)))
        .collect();
    let parts: Vec<(usize, Vec<Xyzz<P::F>>)> = tasks
        .par_iter()
        .map(|&(k, w)| {
            let len = ((k + 1) * per).min(points.len()) - k * per;
            (w, sums(k * per, &window_bits(seed, k, w, c, len), c))
        })
        .collect();
    let mut total = vec![Xyzz::<P::F>::ZERO; windows * c as usize];
    for (w, s) in parts {
        for (j, p) in s.iter().enumerate() {
            total[w * c as usize + j].add_assign(p);
        }
    }
    total.par_iter().all(|s| {
        P::projective(s)
            .into_affine()
            .is_in_correct_subgroup_assuming_on_curve()
    })
}

/// The bits of window `w` for every point of chunk `k`: `c` bits a point, the window's
/// slice of the chunk's ChaCha stream. Every window of a chunk regenerates the stream and
/// reads its own bits, so the windows stay independent tasks.
fn window_bits(seed: [u8; 32], k: usize, w: usize, c: u32, len: usize) -> Vec<u16> {
    let mut s = seed;
    for (b, x) in s.iter_mut().zip((k as u64).to_le_bytes()) {
        *b ^= x;
    }
    let mut rng = StdRng::from_seed(s);
    // Per point, `windows * c <= 80` bits: two words, window `w` at bit `w * c`.
    let lo = w * c as usize;
    let mask = (1u128 << c) - 1;
    (0..len)
        .map(|_| {
            let v = (rng.next_u64() as u128) | ((rng.next_u64() as u128) << 64);
            ((v >> lo) & mask) as u16
        })
        .collect()
}

/// The `c` bit-plane sums of one chunk in one window, on the scalar fill.
fn window_bit_sums<P: BlsCurve>(chunk: &[Affine<P>], bits: &[u16], c: u32) -> Vec<Xyzz<P::F>> {
    let n_buckets = (1usize << c) - 1;
    let mut fill = BucketFill::<P>::new(n_buckets, 1024.min(n_buckets / 2));
    for (p, &v) in chunk.iter().zip(bits) {
        if v != 0 && !p.is_zero() {
            fill.insert(v as usize - 1, P::raw_xy(p));
        }
    }
    fill.settle();
    // a[v] = bucket v, then fold the top bit away c times: the bit-j sum is the top half
    // of what is left before folding bit j.
    let mut a: Vec<Xyzz<P::F>> = (0..=n_buckets)
        .map(|v| {
            let mut acc = Xyzz::ZERO;
            if v > 0 {
                fill.add_bucket_to(v - 1, &mut acc);
            }
            acc
        })
        .collect();
    let mut out = vec![Xyzz::<P::F>::ZERO; c as usize];
    for j in (0..c as usize).rev() {
        let half = 1usize << j;
        let (lo, hi) = a.split_at_mut(half);
        for (l, h) in lo.iter_mut().zip(hi[..half].iter()) {
            out[j].add_assign(h);
            l.add_assign(h);
        }
        a.truncate(half);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_cover_the_security_bits() {
        for n in [1usize, 10, 1000, 1 << 16, 1 << 20, 1 << 24] {
            for threads in [1, 12, 64] {
                let (c, chunks) = shape(n, threads);
                assert!((6..=16).contains(&c));
                assert!(chunks >= 1);
                assert!(SECURITY_BITS.div_ceil(c as usize) * c as usize >= SECURITY_BITS);
                // two words of bits a point
                assert!(SECURITY_BITS.div_ceil(c as usize) * c as usize <= 128);
            }
        }
    }
}
