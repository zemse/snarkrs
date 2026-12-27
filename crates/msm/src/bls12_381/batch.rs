//! Many independent `[k_i] P_i` on BLS12-381 at once, or sums of a few such products, in
//! affine coordinates with each ladder step's inversions shared across the batch.
//!
//! The scalar is split into parts, each recoded as a width-5 signed NAF over a table of
//! eight odd multiples of the point's image under an endomorphism ([`BatchCurve`]): on G1
//! two halves below `2^128` along the GLV eigenvalue ([`glv::split`]), on G2 four base-`z`
//! digits below `2^64` along `psi`, whose eigenvalue is the curve parameter `x = -z`, so
//! a G2 ladder is half as long. Every ladder of a batch runs in lockstep: one
//! batched doubling a step, then one batched addition round per nonzero digit of the step's
//! busiest sum. An affine doubling is `2M + 2S` and an addition `2M + S`, each plus a share
//! of the step's inversion (three multiplications), against XYZZ's `dbl` and `madd`.
//!
//! An endomorphism image of a point is the scalar multiple only on the prime-order subgroup, so
//! every point handed in must be in it: the callers check with
//! [`snarkrs_field::bls12_381::subgroup`] first.
//!
//! An affine addition has no answer when both inputs share an `x`, which a ladder reaches
//! only when a partial sum equals plus or minus a table entry. Such a sum leaves the batch
//! and is redone by plain double-and-add, so the result is exact for every input.

use ark_ec::short_weierstrass::{Affine, Projective};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{PrimeField, Zero};
use snarkrs_field::bls12_381::point::{glv_endo, psi, BlsCurve};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Fr};
use snarkrs_field::mont::MontField;
use snarkrs_field::raw::RawField;
use snarkrs_field::secmem::Buf;

use super::glv;

pub(crate) mod secret;

pub use secret::{
    fr_inv, fr_mul, fr_pow, mul_batch_secret_in, scale_secret_in, scale_secret_powers, SecretState,
    SecretWork,
};

/// wNAF width: odd digits up to 15, eight table entries a half.
const W: u32 = 5;
pub(crate) const TABLE: usize = 1 << (W - 2);
/// A part is below `lambda + 2 < 2^128`, so its recoding has at most 129 digits.
pub(crate) const DIGITS: usize = 130;
/// Most parts per scalar.
const MAX_DIMS: usize = 4;

/// `z = -x`, the BLS parameter's magnitude: `psi` acts on G2's prime-order subgroup as
/// multiplication by `x`.
const Z: u64 = 0xd201_0000_0001_0000;

/// How a group's scalars are cut: `[k] P = sum_d (-1)^(neg_d) [k_d] E_d(P)`, with `E_0` the
/// identity and `E_d` one more application of the group's endomorphism than `E_(d-1)`.
pub trait BatchCurve: BlsCurve<ScalarField = Fr> {
    /// Parts per scalar.
    const DIMS: usize;
    /// The parts of `k` and their signs; only the first [`Self::DIMS`] are read.
    fn split(k: &Fr) -> [(u128, bool); MAX_DIMS];
    /// `E_d(P)` from `E_(d-1)(P)`, for `d >= 1`.
    fn endo(p: [Self::F; 2]) -> [Self::F; 2];
    /// Bits a part stays under, one added: a multiple of four.
    const PART_BITS: u32;
    /// The signs [`Self::split`] gives the parts, which no scalar changes.
    const PART_NEG: [bool; MAX_DIMS];
    /// [`Self::split`]'s parts from the scalar's standard-form limbs, in fixed-length
    /// arithmetic: for secret scalars.
    fn split_secret(k: &[u64; 4]) -> [u128; MAX_DIMS];
    /// [`mul_sums_in`] on the AVX-512 IFMA ladder; `false`, and nothing done, where it
    /// does not run.
    #[doc(hidden)]
    fn ifma_sums(
        st: &mut BatchState<Self::F>,
        points: &[Pt<Self::F>],
        scalars: &[Fr],
        ends: &[usize],
        out: &mut [Pt<Self::F>],
    ) -> bool;
    /// [`mul_sums_of_in`] on the AVX-512 IFMA ladder; `false`, and nothing done, where it
    /// does not run.
    #[doc(hidden)]
    fn ifma_sums_of(
        st: &mut BatchState<Self::F>,
        bases: &[[Self::F; 2]],
        which: &[u32],
        scalars: &[Fr],
        ends: &[usize],
        out: &mut [Pt<Self::F>],
    ) -> bool;
    /// The secret ladders of `st.secret` on the AVX-512 IFMA lanes; `None`, and nothing
    /// done, where they do not run.
    #[doc(hidden)]
    fn ifma_secret(st: &mut BatchState<Self::F>, dig: &[u8], even: &[u8]) -> Option<SecretWork>;
}

macro_rules! ifma_sums {
    () => {
        #[inline]
        fn ifma_sums(
            st: &mut BatchState<Self::F>,
            points: &[Pt<Self::F>],
            scalars: &[Fr],
            ends: &[usize],
            out: &mut [Pt<Self::F>],
        ) -> bool {
            #[cfg(target_arch = "x86_64")]
            {
                use super::ifma::ladder;
                if !ladder::on()
                    || !ladder::mul_sums::<Self>(&mut st.ifma, points, scalars, ends, out)
                {
                    return false;
                }
                let mut from = 0;
                for (i, &to) in ends.iter().enumerate() {
                    if st.ifma.gone[i] {
                        out[i] = exact_sum::<Self>(&points[from..to], &scalars[from..to]);
                    }
                    from = to;
                }
                true
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (st, points, scalars, ends, out);
                false
            }
        }

        #[inline]
        fn ifma_sums_of(
            st: &mut BatchState<Self::F>,
            bases: &[[Self::F; 2]],
            which: &[u32],
            scalars: &[Fr],
            ends: &[usize],
            out: &mut [Pt<Self::F>],
        ) -> bool {
            #[cfg(target_arch = "x86_64")]
            {
                use super::ifma::ladder;
                if !ladder::on()
                    || !ladder::mul_sums_of::<Self>(&mut st.ifma, bases, which, scalars, ends, out)
                {
                    return false;
                }
                let mut from = 0;
                for (i, &to) in ends.iter().enumerate() {
                    if st.ifma.gone[i] {
                        let points: Vec<Pt<Self::F>> = which[from..to]
                            .iter()
                            .map(|&t| Some(bases[t as usize]))
                            .collect();
                        out[i] = exact_sum::<Self>(&points, &scalars[from..to]);
                    }
                    from = to;
                }
                true
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (st, bases, which, scalars, ends, out);
                false
            }
        }

        #[inline]
        fn ifma_secret(
            st: &mut BatchState<Self::F>,
            dig: &[u8],
            even: &[u8],
        ) -> Option<SecretWork> {
            #[cfg(target_arch = "x86_64")]
            {
                use super::ifma::ladder;
                if !ladder::on() {
                    return None;
                }
                let s = &mut st.secret;
                Some(ladder::mul_secret::<Self>(
                    &mut st.ifma,
                    &s.pts,
                    dig,
                    even,
                    &mut s.res,
                    &mut s.flag,
                ))
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (st, dig, even);
                None
            }
        }
    };
}

impl BatchCurve for g1::Config {
    const DIMS: usize = 2;
    const PART_BITS: u32 = 128;
    const PART_NEG: [bool; MAX_DIMS] = [false; MAX_DIMS];
    #[inline]
    fn split_secret(k: &[u64; 4]) -> [u128; MAX_DIMS] {
        let (k1, k2) = secret::split_lambda(k);
        [k1, k2, 0, 0]
    }
    #[inline]
    fn split(k: &Fr) -> [(u128, bool); MAX_DIMS] {
        let (k1, k2) = glv::split(&k.into_bigint().0);
        [(k1, false), (k2, false), (0, false), (0, false)]
    }
    #[inline(always)]
    fn endo(p: [RawFq; 2]) -> [RawFq; 2] {
        glv_endo::<Self>(p)
    }
    ifma_sums!();
}

impl BatchCurve for g2::Config {
    const DIMS: usize = 4;
    const PART_BITS: u32 = 64;
    const PART_NEG: [bool; MAX_DIMS] = [false, true, false, true];
    #[inline]
    fn split_secret(k: &[u64; 4]) -> [u128; MAX_DIMS] {
        secret::split_z(k)
    }
    /// `k`'s digits in base `z`, four of them since `k < r < z^4`. `[z^d] P` is
    /// `(-1)^d psi^d(P)`, so the odd digits are negated.
    #[inline]
    fn split(k: &Fr) -> [(u128, bool); MAX_DIMS] {
        let mut q = k.into_bigint().0;
        let mut out = [(0u128, false); MAX_DIMS];
        for (d, o) in out.iter_mut().enumerate() {
            let mut rem = 0u128;
            for limb in q.iter_mut().rev() {
                let cur = rem << 64 | u128::from(*limb);
                *limb = (cur / u128::from(Z)) as u64;
                rem = cur % u128::from(Z);
            }
            *o = (rem, d % 2 == 1);
        }
        debug_assert!(q == [0; 4], "a scalar below r has four base-z digits");
        out
    }
    #[inline(always)]
    fn endo(p: [RawFq2; 2]) -> [RawFq2; 2] {
        psi(p)
    }
    ifma_sums!();
}

/// A raw affine point, `None` the identity.
pub type Pt<F> = Option<[F; 2]>;

/// The working memory of [`mul_sums_in`], kept between calls so a pass of batches does not
/// fault its tables in afresh each time.
pub struct BatchState<F: MontField<Norm = RawFq>> {
    dig: Vec<i8>,
    neg: Vec<bool>,
    tab: Vec<[F; 2]>,
    need: Vec<usize>,
    owner: Vec<usize>,
    gone: Vec<bool>,
    count: Vec<u32>,
    touched: Vec<usize>,
    rounds: Vec<Vec<(usize, [F; 2])>>,
    two: Vec<[F; 2]>,
    next: Vec<[F; 2]>,
    acc: Vec<[F; 2]>,
    acc_zero: Vec<bool>,
    ok: Vec<bool>,
    idx: Vec<usize>,
    adds: Vec<(usize, [F; 2])>,
    ends: Vec<usize>,
    s: Scratch<F>,
    secret: SecretState<F>,
    #[cfg(target_arch = "x86_64")]
    ifma: super::ifma::ladder::State,
}

impl<F: MontField<Norm = RawFq>> Default for BatchState<F> {
    fn default() -> Self {
        BatchState {
            dig: Vec::new(),
            neg: Vec::new(),
            tab: Vec::new(),
            need: Vec::new(),
            owner: Vec::new(),
            gone: Vec::new(),
            count: Vec::new(),
            touched: Vec::new(),
            rounds: Vec::new(),
            two: Vec::new(),
            next: Vec::new(),
            acc: Vec::new(),
            acc_zero: Vec::new(),
            ok: Vec::new(),
            idx: Vec::new(),
            adds: Vec::new(),
            ends: Vec::new(),
            s: Scratch::default(),
            secret: SecretState::default(),
            #[cfg(target_arch = "x86_64")]
            ifma: Default::default(),
        }
    }
}

/// The batched inversion's buffers.
pub struct Scratch<F> {
    den: Vec<F>,
    who: Vec<usize>,
    norm: Vec<RawFq>,
    pre: Vec<RawFq>,
}

impl<F> Default for Scratch<F> {
    fn default() -> Self {
        Scratch {
            den: Vec::new(),
            who: Vec::new(),
            norm: Vec::new(),
            pre: Vec::new(),
        }
    }
}

/// `v` as `n` copies of `x`, reusing its allocation.
fn fill<T: Copy>(v: &mut Vec<T>, n: usize, x: T) {
    v.clear();
    v.resize(n, x);
}

/// `out[i] = [k_i] P_i` for every `i`, every finite `P_i` in the prime-order subgroup.
pub fn mul_batch_in<P: BatchCurve>(
    st: &mut BatchState<P::F>,
    points: &[Pt<P::F>],
    scalars: &[Fr],
    out: &mut [Pt<P::F>],
) {
    assert_eq!(points.len(), out.len(), "one output per point");
    let mut ends = std::mem::take(&mut st.ends);
    ends.clear();
    ends.extend(1..=out.len());
    mul_sums_in::<P>(st, points, scalars, &ends, out);
    st.ends = ends;
}

/// `P_i *= k_i` in place over ark points, through [`mul_batch_in`].
pub fn scale_in<P: BatchCurve>(
    st: &mut BatchState<P::F>,
    points: &mut [Affine<P>],
    scalars: &[Fr],
) {
    let raw: Vec<Pt<P::F>> = points
        .iter()
        .map(|p| (!p.is_zero()).then(|| P::raw_xy(p)))
        .collect();
    let mut out = vec![None; raw.len()];
    mul_batch_in::<P>(st, &raw, scalars, &mut out);
    for (p, o) in points.iter_mut().zip(out) {
        *p = P::affine(o);
    }
}

/// `out[i] = sum_t [k_t] P_t` over the terms `ends[i - 1]..ends[i]` (from 0 for `i = 0`):
/// `ends` is nondecreasing and ends at `points.len()`, and an empty range is the identity.
/// The terms of a sum share its doublings.
///
/// Each ladder step is a doubling round and then addition rounds, a sum taking at most one
/// addition a round, so a step costs as many shared inversions as its busiest sum has
/// nonzero digits at it.
pub fn mul_sums_in<P: BatchCurve>(
    st: &mut BatchState<P::F>,
    points: &[Pt<P::F>],
    scalars: &[Fr],
    ends: &[usize],
    out: &mut [Pt<P::F>],
) {
    assert_eq!(points.len(), scalars.len(), "one scalar per point");
    assert_eq!(ends.len(), out.len(), "one end per output");
    assert!(
        ends.windows(2).all(|w| w[0] <= w[1]) && ends.last().map_or(0, |&e| e) == points.len(),
        "ends run up to the term count"
    );
    if P::ifma_sums(st, points, scalars, ends, out) {
        return;
    }
    mul_sums_scalar::<P>(st, points, scalars, ends, out);
}

/// Whether [`mul_sums_of_in`] has the AVX-512 IFMA ladder under it, which shares a base's
/// table between its terms and takes a coefficient of 1 or -1 as one addition.
pub fn mul_sums_of_shares() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        super::ifma::ladder::on()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// [`mul_sums_in`] over terms that name their points: term `t` is `[k_t] bases[which[t]]`,
/// every base finite and in the prime-order subgroup. `ends` cuts the terms into the sums
/// as there, a sum of any length.
pub fn mul_sums_of_in<P: BatchCurve>(
    st: &mut BatchState<P::F>,
    bases: &[[P::F; 2]],
    which: &[u32],
    scalars: &[Fr],
    ends: &[usize],
    out: &mut [Pt<P::F>],
) {
    assert_eq!(which.len(), scalars.len(), "one scalar per term");
    assert_eq!(ends.len(), out.len(), "one end per output");
    assert!(
        ends.windows(2).all(|w| w[0] <= w[1]) && ends.last().map_or(0, |&e| e) == which.len(),
        "ends run up to the term count"
    );
    assert!(
        which.iter().all(|&t| (t as usize) < bases.len()),
        "a term names one of the bases"
    );
    if P::ifma_sums_of(st, bases, which, scalars, ends, out) {
        return;
    }
    let points: Vec<Pt<P::F>> = which.iter().map(|&t| Some(bases[t as usize])).collect();
    mul_sums_scalar::<P>(st, &points, scalars, ends, out);
}

/// [`mul_sums_in`] on the scalar field layer, every ladder of the batch in lockstep.
fn mul_sums_scalar<P: BatchCurve>(
    st: &mut BatchState<P::F>,
    points: &[Pt<P::F>],
    scalars: &[Fr],
    ends: &[usize],
    out: &mut [Pt<P::F>],
) {
    let zero = [P::F::ZERO; 2];
    let n = out.len();
    let m = points.len();
    st.owner.clear();
    for (i, &e) in ends.iter().enumerate() {
        st.owner.resize(e, i);
    }
    let dims = P::DIMS;
    let row = |s: usize, d: usize| (s * dims + d) * m;
    let at = |u: usize, d: usize, e: usize| (u * dims + d) * TABLE + e;
    fill(&mut st.dig, DIGITS * dims * m, 0);
    fill(&mut st.neg, dims * m, false);
    if st.tab.len() < dims * TABLE * m {
        st.tab.resize(dims * TABLE * m, zero);
    }
    // A sum is out of the batch until a term of it has a digit, and again after an
    // exceptional addition.
    fill(&mut st.gone, n, true);
    fill(&mut st.need, m, 0);
    let mut steps = 0;
    for (u, (p, k)) in points.iter().zip(scalars).enumerate() {
        let Some(p) = p else { continue };
        let parts = P::split(k);
        let (mut len_max, mut top) = (0, 0u8);
        for (d, &(part, neg)) in parts.iter().enumerate().take(dims) {
            let dig = &mut st.dig;
            let len = wnaf_sparse(part, |s, x| {
                dig[row(s, d) + u] = x;
                top = top.max(x.unsigned_abs());
            });
            st.neg[u * dims + d] = neg;
            len_max = len_max.max(len);
        }
        if len_max > 0 {
            st.tab[at(u, 0, 0)] = *p;
            st.need[u] = top as usize / 2 + 1;
            st.gone[st.owner[u]] = false;
            steps = steps.max(len_max);
        }
    }

    // Odd multiples: 2P, then 3P = P + 2P and so on, one batched addition an entry; then
    // the endomorphism's table entry by entry.
    st.idx.clear();
    st.idx.extend((0..m).filter(|&u| st.need[u] > 1));
    st.two.clear();
    st.two.extend((0..m).map(|u| st.tab[at(u, 0, 0)]));
    fill(&mut st.ok, m, true);
    batch_dbl(&mut st.two, &st.idx, &mut st.ok, &mut st.s);
    fill(&mut st.next, m, zero);
    fill(&mut st.acc_zero, m, false);
    for e in 1..TABLE {
        st.idx.retain(|&u| st.need[u] > e);
        if st.idx.is_empty() {
            break;
        }
        st.adds.clear();
        for &u in &st.idx {
            st.next[u] = st.tab[at(u, 0, e - 1)];
            st.adds.push((u, st.two[u]));
        }
        batch_add(
            &mut st.next,
            &mut st.acc_zero,
            &st.adds,
            &mut st.ok,
            &mut st.s,
        );
        for &u in &st.idx {
            st.tab[at(u, 0, e)] = st.next[u];
        }
    }
    for u in (0..m).filter(|&u| st.need[u] > 0) {
        // Odd multiples of a point of odd prime order never collide; belt and braces.
        if !st.ok[u] {
            st.gone[st.owner[u]] = true;
        }
        for d in 1..dims {
            for e in 0..st.need[u] {
                st.tab[at(u, d, e)] = P::endo(st.tab[at(u, d - 1, e)]);
            }
        }
    }

    fill(&mut st.acc, n, zero);
    fill(&mut st.acc_zero, n, true);
    fill(&mut st.ok, n, true);
    fill(&mut st.count, n, 0);
    for s in (0..steps).rev() {
        st.idx.clear();
        st.idx
            .extend((0..n).filter(|&i| !st.gone[i] && st.ok[i] && !st.acc_zero[i]));
        batch_dbl(&mut st.acc, &st.idx, &mut st.ok, &mut st.s);
        // Round `r` gets each sum's `r`-th nonzero digit of the step.
        let mut used = 0;
        st.touched.clear();
        for d in 0..dims {
            let r = &st.dig[row(s, d)..row(s, d) + m];
            for (u, &x) in r.iter().enumerate() {
                if x == 0 {
                    continue;
                }
                let i = st.owner[u];
                if st.gone[i] || !st.ok[i] {
                    continue;
                }
                let mut e = st.tab[at(u, d, (x.unsigned_abs() >> 1) as usize)];
                if (x < 0) != st.neg[u * dims + d] {
                    e[1] = e[1].neg();
                }
                let k = st.count[i] as usize;
                if k == 0 {
                    st.touched.push(i);
                }
                st.count[i] += 1;
                if k == st.rounds.len() {
                    st.rounds.push(Vec::new());
                }
                if k == used {
                    st.rounds[k].clear();
                    used += 1;
                }
                st.rounds[k].push((i, e));
            }
        }
        for &i in &st.touched {
            st.count[i] = 0;
        }
        for adds in &st.rounds[..used] {
            batch_add(&mut st.acc, &mut st.acc_zero, adds, &mut st.ok, &mut st.s);
        }
    }

    let mut from = 0;
    for (i, &to) in ends.iter().enumerate() {
        let us = from..to;
        from = to;
        out[i] = if us
            .clone()
            .all(|u| points[u].is_none() || scalars[u].is_zero())
        {
            None
        } else if st.gone[i] || !st.ok[i] {
            exact_sum::<P>(&points[us.clone()], &scalars[us])
        } else if st.acc_zero[i] {
            None
        } else {
            Some(st.acc[i])
        };
    }
}

/// `sum_t [k_t] P_t` by plain double-and-add, for a sum that left its batch.
fn exact_sum<P: BatchCurve>(points: &[Pt<P::F>], scalars: &[Fr]) -> Pt<P::F> {
    let mut r = Projective::<P>::zero();
    for (p, k) in points.iter().zip(scalars) {
        r += ark_ec::scalar_mul::double_and_add_affine(&P::affine(*p), k.into_bigint());
    }
    let r = r.into_affine();
    (!r.is_zero()).then(|| P::raw_xy(&r))
}

/// Signed width-`W` NAF of `k`, its nonzero digits as `f(position, digit)` in increasing
/// position. Returns one past the last nonzero digit. `k` must be below `2^128 - 2^(W-1)`
/// so a negative digit's carry cannot overflow, which both GLV halves are.
#[inline]
pub(crate) fn wnaf_sparse(k: u128, f: impl FnMut(usize, i8)) -> usize {
    wnaf_sparse_w(k, W, f)
}

/// [`wnaf_sparse`] at width `w`, from 2 to 8: odd digits up to `2^(w - 1) - 1`.
#[inline(always)]
pub(crate) fn wnaf_sparse_w(mut k: u128, w: u32, mut f: impl FnMut(usize, i8)) -> usize {
    let mut pos = 0usize;
    let mut len = 0;
    while k != 0 {
        let z = k.trailing_zeros();
        k >>= z;
        pos += z as usize;
        let m = (k & ((1 << w) - 1)) as i16;
        let d = (if m >= 1 << (w - 1) { m - (1 << w) } else { m }) as i8;
        f(pos, d);
        len = pos + 1;
        // Less the digit, whose sign is as likely either way: no branch on it.
        k = k.wrapping_sub(d as i128 as u128);
        k >>= 1;
        pos += 1;
    }
    len
}

/// `a[i] = 2 a[i]` for `i` in `idx`. Neither group has a point of order two, so `2y` is
/// never zero on a finite point; one is marked not `ok` rather than divided by.
fn batch_dbl<F: MontField<Norm = RawFq>>(
    a: &mut [[F; 2]],
    idx: &[usize],
    ok: &mut [bool],
    s: &mut Scratch<F>,
) {
    s.den.clear();
    s.who.clear();
    for &i in idx {
        let d = a[i][1].double();
        if d.is_zero() {
            ok[i] = false;
            continue;
        }
        s.den.push(d);
        s.who.push(i);
    }
    let who = &s.who;
    invert_pairs(&s.den, &mut s.norm, &mut s.pre, |k, inv, other| {
        let i = who[k];
        let Some((k2, inv2)) = other else {
            a[i] = dbl_with(a[i], inv);
            return;
        };
        // Two at once, step by step; see [`invert_pairs`].
        let j = who[k2];
        let (p, q) = (a[i], a[j]);
        let (xx, xx2) = (p[0].sqr(), q[0].sqr());
        let l = xx.double().add(xx).mul(inv);
        let l2 = xx2.double().add(xx2).mul(inv2);
        let x3 = l.sqr().sub(p[0].double());
        let x32 = l2.sqr().sub(q[0].double());
        let y3 = l.mul(p[0].sub(x3)).sub(p[1]);
        let y32 = l2.mul(q[0].sub(x32)).sub(q[1]);
        a[i] = [x3, y3];
        a[j] = [x32, y32];
    });
}

#[inline(always)]
fn dbl_with<F: MontField<Norm = RawFq>>(p: [F; 2], inv: F) -> [F; 2] {
    let xx = p[0].sqr();
    let l = xx.double().add(xx).mul(inv);
    let x3 = l.sqr().sub(p[0].double());
    [x3, l.mul(p[0].sub(x3)).sub(p[1])]
}

/// `a[i] += q` for each `(i, q)` in `adds`, at most one per `i`. Into the identity is a
/// copy; a shared `x` is the exceptional case and marks `i` not `ok`.
fn batch_add<F: MontField<Norm = RawFq>>(
    a: &mut [[F; 2]],
    zero: &mut [bool],
    adds: &[(usize, [F; 2])],
    ok: &mut [bool],
    s: &mut Scratch<F>,
) {
    s.den.clear();
    s.who.clear();
    for (k, &(i, q)) in adds.iter().enumerate() {
        if zero[i] {
            a[i] = q;
            zero[i] = false;
            continue;
        }
        let d = q[0].sub(a[i][0]);
        if d.is_zero() {
            ok[i] = false;
            continue;
        }
        s.den.push(d);
        s.who.push(k);
    }
    let who = &s.who;
    invert_pairs(&s.den, &mut s.norm, &mut s.pre, |j, inv, other| {
        let (i, q) = adds[who[j]];
        let p = a[i];
        let Some((j2, inv2)) = other else {
            a[i] = add_with(p, q, inv);
            return;
        };
        let (i2, q2) = adds[who[j2]];
        let p2 = a[i2];
        let l = q[1].sub(p[1]).mul(inv);
        let l2 = q2[1].sub(p2[1]).mul(inv2);
        let x3 = l.sqr().sub(p[0]).sub(q[0]);
        let x32 = l2.sqr().sub(p2[0]).sub(q2[0]);
        let y3 = l.mul(p[0].sub(x3)).sub(p[1]);
        let y32 = l2.mul(p2[0].sub(x32)).sub(p2[1]);
        a[i] = [x3, y3];
        a[i2] = [x32, y32];
    });
}

#[inline(always)]
fn add_with<F: MontField<Norm = RawFq>>(p: [F; 2], q: [F; 2], inv: F) -> [F; 2] {
    let l = q[1].sub(p[1]).mul(inv);
    let x3 = l.sqr().sub(p[0]).sub(q[0]);
    [x3, l.mul(p[0].sub(x3)).sub(p[1])]
}

/// `f(k, 1 / den[k], Some((k2, 1 / den[k2])))` for every `k`, two at a time from one field
/// inversion, `None` in the second place for an odd one left over. Every `den[k]` must be
/// nonzero.
///
/// The running products are two chains, one per half, walked side by side over the norms
/// in `Fq`, and their two totals share the inversion. Each pair of inverses goes to `f` as
/// it comes out of the backward walk, so the caller's formula runs for two independent
/// points at once and keeps the multiplier busy across their dependent chains.
///
/// The inversion is the variable-time [`RawFq::inv_vartime`]: for public values, as the
/// ladders of this module are. The secret ones bring their own.
#[inline(always)]
pub fn invert_pairs<F: MontField<Norm = RawFq>>(
    den: &[F],
    norm: &mut Vec<RawFq>,
    pre: &mut Vec<RawFq>,
    f: impl FnMut(usize, F, Option<(usize, F)>),
) {
    let inv = |x: RawFq| x.inv_vartime().expect("a product of nonzero norms");
    invert_pairs_by(den, norm, pre, inv, f)
}

/// [`invert_pairs`] with the one field inversion done by `inv`.
#[inline(always)]
fn invert_pairs_by<F: MontField<Norm = RawFq>>(
    den: &[F],
    norm: &mut impl Buf<RawFq>,
    pre: &mut impl Buf<RawFq>,
    inv: impl Fn(RawFq) -> RawFq,
    mut f: impl FnMut(usize, F, Option<(usize, F)>),
) {
    let n = den.len();
    if n == 0 {
        return;
    }
    norm.refill(den.iter().map(|d| d.norm()));
    let h = n / 2;
    pre.clear();
    pre.resize(n, RawFq::ONE);
    let (mut a, mut b) = (RawFq::ONE, RawFq::ONE);
    for k in 0..h {
        pre[k] = a;
        pre[h + k] = b;
        a = a.mul(norm[k]);
        b = b.mul(norm[h + k]);
    }
    if n % 2 == 1 {
        pre[n - 1] = b;
        b = b.mul(norm[n - 1]);
    }
    let ab = inv(a.mul(b));
    let (mut ia, mut ib) = (ab.mul(b), ab.mul(a));
    let back = |k: usize, i: RawFq| den[k].inv_from_norm(i);
    if n % 2 == 1 {
        f(n - 1, back(n - 1, ib.mul(pre[n - 1])), None);
        ib = ib.mul(norm[n - 1]);
    }
    for k in (0..h).rev() {
        f(
            k,
            back(k, ia.mul(pre[k])),
            Some((h + k, back(h + k, ib.mul(pre[h + k])))),
        );
        ia = ia.mul(norm[k]);
        ib = ib.mul(norm[h + k]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{AdditiveGroup, AffineRepr, PrimeGroup};
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};

    fn literal<P: BlsCurve<ScalarField = Fr>>(p: &Affine<P>, k: &Fr) -> Affine<P> {
        ark_ec::scalar_mul::double_and_add_affine(p, k.into_bigint()).into_affine()
    }

    fn scalars(n: usize, rng: &mut impl Rng) -> Vec<Fr> {
        let l = Fr::from(snarkrs_field::bls12_381::point::GLV_LAMBDA);
        (0..n)
            .map(|i| match i % 11 {
                9 => Fr::from(Z),
                10 => -(Fr::from(Z) * Fr::from(Z) * Fr::from(Z) + Fr::from(1u64)),
                0 => Fr::from(0u64),
                1 => Fr::from(1u64),
                2 => -Fr::from(1u64),
                3 => Fr::from(rng.gen::<u64>()),
                4 => l,
                5 => l * l + l,
                6 => -l - Fr::from(1u64),
                _ => Fr::rand(rng),
            })
            .collect()
    }

    fn case<P: BatchCurve>(n: usize, rng: &mut impl Rng) {
        let g = Projective::<P>::generator() * Fr::rand(rng);
        let mut pts: Vec<Affine<P>> = (0..n)
            .map(|i| (g * Fr::from(i as u64 + 2)).into_affine())
            .collect();
        if n > 4 {
            pts[3] = Affine::identity();
        }
        let ks = scalars(n, rng);
        let want: Vec<Affine<P>> = pts.iter().zip(&ks).map(|(p, k)| literal(p, k)).collect();
        let mut st = BatchState::default();
        let mut got = pts.clone();
        scale_in(&mut st, &mut got, &ks);
        assert_eq!(got, want, "n {n}");

        // Sums of uneven lengths, with an empty one and repeated points that force the
        // ladder through equal partial sums.
        let raw: Vec<Pt<P::F>> = pts
            .iter()
            .map(|p| (!p.is_zero()).then(|| P::raw_xy(p)))
            .collect();
        let mut ends = Vec::new();
        let mut e = 0;
        while e < n {
            e = (e + ends.len() % 4).min(n);
            ends.push(e);
        }
        let mut out = vec![None; ends.len()];
        mul_sums_in::<P>(&mut st, &raw, &ks, &ends, &mut out);
        let mut from = 0;
        for (o, &to) in out.iter().zip(&ends) {
            let mut w = Projective::<P>::zero();
            for u in from..to {
                w += literal(&pts[u], &ks[u]);
            }
            from = to;
            assert_eq!(P::affine(*o), w.into_affine(), "n {n} sum to {to}");
        }
    }

    #[test]
    fn matches_double_and_add_g1() {
        let mut rng = StdRng::seed_from_u64(11);
        for n in [0, 1, 2, 5, 33, 300] {
            case::<g1::Config>(n, &mut rng);
        }
    }

    #[test]
    fn matches_double_and_add_g2() {
        let mut rng = StdRng::seed_from_u64(12);
        for n in [1, 3, 40] {
            case::<g2::Config>(n, &mut rng);
        }
    }

    /// [`mul_sums_in`], which takes the IFMA ladder where the CPU has it, against the
    /// scalar ladder: batches of every lane count around a vector, uneven sums, identities,
    /// zero and special scalars, and repeated points that leave the batch.
    fn against_scalar<P: BatchCurve>(sizes: &[usize], seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut st = BatchState::default();
        for &n in sizes {
            let g = Projective::<P>::generator() * Fr::rand(&mut rng);
            let pts: Vec<Affine<P>> = (0..n)
                .map(|i| (g * Fr::from((i % 61) as u64 + 2)).into_affine())
                .collect();
            let mut raw: Vec<Pt<P::F>> = pts.iter().map(|p| Some(P::raw_xy(p))).collect();
            for i in (7..n).step_by(13) {
                raw[i] = None;
            }
            let ks = scalars(n, &mut rng);
            for shape in 0..3 {
                let mut ends = Vec::new();
                let mut e = 0;
                while e < n {
                    e = match shape {
                        0 => e + 1,
                        1 => e + ends.len() % 4,
                        _ => e + 1 + ends.len() % 17,
                    }
                    .min(n);
                    ends.push(e);
                }
                let mut got = vec![None; ends.len()];
                mul_sums_in::<P>(&mut st, &raw, &ks, &ends, &mut got);
                let mut want = vec![None; ends.len()];
                mul_sums_scalar::<P>(&mut st, &raw, &ks, &ends, &mut want);
                assert_eq!(got, want, "n {n} shape {shape}");
            }
        }
    }

    #[test]
    fn dispatch_matches_scalar_g1() {
        against_scalar::<g1::Config>(&[1, 2, 7, 8, 9, 16, 17, 64, 255, 1024, 2560], 21);
    }

    #[test]
    fn dispatch_matches_scalar_g2() {
        against_scalar::<g2::Config>(&[1, 2, 7, 8, 9, 17, 64, 255, 1024], 22);
    }

    /// The radix-4 pass's shape: sums of one, two and two terms, the last two over the same
    /// two points, whose tables the IFMA ladder builds once.
    #[test]
    fn sums_over_the_same_points_match_scalar() {
        let mut rng = StdRng::seed_from_u64(23);
        let g = Projective::<g1::Config>::generator() * Fr::rand(&mut rng);
        let mut st = BatchState::default();
        for n in [1usize, 3, 40, 200] {
            let (mut raw, mut ends) = (Vec::new(), Vec::new());
            for b in 0..n {
                let x: Vec<Pt<RawFq>> = (0..3)
                    .map(|j| {
                        let p = (g * Fr::from((3 * b + j) as u64 + 2)).into_affine();
                        (b % 7 != 3 || j != 1).then(|| g1::Config::raw_xy(&p))
                    })
                    .collect();
                raw.extend([x[0], x[1], x[2], x[1], x[2]]);
                let e = raw.len();
                ends.extend([e - 4, e - 2, e]);
            }
            let ks = scalars(raw.len(), &mut rng);
            let mut got = vec![None; ends.len()];
            mul_sums_in::<g1::Config>(&mut st, &raw, &ks, &ends, &mut got);
            let mut want = vec![None; ends.len()];
            mul_sums_scalar::<g1::Config>(&mut st, &raw, &ks, &ends, &mut want);
            assert_eq!(got, want, "n {n}");
        }
    }

    /// [`mul_sums_of_in`] against the literal sums: `bases` points under `n` sums of
    /// `shape`'s lengths, their coefficients general, 1, -1 and 0 by `units` in 16, with
    /// empty sums, sums of one term, sums of units alone, a base twice in a sum (which
    /// leaves the batch) and a base in sums far apart.
    fn sums_of<P: BatchCurve>(bases: usize, n: usize, shape: usize, units: u32, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator() * Fr::rand(&mut rng);
        let pts: Vec<Affine<P>> = (0..bases)
            .map(|i| (g * Fr::from(i as u64 + 2)).into_affine())
            .collect();
        let raw: Vec<[P::F; 2]> = pts.iter().map(|p| P::raw_xy(p)).collect();
        let (mut which, mut ks, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            let len = match shape {
                0 => 1,
                1 => i % 5,
                2 => 1 + i % 23,
                _ => [0, 1, 40, 2, 300][i % 5],
            };
            for j in 0..len {
                which.push(match rng.gen_range(0..8u32) {
                    0 => (i % bases) as u32,
                    1 if j > 0 => which[which.len() - 1],
                    _ => rng.gen_range(0..bases as u32),
                });
                ks.push(match rng.gen_range(0..16u32) {
                    x if x < units => [Fr::from(1u64), -Fr::from(1u64)][x as usize % 2],
                    15 => Fr::from(0u64),
                    14 => Fr::from(rng.gen::<u64>() >> rng.gen_range(0..64u32)),
                    _ => Fr::rand(&mut rng),
                });
            }
            ends.push(which.len());
        }
        let mut st = BatchState::default();
        let mut got = vec![None; n];
        mul_sums_of_in::<P>(&mut st, &raw, &which, &ks, &ends, &mut got);
        let mut from = 0;
        for (i, (o, &to)) in got.iter().zip(&ends).enumerate() {
            let mut w = Projective::<P>::zero();
            for u in from..to {
                w += pts[which[u] as usize] * ks[u];
            }
            from = to;
            assert_eq!(
                P::affine(*o),
                w.into_affine(),
                "bases {bases} n {n} shape {shape} units {units} sum {i}"
            );
        }
    }

    #[test]
    fn sums_of_named_bases_match_the_literal_sums_g1() {
        // Terms a base from under one to over a hundred, so every window width runs.
        for (seed, &(bases, n, shape, units)) in [
            (1, 1, 0, 0),
            (1, 9, 1, 8),
            (3, 40, 2, 4),
            (700, 300, 1, 0),
            (300, 300, 2, 0),
            (60, 300, 2, 2),
            (12, 300, 2, 6),
            (5, 2100, 1, 12),
            (40, 9, 3, 1),
            (2, 1200, 0, 16),
        ]
        .iter()
        .enumerate()
        {
            sums_of::<g1::Config>(bases, n, shape, units, 31 + seed as u64);
        }
    }

    #[test]
    fn sums_of_named_bases_match_the_literal_sums_g2() {
        for (seed, &(bases, n, shape, units)) in [
            (1, 3, 1, 8),
            (200, 90, 1, 0),
            (40, 90, 2, 3),
            (4, 120, 2, 6),
            (3, 1100, 0, 16),
            (9, 5, 3, 1),
        ]
        .iter()
        .enumerate()
        {
            sums_of::<g2::Config>(bases, n, shape, units, 41 + seed as u64);
        }
    }

    /// A sum of `P` and `-P` under one scalar cancels mid-ladder: the exceptional path.
    #[test]
    fn cancellation_leaves_the_batch() {
        let p = (Projective::<g1::Config>::generator() * Fr::from(9u64)).into_affine();
        let raw = Some(<g1::Config as BlsCurve>::raw_xy(&p));
        let neg = raw.map(|[x, y]| [x, y.neg()]);
        let k = Fr::from(123456789u64);
        let mut st = BatchState::default();
        let mut out = vec![None; 2];
        mul_sums_in::<g1::Config>(&mut st, &[raw, neg, raw, raw], &[k; 4], &[2, 4], &mut out);
        assert_eq!(out[0], None);
        let want = (p.into_group() * (k + k)).into_affine();
        assert_eq!(<g1::Config as BlsCurve>::affine(out[1]), want);
        let _ = Projective::<g1::Config>::ZERO;
    }
}
