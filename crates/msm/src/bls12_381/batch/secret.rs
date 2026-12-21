//! `[k_i] P_i` for secret scalars: the batch of [`super`] with nothing that follows a
//! scalar. A ceremony contribution multiplies every point by a power of its toxic waste,
//! and [`super::mul_sums_in`] recodes its scalars as a sparse NAF, so which ladders add in
//! a round, which table row they read and how many rounds a batch takes all follow the
//! digits, and its shared inversion is variable time.
//!
//! Here every ladder of a batch does the same operations in the same rounds whatever its
//! scalar:
//!
//! - The scalar's standard form comes from one Montgomery product on the raw limbs and is
//!   split with fixed-length arithmetic ([`BatchCurve::split_secret`]).
//! - Each part is made odd (one is added to an even part and its point subtracted at the
//!   end under a mask) and recoded in radix 16 with every digit odd, `-15 ..= 15`, so a
//!   part of `b` bits is `b / 4 + 1` digits, none zero: four doublings and one addition
//!   per part a digit, for every ladder.
//! - A table entry is read by scanning all eight entries of its part under masks, and its
//!   sign applied under a mask.
//! - The round's shared inversion is the constant-time safegcd of [`RawFq::inv`].
//!
//! What is left: an addition whose two points share an `x` cannot be done by the slope
//! formula. Its ladder is flagged, carries on with a harmless denominator and is redone at
//! the end by plain double-and-add, which is not constant time. That needs the partial
//! scalar to equal plus or minus a table index modulo `r`: scalar zero, and a handful of
//! values next to the split's wrap-around, none of which a random key's powers reach
//! except with probability about `2^-120`. A point at infinity or a `y` of zero is input
//! data, not a secret, and is taken out up front. The table of odd multiples depends on
//! the points alone and is built with the variable-time inversion.
//!
//! The field layer is the raw one (`mulx` and `cmov` assembly on x86_64 and aarch64, masked
//! blends in the portable fallback) or the AVX-512 IFMA lanes, neither of which branches on
//! a value. The Rust here is written without secret-dependent branches or indices, which
//! the language does not promise to keep; the test at the bottom pins the operation and
//! round counts across scalars.

use ark_ec::short_weierstrass::Affine;
use snarkrs_field::bls12_381::point::GLV_LAMBDA;
use snarkrs_field::bls12_381::raw::{BlsField, RawFq, RawFr, FR_MOD};
use snarkrs_field::bls12_381::Fr;

use super::{
    add_with, dbl_with, exact_sum, invert_pairs_by, BatchCurve, BatchState, Pt, MAX_DIMS, TABLE, Z,
};
use crate::glv::secret::Dit;

/// Bits a digit: radix 16, odd digits, the eight odd multiples of [`TABLE`].
pub(crate) const WIN: u32 = 4;

/// What a secret-path call did. A function of the batch's size and of which points are
/// finite, never of a scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecretWork {
    /// Ladders that ran: finite points.
    pub ladders: u64,
    /// Shared inversions, one a round.
    pub rounds: u64,
    pub doublings: u64,
    pub additions: u64,
    /// Table entries read, each by a scan of its part's eight.
    pub lookups: u64,
    /// Ladders redone by double-and-add; zero unless a scalar is one of the values the
    /// module doc names.
    pub redone: u64,
}

/// Digits of a part of `P`.
pub(crate) fn digits<P: BatchCurve>() -> usize {
    (P::PART_BITS / WIN) as usize + 1
}

/// All ones for `true`.
#[inline(always)]
fn mask(b: bool) -> u64 {
    (b as u64).wrapping_neg()
}

/// `a` where `m` is all ones, `b` where it is zero, word by word.
#[inline(always)]
fn select<T: Copy>(m: u64, a: &T, b: &T) -> T {
    const {
        assert!(size_of::<T>().is_multiple_of(8) && align_of::<T>() == 8);
    }
    let mut r = *b;
    // Through `black_box`: a mask the compiler can see is all ones or zero makes the blend
    // a select, and a run of selects over a table a branch on the digit that picks them.
    let m = core::hint::black_box(m);
    // SAFETY: `T` is `Copy`, made of whole u64 words with no padding (limb arrays and
    // structs of them), so every word is initialised and any word pattern taken from two
    // valid values word-wise is read back only as one of the two.
    unsafe {
        let n = size_of::<T>() / 8;
        let (pa, pr) = (a as *const T as *const u64, &mut r as *mut T as *mut u64);
        for i in 0..n {
            let (x, y) = (pa.add(i).read(), pr.add(i).read());
            pr.add(i).write(y ^ ((x ^ y) & m));
        }
    }
    r
}

/// The inverse of a nonzero `x` by the constant-time safegcd of [`RawFq::inv`]: the same
/// divsteps for every `x`. Its one test of the value is for zero, which a product of
/// nonzero norms never is.
pub(crate) fn inv_secret(x: RawFq) -> RawFq {
    x.inv().expect("a product of nonzero norms")
}

/// `floor(2^256 / lambda)`, 129 bits, little-endian, as `glv`'s.
const MU: [u64; 3] = {
    let mut q = [0u64; 5];
    let mut rem: u128 = 0;
    let mut i = 256usize;
    loop {
        let top = rem >> 127;
        rem = (rem << 1) | if i == 256 { 1 } else { 0 };
        if top == 1 || rem >= GLV_LAMBDA {
            rem = rem.wrapping_sub(GLV_LAMBDA);
            q[i / 64] |= 1u64 << (i % 64);
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    assert!(q[3] == 0 && q[4] == 0 && q[2] < 2);
    [q[0], q[1], q[2]]
};

#[inline(always)]
fn mac(a: u64, b: u64, acc: u64, carry: u64) -> (u64, u64) {
    let t = a as u128 * b as u128 + acc as u128 + carry as u128;
    (t as u64, (t >> 64) as u64)
}

/// `(k mod lambda, k / lambda)` as `glv::split`, the quotient estimate corrected by two
/// masked subtractions where that one loops.
pub(crate) fn split_lambda(k: &[u64; 4]) -> (u128, u128) {
    let mut prod = [0u64; 7];
    for (i, &ki) in k.iter().enumerate() {
        let mut carry = 0;
        for (j, &mj) in MU.iter().enumerate() {
            (prod[i + j], carry) = mac(ki, mj, prod[i + j], carry);
        }
        prod[i + 3] = carry;
    }
    let mut q = (prod[4] as u128) | ((prod[5] as u128) << 64);
    let k_lo = (k[0] as u128) | ((k[1] as u128) << 64);
    let k_hi = (k[2] as u128) | ((k[3] as u128) << 64);
    // q lambda, 256 bits.
    let (q0, q1) = (q as u64 as u128, q >> 64);
    let (l0, l1) = (GLV_LAMBDA as u64 as u128, GLV_LAMBDA >> 64);
    let (p00, p01, p10, p11) = (q0 * l0, q0 * l1, q1 * l0, q1 * l1);
    let mid = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
    let ql_lo = (p00 as u64 as u128) | (mid << 64);
    let ql_hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    let (mut rem, borrow) = k_lo.overflowing_sub(ql_lo);
    let mut rem_hi = k_hi.wrapping_sub(ql_hi).wrapping_sub(borrow as u128);
    // The estimate is the quotient or up to two under it.
    for _ in 0..2 {
        let (r, b) = rem.overflowing_sub(GLV_LAMBDA);
        let (h, b2) = rem_hi.overflowing_sub(b as u128);
        let take = (!b2 as u128).wrapping_neg();
        rem ^= (rem ^ r) & take;
        rem_hi ^= (rem_hi ^ h) & take;
        q += take & 1;
    }
    (rem, q)
}

/// `(hi 2^64 + lo) / Z` and the remainder, for `hi < Z`, by the reciprocal: no division
/// instruction, whose time follows its operands.
#[inline(always)]
fn divrem_z(hi: u64, lo: u64) -> (u64, u64) {
    // floor((2^128 - 1) / Z) is 2^64 + M.
    const M: u64 = (u128::MAX / Z as u128) as u64;
    const {
        assert!((u128::MAX / Z as u128) >> 64 == 1);
    }
    let cur = (hi as u128) << 64 | lo as u128;
    let t = hi as u128 * M as u128 + ((lo as u128 * M as u128) >> 64);
    let mut q = (cur.wrapping_add(t) >> 64) as u64;
    let mut r = cur.wrapping_sub(q as u128 * Z as u128);
    for _ in 0..2 {
        let (s, b) = r.overflowing_sub(Z as u128);
        let take = (!b as u128).wrapping_neg();
        r ^= (r ^ s) & take;
        q += take as u64 & 1;
    }
    (q, r as u64)
}

/// `k`'s four digits in base `Z`, as `g2`'s `split` without its signs.
pub(crate) fn split_z(k: &[u64; 4]) -> [u128; MAX_DIMS] {
    let mut q = *k;
    let mut out = [0u128; MAX_DIMS];
    for o in out.iter_mut() {
        let mut rem = 0u64;
        for limb in q.iter_mut().rev() {
            (*limb, rem) = divrem_z(rem, *limb);
        }
        *o = rem as u128;
    }
    out
}

/// The digits of every ladder: `dig[(j dims + d) digits + i]` is digit `i` of part `d` of
/// scalar `j` as its table index, bit 7 set for a negated entry, and bit `d` of `even[j]`
/// says the part was even and recoded as itself plus one.
pub(crate) fn recode<P: BatchCurve>(scalars: &[Fr], dig: &mut Vec<u8>, even: &mut Vec<u8>) {
    let (dims, nd) = (P::DIMS, digits::<P>());
    dig.clear();
    dig.resize(scalars.len() * dims * nd, 0);
    even.clear();
    even.resize(scalars.len(), 0);
    for (j, k) in scalars.iter().enumerate() {
        // Out of Montgomery form on the raw limbs: ark's own conversion ends on a branch.
        let limbs = RawFr::from_fr(k).mul(RawFr([1, 0, 0, 0])).0;
        let parts = P::split_secret(&limbs);
        for d in 0..dims {
            let e = (!parts[d] as u8) & 1;
            even[j] |= e << d;
            let mut k = parts[d] + u128::from(e);
            let out = &mut dig[(j * dims + d) * nd..][..nd];
            for o in out[..nd - 1].iter_mut() {
                // An odd digit in -15 ..= 15 with `k - digit` a multiple of 32.
                let x = (k & 31) as i32 - 16;
                k = (k >> 5) << 1 | 1;
                let s = x >> 31;
                let abs = ((x ^ s) - s) as u8;
                *o = (abs >> 1) | ((s as u8 & 1) ^ P::PART_NEG[d] as u8) << 7;
            }
            // What is left is 1: the part is below `2^PART_BITS`.
            debug_assert_eq!(k, 1);
            out[nd - 1] = (P::PART_NEG[d] as u8) << 7;
        }
    }
}

/// The working memory of the scalar-field secret ladder.
pub struct SecretState<F> {
    tab: Vec<[F; 2]>,
    two: Vec<[F; 2]>,
    acc: Vec<[F; 2]>,
    q: Vec<[F; 2]>,
    den: Vec<F>,
    norm: Vec<RawFq>,
    pre: Vec<RawFq>,
    pub(crate) dig: Vec<u8>,
    pub(crate) even: Vec<u8>,
    pub(crate) flag: Vec<u8>,
    pub(crate) live: Vec<usize>,
    pub(crate) pts: Vec<[F; 2]>,
    pub(crate) ks: Vec<Fr>,
    pub(crate) res: Vec<[F; 2]>,
}

impl<F> Default for SecretState<F> {
    fn default() -> Self {
        SecretState {
            tab: Vec::new(),
            two: Vec::new(),
            acc: Vec::new(),
            q: Vec::new(),
            den: Vec::new(),
            norm: Vec::new(),
            pre: Vec::new(),
            dig: Vec::new(),
            even: Vec::new(),
            flag: Vec::new(),
            live: Vec::new(),
            pts: Vec::new(),
            ks: Vec::new(),
            res: Vec::new(),
        }
    }
}

/// `out[i] = [k_i] P_i` with the scalars secret: see the module. Every finite `P_i` must
/// be in the prime-order subgroup.
pub fn mul_batch_secret_in<P: BatchCurve>(
    st: &mut BatchState<P::F>,
    points: &[Pt<P::F>],
    scalars: &[Fr],
    out: &mut [Pt<P::F>],
) -> SecretWork {
    let _dit = Dit::on();
    assert_eq!(points.len(), scalars.len(), "one scalar per point");
    assert_eq!(points.len(), out.len(), "one output per point");
    let s = &mut st.secret;
    // Which points are finite is the input's, not the key's.
    s.live.clear();
    s.pts.clear();
    s.ks.clear();
    // Room for every scalar up front: a push that grows the buffer frees the old one with
    // the scalars before it still in it.
    s.ks.reserve_exact(points.len());
    out.fill(None);
    for (i, p) in points.iter().enumerate() {
        if let Some(p) = p {
            if p[1].is_zero() {
                // Not a point of either group: no doubling. Exact, and public.
                out[i] = exact_sum::<P>(&points[i..=i], &scalars[i..=i]);
                continue;
            }
            s.live.push(i);
            s.pts.push(*p);
            s.ks.push(scalars[i]);
        }
    }
    let n = s.live.len();
    if n == 0 {
        return SecretWork::default();
    }
    let mut dig = core::mem::take(&mut s.dig);
    let mut even = core::mem::take(&mut s.even);
    recode::<P>(&s.ks, &mut dig, &mut even);
    s.flag.clear();
    s.flag.resize(n, 0);
    s.res.clear();
    s.res.resize(n, [P::F::ZERO; 2]);
    let mut work = match P::ifma_secret(st, &dig, &even) {
        Some(w) => w,
        None => ladders::<P>(&mut st.secret, &dig, &even),
    };
    let s = &mut st.secret;
    for (j, &i) in s.live.iter().enumerate() {
        if s.flag[j] != 0 {
            work.redone += 1;
            out[i] = exact_sum::<P>(&points[i..=i], &scalars[i..=i]);
        } else {
            out[i] = Some(s.res[j]);
        }
    }
    // The digits are the key, and the results' working copies follow it.
    dig.fill(0);
    even.fill(0);
    s.ks.fill(Fr::from(0u64));
    s.res.fill([P::F::ZERO; 2]);
    s.dig = dig;
    s.even = even;
    work
}

/// `P_i *= k_i` in place over ark points with the scalars secret, through
/// [`mul_batch_secret_in`].
pub fn scale_secret_in<P: BatchCurve>(
    st: &mut BatchState<P::F>,
    points: &mut [Affine<P>],
    scalars: &[Fr],
) -> SecretWork {
    let raw: Vec<Pt<P::F>> = points
        .iter()
        .map(|p| (!p.infinity).then(|| P::raw_xy(p)))
        .collect();
    let mut out = vec![None; raw.len()];
    let work = mul_batch_secret_in::<P>(st, &raw, scalars, &mut out);
    for (p, o) in points.iter_mut().zip(out) {
        *p = P::affine(o);
    }
    work
}

/// `a b` by one Montgomery product on the raw limbs, whose reduction is a masked
/// subtraction (`cmov` or `csel` in the assembly kernels, a blend in the portable one).
/// ark's own product ends on a compare and branch against the modulus. No [`Dit`] of its
/// own: setting it costs more than the product, so a caller outside a guard takes one.
#[inline]
pub fn fr_mul(a: &Fr, b: &Fr) -> Fr {
    RawFr::from_fr(a).mul(RawFr::from_fr(b)).to_fr()
}

/// `base^exp` by [`fr_mul`], for a secret base. The exponent is public: which products
/// run follows its bits and nothing else.
pub fn fr_pow(base: &Fr, exp: &[u64]) -> Fr {
    let _dit = Dit::on();
    let mut r = RawFr::ONE;
    let b = RawFr::from_fr(base);
    for i in (0..exp.len() * 64).rev() {
        r = r.mul(r);
        if exp[i / 64] >> (i % 64) & 1 == 1 {
            r = r.mul(b);
        }
    }
    r.to_fr()
}

/// `1 / x` for a secret nonzero `x`, as `x^(r - 2)` by [`fr_pow`]: the same products for
/// every `x`, where ark's inverse is a binary GCD whose steps follow the value. Zero
/// comes back as zero.
pub fn fr_inv(x: &Fr) -> Fr {
    let mut e = FR_MOD;
    e[0] -= 2;
    fr_pow(x, &e)
}

/// Points per task of [`scale_secret`], which is also the batch its ladders share an
/// inversion across.
const SECRET_TASK: usize = 1024;

/// `P_i *= first * inc^i` in place for secret `first` and `inc`, every point in the
/// prime-order subgroup: [`scale_secret_in`] over the pool, the scalars by [`fr_mul`].
pub fn scale_secret_powers<P: BatchCurve>(points: &mut [Affine<P>], first: Fr, inc: Fr) {
    use rayon::prelude::*;
    points
        .par_chunks_mut(SECRET_TASK)
        .enumerate()
        .for_each_init(BatchState::default, |st, (k, chunk)| {
            let _dit = Dit::on();
            let mut t = fr_mul(&first, &fr_pow(&inc, &[(k * SECRET_TASK) as u64]));
            let mut scalars: Vec<Fr> = (0..chunk.len())
                .map(|_| {
                    let s = t;
                    t = fr_mul(&t, &inc);
                    s
                })
                .collect();
            scale_secret_in(st, chunk, &scalars);
            scalars.fill(Fr::from(0u64));
        });
}

/// Entry `x & 127` of the eight at `tab`, negated when bit 7 of `x` is set.
#[inline(always)]
fn lookup<F: BlsField>(tab: &[[F; 2]], x: u8) -> [F; 2] {
    let idx = u64::from(x & 127);
    let mut r = tab[0];
    for (e, t) in tab.iter().enumerate().skip(1) {
        r = select(mask(idx == e as u64), t, &r);
    }
    let neg = r[1].neg();
    r[1] = select(mask(x >> 7 != 0), &neg, &r[1]);
    r
}

/// The ladders of `st.pts` on the scalar field layer, into `st.res` and `st.flag`.
fn ladders<P: BatchCurve>(st: &mut SecretState<P::F>, dig: &[u8], even: &[u8]) -> SecretWork {
    let (dims, nd) = (P::DIMS, digits::<P>());
    let n = st.pts.len();
    let one = P::F::ONE;
    let mut work = SecretWork {
        ladders: n as u64,
        ..SecretWork::default()
    };
    let at = |j: usize, d: usize| (j * dims + d) * TABLE;

    // The tables, from the points alone: variable time is fine here.
    let vartime = |x: RawFq| x.inv().expect("a product of nonzero norms");
    if st.tab.len() < n * dims * TABLE {
        st.tab.resize(n * dims * TABLE, [P::F::ZERO; 2]);
    }
    st.den.clear();
    st.den.extend(st.pts.iter().map(|p| p[1].double()));
    st.two.clear();
    st.two.resize(n, [P::F::ZERO; 2]);
    let (pts, two) = (&st.pts, &mut st.two);
    invert_pairs_by(
        &st.den,
        &mut st.norm,
        &mut st.pre,
        vartime,
        |j, inv, other| {
            two[j] = dbl_with(pts[j], inv);
            if let Some((j2, inv2)) = other {
                two[j2] = dbl_with(pts[j2], inv2);
            }
        },
    );
    for (j, p) in st.pts.iter().enumerate() {
        st.tab[at(j, 0)] = *p;
    }
    for e in 1..TABLE {
        st.den.clear();
        for j in 0..n {
            let d = st.two[j][0].sub(st.tab[at(j, 0) + e - 1][0]);
            // An odd multiple of a point of odd prime order is never plus or minus its
            // double; belt and braces, on public data.
            let z = d.is_zero();
            st.flag[j] |= z as u8;
            st.den.push(if z { one } else { d });
        }
        let (tab, two) = (&mut st.tab, &st.two);
        invert_pairs_by(
            &st.den,
            &mut st.norm,
            &mut st.pre,
            vartime,
            |j, inv, other| {
                tab[at(j, 0) + e] = add_with(tab[at(j, 0) + e - 1], two[j], inv);
                if let Some((j2, inv2)) = other {
                    tab[at(j2, 0) + e] = add_with(tab[at(j2, 0) + e - 1], two[j2], inv2);
                }
            },
        );
    }
    for j in 0..n {
        for d in 1..dims {
            for e in 0..TABLE {
                st.tab[at(j, d) + e] = P::endo(st.tab[at(j, d - 1) + e]);
            }
        }
    }
    work.rounds += TABLE as u64;

    // One addition round: `acc[j] += q[j]`, kept where `keep[j]` is all ones.
    let add_round = |st: &mut SecretState<P::F>, keep: &dyn Fn(usize) -> u64| {
        st.den.clear();
        for j in 0..n {
            let d = st.q[j][0].sub(st.acc[j][0]);
            let z = mask(d.is_zero());
            st.flag[j] |= (z & keep(j)) as u8 & 1;
            st.den.push(select(z, &one, &d));
        }
        let (acc, q) = (&mut st.acc, &st.q);
        let mut step = |j: usize, inv: P::F| {
            let r = add_with(acc[j], q[j], inv);
            acc[j] = select(keep(j), &r, &acc[j]);
        };
        invert_pairs_by(
            &st.den,
            &mut st.norm,
            &mut st.pre,
            inv_secret,
            |j, inv, other| {
                step(j, inv);
                if let Some((j2, inv2)) = other {
                    step(j2, inv2);
                }
            },
        );
    };
    let always = |_: usize| u64::MAX;

    st.acc.clear();
    st.acc.reserve_exact(n);
    st.q.clear();
    st.q.resize(n, [P::F::ZERO; 2]);
    for j in 0..n {
        let x = dig[(j * dims) * nd + nd - 1];
        st.acc.push(lookup(&st.tab[at(j, 0)..][..TABLE], x));
    }
    work.lookups += n as u64;
    for i in (0..nd).rev() {
        if i + 1 < nd {
            for _ in 0..WIN {
                st.den.clear();
                for j in 0..n {
                    // No point of either group has a `y` of zero; a ladder that left the
                    // curve after a flagged addition might.
                    let d = st.acc[j][1].double();
                    let z = mask(d.is_zero());
                    st.flag[j] |= z as u8 & 1;
                    st.den.push(select(z, &one, &d));
                }
                let acc = &mut st.acc;
                invert_pairs_by(
                    &st.den,
                    &mut st.norm,
                    &mut st.pre,
                    inv_secret,
                    |j, inv, other| {
                        acc[j] = dbl_with(acc[j], inv);
                        if let Some((j2, inv2)) = other {
                            acc[j2] = dbl_with(acc[j2], inv2);
                        }
                    },
                );
                work.rounds += 1;
                work.doublings += n as u64;
            }
        }
        for d in (i + 1 == nd) as usize..dims {
            for j in 0..n {
                let x = dig[(j * dims + d) * nd + i];
                st.q[j] = lookup(&st.tab[at(j, d)..][..TABLE], x);
            }
            add_round(st, &always);
            work.rounds += 1;
            work.additions += n as u64;
            work.lookups += n as u64;
        }
    }
    // An even part was recoded as itself plus one: take its point off again.
    for d in 0..dims {
        for j in 0..n {
            let [x, y] = st.tab[at(j, d)];
            st.q[j] = if P::PART_NEG[d] { [x, y] } else { [x, y.neg()] };
        }
        add_round(st, &|j| mask(even[j] >> d & 1 != 0));
        work.rounds += 1;
        work.additions += n as u64;
    }
    st.res.copy_from_slice(&st.acc);
    // The partial sums and the entries read are as secret as the digits.
    st.acc.fill([P::F::ZERO; 2]);
    st.q.fill([P::F::ZERO; 2]);
    st.den.fill(P::F::ZERO);
    work
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::short_weierstrass::Projective;
    use ark_ec::{CurveGroup, PrimeGroup};
    use ark_ff::{Field, One, PrimeField, UniformRand, Zero};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_field::bls12_381::point::BlsCurve;
    use snarkrs_field::bls12_381::{g1, g2, Fq};

    #[test]
    fn secret_inverts() {
        let mut rng = StdRng::seed_from_u64(31);
        for i in 0..50 {
            let x = if i == 0 {
                Fq::one()
            } else {
                Fq::rand(&mut rng)
            };
            let got = inv_secret(RawFq::from_fq(&x)).to_fq();
            assert_eq!(got, x.inverse().unwrap());
        }
    }

    /// Scalar families as unlike each other as they come: zero-heavy, one-heavy, random,
    /// every digit the largest, and the values around the split's edges.
    fn families(n: usize, rng: &mut StdRng) -> Vec<(&'static str, Vec<Fr>)> {
        let l = Fr::from(GLV_LAMBDA);
        let z = Fr::from(Z);
        let small: Vec<Fr> = (0..n).map(|i| Fr::from(1u64 << (i % 7))).collect();
        let ones: Vec<Fr> = (0..n)
            .map(|i| -Fr::from(1u64) - Fr::from(i as u64))
            .collect();
        let random: Vec<Fr> = (0..n).map(|_| Fr::rand(rng)).collect();
        // Every nibble of both halves 15.
        let top = Fr::from(u128::MAX >> 2) + Fr::from(u128::MAX >> 2) * l;
        let dense: Vec<Fr> = (0..n).map(|i| top - Fr::from(16 * i as u64)).collect();
        let edges: Vec<Fr> = (0..n)
            .map(|i| match i % 9 {
                0 => l,
                1 => l * l,
                2 => l + Fr::one(),
                3 => z,
                4 => z * z * z,
                5 => z * z - Fr::one(),
                6 => Fr::from(2u64),
                7 => -l,
                _ => Fr::from(u64::MAX),
            })
            .collect();
        vec![
            ("small", small),
            ("near r", ones),
            ("random", random),
            ("dense", dense),
            ("edges", edges),
        ]
    }

    fn case<P: BatchCurve>(n: usize, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator() * Fr::rand(&mut rng);
        let pts: Vec<Affine<P>> = (0..n)
            .map(|i| (g * Fr::from(i as u64 + 2)).into_affine())
            .collect();
        let mut st = BatchState::default();
        let mut works = Vec::new();
        for (name, ks) in families(n, &mut rng) {
            let mut got = pts.clone();
            let work = scale_secret_in(&mut st, &mut got, &ks);
            for (i, ((g, p), k)) in got.iter().zip(&pts).zip(&ks).enumerate() {
                let want =
                    ark_ec::scalar_mul::sw_double_and_add_affine(p, k.into_bigint()).into_affine();
                assert_eq!(*g, want, "{name} n {n} i {i}");
            }
            // The edge values sit by the split's wrap-around and may meet their own table.
            if matches!(name, "small" | "random" | "dense") {
                assert_eq!(work.redone, 0, "{name} n {n}");
            }
            works.push((name, SecretWork { redone: 0, ..work }));
        }
        // The same rounds, doublings, additions and lookups whatever the scalars.
        for (name, w) in &works {
            assert_eq!(*w, works[0].1, "{name} against {} n {n}", works[0].0);
        }
        let (dims, nd) = (P::DIMS as u64, digits::<P>() as u64);
        let w = works[0].1;
        let n = n as u64;
        assert_eq!(w.ladders, n);
        assert_eq!(w.doublings, n * (nd - 1) * WIN as u64);
        assert_eq!(w.additions, n * (nd * dims - 1 + dims));
        assert_eq!(w.lookups, n * nd * dims);
        assert_eq!(
            w.rounds,
            TABLE as u64 + (nd - 1) * WIN as u64 + nd * dims - 1 + dims
        );
    }

    /// The scalars' and the partial sums' buffers are sized before the first goes in, so
    /// no push moves them and frees a buffer of the key's values unscrubbed: a buffer grown
    /// by pushes would be at 8 for 5, not 5. The scalars and the results' working copies
    /// are zero afterwards.
    #[test]
    fn secret_buffers_never_grow_under_a_key() {
        let g = Projective::<g1::Config>::generator();
        let pts: Vec<Affine<g1::Config>> = (1..=5u64)
            .map(|i| (g * Fr::from(i)).into_affine())
            .collect();
        let ks: Vec<Fr> = (0..5u64).map(|i| Fr::from(1_000_003 + i)).collect();
        let mut st = BatchState::default();
        let mut got = pts.clone();
        scale_secret_in(&mut st, &mut got, &ks);
        let s = &st.secret;
        assert_eq!(s.ks.capacity(), 5);
        if s.acc.capacity() != 0 {
            // Not the IFMA lanes, which keep their own.
            assert_eq!(s.acc.capacity(), 5);
        }
        assert!(s.ks.iter().all(|k| k.is_zero()));
        assert!(s.res.iter().all(|r| r[0].is_zero() && r[1].is_zero()));
        for (i, (g, p)) in got.iter().zip(&pts).enumerate() {
            let want =
                ark_ec::scalar_mul::sw_double_and_add_affine(p, ks[i].into_bigint()).into_affine();
            assert_eq!(*g, want);
        }
    }

    #[test]
    fn constant_work_g1() {
        for n in [1, 2, 7, 8, 9, 64, 300] {
            case::<g1::Config>(n, 41);
        }
    }

    #[test]
    fn constant_work_g2() {
        for n in [1, 3, 8, 17, 100] {
            case::<g2::Config>(n, 42);
        }
    }

    /// Zero, identities and the scalars whose ladder meets its own table: exact results,
    /// by the redo path where the slope formula has no answer.
    #[test]
    fn special_scalars_and_points() {
        fn run<P: BatchCurve>() {
            let g = Projective::<P>::generator();
            let mut pts: Vec<Affine<P>> = (0..40)
                .map(|i| (g * Fr::from(i as u64 + 3)).into_affine())
                .collect();
            pts[5] = Affine::identity();
            let l = Fr::from(GLV_LAMBDA);
            let ks: Vec<Fr> = (0..40)
                .map(|i| match i % 8 {
                    0 => Fr::zero(),
                    1 => Fr::one(),
                    2 => -Fr::one(),
                    3 => l,
                    4 => -l,
                    5 => l + Fr::one(),
                    6 => -l - Fr::one(),
                    _ => Fr::from(i as u64),
                })
                .collect();
            let mut st = BatchState::default();
            let mut got = pts.clone();
            scale_secret_in(&mut st, &mut got, &ks);
            for (i, ((g, p), k)) in got.iter().zip(&pts).zip(&ks).enumerate() {
                let want =
                    ark_ec::scalar_mul::sw_double_and_add_affine(p, k.into_bigint()).into_affine();
                assert_eq!(*g, want, "i {i}");
            }
            let _ = <P as BlsCurve>::raw_xy(&pts[0]);
        }
        run::<g1::Config>();
        run::<g2::Config>();
    }

    /// The raw scalar products against ark's, and the pooled scale against the batch.
    #[test]
    fn scalars_match_ark() {
        let mut rng = StdRng::seed_from_u64(44);
        for i in 0..200u64 {
            let (a, b) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
            assert_eq!(fr_mul(&a, &b), a * b);
            assert_eq!(fr_pow(&a, &[i * 977]), a.pow([i * 977]));
            assert_eq!(fr_inv(&a), a.inverse().unwrap());
        }
        assert_eq!(fr_inv(&Fr::zero()), Fr::zero());
        assert_eq!(fr_pow(&Fr::rand(&mut rng), &[0]), Fr::one());
        let (first, inc) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
        let g = Projective::<g1::Config>::generator();
        let pts: Vec<Affine<g1::Config>> = (0..2500u64)
            .map(|i| (g * Fr::from(i + 1)).into_affine())
            .collect();
        let mut got = pts.clone();
        scale_secret_powers(&mut got, first, inc);
        for i in [0usize, 1, 1023, 1024, 1025, 2047, 2048, 2499] {
            let k = first * inc.pow([i as u64]);
            let want = ark_ec::scalar_mul::sw_double_and_add_affine(&pts[i], k.into_bigint())
                .into_affine();
            assert_eq!(got[i], want, "{i}");
        }
    }

    #[test]
    fn splits_recompose() {
        let mut rng = StdRng::seed_from_u64(43);
        let l = Fr::from(GLV_LAMBDA);
        let z = Fr::from(Z);
        let mut ks = vec![
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            l,
            l - Fr::one(),
            l * l,
            l * l + l,
            z,
            z * z,
            z * z * z,
            -z,
        ];
        ks.extend((0..20_000).map(|_| Fr::rand(&mut rng)));
        for k in ks {
            let limbs = k.into_bigint().0;
            let p = <g1::Config as BatchCurve>::split_secret(&limbs);
            assert_eq!(Fr::from(p[0]) + Fr::from(p[1]) * l, k);
            assert!(p[0] < GLV_LAMBDA && p[1] <= GLV_LAMBDA + 1);
            let want = <g1::Config as BatchCurve>::split(&k);
            assert_eq!((p[0], p[1]), (want[0].0, want[1].0));
            let p = <g2::Config as BatchCurve>::split_secret(&limbs);
            let want = <g2::Config as BatchCurve>::split(&k);
            for d in 0..4 {
                assert_eq!(p[d], want[d].0, "{k} part {d}");
                assert_eq!(<g2::Config as BatchCurve>::PART_NEG[d], want[d].1);
            }
        }
    }
}
