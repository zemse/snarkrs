//! The batch-affine fill on AVX-512 IFMA, eight entries per vector, for both groups.
//!
//! Chosen at run time by [`prepare`], so a generic x86_64 build carries it and a machine
//! without the extension never executes an instruction of it. The scheduling (busy map,
//! retries, side buckets) is [`BatchFill`](crate::BatchFill)'s, line for line; only the
//! arithmetic and the bucket storage differ.
//!
//! The base field is BN254 Fq in radix 2^52, five limbs per element, one element per
//! 64-bit lane (G2's Fq2 is two such vectors, Karatsuba as in `RawFq2`), Montgomery with R = 2^260 against the scalar path's 2^256. Values are lazy, in
//! `[0, 2p)`, and every product takes inputs in that range, which keeps its output there
//! because `4p < 2^260`. Everything the fill touches per entry stays in this domain: the
//! bases are converted once per MSM in scan order or once per key in key order ([`Bases`]),
//! the buckets live as radix-2^52 rows for the whole chunk, and only `finish` converts them
//! back, one bulk pass before the scalar running sum. The radix change costs one product per element each way.
//!
//! A flush walks the pending entries in groups of eight, lane `l` of group `g` holding
//! entry `8g + l`, so the forward prefix product is eight interleaved chains, one per lane.
//! The eight chain totals are inverted together (one scalar inversion) and the backward
//! pass recovers each entry's inverse lane-parallel. Doublings and cancellations are lane
//! masks: a doubling swaps the numerator and denominator (the result formulas are shared,
//! since `px == bx` there), a cancellation contributes ONE and is not written back.

use core::arch::x86_64::*;
use std::borrow::Cow;

use ark_ec::short_weierstrass::{Affine, Projective};
use ark_ff::{AdditiveGroup, BigInt, Field, PrimeField, Zero};
use rayon::prelude::*;
use snarkrs_field::raw::{RawField, RawFq, RawFq2, FQ_MOD};
use snarkrs_field::{Fq, Fq2, Fr};

use crate::wipe::{wipe, Wiped};
use crate::xyzz::{to_projective, RawCurve, Xyzz};
use crate::{signed_digit, FastFill, OnesSum, Prescan, SideBuckets, Work};

type G1 = snarkrs_field::g1::Config;
type G2 = snarkrs_field::g2::Config;
pub(crate) type V = [__m512i; 5];

const MASK: u64 = (1 << 52) - 1;
/// Set on a scan index in the pending list when the point enters negated.
const NEG: u32 = 1 << 31;

const fn to_52(x: [u64; 4]) -> [u64; 5] {
    [
        x[0] & MASK,
        (x[0] >> 52 | x[1] << 12) & MASK,
        (x[1] >> 40 | x[2] << 24) & MASK,
        (x[2] >> 28 | x[3] << 36) & MASK,
        x[3] >> 16,
    ]
}

/// Inverse of [`to_52`] for normalised limbs of a value below 2^256.
const fn from_52(l: [u64; 5]) -> [u64; 4] {
    [
        l[0] | l[1] << 52,
        l[1] >> 12 | l[2] << 40,
        l[2] >> 24 | l[3] << 28,
        l[3] >> 36 | l[4] << 16,
    ]
}

/// `2^e mod p` by repeated doubling; compile time only.
const fn pow2_mod_p(e: u32) -> [u64; 4] {
    let mut x = [1u64, 0, 0, 0];
    let mut i = 0;
    while i < e {
        // x < p < 2^254, so the doubling cannot carry out of limb 3.
        let y = [
            x[0] << 1,
            x[1] << 1 | x[0] >> 63,
            x[2] << 1 | x[1] >> 63,
            x[3] << 1 | x[2] >> 63,
        ];
        let mut ge = true;
        let mut j = 4;
        while j > 0 {
            j -= 1;
            if y[j] != FQ_MOD[j] {
                ge = y[j] > FQ_MOD[j];
                break;
            }
        }
        x = if ge { sub_4(y, FQ_MOD) } else { y };
        i += 1;
    }
    x
}

const fn sub_4(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut r = [0u64; 4];
    let mut borrow = 0u64;
    let mut j = 0;
    while j < 4 {
        let t = (a[j] as u128)
            .wrapping_sub(b[j] as u128)
            .wrapping_sub(borrow as u128);
        r[j] = t as u64;
        borrow = (t >> 127) as u64;
        j += 1;
    }
    r
}

const fn twice_p() -> [u64; 4] {
    let p = FQ_MOD;
    [
        p[0] << 1,
        p[1] << 1 | p[0] >> 63,
        p[2] << 1 | p[1] >> 63,
        p[3] << 1 | p[2] >> 63,
    ]
}

/// `-p^{-1} mod 2^52`, by Newton's iteration on the 2-adic inverse.
const fn k0() -> u64 {
    let p0 = FQ_MOD[0];
    let mut inv: u64 = 1;
    let mut i = 0;
    while i < 7 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg() & MASK
}

const P: [u64; 5] = to_52(FQ_MOD);
const P2: [u64; 5] = to_52(twice_p());
const K0: u64 = k0();
/// 1 in the 2^260 domain.
pub(crate) const ONE: [u64; 5] = to_52(pow2_mod_p(260));
/// Multiplying a 2^256-domain element by this lands it in the 2^260 domain.
const INTO: [u64; 5] = to_52(pow2_mod_p(264));
/// And this takes a 2^260-domain element back to the 2^256 domain.
const OUT_OF: [u64; 5] = to_52(pow2_mod_p(256));

/// Whether this machine runs the kernels. `is_x86_feature_detected!` caches the probe.
pub(crate) fn available() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512ifma")
}

// ---------------------------------------------------------------------------
// Lane-parallel field arithmetic. Every function carries the target features so
// the intrinsics inline; callers must have checked [`available`].
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) fn splat(c: &[u64; 5]) -> V {
    [
        _mm512_set1_epi64(c[0] as i64),
        _mm512_set1_epi64(c[1] as i64),
        _mm512_set1_epi64(c[2] as i64),
        _mm512_set1_epi64(c[3] as i64),
        _mm512_set1_epi64(c[4] as i64),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) fn select(m: __mmask8, if_set: &V, otherwise: &V) -> V {
    let mut r = *otherwise;
    for j in 0..5 {
        r[j] = _mm512_mask_blend_epi64(m, otherwise[j], if_set[j]);
    }
    r
}

/// Montgomery product `a b / 2^260`. Inputs and output in `[0, 2p)`, limbs normalised.
/// The probe this is taken from checked it against a bignum reference on 221,920
/// products, edge values and 2000-step lazy chains included.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) fn mul(a: &V, b: &V) -> V {
    let z = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let k0 = _mm512_set1_epi64(K0 as i64);
    let p = splat(&P);
    let mut t = [z; 6];
    for &bi in b {
        for j in 0..5 {
            t[j] = _mm512_madd52lo_epu64(t[j], a[j], bi);
        }
        for j in 0..5 {
            t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], a[j], bi);
        }
        let m = _mm512_madd52lo_epu64(z, t[0], k0);
        for j in 0..5 {
            t[j] = _mm512_madd52lo_epu64(t[j], m, p[j]);
        }
        for j in 0..5 {
            t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], m, p[j]);
        }
        t[1] = _mm512_add_epi64(t[1], _mm512_srli_epi64::<52>(t[0]));
        t = [t[1], t[2], t[3], t[4], t[5], z];
    }
    for j in 0..4 {
        t[j + 1] = _mm512_add_epi64(t[j + 1], _mm512_srli_epi64::<52>(t[j]));
        t[j] = _mm512_and_si512(t[j], mask);
    }
    [t[0], t[1], t[2], t[3], t[4]]
}

/// `a^2 / 2^260`, the same value [`mul`] gives for `mul(a, a)` and under the same input
/// bounds, from 30 limb products instead of 50: the ten cross products are taken once and
/// doubled. The product is summed in ten columns first and reduced after, row by row as
/// in [`mul`], so the reduction is the same 55 products. No column overflows: each holds
/// at most twelve terms below 2^53 (doubled cross terms) before its carry is taken.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn sqr(a: &V) -> V {
    let z = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let k0 = _mm512_set1_epi64(K0 as i64);
    let p = splat(&P);
    let mut t = [z; 10];
    for i in 0..5 {
        for j in i + 1..5 {
            t[i + j] = _mm512_madd52lo_epu64(t[i + j], a[i], a[j]);
            t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], a[i], a[j]);
        }
    }
    for c in t.iter_mut() {
        *c = _mm512_add_epi64(*c, *c);
    }
    for i in 0..5 {
        t[2 * i] = _mm512_madd52lo_epu64(t[2 * i], a[i], a[i]);
        t[2 * i + 1] = _mm512_madd52hi_epu64(t[2 * i + 1], a[i], a[i]);
    }
    for i in 0..5 {
        let m = _mm512_madd52lo_epu64(z, t[i], k0);
        for j in 0..5 {
            t[i + j] = _mm512_madd52lo_epu64(t[i + j], m, p[j]);
        }
        for j in 0..5 {
            t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], m, p[j]);
        }
        t[i + 1] = _mm512_add_epi64(t[i + 1], _mm512_srli_epi64::<52>(t[i]));
    }
    let mut r = [t[5], t[6], t[7], t[8], t[9]];
    for j in 0..4 {
        r[j + 1] = _mm512_add_epi64(r[j + 1], _mm512_srli_epi64::<52>(r[j]));
        r[j] = _mm512_and_si512(r[j], mask);
    }
    r
}

/// `x - m` where that does not borrow, else `x`. Normalised limbs in and out.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn cond_sub(x: &V, m: &[u64; 5]) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut d = *x;
    let mut borrow = _mm512_setzero_si512();
    for j in 0..5 {
        let t = _mm512_sub_epi64(
            _mm512_sub_epi64(x[j], _mm512_set1_epi64(m[j] as i64)),
            borrow,
        );
        borrow = _mm512_srli_epi64::<63>(t);
        d[j] = _mm512_and_si512(t, mask);
    }
    let keep = _mm512_test_epi64_mask(borrow, borrow);
    select(keep, x, &d)
}

/// `a + b`, inputs and output in `[0, 2p)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) fn add(a: &V, b: &V) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut s = [_mm512_setzero_si512(); 5];
    let mut carry = _mm512_setzero_si512();
    for j in 0..5 {
        let t = _mm512_add_epi64(_mm512_add_epi64(a[j], b[j]), carry);
        carry = _mm512_srli_epi64::<52>(t);
        s[j] = if j < 4 { _mm512_and_si512(t, mask) } else { t };
    }
    cond_sub(&s, &P2)
}

/// `a - b` as `a + 2p - b`, inputs and output in `[0, 2p)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) fn sub(a: &V, b: &V) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut s = [_mm512_setzero_si512(); 5];
    let mut carry = _mm512_setzero_si512();
    for j in 0..5 {
        let t = _mm512_add_epi64(
            _mm512_sub_epi64(
                _mm512_add_epi64(a[j], _mm512_set1_epi64(P2[j] as i64)),
                b[j],
            ),
            carry,
        );
        // Arithmetic shift: a limb may go negative before the carry settles it.
        carry = _mm512_srai_epi64::<52>(t);
        s[j] = if j < 4 { _mm512_and_si512(t, mask) } else { t };
    }
    cond_sub(&s, &P2)
}

/// Lanes holding a multiple of `p`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn is_zero(x: &V) -> __mmask8 {
    let c = cond_sub(x, &P);
    let or = _mm512_or_si512(
        _mm512_or_si512(c[0], c[1]),
        _mm512_or_si512(_mm512_or_si512(c[2], c[3]), c[4]),
    );
    _mm512_cmpeq_epi64_mask(or, _mm512_setzero_si512())
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn load_lanes(cols: &[[u64; 8]; 5]) -> V {
    let mut v = [_mm512_setzero_si512(); 5];
    for j in 0..5 {
        // SAFETY: 8 u64 is 64 bytes, and the load is unaligned.
        v[j] = unsafe { _mm512_loadu_si512(cols[j].as_ptr() as *const _) };
    }
    v
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn store_lanes(v: &V) -> [[u64; 8]; 5] {
    let mut cols = [[0u64; 8]; 5];
    for j in 0..5 {
        // SAFETY: as in `load_lanes`.
        unsafe { _mm512_storeu_si512(cols[j].as_mut_ptr() as *mut _, v[j]) };
    }
    cols
}

/// Limbs `j..j+5` of eight rows of `base`, lane `l` at element offset `off[l]`.
///
/// # Safety
/// Every unmasked lane's `off + j + 4` must be in bounds of the allocation `base` points into.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn gather(base: *const u64, off: __m512i, m: __mmask8, j: usize) -> V {
    let z = _mm512_setzero_si512();
    let p = base.add(j) as *const i64;
    [
        _mm512_mask_i64gather_epi64::<8>(z, m, off, p),
        _mm512_mask_i64gather_epi64::<8>(z, m, off, p.add(1)),
        _mm512_mask_i64gather_epi64::<8>(z, m, off, p.add(2)),
        _mm512_mask_i64gather_epi64::<8>(z, m, off, p.add(3)),
        _mm512_mask_i64gather_epi64::<8>(z, m, off, p.add(4)),
    ]
}

/// # Safety
/// As [`gather`], for writes; unmasked lanes must not repeat an offset.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn scatter(base: *mut u64, off: __m512i, m: __mmask8, j: usize, v: &V) {
    let p = base.add(j) as *mut i64;
    for (l, vl) in v.iter().enumerate() {
        _mm512_mask_i64scatter_epi64::<8>(p.add(l), m, off, *vl);
    }
}

/// Eight `u32` indices times `row`, as 64-bit element offsets.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn row_offsets(idx: &[u32; 8], row: usize) -> __m512i {
    let mut off = [0u64; 8];
    for (o, &i) in off.iter_mut().zip(idx) {
        *o = i as u64 * row as u64;
    }
    // SAFETY: 8 u64 is 64 bytes, and the load is unaligned.
    unsafe { _mm512_loadu_si512(off.as_ptr() as *const _) }
}

// ---------------------------------------------------------------------------
// The two coordinate fields as lane vectors
// ---------------------------------------------------------------------------

/// Fq2 as two lane vectors, `c0 + c1 u` with `u^2 = -1`.
#[derive(Clone, Copy)]
pub(crate) struct V2(pub(crate) V, pub(crate) V);

/// The coordinate field of a group, eight elements a vector. Every method needs the
/// target features: callers must have checked [`available`].
pub(crate) trait Lanes: Copy + Send + Sync {
    /// u64 limbs per element, 5 for Fq and 10 for Fq2.
    const LIMBS: usize;
    type Raw: RawField;
    unsafe fn one() -> Self;
    unsafe fn mul(&self, o: &Self) -> Self;
    unsafe fn add(&self, o: &Self) -> Self;
    unsafe fn sub(&self, o: &Self) -> Self;
    unsafe fn is_zero(&self) -> __mmask8;
    unsafe fn select(m: __mmask8, if_set: &Self, otherwise: &Self) -> Self;
    /// Limbs `j..j + LIMBS` of eight rows, see [`gather`].
    unsafe fn gather(base: *const u64, off: __m512i, m: __mmask8, j: usize) -> Self;
    unsafe fn scatter(&self, base: *mut u64, off: __m512i, m: __mmask8, j: usize);
    /// Eight canonical 2^256-domain elements into the 2^260 domain.
    unsafe fn enter(xs: &[Self::Raw; 8]) -> Self;
    /// And back out, canonical.
    unsafe fn leave(&self) -> [Self::Raw; 8];
    /// Every lane's inverse, all lanes nonzero, through one scalar inversion.
    unsafe fn invert(&self) -> Self;
}

/// Reads a 2^260-domain integer `a = v 2^260` as an ark element, which is `v 2^4`.
fn lane_fq(cols: &[[u64; 8]; 5], l: usize) -> Fq {
    let limbs = [cols[0][l], cols[1][l], cols[2][l], cols[3][l], cols[4][l]];
    Fq::new_unchecked(BigInt::new(from_52(limbs)))
}

/// The inverse of [`lane_fq`]: a canonical ark element's limbs, as a lane.
fn put_lane(cols: &mut [[u64; 8]; 5], l: usize, x: &Fq) {
    let limbs = to_52(x.0 .0);
    for j in 0..5 {
        cols[j][l] = limbs[j];
    }
}

/// Montgomery's trick over eight ark elements of `v 2^4`, then a factor 2^8 turns
/// `v^-1 2^-4` into `v^-1 2^4`, which is `v^-1` in the 2^260 domain.
fn invert8<F: Field + From<u64>>(f: &[F; 8], inverse: impl Fn(F) -> F) -> [F; 8] {
    let mut prefix = [F::ONE; 8];
    let mut acc = F::ONE;
    for l in 0..8 {
        prefix[l] = acc;
        acc *= f[l];
    }
    let mut inv = inverse(acc) * F::from(256u64);
    let mut out = [F::ONE; 8];
    for l in (0..8).rev() {
        out[l] = inv * prefix[l];
        inv *= f[l];
    }
    out
}

/// [`Lanes::invert`] on `Fq` with nothing that follows the values: the lanes joined by
/// raw Montgomery products and the one inversion the constant-time safegcd of
/// [`RawFq::inv_ct`]. A lane that is a multiple of `p` zeroes every lane.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(crate) unsafe fn invert_secret(x: &V) -> V {
    let cols = store_lanes(&cond_sub(x, &P));
    // The limbs of `v 2^260` read as a 2^256-domain element are `v 2^4`.
    let f: [RawFq; 8] = core::array::from_fn(|l| {
        RawFq(from_52([
            cols[0][l], cols[1][l], cols[2][l], cols[3][l], cols[4][l],
        ]))
    });
    let mut prefix = [RawFq::ONE; 8];
    let mut acc = RawFq::ONE;
    for l in 0..8 {
        prefix[l] = acc;
        acc = acc.mul(f[l]);
    }
    // As `invert8`: `v^-1 2^-4` to `v^-1 2^4` by a factor 2^8, whose 2^256-domain limbs
    // are 2^264.
    const TWO_8: RawFq = RawFq(pow2_mod_p(264));
    let mut inv = acc.inv_ct().mul(TWO_8);
    let mut out = [[0u64; 8]; 5];
    for l in (0..8).rev() {
        let limbs = to_52(inv.mul(prefix[l]).0);
        for j in 0..5 {
            out[j][l] = limbs[j];
        }
        inv = inv.mul(f[l]);
    }
    load_lanes(&out)
}

impl Lanes for V {
    const LIMBS: usize = 5;
    type Raw = RawFq;
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn one() -> Self {
        splat(&ONE)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn mul(&self, o: &Self) -> Self {
        mul(self, o)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add(&self, o: &Self) -> Self {
        add(self, o)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn sub(&self, o: &Self) -> Self {
        sub(self, o)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn is_zero(&self) -> __mmask8 {
        is_zero(self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn select(m: __mmask8, if_set: &Self, otherwise: &Self) -> Self {
        select(m, if_set, otherwise)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn gather(base: *const u64, off: __m512i, m: __mmask8, j: usize) -> Self {
        gather(base, off, m, j)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn scatter(&self, base: *mut u64, off: __m512i, m: __mmask8, j: usize) {
        scatter(base, off, m, j, self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn enter(xs: &[RawFq; 8]) -> Self {
        let mut cols = [[0u64; 8]; 5];
        for (l, x) in xs.iter().enumerate() {
            let limbs = to_52(x.0);
            for j in 0..5 {
                cols[j][l] = limbs[j];
            }
        }
        mul(&load_lanes(&cols), &splat(&INTO))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn leave(&self) -> [RawFq; 8] {
        let cols = store_lanes(&cond_sub(&mul(self, &splat(&OUT_OF)), &P));
        let mut out = [RawFq::ZERO; 8];
        for (l, o) in out.iter_mut().enumerate() {
            *o = RawFq(from_52([
                cols[0][l], cols[1][l], cols[2][l], cols[3][l], cols[4][l],
            ]));
        }
        out
    }
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn invert(&self) -> Self {
        let cols = store_lanes(&cond_sub(self, &P));
        let mut f = [Fq::ZERO; 8];
        for (l, fl) in f.iter_mut().enumerate() {
            *fl = lane_fq(&cols, l);
        }
        let inv = invert8(&f, |x| {
            RawFq::from_fq(&x)
                .inv_vartime()
                .expect("inverse of zero")
                .to_fq()
        });
        let mut out = [[0u64; 8]; 5];
        for (l, il) in inv.iter().enumerate() {
            put_lane(&mut out, l, il);
        }
        load_lanes(&out)
    }
}

impl Lanes for V2 {
    const LIMBS: usize = 10;
    type Raw = RawFq2;
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn one() -> Self {
        V2(splat(&ONE), [_mm512_setzero_si512(); 5])
    }
    /// Karatsuba, three products, as `RawFq2::mul`. Without the target features, so it can
    /// be forced inline: a target-feature function cannot be, and LLVM kept this one out of
    /// line in every caller, 12.7% of a js_16x16_d32 proof on its own.
    #[inline(always)]
    unsafe fn mul(&self, o: &Self) -> Self {
        let v0 = mul(&self.0, &o.0);
        let v1 = mul(&self.1, &o.1);
        let s = mul(&add(&self.0, &self.1), &add(&o.0, &o.1));
        V2(sub(&v0, &v1), sub(&sub(&s, &v0), &v1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add(&self, o: &Self) -> Self {
        V2(add(&self.0, &o.0), add(&self.1, &o.1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn sub(&self, o: &Self) -> Self {
        V2(sub(&self.0, &o.0), sub(&self.1, &o.1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn is_zero(&self) -> __mmask8 {
        is_zero(&self.0) & is_zero(&self.1)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn select(m: __mmask8, if_set: &Self, otherwise: &Self) -> Self {
        V2(
            select(m, &if_set.0, &otherwise.0),
            select(m, &if_set.1, &otherwise.1),
        )
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn gather(base: *const u64, off: __m512i, m: __mmask8, j: usize) -> Self {
        V2(gather(base, off, m, j), gather(base, off, m, j + 5))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn scatter(&self, base: *mut u64, off: __m512i, m: __mmask8, j: usize) {
        scatter(base, off, m, j, &self.0);
        scatter(base, off, m, j + 5, &self.1);
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn enter(xs: &[RawFq2; 8]) -> Self {
        V2(V::enter(&xs.map(|x| x.c0)), V::enter(&xs.map(|x| x.c1)))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn leave(&self) -> [RawFq2; 8] {
        let (c0, c1) = (self.0.leave(), self.1.leave());
        let mut out = [RawFq2::ZERO; 8];
        for (l, o) in out.iter_mut().enumerate() {
            *o = RawFq2 {
                c0: c0[l],
                c1: c1[l],
            };
        }
        out
    }
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn invert(&self) -> Self {
        let (c0, c1) = (
            store_lanes(&cond_sub(&self.0, &P)),
            store_lanes(&cond_sub(&self.1, &P)),
        );
        // Both components carry the same 2^4, so the element is `v 2^4` as for Fq.
        let mut f = [Fq2::ZERO; 8];
        for (l, fl) in f.iter_mut().enumerate() {
            *fl = Fq2::new(lane_fq(&c0, l), lane_fq(&c1, l));
        }
        let inv = invert8(&f, |x| {
            RawFq2::from_fq2(&x)
                .inv_vartime()
                .expect("inverse of zero")
                .to_fq2()
        });
        let (mut o0, mut o1) = ([[0u64; 8]; 5], [[0u64; 8]; 5]);
        for (l, il) in inv.iter().enumerate() {
            put_lane(&mut o0, l, &il.c0);
            put_lane(&mut o1, l, &il.c1);
        }
        V2(load_lanes(&o0), load_lanes(&o1))
    }
}

/// The group-side glue: which lane field a group's coordinates live in.
trait IfmaCurve: RawCurve {
    type L: Lanes<Raw = Self::RF>;
}

impl IfmaCurve for G1 {
    type L = V;
}

impl IfmaCurve for G2 {
    type L = V2;
}

// ---------------------------------------------------------------------------
// Per-MSM base conversion
// ---------------------------------------------------------------------------

/// The bases the fill reads, `2 LIMBS` u64 each in the 2^260 domain, x then y: either the
/// scanned ones in fill order, row `k` holding `bases[scan.idx[k]]`, built per MSM, or a
/// [`PackedBases`](crate::PackedBases) of the whole query, row `i` holding `bases[i]`.
/// Read by every window, sequentially within a chunk.
pub(crate) struct Bases<'a> {
    rows: Cow<'a, [u64]>,
    /// Rows are in key order, so the fill indexes them by `scan.idx[k]`.
    keyed: bool,
}

/// Owned rows are in scan order, which follows which scalars were zero or one.
impl Drop for Bases<'_> {
    fn drop(&mut self) {
        if let Cow::Owned(v) = &mut self.rows {
            wipe(v);
        }
    }
}

/// Converts `idx.len()` bases into `out`.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn convert_bases<P: IfmaCurve>(bases: &[Affine<P>], idx: &[u32], out: &mut [u64]) {
    let w = P::L::LIMBS;
    let rows = out.as_mut_ptr();
    for (g, group) in idx.chunks(8).enumerate() {
        let mut xs = [P::RF::ZERO; 8];
        let mut ys = [P::RF::ZERO; 8];
        let mut lanes = [0u32; 8];
        for (l, &i) in group.iter().enumerate() {
            (xs[l], ys[l]) = P::raw_xy(&bases[i as usize]);
            lanes[l] = (8 * g + l) as u32;
        }
        let valid = (((1u16 << group.len()) - 1) & 0xff) as u8;
        let off = row_offsets(&lanes, 2 * w);
        P::L::enter(&xs).scatter(rows, off, valid, 0);
        P::L::enter(&ys).scatter(rows, off, valid, w);
    }
}

/// Entries per parallel conversion task.
const CONVERT_CHUNK: usize = 1 << 12;

/// Every base of a query in key order, for a [`PackedBases`](crate::PackedBases).
fn pack<P: IfmaCurve>(bases: &[Affine<P>]) -> Option<Vec<u64>>
where
    P::BaseField: Send + Sync,
{
    if !available() {
        return None;
    }
    // The pending list keeps the sign in bit 31 of the key index.
    assert!(bases.len() < NEG as usize);
    let row = 2 * P::L::LIMBS;
    let mut rows = vec![0u64; bases.len() * row];
    rows.par_chunks_mut(CONVERT_CHUNK * row)
        .enumerate()
        .for_each(|(c, out)| {
            let lo = (c * CONVERT_CHUNK) as u32;
            let idx: Vec<u32> = (lo..lo + (out.len() / row) as u32).collect();
            // SAFETY: `available` checked the features above, and `out` holds a row per
            // index. A base at infinity converts as its stored zero coordinates, a row
            // no scan reaches.
            unsafe { convert_bases::<P>(bases, &idx, out) }
        });
    Some(rows)
}

fn prepare<'a, P: IfmaCurve>(
    bases: &[Affine<P>],
    scan: &Prescan<P>,
    packed: Option<&'a [u64]>,
) -> Option<Bases<'a>>
where
    P::BaseField: Send + Sync,
{
    if !available() {
        return None;
    }
    if let Some(rows) = packed {
        debug_assert_eq!(rows.len(), bases.len() * 2 * P::L::LIMBS);
        return Some(Bases {
            rows: Cow::Borrowed(rows),
            keyed: true,
        });
    }
    // The pending list keeps the sign in bit 31 of the scan index.
    assert!(scan.idx.len() < NEG as usize);
    let row = 2 * P::L::LIMBS;
    let mut rows = vec![0u64; scan.idx.len() * row];
    rows.par_chunks_mut(CONVERT_CHUNK * row)
        .zip(scan.idx.par_chunks(CONVERT_CHUNK))
        // SAFETY: `available` checked the features above, and `out` holds a row per index.
        .for_each(|(out, idx)| unsafe { convert_bases::<P>(bases, idx, out) });
    Some(Bases {
        rows: Cow::Owned(rows),
        keyed: false,
    })
}

/// Fewest buckets a replica of the top window spans, which the vector running sum's eight
/// segments a group need.
const MIN_STRIDE: usize = 16;

/// Bucket indices window `window` of `c` bits can reach. Below the top window that is all
/// of them; the top one holds the scalar's last bits plus a carry, so for a scalar below
/// `r < 2^254` it reaches `(r - 1) >> (window c)` and no further: 98 of 4096 buckets at
/// c = 13.
fn live_buckets(window: usize, c: u32) -> usize {
    let n_buckets = 1usize << (c - 1);
    let shift = window * c as usize;
    if shift < 192 {
        return n_buckets;
    }
    let top = if shift < 256 {
        (Fr::MODULUS.0[3] >> (shift - 192)) as usize
    } else {
        0
    };
    (top + 1).min(n_buckets)
}

fn new_fill<'a, P: IfmaCurve>(
    prep: &'a Bases<'_>,
    bases: &'a [Affine<P>],
    scan: &'a Prescan<P>,
    window: usize,
    c: u32,
) -> Fill<'a, P> {
    let n_buckets = 1usize << (c - 1);
    let idx = (!prep.keyed).then_some(&scan.idx[..]);
    let mut fill = Fill::<P>::new(bases, idx, &prep.rows, n_buckets);
    // A window that reaches few of its buckets, the top one, spreads its points over
    // copies of the buckets it reaches, so a round is not mostly retries and side-bucket
    // additions; `settle` folds the copies back.
    let stride = live_buckets(window, c).next_power_of_two().max(MIN_STRIDE);
    if stride * 4 <= n_buckets {
        fill.stride = stride;
        fill.replicas = n_buckets / stride;
    }
    fill
}

/// [`window_fill`](crate::window_fill) into a [`Fill`].
fn fill_range<P: IfmaCurve>(
    fill: &mut Fill<'_, P>,
    scan: &Prescan<P>,
    range: core::ops::Range<usize>,
    window: usize,
    c: u32,
    work: Work,
) {
    let keyed = fill.idx.is_none();
    let (stride, spin) = (fill.stride, fill.replicas - 1);
    // See `window_fill`.
    let mut dummy = Xyzz::<P::RF>::ZERO;
    for k in range {
        let d = signed_digit(scan.bigints[k].as_ref(), window, c);
        if d == 0 {
            if work == Work::Constant {
                let (x, y) = P::raw_xy(&fill.bases[scan.idx[k] as usize]);
                dummy.madd(x, y);
            }
            continue;
        }
        let row = if keyed { scan.idx[k] } else { k as u32 };
        // The replica by scan position; `spin` is zero without replicas.
        let copy = (k & spin) * stride;
        if d > 0 {
            fill.insert(copy + (d - 1) as usize, row);
        } else {
            fill.insert(copy + (-d - 1) as usize, row | NEG);
        }
    }
    core::hint::black_box(&dummy);
}

/// [`merge_fills`](crate::merge_fills) and the running sum on radix-2^52 buckets: every
/// fill settled, the rest added into the first a bucket range per task, one reduction.
fn close<P: IfmaCurve>(mut fills: Vec<Fill<'_, P>>) -> Projective<P>
where
    P::BaseField: Send + Sync,
{
    fills.par_iter_mut().for_each(|fill| fill.settle());
    let Some((first, rest)) = fills.split_first_mut() else {
        return Projective::zero();
    };
    if !rest.is_empty() {
        let row = 2 * P::L::LIMBS;
        let rest = &*rest;
        first
            .buckets
            .par_chunks_mut(crate::REDUCE_CHUNK * row)
            .zip(first.occupied.par_chunks_mut(crate::REDUCE_CHUNK))
            .enumerate()
            .for_each(|(r, (dst, occ))| {
                let lo = r * crate::REDUCE_CHUNK;
                for other in rest {
                    let src = &other.buckets[lo * row..][..dst.len()];
                    let src_occ = &other.occupied[lo..][..occ.len()];
                    // SAFETY: a `Fill` exists only where `prepare` checked the CPU.
                    unsafe { merge_rows::<P::L>(dst, occ, src, src_occ) };
                }
            });
    }
    // SAFETY: as above.
    let sum = to_projective(&unsafe { first.running_sum_ifma() });
    // Each fill wipes its buckets as it drops, on the pool rather than this thread.
    fills.into_par_iter().for_each(drop);
    sum
}

/// `dst += src` bucket by bucket over one range of rows, the additions behind one
/// inversion: [`Fill::flush_ifma`]'s arithmetic with the point read from a bucket row.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn merge_rows<L: Lanes>(
    dst: &mut [u64],
    dst_occ: &mut [bool],
    src: &[u64],
    src_occ: &[bool],
) {
    let w = L::LIMBS;
    let row = 2 * w;
    let mut adds: Wiped<u32> = Wiped::new();
    for (j, &live) in src_occ.iter().enumerate() {
        if !live {
            continue;
        }
        if dst_occ[j] {
            adds.push(j as u32);
        } else {
            dst[j * row..][..row].copy_from_slice(&src[j * row..][..row]);
            dst_occ[j] = true;
        }
    }
    if adds.is_empty() {
        return;
    }
    let lanes = |g: usize| {
        let chunk = &adds[8 * g..(8 * g + 8).min(adds.len())];
        let mut idx = [0u32; 8];
        idx[..chunk.len()].copy_from_slice(chunk);
        let valid = (((1u16 << chunk.len()) - 1) & 0xff) as u8;
        (row_offsets(&idx, row), valid)
    };
    let groups = adds.len().div_ceil(8);
    let one = L::one();
    let mut acc = one;
    let mut saved: Wiped<L> = Wiped::with_capacity(groups * SAVED);
    let mut cancels: Wiped<u8> = Wiped::with_capacity(groups);
    for g in 0..groups {
        let (off, valid) = lanes(g);
        // The unmasked lanes address rows of both arrays, which have the same length.
        let bx = L::gather(dst.as_ptr(), off, valid, 0);
        let by = L::gather(dst.as_ptr(), off, valid, w);
        let px = L::gather(src.as_ptr(), off, valid, 0);
        let py = L::gather(src.as_ptr(), off, valid, w);
        let dx = px.sub(&bx);
        let mut num = py.sub(&by);
        let mut den = L::select(valid, &dx, &one);
        let same_x = dx.is_zero() & valid;
        let mut cancel = 0;
        if same_x != 0 {
            let dbl = same_x & num.is_zero();
            cancel = same_x & !dbl;
            if dbl != 0 {
                let xx = bx.mul(&bx);
                num = L::select(dbl, &xx.add(&xx).add(&xx), &num);
                den = L::select(dbl, &by.add(&by), &den);
            }
            den = L::select(cancel, &one, &den);
        }
        saved.extend_from_slice(&[acc, den, num, bx.add(&px), bx, by]);
        cancels.push(cancel);
        acc = acc.mul(&den);
    }
    let mut inv = acc.invert();
    for g in (0..groups).rev() {
        let s = &saved[g * SAVED..][..SAVED];
        let d_inv = inv.mul(&s[0]);
        inv = inv.mul(&s[1]);
        let lambda = s[2].mul(&d_inv);
        let x3 = lambda.mul(&lambda).sub(&s[3]);
        let y3 = lambda.mul(&s[4].sub(&x3)).sub(&s[5]);
        let (off, valid) = lanes(g);
        let cancel = cancels[g];
        // `adds` holds each row once, so the unmasked offsets are distinct.
        x3.scatter(dst.as_mut_ptr(), off, valid & !cancel, 0);
        y3.scatter(dst.as_mut_ptr(), off, valid & !cancel, w);
        for l in 0..8 {
            if cancel >> l & 1 != 0 {
                dst_occ[adds[8 * g + l] as usize] = false;
            }
        }
    }
}

macro_rules! ifma_fast_fill {
    ($cfg:ty) => {
        impl FastFill for $cfg {
            fn pack(bases: &[Affine<Self>]) -> Option<Vec<u64>> {
                pack(bases)
            }

            type Prepared<'a> = Bases<'a>;

            fn prepare<'a>(
                bases: &[Affine<Self>],
                scan: &Prescan<Self>,
                packed: Option<&'a [u64]>,
            ) -> Option<Bases<'a>> {
                prepare(bases, scan, packed)
            }

            type Ones = Ones<Self>;

            fn ones() -> Option<Ones<Self>> {
                Ones::new()
            }

            type Fill<'a> = Fill<'a, Self>;

            fn new_fill<'a>(
                prep: &'a Bases<'_>,
                bases: &'a [Affine<Self>],
                scan: &'a Prescan<Self>,
                window: usize,
                c: u32,
            ) -> Fill<'a, Self> {
                new_fill(prep, bases, scan, window, c)
            }

            fn fill(
                fill: &mut Fill<'_, Self>,
                scan: &Prescan<Self>,
                range: core::ops::Range<usize>,
                window: usize,
                c: u32,
                work: Work,
            ) {
                fill_range(fill, scan, range, window, c, work)
            }

            fn close(fills: Vec<Fill<'_, Self>>) -> Projective<Self> {
                close(fills)
            }
        }
    };
}

ifma_fast_fill!(G1);
ifma_fast_fill!(G2);

// ---------------------------------------------------------------------------
// The ones sum
// ---------------------------------------------------------------------------

/// Groups of eight a [`Ones`] holds before it halves them, the 1024 points of
/// [`OnesFold`](crate::OnesFold)'s buffer.
const ONES_GROUPS: usize = 128;

/// Groups left at the end that are not worth another inversion: a halving costs one
/// scalar inversion, about 6 us, and four groups are 32 mixed additions, about the same.
const ONES_MIN_GROUPS: usize = 4;

/// [`OnesFold`](crate::OnesFold) eight points a vector. The points enter the 2^260 domain
/// eight at a time as they arrive and stay there, structure of arrays, until `finish`, so a
/// point costs its two conversion products once however many halvings it goes through.
/// A halving adds group `i + half` into group `i` lane by lane behind one inversion, the
/// arithmetic of [`Fill::flush_ifma`] without the gathers.
// `IfmaCurve` stays private; only the two curve types reach `Ones` from outside.
#[allow(private_bounds)]
pub(crate) struct Ones<P: IfmaCurve> {
    sx: [P::RF; 8],
    sy: [P::RF; 8],
    staged: usize,
    gx: Wiped<P::L>,
    gy: Wiped<P::L>,
    saved: Wiped<P::L>,
    skips: Wiped<u8>,
    rest: Xyzz<P::RF>,
}

#[allow(private_bounds)]
impl<P: IfmaCurve> Ones<P> {
    /// `None` when the CPU has no IFMA.
    fn new() -> Option<Self> {
        if !available() {
            return None;
        }
        Some(Ones {
            sx: [P::RF::ZERO; 8],
            sy: [P::RF::ZERO; 8],
            staged: 0,
            gx: Wiped::new(),
            gy: Wiped::new(),
            saved: Wiped::new(),
            skips: Wiped::new(),
            rest: Xyzz::ZERO,
        })
    }

    #[inline(always)]
    fn add_point(&mut self, x: P::RF, y: P::RF) {
        self.sx[self.staged] = x;
        self.sy[self.staged] = y;
        self.staged += 1;
        if self.staged == 8 {
            // SAFETY: `new` checked the CPU.
            unsafe { self.push_group() };
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn push_group(&mut self) {
        self.staged = 0;
        if self.gx.len() == ONES_GROUPS {
            self.halve();
        }
        self.gx.push(P::L::enter(&self.sx));
        self.gy.push(P::L::enter(&self.sy));
    }

    /// Group `i` += group `i + half` for every `i` below `half`, an odd group out kept.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn halve(&mut self) {
        let g = self.gx.len();
        let half = g / 2;
        let one = P::L::one();
        let mut acc = one;
        self.saved.clear();
        self.skips.clear();
        for i in 0..half {
            let (lx, ly) = (self.gx[i], self.gy[i]);
            let (ux, uy) = (self.gx[i + half], self.gy[i + half]);
            let dx = ux.sub(&lx);
            let same_x = dx.is_zero();
            if same_x != 0 {
                // The same point twice or a point and its negative, as in `OnesFold`: the
                // upper point goes to `rest`, which knows both, and the lower one stays.
                let (xs, ys) = (ux.leave(), uy.leave());
                for l in 0..8 {
                    if same_x >> l & 1 != 0 {
                        self.rest.madd(xs[l], ys[l]);
                    }
                }
            }
            let den = P::L::select(same_x, &one, &dx);
            self.saved
                .extend_from_slice(&[acc, den, uy.sub(&ly), lx.add(&ux), lx, ly]);
            self.skips.push(same_x);
            acc = acc.mul(&den);
        }
        let mut inv = acc.invert();
        for i in (0..half).rev() {
            let s = &self.saved[i * SAVED..][..SAVED];
            let d_inv = inv.mul(&s[0]);
            inv = inv.mul(&s[1]);
            let lambda = s[2].mul(&d_inv);
            let x3 = lambda.mul(&lambda).sub(&s[3]);
            let y3 = lambda.mul(&s[4].sub(&x3)).sub(&s[5]);
            let skip = self.skips[i];
            self.gx[i] = P::L::select(skip, &s[4], &x3);
            self.gy[i] = P::L::select(skip, &s[5], &y3);
        }
        if g % 2 == 1 {
            self.gx[half] = self.gx[g - 1];
            self.gy[half] = self.gy[g - 1];
        }
        self.gx.truncate(g - half);
        self.gy.truncate(g - half);
    }

    fn finish_ifma(mut self) -> Projective<P> {
        // SAFETY: `new` checked the CPU.
        unsafe {
            while self.gx.len() > ONES_MIN_GROUPS {
                self.halve();
            }
            for (x, y) in self.gx.iter().zip(&self.gy) {
                for (x, y) in x.leave().into_iter().zip(y.leave()) {
                    self.rest.madd(x, y);
                }
            }
        }
        for l in 0..self.staged {
            self.rest.madd(self.sx[l], self.sy[l]);
        }
        to_projective(&self.rest)
    }
}

impl<P: IfmaCurve> OnesSum<P> for Ones<P> {
    #[inline(always)]
    fn add(&mut self, x: P::RF, y: P::RF) {
        self.add_point(x, y)
    }
    fn finish(self) -> Projective<P> {
        self.finish_ifma()
    }
}

// ---------------------------------------------------------------------------
// The fill
// ---------------------------------------------------------------------------

/// [`BatchFill`](crate::BatchFill) with radix-2^52 buckets. Only built from a [`Bases`],
/// which only [`prepare`] makes, after checking the CPU; that is what makes the `unsafe`
/// calls into the target-feature functions sound.
// `IfmaCurve` stays private, as for `Ones`.
#[allow(private_bounds)]
pub(crate) struct Fill<'a, P: IfmaCurve> {
    bases: &'a [Affine<P>],
    /// Row to key index, or `None` for rows already in key order.
    idx: Option<&'a [u32]>,
    rows: &'a [u64],
    /// `2 LIMBS` u64 per bucket, meaningful while `occupied`.
    buckets: Wiped<u64>,
    occupied: Wiped<bool>,
    busy: Wiped<bool>,
    /// The current round: bucket, and scan index with [`NEG`] for a negated point.
    pend_b: Wiped<u32>,
    pend_k: Wiped<u32>,
    retry: Wiped<(u32, u32)>,
    side: Option<SideBuckets<P::RF>>,
    /// Per group of eight: what the backward pass needs, [`SAVED`] vectors.
    saved: Wiped<P::L>,
    cancels: Wiped<u8>,
    batch: usize,
    /// Copies of the window's buckets, each `stride` buckets, that `settle` folds into the
    /// first; 1 and the whole array for a window that reaches all its buckets.
    replicas: usize,
    stride: usize,
}

/// Entries per round of [`Fill`]: an eighth of the buckets, at least 256 and at most 2048,
/// and at most half the buckets, which the busy map needs (see [`batch_size`](crate::batch_size)).
///
/// The portable fill's [`batch_size`](crate::batch_size) (half the buckets, at most 1024) is tuned for a round
/// whose arithmetic costs several times what it does here, so its conflict share, about the
/// batch over the bucket count, is what this fill pays for most: a conflicting entry waits a
/// round and every round pays a 2 us inversion and the busy-map traffic. Single-thread dense
/// G1 (`examples/zz_inv`) against that rule: 2^15 points (2048 buckets) 69-71 ms against
/// 77-78 at 256 entries; 2^13 24 against 25-29; 2^17 and 2^16 within noise; 2^18 and 2^20
/// 4% faster at 2048 than at 1024, and 4096 slower again. 64 entries at 2^12 cost 25% more.
fn ifma_batch(n_buckets: usize) -> usize {
    (n_buckets / 8).clamp(256, 2048).min(n_buckets / 2)
}

/// Groups of eight a round's forward pass prefetches ahead of the one it is on.
const PREFETCH: usize = 4;

/// Prefix product, denominator, numerator, `bx + px`, `bx`, `by`.
const SAVED: usize = 6;

#[allow(private_bounds)]
impl<'a, P: IfmaCurve> Fill<'a, P> {
    const W: usize = P::L::LIMBS;

    fn new(
        bases: &'a [Affine<P>],
        idx: Option<&'a [u32]>,
        rows: &'a [u64],
        n_buckets: usize,
    ) -> Self {
        let batch = ifma_batch(n_buckets);
        let cap = batch + batch / 2;
        Fill {
            bases,
            idx,
            rows,
            buckets: vec![0; n_buckets * 2 * Self::W].into(),
            occupied: vec![false; n_buckets].into(),
            busy: vec![false; n_buckets].into(),
            replicas: 1,
            stride: n_buckets,
            pend_b: Wiped::with_capacity(cap),
            pend_k: Wiped::with_capacity(cap),
            retry: Wiped::new(),
            side: None,
            saved: Wiped::with_capacity(cap.div_ceil(8) * SAVED),
            cancels: Wiped::with_capacity(cap.div_ceil(8)),
            batch,
        }
    }

    /// An empty bucket takes the point as is.
    fn set(&mut self, b: usize, k: u32) {
        let w = Self::W;
        let src = &self.rows[(k & !NEG) as usize * 2 * w..][..2 * w];
        let dst = &mut self.buckets[b * 2 * w..][..2 * w];
        dst[..w].copy_from_slice(&src[..w]);
        if k & NEG == 0 {
            dst[w..].copy_from_slice(&src[w..]);
        } else {
            // 2p - y per Fq component, and 0 for a zero component (an Fq2 y can have
            // one), so the result stays in [0, 2p).
            for (d, s) in dst[w..]
                .as_chunks_mut::<5>()
                .0
                .iter_mut()
                .zip(src[w..].as_chunks::<5>().0)
            {
                if s.iter().all(|&l| l == 0) {
                    d.fill(0);
                    continue;
                }
                let mut borrow = 0i64;
                for j in 0..5 {
                    let t = P2[j] as i64 - s[j] as i64 - borrow;
                    borrow = (t < 0) as i64;
                    d[j] = t as u64 & MASK;
                }
            }
        }
        self.occupied[b] = true;
    }

    /// See [`BatchFill::insert`](crate::BatchFill).
    fn insert(&mut self, b: usize, k: u32) {
        if !self.occupied[b] {
            self.set(b, k);
            return;
        }
        if self.busy[b] {
            self.retry.push((b as u32, k));
            if self.retry.len() >= self.batch {
                self.flush();
                self.reschedule();
            }
            return;
        }
        self.busy[b] = true;
        self.pend_b.push(b as u32);
        self.pend_k.push(k);
        if self.pend_b.len() >= self.batch {
            self.flush();
            self.reschedule();
        }
    }

    fn reschedule(&mut self) {
        while let Some((b, k)) = self.retry.pop() {
            let b = b as usize;
            if !self.occupied[b] {
                self.set(b, k);
            } else if self.busy[b] {
                let r = (k & !NEG) as usize;
                let i = self.idx.map_or(r, |idx| idx[r] as usize);
                let (x, y) = P::raw_xy(&self.bases[i]);
                let y = if k & NEG == 0 { y } else { y.neg() };
                self.side
                    .get_or_insert_with(|| SideBuckets::new(self.occupied.len()))
                    .entry(b)
                    .madd(x, y);
            } else {
                self.busy[b] = true;
                self.pend_b.push(b as u32);
                self.pend_k.push(k);
            }
        }
    }

    fn flush(&mut self) {
        // SAFETY: see the type's doc.
        unsafe { self.flush_ifma() }
    }

    /// [`BatchFill::flush`](crate::BatchFill), eight entries a vector.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn flush_ifma(&mut self) {
        let n = self.pend_b.len();
        if n == 0 {
            return;
        }
        let w = Self::W;
        let groups = n.div_ceil(8);
        self.saved.clear();
        self.cancels.clear();
        let one = P::L::one();
        let mut acc = one;
        // The bucket rows a round touches are scattered over the whole bucket array, a few
        // MiB on a wide window, so the gathers below wait on L2 or L3 without this.
        for i in 0..(PREFETCH * 8).min(n) {
            self.prefetch(i);
        }
        for g in 0..groups {
            for i in 8 * (g + PREFETCH)..(8 * (g + PREFETCH + 1)).min(n) {
                self.prefetch(i);
            }
            let (b_off, k_off, valid, neg) = self.group(g);
            // `group` offsets address whole rows of `buckets` and `rows`, and masks off the
            // lanes past the end of the round.
            let bk = self.buckets.as_ptr();
            let pt = self.rows.as_ptr();
            let bx = P::L::gather(bk, b_off, valid, 0);
            let by = P::L::gather(bk, b_off, valid, w);
            let px = P::L::gather(pt, k_off, valid, 0);
            let py = P::L::gather(pt, k_off, valid, w);
            let zero = one.sub(&one);
            let py = P::L::select(neg, &zero.sub(&py), &py);
            let dx = px.sub(&bx);
            let mut num = py.sub(&by);
            let mut den = P::L::select(valid, &dx, &one);
            let same_x = dx.is_zero() & valid;
            let mut cancel = 0;
            if same_x != 0 {
                // Rare: the scalar path's `Op::Dbl` and `Op::Cancel`, as lane masks.
                let dbl = same_x & num.is_zero();
                cancel = same_x & !dbl;
                if dbl != 0 {
                    let xx = bx.mul(&bx);
                    num = P::L::select(dbl, &xx.add(&xx).add(&xx), &num);
                    den = P::L::select(dbl, &by.add(&by), &den);
                }
                den = P::L::select(cancel, &one, &den);
            }
            self.saved
                .extend_from_slice(&[acc, den, num, bx.add(&px), bx, by]);
            self.cancels.push(cancel);
            acc = acc.mul(&den);
        }

        let mut inv = acc.invert();

        for g in (0..groups).rev() {
            let s = &self.saved[g * SAVED..][..SAVED];
            let d_inv = inv.mul(&s[0]);
            inv = inv.mul(&s[1]);
            let lambda = s[2].mul(&d_inv);
            let x3 = lambda.mul(&lambda).sub(&s[3]);
            let y3 = lambda.mul(&s[4].sub(&x3)).sub(&s[5]);
            let (b_off, _, valid, _) = self.group(g);
            let cancel = self.cancels[g];
            // A round holds each bucket at most once, so the unmasked offsets are distinct.
            let bk = self.buckets.as_mut_ptr();
            x3.scatter(bk, b_off, valid & !cancel, 0);
            y3.scatter(bk, b_off, valid & !cancel, w);
            let lo = 8 * g;
            for l in 0..(n - lo).min(8) {
                let b = self.pend_b[lo + l] as usize;
                self.busy[b] = false;
                if cancel >> l & 1 != 0 {
                    self.occupied[b] = false;
                }
            }
        }
        self.pend_b.clear();
        self.pend_k.clear();
    }

    /// Both cache lines of pending entry `i`'s bucket row and of its point row.
    #[inline(always)]
    fn prefetch(&self, i: usize) {
        let row = 2 * Self::W;
        let b = self.pend_b[i] as usize * row;
        let k = (self.pend_k[i] & !NEG) as usize * row;
        // SAFETY: a prefetch never faults, and both rows are in bounds of their arrays.
        unsafe {
            let bp = self.buckets.as_ptr().add(b) as *const i8;
            let kp = self.rows.as_ptr().add(k) as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(bp);
            _mm_prefetch::<_MM_HINT_T0>(bp.add(8 * row - 8));
            _mm_prefetch::<_MM_HINT_T0>(kp);
            _mm_prefetch::<_MM_HINT_T0>(kp.add(8 * row - 8));
        }
    }

    /// Bucket and point row offsets, live lanes and negated lanes of group `g`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn group(&self, g: usize) -> (__m512i, __m512i, __mmask8, __mmask8) {
        let lo = 8 * g;
        let len = (self.pend_b.len() - lo).min(8);
        let valid = (((1u16 << len) - 1) & 0xff) as u8;
        let row = _mm512_set1_epi64(2 * Self::W as i64);
        // SAFETY: the mask covers only the `len` entries from `lo`, which are in bounds;
        // masked-off lanes are not read and fault-suppressed.
        let (b, k) = unsafe {
            (
                _mm512_maskz_loadu_epi32(valid as u16, self.pend_b.as_ptr().add(lo) as *const _),
                _mm512_maskz_loadu_epi32(valid as u16, self.pend_k.as_ptr().add(lo) as *const _),
            )
        };
        let b = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(b));
        let k = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(k));
        let sign = _mm512_set1_epi64(NEG as i64);
        let neg = _mm512_test_epi64_mask(k, sign);
        let k = _mm512_andnot_si512(sign, k);
        (
            _mm512_mul_epu32(b, row),
            _mm512_mul_epu32(k, row),
            valid,
            neg,
        )
    }

    /// Flush the stragglers and fold the side buckets in, which leaves every bucket in
    /// the radix-2^52 rows.
    fn settle(&mut self) {
        self.flush();
        self.reschedule();
        self.flush();
        // SAFETY: see the type's doc.
        unsafe {
            self.fold_side_ifma();
            // The replicas, halving: the upper half of the copies into the lower half, one
            // inversion a level.
            let row = 2 * Self::W;
            while self.replicas > 1 {
                let half = self.replicas / 2 * self.stride;
                let (lo, hi) = self.buckets.split_at_mut(half * row);
                let (olo, ohi) = self.occupied.split_at_mut(half);
                merge_rows::<P::L>(lo, olo, &hi[..half * row], &ohi[..half]);
                self.buckets.truncate(half * row);
                self.occupied.truncate(half);
                self.busy.truncate(half);
                self.replicas /= 2;
            }
        }
    }
}

#[allow(private_bounds)]
impl<P: IfmaCurve> Fill<'_, P> {
    /// [`fold_side`](crate::fold_side) on the radix-2^52 buckets: the side buckets'
    /// points go affine behind one inversion, and only the buckets they land on leave the
    /// vector domain for the additions and come back.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn fold_side_ifma(&mut self) {
        let Some(side) = self.side.take() else {
            return;
        };
        let live: Wiped<usize> = (0..self.occupied.len())
            .filter(|&j| side.slot[j] != 0 && !side[j].is_zero())
            .collect();
        if live.is_empty() {
            return;
        }
        let mut inv: Wiped<P::RF> = live.iter().map(|&j| side[j].zzz).collect();
        crate::batch_invert::<P>(&mut inv);
        let w = Self::W;
        let lanes = |chunk: &[usize]| {
            let mut idx = [0u32; 8];
            for (i, &j) in idx.iter_mut().zip(chunk) {
                *i = j as u32;
            }
            let valid = (((1u16 << chunk.len()) - 1) & 0xff) as u8;
            (row_offsets(&idx, 2 * w), valid)
        };
        let mut xy = Wiped::from(vec![[P::RF::ZERO; 2]; live.len()]);
        let mut occ: Wiped<bool> = live.iter().map(|&j| self.occupied[j]).collect();
        for (c, chunk) in live.chunks(8).enumerate() {
            let (off, valid) = lanes(chunk);
            // The unmasked lanes address rows of `buckets`.
            let x = P::L::gather(self.buckets.as_ptr(), off, valid, 0).leave();
            let y = P::L::gather(self.buckets.as_ptr(), off, valid, w).leave();
            for l in 0..chunk.len() {
                xy[8 * c + l] = [x[l], y[l]];
            }
        }
        let points = live.iter().zip(&inv).enumerate().map(|(i, (&j, &izzz))| {
            let p = &side[j];
            (i, [p.x.mul(p.zz.mul(izzz).sqr()), p.y.mul(izzz)])
        });
        crate::add_points::<P>(&mut xy, &mut occ, points);
        for (c, chunk) in live.chunks(8).enumerate() {
            let (off, valid) = lanes(chunk);
            let (mut xs, mut ys) = ([P::RF::ZERO; 8], [P::RF::ZERO; 8]);
            for l in 0..chunk.len() {
                [xs[l], ys[l]] = xy[8 * c + l];
                self.occupied[chunk[l]] = occ[8 * c + l];
            }
            // `live` holds each bucket once, so the unmasked offsets are distinct.
            P::L::enter(&xs).scatter(self.buckets.as_mut_ptr(), off, valid, 0);
            P::L::enter(&ys).scatter(self.buckets.as_mut_ptr(), off, valid, w);
        }
    }

    /// [`segmented_running_sum`](crate::segmented_running_sum) on the radix-2^52 buckets,
    /// segment `8 g + l` in lane `l` of group `g`: per step every segment does
    /// `total += running` and `running += bucket` as two lane-parallel affine additions
    /// behind one inversion, the total reading the running sum from before the step. Only
    /// the per-segment results leave the vector domain, for the scalar fix-up.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn running_sum_ifma(&self) -> Xyzz<P::RF> {
        let n = self.occupied.len();
        let seg = crate::reduce_segment(n);
        let k = n / seg;
        debug_assert!(n.is_power_of_two() && k.is_multiple_of(8));
        let groups = k / 8;
        let w = Self::W;
        let row = 2 * w;
        let one = P::L::one();
        let zero = one.sub(&one);
        let (mut rx, mut ry) = (
            Wiped::from(vec![zero; groups]),
            Wiped::from(vec![zero; groups]),
        );
        let (mut tx, mut ty) = (
            Wiped::from(vec![zero; groups]),
            Wiped::from(vec![zero; groups]),
        );
        let (mut rocc, mut tocc) = (
            Wiped::from(vec![0u8; groups]),
            Wiped::from(vec![0u8; groups]),
        );
        // Per group: prefix, denominator, numerator, x sum, a.x, a.y for each side.
        let mut saved: Wiped<P::L> = Wiped::with_capacity(groups * 2 * SAVED);
        let mut upd: Wiped<(u8, u8)> = Wiped::with_capacity(groups);
        let lane_seg: [u64; 8] = core::array::from_fn(|l| (l * seg * row) as u64);
        // SAFETY: 8 u64 is 64 bytes, and the load is unaligned.
        let lane_seg = _mm512_loadu_si512(lane_seg.as_ptr() as *const _);
        let three = |x: &P::L| {
            let xx = x.mul(x);
            xx.add(&xx).add(&xx)
        };
        for t in 0..=seg {
            saved.clear();
            upd.clear();
            let (mut acc_t, mut acc_r) = (one, one);
            let mut work = false;
            for g in 0..groups {
                let (orx, ory, oro) = (rx[g], ry[g], rocc[g]);
                let (otx, oty, oto) = (tx[g], ty[g], tocc[g]);

                // Total side: `tot += run`, run as it was before this step.
                let first_t = oro & !oto;
                let add_t = oro & oto;
                let dx = orx.sub(&otx);
                let dy = ory.sub(&oty);
                let same = dx.is_zero() & add_t;
                let dbl_t = same & dy.is_zero();
                let cancel_t = same & !dbl_t;
                let upd_t = add_t & !cancel_t;
                let mut den_t = P::L::select(upd_t, &dx, &one);
                let mut num_t = dy;
                if dbl_t != 0 {
                    den_t = P::L::select(dbl_t, &oty.add(&oty), &den_t);
                    num_t = P::L::select(dbl_t, &three(&otx), &num_t);
                }
                tx[g] = P::L::select(first_t, &orx, &otx);
                ty[g] = P::L::select(first_t, &ory, &oty);
                tocc[g] = (oto | first_t) & !cancel_t;

                // Running side: `run += bucket`, the high bucket of the segment first; the
                // last step has none and only settles the totals.
                let mut upd_r = 0u8;
                let (mut den_r, mut num_r, mut sx_r) = (one, one, one);
                if t < seg {
                    let j0 = 8 * g * seg + seg - 1 - t;
                    let mut bocc = 0u8;
                    for l in 0..8 {
                        bocc |= (self.occupied[j0 + l * seg] as u8) << l;
                    }
                    if bocc != 0 {
                        let off = _mm512_add_epi64(lane_seg, _mm512_set1_epi64((j0 * row) as i64));
                        let bk = self.buckets.as_ptr();
                        let bx = P::L::gather(bk, off, bocc, 0);
                        let by = P::L::gather(bk, off, bocc, w);
                        let first_r = bocc & !oro;
                        let add_r = bocc & oro;
                        let dx = bx.sub(&orx);
                        let dy = by.sub(&ory);
                        let same = dx.is_zero() & add_r;
                        let dbl_r = same & dy.is_zero();
                        let cancel_r = same & !dbl_r;
                        upd_r = add_r & !cancel_r;
                        den_r = P::L::select(upd_r, &dx, &one);
                        num_r = dy;
                        if dbl_r != 0 {
                            den_r = P::L::select(dbl_r, &ory.add(&ory), &den_r);
                            num_r = P::L::select(dbl_r, &three(&orx), &num_r);
                        }
                        sx_r = bx.add(&orx);
                        rx[g] = P::L::select(first_r, &bx, &orx);
                        ry[g] = P::L::select(first_r, &by, &ory);
                        rocc[g] = (oro | first_r) & !cancel_r;
                    }
                }
                work |= (upd_t | upd_r) != 0;
                saved.extend_from_slice(&[
                    acc_t,
                    den_t,
                    num_t,
                    otx.add(&orx),
                    otx,
                    oty,
                    acc_r,
                    den_r,
                    num_r,
                    sx_r,
                    orx,
                    ory,
                ]);
                upd.push((upd_t, upd_r));
                acc_t = acc_t.mul(&den_t);
                acc_r = acc_r.mul(&den_r);
            }
            if !work {
                continue;
            }
            let inv = acc_t.mul(&acc_r).invert();
            let (mut inv_t, mut inv_r) = (inv.mul(&acc_r), inv.mul(&acc_t));
            for g in (0..groups).rev() {
                let s = &saved[g * 2 * SAVED..][..2 * SAVED];
                let (upd_t, upd_r) = upd[g];
                let d_t = inv_t.mul(&s[0]);
                inv_t = inv_t.mul(&s[1]);
                let d_r = inv_r.mul(&s[6]);
                inv_r = inv_r.mul(&s[7]);
                if upd_t != 0 {
                    let lambda = s[2].mul(&d_t);
                    let x3 = lambda.mul(&lambda).sub(&s[3]);
                    let y3 = lambda.mul(&s[4].sub(&x3)).sub(&s[5]);
                    tx[g] = P::L::select(upd_t, &x3, &tx[g]);
                    ty[g] = P::L::select(upd_t, &y3, &ty[g]);
                }
                if upd_r != 0 {
                    let lambda = s[8].mul(&d_r);
                    let x3 = lambda.mul(&lambda).sub(&s[9]);
                    let y3 = lambda.mul(&s[10].sub(&x3)).sub(&s[11]);
                    rx[g] = P::L::select(upd_r, &x3, &rx[g]);
                    ry[g] = P::L::select(upd_r, &y3, &ry[g]);
                }
            }
        }

        // The fix-up of `segmented_running_sums_at`, on the segments' results.
        let mut sum = Xyzz::<P::RF>::ZERO;
        let mut run = Wiped::with_capacity(k);
        let mut run_occ = Wiped::with_capacity(k);
        for g in 0..groups {
            let (x, y) = (tx[g].leave(), ty[g].leave());
            for l in 0..8 {
                if tocc[g] >> l & 1 != 0 {
                    sum.madd(x[l], y[l]);
                }
            }
            let (x, y) = (rx[g].leave(), ry[g].leave());
            for l in 0..8 {
                run.push([x[l], y[l]]);
                run_occ.push(rocc[g] >> l & 1 != 0);
            }
        }
        let mut owed = crate::segmented_running_sum::<P>(&run[1..], &run_occ[1..]);
        for _ in 0..seg.trailing_zeros() {
            owed = owed.dbl();
        }
        sum.add_assign(&owed);
        sum
    }
}

mod fixed;
pub(crate) use fixed::mul_fixed_g1;

#[cfg(test)]
mod tests;
