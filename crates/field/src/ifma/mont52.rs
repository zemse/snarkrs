//! The radix-2^52 Montgomery core of the AVX-512 IFMA kernels, eight elements a vector:
//! five 52-bit limbs an element, one element a 64-bit lane, values lazy in `[0, 2m)` with
//! `4m < 2^260`, products by `R' = 2^260`. BN254's NTT (on `Fr`) and BN254's MSM and
//! ladders (on `Fq`) run on it; BLS12-381's kernels have their own lazy-reduction shapes
//! and share only the limb moves.
//!
//! Every function carries the target features so the intrinsics inline; callers must have
//! checked [`super::cpu`].

// Safety, for every function here: the CPU has AVX-512F and AVX-512 IFMA.
#![allow(clippy::needless_range_loop, clippy::missing_safety_doc)]

use core::arch::x86_64::*;

/// Five radix-2^52 limbs, eight lanes.
pub type V = [__m512i; 5];

pub const MASK: u64 = (1 << 52) - 1;

/// A 256-bit value in radix 2^52.
pub const fn to_52(x: [u64; 4]) -> [u64; 5] {
    [
        x[0] & MASK,
        (x[0] >> 52 | x[1] << 12) & MASK,
        (x[1] >> 40 | x[2] << 24) & MASK,
        (x[2] >> 28 | x[3] << 36) & MASK,
        x[3] >> 16,
    ]
}

/// `2p` for a `p` below 2^255.
pub const fn twice(p: [u64; 4]) -> [u64; 4] {
    [
        p[0] << 1,
        p[1] << 1 | p[0] >> 63,
        p[2] << 1 | p[1] >> 63,
        p[3] << 1 | p[2] >> 63,
    ]
}

/// `-m^{-1} mod 2^52` for an odd `m` whose low limb is `m0`, by Newton's iteration on the
/// 2-adic inverse.
pub const fn k0(m0: u64) -> u64 {
    let mut inv: u64 = 1;
    let mut i = 0;
    while i < 7 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg() & MASK
}

/// A modulus below 2^254 the core reduces by: its limbs, twice them, and `K0`.
pub trait Modulus52 {
    const P: [u64; 5];
    const P2: [u64; 5];
    const K0: u64;
}

/// BN254's scalar field `r`.
pub struct Bn254Fr;
impl Modulus52 for Bn254Fr {
    const P: [u64; 5] = to_52(crate::raw::FR_MOD);
    const P2: [u64; 5] = to_52(twice(crate::raw::FR_MOD));
    const K0: u64 = k0(crate::raw::FR_MOD[0]);
}

/// BN254's base field `q`.
pub struct Bn254Fq;
impl Modulus52 for Bn254Fq {
    const P: [u64; 5] = to_52(crate::raw::FQ_MOD);
    const P2: [u64; 5] = to_52(twice(crate::raw::FQ_MOD));
    const K0: u64 = k0(crate::raw::FQ_MOD[0]);
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn splat(c: &[u64; 5]) -> V {
    c.map(|x| _mm512_set1_epi64(x as i64))
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn select(m: __mmask8, if_set: &V, otherwise: &V) -> V {
    let mut r = *otherwise;
    for j in 0..5 {
        r[j] = _mm512_mask_blend_epi64(m, otherwise[j], if_set[j]);
    }
    r
}

/// Montgomery product `a b / 2^260`. Inputs and output in `[0, 2m)`, limbs normalised.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn mul<M: Modulus52>(a: &V, b: &V) -> V {
    let z = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let k0 = _mm512_set1_epi64(M::K0 as i64);
    let p = splat(&M::P);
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
pub fn sqr<M: Modulus52>(a: &V) -> V {
    let z = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let k0 = _mm512_set1_epi64(M::K0 as i64);
    let p = splat(&M::P);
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
pub fn cond_sub(x: &V, m: &[u64; 5]) -> V {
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

/// `a + b`, inputs and output in `[0, 2m)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn add<M: Modulus52>(a: &V, b: &V) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut s = [_mm512_setzero_si512(); 5];
    let mut carry = _mm512_setzero_si512();
    for j in 0..5 {
        let t = _mm512_add_epi64(_mm512_add_epi64(a[j], b[j]), carry);
        carry = _mm512_srli_epi64::<52>(t);
        s[j] = if j < 4 { _mm512_and_si512(t, mask) } else { t };
    }
    cond_sub(&s, &M::P2)
}

/// `a - b` as `a + 2m - b`, inputs and output in `[0, 2m)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn sub<M: Modulus52>(a: &V, b: &V) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut s = [_mm512_setzero_si512(); 5];
    let mut carry = _mm512_setzero_si512();
    for j in 0..5 {
        let t = _mm512_add_epi64(
            _mm512_sub_epi64(
                _mm512_add_epi64(a[j], _mm512_set1_epi64(M::P2[j] as i64)),
                b[j],
            ),
            carry,
        );
        // Arithmetic shift: a limb may go negative before the carry settles it.
        carry = _mm512_srai_epi64::<52>(t);
        s[j] = if j < 4 { _mm512_and_si512(t, mask) } else { t };
    }
    cond_sub(&s, &M::P2)
}

/// Four 64-bit limb vectors (lane `t` = element `t`'s limb) into radix 2^52.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn split_52(l: [__m512i; 4]) -> V {
    let m = _mm512_set1_epi64(MASK as i64);
    [
        _mm512_and_si512(l[0], m),
        _mm512_and_si512(
            _mm512_or_si512(_mm512_srli_epi64::<52>(l[0]), _mm512_slli_epi64::<12>(l[1])),
            m,
        ),
        _mm512_and_si512(
            _mm512_or_si512(_mm512_srli_epi64::<40>(l[1]), _mm512_slli_epi64::<24>(l[2])),
            m,
        ),
        _mm512_and_si512(
            _mm512_or_si512(_mm512_srli_epi64::<28>(l[2]), _mm512_slli_epi64::<36>(l[3])),
            m,
        ),
        _mm512_srli_epi64::<16>(l[3]),
    ]
}

/// Four registers of two elements each (`r[k]` = elements `2k, 2k + 1`, limbs in order)
/// into four limb vectors.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn deinterleave(r: [__m512i; 4]) -> [__m512i; 4] {
    let ia = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let ib = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let lo = _mm512_set_epi64(11, 10, 9, 8, 3, 2, 1, 0);
    let hi = _mm512_set_epi64(15, 14, 13, 12, 7, 6, 5, 4);
    let t0 = _mm512_permutex2var_epi64(r[0], ia, r[1]);
    let t1 = _mm512_permutex2var_epi64(r[0], ib, r[1]);
    let t2 = _mm512_permutex2var_epi64(r[2], ia, r[3]);
    let t3 = _mm512_permutex2var_epi64(r[2], ib, r[3]);
    [
        _mm512_permutex2var_epi64(t0, lo, t2),
        _mm512_permutex2var_epi64(t0, hi, t2),
        _mm512_permutex2var_epi64(t1, lo, t3),
        _mm512_permutex2var_epi64(t1, hi, t3),
    ]
}

/// The inverse of [`deinterleave`].
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
pub fn interleave(l: [__m512i; 4]) -> [__m512i; 4] {
    let ia = _mm512_set_epi64(13, 9, 5, 1, 12, 8, 4, 0);
    let ib = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
    let lo = _mm512_set_epi64(11, 10, 9, 8, 3, 2, 1, 0);
    let hi = _mm512_set_epi64(15, 14, 13, 12, 7, 6, 5, 4);
    let t0 = _mm512_permutex2var_epi64(l[0], lo, l[1]);
    let t2 = _mm512_permutex2var_epi64(l[0], hi, l[1]);
    let t1 = _mm512_permutex2var_epi64(l[2], lo, l[3]);
    let t3 = _mm512_permutex2var_epi64(l[2], hi, l[3]);
    [
        _mm512_permutex2var_epi64(t0, ia, t1),
        _mm512_permutex2var_epi64(t0, ib, t1),
        _mm512_permutex2var_epi64(t2, ia, t3),
        _mm512_permutex2var_epi64(t2, ib, t3),
    ]
}
