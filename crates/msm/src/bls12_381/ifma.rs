//! The BLS12-381 bucket fill on AVX-512 IFMA, eight entries per vector, for both groups.
//!
//! Chosen at run time ([`available`]), so a generic x86_64 build carries it and a machine
//! without the extension never executes an instruction of it. The scheduling (busy map,
//! retries, round size) is [`BucketFill`](snarkrs_field::bls12_381::fill::BucketFill)'s
//! line for line, except that an entry that one sends to an XYZZ side bucket goes into a
//! spare affine row of its bucket here (`Spill`), by the same batched addition, and the
//! spare rows are added into their buckets at the end. A window sum is the scalar fill's
//! point either way. The running sum over the buckets runs eight ranges of them a vector
//! (`sum`), which leaves that point in another XYZZ form than the scalar fill's one range
//! does.
//!
//! The base field is BLS12-381 Fq in radix 2^52, eight limbs per element, one element per
//! 64-bit lane (G2's Fq2 is two such vectors, Karatsuba as in `RawFq2`), Montgomery with
//! R = 2^416 against the scalar path's 2^384. Values are lazy: a product takes any inputs
//! below `2^17 p` and lands below `2p`, so sums and differences are not reduced, only
//! carried (a difference adds a multiple of `p` that covers its subtrahend), and each
//! formula states the multiple of `p` its result stays under. A bucket's coordinates are
//! folded back under a fixed multiple once a round, from their top limb. The bases are
//! converted once per key ([`pack_parts`]) to canonical rows, and the buckets live as radix-2^52
//! rows for the whole range: the running sum reads them as they are.
//!
//! A flush walks the pending entries in groups of eight, lane `l` of group `g` holding
//! entry `8g + l`, so the forward prefix product is eight interleaved chains, one per lane.
//! The chains run in Fq for both groups: a G2 denominator goes in as its norm and its
//! inverse comes back as the conjugate over that. The eight chain totals are inverted
//! together (one scalar inversion) and the backward pass recovers each entry's inverse
//! lane-parallel. Doublings and cancellations are lane masks: a doubling swaps in `3x^2`
//! over `2y` (the result formulas are shared, since `px == bx` there), a cancellation
//! contributes ONE and writes its bucket's old row back.

use core::arch::x86_64::*;
use std::sync::OnceLock;

use ark_ec::short_weierstrass::Affine;
use ark_ff::{BigInt, Field};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::{glv_endo, BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{BlsField, RawFq, RawFq2, FQ_MOD, FQ_N0};
use snarkrs_field::bls12_381::{g1, g2, Fq};

use super::{signed_digit, BasesView, Work};
use crate::wipe::Wiped;

pub(crate) type V = [__m512i; N];

/// Limbs per Fq element.
const N: usize = 8;
const MASK: u64 = (1 << 52) - 1;
/// Set on a slot index in the pending list when the point enters negated.
const NEG: u32 = 1 << 31;
/// A bucket's state: it holds a point, and it is in the current round.
const OCCUPIED: u8 = 1;
const BUSY: u8 = 2;

const fn to_52(x: [u64; 6]) -> [u64; N] {
    let mut l = [0u64; N];
    let mut j = 0;
    while j < N {
        let (w, s) = (52 * j / 64, 52 * j % 64);
        let mut v = x[w] >> s;
        if s > 12 && w + 1 < 6 {
            v |= x[w + 1] << (64 - s);
        }
        l[j] = v & MASK;
        j += 1;
    }
    l
}

/// Inverse of [`to_52`] for normalised limbs of a value below 2^384.
const fn from_52(l: [u64; N]) -> [u64; 6] {
    let mut x = [0u64; 6];
    let mut j = 0;
    while j < N {
        let (w, s) = (52 * j / 64, 52 * j % 64);
        x[w] |= l[j] << s;
        if s > 12 && w + 1 < 6 {
            x[w + 1] |= l[j] >> (64 - s);
        }
        j += 1;
    }
    x
}

const fn sub_6(a: [u64; 6], b: [u64; 6]) -> [u64; 6] {
    let mut r = [0u64; 6];
    let mut borrow = 0u64;
    let mut j = 0;
    while j < 6 {
        let t = (a[j] as u128)
            .wrapping_sub(b[j] as u128)
            .wrapping_sub(borrow as u128);
        r[j] = t as u64;
        borrow = (t >> 127) as u64;
        j += 1;
    }
    r
}

const fn twice(x: [u64; 6]) -> [u64; 6] {
    [
        x[0] << 1,
        x[1] << 1 | x[0] >> 63,
        x[2] << 1 | x[1] >> 63,
        x[3] << 1 | x[2] >> 63,
        x[4] << 1 | x[3] >> 63,
        x[5] << 1 | x[4] >> 63,
    ]
}

/// `2^e mod p` by repeated doubling; compile time only.
const fn pow2_mod_p(e: u32) -> [u64; 6] {
    let mut x = [1u64, 0, 0, 0, 0, 0];
    let mut i = 0;
    while i < e {
        // x < p < 2^381, so the doubling cannot carry out of limb 5.
        let y = twice(x);
        let mut ge = true;
        let mut j = 6;
        while j > 0 {
            j -= 1;
            if y[j] != FQ_MOD[j] {
                ge = y[j] > FQ_MOD[j];
                break;
            }
        }
        x = if ge { sub_6(y, FQ_MOD) } else { y };
        i += 1;
    }
    x
}

const P: [u64; N] = to_52(FQ_MOD);
const P2: [u64; N] = MULT[2];

/// The largest multiple of `p` the lazy arithmetic names.
const MULTIPLES: usize = 32;

/// `c p` for `c` up to [`MULTIPLES`], limbs normalised.
const MULT: [[u64; N]; MULTIPLES + 1] = {
    let mut m = [[0u64; N]; MULTIPLES + 1];
    let mut c = 1;
    while c <= MULTIPLES {
        let mut carry = 0;
        let mut j = 0;
        while j < N {
            let t = m[c - 1][j] + P[j] + carry;
            m[c][j] = t & MASK;
            carry = t >> 52;
            j += 1;
        }
        assert!(carry == 0);
        c += 1;
    }
    m
};

/// [`MULT`] with `2^e` lent to every limb below the top one out of the limb above, so that
/// `a + c p - b` can be taken limb by limb without a limb going negative: `b`'s low limbs
/// are below `2^e` and `b` is below `(c - 1) p`, which the top limb covers.
const fn lent(e: u32) -> [[u64; N]; MULTIPLES + 1] {
    let mut m = MULT;
    let h = 1u64 << (e - 52);
    let mut c = 1;
    while c <= MULTIPLES {
        m[c][0] += 1 << e;
        let mut j = 1;
        while j < N - 1 {
            m[c][j] += (1 << e) - h;
            j += 1;
        }
        m[c][N - 1] -= h;
        assert!(m[c][N - 1] >= MULT[c - 1][N - 1]);
        c += 1;
    }
    m
}

/// `LENT[t - 1][c]` is `c p` to subtract the uncarried sum of `t` normalised values from.
const LENT: [[[u64; N]; MULTIPLES + 1]; 3] = [lent(52), lent(53), lent(54)];
/// And this is `c p` to subtract a wide product, or the uncarried sum of two, from.
const LENT_WIDE: [[u64; N]; MULTIPLES + 1] = lent(60);
/// `-p^{-1} mod 2^52`.
const K0: u64 = FQ_N0 & MASK;
/// 1 in the 2^416 domain.
const ONE: [u64; N] = to_52(pow2_mod_p(416));
/// Multiplying a 2^384-domain element by this lands it in the 2^416 domain.
const INTO: [u64; N] = to_52(pow2_mod_p(448));
/// And this takes a 2^416-domain element back to the 2^384 domain.
const OUT_OF: [u64; N] = to_52(pow2_mod_p(384));

/// Whether this machine runs the kernels, probed once. `G16_BLS_MSM_IFMA=0` keeps the
/// scalar fill, for A/B timing in one binary; it is read once a process, when the first
/// key's bases are built, so changing it later does not switch the fill.
pub(crate) fn available() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512ifma")
            && std::env::var_os("G16_BLS_MSM_IFMA").is_none_or(|v| v != "0")
    })
}

// ---------------------------------------------------------------------------
// Lane-parallel field arithmetic. Every function carries the target features so
// the intrinsics inline; callers must have checked [`available`].
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn splat(c: &[u64; N]) -> V {
    let mut v = [_mm512_setzero_si512(); N];
    for j in 0..N {
        v[j] = _mm512_set1_epi64(c[j] as i64);
    }
    v
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn select(m: __mmask8, if_set: &V, otherwise: &V) -> V {
    let mut r = *otherwise;
    for j in 0..N {
        r[j] = _mm512_mask_blend_epi64(m, otherwise[j], if_set[j]);
    }
    r
}

/// Row `i` of the product `a b` into columns `i..=i + 8`.
#[inline(always)]
unsafe fn product_row(t: &mut [__m512i; 2 * N], a: &V, b: &V, i: usize) {
    for j in 0..N {
        t[i + j] = _mm512_madd52lo_epu64(t[i + j], a[j], b[i]);
    }
    for j in 0..N {
        t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], a[j], b[i]);
    }
}

/// Montgomery row `i`: adds `m p 2^(52 i)` with `m` clearing column `i`, into columns
/// `i + 1..=i + 8`. The column's low 52 bits cancel against `m p[0]`, so its carry is
/// `(t + 2^52 - 1) >> 52`, which does not wait for `m`; `round` says the caller has not
/// already put that `2^52 - 1` into the column.
#[inline(always)]
unsafe fn reduce_row(t: &mut [__m512i; 2 * N], i: usize, round: bool) {
    let p = splat(&P);
    let k0 = _mm512_set1_epi64(K0 as i64);
    let (m, c) = if round {
        let mask = _mm512_set1_epi64(MASK as i64);
        (
            _mm512_madd52lo_epu64(_mm512_setzero_si512(), t[i], k0),
            _mm512_srli_epi64::<52>(_mm512_add_epi64(t[i], mask)),
        )
    } else {
        // (t + 2^52 - 1) k0 = t k0 - k0 mod 2^52, and later products read 52 bits of m.
        (
            _mm512_madd52lo_epu64(k0, t[i], k0),
            _mm512_srli_epi64::<52>(t[i]),
        )
    };
    let c = _mm512_madd52lo_epu64(c, m, p[1]);
    t[i + 1] = _mm512_madd52hi_epu64(t[i + 1], m, p[0]);
    t[i + 1] = _mm512_add_epi64(t[i + 1], c);
    for j in 2..N {
        t[i + j] = _mm512_madd52lo_epu64(t[i + j], m, p[j]);
    }
    for j in 1..N {
        t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], m, p[j]);
    }
}

/// Montgomery product `a b / 2^416` with its limbs not carried, each below 2^58: for
/// normalised inputs below `2^17 p` the value is below `2p` (it is under
/// `p + a b / 2^416`, and `p < 2^381`). The rows are written out one by one so the sixteen
/// columns stay in registers, each product row a row ahead of the reduction it feeds. A
/// column takes at most 32 terms below 2^52, the rounding constant and a carry.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn mul_wide(a: &V, b: &V) -> V {
    let mut t = [_mm512_setzero_si512(); 2 * N];
    for c in &mut t[..N] {
        *c = _mm512_set1_epi64(MASK as i64);
    }
    // SAFETY: the target features are this function's.
    unsafe {
        product_row(&mut t, a, b, 0);
        macro_rules! rows {
            ($($i:literal)*) => { $(
                if $i + 1 < N {
                    product_row(&mut t, a, b, $i + 1);
                }
                reduce_row(&mut t, $i, false);
            )* };
        }
        rows!(0 1 2 3 4 5 6 7);
    }
    let mut r = [_mm512_setzero_si512(); N];
    r.copy_from_slice(&t[N..]);
    r
}

/// [`mul_wide`], normalised.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn mul(a: &V, b: &V) -> V {
    carry(&mul_wide(a, b))
}

/// `a^2 / 2^416` as [`mul_wide`] gives it for `mul_wide(a, a)`, limb bound and all, from
/// 36 limb products instead of 64: the 28 cross products are taken once and doubled.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn sqr_wide(a: &V) -> V {
    let mut t = [_mm512_setzero_si512(); 2 * N];
    for i in 0..N {
        for j in i + 1..N {
            t[i + j] = _mm512_madd52lo_epu64(t[i + j], a[i], a[j]);
        }
        for j in i + 1..N {
            t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], a[i], a[j]);
        }
    }
    for c in &mut t[1..2 * N - 1] {
        *c = _mm512_add_epi64(*c, *c);
    }
    for i in 0..N {
        t[2 * i] = _mm512_madd52lo_epu64(t[2 * i], a[i], a[i]);
        t[2 * i + 1] = _mm512_madd52hi_epu64(t[2 * i + 1], a[i], a[i]);
    }
    // SAFETY: the target features are this function's.
    unsafe {
        macro_rules! rows {
            ($($i:literal)*) => { $( reduce_row(&mut t, $i, true); )* };
        }
        rows!(0 1 2 3 4 5 6 7);
    }
    let mut r = [_mm512_setzero_si512(); N];
    r.copy_from_slice(&t[N..]);
    r
}

/// [`sqr_wide`], normalised.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn sqr(a: &V) -> V {
    carry(&sqr_wide(a))
}

/// `x - m` where that does not borrow, else `x`. Normalised limbs in and out.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn cond_sub(x: &V, m: &[u64; N]) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut d = *x;
    let mut borrow = _mm512_setzero_si512();
    for j in 0..N {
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

/// The canonical form of a normalised value below `16 p`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn reduce(x: &V) -> V {
    let x = cond_sub(x, &MULT[8]);
    let x = cond_sub(&x, &MULT[4]);
    cond_sub(&cond_sub(&x, &MULT[2]), &P)
}

/// Normalises the limbs of a non-negative value below 2^416 whose limbs may be anything
/// in `(-2^62, 2^62)`: a wide product, an uncarried sum or difference.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn carry(x: &V) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut r = *x;
    for j in 0..N - 1 {
        r[j + 1] = _mm512_add_epi64(r[j + 1], _mm512_srai_epi64::<52>(r[j]));
        r[j] = _mm512_and_si512(r[j], mask);
    }
    r
}

/// `a + b` limb by limb, not carried: an operand for [`add`], [`sub`] and [`sub_fold`].
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn add_lazy(a: &V, b: &V) -> V {
    let mut s = *a;
    for j in 0..N {
        s[j] = _mm512_add_epi64(a[j], b[j]);
    }
    s
}

/// `a + b`, normalised and not reduced.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn add(a: &V, b: &V) -> V {
    carry(&add_lazy(a, b))
}

/// `a + k - b` limb by limb, not carried, for `k` a row of [`LENT`] or [`LENT_WIDE`].
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn diff(a: &V, b: &V, k: &[u64; N]) -> V {
    let mut d = *a;
    for j in 0..N {
        d[j] = _mm512_sub_epi64(_mm512_add_epi64(a[j], _mm512_set1_epi64(k[j] as i64)), b[j]);
    }
    d
}

/// `a - b` as `a + c p - b`, normalised: `b` normalised and below `(c - 1) p`, `a` lazy
/// or wide.
/// The result is below `a + c p`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn sub(a: &V, b: &V, c: usize) -> V {
    carry(&diff(a, b, &LENT[0][c]))
}

/// `a + k - b` as [`diff`], less `s p` where the top limb shows the value is at least
/// that, normalised. The top limb is read before the carries, which can only add one to
/// it, so a result that kept its `s p` is below `(s + 1) p`: the result is below the
/// larger of that and `a + k - s p`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn sub_fold(a: &V, b: &V, k: &[u64; N], s: usize) -> V {
    let mut t = diff(a, b, k);
    let top = _mm512_add_epi64(t[N - 1], _mm512_srli_epi64::<52>(t[N - 2]));
    let over = _mm512_cmpge_epu64_mask(top, _mm512_set1_epi64(MULT[s][N - 1] as i64 + 1));
    for j in 0..N {
        t[j] = _mm512_mask_sub_epi64(t[j], over, t[j], _mm512_set1_epi64(MULT[s][j] as i64));
    }
    carry(&t)
}

/// `2p - y` in the lanes of `m` and `y` in the others, not carried; `y` canonical.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn neg_where(m: __mmask8, y: &V) -> V {
    let mut r = *y;
    for j in 0..N {
        r[j] = _mm512_mask_sub_epi64(y[j], m, _mm512_set1_epi64(LENT[0][2][j] as i64), y[j]);
    }
    r
}

/// Lanes holding a multiple of `p`; limbs normalised, the value below `32 p`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn is_zero(x: &V) -> __mmask8 {
    let mut zero = 0;
    for m in &MULT[..MULTIPLES] {
        let mut eq = 0xff;
        for j in 0..N {
            eq = _mm512_mask_cmpeq_epi64_mask(eq, x[j], _mm512_set1_epi64(m[j] as i64));
        }
        zero |= eq;
    }
    zero
}

/// Every lane holding one of `lo p ..= hi p`, and nearly no other: only the low limb is
/// compared. Limbs normalised.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn maybe_zero(x: &V, lo: usize, hi: usize) -> __mmask8 {
    let mut ne = 0xff;
    for m in &MULT[lo..=hi] {
        ne = _mm512_mask_cmpneq_epi64_mask(ne, x[0], _mm512_set1_epi64(m[0] as i64));
    }
    !ne
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn load_lanes(cols: &[[u64; 8]; N]) -> V {
    let mut v = [_mm512_setzero_si512(); N];
    for j in 0..N {
        // SAFETY: 8 u64 is 64 bytes, and the load is unaligned.
        v[j] = unsafe { _mm512_loadu_si512(cols[j].as_ptr() as *const _) };
    }
    v
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn store_lanes(v: &V) -> [[u64; 8]; N] {
    let mut cols = [[0u64; 8]; N];
    for j in 0..N {
        // SAFETY: as in `load_lanes`.
        unsafe { _mm512_storeu_si512(cols[j].as_mut_ptr() as *mut _, v[j]) };
    }
    cols
}

/// Eight rows of eight limbs to eight limb vectors, or back: `out[j]` lane `l` is `r[l]`
/// lane `j`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn transpose(r: &V) -> V {
    let mut u = *r;
    for i in 0..4 {
        u[2 * i] = _mm512_unpacklo_epi64(r[2 * i], r[2 * i + 1]);
        u[2 * i + 1] = _mm512_unpackhi_epi64(r[2 * i], r[2 * i + 1]);
    }
    let mut s = u;
    for h in 0..2 {
        s[h] = _mm512_shuffle_i64x2::<0x88>(u[h], u[2 + h]);
        s[2 + h] = _mm512_shuffle_i64x2::<0xdd>(u[h], u[2 + h]);
        s[4 + h] = _mm512_shuffle_i64x2::<0x88>(u[4 + h], u[6 + h]);
        s[6 + h] = _mm512_shuffle_i64x2::<0xdd>(u[4 + h], u[6 + h]);
    }
    let mut v = s;
    for h in 0..2 {
        v[h] = _mm512_shuffle_i64x2::<0x88>(s[h], s[4 + h]);
        v[2 + h] = _mm512_shuffle_i64x2::<0x88>(s[2 + h], s[6 + h]);
        v[4 + h] = _mm512_shuffle_i64x2::<0xdd>(s[h], s[4 + h]);
        v[6 + h] = _mm512_shuffle_i64x2::<0xdd>(s[2 + h], s[6 + h]);
    }
    v
}

/// Limbs `j..j + 8` of eight rows, lane `l` from element offset `off[l]`.
///
/// # Safety
/// Every `off[l] + j + 7` must be in bounds of the allocation `base` points into.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn load_rows(base: *const u64, off: &[usize; 8], j: usize) -> V {
    let mut r = [_mm512_setzero_si512(); N];
    for (l, rl) in r.iter_mut().enumerate() {
        *rl = _mm512_loadu_si512(base.add(off[l] + j) as *const _);
    }
    transpose(&r)
}

/// The first `n` lanes back to their rows.
///
/// # Safety
/// As [`load_rows`], for writes, over the first `n` offsets.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn store_rows(v: &V, base: *mut u64, off: &[usize; 8], j: usize, n: usize) {
    let r = transpose(v);
    for (l, rl) in r.iter().enumerate().take(n) {
        _mm512_storeu_si512(base.add(off[l] + j) as *mut _, *rl);
    }
}

/// The first `len` lanes, `len <= 8`.
fn lanes_mask(len: usize) -> __mmask8 {
    (((1u16 << len) - 1) & 0xff) as u8
}

// ---------------------------------------------------------------------------
// The two coordinate fields as lane vectors
// ---------------------------------------------------------------------------

/// Fq2 as two lane vectors, `c0 + c1 u` with `u^2 = -1`.
#[derive(Clone, Copy)]
pub(crate) struct V2(V, V);

/// The coordinate field of a group, eight elements a vector. Every method needs the
/// target features: callers must have checked [`available`]. Bounds are per Fq component
/// and limbs are normalised unless a method says otherwise.
pub(crate) trait Lanes: Copy + Send + Sync {
    /// u64 limbs per element, 8 for Fq and 16 for Fq2.
    const LIMBS: usize;
    /// The multiple of `p` a product stays below.
    const MUL_B: usize;
    /// And a square.
    const SQR_B: usize;
    type Raw: BlsField;
    /// A canonical row element's `LIMBS` limbs as the raw element they spell, which is
    /// `2^32` times the value: the row is in the 2^416 domain.
    fn raw(row: &[u64]) -> Self::Raw;
    unsafe fn one() -> Self;
    /// Inputs below `2^15 p`.
    unsafe fn mul(&self, o: &Self) -> Self;
    /// Input below `31 p`.
    unsafe fn sqr(&self) -> Self;
    /// [`mul`](Lanes::mul) with its limbs not carried, for the left side of an
    /// [`add_lazy`](Lanes::add_lazy), [`sub`](Lanes::sub) or
    /// [`sub_fold`](Lanes::sub_fold) only.
    unsafe fn mul_wide(&self, o: &Self) -> Self;
    /// [`sqr`](Lanes::sqr), as [`mul_wide`](Lanes::mul_wide).
    unsafe fn sqr_wide(&self) -> Self;
    /// See [`add_lazy`].
    unsafe fn add_lazy(&self, o: &Self) -> Self;
    /// The sum, not reduced; either operand may be lazy.
    unsafe fn add(&self, o: &Self) -> Self;
    /// `self + c p - o` for `o` below `(c - 1) p`; `self` may be lazy.
    unsafe fn sub(&self, o: &Self, c: usize) -> Self;
    /// `self + c p - o` for `o` below `(c - 1) p`, the lazy sum of `terms` values (1 to 3),
    /// less `s p` where it can be taken: below the larger of `(s + 1) p` and
    /// `self + (c - s) p`.
    unsafe fn sub_fold(&self, o: &Self, c: usize, s: usize, terms: usize) -> Self;
    /// See [`neg_where`].
    unsafe fn neg_where(&self, m: __mmask8) -> Self;
    /// The canonical form of a value below `16 p`.
    unsafe fn reduce(&self) -> Self;
    /// Below `32 p`.
    unsafe fn is_zero(&self) -> __mmask8;
    /// A superset of [`is_zero`](Lanes::is_zero) for a value in `[lo p, (hi + 1) p)`.
    unsafe fn maybe_zero(&self, lo: usize, hi: usize) -> __mmask8;
    unsafe fn select(m: __mmask8, if_set: &Self, otherwise: &Self) -> Self;
    /// Limbs `j..j + LIMBS` of eight rows, see [`load_rows`].
    unsafe fn load(base: *const u64, off: &[usize; 8], j: usize) -> Self;
    /// See [`store_rows`].
    unsafe fn store(&self, base: *mut u64, off: &[usize; 8], j: usize, n: usize);
    /// Eight canonical 2^384-domain elements into the 2^416 domain, canonical.
    unsafe fn enter(xs: &[Self::Raw; 8]) -> Self;
    /// And back out, canonical.
    unsafe fn leave(&self) -> [Self::Raw; 8];
    /// An Fq value that is zero only where `self` is, for the round to invert in its
    /// place: the element itself for Fq, its norm for Fq2.
    unsafe fn norm(&self) -> V;
    /// `num / self` from the inverse of [`norm`](Lanes::norm).
    unsafe fn quotient(&self, num: &Self, norm_inv: &V) -> Self;
}

/// Reads a 2^416-domain integer `a = v 2^416` as an ark element, which is `v 2^32`.
fn lane_fq(cols: &[[u64; 8]; N], l: usize) -> Fq {
    let mut limbs = [0u64; N];
    for (j, x) in limbs.iter_mut().enumerate() {
        *x = cols[j][l];
    }
    Fq::new_unchecked(BigInt::new(from_52(limbs)))
}

/// The inverse of [`lane_fq`]: a canonical ark element's limbs, as a lane.
fn put_lane(cols: &mut [[u64; 8]; N], l: usize, x: &Fq) {
    let limbs = to_52(x.0 .0);
    for j in 0..N {
        cols[j][l] = limbs[j];
    }
}

/// Every lane's inverse, canonical, all lanes nonzero and below `16 p`, through one scalar
/// inversion: Montgomery's trick over the eight lanes as ark elements of `v 2^32`, then a
/// factor 2^64 turns `v^-1 2^-32` into `v^-1 2^32`, which is `v^-1` in the 2^416 domain.
#[target_feature(enable = "avx512f,avx512ifma")]
fn invert(x: &V) -> V {
    invert_by(x, |x| (!x.is_zero()).then(|| x.inv_ct()))
}

/// [`invert`] on the variable-time [`RawFq::inv_vartime`], for lanes that hold public
/// values only: the batched ladders of public scalars and their tables.
#[target_feature(enable = "avx512f,avx512ifma")]
fn invert_vartime(x: &V) -> V {
    invert_by(x, RawFq::inv_vartime)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn invert_by(x: &V, inv: fn(RawFq) -> Option<RawFq>) -> V {
    let cols = store_lanes(&reduce(x));
    let f: [Fq; 8] = core::array::from_fn(|l| lane_fq(&cols, l));
    let mut prefix = [Fq::ONE; 8];
    let mut acc = Fq::ONE;
    for l in 0..8 {
        prefix[l] = acc;
        acc *= f[l];
    }
    let total = inv(RawFq::from_fq(&acc)).expect("inverse of zero");
    let mut inv = total.to_fq() * Fq::from(1u128 << 64);
    let mut out = [[0u64; 8]; N];
    for l in (0..8).rev() {
        put_lane(&mut out, l, &(inv * prefix[l]));
        inv *= f[l];
    }
    load_lanes(&out)
}

impl Lanes for V {
    const LIMBS: usize = N;
    const MUL_B: usize = 2;
    const SQR_B: usize = 2;
    type Raw = RawFq;
    #[inline]
    fn raw(row: &[u64]) -> RawFq {
        RawFq(from_52(core::array::from_fn(|j| row[j])))
    }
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
    unsafe fn sqr(&self) -> Self {
        sqr(self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn mul_wide(&self, o: &Self) -> Self {
        mul_wide(self, o)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn sqr_wide(&self) -> Self {
        sqr_wide(self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add_lazy(&self, o: &Self) -> Self {
        add_lazy(self, o)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add(&self, o: &Self) -> Self {
        add(self, o)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn sub(&self, o: &Self, c: usize) -> Self {
        sub(self, o, c)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn sub_fold(&self, o: &Self, c: usize, s: usize, terms: usize) -> Self {
        sub_fold(self, o, &LENT[terms - 1][c], s)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn neg_where(&self, m: __mmask8) -> Self {
        neg_where(m, self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn reduce(&self) -> Self {
        reduce(self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn is_zero(&self) -> __mmask8 {
        is_zero(self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn maybe_zero(&self, lo: usize, hi: usize) -> __mmask8 {
        maybe_zero(self, lo, hi)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn select(m: __mmask8, if_set: &Self, otherwise: &Self) -> Self {
        select(m, if_set, otherwise)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn load(base: *const u64, off: &[usize; 8], j: usize) -> Self {
        load_rows(base, off, j)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn store(&self, base: *mut u64, off: &[usize; 8], j: usize, n: usize) {
        store_rows(self, base, off, j, n)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn enter(xs: &[RawFq; 8]) -> Self {
        let mut cols = [[0u64; 8]; N];
        for (l, x) in xs.iter().enumerate() {
            let limbs = to_52(x.0);
            for j in 0..N {
                cols[j][l] = limbs[j];
            }
        }
        cond_sub(&mul(&load_lanes(&cols), &splat(&INTO)), &P)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn leave(&self) -> [RawFq; 8] {
        let cols = store_lanes(&cond_sub(&mul(self, &splat(&OUT_OF)), &P));
        let mut out = [RawFq::ZERO; 8];
        for (l, o) in out.iter_mut().enumerate() {
            let mut limbs = [0u64; N];
            for (j, x) in limbs.iter_mut().enumerate() {
                *x = cols[j][l];
            }
            *o = RawFq(from_52(limbs));
        }
        out
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn norm(&self) -> V {
        *self
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn quotient(&self, num: &Self, norm_inv: &V) -> Self {
        mul(num, norm_inv)
    }
}

impl Lanes for V2 {
    const LIMBS: usize = 2 * N;
    const MUL_B: usize = 7;
    const SQR_B: usize = 4;
    type Raw = RawFq2;
    #[inline]
    fn raw(row: &[u64]) -> RawFq2 {
        RawFq2 {
            c0: V::raw(&row[..N]),
            c1: V::raw(&row[N..]),
        }
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn one() -> Self {
        V2(splat(&ONE), [_mm512_setzero_si512(); N])
    }
    #[inline(always)]
    unsafe fn mul(&self, o: &Self) -> Self {
        let w = self.mul_wide(o);
        V2(carry(&w.0), carry(&w.1))
    }
    #[inline(always)]
    unsafe fn sqr(&self) -> Self {
        let w = self.sqr_wide();
        V2(carry(&w.0), carry(&w.1))
    }
    /// Karatsuba, three products, as `RawFq2::mul`: `c0` below `2p + 3p`, `c1` below
    /// `2p + 5p`. Without the target features, so it can be forced inline, as BN254's
    /// `V2::mul`.
    #[inline(always)]
    unsafe fn mul_wide(&self, o: &Self) -> Self {
        let v0 = mul_wide(&self.0, &o.0);
        let v1 = mul_wide(&self.1, &o.1);
        let s = mul_wide(&add(&self.0, &self.1), &add(&o.0, &o.1));
        V2(
            diff(&v0, &v1, &LENT_WIDE[3]),
            diff(&s, &add_lazy(&v0, &v1), &LENT_WIDE[5]),
        )
    }
    /// `(c0 + c1)(c0 - c1) + 2 c0 c1 u`, two products, below `2p` and `4p`.
    #[inline(always)]
    unsafe fn sqr_wide(&self) -> Self {
        let a = mul_wide(&add(&self.0, &self.1), &sub(&self.0, &self.1, MULTIPLES));
        let b = mul_wide(&self.0, &self.1);
        V2(a, add_lazy(&b, &b))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add_lazy(&self, o: &Self) -> Self {
        V2(add_lazy(&self.0, &o.0), add_lazy(&self.1, &o.1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add(&self, o: &Self) -> Self {
        V2(add(&self.0, &o.0), add(&self.1, &o.1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn sub(&self, o: &Self, c: usize) -> Self {
        V2(sub(&self.0, &o.0, c), sub(&self.1, &o.1, c))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn sub_fold(&self, o: &Self, c: usize, s: usize, terms: usize) -> Self {
        let k = &LENT[terms - 1][c];
        V2(sub_fold(&self.0, &o.0, k, s), sub_fold(&self.1, &o.1, k, s))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn neg_where(&self, m: __mmask8) -> Self {
        V2(neg_where(m, &self.0), neg_where(m, &self.1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn reduce(&self) -> Self {
        V2(reduce(&self.0), reduce(&self.1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn is_zero(&self) -> __mmask8 {
        is_zero(&self.0) & is_zero(&self.1)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn maybe_zero(&self, lo: usize, hi: usize) -> __mmask8 {
        maybe_zero(&self.0, lo, hi) & maybe_zero(&self.1, lo, hi)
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
    unsafe fn load(base: *const u64, off: &[usize; 8], j: usize) -> Self {
        V2(load_rows(base, off, j), load_rows(base, off, j + N))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn store(&self, base: *mut u64, off: &[usize; 8], j: usize, n: usize) {
        store_rows(&self.0, base, off, j, n);
        store_rows(&self.1, base, off, j + N, n);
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
    /// `c0^2 + c1^2`, below `4p`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn norm(&self) -> V {
        add(&sqr_wide(&self.0), &sqr_wide(&self.1))
    }
    /// `num conj(self) / norm`: the two halves of `self / norm`, then a Karatsuba product
    /// by the conjugate, `(a0 b0 + a1 b1) + (a1 b0 - a0 b1) u`, below `4p` and `7p`.
    #[inline(always)]
    unsafe fn quotient(&self, num: &Self, norm_inv: &V) -> Self {
        let (b0, b1) = (mul(&self.0, norm_inv), mul(&self.1, norm_inv));
        let v0 = mul_wide(&num.0, &b0);
        let v1 = mul_wide(&num.1, &b1);
        let s = mul_wide(&add(&num.0, &num.1), &sub(&b0, &b1, 3));
        V2(
            add(&v0, &v1),
            carry(&diff(&add_lazy(&s, &v1), &v0, &LENT_WIDE[3])),
        )
    }
}

/// The group-side glue: which lane field a group's coordinates live in.
pub(crate) trait IfmaCurve: BlsCurve {
    type L: Lanes<Raw = Self::F>;
}

impl IfmaCurve for g1::Config {
    type L = V;
}

impl IfmaCurve for g2::Config {
    type L = V2;
}

// ---------------------------------------------------------------------------
// Per-key base conversion
// ---------------------------------------------------------------------------

/// Slots per parallel conversion task.
const CONVERT_CHUNK: usize = 1 << 12;

/// Zeroed rows of `2 LIMBS` u64 in the 2^416 domain, x then y, for `slots` slots, and the
/// element the first row starts at, which puts the rows on cache line boundaries.
fn rows_for<P: IfmaCurve>(slots: usize) -> (Vec<u64>, usize) {
    // The pending list keeps the sign in bit 31 of the slot index.
    assert!(slots < NEG as usize, "too many bases for the IFMA fill");
    let len = slots * 2 * P::L::LIMBS;
    #[cfg(target_os = "linux")]
    if 8 * len >= HUGE_MIN {
        return huge_rows(len);
    }
    let rows = vec![0u64; len + 7];
    // As `Fill::buckets`.
    let skew = rows.as_ptr().align_offset(64) & 7;
    (rows, skew)
}

/// A transparent huge page, and the bytes of rows from which they are asked for: past
/// glibc's largest mmap threshold, so the allocation is always a fresh mapping.
#[cfg(target_os = "linux")]
const HUGE: usize = 2 << 20;
#[cfg(target_os = "linux")]
const HUGE_MIN: usize = 32 << 20;

/// [`rows_for`] with the first row on a 2 MiB boundary and the rows advised for
/// transparent huge pages before anything is written to them, so the conversion faults
/// them in 2 MiB at a time where the kernel grants that (`madvise` or `always` in
/// `/sys/kernel/mm/transparent_hugepage/enabled`) and as before where it does not.
#[cfg(target_os = "linux")]
fn huge_rows(len: usize) -> (Vec<u64>, usize) {
    extern "C" {
        fn madvise(
            addr: *mut core::ffi::c_void,
            len: usize,
            advice: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }
    const MADV_HUGEPAGE: core::ffi::c_int = 14;
    let bytes = (8 * len).next_multiple_of(HUGE);
    // Zeroed pages straight from the kernel at this size, none of them touched yet.
    let mut rows = vec![0u64; (bytes + HUGE) / 8];
    let skew = (rows.as_ptr() as usize).wrapping_neg() % HUGE / 8;
    // SAFETY: `bytes` from element `skew` lie inside the allocation, and the advice changes
    // no contents. A refusal only costs the huge pages.
    unsafe { madvise(rows.as_mut_ptr().add(skew).cast(), bytes, MADV_HUGEPAGE) };
    (rows, skew)
}

/// Raw coordinates as rows, a slot each; `None` where the fill cannot run. A slot of zeros
/// converts as zeros.
#[cfg(test)]
pub(crate) fn pack<P: IfmaCurve>(xy: &[[P::F; 2]]) -> Option<(Vec<u64>, usize)> {
    if !available() {
        return None;
    }
    let row = 2 * P::L::LIMBS;
    let (mut rows, skew) = rows_for::<P>(xy.len());
    rows[skew..][..xy.len() * row]
        .par_chunks_mut(CONVERT_CHUNK * row)
        .zip(xy.par_chunks(CONVERT_CHUNK))
        // SAFETY: `available` checked the features above, and `out` holds a row per slot.
        .for_each(|(out, xy)| unsafe { convert::<P>(xy, out) });
    Some((rows, skew))
}

/// Every slot of a [`Bases`](super::Bases) over the parts one after another, straight from
/// the affine points: base `i`'s row at `2i` and its GLV image's at `2i + 1`, and the
/// element the first row starts at; `None` where the fill cannot run. A point at infinity
/// leaves zeros, rows no scan reaches.
pub(crate) fn pack_parts<P: IfmaCurve>(parts: &[&[Affine<P>]]) -> Option<(Vec<u64>, usize)> {
    if !available() {
        return None;
    }
    let row = 2 * P::L::LIMBS;
    let n: usize = parts.iter().map(|p| p.len()).sum();
    let (mut rows, skew) = rows_for::<P>(2 * n);
    let mut at = skew;
    for points in parts {
        let len = 2 * points.len() * row;
        points_into::<P, 2>(points, &mut rows[at..][..len]);
        at += len;
    }
    Some((rows, skew))
}

/// [`pack_parts`] of one part without the GLV images, a row a point, for an MSM that
/// needs neither the images nor the raw coordinates.
pub(crate) fn pack_points<P: IfmaCurve>(points: &[Affine<P>]) -> Option<(Vec<u64>, usize)> {
    if !available() {
        return None;
    }
    let row = 2 * P::L::LIMBS;
    let (mut rows, skew) = rows_for::<P>(points.len());
    points_into::<P, 1>(points, &mut rows[skew..][..points.len() * row]);
    Some((rows, skew))
}

/// `points` into `out`, `SLOTS` rows a point: its own and, with two, its GLV image's.
fn points_into<P: IfmaCurve, const SLOTS: usize>(points: &[Affine<P>], out: &mut [u64]) {
    let row = 2 * P::L::LIMBS;
    out.par_chunks_mut(CONVERT_CHUNK * row)
        .zip(points.par_chunks(CONVERT_CHUNK / SLOTS))
        .for_each(|(out, points)| {
            let mut xy = [[P::F::ZERO; 2]; 8];
            for (out, group) in out.chunks_mut(8 * row).zip(points.chunks(8 / SLOTS)) {
                for (slots, p) in xy.chunks_mut(SLOTS).zip(group) {
                    slots[0] = if p.infinity {
                        [P::F::ZERO; 2]
                    } else {
                        P::raw_xy(p)
                    };
                    if SLOTS == 2 {
                        slots[1] = glv_endo::<P>(slots[0]);
                    }
                }
                // SAFETY: the callers checked `available`, and `out` holds a row per slot
                // of the group.
                unsafe { convert::<P>(&xy[..SLOTS * group.len()], out) }
            }
        });
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn convert<P: IfmaCurve>(xy: &[[P::F; 2]], out: &mut [u64]) {
    let w = P::L::LIMBS;
    let off: [usize; 8] = core::array::from_fn(|l| l * 2 * w);
    for (g, group) in xy.chunks(8).enumerate() {
        let mut xs = [P::F::ZERO; 8];
        let mut ys = [P::F::ZERO; 8];
        for (l, p) in group.iter().enumerate() {
            [xs[l], ys[l]] = *p;
        }
        let at = out.as_mut_ptr().add(8 * g * 2 * w);
        P::L::enter(&xs).store(at, &off, 0, group.len());
        P::L::enter(&ys).store(at, &off, w, group.len());
    }
}

// ---------------------------------------------------------------------------
// The fill
// ---------------------------------------------------------------------------

/// One window over one range of the scan, as `window_range` but on [`Fill`]: the same
/// digits, the same dummy additions under [`Work::Constant`], the same running sum.
pub(crate) fn window_range<P: IfmaCurve>(
    bases: BasesView<'_, P>,
    idx: &[u32],
    val: &[u128],
    w: usize,
    c: u32,
    copies: usize,
    work: Work,
) -> Xyzz<P::F> {
    let n_buckets = 1usize << (c - 1);
    let mut fill = Fill::<P>::new(bases.rows, n_buckets, super::BATCH.min(n_buckets / 2));
    fill.vartime = bases.public;
    let limbs = P::L::LIMBS;
    let mut dummy = Xyzz::<P::F>::ZERO;
    for (i, (&k, &v)) in idx.iter().zip(val).enumerate() {
        let d = signed_digit(v, w, c);
        if d == 0 {
            if work == Work::Constant {
                // The slot's row as it is stored, `2^32` times each coordinate: no point
                // of the curve, and the addition the scalar path's dummy makes.
                let row = &bases.rows[k as usize * 2 * limbs..][..2 * limbs];
                dummy.madd(P::L::raw(&row[..limbs]), P::L::raw(&row[limbs..]));
            }
            continue;
        }
        let b = (d.unsigned_abs() as usize - 1) * copies + (i & (copies - 1));
        // The digit's sign bit is `NEG`.
        fill.insert(b, k | (d as u32 & NEG));
    }
    core::hint::black_box(&dummy);
    fill.running_sum(copies)
}

/// The rows a [`Fill`] keeps past its buckets, where `BucketFill` has XYZZ side buckets:
/// an entry whose bucket is busy round after round is added into one of that bucket's
/// spare rows by the same batched affine addition, and the spare rows are added into
/// their buckets before the running sum. Row `n + j` is spare row `j`.
#[derive(Default)]
struct Spill {
    /// Per bucket, its newest spare row, 0 for none; empty until the first is needed.
    head: Wiped<u32>,
    /// Per spare row, the bucket's next older one, 0 for none.
    next: Wiped<u32>,
    /// Per spare row, its bucket.
    home: Wiped<u32>,
}

/// `BucketFill` with radix-2^52 buckets. Only built from rows [`pack_parts`] made, after
/// checking the CPU; that is what makes the `unsafe` calls into the target-feature
/// functions sound.
pub(crate) struct Fill<'a, P: IfmaCurve> {
    rows: &'a [u64],
    /// Buckets.
    n: usize,
    /// `2 LIMBS` u64 per bucket and then per spare row from element `skew` on, meaningful
    /// while occupied. The skew puts the rows on cache line boundaries, so no row load or
    /// store is split.
    buckets: Wiped<u64>,
    skew: usize,
    /// Per bucket, then per spare row: [`OCCUPIED`], and [`BUSY`] while it is in the
    /// current round.
    state: Wiped<u8>,
    /// The current round: bucket, and slot with [`NEG`] for a negated point.
    pend_b: Wiped<u32>,
    pend_k: Wiped<u32>,
    retry: Wiped<(u32, u32)>,
    spill: Spill,
    /// Set while [`fold`](Fill::fold) runs, which picks the flush.
    folding: bool,
    /// Per group of eight: what the backward pass needs, [`SAVED`] vectors.
    saved: Wiped<P::L>,
    /// And the product of the norms of the denominators before the group, then its own.
    chain: Wiped<V>,
    cancels: Wiped<u8>,
    batch: usize,
    /// Whether a round's inversion is the variable-time one: only where every point and
    /// scalar is public.
    pub(crate) vartime: bool,
}

/// Groups of eight a round's forward pass prefetches ahead of the one it is on.
const PREFETCH: usize = 4;

/// Denominator, numerator, `bx + px`, `bx`, `by`.
const SAVED: usize = 5;

impl<'a, P: IfmaCurve> Fill<'a, P> {
    const W: usize = P::L::LIMBS;
    // The multiples of `p` a round works under, per Fq component. A base row is canonical.
    // `x3 = lambda^2 + XC p - (bx + px)` is folded by `XS p` and `y3 = lambda (bx - x3) +
    // YC p - by` by `YS p`, which is what keeps a bucket's x below `XB p` and its y below
    // `YB p` round after round.
    const XS: usize = P::L::SQR_B + 2;
    const XB: usize = Self::XS + 1;
    const XC: usize = Self::XB + 2;
    /// `px - bx` and `bx - x3` add this many `p`.
    const XD: usize = Self::XB + 1;
    const YS: usize = P::L::MUL_B + 1;
    const YB: usize = Self::YS + 1;
    const YC: usize = Self::YB + 1;

    /// `n` buckets, flushed every `batch` pending entries, clamped as `BucketFill::new`.
    fn new(rows: &'a [u64], n: usize, batch: usize) -> Self {
        let batch = batch.clamp(1, n.max(2) / 2);
        let cap = batch + batch / 2;
        let buckets = Wiped::from(vec![0; n * 2 * Self::W + 7]);
        // Under 8 for a u64 pointer; `align_offset` may decline, which only costs speed.
        let skew = buckets.as_ptr().align_offset(64) & 7;
        Fill {
            rows,
            n,
            buckets,
            skew,
            state: vec![0; n].into(),
            pend_b: Wiped::with_capacity(cap),
            pend_k: Wiped::with_capacity(cap),
            retry: Wiped::new(),
            spill: Spill::default(),
            folding: false,
            saved: Wiped::with_capacity(cap.div_ceil(8) * SAVED),
            chain: Wiped::with_capacity(cap.div_ceil(8) * 2),
            cancels: Wiped::with_capacity(cap.div_ceil(8)),
            batch,
            vartime: false,
        }
    }

    /// An empty bucket or spare row takes the point as is.
    fn set(&mut self, b: usize, k: u32) {
        let w = Self::W;
        let src = &self.rows[(k & !NEG) as usize * 2 * w..][..2 * w];
        let dst = &mut self.buckets[self.skew + b * 2 * w..][..2 * w];
        dst[..w].copy_from_slice(&src[..w]);
        if k & NEG == 0 {
            dst[w..].copy_from_slice(&src[w..]);
        } else {
            // 2p - y per Fq component, and 0 for a zero component (an Fq2 y can have
            // one), so the result stays in [0, 2p).
            for (d, s) in dst[w..]
                .as_chunks_mut::<N>()
                .0
                .iter_mut()
                .zip(src[w..].as_chunks::<N>().0)
            {
                if s.iter().all(|&l| l == 0) {
                    d.fill(0);
                    continue;
                }
                let mut borrow = 0i64;
                for j in 0..N {
                    let t = P2[j] as i64 - s[j] as i64 - borrow;
                    borrow = (t < 0) as i64;
                    d[j] = t as u64 & MASK;
                }
            }
        }
        self.state[b] = OCCUPIED;
    }

    /// `bucket b += slot k`, negated with [`NEG`], eventually. See `BucketFill::insert`.
    /// Inlined into the window's loop for the usual case, a bucket that holds a point and
    /// is not in the round; the other two and the round's end are calls.
    #[inline(always)]
    fn insert(&mut self, b: usize, k: u32) {
        let state = self.state[b];
        if state != OCCUPIED {
            return self.insert_aside(b, k, state);
        }
        self.state[b] = OCCUPIED | BUSY;
        self.pend_b.push(b as u32);
        self.pend_k.push(k);
        if self.pend_b.len() >= self.batch {
            self.round();
        }
    }

    /// [`insert`](Fill::insert) into an empty bucket or one in the round.
    #[inline(never)]
    fn insert_aside(&mut self, b: usize, k: u32, state: u8) {
        if state == 0 {
            self.set(b, k);
            return;
        }
        self.retry.push((b as u32, k));
        if self.retry.len() >= self.batch {
            self.round();
        }
    }

    /// The round's additions, then the retries into the next one.
    #[inline(never)]
    fn round(&mut self) {
        self.flush();
        self.reschedule(self.batch / 2);
    }

    /// `BucketFill::reschedule`: the first `keep` retries that find their bucket busy again
    /// wait for the next round, the rest go to the bucket's spare rows.
    fn reschedule(&mut self, keep: usize) {
        let mut retry = core::mem::take(&mut self.retry);
        let mut kept = 0;
        retry.retain(|&(b, k)| {
            let b = b as usize;
            if self.state[b] == 0 {
                self.set(b, k);
            } else if self.state[b] & BUSY == 0 {
                self.state[b] = OCCUPIED | BUSY;
                self.pend_b.push(b as u32);
                self.pend_k.push(k);
            } else if kept < keep {
                kept += 1;
                return true;
            } else {
                self.spill(b, k);
            }
            false
        });
        self.retry = retry;
    }

    /// `spare row of b += slot k`: the first of the bucket's spare rows that is empty takes
    /// the point, or the first not busy this round has it added, or a new one is made.
    fn spill(&mut self, b: usize, k: u32) {
        let n = self.n;
        if self.spill.head.is_empty() {
            self.spill.head = vec![0; n].into();
        }
        let mut e = self.spill.head[b] as usize;
        while e != 0 {
            if self.state[e] == 0 {
                self.set(e, k);
                return;
            }
            if self.state[e] & BUSY == 0 {
                self.state[e] = OCCUPIED | BUSY;
                self.pend_b.push(e as u32);
                self.pend_k.push(k);
                return;
            }
            e = self.spill.next[e - n] as usize;
        }
        let e = self.state.len();
        let row = 2 * Self::W;
        if self.skew + (e + 1) * row > self.buckets.len() {
            // Twice the spare rows, at least an eighth of the buckets, the rows on cache
            // line boundaries again.
            let spare = (2 * (e - n)).max(n / 8).max(8);
            let mut grown = Wiped::from(vec![0; (n + spare) * row + 7]);
            let skew = grown.as_ptr().align_offset(64) & 7;
            grown[skew..][..e * row].copy_from_slice(&self.buckets[self.skew..][..e * row]);
            self.buckets = grown;
            self.skew = skew;
        }
        self.state.push(0);
        self.spill.next.push(self.spill.head[b]);
        self.spill.home.push(b as u32);
        self.spill.head[b] = e as u32;
        self.set(e, k);
    }

    /// Every spare row into its bucket, with everything settled. A bucket's rows pair up
    /// round after round, `B += S1`, `S2 += S3` and so on, so `j` of them take about
    /// `log2 j` rounds; an empty bucket takes its first row as it is.
    fn fold(&mut self) {
        let n = self.n;
        let mut live: Wiped<(u32, u32)> = (n..self.state.len())
            .filter(|&e| self.state[e] != 0)
            .map(|e| (self.spill.home[e - n], e as u32))
            .collect();
        live.sort_unstable();
        self.folding = true;
        while !live.is_empty() {
            let mut left = Wiped::with_capacity(live.len() / 2);
            let mut target = None;
            for (i, &(b, e)) in live.iter().enumerate() {
                if i == 0 || live[i - 1].0 != b {
                    target = Some(b);
                }
                // A row a cancellation emptied last round.
                if self.state[e as usize] == 0 {
                    continue;
                }
                match target.take() {
                    Some(t) if self.state[t as usize] != 0 => {
                        self.state[e as usize] = 0;
                        self.pend_b.push(t);
                        self.pend_k.push(e);
                        if self.pend_b.len() >= self.batch {
                            self.flush();
                        }
                    }
                    Some(t) => {
                        // Only the bucket itself can be an empty target.
                        let row = 2 * Self::W;
                        let at = self.skew + e as usize * row;
                        self.buckets
                            .copy_within(at..at + row, self.skew + t as usize * row);
                        self.state[t as usize] = OCCUPIED;
                        self.state[e as usize] = 0;
                        target = Some(t);
                    }
                    None => {
                        left.push((b, e));
                        target = Some(e);
                    }
                }
            }
            self.flush();
            live = left;
        }
        self.folding = false;
    }

    fn flush(&mut self) {
        // SAFETY: see the type's doc.
        unsafe {
            if self.folding {
                self.flush_ifma::<true>()
            } else {
                self.flush_ifma::<false>()
            }
        }
    }

    /// `BucketFill::flush`, eight entries a vector. With `FOLD` a pending entry's point is
    /// a row of `buckets`, as [`fold`](Fill::fold) queues them, not a base row.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn flush_ifma<const FOLD: bool>(&mut self) {
        let n = self.pend_b.len();
        if n == 0 {
            return;
        }
        let w = Self::W;
        let groups = n.div_ceil(8);
        self.saved.clear();
        self.chain.clear();
        self.cancels.clear();
        let one = P::L::one();
        let mut acc = splat(&ONE);
        // The bucket rows a round touches are scattered over the whole bucket array, a few
        // MiB on a wide window, so the loads below wait on L2 or L3 without this.
        for i in 0..(PREFETCH * 8).min(n) {
            self.prefetch::<FOLD>(i);
        }
        for g in 0..groups {
            // The group ahead is prefetched two entries at a time between the steps below:
            // all eight at once wait on each other for a fill buffer.
            let ahead = 8 * (g + PREFETCH);
            for i in ahead.min(n)..(ahead + 2).min(n) {
                self.prefetch::<FOLD>(i);
            }
            // `group` offsets address whole rows of `buckets` and `rows`.
            let (b_off, k_off, len, neg) = self.group(g);
            let valid = lanes_mask(len);
            let bk = self.buckets.as_ptr().add(self.skew);
            let pt = if FOLD { bk } else { self.rows.as_ptr() };
            let bx = P::L::load(bk, &b_off, 0);
            let by = P::L::load(bk, &b_off, w);
            let mut px = P::L::load(pt, &k_off, 0);
            let mut py = P::L::load(pt, &k_off, w).neg_where(neg);
            for i in (ahead + 2).min(n)..(ahead + 4).min(n) {
                self.prefetch::<FOLD>(i);
            }
            if FOLD {
                // A bucket row is not canonical as a base row is.
                px = px.reduce();
                py = py.reduce();
            }
            // Below `(XD + 1) p` and `(YC + 2) p`.
            let dx = px.sub(&bx, Self::XD);
            let mut num = py.sub(&by, Self::YC);
            let mut den = P::L::select(valid, &dx, &one);
            for i in (ahead + 4).min(n)..(ahead + 6).min(n) {
                self.prefetch::<FOLD>(i);
            }
            // `px - bx` is in `(-XB p, p)`, so a zero `dx` is one of `2p ..= XD p`.
            let same_x = dx.maybe_zero(2, Self::XD) & valid;
            let mut cancel = 0;
            if same_x != 0 {
                // Rare: the scalar path's `Op::Dbl` and `Op::Cancel`, as lane masks.
                let same_x = same_x & dx.is_zero();
                let dbl = same_x & num.is_zero();
                cancel = same_x & !dbl;
                if dbl != 0 {
                    let xx = bx.sqr();
                    num = P::L::select(dbl, &xx.add_lazy(&xx).add(&xx), &num);
                    den = P::L::select(dbl, &by.add(&by), &den);
                }
                den = P::L::select(cancel, &one, &den);
            }
            let norm = den.norm();
            self.saved.push(den);
            self.saved.push(num);
            self.saved.push(bx.add_lazy(&px));
            self.saved.push(bx);
            self.saved.push(by);
            self.chain.push(acc);
            self.chain.push(norm);
            self.cancels.push(cancel);
            for i in (ahead + 6).min(n)..(ahead + 8).min(n) {
                self.prefetch::<FOLD>(i);
            }
            acc = mul(&acc, &norm);
        }

        let mut inv = if self.vartime {
            invert_vartime(&acc)
        } else {
            invert(&acc)
        };

        for g in (0..groups).rev() {
            let s = &self.saved[g * SAVED..][..SAVED];
            let norm_inv = mul(&inv, &self.chain[2 * g]);
            inv = mul(&inv, &self.chain[2 * g + 1]);
            let lambda = s[0].quotient(&s[1], &norm_inv);
            let x3 = lambda.sqr_wide().sub_fold(&s[2], Self::XC, Self::XS, 2);
            let y3 =
                lambda
                    .mul_wide(&s[3].sub(&x3, Self::XD))
                    .sub_fold(&s[4], Self::YC, Self::YS, 1);
            let (b_off, _, len, _) = self.group(g);
            let cancel = self.cancels[g];
            // A cancelled lane writes its bucket's old row back. A round holds each bucket
            // at most once, so the rows are distinct.
            let bk = self.buckets.as_mut_ptr().add(self.skew);
            P::L::select(cancel, &s[3], &x3).store(bk, &b_off, 0, len);
            P::L::select(cancel, &s[4], &y3).store(bk, &b_off, w, len);
            let lo = 8 * g;
            for l in 0..len {
                let b = self.pend_b[lo + l] as usize;
                // Empty where the points cancelled.
                self.state[b] = !(cancel >> l) & OCCUPIED;
            }
        }
        self.pend_b.clear();
        self.pend_k.clear();
    }

    /// Every cache line of pending entry `i`'s bucket row and of its point row.
    #[inline(always)]
    fn prefetch<const FOLD: bool>(&self, i: usize) {
        let row = 2 * Self::W;
        let b = self.pend_b[i] as usize * row;
        let k = (self.pend_k[i] & !NEG) as usize * row;
        // SAFETY: a prefetch never faults, and both rows are in bounds of their arrays.
        unsafe {
            let bp = self.buckets.as_ptr().add(self.skew + b) as *const i8;
            let kp = if FOLD {
                self.buckets.as_ptr().add(self.skew + k)
            } else {
                self.rows.as_ptr().add(k)
            } as *const i8;
            for line in (0..8 * row).step_by(64) {
                _mm_prefetch::<_MM_HINT_T0>(bp.add(line));
                _mm_prefetch::<_MM_HINT_T0>(kp.add(line));
            }
        }
    }

    /// Bucket and point row offsets, the number of live lanes and the negated lanes of
    /// group `g`. The lanes past the end of the round repeat its last entry.
    #[inline(always)]
    fn group(&self, g: usize) -> ([usize; 8], [usize; 8], usize, __mmask8) {
        let lo = 8 * g;
        let len = (self.pend_b.len() - lo).min(8);
        let row = 2 * Self::W;
        let (mut b, mut k, mut neg) = ([0; 8], [0; 8], 0);
        for l in 0..8 {
            let i = lo + l.min(len - 1);
            let slot = self.pend_k[i];
            b[l] = self.pend_b[i] as usize * row;
            k[l] = (slot & !NEG) as usize * row;
            neg |= ((slot >> 31) as u8) << l;
        }
        (b, k, len, neg)
    }

    /// Flush the stragglers as `BucketFill::settle`, three flushes, then the spare rows
    /// into their buckets.
    fn settle(&mut self) {
        self.flush();
        self.reschedule(self.batch / 2);
        self.flush();
        self.reschedule(0);
        self.flush();
        self.fold();
    }

    /// Every bucket's affine part out of the radix-2^52 rows, meaningful where occupied.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn export(&self) -> Wiped<[P::F; 2]> {
        let w = Self::W;
        let n = self.n;
        let mut out = Wiped::from(vec![[P::F::ZERO; 2]; n]);
        for (g, o) in out.chunks_mut(8).enumerate() {
            // The lanes past the last bucket repeat it.
            let off: [usize; 8] = core::array::from_fn(|l| l.min(o.len() - 1) * 2 * w);
            let at = self.buckets.as_ptr().add(self.skew + 8 * g * 2 * w);
            let x = P::L::load(at, &off, 0).leave();
            let y = P::L::load(at, &off, w).leave();
            for (l, ol) in o.iter_mut().enumerate() {
                *ol = [x[l], y[l]];
            }
        }
        out
    }

    /// `sum_j (j + 1) B_j` over groups of `group` buckets, the point
    /// `BucketFill::running_sum_grouped` gives. Settles first. From [`LANE_SUM_MIN`] buckets
    /// up the sum runs eight bucket ranges a vector and comes out in another XYZZ form;
    /// under that it is the scalar fill's additions in the same order, limb for limb.
    fn running_sum(&mut self, group: usize) -> Xyzz<P::F> {
        self.settle();
        let n = self.n;
        if n >= LANE_SUM_MIN && n.is_multiple_of(8 * group) {
            // SAFETY: see the type's doc.
            return unsafe { self.running_sum_lanes(group) };
        }
        // SAFETY: see the type's doc.
        let xy = unsafe { self.export() };
        let mut running = Xyzz::<P::F>::ZERO;
        let mut total = Xyzz::<P::F>::ZERO;
        for b in (0..xy.len()).rev() {
            if self.state[b] != 0 {
                running.madd(xy[b][0], xy[b][1]);
            }
            if b % group == 0 {
                total.add_assign(&running);
            }
        }
        total
    }
}

/// Buckets from which the running sum runs in lanes: under this the eight partial sums
/// cost more to join than the lanes save.
const LANE_SUM_MIN: usize = 256;

pub(crate) mod ladder;
pub(crate) mod subgroup;
mod sum;

#[cfg(test)]
mod tests;
