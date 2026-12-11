//! The coset transform on AVX-512 IFMA, eight `Fr` elements per vector.
//!
//! Chosen at run time ([`available`]); a machine without the extension never executes an
//! instruction of it. It computes what the scalar passes in the parent module compute, to
//! the bit: field arithmetic is exact and every element leaves in `[0, r)`.
//!
//! The representation is BN254's (`crate::ifma`): radix 2^52, five limbs an element, one
//! element a 64-bit lane, every multiply a Montgomery product with `R' = 2^260` against a
//! table entry stored as `w 2^260`, so the data stays an ordinary `Fr` (`x 2^256`).
//! Unlike BN254's, the arithmetic between multiplies is lazy. `2^260 / r` is 35.3, so a
//! lane holds any value below `35 r`, and the 12 spare bits of a limb hold carries:
//!
//!   * [`mul`] takes any normalised value below `2^260` and returns one in `[0, 2r)`,
//!     limbs below `2^57`, carries not propagated;
//!   * [`add`] and [`sub_c`] are five lane additions, no carry, no conditional subtract;
//!   * [`norm`] propagates carries (signed), which only a multiply's data operand needs;
//!   * [`reduce`] brings any value below `2^260` under `1.18 r`.
//!
//! The bounds, in units of `r`. Forward (decimation in time): a butterfly takes `a < K`
//! and returns `a + t < K + 2` and `a - t + 2r < K + 2`. Inverse (decimation in
//! frequency): the sum doubles, so the passes that are a multiple of four from the end of
//! their group reduce it; every pass then sees values below 16 and `b - a + 16r < 32`.
//! Each function states the bound it needs and the one it leaves.
//!
//! Memory is touched in sweeps, each through scratch lanes that sit in L2: the passes
//! wider than [`BLOCK`] in groups of up to [`GROUP_MAX`] (a group gathers `2^g` strips, a
//! [`CHUNK`] of columns at a time), and everything inside a block, inverse, coset factors
//! and forward, in one. Between sweeps an element is stored in its four 64-bit limbs
//! below `2r`, which is below `2^256`; the last sweep stores it reduced.
//!
//! Twiddles for butterflies of span `len` are `w_len^i`, `i` in `0 ..= len/2`, one table a
//! span, so eight consecutive ones load with a load a limb. The inverse reads the same
//! table backwards: `w^-i = -w^(len/2 - i)`, and the sign swaps the subtraction.

#![allow(clippy::needless_range_loop)]

use core::arch::x86_64::*;
use core::cell::RefCell;

use rayon::prelude::*;
use snarkrs_field::bls12_381::raw::{RawFr, FR_MOD};

/// Five radix-2^52 limbs, eight lanes.
type V = [__m512i; 5];

const MASK: u64 = (1 << 52) - 1;

/// Elements a fused block holds, as a power of two: its scratch is 160 KiB.
const BLOCK_LOG: u32 = 12;
const BLOCK: usize = 1 << BLOCK_LOG;

/// Passes a wide sweep fuses at most.
const GROUP_MAX: u32 = 6;

/// Elements a wide task takes from each strip.
const CHUNK: usize = 64;

/// The smallest domain these kernels take: one run of eight vectors.
pub(super) const MIN: usize = 64;

// A forward block leaves its radix-8 head below 10 r and adds 2 r a pass.
const _: () = assert!(10 + 2 * (BLOCK_LOG - 3) <= 34 && 2 + 2 * GROUP_MAX <= 34);

const fn to_52(x: [u64; 4]) -> [u64; 5] {
    [
        x[0] & MASK,
        (x[0] >> 52 | x[1] << 12) & MASK,
        (x[1] >> 40 | x[2] << 24) & MASK,
        (x[2] >> 28 | x[3] << 36) & MASK,
        x[3] >> 16,
    ]
}

/// `k r` in normalised limbs, `k <= 16` (`16 r < 2^259`).
const fn times(k: u64) -> [u64; 5] {
    let p = to_52(FR_MOD);
    let mut out = [0u64; 5];
    let mut carry = 0;
    let mut j = 0;
    while j < 5 {
        let t = p[j] * k + carry;
        out[j] = if j < 4 { t & MASK } else { t };
        carry = t >> 52;
        j += 1;
    }
    assert!(out[4] <= MASK);
    out
}

/// `2^260 - r` in normalised limbs.
const fn negated() -> [u64; 5] {
    let p = to_52(FR_MOD);
    let mut out = [0u64; 5];
    let mut carry = 1;
    let mut j = 0;
    while j < 5 {
        let t = (!p[j] & MASK) + carry;
        out[j] = t & MASK;
        carry = t >> 52;
        j += 1;
    }
    out
}

/// `-r^{-1} mod 2^52`, by Newton's iteration on the 2-adic inverse.
const fn k0() -> u64 {
    let p0 = FR_MOD[0];
    let mut inv: u64 = 1;
    let mut i = 0;
    while i < 7 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg() & MASK
}

const P: [u64; 5] = times(1);
const C2: [u64; 5] = times(2);
const C4: [u64; 5] = times(4);
const C8: [u64; 5] = times(8);
const C16: [u64; 5] = times(16);
const RNEG: [u64; 5] = negated();
const K0: u64 = k0();

/// [`reduce`]'s quotient estimate is `(v >> 247) QC >> 52`. `r >> 247` is 231, so dividing
/// by 233 never overshoots `v / r`, and undershoots by less than 0.18 below `2^260`.
const QC: u64 = (1 << 52) / 233;
const _: () = assert!(FR_MOD[3] >> 55 == 231);

/// Whether this machine runs the kernels. `is_x86_feature_detected!` caches the probe.
/// `G16_BLS_NTT_IFMA=0` keeps the scalar butterflies, for A/B timing in one binary.
pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512ifma")
        && std::env::var_os("G16_BLS_NTT_IFMA").is_none_or(|v| v != "0")
}

/// An `Fr` as the `R' = 2^260` multiplier: `w 2^256 * 16`, reduced.
fn twiddle_limbs(w: RawFr, sixteen: RawFr) -> [u64; 5] {
    to_52(w.mul(sixteen).0)
}

fn sixteen() -> RawFr {
    let mut x = RawFr::ONE;
    for _ in 0..4 {
        x = x.double();
    }
    x
}

/// Eight lanes of five limbs, laid out to load as a [`V`].
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Lanes([[u64; 8]; 5]);

/// `w_len^i` for `i` in `0 ..= len/2`, one `Vec` a limb.
struct Table {
    limbs: [Vec<u64>; 5],
    /// `len / 2`, the index of the last entry.
    top: usize,
}

impl Table {
    /// For span `len` from `tw[k] = w_n^k`, `k < n/2`.
    fn new(tw: &[RawFr], n: usize, len: usize) -> Self {
        let (top, stride, s) = (len / 2, n / len, sixteen());
        let all: Vec<[u64; 5]> = (0..=top)
            .into_par_iter()
            .map(|i| {
                let w = if i == top {
                    RawFr::ONE.neg()
                } else {
                    tw[i * stride]
                };
                twiddle_limbs(w, s)
            })
            .collect();
        Table {
            limbs: std::array::from_fn(|j| all.iter().map(|l| l[j]).collect()),
            top,
        }
    }

    /// `w^(i + t)` in lane `t`.
    ///
    /// # Safety
    /// IFMA available; `i + 8 <= top`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn load(&self, i: usize) -> V {
        debug_assert!(i + 8 <= self.top);
        std::array::from_fn(|j| _mm512_loadu_si512(self.limbs[j].as_ptr().add(i) as *const _))
    }

    /// `-w^-(i + t)`, which is `w^(top - i - t)`, in lane `t`.
    ///
    /// # Safety
    /// IFMA available; `i + 8 <= top`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn load_rev(&self, i: usize) -> V {
        debug_assert!(i + 8 <= self.top);
        let b = self.top - i - 7;
        let rev = _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        std::array::from_fn(|j| {
            let x = _mm512_loadu_si512(self.limbs[j].as_ptr().add(b) as *const _);
            _mm512_permutexvar_epi64(rev, x)
        })
    }
}

/// Where pair `p` of a pass finds its twiddles: `p` counts vectors across a strip chunk of
/// `1 << cl` vectors, then strips `m` elements apart, from column `j0`.
struct Tw<'a> {
    tab: &'a Table,
    cl: u32,
    m: usize,
    j0: usize,
}

impl Tw<'_> {
    #[inline]
    fn index(&self, p: usize) -> usize {
        (p >> self.cl) * self.m + self.j0 + 8 * (p & ((1 << self.cl) - 1))
    }
}

// ---------------------------------------------------------------------------
// Lane-parallel lazy field arithmetic.
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn splat(c: &[u64; 5]) -> V {
    c.map(|x| _mm512_set1_epi64(x as i64))
}

#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn load_lanes(l: &Lanes) -> V {
    // SAFETY: `Lanes` is 64-byte aligned and each row is 64 bytes.
    std::array::from_fn(|j| unsafe { _mm512_load_si512(l.0[j].as_ptr() as *const _) })
}

/// Montgomery product `a w / 2^260`. `a` normalised, any value below `2^260`; `w` a table
/// entry, normalised and below `r`. The result is in `[0, 2r)` with limbs in `[0, 2^57)`,
/// carries left in place.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn mul(a: &V, w: &V) -> V {
    let z = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let k0 = _mm512_set1_epi64(K0 as i64);
    let p = splat(&P);
    let mut t = [z; 6];
    for &wi in w {
        for j in 0..5 {
            t[j] = _mm512_madd52lo_epu64(t[j], a[j], wi);
        }
        for j in 0..5 {
            t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], a[j], wi);
        }
        let m = _mm512_madd52lo_epu64(z, t[0], k0);
        // `t[0] + lo(m p[0])` is a multiple of 2^52, so what it carries is `t[0]` rounded up.
        let carry = _mm512_srli_epi64::<52>(_mm512_add_epi64(t[0], mask));
        for j in 1..5 {
            t[j] = _mm512_madd52lo_epu64(t[j], m, p[j]);
        }
        for j in 0..5 {
            t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], m, p[j]);
        }
        t[1] = _mm512_add_epi64(t[1], carry);
        t = [t[1], t[2], t[3], t[4], t[5], z];
    }
    [t[0], t[1], t[2], t[3], t[4]]
}

/// `a + b`, limb by limb.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn add(a: &V, b: &V) -> V {
    std::array::from_fn(|j| _mm512_add_epi64(a[j], b[j]))
}

/// `a - b + c`, limb by limb; limbs may go negative. `c` is a multiple of `r` no smaller
/// than the bound on `b`, so the value does not.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn sub_c(a: &V, b: &V, c: &[u64; 5]) -> V {
    std::array::from_fn(|j| {
        _mm512_add_epi64(_mm512_sub_epi64(a[j], b[j]), _mm512_set1_epi64(c[j] as i64))
    })
}

/// Carries propagated: limbs 0 to 3 in `[0, 2^52)`, the value unchanged. Limbs in are
/// signed and below `2^62` in magnitude; a value in `[0, 2^260)` leaves normalised.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn norm(x: &V) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut r = *x;
    for j in 0..4 {
        r[j + 1] = _mm512_add_epi64(r[j + 1], _mm512_srai_epi64::<52>(r[j]));
        r[j] = _mm512_and_si512(r[j], mask);
    }
    r
}

/// A value in `[0, 2^260)`, limbs signed and below `2^62` in magnitude, to the same
/// residue in `[0, 1.18 r)`, normalised: `q r` comes off for an estimate `q` of `v / r`
/// from the top limb that is never above it.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn reduce(x: &V) -> V {
    let z = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let h = _mm512_max_epi64(_mm512_srai_epi64::<39>(x[4]), z);
    let q = _mm512_madd52hi_epu64(z, h, _mm512_set1_epi64(QC as i64));
    // v + q (2^260 - r), modulo 2^260.
    let n = splat(&RNEG);
    let mut t = *x;
    for j in 0..5 {
        t[j] = _mm512_madd52lo_epu64(t[j], q, n[j]);
    }
    for j in 0..4 {
        t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], q, n[j]);
    }
    let mut r = norm(&t);
    r[4] = _mm512_and_si512(r[4], mask);
    r
}

/// `x - r` where that does not borrow, else `x`. Normalised limbs in and out; `[0, 2r)`
/// to `[0, r)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn cond_sub(x: &V) -> V {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut d = *x;
    let mut borrow = _mm512_setzero_si512();
    for j in 0..5 {
        let t = _mm512_sub_epi64(
            _mm512_sub_epi64(x[j], _mm512_set1_epi64(P[j] as i64)),
            borrow,
        );
        borrow = _mm512_srli_epi64::<63>(t);
        d[j] = _mm512_and_si512(t, mask);
    }
    let keep = _mm512_test_epi64_mask(borrow, borrow);
    std::array::from_fn(|j| _mm512_mask_blend_epi64(keep, d[j], x[j]))
}

// ---------------------------------------------------------------------------
// Moving between `[RawFr]` and lanes.
// ---------------------------------------------------------------------------

/// Four 64-bit limb vectors (lane `t` = element `t`'s limb) into radix 2^52.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn split_52(l: [__m512i; 4]) -> V {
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

/// The inverse of [`split_52`]: a normalised value below `2^256`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn join_64(v: &V) -> [__m512i; 4] {
    [
        _mm512_or_si512(v[0], _mm512_slli_epi64::<52>(v[1])),
        _mm512_or_si512(_mm512_srli_epi64::<12>(v[1]), _mm512_slli_epi64::<40>(v[2])),
        _mm512_or_si512(_mm512_srli_epi64::<24>(v[2]), _mm512_slli_epi64::<28>(v[3])),
        _mm512_or_si512(_mm512_srli_epi64::<36>(v[3]), _mm512_slli_epi64::<16>(v[4])),
    ]
}

/// Four registers of two elements each (`r[k]` = elements `2k, 2k + 1`, limbs in order)
/// into four limb vectors.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn deinterleave(r: [__m512i; 4]) -> [__m512i; 4] {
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
fn interleave(l: [__m512i; 4]) -> [__m512i; 4] {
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

/// Eight consecutive elements at `p`, each below `2^256`, normalised.
///
/// # Safety
/// IFMA available, `p .. p + 8` readable.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn load8(p: *const RawFr) -> V {
    let q = p as *const __m512i;
    split_52(deinterleave([
        _mm512_loadu_si512(q as *const _),
        _mm512_loadu_si512(q.add(1) as *const _),
        _mm512_loadu_si512(q.add(2) as *const _),
        _mm512_loadu_si512(q.add(3) as *const _),
    ]))
}

/// A normalised `v` below `2^256` to eight consecutive elements.
///
/// # Safety
/// IFMA available, `p .. p + 8` writable.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn store8(p: *mut RawFr, v: &V) {
    let r = interleave(join_64(v));
    let q = p as *mut __m512i;
    for (k, x) in r.iter().enumerate() {
        _mm512_storeu_si512(q.add(k) as *mut _, *x);
    }
}

/// A normalised `v` below `2^256` to elements `p[8t]`, `t` in `0..8`.
///
/// # Safety
/// IFMA available, `p[0 .. 57]` writable.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn store8_stride8(p: *mut RawFr, v: &V) {
    let r = interleave(join_64(v));
    for (k, x) in r.iter().enumerate() {
        _mm256_storeu_si256(p.add(8 * 2 * k) as *mut __m256i, _mm512_castsi512_si256(*x));
        _mm256_storeu_si256(
            p.add(8 * (2 * k + 1)) as *mut __m256i,
            _mm512_extracti64x4_epi64::<1>(*x),
        );
    }
}

/// `out[j]` lane `i` = `a[i]` lane `j`, limb by limb.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn transpose8(a: &mut [V; 8]) {
    let s_lo = _mm512_set_epi64(14, 6, 12, 4, 10, 2, 8, 0);
    let s_hi = _mm512_set_epi64(15, 7, 13, 5, 11, 3, 9, 1);
    let q_lo = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
    let q_hi = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);
    let o_lo = _mm512_set_epi64(11, 10, 9, 8, 3, 2, 1, 0);
    let o_hi = _mm512_set_epi64(15, 14, 13, 12, 7, 6, 5, 4);
    for j in 0..5 {
        let r: [__m512i; 8] = std::array::from_fn(|i| a[i][j]);
        // 2x2 blocks: s[2k] = [r_{2k}[0] r_{2k+1}[0] r_{2k}[2] r_{2k+1}[2] ...].
        let mut s = [_mm512_setzero_si512(); 8];
        for k in 0..4 {
            s[2 * k] = _mm512_permutex2var_epi64(r[2 * k], s_lo, r[2 * k + 1]);
            s[2 * k + 1] = _mm512_permutex2var_epi64(r[2 * k], s_hi, r[2 * k + 1]);
        }
        // 4x4: q[4h + c] holds column c (mod 4 pairs) for rows 4h .. 4h + 4.
        let mut q = [_mm512_setzero_si512(); 8];
        for h in 0..2 {
            let (e, o) = (s[4 * h], s[4 * h + 2]);
            let (e1, o1) = (s[4 * h + 1], s[4 * h + 3]);
            q[4 * h] = _mm512_permutex2var_epi64(e, q_lo, o); // cols 0, 4
            q[4 * h + 2] = _mm512_permutex2var_epi64(e, q_hi, o); // cols 2, 6
            q[4 * h + 1] = _mm512_permutex2var_epi64(e1, q_lo, o1); // cols 1, 5
            q[4 * h + 3] = _mm512_permutex2var_epi64(e1, q_hi, o1); // cols 3, 7
        }
        for c in 0..4 {
            a[c][j] = _mm512_permutex2var_epi64(q[c], o_lo, q[4 + c]);
            a[c + 4][j] = _mm512_permutex2var_epi64(q[c], o_hi, q[4 + c]);
        }
    }
}

// ---------------------------------------------------------------------------
// Passes over scratch lanes.
// ---------------------------------------------------------------------------

thread_local! {
    /// A task's scratch lanes, kept by its thread: no task here runs another inside it.
    static SCRATCH: RefCell<Vec<V>> = const { RefCell::new(Vec::new()) };
}

/// `f` on `vectors` scratch vectors of this thread, all zero. Every `f` here leaves them
/// zero again: the lanes hold images of the vector, which in a proof is the witness's, so
/// each kernel clears a vector with [`wipe`] as it stores it back.
fn with_scratch(vectors: usize, f: impl FnOnce(&mut [V])) {
    SCRATCH.with_borrow_mut(|s| {
        if s.len() < vectors {
            // SAFETY: an all-zero bit pattern is a valid __m512i.
            s.resize(vectors, unsafe { core::mem::zeroed() });
        }
        f(&mut s[..vectors]);
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    })
}

/// Zero one scratch vector by volatile writes, which the optimiser may not drop; the
/// fence is [`with_scratch`]'s. In the loop that stores the vector back, while its lines
/// are in L1: a pass of its own over a block's 160 KiB cost a transform 7%.
#[inline(always)]
fn wipe(x: &mut V) {
    // SAFETY: `x` is a valid, aligned, exclusive `&mut V`, and zero is a valid one.
    unsafe { core::ptr::write_volatile(x, core::mem::zeroed()) };
}

/// One inverse pass pairing vectors `hv` apart: `(a, b)` to `(a + b, (a - b) w^-i)`.
/// Values in below 16 (with `REDUCE`, also limbs below `2^60`); the product leaves below
/// 2, the sum below twice its inputs or, with `REDUCE`, below 1.18.
///
/// # Safety
/// IFMA available; `s.len()` a multiple of `2 hv`; `tw` in range for `hv` pairs.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn dif_pass<const REDUCE: bool>(s: &mut [V], hv: usize, tw: &Tw) {
    for blk in s.chunks_exact_mut(2 * hv) {
        let (lo, hi) = blk.split_at_mut(hv);
        for p in 0..hv {
            let w = tw.tab.load_rev(tw.index(p));
            let (a, b) = (lo[p], hi[p]);
            let sum = add(&a, &b);
            lo[p] = if REDUCE { reduce(&sum) } else { sum };
            hi[p] = mul(&norm(&sub_c(&b, &a, &C16)), &w);
        }
    }
}

/// One forward pass pairing vectors `hv` apart: `(a, b)` to `(a + b w^i, a - b w^i)`.
/// Values in below `K <= 32`, out below `K + 2`.
///
/// # Safety
/// As [`dif_pass`].
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn dit_pass(s: &mut [V], hv: usize, tw: &Tw) {
    for blk in s.chunks_exact_mut(2 * hv) {
        let (lo, hi) = blk.split_at_mut(hv);
        for p in 0..hv {
            let t = mul(&norm(&hi[p]), &tw.tab.load(tw.index(p)));
            let a = lo[p];
            lo[p] = add(&a, &t);
            hi[p] = sub_c(&a, &t, &C2);
        }
    }
}

/// The last three inverse passes on eight transposed vectors (run `l` in lane `l`), `e`
/// the splatted `w_8^-1, w_8^-2, w_8^-3`. Values in below 2, out below 16.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn tail(x: &mut [V; 8], e: &[[u64; 5]; 3]) {
    let (w1, w2, w3) = (splat(&e[0]), splat(&e[1]), splat(&e[2]));
    let (u0, u4) = (add(&x[0], &x[4]), sub_c(&x[0], &x[4], &C2));
    let (u1, u5) = (
        add(&x[1], &x[5]),
        mul(&norm(&sub_c(&x[1], &x[5], &C2)), &w1),
    );
    let (u2, u6) = (
        add(&x[2], &x[6]),
        mul(&norm(&sub_c(&x[2], &x[6], &C2)), &w2),
    );
    let (u3, u7) = (
        add(&x[3], &x[7]),
        mul(&norm(&sub_c(&x[3], &x[7], &C2)), &w3),
    );
    // u0 .. u4 below 4, u5 .. u7 below 2.
    let (v0, v2) = (add(&u0, &u2), sub_c(&u0, &u2, &C4));
    let (v1, v3) = (add(&u1, &u3), mul(&norm(&sub_c(&u1, &u3, &C4)), &w2));
    let (v4, v6) = (add(&u4, &u6), sub_c(&u4, &u6, &C2));
    let (v5, v7) = (add(&u5, &u7), mul(&norm(&sub_c(&u5, &u7, &C2)), &w2));
    // v0, v1, v2 below 8, v4, v6 below 6, v5 below 4, v3, v7 below 2.
    x[0] = add(&v0, &v1);
    x[1] = sub_c(&v0, &v1, &C8);
    x[2] = add(&v2, &v3);
    x[3] = sub_c(&v2, &v3, &C2);
    x[4] = add(&v4, &v5);
    x[5] = sub_c(&v4, &v5, &C4);
    x[6] = add(&v6, &v7);
    x[7] = sub_c(&v6, &v7, &C2);
}

/// The first three forward passes on eight transposed vectors, `e` the splatted
/// `w_8, w_8^2, w_8^3`. Values in below 2, out below 10.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn head(x: &mut [V; 8], e: &[[u64; 5]; 3]) {
    let (w1, w2, w3) = (splat(&e[0]), splat(&e[1]), splat(&e[2]));
    let (a0, a1) = (add(&x[0], &x[1]), sub_c(&x[0], &x[1], &C2));
    let (a2, a3) = (add(&x[2], &x[3]), sub_c(&x[2], &x[3], &C2));
    let (a4, a5) = (add(&x[4], &x[5]), sub_c(&x[4], &x[5], &C2));
    let (a6, a7) = (add(&x[6], &x[7]), sub_c(&x[6], &x[7], &C2));
    // All below 4.
    let (b0, b2) = (add(&a0, &a2), sub_c(&a0, &a2, &C4));
    let t = mul(&norm(&a3), &w2);
    let (b1, b3) = (add(&a1, &t), sub_c(&a1, &t, &C2));
    let (b4, b6) = (add(&a4, &a6), sub_c(&a4, &a6, &C4));
    let t = mul(&norm(&a7), &w2);
    let (b5, b7) = (add(&a5, &t), sub_c(&a5, &t, &C2));
    // b0, b2, b4, b6 below 8, the odd ones below 6. The two that double again reduce.
    x[0] = reduce(&add(&b0, &b4));
    x[4] = reduce(&sub_c(&b0, &b4, &C8));
    let t = mul(&norm(&b5), &w1);
    x[1] = add(&b1, &t);
    x[5] = sub_c(&b1, &t, &C2);
    let t = mul(&norm(&b6), &w2);
    x[2] = add(&b2, &t);
    x[6] = sub_c(&b2, &t, &C2);
    let t = mul(&norm(&b7), &w3);
    x[3] = add(&b3, &t);
    x[7] = sub_c(&b3, &t, &C2);
}

/// A raw pointer rayon tasks share; each task writes elements no other touches.
#[derive(Clone, Copy)]
struct Shared(*mut RawFr);
// SAFETY: the tasks that receive it index disjoint elements.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn get(self) -> *mut RawFr {
        self.0
    }
}

/// The tables of one domain and shift, in lane form.
pub(super) struct Ifma {
    n: usize,
    /// `tables[k]` serves butterflies of span `16 << k`.
    tables: Vec<Table>,
    /// `w_8^k` and `w_8^-k`, `k` in 1 to 3.
    eighth: [[u64; 5]; 3],
    eighth_inv: [[u64; 5]; 3],
    /// The parent's `coset` as multipliers, in the order a block's transposed runs meet
    /// it: vector `8G + i` holds positions `64G + 8l + i` in lane `l`.
    coset: Vec<Lanes>,
    /// The parent's `back` likewise; empty without it.
    back: Vec<Lanes>,
}

fn lanes_table(src: &[RawFr]) -> Vec<Lanes> {
    let s = sixteen();
    (0..src.len() / 8)
        .into_par_iter()
        .map(|v| {
            let (run, i) = (v / 8 * 64, v % 8);
            let mut out = Lanes([[0; 8]; 5]);
            for l in 0..8 {
                let x = twiddle_limbs(src[run + 8 * l + i], s);
                for j in 0..5 {
                    out.0[j][l] = x[j];
                }
            }
            out
        })
        .collect()
}

impl Ifma {
    /// From the parent's scalar tables of a domain of at least [`MIN`] elements.
    pub(super) fn new(tw: &[RawFr], coset: &[RawFr], back: &[RawFr]) -> Self {
        assert_eq!(coset.len(), 2 * tw.len());
        Self::with_tables(tw, coset, back)
    }

    /// The twiddles alone, which is all [`Self::ntt`] reads.
    pub(super) fn forward(tw: &[RawFr]) -> Self {
        Self::with_tables(tw, &[], &[])
    }

    fn with_tables(tw: &[RawFr], coset: &[RawFr], back: &[RawFr]) -> Self {
        let n = 2 * tw.len();
        assert!(n >= MIN && n.is_power_of_two());
        let s = sixteen();
        let tables = (4..=n.trailing_zeros())
            .map(|k| Table::new(tw, n, 1 << k))
            .collect();
        let eighth = [1, 2, 3].map(|k| twiddle_limbs(tw[k * n / 8], s));
        // w^-k = -w^(n/2 - k).
        let eighth_inv = [3, 2, 1].map(|k| twiddle_limbs(tw[k * n / 8].neg(), s));
        Ifma {
            n,
            tables,
            eighth,
            eighth_inv,
            coset: lanes_table(coset),
            back: lanes_table(back),
        }
    }

    fn table(&self, span: usize) -> &Table {
        &self.tables[span.trailing_zeros() as usize - 4]
    }

    fn block(&self) -> usize {
        BLOCK.min(self.n)
    }

    /// The wide sweeps, widest first: the span of the first pass and how many passes.
    fn groups(&self) -> Vec<(usize, u32)> {
        let wide = self.n.trailing_zeros() - self.block().trailing_zeros();
        let count = wide.div_ceil(GROUP_MAX);
        let mut top = self.n;
        (0..count)
            .map(|i| {
                let g = wide / count + u32::from(i < wide % count);
                let len = top;
                top >>= g;
                (len, g)
            })
            .collect()
    }

    /// The parent's `intt_coset_ntt`.
    pub(super) fn intt_coset_ntt(&self, v: &mut [RawFr]) {
        let (block, groups) = (self.block(), self.groups());
        for &(len, g) in &groups {
            self.wide::<true>(v, len, g, false);
        }
        let last = groups.is_empty();
        v.par_chunks_mut(block)
            .zip(self.coset.par_chunks(block / 8))
            .for_each(|(piece, c)| {
                // SAFETY: `Ifma` exists only where the kernels run; every piece is a whole
                // block with its coset vectors.
                with_scratch(block / 8, |s| unsafe {
                    self.block_fused(piece, c, s, last)
                })
            });
        for (i, &(len, g)) in groups.iter().enumerate().rev() {
            self.wide::<false>(v, len, g, i == 0);
        }
    }

    /// The forward transform alone, bit-reversed order in and natural order out: the
    /// forward half of `intt_coset_ntt`.
    pub(super) fn ntt(&self, v: &mut [RawFr]) {
        let (block, groups) = (self.block(), self.groups());
        let last = groups.is_empty();
        v.par_chunks_mut(block).for_each(|piece| {
            // SAFETY: as in `intt_coset_ntt`.
            with_scratch(block / 8, |s| unsafe { self.block_forward(piece, s, last) })
        });
        for (i, &(len, g)) in groups.iter().enumerate().rev() {
            self.wide::<false>(v, len, g, i == 0);
        }
    }

    /// The parent's `coset_to_coefficients`.
    pub(super) fn coset_to_coefficients(&self, v: &mut [RawFr]) {
        assert_eq!(
            self.back.len(),
            self.n / 8,
            "built without with_coefficients"
        );
        let block = self.block();
        for (len, g) in self.groups() {
            self.wide::<true>(v, len, g, false);
        }
        v.par_chunks_mut(block)
            .zip(self.back.par_chunks(block / 8))
            .for_each(|(piece, c)| {
                // SAFETY: as in `intt_coset_ntt`.
                with_scratch(block / 8, |s| unsafe { self.block_back(piece, c, s) })
            });
    }

    /// The `g` passes from span `len` down (`DIF`, inverse) or up to it (forward), over
    /// every block of `len`, a [`CHUNK`] of columns of the `2^g` strips a task.
    fn wide<const DIF: bool>(&self, v: &mut [RawFr], len: usize, g: u32, last: bool) {
        let m = len >> g;
        let w = m.min(CHUNK);
        let per = m / w;
        let base = Shared(v.as_mut_ptr());
        (0..self.n / len * per).into_par_iter().for_each(|t| {
            // SAFETY: `Ifma` exists only where the kernels run. Task `t` owns columns
            // `j0 .. j0 + w` of the strips of block `t / per`, all inside `v`.
            with_scratch((w / 8) << g, |s| unsafe {
                let p = base.get().add(t / per * len);
                self.wide_task::<DIF>(p, len, g, t % per * w, w, s, last);
            })
        });
    }

    /// # Safety
    /// IFMA available; `p` the start of a block of `len` elements this task may write at
    /// columns `j0 .. j0 + w` of each of its `2^g` strips; `s` of `(w / 8) << g` vectors.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn wide_task<const DIF: bool>(
        &self,
        p: *mut RawFr,
        len: usize,
        g: u32,
        j0: usize,
        w: usize,
        s: &mut [V],
        last: bool,
    ) {
        let (m, cv) = (len >> g, w / 8);
        for (k, strip) in s.chunks_exact_mut(cv).enumerate() {
            for (i, x) in strip.iter_mut().enumerate() {
                *x = load8(p.add(k * m + j0 + 8 * i));
            }
        }
        let tw = |q: u32| Tw {
            tab: self.table(len >> q),
            cl: cv.trailing_zeros(),
            m,
            j0,
        };
        if DIF {
            for q in 0..g {
                let hv = cv << (g - 1 - q);
                if (g - 1 - q).is_multiple_of(4) {
                    dif_pass::<true>(s, hv, &tw(q));
                } else {
                    dif_pass::<false>(s, hv, &tw(q));
                }
            }
        } else {
            for q in (0..g).rev() {
                dit_pass(s, cv << (g - 1 - q), &tw(q));
            }
        }
        for (k, strip) in s.chunks_exact_mut(cv).enumerate() {
            for (i, v) in strip.iter_mut().enumerate() {
                // Inverse: below 2 after the reducing last pass. Forward: below 2 + 2g.
                let x = if DIF { norm(v) } else { reduce(v) };
                let x = if last { cond_sub(&x) } else { x };
                store8(p.add(k * m + j0 + 8 * i), &x);
                wipe(v);
            }
        }
    }

    /// The inverse passes of span `block` down to 16 on consecutive vectors.
    ///
    /// # Safety
    /// IFMA available; `s` a whole block's vectors, values below 2.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn dif_body(&self, s: &mut [V]) {
        let passes = (8 * s.len()).trailing_zeros() - 3;
        for q in 0..passes {
            let hv = s.len() >> (q + 1);
            let tw = Tw {
                tab: self.table(16 * hv),
                cl: usize::BITS - 1,
                m: 0,
                j0: 0,
            };
            if (passes - 1 - q).is_multiple_of(4) {
                dif_pass::<true>(s, hv, &tw);
            } else {
                dif_pass::<false>(s, hv, &tw);
            }
        }
    }

    /// One block of `intt_coset_ntt`: inverse, the coset factors `c`, forward.
    ///
    /// # Safety
    /// IFMA available; `piece` a whole block, `c` and `s` its `piece.len() / 8` vectors.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn block_fused(&self, piece: &mut [RawFr], c: &[Lanes], s: &mut [V], last: bool) {
        let p = piece.as_mut_ptr();
        for (i, x) in s.iter_mut().enumerate() {
            *x = load8(p.add(8 * i));
        }
        self.dif_body(s);
        for (run, c) in s
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(c.as_chunks::<8>().0)
        {
            transpose8(run);
            tail(run, &self.eighth_inv);
            for (x, c) in run.iter_mut().zip(c) {
                *x = mul(&norm(x), &load_lanes(c));
            }
            head(run, &self.eighth);
            transpose8(run);
        }
        let mut hv = 1;
        while hv < s.len() {
            let tw = Tw {
                tab: self.table(16 * hv),
                cl: usize::BITS - 1,
                m: 0,
                j0: 0,
            };
            dit_pass(s, hv, &tw);
            hv *= 2;
        }
        for (i, v) in s.iter_mut().enumerate() {
            let x = reduce(v);
            let x = if last { cond_sub(&x) } else { x };
            store8(p.add(8 * i), &x);
            wipe(v);
        }
    }

    /// One block of `ntt`: [`Self::block_fused`] past its factors, on elements below `r`.
    ///
    /// # Safety
    /// IFMA available; `piece` a whole block, `s` its `piece.len() / 8` vectors.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn block_forward(&self, piece: &mut [RawFr], s: &mut [V], last: bool) {
        let p = piece.as_mut_ptr();
        for (i, x) in s.iter_mut().enumerate() {
            *x = load8(p.add(8 * i));
        }
        for run in s.as_chunks_mut::<8>().0 {
            transpose8(run);
            head(run, &self.eighth);
            transpose8(run);
        }
        let mut hv = 1;
        while hv < s.len() {
            let tw = Tw {
                tab: self.table(16 * hv),
                cl: usize::BITS - 1,
                m: 0,
                j0: 0,
            };
            dit_pass(s, hv, &tw);
            hv *= 2;
        }
        for (i, v) in s.iter_mut().enumerate() {
            let x = reduce(v);
            let x = if last { cond_sub(&x) } else { x };
            store8(p.add(8 * i), &x);
            wipe(v);
        }
    }

    /// One block of `coset_to_coefficients`: inverse, then the factors `c`, reduced.
    ///
    /// # Safety
    /// As [`Self::block_fused`].
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn block_back(&self, piece: &mut [RawFr], c: &[Lanes], s: &mut [V]) {
        let p = piece.as_mut_ptr();
        for (i, x) in s.iter_mut().enumerate() {
            *x = load8(p.add(8 * i));
        }
        self.dif_body(s);
        let runs = s
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(c.as_chunks::<8>().0);
        for (g, (run, c)) in runs.enumerate() {
            transpose8(run);
            tail(run, &self.eighth_inv);
            for (i, (v, c)) in run.iter_mut().zip(c).enumerate() {
                let x = cond_sub(&norm(&mul(&norm(v), &load_lanes(c))));
                store8_stride8(p.add(64 * g + i), &x);
                wipe(v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{AdditiveGroup, Field, PrimeField};
    use snarkrs_field::bls12_381::Fr;

    fn have() -> bool {
        is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512ifma")
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }
    }

    fn limbs(v: &V, t: usize) -> [i64; 5] {
        std::array::from_fn(|j| unsafe { core::mem::transmute::<__m512i, [i64; 8]>(v[j]) }[t])
    }

    /// Lane `t` of `v`, a nonnegative value, in 64-bit limbs.
    fn lane(v: &V, t: usize) -> [u64; 6] {
        let l = limbs(v, t);
        let mut n = [0u64; 6];
        let mut carry = 0i128;
        for j in 0..5 {
            let x = l[j] as i128 + carry;
            n[j] = (x & MASK as i128) as u64;
            carry = x >> 52;
        }
        assert!(carry >= 0, "negative value");
        n[5] = carry as u64;
        let mut out = [0u64; 6];
        for j in 0..6 {
            let (w, s) = (52 * j / 64, 52 * j % 64);
            out[w] |= n[j] << s;
            if s > 12 && w + 1 < 6 {
                out[w + 1] |= n[j] >> (64 - s);
            }
        }
        out
    }

    fn times_r(k: u64) -> [u64; 6] {
        let mut out = [0u64; 6];
        let mut carry = 0u128;
        for w in 0..4 {
            let t = FR_MOD[w] as u128 * k as u128 + carry;
            out[w] = t as u64;
            carry = t >> 64;
        }
        out[4] = carry as u64;
        out
    }

    fn less(a: &[u64; 6], b: &[u64; 6]) -> bool {
        for w in (0..6).rev() {
            if a[w] != b[w] {
                return a[w] < b[w];
            }
        }
        false
    }

    /// A nonnegative 384-bit integer modulo r.
    fn residue(x: &[u64; 6]) -> Fr {
        let mut bytes = Vec::new();
        for w in x {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Fr::from_le_bytes_mod_order(&bytes)
    }

    fn from_limbs(l: [[i64; 5]; 8]) -> V {
        std::array::from_fn(|j| unsafe {
            core::mem::transmute::<[i64; 8], __m512i>(std::array::from_fn(|t| l[t][j]))
        })
    }

    /// Normalised limbs of a value below `2^260`, some lanes at the edges.
    fn sample(rng: &mut Rng, top: u64) -> [[i64; 5]; 8] {
        std::array::from_fn(|_| {
            let mut l: [i64; 5] = std::array::from_fn(|_| (rng.next() & MASK) as i64);
            l[4] = (rng.next() % (top + 1)) as i64;
            match rng.next() % 16 {
                0 => [0; 5],
                1 => [
                    MASK as i64,
                    MASK as i64,
                    MASK as i64,
                    MASK as i64,
                    top as i64,
                ],
                2 if top >= C2[4] => P.map(|x| x as i64),
                3 if top >= C2[4] => C2.map(|x| x as i64),
                _ => l,
            }
        })
    }

    /// The same values with carries pushed around: limbs signed, up to `2^61`.
    fn smear(rng: &mut Rng, l: [[i64; 5]; 8]) -> [[i64; 5]; 8] {
        l.map(|mut x| {
            for j in 0..4 {
                let c = (rng.next() % (1 << 10)) as i64 - (1 << 9);
                x[j] += c << 52;
                x[j + 1] -= c;
            }
            x
        })
    }

    #[test]
    fn constants_are_what_they_say() {
        let two260 = Fr::from(2u64).pow([260]);
        let val = |l: &[u64; 5]| {
            (0..5).fold(Fr::ZERO, |acc, j| {
                acc + Fr::from(l[j]) * Fr::from(2u64).pow([52 * j as u64])
            })
        };
        assert_eq!(val(&P), Fr::ZERO);
        assert_eq!(val(&RNEG), two260);
        for (c, k) in [(P, 1), (C2, 2), (C4, 4), (C8, 8), (C16, 16)] {
            let v: V = unsafe { core::mem::transmute(c.map(|x| [x; 8])) };
            assert_eq!(lane(&v, 0), times_r(k));
        }
        assert_eq!((K0.wrapping_mul(P[0]).wrapping_add(1)) & MASK, 0);
    }

    #[test]
    fn mul_is_montgomery_below_2r() {
        if !have() {
            return;
        }
        let mut rng = Rng(1);
        let inv = Fr::from(2u64).pow([260]).inverse().unwrap();
        for _ in 0..2000 {
            let a = sample(&mut rng, MASK);
            let mut w = sample(&mut rng, P[4]);
            for x in w.iter_mut() {
                // below r
                let v = from_limbs([*x; 8]);
                if !less(&lane(&v, 0), &times_r(1)) {
                    x[4] = (P[4] - 1) as i64;
                }
            }
            let (av, wv) = (from_limbs(a), from_limbs(w));
            let got = unsafe { mul(&av, &wv) };
            for t in 0..8 {
                let g = lane(&got, t);
                assert!(less(&g, &times_r(2)));
                assert_eq!(
                    residue(&g),
                    residue(&lane(&av, t)) * residue(&lane(&wv, t)) * inv
                );
                assert!(limbs(&got, t).iter().all(|l| (0..1 << 57).contains(l)));
            }
        }
    }

    #[test]
    fn norm_reduce_and_cond_sub_keep_the_residue() {
        if !have() {
            return;
        }
        let mut rng = Rng(2);
        // 6 r / 5, the bound `reduce` is checked against.
        let bound = {
            let mut b = times_r(6);
            let mut rem = 0u128;
            for w in (0..6).rev() {
                let t = (rem << 64) | b[w] as u128;
                b[w] = (t / 5) as u64;
                rem = t % 5;
            }
            b
        };
        for round in 0..4000 {
            let top = if round % 2 == 0 {
                MASK
            } else {
                MASK >> (round % 13)
            };
            let clean = sample(&mut rng, top);
            let x = from_limbs(smear(&mut rng, clean));
            let want = lane(&from_limbs(clean), 0);
            assert_eq!(lane(&x, 0), want);
            let (n, r) = unsafe { (norm(&x), reduce(&x)) };
            let c = unsafe { cond_sub(&r) };
            for t in 0..8 {
                let v = lane(&from_limbs(clean), t);
                assert_eq!(lane(&n, t), v);
                let g = lane(&r, t);
                assert!(less(&g, &bound), "reduce left {g:?}");
                assert_eq!(residue(&g), residue(&v));
                let g = lane(&c, t);
                assert!(less(&g, &times_r(1)));
                assert_eq!(residue(&g), residue(&v));
                for x in [n, r, c] {
                    assert!(limbs(&x, t).iter().all(|l| (0..=MASK as i64).contains(l)));
                }
            }
        }
    }

    #[test]
    fn lanes_round_trip_and_transpose() {
        if !have() {
            return;
        }
        let mut rng = Rng(3);
        let xs: Vec<RawFr> = (0..64)
            .map(|_| {
                let b: Vec<u8> = (0..8).flat_map(|_| rng.next().to_le_bytes()).collect();
                RawFr::from_fr(&Fr::from_le_bytes_mod_order(&b))
            })
            .collect();
        let mut out = vec![RawFr::ZERO; 64];
        unsafe {
            store8(out.as_mut_ptr(), &load8(xs.as_ptr()));
            assert_eq!(&out[..8], &xs[..8]);
            let mut o2 = vec![RawFr::ZERO; 64];
            store8_stride8(o2.as_mut_ptr().add(3), &load8(xs.as_ptr()));
            for t in 0..8 {
                assert_eq!(o2[3 + 8 * t], xs[t]);
            }
            let mut rows: [V; 8] = std::array::from_fn(|i| load8(xs.as_ptr().add(8 * i)));
            transpose8(&mut rows);
            for (i, r) in rows.iter().enumerate() {
                store8(out.as_mut_ptr(), r);
                for t in 0..8 {
                    assert_eq!(out[t], xs[8 * t + i]);
                }
            }
        }
    }

    /// Lanes of this thread's scratch, and how many of their limbs are not zero.
    fn scratch_left() -> (usize, usize) {
        SCRATCH.with_borrow(|s| {
            let limbs = s.iter().flatten();
            let set = limbs
                .flat_map(|x| unsafe { core::mem::transmute::<__m512i, [u64; 8]>(*x) })
                .filter(|&l| l != 0);
            (s.len(), set.count())
        })
    }

    /// Every thread a transform ran on holds its scratch zeroed afterwards: each of the
    /// three transforms, so each block kernel and both directions of the wide sweeps.
    #[test]
    fn scratch_is_zero_after_a_transform() {
        if !have() {
            return;
        }
        let d = snarkrs_field::DomainOf::<snarkrs_field::bls12_381::Bls12_381>::new(1 << 16);
        let tw = super::super::powers(d.unwrap().group_gen(), 1 << 15);
        let v: Vec<RawFr> = (0..1u64 << 16)
            .map(|i| RawFr::from_fr(&Fr::from(i * 7 + 3)))
            .collect();
        // Any tables do: the scratch is what is looked at.
        let t = Ifma::new(&tw, &v, &v);
        for which in 0..3 {
            let mut x = v.clone();
            match which {
                0 => t.intt_coset_ntt(&mut x),
                1 => t.ntt(&mut x),
                _ => t.coset_to_coefficients(&mut x),
            }
            let mut left = rayon::broadcast(|_| scratch_left());
            left.push(scratch_left());
            assert!(left.iter().any(|&(lanes, _)| lanes > 0));
            assert!(left.iter().all(|&(_, set)| set == 0), "{which}: {left:?}");
        }
    }
}
