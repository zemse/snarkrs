//! Branch-free BLS12-381 field arithmetic on raw Montgomery limbs: six-limb `Fq`, `Fq2`
//! over it, and four-limb `Fr`.
//!
//! The BLS twin of [`crate::raw`], written fresh for this curve's moduli rather than shared
//! with BN254's: the BN254 module is tuned and pinned, and nothing here may move it.
//!
//! Same contract as the BN254 layer. `RawFq`, `RawFq2` and `RawFr` are the limbs arkworks
//! stores (Montgomery form, little-endian, `R = 2^384` for `Fq` and `2^256` for `Fr`), so
//! conversion either way is a copy. Every operation keeps values fully reduced in
//! `[0, p)` and ends in a branch-free conditional subtraction, so results are bit-equal
//! to ark-ff's on every input, which `tests/bls12_381_raw.rs` checks over edge and random
//! operands.
//!
//! The multiply is the no-final-carry CIOS, valid when the modulus' top word is below
//! `2^63 - 1`: `0x1a0111ea397fe69a` for `Fq` (3 spare bits in 384) and
//! `0x73eda753299d7d48` for `Fr` (1 spare bit in 256). Sums of two reduced elements fit
//! the limbs on both fields, so add and sub need one conditional correction each.
//!
//! aarch64 runs the add, sub, multiply and `Fq` square as inline assembly
//! (`raw/aarch64.rs`). So does x86_64 (`raw/x86_64.rs`): cmov-reduced add and sub in every
//! build, and a `mulx`/`adcx`/`adox` multiply and `Fq` square, fixed at compile time in a
//! `+adx,+bmi2` build and behind BN254's CPU probe in any other, which keeps the portable
//! multiply where ADX or BMI2 is missing. On a c7i (Sapphire Rapids) with `+adx,+bmi2`
//! (`msm/examples/bls_intrinsics.rs`, ns, single thread, eight chains) `RawFq` mul went
//! from 44.7 to 27.4 (30.9 as one dependent chain, from 43.5), sqr from 44.1 to 26.6, add
//! from 6.3 to 2.5, sub from 5.5 to 2.6, and `RawFr` mul from 18.0 to 13.4, add from 3.9 to
//! 1.6, against ark-ff's 33.4 `Fq` and 16.3 `Fr` mul. On an M2 Max (`bls12_381_raw_ops`,
//! ns, single thread) the aarch64 square, the 42 products of x86_64's then the multiply's
//! reduction, is 38.7 as one chain and 28.8 over eight, where squaring by the multiply was
//! 41.4 and 31.9. Every other target runs the portable `u128` code below.

use super::{Fq, Fq2, Fr};
use ark_ff::{BigInt, Field};

use crate::mont::MontField;
use crate::raw::RawField;

/// BLS12-381 base field modulus, little-endian u64 limbs.
pub const FQ_MOD: [u64; 6] = [
    0xb9feffffffffaaab,
    0x1eabfffeb153ffff,
    0x6730d2a0f6b0f624,
    0x64774b84f38512bf,
    0x4b1ba7b6434bacd7,
    0x1a0111ea397fe69a,
];
/// `-q^{-1} mod 2^64`.
pub const FQ_N0: u64 = 0x89f3fffcfffcfffd;

/// BLS12-381 scalar field modulus, little-endian u64 limbs.
pub const FR_MOD: [u64; 4] = [
    0xffffffff00000001,
    0x53bda402fffe5bfe,
    0x3339d80809a1d805,
    0x73eda753299d7d48,
];
/// `-r^{-1} mod 2^64`.
pub const FR_N0: u64 = 0xfffffffeffffffff;

// ---------------------------------------------------------------------------
// Portable limb kernels, any limb count.
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[inline(always)]
fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = a as u128 + b as u128 + carry as u128;
    (t as u64, (t >> 64) as u64)
}

#[allow(dead_code)]
#[inline(always)]
fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let t = (a as u128)
        .wrapping_sub(b as u128)
        .wrapping_sub(borrow as u128);
    (t as u64, (t >> 127) as u64)
}

/// `t < m`. Only debug assertions call it.
fn is_reduced<const N: usize>(t: &[u64; N], m: &[u64; N]) -> bool {
    for i in (0..N).rev() {
        if t[i] != m[i] {
            return t[i] < m[i];
        }
    }
    false
}

/// `if t >= m { t - m } else { t }`, both candidates computed and blended by a mask.
#[allow(dead_code)]
#[inline(always)]
fn cond_sub<const N: usize>(t: [u64; N], m: &[u64; N]) -> [u64; N] {
    let mut r = [0u64; N];
    let mut b = 0;
    for i in 0..N {
        (r[i], b) = sbb(t[i], m[i], b);
    }
    let keep = b.wrapping_neg();
    for i in 0..N {
        r[i] = (t[i] & keep) | (r[i] & !keep);
    }
    r
}

/// `(a + b) mod m` for reduced inputs; the sum fits `N` limbs because `2m < 2^(64N)`.
#[allow(dead_code)]
#[inline(always)]
fn add_mod_portable<const N: usize>(a: [u64; N], b: [u64; N], m: &[u64; N]) -> [u64; N] {
    let mut s = [0u64; N];
    let mut c = 0;
    for i in 0..N {
        (s[i], c) = adc(a[i], b[i], c);
    }
    cond_sub(s, m)
}

/// `(a - b) mod m`, the modulus masked in when the difference borrows.
#[allow(dead_code)]
#[inline(always)]
fn sub_mod_portable<const N: usize>(a: [u64; N], b: [u64; N], m: &[u64; N]) -> [u64; N] {
    let mut d = [0u64; N];
    let mut bw = 0;
    for i in 0..N {
        (d[i], bw) = sbb(a[i], b[i], bw);
    }
    let mask = bw.wrapping_neg();
    let mut c = 0;
    for i in 0..N {
        (d[i], c) = adc(d[i], m[i] & mask, c);
    }
    d
}

/// Montgomery product, no-final-carry CIOS. Montgomery in, Montgomery out, reduced.
#[allow(dead_code)]
#[inline(always)]
fn mont_mul_portable<const N: usize>(a: [u64; N], b: &[u64; N], m: &[u64; N], n0: u64) -> [u64; N] {
    let mut t = [0u64; N];
    for &bi in b {
        let bi = bi as u128;
        let mut aa = t[0] as u128 + a[0] as u128 * bi;
        let t0 = aa as u64;
        aa >>= 64;
        let mm = t0.wrapping_mul(n0);
        let mut c = (t0 as u128 + (mm as u128) * (m[0] as u128)) >> 64;
        for j in 1..N {
            aa += t[j] as u128 + a[j] as u128 * bi;
            let tj = aa as u64;
            aa >>= 64;
            c += tj as u128 + (mm as u128) * (m[j] as u128);
            t[j - 1] = c as u64;
            c >>= 64;
        }
        // Exact by the top-word bound: no carry out of the top limb.
        t[N - 1] = (c as u64).wrapping_add(aa as u64);
    }
    cond_sub(t, m)
}

#[cfg(target_arch = "aarch64")]
mod aarch64;
mod inv;

#[cfg(target_arch = "aarch64")]
use aarch64::{add_mod4, add_mod6, mont_mul4, mont_mul6, mont_sqr6, sub_mod4, sub_mod6};

#[cfg(target_arch = "x86_64")]
mod x86_64;

#[cfg(target_arch = "x86_64")]
use x86_64::{add_mod4, add_mod6, mont_mul4, mont_mul6, mont_sqr6, sub_mod4, sub_mod6};

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn add_mod6(a: [u64; 6], b: [u64; 6], m: &[u64; 6]) -> [u64; 6] {
    add_mod_portable(a, b, m)
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn sub_mod6(a: [u64; 6], b: [u64; 6], m: &[u64; 6]) -> [u64; 6] {
    sub_mod_portable(a, b, m)
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn mont_mul6(a: [u64; 6], b: &[u64; 6], m: &[u64; 6], n0: u64) -> [u64; 6] {
    mont_mul_portable(a, b, m, n0)
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn add_mod4(a: [u64; 4], b: [u64; 4], m: &[u64; 4]) -> [u64; 4] {
    add_mod_portable(a, b, m)
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn sub_mod4(a: [u64; 4], b: [u64; 4], m: &[u64; 4]) -> [u64; 4] {
    sub_mod_portable(a, b, m)
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn mont_mul4(a: [u64; 4], b: &[u64; 4], m: &[u64; 4], n0: u64) -> [u64; 4] {
    mont_mul_portable(a, b, m, n0)
}

/// The portable multiply, add and sub, for the differential test against the assembly.
#[doc(hidden)]
pub mod portable {
    use super::*;

    pub fn fq_mul(a: RawFq, b: RawFq) -> RawFq {
        RawFq(mont_mul_portable(a.0, &b.0, &FQ_MOD, FQ_N0))
    }
    pub fn fq_add(a: RawFq, b: RawFq) -> RawFq {
        RawFq(add_mod_portable(a.0, b.0, &FQ_MOD))
    }
    pub fn fq_sub(a: RawFq, b: RawFq) -> RawFq {
        RawFq(sub_mod_portable(a.0, b.0, &FQ_MOD))
    }
    pub fn fr_mul(a: RawFr, b: RawFr) -> RawFr {
        RawFr(mont_mul_portable(a.0, &b.0, &FR_MOD, FR_N0))
    }
    pub fn fr_add(a: RawFr, b: RawFr) -> RawFr {
        RawFr(add_mod_portable(a.0, b.0, &FR_MOD))
    }
    pub fn fr_sub(a: RawFr, b: RawFr) -> RawFr {
        RawFr(sub_mod_portable(a.0, b.0, &FR_MOD))
    }
}

// ---------------------------------------------------------------------------
// The operation surface the curve code is written against, for G1 over `RawFq` and G2
// over `RawFq2`.
// ---------------------------------------------------------------------------

/// A BLS12-381 base field (`Fq` or `Fq2`) on raw limbs: [`MontField`] with its norm in
/// this `Fq`, under its old name and with its old methods, kept for a release. Every
/// method forwards to [`MontField`]'s.
pub trait BlsField: Copy + PartialEq + Send + Sync + core::fmt::Debug + 'static {
    const ZERO: Self;
    /// The Montgomery representative of 1.
    const ONE: Self;
    /// The ark element this wraps.
    type Ark: Field;
    fn from_ark(x: &Self::Ark) -> Self;
    fn to_ark(self) -> Self::Ark;
    fn is_zero(&self) -> bool;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn sqr(self) -> Self;
    fn double(self) -> Self;
    /// The inverse in constant time, zero for zero.
    fn inv_ct(self) -> Self;
    /// The inverse in variable time, zero for zero: for public values only.
    fn inv_vartime(self) -> Self;
    /// [`Self::inv_ct`] under the name that hides its timing.
    #[deprecated(note = "call `inv_ct`, or `inv_vartime` for a public value")]
    fn inv(self) -> Self {
        self.inv_ct()
    }
    /// `x conj(x)` down in `Fq`: `x` itself on `Fq`, `c0^2 + c1^2` on `Fq2`. Lets a batch
    /// inversion run its product chain in `Fq` on both groups.
    fn norm(self) -> RawFq;
    /// `1 / x` from `1 / norm(x)`: `n` itself on `Fq`, `conj(x) n` on `Fq2`.
    fn inv_from_norm(self, n: RawFq) -> Self;
}

impl<T: MontField<Norm = RawFq>> BlsField for T {
    const ZERO: Self = <T as RawField>::ZERO;
    const ONE: Self = <T as RawField>::ONE;
    type Ark = <T as MontField>::Ark;
    #[inline(always)]
    fn from_ark(x: &Self::Ark) -> Self {
        MontField::from_ark(x)
    }
    #[inline(always)]
    fn to_ark(self) -> Self::Ark {
        MontField::to_ark(self)
    }
    #[inline(always)]
    fn is_zero(&self) -> bool {
        RawField::is_zero(self)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        RawField::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        RawField::sub(self, o)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        RawField::neg(self)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        RawField::mul(self, o)
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        RawField::sqr(self)
    }
    #[inline(always)]
    fn double(self) -> Self {
        RawField::double(self)
    }
    #[inline(always)]
    fn inv_ct(self) -> Self {
        MontField::inv_ct(self)
    }
    #[inline(always)]
    fn inv_vartime(self) -> Self {
        MontField::inv_vartime(self)
    }
    #[inline(always)]
    fn norm(self) -> RawFq {
        MontField::norm(self)
    }
    #[inline(always)]
    fn inv_from_norm(self, n: RawFq) -> Self {
        MontField::inv_from_norm(self, n)
    }
}

// ---------------------------------------------------------------------------
// RawFq
// ---------------------------------------------------------------------------

/// BLS12-381 base field element as raw Montgomery limbs, always fully reduced.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct RawFq(pub [u64; 6]);

#[allow(clippy::should_implement_trait)]
impl RawFq {
    pub const ZERO: RawFq = RawFq([0; 6]);
    /// `R mod q`, the Montgomery representative of 1. Pinned against ark in tests.
    pub const ONE: RawFq = RawFq([
        0x760900000002fffd,
        0xebf4000bc40c0002,
        0x5f48985753c758ba,
        0x77ce585370525745,
        0x5c071a97a256ec6d,
        0x15f65ec3fa80e493,
    ]);

    #[inline(always)]
    pub fn from_fq(x: &Fq) -> Self {
        // The fused multiply drops the carry out of the top limb, which reduced inputs
        // cannot produce: this is the boundary the `[0, q)` invariant is crossed at.
        debug_assert!(is_reduced(&x.0 .0, &FQ_MOD), "RawFq from an unreduced Fq");
        RawFq(x.0 .0)
    }

    #[inline(always)]
    pub fn to_fq(self) -> Fq {
        Fq::new_unchecked(BigInt::new(self.0))
    }

    /// The inverse in constant time, zero for zero (`raw/inv.rs`); the hot loops amortise
    /// one over a batch.
    pub fn inv_ct(self) -> Self {
        RawFq(inv::fq_inv(&self.0))
    }

    /// The inverse, `None` for zero, in variable time and about twice as fast as
    /// [`Self::inv_ct`]: its time follows the value, so it is for public values only, never
    /// one a contributor's secret or a witness enters.
    pub fn inv_vartime(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        Some(RawFq(inv::fq_inv_vartime(&self.0)))
    }

    /// [`Self::inv_ct`], `None` for zero, under the name that hides its timing.
    #[deprecated(note = "call `inv_ct`, or `inv_vartime` for a public value")]
    pub fn inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        Some(self.inv_ct())
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3] | self.0[4] | self.0[5]) == 0
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        RawFq(add_mod6(self.0, o.0, &FQ_MOD))
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        RawFq(sub_mod6(self.0, o.0, &FQ_MOD))
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        RawFq::ZERO.sub(self)
    }

    #[inline(always)]
    pub fn mul(self, o: Self) -> Self {
        RawFq(mont_mul6(self.0, &o.0, &FQ_MOD, FQ_N0))
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[inline(always)]
    pub fn sqr(self) -> Self {
        self.mul(self)
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline(always)]
    pub fn sqr(self) -> Self {
        RawFq(mont_sqr6(self.0, &FQ_MOD, FQ_N0))
    }

    #[inline(always)]
    pub fn double(self) -> Self {
        self.add(self)
    }
}

impl RawField for RawFq {
    const ZERO: Self = RawFq::ZERO;
    const ONE: Self = RawFq::ONE;
    #[inline(always)]
    fn is_zero(&self) -> bool {
        RawFq::is_zero(self)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        RawFq::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        RawFq::sub(self, o)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        RawFq::neg(self)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        RawFq::mul(self, o)
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        RawFq::sqr(self)
    }
    #[inline(always)]
    fn double(self) -> Self {
        RawFq::double(self)
    }
}

crate::mont::base_field!(RawFq, Fq, |x: RawFq| RawFq::inv_vartime(x)
    .unwrap_or(RawFq::ZERO));

// ---------------------------------------------------------------------------
// RawFq2 = Fq[u] / (u^2 + 1)
// ---------------------------------------------------------------------------

/// BLS12-381 `Fq2` as two [`RawFq`], `c0 + c1 u` with `u^2 = -1`, ark's layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(C)]
pub struct RawFq2 {
    pub c0: RawFq,
    pub c1: RawFq,
}

#[allow(clippy::should_implement_trait)]
impl RawFq2 {
    pub const ZERO: RawFq2 = RawFq2 {
        c0: RawFq::ZERO,
        c1: RawFq::ZERO,
    };
    pub const ONE: RawFq2 = RawFq2 {
        c0: RawFq::ONE,
        c1: RawFq::ZERO,
    };

    #[inline(always)]
    pub fn from_fq2(x: &Fq2) -> Self {
        RawFq2 {
            c0: RawFq::from_fq(&x.c0),
            c1: RawFq::from_fq(&x.c1),
        }
    }

    #[inline(always)]
    pub fn to_fq2(self) -> Fq2 {
        Fq2::new(self.c0.to_fq(), self.c1.to_fq())
    }

    /// The inverse in constant time, zero for zero: `conj(x) / norm(x)`.
    pub fn inv_ct(self) -> Self {
        self.inv_with(self.norm().inv_ct())
    }

    /// The inverse, `None` for zero, in variable time: for public values only.
    pub fn inv_vartime(self) -> Option<Self> {
        let n = self.norm().inv_vartime()?;
        Some(self.inv_with(n))
    }

    /// [`Self::inv_ct`], `None` for zero, under the name that hides its timing.
    #[deprecated(note = "call `inv_ct`, or `inv_vartime` for a public value")]
    pub fn inv(self) -> Option<Self> {
        let n = self.norm();
        if n.is_zero() {
            return None;
        }
        Some(self.inv_with(n.inv_ct()))
    }

    #[inline(always)]
    fn inv_with(self, n_inv: RawFq) -> Self {
        RawFq2 {
            c0: self.c0.mul(n_inv),
            c1: self.c1.mul(n_inv).neg(),
        }
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        RawFq2 {
            c0: self.c0.add(o.c0),
            c1: self.c1.add(o.c1),
        }
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        RawFq2 {
            c0: self.c0.sub(o.c0),
            c1: self.c1.sub(o.c1),
        }
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        RawFq2 {
            c0: self.c0.neg(),
            c1: self.c1.neg(),
        }
    }

    /// `c0 - c1 u`, the Frobenius on `Fq2`.
    #[inline(always)]
    pub fn conj(self) -> Self {
        RawFq2 {
            c0: self.c0,
            c1: self.c1.neg(),
        }
    }

    /// Karatsuba: three `Fq` products.
    #[inline(always)]
    pub fn mul(self, o: Self) -> Self {
        let v0 = self.c0.mul(o.c0);
        let v1 = self.c1.mul(o.c1);
        let s = self.c0.add(self.c1).mul(o.c0.add(o.c1));
        RawFq2 {
            c0: v0.sub(v1),
            c1: s.sub(v0).sub(v1),
        }
    }

    /// `(c0 + c1)(c0 - c1) + 2 c0 c1 u`: two `Fq` products.
    #[inline(always)]
    pub fn sqr(self) -> Self {
        let p = self.c0.mul(self.c1);
        RawFq2 {
            c0: self.c0.add(self.c1).mul(self.c0.sub(self.c1)),
            c1: p.double(),
        }
    }

    #[inline(always)]
    pub fn double(self) -> Self {
        self.add(self)
    }

    /// A product by an `Fq` element.
    #[inline(always)]
    pub fn mul_fq(self, k: RawFq) -> Self {
        RawFq2 {
            c0: self.c0.mul(k),
            c1: self.c1.mul(k),
        }
    }

    /// `c0^2 + c1^2`, the norm down to `Fq`.
    #[inline(always)]
    pub fn norm(self) -> RawFq {
        self.c0.sqr().add(self.c1.sqr())
    }
}

impl RawField for RawFq2 {
    const ZERO: Self = RawFq2::ZERO;
    const ONE: Self = RawFq2::ONE;
    #[inline(always)]
    fn is_zero(&self) -> bool {
        RawFq2::is_zero(self)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        RawFq2::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        RawFq2::sub(self, o)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        RawFq2::neg(self)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        RawFq2::mul(self, o)
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        RawFq2::sqr(self)
    }
    #[inline(always)]
    fn double(self) -> Self {
        RawFq2::double(self)
    }
}

crate::mont::quadratic_field!(RawFq2, RawFq, Fq2, |x: RawFq2| RawFq2::inv_vartime(x)
    .unwrap_or(RawFq2::ZERO));

// ---------------------------------------------------------------------------
// RawFr
// ---------------------------------------------------------------------------

/// BLS12-381 scalar field element as raw Montgomery limbs, always fully reduced.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct RawFr(pub [u64; 4]);

#[allow(clippy::should_implement_trait)]
impl RawFr {
    pub const ZERO: RawFr = RawFr([0; 4]);
    /// `R mod r`. Pinned against ark in tests.
    pub const ONE: RawFr = RawFr([
        0x00000001fffffffe,
        0x5884b7fa00034802,
        0x998c4fefecbc4ff5,
        0x1824b159acc5056f,
    ]);

    #[inline(always)]
    pub fn from_fr(x: &Fr) -> Self {
        debug_assert!(is_reduced(&x.0 .0, &FR_MOD), "RawFr from an unreduced Fr");
        RawFr(x.0 .0)
    }

    #[inline(always)]
    pub fn to_fr(self) -> Fr {
        Fr::new_unchecked(BigInt::new(self.0))
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        RawFr(add_mod4(self.0, o.0, &FR_MOD))
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        RawFr(sub_mod4(self.0, o.0, &FR_MOD))
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        RawFr::ZERO.sub(self)
    }

    #[inline(always)]
    pub fn mul(self, o: Self) -> Self {
        RawFr(mont_mul4(self.0, &o.0, &FR_MOD, FR_N0))
    }

    #[inline(always)]
    pub fn sqr(self) -> Self {
        self.mul(self)
    }

    #[inline(always)]
    pub fn double(self) -> Self {
        self.add(self)
    }
}

impl RawField for RawFr {
    const ZERO: Self = RawFr::ZERO;
    const ONE: Self = RawFr::ONE;
    #[inline(always)]
    fn is_zero(&self) -> bool {
        RawFr::is_zero(self)
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        RawFr::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        RawFr::sub(self, o)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        RawFr::neg(self)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        RawFr::mul(self, o)
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        RawFr::sqr(self)
    }
    #[inline(always)]
    fn double(self) -> Self {
        RawFr::double(self)
    }
}

/// The `Fr` slice's limbs, in place: [`RawFr`] is `repr(transparent)` over the same
/// `[u64; 4]` ark stores.
#[inline(always)]
pub fn fr_slice_as_raw(v: &[Fr]) -> &[RawFr] {
    // SAFETY: `Fr` is `Fp(BigInt([u64; 4]), PhantomData)`, whose only non-ZST field is the
    // limb array, and `RawFr` is `repr(transparent)` over `[u64; 4]`; same size and align is
    // asserted below.
    const _: () = assert!(core::mem::size_of::<Fr>() == 32 && core::mem::align_of::<Fr>() == 8);
    unsafe { core::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
}

/// [`fr_slice_as_raw`], mutably.
#[inline(always)]
pub fn fr_slice_as_raw_mut(v: &mut [Fr]) -> &mut [RawFr] {
    // SAFETY: as in `fr_slice_as_raw`; values written through it stay reduced, which is
    // every `RawFr` operation's postcondition.
    unsafe { core::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{One, PrimeField};

    #[test]
    fn constants_match_ark() {
        assert_eq!(FQ_MOD, Fq::MODULUS.0);
        assert_eq!(FR_MOD, Fr::MODULUS.0);
        assert_eq!(RawFq::ONE.to_fq(), Fq::one());
        assert_eq!(RawFr::ONE.to_fr(), Fr::one());
        assert_eq!(FQ_MOD[0].wrapping_mul(FQ_N0), u64::MAX);
        assert_eq!(FR_MOD[0].wrapping_mul(FR_N0), u64::MAX);
        // the no-final-carry condition
        assert!(FQ_MOD[5] < (u64::MAX >> 1) - 1);
        assert!(FR_MOD[3] < (u64::MAX >> 1) - 1);
    }
}
