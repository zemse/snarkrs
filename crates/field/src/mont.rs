//! One trait for a field on raw Montgomery limbs, on both curves: BN254's and BLS12-381's
//! `RawFq` and `RawFq2`. The curve code, the GLV ladders, the group FFT and stage 11's
//! constant-time points are written over it, each inverse named by its timing.
//!
//! [`crate::raw::RawField`] is its arithmetic, and stays the trait that names `ZERO` and
//! `ONE`. `snarkrs_msm::glv::GlvField` extends it with the endomorphism, and
//! [`crate::bls12_381::raw::BlsField`] and `snarkrs_groth16::ct::Fe` are this trait under
//! their old names, kept for a release.

use crate::raw::RawField;

/// A field on raw Montgomery limbs: [`RawField`]'s arithmetic, the ark element it wraps,
/// the norm a batch inversion runs its chain in, both inverses and the constant-time
/// selects. Every operation but [`MontField::inv_vartime`] and [`RawField::is_zero`] runs
/// without a branch on the value.
pub trait MontField: RawField + core::fmt::Debug + 'static {
    /// The ark element this wraps.
    type Ark: ark_ff::Field;
    /// The field [`MontField::norm`] lands in: the base field `Fq` on both groups.
    type Norm: MontField;
    fn from_ark(x: &Self::Ark) -> Self;
    fn to_ark(self) -> Self::Ark;
    /// `x conj(x)` down in `Fq`: `x` itself on `Fq`, `c0^2 + c1^2` on `Fq2`. Lets a batch
    /// inversion run its product chain in `Fq` on both groups.
    fn norm(self) -> Self::Norm;
    /// `1 / x` from `1 / norm(x)`: `n` itself on `Fq`, `conj(x) n` on `Fq2`.
    fn inv_from_norm(self, n: Self::Norm) -> Self;
    /// The inverse in constant time, zero for zero: for a value that follows a secret.
    fn inv_ct(self) -> Self;
    /// The inverse of a nonzero element in variable time, by safegcd: for public values
    /// only, once per batch. Zero is never passed: BN254's panics on it and BLS12-381's
    /// returns zero.
    fn inv_vartime(self) -> Self;
    /// `a` where `m` is all ones, `b` where it is zero.
    fn select(m: u64, a: &Self, b: &Self) -> Self;
    /// All ones for zero, without the early exit a comparison may take.
    fn zero_mask(&self) -> u64;
    /// Zero the limbs where they are, past the optimiser.
    fn wipe(&mut self);
}

/// Zero `w` by volatile writes, then a fence, so the stores are not dropped.
#[inline]
pub(crate) fn wipe_words(w: &mut [u64]) {
    for x in w.iter_mut() {
        // SAFETY: `x` is a valid, aligned, exclusive reference.
        unsafe { core::ptr::write_volatile(x, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// [`MontField`] for a field `$t` over the limb array `.0`, its own norm.
macro_rules! base_field {
    ($t:ty, $ark:ty, $vartime:expr) => {
        impl $crate::mont::MontField for $t {
            type Ark = $ark;
            type Norm = $t;
            #[inline(always)]
            fn from_ark(x: &$ark) -> Self {
                <$t>::from_fq(x)
            }
            #[inline(always)]
            fn to_ark(self) -> $ark {
                self.to_fq()
            }
            #[inline(always)]
            fn norm(self) -> Self {
                self
            }
            #[inline(always)]
            fn inv_from_norm(self, n: Self) -> Self {
                n
            }
            fn inv_ct(self) -> Self {
                <$t>::inv_ct(self)
            }
            fn inv_vartime(self) -> Self {
                $vartime(self)
            }
            #[inline(always)]
            fn select(m: u64, a: &Self, b: &Self) -> Self {
                Self($crate::ct::select(m, &a.0, &b.0))
            }
            #[inline(always)]
            fn zero_mask(&self) -> u64 {
                $crate::ct::zero_mask(&self.0)
            }
            fn wipe(&mut self) {
                $crate::mont::wipe_words(&mut self.0);
            }
        }
    };
}

/// [`MontField`] for `$t = $base[u] / (u^2 + 1)`, with fields `c0` and `c1`.
macro_rules! quadratic_field {
    ($t:ty, $base:ty, $ark:ty, $vartime:expr) => {
        impl $crate::mont::MontField for $t {
            type Ark = $ark;
            type Norm = $base;
            #[inline(always)]
            fn from_ark(x: &$ark) -> Self {
                <$t>::from_fq2(x)
            }
            #[inline(always)]
            fn to_ark(self) -> $ark {
                self.to_fq2()
            }
            #[inline(always)]
            fn norm(self) -> $base {
                <$t>::norm(self)
            }
            #[inline(always)]
            fn inv_from_norm(self, n: $base) -> Self {
                Self {
                    c0: self.c0.mul(n),
                    c1: self.c1.mul(n).neg(),
                }
            }
            fn inv_ct(self) -> Self {
                <$t>::inv_ct(self)
            }
            fn inv_vartime(self) -> Self {
                $vartime(self)
            }
            #[inline(always)]
            fn select(m: u64, a: &Self, b: &Self) -> Self {
                Self {
                    c0: $crate::mont::MontField::select(m, &a.c0, &b.c0),
                    c1: $crate::mont::MontField::select(m, &a.c1, &b.c1),
                }
            }
            #[inline(always)]
            fn zero_mask(&self) -> u64 {
                $crate::mont::MontField::zero_mask(&self.c0)
                    & $crate::mont::MontField::zero_mask(&self.c1)
            }
            fn wipe(&mut self) {
                $crate::mont::MontField::wipe(&mut self.c0);
                $crate::mont::MontField::wipe(&mut self.c1);
            }
        }
    };
}

pub(crate) use {base_field, quadratic_field};
