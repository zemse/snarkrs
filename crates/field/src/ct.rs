//! The constant-time vocabulary the secret paths share: the PSTATE.DIT guard, masks and
//! word-wise selects, and the scalar-field operations a secret scalar goes through
//! ([`SecretScalar`]). The ceremony's ladders, the prover's blinders and the toxic waste's
//! powers all run on these, on both curves.
//!
//! The Rust here is written without secret-dependent branches or indices, which the
//! language does not promise to keep; the masks go through `black_box` where a blend could
//! otherwise become a branch.

use ark_ff::PrimeField;

/// PSTATE.DIT set on this thread for as long as the guard lives, on an aarch64 core that
/// has FEAT_DIT, and put back as it was when it drops; nothing elsewhere. With it set, the
/// data-processing instructions the field layer runs on take a time independent of their
/// operands, and on Apple's M3 and later the data memory-dependent prefetcher stays off.
/// The secret entry points of `snarkrs_msm::glv::secret` and
/// `snarkrs_msm::bls12_381::batch::secret` take one.
/// x86_64 has no equivalent a process can set: DOITM is a bit of an MSR, the kernel's.
pub struct Dit {
    #[cfg(target_arch = "aarch64")]
    prev: Option<bool>,
    /// PSTATE is the thread's: the guard must drop where it was made.
    _thread: core::marker::PhantomData<*const ()>,
}

impl Dit {
    #[inline]
    pub fn on() -> Self {
        #[cfg(target_arch = "aarch64")]
        let prev = std::arch::is_aarch64_feature_detected!("dit").then(|| {
            // SAFETY: the core has FEAT_DIT, just checked, and the bit changes timing alone.
            unsafe {
                let prev = dit::get();
                dit::set(true);
                prev
            }
        });
        Dit {
            #[cfg(target_arch = "aarch64")]
            prev,
            _thread: core::marker::PhantomData,
        }
    }

    /// Whether PSTATE.DIT is set on this thread; `false` where there is none.
    pub fn is_set() -> bool {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dit") {
            // SAFETY: as in `on`.
            return unsafe { dit::get() };
        }
        false
    }
}

impl Drop for Dit {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        if let Some(prev) = self.prev {
            // SAFETY: as in `on`; `prev` is only `Some` on a core with FEAT_DIT.
            unsafe { dit::set(prev) }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod dit {
    use core::arch::asm;

    /// No `nomem`: the asm is then a compiler barrier, so loads and stores of the ladder are
    /// not moved out of the window.
    #[target_feature(enable = "dit")]
    pub(super) unsafe fn get() -> bool {
        let v: u64;
        asm!("mrs {}, DIT", out(reg) v, options(nostack, preserves_flags));
        v >> 24 & 1 == 1
    }

    #[target_feature(enable = "dit")]
    pub(super) unsafe fn set(on: bool) {
        if on {
            asm!("msr DIT, #1", options(nostack, preserves_flags));
        } else {
            asm!("msr DIT, #0", options(nostack, preserves_flags));
        }
    }
}

/// All ones for `true`.
#[inline(always)]
pub fn mask(b: bool) -> u64 {
    (b as u64).wrapping_neg()
}

/// `a` where `m` is all ones, `b` where it is zero, word by word.
#[inline(always)]
pub fn select<T: Copy>(m: u64, a: &T, b: &T) -> T {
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

/// All ones when every word of `x` is zero: a field element's test for zero without the
/// early exit a comparison may take.
#[inline(always)]
pub fn zero_mask<T: Copy>(x: &T) -> u64 {
    const {
        assert!(size_of::<T>().is_multiple_of(8) && align_of::<T>() == 8);
    }
    let mut or = 0u64;
    // SAFETY: as in `select`, `T` is whole initialised u64 words.
    unsafe {
        let p = x as *const T as *const u64;
        for i in 0..size_of::<T>() / 8 {
            or |= p.add(i).read();
        }
    }
    ((or | or.wrapping_neg()) >> 63).wrapping_sub(1)
}

/// A 4-limb scalar field whose secret values go through its raw Montgomery product
/// ([`crate::raw::RawFr`], [`crate::bls12_381::raw::RawFr`]), whose reduction is a masked
/// subtraction, where ark's ends on a compare and branch against the modulus.
pub trait SecretScalar: PrimeField<BigInt = ark_ff::BigInt<4>> {
    /// The Montgomery representative of 1.
    const MONT_ONE: [u64; 4];
    /// The modulus `r`, little-endian.
    const MOD: [u64; 4];
    /// The Montgomery limbs, as stored.
    fn mont_limbs(&self) -> [u64; 4];
    fn from_mont_limbs(l: [u64; 4]) -> Self;
    /// One Montgomery product on the raw limbs.
    fn mont_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4];
}

impl SecretScalar for crate::Fr {
    const MONT_ONE: [u64; 4] = crate::raw::RawFr::ONE.0;
    const MOD: [u64; 4] = crate::raw::FR_MOD;
    #[inline(always)]
    fn mont_limbs(&self) -> [u64; 4] {
        crate::raw::RawFr::from_fr(self).0
    }
    #[inline(always)]
    fn from_mont_limbs(l: [u64; 4]) -> Self {
        crate::raw::RawFr(l).to_fr()
    }
    #[inline(always)]
    fn mont_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        crate::raw::RawFr(a).mul(crate::raw::RawFr(b)).0
    }
}

impl SecretScalar for crate::bls12_381::Fr {
    const MONT_ONE: [u64; 4] = crate::bls12_381::raw::RawFr::ONE.0;
    const MOD: [u64; 4] = crate::bls12_381::raw::FR_MOD;
    #[inline(always)]
    fn mont_limbs(&self) -> [u64; 4] {
        crate::bls12_381::raw::RawFr::from_fr(self).0
    }
    #[inline(always)]
    fn from_mont_limbs(l: [u64; 4]) -> Self {
        crate::bls12_381::raw::RawFr(l).to_fr()
    }
    #[inline(always)]
    fn mont_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
        crate::bls12_381::raw::RawFr(a)
            .mul(crate::bls12_381::raw::RawFr(b))
            .0
    }
}

/// `k` in standard form, out of Montgomery form by one product on the raw limbs: ark's
/// conversion ends on a branch.
#[inline]
pub fn fr_limbs<F: SecretScalar>(k: &F) -> [u64; 4] {
    F::mont_mul(k.mont_limbs(), [1, 0, 0, 0])
}

/// `a b` by one Montgomery product on the raw limbs, whose reduction is a masked
/// subtraction (`cmov` or `csel` in the assembly kernels, a blend in the portable one).
/// ark's own product ends on a compare and branch against the modulus. No [`Dit`] of its
/// own: setting it costs more than the product, so a caller outside a guard takes one.
#[inline]
pub fn fr_mul<F: SecretScalar>(a: &F, b: &F) -> F {
    F::from_mont_limbs(F::mont_mul(a.mont_limbs(), b.mont_limbs()))
}

/// `base^exp` by [`fr_mul`], for a secret base. The exponent is public: which products
/// run follows its bits and nothing else.
pub fn fr_pow<F: SecretScalar>(base: &F, exp: &[u64]) -> F {
    let _dit = Dit::on();
    let mut r = F::MONT_ONE;
    let b = base.mont_limbs();
    for i in (0..exp.len() * 64).rev() {
        r = F::mont_mul(r, r);
        if exp[i / 64] >> (i % 64) & 1 == 1 {
            r = F::mont_mul(r, b);
        }
    }
    F::from_mont_limbs(r)
}

/// `1 / x` for a secret nonzero `x`, as `x^(r - 2)` by [`fr_pow`]: the same products for
/// every `x`, where ark's inverse is a binary GCD whose steps follow the value. Zero
/// comes back as zero.
pub fn fr_inv<F: SecretScalar>(x: &F) -> F {
    let mut e = F::MOD;
    e[0] -= 2;
    fr_pow(x, &e)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ops<F: SecretScalar>() {
        let mut rng = ark_std::test_rng();
        for _ in 0..32 {
            let (a, b) = (F::rand(&mut rng), F::rand(&mut rng));
            assert_eq!(fr_mul(&a, &b), a * b);
            assert_eq!(fr_pow(&a, &[5, 1]), a.pow([5, 1]));
            assert_eq!(fr_inv(&a), a.inverse().unwrap());
            assert_eq!(fr_limbs(&a), a.into_bigint().0);
        }
        assert_eq!(fr_inv(&F::ZERO), F::ZERO);
        assert_eq!(F::from_mont_limbs(F::MONT_ONE), F::ONE);
        assert_eq!(F::MOD, F::MODULUS.0);
    }

    #[test]
    fn secret_scalar_matches_ark_on_both_curves() {
        ops::<crate::Fr>();
        ops::<crate::bls12_381::Fr>();
    }

    /// The guard sets DIT where the core has it and puts back what it found, whether that
    /// was clear or set, nested or not.
    #[test]
    fn dit_is_set_inside_and_restored_after() {
        let has = {
            #[cfg(target_arch = "aarch64")]
            {
                std::arch::is_aarch64_feature_detected!("dit")
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                false
            }
        };
        let before = Dit::is_set();
        {
            let _outer = Dit::on();
            assert_eq!(Dit::is_set(), has);
            {
                let _inner = Dit::on();
                assert_eq!(Dit::is_set(), has);
            }
            assert_eq!(Dit::is_set(), has, "an inner guard keeps the outer's");
        }
        assert_eq!(Dit::is_set(), before);
        if has {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: the core has FEAT_DIT.
            unsafe {
                dit::set(true);
                drop(Dit::on());
                assert!(Dit::is_set(), "a guard over a set DIT leaves it set");
                dit::set(false);
                drop(Dit::on());
                assert!(!Dit::is_set(), "a guard over a clear DIT leaves it clear");
                dit::set(before);
            }
        }
    }

    #[test]
    fn select_and_masks() {
        let (a, b) = ([1u64, 2, 3], [4u64, 5, 6]);
        assert_eq!(select(mask(true), &a, &b), a);
        assert_eq!(select(mask(false), &a, &b), b);
        assert_eq!(zero_mask(&[0u64; 4]), u64::MAX);
        assert_eq!(zero_mask(&[0u64, 0, 1 << 63, 0]), 0);
    }
}
