//! The BLS12-381 wire format, and the one emitter that writes BLS field and curve code for
//! all three GPU backends.
//!
//! The BLS twin of this crate's root module, written fresh rather than made generic: the
//! BN254 types, constants and the kernel sources that mirror them are tuned and pinned, and
//! nothing here may move them. Type names repeat the root's (`PackedFq`, `PackedG1Affine`)
//! and live under this module path, so a BLS backend module imports
//! `snarkrs_gpu_layout::bls12_381::*` and reads like its BN254 sibling.
//!
//! # Limbs
//!
//! * `Fq` is 12 x 32-bit limbs, 48 bytes, **Montgomery** with `R = 2^384`. That is
//!   arkworks' radix for the 6 x 64-bit `Fq` (and the CPU `RawFq`'s), so packing is a split of
//!   each 64-bit word into two, with no conversion.
//! * `Fr` is 8 x 32-bit limbs, 32 bytes, Montgomery with `R = 2^256`, the BN254 shape.
//! * [`PackedScalar`] is `Fr` in **standard** form, for MSM digits. The BN254 module's warning
//!   applies unchanged: a window digit of a Montgomery representative is a digit of `aR`.
//!
//! No kernel text retypes a constant: the emitter in [`emit`] reads [`FQ_MODULUS`],
//! [`FQ_N0`], [`FR_MODULUS`] and [`FR_N0`] from here, and those are derived at compile time
//! from the CPU raw layer's 64-bit constants, which its own tests pin against ark. So there
//! is no grep-sync test on the BLS side, because there is no second copy.
//!
//! # Points
//!
//! Affine `x, y` with the all-zero encoding as the point at infinity, as on BN254, and for
//! the same reason: BLS12-381 G1 is `y^2 = x^3 + 4` and G2 is `y^2 = x^3 + 4(1 + u)`, so
//! `(0, 0)` is off both curves. G1 affine is 96 bytes and G2 192, neither a power of two;
//! the 48-byte `Fq` makes that unavoidable without padding every base by a third.
//!
//! XYZZ accumulators (`x = X/ZZ`, `y = Y/ZZZ`, identity `ZZ == 0`) are part of the wire
//! format too, because bucket arrays and window sums cross the boundary on readback:
//! 192 bytes on G1, 384 on G2. A zeroed buffer is the identity.
//!
//! [`emit`]: crate::bls12_381::emit

use core::mem::{align_of, size_of};

use ark_ff::{BigInt, PrimeField};
use snarkrs_field::bls12_381::point::Xyzz;
use snarkrs_field::bls12_381::raw::{
    RawFq, RawFq2, RawFr, FQ_MOD, FQ_N0 as FQ_N0_64, FR_MOD, FR_N0 as FR_N0_64,
};
use snarkrs_field::bls12_381::{Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use snarkrs_field::{AffineRepr, Field};

use crate::{Packed, Reduced};

pub mod emit;

/// 32-bit limbs per `Fq` element.
pub const FQ_LIMBS: usize = 12;
/// 32-bit limbs per `Fr` element, and per [`PackedScalar`].
pub const FR_LIMBS: usize = 8;

const fn split<const N: usize, const M: usize>(w: [u64; N]) -> [u32; M] {
    assert!(M == 2 * N);
    let mut out = [0u32; M];
    let mut i = 0;
    while i < N {
        out[2 * i] = w[i] as u32;
        out[2 * i + 1] = (w[i] >> 32) as u32;
        i += 1;
    }
    out
}

const fn join<const N: usize, const M: usize>(v: [u32; M]) -> [u64; N] {
    assert!(M == 2 * N);
    let mut out = [0u64; N];
    let mut i = 0;
    while i < N {
        out[i] = v[2 * i] as u64 | ((v[2 * i + 1] as u64) << 32);
        i += 1;
    }
    out
}

/// BLS12-381 base field modulus `q`, little-endian 32-bit limbs. Top limb `0x1a0111ea`, so
/// `q < 2^381` and three bits of the 384 are spare.
pub const FQ_MODULUS: [u32; FQ_LIMBS] = split(FQ_MOD);
/// `-q^{-1} mod 2^32`: the low word of the 64-bit constant, since `-q^{-1} mod 2^64` reduces
/// to it.
pub const FQ_N0: u32 = FQ_N0_64 as u32;
/// BLS12-381 scalar field modulus `r`, little-endian 32-bit limbs. Top limb `0x73eda753`, one
/// spare bit.
pub const FR_MODULUS: [u32; FR_LIMBS] = split(FR_MOD);
/// `-r^{-1} mod 2^32`.
pub const FR_N0: u32 = FR_N0_64 as u32;

/// `2^bits mod m` over 32-bit limbs, by doubling. Used for `R` and `R^2`, which are derived
/// here rather than retyped, and checked against ark in the tests.
pub fn pow2_mod<const N: usize>(m: &[u32; N], bits: u32) -> [u32; N] {
    let mut x = [0u32; N];
    x[0] = 1;
    for _ in 0..bits {
        // x = 2x mod m; x < m < 2^(32N - 1), so 2x fits and one subtraction reduces it.
        let mut carry = 0u32;
        for w in x.iter_mut() {
            let nw = (*w << 1) | carry;
            carry = *w >> 31;
            *w = nw;
        }
        debug_assert_eq!(carry, 0);
        if !lt(&x, m) {
            let mut borrow = 0u64;
            for (w, mw) in x.iter_mut().zip(m) {
                let d = u64::from(*w)
                    .wrapping_sub(u64::from(*mw))
                    .wrapping_sub(borrow);
                *w = d as u32;
                borrow = (d >> 63) & 1;
            }
        }
    }
    x
}

fn lt<const N: usize>(a: &[u32; N], b: &[u32; N]) -> bool {
    for i in (0..N).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// BLS12-381 base field element, 48 bytes, **Montgomery form**, little-endian 32-bit limbs.
///
/// Kernel twin: `struct BlsFq { uint v[12]; }` in every dialect [`emit`] writes.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedFq {
    pub v: [u32; FQ_LIMBS],
}

/// `Fq2 = Fq[u]/(u^2 + 1)`, 96 bytes, `c0` then `c1`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedFq2 {
    pub c0: PackedFq,
    pub c1: PackedFq,
}

/// BLS12-381 scalar field element, 32 bytes, **Montgomery form**.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedFr {
    pub v: [u32; FR_LIMBS],
}

/// BLS12-381 scalar as an integer in `[0, r)`, 32 bytes, **standard form**, for MSM digits.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedScalar {
    pub v: [u32; FR_LIMBS],
}

/// G1 affine point, 96 bytes, infinity as all zeros (see the module docs).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedG1Affine {
    pub x: PackedFq,
    pub y: PackedFq,
}

/// G2 affine point, 192 bytes, infinity as all zeros.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedG2Affine {
    pub x: PackedFq2,
    pub y: PackedFq2,
}

/// G1 XYZZ accumulator, 192 bytes, identity `zz == 0` (all zeros when the kernel wrote it).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedG1Xyzz {
    pub x: PackedFq,
    pub y: PackedFq,
    pub zz: PackedFq,
    pub zzz: PackedFq,
}

/// G2 XYZZ accumulator, 384 bytes.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PackedG2Xyzz {
    pub x: PackedFq2,
    pub y: PackedFq2,
    pub zz: PackedFq2,
    pub zzz: PackedFq2,
}

const _: () = {
    assert!(size_of::<PackedFq>() == 48);
    assert!(size_of::<PackedFq2>() == 96);
    assert!(size_of::<PackedFr>() == 32);
    assert!(size_of::<PackedScalar>() == 32);
    assert!(size_of::<PackedG1Affine>() == 96);
    assert!(size_of::<PackedG2Affine>() == 192);
    assert!(size_of::<PackedG1Xyzz>() == 192);
    assert!(size_of::<PackedG2Xyzz>() == 384);
    assert!(align_of::<PackedFq>() == 4);
    assert!(align_of::<PackedG2Xyzz>() == 4);
    // arkworks' backing integers: 6 x u64 for Fq, 4 x u64 for Fr.
    assert!(size_of::<BigInt<6>>() == 48);
    assert!(size_of::<BigInt<4>>() == 32);
    // One conditional subtraction after the no-final-carry CIOS needs the top modulus word
    // below 2^31 - 1, which both moduli meet (the emitter asserts it again).
    assert!(FQ_MODULUS[FQ_LIMBS - 1] < 0x7fff_fffe);
    assert!(FR_MODULUS[FR_LIMBS - 1] < 0x7fff_fffe);
};

impl PackedFq {
    pub const ZERO: Self = Self { v: [0; FQ_LIMBS] };

    /// Montgomery limbs, verbatim from ark's representation.
    #[inline]
    pub fn from_fq(x: &Fq) -> Self {
        Self { v: split(x.0 .0) }
    }

    /// Inverse of [`Self::from_fq`], through `new_unchecked` so the limbs are taken as the
    /// Montgomery representative rather than lifted into it.
    #[inline]
    pub fn to_fq(&self) -> Fq {
        Fq::new_unchecked(BigInt::new(join(self.v)))
    }

    #[inline]
    pub fn from_raw(x: &RawFq) -> Self {
        Self { v: split(x.0) }
    }

    #[inline]
    pub fn to_raw(&self) -> RawFq {
        RawFq(join(self.v))
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.v.iter().fold(0u32, |a, b| a | b) == 0
    }
}

impl PackedFq2 {
    pub const ZERO: Self = Self {
        c0: PackedFq::ZERO,
        c1: PackedFq::ZERO,
    };

    #[inline]
    pub fn from_fq2(x: &Fq2) -> Self {
        Self {
            c0: PackedFq::from_fq(&x.c0),
            c1: PackedFq::from_fq(&x.c1),
        }
    }

    #[inline]
    pub fn to_fq2(&self) -> Fq2 {
        Fq2::new(self.c0.to_fq(), self.c1.to_fq())
    }

    #[inline]
    pub fn from_raw(x: &RawFq2) -> Self {
        Self {
            c0: PackedFq::from_raw(&x.c0),
            c1: PackedFq::from_raw(&x.c1),
        }
    }

    #[inline]
    pub fn to_raw(&self) -> RawFq2 {
        RawFq2 {
            c0: self.c0.to_raw(),
            c1: self.c1.to_raw(),
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }
}

impl PackedFr {
    pub const ZERO: Self = Self { v: [0; FR_LIMBS] };

    #[inline]
    pub fn from_fr(x: &Fr) -> Self {
        Self { v: split(x.0 .0) }
    }

    #[inline]
    pub fn to_fr(&self) -> Fr {
        Fr::new_unchecked(BigInt::new(join(self.v)))
    }

    #[inline]
    pub fn from_raw(x: &RawFr) -> Self {
        Self { v: split(x.0) }
    }

    #[inline]
    pub fn to_raw(&self) -> RawFr {
        RawFr(join(self.v))
    }

    pub fn pack_slice(xs: &[Fr]) -> Vec<Self> {
        xs.iter().map(Self::from_fr).collect()
    }

    /// Panics on a length mismatch, which would leave a stale device tail.
    pub fn pack_into(xs: &[Fr], out: &mut [Self]) {
        assert_eq!(xs.len(), out.len(), "packed destination length mismatch");
        for (dst, src) in out.iter_mut().zip(xs) {
            *dst = Self::from_fr(src);
        }
    }

    pub fn unpack_slice(xs: &[Self]) -> Vec<Fr> {
        xs.iter().map(Self::to_fr).collect()
    }
}

impl PackedScalar {
    pub const ZERO: Self = Self { v: [0; FR_LIMBS] };

    /// Standard form, `x` as an integer in `[0, r)`.
    #[inline]
    pub fn from_fr(x: &Fr) -> Self {
        Self {
            v: split(x.into_bigint().0),
        }
    }

    /// `None` for a non-canonical integer, which is refused rather than reduced.
    #[inline]
    pub fn to_fr(&self) -> Option<Fr> {
        Fr::from_bigint(BigInt::new(join(self.v)))
    }

    pub fn pack_slice(xs: &[Fr]) -> Vec<Self> {
        xs.iter().map(Self::from_fr).collect()
    }

    /// Panics on a length mismatch, which would leave a stale device tail.
    pub fn pack_into(xs: &[Fr], out: &mut [Self]) {
        assert_eq!(xs.len(), out.len(), "packed destination length mismatch");
        for (dst, src) in out.iter_mut().zip(xs) {
            *dst = Self::from_fr(src);
        }
    }
}

impl PackedG1Affine {
    pub const INFINITY: Self = Self {
        x: PackedFq::ZERO,
        y: PackedFq::ZERO,
    };

    /// Asks ark whether `p` is the identity rather than reading `x, y`.
    #[inline]
    pub fn from_affine(p: &G1Affine) -> Self {
        if p.is_zero() {
            Self::INFINITY
        } else {
            Self {
                x: PackedFq::from_fq(&p.x),
                y: PackedFq::from_fq(&p.y),
            }
        }
    }

    #[inline]
    pub fn is_infinity(&self) -> bool {
        self.x.is_zero() && self.y.is_zero()
    }

    /// Does not check the curve equation; [`Reduced`] is the readback guard.
    #[inline]
    pub fn to_affine(&self) -> G1Affine {
        if self.is_infinity() {
            G1Affine::identity()
        } else {
            G1Affine::new_unchecked(self.x.to_fq(), self.y.to_fq())
        }
    }

    pub fn pack_slice(ps: &[G1Affine]) -> Vec<Self> {
        ps.iter().map(Self::from_affine).collect()
    }

    /// Panics on a length mismatch, which would leave a stale device tail.
    pub fn pack_into(ps: &[G1Affine], out: &mut [Self]) {
        assert_eq!(ps.len(), out.len(), "packed destination length mismatch");
        for (dst, src) in out.iter_mut().zip(ps) {
            *dst = Self::from_affine(src);
        }
    }
}

impl PackedG2Affine {
    pub const INFINITY: Self = Self {
        x: PackedFq2::ZERO,
        y: PackedFq2::ZERO,
    };

    #[inline]
    pub fn from_affine(p: &G2Affine) -> Self {
        if p.is_zero() {
            Self::INFINITY
        } else {
            Self {
                x: PackedFq2::from_fq2(&p.x),
                y: PackedFq2::from_fq2(&p.y),
            }
        }
    }

    #[inline]
    pub fn is_infinity(&self) -> bool {
        self.x.is_zero() && self.y.is_zero()
    }

    #[inline]
    pub fn to_affine(&self) -> G2Affine {
        if self.is_infinity() {
            G2Affine::identity()
        } else {
            G2Affine::new_unchecked(self.x.to_fq2(), self.y.to_fq2())
        }
    }

    pub fn pack_slice(ps: &[G2Affine]) -> Vec<Self> {
        ps.iter().map(Self::from_affine).collect()
    }

    /// Panics on a length mismatch, which would leave a stale device tail.
    pub fn pack_into(ps: &[G2Affine], out: &mut [Self]) {
        assert_eq!(ps.len(), out.len(), "packed destination length mismatch");
        for (dst, src) in out.iter_mut().zip(ps) {
            *dst = Self::from_affine(src);
        }
    }
}

impl PackedG1Xyzz {
    pub const ZERO: Self = Self {
        x: PackedFq::ZERO,
        y: PackedFq::ZERO,
        zz: PackedFq::ZERO,
        zzz: PackedFq::ZERO,
    };

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.zz.is_zero()
    }

    /// The CPU accumulator's limbs, verbatim.
    #[inline]
    pub fn from_raw(p: &Xyzz<RawFq>) -> Self {
        Self {
            x: PackedFq::from_raw(&p.x),
            y: PackedFq::from_raw(&p.y),
            zz: PackedFq::from_raw(&p.zz),
            zzz: PackedFq::from_raw(&p.zzz),
        }
    }

    #[inline]
    pub fn to_raw(&self) -> Xyzz<RawFq> {
        Xyzz {
            x: self.x.to_raw(),
            y: self.y.to_raw(),
            zz: self.zz.to_raw(),
            zzz: self.zzz.to_raw(),
        }
    }

    /// An affine base lifted with `ZZ = ZZZ = 1`, or the identity.
    pub fn from_affine(p: &G1Affine) -> Self {
        if p.is_zero() {
            return Self::ZERO;
        }
        let one = PackedFq::from_fq(&Fq::ONE);
        Self {
            x: PackedFq::from_fq(&p.x),
            y: PackedFq::from_fq(&p.y),
            zz: one,
            zzz: one,
        }
    }

    /// `(X/ZZ, Y/ZZZ)`, one inversion each on the host. For readback and tests, not a hot
    /// path.
    pub fn to_affine(&self) -> G1Affine {
        if self.is_zero() {
            return G1Affine::identity();
        }
        let x = self.x.to_fq() * self.zz.to_fq().inverse().expect("zz != 0");
        let y = self.y.to_fq() * self.zzz.to_fq().inverse().expect("zzz != 0");
        G1Affine::new_unchecked(x, y)
    }

    pub fn to_projective(&self) -> G1Projective {
        self.to_affine().into_group()
    }
}

impl PackedG2Xyzz {
    pub const ZERO: Self = Self {
        x: PackedFq2::ZERO,
        y: PackedFq2::ZERO,
        zz: PackedFq2::ZERO,
        zzz: PackedFq2::ZERO,
    };

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.zz.is_zero()
    }

    #[inline]
    pub fn from_raw(p: &Xyzz<RawFq2>) -> Self {
        Self {
            x: PackedFq2::from_raw(&p.x),
            y: PackedFq2::from_raw(&p.y),
            zz: PackedFq2::from_raw(&p.zz),
            zzz: PackedFq2::from_raw(&p.zzz),
        }
    }

    #[inline]
    pub fn to_raw(&self) -> Xyzz<RawFq2> {
        Xyzz {
            x: self.x.to_raw(),
            y: self.y.to_raw(),
            zz: self.zz.to_raw(),
            zzz: self.zzz.to_raw(),
        }
    }

    pub fn from_affine(p: &G2Affine) -> Self {
        if p.is_zero() {
            return Self::ZERO;
        }
        let one = PackedFq2::from_fq2(&Fq2::ONE);
        Self {
            x: PackedFq2::from_fq2(&p.x),
            y: PackedFq2::from_fq2(&p.y),
            zz: one,
            zzz: one,
        }
    }

    pub fn to_affine(&self) -> G2Affine {
        if self.is_zero() {
            return G2Affine::identity();
        }
        let x = self.x.to_fq2() * self.zz.to_fq2().inverse().expect("zz != 0");
        let y = self.y.to_fq2() * self.zzz.to_fq2().inverse().expect("zzz != 0");
        G2Affine::new_unchecked(x, y)
    }

    pub fn to_projective(&self) -> G2Projective {
        self.to_affine().into_group()
    }
}

impl Reduced for PackedFq {
    #[inline]
    fn reduced(&self) -> bool {
        self.to_fq().0 < Fq::MODULUS
    }
}

impl Reduced for PackedFq2 {
    #[inline]
    fn reduced(&self) -> bool {
        self.c0.reduced() && self.c1.reduced()
    }
}

impl Reduced for PackedFr {
    #[inline]
    fn reduced(&self) -> bool {
        self.to_fr().0 < Fr::MODULUS
    }
}

impl Reduced for PackedG1Affine {
    #[inline]
    fn reduced(&self) -> bool {
        self.x.reduced() && self.y.reduced()
    }
}

impl Reduced for PackedG2Affine {
    #[inline]
    fn reduced(&self) -> bool {
        self.x.reduced() && self.y.reduced()
    }
}

impl Reduced for PackedG1Xyzz {
    #[inline]
    fn reduced(&self) -> bool {
        self.x.reduced() && self.y.reduced() && self.zz.reduced() && self.zzz.reduced()
    }
}

impl Reduced for PackedG2Xyzz {
    #[inline]
    fn reduced(&self) -> bool {
        self.x.reduced() && self.y.reduced() && self.zz.reduced() && self.zzz.reduced()
    }
}

// SAFETY: each is `repr(C)` over `[u32; N]` or other `Packed` types, no padding (the const
// block above pins every size to its limb count), every bit pattern valid.
unsafe impl Packed for PackedFq {}
unsafe impl Packed for PackedFq2 {}
unsafe impl Packed for PackedFr {}
unsafe impl Packed for PackedScalar {}
unsafe impl Packed for PackedG1Affine {}
unsafe impl Packed for PackedG2Affine {}
unsafe impl Packed for PackedG1Xyzz {}
unsafe impl Packed for PackedG2Xyzz {}

/// Deterministic BLS test values on [`crate::testrng::SplitMix64`].
pub mod testrng {
    use super::{Fq, Fr};
    use crate::testrng::SplitMix64;
    use ark_ff::PrimeField;

    /// Uniform on `[0, q)` up to the bias of reducing 512 random bits.
    pub fn fq(rng: &mut SplitMix64) -> Fq {
        let mut b = [0u8; 64];
        for c in b.chunks_mut(8) {
            c.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        Fq::from_le_bytes_mod_order(&b)
    }

    pub fn fr(rng: &mut SplitMix64) -> Fr {
        let mut b = [0u8; 64];
        for c in b.chunks_mut(8) {
            c.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        Fr::from_le_bytes_mod_order(&b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::as_bytes;
    use crate::testrng::SplitMix64;
    use ark_ec::short_weierstrass::SWCurveConfig;
    use ark_ff::AdditiveGroup;
    use snarkrs_field::bls12_381::{g1, g2};
    use snarkrs_field::{CurveGroup, One, PrimeGroup, Zero};

    #[test]
    fn montgomery_constants_match_ark() {
        assert_eq!(join::<6, 12>(FQ_MODULUS), Fq::MODULUS.0);
        assert_eq!(join::<4, 8>(FR_MODULUS), Fr::MODULUS.0);
        assert_eq!(FQ_MODULUS[0].wrapping_mul(FQ_N0), u32::MAX, "Fq n0");
        assert_eq!(FR_MODULUS[0].wrapping_mul(FR_N0), u32::MAX, "Fr n0");
        // R and R^2, derived by doubling, against ark's own.
        assert_eq!(join::<6, 12>(pow2_mod(&FQ_MODULUS, 384)), Fq::R.0);
        assert_eq!(join::<6, 12>(pow2_mod(&FQ_MODULUS, 768)), Fq::R2.0);
        assert_eq!(join::<4, 8>(pow2_mod(&FR_MODULUS, 256)), Fr::R.0);
        assert_eq!(join::<4, 8>(pow2_mod(&FR_MODULUS, 512)), Fr::R2.0);
        // And R is the CPU raw layer's ONE, so the two radices really coincide.
        assert_eq!(PackedFq::from_fq(&Fq::one()).to_raw(), RawFq::ONE);
        assert_eq!(PackedFr::from_fr(&Fr::one()).to_raw(), RawFr::ONE);
    }

    #[test]
    fn fields_round_trip_through_ark_and_raw() {
        let mut rng = SplitMix64(0xB15_0001);
        for i in 0..2048 {
            let x = match i {
                0 => Fq::zero(),
                1 => Fq::one(),
                2 => -Fq::one(),
                _ => testrng::fq(&mut rng),
            };
            let p = PackedFq::from_fq(&x);
            assert_eq!(p.to_fq(), x);
            assert!(p.reduced());
            assert_eq!(PackedFq::from_raw(&RawFq::from_fq(&x)), p);
            assert_eq!(p.to_raw().to_fq(), x);

            let y = Fq2::new(x, testrng::fq(&mut rng));
            let p2 = PackedFq2::from_fq2(&y);
            assert_eq!(p2.to_fq2(), y);
            assert_eq!(PackedFq2::from_raw(&RawFq2::from_fq2(&y)), p2);

            let s = match i {
                0 => Fr::zero(),
                1 => Fr::one(),
                2 => -Fr::one(),
                _ => testrng::fr(&mut rng),
            };
            assert_eq!(PackedFr::from_fr(&s).to_fr(), s);
            assert_eq!(PackedFr::from_raw(&RawFr::from_fr(&s)).to_fr(), s);
            assert_eq!(PackedScalar::from_fr(&s).to_fr(), Some(s));
        }
    }

    #[test]
    fn scalar_is_standard_form_and_refuses_non_canonical() {
        assert_eq!(
            PackedScalar::from_fr(&Fr::one()).v,
            [1, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_ne!(PackedFr::from_fr(&Fr::one()).v, [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(PackedScalar { v: FR_MODULUS }.to_fr(), None);
        assert!(!PackedFq { v: FQ_MODULUS }.reduced());
        assert!(!PackedFr { v: FR_MODULUS }.reduced());
    }

    #[test]
    fn points_round_trip_including_infinity() {
        let mut rng = SplitMix64(0xB15_0002);
        // ark's identity is the pair (0, 0), off both curves since b is not zero.
        assert!(G1Affine::new_unchecked(Fq::zero(), Fq::zero()).is_zero());
        assert!(G2Affine::new_unchecked(Fq2::zero(), Fq2::zero()).is_zero());
        assert!(!<g1::Config as SWCurveConfig>::COEFF_B.is_zero());
        assert!(!<g2::Config as SWCurveConfig>::COEFF_B.is_zero());
        let inf1 = G1Affine::identity();
        let inf2 = G2Affine::identity();
        assert!(PackedG1Affine::from_affine(&inf1).is_infinity());
        assert_eq!(PackedG1Affine::from_affine(&inf1).to_affine(), inf1);
        assert_eq!(PackedG2Affine::from_affine(&inf2).to_affine(), inf2);
        assert!(PackedG1Xyzz::from_affine(&inf1).is_zero());
        assert_eq!(PackedG1Xyzz::ZERO.to_affine(), inf1);
        assert_eq!(PackedG2Xyzz::ZERO.to_affine(), inf2);

        for _ in 0..32 {
            let p = (G1Projective::generator() * testrng::fr(&mut rng)).into_affine();
            let q = (G2Projective::generator() * testrng::fr(&mut rng)).into_affine();
            assert_eq!(PackedG1Affine::from_affine(&p).to_affine(), p);
            assert_eq!(PackedG2Affine::from_affine(&q).to_affine(), q);
            assert_eq!(PackedG1Xyzz::from_affine(&p).to_affine(), p);
            assert_eq!(PackedG2Xyzz::from_affine(&q).to_affine(), q);

            // A CPU accumulator with a nontrivial Z, through the packed form and back.
            let mut acc = Xyzz::<RawFq>::from_affine(RawFq::from_fq(&p.x), RawFq::from_fq(&p.y));
            acc = acc.dbl();
            let packed = PackedG1Xyzz::from_raw(&acc);
            assert_eq!(packed.to_raw().x, acc.x);
            assert_eq!(packed.to_affine(), (p.into_group().double()).into_affine());
            let mut acc2 =
                Xyzz::<RawFq2>::from_affine(RawFq2::from_fq2(&q.x), RawFq2::from_fq2(&q.y));
            acc2 = acc2.dbl();
            let packed2 = PackedG2Xyzz::from_raw(&acc2);
            assert_eq!(packed2.to_raw().zzz, acc2.zzz);
            assert_eq!(packed2.to_affine(), (q.into_group().double()).into_affine());
        }
    }

    #[test]
    fn packed_slices_have_the_declared_stride() {
        assert_eq!(as_bytes(&[PackedG1Affine::INFINITY; 3]).len(), 3 * 96);
        assert_eq!(as_bytes(&[PackedG2Affine::INFINITY; 3]).len(), 3 * 192);
        assert_eq!(as_bytes(&[PackedG1Xyzz::ZERO; 3]).len(), 3 * 192);
        assert_eq!(as_bytes(&[PackedG2Xyzz::ZERO; 3]).len(), 3 * 384);
        let one = PackedFq::from_fq(&Fq::one());
        assert_eq!(&as_bytes(&[one])[..4], &one.v[0].to_le_bytes());
        let xs: Vec<Fr> = (0..9u64).map(Fr::from).collect();
        let mut out = vec![PackedFr::ZERO; xs.len()];
        PackedFr::pack_into(&xs, &mut out);
        assert_eq!(PackedFr::unpack_slice(&out), xs);
    }
}
