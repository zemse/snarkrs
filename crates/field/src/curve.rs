//! The pairing curves snarkrs proves on, and what the curve-agnostic layers need to know
//! about each: snarkjs' name, byte widths and Montgomery decoding, and the root of unity
//! snarkjs' domains are built from.
//!
//! Only the shell is generic over [`Curve`]: file formats, witness, proof assembly and
//! verification. BN254's fast paths name `ark_bn254` directly and stay that way.

use ark_ec::pairing::Pairing;
use ark_ec::short_weierstrass::{Affine, Projective, SWCurveConfig};
use ark_ff::{BigInt, Fp, Fp2, Fp256, Fp2Config, FpConfig, MontBackend, MontConfig, PrimeField};

/// Which curve a file or a key is on. What [`Curve::ID`] names, and what a run-time
/// dispatch matches on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CurveId {
    Bn254,
    Bls12_381,
}

impl CurveId {
    pub const ALL: [CurveId; 2] = [CurveId::Bn254, CurveId::Bls12_381];

    /// The name snarkjs writes into `verification_key.json` and `proof.json`.
    pub const fn snarkjs_name(self) -> &'static str {
        match self {
            CurveId::Bn254 => "bn128",
            CurveId::Bls12_381 => "bls12381",
        }
    }

    /// The name for messages.
    pub const fn display_name(self) -> &'static str {
        match self {
            CurveId::Bn254 => "BN254",
            CurveId::Bls12_381 => "BLS12-381",
        }
    }

    /// snarkjs' `getCurveFromName`: upper-cased, with every character that is not a
    /// letter or digit dropped, `BN128`, `BN254` and `ALTBN128` are BN254 and `BLS12381`
    /// is BLS12-381.
    pub fn from_snarkjs_name(name: &str) -> Option<Self> {
        let folded: String = name
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_uppercase())
            .collect();
        match folded.as_str() {
            "BN128" | "BN254" | "ALTBN128" => Some(CurveId::Bn254),
            "BLS12381" => Some(CurveId::Bls12_381),
            _ => None,
        }
    }

    /// The curve whose base field modulus is `q`, little-endian with no padding beyond
    /// its field width: snarkjs' `getCurveFromQ`, which is how a zkey and a ptau name it.
    pub fn from_q_le(q: &[u8]) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.q_le() == q)
    }

    /// The curve whose scalar field modulus is `r`: snarkjs' `getCurveFromR`, which is
    /// how an r1cs and a wtns name it.
    pub fn from_r_le(r: &[u8]) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.r_le() == r)
    }

    /// The base field modulus, little-endian over `n8q` bytes.
    pub fn q_le(self) -> Vec<u8> {
        use ark_ff::BigInteger;
        match self {
            CurveId::Bn254 => ark_bn254::Fq::MODULUS.to_bytes_le(),
            CurveId::Bls12_381 => ark_bls12_381::Fq::MODULUS.to_bytes_le(),
        }
    }

    /// The scalar field modulus, little-endian over 32 bytes.
    pub fn r_le(self) -> Vec<u8> {
        use ark_ff::BigInteger;
        match self {
            CurveId::Bn254 => ark_bn254::Fr::MODULUS.to_bytes_le(),
            CurveId::Bls12_381 => ark_bls12_381::Fr::MODULUS.to_bytes_le(),
        }
    }
}

impl core::fmt::Display for CurveId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.display_name())
    }
}

/// A pairing curve with the snarkjs conventions the shell needs. Implemented for
/// [`ark_bn254::Bn254`] and [`ark_bls12_381::Bls12_381`].
///
/// The equalities on [`Pairing`]'s types are what let generic code build points from
/// coordinates: both curves are short Weierstrass with an `Fp2` twist, and both scalar
/// fields are four 64-bit limbs.
pub trait Curve:
    Pairing<
        ScalarField = Fp256<Self::FrConfig>,
        G1 = Projective<Self::G1Config>,
        G1Affine = Affine<Self::G1Config>,
        G2 = Projective<Self::G2Config>,
        G2Affine = Affine<Self::G2Config>,
    > + 'static
{
    type FrConfig: FpConfig<4>;
    type G1Config: SWCurveConfig<BaseField = Self::BaseField, ScalarField = Self::ScalarField>;
    type Fq2Config: Fp2Config<Fp = Self::BaseField>;
    type G2Config: SWCurveConfig<BaseField = Fp2<Self::Fq2Config>, ScalarField = Self::ScalarField>;

    const ID: CurveId;
    /// Bytes of a base field element on disk, snarkjs' `n8q`.
    const N8Q: usize;
    /// Bytes of a scalar on disk, snarkjs' `n8r`.
    const N8R: usize;
    /// Whether every point on G1 is in the prime-order subgroup.
    const G1_COFACTOR_ONE: bool;

    /// A primitive `2^TWO_ADICITY`-th root of unity of the scalar field as ffjavascript
    /// takes it: `nqr^t` with `nqr` the smallest quadratic non-residue, 5 on both curves,
    /// and `t` the odd part of `r - 1`. snarkjs' `Fr.w[k]` is this squared down, and every
    /// domain in a zkey is built from it.
    ///
    /// Not `Fr::TWO_ADIC_ROOT_OF_UNITY` in general. On BN254 the two agree, because
    /// ark-bn254's generator is also 5. ark-bls12-381's is 7, and `7^t` is another root of
    /// the same order that pairs the coset evaluations with the wrong Lagrange bases of
    /// zkey section 9, so the proof does not verify.
    fn snarkjs_two_adic_root() -> Self::ScalarField;

    /// The primitive `2^TWO_ADICITY`-th root gnark-crypto builds its domains from
    /// (`fr.Generator`'s `rootOfUnity`), which a gnark proving key's `Domain` records and its
    /// queries are Lagrange bases over. snarkjs' on BN254; on BLS12-381 it is arkworks'
    /// `7^t`, so a gnark key and a zkey of one circuit put constraint `c` on different
    /// roots.
    fn gnark_two_adic_root() -> Self::ScalarField;

    /// A base field element from its Montgomery limbs as ffjavascript stores them,
    /// little-endian over `N8Q` bytes. `None` for limbs at or above the modulus.
    fn fq_from_montgomery_le(b: &[u8]) -> Option<Self::BaseField>;

    /// A scalar from its Montgomery limbs, little-endian over `N8R` bytes. `None` for limbs
    /// at or above the modulus.
    fn fr_from_montgomery_le(b: &[u8]) -> Option<Self::ScalarField>;

    /// The base field element's Montgomery limbs, little-endian, into `out[..N8Q]`.
    fn fq_to_montgomery_le(x: &Self::BaseField, out: &mut [u8]);

    /// The first of `points`, all on the curve, that is outside the prime-order subgroup
    /// of G1. `None` on BN254, whose G1 cofactor is 1; on BLS12-381 the batched check of
    /// [`crate::bls12_381::subgroup`], seeded from the OS.
    fn first_outside_subgroup_g1(points: &[Self::G1Affine]) -> Option<usize>;

    /// [`Curve::first_outside_subgroup_g1`] on G2: ark's per-point test on BN254, the
    /// batched check on BLS12-381.
    fn first_outside_subgroup_g2(points: &[Self::G2Affine]) -> Option<usize>;
}

/// Limbs installed as they are, the inverse of [`mont_to_le`].
#[inline(always)]
fn mont_from_le<T: MontConfig<N>, const N: usize>(b: &[u8]) -> Option<Fp<MontBackend<T, N>, N>> {
    let mut limbs = [0u64; N];
    for (i, limb) in limbs.iter_mut().enumerate() {
        *limb = u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
    }
    let limbs = BigInt::new(limbs);
    (limbs < T::MODULUS).then(|| Fp::new_unchecked(limbs))
}

#[inline(always)]
fn mont_to_le<P: FpConfig<N>, const N: usize>(x: &Fp<P, N>, out: &mut [u8]) {
    for (i, limb) in x.0 .0.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&limb.to_le_bytes());
    }
}

impl Curve for ark_bn254::Bn254 {
    type FrConfig = MontBackend<ark_bn254::FrConfig, 4>;
    type G1Config = ark_bn254::g1::Config;
    type Fq2Config = ark_bn254::Fq2Config;
    type G2Config = ark_bn254::g2::Config;

    const ID: CurveId = CurveId::Bn254;
    const N8Q: usize = 32;
    const N8R: usize = 32;
    const G1_COFACTOR_ONE: bool = true;

    #[inline]
    fn snarkjs_two_adic_root() -> ark_bn254::Fr {
        // ark-bn254's generator is 5, ffjavascript's nqr; a test pins the equality.
        <ark_bn254::Fr as ark_ff::FftField>::TWO_ADIC_ROOT_OF_UNITY
    }

    #[inline]
    fn gnark_two_adic_root() -> ark_bn254::Fr {
        Self::snarkjs_two_adic_root()
    }

    #[inline]
    fn fq_from_montgomery_le(b: &[u8]) -> Option<ark_bn254::Fq> {
        mont_from_le(b)
    }

    #[inline]
    fn fr_from_montgomery_le(b: &[u8]) -> Option<ark_bn254::Fr> {
        mont_from_le(b)
    }

    #[inline]
    fn fq_to_montgomery_le(x: &ark_bn254::Fq, out: &mut [u8]) {
        mont_to_le(x, out)
    }

    fn first_outside_subgroup_g1(_: &[ark_bn254::G1Affine]) -> Option<usize> {
        None
    }

    fn first_outside_subgroup_g2(points: &[ark_bn254::G2Affine]) -> Option<usize> {
        use rayon::prelude::*;
        points
            .par_iter()
            .position_first(|p| !p.is_in_correct_subgroup_assuming_on_curve())
    }
}

impl Curve for ark_bls12_381::Bls12_381 {
    type FrConfig = MontBackend<ark_bls12_381::FrConfig, 4>;
    type G1Config = ark_bls12_381::g1::Config;
    type Fq2Config = ark_bls12_381::Fq2Config;
    type G2Config = ark_bls12_381::g2::Config;

    const ID: CurveId = CurveId::Bls12_381;
    const N8Q: usize = 48;
    const N8R: usize = 32;
    const G1_COFACTOR_ONE: bool = false;

    #[inline]
    fn snarkjs_two_adic_root() -> ark_bls12_381::Fr {
        // 5^((r - 1) / 2^32), snarkjs' `Fr.w[32]` on bls12381
        ark_ff::MontFp!(
            "937917089079007706106976984802249742464848817460758522850752807661925904159"
        )
    }

    #[inline]
    fn gnark_two_adic_root() -> ark_bls12_381::Fr {
        // 7^((r - 1) / 2^32), ark-bls12-381's generator 7 as gnark-crypto's is; a test pins
        // it to gnark-crypto's `rootOfUnity` literal.
        <ark_bls12_381::Fr as ark_ff::FftField>::TWO_ADIC_ROOT_OF_UNITY
    }

    #[inline]
    fn fq_from_montgomery_le(b: &[u8]) -> Option<ark_bls12_381::Fq> {
        mont_from_le(b)
    }

    #[inline]
    fn fr_from_montgomery_le(b: &[u8]) -> Option<ark_bls12_381::Fr> {
        mont_from_le(b)
    }

    #[inline]
    fn fq_to_montgomery_le(x: &ark_bls12_381::Fq, out: &mut [u8]) {
        mont_to_le(x, out)
    }

    fn first_outside_subgroup_g1(points: &[ark_bls12_381::G1Affine]) -> Option<usize> {
        use crate::bls12_381::subgroup::{check_g1, os_rng};
        check_g1(points, &mut os_rng()).err().map(|e| e.index())
    }

    fn first_outside_subgroup_g2(points: &[ark_bls12_381::G2Affine]) -> Option<usize> {
        use crate::bls12_381::subgroup::{check_g2, os_rng};
        check_g2(points, &mut os_rng()).err().map(|e| e.index())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{FftField, Field, One};

    /// `nqr^t` from the definition, against the constant each impl returns.
    fn root_from_nqr<C: Curve>() -> C::ScalarField {
        C::ScalarField::from(5u64).pow(<C::ScalarField as PrimeField>::TRACE)
    }

    fn check_root<C: Curve>() {
        let w = C::snarkjs_two_adic_root();
        assert_eq!(w, root_from_nqr::<C>(), "{}", C::ID);
        let s = <C::ScalarField as FftField>::TWO_ADICITY;
        assert!(w.pow([1u64 << (s - 1)]) != C::ScalarField::one());
        assert!(w.pow([1u64 << (s - 1)]).square().is_one());
        // 5 is a non-residue, which is what makes 5^t primitive
        assert_eq!(
            C::ScalarField::from(5u64).legendre(),
            ark_ff::LegendreSymbol::QuadraticNonResidue
        );
    }

    #[test]
    fn snarkjs_roots_are_powers_of_five() {
        check_root::<ark_bn254::Bn254>();
        check_root::<ark_bls12_381::Bls12_381>();
    }

    #[test]
    fn bn254_snarkjs_root_is_arks() {
        assert_eq!(
            ark_bn254::Bn254::snarkjs_two_adic_root(),
            root_from_nqr::<ark_bn254::Bn254>()
        );
        assert_eq!(
            <ark_bn254::Fr as FftField>::TWO_ADIC_ROOT_OF_UNITY,
            root_from_nqr::<ark_bn254::Bn254>()
        );
    }

    #[test]
    fn bls12_381_snarkjs_root_is_not_arks() {
        assert_ne!(
            ark_bls12_381::Bls12_381::snarkjs_two_adic_root(),
            <ark_bls12_381::Fr as FftField>::TWO_ADIC_ROOT_OF_UNITY
        );
    }

    /// gnark-crypto v0.19's `rootOfUnity` literals (`ecc/{bn254,bls12-381}/fr/generator.go`).
    #[test]
    fn gnark_roots_are_gnark_cryptos() {
        assert_eq!(
            ark_bn254::Bn254::gnark_two_adic_root(),
            ark_ff::MontFp!(
                "19103219067921713944291392827692070036145651957329286315305642004821462161904"
            )
        );
        let bls = ark_bls12_381::Bls12_381::gnark_two_adic_root();
        assert_eq!(
            bls,
            ark_ff::MontFp!(
                "10238227357739495823651030575849232062558860180284477541189508159991286009131"
            )
        );
        let t = <ark_bls12_381::Fr as PrimeField>::TRACE;
        assert_eq!(bls, ark_bls12_381::Fr::from(7u64).pow(t));
        assert_ne!(bls, ark_bls12_381::Bls12_381::snarkjs_two_adic_root());
    }

    #[test]
    fn names_fold_as_snarkjs_does() {
        for (name, id) in [
            ("bn128", CurveId::Bn254),
            ("BN254", CurveId::Bn254),
            ("alt_bn128", CurveId::Bn254),
            ("bls12381", CurveId::Bls12_381),
            ("BLS12-381", CurveId::Bls12_381),
        ] {
            assert_eq!(CurveId::from_snarkjs_name(name), Some(id), "{name}");
        }
        assert_eq!(CurveId::from_snarkjs_name("bls12377"), None);
        for id in CurveId::ALL {
            assert_eq!(CurveId::from_snarkjs_name(id.snarkjs_name()), Some(id));
        }
    }

    #[test]
    fn moduli_name_their_curve() {
        for id in CurveId::ALL {
            assert_eq!(CurveId::from_q_le(&id.q_le()), Some(id));
            assert_eq!(CurveId::from_r_le(&id.r_le()), Some(id));
        }
        assert_eq!(CurveId::Bn254.q_le().len(), ark_bn254::Bn254::N8Q);
        assert_eq!(
            CurveId::Bls12_381.q_le().len(),
            ark_bls12_381::Bls12_381::N8Q
        );
        assert_eq!(
            CurveId::Bls12_381.r_le().len(),
            ark_bls12_381::Bls12_381::N8R
        );
    }

    #[test]
    fn montgomery_limbs_round_trip() {
        fn check<C: Curve>() {
            let x = C::BaseField::from(123456789u64);
            let mut b = vec![0u8; C::N8Q];
            C::fq_to_montgomery_le(&x, &mut b);
            assert_eq!(C::fq_from_montgomery_le(&b), Some(x));
            let q = C::ID.q_le();
            assert_eq!(C::fq_from_montgomery_le(&q), None, "the modulus is refused");
        }
        check::<ark_bn254::Bn254>();
        check::<ark_bls12_381::Bls12_381>();
    }
}
