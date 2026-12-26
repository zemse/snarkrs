//! Groth16 verification.
//!
//! `e(A, B) = e(alpha, beta) * e(L_bar, gamma) * e(C, delta)`, rearranged into a single
//! 4-pair multi-Miller loop with `A` negated so the check is `product == 1` and only one
//! final exponentiation is needed.

use crate::{Groth16Curve, Proof};
use ark_ec::pairing::MillerLoopOutput;
use rayon::prelude::*;
use snarkrs_field::*;
use snarkrs_formats::{Blinding, VerifyingKey};
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VerifyError {
    #[error("expected {want} public inputs, got {got}")]
    PublicInputCount { got: usize, want: usize },
    #[error("verifying key has an empty IC; it must carry at least the constant-wire point")]
    EmptyVerifyingKey,
    #[error("pairing check failed")]
    PairingFailed,
    /// A proof element that no honest prover emits: off the curve, outside the prime-order
    /// subgroup, or the point at infinity.
    #[error("proof element {0}")]
    InvalidProof(&'static str),
    #[error(transparent)]
    UnsafeKey(#[from] snarkrs_formats::FormatError),
}

/// Check a proof against a verifying key and public inputs, validating both first.
///
/// `A`, `B` and `C` must be on the curve and in the prime-order subgroup, and none of the
/// three the point at infinity. The key must pass
/// [`VerifyingKey::check_structure`]. Together these cost about one G2 subgroup check,
/// small against the pairing, and they are what make the result a guarantee of this
/// function rather than of whichever loader the caller happened to use: `Proof`'s and
/// `VerifyingKey`'s fields are public, so a value built by hand or over FFI would
/// otherwise reach the Miller loop unchecked. The Groth16 soundness argument stops
/// applying the moment an off-subgroup element does.
///
/// Infinity is refused outright rather than left to the pairing, because arkworks drops a
/// pair with a zero element from the product, which turns the 4-pair check into a
/// 3-pair one instead of failing it.
///
/// A proof that verifies is malleable. See [`Proof`] for why that matters to the caller.
pub fn verify<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
    proof: &Proof<C>,
) -> Result<(), VerifyError> {
    verify_with(vk, public, proof, Blinding::Require)
}

/// [`check_proof`], then the pairing check, with `B`'s subgroup check run beside the Miller
/// loops rather than before them. A proof that fails the points check is refused with that
/// error whatever the pairing says.
fn checked_pairing<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
    proof: &Proof<C>,
) -> Result<(), VerifyError> {
    let (points, pairing) = rayon::join(
        || check_proof(proof),
        || verify_unchecked(vk, public, proof),
    );
    points?;
    pairing
}

/// [`verify`], the `gamma_g2 != delta_g2` refusal as `blinding` says, see
/// [`VerifyingKey::check_structure_with`]. [`Blinding::AllowForBenchmarks`] is benchmark
/// only: passing it proves nothing, since anyone can forge a proof against a key with no
/// phase-2 contribution; it still catches a proof the prover got wrong.
pub fn verify_with<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
    proof: &Proof<C>,
    blinding: Blinding,
) -> Result<(), VerifyError> {
    vk.check_structure_with(blinding)?;
    checked_pairing(vk, public, proof)
}

/// The three proof elements, checked as [`verify`] documents.
pub fn check_proof<C: Curve>(proof: &Proof<C>) -> Result<(), VerifyError> {
    let bad = |what| Err(VerifyError::InvalidProof(what));
    if proof.a.is_zero() {
        return bad("A is the point at infinity");
    }
    if proof.b.is_zero() {
        return bad("B is the point at infinity");
    }
    if proof.c.is_zero() {
        return bad("C is the point at infinity");
    }
    // BN254 G1 has cofactor 1, so on the curve is in the subgroup there. BLS12-381's G1
    // does not, and there the subgroup calls on A and C do real work.
    if !(proof.a.is_on_curve() && proof.a.is_in_correct_subgroup_assuming_on_curve()) {
        return bad("A is not a valid G1 point");
    }
    if !(proof.c.is_on_curve() && proof.c.is_in_correct_subgroup_assuming_on_curve()) {
        return bad("C is not a valid G1 point");
    }
    if !(proof.b.is_on_curve() && proof.b.is_in_correct_subgroup_assuming_on_curve()) {
        return bad("B is not a valid G2 point");
    }
    Ok(())
}

/// [`verify`] without validating the key or the proof: the bare pairing check.
///
/// For a caller that has already validated both, for instance through [`crate::json`]
/// and [`VerifyingKey::from_json`], and wants the microseconds back. The equation alone does
/// not say that the points are in the prime-order subgroups, which is what the soundness of a
/// proof that passes it rests on. BN254's G1 is all in its subgroup; an off-subgroup `B` there
/// fails today by arkworks' arithmetic, not by anything this signature promises. BLS12-381's
/// G1 is not: a point of small order added to `A` or `C` drops out of the pairing, so another
/// proof than the prover's passes here, and only [`verify`] refuses it. A key with every pair
/// degenerate makes it accept everything.
pub fn verify_unchecked<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
    proof: &Proof<C>,
) -> Result<(), VerifyError> {
    let l_bar = aggregate_public(vk, public)?;

    // One Miller loop per pair and a single final exponentiation over their product, so
    // the four checks cost one exponentiation rather than four. Not `multi_pairing`, which
    // unwraps the exponentiation: it is `None` when the loop's output is zero, which only
    // degenerate input reaches, and here that input is the caller's. The output group is
    // written additively, so "the product is 1" is "the sum is 0".
    let mlo = miller_loop::<C>([
        (-proof.a, proof.b),
        (vk.alpha_g1, vk.beta_g2),
        (l_bar.into_affine(), vk.gamma_g2),
        (proof.c, vk.delta_g2),
    ]);
    match C::final_exponentiation(mlo) {
        Some(result) if result.is_zero() => Ok(()),
        _ => Err(VerifyError::PairingFailed),
    }
}

/// [`verify`] for a prover checking its own proofs: the same checks, with the pairing's
/// key-only parts taken from a per-process cache of the last few keys rather than
/// recomputed on every call. The first call on a key pays for building its entry.
pub fn verify_cached<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
    proof: &Proof<C>,
) -> Result<(), VerifyError> {
    verify_cached_with(vk, public, proof, Blinding::Require)
}

/// [`verify_with`] with the cache of [`verify_cached`].
pub fn verify_cached_with<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
    proof: &Proof<C>,
    blinding: Blinding,
) -> Result<(), VerifyError> {
    vk.check_structure_with(blinding)?;
    checked_pairing_cached(vk, public, proof)
}

fn checked_pairing_cached<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
    proof: &Proof<C>,
) -> Result<(), VerifyError> {
    let (points, pairing) = rayon::join(
        || check_proof(proof),
        || {
            let l_bar = aggregate_public(vk, public)?;
            let pvk = PreparedKey::cached(vk);
            let pairs = [
                (-proof.a, proof.b.into()),
                (l_bar.into_affine(), pvk.gamma.clone()),
                (proof.c, pvk.delta.clone()),
            ];
            let mlo = pairs
                .into_par_iter()
                .map(|(p, q)| C::multi_miller_loop([p], [q]).0)
                .reduce(C::TargetField::one, |x, y| x * y);
            match C::final_exponentiation(MillerLoopOutput(mlo * pvk.alpha_beta)) {
                Some(result) if result.is_zero() => Ok(()),
                _ => Err(VerifyError::PairingFailed),
            }
        },
    );
    points?;
    pairing
}

/// The parts of the pairing check that depend on the key alone: `alpha`'s pair through the
/// Miller loop, and the line coefficients of `gamma` and `delta`. Opaque; public only so
/// [`Groth16Curve::prepared_keys`] can name it.
pub struct PreparedKey<C: Pairing> {
    points: (C::G1Affine, C::G2Affine, C::G2Affine, C::G2Affine),
    alpha_beta: C::TargetField,
    gamma: C::G2Prepared,
    delta: C::G2Prepared,
}

/// Keys proved against in this process per curve, most recent last, in
/// [`Groth16Curve::prepared_keys`]. A prover holds a handful of circuits at most, and a
/// lookup is four point compares.
const PREPARED_KEYS: usize = 8;

impl<C: Groth16Curve> PreparedKey<C> {
    fn cached(vk: &VerifyingKey<C>) -> Arc<Self> {
        let points = (vk.alpha_g1, vk.beta_g2, vk.gamma_g2, vk.delta_g2);
        let found = C::prepared_keys()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|k| k.points == points)
            .cloned();
        if let Some(k) = found {
            return k;
        }
        // Built outside the lock: two threads proving a new key at once both build it,
        // which is cheaper than serialising every other key's lookup behind one.
        let k = Arc::new(Self {
            points,
            alpha_beta: C::multi_miller_loop([vk.alpha_g1], [vk.beta_g2]).0,
            gamma: vk.gamma_g2.into(),
            delta: vk.delta_g2.into(),
        });
        let mut cache = C::prepared_keys().lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() == PREPARED_KEYS {
            cache.remove(0);
        }
        cache.push(k.clone());
        k
    }
}

/// The Miller loop over `pairs`, one pair per thread. Its output is a product over the
/// pairs, so the per-pair loops multiplied together are the element `multi_miller_loop`
/// returns for all four: 0.34 ms on the M2 Max where the 4-pair loop is 0.75.
fn miller_loop<C: Pairing>(pairs: [(C::G1Affine, C::G2Affine); 4]) -> MillerLoopOutput<C> {
    MillerLoopOutput(
        pairs
            .into_par_iter()
            .map(|(p, q)| C::multi_miller_loop([p], [q]).0)
            .reduce(C::TargetField::one, |x, y| x * y),
    )
}

/// Aggregate the public inputs: `L_bar = sum_i w_i * IC[i]`. An MSM over `n_public + 1`
/// points, small enough that one scalar multiplication per point is the right choice.
pub fn aggregate_public<C: Groth16Curve>(
    vk: &VerifyingKey<C>,
    public: &[C::ScalarField],
) -> Result<C::G1, VerifyError> {
    // `VerifyingKey`'s fields are public, so a key reaching here need not have come through
    // `from_json`: it can be built by hand or over FFI. An empty `ic` has no constant-wire
    // point, and `saturating_sub` would quietly turn that into "expects zero public inputs"
    // and then index `vk.ic[0]`.
    if vk.ic.is_empty() {
        return Err(VerifyError::EmptyVerifyingKey);
    }
    // IC[0] is the coefficient of the constant wire, which is fixed at 1 and therefore
    // never transmitted, so the caller supplies one fewer scalar than there are points.
    let want = vk.ic.len() - 1;
    if public.len() != want {
        return Err(VerifyError::PublicInputCount {
            got: public.len(),
            want,
        });
    }

    Ok(C::aggregate_ic(&vk.ic, public))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Proof;
    use snarkrs_field::{G1Affine, G2Affine};
    use snarkrs_formats::VerifyingKey;

    /// `VerifyingKey`'s fields are public, so this crate cannot assume a key came through
    /// `snarkrs-formats`'s JSON reader. A hand-built key with an empty `ic` used to reach
    /// `vk.ic[0]` by way of `saturating_sub(1)`, and the release profile's `panic = "abort"`
    /// turned that bounds check into a SIGABRT. It must be an error instead.
    #[test]
    fn an_empty_ic_is_an_error_and_not_a_panic() {
        let vk = VerifyingKey::<Bn254> {
            alpha_g1: G1Affine::identity(),
            beta_g2: G2Affine::identity(),
            gamma_g2: G2Affine::identity(),
            delta_g2: G2Affine::identity(),
            ic: Vec::new(),
        };
        // The empty public vector is the case that used to slip through: `want` computed as
        // 0, the length check passed, and the indexing killed the process.
        assert!(matches!(
            aggregate_public(&vk, &[]),
            Err(VerifyError::EmptyVerifyingKey)
        ));
        assert!(matches!(
            aggregate_public(&vk, &[Fr::from(1u64)]),
            Err(VerifyError::EmptyVerifyingKey)
        ));
    }

    /// BLS12-381's G1 has points of order 3, `(0, 2)` one of them, which the pairing does not
    /// see: `A` or `C` with one added passes the bare equation, and `verify`, cached or not,
    /// refuses it as outside the subgroup.
    #[test]
    fn a_small_order_point_on_a_bls_proof_is_refused() {
        use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Affine, G2Affine};
        let g1 = |k: u64| (G1Affine::generator() * Fr::from(k)).into_affine();
        let g2 = |k: u64| (G2Affine::generator() * Fr::from(k)).into_affine();
        // In exponents: A B = alpha beta + IC gamma + C delta, 59 = 6 + 30 + 23.
        let vk = VerifyingKey::<Bls12_381> {
            alpha_g1: g1(2),
            beta_g2: g2(3),
            gamma_g2: g2(5),
            delta_g2: g2(1),
            ic: vec![g1(4), g1(2)],
        };
        let public = [Fr::from(1u64)];
        let proof = Proof::<Bls12_381> {
            a: g1(59),
            b: g2(1),
            c: g1(23),
        };
        verify(&vk, &public, &proof).unwrap();
        let t = G1Affine::new_unchecked(0u64.into(), 2u64.into());
        assert!(t.is_on_curve() && !t.is_zero());
        assert!((t.into_group() + t + t).is_zero());
        for t in [t, -t] {
            let (mut a, mut c) = (proof.clone(), proof.clone());
            a.a = (a.a + t).into_affine();
            c.c = (c.c + t).into_affine();
            for (bad, what) in [
                (a, "A is not a valid G1 point"),
                (c, "C is not a valid G1 point"),
            ] {
                verify_unchecked(&vk, &public, &bad).unwrap();
                for refused in [
                    verify(&vk, &public, &bad),
                    verify_cached(&vk, &public, &bad),
                ] {
                    let Err(VerifyError::InvalidProof(said)) = refused else {
                        panic!("{refused:?}");
                    };
                    assert_eq!(said, what);
                }
            }
        }
    }

    /// The per-pair loops multiply to the same element as one 4-pair loop, a zero pair
    /// included, which `multi_miller_loop` drops in both.
    #[test]
    fn the_split_miller_loop_is_the_4_pair_loop() {
        use snarkrs_field::{AffineRepr, CurveGroup};
        let g1 = |k: u64| (G1Affine::generator() * Fr::from(k)).into_affine();
        let g2 = |k: u64| (G2Affine::generator() * Fr::from(k)).into_affine();
        for pairs in [
            [
                (g1(3), g2(5)),
                (g1(7), g2(11)),
                (g1(13), g2(17)),
                (g1(19), g2(23)),
            ],
            [
                (g1(3), g2(5)),
                (G1Affine::identity(), g2(11)),
                (g1(13), g2(17)),
                (g1(19), G2Affine::identity()),
            ],
        ] {
            let (a, b): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
            assert_eq!(
                miller_loop::<Bn254>(pairs).0,
                Bn254::multi_miller_loop(a, b).0
            );
        }
    }

    /// Why `Blinding::AllowForBenchmarks` is benchmark only. With `gamma_g2 == delta_g2`, the
    /// proof `A = alpha`, `B = beta`, `C = -L_bar` passes the pairing for any public input.
    /// `verify` refuses the key; the opt-in accepts the forgery, and still refuses a key or
    /// a proof that fails any other check.
    #[test]
    fn the_unblinded_opt_in_accepts_a_forgery_and_nothing_else_it_should_not() {
        use snarkrs_field::{AffineRepr, CurveGroup};
        const ALLOW: Blinding = Blinding::AllowForBenchmarks;
        let g1 = |k: u64| (G1Affine::generator() * Fr::from(k)).into_affine();
        let g2 = |k: u64| (G2Affine::generator() * Fr::from(k)).into_affine();
        let key = |alpha_g1| VerifyingKey::<Bn254> {
            alpha_g1,
            beta_g2: g2(5),
            gamma_g2: g2(7),
            delta_g2: g2(7),
            ic: vec![g1(11), g1(13)],
        };
        let vk = key(g1(3));
        let public = [Fr::from(42u64)];
        let forged = Proof {
            a: vk.alpha_g1,
            b: vk.beta_g2,
            c: (-aggregate_public(&vk, &public).unwrap()).into_affine(),
        };

        assert!(matches!(
            verify(&vk, &public, &forged),
            Err(VerifyError::UnsafeKey(_))
        ));
        verify_with(&vk, &public, &forged, ALLOW).unwrap();
        verify_cached_with(&vk, &public, &forged, ALLOW).unwrap();
        assert!(matches!(
            verify_cached(&vk, &public, &forged),
            Err(VerifyError::UnsafeKey(_))
        ));

        assert!(matches!(
            verify_with(&key(G1Affine::identity()), &public, &forged, ALLOW),
            Err(VerifyError::UnsafeKey(_))
        ));
        let mut bad_proof = forged.clone();
        bad_proof.a = G1Affine::identity();
        assert!(matches!(
            verify_with(&vk, &public, &bad_proof, ALLOW),
            Err(VerifyError::InvalidProof(_))
        ));
        assert!(matches!(
            verify_with(&vk, &[Fr::from(43u64)], &forged, ALLOW),
            Err(VerifyError::PairingFailed)
        ));
        assert!(matches!(
            verify_cached_with(&vk, &[Fr::from(43u64)], &forged, ALLOW),
            Err(VerifyError::PairingFailed)
        ));
    }

    /// The cached check accepts and refuses what `verify` does, with two keys in the cache
    /// at once, on the global pool and on a single thread.
    #[test]
    fn the_cached_check_is_the_plain_one() {
        use snarkrs_field::{AffineRepr, CurveGroup};
        let g1 = |k: u64| (G1Affine::generator() * Fr::from(k)).into_affine();
        let g2 = |k: u64| (G2Affine::generator() * Fr::from(k)).into_affine();
        // A proof for a key whose trapdoor is known: with alpha = a, beta = b, gamma = g,
        // delta = d and IC = [k0, k1] in the exponent, `A = a + b`, `B = 1` and
        // `C = (A - a*b - g*(k0 + k1*x)) / d` satisfy the check for public input x.
        let (a, b, g, d, k0, k1) = (3u64, 5, 7, 11, 13, 17);
        let key = |shift: u64| VerifyingKey::<Bn254> {
            alpha_g1: g1(a),
            beta_g2: g2(b),
            gamma_g2: g2(g + shift),
            delta_g2: g2(d),
            ic: vec![g1(k0), g1(k1)],
        };
        let x = Fr::from(42u64);
        let c =
            (Fr::from(a + b) - Fr::from(a * b) - Fr::from(g) * (Fr::from(k0) + Fr::from(k1) * x))
                / Fr::from(d);
        let proof = Proof {
            a: g1(a + b),
            b: G2Affine::generator(),
            c: (G1Affine::generator() * c).into_affine(),
        };
        let good = key(0);
        let other = key(1);
        verify(&good, &[x], &proof).unwrap();
        for _ in 0..3 {
            for vk in [&good, &other] {
                for public in [x, x + Fr::one()] {
                    assert_eq!(
                        verify_cached(vk, &[public], &proof).is_ok(),
                        verify(vk, &[public], &proof).is_ok()
                    );
                }
            }
        }
        verify_cached(&good, &[x], &proof).unwrap();
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| verify_cached(&good, &[x], &proof).unwrap());
    }
}
