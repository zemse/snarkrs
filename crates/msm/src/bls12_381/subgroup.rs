//! The batched subgroup check of [`snarkrs_field::bls12_381::subgroup`] on the fill this
//! machine has: the AVX-512 IFMA one where the CPU has it, the field crate's scalar one
//! everywhere else. The test, its coins and its `2^-64` bound a call are that module's on
//! both; only the bucket arithmetic differs.

use super::MsmCurve;
use ark_ec::short_weierstrass::Affine;
use snarkrs_field::bls12_381::subgroup;

pub use snarkrs_field::bls12_381::subgroup::SubgroupError;

/// Every point of `points` on the curve and in the prime-order subgroup, or the first that
/// is not, on coins from the OS ([`subgroup::os_rng`]).
pub fn check<P: MsmCurve>(points: &[Affine<P>]) -> Result<(), SubgroupError> {
    match P::fast_subgroup_check(points) {
        Some(verdict) => verdict,
        None => subgroup::check(points, &mut subgroup::os_rng()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::short_weierstrass::Projective;
    use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
    use ark_ff::{Field, PrimeField};
    use snarkrs_field::bls12_381::{g1, g2, Fr};

    /// Whichever fill this machine runs: a batch in the subgroup passes, and a point with
    /// a component of order prime to `r` is named, as is one off the curve.
    fn case<P: MsmCurve<ScalarField = Fr>>(n: usize) {
        let g = Projective::<P>::generator();
        let pts: Vec<Projective<P>> = (0..n).map(|i| g * Fr::from(3 * i as u64 + 2)).collect();
        let good = Projective::normalize_batch(&pts);
        assert_eq!(check(&good), Ok(()), "n {n}");
        let mut x = P::BaseField::ONE;
        let t = loop {
            if let Some(p) = Affine::<P>::get_point_from_x_unchecked(x, false) {
                let t = p.mul_bigint(Fr::MODULUS).into_affine();
                if !t.is_zero() {
                    break t;
                }
            }
            x += P::BaseField::ONE;
        };
        for at in [0, n / 2, n - 1] {
            let mut bad = good.clone();
            bad[at] = (bad[at] + t).into_affine();
            assert_eq!(check(&bad), Err(SubgroupError::NotInSubgroup(at)), "n {n}");
            bad[at] = Affine::new_unchecked(good[at].x, good[at].y + good[at].y);
            assert_eq!(check(&bad), Err(SubgroupError::NotOnCurve(at)), "n {n}");
        }
    }

    #[test]
    fn accepts_the_subgroup_and_names_the_first_point_outside() {
        assert_eq!(check::<g1::Config>(&[]), Ok(()));
        for n in [1, 2, 9, 300, 5000] {
            case::<g1::Config>(n);
            case::<g2::Config>(n.min(1000));
        }
    }
}
