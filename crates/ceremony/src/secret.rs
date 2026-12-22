//! What a contribution does with its private scalars: every place tau, alpha, beta, delta
//! or `1/delta` meets a point goes through here.
//!
//! The points a contribution multiplies come out of the previous contributor's file, so
//! they are checked first ([`Group::first_unsafe`]): one off the curve or outside the
//! order-r subgroup would hand back its multiple by the secret in a group of smooth
//! order, where that multiple gives the secret away modulo the order, and the ladders'
//! endomorphisms are the scalar multiple only on the subgroup. Such a file is refused
//! before any private scalar touches it; no fallback multiplies it some other way.
//!
//! The products themselves are [`CeremonyCurve::apply_secret_key_g1`] and its siblings:
//! the constant-time ladders for the sections, a batch of one for the key's own points and
//! the header's delta, raw Montgomery products for the scalar powers and for `1/delta`.

use ark_ec::short_weierstrass::Affine;
use ark_ff::Zero;

use snarkrs_msm::KeyScale;

use crate::{CeremonyCurve, CeremonyError, Group};

/// Refuse `points`, which start at point `at` of `what` in section `section` (0 for a file
/// without numbered sections), unless every one is on the curve and in the order-r
/// subgroup.
pub(crate) fn check<C: CeremonyCurve, G: Group<C>>(
    points: &[Affine<G::Config>],
    section: u32,
    what: &str,
    at: usize,
) -> Result<(), CeremonyError> {
    match G::first_unsafe(points) {
        None => Ok(()),
        Some(i) => Err(CeremonyError::malformed(
            section,
            format!(
                "{what}: {} point {} is not in the prime-order subgroup, \
                 so the contribution does not multiply it by its secret",
                G::NAME,
                at + i
            ),
        )),
    }
}

/// `P_i *= first * inc^i` in place for a contribution's private `first` and `inc`, after
/// [`check`] on the points.
pub(crate) fn apply_key<C: CeremonyCurve, G: Group<C>>(
    key: &dyn KeyScale<C>,
    points: &mut [Affine<G::Config>],
    first: C::ScalarField,
    inc: C::ScalarField,
    section: u32,
    what: &str,
    at: usize,
) -> Result<(), CeremonyError> {
    check::<C, G>(points, section, what, at)?;
    Ok(G::apply_secret_key(key, points, first, inc)?)
}

/// `1 / delta` for a contribution's private `delta`, by a fixed chain of products
/// ([`CeremonyCurve::secret_fr_inv`]). As secret as delta itself, and zeroed on drop.
pub(crate) fn invert<C: CeremonyCurve>(
    delta: &C::ScalarField,
) -> Result<zeroize::Zeroizing<C::ScalarField>, CeremonyError> {
    if delta.is_zero() {
        return Err(CeremonyError::BadParams(
            "the contribution key drew zero".into(),
        ));
    }
    Ok(zeroize::Zeroizing::new(C::secret_fr_inv(delta)))
}
