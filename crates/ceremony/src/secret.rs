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
//! The key is drawn and used on the threads of [`Custody`] and nowhere else: what is held
//! between two uses is in locked pages ([`Powers`], [`Secret`]), and the files, the hashes
//! and the threads beside a contribution never see it, nor a stack it was on.
//!
//! The products themselves are [`crate::Group::apply_secret_key`] on each group:
//! the constant-time ladders for the sections, a batch of one for the key's own points and
//! the header's delta, raw Montgomery products for the scalar powers and for `1/delta`.

use ark_ec::short_weierstrass::Affine;
use ark_ec::AffineRepr;
use ark_ff::{Field, Zero};
use rayon::prelude::*;
use snarkrs_field::secmem::LockedBox;

use snarkrs_msm::KeyScale;

use crate::memory::Custody;
use crate::transcript::{
    create_delta_key, create_ptau_key, Digest, PtauPubKeys, Secret, Transcript,
};
use crate::{CeremonyCurve, CeremonyError, Group, Seed};

/// Refuse `points`, elements `at..` of `what` in section `section`, if one is the point at
/// infinity: no power of tau is, whatever the contributions, and one that is stays it under
/// any key, so the contribution would vouch for a file that is broken already.
pub(crate) fn check_finite<P: ark_ec::short_weierstrass::SWCurveConfig>(
    points: &[Affine<P>],
    section: u32,
    what: &str,
    at: usize,
) -> Result<(), CeremonyError> {
    match points.par_iter().position_first(|p| p.is_zero()) {
        None => Ok(()),
        Some(i) => Err(CeremonyError::malformed(
            section,
            format!("{what}: point {} is the point at infinity", at + i),
        )),
    }
}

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

/// `P_i *= k` in place for a contribution's private `k`, after [`check`] on the points.
pub(crate) fn apply_key<C: CeremonyCurve, G: Group<C>>(
    custody: &Custody,
    key: &dyn KeyScale<C>,
    points: &mut [Affine<G::Config>],
    k: &Secret<C::ScalarField>,
    section: u32,
    what: &str,
    at: usize,
) -> Result<(), CeremonyError> {
    check::<C, G>(points, section, what, at)?;
    custody.run(|| {
        Ok(G::apply_secret_key(
            key,
            points,
            *k.expose(),
            C::ScalarField::ONE,
        )?)
    })
}

/// The scalars of a phase 1 key as its five sections take them, and how far the one under way
/// has come: in locked pages, and read and written on [`Custody`]'s threads alone.
struct Scalars<F> {
    /// What each section's first point is multiplied by: one, one, alpha, beta, beta.
    first: [F; 5],
    tau: F,
    /// What the next point is.
    t: F,
}

/// A phase 1 key at work, a contributor's or a beacon's.
pub(crate) struct Powers<'a, C: CeremonyCurve> {
    custody: &'a Custody,
    key: &'a dyn KeyScale<C>,
    scalars: LockedBox<Scalars<C::ScalarField>>,
}

impl<'a, C: CeremonyCurve> Powers<'a, C> {
    /// Draw the key from `seed` for the file at `challenge`, and its public half.
    pub fn draw(
        custody: &'a Custody,
        key: &'a dyn KeyScale<C>,
        seed: Seed<'_>,
        challenge: &Digest,
    ) -> Result<(Self, PtauPubKeys<C>), CeremonyError> {
        let (mut scalars, mut public) = (None, None);
        custody.run(|| {
            let drawn = create_ptau_key::<C>(&mut seed.rng()?, challenge);
            let one = C::ScalarField::ONE;
            let (alpha, beta) = (*drawn.alpha.prv_key.expose(), *drawn.beta.prv_key.expose());
            scalars = Some(LockedBox::new(Scalars {
                first: [one, one, alpha, beta, beta],
                tau: *drawn.tau.prv_key.expose(),
                t: one,
            }));
            public = Some(drawn.pubkeys());
            Ok(())
        })?;
        let (scalars, public) = scalars.zip(public).expect("the key was drawn");
        Ok((
            Powers {
                custody,
                key,
                scalars,
            },
            public,
        ))
    }

    /// [`KeyScale::secret_megabytes`] of the engine behind, [`KEY_GROUP`] for a beacon's.
    pub fn megabytes(&self) -> usize {
        match self.custody.is_secret() {
            true => self.key.secret_megabytes().max(1),
            false => crate::phase1::KEY_GROUP,
        }
    }

    /// The next `points` of section `i` of the five, the first of it where `start`, each
    /// multiplied by its power. A contributor's have been through [`check`].
    pub fn scale<G: Group<C>>(
        &mut self,
        i: usize,
        start: bool,
        points: &mut [Affine<G::Config>],
    ) -> Result<(), CeremonyError> {
        let Self {
            custody,
            key,
            scalars,
        } = self;
        custody.run(|| {
            if start {
                scalars.t = scalars.first[i];
            }
            if custody.is_secret() {
                G::apply_secret_key(*key, points, scalars.t, scalars.tau)?;
            } else {
                G::apply_key(*key, points, scalars.t, scalars.tau)?;
            }
            // `t = Fr.mul(t, Fr.exp(inc, n))`, so the next chunk starts where this one ended.
            let _dit = snarkrs_msm::glv::secret::Dit::on();
            let n = points.len() as u64;
            scalars.t = C::secret_fr_mul(&scalars.t, &C::secret_fr_pow(&scalars.tau, n));
            Ok(())
        })
    }
}

/// What a phase 2 key publishes: the record's points and transcript, and the header's two
/// deltas multiplied by it.
pub(crate) struct Delta<C: CeremonyCurve> {
    pub g1_s: C::G1Affine,
    pub g1_sx: C::G1Affine,
    pub g2_spx: C::G2Affine,
    pub transcript: Digest,
    pub delta_g1: C::G1Affine,
    pub delta_g2: C::G2Affine,
}

/// Draw a phase 2 key from `seed` after the transcript `prior`, for a file whose deltas are
/// the two given, which [`check`] has passed: what it publishes, and `1 / delta`, by a fixed
/// chain of products ([`CeremonyCurve::secret_fr_inv`]), which is as secret as delta.
pub(crate) fn draw_delta<C: CeremonyCurve>(
    custody: &Custody,
    seed: Seed<'_>,
    prior: Transcript,
    delta_g1: &C::G1Affine,
    delta_g2: &C::G2Affine,
) -> Result<(Delta<C>, Secret<C::ScalarField>), CeremonyError> {
    let (mut public, mut inverse) = (None, None);
    custody.run(|| {
        let (drawn, transcript) = create_delta_key::<C>(&mut seed.rng()?, prior);
        let delta = drawn.prv_key.expose();
        if delta.is_zero() {
            return Err(CeremonyError::BadParams(
                "the contribution key drew zero".into(),
            ));
        }
        inverse = Some(Secret::new(C::secret_fr_inv(delta)));
        public = Some(Delta {
            g1_s: drawn.g1_s,
            g1_sx: drawn.g1_sx,
            g2_spx: drawn.g2_spx,
            transcript,
            delta_g1: C::secret_mul_g1(delta_g1, delta),
            delta_g2: C::secret_mul_g2(delta_g2, delta),
        });
        Ok(())
    })?;
    Ok(public.zip(inverse).expect("the key was drawn"))
}
