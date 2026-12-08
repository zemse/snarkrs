//! The three seams of BLS12-381's ceremony, beside BN254's [`crate::KeyScale`],
//! [`crate::GroupFft`] and [`crate::MsmBackend`].
//!
//! Separate traits rather than those ones made generic: BN254's are cut over its raw XYZZ
//! limbs and its `dyn` shapes are what its Metal and CUDA engines implement, unchanged.
//! These take ark's BLS12-381 points, which the BLS raw layer converts for free, and are
//! cut where a device wants them:
//!
//! - [`BlsKeyScale`]: `P_i *= first * inc^i`, every contribute and beacon.
//! - [`BlsGroupFft`]: one whole block of `G.lagrangeEvaluations`, `prepare phase2` and
//!   `convert`; the blocks below [`BlsGroupFft::min_block`] stay with the caller.
//! - [`BlsMsm`]: the multiexp of `ptau verify`, `zkey verify` and setup's large slots, and
//!   [`BlsMsm::mul_sums_g1`], setup's millions of small ones: N terms in, one sum per slot
//!   out, which on BLS12-381 is most of `groth16 setup`.
//!
//! Every engine may assume what the CPU's GLV arithmetic assumes: each finite input point is
//! in the prime-order subgroup, or (for a multiexp) every scalar is below `lambda`, so the
//! endomorphism image never enters. `snarkrs-ceremony` checks the input before it calls an
//! engine, and takes arkworks' literal arithmetic for anything that fails, so every engine
//! writes the bytes the CPU does.

use snarkrs_field::bls12_381::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};

use crate::AccelError;

/// `batchApplyKey`: replace `P_i` by `P_i * (first * inc^i)` in place, affine out.
pub trait BlsKeyScale: Send + Sync {
    fn name(&self) -> &'static str;
    fn apply_key_g1(&self, points: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError>;
    fn apply_key_g2(&self, points: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError>;
}

/// `G.lagrangeEvaluations` of one block: `a_j = (1/n) sum_k P_k w^(-jk)` over snarkjs' `n`-th
/// root, natural order in and out, affine. `points.len()` is a power of two.
pub trait BlsGroupFft: Send + Sync {
    fn name(&self) -> &'static str;

    /// The smallest block worth this engine; the caller transforms shorter ones itself.
    /// Default 1, everything.
    fn min_block(&self) -> usize {
        1
    }

    fn lagrange_g1(&self, points: &[G1Affine]) -> Result<Vec<G1Affine>, AccelError>;
    fn lagrange_g2(&self, points: &[G2Affine]) -> Result<Vec<G2Affine>, AccelError>;
}

/// The multiexps and setup's slot sums.
pub trait BlsMsm: Send + Sync {
    fn name(&self) -> &'static str;
    fn msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> Result<G1Projective, AccelError>;
    fn msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> Result<G2Projective, AccelError>;

    /// `out[i] = sum_t scalars[t] * points[t]` over `t` in `ends[i - 1]..ends[i]` (from 0
    /// for `i = 0`), affine: `ends` is nondecreasing and ends at `points.len()`, and an
    /// empty range is the identity.
    fn mul_sums_g1(
        &self,
        points: &[G1Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G1Affine>, AccelError>;
    fn mul_sums_g2(
        &self,
        points: &[G2Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G2Affine>, AccelError>;

    /// Terms a [`Self::mul_sums_g1`] call wants at least: setup gathers this many before
    /// it calls. Default 0, which leaves the gathering's own task size to decide; a device
    /// wants a real number, its per-call round trip.
    fn batch_terms(&self) -> usize {
        0
    }
}

/// The `ends` contract of [`BlsMsm::mul_sums_g1`], for implementations: `Shape` when it
/// does not hold.
pub fn check_ends(op: &'static str, terms: usize, ends: &[usize]) -> Result<(), AccelError> {
    if ends.windows(2).any(|w| w[0] > w[1]) || ends.last().map_or(0, |&e| e) != terms {
        return Err(AccelError::Shape {
            op,
            reason: format!("ends must rise to the term count {terms}"),
        });
    }
    Ok(())
}
