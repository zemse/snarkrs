//! gnark's proof and public-input files, the interchange with gnark's own verifier.
//!
//! A proof is `Proof.WriteRawTo` (backend/groth16/{bn254,bls12-381}/marshal.go): raw
//! encoder points `Ar`, `Bs`, `Krs`, then `Commitments` as a `u32` BE count and points, then
//! `CommitmentPok`. Without commitments that is a zero count and a raw infinity
//! `CommitmentPok`: 324 bytes on BN254, where infinity is all zero, and 484 on BLS12-381,
//! where it is flagged. snarkrs' `(A, B, C)` is gnark's `(Ar, Bs, Krs)`. Public inputs are
//! 32 bytes each on both curves, big-endian and canonical, `fr.Element.Bytes()`, the
//! constant wire left out.

use crate::{
    g1_uncompressed, g2_uncompressed, raw_g1_of, raw_g2_of, GnarkCurve, GnarkError, Reader,
    G1_UNCOMPRESSED, G2_UNCOMPRESSED,
};
use snarkrs_field::*;
use snarkrs_groth16::{Proof, ProofOf};

/// Bytes of a BN254 `WriteRawTo` proof without commitments. [`proof_bytes`] on any curve.
pub const PROOF_BYTES: usize = 2 * G1_UNCOMPRESSED + G2_UNCOMPRESSED + 4 + G1_UNCOMPRESSED;

/// Bytes of a `WriteRawTo` proof on `C` without commitments.
pub const fn proof_bytes<C: GnarkCurve>() -> usize {
    3 * g1_uncompressed::<C>() + g2_uncompressed::<C>() + 4
}

/// `proof` as gnark's `Proof.WriteRawTo` writes it on its curve, which gnark's `ReadFrom`
/// reads.
pub fn write_proof<C: GnarkCurve>(proof: &ProofOf<C>) -> Vec<u8> {
    let mut out = Vec::with_capacity(proof_bytes::<C>());
    out.extend_from_slice(&raw_g1_of::<C>(&proof.a));
    out.extend_from_slice(&raw_g2_of::<C>(&proof.b));
    out.extend_from_slice(&raw_g1_of::<C>(&proof.c));
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&raw_g1_of::<C>(&C::G1Affine::identity()));
    out
}

/// [`read_proof_of`] on BN254.
pub fn read_proof(data: &[u8]) -> Result<Proof, GnarkError> {
    read_proof_of::<Bn254>(data)
}

/// A gnark proof on `C`, raw or compressed. Refused if it carries commitments. The points
/// are checked on the curve and as gnark's decoder checks them (B in the subgroup, and on
/// BLS12-381 A and C too); `snarkrs_groth16::verify` checks the rest.
pub fn read_proof_of<C: GnarkCurve>(data: &[u8]) -> Result<ProofOf<C>, GnarkError> {
    let mut r = Reader::new(data, "proof");
    let a = r.g1::<C>("Ar")?;
    let b = r.g2::<C>("Bs")?;
    let c = r.g1::<C>("Krs")?;
    let commitments = r.u32_be()?;
    if commitments != 0 {
        return Err(GnarkError::Commitments {
            part: "proof",
            count: commitments.into(),
        });
    }
    if !r.g1::<C>("CommitmentPok")?.infinity {
        return Err(r.bad("CommitmentPok is not infinity on a proof with no commitments".into()));
    }
    r.finish()?;
    Ok(ProofOf { a, b, c })
}

/// Public inputs as 32-byte big-endian canonical scalars, the layout the harness in
/// `test-support/gnark` reads.
pub fn write_public<F: PrimeField>(public: &[F]) -> Vec<u8> {
    public
        .iter()
        .flat_map(|x| x.into_bigint().to_bytes_be())
        .collect()
}

/// [`read_public_of`] on BN254.
pub fn read_public(data: &[u8]) -> Result<Vec<Fr>, GnarkError> {
    read_public_of::<Bn254>(data)
}

/// [`write_public`]'s layout back on `C`, each scalar refused at or above the modulus.
pub fn read_public_of<C: Curve>(data: &[u8]) -> Result<Vec<C::ScalarField>, GnarkError> {
    if !data.len().is_multiple_of(32) {
        return Err(GnarkError::Malformed {
            part: "public inputs",
            reason: format!("{} bytes is not a whole number of scalars", data.len()),
        });
    }
    data.chunks(32)
        .enumerate()
        .map(|(i, b)| {
            crate::fr_be::<C>(b).ok_or_else(|| GnarkError::Malformed {
                part: "public inputs",
                reason: format!("input {i} is not below the scalar modulus"),
            })
        })
        .collect()
}
