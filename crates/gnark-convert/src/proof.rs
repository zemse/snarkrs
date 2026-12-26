//! Proofs, public inputs and verifying keys between gnark's binary forms and snarkjs' JSON.
//!
//! snarkrs' `(A, B, C)` is snarkjs' `(pi_a, pi_b, pi_c)` and gnark's `(Ar, Bs, Krs)`, and
//! snarkjs' IC is gnark's `G1.K`, so every conversion here is an encoding. The readers are
//! [`snarkrs_gnark`]'s and [`snarkrs_groth16::json`]'s, which take both of gnark's forms and
//! check every point; this module adds the writers neither has.
//!
//! gnark's compressed form ([`snarkrs_gnark::compressed_g1`],
//! [`snarkrs_gnark::compressed_g2`]) is the big-endian `X`, for G2 `A1` before `A0`, with
//! the top two bits of the first byte `10` when `Y` is the lexicographically smaller root and
//! `11` when it is the larger, and `01` and nothing else for infinity. `VerifyingKey.WriteTo` and `Proof.WriteTo` write it, `WriteRawTo`
//! the raw form, and `ReadFrom` takes either. On BLS12-381 the flags are three bits and
//! the coordinates 48 bytes ([`snarkrs_gnark::GnarkCurve`]); the writers here that take a
//! key or a proof are generic and write its curve's form.
//!
//! A snarkjs `verification_key.json` has no `vk_beta_1` or `vk_delta_1`, which gnark's key
//! carries for compatibility and its verifier never reads. [`gnark_vk_from_snarkjs`] fills
//! them from the zkey when there is one, and with the point at infinity when there is not:
//! gnark's `ReadFrom` and `groth16.Verify` take such a key, and
//! [`snarkrs_gnark::GnarkVerifyingKey::read`] refuses it, as it refuses any header point at
//! infinity.

use crate::ConvertError;
use snarkrs_field::*;
use snarkrs_formats::VerifyingKey;
use snarkrs_gnark::proof::proof_bytes;
use snarkrs_gnark::{compressed_g1, compressed_g2, raw_g1, raw_g2, GnarkCurve, GnarkVerifyingKey};
use snarkrs_groth16::Proof;

/// Bytes of a `WriteTo` proof on `C` without commitments: three compressed points, a zero
/// count and a compressed-infinity `CommitmentPok`.
pub const fn compressed_proof_bytes<C: GnarkCurve>() -> usize {
    5 * C::FP_BYTES + 4
}

/// One encoder point of each group, raw or compressed.
fn put_g1<C: GnarkCurve>(out: &mut Vec<u8>, p: &C::G1Affine, compressed: bool) {
    if compressed {
        out.extend_from_slice(&compressed_g1::<C>(p));
    } else {
        out.extend_from_slice(&raw_g1::<C>(p));
    }
}

fn put_g2<C: GnarkCurve>(out: &mut Vec<u8>, p: &C::G2Affine, compressed: bool) {
    if compressed {
        out.extend_from_slice(&compressed_g2::<C>(p));
    } else {
        out.extend_from_slice(&raw_g2::<C>(p));
    }
}

/// `proof` as gnark's `Proof.WriteTo` (`compressed`) or `WriteRawTo` writes it on its curve.
pub fn gnark_proof<C: GnarkCurve>(proof: &Proof<C>, compressed: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(if compressed {
        compressed_proof_bytes::<C>()
    } else {
        proof_bytes::<C>()
    });
    put_g1::<C>(&mut out, &proof.a, compressed);
    put_g2::<C>(&mut out, &proof.b, compressed);
    put_g1::<C>(&mut out, &proof.c, compressed);
    out.extend_from_slice(&0u32.to_be_bytes());
    put_g1::<C>(&mut out, &C::G1Affine::identity(), compressed);
    out
}

/// `vk` as gnark's `VerifyingKey.WriteTo` (`compressed`) or `WriteRawTo` writes it, with no
/// commitments: the six points, `G1.K` as a `u32` BE count and its points, then an empty
/// `PublicAndCommitmentCommitted` and a zero commitment-key count, a `u32` BE each.
pub fn gnark_vk<C: GnarkCurve>(vk: &GnarkVerifyingKey<C>, compressed: bool) -> Vec<u8> {
    let mut out = Vec::new();
    put_g1::<C>(&mut out, &vk.alpha_g1, compressed);
    put_g1::<C>(&mut out, &vk.beta_g1, compressed);
    put_g2::<C>(&mut out, &vk.beta_g2, compressed);
    put_g2::<C>(&mut out, &vk.gamma_g2, compressed);
    put_g1::<C>(&mut out, &vk.delta_g1, compressed);
    put_g2::<C>(&mut out, &vk.delta_g2, compressed);
    out.extend_from_slice(&(vk.k.len() as u32).to_be_bytes());
    for p in &vk.k {
        put_g1::<C>(&mut out, p, compressed);
    }
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out
}

/// A snarkjs verifying key as gnark's, `beta_g1` and `delta_g1` from the zkey's header when
/// the caller has it and the point at infinity when not. See the module docs.
pub fn gnark_vk_from_snarkjs<C: GnarkCurve>(
    vk: &VerifyingKey<C>,
    beta_g1: Option<C::G1Affine>,
    delta_g1: Option<C::G1Affine>,
) -> GnarkVerifyingKey<C> {
    GnarkVerifyingKey {
        alpha_g1: vk.alpha_g1,
        beta_g1: beta_g1.unwrap_or_else(C::G1Affine::identity),
        beta_g2: vk.beta_g2,
        gamma_g2: vk.gamma_g2,
        delta_g1: delta_g1.unwrap_or_else(C::G1Affine::identity),
        delta_g2: vk.delta_g2,
        k: vk.ic.clone(),
    }
}

/// gnark's verifying key as snarkjs' `verification_key.json`, byte for byte what `snarkjs
/// zkey export verificationkey` writes for a zkey holding the same key, on any curve,
/// `curve` named as snarkjs names it.
pub fn snarkjs_vk<C: GnarkCurve>(vk: &GnarkVerifyingKey<C>) -> String {
    snarkrs_ceremony::vkey::verification_key_text(&vk.to_verifying_key())
}

/// Public inputs as gnark's `witness.MarshalBinary` writes a public witness: `u32` BE
/// public and secret counts (the secret one zero), then the vector as a `u32` BE length and
/// 32-byte big-endian canonical scalars. The constant wire is not in it.
pub fn gnark_public_witness<F: PrimeField>(public: &[F]) -> Vec<u8> {
    let n = public.len() as u32;
    let mut out = Vec::with_capacity(12 + 32 * public.len());
    out.extend_from_slice(&n.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&n.to_be_bytes());
    out.extend_from_slice(&snarkrs_gnark::proof::write_public(public));
    out
}

/// [`gnark_public_witness`]'s layout back, refused unless it is a public witness of exactly
/// the length it claims, every scalar below the modulus.
pub fn read_gnark_public_witness<C: Curve>(
    data: &[u8],
) -> Result<Vec<C::ScalarField>, ConvertError> {
    let bad = |reason: String| crate::mismatch("public witness", reason);
    if data.len() < 12 {
        return Err(bad(format!(
            "{} bytes is shorter than the header",
            data.len()
        )));
    }
    let word = |i: usize| u32::from_be_bytes(data[4 * i..4 * i + 4].try_into().expect("4 bytes"));
    let (n_public, n_secret, len) = (word(0), word(1), word(2));
    if n_secret != 0 || len != n_public {
        return Err(bad(format!(
            "{n_public} public and {n_secret} secret values in a vector of {len}; a public \
             witness has no secret ones"
        )));
    }
    if (data.len() - 12) as u64 != u64::from(len) * 32 {
        return Err(bad(format!(
            "{len} values do not fill the {} bytes after the header",
            data.len() - 12
        )));
    }
    Ok(snarkrs_gnark::proof::read_public::<C>(&data[12..])?)
}

/// Public inputs from either layout: [`gnark_public_witness`]'s, or bare 32-byte scalars as
/// [`snarkrs_gnark::proof::write_public`] writes them. The first has a 12-byte header, so it
/// is never whole scalars.
pub fn read_public_inputs<C: Curve>(data: &[u8]) -> Result<Vec<C::ScalarField>, ConvertError> {
    if data.len() % 32 == 12 {
        read_gnark_public_witness::<C>(data)
    } else {
        Ok(snarkrs_gnark::proof::read_public::<C>(data)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::AdditiveGroup;
    use snarkrs_gnark::{encoded_g1, encoded_g2};

    /// Every flag a compressed point can carry, decoded back by snarkrs-gnark's reader,
    /// which the toy fixture holds to gnark's own bytes.
    #[test]
    fn compressed_points_decode_to_themselves() {
        let (g1c, g2c) = (compressed_g1::<Bn254>, compressed_g2::<Bn254>);
        let mut g1 = G1Projective::from(G1Affine::generator());
        let mut g2 = G2Projective::from(G2Affine::generator());
        let (mut large, mut small) = (0, 0);
        for _ in 0..64 {
            let (p, q) = (g1.into_affine(), g2.into_affine());
            assert_eq!(encoded_g1::<Bn254>(&g1c(&p)).unwrap(), p);
            assert_eq!(encoded_g1::<Bn254>(&g1c(&-p)).unwrap(), -p);
            assert_eq!(encoded_g2::<Bn254>(&g2c(&q)).unwrap(), q);
            assert_eq!(encoded_g2::<Bn254>(&g2c(&-q)).unwrap(), -q);
            if g1c(&p)[0] >> 6 == 0b11 {
                large += 1;
            } else {
                small += 1;
            }
            g1 = g1.double() + G1Affine::generator();
            g2 = g2.double() + G2Affine::generator();
        }
        assert!(large > 0 && small > 0);
        assert_eq!(
            encoded_g1::<Bn254>(&g1c(&G1Affine::identity())).unwrap(),
            G1Affine::identity()
        );
        assert_eq!(
            encoded_g2::<Bn254>(&g2c(&G2Affine::identity())).unwrap(),
            G2Affine::identity()
        );
    }

    #[test]
    fn public_witness_round_trips_and_refuses_a_bad_header() {
        let public = [Fr::from(5u64), -Fr::from(1u64)];
        let bytes = gnark_public_witness(&public);
        assert_eq!(read_gnark_public_witness::<Bn254>(&bytes).unwrap(), public);
        assert!(read_gnark_public_witness::<Bn254>(&bytes[..bytes.len() - 1]).is_err());
        let mut secret = bytes.clone();
        secret[7] = 1;
        assert!(read_gnark_public_witness::<Bn254>(&secret).is_err());
    }
}
