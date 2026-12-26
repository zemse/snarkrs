//! What a gnark file is, and which curve it is on. gnark writes neither into a key, a proof
//! or a witness, so both are read off what a file must hold: the constants of the scalar
//! field in a domain, the one that opens every wire vector, and points that decode, one of
//! them in the prime-order subgroup of G2, which no bytes of another kind or curve do.

use crate::witness::read_inputs;
use crate::{fr_be, GnarkCurve, GnarkError, Reader, DUMP_MARKER, FR_BYTES};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::*;

/// The files of gnark's that snarkrs reads, and one it does not. `Display` names the Go that
/// writes each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    /// [`crate::GnarkProvingKey`]'s.
    ProvingKey,
    /// A proving key `WriteTo` or `WriteRawTo` wrote, which no reader here takes.
    EncodedProvingKey,
    /// [`crate::GnarkVerifyingKey`]'s.
    VerifyingKey,
    /// [`crate::proof::read_proof`]'s.
    Proof,
    /// [`crate::GnarkWitness`]'s: every wire, A.w and B.w.
    Solution,
    /// [`crate::witness::read_inputs`]'s: the inputs alone.
    Witness,
    /// A constraint system, for `snarkrs-gnark-solver` to read.
    R1cs,
}

impl std::fmt::Display for FileKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FileKind::ProvingKey => "gnark proving key dump (pk.WriteDump)",
            FileKind::EncodedProvingKey => "gnark proving key written by pk.WriteTo",
            FileKind::VerifyingKey => "gnark verifying key (vk.WriteTo)",
            FileKind::Proof => "gnark proof (proof.WriteTo)",
            FileKind::Solution => "solved gnark witness (W, A.w and B.w)",
            FileKind::Witness => "gnark witness (witness.WriteTo)",
            FileKind::R1cs => "gnark constraint system (ccs.WriteTo)",
        })
    }
}

/// What [`probe`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Probed {
    pub kind: FileKind,
    /// `None` for the two kinds that do not show it: a witness, whose values are plain
    /// integers, and an R1CS, whose reader finds it (`snarkrs_gnark_solver::r1cs_curve`).
    pub curve: Option<CurveId>,
}

/// What the file at `path` is, `None` where it is nothing gnark writes for BN254 or
/// BLS12-381. It is recognised by its opening bytes and its length; the rest is its reader's
/// to check.
pub fn probe(path: &std::path::Path) -> Result<Option<Probed>, GnarkError> {
    // An empty file cannot be mapped.
    if std::fs::metadata(path)?.len() == 0 {
        return Ok(None);
    }
    Ok(probe_bytes(&crate::map(path)?))
}

/// [`probe`] of a file in memory.
pub fn probe_bytes(data: &[u8]) -> Option<Probed> {
    if is_r1cs(data) {
        return Some(Probed {
            kind: FileKind::R1cs,
            curve: None,
        });
    }
    on_curve::<Bn254>(data)
        .or_else(|| on_curve::<Bls12_381>(data))
        .or_else(|| {
            // Under the larger of the two moduli.
            read_inputs::<Bls12_381>(data).ok().map(|_| Probed {
                kind: FileKind::Witness,
                curve: None,
            })
        })
}

fn on_curve<C: GnarkCurve>(data: &[u8]) -> Option<Probed> {
    let kind = if let Some(dump) = data.strip_prefix(&DUMP_MARKER) {
        if is_solution::<C>(dump) {
            FileKind::Solution
        } else if opens_with_domain::<C>(dump) {
            FileKind::ProvingKey
        } else {
            return None;
        }
    } else if opens_with_domain::<C>(data) {
        FileKind::EncodedProvingKey
    } else if is_vk::<C>(data) {
        FileKind::VerifyingKey
    } else if is_proof::<C>(data) {
        FileKind::Proof
    } else {
        return None;
    };
    Some(Probed {
        kind,
        curve: Some(C::ID),
    })
}

/// `cs.WriteTo`'s first field is the length of what follows its 32-byte header, and the next
/// the gnark version.
fn is_r1cs(data: &[u8]) -> bool {
    let mut r = Reader::new(data, "R1CS");
    let (Ok(total), Ok(0)) = (r.u64_le(), r.u64_le()) else {
        return false;
    };
    data.len() > 32 && total == data.len() as u64 - 32
}

/// Three vectors that end where the file does, the first opening with the constant wire,
/// whose Montgomery limbs are `2^256 mod r` and so the field's own.
fn is_solution<C: Curve>(dump: &[u8]) -> bool {
    let mut r = Reader::new(dump, "witness");
    let (w, aw, bw) = (
        r.dumped_slice(FR_BYTES),
        r.dumped_slice(FR_BYTES),
        r.dumped_slice(FR_BYTES),
    );
    let one: Vec<u8> = (C::ScalarField::ONE.0 .0.iter())
        .flat_map(|limb| limb.to_le_bytes())
        .collect();
    let complete = aw.is_ok() && bw.is_ok() && r.finish().is_ok();
    complete && w.is_ok_and(|w| w.starts_with(&one))
}

/// `Domain.WriteTo`: the size, its inverse in the field, two roots of unity and the field's
/// multiplicative generator.
fn opens_with_domain<C: GnarkCurve>(data: &[u8]) -> bool {
    let mut r = Reader::new(data, "domain");
    let Ok(n) = r.u64_be() else { return false };
    let mut element = || r.take(FR_BYTES).ok().and_then(fr_be::<C>);
    let (inverse, _, _, generator) = (element(), element(), element(), element());
    n.is_power_of_two()
        && inverse.is_some_and(|i| (i * C::ScalarField::from(n)).is_one())
        && generator == Some(C::ScalarField::from(C::FR_MULTIPLICATIVE_GEN))
}

fn is_vk<C: GnarkCurve>(data: &[u8]) -> bool {
    let mut r = Reader::new(data, "verifying key");
    r.g1::<C>("G1.Alpha").is_ok_and(|p| !p.is_zero())
        && r.g1::<C>("G1.Beta").is_ok()
        && r.g2::<C>("G2.Beta").is_ok_and(|p| !p.is_zero())
        && r.g2::<C>("G2.Gamma").is_ok()
}

/// One with commitments too, for its reader to refuse as that.
fn is_proof<C: GnarkCurve>(data: &[u8]) -> bool {
    let mut r = Reader::new(data, "proof");
    r.g1::<C>("Ar").is_ok()
        && r.g2::<C>("Bs").is_ok_and(|p| !p.is_zero())
        && r.g1::<C>("Krs").is_ok()
        && r.u32_be().is_ok()
}
