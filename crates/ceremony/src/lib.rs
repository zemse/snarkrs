//! The snarkjs ceremony, byte for byte: `powersoftau` (phase 1) and `groth16 setup` plus
//! `zkey contribute` (phase 2), producing files snarkjs 0.7.6 itself accepts.
//!
//! The proving path in `snarkrs-formats` and `snarkrs-groth16` only ever *reads* a finished `.zkey`.
//! This crate is the other half: it writes `.ptau` and `.zkey`, which means it has to
//! reproduce snarkjs' conventions exactly rather than merely understand them. Three of
//! those conventions are not choices we would make, and all three are load-bearing:
//!
//! * **Four encodings of a field element live in these files.** Curve coordinates are
//!   single Montgomery little-endian (`toRprLEM`); zkey section 4 coefficients are
//!   *double* Montgomery (`v*R^2`); r1cs coefficients and the header primes are plain
//!   little-endian; and every point that enters a transcript hash is non-Montgomery
//!   **big-endian**, with the two halves of a G2 coordinate swapped. The first three are
//!   decoded in [`snarkrs_formats::binfile`], which cites the snarkjs line each was read from;
//!   the fourth lives in [`transcript`], deliberately in different functions from the
//!   on-disk codecs in [`write`].
//! * **Two shipped snarkjs bugs are part of the format.** `hashHPoints` forgets to
//!   subtract the chunk offset (`zkey_new.js:511`) and so hashes `domainSize` points
//!   after announcing `domainSize - 1`, reading one G1 point past the end of ptau section
//!   2 when `cirPower == power >= 15`. `readContributions` guards duplicate section 7s
//!   with `sections[7][0].length`, which is `undefined`, so the check never fires
//!   (`powersoftau_utils.js:228`). We reproduce the first, because `csHash` is defined by
//!   the shipped behaviour, and we do not reproduce the second, because it only ever
//!   accepts files it should reject.
//! * **Order is not id order.** A fresh zkey's sections go out `1, 2, 4, 3, 9, 8, 5, 6,
//!   7, 10` (`zkey_new.js:76-168`), and both the file layout and `csHash` depend on it.
//!
//! Every command runs on BN254 and on BLS12-381, generic over [`CeremonyCurve`]: the `_of`
//! functions and `XOf<C>` types take the curve, and the names without the suffix are their
//! BN254 instances, which is what they were before there was a second curve. BN254 keeps
//! its tuned engines; BLS12-381 runs on its own ([`bls`]), over the plain-arkworks
//! reference ([`ark`]). A file's curve is named
//! only by the prime in its header, which `snarkrs_formats::probe` reads for a caller that
//! has to pick the instance.
//!
//! Module map: [`r1cs`] and [`ptau`] read the two inputs, [`write`] is the container
//! writer every output goes through, [`transcript`] is the hash-and-RNG layer shared by
//! both phases, [`accel`] is the CPU side of the two seams a GPU can take over, and
//! [`phase1`], [`prepare`], [`setup`], [`contribute`] and [`vkey`] are the commands.
//! [`challenge`] and [`bellman`] are the two ways to contribute without the `.ptau` or
//! `.zkey` in hand, and [`solidity`] writes the on-chain verifier.
//! [`r1cs_export`], [`wtns_check`] and [`ptau_export`] hold the commands that inspect or
//! reshape a finished file, with [`sym`] for signal names and [`snarkjs_log`] for the
//! logger lines they print.

pub mod accel;
pub mod ark;
pub mod bellman;
pub mod bls;
pub mod challenge;
pub mod contribute;
pub mod curve;
pub mod phase1;
pub mod prepare;
pub mod ptau;
pub mod ptau_export;
pub mod r1cs;
pub mod r1cs_export;
mod secret;
pub mod setup;
pub mod snarkjs_log;
pub mod solidity;
pub mod spill;
pub mod sym;
pub mod transcript;
pub mod vkey;
pub mod write;
pub mod wtns_check;

use ark_ec::short_weierstrass::{Affine, SWCurveConfig};
use snarkrs_field::{BigInteger, Bn254, CurveId, Fq, Fr, PrimeField};
use snarkrs_formats::binfile::{Cursor, G1_BYTES, G2_BYTES};
use snarkrs_formats::ZkeyError;

pub use accel::{CpuGroupFft, CpuKeyScale};
pub use ark::ArkCeremony;
pub use bls::BlsCeremony;
pub use curve::{CeremonyCurve, Group, G1, G2};

use write::BinFileWriter;

/// Bytes per uncompressed G1 point on disk, snarkjs' `sG1`, on BN254. Generic code reads
/// [`CeremonyCurve::SG1`] and its siblings instead.
pub const SG1: usize = G1_BYTES;
/// Bytes per uncompressed G2 point on disk, snarkjs' `sG2`.
pub const SG2: usize = G2_BYTES;
/// Bytes per compressed G1 point, snarkjs' `scG1`. Only phase 1's response hash and the
/// response file use it; nothing on disk in a `.ptau` body is compressed.
pub const SCG1: usize = 32;
/// Bytes per compressed G2 point, snarkjs' `scG2`.
pub const SCG2: usize = 64;
/// `n8` for BN254: one field element is 32 bytes in every encoding.
pub const N8: usize = 32;

/// snarkjs' groth16 protocol id, zkey section 1 (`zkey_constants.js:3`).
pub const PROTOCOL_GROTH16: u32 = 1;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CeremonyError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Everything the shared container reader already reports: bad magic, a version past
    /// the supported one, a missing or duplicated section, a short section body.
    #[error(transparent)]
    Zkey(#[from] snarkrs_formats::ZkeyError),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// A backend the caller selected could not do the work. Never a numeric failure: see
    /// [`snarkrs_msm::AccelError`].
    #[error(transparent)]
    Accel(#[from] snarkrs_msm::AccelError),
    /// `section: 0` means the value did not come from a numbered section.
    #[error("malformed section {section}: {reason}")]
    Malformed { section: u32, reason: String },
    #[error("missing section {0}")]
    MissingSection(u32),
    /// The section chain does not reach the end of the file, or a declared length runs
    /// past it. Only [`ptau::Ptau::open_lenient`] produces this instead of failing.
    #[error("truncated: section {section:?} declares {declared} bytes, {present} present")]
    Truncated {
        section: Option<u32>,
        declared: u64,
        present: u64,
    },
    /// A `.ptau`, `.zkey` or `.r1cs` header names a prime that is neither BN254's nor
    /// BLS12-381's.
    #[error("unsupported curve: the header's prime is neither BN254's nor BLS12-381's")]
    UnsupportedCurve,
    /// The file is on a curve, just not the one the command was run for.
    #[error("the file is on {found}, expected {expected}")]
    WrongCurve { expected: CurveId, found: CurveId },
    #[error("unsupported protocol id {0} (only groth16 = 1)")]
    UnsupportedProtocol(u32),
    /// `zkey_new.js:61-64`. Not a warning: the Lagrange block the setup needs does not
    /// exist in a smaller ptau.
    #[error("circuit needs 2^{needed} powers of tau, this file has 2^{have}")]
    PtauTooSmall { needed: u32, have: u32 },
    /// Sections 12 to 15 are absent, so `powersoftau prepare phase2` has not been run
    /// (`zkey_new.js:66-69`).
    #[error("powers of tau is not prepared: run `snarkrs powersoftau prepare phase2` first")]
    NotPrepared,
    /// `powersoftau_contribute.js:37-40`. A truncated ptau (`power != ceremonyPower`) can
    /// still be set up against, but it can never be contributed to again.
    #[error("this file is truncated (power {power}, ceremony power {ceremony_power}) and cannot be contributed to")]
    TruncatedCeremony { power: u32, ceremony_power: u32 },
    /// `Fr` has 2-adicity 28 on BN254 (32 on BLS12-381), so `cirPower` above that has no
    /// domain to evaluate on (`zkey_new.js:195-197`, "Circuit too big for this curve").
    #[error("circuit too big for this curve: 2^{0} exceeds the two-adicity of its scalar field")]
    CircuitTooBig(u32),
    /// A CLI argument snarkjs would have rejected before touching a file: an odd-length
    /// beacon hash, `numIterationsExp` outside `10..=63`, an over-long contributor name.
    #[error("{0}")]
    BadParams(String),
    /// A check inside `ptau verify` or `zkey verify` failed. The string names the check,
    /// not the fix, in the shape snarkjs prints.
    #[error("verification failed: {0}")]
    Verification(String),
    /// `wtns check` on a witness whose header names another field than the circuit's. The
    /// text is snarkjs' own (`wtns_check.js:46-48`), proving key and all.
    #[error("Curve of the witness does not match the curve of the proving key")]
    WitnessCurveMismatch,
}

impl CeremonyError {
    /// Shorthand for the `Malformed` arm, which every reader in this crate raises.
    pub fn malformed(section: u32, reason: impl Into<String>) -> Self {
        Self::Malformed {
            section,
            reason: reason.into(),
        }
    }
}

/// What produced a contribution record. The u32 written to disk, in both phase 1
/// (`powersoftau_utils.js:174`) and phase 2 (`zkey_utils.js:474`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ContributionKind {
    /// Entropy from the contributor, `type = 0`.
    Contribute,
    /// A public beacon, `type = 1`, and the only reproducible half of a ceremony.
    Beacon,
}

impl ContributionKind {
    pub fn from_u32(v: u32) -> Result<Self, CeremonyError> {
        match v {
            0 => Ok(Self::Contribute),
            1 => Ok(Self::Beacon),
            _ => Err(CeremonyError::malformed(
                0,
                format!("contribution type {v}"),
            )),
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::Contribute => 0,
            Self::Beacon => 1,
        }
    }
}

/// The TLV blob tailing every contribution record. Byte-identical in phase 1
/// (`powersoftau_utils.js:186-206`, `:258-279`) and phase 2 (`zkey_utils.js:459-486`,
/// `:512-525`), which is why it lives here rather than twice.
///
/// Types must be **strictly ascending** on read, so the writer emits 1, then 2, then 3,
/// and an unrecognised type is a hard error rather than something to skip over.
#[derive(Clone, Default, Debug)]
pub struct ContributionParams {
    /// Type 1. snarkjs truncates to the first 64 UTF-16 code units and *then* encodes, so
    /// a name of 64 emoji produces more than 64 bytes; the real cap is the `u8` length
    /// field it is written into.
    pub name: Option<String>,
    /// Type 2, beacon only.
    pub num_iterations_exp: Option<u8>,
    /// Type 3, beacon only. Raw bytes, not the hex the CLI takes.
    pub beacon_hash: Option<Vec<u8>>,
}

impl ContributionParams {
    /// Parse the blob. `data` must be exactly `paramLength` bytes: a run that stops short
    /// of the end is "Parameters do not match", the same rejection snarkjs makes.
    pub fn decode(data: &[u8]) -> Result<Self, CeremonyError> {
        let mut out = Self::default();
        let mut pos = 0usize;
        let mut last_type = 0u8;
        // A `u8` length always follows types 1 and 3, so every read below is bounds
        // checked against `data` rather than trusted.
        let byte = |pos: usize| -> Result<u8, CeremonyError> {
            data.get(pos)
                .copied()
                .ok_or_else(|| CeremonyError::BadParams("parameters end mid-field".into()))
        };
        while pos < data.len() {
            let ty = byte(pos)?;
            pos += 1;
            if ty <= last_type {
                return Err(CeremonyError::BadParams(
                    "parameters in the contribution must be sorted".into(),
                ));
            }
            last_type = ty;
            match ty {
                1 => {
                    let len = byte(pos)? as usize;
                    pos += 1;
                    let raw = data
                        .get(pos..pos + len)
                        .ok_or_else(|| CeremonyError::BadParams("name runs past end".into()))?;
                    // snarkjs decodes with `TextDecoder`, which substitutes rather than
                    // rejects, so a name with a broken sequence must not fail the parse.
                    out.name = Some(String::from_utf8_lossy(raw).into_owned());
                    pos += len;
                }
                2 => {
                    out.num_iterations_exp = Some(byte(pos)?);
                    pos += 1;
                }
                3 => {
                    let len = byte(pos)? as usize;
                    pos += 1;
                    let raw = data.get(pos..pos + len).ok_or_else(|| {
                        CeremonyError::BadParams("beacon hash runs past end".into())
                    })?;
                    out.beacon_hash = Some(raw.to_vec());
                    pos += len;
                }
                other => {
                    return Err(CeremonyError::BadParams(format!(
                        "parameter type {other} not recognized"
                    )))
                }
            }
        }
        if pos != data.len() {
            return Err(CeremonyError::BadParams("parameters do not match".into()));
        }
        Ok(out)
    }

    /// The blob as written, empty when nothing is set. `paramLength` is its length.
    ///
    /// snarkjs truncates a name to 64 UTF-16 code units and only then encodes it, so a
    /// name of 64 emoji produces more than 255 bytes and silently overflows the `u8`
    /// length field (`zkey_utils.js:514`). We truncate the same way and then refuse the
    /// overflow, because the alternative is a file whose next field starts in the wrong
    /// place.
    pub fn encode(&self) -> Result<Vec<u8>, CeremonyError> {
        let mut out = Vec::new();
        if let Some(name) = &self.name {
            let units: Vec<u16> = name.encode_utf16().take(64).collect();
            let bytes = String::from_utf16_lossy(&units).into_bytes();
            if bytes.len() > u8::MAX as usize {
                return Err(CeremonyError::BadParams(format!(
                    "contributor name encodes to {} bytes, over the 255-byte field",
                    bytes.len()
                )));
            }
            out.push(1);
            out.push(bytes.len() as u8);
            out.extend_from_slice(&bytes);
        }
        if let Some(exp) = self.num_iterations_exp {
            out.push(2);
            out.push(exp);
        }
        if let Some(hash) = &self.beacon_hash {
            if hash.len() > u8::MAX as usize {
                return Err(CeremonyError::BadParams(format!(
                    "beacon hash is {} bytes, over the 255-byte field",
                    hash.len()
                )));
            }
            out.push(3);
            out.push(hash.len() as u8);
            out.extend_from_slice(hash);
        }
        Ok(out)
    }
}

/// zkey section 2, the groth16 header.
///
/// [`Groth16HeaderOf`] on BN254.
pub type Groth16Header = Groth16HeaderOf<Bn254>;

/// Point order is `alpha1, beta1, beta2, gamma2, delta1, delta2`. The comment block at
/// `zkey_utils.js:24-37` lists `alpha1, beta1, delta1, beta2, gamma2, delta2` and is
/// simply wrong; both writers (`zkey_new.js:102-129`, `zkey_utils.js:82-87`) and the
/// reader (`zkey_utils.js:249-254`) agree with the order here.
///
/// In a freshly generated zkey `gamma_g2`, `delta_g1` and `delta_g2` are the plain
/// generators: setup performs no division, and `zkey contribute` is what later scales
/// them (`zkey_contribute.js:63-64`).
#[derive(Clone, Debug)]
pub struct Groth16HeaderOf<C: CeremonyCurve> {
    pub n_vars: u32,
    /// `nOutputs + nPubInputs`, so the constant ONE signal is excluded.
    pub n_public: u32,
    pub domain_size: u32,
    pub alpha_g1: C::G1Affine,
    pub beta_g1: C::G1Affine,
    pub beta_g2: C::G2Affine,
    pub gamma_g2: C::G2Affine,
    pub delta_g1: C::G1Affine,
    pub delta_g2: C::G2Affine,
}

impl Groth16HeaderOf<Bn254> {
    /// Bytes of section 2 on BN254: `4 + 32 + 4 + 32 + 12` of scalars, then `3*sG1 +
    /// 3*sG2` of points.
    pub const BYTES: usize = 84 + 3 * SG1 + 3 * SG2;
}

impl<C: CeremonyCurve> Groth16HeaderOf<C> {
    /// Bytes of section 2 on `C`: [`Groth16Header::BYTES`] with `C`'s widths.
    pub fn bytes() -> usize {
        12 + C::N8Q + C::N8R + 12 + 3 * C::SG1 + 3 * C::SG2
    }

    /// Parse section 2, rejecting a `q` or `r` that is not `C`'s.
    pub fn read(section: &[u8]) -> Result<Self, CeremonyError> {
        let mut cur = Cursor::new(section, 2);
        check_modulus_of::<C>(&mut cur, &C::ID.q_le())?;
        check_modulus_of::<C>(&mut cur, &C::ID.r_le())?;
        let n_vars = cur.u32()?;
        let n_public = cur.u32()?;
        let domain_size = cur.u32()?;
        // The three counts are the only header fields anything computes with, and both
        // expressions `zkey verify` builds from them underflow on a hostile file:
        // `SG1 * (n_vars - n_public - 1)` for the L section length, and
        // `coeffs[domain_size - 1] = 0` in the H check. Debug panics on the subtraction and
        // release wraps to `usize::MAX` and panics on the index, so a verifier - the one
        // component that owes its caller an `Err` on hostile input - aborts in both
        // profiles. Checked here so every reader of section 2 gets it, `vkey`'s
        // `n_public + 1` included.
        let n_ic = n_public.checked_add(1).ok_or_else(|| {
            CeremonyError::malformed(2, format!("n_public {n_public} is impossibly large"))
        })?;
        if n_vars < n_ic {
            return Err(CeremonyError::malformed(
                2,
                format!("n_vars {n_vars} does not cover 1 + n_public {n_public}"),
            ));
        }
        // `zkey_new.js:199` only ever writes `1 << cirPower`, and the H check evaluates on
        // a domain of exactly this size. Zero is not a power of two, so it is this test.
        if !domain_size.is_power_of_two() {
            return Err(CeremonyError::malformed(
                2,
                format!("domain size {domain_size} is not a power of two"),
            ));
        }
        let g1 = |cur: &mut Cursor| -> Result<C::G1Affine, CeremonyError> {
            Ok(snarkrs_formats::binfile::g1_of::<C>(cur.take(C::SG1)?)?)
        };
        let g2 = |cur: &mut Cursor| -> Result<C::G2Affine, CeremonyError> {
            Ok(snarkrs_formats::binfile::g2_of::<C>(cur.take(C::SG2)?)?)
        };
        let alpha_g1 = g1(&mut cur)?;
        let beta_g1 = g1(&mut cur)?;
        let beta_g2 = g2(&mut cur)?;
        let gamma_g2 = g2(&mut cur)?;
        let delta_g1 = g1(&mut cur)?;
        let delta_g2 = g2(&mut cur)?;
        for (p, what) in [
            (&alpha_g1, "alpha_g1"),
            (&beta_g1, "beta_g1"),
            (&delta_g1, "delta_g1"),
        ] {
            check_g1(p, 2, what)?;
        }
        for (p, what) in [
            (&beta_g2, "beta_g2"),
            (&gamma_g2, "gamma_g2"),
            (&delta_g2, "delta_g2"),
        ] {
            check_g2(p, 2, what)?;
        }
        if cur.remaining() != 0 {
            return Err(CeremonyError::malformed(
                2,
                format!("{} bytes left after the header", cur.remaining()),
            ));
        }
        Ok(Self {
            n_vars,
            n_public,
            domain_size,
            alpha_g1,
            beta_g1,
            beta_g2,
            gamma_g2,
            delta_g1,
            delta_g2,
        })
    }

    /// Refuse a key with `gamma_g2 == delta_g2`, which is what a key with no phase-2
    /// contribution looks like, before a verifier is exported from it. Reading such a header
    /// is fine: setup writes one and `zkey contribute` reads it.
    pub fn check_blinded(&self) -> Result<(), CeremonyError> {
        if self.gamma_g2 == self.delta_g2 {
            return Err(snarkrs_formats::unblinded_export_error().into());
        }
        Ok(())
    }

    /// Write section 2 into an already-started section.
    pub fn write(&self, w: &mut BinFileWriter) -> Result<(), CeremonyError> {
        w.write_prime(&C::ID.q_le())?;
        w.write_prime(&C::ID.r_le())?;
        w.write_u32(self.n_vars)?;
        w.write_u32(self.n_public)?;
        w.write_u32(self.domain_size)?;
        w.write_g1_of::<C>(&self.alpha_g1)?;
        w.write_g1_of::<C>(&self.beta_g1)?;
        w.write_g2_of::<C>(&self.beta_g2)?;
        w.write_g2_of::<C>(&self.gamma_g2)?;
        w.write_g1_of::<C>(&self.delta_g1)?;
        w.write_g2_of::<C>(&self.delta_g2)
    }
}

/// Reject a point that is not on the curve or lies outside the prime-order subgroup.
///
/// Every `same_ratio` in both phases hands the pairing points that came off
/// disk through `new_unchecked`, and arkworks documents arithmetic on one of those as
/// meaningless rather than merely slow, so what `verify` reports about such a file is not
/// a statement about any curve point. snarkjs checks neither, but the sets this is applied
/// to are the O(1) ones - a header's six points, a contribution record's four or five, a
/// phase-1 pubkey's nine - so the cost is invisible and no file snarkjs would accept is
/// refused.
///
/// The identity passes both tests in arkworks, which is what keeps snarkjs' all-zero
/// encoding of infinity readable here. Whether infinity is *allowed* at a given position
/// is a separate question, and `same_ratio` already answers it for the ones that matter.
///
/// On BLS12-381 G1 has a cofactor too, so there the subgroup half does work in both groups.
pub(crate) fn check_g1<P: SWCurveConfig>(
    p: &Affine<P>,
    section: u32,
    what: &str,
) -> Result<(), CeremonyError> {
    if !p.is_on_curve() || !p.is_in_correct_subgroup_assuming_on_curve() {
        return Err(CeremonyError::malformed(
            section,
            format!("{what} is not a valid G1 point"),
        ));
    }
    Ok(())
}

/// [`check_g1`] for G2, where the subgroup half is the one that does work: `E'(Fq2)` has a
/// cofactor, so an off-subgroup point is representable in a way a BN254 G1 one is not.
pub(crate) fn check_g2<P: SWCurveConfig>(
    p: &Affine<P>,
    section: u32,
    what: &str,
) -> Result<(), CeremonyError> {
    if !p.is_on_curve() || !p.is_in_correct_subgroup_assuming_on_curve() {
        return Err(CeremonyError::malformed(
            section,
            format!("{what} is not a valid G2 point"),
        ));
    }
    Ok(())
}

/// `u32 n8` then the modulus as a plain little-endian integer, the shape both the ptau
/// header (`powersoftau_utils.js:35-39`) and the zkey header (`zkey_new.js:85-90`) use.
/// Rejects anything that is not the expected prime, since the curve is identified only by
/// this field: there is no curve-name anywhere in either format.
pub fn check_modulus(cur: &mut Cursor, expected_le: &[u8]) -> Result<(), CeremonyError> {
    let n8 = cur.u32()? as usize;
    if n8 != expected_le.len() || cur.take(n8)? != expected_le {
        return Err(CeremonyError::UnsupportedCurve);
    }
    Ok(())
}

/// [`check_modulus`] for a file that has to be on `C`, which names the curve it is on when
/// that is the other one.
pub fn check_modulus_of<C: CeremonyCurve>(
    cur: &mut Cursor,
    expected_le: &[u8],
) -> Result<(), CeremonyError> {
    let n8 = cur.u32()? as usize;
    let prime = cur.take(n8)?;
    if prime == expected_le {
        return Ok(());
    }
    let found = CurveId::ALL
        .into_iter()
        .find(|id| prime == id.q_le() || prime == id.r_le());
    Err(match found {
        Some(found) if found != C::ID => CeremonyError::WrongCurve {
            expected: C::ID,
            found,
        },
        _ => CeremonyError::UnsupportedCurve,
    })
}

/// BN254's base field modulus, plain little-endian, as both headers store it.
/// `C::ID.q_le()` on any curve.
pub fn q_le() -> [u8; N8] {
    let mut out = [0u8; N8];
    out.copy_from_slice(&Fq::MODULUS.to_bytes_le());
    out
}

/// BN254's scalar field modulus, plain little-endian.
pub fn r_le() -> [u8; N8] {
    let mut out = [0u8; N8];
    out.copy_from_slice(&Fr::MODULUS.to_bytes_le());
    out
}

/// `misc.js:53-56`: a floor-log2 that returns 0 for 0, which is what makes
/// [`setup::circuit_power`] behave the way `zkey_new.js:59` does.
pub fn floor_log2(n: u64) -> u32 {
    if n == 0 {
        0
    } else {
        63 - n.leading_zeros()
    }
}

/// Re-exported so the ceremony's own error type can absorb a container failure without
/// every module importing `snarkrs_formats` for the one name.
pub type ContainerError = ZkeyError;
