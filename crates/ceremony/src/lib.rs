//! The snarkjs ceremony, byte for byte: `powersoftau` (phase 1) and `groth16 setup` plus
//! `zkey contribute` (phase 2), producing files snarkjs 0.8.1 itself accepts, and 0.7.6.
//!
//! A snarkjs source line cited in this crate is 0.7.6's, unless the text names 0.8.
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
//!   on-disk codecs in [`write`](mod@crate::write).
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
//! Every command runs on BN254 and on BLS12-381, generic over [`CeremonyCurve`]: the
//! functions and types take the curve as a type parameter with no default, so a BN254
//! caller writes `::<Bn254>`. BN254 keeps its tuned engines; BLS12-381 runs on its own
//! ([`bls`]), over the plain-arkworks reference ([`ark`]). A file's curve is named
//! only by the prime in its header, which `snarkrs_formats::probe` reads for a caller that
//! has to pick the instance.
//!
//! Module map: [`r1cs`] and [`ptau`] read the two inputs, [`write`](mod@crate::write) is
//! the container writer every output goes through, [`transcript`] is the hash-and-RNG layer
//! shared by both phases, [`accel`] is the CPU side of the two seams a GPU can take over,
//! and [`phase1`], [`prepare`], [`setup`], [`contribute`] and [`vkey`] are the commands. [`memory`] is where a contribution's
//! secrets live.
//! [`challenge`] and [`bellman`] are the two ways to contribute without the `.ptau` or
//! `.zkey` in hand, and [`solidity`] writes the on-chain verifier.
//! [`r1cs_export`], [`wtns_check`] and [`ptau_export`] hold the commands that inspect or
//! reshape a finished file, with [`sym`] for signal names and [`snarkjs_log`] for the
//! logger lines they print. [`progress`] is how a long command says how far it is.
//!
//! A command that takes paths has a form named `_io` beside it, the same body over
//! [`Input`] and [`Output`], which are paths or memory in any mix. Those are what there is on
//! wasm32-unknown-unknown, where the forms that take paths are compiled out, the randomness
//! is the host's `crypto.getRandomValues` and everything runs on the one thread there is.

pub mod accel;
pub mod ark;
pub mod bellman;
pub mod bls;
pub mod challenge;
pub mod contribute;
pub mod curve;
pub mod memory;
pub mod phase1;
pub mod prepare;
pub mod progress;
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
mod threads;
pub mod transcript;
pub mod vkey;
pub mod write;
pub mod wtns_check;
pub mod zkey;

use ark_ec::short_weierstrass::{Affine, SWCurveConfig};
use snarkrs_field::CurveId;
use snarkrs_formats::binfile::{Cursor, G1_BYTES, G2_BYTES};
use snarkrs_formats::FormatError;

pub use accel::{CpuGroupFft, CpuKeyScale};
pub use bls::BlsCeremony;
pub use curve::{CeremonyCurve, Group, G1, G2};
pub use progress::ContributeOptions;
pub use snarkrs_formats::io::{Input, Output};

/// Bytes per uncompressed G1 point on disk, snarkjs' `sG1`, on BN254. Generic code reads
/// [`CeremonyCurve::SG1`] and its siblings instead.
pub const SG1: usize = G1_BYTES;
/// Bytes per uncompressed G2 point on disk, snarkjs' `sG2`.
pub const SG2: usize = G2_BYTES;
/// `n8` for BN254: one field element is 32 bytes in every encoding.
pub const N8: usize = 32;

/// snarkjs' groth16 protocol id, zkey section 1 (`zkey_constants.js:3`).
pub use snarkrs_formats::zkey::PROTOCOL_GROTH16;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CeremonyError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Everything the shared container reader already reports: bad magic, a version past
    /// the supported one, a missing or duplicated section, a short section body, a header
    /// on another curve or none, a protocol other than groth16.
    #[error(transparent)]
    Zkey(#[from] snarkrs_formats::FormatError),
    /// A backend the caller selected could not do the work. Never a numeric failure: see
    /// [`snarkrs_msm::AccelError`].
    #[error(transparent)]
    Accel(#[from] snarkrs_msm::AccelError),
    /// `section: 0` means the value did not come from a numbered section.
    #[error("malformed section {section}: {reason}")]
    Malformed { section: u32, reason: String },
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

    /// [`setup::CustomGates::Refuse`]'s refusal.
    #[error(
        "{} has custom gates (r1cs sections 4 and 5), which a Groth16 key cannot hold: every \
         relation they hold would be left unconstrained",
        .0.display()
    )]
    CustomGates(std::path::PathBuf),
    /// A check inside `ptau verify` or `zkey verify` failed. The string names the check,
    /// not the fix, in the shape snarkjs prints.
    #[error("verification failed: {0}")]
    Verification(String),
    /// `wtns check` on a witness whose header names another field than the circuit's. The
    /// text is snarkjs' own (`wtns_check.js:46-48`), proving key and all.
    #[error("Curve of the witness does not match the curve of the proving key")]
    WitnessCurveMismatch,
    /// The memory of a contribution's secrets could not be locked, and
    /// [`memory::SecretMemory`] says to stop then. Nothing secret was drawn yet, unless the
    /// system took a lock back half way.
    #[error(
        "the memory of the contribution's secrets cannot be locked in RAM ({}{})",
        .0.failure.as_deref().unwrap_or("no reason given"),
        if .0.swap { ", and this machine may write it to its swap" } else { "" }
    )]
    NotLocked(Box<memory::MemoryReport>),
    /// [`ContributeOptions::expect`] names another state than the file's.
    #[error(
        "the file is not the one expected: it is at {}, not at {}",
        hex(&.found[..]),
        hex(&.expected[..])
    )]
    OtherState {
        expected: Box<transcript::Digest>,
        found: Box<transcript::Digest>,
    },
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// What a contribution builds on: how far the ceremony the file belongs to has come.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ContributionState {
    /// Contributions so far, beacons among them.
    pub contributions: usize,
    /// The last one's name, if it has one.
    pub last_name: Option<String>,
    /// The hash its contributor published, or that of the file nobody contributed to yet:
    /// see each `contribution_state`. What [`ContributeOptions::expecting`] takes.
    pub hash: transcript::Digest,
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

/// Where a contribution's key comes from, for the commands that write one. The record a
/// file carries stays a [`ContributionParams`], which any third-party file decodes into;
/// this is the write side, where the source also decides the ladder the key is applied on.
/// Built once a command, so the RNG's size is left inline.
#[allow(clippy::large_enum_variant)]
pub enum KeySource<'a> {
    /// The contributor's entropy, mixed with 64 OS-random bytes, so two runs with the same
    /// string draw different keys. Secret.
    Entropy(&'a str),
    /// A supplied RNG, so a run can be held against another one or against snarkjs' bytes
    /// ([`crate::transcript::rng_from_entropy_with`] is the hook). Secret.
    Rng(transcript::CeremonyRng),
    /// A public beacon: `2^exp` rounds of SHA-256 over `hash`, raw bytes rather than hex,
    /// under the bounds snarkjs enforces. Anyone can recompute the key, so it is public.
    Beacon { hash: &'a [u8], exp: u8 },
}

/// A [`KeySource`] opened: the record kind and params a contribution writes, and what its
/// key is drawn from.
pub(crate) struct Provenance<'a> {
    pub kind: ContributionKind,
    pub params: ContributionParams,
    pub seed: Seed<'a>,
}

/// The stream a key is drawn from, or the contributor's entropy, which
/// [`memory::Custody::run`] makes into one: the OS bytes are not drawn before the input has
/// passed its checks.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Seed<'a> {
    Rng(transcript::CeremonyRng),
    Entropy(&'a str),
}

impl Seed<'_> {
    /// Whether what it holds is in locked memory; a caller's string is the caller's.
    pub fn is_guarded(&self) -> bool {
        match self {
            Seed::Rng(rng) => rng.is_guarded(),
            Seed::Entropy(_) => true,
        }
    }

    pub fn rng(self) -> Result<transcript::CeremonyRng, CeremonyError> {
        match self {
            Seed::Rng(rng) => Ok(rng),
            Seed::Entropy(entropy) => transcript::rng_from_entropy(entropy),
        }
    }
}

impl<'a> KeySource<'a> {
    /// The provenance of a contribution named `name`, the beacon's bounds checked and its
    /// rounds run.
    pub(crate) fn open(self, name: Option<&str>) -> Result<Provenance<'a>, CeremonyError> {
        let name = name.map(str::to_owned);
        Ok(match self {
            KeySource::Entropy(entropy) => Provenance::secret(name, Seed::Entropy(entropy)),
            KeySource::Rng(rng) => Provenance::secret(name, Seed::Rng(rng)),
            KeySource::Beacon { hash, exp } => {
                let iterations = phase1::check_beacon(hash, exp)?;
                Provenance {
                    kind: ContributionKind::Beacon,
                    params: ContributionParams {
                        name,
                        num_iterations_exp: Some(exp),
                        beacon_hash: Some(hash.to_vec()),
                    },
                    seed: Seed::Rng(transcript::rng_from_beacon_params(hash, iterations)),
                }
            }
        })
    }

    /// The seed of a source that is not a beacon, for the formats that record no kind
    /// (`challenge contribute`, `zkey bellman contribute`), which `what` names.
    pub(crate) fn secret_seed(self, what: &str) -> Result<Seed<'a>, CeremonyError> {
        match self {
            KeySource::Beacon { .. } => Err(CeremonyError::BadParams(format!(
                "{what} has no beacon form"
            ))),
            source => Ok(source.open(None)?.seed),
        }
    }
}

impl<'a> Provenance<'a> {
    /// A contribution's provenance: kind 0, named `name`, keyed from `seed`.
    pub(crate) fn secret(name: Option<String>, seed: Seed<'a>) -> Self {
        Self::of(
            ContributionKind::Contribute,
            ContributionParams {
                name,
                ..Default::default()
            },
            seed,
        )
    }

    /// `kind` and `params` as given, keyed from `seed`.
    pub(crate) fn of(kind: ContributionKind, params: ContributionParams, seed: Seed<'a>) -> Self {
        Self { kind, params, seed }
    }

    /// Whether the key is a secret, and goes on the constant-work ladders. Every source but
    /// a beacon is.
    pub(crate) fn is_secret(&self) -> bool {
        self.kind == ContributionKind::Contribute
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
/// this field: there is no curve-name anywhere in either format. A file on the other curve
/// is named as such.
pub fn check_modulus<C: CeremonyCurve>(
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
        Some(found) if found != C::ID => FormatError::WrongCurve {
            expected: C::ID,
            found: Some(found),
        },
        _ => FormatError::UnsupportedCurve,
    }
    .into())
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every source but a beacon keys a secret, and so the constant-work ladders.
    #[test]
    fn key_source_picks_the_ladder() {
        let rng = || transcript::rng_from_entropy_with(&[7; 64], "x");
        let entropy = KeySource::Entropy("x").open(Some("n")).unwrap();
        assert!(entropy.is_secret());
        assert_eq!(entropy.kind, ContributionKind::Contribute);
        assert_eq!(entropy.params.name.as_deref(), Some("n"));
        assert!(entropy.params.beacon_hash.is_none());

        let supplied = KeySource::Rng(rng()).open(None).unwrap();
        assert!(supplied.is_secret());
        assert_eq!(supplied.kind, ContributionKind::Contribute);
        assert!(supplied.params.name.is_none() && supplied.params.num_iterations_exp.is_none());

        let hash = [1u8, 2, 3];
        let beacon = KeySource::Beacon {
            hash: &hash,
            exp: 10,
        }
        .open(None)
        .unwrap();
        assert!(!beacon.is_secret());
        assert_eq!(beacon.kind, ContributionKind::Beacon);
        assert_eq!(beacon.params.num_iterations_exp, Some(10));
        assert_eq!(beacon.params.beacon_hash.as_deref(), Some(&hash[..]));

        let bounds = KeySource::Beacon {
            hash: &hash,
            exp: 9,
        }
        .open(None);
        assert!(matches!(bounds, Err(CeremonyError::BadParams(_))));
        let bellman = KeySource::Beacon {
            hash: &hash,
            exp: 10,
        }
        .secret_seed("x");
        assert!(matches!(bellman, Err(CeremonyError::BadParams(_))));
        assert!(KeySource::Rng(rng()).secret_seed("x").is_ok());
    }
}
