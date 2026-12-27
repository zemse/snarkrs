//! Phase 2: `zkey contribute`, `zkey beacon` and `zkey verify`.
//!
//! A contribution is cheap by construction. Sections 3 to 7 are copied **verbatim**
//! (`zkey_contribute.js:76-88`) and only sections 8 and 9 are rescaled, by a single
//! `invDelta` applied uniformly (`mpc_applykey.js:29-51` starts at `first = invDelta` with
//! `inc = 1`, so the `Fr.exp(inc, n)` in its loop is a no-op). The header's `vk_delta_1`
//! and `vk_delta_2` are multiplied by `prvKey`, not divided.
//!
//! `zkey verify` then requires those five sections to be byte-for-byte equal between the
//! init file and the final one (`zkey_verify_frominit.js:169-197`), which is why
//! [`crate::write::BinFileWriter::write_section_verbatim`] exists and why re-encoding a
//! point on the copy path fails a check whose message says nothing about encoding.
//!
//! What `verify` does **not** do is worth stating plainly, because the command name
//! oversells it: it never checks section 4 against the r1cs, and never checks that
//! sections 3 and 5 to 7 are the correct MSMs of any circuit. Those properties come only
//! from regenerating the init file, which is exactly what the r1cs form does
//! (`zkey_verify_fromr1cs.js:26-29` runs a whole `newZKey` first). So
//! [`ZkeyVerifyFrom::Init`] verifies the contribution chain and that the final key is a
//! consistent rescaling of the given init key. It does not verify the circuit.

use std::path::Path;
use std::time::Duration;

use ark_ec::short_weierstrass::{Affine, Projective};
use rayon::prelude::*;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{AffineRepr, Bn254, CurveGroup, CurveId, Domain, Field, PrimeField, Zero};
use snarkrs_msm::xyzz::{to_projective, RawCurve, Xyzz};
use snarkrs_msm::KeyScale;
use web_time::Instant;

use crate::memory::Custody;
use crate::phase1::{check_beacon, BEACON_ITERATIONS_MAX, BEACON_VERIFY_EXP_MAX};
use crate::progress::{ContributeOptions, ProgressSink};
use crate::ptau::Ptau;
use crate::setup::{
    laps, Combined, CustomGates, Prepared, SetupSink, ZKEY_MAGIC, ZKEY_MAX_VERSION,
};
use crate::snarkjs_log::LogSink;
use crate::spill::{self, RamPolicy, Spill};
use crate::transcript::{self, hash_to_g2, same_ratio, CeremonyRng, Digest, Transcript};
use crate::write::{g1_lem_into, g2_lem_into, BinFileWriter};
use crate::zkey::{S_A, S_B1, S_B2, S_C, S_COEFFS, S_H, S_IC, S_MPC_PARAMS};
use crate::{
    CeremonyCurve, CeremonyError, ContributionKind, ContributionParams, ContributionState, Group,
    Input, KeySource, Output, Provenance, G1, G2,
};

use snarkrs_formats::binfile::{self, BinFile, Cursor};
use snarkrs_formats::io::Draft;
use snarkrs_formats::zkey::Header;
use snarkrs_formats::FormatError;

/// Points per pass over a rescaled section. snarkjs' `MAX_CHUNK_SIZE` is 2^16
/// (`mpc_applykey.js:30`); the chunking changes no byte, and a larger one gives the pool
/// more tasks between the joins of [`apply_key_to_section`]. 16 MB of G1 on the way in and
/// the same on the way out, and still the unit a GPU kernel would take: one launch per
/// chunk, with [`KeyScale::apply_key_g1`] as the body.
const CHUNK_POINTS: usize = 1 << 18;

/// Points per MSM in the L and H checks. Each check is a sum of products, so it is taken a
/// chunk at a time and never holds a whole section decoded: 2^21 G1 points is 151 MB,
/// where a 2^25 circuit's H section is 2.4 GB.
const CHECK_CHUNK: usize = 1 << 21;

/// [`CHECK_CHUNK`] for an H check under a RAM limit it would not fit with it. The two
/// decoded halves, their differences and the affine forms are about 320 bytes a point, so
/// 2^21 held 670 MB beside the check's scalars (1 GB at 2^25) and twiddles, and was the
/// peak of a `zkey verify r1cs` whose setup went through the scratch file. 2^19 holds 170
/// MB, for about 14% more multiexp work in the check (3% of a 2^22 verify's CPU time), so
/// it is only taken when the limit asks.
const CHECK_CHUNK_LOW: usize = 1 << 19;

/// Bytes a point of the H check's chunk holds; see [`CHECK_CHUNK_LOW`].
const CHECK_POINT_BYTES: u64 = 320;

/// The H check's chunk under `limit`: [`CHECK_CHUNK`] when its chunk, the scalars and the
/// twiddles (48 bytes a domain point) fit, else [`CHECK_CHUNK_LOW`]. When the scalars and
/// twiddles do not fit beside that either, a chunk the limit holds and the scalars the
/// transform may hold at a time ([`spill::scalar_plan`]), the rest going through a scratch
/// file.
fn h_check_chunk<F: PrimeField>(limit: Option<u64>, domain_size: usize) -> (usize, Option<usize>) {
    let scalars = domain_size as u64 * 48;
    let Some(limit) = limit else {
        return (CHECK_CHUNK, None);
    };
    if scalars + CHECK_CHUNK as u64 * CHECK_POINT_BYTES <= limit {
        return (CHECK_CHUNK, None);
    }
    if scalars + CHECK_CHUNK_LOW as u64 * CHECK_POINT_BYTES <= limit {
        return (CHECK_CHUNK_LOW, None);
    }
    let (slab, chunk) =
        spill::scalar_plan::<F>(domain_size, limit, CHECK_CHUNK_LOW, CHECK_POINT_BYTES);
    (chunk, Some(slab))
}

/// One record of zkey section 10.
///
/// `g2_sp` is not stored: verification recomputes it as `hashToG2(transcript)`
/// (`zkey_verify_frominit.js:61`), and that recomputation is what binds the published key
/// to the transcript rather than to the contributor's word.
pub struct ZkeyContribution<C: CeremonyCurve> {
    pub delta_after: C::G1Affine,
    pub g1_s: C::G1Affine,
    pub g1_sx: C::G1Affine,
    pub g2_spx: C::G2Affine,
    pub transcript: Digest,
    pub kind: ContributionKind,
    pub params: ContributionParams,
}

// By hand rather than derived: a derive would bound `C` itself, which is a marker type.
impl<C: CeremonyCurve> Clone for ZkeyContribution<C> {
    fn clone(&self) -> Self {
        Self {
            delta_after: self.delta_after,
            g1_s: self.g1_s,
            g1_sx: self.g1_sx,
            g2_spx: self.g2_spx,
            transcript: self.transcript,
            kind: self.kind,
            params: self.params.clone(),
        }
    }
}

impl<C: CeremonyCurve> std::fmt::Debug for ZkeyContribution<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZkeyContribution")
            .field("delta_after", &self.delta_after)
            .field("g1_s", &self.g1_s)
            .field("g1_sx", &self.g1_sx)
            .field("g2_spx", &self.g2_spx)
            .field("transcript", &self.transcript)
            .field("kind", &self.kind)
            .field("params", &self.params)
            .finish()
    }
}

/// zkey section 10.
///
/// A freshly generated zkey has exactly 68 bytes here: the 64-byte `csHash` then a u32
/// zero (`zkey_new.js:168-171`).
pub struct MpcParams<C: CeremonyCurve> {
    pub cs_hash: Digest,
    pub contributions: Vec<ZkeyContribution<C>>,
}

impl<C: CeremonyCurve> Clone for MpcParams<C> {
    fn clone(&self) -> Self {
        Self {
            cs_hash: self.cs_hash,
            contributions: self.contributions.clone(),
        }
    }
}

impl<C: CeremonyCurve> std::fmt::Debug for MpcParams<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MpcParams")
            .field("cs_hash", &self.cs_hash)
            .field("contributions", &self.contributions)
            .finish()
    }
}

impl<C: CeremonyCurve> MpcParams<C> {
    pub fn read(section: &[u8]) -> Result<Self, CeremonyError> {
        let mut cur = Cursor::new(section, S_MPC_PARAMS);
        let mut cs_hash = [0u8; 64];
        cs_hash.copy_from_slice(cur.take(64)?);
        let n = cur.u32()? as usize;
        // `readContribution` runs off the end of a truncated section rather than checking
        // the count first (`zkey_utils.js:452-486`); the cursor's own bounds are what
        // makes a short section an error here instead of a panic.
        let mut contributions = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            let delta_after = binfile::g1::<C>(cur.take(C::SG1)?)?;
            let g1_s = binfile::g1::<C>(cur.take(C::SG1)?)?;
            let g1_sx = binfile::g1::<C>(cur.take(C::SG1)?)?;
            let g2_spx = binfile::g2::<C>(cur.take(C::SG2)?)?;
            for (p, what) in [
                (&delta_after, "delta_after"),
                (&g1_s, "g1_s"),
                (&g1_sx, "g1_sx"),
            ] {
                crate::check_g1(p, S_MPC_PARAMS, what)?;
            }
            crate::check_g2(&g2_spx, S_MPC_PARAMS, "g2_spx")?;
            let mut t = [0u8; 64];
            t.copy_from_slice(cur.take(64)?);
            let kind = ContributionKind::from_u32(cur.u32()?)?;
            let param_len = cur.u32()? as usize;
            let params = ContributionParams::decode(cur.take(param_len)?)?;
            contributions.push(ZkeyContribution {
                delta_after,
                g1_s,
                g1_sx,
                g2_spx,
                transcript: t,
                kind,
                params,
            });
        }
        if cur.remaining() != 0 {
            return Err(CeremonyError::malformed(
                S_MPC_PARAMS,
                format!("{} bytes left after {n} contributions", cur.remaining()),
            ));
        }
        Ok(Self {
            cs_hash,
            contributions,
        })
    }

    /// What a contribution to it builds on.
    pub(crate) fn state(&self) -> ContributionState {
        let last = self.contributions.last();
        ContributionState {
            contributions: self.contributions.len(),
            last_name: last.and_then(|c| c.params.name.clone()),
            hash: last.map_or(self.cs_hash, contribution_hash),
        }
    }

    /// Write section 10 into an already-started section.
    pub fn write(&self, w: &mut BinFileWriter) -> Result<(), CeremonyError> {
        w.write_bytes(&self.cs_hash)?;
        w.write_u32(self.contributions.len() as u32)?;
        for c in &self.contributions {
            w.write_g1::<C>(&c.delta_after)?;
            w.write_g1::<C>(&c.g1_s)?;
            w.write_g1::<C>(&c.g1_sx)?;
            w.write_g2::<C>(&c.g2_spx)?;
            w.write_bytes(&c.transcript)?;
            w.write_u32(c.kind.as_u32())?;
            let params = c.params.encode()?;
            w.write_u32(params.len() as u32)?;
            w.write_bytes(&params)?;
        }
        Ok(())
    }
}

/// `hashPubKey` (`zkey_utils.js:558-564`): `delta_after`, `g1_s` and `g1_sx` uncompressed
/// G1, then `g2_spx` uncompressed G2, then the raw 64-byte transcript. 320 bytes, and the
/// unit the accumulated transcript is built from.
pub fn hash_pubkey<C: CeremonyCurve>(t: &mut Transcript, c: &ZkeyContribution<C>) {
    t.update_g1::<C>(&c.delta_after);
    t.update_g1::<C>(&c.g1_s);
    t.update_g1::<C>(&c.g1_sx);
    t.update_g2::<C>(&c.g2_spx);
    t.update(&c.transcript);
}

/// This contribution's own hash, `blake2b512(hashPubKey(c))`, the value snarkjs prints for
/// a contributor to publish (`zkey_contribute.js:99-102`).
pub fn contribution_hash<C: CeremonyCurve>(c: &ZkeyContribution<C>) -> Digest {
    let mut t = Transcript::new();
    hash_pubkey(&mut t, c);
    t.finalize()
}

/// The transcript a new contribution starts from: `csHash`, then every prior
/// contribution's pubkey block (320 bytes on BN254, 480 on BLS12-381), in file order.
pub fn accumulated_transcript<C: CeremonyCurve>(params: &MpcParams<C>) -> Transcript {
    let mut t = Transcript::new();
    t.update(&params.cs_hash);
    for c in &params.contributions {
        hash_pubkey(&mut t, c);
    }
    t
}

/// What a contribution produced, for the CLI to print.
pub struct ContributionReport<C: CeremonyCurve> {
    pub index: usize,
    pub kind: ContributionKind,
    /// `blake2b512(hashPubKey(c))` for the contribution just made.
    pub hash: Digest,
    pub delta_after: C::G1Affine,
}

impl<C: CeremonyCurve> Clone for ContributionReport<C> {
    fn clone(&self) -> Self {
        Self {
            index: self.index,
            kind: self.kind,
            hash: self.hash,
            delta_after: self.delta_after,
        }
    }
}

impl<C: CeremonyCurve> std::fmt::Debug for ContributionReport<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContributionReport")
            .field("index", &self.index)
            .field("kind", &self.kind)
            .field("hash", &self.hash)
            .field("delta_after", &self.delta_after)
            .finish()
    }
}

/// `zkey contribute` and `zkey beacon`: draw a delta from `source`, rescale sections 8
/// and 9 by its inverse, and append a record named `name`.
///
/// [`KeySource::Entropy`] is mixed with 64 OS-random bytes, so it is non-deterministic by
/// design and two runs with the same string produce different keys. That is the point of
/// the command. [`KeySource::Rng`] is the hook a run is held against another one with, the
/// cpu-against-metal comparison among them, which needs both runs to draw the same delta.
/// [`KeySource::Beacon`] derives a reproducible key by iterating SHA-256 `2^exp` times
/// over the hash, raw bytes rather than hex ([`crate::phase1::parse_beacon_args`] is the
/// parser the CLI hands them through); the bounds snarkjs enforces
/// (`10 <= exp <= 63`, and a hash of 1 to 255 bytes) are checked here, so they hold for a
/// caller that is not a command.
#[cfg(not(target_family = "wasm"))]
pub fn contribute<C: CeremonyCurve>(
    zkey_in: &Path,
    zkey_out: &Path,
    name: Option<&str>,
    source: KeySource<'_>,
    key: &dyn KeyScale<C>,
) -> Result<ContributionReport<C>, CeremonyError> {
    contribute_with(zkey_in, zkey_out, name, source, key, &Default::default())
}

/// [`contribute`] under `options`.
#[cfg(not(target_family = "wasm"))]
pub fn contribute_with<C: CeremonyCurve>(
    zkey_in: &Path,
    zkey_out: &Path,
    name: Option<&str>,
    source: KeySource<'_>,
    key: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<ContributionReport<C>, CeremonyError> {
    contribute_io::<C>(zkey_in, zkey_out, name, source, key, options)
}

/// [`contribute_with`] on keys at a path or in memory.
pub fn contribute_io<'o, C: CeremonyCurve>(
    zkey_in: impl Into<Input>,
    zkey_out: impl Into<Output<'o>>,
    name: Option<&str>,
    source: KeySource<'_>,
    key: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<ContributionReport<C>, CeremonyError> {
    options.progress.open_source(&source);
    let provenance = source.open(name)?;
    apply::<C>(&zkey_in.into(), zkey_out.into(), provenance, key, options)
}

/// The body both commands share. They differ only in where the key came from and what goes
/// in the params blob (`zkey_contribute.js:29-107` and `zkey_beacon.js:52-127` are
/// otherwise the same file twice).
fn apply<C: CeremonyCurve>(
    zkey_in: &Input,
    zkey_out: Output<'_>,
    provenance: Provenance<'_>,
    key: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<ContributionReport<C>, CeremonyError> {
    zkey_out.write(|draft| apply_inner::<C>(zkey_in, draft, provenance, key, options))
}

/// Refuse a key whose deltas are not the ones its chain leaves: `delta_1` the last record's
/// `deltaAfter`, or the generator where there is none, which is where a verifier starts, and
/// `delta_2` the same multiple of G2's. A contribution on another one never verifies.
pub(crate) fn check_delta<C: CeremonyCurve>(
    delta_g1: &C::G1Affine,
    delta_g2: &C::G2Affine,
    mpc: &MpcParams<C>,
) -> Result<(), CeremonyError> {
    let (g1, g2) = (C::G1Affine::generator(), C::G2Affine::generator());
    let what = match mpc.contributions.last() {
        Some(last) if last.delta_after != *delta_g1 => {
            "delta_1 is not the point the last contribution's record holds"
        }
        None if g1 != *delta_g1 => "delta_1 is not the generator, and no contribution says why",
        // False for the point at infinity too.
        _ if !same_ratio::<C>(&g1, delta_g1, &g2, delta_g2) => {
            "delta_1 and delta_2 are not the same multiple of the generators"
        }
        _ => return Ok(()),
    };
    Err(CeremonyError::malformed(2, what))
}

/// What a contribution to the key at `zkey` builds on. The hash is the last contribution's
/// as `zkey verify` prints it, or the circuit's where there is none.
pub fn contribution_state<C: CeremonyCurve>(
    zkey: impl Into<Input>,
) -> Result<ContributionState, CeremonyError> {
    let file = zkey.into().binfile(ZKEY_MAGIC, ZKEY_MAX_VERSION)?;
    check_protocol(&file)?;
    Ok(MpcParams::<C>::read(file.unique_section(S_MPC_PARAMS)?)?.state())
}

fn apply_inner<C: CeremonyCurve>(
    zkey_in: &Input,
    zkey_out: Draft,
    provenance: Provenance<'_>,
    key: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<(ContributionReport<C>, Draft), CeremonyError> {
    let progress = &options.progress;
    let secret = provenance.is_secret();
    let Provenance { kind, params, seed } = provenance;
    let zkey = crate::zkey::ZkeyFile::<C>::open_io(zkey_in)?;
    let mut mpc = zkey.mpc()?;
    options.check_state(&mpc.state().hash)?;
    if secret {
        check_delta::<C>(&zkey.header.delta_g1, &zkey.header.delta_g2, &mpc)?;
    }

    let custody = Custody::of::<C>(secret, &seed, options, key)?;
    // `Header::read` has checked both points against the curve and the subgroup.
    let mut header = zkey.header.clone();
    let prior = accumulated_transcript(&mpc);
    let (delta, inv_delta) =
        crate::secret::draw_delta::<C>(&custody, seed, prior, &header.delta_g1, &header.delta_g2)?;
    // The header points are multiplied by the key, and only sections 8 and 9 by its
    // inverse. Scaling the header by `invDelta` instead produces a file that still parses
    // and fails every ratio check in `zkey verify`.
    (header.delta_g1, header.delta_g2) = (delta.delta_g1, delta.delta_g2);
    let contribution = ZkeyContribution::<C> {
        delta_after: header.delta_g1,
        g1_s: delta.g1_s,
        g1_sx: delta.g1_sx,
        g2_spx: delta.g2_spx,
        transcript: delta.transcript,
        kind,
        params,
    };
    mpc.contributions.push(contribution.clone());

    // Unlike a fresh zkey, whose sections go out `1, 2, 4, 3, 9, 8, 5, 6, 7, 10`, a
    // contribution writes them in id order: `writeHeader` then five `copySection` calls
    // then two `applyKeyToSection` calls then `writeMPCParams`.
    let file = zkey.file();
    let mut w = crate::zkey::create_on::<C>(zkey_out, &header)?;
    // The old file and a record more.
    w.reserve(file.total_len() as u64 + (1 << 12))?;
    progress.phase("copying sections 3 to 7", None);
    for id in [S_IC, S_COEFFS, S_A, S_B1, S_B2] {
        w.write_section_verbatim(id, file.unique_section(id)?)?;
    }
    let g1 = |id| Ok::<_, CeremonyError>((file.unique_section(id)?.len() / C::SG1) as u64);
    progress.phase("scaling sections 8 and 9", Some(g1(S_C)? + g1(S_H)?));
    for id in [S_C, S_H] {
        let body = file.unique_section(id)?;
        apply_key_to_section::<C>(&mut w, body, id, &inv_delta, &custody, key, progress)?;
    }
    drop(inv_delta);
    custody.close()?;

    w.start_section(S_MPC_PARAMS)?;
    mpc.write(&mut w)?;
    w.end_section()?;
    let draft = w.into_draft()?;

    let report = ContributionReport {
        index: mpc.contributions.len(),
        kind,
        hash: contribution_hash(&contribution),
        delta_after: contribution.delta_after,
    };
    Ok((report, draft))
}

/// [`snarkrs_formats::zkey::check_protocol`]: section 1 must name groth16, checked before
/// the header, because a plonk or fflonk zkey has a different section 2 that would
/// otherwise parse far enough to give a confusing error.
pub fn check_protocol(file: &BinFile) -> Result<(), CeremonyError> {
    Ok(snarkrs_formats::zkey::check_protocol(file)?)
}

/// What a zkey's phase 2 records, which decides whether its verifier means anything: a key's
/// delta is secret only if someone contributed entropy of their own to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase2Record {
    /// No contribution, so nothing shows that anyone kept the delta secret.
    Empty,
    /// Beacons alone, so the delta follows from public values and anyone can forge a proof.
    /// The record kind is covered by no hash, so this catches a mistake, not someone who
    /// relabels a beacon.
    BeaconsOnly,
    /// At least one contribution from a contributor's own entropy.
    Contributed,
}

impl Phase2Record {
    /// Of contributions of these kinds.
    pub fn of(kinds: &[ContributionKind]) -> Self {
        if kinds.is_empty() {
            Phase2Record::Empty
        } else if kinds.iter().all(|k| *k == ContributionKind::Beacon) {
            Phase2Record::BeaconsOnly
        } else {
            Phase2Record::Contributed
        }
    }
}

/// What the phase 2 of the zkey at `zkey`, on either curve, records. The check to make before
/// a verifier is exported from a key: the exports themselves refuse only a key whose gamma_2
/// is its delta_2 ([`snarkrs_formats::Blinding`]). It reads the records and verifies none of
/// them, which is [`verify`]'s.
#[cfg(not(target_family = "wasm"))]
pub fn phase2_record(zkey: &Path) -> Result<Phase2Record, CeremonyError> {
    phase2_record_io(zkey)
}

/// [`phase2_record`] of a key at a path or in memory.
pub fn phase2_record_io(zkey: impl Into<Input>) -> Result<Phase2Record, CeremonyError> {
    let zkey = zkey.into();
    // A curve that does not read is left to the BN254 reader, whose error names it.
    let kinds = match snarkrs_formats::probe::zkey_curve_io(&zkey) {
        Ok(CurveId::Bls12_381) => contribution_kinds_io::<Bls12_381>(zkey),
        _ => contribution_kinds_io::<Bn254>(zkey),
    }?;
    Ok(Phase2Record::of(&kinds))
}

/// The kind of each record in `zkey`'s section 10, oldest first.
#[cfg(not(target_family = "wasm"))]
pub fn contribution_kinds<C: CeremonyCurve>(
    zkey: &Path,
) -> Result<Vec<ContributionKind>, CeremonyError> {
    contribution_kinds_io::<C>(zkey)
}

/// [`contribution_kinds`] of a key at a path or in memory.
pub fn contribution_kinds_io<C: CeremonyCurve>(
    zkey: impl Into<Input>,
) -> Result<Vec<ContributionKind>, CeremonyError> {
    let file = zkey.into().binfile(ZKEY_MAGIC, ZKEY_MAX_VERSION)?;
    check_protocol(&file)?;
    let mpc = MpcParams::<C>::read(file.unique_section(S_MPC_PARAMS)?)?;
    Ok(mpc.contributions.iter().map(|c| c.kind).collect())
}

/// `applyKeyToSection` with `inc = 1` (`mpc_applykey.js:29-51`): one constant scalar over
/// the whole array, so the `Fr.exp(inc, n)` at the end of its loop is a no-op and there is
/// no geometric sequence to carry across chunks. Reading it as a running power is the
/// mistake that produces a file whose first point is right and whose second is not.
///
/// It goes through the same [`KeyScale`] seam phase 1 uses, with `inc = 1`, because it is
/// the same loop: 97% of this command is here, and a backend that has the geometric case
/// has this one for free.
fn apply_key_to_section<C: CeremonyCurve>(
    w: &mut BinFileWriter,
    body: &[u8],
    id: u32,
    k: &transcript::Secret<C::ScalarField>,
    custody: &Custody,
    key: &dyn KeyScale<C>,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    let sg1 = C::SG1;
    if !body.len().is_multiple_of(sg1) {
        return Err(CeremonyError::malformed(
            id,
            format!("{} bytes is not a whole number of G1 points", body.len()),
        ));
    }
    w.start_section(id)?;
    let scale = |chunk: &[u8]| -> Result<Vec<C::G1Affine>, CeremonyError> {
        let mut points = binfile::decode_records(chunk, sg1, C::G1Affine::identity(), |_, b| {
            binfile::g1::<C>(b)
        })?;
        if custody.is_secret() {
            let at = (chunk.as_ptr() as usize - body.as_ptr() as usize) / sg1;
            let what = "contribute";
            crate::secret::apply_key::<C, G1>(custody, key, &mut points, k, id, what, at)?;
        } else {
            <G1 as Group<C>>::apply_key(key, &mut points, *k.expose(), C::ScalarField::ONE)?;
        }
        progress.advance(points.len() as u64);
        Ok(points)
    };
    // Chunk `i` is written on this thread while the pool decodes and scales chunk `i + 1`,
    // so the serial encode and write is off the critical path. The order of writes is the
    // order of the chunks either way.
    let mut chunks = body.chunks(CHUNK_POINTS * sg1);
    let mut done = chunks.next().map(scale).transpose()?;
    while let Some(points) = done.take() {
        let next = chunks.next();
        let (written, scaled) = rayon::join(
            || w.write_g1_slice::<C>(&points),
            || next.map(scale).transpose(),
        );
        written?;
        done = scaled?;
    }
    w.end_section()
}

/// What `zkey verify` checked, in the order it checked it.
#[derive(Clone, Debug)]
pub struct ZkeyVerifyReport {
    /// One hash per contribution, oldest first. snarkjs prints them reversed.
    pub contribution_hashes: Vec<Digest>,
    pub n_vars: usize,
    pub n_public: usize,
    pub domain_size: usize,
    /// The backend that recomputed the initial key, for the r1cs form.
    pub setup_backend: Option<&'static str>,
    /// How sections 5 to 7 were checked.
    pub check: Check,
    /// Wall time per stage, in run order.
    pub phases: Vec<(&'static str, Duration)>,
    /// What produced each contribution, oldest first.
    pub contribution_kinds: Vec<ContributionKind>,
}

/// What `zkey verify` accepts past snarkjs' own checks, as
/// [`crate::phase1::PtauVerifyOptions`] is for `powersoftau verify`, and how much RAM it
/// may hold.
#[derive(Clone, Debug)]
pub struct ZkeyVerifyOptions {
    /// Refuse a key whose every contribution is a beacon, which is otherwise a warning to
    /// [`ZkeyVerifyOptions::log`]: its delta follows from section 10's public hash and
    /// exponent, and anyone can forge a proof against it. The record kind is not hashed
    /// into the chain, so this catches a mistake, not someone who relabels a beacon.
    pub strict: bool,
    /// The largest beacon `numIterationsExp` recomputed. A record above it is refused
    /// before any round runs, since snarkjs' bound of 63 is a verify that never returns and
    /// the exponent is covered by no hash, so anyone can raise it on a key.
    /// [`BEACON_VERIFY_EXP_MAX`] by default; up to [`BEACON_ITERATIONS_MAX`] means
    /// everything snarkjs accepts.
    pub max_beacon_exp: u8,
    /// The r1cs form's setup term lists, and either form's H check scalars, past this
    /// limit are kept in a scratch file beside the final key (`check_h_section`).
    /// [`Spill::from_env`] by default.
    pub spill: Spill,
    /// Where the beacons-only warning goes, and the custom gates one of the r1cs form.
    pub log: LogSink,
    /// Told how far the check is. None by default.
    pub progress: ProgressSink,
}

impl Default for ZkeyVerifyOptions {
    fn default() -> Self {
        Self {
            strict: false,
            max_beacon_exp: BEACON_VERIFY_EXP_MAX,
            spill: Spill::from_env(),
            log: LogSink::default(),
            progress: ProgressSink::default(),
        }
    }
}

/// The initial key `zkey verify` checks a final key against.
#[cfg(not(target_family = "wasm"))]
pub enum ZkeyVerifyFrom<'a, 'm, C: CeremonyCurve> {
    /// `zkey verify init`: an initial key on disk.
    Init(&'a Path),
    /// `zkey verify r1cs`: the initial key a setup of `r1cs` would write, recomputed on
    /// `setup_msm` and compared as it is produced. `trust_ptau` is
    /// [`crate::setup::SetupOptions::trust_ptau`] for that recompute, which makes the
    /// verify faster on a ptau a checked run has already accepted.
    R1cs {
        r1cs: &'a Path,
        setup_msm: &'a C::Msm<'m>,
        trust_ptau: bool,
    },
}

/// The paths and the flag; the engine is left out.
#[cfg(not(target_family = "wasm"))]
impl<C: CeremonyCurve> std::fmt::Debug for ZkeyVerifyFrom<'_, '_, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Init(path) => f.debug_tuple("Init").field(path).finish(),
            Self::R1cs {
                r1cs, trust_ptau, ..
            } => f
                .debug_struct("R1cs")
                .field("r1cs", r1cs)
                .field("trust_ptau", trust_ptau)
                .finish_non_exhaustive(),
        }
    }
}

/// `zkey verify` of `final_zkey` against the initial key `from` names, with the L and H
/// checks on `check_msm` and sections 5 to 7 checked as `check` says.
///
/// `setup_msm` and `check_msm` are two engines because they fail differently: a wrong
/// recomputed point fails a byte comparison, so a faulty `setup_msm` can only reject a
/// good key, while a faulty `check_msm` that returns equal sums on both sides would accept
/// a bad one.
///
/// [`ZkeyVerifyFrom::Init`] is `zkey verify init` (`zkey_verify_frominit.js:32-231`), in
/// six parts: the contribution chain, init-vs-final header agreement, the shared `csHash`
/// and section sizes, byte identity of sections 3 to 7, and a same-ratio check on each of
/// the two rescaled sections. The ptau is needed for the last of those: the H check MSMs
/// the ptau differences `tauG1[i + domainSize] - tauG1[i]` against a random scalar vector
/// whose last entry is forced to zero, because the quotient polynomial has degree
/// `domainSize - 2`. The byte comparison [`Check::Exact`] makes there is already cheaper
/// than any combination, so [`Check::Random`] buys that form nothing but the same check
/// the r1cs form makes.
///
/// [`ZkeyVerifyFrom::R1cs`] is `zkey verify r1cs`: the init form against the initial key a
/// setup of `r1cs` would write, recomputed and compared as it is produced. This is the
/// only form that checks the key against a circuit, and it costs a full setup, every MSM
/// included. snarkjs holds the whole initial key in memory (`zkey_verify_fromr1cs.js:26`,
/// a `bigMem` handle). Here no copy of it exists, in memory or on disk: every check on it
/// is either a byte comparison, made a chunk at a time against the final key's mapped
/// bytes, or a sum the L check takes a chunk at a time. So the memory this takes is
/// setup's own term lists plus a few chunks, whatever the size of the key. The header
/// checks run before the recompute rather than after it, because they need only the
/// header a setup would write. A key that fails one fails in seconds instead of after a
/// full setup, with the same message. Everything else is reported in the init form's
/// order once the recompute is done.
#[cfg(not(target_family = "wasm"))]
pub fn verify<C: CeremonyCurve>(
    from: ZkeyVerifyFrom<'_, '_, C>,
    ptau: &Path,
    final_zkey: &Path,
    check_msm: &C::Msm<'_>,
    check: Check,
    options: &ZkeyVerifyOptions,
) -> Result<ZkeyVerifyReport, CeremonyError> {
    match from {
        ZkeyVerifyFrom::Init(init_zkey) => {
            verify_init_io::<C>(init_zkey, ptau, final_zkey, check_msm, check, options)
        }
        ZkeyVerifyFrom::R1cs {
            r1cs,
            setup_msm,
            trust_ptau,
        } => verify_r1cs_io::<C>(
            r1cs, ptau, final_zkey, setup_msm, check_msm, check, trust_ptau, options,
        ),
    }
}

/// [`verify`]'s [`ZkeyVerifyFrom::Init`] form, of files at a path or in memory. With the
/// final key in memory it spills only into a [`Spill::dir`] that is given.
pub fn verify_init_io<C: CeremonyCurve>(
    init_zkey: impl Into<Input>,
    ptau: impl Into<Input>,
    final_zkey: impl Into<Input>,
    check_msm: &C::Msm<'_>,
    check: Check,
    options: &ZkeyVerifyOptions,
) -> Result<ZkeyVerifyReport, CeremonyError> {
    let (init_zkey, ptau, final_zkey) = (init_zkey.into(), ptau.into(), final_zkey.into());
    from_init::<C>(&init_zkey, &ptau, &final_zkey, check_msm, check, options)
}

/// [`verify`]'s [`ZkeyVerifyFrom::R1cs`] form, of files at a path or in memory, as
/// [`verify_init_io`].
#[allow(clippy::too_many_arguments)]
pub fn verify_r1cs_io<C: CeremonyCurve>(
    r1cs: impl Into<Input>,
    ptau: impl Into<Input>,
    final_zkey: impl Into<Input>,
    setup_msm: &C::Msm<'_>,
    check_msm: &C::Msm<'_>,
    check: Check,
    trust_ptau: bool,
    options: &ZkeyVerifyOptions,
) -> Result<ZkeyVerifyReport, CeremonyError> {
    let (r1cs, ptau, final_zkey) = (r1cs.into(), ptau.into(), final_zkey.into());
    from_r1cs::<C>(
        &r1cs,
        &ptau,
        &final_zkey,
        setup_msm,
        check_msm,
        check,
        trust_ptau,
        options,
    )
}

/// [`verify`]'s init form.
fn from_init<C: CeremonyCurve>(
    init_zkey: &Input,
    ptau: &Input,
    final_zkey: &Input,
    msm: &C::Msm<'_>,
    check: Check,
    options: &ZkeyVerifyOptions,
) -> Result<ZkeyVerifyReport, CeremonyError> {
    let spill = &options.spill.beside(final_zkey.path());
    let progress = &options.progress;
    let sg1 = C::SG1;
    let zkey = crate::zkey::ZkeyFile::<C>::open_io(final_zkey)?;
    let (file, header, mpc) = (zkey.file(), zkey.header.clone(), zkey.mpc()?);
    let beacons_only = check_options(&mpc, options)?;

    let init_file = crate::zkey::ZkeyFile::<C>::open_io(init_zkey)?;
    let (init, init_header, init_mpc) =
        (init_file.file(), init_file.header.clone(), init_file.mpc()?);

    progress.check_chain(mpc.contributions.iter().map(|c| c.kind));
    let contribution_hashes = check_headers(&mpc, &header, &init_header)?;
    if mpc.cs_hash != init_mpc.cs_hash {
        return Err(fail("circuit does not match"));
    }

    let n_vars = header.n_vars as usize;
    let n_public = header.n_public as usize;
    let domain_size = header.domain_size as usize;
    let l_bytes = file.unique_section(S_C)?;
    if l_points(n_vars, n_public).and_then(|n| n.checked_mul(sg1)) != Some(l_bytes.len()) {
        return Err(fail("invalid L section size"));
    }
    let h_bytes = file.unique_section(S_H)?;
    if Some(h_bytes.len()) != domain_size.checked_mul(sg1) {
        return Err(fail("invalid H section size"));
    }

    // Drawn with both keys already open, so no scalar exists before the points it weighs.
    let mut rng = transcript::rng_from_entropy("g16 zkey verify")?;
    // The point sections by the byte, which weighs a G2 point as two G1 ones; the random
    // check goes over the initial key's as well.
    let mut work = 0;
    for (id, _) in COMPARED.iter().filter(|(id, _)| *id != S_COEFFS) {
        let sides = if check == Check::Random && *id != S_IC {
            2
        } else {
            1
        };
        work += sides * file.unique_section(*id)?.len() as u64;
    }
    progress.phase("comparing sections 3 to 7", Some(work));
    for (id, what) in COMPARED {
        let (fin, ini) = (file.unique_section(id)?, init.unique_section(id)?);
        match (check, id) {
            (Check::Random, S_A | S_B1) => {
                random_against_init::<C, G1>(ini, fin, what, &mut rng, msm, progress)?
            }
            (Check::Random, S_B2) => {
                random_against_init::<C, G2>(ini, fin, what, &mut rng, msm, progress)?
            }
            _ if fin != ini => return Err(fail(format!("{what} section is not identical"))),
            (_, S_IC | S_A | S_B1) => exact_points::<C, G1>(fin, what, progress)?,
            (_, S_B2) => exact_points::<C, G2>(fin, what, progress)?,
            _ => {}
        }
    }

    let at = Instant::now();
    check_l_section::<C>(
        init.unique_section(S_C)?,
        l_bytes,
        &header.delta_g2,
        &init_header.delta_g2,
        &mut rng,
        msm,
        progress,
    )?;
    let l_time = at.elapsed();
    check_h_section::<C>(
        ptau,
        h_bytes,
        domain_size,
        &header.delta_g2,
        &init_header.delta_g2,
        &mut rng,
        msm,
        h_check_chunk::<C::ScalarField>(spill.policy.limit(), domain_size),
        spill.dir(),
        progress,
    )?;

    if beacons_only {
        options.log.warn(&format!("WARNING: {BEACONS_ONLY}"));
    }
    Ok(ZkeyVerifyReport {
        contribution_hashes,
        n_vars,
        n_public,
        domain_size,
        setup_backend: None,
        check,
        phases: vec![
            (laps::L_CHECK, l_time),
            (laps::H_CHECK, at.elapsed() - l_time),
        ],
        contribution_kinds: mpc.contributions.iter().map(|c| c.kind).collect(),
    })
}

/// The sections `zkey verify` requires to be byte-identical between the init key and the
/// final one, in the order it compares them (`zkey_verify_frominit.js:169-197`).
const COMPARED: [(u32, &str); 5] = [
    (S_IC, "IC"),
    (S_COEFFS, "Coeffs"),
    (S_A, "A"),
    (S_B1, "B1"),
    (S_B2, "B2"),
];

/// The checks both forms of `zkey verify` make before `csHash`: the contribution chain,
/// then init-vs-final header agreement.
fn check_headers<C: CeremonyCurve>(
    mpc: &MpcParams<C>,
    header: &Header<C>,
    init_header: &Header<C>,
) -> Result<Vec<Digest>, CeremonyError> {
    let contribution_hashes = verify_chain(mpc, header)?;

    if (
        init_header.n_vars,
        init_header.n_public,
        init_header.domain_size,
    ) != (header.n_vars, header.n_public, header.domain_size)
    {
        return Err(fail("different circuit parameters"));
    }
    for (ours, theirs, what) in [
        (header.alpha_g1, init_header.alpha_g1, "alpha1"),
        (header.beta_g1, init_header.beta_g1, "beta1"),
    ] {
        if ours != theirs {
            return Err(fail(format!("invalid {what}")));
        }
    }
    for (ours, theirs, what) in [
        (header.beta_g2, init_header.beta_g2, "beta2"),
        (header.gamma_g2, init_header.gamma_g2, "gamma2"),
    ] {
        if ours != theirs {
            return Err(fail(format!("invalid {what}")));
        }
    }
    // `delta_1` is checked against the chain and `delta_2` only against `delta_1`, so a
    // final key whose `delta_2` was left at the generator fails here and not earlier.
    if !same_ratio::<C>(
        &C::G1Affine::generator(),
        &header.delta_g1,
        &C::G2Affine::generator(),
        &header.delta_g2,
    ) {
        return Err(fail("invalid delta2"));
    }
    Ok(contribution_hashes)
}

/// [`verify`]'s r1cs form.
#[allow(clippy::too_many_arguments)]
fn from_r1cs<C: CeremonyCurve>(
    r1cs: &Input,
    ptau: &Input,
    final_zkey: &Input,
    setup_msm: &C::Msm<'_>,
    check_msm: &C::Msm<'_>,
    check: Check,
    trust_ptau: bool,
    options: &ZkeyVerifyOptions,
) -> Result<ZkeyVerifyReport, CeremonyError> {
    let sg1 = C::SG1;
    let spill = &options.spill.beside(final_zkey.path());
    let progress = &options.progress;
    let setup = Prepared::<C>::open(r1cs, ptau, trust_ptau, CustomGates::Warn, &options.log)?;
    let zkey = crate::zkey::ZkeyFile::<C>::open_io(final_zkey)?;
    let (file, header, mpc) = (zkey.file(), zkey.header.clone(), zkey.mpc()?);
    let beacons_only = check_options(&mpc, options)?;
    let init_header = setup.header();
    progress.check_chain(mpc.contributions.iter().map(|c| c.kind));
    let contribution_hashes = check_headers(&mpc, &header, init_header)?;

    let n_vars = header.n_vars as usize;
    let n_public = header.n_public as usize;
    let domain_size = header.domain_size as usize;
    let l_len = l_points(n_vars, n_public)
        .and_then(|n| n.checked_mul(sg1))
        .ok_or_else(|| fail("invalid L section size"))?;
    // Drawn with the final key already open, so no scalar exists before the points it
    // weighs.
    let mut rng = transcript::rng_from_entropy("g16 zkey verify")?;
    let combine = (check == Check::Random).then(|| {
        let r = random_raw(&mut rng, init_header.n_vars as usize);
        (r, sweep_seed(&mut rng))
    });
    let random = combine
        .as_ref()
        .map(|(r, seed)| Random::new(r, *seed, check_msm));
    let mut sink = Recompute::<C>::new(file, l_len, &mut rng, check_msm, random);
    // The random check's scalars, 16 bytes a signal, are held for all of setup, so its
    // lists get what the limit leaves beside them.
    let held = combine.as_ref().map_or(0, |(r, _)| size_of_val(&r[..]));
    let setup_spill = spill.reserve(held as u64);
    let report = setup.run(&mut sink, setup_msm, &setup_spill, progress)?;
    let Recompute {
        identical,
        l,
        random,
        ..
    } = sink;
    let mut verdicts = random.map(Random::finish).unwrap_or_default();

    // In the random check csHash is over the final key's own sections 5 to 7, since none
    // of setup's were composed (`Random`). Those bytes are the true composition only if
    // their check passes, so a failed one makes the comparison meaningless; it is skipped
    // then, and the failure is raised below in its place in the order.
    if verdicts.iter().all(|(_, v)| v.is_ok()) && mpc.cs_hash != report.cs_hash {
        return Err(fail("circuit does not match"));
    }
    if file.unique_section(S_C)?.len() != l_len {
        return Err(fail("invalid L section size"));
    }
    let h_bytes = file.unique_section(S_H)?;
    if Some(h_bytes.len()) != domain_size.checked_mul(sg1) {
        return Err(fail("invalid H section size"));
    }
    for (id, what) in COMPARED {
        file.unique_section(id)?;
        if let Some((_, verdict)) = verdicts.iter_mut().find(|(v, _)| *v == id) {
            std::mem::replace(verdict, Ok(()))?;
        } else if !identical.contains(&(id, true)) {
            return Err(fail(format!("{what} section is not identical")));
        }
    }
    // Every verdict has to have been raised by the loop above, which is what makes
    // skipping csHash on a failed one safe.
    for (_, verdict) in verdicts {
        verdict?;
    }
    l.finish()?.check(&header.delta_g2, &init_header.delta_g2)?;
    // The random check's scalars are done with, and the H check's are as large.
    drop(combine);
    if setup_spill.policy != RamPolicy::Off && held > 0 {
        spill::release_freed();
    }
    let at = Instant::now();
    check_h_section::<C>(
        ptau,
        h_bytes,
        domain_size,
        &header.delta_g2,
        &init_header.delta_g2,
        &mut rng,
        check_msm,
        h_check_chunk::<C::ScalarField>(spill.policy.limit(), domain_size),
        spill.dir(),
        progress,
    )?;

    let mut phases = report.phases;
    phases.push((laps::H_CHECK, at.elapsed()));
    if beacons_only {
        options.log.warn(&format!("WARNING: {BEACONS_ONLY}"));
    }
    Ok(ZkeyVerifyReport {
        contribution_hashes,
        n_vars,
        n_public,
        domain_size,
        setup_backend: Some(C::msm_name(setup_msm)),
        check,
        phases,
        contribution_kinds: mpc.contributions.iter().map(|c| c.kind).collect(),
    })
}

/// The init form's comparisons, made against setup's sections as they are produced
/// instead of against an init key on disk.
///
/// Each compared section is matched a chunk at a time against the final key's mapped
/// bytes, and section 8, which the contributions rescaled, goes straight into the L
/// check's random combination. What stays is a verdict per section, for
/// the r1cs form of [`verify`] to report in snarkjs' order once `csHash` is known.
struct Recompute<'a, 'm, C: CeremonyCurve> {
    file: &'a BinFile,
    /// The section being produced, and the comparison of it if it is one of [`COMPARED`].
    open: Option<(u32, Option<Compare<'a>>)>,
    /// `(id, byte-identical)` for every compared section produced.
    identical: Vec<(u32, bool)>,
    l: LStream<'a, 'm, C>,
    /// Sections 5 to 7 under [`Check::Random`], which setup supplies rather than produces.
    random: Option<Random<'a, 'm, C>>,
}

impl<'a, 'm, C: CeremonyCurve> Recompute<'a, 'm, C> {
    /// `l_len` is the byte length the final key's section 8 must have; one of any other
    /// length fails its size check, so the L sums skip it. `random` is the state of a
    /// [`Check::Random`] run, whose scalars setup combines sections 5 to 7 under.
    fn new(
        file: &'a BinFile,
        l_len: usize,
        rng: &'a mut CeremonyRng,
        msm: &'a C::Msm<'m>,
        random: Option<Random<'a, 'm, C>>,
    ) -> Self {
        let body = file
            .unique_section(S_C)
            .ok()
            .filter(|body| body.len() == l_len);
        Self {
            file,
            open: None,
            identical: Vec::new(),
            l: LStream {
                body,
                at: 0,
                sums: RatioSums::default(),
                failed: None,
                rng,
                msm,
            },
            random,
        }
    }

    fn compare(&mut self) -> Option<&mut Compare<'a>> {
        self.open.as_mut().and_then(|(_, c)| c.as_mut())
    }
}

impl<'a, C: CeremonyCurve> SetupSink<'a, C> for Recompute<'a, '_, C> {
    /// Section 9 is rescaled by every contribution, and the H check reads the final key's
    /// copy against the ptau, so the recomputed one would be compared against nothing.
    fn wants(&self, id: u32) -> bool {
        id != S_H
    }

    fn header(&mut self, _: &Header<C>) -> Result<(), CeremonyError> {
        Ok(())
    }

    fn start(&mut self, id: u32) -> Result<(), CeremonyError> {
        let compared = COMPARED.iter().any(|&(c, _)| c == id);
        let compare = compared.then(|| {
            let body = self.file.unique_section(id).ok();
            Compare {
                body,
                at: 0,
                same: body.is_some(),
            }
        });
        self.open = Some((id, compare));
        Ok(())
    }

    fn bytes(&mut self, bytes: &[u8]) -> Result<(), CeremonyError> {
        if let Some(c) = self.compare() {
            c.next(bytes.len(), |fin| fin == bytes);
        }
        Ok(())
    }

    fn g1(&mut self, points: &[C::G1Affine]) -> Result<(), CeremonyError> {
        if matches!(self.open, Some((S_C, _))) {
            self.l.add(points);
        } else if let Some(c) = self.compare() {
            c.next(points.len() * C::SG1, |fin| {
                encodes_as(points, fin, C::SG1, g1_lem_into::<C>)
            });
        }
        Ok(())
    }

    fn g2(&mut self, points: &[C::G2Affine]) -> Result<(), CeremonyError> {
        if let Some(c) = self.compare() {
            c.next(points.len() * C::SG2, |fin| {
                encodes_as(points, fin, C::SG2, g2_lem_into::<C>)
            });
        }
        Ok(())
    }

    fn end(&mut self) -> Result<(), CeremonyError> {
        if let Some((id, Some(c))) = self.open.take() {
            let whole = c.body.is_some_and(|body| c.at == body.len());
            self.identical.push((id, c.same && whole));
        }
        Ok(())
    }

    fn finish(&mut self, _: &Digest) -> Result<(), CeremonyError> {
        Ok(())
    }

    fn combine(&self) -> Option<&'a [u128]> {
        self.random.as_ref().map(|random| random.r)
    }

    fn supply(&mut self, id: u32, hash: &(dyn Fn(Vec<u8>) + Sync)) -> Result<(), CeremonyError> {
        let random = self.random.as_mut().ok_or_else(|| {
            CeremonyError::BadParams(format!("section {id} supplied to an exact check"))
        })?;
        // A missing section is raised in order later, as the exact check raises it.
        let body = self.file.unique_section(id).unwrap_or(&[]);
        let (r, seed, msm) = (random.r, random.seed, random.msm);
        match id {
            S_A => random.a = Some(reduce::<C, G1>(body, r, seed, msm, hash)),
            S_B1 => random.b1 = Some(reduce::<C, G1>(body, r, seed, msm, hash)),
            S_B2 => random.b2 = Some(reduce::<C, G2>(body, r, seed, msm, hash)),
            _ => {
                return Err(CeremonyError::BadParams(format!(
                    "section {id} is not one the random check combines"
                )))
            }
        }
        Ok(())
    }

    fn combined(&mut self, sums: Combined<C>) -> Result<(), CeremonyError> {
        match &mut self.random {
            Some(random) => {
                random.combined = Some(sums);
                Ok(())
            }
            None => Err(CeremonyError::BadParams(
                "combined sections handed to an exact check".into(),
            )),
        }
    }
}

/// One section of the final key being matched against its recomputation.
struct Compare<'a> {
    /// `None` when the final key has no such section; that error is raised in order later.
    body: Option<&'a [u8]>,
    /// Bytes of `body` matched so far.
    at: usize,
    same: bool,
}

impl Compare<'_> {
    /// Match the next `len` bytes of the final key's section with `matches`. Once a
    /// mismatch is found the rest is only counted.
    fn next(&mut self, len: usize, matches: impl FnOnce(&[u8]) -> bool) {
        let fin = self.body.and_then(|b| b.get(self.at..self.at + len));
        self.at += len;
        self.same = self.same && fin.is_some_and(matches);
    }
}

/// True when `fin` is exactly `points`, each encoded by `enc` into `width` bytes.
fn encodes_as<T: Sync>(points: &[T], fin: &[u8], width: usize, enc: fn(&T, &mut [u8])) -> bool {
    fin.len() == points.len() * width
        && points
            .par_iter()
            .zip(fin.par_chunks_exact(width))
            .with_min_len(4096)
            .all(|(p, b)| {
                // A BLS12-381 G2 point, 192 bytes, is the widest encoding.
                let mut out = [0u8; 4 * 48];
                enc(p, &mut out[..width]);
                out[..width] == *b
            })
}

/// The L check fed by setup's section 8 as it is produced: each chunk of the recomputed C
/// and the same points of the final key go into [`RatioSums`] under the same scalars, so
/// neither section is ever held whole.
struct LStream<'a, 'm, C: CeremonyCurve> {
    /// The final key's section 8, when its length is the one the check needs.
    body: Option<&'a [u8]>,
    at: usize,
    sums: RatioSums<C>,
    /// The first error, raised when the L check is reached, as `check_l_section` would.
    failed: Option<CeremonyError>,
    rng: &'a mut CeremonyRng,
    msm: &'a C::Msm<'m>,
}

impl<C: CeremonyCurve> LStream<'_, '_, C> {
    fn add(&mut self, init: &[C::G1Affine]) {
        let Some(body) = self.body else { return };
        if self.failed.is_some() {
            return;
        }
        let len = init.len() * C::SG1;
        let Some(fin) = body.get(self.at..self.at + len) else {
            self.failed = Some(fail("L section does not match"));
            return;
        };
        self.at += len;
        let scalars = l_scalars::<C::ScalarField>(self.rng, init.len());
        let at = (self.at - len) / C::SG1;
        let added = decode_g1::<C>(fin)
            .map_err(CeremonyError::from)
            .and_then(|fin| {
                in_group::<C>(&fin, "L", at)?;
                self.sums.add(init, &fin, &scalars, self.msm)
            });
        if let Err(e) = added {
            self.failed = Some(e);
        }
    }

    fn finish(self) -> Result<RatioSums<C>, CeremonyError> {
        match self.failed {
            Some(e) => Err(e),
            // Setup has to have produced every point of the final key's section 8.
            None if self.body.is_some_and(|body| self.at != body.len()) => {
                Err(fail("L section does not match"))
            }
            None => Ok(self.sums),
        }
    }
}

/// How `zkey verify` checks sections 5 to 7, the A, B1 and B2 points. IC, Coeffs and C are
/// checked the same way under both: IC and Coeffs byte for byte, and C composed and fed to
/// the L check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Check {
    /// Byte for byte, as snarkjs checks them. In the r1cs form that composes every point,
    /// one multiexp per signal, which is most of the command's time.
    #[default]
    Exact,
    /// One random linear combination per section, held against the same combination of
    /// what the section has to hold, after every point of it is decoded and checked. See
    /// `reduce` for what that proves and with what error.
    Random,
}

impl Check {
    pub fn name(self) -> &'static str {
        match self {
            Check::Exact => "exact",
            Check::Random => "random",
        }
    }
}

/// Points per pass of [`reduce`], as in setup's own sections.
const RANDOM_CHUNK: usize = 1 << 20;

/// Combinations [`sweep`] takes of a G2 section, and the bits of each of their scalars.
pub(crate) const SWEEPS: usize = 10;
pub(crate) const SWEEP_BITS: u32 = 13;

/// Points per bucket pass of [`sweep`]. Each pass ends in a running sum over its 2^13
/// buckets, about a tenth of the pass at this size.
const SWEEP_TASK: usize = 1 << 18;

/// One section of a key reduced by [`reduce`].
struct Reduced<P: ark_ec::short_weierstrass::SWCurveConfig> {
    /// `sum_i r_i * P_i`.
    sum: Projective<P>,
    /// [`sweep`]'s combinations, [`Group::SWEEPS`] of them.
    sweeps: Vec<Projective<P>>,
}

impl<P: ark_ec::short_weierstrass::SWCurveConfig> Reduced<P> {
    /// Every sweep in the order-r subgroup, which with high probability means every point
    /// is. Checked per point here, on a handful of points.
    fn in_subgroup(&self) -> bool {
        self.sweeps.iter().all(|s| {
            let s = s.into_affine();
            s.is_on_curve() && s.is_in_correct_subgroup_assuming_on_curve()
        })
    }
}

/// Why [`reduce`] gave up on a section.
enum Failure {
    /// Not `r.len()` points long.
    Size,
    /// Point `at` failed to decode or is off the curve.
    Point { at: usize, why: &'static str },
    /// Not a verdict on the key: the MSM failed.
    Other(CeremonyError),
}

impl Failure {
    /// `whose` names the key when it is not the final one.
    fn into_error(self, what: &str, whose: &str) -> CeremonyError {
        match self {
            // The exact check's message, since its byte comparison fails on the same keys.
            Failure::Size => fail(format!("{what} section is not identical")),
            Failure::Point { at, why } => fail(format!(
                "{what} section does not match: point {at}{whose} {why}"
            )),
            Failure::Other(e) => e,
        }
    }
}

/// The random check's view of one point section: decode and check every point, take
/// `sum_i r_i * P_i` on `msm`, sweep a G2 section, and hand `hash` the uncompressed
/// encoding of each chunk in order.
///
/// What a pass proves, with each `r_i` uniform below 2^128 and drawn after the key is
/// fixed:
///
/// * Each point decodes canonically, every coordinate below `q` and the all-zero encoding
///   alone read as infinity, as snarkjs writes it, and lies on its curve.
/// * BN254's G1 has prime order `r`, so a G1 point on the curve is in the group. G2's
///   twist does not: `E'(Fq2)` has order `r * h`, `h` having 10069 as its smallest prime
///   factor. A point with a component of order `d | h` survives a random combination with
///   probability about `1/d`, so [`sweep`] takes [`SWEEPS`] more combinations with 13-bit
///   scalars and the caller checks each lands in the order-r subgroup. Each one misses a
///   nonzero component with probability at most `2^-13` (a component of order above
///   2^13 is hit by at most one scalar below 2^13), so all ten miss it with at most
///   `2^-130`. On BLS12-381 both cofactors have small factors (3 in G1, 13 in G2), so there
///   each chunk goes through the batched subgroup check instead, whose 0/1 coefficients
///   miss a component of any order with probability at most `2^-64`
///   ([`snarkrs_field::bls12_381::subgroup`]).
/// * With every point in a group of prime order `r > 2^128`, two sections that differ at
///   point `k` give equal sums with probability at most `2^-128`: fixing every other
///   scalar, at most one `r_k` below 2^128 cancels the difference.
///
/// So a section the random check accepts differs from the one it should hold with
/// probability at most `2^-128 + 2^-130`, and over A, B1 and B2 under `2^-126`.
fn reduce<C: CeremonyCurve, G: Group<C>>(
    body: &[u8],
    r: &[u128],
    sweep_seed: [u32; 8],
    msm: &C::Msm<'_>,
    mut hash: impl FnMut(Vec<u8>),
) -> Result<Reduced<G::Config>, Failure> {
    if Some(body.len()) != r.len().checked_mul(G::SG) {
        return Err(Failure::Size);
    }
    let mut rng = CeremonyRng::public(&sweep_seed);
    let mut out = Reduced {
        sum: Projective::zero(),
        sweeps: vec![Projective::zero(); G::SWEEPS],
    };
    for (k, (bytes, r)) in body
        .chunks(RANDOM_CHUNK * G::SG)
        .zip(r.chunks(RANDOM_CHUNK))
        .enumerate()
    {
        let points = binfile::decode_records(bytes, G::SG, Affine::identity(), |i, b| {
            let p = G::decode_lem(b).map_err(|_| (i, "has a coordinate at or above q"))?;
            if !p.is_on_curve() {
                return Err((i, "is not on the curve"));
            }
            Ok(p)
        })
        .map_err(|(i, why)| Failure::Point {
            at: k * RANDOM_CHUNK + i,
            why,
        })?;
        let r = to_field::<C::ScalarField>(r);
        let sum = if C::SWEEP_PROVES_SUBGROUP {
            G::msm(msm, &points, &r)
        } else {
            if let Some(i) = G::first_outside(&points) {
                return Err(Failure::Point {
                    at: k * RANDOM_CHUNK + i,
                    why: "is outside the order-r subgroup",
                });
            }
            // Checked the line above, so the multiexp does not check them again.
            G::msm_in_subgroup(msm, &points, &r)
        };
        drop(r);
        out.sum += sum.map_err(|e| Failure::Other(e.into()))?;
        G::sweep(&points, &mut rng, &mut out.sweeps);
        let mut u = vec![0u8; points.len() * G::SG];
        u.par_chunks_mut(G::SG)
            .zip(points.par_iter())
            .for_each(|(dst, p)| G::encode_uncompressed(p, dst));
        hash(u);
    }
    Ok(out)
}

/// Add `sum_i c_i * P_i` over `points` to each of `sums`, every `c_i` fresh and uniform
/// below 2^13, by bucket: each point is one addition into the bucket of its scalar, and a
/// running sum over the buckets weighs each by its index.
///
/// The arithmetic is plain additions on the curve, with no endomorphism, so the sums are
/// the true ones even for a point outside the subgroup, which is the point of taking them.
pub(crate) fn sweep<P: RawCurve>(
    points: &[Affine<P>],
    rng: &mut CeremonyRng,
    sums: &mut [Projective<P>],
) {
    if sums.is_empty() {
        return;
    }
    let n = points.len();
    let mask = (1u32 << SWEEP_BITS) - 1;
    let mut scalars = vec![0u16; sums.len() * n];
    for pair in scalars.chunks_mut(2) {
        let w = rng.next_u32();
        pair[0] = (w & mask) as u16;
        if let Some(c) = pair.get_mut(1) {
            *c = (w >> 16 & mask) as u16;
        }
    }
    let jobs: Vec<(usize, usize)> = (0..sums.len())
        .flat_map(|k| (0..n).step_by(SWEEP_TASK).map(move |from| (k, from)))
        .collect();
    let parts: Vec<(usize, Projective<P>)> = jobs
        .into_par_iter()
        .map(|(k, from)| {
            let to = (from + SWEEP_TASK).min(n);
            // On the heap: 2^13 G2 buckets are 2 MB, a rayon thread's whole stack.
            #[allow(clippy::useless_vec)]
            let mut buckets = vec![Xyzz::<P::RF>::ZERO; 1 << SWEEP_BITS];
            for (p, &c) in points[from..to]
                .iter()
                .zip(&scalars[k * n + from..k * n + to])
            {
                if c != 0 && !p.is_zero() {
                    let (x, y) = P::raw_xy(p);
                    buckets[c as usize].madd(x, y);
                }
            }
            let (mut running, mut acc) = (Xyzz::ZERO, Xyzz::ZERO);
            for b in buckets[1..].iter().rev() {
                running.add_assign(b);
                acc.add_assign(&running);
            }
            (k, to_projective::<P>(&acc))
        })
        .collect();
    for (k, s) in parts {
        sums[k] += s;
    }
}

/// `n` scalars of the random check, each uniform below 2^128, as integers: 16 bytes each
/// where the field element is 32. The soundness argument needs nothing more of them
/// ([`reduce`]), so they are held this way for all of setup and made field elements a
/// chunk at a time where they are used.
fn random_raw(rng: &mut CeremonyRng, n: usize) -> Vec<u128> {
    (0..n)
        .map(|_| u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64()))
        .collect()
}

/// [`random_raw`] as field elements.
fn random_scalars<F: PrimeField>(rng: &mut CeremonyRng, n: usize) -> Vec<F> {
    to_field(&random_raw(rng, n))
}

fn to_field<F: PrimeField>(raw: &[u128]) -> Vec<F> {
    raw.par_iter().map(|&v| F::from(v)).collect()
}

/// The H check's `n` random coefficients: each uniform below
/// [`CeremonyCurve::H_COEFF_BOUND`], by rejection, or below 2^128 where there is none.
fn h_coefficients<C: CeremonyCurve>(rng: &mut CeremonyRng, n: usize) -> Vec<C::ScalarField> {
    let Some(bound) = C::H_COEFF_BOUND else {
        return random_scalars(rng, n);
    };
    let raw: Vec<u128> = (0..n)
        .map(|_| loop {
            let v = u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64());
            if v < bound {
                break v;
            }
        })
        .collect();
    raw.par_iter().map(|&v| C::ScalarField::from(v)).collect()
}

/// The seed of [`sweep`]'s scalars, drawn from the check's own RNG.
fn sweep_seed(rng: &mut CeremonyRng) -> [u32; 8] {
    std::array::from_fn(|_| rng.next_u32())
}

/// [`Recompute`]'s state under [`Check::Random`]: sections 5 to 7 of the final key reduced
/// as setup reaches them, and what setup says they should combine to.
///
/// csHash is a hash over the composed points, and none are composed here, so setup hashes
/// the final key's own points in their place, which [`reduce`] supplies. That stands for
/// the hash of the composition only once the random check has shown those points are the
/// composition, which is why the r1cs form compares it only then.
struct Random<'a, 'm, C: CeremonyCurve> {
    r: &'a [u128],
    seed: [u32; 8],
    msm: &'a C::Msm<'m>,
    a: Option<Result<Reduced<C::G1Config>, Failure>>,
    b1: Option<Result<Reduced<C::G1Config>, Failure>>,
    b2: Option<Result<Reduced<C::G2Config>, Failure>>,
    combined: Option<Combined<C>>,
}

impl<'a, 'm, C: CeremonyCurve> Random<'a, 'm, C> {
    /// Nothing reduced or combined yet, under scalars `r` and the sweep's `seed`.
    fn new(r: &'a [u128], seed: [u32; 8], msm: &'a C::Msm<'m>) -> Self {
        Self {
            r,
            seed,
            msm,
            a: None,
            b1: None,
            b2: None,
            combined: None,
        }
    }

    /// The verdict on each section, by id.
    fn finish(self) -> Vec<(u32, Result<(), CeremonyError>)> {
        let Some(want) = self.combined else {
            let none = |id| {
                (
                    id,
                    Err(CeremonyError::BadParams("setup combined nothing".into())),
                )
            };
            return vec![none(S_A), none(S_B1), none(S_B2)];
        };
        vec![
            (S_A, judge(self.a, "A", want.a)),
            (S_B1, judge(self.b1, "B1", want.b1)),
            (S_B2, judge(self.b2, "B2", want.b2)),
        ]
    }
}

/// The random check's verdict on one section of the final key, given what it should sum
/// to. `None` is a section setup never supplied.
fn judge<P: ark_ec::short_weierstrass::SWCurveConfig>(
    found: Option<Result<Reduced<P>, Failure>>,
    what: &str,
    want: Projective<P>,
) -> Result<(), CeremonyError> {
    let found = found
        .ok_or_else(|| CeremonyError::BadParams(format!("setup never supplied {what}")))?
        .map_err(|f| f.into_error(what, ""))?;
    if !found.in_subgroup() {
        return Err(fail(format!(
            "{what} section does not match: a point is outside the order-r subgroup"
        )));
    }
    if found.sum != want {
        return Err(fail(format!("{what} section does not match")));
    }
    Ok(())
}

/// The init form's random check of one section: the final key's against the
/// initial key's, under the same scalars, both decoded and checked.
///
/// Holding every sweep equal on both sides as well makes this an equality check on the
/// whole curve, not only the subgroup: the sweeps' 13-bit scalars catch a difference of
/// any order with probability at least `1 - 2^-13` each.
fn random_against_init<C: CeremonyCurve, G: Group<C>>(
    init: &[u8],
    fin: &[u8],
    what: &str,
    rng: &mut CeremonyRng,
    msm: &C::Msm<'_>,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    if init.len() != fin.len() || !fin.len().is_multiple_of(G::SG) {
        return Err(fail(format!("{what} section is not identical")));
    }
    let r = random_raw(rng, fin.len() / G::SG);
    let seed = sweep_seed(rng);
    let hash = |u: Vec<u8>| progress.advance(u.len() as u64);
    let ini = reduce::<C, G>(init, &r, seed, msm, hash)
        .map_err(|f| f.into_error(what, " of the initial key"))?;
    match reduce::<C, G>(fin, &r, seed, msm, hash) {
        Ok(f) if f.in_subgroup() && f.sweeps != ini.sweeps => {
            Err(fail(format!("{what} section does not match")))
        }
        f => judge(Some(f), what, ini.sum),
    }
}

/// Refuse a point section the exact check found byte-identical to the init key's unless
/// every point decodes, lies on the curve and is in the order-r subgroup. An init key
/// written from a ptau whose Lagrange points carry a component of small order matches
/// itself, and a proof's `A` or `B` would then carry the witness modulo that order. The
/// r1cs form needs no such pass: setup's own bases are checked the same way
/// ([`crate::setup::LagrangeBlocks::read`]), so a section equal to its composition is.
fn exact_points<C: CeremonyCurve, G: Group<C>>(
    body: &[u8],
    what: &str,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    if !body.len().is_multiple_of(G::SG) {
        return Err(fail(format!("{what} section is not identical")));
    }
    for (k, bytes) in body.chunks(RANDOM_CHUNK * G::SG).enumerate() {
        let points = binfile::decode_records(bytes, G::SG, Affine::identity(), |i, b| {
            G::decode_lem(b).map_err(|_| i)
        })
        .map_err(|i| unsafe_point(what, k * RANDOM_CHUNK + i))?;
        if let Some(i) = G::first_unsafe(&points) {
            return Err(unsafe_point(what, k * RANDOM_CHUNK + i));
        }
        progress.advance(bytes.len() as u64);
    }
    Ok(())
}

/// The private signals past ONE, which is the length of section 8 in points.
fn l_points(n_vars: usize, n_public: usize) -> Option<usize> {
    n_vars.checked_sub(n_public)?.checked_sub(1)
}

fn fail(what: impl Into<String>) -> CeremonyError {
    CeremonyError::Verification(what.into())
}

/// [`ZkeyVerifyOptions`] on section 10, ahead of any work: a beacon over
/// [`ZkeyVerifyOptions::max_beacon_exp`] is a verify that does not return, so it is refused
/// before the chain runs a round. Returns whether every record is a beacon, which
/// [`ZkeyVerifyOptions::strict`] refuses here and the caller otherwise warns about once the
/// key has verified. `zkey verify` shows the chain is consistent, not that anyone kept a
/// secret.
fn check_options<C: CeremonyCurve>(
    mpc: &MpcParams<C>,
    options: &ZkeyVerifyOptions,
) -> Result<bool, CeremonyError> {
    let beacon = |c: &ZkeyContribution<C>| c.kind == ContributionKind::Beacon;
    let beacons_only = !mpc.contributions.is_empty() && mpc.contributions.iter().all(beacon);
    if beacons_only && options.strict {
        return Err(fail(BEACONS_ONLY));
    }
    for (i, c) in mpc.contributions.iter().enumerate() {
        match c.params.num_iterations_exp {
            // Past snarkjs' own bound the chain refuses the record by that bound's message,
            // also before a round runs.
            Some(exp) if exp > BEACON_ITERATIONS_MAX => {}
            Some(exp) if beacon(c) && exp > options.max_beacon_exp => {
                return Err(fail(format!(
                    "the beacon in contribution #{} takes 2^{exp} rounds of SHA-256, over the \
                     2^{} this verify recomputes; raise max_beacon_exp to check it",
                    i + 1,
                    options.max_beacon_exp
                )))
            }
            _ => {}
        }
    }
    Ok(beacons_only)
}

/// Why a phase 2 of beacons alone is no ceremony, [`ZkeyVerifyOptions::strict`]'s refusal
/// and otherwise a warning.
const BEACONS_ONLY: &str = "every contribution to this key is a beacon, so its delta \
    follows from public values and anyone can forge a proof against it";

/// The contribution chain: each record's transcript has to be the accumulated hash the
/// record itself claims, its pubkey has to be self-consistent, and its `deltaAfter` has to
/// follow the previous one by that same key.
///
/// A beacon record is checked harder than a contribution: its key is a pure function of
/// the beacon hash and the iteration count it stores, so both points are recomputed rather
/// than trusted (`zkey_verify_frominit.js:75-88`).
fn verify_chain<C: CeremonyCurve>(
    mpc: &MpcParams<C>,
    header: &Header<C>,
) -> Result<Vec<Digest>, CeremonyError> {
    let same_ratio = same_ratio::<C>;
    // snarkjs has no guard here (`ys` in the bundle), so `zkey verify` on an untouched init
    // key reports success: the loop below leaves `cur_delta` at the generator, which is
    // what `header.delta_g1` still is, `same_ratio` on the two generators passes, the byte
    // comparisons against the init file are trivial when it is the same file, and both
    // rescale checks pass because `invDelta == 1`. That is a clean verification for a key
    // whose delta is 1, under which anyone can forge a proof. Phase 1 already makes the
    // opposite choice (`phase1::verify`), and no key carrying a contribution can trip this.
    if mpc.contributions.is_empty() {
        return Err(fail(
            "this key has no contribution, it cannot be used in production",
        ));
    }
    let mut accumulated = Transcript::new();
    accumulated.update(&mpc.cs_hash);
    let mut cur_delta = C::G1Affine::generator();
    let mut hashes = Vec::with_capacity(mpc.contributions.len());
    for (i, c) in mpc.contributions.iter().enumerate() {
        let mut ours = accumulated.clone();
        ours.update_g1::<C>(&c.g1_s);
        ours.update_g1::<C>(&c.g1_sx);
        if ours.finalize() != c.transcript {
            return Err(fail(format!("INVALID({i}): inconsistent transcript")));
        }
        let g2_sp = hash_to_g2::<C>(&c.transcript);
        if !same_ratio(&c.g1_s, &c.g1_sx, &g2_sp, &c.g2_spx) {
            return Err(fail(format!(
                "INVALID({i}): public key G1 and G2 do not have the same ratio"
            )));
        }
        if !same_ratio(&cur_delta, &c.delta_after, &g2_sp, &c.g2_spx) {
            return Err(fail(format!(
                "INVALID({i}): deltaAfter does not follow the public key"
            )));
        }
        if c.kind == ContributionKind::Beacon {
            let (hash, exp) = match (&c.params.beacon_hash, c.params.num_iterations_exp) {
                (Some(hash), Some(exp)) => (hash, exp),
                _ => {
                    return Err(fail(format!(
                        "INVALID({i}): beacon record has no parameters"
                    )))
                }
            };
            let iterations =
                check_beacon(hash, exp).map_err(|e| fail(format!("INVALID({i}): {e}")))?;
            let mut rng = transcript::rng_from_beacon_params(hash, iterations);
            let prv_key = transcript::fr_from_rng::<C>(&mut rng);
            let g1_s = transcript::g1_from_rng::<C>(&mut rng);
            if g1_s != c.g1_s || (g1_s * prv_key).into_affine() != c.g1_sx {
                return Err(fail(format!(
                    "INVALID({i}): key of the beacon does not match"
                )));
            }
        }
        hash_pubkey(&mut accumulated, c);
        hashes.push(contribution_hash(c));
        cur_delta = c.delta_after;
    }
    if header.delta_g1 != cur_delta {
        return Err(fail("invalid delta1"));
    }
    Ok(hashes)
}

/// Both rescaled sections reduce to one G1 point each by a random linear combination, and
/// the pair then has to have the same ratio as the two `delta_2`s
/// (`zkey_verify_frominit.js:234-269`). One combination over both files with the *same*
/// scalars is what makes this a check rather than two unrelated sums.
fn check_l_section<C: CeremonyCurve>(
    init_body: &[u8],
    final_body: &[u8],
    delta_g2: &C::G2Affine,
    init_delta_g2: &C::G2Affine,
    rng: &mut CeremonyRng,
    msm: &C::Msm<'_>,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    if init_body.len() != final_body.len() {
        return Err(fail("L section does not match"));
    }
    let sg1 = C::SG1;
    progress.phase("checking section 8", Some((init_body.len() / sg1) as u64));
    let mut sums = RatioSums::<C>::default();
    for (k, (init, fin)) in init_body
        .chunks(CHECK_CHUNK * sg1)
        .zip(final_body.chunks(CHECK_CHUNK * sg1))
        .enumerate()
    {
        let scalars = l_scalars::<C::ScalarField>(rng, init.len() / sg1);
        let (init, fin) = (decode_g1::<C>(init)?, decode_g1::<C>(fin)?);
        in_group::<C>(&fin, "L", k * CHECK_CHUNK)?;
        sums.add(&init, &fin, &scalars, msm)?;
        progress.advance(fin.len() as u64);
    }
    sums.check(delta_g2, init_delta_g2)
}

/// Refuse `points`, which start at point `at` of the final key's section `what`, unless
/// every one is on the curve and in the order-r subgroup. The L and H checks end in a
/// pairing, which is blind to a component of order prime to `r`, and the L check's 32-bit
/// scalars reach the sum without any test of their bases, so nothing after this sees such
/// a point. The decoder tests neither.
fn in_group<C: CeremonyCurve>(
    points: &[C::G1Affine],
    what: &str,
    at: usize,
) -> Result<(), CeremonyError> {
    match C::first_unsafe_g1(points) {
        None => Ok(()),
        Some(i) => Err(unsafe_point(what, at + i)),
    }
}

fn unsafe_point(what: &str, index: usize) -> CeremonyError {
    fail(format!(
        "{what} section does not match: point {index} is off the curve or outside the order-r \
         subgroup"
    ))
}

/// `n` of the L check's scalars. 32 bits each, as snarkjs uses (`getRandomBytes(4*n)`):
/// a forged section would have to survive a random combination, and 32 bits of soundness
/// per check is snarkjs' choice, not something the port gets to tighten without
/// diverging.
fn l_scalars<F: PrimeField>(rng: &mut CeremonyRng, n: usize) -> Vec<F> {
    (0..n).map(|_| F::from(rng.next_u32())).collect()
}

/// The L check's two random combinations, one per file, summed a chunk at a time with
/// the same scalars on both sides.
struct RatioSums<C: CeremonyCurve> {
    init: C::G1,
    fin: C::G1,
    n: usize,
}

impl<C: CeremonyCurve> Default for RatioSums<C> {
    fn default() -> Self {
        Self {
            init: C::G1::zero(),
            fin: C::G1::zero(),
            n: 0,
        }
    }
}

impl<C: CeremonyCurve> RatioSums<C> {
    fn add(
        &mut self,
        init: &[C::G1Affine],
        fin: &[C::G1Affine],
        scalars: &[C::ScalarField],
        msm: &C::Msm<'_>,
    ) -> Result<(), CeremonyError> {
        self.init += C::msm_g1(msm, init, scalars)?;
        self.fin += C::msm_g1(msm, fin, scalars)?;
        self.n += scalars.len();
        Ok(())
    }

    /// An empty section has nothing to compare.
    fn check(
        &self,
        delta_g2: &C::G2Affine,
        init_delta_g2: &C::G2Affine,
    ) -> Result<(), CeremonyError> {
        if self.n > 0
            && !same_ratio::<C>(
                &self.init.into_affine(),
                &self.fin.into_affine(),
                delta_g2,
                init_delta_g2,
            )
        {
            return Err(fail("L section does not match"));
        }
        Ok(())
    }
}

/// The H check, the one part of `zkey verify` that is not a byte comparison or a single
/// ratio.
///
/// Section 9 holds `L_i(tau) * (tau^n - 1) / delta` on the odd half of the `2n`-th roots
/// of unity, so it cannot be compared against the ptau directly. snarkjs instead evaluates
/// a random polynomial two ways: once against `tauG1[i+n] - tauG1[i]` in the monomial
/// basis, and once against section 9 after pushing the same coefficients through the same
/// coset shift and forward transform (`zkey_verify_frominit.js:271-350`).
///
/// The last coefficient is forced to zero because the quotient polynomial has degree
/// `n - 2`, and the shift is `first = -2`, `inc = w_{2n}`, which is exactly the coset the
/// prover's H lands on.
///
/// That forced zero is also the only reason snarkjs works here at all. Its `tauG1[i + n]`
/// read runs to element `2n - 1` of a section holding `2n - 1` elements
/// (`zkey_verify_frominit.js:296`, a raw `fdPTau.read` at a computed offset), so on a key
/// whose `domainSize` equals the ptau's own it reads a G1 point out of the next section's
/// entry header. The point it decodes there is multiplied by the zero coefficient and
/// vanishes. We drop the term instead of reproducing the read: the sum is the same, and
/// unlike `hashHPoints` no hash is defined by the bytes.
///
/// `chunk` is the points a multiexp takes, and with `slab` the scalars never sit in RAM
/// whole: they go to a scratch file in `dir` as they are drawn and through
/// [`spill::scalar_ntt`], `slab` of them at a time. Both sums are the same points either
/// way.
#[allow(clippy::too_many_arguments)]
fn check_h_section<C: CeremonyCurve>(
    ptau: &Input,
    h_body: &[u8],
    domain_size: usize,
    delta_g2: &C::G2Affine,
    init_delta_g2: &C::G2Affine,
    rng: &mut CeremonyRng,
    msm: &C::Msm<'_>,
    (chunk, slab): (usize, Option<usize>),
    dir: &Path,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    let sg1 = C::SG1;
    let ptau = Ptau::<C>::open_io(ptau)?;
    if ptau.domain() < domain_size {
        return Err(CeremonyError::PtauTooSmall {
            needed: crate::floor_log2(domain_size as u64),
            have: ptau.power(),
        });
    }
    let n = domain_size - 1;
    // A multiexp over the ptau's differences and one over the section, by the point.
    progress.phase("checking section 9", Some((n + domain_size) as u64));
    let hi = ptau.section_elements(crate::ptau::S_TAU_G1, sg1, domain_size, n)?;
    let lo = ptau.section_elements(crate::ptau::S_TAU_G1, sg1, 0, n)?;
    // `sum (tauG1[i + n] - tauG1[i]) coeffs[i - at]` over the coefficients from `at`.
    let tau_sum = |at: usize, coeffs: &[C::ScalarField]| -> Result<C::G1, CeremonyError> {
        let to = at + coeffs.len();
        let (hi, lo) = (&hi[at * sg1..to * sg1], &lo[at * sg1..to * sg1]);
        let (hi, lo) = (decode_g1::<C>(hi)?, decode_g1::<C>(lo)?);
        let diff = crate::setup::g1_differences::<C>(&hi, &lo);
        // Under a bound the multiexp takes these with no check of its own, and its
        // additions need points of the curve.
        if C::H_COEFF_BOUND.is_some() {
            if let Some(i) = diff.par_iter().position_first(|p| !p.is_on_curve()) {
                return Err(CeremonyError::malformed(
                    crate::ptau::S_TAU_G1,
                    format!(
                        "tauG1 powers {0} and {1} are not both on the curve",
                        at + i,
                        at + i + domain_size
                    ),
                ));
            }
        }
        let sum = C::msm_g1(msm, &diff, coeffs)?;
        progress.advance(coeffs.len() as u64);
        Ok(sum)
    };
    // `Fr.w[power+1]`: a primitive `2n`-th root, so `inc^i` walks the odd coset the H
    // bases live on. The `power >= Fr.s` branch snarkjs also has is unreachable here,
    // because a domain above 2^28 has no `Domain` to build in the first place.
    let domain = Domain::<C>::new(domain_size)
        .map_err(|_| CeremonyError::CircuitTooBig(crate::floor_log2(domain_size as u64)))?;
    let double = Domain::<C>::new(domain_size * 2)
        .map_err(|_| CeremonyError::CircuitTooBig(domain.log_size() + 1))?;
    let first = -C::ScalarField::from(2u64);
    if Some(h_body.len()) != domain_size.checked_mul(sg1) {
        return Err(fail("invalid H section size"));
    }

    // Below 2^128 rather than uniform in Fr, as the random check's scalars are: a section
    // that differs from the right one makes `r1 - r2` a nonzero linear form in the
    // coefficients, which one drawn this way zeroes with probability at most 2^-128. Half
    // the bits halve the multiexp against the ptau, whose upper windows are then empty;
    // the transformed side is full width either way. Where the curve sets a bound under
    // 2^128 ([`CeremonyCurve::H_COEFF_BOUND`], 2^127.4 on BLS12-381) they are uniform below
    // that and the probability is one over it.
    let mut r1 = C::G1::zero();
    let mut r2 = C::G1::zero();
    if let Some(slab) = slab {
        // 16 bytes hold a coefficient under either bound.
        let fr = size_of::<<C::ScalarField as PrimeField>::BigInt>();
        let file = spill::ScalarFile::create(dir, domain_size, 16, (domain_size * fr) as u64)?;
        for at in (0..domain_size).step_by(chunk) {
            let m = chunk.min(domain_size - at);
            let mut coeffs = h_coefficients::<C>(rng, m);
            if at + m == domain_size {
                coeffs[m - 1] = C::ScalarField::zero();
            }
            file.write(at, &coeffs)?;
            r1 += tau_sum(at, &coeffs[..m.min(n - at)])?;
            drop(coeffs);
            spill::release_freed();
        }
        spill::scalar_ntt(
            domain_size,
            domain.group_gen(),
            Some((first, double.group_gen())),
            &file,
            C::new_ntt,
            // A length a domain of `domain_size` divides into has a domain of its own.
            |ntt, a| {
                if let Ok(d) = Domain::<C>::new(a.len()) {
                    C::ntt_forward(ntt, &d, a)
                }
            },
            slab,
            chunk,
            dir,
            |runs, s| {
                let mut bytes = Vec::with_capacity(s.len() * sg1);
                for r in runs.ranges() {
                    bytes.extend_from_slice(&h_body[r.start * sg1..r.end * sg1]);
                }
                let h = decode_g1::<C>(&bytes)?;
                drop(bytes);
                if let Some(i) = C::first_unsafe_g1(&h) {
                    return Err(unsafe_point("H", runs.element(i)));
                }
                r2 += C::msm_g1_in_subgroup(msm, &h, s)?;
                progress.advance(h.len() as u64);
                drop(h);
                spill::release_freed();
                Ok(())
            },
        )?;
    } else {
        // Under a limit that asked for the smaller chunk, what the draw and each stage
        // freed leaves the footprint before the next stage's comes in.
        let release = || {
            if chunk < CHECK_CHUNK {
                spill::release_freed();
            }
        };
        let mut coeffs = h_coefficients::<C>(rng, domain_size);
        coeffs[domain_size - 1] = C::ScalarField::zero();
        release();
        for (k, coeffs) in coeffs[..n].chunks(chunk).enumerate() {
            r1 += tau_sum(k * chunk, coeffs)?;
        }
        release();
        let shifted = C::coset_ntt(&domain, first, double.group_gen(), coeffs);
        release();
        for (k, (h, s)) in h_body
            .chunks(chunk * sg1)
            .zip(shifted.chunks(chunk))
            .enumerate()
        {
            let h = decode_g1::<C>(h)?;
            in_group::<C>(&h, "H", k * chunk)?;
            r2 += C::msm_g1_in_subgroup(msm, &h, s)?;
            progress.advance(h.len() as u64);
        }
    }
    if !same_ratio::<C>(
        &r1.into_affine(),
        &r2.into_affine(),
        delta_g2,
        init_delta_g2,
    ) {
        return Err(fail("H section does not match"));
    }
    Ok(())
}

fn decode_g1<C: CeremonyCurve>(body: &[u8]) -> Result<Vec<C::G1Affine>, FormatError> {
    binfile::decode_records(body, C::SG1, C::G1Affine::identity(), |_, b| {
        binfile::g1::<C>(b)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::BigInteger;

    /// BLS12-381's H coefficients are below the GLV eigenvalue, where the multiexp takes
    /// no endomorphism; BN254 sets no bound and keeps its 128 bits.
    #[test]
    fn h_coefficients_stay_under_the_curve_bound() {
        use snarkrs_field::bls12_381::point::GLV_LAMBDA;
        let low = |x: ark_ff::BigInt<4>| {
            assert!(x.0[2] == 0 && x.0[3] == 0);
            u128::from(x.0[1]) << 64 | u128::from(x.0[0])
        };
        let mut rng = CeremonyRng::from_seed_words([7; 8]);
        let bls = h_coefficients::<Bls12_381>(&mut rng, 4096);
        assert!(bls.iter().all(|k| low(k.into_bigint()) < GLV_LAMBDA));
        // Uniform below the bound: some land in its top eighth.
        assert!(bls
            .iter()
            .any(|k| low(k.into_bigint()) > GLV_LAMBDA / 8 * 7));
        let bn = h_coefficients::<Bn254>(&mut rng, 4096);
        assert!(bn.iter().any(|k| low(k.into_bigint()) >> 127 == 1));
        assert!(bn.iter().all(|k| k.into_bigint().num_bits() <= 128));
    }

    mod multiplier {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/multiplier.rs"
        ));
    }

    /// A key fresh from setup, one with a beacon, one with a contribution under it, on both
    /// curves; and a file that is not a groth16 key, whose section 10 is not one either.
    #[test]
    fn a_keys_phase_2_is_nothing_beacons_or_a_contribution() {
        fn check<C: CeremonyCurve>() {
            use crate::{phase1, prepare, setup};
            let dir = format!("snarkrs-phase2-{:?}-{}", C::ID, std::process::id());
            let dir = std::env::temp_dir().join(dir);
            std::fs::create_dir_all(&dir).unwrap();
            let at = |name: &str| dir.join(name);
            std::fs::write(at("r1cs"), multiplier::r1cs(C::ID)).unwrap();
            phase1::ptau_new::<C>(3, &at("new")).unwrap();
            let options = prepare::PrepareOptions::default();
            let fft = C::cpu_group_fft();
            prepare::prepare_phase2::<C>(&at("new"), &at("ptau"), fft, &options).unwrap();
            let (msm, options) = (C::cpu_msm(), setup::SetupOptions::default());
            setup::setup::<C>(&at("r1cs"), &at("ptau"), &at("0"), msm.as_ref(), &options).unwrap();
            let contribute = |from: &str, to: &str, source| {
                let (key, options) = (C::cpu_key_scale(), ContributeOptions::default());
                contribute_with::<C>(&at(from), &at(to), None, source, key, &options).unwrap();
            };
            let beacon = || KeySource::Beacon {
                hash: &[7; 32],
                exp: 10,
            };
            contribute("0", "beacon", beacon());
            contribute("0", "entropy", KeySource::Entropy("x"));
            contribute("entropy", "both", beacon());
            use ContributionKind::{Beacon, Contribute};
            for (key, record, kinds) in [
                ("0", Phase2Record::Empty, &[][..]),
                ("beacon", Phase2Record::BeaconsOnly, &[Beacon]),
                ("entropy", Phase2Record::Contributed, &[Contribute]),
                ("both", Phase2Record::Contributed, &[Contribute, Beacon]),
            ] {
                assert_eq!(phase2_record(&at(key)).unwrap(), record, "{key}");
                assert_eq!(contribution_kinds::<C>(&at(key)).unwrap(), kinds, "{key}");
            }
            // Section 1 comes first: its id at 12, its size at 16, its one u32 at 24.
            let mut key = std::fs::read(at("both")).unwrap();
            assert_eq!(key[12..16], 1u32.to_le_bytes());
            key[24..28].copy_from_slice(&2u32.to_le_bytes());
            std::fs::write(at("plonk"), key).unwrap();
            let e = phase2_record(&at("plonk")).unwrap_err().to_string();
            assert!(e.contains("protocol"), "{e}");
            assert!(phase2_record(&at("missing")).is_err());
            std::fs::remove_dir_all(&dir).unwrap();
        }
        check::<Bn254>();
        check::<Bls12_381>();
    }
}
