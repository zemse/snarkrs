//! Phase 1 without a `.ptau` in the contributor's hands: `powersoftau export challenge`,
//! `powersoftau challenge contribute` and `powersoftau import response`.
//!
//! This is the Zcash-style exchange. The coordinator exports a challenge, a contributor
//! who never sees the `.ptau` turns it into a response, and the coordinator imports that
//! response as a new contribution record. Both files are headerless concatenations in the
//! same section order as the `.ptau` (2, 3, 4, 5, 6), and they use the two encodings the
//! ptau body never does:
//!
//! * a **challenge** is the previous response hash, then every point **uncompressed**
//!   (non-Montgomery big-endian, G2 `c1` first), so its BLAKE2b-512 digest is by
//!   construction the `nextChallenge` the ptau already stores
//!   (`powersoftau_export_challenge.js:37-57`);
//! * a **response** is the hash of the whole challenge file, then every point
//!   **compressed**, then the 768-byte pubkey uncompressed
//!   (`powersoftau_challenge_contribute.js:93-109`). Its digest is the contribution's
//!   response hash.
//!
//! The contribution arithmetic, the key and the RNG are [`crate::phase1`]'s and
//! [`crate::transcript`]'s; what is new here is framing and three details of `import`:
//!
//! * the response hash absorbs the compressed points in `import`'s chunking, not
//!   `contribute`'s: `floor(2^24 / sG)` points per update when importing the points and
//!   `floor(2^24 / scG)` with `-nopoints` (`powersoftau_import.js:148`, `:184`). The
//!   digest does not care, but `partialHash` stores the block buffer's stale tail, so the
//!   `.ptau` bytes do (see [`crate::transcript::Transcript::update`]);
//! * `-nopoints` writes only sections 1 and 7 and stores a `nextChallenge` of 64 `0xff`
//!   bytes. The next import onto such a file adopts whatever previous hash the response
//!   claims and **rewrites the previous record's `nextChallenge`** with it
//!   (`powersoftau_import.js:68-71`), so section 7 is patched rather than copied verbatim;
//! * the header is rewritten with `ceremonyPower = power` (`writePTauHeader` with no third
//!   argument, `:64`), so importing onto a truncated file loses its ceremony power, as it
//!   does in snarkjs.
//!
//! `-nocheck` changes nothing in 0.8.1: `cli.js:805-808` consults it only after an import
//! that returned a falsy challenge, which never happens, and then reaches a `// TODO
//! Verify`. There is no parameter for it here.

use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use ark_ec::short_weierstrass::Affine;
use blake2::{Blake2b512, Digest as _};
use rayon::prelude::*;
use snarkrs_formats::io::{Draft, Reader};
use snarkrs_msm::KeyScale;

use crate::memory::Custody;
use crate::phase1::{self, Phase1Report, PTAU_NEW_SECTIONS};
use crate::progress::{point_work, work_of, ContributeOptions, ProgressSink};
use crate::ptau::{self, contribution_prefix_bytes, Ptau, PtauContribution, PtauHeader};
use crate::secret::Powers;
use crate::transcript::{
    self, g1_from_uncompressed, g2_from_uncompressed, get_g2_sp, ptau_pubkey_bytes, Digest,
    PtauPubKey, PtauPubKeys, Transcript, PERSONALIZATION_ALPHA, PERSONALIZATION_BETA,
    PERSONALIZATION_TAU,
};
use crate::write::BinFileWriter;
use crate::{
    CeremonyCurve, CeremonyError, ContributionKind, ContributionParams, Group, Input, KeySource,
    Output, Seed, G1, G2,
};

/// The `nextChallenge` a `-nopoints` import stores, since without the points there is
/// nothing to hash (`powersoftau_import.js:28-29`).
pub const NO_HASH: Digest = [0xff; 64];

/// `nSections` of a `-nopoints` import: the header and the contributions, nothing else
/// (`powersoftau_import.js:63`).
pub const PTAU_NOPOINTS_SECTIONS: u32 = 2;

/// Bytes of the digest that opens both files.
const HASH_BYTES: usize = 64;

/// Offset of `nextChallenge` inside a stored record on BN254: it sits just before `type`
/// and `paramLength`, the record's last two fixed u32s.
#[cfg(test)]
const NEXT_CHALLENGE_OFFSET: usize = crate::ptau::CONTRIBUTION_PREFIX_BYTES - 8 - HASH_BYTES;

/// [`NEXT_CHALLENGE_OFFSET`] on `C`.
const fn next_challenge_offset<C: CeremonyCurve>() -> usize {
    contribution_prefix_bytes::<C>() - 8 - HASH_BYTES
}

/// Points per chunk when streaming a challenge or response. Only digests are taken over
/// these, so the size is a buffering choice; it is `floor(2^20 / sG)`, a megabyte of
/// uncompressed points.
const fn stream_chunk(sg: usize) -> usize {
    (1 << 20) / sg
}

/// What `export challenge` read out of the ptau.
#[derive(Clone, Debug)]
pub struct ExportedChallenge {
    /// The first 64 bytes of the challenge: the last contribution's response hash, or
    /// `blake2b512("")` for a fresh file. snarkjs prints it as "Last Response Hash".
    pub last_response_hash: Digest,
    /// The challenge file's digest, equal to the ptau's `nextChallenge`. snarkjs prints it
    /// as "New Challenge Hash".
    pub challenge_hash: Digest,
}

/// Write the challenge for the next contribution to `ptau`, on `C`. Backs `snarkjs
/// powersoftau export challenge`.
///
/// Fails when the digest of what was written is not the `nextChallenge` the ptau
/// declares: the points were changed after the record that hashed them. snarkjs leaves
/// that file at `out`; here it is discarded and an existing `out` is left as it was.
#[cfg(not(target_family = "wasm"))]
pub fn export_challenge<C: CeremonyCurve>(
    ptau: &Path,
    out: &Path,
) -> Result<ExportedChallenge, CeremonyError> {
    export_challenge_io::<C>(ptau, out)
}

/// [`export_challenge`] of files at a path or in memory.
pub fn export_challenge_io<'o, C: CeremonyCurve>(
    ptau: impl Into<Input>,
    out: impl Into<Output<'o>>,
) -> Result<ExportedChallenge, CeremonyError> {
    let ptau = ptau.into();
    (out.into()).write_buffered(|w| export_challenge_inner::<C>(&ptau, w))
}

fn export_challenge_inner<C: CeremonyCurve>(
    ptau: &Input,
    w: &mut BufWriter<Draft>,
) -> Result<ExportedChallenge, CeremonyError> {
    let file = Ptau::<C>::open_io(ptau)?;
    let n = file.domain();
    let contributions = file.contributions()?;
    let (last_response_hash, declared) = match contributions.last() {
        None => (
            transcript::blake2b512(b""),
            phase1::first_challenge_hash::<C>(file.power()),
        ),
        Some(c) => (
            c.response_hash_at(file.header().ceremony_power)?,
            c.next_challenge,
        ),
    };

    w.get_mut().reserve(file.accumulator_bytes())?;
    let mut h = Blake2b512::new();
    w.write_all(&last_response_hash)?;
    h.update(last_response_hash);
    export_section::<C, G1>(&file, ptau::S_TAU_G1, n * 2 - 1, w, &mut h)?;
    export_section::<C, G2>(&file, ptau::S_TAU_G2, n, w, &mut h)?;
    export_section::<C, G1>(&file, ptau::S_ALPHA_TAU_G1, n, w, &mut h)?;
    export_section::<C, G1>(&file, ptau::S_BETA_TAU_G1, n, w, &mut h)?;
    export_section::<C, G2>(&file, ptau::S_BETA_G2, 1, w, &mut h)?;
    let challenge_hash: Digest = h.finalize().into();

    if challenge_hash != declared {
        return Err(CeremonyError::Verification(
            "ptau file is corrupted: the calculated challenge hash does not match the declared one"
                .into(),
        ));
    }
    Ok(ExportedChallenge {
        last_response_hash,
        challenge_hash,
    })
}

/// One ptau section, LEM on disk, written and hashed uncompressed.
fn export_section<C: CeremonyCurve, G: Group<C>>(
    file: &Ptau<C>,
    id: u32,
    n_points: usize,
    w: &mut impl Write,
    h: &mut Blake2b512,
) -> Result<(), CeremonyError> {
    let chunk = stream_chunk(G::SG).min(n_points.max(1));
    let mut u = vec![0u8; chunk * G::SG];
    let mut done = 0usize;
    while done < n_points {
        let n = (n_points - done).min(chunk);
        let lem = file.section_elements(id, G::SG, done, n)?;
        let out = &mut u[..n * G::SG];
        lem.par_chunks_exact(G::SG)
            .zip(out.par_chunks_exact_mut(G::SG))
            .try_for_each(|(src, dst)| -> Result<(), CeremonyError> {
                G::encode_uncompressed(&G::decode_lem(src)?, dst);
                Ok(())
            })?;
        w.write_all(out)?;
        h.update(&*out);
        done += n;
    }
    Ok(())
}

/// What `challenge contribute` produced.
#[derive(Clone, Debug)]
pub struct ChallengeResponse {
    pub power: u32,
    /// The challenge's first 64 bytes, "Claimed Previous Response Hash".
    pub claimed_previous_response: Digest,
    /// The whole challenge file's digest, "Current Challenge Hash", and the first 64
    /// bytes of the response.
    pub challenge_hash: Digest,
    /// "Contribution Response Hash", the value the contributor publishes.
    pub response_hash: Digest,
}

/// The power a challenge of `size` bytes on `C` was exported at, or `None` when no power
/// gives that size: `64 + (2n-1) sG1 + n sG2 + 2n sG1 + sG2`, solved for `n`
/// (`powersoftau_challenge_contribute.js:49-59`).
pub(crate) fn challenge_power<C: CeremonyCurve>(size: u64) -> Option<u32> {
    let per = (4 * C::SG1 + C::SG2) as u64;
    let num = (size + C::SG1 as u64).checked_sub((HASH_BYTES + C::SG2) as u64)?;
    if num % per != 0 {
        return None;
    }
    let n = num / per;
    n.is_power_of_two().then(|| n.trailing_zeros())
}

/// Bytes of a response on `C` at `power`, the size `import response` insists on
/// (`powersoftau_import.js:45-53`).
pub(crate) fn response_bytes<C: CeremonyCurve>(power: u32) -> u64 {
    let n = 1u64 << power;
    (HASH_BYTES + ptau_pubkey_bytes::<C>() + C::SCG2) as u64
        + (2 * n - 1) * C::SCG1 as u64
        + n * C::SCG2 as u64
        + 2 * n * C::SCG1 as u64
}

/// Contribute to the challenge at `challenge` with the key `source` gives, writing the
/// response to `response`. Backs `snarkjs powersoftau challenge contribute`.
/// A [`KeySource::Beacon`] is refused: the format records no kind, and snarkjs has no
/// beacon form of the command. [`KeySource::Rng`] is the hook a run is held against
/// snarkjs' bytes with.
#[cfg(not(target_family = "wasm"))]
pub fn challenge_contribute<C: CeremonyCurve>(
    challenge: &Path,
    response: &Path,
    source: KeySource<'_>,
    scale: &dyn KeyScale<C>,
) -> Result<ChallengeResponse, CeremonyError> {
    challenge_contribute_with(challenge, response, source, scale, &Default::default())
}

/// [`challenge_contribute`] under `options`.
#[cfg(not(target_family = "wasm"))]
pub fn challenge_contribute_with<C: CeremonyCurve>(
    challenge: &Path,
    response: &Path,
    source: KeySource<'_>,
    scale: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<ChallengeResponse, CeremonyError> {
    challenge_contribute_io::<C>(challenge, response, source, scale, options)
}

/// [`challenge_contribute_with`] of files at a path or in memory.
pub fn challenge_contribute_io<'o, C: CeremonyCurve>(
    challenge: impl Into<Input>,
    response: impl Into<Output<'o>>,
    source: KeySource<'_>,
    scale: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<ChallengeResponse, CeremonyError> {
    let seed = source.secret_seed("powersoftau challenge contribute")?;
    let challenge = challenge.into();
    (response.into())
        .write_buffered(|w| challenge_contribute_inner::<C>(&challenge, w, seed, scale, options))
}

/// What a challenge file says it is, read off its size and its first 64 bytes. The hash that
/// names the state it carries is the whole file's: [`challenge_hash`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChallengeInfo {
    pub power: u32,
    /// The response hash the file claims to follow, that of the last contribution.
    pub claimed_previous_response: Digest,
}

/// [`ChallengeInfo`] of the challenge at `challenge`.
pub fn challenge_info<C: CeremonyCurve>(
    challenge: impl Into<Input>,
) -> Result<ChallengeInfo, CeremonyError> {
    let challenge = challenge.into();
    let mut input = challenge.reader()?;
    let power = checked_power::<C>(&input)?;
    let mut claimed_previous_response = [0u8; HASH_BYTES];
    input.read_exact(&mut claimed_previous_response)?;
    Ok(ChallengeInfo {
        power,
        claimed_previous_response,
    })
}

/// snarkjs' "Current Challenge Hash" of the challenge at `challenge`, BLAKE2b-512 of all of
/// it: what [`ContributeOptions::expecting`] takes for [`challenge_contribute`], and what
/// `contribution_state` gives for the ptau it was exported from.
pub fn challenge_hash(
    challenge: impl Into<Input>,
    progress: &ProgressSink,
) -> Result<Digest, CeremonyError> {
    let challenge = challenge.into();
    let mut input = challenge.reader()?;
    hash_challenge(&mut input, progress)
}

fn hash_challenge(
    input: &mut Reader<'_>,
    progress: &ProgressSink,
) -> Result<Digest, CeremonyError> {
    progress.phase("hashing the challenge", Some(input.total_len()?));
    let mut h = Blake2b512::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let got = input.read(&mut buf)?;
        if got == 0 {
            break;
        }
        h.update(&buf[..got]);
        progress.advance(got as u64);
    }
    Ok(h.finalize().into())
}

/// The power of the challenge `input` reads, by its size.
fn checked_power<C: CeremonyCurve>(input: &Reader<'_>) -> Result<u32, CeremonyError> {
    let power = challenge_power::<C>(input.total_len()?)
        .ok_or_else(|| CeremonyError::BadParams("invalid challenge file size".into()))?;
    phase1::check_power(power)?;
    Ok(power)
}

fn challenge_contribute_inner<C: CeremonyCurve>(
    challenge: &Input,
    w: &mut BufWriter<Draft>,
    seed: Seed<'_>,
    scale: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<ChallengeResponse, CeremonyError> {
    let progress = &options.progress;
    let mut input = challenge.reader()?;
    let power = checked_power::<C>(&input)?;

    // The key is bound to the digest of the whole file, so it takes a pass of its own
    // before the first point can be transformed.
    let challenge_hash = hash_challenge(&mut input, progress)?;
    options.check_state(&challenge_hash)?;
    input.seek(SeekFrom::Start(0))?;
    let mut claimed_previous_response = [0u8; HASH_BYTES];
    input.read_exact(&mut claimed_previous_response)?;

    w.get_mut().reserve(response_bytes::<C>(power))?;
    let mut rh = Blake2b512::new();
    w.write_all(&challenge_hash)?;
    rh.update(challenge_hash);

    let custody = Custody::of::<C>(true, &seed, options, scale)?;
    let (mut powers, pubkeys) = Powers::<C>::draw(&custody, scale, seed, &challenge_hash)?;
    let n = 1usize << power;
    let work = point_work(4 * n - 1, false) + point_work(n + 1, true);
    progress.phase(phase1::SCALING, Some(work));
    {
        let mut io = (&mut input, &mut *w, &mut rh);
        let (powers, p) = (&mut powers, progress);
        apply_key_section::<C, G1>(&mut io, powers, 0, n * 2 - 1, "tauG1", p)?;
        apply_key_section::<C, G2>(&mut io, powers, 1, n, "tauG2", p)?;
        apply_key_section::<C, G1>(&mut io, powers, 2, n, "alphaTauG1", p)?;
        apply_key_section::<C, G1>(&mut io, powers, 3, n, "betaTauG1", p)?;
        apply_key_section::<C, G2>(&mut io, powers, 4, 1, "betaG2", p)?;
    }
    drop(powers);
    custody.close()?;

    let pubkey = transcript::write_ptau_pubkey::<C>(&pubkeys, false);
    w.write_all(&pubkey)?;
    rh.update(pubkey);
    Ok(ChallengeResponse {
        power,
        claimed_previous_response,
        challenge_hash,
        response_hash: rh.finalize().into(),
    })
}

/// `applyKeyToChallengeSection` with `COMPRESSED` output (`mpc_applykey.js:55-77`): read
/// uncompressed, scale the points of section `i` of the five by their powers, write and hash
/// compressed.
fn apply_key_section<C: CeremonyCurve, G: Group<C>>(
    (input, w, h): &mut (&mut Reader<'_>, &mut BufWriter<Draft>, &mut Blake2b512),
    powers: &mut Powers<'_, C>,
    i: usize,
    n_points: usize,
    what: &str,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    let chunk = stream_chunk(G::SG).min(n_points.max(1));
    let mut u = vec![0u8; chunk * G::SG];
    let mut c = vec![0u8; chunk * G::SCG];
    let mut done = 0usize;
    while done < n_points {
        let n = (n_points - done).min(chunk);
        let raw = &mut u[..n * G::SG];
        input.read_exact(raw)?;
        let mut points = raw
            .par_chunks_exact(G::SG)
            .map(G::decode_uncompressed)
            .collect::<Result<Vec<Affine<G::Config>>, _>>()?;
        crate::secret::check_finite(&points, 0, what, done)?;
        crate::secret::check::<C, G>(&points, 0, what, done)?;
        powers.scale::<G>(i, done == 0, &mut points)?;
        let out = &mut c[..n * G::SCG];
        points
            .par_iter()
            .zip(out.par_chunks_exact_mut(G::SCG))
            .for_each(|(p, dst)| G::encode_compressed(p, dst));
        w.write_all(out)?;
        h.update(&*out);
        progress.advance(work_of::<C, G>(n));
        done += n;
    }
    Ok(())
}

/// Points per response-hash update in `import`, which is what fixes `partialHash`'s stale
/// tail: `floor(2^24 / sG)` when the points are imported, `floor(2^24 / scG)` when they
/// are not (`powersoftau_import.js:148`, `:184`).
const fn import_chunk(sg: usize, scg: usize, import_points: bool) -> usize {
    if import_points {
        (1 << 24) / sg
    } else {
        (1 << 24) / scg
    }
}

/// Import the response at `response` onto `ptau_in`, on `C`, writing `ptau_out` with a new
/// contribution record. Backs `snarkjs powersoftau import response`; `import_points =
/// false` is its `-nopoints`.
#[cfg(not(target_family = "wasm"))]
pub fn import_response<C: CeremonyCurve>(
    ptau_in: &Path,
    response: &Path,
    ptau_out: &Path,
    name: Option<&str>,
    import_points: bool,
) -> Result<Phase1Report, CeremonyError> {
    let options = ContributeOptions::default();
    import_response_with::<C>(ptau_in, response, ptau_out, name, import_points, &options)
}

/// [`import_response`] under `options`.
#[cfg(not(target_family = "wasm"))]
pub fn import_response_with<C: CeremonyCurve>(
    ptau_in: &Path,
    response: &Path,
    ptau_out: &Path,
    name: Option<&str>,
    import_points: bool,
    options: &ContributeOptions,
) -> Result<Phase1Report, CeremonyError> {
    import_response_io::<C>(ptau_in, response, ptau_out, name, import_points, options)
}

/// [`import_response_with`] of files at a path or in memory.
pub fn import_response_io<'o, C: CeremonyCurve>(
    ptau_in: impl Into<Input>,
    response: impl Into<Input>,
    ptau_out: impl Into<Output<'o>>,
    name: Option<&str>,
    import_points: bool,
    options: &ContributeOptions,
) -> Result<Phase1Report, CeremonyError> {
    let (old, response, progress) = (ptau_in.into(), response.into(), &options.progress);
    (ptau_out.into()).write(|draft| {
        import_response_inner::<C>(&old, &response, draft, name, import_points, progress)
    })
}

fn import_response_inner<C: CeremonyCurve>(
    ptau_in: &Input,
    response: &Input,
    ptau_out: Draft,
    name: Option<&str>,
    import_points: bool,
    progress: &ProgressSink,
) -> Result<(Phase1Report, Draft), CeremonyError> {
    let old = Ptau::<C>::open_io(ptau_in)?;
    let power = old.power();
    phase1::check_power(power)?;
    let n = 1usize << power;
    // `if (name)`: an empty name is no name.
    let params = ContributionParams {
        name: name.filter(|s| !s.is_empty()).map(str::to_owned),
        ..Default::default()
    };
    params.encode()?;

    let mut resp = response.reader()?;
    if resp.total_len()? != response_bytes::<C>(power) {
        return Err(CeremonyError::BadParams(
            "size of the contribution is invalid".into(),
        ));
    }

    let (n_prior, mut prior_records, last_record) = prior_records(&old)?;
    let mut last_challenge = old.last_challenge()?;
    let mut previous = [0u8; HASH_BYTES];
    resp.read_exact(&mut previous)?;
    if last_challenge == NO_HASH {
        // Only a `-nopoints` import stores this, and only on the record it appended, so
        // `last_record` is that record.
        last_challenge = previous;
        if let Some(at) = last_record {
            let off = next_challenge_offset::<C>();
            prior_records[at + off..at + off + HASH_BYTES].copy_from_slice(&previous);
        }
    }
    if previous != last_challenge {
        return Err(CeremonyError::Verification(
            "wrong contribution: this contribution is not based on the previous hash".into(),
        ));
    }

    let mut w = BinFileWriter::on(
        ptau_out,
        ptau::PTAU_MAGIC,
        ptau::PTAU_MAX_VERSION,
        if import_points {
            PTAU_NEW_SECTIONS
        } else {
            PTAU_NOPOINTS_SECTIONS
        },
    )?;
    if import_points {
        w.reserve(phase1::point_bytes::<C>(power) + phase1::RECORD_ROOM)?;
    }
    phase1::write_header::<C>(&mut w, power, power)?;

    let mut hasher = Transcript::new();
    hasher.update(&previous);
    let mut io = ImportIo {
        resp: &mut resp,
        w: &mut w,
        hasher: &mut hasher,
        import_points,
        progress,
    };
    let work = point_work(4 * n - 1, false) + point_work(n + 1, true);
    progress.phase("importing the response", Some(work));
    let tau_g1 = io.section::<C, G1>(ptau::S_TAU_G1, n * 2 - 1, 1)?;
    let tau_g2 = io.section::<C, G2>(ptau::S_TAU_G2, n, 1)?;
    let alpha_g1 = io.section::<C, G1>(ptau::S_ALPHA_TAU_G1, n, 0)?;
    let beta_g1 = io.section::<C, G1>(ptau::S_BETA_TAU_G1, n, 0)?;
    let beta_g2 = io.section::<C, G2>(ptau::S_BETA_G2, 1, 0)?;

    let partial_hash = hasher.partial_hash();
    let mut key_bytes = vec![0u8; ptau_pubkey_bytes::<C>()];
    resp.read_exact(&mut key_bytes)?;
    hasher.update(&key_bytes);
    let response_hash = hasher.finalize();
    let pubkeys = read_uncompressed_pubkey::<C>(&key_bytes, &last_challenge)?;

    let next_challenge = if import_points {
        let mut next = Transcript::new();
        next.update(&response_hash);
        let mut at = ptau::PREAMBLE_BYTES + ptau::SECTION_FRAMING + PtauHeader::bytes::<C>() as u64;
        let mut back = w.reader()?;
        progress.phase(
            phase1::NEXT_CHALLENGE,
            Some(phase1::point_bytes::<C>(power)),
        );
        let (sg1, sg2) = (C::SG1, C::SG2);
        for (sg, count) in [(sg1, n * 2 - 1), (sg2, n), (sg1, n), (sg1, n), (sg2, 1)] {
            at += ptau::SECTION_FRAMING;
            if sg == sg1 {
                phase1::hash_section_u::<C, G1>(&mut back, at, count, &mut next, progress)?;
            } else {
                phase1::hash_section_u::<C, G2>(&mut back, at, count, &mut next, progress)?;
            }
            at += (count * sg) as u64;
        }
        next.finalize()
    } else {
        NO_HASH
    };

    let record = PtauContribution::<C> {
        tau_g1,
        tau_g2,
        alpha_g1,
        beta_g1,
        beta_g2,
        pubkeys,
        partial_hash,
        next_challenge,
        kind: ContributionKind::Contribute,
        params,
    };
    w.start_section(ptau::S_CONTRIBUTIONS)?;
    w.write_u32(n_prior + 1)?;
    w.write_bytes(&prior_records)?;
    w.write_bytes(&record.encode())?;
    w.end_section()?;
    let draft = w.into_draft()?;

    let report = Phase1Report {
        index: n_prior as usize + 1,
        kind: ContributionKind::Contribute,
        response_hash,
        next_challenge,
    };
    Ok((report, draft))
}

/// Section 7's record count, its records as stored, and the offset of the last record
/// within them. Records are carried forward byte for byte, as `contribute` does, except
/// for the one `nextChallenge` a `-nopoints` predecessor forces [`import_response`] to
/// rewrite.
fn prior_records<C: CeremonyCurve>(
    old: &Ptau<C>,
) -> Result<(u32, Vec<u8>, Option<usize>), CeremonyError> {
    let prefix = contribution_prefix_bytes::<C>();
    let section = old.section(ptau::S_CONTRIBUTIONS)?;
    let bad = |why: &str| CeremonyError::malformed(ptau::S_CONTRIBUTIONS, why.to_owned());
    let count = u32::from_le_bytes(
        section
            .get(..4)
            .ok_or_else(|| bad("section is empty"))?
            .try_into()
            .expect("four bytes"),
    );
    let records = &section[4..];
    let mut at = 0usize;
    let mut last = None;
    for _ in 0..count {
        let head = records
            .get(at..at + prefix)
            .ok_or_else(|| bad("record runs past the section"))?;
        let param_len =
            u32::from_le_bytes(head[prefix - 4..].try_into().expect("four bytes")) as usize;
        last = Some(at);
        at += prefix + param_len;
    }
    if at != records.len() {
        return Err(bad("records do not fill the section"));
    }
    Ok((count, records.to_vec(), last))
}

/// `fromPtauPubKeyRpr(buff, 0, curve, false)`: the response's nine points, uncompressed.
/// The three `g2_sp` are not in the file and are derived from the challenge the response
/// answers, as a read of the stored record would.
fn read_uncompressed_pubkey<C: CeremonyCurve>(
    bytes: &[u8],
    challenge: &Digest,
) -> Result<PtauPubKeys<C>, CeremonyError> {
    let (sg1, sg2) = (C::SG1, C::SG2);
    let g1 = |i: usize| g1_from_uncompressed::<C>(&bytes[i * sg1..(i + 1) * sg1]);
    let g2 =
        |i: usize| g2_from_uncompressed::<C>(&bytes[6 * sg1 + i * sg2..6 * sg1 + (i + 1) * sg2]);
    let key = |g1_s: C::G1Affine, g1_sx: C::G1Affine, g2_spx: C::G2Affine, personalization: u8| {
        PtauPubKey::<C> {
            g1_s,
            g1_sx,
            g2_sp: get_g2_sp::<C>(personalization, challenge, &g1_s, &g1_sx),
            g2_spx,
        }
    };
    Ok(PtauPubKeys {
        tau: key(g1(0)?, g1(1)?, g2(0)?, PERSONALIZATION_TAU),
        alpha: key(g1(2)?, g1(3)?, g2(1)?, PERSONALIZATION_ALPHA),
        beta: key(g1(4)?, g1(5)?, g2(2)?, PERSONALIZATION_BETA),
    })
}

/// The response being read and the ptau being written, for [`ImportIo::section`].
struct ImportIo<'a, 'r> {
    resp: &'a mut Reader<'r>,
    w: &'a mut BinFileWriter,
    hasher: &'a mut Transcript,
    import_points: bool,
    progress: &'a ProgressSink,
}

impl ImportIo<'_, '_> {
    /// `processSection` (`powersoftau_import.js:131-203`): hash the compressed points in
    /// import's chunking, write them LEM when importing points, and return element `keep`
    /// for the record.
    fn section<C: CeremonyCurve, G: Group<C>>(
        &mut self,
        id: u32,
        n_points: usize,
        keep: usize,
    ) -> Result<Affine<G::Config>, CeremonyError> {
        let chunk = import_chunk(G::SG, G::SCG, self.import_points);
        let mut comp = vec![0u8; chunk.min(n_points) * G::SCG];
        let mut lem = vec![
            0u8;
            if self.import_points {
                chunk.min(n_points) * G::SG
            } else {
                0
            }
        ];
        let mut kept = None;
        if self.import_points {
            self.w.start_section(id)?;
        }
        let mut done = 0usize;
        while done < n_points {
            let n = (n_points - done).min(chunk);
            let buf = &mut comp[..n * G::SCG];
            self.resp.read_exact(buf)?;
            self.hasher.update(buf);
            if self.import_points {
                let points = buf
                    .par_chunks_exact(G::SCG)
                    .map(G::decode_compressed)
                    .collect::<Result<Vec<Affine<G::Config>>, _>>()?;
                let out = &mut lem[..n * G::SG];
                points
                    .par_iter()
                    .zip(out.par_chunks_exact_mut(G::SG))
                    .for_each(|(p, dst)| G::encode_lem(p, dst));
                self.w.write_bytes(out)?;
                if keep >= done && keep < done + n {
                    kept = Some(points[keep - done]);
                }
            } else if keep >= done && keep < done + n {
                let at = (keep - done) * G::SCG;
                kept = Some(G::decode_compressed(&buf[at..at + G::SCG])?);
            }
            self.progress.advance(work_of::<C, G>(n));
            done += n;
        }
        if self.import_points {
            self.w.end_section()?;
        }
        kept.ok_or_else(|| {
            CeremonyError::malformed(
                id,
                format!("section holds {n_points} points, the record needs element {keep}"),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::PTAU_PUBKEY_BYTES;
    use crate::{SG1, SG2};
    use snarkrs_field::Bn254;

    /// The size formula and its inverse agree, and a size between two powers is refused.
    #[test]
    fn challenge_sizes_round_trip_through_the_power() {
        for power in 1..=12 {
            let n = 1u64 << power;
            let size = HASH_BYTES as u64
                + (2 * n - 1) * SG1 as u64
                + n * SG2 as u64
                + 2 * n * SG1 as u64
                + SG2 as u64;
            assert_eq!(challenge_power::<Bn254>(size), Some(power));
            assert_eq!(challenge_power::<Bn254>(size + 1), None);
        }
        assert_eq!(challenge_power::<Bn254>(0), None);
    }

    #[test]
    fn nopoints_marker_sits_where_the_record_keeps_next_challenge() {
        // tauG1, tauG2, alphaG1, betaG1, betaG2, pubkey, partialHash precede it.
        assert_eq!(
            NEXT_CHALLENGE_OFFSET,
            SG1 + SG2 + SG1 + SG1 + SG2 + PTAU_PUBKEY_BYTES + transcript::PARTIAL_HASH_BYTES
        );
    }
}
