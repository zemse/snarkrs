//! Phase 1: `powersoftau new`, `contribute`, `beacon` and `verify`.
//!
//! A fresh file is fully determined by `power`. `newAccumulator` writes the generator
//! repeated `2n-1`, `n`, `n`, `n` and once into sections 2 to 6, and a u32 zero into
//! section 7 (`powersoftau_new.js:73-143`). No randomness, no timestamps, and nothing
//! derived from the first challenge hash it returns.
//!
//! Each contribution then hashes the same points **twice, in two different encodings**,
//! and swapping them is undetectable until `snarkjs powersoftau verify` rejects the file:
//!
//! * the **response** hash absorbs the previous challenge and then the new points
//!   **compressed**, in section order 2, 3, 4, 5, 6; the BLAKE2b state is snapshotted at
//!   that point into `partialHash`, and only then is the 768-byte uncompressed pubkey
//!   absorbed (`powersoftau_contribute.js:66-93`);
//! * the **next challenge** hash absorbs that response digest and then the same points
//!   **uncompressed** (`:97-106`).
//!
//! The response hash is never stored. `partialHash` exists precisely so it can be
//! reconstructed on read by resuming and re-absorbing the pubkey.
//!
//! `contribute` and `beacon` both refuse a file where `power != ceremonyPower`
//! (`powersoftau_contribute.js:37-40`), and both warn when section 12 is present, since
//! any contribution invalidates the prepared sections and phase 2 has to be re-prepared.
//! We drop sections 12 to 15 the same way snarkjs does, by declaring seven sections and
//! never writing them; the caller is expected to re-run `g16 ptau prepare`.
//!
//! The points are transformed once and hashed twice in two encodings, which is why the
//! new file is **read back off disk** for the uncompressed pass rather than kept in RAM.
//! snarkjs does the same (`hashSection` seeks into `fdNew`, `:161-182`) and for the same
//! reason: the next challenge cannot start until the response digest exists, and holding
//! a second copy of a 2^28 accumulator is 12 GB.

use std::io::{Read, Seek, SeekFrom};
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use ark_ec::short_weierstrass::{Affine, Projective};
use blake2::{Blake2b512, Digest as _};
use rayon::prelude::*;
use snarkrs_field::{AffineRepr, CurveGroup, Domain, PrimeField, Zero};
use snarkrs_formats::binfile;
use snarkrs_formats::io::Draft;
use snarkrs_formats::FormatError;
use snarkrs_msm::KeyScale;

use crate::memory::Custody;
use crate::progress::{point_work, work_of, ContributeOptions, ProgressSink};
use crate::ptau::{self, Ptau, PtauContribution, PtauHeader};
use crate::secret::Powers;
use crate::snarkjs_log::LogSink;
use crate::spill::{self, Spill};
use crate::transcript::{
    g1_uncompressed_into, g2_uncompressed_into, get_g2_sp, rng_from_beacon_params,
    rng_from_entropy, same_ratio, write_ptau_pubkey, BeaconIterations, CeremonyRng, Digest,
    PtauPubKey, Transcript, PARTIAL_HASH_BYTES, PERSONALIZATION_ALPHA, PERSONALIZATION_BETA,
    PERSONALIZATION_TAU,
};
use crate::write::BinFileWriter;
#[cfg(not(target_family = "wasm"))]
use crate::ContributionParams;
use crate::{
    threads, CeremonyCurve, CeremonyError, ContributionKind, ContributionState, Group, Input,
    KeySource, Output, Provenance, G1, G2,
};

mod first_challenge;

/// `nSections` a fresh file declares (`powersoftau_new.js:75`). A prepared, converted or
/// truncated file declares 11, which is why the count is not a test for "prepared".
pub const PTAU_NEW_SECTIONS: u32 = 7;
/// `nSections` `prepare phase2`, `convert` and `truncate` declare.
pub const PTAU_PREPARED_SECTIONS: u32 = 11;

/// snarkjs' bounds on a beacon (`powersoftau_beacon.js:26-42`, `zkey_beacon.js:38-42`).
/// Both phases enforce the same ones.
pub const BEACON_ITERATIONS_MIN: u8 = 10;
pub const BEACON_ITERATIONS_MAX: u8 = 63;
pub const BEACON_HASH_MAX_BYTES: usize = 255;

/// The largest `numIterationsExp` [`verify`] recomputes unless told otherwise
/// ([`PtauVerifyOptions::max_beacon_exp`]): 2^36 rounds of SHA-256 are about 40 minutes on
/// an M2 Max, where snarkjs' 63 would be ten million years. The PPoT beacon is 2^31.
pub const BEACON_VERIFY_EXP_MAX: u8 = 36;

/// Most threads [`verify`] recomputes beacons on, side by side with its own section checks.
const BEACON_THREADS: usize = 4;

/// `powersoftau new` refuses anything outside this (`cli.js:701`). 28 is also the
/// two-adicity of `Fr`, so a larger accumulator could never be prepared for phase 2.
pub const POWER_MIN: u32 = 1;
pub const POWER_MAX: u32 = 28;

/// Points hashed into the response per `update`, `floor((1<<20)/sG)`: 16384 G1 or 8192
/// G2 (`powersoftau_contribute.js:137`, `powersoftau_beacon.js:143`).
///
/// This number is **not** free to change. `partialHash` is a serialised mid-stream
/// BLAKE2b state, and the bytes past its `pos` are whatever the last zero-copy compression
/// left in the block buffer, so a different chunking writes different bytes into the
/// `.ptau` (see [`crate::transcript::Transcript::update`]). It is also not
/// `mpc_applykey.js`'s `MAX_CHUNK_SIZE`: phase 1 has its own `processSection` and uses
/// this instead.
const fn response_chunk(sg: usize) -> usize {
    (1 << 20) / sg
}

/// `response_chunk`s scaled per [`KeyScale`] call. One chunk is 16384 G1 or 8192 G2
/// points, which a call splits into too few tasks to keep twelve threads busy to the end,
/// and every call has a fixed cost on the engine behind it; sixteen at a time amortise both.
/// The response hash still sees one `response_chunk` per update. A contributor's engine says
/// its own ([`KeyScale::secret_megabytes`]).
pub(crate) const KEY_GROUP: usize = 16;

/// Most threads that write and hash the job behind the key scale and read the one ahead
/// (see `process_sections`). Four kept a Metal contribution's device busiest on an M2 Max.
const SIDE_THREADS: usize = 4;

/// Points read back per `update` of the next-challenge hash, `floor((1<<24)/sG)`
/// (`powersoftau_contribute.js:165`). Only the digest of that hasher is ever used, so
/// unlike [`response_chunk`] this one is a pure buffering choice.
const fn challenge_chunk(sg: usize) -> usize {
    (1 << 24) / sg
}

/// `calculateFirstChallengeHash` (`powersoftau_utils.js:312-358`), the challenge a file
/// on `C` with no contributions starts from.
///
/// Read from a table for every power `powersoftau new` accepts (`first_challenge.rs`);
/// [`compute_first_challenge_hash`] is the computation the table holds the output of.
pub fn first_challenge_hash<C: CeremonyCurve>(power: u32) -> Digest {
    first_challenge::lookup(C::ID, power)
        .unwrap_or_else(|| compute_first_challenge_hash::<C>(power))
}

/// [`first_challenge_hash`] computed rather than looked up.
///
/// It absorbs `blake2b512("")` and then the **uncompressed generators repeated**:
/// `2^power * 2 - 1` G1, `2^power` G2, `2^power` G1, `2^power` G1, one G2. Note it hashes
/// the generator repeated rather than the file's contents, which is correct only because a
/// fresh file is exactly that. The 341000-point blocking in the original is a performance
/// detail with no framing implication, since BLAKE2b is a stream.
///
/// Uses the `blake2` crate rather than [`Transcript`]: nothing here snapshots a partial
/// hash, so the only thing that matters is the digest, and at power 28 this absorbs
/// `384 * 2^28` bytes, about 103 GB, of repeated generator that our hand-driven
/// compression loop has no reason to be slow over.
pub fn compute_first_challenge_hash<C: CeremonyCurve>(power: u32) -> Digest {
    let mut h = Blake2b512::new();
    h.update(crate::transcript::blake2b512(b""));
    let n = 1u64 << power;
    let mut g1 = vec![0u8; C::SG1];
    g1_uncompressed_into::<C>(&C::G1Affine::generator(), &mut g1);
    let mut g2 = vec![0u8; C::SG2];
    g2_uncompressed_into::<C>(&C::G2Affine::generator(), &mut g2);
    let mut repeat = |point: &[u8], count: u64| {
        // 8192 points is 512 KB of G1 or 1 MB of G2, enough that the per-call overhead
        // disappears and small enough to stay in cache.
        let batch = 8192u64.min(count.max(1));
        let block: Vec<u8> = point.repeat(batch as usize);
        let mut left = count;
        while left >= batch {
            h.update(&block);
            left -= batch;
        }
        for _ in 0..left {
            h.update(point);
        }
    };
    repeat(&g1, n * 2 - 1);
    repeat(&g2, n);
    repeat(&g1, n);
    repeat(&g1, n);
    h.update(g2);
    h.finalize().into()
}

/// Write section 1, the header (`powersoftau_utils.js:26-50`): 44 bytes on BN254, 60 on
/// BLS12-381.
///
/// `ceremonyPower` is not optional: the reader consumes it and then asserts the
/// section size, so a 40-byte three-field header is rejected. `writePTauHeader` treats a
/// falsy `ceremonyPower` as "same as power" (`:30`), which is how `powersoftau new` ends
/// up writing `power` twice.
pub(crate) fn write_header<C: CeremonyCurve>(
    w: &mut BinFileWriter,
    power: u32,
    ceremony_power: u32,
) -> Result<(), CeremonyError> {
    w.start_section(ptau::S_HEADER)?;
    w.write_prime(&C::ID.q_le())?;
    w.write_u32(power)?;
    w.write_u32(ceremony_power)?;
    w.end_section()
}

pub(crate) fn check_power(power: u32) -> Result<(), CeremonyError> {
    if !(POWER_MIN..=POWER_MAX).contains(&power) {
        return Err(CeremonyError::BadParams(format!(
            "power must be between {POWER_MIN} and {POWER_MAX}, got {power}"
        )));
    }
    Ok(())
}

/// `powersoftau new <curve>`: write a fresh accumulator on `C` at `power` and return its
/// first challenge hash.
#[cfg(not(target_family = "wasm"))]
pub fn ptau_new<C: CeremonyCurve>(power: u32, out: &Path) -> Result<Digest, CeremonyError> {
    ptau_new_io::<C>(power, out)
}

/// [`ptau_new`] to a path or to memory.
pub fn ptau_new_io<'o, C: CeremonyCurve>(
    power: u32,
    out: impl Into<Output<'o>>,
) -> Result<Digest, CeremonyError> {
    check_power(power)?;
    out.into().write(|draft| ptau_new_inner::<C>(power, draft))
}

fn ptau_new_inner<C: CeremonyCurve>(
    power: u32,
    out: Draft,
) -> Result<(Digest, Draft), CeremonyError> {
    let n = 1usize << power;
    let g1 = C::G1Affine::generator();
    let g2 = C::G2Affine::generator();

    let mut w = BinFileWriter::on(
        out,
        ptau::PTAU_MAGIC,
        ptau::PTAU_MAX_VERSION,
        PTAU_NEW_SECTIONS,
    )?;
    w.reserve(point_bytes::<C>(power) + RECORD_ROOM)?;
    write_header::<C>(&mut w, power, power)?;

    // tauG1 is `2n - 1`, not `2n` (`powersoftau_new.js:85`). Everything downstream that
    // reads this section, `prepare phase2` most of all, is built around the missing top
    // element.
    w.start_section(ptau::S_TAU_G1)?;
    w.write_g1_repeated::<C>(&g1, n * 2 - 1)?;
    w.end_section()?;

    w.start_section(ptau::S_TAU_G2)?;
    w.write_g2_repeated::<C>(&g2, n)?;
    w.end_section()?;

    w.start_section(ptau::S_ALPHA_TAU_G1)?;
    w.write_g1_repeated::<C>(&g1, n)?;
    w.end_section()?;

    w.start_section(ptau::S_BETA_TAU_G1)?;
    w.write_g1_repeated::<C>(&g1, n)?;
    w.end_section()?;

    w.start_section(ptau::S_BETA_G2)?;
    w.write_g2::<C>(&g2)?;
    w.end_section()?;

    // Section 7 exists even with nothing in it, and the file is unusable without it:
    // `readContributions` throws on a missing section 7 (`powersoftau_utils.js:227`).
    w.start_section(ptau::S_CONTRIBUTIONS)?;
    w.write_u32(0)?;
    w.end_section()?;

    let draft = w.into_draft()?;
    Ok((first_challenge_hash::<C>(power), draft))
}

/// Room for what an accumulator holds beside its points and the records it had: the framing,
/// the header and one record.
pub(crate) const RECORD_ROOM: u64 = 1 << 12;

/// What a phase-1 contribution produced.
#[derive(Clone, Debug)]
pub struct Phase1Report {
    pub index: usize,
    pub kind: crate::ContributionKind,
    /// The reconstructed response hash, which snarkjs prints as the "Contribution Response
    /// Hash" for the contributor to publish.
    pub response_hash: Digest,
    /// The value actually stored in the record.
    pub next_challenge: Digest,
}

/// One of the five point sections, by its place among them: tau alone scales sections 2 and
/// 3, while 4, 5 and 6 start at alpha or beta and then step by tau
/// (`powersoftau_contribute.js:75-84`), which is [`Powers`]' to know.
#[derive(Clone, Copy)]
struct SectionPlan {
    id: u32,
    n_points: usize,
    /// Which transformed point the contribution record keeps: element 1 for sections 2 and
    /// 3 (`tau*G1`, `tau*G2`), element 0 for 4, 5 and 6.
    keep: usize,
}

/// Whether section `id` of a ptau holds G2 points.
fn is_g2(id: u32) -> bool {
    id == ptau::S_TAU_G2 || id == ptau::S_BETA_G2
}

/// One [`KeyScale`] call's worth of a section: which points, and the facts about the section
/// that reading them ahead and writing them behind need.
#[derive(Clone, Copy)]
struct Job {
    /// Index of the section's plan.
    plan: usize,
    id: u32,
    g2: bool,
    secret: bool,
    keep: usize,
    n_points: usize,
    /// The section's [`response_chunk`], at most its length.
    chunk: usize,
    done: usize,
    n: usize,
}

impl Job {
    /// The sections' points, `group` `response_chunk`s a job, in file order.
    fn split(
        plans: &[SectionPlan],
        secret: bool,
        (sg1, sg2): (usize, usize),
        group: usize,
    ) -> Vec<Self> {
        let mut jobs = Vec::new();
        for (i, plan) in plans.iter().enumerate() {
            let g2 = is_g2(plan.id);
            let chunk = response_chunk(if g2 { sg2 } else { sg1 }).min(plan.n_points.max(1));
            let mut done = 0usize;
            while done < plan.n_points {
                let mut n = (plan.n_points - done).min(chunk * group);
                // A last piece shorter than a `response_chunk` joins the job before it, which
                // hashes it as the same short update, so the job after it is read while a
                // full one is scaled rather than a handful of points.
                if plan.n_points - done - n < chunk {
                    n = plan.n_points - done;
                }
                jobs.push(Job {
                    plan: i,
                    id: plan.id,
                    g2,
                    secret,
                    keep: plan.keep,
                    n_points: plan.n_points,
                    chunk,
                    done,
                    n,
                });
                done += n;
            }
        }
        jobs
    }
}

/// A job's points, in whichever group its section holds.
enum Batch<C: CeremonyCurve> {
    G1(Vec<Affine<C::G1Config>>),
    G2(Vec<Affine<C::G2Config>>),
}

/// [`Group`] with its points in a [`Batch`].
trait Batched<C: CeremonyCurve>: Group<C> {
    fn batch(points: Vec<Affine<Self::Config>>) -> Batch<C>;
    fn points(batch: &mut Batch<C>) -> &mut Vec<Affine<Self::Config>>;
}

impl<C: CeremonyCurve> Batched<C> for G1 {
    fn batch(points: Vec<Affine<Self::Config>>) -> Batch<C> {
        Batch::G1(points)
    }
    fn points(batch: &mut Batch<C>) -> &mut Vec<Affine<Self::Config>> {
        match batch {
            Batch::G1(p) => p,
            Batch::G2(_) => unreachable!("a G2 batch for a G1 section"),
        }
    }
}

impl<C: CeremonyCurve> Batched<C> for G2 {
    fn batch(points: Vec<Affine<Self::Config>>) -> Batch<C> {
        Batch::G2(points)
    }
    fn points(batch: &mut Batch<C>) -> &mut Vec<Affine<Self::Config>> {
        match batch {
            Batch::G2(p) => p,
            Batch::G1(_) => unreachable!("a G1 batch for a G2 section"),
        }
    }
}

/// Read a job's points and, for a contributor's entropy, refuse them unless every one is
/// safe to multiply by it ([`crate::secret::check`]).
fn read_job<C: CeremonyCurve, G: Batched<C>>(
    ptau: &Ptau<C>,
    job: &Job,
) -> Result<Batch<C>, CeremonyError> {
    let raw = ptau.section_elements(job.id, G::SG, job.done, job.n)?;
    let points = binfile::decode_records(raw, G::SG, Affine::identity(), |_, b| G::decode_lem(b))?;
    if job.secret {
        crate::secret::check_finite(&points, job.id, "contribute", job.done)?;
        crate::secret::check::<C, G>(&points, job.id, "contribute", job.done)?;
    }
    Ok(G::batch(points))
}

/// The key on a job's points, which [`read_job`] has checked.
fn scale_job<C: CeremonyCurve, G: Batched<C>>(
    powers: &mut Powers<'_, C>,
    job: &Job,
    batch: &mut Batch<C>,
) -> Result<(), CeremonyError> {
    powers.scale::<G>(job.plan, job.done == 0, G::points(batch))
}

/// Write a scaled job into the new file and its compressed form into the response hash,
/// opening and closing its section around it, and keep the point the record needs.
fn write_job<C: CeremonyCurve, G: Batched<C>>(
    w: &mut BinFileWriter,
    response: &mut Transcript,
    job: &Job,
    mut batch: Batch<C>,
    lem: &mut [u8],
    comp: &mut [u8],
    kept: &mut [Option<Batch<C>>],
) -> Result<(), CeremonyError> {
    if job.done == 0 {
        w.start_section(job.id)?;
    }
    let points = G::points(&mut batch);
    let lem_out = &mut lem[..job.n * G::SG];
    let comp_out = &mut comp[..job.n * G::SCG];
    points
        .par_iter()
        .zip(lem_out.par_chunks_exact_mut(G::SG))
        .zip(comp_out.par_chunks_exact_mut(G::SCG))
        .for_each(|((p, l), c)| {
            G::encode_lem(p, l);
            G::encode_compressed(p, c);
        });
    w.write_bytes(lem_out)?;
    // The hash still takes one `response_chunk` per update: the update boundaries are part
    // of the bytes written (see `response_chunk`).
    for c in comp_out.chunks(job.chunk * G::SCG) {
        response.update(c);
    }
    if job.keep >= job.done && job.keep < job.done + job.n {
        kept[job.plan] = Some(G::batch(vec![points[job.keep - job.done]]));
    }
    if job.done + job.n == job.n_points {
        w.end_section()?;
    }
    Ok(())
}

/// The point [`write_job`] kept for plan `i`.
fn kept_point<C: CeremonyCurve, G: Batched<C>>(
    kept: &mut [Option<Batch<C>>],
    plans: &[SectionPlan],
    i: usize,
) -> Result<Affine<G::Config>, CeremonyError> {
    match kept[i].take() {
        Some(mut b) => Ok(G::points(&mut b)[0]),
        None => Err(CeremonyError::malformed(
            plans[i].id,
            format!(
                "section holds {} points, the record needs element {}",
                plans[i].n_points, plans[i].keep
            ),
        )),
    }
}

/// What [`process_sections`] keeps for the contribution record.
struct Kept<C: CeremonyCurve> {
    tau_g1: Affine<C::G1Config>,
    tau_g2: Affine<C::G2Config>,
    alpha_g1: Affine<C::G1Config>,
    beta_g1: Affine<C::G1Config>,
    beta_g2: Affine<C::G2Config>,
}

/// The phase of a phase-1 contribution's key scale, its work the points of each group.
pub(crate) const SCALING: &str = "scaling the powers of tau";
/// The phase of the next challenge's hash over a new ptau, its work the bytes.
pub(crate) const NEXT_CHALLENGE: &str = "hashing the next challenge";

/// Transform the five sections into the new file, hashing the compressed form into the
/// response as it goes, and return the points the contribution record keeps.
///
/// Reads and transforms [`Powers::megabytes`] `response_chunk`s a job and hashes them one
/// `response_chunk` at a time. While one job is in the key scale, a second thread writes
/// and hashes the job before it and then reads and checks the job after it, across the
/// section boundaries too, so a device behind the key scale is not left idle for them.
/// Peak memory is two jobs' points plus one job's encoded copy, independent of `power`.
/// Everything that thread and this one touch is public: the scalars stay on [`Powers`]' own.
fn process_sections<C: CeremonyCurve>(
    ptau: &Ptau<C>,
    w: &mut BinFileWriter,
    plans: &[SectionPlan; 5],
    secret: bool,
    response: &mut Transcript,
    powers: &mut Powers<'_, C>,
    progress: &ProgressSink,
) -> Result<Kept<C>, CeremonyError> {
    let work = plans
        .iter()
        .map(|p| point_work(p.n_points, is_g2(p.id)))
        .sum();
    progress.phase(SCALING, Some(work));
    let jobs = Job::split(plans, secret, (C::SG1, C::SG2), powers.megabytes());
    let width = |job: &Job, g1: usize, g2: usize| job.n * if job.g2 { g2 } else { g1 };
    let mut lem = vec![
        0u8;
        jobs.iter()
            .map(|j| width(j, C::SG1, C::SG2))
            .max()
            .unwrap_or(0)
    ];
    let mut comp = vec![
        0u8;
        jobs.iter()
            .map(|j| width(j, C::SCG1, C::SCG2))
            .max()
            .unwrap_or(0)
    ];
    let mut kept: Vec<Option<Batch<C>>> = plans.iter().map(|_| None).collect();

    let read = |job: &Job| {
        if job.g2 {
            read_job::<C, G2>(ptau, job)
        } else {
            read_job::<C, G1>(ptau, job)
        }
    };
    let write = |w: &mut BinFileWriter,
                 response: &mut Transcript,
                 (job, batch): (Job, Batch<C>),
                 lem: &mut [u8],
                 comp: &mut [u8],
                 kept: &mut [Option<Batch<C>>]| {
        if job.g2 {
            write_job::<C, G2>(w, response, &job, batch, lem, comp, kept)
        } else {
            write_job::<C, G1>(w, response, &job, batch, lem, comp, kept)
        }
    };

    // Its own threads, a third of the pool's: the pool's are the key scale's ladders,
    // which keep taking points until the call has none left, so work queued behind them
    // would wait out the call.
    let side = threads::pool(
        "ceremony-side",
        (rayon::current_num_threads() / 3).clamp(1, SIDE_THREADS),
    )?;
    let mut ahead = jobs.first().map(read).transpose()?;
    let mut behind: Option<(Job, Batch<C>)> = None;
    for (i, job) in jobs.iter().enumerate() {
        let mut batch = ahead.take().expect("each job is read before its turn");
        let next = jobs.get(i + 1);
        let ((written, read), scaled) = threads::beside(
            || {
                threads::install(side.as_ref(), || {
                    let written = match behind.take() {
                        Some(b) => write(w, response, b, &mut lem, &mut comp, &mut kept),
                        None => Ok(()),
                    };
                    // The job behind goes before the one ahead is read, so two jobs' points
                    // are the most ever held.
                    let read = match written {
                        Ok(()) => next.map(read).transpose(),
                        Err(_) => Ok(None),
                    };
                    (written, read)
                })
            },
            || {
                if job.g2 {
                    scale_job::<C, G2>(powers, job, &mut batch)
                } else {
                    scale_job::<C, G1>(powers, job, &mut batch)
                }
            },
        );
        // Errors in file order: the job behind, this one, the one ahead.
        written?;
        scaled?;
        progress.advance(point_work(job.n, job.g2));
        ahead = read?;
        behind = Some((*job, batch));
    }
    if let Some(b) = behind {
        write(w, response, b, &mut lem, &mut comp, &mut kept)?;
    }

    Ok(Kept {
        tau_g1: kept_point::<C, G1>(&mut kept, plans, 0)?,
        tau_g2: kept_point::<C, G2>(&mut kept, plans, 1)?,
        alpha_g1: kept_point::<C, G1>(&mut kept, plans, 2)?,
        beta_g1: kept_point::<C, G1>(&mut kept, plans, 3)?,
        beta_g2: kept_point::<C, G2>(&mut kept, plans, 4)?,
    })
}

/// Absorb one written section's **uncompressed** form into the next-challenge hash,
/// reading it back off the new file (`hashSection`, `powersoftau_contribute.js:161-182`).
pub(crate) fn hash_section_u<C: CeremonyCurve, G: Group<C>>(
    file: &mut (impl Read + Seek),
    offset: u64,
    n_points: usize,
    hasher: &mut Transcript,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    let chunk = challenge_chunk(G::SG).min(n_points.max(1));
    let mut lem = vec![0u8; chunk * G::SG];
    let mut u = vec![0u8; chunk * G::SG];
    file.seek(SeekFrom::Start(offset))?;
    let mut done = 0usize;
    while done < n_points {
        let n = (n_points - done).min(chunk);
        file.read_exact(&mut lem[..n * G::SG])?;
        lem[..n * G::SG]
            .par_chunks_exact(G::SG)
            .zip(u[..n * G::SG].par_chunks_exact_mut(G::SG))
            .try_for_each(|(src, dst)| -> Result<(), FormatError> {
                G::encode_uncompressed(&G::decode_lem(src)?, dst);
                Ok(())
            })?;
        hasher.update(&u[..n * G::SG]);
        progress.advance((n * G::SG) as u64);
        done += n;
    }
    Ok(())
}

/// The body of both `contribute` and `beacon`: they differ only in where the key comes
/// from and what lands in the params TLV (`powersoftau_contribute.js:33-118` against
/// `powersoftau_beacon.js:44-124`, which are otherwise the same file twice).
fn apply_contribution<C: CeremonyCurve>(
    ptau_in: &Input,
    ptau_out: Output<'_>,
    provenance: Provenance<'_>,
    scale: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<Phase1Report, CeremonyError> {
    ptau_out
        .write(|draft| apply_contribution_inner::<C>(ptau_in, draft, provenance, scale, options))
}

/// Refuse a ptau whose points are not the ones its last record says the contribution left:
/// `tauG1[1]`, `tauG2[1]`, `alphaTauG1[0]`, `betaTauG1[0]` and `betaG2`, or the generators
/// where there is no record. A contribution on such a file would never verify, and its
/// contributor would have scaled something other than the ceremony.
fn check_last_record<C: CeremonyCurve>(ptau: &Ptau<C>) -> Result<(), CeremonyError> {
    let last = match ptau.contributions()?.last() {
        Some(c) => Predecessor::of(c),
        None => Predecessor::initial([0; 64]),
    };
    // One that differs and is no point of the group is named as that. One that agrees meets
    // the same check with its section, before the key does.
    let differs = |id, what: &str| {
        CeremonyError::malformed(
            id,
            format!("{what} is not the point the last contribution's record holds"),
        )
    };
    let g1 = |id, at, what, want| {
        let p = ptau.points::<G1>(id, at, 1)?;
        if p[0] == want {
            return Ok(());
        }
        crate::secret::check::<C, G1>(&p, id, "contribute", at)?;
        Err(differs(id, what))
    };
    let g2 = |id, at, what, want| {
        let p = ptau.points::<G2>(id, at, 1)?;
        if p[0] == want {
            return Ok(());
        }
        crate::secret::check::<C, G2>(&p, id, "contribute", at)?;
        Err(differs(id, what))
    };
    g1(ptau::S_TAU_G1, 1, "tauG1[1]", last.tau_g1)?;
    g2(ptau::S_TAU_G2, 1, "tauG2[1]", last.tau_g2)?;
    g1(ptau::S_ALPHA_TAU_G1, 0, "alphaTauG1[0]", last.alpha_g1)?;
    g1(ptau::S_BETA_TAU_G1, 0, "betaTauG1[0]", last.beta_g1)?;
    g2(ptau::S_BETA_G2, 0, "betaG2", last.beta_g2)
}

/// What a contribution to the ptau at `ptau` builds on. The hash is snarkjs' "Current
/// Challenge Hash", the last contribution's "Next Challenge Hash", or the first challenge's
/// where there is none.
pub fn contribution_state<C: CeremonyCurve>(
    ptau: impl Into<Input>,
) -> Result<ContributionState, CeremonyError> {
    let ptau = Ptau::<C>::open_io(ptau)?;
    let contributions = ptau.contributions()?;
    Ok(ContributionState {
        contributions: contributions.len(),
        last_name: contributions.last().and_then(|c| c.params.name.clone()),
        hash: ptau.last_challenge()?,
    })
}

fn apply_contribution_inner<C: CeremonyCurve>(
    ptau_in: &Input,
    ptau_out: Draft,
    provenance: Provenance<'_>,
    scale: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<(Phase1Report, Draft), CeremonyError> {
    let progress = &options.progress;
    let secret = provenance.is_secret();
    let Provenance { kind, params, seed } = provenance;
    let ptau = Ptau::<C>::open_io(ptau_in)?;
    let header = *ptau.header();
    // A truncated file's points are a prefix of the ones the chain hashed, so a
    // contribution on top of it could never reproduce the next challenge
    // (`powersoftau_contribute.js:37-40`).
    if header.is_truncated_ceremony() {
        return Err(CeremonyError::TruncatedCeremony {
            power: header.power,
            ceremony_power: header.ceremony_power,
        });
    }
    check_power(header.power)?;
    // Fail on an unencodable name before a 600 MB file exists, not inside `encode`.
    params.encode()?;

    let power = header.power;
    let n = 1usize << power;
    let last_challenge = ptau.last_challenge()?;
    options.check_state(&last_challenge)?;
    if secret {
        check_last_record(&ptau)?;
    }

    // Section 7 is copied forward verbatim rather than re-encoded. snarkjs rebuilds every
    // record from its parsed form (`writeContributions`), which silently re-truncates a
    // name and would drop a param type a future version added; the bytes we were handed
    // are the ones that were hashed.
    let prior = ptau.section(ptau::S_CONTRIBUTIONS)?;
    let n_prior = u32::from_le_bytes(
        prior
            .get(..4)
            .ok_or_else(|| CeremonyError::malformed(ptau::S_CONTRIBUTIONS, "section is empty"))?
            .try_into()
            .expect("four bytes"),
    );
    let prior_records = &prior[4..];

    let plans = [
        (ptau::S_TAU_G1, n * 2 - 1, 1),
        (ptau::S_TAU_G2, n, 1),
        (ptau::S_ALPHA_TAU_G1, n, 0),
        (ptau::S_BETA_TAU_G1, n, 0),
        (ptau::S_BETA_G2, 1, 0),
    ]
    .map(|(id, n_points, keep)| SectionPlan { id, n_points, keep });

    let mut response = Transcript::new();
    response.update(&last_challenge);

    let mut w = BinFileWriter::on(
        ptau_out,
        ptau::PTAU_MAGIC,
        ptau::PTAU_MAX_VERSION,
        PTAU_NEW_SECTIONS,
    )?;
    w.reserve(ptau.accumulator_bytes() + RECORD_ROOM)?;
    write_header::<C>(&mut w, power, power)?;

    // Payload offsets in the file being written, so the uncompressed pass can seek to
    // them. Every length up to section 6 is fixed by `power` (`binfileutils.js:53-58`).
    let mut at = ptau::PREAMBLE_BYTES + ptau::SECTION_FRAMING + PtauHeader::bytes::<C>() as u64;
    let mut starts = [0u64; 5];
    for (start, plan) in starts.iter_mut().zip(&plans) {
        at += ptau::SECTION_FRAMING;
        *start = at;
        at += plan.n_points as u64 * if is_g2(plan.id) { C::SG2 } else { C::SG1 } as u64;
    }

    let custody = Custody::of::<C>(secret, &seed, options, scale)?;
    let (mut powers, pubkeys) = Powers::<C>::draw(&custody, scale, seed, &last_challenge)?;
    let kept = process_sections::<C>(
        &ptau,
        &mut w,
        &plans,
        secret,
        &mut response,
        &mut powers,
        progress,
    )?;
    drop(powers);
    // The next challenge is minutes of hashing at the powers ceremonies use, and none of it
    // needs a secret.
    custody.close()?;

    // Snapshot before the pubkey, which is the only reason `partialHash` is stored
    // (`powersoftau_contribute.js:86`).
    let partial_hash: [u8; PARTIAL_HASH_BYTES] = response.partial_hash();
    response.update(&write_ptau_pubkey::<C>(&pubkeys, false));
    let response_hash = response.finalize();

    let mut next = Transcript::new();
    next.update(&response_hash);
    {
        // This handle only ever reads behind the write cursor.
        let mut back = w.reader()?;
        progress.phase(NEXT_CHALLENGE, Some(point_bytes::<C>(power)));
        for (&start, plan) in starts.iter().zip(&plans) {
            let n_points = plan.n_points;
            if is_g2(plan.id) {
                hash_section_u::<C, G2>(&mut back, start, n_points, &mut next, progress)?;
            } else {
                hash_section_u::<C, G1>(&mut back, start, n_points, &mut next, progress)?;
            }
        }
    }
    let next_challenge = next.finalize();

    let record = PtauContribution::<C> {
        tau_g1: kept.tau_g1,
        tau_g2: kept.tau_g2,
        alpha_g1: kept.alpha_g1,
        beta_g1: kept.beta_g1,
        beta_g2: kept.beta_g2,
        pubkeys,
        partial_hash,
        next_challenge,
        kind,
        params,
    };
    w.start_section(ptau::S_CONTRIBUTIONS)?;
    w.write_u32(n_prior + 1)?;
    w.write_bytes(prior_records)?;
    w.write_bytes(&record.encode())?;
    w.end_section()?;
    let draft = w.into_draft()?;

    let report = Phase1Report {
        index: n_prior as usize + 1,
        kind,
        response_hash,
        next_challenge,
    };
    Ok((report, draft))
}

/// `powersoftau contribute` and `powersoftau beacon`: draw tau, alpha and beta from
/// `source`, rescale every point section, and append a record named `name`.
///
/// The RNG draw order is load-bearing and is `Fr, Fr, Fr, G1, G1, G1`: the three private
/// scalars in tau/alpha/beta order, then one `g1_s` per key in the same order
/// (`keypair.js:61-74`). [`KeySource::Entropy`] mixes 64 OS-random bytes into its seed
/// and is deliberately not reproducible; [`KeySource::Rng`] is the hook a run is held
/// against snarkjs' bytes with. A [`KeySource::Beacon`] is the only part of a ceremony
/// anyone can reproduce.
#[cfg(not(target_family = "wasm"))]
pub fn contribute<C: CeremonyCurve>(
    ptau_in: &Path,
    ptau_out: &Path,
    name: Option<&str>,
    source: KeySource<'_>,
    key: &dyn KeyScale<C>,
) -> Result<Phase1Report, CeremonyError> {
    contribute_with(ptau_in, ptau_out, name, source, key, &Default::default())
}

/// [`contribute`] under `options`.
#[cfg(not(target_family = "wasm"))]
pub fn contribute_with<C: CeremonyCurve>(
    ptau_in: &Path,
    ptau_out: &Path,
    name: Option<&str>,
    source: KeySource<'_>,
    key: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<Phase1Report, CeremonyError> {
    contribute_io::<C>(ptau_in, ptau_out, name, source, key, options)
}

/// [`contribute_with`] on files at a path or in memory.
pub fn contribute_io<'o, C: CeremonyCurve>(
    ptau_in: impl Into<Input>,
    ptau_out: impl Into<Output<'o>>,
    name: Option<&str>,
    source: KeySource<'_>,
    key: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<Phase1Report, CeremonyError> {
    options.progress.open_source(&source);
    let provenance = source.open(name)?;
    let (ptau_in, ptau_out) = (ptau_in.into(), ptau_out.into());
    apply_contribution::<C>(&ptau_in, ptau_out, provenance, key, options)
}

/// Bytes of sections 2 to 6 at `power`.
pub(crate) fn point_bytes<C: CeremonyCurve>(power: u32) -> u64 {
    let n = 1u64 << power;
    (4 * n - 1) * C::SG1 as u64 + (n + 1) * C::SG2 as u64
}

/// A contribution with the RNG supplied and `params` written into the record as given,
/// where [`contribute`] derives them from its [`KeySource`]. The hook a test or a benchmark
/// pins both the key and the record with.
#[cfg(not(target_family = "wasm"))]
pub fn contribute_with_params<C: CeremonyCurve>(
    ptau_in: &Path,
    ptau_out: &Path,
    params: ContributionParams,
    rng: CeremonyRng,
    key: &dyn KeyScale<C>,
) -> Result<Phase1Report, CeremonyError> {
    let provenance = Provenance::of(ContributionKind::Contribute, params, crate::Seed::Rng(rng));
    let (ptau_in, ptau_out) = (ptau_in.into(), ptau_out.into());
    apply_contribution::<C>(&ptau_in, ptau_out, provenance, key, &Default::default())
}

/// What `powersoftau verify` accepts past snarkjs' own checks, and how much RAM it may hold.
#[derive(Clone, Debug)]
pub struct PtauVerifyOptions {
    /// Refuse a chain whose every record is a beacon, which is otherwise a warning to
    /// [`PtauVerifyOptions::log`]: tau, alpha and beta are then public, and so is the toxic
    /// waste of any key made from the file. The record kind is not hashed into the chain,
    /// so this catches a mistake, not someone who relabels a beacon.
    pub strict: bool,
    /// The largest beacon `numIterationsExp` recomputed. A record above it is refused
    /// before any round runs, since snarkjs' bound of 63 is a verify that never returns.
    /// [`BEACON_VERIFY_EXP_MAX`] by default; up to [`BEACON_ITERATIONS_MAX`] means
    /// everything snarkjs accepts.
    pub max_beacon_exp: u8,
    /// The scalars of a prepared block that do not fit this limit go through a scratch
    /// file beside the ptau (`verify_lagrange`). [`Spill::from_env`] by default.
    pub spill: Spill,
    /// Where the beacons-only warning goes.
    pub log: LogSink,
    /// Told how far the check is. None by default.
    pub progress: ProgressSink,
}

impl Default for PtauVerifyOptions {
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

/// What `powersoftau verify` checked.
#[derive(Clone, Debug)]
pub struct PtauVerifyReport {
    pub power: u32,
    pub ceremony_power: u32,
    pub prepared: bool,
    /// One response hash per contribution, oldest first.
    pub contribution_hashes: Vec<Digest>,
    /// Each contribution's record kind, oldest first, as the file labels it.
    pub contribution_kinds: Vec<ContributionKind>,
    /// False when `power != ceremonyPower`, where the final next-challenge comparison is
    /// skipped because the points in the file are a prefix of the ones that were hashed
    /// (`powersoftau_verify.js:247-252`).
    pub next_challenge_checked: bool,
}

/// Points per chunk in every `verify` loop, `MAX_CHUNK_SIZE` (`powersoftau_verify.js:339`).
/// Nothing depends on it: no partial hash is snapshotted here.
const VERIFY_CHUNK: usize = 1 << 16;

/// One link of the chain, as the checks see it. Contribution #1's predecessor is the
/// unmodified accumulator, whose five points are the generators and whose "next
/// challenge" is the first challenge hash (`powersoftau_verify.js:139-148`).
struct Predecessor<C: CeremonyCurve> {
    tau_g1: C::G1Affine,
    tau_g2: C::G2Affine,
    alpha_g1: C::G1Affine,
    beta_g1: C::G1Affine,
    beta_g2: C::G2Affine,
    next_challenge: Digest,
}

impl<C: CeremonyCurve> Predecessor<C> {
    /// `initialContribution`. `first_challenge` is the first challenge hash of
    /// `ceremonyPower`, not of `power`: a truncated file's chain was built over the full
    /// ceremony (`powersoftau_verify.js:146`).
    fn initial(first_challenge: Digest) -> Self {
        Self {
            tau_g1: C::G1Affine::generator(),
            tau_g2: C::G2Affine::generator(),
            alpha_g1: C::G1Affine::generator(),
            beta_g1: C::G1Affine::generator(),
            beta_g2: C::G2Affine::generator(),
            next_challenge: first_challenge,
        }
    }

    fn of(c: &PtauContribution<C>) -> Self {
        Self {
            tau_g1: c.tau_g1,
            tau_g2: c.tau_g2,
            alpha_g1: c.alpha_g1,
            beta_g1: c.beta_g1,
            beta_g2: c.beta_g2,
            next_challenge: c.next_challenge,
        }
    }
}

fn failed(what: impl Into<String>) -> CeremonyError {
    CeremonyError::Verification(what.into())
}

/// Refuse `points`, elements `at..` of section `id`, unless every one is on the curve and
/// in the order-r subgroup ([`Group::first_unsafe`]). The random combinations below do not
/// prove it: a pairing is blind to a part of order prime to r, and a 32-bit scalar sends
/// BLS12-381's order-3 torsion to zero a third of the time.
fn check_points<C: CeremonyCurve, G: Group<C>>(
    points: &[Affine<G::Config>],
    id: u32,
    at: usize,
) -> Result<(), CeremonyError> {
    match G::first_unsafe(points) {
        None => Ok(()),
        Some(i) => Err(outside::<C, G>(id, at + i)),
    }
}

/// [`check_points`]' refusal of element `at` of section `id`.
fn outside<C: CeremonyCurve, G: Group<C>>(id: u32, at: usize) -> CeremonyError {
    failed(format!(
        "section {id}: {} point {at} is not on the curve or not in the prime-order subgroup",
        G::NAME
    ))
}

/// The RNG a beacon record's own parameters seed (`powersoftau_verify.js:31`): its
/// `2^numIterationsExp` rounds of SHA-256 are the whole cost of checking a beacon, and
/// they need nothing from the rest of the chain.
fn beacon_rng<C: CeremonyCurve>(
    index: usize,
    cur: &PtauContribution<C>,
) -> Result<CeremonyRng, CeremonyError> {
    let named = |what: &str| format!("{what} in contribution #{index}");
    let exp = cur
        .params
        .num_iterations_exp
        .ok_or_else(|| failed(named("beacon record has no numIterationsExp")))?;
    let hash = cur
        .params
        .beacon_hash
        .as_deref()
        .ok_or_else(|| failed(named("beacon record has no beaconHash")))?;
    let iterations = check_beacon(hash, exp)?;
    Ok(rng_from_beacon_params(hash, iterations))
}

/// `verifyContribution` (`powersoftau_verify.js:29-127`): a beacon's key has to be the one
/// its own parameters produce, every key has to satisfy its own same-ratio pair, and each
/// of the five stored points has to be the predecessor's scaled by the committed exponent.
///
/// `g2_sp` is recomputed here rather than taken from the record, because it is not stored:
/// it is `getG2sp(personalization, prevChallenge, g1_s, g1_sx)`, which is the only thing
/// binding a contribution to its predecessor's challenge (`:73-75`).
///
/// `beacon` is [`beacon_rng`] of a beacon record when the caller already ran it, and is
/// run here when it did not.
fn verify_contribution<C: CeremonyCurve>(
    index: usize,
    cur: &PtauContribution<C>,
    prev: &Predecessor<C>,
    beacon: Option<Result<CeremonyRng, CeremonyError>>,
) -> Result<(), CeremonyError> {
    let named = |what: &str| format!("{what} in contribution #{index}");
    let same_ratio = same_ratio::<C>;

    if cur.kind == ContributionKind::Beacon {
        let mut rng = beacon.unwrap_or_else(|| beacon_rng(index, cur))?;
        let expected = crate::transcript::create_ptau_key::<C>(&mut rng, &prev.next_challenge);
        for (name, got, want) in [
            ("tau", cur.pubkeys.tau, expected.tau.pubkey),
            ("alpha", cur.pubkeys.alpha, expected.alpha.pubkey),
            ("beta", cur.pubkeys.beta, expected.beta.pubkey),
        ] {
            if got.g1_s != want.g1_s || got.g1_sx != want.g1_sx || got.g2_spx != want.g2_spx {
                return Err(failed(named(&format!(
                    "BEACON key ({name}) is not generated correctly"
                ))));
            }
        }
    }

    // The stored `g2_sp` came from whatever challenge the reader guessed; this is the one
    // the chain actually commits to.
    let bound = |k: &PtauPubKey<C>, personalization: u8| PtauPubKey::<C> {
        g2_sp: get_g2_sp::<C>(personalization, &prev.next_challenge, &k.g1_s, &k.g1_sx),
        ..*k
    };
    let tau = bound(&cur.pubkeys.tau, PERSONALIZATION_TAU);
    let alpha = bound(&cur.pubkeys.alpha, PERSONALIZATION_ALPHA);
    let beta = bound(&cur.pubkeys.beta, PERSONALIZATION_BETA);

    for (name, k) in [("tau", &tau), ("alpha", &alpha), ("beta", &beta)] {
        if !same_ratio(&k.g1_s, &k.g1_sx, &k.g2_sp, &k.g2_spx) {
            return Err(failed(named(&format!("INVALID key ({name})"))));
        }
    }

    // Each of these says "the same exponent that the key commits to was applied to the
    // accumulator". The two `sameRatio` argument orders are not interchangeable: the G1
    // pair carries the ratio for tauG1, alphaG1 and betaG1, and the G2 pair carries it for
    // tauG2 and betaG2 (`powersoftau_verify.js:95-123`).
    let checks: [(&str, bool); 5] = [
        (
            "INVALID tau*G1: it does not follow the previous contribution",
            same_ratio(&prev.tau_g1, &cur.tau_g1, &tau.g2_sp, &tau.g2_spx),
        ),
        (
            "INVALID tau*G2: it does not follow the previous contribution",
            same_ratio(&tau.g1_s, &tau.g1_sx, &prev.tau_g2, &cur.tau_g2),
        ),
        (
            "INVALID alpha*G1: it does not follow the previous contribution",
            same_ratio(&prev.alpha_g1, &cur.alpha_g1, &alpha.g2_sp, &alpha.g2_spx),
        ),
        (
            "INVALID beta*G1: it does not follow the previous contribution",
            same_ratio(&prev.beta_g1, &cur.beta_g1, &beta.g2_sp, &beta.g2_spx),
        ),
        (
            "INVALID beta*G2: it does not follow the previous contribution",
            same_ratio(&beta.g1_s, &beta.g1_sx, &prev.beta_g2, &cur.beta_g2),
        ),
    ];
    for (message, ok) in checks {
        if !ok {
            return Err(failed(named(message)));
        }
    }
    Ok(())
}

/// What one point section's random linear combination produced.
struct PowersCheck<P: ark_ec::short_weierstrass::SWCurveConfig> {
    /// `sum r_i * P_i` over `i < n-1`.
    r1: Projective<P>,
    /// The same scalars against `P_{i+1}`, so `sameRatio(R1, R2, ...)` proves the whole
    /// section is a geometric sequence in one pairing rather than `n`.
    r2: Projective<P>,
    /// The points at the indexes the contribution record is supposed to have kept.
    singular: Vec<Affine<P>>,
}

/// `processSection` (`powersoftau_verify.js:338-395`): absorb the section's uncompressed
/// form into the next-challenge hash and build the two-sided random combination that
/// proves the powers step by a single exponent.
///
/// The cross-chunk link is not decoration. `r1`/`r2` inside a chunk only relate that
/// chunk's own points, so a fresh scalar ties the last point of one chunk to the first of
/// the next; without it a file could restart the sequence at every chunk boundary.
#[allow(clippy::too_many_arguments)]
fn verify_powers<C: CeremonyCurve, G: Group<C>>(
    file: &Ptau<C>,
    id: u32,
    n_points: usize,
    singular_indexes: &[usize],
    rng: &mut CeremonyRng,
    hasher: &mut Transcript,
    msm: &C::Msm<'_>,
    progress: &ProgressSink,
) -> Result<PowersCheck<G::Config>, CeremonyError> {
    let mut r1 = Projective::<G::Config>::zero();
    let mut r2 = Projective::<G::Config>::zero();
    let mut singular = Vec::new();
    let mut last_base: Option<Affine<G::Config>> = None;
    let mut u = vec![0u8; VERIFY_CHUNK.min(n_points.max(1)) * G::SG];

    let mut done = 0usize;
    while done < n_points {
        let n = (n_points - done).min(VERIFY_CHUNK);
        let bases = file.points::<G>(id, done, n)?;

        // The hash is one thread's work: the check runs on the others meanwhile.
        let u_out = &mut u[..n * G::SG];
        let (checked, ()) = rayon::join(
            || check_points::<C, G>(&bases, id, done),
            || {
                bases
                    .par_iter()
                    .zip(u_out.par_chunks_exact_mut(G::SG))
                    .for_each(|(p, dst)| G::encode_uncompressed(p, dst));
                hasher.update(u_out);
            },
        );
        checked?;

        // 32-bit scalars, the width `misc.getRandomBytes(4*(n-1))` gives multiExpAffine.
        let scalars: Vec<C::ScalarField> = (0..n.saturating_sub(1))
            .map(|_| C::ScalarField::from(rng.next_u32()))
            .collect();
        if let Some(last) = last_base {
            let r = C::ScalarField::from(rng.next_u32());
            r1 += last * r;
            r2 += bases[0] * r;
        }
        if n > 1 {
            r1 += G::msm(msm, &bases[..n - 1], &scalars)?;
            r2 += G::msm(msm, &bases[1..], &scalars)?;
        }
        last_base = Some(bases[n - 1]);

        for &sp in singular_indexes {
            if sp >= done && sp < done + n {
                singular.push(bases[sp - done]);
            }
        }
        progress.advance(work_of::<C, G>(n));
        done += n;
    }
    Ok(PowersCheck { r1, r2, singular })
}

/// `verifyLagrangeEvaluations` (`powersoftau_verify.js:398-489`): the prepared section is
/// the group iFFT of the raw one, so for a random `r`, `<raw, r>` must equal
/// `<lagrange, fft(r)>`.
///
/// That identity holds for any consistent root of unity, since the DFT matrix is symmetric
/// and `iFFT^T * fft` is the identity, and it needs no group FFT on the verifier's side:
/// the transform moves onto the scalars, where the existing `snarkrs-ntt` can do it.
///
/// The `power+1` block of section 12 is the exception the whole section table turns on.
/// tauG1 holds `2n-1` points, so the top block's last input is the point at infinity and
/// its scalar is forced to zero (`:428-433`, `:444-446`); reading `2n` points from a
/// `2n-1` point section would run past the end.
///
/// Both inner products are sums, so each runs over [`LAGRANGE_CHUNK`] points at a time and
/// adds up: the points of a block are never decoded whole, and what a block holds is its
/// scalars, which the NTT needs together. A block whose scalars and twiddles do not fit
/// `spill`'s limit ([`LAGRANGE_SCALAR_BYTES`] a point) keeps them in a scratch file in
/// `dir` instead and transforms them a slab at a time ([`spill::scalar_ntt`]): the same
/// scalars and the same two sums.
#[allow(clippy::too_many_arguments)]
fn verify_lagrange<C: CeremonyCurve, G: Group<C>>(
    file: &Ptau<C>,
    tau_section: u32,
    lagrange_section: u32,
    power: u32,
    seed: [u32; 8],
    msm: &C::Msm<'_>,
    ntt: &C::Ntt,
    limit: Option<u64>,
    dir: &std::path::Path,
    progress: &ProgressSink,
) -> Result<(), CeremonyError> {
    let done = |n: usize| progress.advance(work_of::<C, G>(n));
    let top = if tau_section == ptau::S_TAU_G1 {
        power + 1
    } else {
        power
    };
    for p in 0..=top {
        let n = 1usize << p;
        let padded = tau_section == ptau::S_TAU_G1 && p == power + 1;
        let raw_len = if padded { n - 1 } else { n };
        let domain = Domain::<C>::new(n)
            .map_err(|e| CeremonyError::malformed(lagrange_section, e.to_string()))?;
        // Scalars `at..at + m` of the block: 32 bits each, the padded block's last zero.
        let mut rng = CeremonyRng::public(&seed);
        let mut draw = |at: usize, m: usize| -> Vec<C::ScalarField> {
            (at..at + m)
                .map(|i| {
                    if padded && i == n - 1 {
                        C::ScalarField::zero()
                    } else {
                        C::ScalarField::from(rng.next_u32())
                    }
                })
                .collect()
        };

        let chunk = LAGRANGE_CHUNK.min(n) as u64 * LAGRANGE_POINT_BYTES;
        let (raw, transformed) = match limit {
            Some(limit) if n as u64 * LAGRANGE_SCALAR_BYTES + chunk > limit => {
                // A multiexp the limit holds, and the scalars the transform may.
                let (slab, piece) = spill::scalar_plan::<C::ScalarField>(
                    n,
                    limit,
                    LAGRANGE_CHUNK,
                    LAGRANGE_POINT_BYTES,
                );
                let fr = size_of::<<C::ScalarField as PrimeField>::BigInt>();
                let scalars = spill::ScalarFile::create(dir, n, 4, (n * fr) as u64)?;
                let mut raw = Projective::<G::Config>::zero();
                for at in (0..n).step_by(piece) {
                    let s = draw(at, piece.min(n - at));
                    scalars.write(at, &s)?;
                    let m = s.len().min(raw_len - at);
                    if m > 0 {
                        raw += G::msm(msm, &file.points::<G>(tau_section, at, m)?, &s[..m])?;
                        done(m);
                    }
                    drop(s);
                    spill::release_freed();
                }
                let mut transformed = Projective::<G::Config>::zero();
                spill::scalar_ntt(
                    n,
                    domain.group_gen(),
                    None,
                    &scalars,
                    C::new_ntt,
                    // A length `n` divides into has a domain of its own.
                    |ntt, a| {
                        if let Ok(d) = Domain::<C>::new(a.len()) {
                            C::ntt_forward(ntt, &d, a)
                        }
                    },
                    slab,
                    piece,
                    dir,
                    |runs, s| {
                        let mut bytes = Vec::with_capacity(s.len() * G::SG);
                        for r in runs.ranges() {
                            let at = n - 1 + r.start;
                            bytes.extend_from_slice(file.section_elements(
                                lagrange_section,
                                G::SG,
                                at,
                                r.len(),
                            )?);
                        }
                        let bases =
                            binfile::decode_records(&bytes, G::SG, Affine::identity(), |_, b| {
                                G::decode_lem(b)
                            })?;
                        drop(bytes);
                        if let Some(i) = G::first_unsafe(&bases) {
                            return Err(outside::<C, G>(lagrange_section, n - 1 + runs.element(i)));
                        }
                        transformed += G::msm_in_subgroup(msm, &bases, s)?;
                        done(s.len());
                        drop(bases);
                        spill::release_freed();
                        Ok(())
                    },
                )?;
                (raw, transformed)
            }
            _ => {
                let scalars = draw(0, n);
                let raw = chunked_msm::<C, G>(
                    file,
                    tau_section,
                    0..raw_len,
                    &scalars,
                    msm,
                    false,
                    &done,
                )?;

                // `Fr.fft` over the same random vector. snarkjs re-seeds the RNG to rebuild
                // it rather than keeping it, which is why the zero at the top of the padded
                // block has to be reproduced in both copies.
                let scalars = C::ntt_forward_vec(ntt, &domain, scalars);

                // Block `p` starts at element `2^p - 1`, the same seek
                // `powersoftau_verify.js:478` makes.
                let section = lagrange_section;
                (
                    raw,
                    chunked_msm::<C, G>(
                        file,
                        section,
                        n - 1..2 * n - 1,
                        &scalars,
                        msm,
                        true,
                        &done,
                    )?,
                )
            }
        };

        if raw != transformed {
            return Err(failed(format!(
                "phase2 calculation of section {lagrange_section} does not match the powers of tau at 2^{p}"
            )));
        }
    }
    Ok(())
}

/// Bytes a point of a block's scalars and their NTT's twiddles take in RAM, the estimate
/// [`verify_lagrange`] holds against the limit: 48 on BN254's in-place transform, 64 while
/// BLS12-381's gathers the scalars into a second vector.
const LAGRANGE_SCALAR_BYTES: u64 = 64;

/// Bytes a decoded point of a [`LAGRANGE_CHUNK`] and the multiexp's share of it take, G2's.
const LAGRANGE_POINT_BYTES: u64 = 400;

/// Points per multiexp of [`chunked_msm`]: 2^20 G1 points are 64 MB on BN254, and a
/// Pippenger over that many has its widest window already.
const LAGRANGE_CHUNK: usize = 1 << 20;

/// `sum_i P_i scalars[i]` over the points `range` of section `id`, a multiexp of
/// [`LAGRANGE_CHUNK`] points at a time and `done` told of each. Scalars past the range's
/// length are left out, which is the padded block's zero. `check` puts each chunk through [`check_points`] first,
/// which a raw section [`verify_powers`] has already been through does not need.
fn chunked_msm<C: CeremonyCurve, G: Group<C>>(
    file: &Ptau<C>,
    id: u32,
    range: std::ops::Range<usize>,
    scalars: &[C::ScalarField],
    msm: &C::Msm<'_>,
    check: bool,
    done: &dyn Fn(usize),
) -> Result<Projective<G::Config>, CeremonyError> {
    let (offset, len) = (range.start, range.len());
    let mut sum = Projective::<G::Config>::zero();
    for start in (0..len).step_by(LAGRANGE_CHUNK) {
        let m = LAGRANGE_CHUNK.min(len - start);
        let bases = file.points::<G>(id, offset + start, m)?;
        let scalars = &scalars[start..start + m];
        sum += if check {
            check_points::<C, G>(&bases, id, offset + start)?;
            G::msm_in_subgroup(msm, &bases, scalars)?
        } else {
            G::msm(msm, &bases, scalars)?
        };
        done(m);
    }
    Ok(sum)
}

/// `powersoftau verify`: walk the contribution chain, check each key's same-ratio pairs
/// against the recomputed `g2_sp`, check the stored generators at the head of each
/// section, and recompute the final next-challenge hash. Every point of sections 2 to 5
/// and 12 to 15 is checked on the curve and in the order-r subgroup as it is read, which
/// snarkjs does not do.
///
/// Three long serial jobs run side by side: the first challenge hash, about 103 GB of
/// BLAKE2b at `ceremonyPower` 28; each beacon's `2^numIterationsExp` rounds of SHA-256,
/// 2^31 of them on the PPoT beacon, on at most `BEACON_THREADS` threads and refused
/// unrun over [`BEACON_VERIFY_EXP_MAX`]; and the section checks on this thread. Every one
/// is joined before any verdict, and a failure is reported in snarkjs' order: the last
/// contribution first, because everything else in the file is checked against it, then
/// the powers, then the earlier records, then the Lagrange sections
/// (`powersoftau_verify.js:129-285`).
///
/// A chain of beacons alone verifies with a warning to [`PtauVerifyOptions::log`];
/// `options` can refuse it and move the beacon bound.
#[cfg(not(target_family = "wasm"))]
pub fn verify<C: CeremonyCurve>(
    ptau: &Path,
    options: &PtauVerifyOptions,
) -> Result<PtauVerifyReport, CeremonyError> {
    verify_io::<C>(ptau, options)
}

/// [`verify`] of a file at a path or in memory, which spills only into a [`Spill::dir`] that
/// is given.
pub fn verify_io<C: CeremonyCurve>(
    ptau: impl Into<Input>,
    options: &PtauVerifyOptions,
) -> Result<PtauVerifyReport, CeremonyError> {
    let ptau = ptau.into();
    let (spill, progress) = (&options.spill.beside(ptau.path()), &options.progress);
    let file = Ptau::<C>::open_io(ptau)?;
    let header = *file.header();
    progress.phase("hashing the first challenge", None);
    let first_challenge = first_challenge_hash::<C>(header.ceremony_power);
    let contributions = file.contributions_from(&first_challenge)?;
    if contributions.is_empty() {
        return Err(failed(
            "this file has no contribution, it cannot be used in production",
        ));
    }
    let beacons_only = contributions
        .iter()
        .all(|c| c.kind == ContributionKind::Beacon);
    if beacons_only && options.strict {
        return Err(failed(BEACONS_ONLY));
    }
    // Ahead of any work: a beacon over the bound is a verify that does not return.
    let todo: Vec<usize> = (0..contributions.len())
        .filter(|&i| contributions[i].kind == ContributionKind::Beacon)
        .collect();
    for &i in &todo {
        match contributions[i].params.num_iterations_exp {
            Some(exp) if exp > options.max_beacon_exp => {
                return Err(failed(format!(
                    "the beacon in contribution #{} takes 2^{exp} rounds of SHA-256, over the \
                     2^{} this verify recomputes; raise max_beacon_exp to check it",
                    i + 1,
                    options.max_beacon_exp
                )))
            }
            _ => {}
        }
    }
    let last = contributions.len() - 1;
    let cur = &contributions[last];
    let mut rng = rng_from_entropy("g16 ptau verify")?;

    let next = std::sync::atomic::AtomicUsize::new(0);
    let recompute = || {
        let mut done = Vec::new();
        while let Some(&i) = todo.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            done.push((i, beacon_rng(i + 1, &contributions[i])));
        }
        done
    };
    let (mut beacons, sections, lagrange) = std::thread::scope(|s| {
        let workers = match threads::AVAILABLE {
            true => BEACON_THREADS.min(todo.len()),
            false => 0,
        };
        let workers: Vec<_> = (0..workers).map(|_| s.spawn(recompute)).collect();

        let sections = verify_sections(&file, header, cur, &mut rng, progress);
        // Its seed comes off the same RNG after the section scalars, as in snarkjs. A
        // section failure is reported ahead of it whatever it finds, so it is not run
        // behind one.
        let lagrange = sections
            .is_ok()
            .then(|| verify_prepared(&file, header.power, &mut rng, spill, progress));
        let here = !threads::AVAILABLE && !todo.is_empty();
        if here || workers.iter().any(|w| !w.is_finished()) {
            progress.phase("recomputing the beacons", None);
        }

        let mut beacons: Vec<Option<_>> = (0..contributions.len()).map(|_| None).collect();
        let here = if here { recompute() } else { Vec::new() };
        for (i, rng) in here {
            beacons[i] = Some(rng);
        }
        for w in workers {
            for (i, rng) in w.join().expect("beacon worker panicked") {
                beacons[i] = Some(rng);
            }
        }
        (beacons, sections, lagrange)
    });

    let predecessor = |i: usize| match i {
        0 => Predecessor::initial(first_challenge),
        _ => Predecessor::of(&contributions[i - 1]),
    };

    verify_contribution(last + 1, cur, &predecessor(last), beacons[last].take())?;
    let next_challenge_checked = sections?;
    for i in (0..last).rev() {
        verify_contribution(i + 1, &contributions[i], &predecessor(i), beacons[i].take())?;
    }
    let prepared = lagrange.expect("the Lagrange check runs whenever the sections pass")?;

    let contribution_hashes = contributions
        .iter()
        .map(|c| c.response_hash_at(header.ceremony_power))
        .collect::<Result<Vec<_>, _>>()?;
    if beacons_only {
        options.log.warn(&format!("WARNING: {BEACONS_ONLY}"));
    }

    Ok(PtauVerifyReport {
        power: header.power,
        ceremony_power: header.ceremony_power,
        prepared,
        contribution_hashes,
        contribution_kinds: contributions.iter().map(|c| c.kind).collect(),
        next_challenge_checked,
    })
}

/// Why a chain of beacons alone is no ceremony, [`PtauVerifyOptions::strict`]'s refusal
/// and otherwise a warning.
const BEACONS_ONLY: &str = "every contribution to this file is a beacon, so its tau, alpha \
    and beta follow from public values and no key made from it is secure";

/// The point sections against the last contribution `cur`: each section's powers, the
/// generators at its head, and the next-challenge hash over all of them
/// (`powersoftau_verify.js:167-252`). Returns whether that hash was compared, which a
/// truncated file skips.
fn verify_sections<C: CeremonyCurve>(
    file: &Ptau<C>,
    header: PtauHeader,
    cur: &PtauContribution<C>,
    rng: &mut CeremonyRng,
    progress: &ProgressSink,
) -> Result<bool, CeremonyError> {
    let n = 1usize << header.power;
    let work = point_work(4 * n - 1, false) + point_work(n, true);
    progress.phase("checking the powers of tau", Some(work));
    let msm = C::cpu_msm();
    let msm = msm.as_ref();
    let same_ratio = same_ratio::<C>;
    let (g1, g2) = (C::G1Affine::generator(), C::G2Affine::generator());

    // The next-challenge hash is rebuilt from the file's own bytes, seeded with the last
    // contribution's reconstructed response hash.
    let mut hasher = Transcript::new();
    hasher.update(&cur.response_hash_at(header.ceremony_power)?);

    let tau1 = verify_powers::<C, G1>(
        file,
        ptau::S_TAU_G1,
        n * 2 - 1,
        &[0, 1],
        rng,
        &mut hasher,
        msm,
        progress,
    )?;
    if !same_ratio(
        &tau1.r1.into_affine(),
        &tau1.r2.into_affine(),
        &g2,
        &cur.tau_g2,
    ) {
        return Err(failed("tauG1 section: powers do not match"));
    }
    if tau1.singular[0] != g1 {
        return Err(failed(
            "first element of the tau*G1 section must be the generator",
        ));
    }
    if tau1.singular[1] != cur.tau_g1 {
        return Err(failed(
            "second element of the tau*G1 section does not match the contribution section",
        ));
    }

    let tau2 = verify_powers::<C, G2>(
        file,
        ptau::S_TAU_G2,
        n,
        &[0, 1],
        rng,
        &mut hasher,
        msm,
        progress,
    )?;
    if !same_ratio(
        &g1,
        &cur.tau_g1,
        &tau2.r1.into_affine(),
        &tau2.r2.into_affine(),
    ) {
        return Err(failed("tauG2 section: powers do not match"));
    }
    if tau2.singular[0] != g2 {
        return Err(failed(
            "first element of the tau*G2 section must be the generator",
        ));
    }
    if tau2.singular[1] != cur.tau_g2 {
        return Err(failed(
            "second element of the tau*G2 section does not match the contribution section",
        ));
    }

    for (id, head, what) in [
        (ptau::S_ALPHA_TAU_G1, cur.alpha_g1, "alpha*tau*G1"),
        (ptau::S_BETA_TAU_G1, cur.beta_g1, "beta*tau*G1"),
    ] {
        let r = verify_powers::<C, G1>(file, id, n, &[0], rng, &mut hasher, msm, progress)?;
        if !same_ratio(&r.r1.into_affine(), &r.r2.into_affine(), &g2, &cur.tau_g2) {
            return Err(failed(format!("{what} section: powers do not match")));
        }
        if r.singular[0] != head {
            return Err(failed(format!(
                "first element of the {what} section does not match the contribution section"
            )));
        }
    }

    // Section 6 is one point, so it gets no combination, only the hash and the comparison.
    let beta_g2 = file.g2_points(ptau::S_BETA_G2, 0, 1)?[0];
    hasher.update_g2::<C>(&beta_g2);
    if beta_g2 != cur.beta_g2 {
        return Err(failed(
            "the betaG2 section does not match the contribution section",
        ));
    }

    // Skipped on a truncated file, whose points are a prefix of the ones that were hashed
    // (`powersoftau_verify.js:247-252`).
    let next_challenge_checked = !header.is_truncated_ceremony();
    if next_challenge_checked && hasher.finalize() != cur.next_challenge {
        return Err(failed(
            "hash of the values does not match the next challenge of the last contributor",
        ));
    }
    Ok(next_challenge_checked)
}

/// The Lagrange sections of a prepared file, or nothing on one that is not. Returns
/// whether the file is prepared (`powersoftau_verify.js:268-283`).
fn verify_prepared<C: CeremonyCurve>(
    file: &Ptau<C>,
    power: u32,
    rng: &mut CeremonyRng,
    spill: &Spill,
    progress: &ProgressSink,
) -> Result<bool, CeremonyError> {
    let (limit, dir) = (spill.policy.limit(), spill.dir());
    let prepared = file.is_prepared();
    if prepared {
        // A multiexp over the powers and one over the block, each block of the four
        // sections: tau in G1 goes a power further, padded by one point.
        let section = |top: u32| 2 * ((2usize << top) - 1);
        let work = point_work(section(power + 1) - 1 + 2 * section(power), false)
            + point_work(section(power), true);
        progress.phase("checking the Lagrange sections", Some(work));
        let msm = C::cpu_msm();
        let msm = msm.as_ref();
        let ntt = C::new_ntt();
        // One seed for all four sections and every power, the way snarkjs draws it once
        // outside the loop (`powersoftau_verify.js:404-407`).
        let mut seed = [0u32; 8];
        for w in seed.iter_mut() {
            *w = rng.next_u32();
        }
        verify_lagrange::<C, G1>(
            file,
            ptau::S_TAU_G1,
            ptau::S_LAGRANGE_TAU_G1,
            power,
            seed,
            msm,
            &ntt,
            limit,
            dir,
            progress,
        )?;
        verify_lagrange::<C, G2>(
            file,
            ptau::S_TAU_G2,
            ptau::S_LAGRANGE_TAU_G2,
            power,
            seed,
            msm,
            &ntt,
            limit,
            dir,
            progress,
        )?;
        verify_lagrange::<C, G1>(
            file,
            ptau::S_ALPHA_TAU_G1,
            ptau::S_LAGRANGE_ALPHA_TAU_G1,
            power,
            seed,
            msm,
            &ntt,
            limit,
            dir,
            progress,
        )?;
        verify_lagrange::<C, G1>(
            file,
            ptau::S_BETA_TAU_G1,
            ptau::S_LAGRANGE_BETA_TAU_G1,
            power,
            seed,
            msm,
            &ntt,
            limit,
            dir,
            progress,
        )?;
    }
    Ok(prepared)
}

/// The two bounds snarkjs enforces on a beacon before it opens a file
/// (`powersoftau_beacon.js:26-42`, `zkey_beacon.js:38-42`).
///
/// Both phases call this, and phase 2 has to: it reads `numIterationsExp` as a raw byte
/// out of section 10, and [`crate::transcript::rng_from_beacon_params`] turns it into
/// `2^exp` SHA-256 rounds with nothing else between them. The checked exponent comes back
/// as the [`BeaconIterations`] that function takes.
pub(crate) fn check_beacon(
    beacon_hash: &[u8],
    num_iterations_exp: u8,
) -> Result<BeaconIterations, CeremonyError> {
    if beacon_hash.is_empty() {
        return Err(CeremonyError::BadParams(
            "invalid beacon hash: it must be a valid hexadecimal sequence".into(),
        ));
    }
    if beacon_hash.len() > BEACON_HASH_MAX_BYTES {
        return Err(CeremonyError::BadParams(format!(
            "maximum length of beacon hash is {BEACON_HASH_MAX_BYTES} bytes, got {}",
            beacon_hash.len()
        )));
    }
    BeaconIterations::new(num_iterations_exp)
}

/// Parse and bounds-check the two beacon arguments the way snarkjs does before it touches
/// a file: a non-empty, even-length hex string of at most 255 bytes, and an exponent in
/// `10..=63`.
///
/// snarkjs decodes with a `[\da-f]{2}/gi` scan and then asserts `bytes*2 == str.length`
/// (`powersoftau_beacon.js:27-33`), which makes the accepted set exactly "even-length,
/// all hex". A `0x` prefix is stripped before the scan but not before the length check
/// (`misc.js:230-236`), so `0x1234` is **rejected**; we reject it too rather than accept a
/// beacon snarkjs' own verifier would then be asked to reproduce from different bytes.
pub fn parse_beacon_args(
    beacon_hash_hex: &str,
    num_iterations_exp: &str,
) -> Result<(Vec<u8>, u8), CeremonyError> {
    let bad = || {
        CeremonyError::BadParams(format!(
            "invalid beacon hash `{beacon_hash_hex}`: it must be a valid hexadecimal sequence"
        ))
    };
    if beacon_hash_hex.is_empty() || !beacon_hash_hex.len().is_multiple_of(2) {
        return Err(bad());
    }
    let mut bytes = Vec::with_capacity(beacon_hash_hex.len() / 2);
    for pair in beacon_hash_hex.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(pair).map_err(|_| bad())?;
        bytes.push(u8::from_str_radix(s, 16).map_err(|_| bad())?);
    }
    // `parseInt` would take the leading digits of "12abc"; a silently different exponent
    // is a silently different beacon, so this is strict where snarkjs is lax.
    let exp: u8 = num_iterations_exp.parse().map_err(|_| {
        CeremonyError::BadParams(format!(
            "invalid numIterationsExp `{num_iterations_exp}`: must be between {BEACON_ITERATIONS_MIN} and {BEACON_ITERATIONS_MAX}"
        ))
    })?;
    check_beacon(&bytes, exp)?;
    Ok((bytes, exp))
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::Bn254;
    use snarkrs_field::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};
    use snarkrs_msm::{AccelError, CpuMsm, MsmBackend};
    use snarkrs_ntt::CpuNtt;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FailMsm {
        fail_at: usize,
        calls: AtomicUsize,
    }

    impl FailMsm {
        fn check(&self, op: &'static str) -> Result<(), AccelError> {
            if self.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.fail_at {
                return Err(AccelError::device("fake", op, "injected device loss"));
            }
            Ok(())
        }
    }

    impl MsmBackend for FailMsm {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn msm_g1(&self, _: &[G1Affine], _: &[Fr]) -> G1Projective {
            panic!("phase1 must not call legacy G1 MSM")
        }
        fn msm_g2(&self, _: &[G2Affine], _: &[Fr]) -> G2Projective {
            panic!("phase1 must not call legacy G2 MSM")
        }
        fn try_msm_g1(
            &self,
            bases: &[G1Affine],
            scalars: &[Fr],
        ) -> Result<G1Projective, AccelError> {
            self.check("msm_g1")?;
            CpuMsm::new().try_msm_g1(bases, scalars)
        }
        fn try_msm_g2(
            &self,
            bases: &[G2Affine],
            scalars: &[Fr],
        ) -> Result<G2Projective, AccelError> {
            self.check("msm_g2")?;
            CpuMsm::new().try_msm_g2(bases, scalars)
        }
    }

    fn check_errors<G: Group<Bn254>>(tau: u32, lagrange: u32, op: &'static str) {
        let dir =
            std::env::temp_dir().join(format!("snarkrs-phase1-msm-{op}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("raw.ptau");
        let prepared = dir.join("prepared.ptau");
        ptau_new::<Bn254>(2, &raw).unwrap();
        crate::prepare::prepare_phase2::<Bn254>(
            &raw,
            &prepared,
            &crate::CpuGroupFft,
            &crate::prepare::PrepareOptions::default(),
        )
        .unwrap();
        let file = crate::ptau::Ptau::<Bn254>::open(&prepared).unwrap();
        for fail_at in [1, 2] {
            for powers in [true, false] {
                let msm = FailMsm {
                    fail_at,
                    calls: AtomicUsize::new(0),
                };
                let result = if powers {
                    verify_powers::<Bn254, G>(
                        &file,
                        tau,
                        4,
                        &[0],
                        &mut CeremonyRng::from_seed_words([7; 8]),
                        &mut Transcript::new(),
                        &msm,
                        &ProgressSink::none(),
                    )
                    .map(|_| ())
                } else {
                    verify_lagrange::<Bn254, G>(
                        &file,
                        tau,
                        lagrange,
                        2,
                        [7; 8],
                        &msm,
                        &CpuNtt::new(),
                        None,
                        &dir,
                        &ProgressSink::none(),
                    )
                };
                assert!(
                    matches!(result, Err(CeremonyError::Accel(AccelError::Device { backend: "fake", op: actual, .. })) if actual == op)
                );
                assert_eq!(msm.calls.load(Ordering::Relaxed), fail_at);
            }
        }
        // In RAM, then every block through the scratch file.
        for limit in [None, Some(0)] {
            verify_lagrange::<Bn254, G>(
                &file,
                tau,
                lagrange,
                2,
                [7; 8],
                &CpuMsm::new(),
                &CpuNtt::new(),
                limit,
                &dir,
                &ProgressSink::none(),
            )
            .unwrap();
        }
        drop(file);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn verification_propagates_g1_msm_errors() {
        check_errors::<G1>(ptau::S_TAU_G1, ptau::S_LAGRANGE_TAU_G1, "msm_g1");
    }

    #[test]
    fn verification_propagates_g2_msm_errors() {
        check_errors::<G2>(ptau::S_TAU_G2, ptau::S_LAGRANGE_TAU_G2, "msm_g2");
    }

    /// Jobs cover each section in order, start on a `response_chunk` boundary, take
    /// [`KEY_GROUP`] chunks where the section has them, and fold a last piece shorter than a
    /// chunk into the job before it.
    #[test]
    fn jobs_split_sections_on_chunk_boundaries() {
        // 2^16-byte points: chunks of 16 G1 and 8 G2, groups of 256 and 128.
        let (sg1, sg2) = (1 << 16, 1 << 17);
        let plan = |id: u32, n_points: usize| SectionPlan {
            id,
            n_points,
            keep: 0,
        };
        let plans = [
            plan(ptau::S_TAU_G1, 256 * 3 + 5),
            plan(ptau::S_TAU_G2, 128 * 2 + 8),
            plan(ptau::S_ALPHA_TAU_G1, 256 + 17),
            plan(ptau::S_BETA_TAU_G1, 9),
            plan(ptau::S_BETA_G2, 1),
        ];
        let jobs = Job::split(&plans, true, (sg1, sg2), KEY_GROUP);
        let sizes: Vec<(u32, usize, usize)> = jobs.iter().map(|j| (j.id, j.done, j.n)).collect();
        assert_eq!(
            sizes,
            [
                (2, 0, 256),
                (2, 256, 256),
                (2, 512, 261),
                (3, 0, 128),
                (3, 128, 128),
                (3, 256, 8),
                (4, 0, 256),
                (4, 256, 17),
                (5, 0, 9),
                (6, 0, 1),
            ]
        );
        for j in &jobs {
            assert_eq!(j.g2, is_g2(plans[j.plan].id));
            assert_eq!(j.chunk, if j.g2 { 8 } else { 16 }.min(j.n_points));
            assert_eq!(j.done % j.chunk, 0);
        }
        // An engine's larger group.
        let jobs = Job::split(&plans, true, (sg1, sg2), 32);
        let sizes: Vec<(u32, usize)> = jobs.iter().map(|j| (j.id, j.n)).collect();
        assert_eq!(
            sizes,
            [
                (2, 512),
                (2, 261),
                (3, 256),
                (3, 8),
                (4, 273),
                (5, 9),
                (6, 1)
            ]
        );
    }
}
