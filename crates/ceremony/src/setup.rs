//! `groth16 setup`: an `.r1cs` and a prepared `.ptau` in, an initial `.zkey` out.
//!
//! `zkey_new.js:36-171`. Four things about this command surprise people who have only
//! read the paper:
//!
//! * **The initial key has `gamma = delta = 1` and setup performs no division.**
//!   `zkey_new.js:127-129` writes the plain generators as `gamma2`, `delta1` and `delta2`,
//!   so sections 3 and 8 are undivided. `zkey contribute` is what introduces a delta at
//!   all (`zkey_contribute.js:63-64, :90-92`).
//! * **This is not one big MSM, and it is not even MSM-bound.** `composeAndWritePoints`
//!   produces one output point per signal, dispatching a single scalar multiplication when
//!   a signal appears once and a multiexp when it appears more than once, then one
//!   batch-to-affine over the chunk (`zkey_new.js:459-491`). The shape is per-signal and
//!   the slots are tiny, so most of the arithmetic never reaches a multiexp at all. See
//!   [`setup`] for the measured split and what it means for a device.
//! * **Section 9 involves no arithmetic at all.** `writeHs` is a strided gather: read the
//!   `2*domainSize` Lagrange block of ptau section 12 and take every odd element
//!   (`zkey_new.js:186-191`). The `cirPower == Fr::TWO_ADICITY` case is different because
//!   that block came out of the coset branch and is laid out as two contiguous halves
//!   rather than interleaved, so it reads the second half in one go (`:192-194`).
//! * **The section write order is `1, 2, 4, 3, 9, 8, 5, 6, 7, 10`**, not id order
//!   (`zkey_new.js:76-168`). It changes both the file layout and `csHash`, so getting it
//!   wrong is not cosmetic.
//!
//! The one shipped bug that has to be reproduced rather than fixed lives in
//! [`hash_h_points`].

use std::ops::Range;
use std::path::Path;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::JoinHandle;
use std::time::Duration;

use ark_ec::short_weierstrass::{Affine, Projective};
use rayon::prelude::*;
use snarkrs_field::raw::RawField;
use snarkrs_field::{AffineRepr, Bn254, CurveGroup, CurveId, FftField, Fr, One, PrimeField, Zero};
use snarkrs_formats::binfile;
use snarkrs_formats::io::Draft;
use snarkrs_formats::zkey::Header;
use snarkrs_msm::glv::{self, GlvField};
use snarkrs_msm::xyzz::{to_projective, RawCurve, Xyzz};
use snarkrs_msm::AccelError;
use web_time::Instant;

use crate::progress::ProgressSink;
use crate::ptau::{self, Ptau};
use crate::r1cs::{Matrix, R1cs, S_CONSTRAINTS, TERM_BYTES};
use crate::snarkjs_log::LogSink;
use crate::spill::{Scratch, Spill};
use crate::transcript::{self, Digest, Transcript};
use crate::write::BinFileWriter;
use crate::{threads, CeremonyCurve, CeremonyError, Input, Output};

/// zkey section ids, in id order rather than write order.
pub const S_PROTOCOL: u32 = 1;
pub const S_HEADER: u32 = 2;
pub const S_IC: u32 = 3;
pub const S_COEFFS: u32 = 4;
pub const S_A: u32 = 5;
pub const S_B1: u32 = 6;
pub const S_B2: u32 = 7;
pub const S_C: u32 = 8;
pub const S_H: u32 = 9;
pub const S_MPC_PARAMS: u32 = 10;

/// Sections a fresh zkey holds, and the number `createBinFile` declares
/// (`zkey_new.js:49`).
pub const ZKEY_SECTIONS: u32 = 10;

/// `.zkey` magic, and the version this crate writes.
pub const ZKEY_MAGIC: &[u8; 4] = b"zkey";
pub const ZKEY_VERSION: u32 = 1;
/// Both readers in `zkey_verify_frominit.js` pass a max version of 2 while every writer
/// emits 1, so 1 and 2 are both acceptable on read.
pub const ZKEY_MAX_VERSION: u32 = 2;

/// Section 4 record stride on BN254: three u32 indices then one 32-byte scalar.
pub const COEF_RECORD_BYTES: usize = 12 + crate::N8;

/// Section 4 records encoded per `write_bytes` call. Only a buffering choice: the bytes
/// are identical whatever the split, and 65536 records is 2.9 MB.
const COEF_BATCH: usize = 1 << 16;

/// Points per `normalize_batch` call in [`to_affine`]: one field inversion each, so the
/// split only trades inversions against scratch, and the affine output is the same.
const NORMALIZE_CHUNK: usize = 4096;

/// Points per `hashHPoints` chunk, snarkjs' `CHUNK_SIZE` at `zkey_new.js:505`. Unlike the
/// coefficient batch this one IS load bearing, because the missing `- i` at `:511` makes
/// the number of points hashed a function of it.
const H_CHUNK: usize = 1 << 14;

/// Differences per task of the H hash and the H check, which is also what shares one
/// inversion.
const DIFFERENCE_TASK: usize = 1024;

/// Terms in one accumulator slot below which a Pippenger multiexp is not worth its bucket
/// array, and the slot is summed by batched ladders instead (see [`compose`]).
///
/// snarkjs splits at 2 (`zkey_new.js:467-481`), but only because its alternative is a
/// round trip into a wasm worker either way. The sum is the same however it is computed,
/// and slots here are tiny: on `anon-aadhaar` the mean A slot holds three terms, so
/// dispatching a full MSM per slot would be several million bucket allocations.
///
/// 256 is tuned for [`snarkrs_msm::CpuMsm`] against the batched ladders, where a term costs
/// its additions and a share of doublings, about what a Pippenger over a slot of a few
/// hundred spends per term. On `js_16x16_d32`, whose C section has 21,897 slots of 32 or
/// more (55 terms on average), `compose_c` measured 2.14 s at 32, 1.81 at 128, 1.78 at 256
/// and 1.77 at 512. A backend whose dispatch costs more than a few hundred terms of
/// arithmetic wants a higher threshold still, and the trait has no way to say so. See
/// [`setup`].
pub(crate) const MULTIEXP_MIN_TERMS: usize = 256;

/// What a setup produced, for the CLI to print and a test to assert on.
#[derive(Clone, Debug)]
pub struct SetupReport {
    pub n_vars: usize,
    /// `nOutputs + nPubInputs`, the ONE signal excluded.
    pub n_public: usize,
    pub n_constraints: usize,
    pub domain_size: usize,
    pub cir_power: u32,
    /// Section 4's record count.
    pub n_coefs: usize,
    /// The circuit hash written into section 10, and the value every later contribution
    /// transcript is seeded with.
    pub cs_hash: Digest,
    /// Wall time per stage, in run order.
    pub phases: Vec<(&'static str, Duration)>,
}

/// `zkey_new.js:59` with the floor-log2 of `misc.js:53`:
/// `floor(log2(nConstraints + nPubInputs + nOutputs)) + 1`.
///
/// Note the consequence, which is not an off-by-one: for a total that is already a power
/// of two the domain still doubles, so `2^cirPower` is always strictly greater than
/// `nConstraints + nPublic`. That is precisely what makes the synthetic `nConstraints + s`
/// row indices land inside the `domainSize`-element Lagrange window.
pub fn circuit_power(n_constraints: usize, n_public: usize) -> u32 {
    crate::floor_log2((n_constraints + n_public) as u64) + 1
}

/// What a setup may leave unchecked, and how much RAM it may hold. Every check is on by
/// default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetupOptions {
    /// Skip the check that every ptau point the key is built from is on the curve and in
    /// the order-r subgroup, which stops a malformed or malicious ptau from making a key
    /// whose proofs can be unsound. The check reads every point a second time and is
    /// most of a second of a 2^21 setup, more on larger circuits, so a ptau that one
    /// checked run has already accepted makes every later setup on it faster with this
    /// set. A bad ptau trusted this way gives a bad key and no error. The coordinates are
    /// still range checked, and the header's three points still checked.
    pub trust_ptau: bool,
    /// Term lists that would not fit this limit in RAM are kept in a scratch file beside
    /// the output and loaded a signal range at a time instead (`SpilledTerms`). The
    /// bytes are the same either way. [`Spill::from_env`] by default.
    pub spill: Spill,
    /// What a circuit with custom gates gets. [`CustomGates::Warn`] by default.
    pub custom_gates: CustomGates,
    /// Where the custom gates warning goes.
    pub log: LogSink,
    /// Told how far the setup is. None by default.
    pub progress: ProgressSink,
}

impl Default for SetupOptions {
    fn default() -> Self {
        Self {
            trust_ptau: false,
            spill: Spill::from_env(),
            custom_gates: CustomGates::Warn,
            log: LogSink::default(),
            progress: ProgressSink::default(),
        }
    }
}

/// What setup does with an r1cs that has custom gates (sections 4 and 5), which a Groth16
/// key cannot hold: every relation they hold is left unconstrained.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CustomGates {
    /// Ignore them, as snarkjs does, with a warning.
    #[default]
    Warn,
    /// Refuse the circuit with [`CeremonyError::CustomGates`] before any section is made.
    Refuse,
}

/// The names [`SetupReport::phases`] and [`crate::contribute::ZkeyVerifyReport::phases`]
/// give the stages a caller may time.
pub mod laps {
    /// Section 5, composed.
    pub const A: &str = "A";
    /// Section 6, composed.
    pub const B1: &str = "B1";
    /// Section 7, composed.
    pub const B2: &str = "B2";
    /// `zkey verify`'s check of section 8 against the init key's.
    pub const L_CHECK: &str = "L check";
    /// `zkey verify`'s check of section 9 against the ptau.
    pub const H_CHECK: &str = "H check";
}

/// Run the whole setup on `C`, the curve both the r1cs and the ptau have to be on, under
/// `options`.
///
/// # `msm` accelerates a minority of this command, and on a device it costs more than it saves
///
/// The five [`compose_points_g1`] and [`compose_points_g2`] calls are 97.5% to 98.7% of the
/// run: the r1cs parse, the ptau read, the section-4 encode, the H gather and every write
/// together are under 2.5%. So the command is compute bound. What it is *not* is multiexp
/// bound, because `MULTIEXP_MIN_TERMS` sends almost everything to the loop below it:
///
/// | circuit | domain | terms in slots >= 32 | share of compose the MSM path holds |
/// |---|---|---:|---:|
/// | `prod_large_O1` | 2^20 | 4.8% | 0.50% |
/// | `prod_small_O1` | 2^17 | 3.8% | 0.25% |
/// | `prod_small_O2` | 2^16 | 75.8% | 45.1% |
/// | `prod_large_O2` | 2^18 | 74.2% | 42.9% |
///
/// The split inverts with circom's `-O` level, and `--O1` is the default, so on the output
/// circom produces with no flags an MSM that ran in zero time takes the 2^20 circuit from
/// 15.12 s to 15.04 s. What holds the rest is millions of scalar multiplications of one to
/// thirty terms each, which is a different kernel and would need a different seam: N terms
/// in, N products out, reduced per slot, rather than one multiexp per output point. (The
/// table and timings here are from when the threshold was 32 and the loop multiplied one
/// term at a time; `compose` is now that seam, and the threshold is 256.)
///
/// A device behind *this* parameter loses, and the reason is the per-slot dispatch. A
/// `--backend metal` run measures 1.15 ms per `msm_g1` call against 0.149 ms for a bare
/// Metal commit-and-wait, so the 97,648 slots of `prod_large_O2` are 112 s
/// of round trip on a command the CPU finishes in 46.8 s. Measured end to end on an M2 Max,
/// `--backend metal` against `--backend cpu`: 16.09 s vs 16.67 s at 2^20 `--O1`, 2.94 s vs
/// 3.00 s at 2^17 `--O1`, 28.2 s vs 9.5 s at 2^16 `--O2`, 144.5 s vs 46.8 s at 2^18 `--O2`.
/// Every one of those pairs is byte-identical, which is the property that matters here; the
/// numbers are why the backend that produced them is not the default.
#[cfg(not(target_family = "wasm"))]
pub fn setup<C: CeremonyCurve>(
    r1cs_path: &Path,
    ptau_path: &Path,
    out_path: &Path,
    msm: &C::Msm<'_>,
    options: &SetupOptions,
) -> Result<SetupReport, CeremonyError> {
    setup_io::<C>(r1cs_path, ptau_path, out_path, msm, options)
}

/// [`setup`] on files at a path or in memory. A key in memory spills only into a
/// [`Spill::dir`] that is given.
pub fn setup_io<'o, C: CeremonyCurve>(
    r1cs: impl Into<Input>,
    ptau: impl Into<Input>,
    out: impl Into<Output<'o>>,
    msm: &C::Msm<'_>,
    options: &SetupOptions,
) -> Result<SetupReport, CeremonyError> {
    let (r1cs, ptau) = (r1cs.into(), ptau.into());
    (out.into()).write(|draft| {
        let spill = options.spill.beside(draft.path());
        let setup = Prepared::<C>::open(
            &r1cs,
            &ptau,
            options.trust_ptau,
            options.custom_gates,
            &options.log,
        )?;
        let mut file = FileSink::<C>::create(draft)?;
        let report = setup.run(&mut file, msm, &spill, &options.progress)?;
        Ok((report, file.into_draft()?))
    })
}

/// A setup whose inputs are open and checked, and whose header is known, before any
/// section is produced.
pub(crate) struct Prepared<C: CeremonyCurve> {
    ptau: Ptau<C>,
    r1cs: R1cs<C>,
    header: Header<C>,
    /// [`SetupOptions::trust_ptau`].
    trust_ptau: bool,
}

impl<C: CeremonyCurve> Prepared<C> {
    pub(crate) fn open(
        r1cs_file: &Input,
        ptau_file: &Input,
        trust_ptau: bool,
        custom_gates: CustomGates,
        log: &LogSink,
    ) -> Result<Self, CeremonyError> {
        let ptau = Ptau::<C>::open_io(ptau_file)?;
        let r1cs = R1cs::<C>::open_io(r1cs_file)?;
        if r1cs.uses_custom_gates() {
            if custom_gates == CustomGates::Refuse {
                return Err(CeremonyError::CustomGates(
                    (r1cs_file.path())
                        .map_or_else(|| r1cs_file.to_string().into(), Path::to_path_buf),
                ));
            }
            log.warn(&format!(
                "warning: {} has custom gates (r1cs sections 4 and 5), which a Groth16 key \
                 cannot hold: they are ignored, as snarkjs ignores them, and every relation \
                 they hold is left unconstrained",
                r1cs_file
            ));
        }
        let cir_power = r1cs.header().cir_power();

        // Order matters only for the message a caller sees: snarkjs tests the power first
        // (`zkey_new.js:61`) and only then section 12 (`:66`).
        if cir_power > ptau.power() {
            return Err(CeremonyError::PtauTooSmall {
                needed: cir_power,
                have: ptau.power(),
            });
        }
        if !ptau.is_prepared() {
            return Err(CeremonyError::NotPrepared);
        }

        // `vk_alpha_1` and `vk_beta_1` are element 0 of the alpha and beta ptau sections,
        // that is `alpha*tau^0*G1` and `beta*tau^0*G1` (`zkey_new.js:101,107,113`). Reading
        // them from the Lagrange sections instead would give `alpha*L_0(tau)*G1`, which for
        // a one-element domain is the same point and for every real domain is not.
        let alpha_g1 = ptau.g1_points(ptau::S_ALPHA_TAU_G1, 0, 1)?[0];
        let beta_g1 = ptau.g1_points(ptau::S_BETA_TAU_G1, 0, 1)?[0];
        let beta_g2 = ptau.g2_points(ptau::S_BETA_G2, 0, 1)?[0];
        for (id, unsafe_point) in [
            (ptau::S_ALPHA_TAU_G1, C::first_unsafe_g1(&[alpha_g1])),
            (ptau::S_BETA_TAU_G1, C::first_unsafe_g1(&[beta_g1])),
            (ptau::S_BETA_G2, C::first_unsafe_g2(&[beta_g2])),
        ] {
            if unsafe_point.is_some() {
                return Err(CeremonyError::malformed(
                    id,
                    "point 0 is off the curve or outside the order-r subgroup",
                ));
            }
        }

        let header = Header::<C> {
            n_vars: r1cs.header().n_vars,
            n_public: r1cs.header().n_public() as u32,
            domain_size: r1cs.header().domain_size() as u32,
            alpha_g1,
            beta_g1,
            beta_g2,
            gamma_g2: C::G2Affine::generator(),
            delta_g1: C::G1Affine::generator(),
            delta_g2: C::G2Affine::generator(),
        };
        Ok(Self {
            ptau,
            r1cs,
            header,
            trust_ptau,
        })
    }

    /// Section 2 of the key [`Prepared::run`] produces.
    pub(crate) fn header(&self) -> &Header<C> {
        &self.header
    }

    /// Produce every section into `sink`, in write order.
    ///
    /// When the sink has [`SetupSink::combine`] scalars, one per signal below 2^128,
    /// sections 5 to 7 are not composed at all: [`SetupSink::combined`] gets what each would
    /// sum to under those scalars, from the Lagrange bases ([`combine_sections`]), and
    /// [`SetupSink::supply`] the points csHash hashes in their place.
    ///
    /// The term lists are held in RAM unless `spill`'s limit says they do not fit, and
    /// then go through a scratch file a signal range at a time ([`SpilledTerms`]).
    pub(crate) fn run<'r, S: SetupSink<'r, C>>(
        &self,
        sink: &mut S,
        msm: &C::Msm<'_>,
        spill: &Spill,
        progress: &ProgressSink,
    ) -> Result<SetupReport, CeremonyError> {
        let Self {
            ptau,
            r1cs,
            header,
            trust_ptau,
        } = self;
        let (check_ptau, dir) = (!*trust_ptau, spill.dir());
        let n_vars = r1cs.header().n_vars as usize;
        let n_public = r1cs.header().n_public();
        let n_constraints = r1cs.header().n_constraints as usize;
        let cir_power = r1cs.header().cir_power();
        let domain_size = r1cs.header().domain_size();
        let mut phases = Phases::start();

        sink.header(header)?;
        // The six header points, uncompressed, in write order (`zkey_new.js:104,110,116,
        // :130-132`). The scalars beside them on disk are never hashed.
        let mut header_hash = Transcript::new();
        header_hash.update_g1::<C>(&header.alpha_g1);
        header_hash.update_g1::<C>(&header.beta_g1);
        header_hash.update_g2::<C>(&header.beta_g2);
        header_hash.update_g2::<C>(&header.gamma_g2);
        header_hash.update_g1::<C>(&header.delta_g1);
        header_hash.update_g2::<C>(&header.delta_g2);
        let cs = CsHash::spawn(header_hash)?;

        progress.phase("reading the constraints", None);
        // The r1cs walks are serial and the Lagrange check is not, so they run side by
        // side; an r1cs error still wins, as it would have run first.
        let combine = sink.combine();
        let ab = combine.is_none();
        let key_bytes = if sink.writes() {
            key_bytes::<C>(r1cs, domain_size)
        } else {
            0
        };
        let (terms, bases) = rayon::join(
            || -> Result<Terms, CeremonyError> {
                let counts = TermCounts::walk(r1cs, domain_size, ab)?;
                let n = coef_count(counts.n_coefs)?;
                sink.start(S_COEFFS)?;
                sink.bytes(&n.to_le_bytes())?;
                let records = |batch: &[CoefRecord]| sink.bytes(&encode_coefficients(r1cs, batch)?);
                let terms = match counts.range_budget(spill.policy.limit(), ab) {
                    None => Terms::Ram(counts.fill(r1cs, ab, records)?),
                    Some(budget) => {
                        Terms::Spilled(counts.spill(r1cs, ab, records, budget, dir, key_bytes)?)
                    }
                };
                sink.end()?;
                Ok(terms)
            },
            || LagrangeBlocks::<C>::read_with(ptau, domain_size, check_ptau),
        );
        let mut terms = terms?;
        let bases = bases?;
        phases.lap("constraints");

        let tick = |terms: u64| progress.advance(terms);
        let g1 = |slots: SlotRange<'_>| compose_points_g1(slots.counted(&tick), &bases, r1cs, msm);
        let ic = terms.section(List::IcC, 0..n_public + 1);
        progress.phase("composing IC", ic.terms());
        point_section::<C, _, _, _>(sink, &cs, S_IC, &ic, g1, emit_g1::<C, S>)?;
        drop(ic);
        phases.lap("IC");

        if sink.wants(S_H) {
            progress.phase("gathering H", Some(domain_size as u64));
            sink.start(S_H)?;
            h_points(ptau, domain_size, check_ptau, |points| {
                progress.advance(points.len() as u64);
                sink.g1(points)
            })?;
            sink.end()?;
            phases.lap("H");
        }
        // A point short of the domain where one chunk holds it, and the whole of it otherwise
        // ([`hash_h_points`]).
        let hashed = domain_size - usize::from(domain_size <= H_CHUNK);
        progress.phase("hashing H", Some(hashed as u64));
        hash_h_points_into(ptau, domain_size, |b| {
            progress.advance((b.len() / C::SG1) as u64);
            cs.send(b)
        })?;
        phases.lap("H hash");

        let c = terms.section(List::IcC, n_public + 1..n_vars);
        progress.phase("composing C", c.terms());
        point_section::<C, _, _, _>(sink, &cs, S_C, &c, g1, emit_g1::<C, S>)?;
        drop(c);
        phases.lap("C");
        // IC and C are written, and their list is the largest of the three.
        terms.release(List::IcC);

        if let Some(scalars) = combine {
            // csHash still covers sections 5 to 7, hashed as the sink supplies them, each
            // after its slot count as `point_section` would send it.
            let spilled = matches!(terms, Terms::Spilled(_));
            let rows = n_constraints + n_public + 1;
            progress.phase("combining A, B1 and B2", Some(rows as u64));
            let (sums, supplied) = rayon::join(
                || combine_sections(r1cs, &bases, scalars, n_public, msm, spilled, &tick),
                || -> Result<(), CeremonyError> {
                    // One slot per signal, as `Accumulators` would hold them.
                    for id in [S_A, S_B1, S_B2] {
                        cs.send((n_vars as u32).to_be_bytes().to_vec());
                        sink.supply(id, &|bytes| cs.send(bytes))?;
                    }
                    Ok(())
                },
            );
            supplied?;
            sink.combined(sums?)?;
            phases.lap("A, B1, B2 combined");
        } else {
            let a = terms.section(List::A, 0..n_vars);
            progress.phase("composing A", a.terms());
            point_section::<C, _, _, _>(sink, &cs, S_A, &a, g1, emit_g1::<C, S>)?;
            drop(a);
            phases.lap(laps::A);
            terms.release(List::A);
            let b1 = terms.section(List::B, 0..n_vars);
            progress.phase("composing B1", b1.terms());
            point_section::<C, _, _, _>(sink, &cs, S_B1, &b1, g1, emit_g1::<C, S>)?;
            drop(b1);
            phases.lap(laps::B1);
            let b2 = terms.section(List::B, 0..n_vars);
            progress.phase("composing B2", b2.terms());
            let g2 =
                |slots: SlotRange<'_>| compose_points_g2(slots.counted(&tick), &bases, r1cs, msm);
            point_section::<C, _, _, _>(sink, &cs, S_B2, &b2, g2, emit_g2::<C, S>)?;
            drop(b2);
            phases.lap(laps::B2);
        }
        let n_coefs = terms.n_coefs();
        let spilled = matches!(terms, Terms::Spilled(_));
        drop(terms);
        if spilled {
            // The last range and chunk, for whatever the caller holds next.
            crate::spill::release_freed();
        }

        progress.phase("hashing the circuit", None);
        let cs_hash = cs.finish().finalize();
        phases.lap("csHash");
        sink.finish(&cs_hash)?;

        Ok(SetupReport {
            n_vars,
            n_public,
            n_constraints,
            domain_size,
            cir_power,
            n_coefs,
            cs_hash,
            phases: phases.laps,
        })
    }
}

/// Wall time per stage of a run, for `-v`.
struct Phases {
    at: Instant,
    laps: Vec<(&'static str, Duration)>,
}

impl Phases {
    fn start() -> Self {
        Self {
            at: Instant::now(),
            laps: Vec::new(),
        }
    }

    fn lap(&mut self, name: &'static str) {
        let now = Instant::now();
        self.laps.push((name, now - self.at));
        self.at = now;
    }
}

/// Where [`Prepared::run`]'s sections go: a file for `groth16 setup`, or a comparison
/// against a contributed key for `zkey verify` (`crate::contribute`).
///
/// Sections arrive in write order, each as [`SetupSink::start`], its body in any number of
/// pieces, then [`SetupSink::end`]. A point section arrives [`SECTION_CHUNK`] points at a
/// time, so neither side ever holds a whole one.
pub(crate) trait SetupSink<'r, C: CeremonyCurve>: Send {
    /// False for a section whose body the sink ignores, so it is never produced. Only
    /// section 9 is optional, because it alone is not hashed.
    fn wants(&self, _id: u32) -> bool {
        true
    }
    /// True when the sink writes the key to disk, beside any scratch file the run makes.
    fn writes(&self) -> bool {
        false
    }
    /// Sections 1 and 2.
    fn header(&mut self, header: &Header<C>) -> Result<(), CeremonyError>;
    fn start(&mut self, id: u32) -> Result<(), CeremonyError>;
    fn bytes(&mut self, bytes: &[u8]) -> Result<(), CeremonyError>;
    fn g1(&mut self, points: &[C::G1Affine]) -> Result<(), CeremonyError>;
    fn g2(&mut self, points: &[C::G2Affine]) -> Result<(), CeremonyError>;
    fn end(&mut self) -> Result<(), CeremonyError>;
    /// Section 10, once the hash is known.
    fn finish(&mut self, cs_hash: &Digest) -> Result<(), CeremonyError>;
    /// One scalar per signal, below 2^128, when [`Prepared::run`] is to combine sections 5
    /// to 7 under them rather than compose them.
    fn combine(&self) -> Option<&'r [u128]> {
        None
    }
    /// Section `id`, one of 5 to 7, when [`Prepared::run`] combines them rather than
    /// composing them: the sink checks the points it has for it, and sends their
    /// uncompressed encoding to `hash`, in order, for csHash.
    fn supply(&mut self, id: u32, _hash: &(dyn Fn(Vec<u8>) + Sync)) -> Result<(), CeremonyError> {
        Err(CeremonyError::BadParams(format!(
            "this sink has no points to supply for section {id}"
        )))
    }
    /// What sections 5 to 7 combine to under the [`SetupSink::combine`] scalars.
    fn combined(&mut self, _sums: Combined<C>) -> Result<(), CeremonyError> {
        Err(CeremonyError::BadParams(
            "this sink takes no combined sections".into(),
        ))
    }
}

/// `sum_i r_i * P_i` over each of sections 5 to 7, for scalars `r`, one per signal.
pub(crate) struct Combined<C: CeremonyCurve> {
    pub a: C::G1,
    pub b1: C::G1,
    pub b2: C::G2,
}

impl<C: CeremonyCurve> Default for Combined<C> {
    fn default() -> Self {
        Self {
            a: C::G1::zero(),
            b1: C::G1::zero(),
            b2: C::G2::zero(),
        }
    }
}

/// The sink `groth16 setup` writes through.
struct FileSink<C> {
    w: Option<BinFileWriter>,
    /// The key, once section 10 has ended it.
    done: Option<Draft>,
    curve: std::marker::PhantomData<C>,
}

impl<C: CeremonyCurve> FileSink<C> {
    fn create(draft: Draft) -> Result<Self, CeremonyError> {
        Ok(Self {
            w: Some(BinFileWriter::on(
                draft,
                ZKEY_MAGIC,
                ZKEY_VERSION,
                ZKEY_SECTIONS,
            )?),
            done: None,
            curve: std::marker::PhantomData,
        })
    }

    fn w(&mut self) -> Result<&mut BinFileWriter, CeremonyError> {
        self.w
            .as_mut()
            .ok_or_else(|| CeremonyError::malformed(S_MPC_PARAMS, "written after section 10"))
    }

    fn into_draft(self) -> Result<Draft, CeremonyError> {
        self.done
            .ok_or_else(|| CeremonyError::malformed(S_MPC_PARAMS, "section 10 never written"))
    }
}

impl<C: CeremonyCurve> SetupSink<'_, C> for FileSink<C> {
    fn writes(&self) -> bool {
        true
    }

    fn header(&mut self, header: &Header<C>) -> Result<(), CeremonyError> {
        let w = self.w()?;
        w.start_section(S_PROTOCOL)?;
        w.write_u32(crate::PROTOCOL_GROTH16)?;
        w.end_section()?;
        w.start_section(S_HEADER)?;
        header.write(w)?;
        w.end_section()
    }

    fn start(&mut self, id: u32) -> Result<(), CeremonyError> {
        self.w()?.start_section(id)
    }

    fn bytes(&mut self, bytes: &[u8]) -> Result<(), CeremonyError> {
        self.w()?.write_bytes(bytes)
    }

    fn g1(&mut self, points: &[C::G1Affine]) -> Result<(), CeremonyError> {
        self.w()?.write_g1_slice::<C>(points)
    }

    fn g2(&mut self, points: &[C::G2Affine]) -> Result<(), CeremonyError> {
        self.w()?.write_g2_slice::<C>(points)
    }

    fn end(&mut self) -> Result<(), CeremonyError> {
        self.w()?.end_section()
    }

    fn finish(&mut self, cs_hash: &Digest) -> Result<(), CeremonyError> {
        let mut w = self
            .w
            .take()
            .ok_or_else(|| CeremonyError::malformed(S_MPC_PARAMS, "section 10 written twice"))?;
        w.start_section(S_MPC_PARAMS)?;
        w.write_bytes(cs_hash)?;
        w.write_u32(0)?;
        w.end_section()?;
        self.done = Some(w.into_draft()?);
        Ok(())
    }
}

/// Output points per chunk of a point section.
///
/// Each chunk is composed while the one before it goes to the sink and the hasher, so a
/// section is never whole in memory: the working set is a chunk being composed, one being
/// written and up to [`HASH_QUEUE`] encoded for the hash, about 130 MB in G1 and 250 MB in
/// G2, wherever the circuit's size. Only a buffering choice: the bytes and the hash are the
/// same whatever the split. 2^20 held four times as much and was no faster.
const SECTION_CHUNK: usize = 1 << 18;

/// One point section: hash the slot count, then compose, emit and hash each chunk.
///
/// snarkjs interleaves the writing and the hashing chunk by chunk (`zkey_new.js:369-377`)
/// but nothing else touches the hasher in between, so the byte stream is the same.
fn point_section<'r, C, T, S, F>(
    sink: &mut S,
    cs: &CsHash,
    id: u32,
    slots: &Section<'_>,
    compose: F,
    emit: fn(&mut S, &CsHash, Vec<T>) -> Result<(), CeremonyError>,
) -> Result<(), CeremonyError>
where
    T: Send,
    C: CeremonyCurve,
    S: SetupSink<'r, C>,
    F: Fn(SlotRange<'_>) -> Result<Vec<T>, CeremonyError> + Sync,
{
    let n = slots.len();
    cs.send((n as u32).to_be_bytes().to_vec());
    sink.start(id)?;
    let mut done: Option<Vec<T>> = None;
    let mut from = 0;
    while from < n {
        let to = slots.chunk_end(from);
        let (next, emitted) = rayon::join(
            || slots.with(from..to, &compose),
            || done.take().map_or(Ok(()), |points| emit(sink, cs, points)),
        );
        // A serial run would have emitted this chunk before composing the next one.
        emitted?;
        done = Some(next?);
        from = to;
        // The chunk before this one is freed, and under a limit what the allocator would
        // keep of it counts.
        if slots.spilled() {
            crate::spill::release_freed();
        }
    }
    if let Some(points) = done {
        emit(sink, cs, points)?;
    }
    sink.end()
}

/// A G1 chunk to the sink, then to the hasher.
fn emit_g1<'r, C: CeremonyCurve, S: SetupSink<'r, C>>(
    sink: &mut S,
    cs: &CsHash,
    points: Vec<C::G1Affine>,
) -> Result<(), CeremonyError> {
    sink.g1(&points)?;
    cs.send(transcript::g1_uncompressed_all::<C>(&points));
    Ok(())
}

/// [`emit_g1`] for section 7.
fn emit_g2<'r, C: CeremonyCurve, S: SetupSink<'r, C>>(
    sink: &mut S,
    cs: &CsHash,
    points: Vec<C::G2Affine>,
) -> Result<(), CeremonyError> {
    sink.g2(&points)?;
    cs.send(transcript::g2_uncompressed_all::<C>(&points));
    Ok(())
}

/// Which of the four ptau Lagrange sections a term's base comes from
/// (`zkey_new.js:38-41`, dispatched through `sBuffs` at `:415-420`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BaseTag {
    /// Section 12, `L_j(tau) * G1`.
    TauG1,
    /// Section 13, `L_j(tau) * G2`.
    TauG2,
    /// Section 14, `alpha * L_j(tau) * G1`.
    AlphaTauG1,
    /// Section 15, `beta * L_j(tau) * G1`.
    BetaTauG1,
}

/// One term of one output point: which Lagrange buffer, which element of it, and where
/// the scalar lives.
///
/// `coef_ptr` of `None` is snarkjs' `-1` sentinel and means "the scalar is 1"
/// (`zkey_new.js:436-446`). It appears only in the public-signal tail, which appends a
/// synthetic constraint row per public signal with `a = 1, b = 0, c = 0` so that `A_s(x)`
/// is nonzero for every public signal.
///
/// Packed into 12 bytes, because a 2^25 circuit holds a quarter of a billion of these at
/// once: the tag rides in the top two bits of the element index, which
/// [`process_constraints`] keeps below `2^30`, and `None` is `u64::MAX`, which no offset
/// into a section can be.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PointTerm {
    word: u32,
    coef: [u32; 2],
}

/// Bits of [`PointTerm`]'s element index; the tag takes the rest of the word.
const INDEX_BITS: u32 = 30;
const NO_COEF: u64 = u64::MAX;

impl PointTerm {
    const EMPTY: Self = Self {
        word: 0,
        coef: [0; 2],
    };

    pub fn new(tag: BaseTag, index: u32, coef_ptr: Option<u64>) -> Self {
        debug_assert!(index < 1 << INDEX_BITS, "element {index} does not pack");
        let tag = match tag {
            BaseTag::TauG1 => 0,
            BaseTag::TauG2 => 1,
            BaseTag::AlphaTauG1 => 2,
            BaseTag::BetaTauG1 => 3,
        };
        let ptr = coef_ptr.unwrap_or(NO_COEF);
        Self {
            word: tag << INDEX_BITS | index,
            coef: [ptr as u32, (ptr >> 32) as u32],
        }
    }

    pub fn tag(&self) -> BaseTag {
        match self.word >> INDEX_BITS {
            0 => BaseTag::TauG1,
            1 => BaseTag::TauG2,
            2 => BaseTag::AlphaTauG1,
            _ => BaseTag::BetaTauG1,
        }
    }

    /// Element index into the tagged Lagrange block, which is the constraint index.
    pub fn index(&self) -> u32 {
        self.word & ((1 << INDEX_BITS) - 1)
    }

    pub fn coef_ptr(&self) -> Option<u64> {
        let ptr = u64::from(self.coef[0]) | u64::from(self.coef[1]) << 32;
        (ptr != NO_COEF).then_some(ptr)
    }
}

impl std::fmt::Debug for PointTerm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PointTerm")
            .field("tag", &self.tag())
            .field("index", &self.index())
            .field("coef_ptr", &self.coef_ptr())
            .finish()
    }
}

/// One list of terms per output point, flattened: slot `i` is
/// `terms[offsets[i] .. offsets[i + 1]]`.
///
/// Built by a counting walk and a filling walk over the r1cs rather than by pushing into a
/// vector per slot, which on a 2^25 circuit was 74 million vector headers and their
/// doubling slack. Offsets count terms, so a u32 holds every term of an r1cs up to about
/// 144 GiB, and [`process_constraints`] refuses a larger one before counting.
pub struct Slots {
    offsets: Vec<u32>,
    terms: Vec<PointTerm>,
}

impl Slots {
    /// One slot per list, in order.
    pub fn from_lists(lists: &[Vec<PointTerm>]) -> Self {
        let mut offsets = Vec::with_capacity(lists.len() + 1);
        offsets.push(0u32);
        let mut terms = Vec::new();
        for list in lists {
            terms.extend_from_slice(list);
            offsets.push(u32::try_from(terms.len()).expect("terms fit a u32 offset"));
        }
        Self { offsets, terms }
    }

    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn slot(&self, i: usize) -> &[PointTerm] {
        &self.terms[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    pub fn all(&self) -> SlotRange<'_> {
        self.range(0..self.len())
    }

    /// # Panics
    ///
    /// Panics unless `range` lies within `0..len()`.
    pub fn range(&self, range: Range<usize>) -> SlotRange<'_> {
        assert!(range.start <= range.end && range.end <= self.len());
        SlotRange {
            slots: self,
            start: range.start,
            end: range.end,
            done: None,
        }
    }
}

/// A run of consecutive slots of one [`Slots`], numbered from zero.
#[derive(Clone, Copy)]
pub struct SlotRange<'a> {
    slots: &'a Slots,
    start: usize,
    end: usize,
    /// Told the terms of each task a composition of the run is done with.
    done: Option<&'a (dyn Fn(u64) + Sync)>,
}

impl<'a> SlotRange<'a> {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn slot(&self, k: usize) -> &'a [PointTerm] {
        assert!(k < self.len());
        self.slots.slot(self.start + k)
    }

    /// The slots `range` of this run, numbered from zero again.
    pub fn sub(&self, range: Range<usize>) -> SlotRange<'a> {
        assert!(range.start <= range.end && range.end <= self.len());
        SlotRange {
            slots: self.slots,
            start: self.start + range.start,
            end: self.start + range.end,
            done: self.done,
        }
    }

    /// The run, with `done` told the terms of its slots as they are composed.
    pub(crate) fn counted<'b>(self, done: &'b (dyn Fn(u64) + Sync)) -> SlotRange<'b>
    where
        'a: 'b,
    {
        SlotRange {
            done: Some(done),
            ..self
        }
    }

    /// The terms of all its slots.
    fn terms(&self) -> u64 {
        (self.slots.offsets[self.end] - self.slots.offsets[self.start]) as u64
    }

    /// The slots `range` of the run are composed.
    pub(crate) fn done(&self, range: Range<usize>) {
        if let Some(done) = self.done {
            done(self.sub(range).terms());
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &'a [PointTerm]> + 'a {
        let (slots, range) = (self.slots, self.start..self.end);
        range.map(move |i| slots.slot(i))
    }
}

/// The accumulator lists `processConstraints` builds, before any point is computed.
///
/// Lengths are fixed: `A`, `B1` and `B2` are `nVars` long, `C` is `nVars - nPublic - 1`,
/// and `IC` is `nPublic + 1`. That matters beyond bookkeeping because each length is
/// hashed into `csHash` as a big-endian u32 before its points. A signal that appears in no
/// constraint leaves an empty slot, and an empty slot writes the group identity, which
/// serialises as all-zero bytes.
///
/// Section 4's records are not kept: they are handed out in push order while the lists
/// fill (see `TermCounts::fill`), and only their count stays.
pub struct Accumulators {
    /// Section 5, one slot per signal.
    pub a: Slots,
    /// Sections 6 and 7, one slot per signal. They differ only in the group each term's
    /// base comes from, `L_j(tau)` in G1 for B1 and in G2 for B2, so the list is held once
    /// and tagged for B1.
    pub b: Slots,
    /// Sections 3 and 8, one slot per signal: [`Accumulators::ic`] is signals
    /// `0 ..= nPublic` and [`Accumulators::c`] the rest. They partition the signals, which
    /// is why one list covers both.
    pub ic_c: Slots,
    /// Section 4's record count, `nnz(A) + nnz(B) + nPublic + 1`.
    pub n_coefs: usize,
    n_public: usize,
}

impl Accumulators {
    pub fn ic(&self) -> SlotRange<'_> {
        self.ic_c.range(0..self.n_public + 1)
    }

    pub fn c(&self) -> SlotRange<'_> {
        self.ic_c.range(self.n_public + 1..self.ic_c.len())
    }
}

/// One section-4 record.
#[derive(Clone, Copy, Debug)]
pub struct CoefRecord {
    /// 0 for A, 1 for B. Never 2.
    pub matrix: u32,
    pub constraint: u32,
    pub signal: u32,
    /// `None` is the scalar 1, as in [`PointTerm`].
    pub coef_ptr: Option<u64>,
}

/// Walk the r1cs and build every accumulator, in the three-pass order
/// `zkey_new.js:222-300` uses: A terms, then B terms, then C terms per constraint, then
/// the public-signal tail.
pub fn process_constraints<C: CeremonyCurve>(
    r1cs: &R1cs<C>,
    domain_size: usize,
) -> Result<Accumulators, CeremonyError> {
    TermCounts::walk(r1cs, domain_size, true)?.fill(r1cs, true, |_| Ok(()))
}

/// The first of [`process_constraints`]' two walks: how many terms each slot will hold.
///
/// Every structural error in the r1cs surfaces here, so the second walk, which reads the
/// same bytes, cannot fail.
struct TermCounts {
    a: Vec<u32>,
    b: Vec<u32>,
    ic_c: Vec<u32>,
    n_coefs: usize,
    n_public: usize,
    n_constraints: usize,
}

impl TermCounts {
    /// Without `ab` only the IC and C list is counted per signal, as [`TermCounts::fill`]
    /// places only that one: 4 bytes a signal for the walk rather than 12.
    fn walk<C: CeremonyCurve>(
        r1cs: &R1cs<C>,
        domain_size: usize,
        ab: bool,
    ) -> Result<Self, CeremonyError> {
        let n_vars = r1cs.header().n_vars as usize;
        let n_public = r1cs.header().n_public();
        let n_constraints = r1cs.header().n_constraints as usize;

        // Signal 0 is the constant ONE and signals `1 ..= nPublic` are the public ones, so
        // a circuit with no private signal at all still needs `nVars > nPublic`. snarkjs
        // would instead build a `BigArray` of negative length and only fail later, in the
        // C write.
        if n_vars <= n_public {
            return Err(CeremonyError::BadParams(format!(
                "{n_vars} signals cannot hold the ONE signal plus {n_public} public ones"
            )));
        }
        // The tail rows sit at Lagrange element `nConstraints + s`, and the largest of them
        // has to stay inside the `domainSize`-element block. `circuit_power` guarantees it;
        // this catches a caller that computed `domain_size` some other way, before the bound
        // turns into an out-of-range base index a few million points later.
        if n_constraints + n_public >= domain_size {
            return Err(CeremonyError::BadParams(format!(
                "domain size {domain_size} does not cover {n_constraints} constraints plus \
                 {n_public} public signals"
            )));
        }
        // Every element index is below `domain_size`, and no ptau goes past 2^28.
        if domain_size > 1 << INDEX_BITS {
            return Err(CeremonyError::CircuitTooBig(crate::floor_log2(
                domain_size as u64,
            )));
        }
        // The IC and C list holds every term plus the tail, the most any list does.
        let section = r1cs.constraint_bytes()?.len();
        if section / TERM_BYTES + n_public + 1 > u32::MAX as usize {
            return Err(CeremonyError::malformed(
                S_CONSTRAINTS,
                format!("{section} bytes can hold more terms than a u32 offset counts"),
            ));
        }

        let per_signal = if ab { n_vars + 1 } else { 0 };
        let mut a = vec![0u32; per_signal];
        let mut b = vec![0u32; per_signal];
        let mut ic_c = vec![0u32; n_vars + 1];
        let (mut n_a, mut n_b) = (0usize, 0usize);
        r1cs.walk::<true, _>(|matrix, _, term| {
            let s = term.signal as usize;
            ic_c[s] += 1;
            match matrix {
                Matrix::A => {
                    if ab {
                        a[s] += 1;
                    }
                    n_a += 1;
                }
                Matrix::B => {
                    if ab {
                        b[s] += 1;
                    }
                    n_b += 1;
                }
                Matrix::C => {}
            }
        })?;
        for s in 0..=n_public {
            if ab {
                a[s] += 1;
            }
            ic_c[s] += 1;
        }
        Ok(Self {
            a,
            b,
            ic_c,
            n_coefs: n_a + n_b + n_public + 1,
            n_public,
            n_constraints,
        })
    }

    /// The second walk: place every term, and hand section 4's records to `records` in push
    /// order, at most [`COEF_BATCH`] at a time. The first error `records` returns is the
    /// one this returns, once the walk is done.
    ///
    /// Without `ab` the A and B lists come back empty, for a run that combines sections 5
    /// to 7 rather than composing them: on a 2^25 circuit they are a gigabyte.
    fn fill<C: CeremonyCurve>(
        self,
        r1cs: &R1cs<C>,
        ab: bool,
        records: impl FnMut(&[CoefRecord]) -> Result<(), CeremonyError>,
    ) -> Result<Accumulators, CeremonyError> {
        let Self {
            a: mut a_at,
            b: mut b_at,
            ic_c: mut ic_c_at,
            n_coefs,
            n_public,
            n_constraints,
        } = self;
        if !ab {
            (a_at, b_at) = (vec![0], vec![0]);
        }
        let mut a = vec![PointTerm::EMPTY; counts_to_starts(&mut a_at)];
        let mut b = vec![PointTerm::EMPTY; counts_to_starts(&mut b_at)];
        let mut ic_c = vec![PointTerm::EMPTY; counts_to_starts(&mut ic_c_at)];

        // `IC` and `C` share a list, so one placement covers both destinations.
        place(r1cs, ab, n_public, records, |list, s, term| match list {
            List::A => put(&mut a, &mut a_at, s, term),
            List::B => put(&mut b, &mut b_at, s, term),
            List::IcC => put(&mut ic_c, &mut ic_c_at, s, term),
        })?;
        for s in 0..=n_public {
            for (list, term) in tail_terms(n_constraints, s) {
                match list {
                    List::A if ab => put(&mut a, &mut a_at, s, term),
                    List::IcC => put(&mut ic_c, &mut ic_c_at, s, term),
                    _ => {}
                }
            }
        }

        Ok(Accumulators {
            a: slots(a_at, a),
            b: slots(b_at, b),
            ic_c: slots(ic_c_at, ic_c),
            n_coefs,
            n_public,
        })
    }

    /// Bytes a list takes in RAM: a [`PointTerm`] per term and a u32 offset per slot.
    fn list_bytes(counts: &[u32]) -> u64 {
        let terms: u64 = counts.iter().map(|&c| u64::from(c)).sum();
        terms * size_of::<PointTerm>() as u64 + counts.len() as u64 * 4
    }

    /// `None` when the lists fit `limit` in RAM, with [`WORKING_BYTES`] beside them; else
    /// the bytes one range of one list may take, which is what is left of `limit` once the
    /// working set is paid for. The per-signal counts are not: they are dropped once the
    /// ranges are planned ([`TermCounts::spill`]).
    fn range_budget(&self, limit: Option<u64>, ab: bool) -> Option<u64> {
        let limit = limit?;
        let lists = [&self.a, &self.b, &self.ic_c];
        let lists = if ab { &lists[..] } else { &lists[2..] };
        let in_ram: u64 = lists.iter().map(|c| Self::list_bytes(c)).sum();
        if in_ram + WORKING_BYTES <= limit {
            return None;
        }
        Some(limit.saturating_sub(WORKING_BYTES).max(MIN_RANGE_BYTES))
    }

    /// The second walk for a run whose lists do not fit: each term goes to the bucket of
    /// its list and signal range in a scratch file in `dir`, and section 4's records to
    /// `records` as [`TermCounts::fill`] hands them out. `output` is what the run will
    /// still write beside the scratch file, for the free-space check.
    fn spill<C: CeremonyCurve>(
        self,
        r1cs: &R1cs<C>,
        ab: bool,
        records: impl FnMut(&[CoefRecord]) -> Result<(), CeremonyError>,
        budget: u64,
        dir: &Path,
        output: u64,
    ) -> Result<SpilledTerms, CeremonyError> {
        let Self {
            a,
            b,
            ic_c,
            n_coefs,
            n_public,
            n_constraints,
        } = self;
        let n_vars = ic_c.len() - 1;
        let grain = (n_vars >> 12).max(1).next_power_of_two();
        let plan = |counts: &[u32], from: usize| plan_ranges(counts, from..n_vars, grain, budget);
        let ic_c_ranges: Vec<Range<usize>> = std::iter::once(0..n_public + 1)
            .chain(plan(&ic_c, n_public + 1))
            .collect();
        let ranges = [
            if ab { plan(&a, 0) } else { Vec::new() },
            if ab { plan(&b, 0) } else { Vec::new() },
            ic_c_ranges,
        ];
        let counts = if ab {
            [a, b, ic_c]
        } else {
            [Vec::new(), Vec::new(), ic_c]
        };

        // Buckets in list order then signal order, each sized from the counts, the
        // public-signal tail left out: it is placed on load.
        let mut buckets: [Vec<Bucket>; 3] = Default::default();
        let mut at = 0u64;
        for (k, ranges) in ranges.into_iter().enumerate() {
            for slots in ranges {
                let tails = slots.start..slots.end.min(n_public + 1).max(slots.start);
                let tails = if k == List::B as usize {
                    0
                } else {
                    tails.len() as u64
                };
                let records = counts[k][slots.clone()]
                    .iter()
                    .map(|&c| u64::from(c))
                    .sum::<u64>()
                    - tails;
                buckets[k].push(Bucket { slots, at, records });
                at += records * BUCKET_RECORD as u64;
            }
        }
        let file = Scratch::create(dir, at + output)?;
        // The buckets are sized, and a load counts its own range again, so the per-signal
        // counts (12 bytes a signal) end here.
        drop(counts);
        crate::spill::release_freed();

        // Bucket of a signal: one lookup per grain, from each list's first range on.
        let index: [(usize, Vec<u32>); 3] = std::array::from_fn(|k| {
            let base = buckets[k].first().map_or(0, |b| b.slots.start);
            let skip = usize::from(k == List::IcC as usize);
            let mut table = Vec::new();
            for (i, bucket) in buckets[k].iter().enumerate().skip(skip) {
                let grains = (bucket.slots.end - bucket.slots.start).div_ceil(grain);
                table.extend(std::iter::repeat_n(i as u32, grains));
            }
            (base + if skip == 1 { n_public + 1 } else { 0 }, table)
        });
        let first: [usize; 3] = [0, buckets[0].len(), buckets[0].len() + buckets[1].len()];
        let n_buckets = buckets.iter().map(Vec::len).sum::<usize>().max(1);
        let buf = (budget as usize / 8 / n_buckets).clamp(16 * BUCKET_RECORD, BUCKET_BUF);
        let mut out = BucketWriter::new(&file, buf, buckets.iter().flatten().map(|b| b.at));
        place(r1cs, ab, n_public, records, |list, s, term| {
            let k = list as usize;
            let (base, table) = &index[k];
            let i = if list == List::IcC && s <= n_public {
                0
            } else {
                table[(s - base) / grain] as usize
            };
            out.push(first[k] + i, s as u32, term);
        })?;
        out.finish()?;
        Ok(SpilledTerms {
            buckets,
            file,
            n_coefs,
            n_public,
            n_constraints,
        })
    }
}

/// The working set beside the term lists, for [`TermCounts::range_budget`]: a
/// [`SECTION_CHUNK`] of G2 points in flight (composed, emitted and queued for the hash, about
/// 1000 bytes a slot) and one [`MSM_PIECE`] of G2 bases and scalars with its multiexp.
const WORKING_BYTES: u64 = (SECTION_CHUNK as u64) * 1000 + (MSM_PIECE as u64) * 400;

/// The least a range may take, so a limit below the working set still makes progress.
const MIN_RANGE_BYTES: u64 = 4 << 10;

/// Bytes of a bucket record: the signal, then the [`PointTerm`].
const BUCKET_RECORD: usize = 16;

/// Most bytes a bucket buffers before it is written. With many buckets each takes less,
/// so that together they hold an eighth of a range's budget.
const BUCKET_BUF: usize = 256 << 10;

/// Bytes read from the scratch file per step of a range load.
const LOAD_STEP: usize = 4 << 20;

/// Consecutive runs of `slots`, each a whole number of `grain` signals but the last, whose
/// lists take at most `budget` bytes in RAM, or one grain when a grain alone is over.
fn plan_ranges(
    counts: &[u32],
    slots: Range<usize>,
    grain: usize,
    budget: u64,
) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let (mut from, mut bytes) = (slots.start, 0u64);
    let mut at = slots.start;
    while at < slots.end {
        let to = (at + grain).min(slots.end);
        let more = TermCounts::list_bytes(&counts[at..to]);
        if at > from && bytes + more > budget {
            ranges.push(from..at);
            (from, bytes) = (at, 0);
        }
        bytes += more;
        at = to;
    }
    if from < slots.end {
        ranges.push(from..slots.end);
    }
    ranges
}

/// The fill walk without its destination: each term goes to `put` with its list and
/// signal, in the three-pass order `zkey_new.js:222-300` uses, and section 4's records to
/// `records` in push order, the public-signal tail's included. The tail's terms are the
/// caller's to place, after every other ([`tail_terms`]).
fn place<C: CeremonyCurve>(
    r1cs: &R1cs<C>,
    ab: bool,
    n_public: usize,
    mut records: impl FnMut(&[CoefRecord]) -> Result<(), CeremonyError>,
    mut put: impl FnMut(List, usize, PointTerm),
) -> Result<(), CeremonyError> {
    let n_constraints = r1cs.header().n_constraints as usize;
    let mut batch = Vec::with_capacity(COEF_BATCH);
    let mut failed = None;
    let mut emit = |batch: &mut Vec<CoefRecord>| {
        if failed.is_none() {
            if let Err(e) = records(batch) {
                failed = Some(e);
            }
        }
        batch.clear();
    };
    // The tag differs per pass, which is the only thing that distinguishes the three.
    r1cs.walk::<false, _>(|matrix, constraint, term| {
        let s = term.signal as usize;
        let coef_ptr = Some(term.coef_ptr);
        match matrix {
            Matrix::A => {
                if ab {
                    put(
                        List::A,
                        s,
                        PointTerm::new(BaseTag::TauG1, constraint, coef_ptr),
                    );
                }
                put(
                    List::IcC,
                    s,
                    PointTerm::new(BaseTag::BetaTauG1, constraint, coef_ptr),
                );
            }
            Matrix::B => {
                if ab {
                    put(
                        List::B,
                        s,
                        PointTerm::new(BaseTag::TauG1, constraint, coef_ptr),
                    );
                }
                put(
                    List::IcC,
                    s,
                    PointTerm::new(BaseTag::AlphaTauG1, constraint, coef_ptr),
                );
            }
            // The C pass touches no coefficient record and no A/B accumulator: the C
            // matrix reaches the key only through `IC` and `C` (`zkey_new.js:272-287`).
            Matrix::C => {
                put(
                    List::IcC,
                    s,
                    PointTerm::new(BaseTag::TauG1, constraint, coef_ptr),
                );
                return;
            }
        }
        batch.push(CoefRecord {
            matrix: matrix.as_u32(),
            constraint,
            signal: term.signal,
            coef_ptr,
        });
        if batch.len() == COEF_BATCH {
            emit(&mut batch);
        }
    })?;

    for s in 0..=n_public {
        batch.push(CoefRecord {
            matrix: Matrix::A.as_u32(),
            constraint: (n_constraints + s) as u32,
            signal: s as u32,
            coef_ptr: None,
        });
    }
    emit(&mut batch);
    failed.map_or(Ok(()), Err)
}

/// One synthetic row per public signal `s`, `a = 1` and nothing else, so `A_s(x)` is
/// nonzero for every public signal (`zkey_new.js:290-300`): its A term and its IC term.
fn tail_terms(n_constraints: usize, s: usize) -> [(List, PointTerm); 2] {
    let index = (n_constraints + s) as u32;
    [
        (List::A, PointTerm::new(BaseTag::TauG1, index, None)),
        (List::IcC, PointTerm::new(BaseTag::BetaTauG1, index, None)),
    ]
}

/// Which of [`Accumulators`]' lists.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum List {
    A = 0,
    B = 1,
    IcC = 2,
}

/// Where [`Prepared::run`] keeps the term lists: whole in RAM, or in a scratch file and in
/// RAM a range at a time.
enum Terms {
    Ram(Accumulators),
    Spilled(SpilledTerms),
}

impl Terms {
    /// Slots `slots` of `list`, as a section composes them.
    fn section(&self, list: List, slots: Range<usize>) -> Section<'_> {
        Section {
            terms: self,
            list,
            slots,
            held: std::sync::Mutex::new(None),
        }
    }

    /// Free `list`, whose last section is written.
    fn release(&mut self, list: List) {
        if let Terms::Ram(acc) = self {
            let empty = Slots::from_lists(&[]);
            match list {
                List::A => acc.a = empty,
                List::B => acc.b = empty,
                List::IcC => acc.ic_c = empty,
            }
        }
    }

    fn n_coefs(&self) -> usize {
        match self {
            Terms::Ram(acc) => acc.n_coefs,
            Terms::Spilled(sp) => sp.n_coefs,
        }
    }
}

/// One section's run of one list's slots, numbered from zero, with the range it is
/// composing from when the list is spilled.
struct Section<'a> {
    terms: &'a Terms,
    list: List,
    slots: Range<usize>,
    held: std::sync::Mutex<Option<(Range<usize>, Slots)>>,
}

impl Section<'_> {
    fn len(&self) -> usize {
        self.slots.len()
    }

    /// The terms the section composes. A spilled list knows only its own, and not how many
    /// of the ones IC and C share are whose.
    fn terms(&self) -> Option<u64> {
        match (self.terms, self.list) {
            (Terms::Ram(_), _) => self.with(0..self.len(), |s| Ok(s.terms())).ok(),
            (Terms::Spilled(_), List::IcC) => None,
            (Terms::Spilled(sp), list) => {
                let records: u64 = sp.buckets[list as usize].iter().map(|b| b.records).sum();
                let tail = if list == List::A { sp.n_public + 1 } else { 0 };
                Some(records + tail as u64)
            }
        }
    }

    /// Whether the list is in the scratch file, which is a run under a limit.
    fn spilled(&self) -> bool {
        matches!(self.terms, Terms::Spilled(_))
    }

    /// The end of the chunk that starts at `from`: [`SECTION_CHUNK`] slots on, or the end
    /// of the range `from` is in, so a chunk never needs two.
    fn chunk_end(&self, from: usize) -> usize {
        let end = (from + SECTION_CHUNK).min(self.len());
        match self.terms {
            Terms::Ram(_) => end,
            Terms::Spilled(sp) => {
                let at = self.slots.start + from;
                end.min(sp.bucket(self.list, at).slots.end - self.slots.start)
            }
        }
    }

    /// `f` on slots `range` of the section, loading their range first when it is not the
    /// one held. The range held before is dropped before the next is read.
    fn with<T>(
        &self,
        range: Range<usize>,
        f: impl FnOnce(SlotRange<'_>) -> Result<T, CeremonyError>,
    ) -> Result<T, CeremonyError> {
        let at = self.slots.start + range.start..self.slots.start + range.end;
        let sp = match self.terms {
            Terms::Ram(acc) => {
                let list = match self.list {
                    List::A => &acc.a,
                    List::B => &acc.b,
                    List::IcC => &acc.ic_c,
                };
                return f(list.range(at));
            }
            Terms::Spilled(sp) => sp,
        };
        let mut held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        if !held
            .as_ref()
            .is_some_and(|(r, _)| r.start <= at.start && at.end <= r.end)
        {
            *held = None;
            // The range before, and whatever the stages since freed, leave the footprint
            // before this one comes in.
            crate::spill::release_freed();
            let bucket = sp.bucket(self.list, at.start);
            *held = Some((bucket.slots.clone(), sp.load(self.list, bucket)?));
        }
        let (r, slots) = held.as_ref().expect("loaded above");
        f(slots.range(at.start - r.start..at.end - r.start))
    }
}

/// One list's terms for the signals `slots`, at byte `at` of the scratch file.
struct Bucket {
    slots: Range<usize>,
    at: u64,
    records: u64,
}

/// The term lists of a run whose lists do not fit its RAM limit: an external bucket sort
/// keyed on signal range. The fill walk appends each term to its list's bucket for the
/// range its signal is in, [`BUCKET_RECORD`] bytes, and a section loads one range at a
/// time and places its terms by the same per-signal cursors [`TermCounts::fill`] uses.
///
/// A bucket holds its terms in walk order and the tail goes last on load, so each slot's
/// terms come out in the order the in-RAM fill puts them, and every point and byte after
/// is the same. What this costs is the lists written once and read twice (B's four times,
/// for B1 and B2), sequentially: a load first counts its range's terms per signal, so the
/// fill walk's counts, 12 bytes a signal, need not outlive the walk. Another walk of the
/// r1cs per range instead would read the whole r1cs each time, which on the machines this
/// is for is not in the page cache.
struct SpilledTerms {
    buckets: [Vec<Bucket>; 3],
    file: Scratch,
    n_coefs: usize,
    n_public: usize,
    n_constraints: usize,
}

impl SpilledTerms {
    /// The bucket of `list` that holds signal `slot`.
    fn bucket(&self, list: List, slot: usize) -> &Bucket {
        let buckets = &self.buckets[list as usize];
        &buckets[buckets.partition_point(|b| b.slots.end <= slot)]
    }

    /// `bucket`'s slots, read back and placed: one pass over its records for the terms each
    /// signal has, which the fill walk's counts are not kept for, and one to place them.
    fn load(&self, list: List, bucket: &Bucket) -> Result<Slots, CeremonyError> {
        let lo = bucket.slots.start;
        let corrupt = || CeremonyError::BadParams("a spilled term list came back changed".into());
        let tail = if list == List::B {
            lo..lo
        } else {
            lo..bucket.slots.end.min(self.n_public + 1).max(lo)
        };
        let mut cursor = vec![0u32; bucket.slots.len() + 1];
        for s in tail.clone() {
            cursor[s - lo] = 1;
        }
        let mut buf = vec![0u8; LOAD_STEP.min(bucket.records as usize * BUCKET_RECORD)];
        self.records(bucket, &mut buf, |r| {
            let n = cursor
                .get_mut((word(r, 0) as usize).wrapping_sub(lo))
                .ok_or_else(corrupt)?;
            *n += 1;
            Ok(())
        })?;
        let mut terms = vec![PointTerm::EMPTY; counts_to_starts(&mut cursor)];
        self.records(bucket, &mut buf, |r| {
            let s = (word(r, 0) as usize)
                .checked_sub(lo)
                .filter(|&s| s < cursor.len() - 1 && cursor[s] < cursor[s + 1])
                .ok_or_else(corrupt)?;
            let term = PointTerm {
                word: word(r, 1),
                coef: [word(r, 2), word(r, 3)],
            };
            terms[cursor[s] as usize] = term;
            cursor[s] += 1;
            Ok(())
        })?;
        drop(buf);
        for s in tail {
            for (l, term) in tail_terms(self.n_constraints, s) {
                if l == list {
                    put(&mut terms, &mut cursor, s - lo, term);
                }
            }
        }
        Ok(slots(cursor, terms))
    }

    /// Every record of `bucket` to `f`, in the order the fill walk wrote them, read through
    /// `buf`.
    fn records(
        &self,
        bucket: &Bucket,
        buf: &mut [u8],
        mut f: impl FnMut(&[u8; BUCKET_RECORD]) -> Result<(), CeremonyError>,
    ) -> Result<(), CeremonyError> {
        let mut done = 0u64;
        while done < bucket.records {
            let n = ((bucket.records - done) as usize).min(buf.len() / BUCKET_RECORD);
            let bytes = &mut buf[..n * BUCKET_RECORD];
            self.file
                .read_at(bucket.at + done * BUCKET_RECORD as u64, bytes)?;
            for r in bytes.as_chunks::<BUCKET_RECORD>().0 {
                f(r)?;
            }
            done += n as u64;
        }
        Ok(())
    }
}

/// Word `i` of a bucket record.
fn word(r: &[u8; BUCKET_RECORD], i: usize) -> u32 {
    u32::from_le_bytes([r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]])
}

/// The fill walk's side of [`SpilledTerms`]: a buffer per bucket, appended to the bucket's
/// region of the scratch file whenever it fills. The first write error is kept and raised
/// by [`BucketWriter::finish`].
struct BucketWriter<'a> {
    file: &'a Scratch,
    /// Bytes per buffer, a whole number of records.
    cap: usize,
    bufs: Vec<Vec<u8>>,
    at: Vec<u64>,
    failed: Option<CeremonyError>,
}

impl<'a> BucketWriter<'a> {
    fn new(file: &'a Scratch, cap: usize, at: impl Iterator<Item = u64>) -> Self {
        let at: Vec<u64> = at.collect();
        Self {
            file,
            cap: cap / BUCKET_RECORD * BUCKET_RECORD,
            bufs: at.iter().map(|_| Vec::new()).collect(),
            at,
            failed: None,
        }
    }

    fn push(&mut self, bucket: usize, signal: u32, term: PointTerm) {
        let buf = &mut self.bufs[bucket];
        if buf.capacity() == 0 {
            buf.reserve_exact(self.cap);
        }
        for w in [signal, term.word, term.coef[0], term.coef[1]] {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        if buf.len() >= self.cap {
            self.flush(bucket);
        }
    }

    fn flush(&mut self, bucket: usize) {
        let buf = &mut self.bufs[bucket];
        if self.failed.is_none() {
            if let Err(e) = self.file.write_at(self.at[bucket], buf) {
                self.failed = Some(e);
            }
        }
        self.at[bucket] += buf.len() as u64;
        buf.clear();
    }

    fn finish(mut self) -> Result<(), CeremonyError> {
        for b in 0..self.bufs.len() {
            self.flush(b);
        }
        self.failed.map_or(Ok(()), Err)
    }
}

/// Bytes of the key a run writes, sections 4 to 9, for the free-space check beside a
/// scratch file.
fn key_bytes<C: CeremonyCurve>(r1cs: &R1cs<C>, domain_size: usize) -> u64 {
    let n_vars = r1cs.header().n_vars as u64;
    let terms = (r1cs.constraint_bytes().map_or(0, |b| b.len()) / TERM_BYTES) as u64;
    terms * COEF_RECORD_BYTES as u64
        + n_vars * (4 * C::SG1 + C::SG2) as u64
        + domain_size as u64 * C::SG1 as u64
}

/// Per-slot counts to start offsets, in place, returning the total. The last entry, a
/// count of zero, becomes the total.
fn counts_to_starts(counts: &mut [u32]) -> usize {
    let mut at = 0u32;
    for c in counts.iter_mut() {
        (*c, at) = (at, at + *c);
    }
    at as usize
}

/// Place one term at its slot's cursor and advance the cursor.
fn put(terms: &mut [PointTerm], cursor: &mut [u32], slot: usize, term: PointTerm) {
    let at = &mut cursor[slot];
    terms[*at as usize] = term;
    *at += 1;
}

/// After a fill each cursor sits at its slot's end, which is the next slot's start, so
/// shifting them up one gives the offsets.
fn slots(mut cursor: Vec<u32>, terms: Vec<PointTerm>) -> Slots {
    let n = cursor.len() - 1;
    cursor.copy_within(0..n, 1);
    cursor[0] = 0;
    Slots {
        offsets: cursor,
        terms,
    }
}

/// Section 4's count is a u32 field, which a section 2 under about 144 GiB cannot
/// overflow.
fn coef_count(n: usize) -> Result<u32, CeremonyError> {
    u32::try_from(n)
        .map_err(|_| CeremonyError::BadParams(format!("{n} coefficients do not fit a u32 count")))
}

/// Section 4's records, 44 bytes each, the coefficient re-encoded from the r1cs' plain
/// little-endian into double Montgomery (`zkey_new.js:303-334`).
fn encode_coefficients<C: CeremonyCurve>(
    r1cs: &R1cs<C>,
    batch: &[CoefRecord],
) -> Result<Vec<u8>, CeremonyError> {
    // `Fr` is 32 bytes on both curves, so the record is `COEF_RECORD_BYTES` on both.
    let r = crate::write::r_value::<C>();
    let mut out = vec![0u8; batch.len() * COEF_RECORD_BYTES];
    out.par_chunks_mut(COEF_RECORD_BYTES)
        .zip(batch.par_iter())
        .try_for_each(|(out, rec)| {
            let value = coefficient(r1cs, rec.coef_ptr)?;
            out[..4].copy_from_slice(&rec.matrix.to_le_bytes());
            out[4..8].copy_from_slice(&rec.constraint.to_le_bytes());
            out[8..12].copy_from_slice(&rec.signal.to_le_bytes());
            crate::write::fr_double_montgomery_into::<C>(&value, &r, &mut out[12..]);
            Ok::<_, CeremonyError>(())
        })?;
    Ok(out)
}

/// The scalar a term contributes: the raw r1cs coefficient, or 1 for the `-1` sentinel.
fn coefficient<C: CeremonyCurve>(
    r1cs: &R1cs<C>,
    coef_ptr: Option<u64>,
) -> Result<C::ScalarField, CeremonyError> {
    match coef_ptr {
        Some(ptr) => r1cs.coef(ptr),
        None => Ok(C::ScalarField::one()),
    }
}

/// Messages [`CsHash`] holds before a sender waits. Each is at most one chunk's encoding.
const HASH_QUEUE: usize = 2;

/// `csHash` on a thread of its own, fed bytes in send order through one channel.
///
/// BLAKE2b is serial, and on a 2^25 circuit each point section is 1.2 to 2.4 GB of it, so
/// absorbing a section in line held the whole pool for 10 to 15 s. Here the next chunk
/// composes while the last one is hashed. The digest depends only on the byte stream, not
/// on how it is split.
///
/// The worker never waits on the rayon pool, which is why senders encode the points and
/// not it: a sender can be a pool thread blocked on a full queue, and a worker queued
/// behind that thread's stack would never be served.
///
/// Where there are no threads each send hashes its message.
struct CsHash {
    tx: Option<SyncSender<Vec<u8>>>,
    worker: Option<JoinHandle<Transcript>>,
    here: Option<std::sync::Mutex<Transcript>>,
}

impl CsHash {
    fn spawn(mut transcript: Transcript) -> Result<Self, CeremonyError> {
        if !threads::AVAILABLE {
            return Ok(Self {
                tx: None,
                worker: None,
                here: Some(transcript.into()),
            });
        }
        let (tx, rx) = sync_channel::<Vec<u8>>(HASH_QUEUE);
        let worker = std::thread::Builder::new()
            .name("cs-hash".into())
            .spawn(move || {
                for bytes in rx {
                    transcript.update(&bytes);
                }
                transcript
            })?;
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
            here: None,
        })
    }

    fn send(&self, message: Vec<u8>) {
        // A send fails only once the worker has panicked, and `finish` re-raises that.
        if let Some(tx) = &self.tx {
            let _ = tx.send(message);
        } else if let Some(here) = &self.here {
            let mut transcript = here.lock().unwrap_or_else(|e| e.into_inner());
            transcript.update(&message);
        }
    }

    /// Wait for everything sent to be absorbed.
    fn finish(mut self) -> Transcript {
        if let Some(here) = self.here.take() {
            return here.into_inner().unwrap_or_else(|e| e.into_inner());
        }
        drop(self.tx.take());
        match self.worker.take().map(JoinHandle::join) {
            Some(Ok(transcript)) => transcript,
            Some(Err(panic)) => std::panic::resume_unwind(panic),
            None => unreachable!("finish consumes the hasher"),
        }
    }
}

impl Drop for CsHash {
    /// An early return still waits for the worker, so no thread outlives the setup.
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// One output point per accumulator slot: identity for an empty slot, and otherwise the
/// slot's terms summed, through a multiexp only once the slot reaches
/// `MULTIEXP_MIN_TERMS`.
pub fn compose_points_g1<C: CeremonyCurve>(
    slots: SlotRange<'_>,
    bases: &LagrangeBlocks<C>,
    r1cs: &R1cs<C>,
    msm: &C::Msm<'_>,
) -> Result<Vec<C::G1Affine>, CeremonyError> {
    C::compose_g1(
        slots,
        |term| bases.g1(term),
        |term| coefficient(r1cs, term.coef_ptr()),
        msm,
    )
}

/// [`compose_points_g1`] for section 7, the only G2 output. Each term's base is its
/// element of `L_j(tau) * G2` whatever its tag, because B2 shares B1's list
/// ([`Accumulators::b`]).
pub fn compose_points_g2<C: CeremonyCurve>(
    slots: SlotRange<'_>,
    bases: &LagrangeBlocks<C>,
    r1cs: &R1cs<C>,
    msm: &C::Msm<'_>,
) -> Result<Vec<C::G2Affine>, CeremonyError> {
    C::compose_g2(
        slots,
        |term| bases.tau_g2(term.index()),
        |term| coefficient(r1cs, term.coef_ptr()),
        msm,
    )
}

/// Bases per MSM in [`combine_sections`]: 2^21 decoded G2 points is 285 MB.
const COMBINE_CHUNK: usize = 1 << 21;

/// [`COMBINE_CHUNK`] for a run under a limit its lists did not fit: 71 MB of G2.
const COMBINE_CHUNK_LOW: usize = 1 << 19;

/// Constraints per rayon task in [`LagrangeScalars::rows`].
const SCALAR_BLOCK: usize = 1 << 14;

/// What sections 5 to 7 sum to under `r`, one scalar per signal, without composing a point
/// of them.
///
/// Signal `i`'s A point is `sum_t coef_t * L_{j_t}(tau) * G1` over its A terms `t`, each in
/// constraint `j_t`, plus `L_{nConstraints + i}(tau) * G1` for a public signal. Regrouped
/// by constraint, `sum_i r_i * A_i` is `sum_j s_j * L_j(tau) * G1`, where `s_j` sums
/// `r_i * coef` over the A terms of row `j` ([`LagrangeScalars`]). So one MSM over the
/// Lagrange bases stands in for one composition per signal. B1 and B2 share B's terms and
/// so one `s`, over the G1 and the G2 bases.
///
/// The sums run [`COMBINE_CHUNK`] rows at a time, bases and scalars both, so what is held
/// is a chunk whatever the circuit's size: two scalars a row for the whole domain would be
/// 2 GB at 2^25. `spilled` is a run under a limit, which takes [`COMBINE_CHUNK_LOW`] rows
/// and hands each chunk's freed vectors back ([`crate::spill::release_freed`]).
fn combine_sections<C: CeremonyCurve>(
    r1cs: &R1cs<C>,
    bases: &LagrangeBlocks<C>,
    r: &[u128],
    n_public: usize,
    msm: &C::Msm<'_>,
    spilled: bool,
    done: &(dyn Fn(u64) + Sync),
) -> Result<Combined<C>, CeremonyError> {
    let scalars = LagrangeScalars::new(r1cs, r, n_public)?;
    let chunk = if spilled {
        COMBINE_CHUNK_LOW
    } else {
        COMBINE_CHUNK
    };
    let mut sums = Combined::<C>::default();
    let mut from = 0;
    while from < scalars.rows {
        let to = (from + chunk).min(scalars.rows);
        let (a, b) = scalars.rows(from..to)?;
        let g1 = binfile::decode_records(
            block_range(bases.tau_g1, C::SG1, from..to)?,
            C::SG1,
            C::G1Affine::identity(),
            |_, b| binfile::g1::<C>(b),
        )?;
        // `LagrangeBlocks::read` checked these bytes against the subgroup where the
        // engines need it, so the multiexps do not check them again.
        sums.a += C::msm_g1_in_subgroup(msm, &g1, &a)?;
        sums.b1 += C::msm_g1_in_subgroup(msm, &g1, &b)?;
        drop((g1, a));
        let g2 = binfile::decode_records(
            block_range(bases.tau_g2, C::SG2, from..to)?,
            C::SG2,
            C::G2Affine::identity(),
            |_, b| binfile::g2::<C>(b),
        )?;
        sums.b2 += C::msm_g2_in_subgroup(msm, &g2, &b)?;
        done((to - from) as u64);
        from = to;
        if spilled {
            drop((g2, b));
            crate::spill::release_freed();
        }
    }
    Ok(sums)
}

/// `s_j` for A and for B, `j` up to the last public signal's synthetic row: each term
/// adds `r_i * coef` to its row, and the row of public signal `s` gets `r_s` for its
/// synthetic `a = 1`.
struct LagrangeScalars<'a, C: CeremonyCurve> {
    r1cs: &'a R1cs<C>,
    /// One scalar per signal, below 2^128, which is half the bytes of the field element.
    r: &'a [u128],
    /// Where every [`SCALAR_BLOCK`]-th constraint starts.
    starts: Vec<usize>,
    n_constraints: usize,
    /// Constraints, then a row per public signal and the ONE signal.
    rows: usize,
}

impl<'a, C: CeremonyCurve> LagrangeScalars<'a, C> {
    fn new(r1cs: &'a R1cs<C>, r: &'a [u128], n_public: usize) -> Result<Self, CeremonyError> {
        let n_constraints = r1cs.header().n_constraints as usize;
        if r.len() != r1cs.header().n_vars as usize {
            return Err(CeremonyError::BadParams(format!(
                "{} scalars for {} signals",
                r.len(),
                r1cs.header().n_vars
            )));
        }
        let starts = r1cs.constraint_starts(SCALAR_BLOCK)?;
        // The zip in `rows` would otherwise drop the constraints past the last start
        // silently.
        if starts.len() != n_constraints.div_ceil(SCALAR_BLOCK) {
            return Err(CeremonyError::BadParams(format!(
                "{} constraint starts for {n_constraints} constraints",
                starts.len()
            )));
        }
        Ok(Self {
            r1cs,
            r,
            starts,
            n_constraints,
            rows: n_constraints + n_public + 1,
        })
    }

    /// `s_j` for A and for B over rows `range`, which starts on a [`SCALAR_BLOCK`]. The rows
    /// split across tasks, so no two tasks touch one `s_j`.
    #[allow(clippy::type_complexity)]
    fn rows(
        &self,
        range: Range<usize>,
    ) -> Result<(Vec<C::ScalarField>, Vec<C::ScalarField>), CeremonyError> {
        let (r1cs, r) = (self.r1cs, self.r);
        debug_assert!(range.start.is_multiple_of(SCALAR_BLOCK) && range.end <= self.rows);
        let mut a = vec![C::ScalarField::zero(); range.len()];
        let mut b = vec![C::ScalarField::zero(); range.len()];
        // Rows of the range that are constraints; the rest are the synthetic ones.
        let n = self.n_constraints.clamp(range.start, range.end) - range.start;
        let k0 = range.start / SCALAR_BLOCK;
        a[..n]
            .par_chunks_mut(SCALAR_BLOCK)
            .zip(b[..n].par_chunks_mut(SCALAR_BLOCK))
            .zip(self.starts[k0.min(self.starts.len())..].par_iter())
            .enumerate()
            .try_for_each(|(k, ((a, b), &pos))| {
                let first = (k0 + k) * SCALAR_BLOCK;
                let mut failed = None;
                r1cs.walk_range::<false, _>(
                    pos,
                    first as u32..(first + a.len()) as u32,
                    |matrix, c, term| {
                        let row = c as usize - first;
                        let s = match matrix {
                            Matrix::A => &mut a[row],
                            Matrix::B => &mut b[row],
                            Matrix::C => return,
                        };
                        match coefficient(r1cs, Some(term.coef_ptr)) {
                            Ok(v) => *s += C::ScalarField::from(r[term.signal as usize]) * v,
                            Err(e) => {
                                failed.get_or_insert(e);
                            }
                        }
                    },
                )?;
                failed.map_or(Ok(()), Err)
            })?;
        // Past the constraints, row `nConstraints + s` is public signal `s`'s.
        let first = (range.start + n).saturating_sub(self.n_constraints);
        for (s, &r) in a[n..].iter_mut().zip(&r[first..]) {
            *s += C::ScalarField::from(r);
        }
        Ok((a, b))
    }
}

/// Elements `range` of a Lagrange block.
fn block_range(block: &[u8], stride: usize, range: Range<usize>) -> Result<&[u8], CeremonyError> {
    block
        .get(range.start * stride..range.end * stride)
        .ok_or_else(|| {
            CeremonyError::BadParams(format!(
                "Lagrange elements {range:?} are past the {}-point block",
                block.len() / stride
            ))
        })
}

/// Most terms per rayon task in [`compose`], counting a slot that goes to the multiexp as
/// none. The task's slots are one [`glv::mul_sums_xyzz_in`] batch, which shares an
/// inversion per ladder step across all of them and holds a table per term.
const TERMS_PER_TASK: usize = 4096;

/// Tasks a thread that [`compose`] cuts a section into while they are no shorter than
/// [`TERMS_PER_TASK_MIN`] terms: a section of three tasks leaves nine threads of twelve
/// idle.
const TASKS_PER_THREAD: usize = 4;
const TERMS_PER_TASK_MIN: usize = 512;

/// Most terms under one ladder in [`compose`]; a larger slot is several sums. The terms of
/// a sum share its doublings, but each step of the batch takes as many inversion rounds as
/// its busiest sum has nonzero digits at that step, so a sum of hundreds would pay a round
/// per term where its neighbours pay two or three.
const TERMS_PER_SUM: usize = 16;

/// A device's ladders beside the pool's in [`compose`]: one group's of
/// [`snarkrs_msm::Products`].
pub(crate) struct Ladders<'a, F> {
    /// Products a call runs in one submission.
    pub piece: usize,
    /// Nanoseconds a full-width product, before a piece has been timed.
    pub nanos: usize,
    #[allow(clippy::type_complexity)]
    pub run: &'a (dyn Fn(&[Xyzz<F>], &[Fr]) -> Result<Vec<Xyzz<F>>, AccelError> + Sync),
}

/// Threads of [`compose`] that take tasks for the device, each gathering a piece,
/// waiting on its submission and summing what comes back, so the device has one's
/// products while the others are on the host. They are not the pool's: a pool thread
/// waiting on the device is a ladder thread lost.
const DEVICE_TAKERS: usize = 4;

/// How long a taker waits for the pool's first task before it takes one itself.
const DEVICE_WAIT: Duration = Duration::from_millis(3);

/// What the pool must have left, at its rate so far, for a taker to take a piece: less
/// than a submission's round trip and the piece would be the last thing to finish.
const DEVICE_LATENCY: Duration = Duration::from_millis(10);

/// Fewest ladders of a piece that go to the device: under it the taker's own thread has
/// them done before a submission would come back.
const DEVICE_MIN_LADDERS: usize = 1024;

/// Fewest terms of a section's ladders that start the takers at all.
const DEVICE_MIN_TERMS: usize = 4 * DEVICE_MIN_LADDERS;

/// Most of [`Ladders::piece`] a taker asks for in terms, where most of a section's terms
/// are of coefficient 1 or -1 or merge and a piece of them is few ladders.
const DEVICE_PIECE_TERMS: usize = 8;

/// The tasks of a [`compose`] nobody has taken, and what its two sides have finished, in
/// terms. The pool takes a task from the front and the device's takers a run of them from
/// the back, as BLS12-381's `mul_sums` splits its sums on Metal: every term left is one
/// side's to take, the device's what leaves both sides done together at the rates so far,
/// so the last tasks are not held by the slower side while the other waits.
struct Sides<'a, A> {
    tasks: &'a [Range<usize>],
    /// Each task's ladder terms.
    terms: &'a [usize],
    /// The tasks nobody has taken, `lo..hi`, their terms and their output.
    lo: usize,
    hi: usize,
    left: usize,
    rest: &'a mut [A],
    start: Instant,
    /// Terms the pool holds and has finished, and the tasks it has finished.
    pool_flight: usize,
    pool_done: usize,
    pool_tasks: usize,
    /// Terms the device's takers hold and have finished, and when the first was taken.
    dev_flight: usize,
    dev_done: usize,
    dev_start: Option<Instant>,
    /// [`Ladders::nanos`].
    dev_nanos: usize,
}

impl<'a, A> Sides<'a, A> {
    /// The pool's next task: its slots, their output and its terms.
    fn front(&mut self) -> Option<(Range<usize>, &'a mut [A], usize)> {
        if self.lo == self.hi {
            return None;
        }
        let (range, terms) = (self.tasks[self.lo].clone(), self.terms[self.lo]);
        let (head, tail) = std::mem::take(&mut self.rest).split_at_mut(range.len());
        self.rest = tail;
        self.lo += 1;
        self.left -= terms;
        self.pool_flight += terms;
        Some((range, head, terms))
    }

    /// A taker's next tasks, about `want` terms of them, as one range of slots: `None`
    /// once the device's part of what is left is under a quarter of that, or the pool
    /// would be done with all of it within [`DEVICE_LATENCY`].
    fn back(&mut self, want: usize) -> Option<(Range<usize>, &'a mut [A], usize)> {
        let now = Instant::now();
        // A task in flight counts as half done: after the first of a dozen side by side,
        // what is finished alone is a twelfth of the pool's rate.
        let pool = (self.pool_done + self.pool_flight / 2) as f64
            / (now - self.start).as_secs_f64().max(1e-6);
        let pool = if self.pool_tasks == 0 { 0.0 } else { pool };
        let dev = match self.dev_start {
            Some(t) if self.dev_done > 0 => {
                self.dev_done as f64 / (now - t).as_secs_f64().max(1e-6)
            }
            _ => 1e9 / self.dev_nanos.max(1) as f64,
        };
        let all = (self.left + self.dev_flight) as f64;
        let part = (all * dev / (dev + pool)) as usize;
        let room = part.saturating_sub(self.dev_flight).min(want);
        if room < want / 4 || (self.left as f64) < pool * DEVICE_LATENCY.as_secs_f64() {
            return None;
        }
        let (mut from, mut terms) = (self.hi, 0);
        while from > self.lo && (from == self.hi || terms < room) {
            from -= 1;
            terms += self.terms[from];
        }
        if from == self.hi {
            return None;
        }
        let range = self.tasks[from].start..self.tasks[self.hi - 1].end;
        let rest = std::mem::take(&mut self.rest);
        let (head, tail) = rest.split_at_mut(rest.len() - range.len());
        self.rest = head;
        self.hi = from;
        self.left -= terms;
        self.dev_flight += terms;
        self.dev_start.get_or_insert(now);
        Some((range, tail, terms))
    }

    fn pool_finished(&mut self, terms: usize) {
        self.pool_flight -= terms;
        self.pool_done += terms;
        self.pool_tasks += 1;
    }

    fn dev_finished(&mut self, terms: usize) {
        self.dev_flight -= terms;
        self.dev_done += terms;
    }
}

/// [`compose_points_g1`] over any group: `base` and `scalar` give a term's point and
/// coefficient, `msm` takes what a slot of at least `MULTIEXP_MIN_TERMS` terms comes to
/// ([`merged`]).
///
/// The smaller slots go through batched ladders rather than one multiplication per term
/// ([`glv::mul_sums_xyzz_in`]): the terms of a slot, up to [`TERMS_PER_SUM`] at a time,
/// share their doublings, and the batch shares each step's inversion across the task. A
/// coefficient of 1 or -1, which is most of them on some circuits, is an addition and no
/// ladder, and the terms of a slot that share any other coefficient, up to its sign, are
/// one ladder on the sum of their bases ([`merge_slot`]). A task's slots come out affine
/// on one inversion ([`settle`]). An error is the one of the lowest failing slot, as a
/// serial walk would report it.
///
/// With a `device` the tasks are a queue of two ends ([`Sides`]): the pool's threads take
/// from the front as before, and [`DEVICE_TAKERS`] threads from the back, whose ladders
/// are the device's, a product a term, summed on the taker. A multiexp's slot among a
/// taker's is left for the pool, which gathers it across its threads, once the queue is
/// empty.
pub(crate) fn compose<P, B, S, M>(
    slots: SlotRange<'_>,
    base: B,
    scalar: S,
    msm: M,
    device: Option<Ladders<'_, P::RF>>,
) -> Result<Vec<Affine<P>>, CeremonyError>
where
    P: RawCurve<RF: GlvField>,
    B: Fn(&PointTerm) -> Result<Affine<P>, CeremonyError> + Sync,
    S: Fn(&PointTerm) -> Result<Fr, CeremonyError> + Sync,
    M: Fn(&[Affine<P>], &[Fr]) -> Result<Projective<P>, AccelError> + Sync,
{
    let first_err = std::sync::Mutex::new(None::<(usize, CeremonyError)>);
    let fail = |i: usize, e: CeremonyError| {
        let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
        if slot.as_ref().is_none_or(|(j, _)| i < *j) {
            *slot = Some((i, e));
        }
    };
    // Contiguous slot ranges of about `per_task` terms each.
    let ladders = slots.iter().map(<[_]>::len);
    let ladders: usize = ladders.filter(|&n| n < MULTIEXP_MIN_TERMS).sum();
    let per_task = (ladders / (TASKS_PER_THREAD * rayon::current_num_threads()))
        .clamp(TERMS_PER_TASK_MIN, TERMS_PER_TASK);
    let (mut tasks, mut task_terms) = (Vec::new(), Vec::new());
    let (mut from, mut terms) = (0, 0);
    for (i, slot) in slots.iter().enumerate() {
        if slot.len() < MULTIEXP_MIN_TERMS {
            terms += slot.len();
        }
        if terms >= per_task || i + 1 == slots.len() {
            tasks.push(from..i + 1);
            task_terms.push(terms);
            (from, terms) = (i + 1, 0);
        }
    }
    let mut acc = vec![Affine::<P>::identity(); slots.len()];
    let sides = std::sync::Mutex::new(Sides {
        tasks: &tasks,
        terms: &task_terms,
        lo: 0,
        hi: tasks.len(),
        left: ladders,
        rest: acc.as_mut_slice(),
        start: Instant::now(),
        pool_flight: 0,
        pool_done: 0,
        pool_tasks: 0,
        dev_flight: 0,
        dev_done: 0,
        dev_start: None,
        dev_nanos: device.as_ref().map_or(0, |d| d.nanos),
    });
    let sides = || sides.lock().unwrap_or_else(|p| p.into_inner());
    // The multiexps' slots of the takers' tasks.
    let late = std::sync::Mutex::new(Vec::new());
    // A task's vectors are megabytes and no two tasks' the same length, so they are kept
    // from task to task: freed and allocated each time, macOS malloc cached a hundred of
    // them, 270 MB of footprint that nothing was using.
    let init = || {
        let (points, scalars, ends, which, sum, out, keyed, den) = Default::default();
        TaskState::<P> {
            st: glv::BatchState::default(),
            points,
            scalars,
            ends,
            which,
            sum,
            out,
            keyed,
            den,
        }
    };
    // The ladders of the slots `range`, and the sums of their terms of coefficient 1 or
    // -1 (most of them on some circuits), added straight in. A multiexp's slot keeps the
    // identity there and has its point in `acc` already, or is `late`'s.
    let gather =
        |range: Range<usize>, state: &mut TaskState<P>, acc: &mut [Affine<P>], pool: bool| {
            let TaskState {
                points,
                scalars,
                ends,
                which,
                sum,
                keyed,
                ..
            } = state;
            points.clear();
            sum.clear();
            scalars.clear();
            ends.clear();
            which.clear();
            sum.resize(range.len(), Xyzz::<P::RF>::ZERO);
            let minus_one = -Fr::one();
            'slots: for (k, slot) in slots.sub(range.clone()).iter().enumerate() {
                let i = range.start + k;
                if slot.len() >= MULTIEXP_MIN_TERMS {
                    if !pool {
                        late.lock().unwrap_or_else(|p| p.into_inner()).push(i);
                        continue;
                    }
                    match multiexp(slot, &base, &scalar, &msm) {
                        Ok(r) => acc[k] = r.into_affine(),
                        Err(e) => fail(i, e),
                    }
                    continue;
                }
                let start = points.len();
                for term in slot {
                    let (q, s) = match base(term).and_then(|q| Ok((q, scalar(term)?))) {
                        Ok(t) => t,
                        Err(e) => {
                            fail(i, e);
                            points.truncate(start);
                            scalars.truncate(start);
                            sum[k] = Xyzz::ZERO;
                            continue 'slots;
                        }
                    };
                    if q.is_zero() || s.is_zero() {
                        continue;
                    }
                    let (x, y) = P::raw_xy(&q);
                    if s.is_one() {
                        sum[k].madd(x, y);
                    } else if s == minus_one {
                        sum[k].madd(x, y.neg());
                    } else {
                        points.push(Xyzz {
                            x,
                            y,
                            zz: P::RF::ONE,
                            zzz: P::RF::ONE,
                        });
                        scalars.push(s);
                    }
                }
                merge_slot(points, scalars, start, keyed);
                let mut end = start;
                while end < points.len() {
                    end = (end + TERMS_PER_SUM).min(points.len());
                    ends.push(end);
                    which.push(k);
                }
            }
        };
    // The pool's ladders of a gathered task, each sum affine.
    let on_cpu = |state: &mut TaskState<P>| {
        let TaskState {
            st,
            points,
            scalars,
            ends,
            which,
            sum,
            out,
            ..
        } = state;
        out.clear();
        out.resize(ends.len(), Xyzz::ZERO);
        glv::mul_sums_xyzz_in(st, points, scalars, ends, out);
        for (o, &k) in out.iter().zip(which.iter()) {
            if !o.is_zero() {
                sum[k].madd(o.x, o.y);
            }
        }
    };
    let on_pool = || {
        (0..rayon::current_num_threads())
            .into_par_iter()
            .for_each_init(init, |state, _| loop {
                let got = sides().front();
                let Some((range, acc, terms)) = got else {
                    break;
                };
                gather(range.clone(), state, acc, true);
                on_cpu(state);
                settle::<P>(&state.sum, &mut state.den, acc);
                sides().pool_finished(terms);
                slots.done(range);
            });
    };
    let on_device = |d: &Ladders<'_, P::RF>| {
        // Until the pool has finished a task there is no rate to split by, and a section
        // of additions and short ladders is done in the time a submission takes: its
        // tasks are well under this wait, and a task longer than it is the device's kind.
        let waited = Instant::now();
        while sides().pool_tasks == 0 && waited.elapsed() < DEVICE_WAIT {
            std::thread::sleep(DEVICE_WAIT / 16);
        }
        let mut state = init();
        // Terms the taker asks for a ladder it expects of them, by its last piece.
        let mut per_ladder = 1.0f64;
        loop {
            let want = ((d.piece as f64 * per_ladder) as usize)
                .clamp(d.piece, DEVICE_PIECE_TERMS * d.piece);
            let got = sides().back(want);
            let Some((range, acc, terms)) = got else {
                break;
            };
            let first = range.start;
            gather(range.clone(), &mut state, acc, false);
            per_ladder = terms as f64 / state.points.len().max(1) as f64;
            if state.points.len() < DEVICE_MIN_LADDERS {
                on_cpu(&mut state);
            } else {
                match (d.run)(&state.points, &state.scalars) {
                    Ok(products) => {
                        let mut at = 0;
                        for (&end, &k) in state.ends.iter().zip(state.which.iter()) {
                            for o in &products[at..end] {
                                state.sum[k].add_assign(o);
                            }
                            at = end;
                        }
                    }
                    Err(e) => fail(first, e.into()),
                }
            }
            settle::<P>(&state.sum, &mut state.den, acc);
            sides().dev_finished(terms);
            slots.done(range);
        }
    };
    match &device {
        Some(d) if threads::AVAILABLE && d.piece > 0 && ladders >= DEVICE_MIN_TERMS => {
            std::thread::scope(|scope| {
                for _ in 0..DEVICE_TAKERS {
                    scope.spawn(|| on_device(d));
                }
                on_pool();
            })
        }
        _ => on_pool(),
    }
    let late = late.into_inner().unwrap_or_else(|p| p.into_inner());
    let points: Vec<_> = late
        .par_iter()
        .map(|&i| {
            let slot = slots
                .sub(i..i + 1)
                .iter()
                .next()
                .expect("a slot of the range");
            multiexp(slot, &base, &scalar, &msm)
        })
        .collect();
    for (i, r) in late.into_iter().zip(points) {
        match r {
            Ok(r) => acc[i] = r.into_affine(),
            Err(e) => fail(i, e),
        }
    }
    if let Some((_, e)) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(e);
    }
    Ok(acc)
}

/// A task's sums as the affine points [`compose`] returns, where they are not the
/// identity: a sum of one base is that base as it was read, and the rest share one
/// inversion, of the product of every `ZZ ZZZ`.
fn settle<P: RawCurve>(sum: &[Xyzz<P::RF>], den: &mut Vec<P::RF>, acc: &mut [Affine<P>]) {
    let affine = |s: &Xyzz<P::RF>| s.zz == P::RF::ONE && s.zzz == P::RF::ONE;
    // Before each sum that is divided, the product of those before it.
    den.clear();
    let mut all = P::RF::ONE;
    for s in sum.iter().filter(|s| !s.is_zero() && !affine(s)) {
        den.push(all);
        all = all.mul(s.zz.mul(s.zzz));
    }
    let mut inv = if den.is_empty() {
        all
    } else {
        all.inv_vartime()
    };
    for (s, a) in sum.iter().zip(acc).rev() {
        if s.is_zero() {
            continue;
        }
        let (x, y) = if affine(s) {
            (s.x, s.y)
        } else {
            let before = den.pop().expect("one product a divided sum");
            let t = inv.mul(before);
            inv = inv.mul(s.zz.mul(s.zzz));
            (s.x.mul(s.zzz).mul(t), s.y.mul(s.zz).mul(t))
        };
        *a = Affine::new_unchecked(P::field_back(x), P::field_back(y));
    }
}

/// The terms of [`compose`]'s ladders from `start` on, one slot's, those of one coefficient
/// up to its sign as one term on the sum of their bases: `k P + k Q - k R` is
/// `k (P + Q - R)`, an addition a base where each was a ladder. The term stands where the
/// first of them stood, its base as the sum left it, which the ladders normalise with their
/// own; a sum that is the identity takes its terms with it.
fn merge_slot<F: RawField>(
    points: &mut Vec<Xyzz<F>>,
    scalars: &mut Vec<Fr>,
    start: usize,
    keyed: &mut Vec<([u64; 4], u32)>,
) {
    if points.len() - start < 2 {
        return;
    }
    keyed.clear();
    for (u, k) in scalars.iter().enumerate().skip(start) {
        // The Montgomery form is as unique as the value: `k` and `-k` under one key.
        keyed.push((k.0 .0.min((-*k).0 .0), u as u32));
    }
    keyed.sort_unstable();
    if keyed.windows(2).all(|w| w[0].0 != w[1].0) {
        return;
    }
    let mut at = 0;
    while at < keyed.len() {
        let run = keyed[at..]
            .iter()
            .take_while(|x| x.0 == keyed[at].0)
            .count();
        if run > 1 {
            let first = keyed[at].1 as usize;
            let k = scalars[first];
            let mut sum = Xyzz::ZERO;
            for &(_, u) in &keyed[at..at + run] {
                let q = &points[u as usize];
                sum.madd(
                    q.x,
                    if scalars[u as usize] == k {
                        q.y
                    } else {
                        q.y.neg()
                    },
                );
                // Zeroed, a term is dropped below.
                scalars[u as usize] = Fr::zero();
            }
            if !sum.is_zero() {
                (points[first], scalars[first]) = (sum, k);
            }
        }
        at += run;
    }
    let mut to = start;
    for u in start..points.len() {
        if scalars[u].is_zero() {
            continue;
        }
        (points[to], scalars[to]) = (points[u], scalars[u]);
        to += 1;
    }
    points.truncate(to);
    scalars.truncate(to);
}

/// What a task of [`compose`] works in, kept across the tasks of one worker.
struct TaskState<P: RawCurve<RF: GlvField>> {
    st: glv::BatchState<P::RF>,
    /// The ladders' bases and scalars, every slot's end to end.
    points: Vec<Xyzz<P::RF>>,
    scalars: Vec<Fr>,
    /// Where each sum of at most [`TERMS_PER_SUM`] terms ends in `points`, and its slot.
    ends: Vec<usize>,
    which: Vec<usize>,
    /// Per slot of the task: its sum so far, the identity for a multiexp's.
    sum: Vec<Xyzz<P::RF>>,
    out: Vec<Xyzz<P::RF>>,
    /// One slot's ladder terms by coefficient up to its sign, for [`merge_slot`].
    keyed: Vec<([u64; 4], u32)>,
    /// [`settle`]'s running products.
    den: Vec<P::RF>,
}

/// [`CurveGroup::normalize_batch`] a chunk at a time, into the one vector returned.
///
/// Over the whole slice it would hold a second vector of every `z` and a third of their
/// running products, one field element per signal each, while the projective input is
/// still alive.
pub(crate) fn to_affine<P: CurveGroup>(acc: &[P]) -> Vec<P::Affine> {
    let mut out = vec![P::Affine::zero(); acc.len()];
    out.par_chunks_mut(NORMALIZE_CHUNK)
        .zip(acc.par_chunks(NORMALIZE_CHUNK))
        .for_each(|(out, acc)| out.copy_from_slice(&P::normalize_batch(acc)));
    out
}

/// Terms per multiexp in [`multiexp`]. The ONE signal's slot can hold a term for most
/// constraints: on an 18.7M-constraint circuit, 18.6M in IC and 17.4M in B, whose bases
/// and scalars gathered whole were 2.3 to 3.5 GB on top of the term lists. Pieces of 2^20
/// hold about 100 MB in G1 and 170 MB in G2, and a Pippenger over 2^20 points has
/// most of the per-point speed of one over 2^24.
const MSM_PIECE: usize = 1 << 20;

/// Terms gathered per rayon task in [`multiexp`].
const GATHER_TASK: usize = 1 << 12;

/// A slot of at least `MULTIEXP_MIN_TERMS` terms, as [`MSM_PIECE`]-term multiexps summed.
/// The sum is the same point however the slot is split, and [`compose`] normalises it to
/// the same affine bytes. A piece is gathered across the pool, and the error is the one of
/// the lowest failing term, as a serial walk would report it.
fn multiexp<P, B, S, M>(
    slot: &[PointTerm],
    base: &B,
    scalar: &S,
    msm: &M,
) -> Result<Projective<P>, CeremonyError>
where
    P: RawCurve,
    B: Fn(&PointTerm) -> Result<Affine<P>, CeremonyError> + Sync,
    S: Fn(&PointTerm) -> Result<Fr, CeremonyError> + Sync,
    M: Fn(&[Affine<P>], &[Fr]) -> Result<Projective<P>, AccelError> + Sync,
{
    let mut sum = Projective::<P>::zero();
    let mut points = Vec::new();
    let mut scalars = Vec::new();
    for piece in slot.chunks(MSM_PIECE) {
        points.resize(piece.len(), Affine::<P>::identity());
        scalars.resize(piece.len(), Fr::zero());
        let first_err = std::sync::Mutex::new(None::<(usize, CeremonyError)>);
        points
            .par_chunks_mut(GATHER_TASK)
            .zip(scalars.par_chunks_mut(GATHER_TASK))
            .zip(piece.par_chunks(GATHER_TASK))
            .enumerate()
            .for_each(|(t, ((p, s), terms))| {
                let mut go = || -> Result<(), CeremonyError> {
                    for ((p, s), term) in p.iter_mut().zip(s.iter_mut()).zip(terms) {
                        *p = base(term)?;
                        *s = scalar(term)?;
                    }
                    Ok(())
                };
                if let Err(e) = go() {
                    let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.as_ref().is_none_or(|(u, _)| t < *u) {
                        *slot = Some((t, e));
                    }
                }
            });
        if let Some((_, e)) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(e);
        }
        sum += merged(&points, &scalars, msm)?;
    }
    Ok(sum)
}

/// One piece of [`multiexp`]: the terms of one coefficient, up to its sign, as one term on
/// the sum of their bases, as [`merge_slot`] has a ladder's, the wire ONE's slot being
/// where a circuit's constants meet. Those of 1 and -1 are summed and no term at all, and
/// what is left is `msm`'s from `MULTIEXP_MIN_TERMS` terms and ladders below. A sum that
/// is the identity takes its terms with it, and a piece no two of whose coefficients agree
/// goes to `msm` as it came.
fn merged<P, M>(points: &[Affine<P>], scalars: &[Fr], msm: &M) -> Result<Projective<P>, AccelError>
where
    P: RawCurve<RF: GlvField>,
    M: Fn(&[Affine<P>], &[Fr]) -> Result<Projective<P>, AccelError> + Sync,
{
    if points.len() != scalars.len() {
        return combine(points, scalars, msm);
    }
    // The Montgomery form is as unique as the value: `k` and `-k` under one key, the
    // lesser of the two, and a term is added where its coefficient is the key's.
    let mut keyed: Vec<([u64; 4], u32)> = scalars
        .par_iter()
        .enumerate()
        .with_min_len(GATHER_TASK)
        .map(|(u, k)| (k.0 .0.min((-*k).0 .0), u as u32))
        .collect();
    keyed.par_sort_unstable();
    if keyed.windows(2).all(|w| w[0].0 != w[1].0) {
        return combine(points, scalars, msm);
    }
    // A run of one key is cut where the tasks are, and put together again below.
    let parts: Vec<_> = keyed
        .par_chunks(GATHER_TASK)
        .map(|chunk| {
            let mut sums: Vec<([u64; 4], Xyzz<P::RF>)> = Vec::new();
            for &(key, u) in chunk {
                if sums.last().is_none_or(|l| l.0 != key) {
                    sums.push((key, Xyzz::ZERO));
                }
                let q = &points[u as usize];
                if q.is_zero() {
                    continue;
                }
                let (x, y) = P::raw_xy(q);
                let y = if scalars[u as usize].0 .0 == key {
                    y
                } else {
                    y.neg()
                };
                if let Some(l) = sums.last_mut() {
                    l.1.madd(x, y);
                }
            }
            sums
        })
        .collect();
    let mut sums: Vec<([u64; 4], Xyzz<P::RF>)> = Vec::new();
    for (key, sum) in parts.into_iter().flatten() {
        match sums.last_mut() {
            Some(l) if l.0 == key => l.1.add_assign(&sum),
            _ => sums.push((key, sum)),
        }
    }
    let unit = Fr::one().0 .0.min((-Fr::one()).0 .0);
    let mut total = Xyzz::<P::RF>::ZERO;
    let mut bases = Vec::with_capacity(sums.len());
    let mut coefs = Vec::with_capacity(sums.len());
    for (key, sum) in sums {
        let k = Fr::new_unchecked(ark_ff::BigInt(key));
        if sum.is_zero() || k.is_zero() {
            continue;
        }
        if key == unit {
            total.add_assign(&if k.is_one() {
                sum
            } else {
                Xyzz {
                    y: sum.y.neg(),
                    ..sum
                }
            });
        } else {
            bases.push(sum);
            coefs.push(k);
        }
    }
    if bases.len() >= MULTIEXP_MIN_TERMS {
        let mut affine = vec![Affine::<P>::identity(); bases.len()];
        settle::<P>(&bases, &mut Vec::new(), &mut affine);
        return Ok(combine(&affine, &coefs, msm)? + to_projective(&total));
    }
    let ends: Vec<usize> = (0..bases.len())
        .step_by(TERMS_PER_SUM)
        .map(|at| (at + TERMS_PER_SUM).min(bases.len()))
        .collect();
    let mut out = vec![Xyzz::ZERO; ends.len()];
    glv::mul_sums_xyzz_in(
        &mut glv::BatchState::default(),
        &bases,
        &coefs,
        &ends,
        &mut out,
    );
    for o in out.iter().filter(|o| !o.is_zero()) {
        total.madd(o.x, o.y);
    }
    Ok(to_projective(&total))
}

/// snarkjs' multiexp branch (`zkey_new.js:476-481`) for a slot of at least
/// `MULTIEXP_MIN_TERMS` terms, with the shape checked first; the smaller slots, which
/// snarkjs splits again at one term, are [`compose`]'s batched ladders.
fn combine<P, F>(points: &[Affine<P>], scalars: &[Fr], msm: F) -> Result<Projective<P>, AccelError>
where
    P: RawCurve,
    F: Fn(&[Affine<P>], &[Fr]) -> Result<Projective<P>, AccelError>,
{
    if points.len() != scalars.len() {
        return Err(AccelError::Shape {
            op: "setup combine",
            reason: format!("{} bases but {} scalars", points.len(), scalars.len()),
        });
    }
    msm(points, scalars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::{G1Affine, G1Projective};

    /// A circuit of three and a bit [`SCALAR_BLOCK`]s: the scalars of its rows taken in
    /// pieces, as [`combine_sections`] takes a large circuit's, are the ones taken whole,
    /// and those are each row's `sum r_i coef` with the public signals' rows after.
    #[test]
    fn lagrange_scalars_in_pieces_are_the_whole() {
        let (n_constraints, n_vars, n_public) = (3 * SCALAR_BLOCK + 100, 41u32, 3usize);
        let mut body = Vec::new();
        let mut want_a = vec![Fr::zero(); n_constraints + n_public + 1];
        let mut want_b = want_a.clone();
        let raw: Vec<u128> = (0..n_vars)
            .map(|i| (1000 + 7 * i as u128) | (i as u128) << 100)
            .collect();
        let r: Vec<Fr> = raw.iter().map(|&v| Fr::from(v)).collect();
        for c in 0..n_constraints {
            // A has `c % 3` terms, B one or two, C one.
            for (m, n_terms) in [c % 3, 1 + c % 2, 1].into_iter().enumerate() {
                body.extend_from_slice(&(n_terms as u32).to_le_bytes());
                for t in 0..n_terms {
                    let signal = ((c * 5 + m * 11 + t * 3) % n_vars as usize) as u32;
                    let coef = (c + 2 * m + t + 1) as u64;
                    body.extend_from_slice(&signal.to_le_bytes());
                    let mut v = [0u8; 32];
                    v[..8].copy_from_slice(&coef.to_le_bytes());
                    body.extend_from_slice(&v);
                    let term = r[signal as usize] * Fr::from(coef);
                    match m {
                        0 => want_a[c] += term,
                        1 => want_b[c] += term,
                        _ => {}
                    }
                }
            }
        }
        for s in 0..=n_public {
            want_a[n_constraints + s] += r[s];
        }
        let mut header = Vec::new();
        header.extend_from_slice(&32u32.to_le_bytes());
        header.extend_from_slice(&CurveId::Bn254.r_le());
        // nVars, nOutputs, nPubInputs, nPrvInputs.
        for v in [n_vars, n_public as u32, 0, n_vars - 1 - n_public as u32] {
            header.extend_from_slice(&v.to_le_bytes());
        }
        header.extend_from_slice(&u64::from(n_vars).to_le_bytes());
        header.extend_from_slice(&(n_constraints as u32).to_le_bytes());
        let mut bytes = Vec::from(*b"r1cs");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        for (id, body) in [(1u32, &header), (2u32, &body)] {
            bytes.extend_from_slice(&id.to_le_bytes());
            bytes.extend_from_slice(&(body.len() as u64).to_le_bytes());
            bytes.extend_from_slice(body);
        }
        let r1cs = crate::r1cs::R1cs::<Bn254>::from_bytes(bytes).unwrap();
        assert_eq!(r1cs.header().n_public(), n_public);

        let scalars = LagrangeScalars::new(&r1cs, &raw, n_public).unwrap();
        assert_eq!(scalars.rows, n_constraints + n_public + 1);
        let (a, b) = scalars.rows(0..scalars.rows).unwrap();
        assert!(a == want_a && b == want_b);
        let b1 = SCALAR_BLOCK;
        // Pieces that end before the constraints do, on their last block, and past them.
        for cuts in [
            vec![b1, 3 * b1],
            vec![2 * b1],
            vec![b1, 2 * b1, 3 * b1],
            vec![3 * b1],
        ] {
            let (mut got_a, mut got_b, mut from) = (Vec::new(), Vec::new(), 0);
            for to in cuts.iter().copied().chain([scalars.rows]) {
                let (a, b) = scalars.rows(from..to).unwrap();
                got_a.extend(a);
                got_b.extend(b);
                from = to;
            }
            assert!(got_a == want_a && got_b == want_b, "cut at {cuts:?}");
        }
        // One scalar short of a signal each is refused.
        assert!(LagrangeScalars::new(&r1cs, &raw[1..], n_public).is_err());
    }

    #[test]
    fn combine_checks_shape_before_either_branch() {
        for n in [0, 1, MULTIEXP_MIN_TERMS - 1, MULTIEXP_MIN_TERMS + 1] {
            let points = vec![G1Affine::generator(); n];
            let scalars = vec![Fr::one(); n + 1];
            assert!(matches!(
                combine(&points, &scalars, |_, _| panic!("must reject before MSM")),
                Err(AccelError::Shape { .. })
            ));
            assert!(matches!(
                combine(
                    &vec![G1Affine::generator(); n + 1],
                    &scalars[..n],
                    |_, _| panic!("must reject before MSM")
                ),
                Err(AccelError::Shape { .. })
            ));
        }
    }

    #[test]
    fn ranges_cover_the_slots_in_grains_within_budget() {
        // 16 bytes a slot with one term each; slot 5 alone is over any budget below.
        let mut counts = vec![1u32; 20];
        counts[5] = 100;
        let grain = 2;
        for budget in [1u64, 40, 64, 100, 10_000] {
            let ranges = plan_ranges(&counts, 1..20, grain, budget);
            assert_eq!(ranges.first().unwrap().start, 1);
            assert_eq!(ranges.last().unwrap().end, 20);
            for w in ranges.windows(2) {
                assert_eq!(w[0].end, w[1].start);
            }
            for r in &ranges {
                assert!(r.end == 20 || (r.end - 1) % grain == 0, "{r:?} off grain");
                let bytes = TermCounts::list_bytes(&counts[r.clone()]);
                assert!(bytes <= budget || r.len() <= grain, "{r:?} over {budget}");
            }
        }
        assert_eq!(plan_ranges(&counts, 1..20, grain, 10_000), vec![1..20]);
    }

    /// [`compose`] against the literal sums: empty slots, slots of one term, of units
    /// alone, of a base twice, of the identity, slots for the multiexp, zero coefficients,
    /// a coefficient on several terms of a slot with either sign, sums of them that
    /// cancel, and bases shared by slots.
    fn composes<P: RawCurve<RF: GlvField, ScalarField = Fr>>(n: usize, seed: u64) {
        use ark_ff::UniformRand;
        use ark_std::rand::{RngCore, SeedableRng};
        use snarkrs_field::PrimeGroup;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator() * Fr::rand(&mut rng);
        let tags = [BaseTag::TauG1, BaseTag::AlphaTauG1, BaseTag::BetaTauG1];
        let points = 64;
        let table: Vec<Affine<P>> = Projective::normalize_batch(
            &(0..3 * points)
                .map(|i| g * Fr::from(if i == 5 { 0 } else { i as u64 + 2 }))
                .collect::<Vec<_>>(),
        );
        let mut coefs = vec![Fr::zero(), -Fr::one(), Fr::from(77u64)];
        coefs.extend((0..40).map(|_| Fr::rand(&mut rng)));
        coefs[9] = -coefs[8];
        let mut pick = |m: usize| (rng.next_u32() as usize) % m;
        let mut term = |near: usize| {
            let index = if pick(3) == 0 {
                pick(points)
            } else {
                (near + pick(4)) % points
            };
            let coef = match pick(8) {
                0 => None,
                1 => Some(1),
                2 => Some(pick(3) as u64),
                _ => Some(3 + pick(40) as u64),
            };
            PointTerm::new(tags[pick(3)], index as u32, coef)
        };
        let lists: Vec<Vec<PointTerm>> = (0..n)
            .map(|i| {
                let len = match i % 11 {
                    0 => 0,
                    1 | 2 => 1,
                    3 => 2,
                    7 if i % 77 == 7 => MULTIEXP_MIN_TERMS + 3,
                    9 if i == 9 => TERMS_PER_TASK + 1,
                    8 => 40,
                    _ => 3 + i % 6,
                };
                let mut list: Vec<PointTerm> = (0..len).map(|_| term(i)).collect();
                match i % 13 {
                    // A base twice under one coefficient, and under opposite ones.
                    4 if len > 1 => list[1] = list[0],
                    5 if len > 1 => {
                        list[0] = PointTerm::new(BaseTag::TauG1, 9, None);
                        list[1] = PointTerm::new(BaseTag::TauG1, 9, Some(1));
                    }
                    6 => list.iter_mut().for_each(|t| {
                        *t = PointTerm::new(t.tag(), t.index(), None);
                    }),
                    // One coefficient on three bases, one of them negated, and on one
                    // base twice with opposite signs, alone and among others of it.
                    7 if len > 3 => {
                        for (j, k) in [8, 9, 8].into_iter().enumerate() {
                            list[j] = PointTerm::new(list[j].tag(), list[j].index(), Some(k));
                        }
                    }
                    8 if len > 1 => {
                        list[0] = PointTerm::new(BaseTag::BetaTauG1, 11, Some(8));
                        list[1] = PointTerm::new(BaseTag::BetaTauG1, 11, Some(9));
                    }
                    9 if len > 3 => {
                        list[0] = PointTerm::new(BaseTag::BetaTauG1, 11, Some(8));
                        list[2] = PointTerm::new(BaseTag::TauG1, 12, Some(8));
                        list[3] = PointTerm::new(BaseTag::BetaTauG1, 11, Some(9));
                    }
                    // Every term of one coefficient, and no two of one.
                    10 => list.iter_mut().for_each(|t| {
                        *t = PointTerm::new(t.tag(), t.index(), Some(20));
                    }),
                    11 => list.iter_mut().enumerate().for_each(|(j, t)| {
                        *t = PointTerm::new(t.tag(), t.index(), Some(10 + j as u64 % 30));
                    }),
                    _ => {}
                }
                list
            })
            .collect();
        let slots = Slots::from_lists(&lists);
        let base = |t: &PointTerm| {
            let tag = tags.iter().position(|&x| x == t.tag()).expect("a G1 tag");
            Ok(table[tag * points + t.index() as usize])
        };
        let scalar = |t: &PointTerm| Ok(t.coef_ptr().map_or(Fr::one(), |p| coefs[p as usize]));
        let msm = |b: &[Affine<P>], s: &[Fr]| -> Result<Projective<P>, AccelError> {
            assert!(b.len() >= MULTIEXP_MIN_TERMS, "small slot must stay on CPU");
            Ok(b.iter().zip(s).map(|(b, s)| *b * *s).sum())
        };
        let want: Vec<Affine<P>> = Projective::normalize_batch(
            &lists
                .iter()
                .map(|list| {
                    list.iter()
                        .map(|t| base(t).unwrap() * scalar(t).unwrap())
                        .sum::<Projective<P>>()
                })
                .collect::<Vec<_>>(),
        );
        assert_eq!(compose(slots.all(), base, scalar, msm, None).unwrap(), want);
        let some = slots.range(n / 3..n / 2);
        assert_eq!(
            compose(some, base, scalar, msm, None).unwrap(),
            want[n / 3..n / 2]
        );
        // A device beside a pool of one thread, which leaves it most of the tasks: its
        // products are the host's, in a representative that is not affine, and the points
        // are the same; a product it fails is the compose's error.
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let products = |p: &[Xyzz<P::RF>], k: &[Fr]| {
            calls.fetch_add(p.len(), std::sync::atomic::Ordering::Relaxed);
            let u = P::RF::ONE.double().add(P::RF::ONE);
            let (zz, zzz) = (u.sqr(), u.sqr().mul(u));
            Ok(p.iter()
                .zip(k)
                .map(|(p, k)| {
                    let q = glv::mul(p, k);
                    Xyzz {
                        x: q.x.mul(zz),
                        y: q.y.mul(zzz),
                        zz: q.zz.mul(zz),
                        zzz: q.zzz.mul(zzz),
                    }
                })
                .collect())
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for piece in [DEVICE_MIN_LADDERS, 8 * DEVICE_MIN_LADDERS] {
            let device = Ladders {
                piece,
                nanos: 0,
                run: &products,
            };
            let got = one.install(|| compose(slots.all(), base, scalar, msm, Some(device)));
            assert_eq!(got.unwrap(), want, "piece {piece}");
        }
        if n >= 3000 {
            assert!(calls.load(std::sync::atomic::Ordering::Relaxed) > 0);
            let device = Ladders {
                piece: DEVICE_MIN_LADDERS,
                nanos: 0,
                run: &|_: &[Xyzz<P::RF>], _: &[Fr]| {
                    Err(AccelError::device("test", "products", "refused"))
                },
            };
            let got = one.install(|| compose(slots.all(), base, scalar, msm, Some(device)));
            assert!(matches!(got, Err(CeremonyError::Accel(_))), "{got:?}");
        }
        // The lowest failing slot's error, from a ladder's slot and from a multiexp's.
        let bad_at = |slot: usize| {
            let first = lists[slot][0];
            move |t: &PointTerm| {
                if *t == first {
                    return Err(CeremonyError::BadParams(format!("slot {slot}")));
                }
                base(t)
            }
        };
        let (low, high) = (n / 2 + 1, n - 2);
        assert!(!lists[low].is_empty() && !lists[high].is_empty());
        let failing = |t: &PointTerm| bad_at(low)(t).and_then(|_| bad_at(high)(t));
        let err = compose(slots.all(), failing, scalar, msm, None).unwrap_err();
        let serial = lists
            .iter()
            .flatten()
            .find_map(|t| failing(t).err())
            .unwrap();
        assert_eq!(err.to_string(), serial.to_string());
        if n > 9 {
            let err = compose(slots.all(), bad_at(9), scalar, msm, None).unwrap_err();
            assert!(matches!(err, CeremonyError::BadParams(_)));
        }
    }

    /// [`Sides`] hands every task out once with the output that is its slots', the
    /// pool's from the front and a taker's from the back as one range of about the terms
    /// it asked for, and a taker has nothing left beside a pool that is far faster.
    #[test]
    fn sides_hand_out_every_task_once() {
        use ark_std::rand::{RngCore, SeedableRng};
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(11);
        for round in 0..40 {
            let n = 1 + (rng.next_u32() as usize) % 60;
            let (mut tasks, mut terms, mut at) = (Vec::new(), Vec::new(), 0);
            for _ in 0..n {
                let len = 1 + (rng.next_u32() as usize) % 9;
                tasks.push(at..at + len);
                terms.push((rng.next_u32() as usize) % 700);
                at += len;
            }
            let mut out: Vec<usize> = (0..at).collect();
            let mut sides = Sides {
                tasks: &tasks,
                terms: &terms,
                lo: 0,
                hi: n,
                left: terms.iter().sum(),
                rest: out.as_mut_slice(),
                start: Instant::now(),
                pool_flight: 0,
                pool_done: 0,
                pool_tasks: 0,
                dev_flight: 0,
                dev_done: 0,
                dev_start: None,
                dev_nanos: 700,
            };
            let mut seen = vec![false; at];
            let (mut front, mut back) = (0, at);
            loop {
                let pool = rng.next_u32() % 3 == 0;
                let want = 1 + (rng.next_u32() as usize) % 2000;
                let got = if pool {
                    sides.front()
                } else {
                    sides.back(want)
                };
                let Some((range, acc, took)) = got else {
                    // A taker is refused what is too little for it, and the pool nothing.
                    if sides.lo < sides.hi {
                        assert!(!pool && sides.left < want / 4, "round {round}");
                        continue;
                    }
                    break;
                };
                assert_eq!(acc.to_vec(), range.clone().collect::<Vec<_>>());
                for i in range.clone() {
                    assert!(!std::mem::replace(&mut seen[i], true), "slot {i} twice");
                }
                if pool {
                    assert_eq!(std::mem::replace(&mut front, range.end), range.start);
                    sides.pool_finished(took);
                    // Nothing the pool did in the test's microseconds counts as a rate.
                    (sides.pool_done, sides.pool_tasks) = (0, 0);
                } else {
                    assert_eq!(std::mem::replace(&mut back, range.start), range.end);
                    let tasks = tasks.iter().filter(|t| range.contains(&t.start));
                    assert!(took < want + 700 || tasks.count() == 1);
                    sides.dev_finished(took);
                    sides.dev_done = 0;
                }
            }
            assert!(seen.iter().all(|&s| s) && front == back && sides.left == 0);
        }
        let (tasks, terms) = (vec![0..4, 4..8, 8..12], vec![5000; 3]);
        let mut out = [0usize; 12];
        let mut sides = Sides {
            tasks: &tasks,
            terms: &terms,
            lo: 0,
            hi: 3,
            left: 15000,
            rest: out.as_mut_slice(),
            start: Instant::now(),
            pool_flight: 0,
            pool_done: 1 << 40,
            pool_tasks: 1,
            dev_flight: 0,
            dev_done: 0,
            dev_start: None,
            dev_nanos: 700,
        };
        assert!(sides.back(4096).is_none());
        (sides.pool_done, sides.pool_tasks) = (0, 0);
        let (range, _, took) = sides.back(4096).unwrap();
        assert_eq!((range, took), (8..12, 5000));
        assert!(sides.front().is_some() && sides.front().is_some() && sides.front().is_none());
    }

    #[test]
    fn compose_matches_the_literal_sums_g1() {
        for (n, seed) in [(12, 1), (300, 2), (5000, 3)] {
            composes::<snarkrs_field::g1::Config>(n, seed);
        }
    }

    #[test]
    fn compose_matches_the_literal_sums_g2() {
        for (n, seed) in [(12, 4), (600, 5), (3000, 6)] {
            composes::<snarkrs_field::g2::Config>(n, seed);
        }
    }

    /// [`merge_slot`] on a slot's ladder terms behind another's: repeated, opposite,
    /// cancelling and unique coefficients sum to what they did, in fewer terms, and the
    /// terms before `start` are left alone.
    #[test]
    fn merge_slot_keeps_the_sum() {
        use snarkrs_field::{Field, PrimeGroup};
        type F = <snarkrs_field::g1::Config as RawCurve>::RF;
        let g = G1Projective::generator();
        let affine = |i: u64| (g * Fr::from(i)).into_affine();
        let term = |i: u64| {
            let (x, y) = snarkrs_field::g1::Config::raw_xy(&affine(i));
            let one = <F as RawField>::ONE;
            Xyzz {
                x,
                y,
                zz: one,
                zzz: one,
            }
        };
        let total = |points: &[Xyzz<F>], scalars: &[Fr]| -> G1Affine {
            points
                .iter()
                .zip(scalars)
                .map(|(p, s)| to_projective::<snarkrs_field::g1::Config>(p) * *s)
                .sum::<G1Projective>()
                .into_affine()
        };
        let (a, b, c, d) = (
            Fr::from(5u64),
            Fr::from(7u64).inverse().unwrap(),
            Fr::from(11u64),
            -Fr::from(13u64),
        );
        // (bases, coefficients, terms left): a slot of `a` thrice, once negated, `b` on a
        // base and its own negation, `c` alone, `d` on one base twice.
        let cases: [(&[u64], &[Fr], usize); 6] = [
            (&[2, 3, 4, 5, 5, 6, 7, 7], &[a, -a, a, b, -b, c, d, d], 3),
            (&[2, 3, 4], &[a, b, c], 3),
            (&[2, 2], &[a, -a], 0),
            (&[2, 3, 5], &[a, a, -a], 0),
            (&[9], &[a], 1),
            (&[], &[], 0),
        ];
        for (bases, coefs, left) in cases {
            let mut points = vec![term(40), term(41)];
            let mut scalars = vec![a, a];
            points.extend(bases.iter().map(|&i| term(i)));
            scalars.extend_from_slice(coefs);
            let want = total(&points[2..], &scalars[2..]);
            merge_slot(&mut points, &mut scalars, 2, &mut Vec::new());
            assert_eq!(points.len(), 2 + left, "{bases:?}");
            assert_eq!(scalars.len(), 2 + left);
            assert_eq!(total(&points[2..], &scalars[2..]), want, "{bases:?}");
            assert!(scalars[..2] == [a, a] && points[0].x == term(40).x);
            assert!(scalars.iter().all(|s| !s.is_zero()));
            assert!(points.iter().all(|p| !p.is_zero()));
        }
    }

    /// [`merged`] on a multiexp's slot: repeated, opposite, cancelling and unique
    /// coefficients, units, zeros and bases at the identity sum to what they did, `msm`
    /// is handed one term a coefficient and no identity once `MULTIEXP_MIN_TERMS` are
    /// left and nothing under that, and a slot no two of whose coefficients agree as it
    /// came.
    fn merges<P: RawCurve<RF: GlvField, ScalarField = Fr>>(seed: u64) {
        use ark_ff::UniformRand;
        use ark_std::rand::SeedableRng;
        use snarkrs_field::PrimeGroup;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator() * Fr::rand(&mut rng);
        let point = |i: usize| (g * Fr::from(i as u64)).into_affine();
        let literal = |b: &[Affine<P>], s: &[Fr]| -> Projective<P> {
            b.iter().zip(s).map(|(b, s)| *b * *s).sum()
        };
        let seen = std::sync::Mutex::new(Vec::<(Vec<Affine<P>>, Vec<Fr>)>::new());
        let msm = |b: &[Affine<P>], s: &[Fr]| -> Result<Projective<P>, AccelError> {
            seen.lock().unwrap().push((b.to_vec(), s.to_vec()));
            Ok(literal(b, s))
        };
        let run = |bases: &[Affine<P>], scalars: &[Fr]| {
            seen.lock().unwrap().clear();
            let got = merged(bases, scalars, &msm).unwrap();
            assert_eq!(got.into_affine(), literal(bases, scalars).into_affine());
            std::mem::take(&mut *seen.lock().unwrap())
        };
        let (one, identity) = (Fr::one(), Affine::<P>::identity());
        let [a, c, d, e, f] = [(); 5].map(|()| Fr::rand(&mut rng));
        // `a` on five bases and `-a` on two, one of them a base `a` is on; `c` on a base
        // and its own negation, `d` on a base and on that base negated; `e` on one base
        // twice; units of both signs, one base twice; the identity under a repeated
        // coefficient, one of its own and a unit; a coefficient of zero.
        let mut terms: Vec<(Affine<P>, Fr)> = (2..7).map(|i| (point(i), a)).collect();
        terms.extend([(point(3), -a), (point(50), -a)]);
        terms.extend([(point(60), c), (point(60), -c)]);
        terms.extend([(point(61), d), ((-point(61).into_group()).into_affine(), d)]);
        terms.extend([(point(70), e), (point(70), e)]);
        terms.extend((0..40).map(|i| (point(100 + i), if i % 3 == 0 { -one } else { one })));
        terms.extend([(point(100), -one), (point(101), one)]);
        terms.extend([(identity, a), (identity, f), (identity, one)]);
        terms.push((point(7), Fr::zero()));
        let fixed = terms.len();
        for unique in [0, 10, MULTIEXP_MIN_TERMS - 3, MULTIEXP_MIN_TERMS + 20] {
            terms.truncate(fixed);
            terms.extend((0..unique).map(|i| (point(1000 + i), Fr::rand(&mut rng))));
            // The repeats apart from each other.
            let n = terms.len();
            let (bases, scalars): (Vec<_>, Vec<_>) = (0..n).map(|i| terms[i * 89 % n]).unzip();
            let seen = run(&bases, &scalars);
            // `a` and `e`, and each coefficient of its own.
            if unique + 2 < MULTIEXP_MIN_TERMS {
                assert!(seen.is_empty(), "{unique}");
                continue;
            }
            assert_eq!(seen.len(), 1);
            let (b, mut ks) = seen[0].clone();
            assert_eq!((b.len(), ks.len()), (unique + 2, unique + 2));
            assert!(b.iter().all(|b| !b.is_zero()));
            ks.iter_mut().for_each(|k| *k = (*k).min(-*k));
            ks.sort_unstable();
            assert!(ks.windows(2).all(|w| w[0] != w[1]));
            assert!(ks.iter().all(|k| !k.is_zero() && *k != one.min(-one)));
        }
        // Nothing to merge: the slot as it came.
        let (bases, scalars): (Vec<_>, Vec<_>) = (0..MULTIEXP_MIN_TERMS + 5)
            .map(|i| {
                (
                    if i == 9 { identity } else { point(i + 2) },
                    Fr::rand(&mut rng),
                )
            })
            .unzip();
        assert_eq!(run(&bases, &scalars), [(bases.clone(), scalars.clone())]);
        // Runs longer than a task, and a slot that cancels: nothing for `msm`.
        let (bases, scalars): (Vec<_>, Vec<_>) = (0..5 * GATHER_TASK + 7)
            .map(|i| match i % 5 {
                0 | 1 => (point(2 + i % 300), a),
                2 => (point(2 + i % 301), -one),
                _ => (point(2 + i % 302), one),
            })
            .unzip();
        assert!(run(&bases, &scalars).is_empty());
        let (bases, scalars): (Vec<_>, Vec<_>) = (0..MULTIEXP_MIN_TERMS)
            .map(|i| {
                (
                    point(2 + i / 2),
                    [one, -one, a, -a][(i + i / 2) % 2 + i / 2 % 2 * 2],
                )
            })
            .unzip();
        assert!(run(&bases, &scalars).is_empty());
        assert!(merged(&bases, &scalars, &msm).unwrap().is_zero());
    }

    #[test]
    fn merged_keeps_the_sum_g1() {
        merges::<snarkrs_field::g1::Config>(6);
    }

    #[test]
    fn merged_keeps_the_sum_g2() {
        merges::<snarkrs_field::g2::Config>(7);
    }

    #[test]
    fn small_slots_stay_on_cpu() {
        // Slots of 0, 1 and 31 terms, an empty one between, and one term a base the
        // lookup refuses, which must surface as the error of its slot and no other's.
        let len = [0, 1, MULTIEXP_MIN_TERMS - 1, 0, 3];
        let lists: Vec<Vec<PointTerm>> = len
            .iter()
            .map(|&n| {
                (0..n)
                    .map(|i| PointTerm::new(BaseTag::TauG1, i as u32, None))
                    .collect()
            })
            .collect();
        let slots = Slots::from_lists(&lists);
        let slots = slots.all();
        let g = G1Affine::generator();
        let three = |_: &PointTerm| Ok(Fr::from(3u64));
        let msm = |_: &[G1Affine], _: &[Fr]| -> Result<G1Projective, AccelError> {
            panic!("small slot must stay on CPU")
        };
        let got = compose(slots, |_| Ok(g), three, msm, None).unwrap();
        for (p, &n) in got.iter().zip(&len) {
            assert_eq!(*p, (g * Fr::from(3 * n as u64)).into_affine());
        }
        let bad = |t: &PointTerm| {
            if t.index() == 2 {
                Err(CeremonyError::BadParams("no such base".into()))
            } else {
                Ok(g)
            }
        };
        assert!(matches!(
            compose(slots, bad, three, msm, None),
            Err(CeremonyError::BadParams(_))
        ));
    }
}

/// The four `domainSize`-point Lagrange blocks setup reads out of the ptau, one per
/// [`BaseTag`], each from element `domainSize - 1` of its section.
///
/// Held as the ptau's own bytes and decoded per term, not decoded up front: on a 2^25
/// circuit the decoded blocks were 11.7 GB of anonymous memory, where the mapped file's
/// pages are ones the kernel can drop and read back. A decode is two range checks and a
/// copy, because a ptau stores coordinates in the Montgomery form arkworks keeps.
pub struct LagrangeBlocks<'a, C: CeremonyCurve = Bn254> {
    tau_g1: &'a [u8],
    tau_g2: &'a [u8],
    alpha_tau_g1: &'a [u8],
    beta_tau_g1: &'a [u8],
    curve: std::marker::PhantomData<C>,
}

impl<'a, C: CeremonyCurve> LagrangeBlocks<'a, C> {
    /// Locate the four blocks and check every coordinate in them is below `q`, which is
    /// all the decode they replace ever checked, so a block a term never reads still fails
    /// the same way it did.
    pub fn read(ptau: &'a Ptau<C>, domain_size: usize) -> Result<Self, CeremonyError> {
        Self::read_with(ptau, domain_size, true)
    }

    /// [`Self::read`], with the subgroup check only where `check_subgroup` is set
    /// ([`SetupOptions::trust_ptau`] clears it). The range check always runs.
    pub fn read_with(
        ptau: &'a Ptau<C>,
        domain_size: usize,
        check_subgroup: bool,
    ) -> Result<Self, CeremonyError> {
        let block = |id: u32, stride: usize| -> Result<&'a [u8], CeremonyError> {
            let bytes = ptau.lagrange_block_bytes(id, stride, domain_size)?;
            bytes
                .par_chunks(C::N8Q)
                .with_min_len(1 << 14)
                .try_for_each(|f| binfile::fq::<C>(f).map(drop))?;
            Ok(bytes)
        };
        let blocks = Self {
            tau_g1: block(ptau::S_LAGRANGE_TAU_G1, C::SG1)?,
            tau_g2: block(ptau::S_LAGRANGE_TAU_G2, C::SG2)?,
            alpha_tau_g1: block(ptau::S_LAGRANGE_ALPHA_TAU_G1, C::SG1)?,
            beta_tau_g1: block(ptau::S_LAGRANGE_BETA_TAU_G1, C::SG1)?,
            curve: std::marker::PhantomData,
        };
        if check_subgroup {
            blocks.check_subgroup()?;
        }
        Ok(blocks)
    }

    /// Every point of the four blocks on the curve and in the order-r subgroup, which the
    /// curve's engines need where [`CeremonyCurve::CHECKS_SUBGROUP`] holds, and which on
    /// BN254 keeps a G2 component of small order out of B2, where a proof's `B` would
    /// carry the witness modulo its order. snarkjs checks nothing here and would compose a
    /// key from such points. `powersoftau verify` is no substitute: its random
    /// combinations miss a component of small order with a probability of one over that
    /// order, and a ptau can reach setup without it.
    fn check_subgroup(&self) -> Result<(), CeremonyError> {
        for (id, block) in [
            (ptau::S_LAGRANGE_TAU_G1, self.tau_g1),
            (ptau::S_LAGRANGE_ALPHA_TAU_G1, self.alpha_tau_g1),
            (ptau::S_LAGRANGE_BETA_TAU_G1, self.beta_tau_g1),
        ] {
            for (k, chunk) in block.chunks(COMBINE_CHUNK * C::SG1).enumerate() {
                let points =
                    binfile::decode_records(chunk, C::SG1, C::G1Affine::identity(), |_, b| {
                        binfile::g1::<C>(b)
                    })?;
                outside_subgroup(id, k * COMBINE_CHUNK, C::first_unsafe_g1(&points))?;
            }
        }
        for (k, chunk) in self.tau_g2.chunks(COMBINE_CHUNK * C::SG2).enumerate() {
            let points =
                binfile::decode_records(chunk, C::SG2, C::G2Affine::identity(), |_, b| {
                    binfile::g2::<C>(b)
                })?;
            outside_subgroup(
                ptau::S_LAGRANGE_TAU_G2,
                k * COMBINE_CHUNK,
                C::first_unsafe_g2(&points),
            )?;
        }
        Ok(())
    }

    fn g1(&self, term: &PointTerm) -> Result<C::G1Affine, CeremonyError> {
        let block = match term.tag() {
            BaseTag::TauG1 => self.tau_g1,
            BaseTag::AlphaTauG1 => self.alpha_tau_g1,
            BaseTag::BetaTauG1 => self.beta_tau_g1,
            BaseTag::TauG2 => return Err(wrong_group(term)),
        };
        Ok(binfile::g1::<C>(element(block, C::SG1, term.index())?)?)
    }

    fn tau_g2(&self, index: u32) -> Result<C::G2Affine, CeremonyError> {
        Ok(binfile::g2::<C>(element(self.tau_g2, C::SG2, index)?)?)
    }
}

/// The error for point `at + i` of Lagrange section `id`, where `i` is what a
/// `first_unsafe` check returned.
fn outside_subgroup(id: u32, at: usize, i: Option<usize>) -> Result<(), CeremonyError> {
    match i {
        None => Ok(()),
        Some(i) => Err(CeremonyError::malformed(
            id,
            format!(
                "Lagrange point {} is off the curve or outside the order-r subgroup",
                at + i
            ),
        )),
    }
}

fn element(block: &[u8], stride: usize, index: u32) -> Result<&[u8], CeremonyError> {
    let at = index as usize * stride;
    block.get(at..at + stride).ok_or_else(|| {
        CeremonyError::BadParams(format!(
            "Lagrange element {index} is past the {}-point block",
            block.len() / stride
        ))
    })
}

fn wrong_group(term: &PointTerm) -> CeremonyError {
    CeremonyError::BadParams(format!("{:?} is not a base of this group", term.tag()))
}

/// Section 9: every odd element of the `2*domainSize` Lagrange block of ptau section 12.
/// No arithmetic. Only section 12 carries the `power+1` block, which is why this read is
/// possible at all when `cirPower == power`.
pub fn write_hs<C: CeremonyCurve>(
    ptau: &Ptau<C>,
    domain_size: usize,
) -> Result<Vec<C::G1Affine>, CeremonyError> {
    let mut out = Vec::with_capacity(domain_size);
    h_points(ptau, domain_size, true, |points| {
        out.extend_from_slice(points);
        Ok(())
    })?;
    Ok(out)
}

/// [`write_hs`] handed to `emit` [`SECTION_CHUNK`] points at a time, in order, each chunk
/// checked on the curve and in the order-r subgroup first, as the four blocks
/// [`LagrangeBlocks::read`] opens are, unless `check` is false.
fn h_points<C: CeremonyCurve>(
    ptau: &Ptau<C>,
    domain_size: usize,
    check: bool,
    mut emit: impl FnMut(&[C::G1Affine]) -> Result<(), CeremonyError>,
) -> Result<(), CeremonyError> {
    let mut done = 0;
    let mut emit = |points: &[C::G1Affine]| {
        if let Some(i) = check.then(|| C::first_unsafe_g1(points)).flatten() {
            return Err(CeremonyError::malformed(
                ptau::S_LAGRANGE_TAU_G1,
                format!(
                    "H point {} is off the curve or outside the order-r subgroup",
                    done + i
                ),
            ));
        }
        done += points.len();
        emit(points)
    };
    let sg1 = C::SG1;
    let two_adicity = <C::ScalarField as FftField>::TWO_ADICITY;
    if !domain_size.is_power_of_two() {
        return Err(CeremonyError::BadParams(format!(
            "domain size {domain_size} is not a power of two"
        )));
    }
    let cir_power = domain_size.trailing_zeros();
    // `2*domainSize` points from the block that starts at element `2*domainSize - 1`.
    let block = 2 * domain_size;
    if cir_power < two_adicity {
        let data = ptau.section_elements(ptau::S_LAGRANGE_TAU_G1, sg1, block - 1, block)?;
        // Each record is an (even, odd) pair, so its second half is the odd element.
        for chunk in data.chunks(SECTION_CHUNK * 2 * sg1) {
            emit(&binfile::decode_records(
                chunk,
                2 * sg1,
                C::G1Affine::identity(),
                |_, b| binfile::g1::<C>(&b[sg1..]),
            )?)?;
        }
        Ok(())
    } else if cir_power == two_adicity {
        // At the two-adicity there is no `2*domainSize`-th root of unity, so
        // `lagrangeEvaluations` took its coset branch and wrote the even and odd halves
        // contiguously instead of interleaved. Every odd element is then just the second
        // half (`zkey_new.js:192-194`).
        let data = ptau.section_elements(
            ptau::S_LAGRANGE_TAU_G1,
            sg1,
            block - 1 + domain_size,
            domain_size,
        )?;
        for chunk in data.chunks(SECTION_CHUNK * sg1) {
            emit(&binfile::decode_records(
                chunk,
                sg1,
                C::G1Affine::identity(),
                |_, b| binfile::g1::<C>(b),
            )?)?;
        }
        Ok(())
    } else {
        Err(CeremonyError::CircuitTooBig(cir_power))
    }
}

/// Fold the H difference points into `csHash`, bug included.
///
/// The points are `tauG1[i + domainSize] - tauG1[i]` from ptau **section 2**, the raw
/// monomial powers, not the Lagrange section 12 (`zkey_new.js:517-518`).
///
/// `zkey_new.js:511` reads `Math.min(domainSize-1, CHUNK_SIZE)` and forgot the `- i`, so
/// `n` does not depend on the chunk offset. With `CHUNK_SIZE = 1<<14`, a `domainSize` of
/// 2^15 or more hashes a full 16384 points per chunk over `2^(k-14)` chunks, that is
/// `domainSize` points after announcing `domainSize - 1`. When additionally
/// `cirPower == power` the last chunk reads one G1 point past the end of section 2, through
/// a raw `fd.read` that bounds-checks nothing, and folds section 3's 12-byte header and the
/// start of `tauG2[0]` into the digest (52 bytes of it on BN254, 84 on BLS12-381).
///
/// This is the shipped behaviour and `csHash` is defined by it, so reproduce it. Which is
/// why the reads below go through the whole-file buffer and the section's start offset
/// rather than [`Ptau::section_elements`]: a bounds-checked read would refuse the last
/// chunk of exactly the case that matters, and why the subtraction goes through
/// `h_differences` rather than straight to arkworks.
///
/// The overrun affects only that one point, which is worth knowing because it is not
/// obvious: `batchToAffine` chains all 16384 z values through a single inversion, so a
/// non-congruent one could have polluted the whole chunk, and snarkjs splits that chunk
/// across `os.cpus().length` threads, which would then have made `csHash` depend on the
/// machine. Checked directly against ffjavascript: the whole-chunk and the eight-way split
/// results are identical, so the chain stays congruent and only the last point differs.
///
/// The verifier is immune because `sameRatioH` multiplies index `domainSize - 1` by zero.
pub fn hash_h_points<C: CeremonyCurve>(
    ptau: &Ptau<C>,
    domain_size: usize,
    transcript: &mut Transcript,
) -> Result<(), CeremonyError> {
    let cs = CsHash::spawn(transcript.clone())?;
    let hashed = hash_h_points_into(ptau, domain_size, |b| cs.send(b));
    *transcript = cs.finish();
    hashed
}

/// [`hash_h_points`] with the bytes handed to `absorb` in order, a run of chunks at a time,
/// so the hash can run beside the next run's arithmetic.
pub fn hash_h_points_into<C: CeremonyCurve>(
    ptau: &Ptau<C>,
    domain_size: usize,
    mut absorb: impl FnMut(Vec<u8>),
) -> Result<(), CeremonyError> {
    let sg1 = C::SG1;
    absorb(((domain_size - 1) as u32).to_be_bytes().to_vec());

    let file = ptau.file();
    let start = file
        .sections()
        .iter()
        .find(|s| s.id == ptau::S_TAU_G1)
        .ok_or(snarkrs_formats::FormatError::MissingSection(ptau::S_TAU_G1))?
        .start;
    let bytes = file.bytes();

    let n = std::cmp::min(domain_size - 1, H_CHUNK);
    let read = |element: usize, n: usize| -> Result<&[u8], CeremonyError> {
        let from = start + element * sg1;
        bytes.get(from..from + n * sg1).ok_or_else(|| {
            CeremonyError::malformed(
                ptau::S_TAU_G1,
                format!("H hash reads {n} points at element {element}, past the end of the file"),
            )
        })
    };
    // Full chunks follow one another in the file, so a run of them is one read and one
    // message to the hash, which then has the bytes of a 2^19 domain queued behind it
    // while the next section composes instead of a sender waiting on every chunk. A
    // message is at most a point section's.
    let run = if n == H_CHUNK {
        SECTION_CHUNK / H_CHUNK
    } else {
        1
    };
    let mut i = 0usize;
    while i < domain_size - 1 {
        let chunks = (domain_size - 1 - i).div_ceil(H_CHUNK).min(run);
        let hi = read(i + domain_size, chunks * n)?;
        let lo = read(i, chunks * n)?;
        // A task's points share one inversion rather than the chunk's; each point's
        // coordinates are exact either way, the overrun point's included (see above).
        let mut out = vec![0u8; chunks * n * sg1];
        out.par_chunks_mut(DIFFERENCE_TASK * sg1)
            .zip(hi.par_chunks(DIFFERENCE_TASK * sg1))
            .zip(lo.par_chunks(DIFFERENCE_TASK * sg1))
            .for_each_init(Default::default, |work, ((out, hi), lo)| {
                h_differences::<C>(hi, lo, out, work)
            });
        absorb(out);
        i += chunks * H_CHUNK;
    }
    Ok(())
}

/// `g1m_subAffine` over a run of points, uncompressed into `out`, on whichever
/// implementation each input calls for.
///
/// Every real ptau point takes [`CeremonyCurve::g1_differences`]. The bytes read past
/// section 2 do not: a coordinate at or above `q` makes wasmcurves' wrapping arithmetic
/// observable, and the digest is defined by it, so those go through [`noncanonical`], at
/// the curve's own limb count.
fn h_differences<C: CeremonyCurve>(
    hi: &[u8],
    lo: &[u8],
    out: &mut [u8],
    work: &mut [Vec<C::G1Affine>; 3],
) {
    let sg1 = C::SG1;
    let n = out.len() / sg1;
    let [a, b, diff] = work;
    for v in [&mut *a, &mut *b, &mut *diff] {
        v.clear();
        v.resize(n, C::G1Affine::identity());
    }
    let mut wrapped = Vec::new();
    for (i, (hi, lo)) in hi.chunks_exact(sg1).zip(lo.chunks_exact(sg1)).enumerate() {
        match (binfile::g1::<C>(hi), binfile::g1::<C>(lo)) {
            (Ok(hi), Ok(lo)) => (a[i], b[i]) = (hi, lo),
            _ => wrapped.push((i, noncanonical_h_difference::<C>(hi, lo))),
        }
    }
    C::g1_differences(a, b, diff);
    for (i, p) in wrapped {
        diff[i] = p.into_affine();
    }
    for (p, out) in diff.iter().zip(out.chunks_exact_mut(sg1)) {
        transcript::g1_uncompressed_into::<C>(p, out);
    }
}

fn noncanonical_h_difference<C: CeremonyCurve>(hi: &[u8], lo: &[u8]) -> C::G1 {
    match C::ID {
        CurveId::Bn254 => noncanonical_difference::<C, 8>(&noncanonical::BN254, hi, lo),
        CurveId::Bls12_381 => noncanonical_difference::<C, 12>(&noncanonical::BLS12_381, hi, lo),
    }
}

/// `hi[i] - lo[i]`, affine, a task of `DIFFERENCE_TASK` under one inversion.
pub fn g1_differences<C: CeremonyCurve>(
    hi: &[C::G1Affine],
    lo: &[C::G1Affine],
) -> Vec<C::G1Affine> {
    // Filled over the pool, as the differences are: one thread takes as long to touch the
    // vector as the pool does to compute it.
    let mut out: Vec<C::G1Affine> = (0..hi.len())
        .into_par_iter()
        .map(|_| C::G1Affine::identity())
        .collect();
    out.par_chunks_mut(DIFFERENCE_TASK)
        .zip(hi.par_chunks(DIFFERENCE_TASK))
        .zip(lo.par_chunks(DIFFERENCE_TASK))
        .for_each(|((out, hi), lo)| C::g1_differences(hi, lo, out));
    out
}

/// [`noncanonical::Fq::sub_affine`], handed to arkworks as the Jacobian triple
/// `batchToAffine` would have been given.
fn noncanonical_difference<C: CeremonyCurve, const L: usize>(
    fq: &noncanonical::Fq<L>,
    hi: &[u8],
    lo: &[u8],
) -> C::G1 {
    let (x, y, z) = fq.sub_affine(hi, lo);
    if noncanonical::is_zero(&z) {
        return C::G1::zero();
    }
    let f = |limbs: &[u32; L]| montgomery_limbs::<C>(limbs);
    C::G1::new_unchecked(f(&x), f(&y), f(&z))
}

/// Limbs wasmcurves left above `q` become the arkworks element with the same value: the
/// remaining steps, a batch inversion and two multiplications, are congruence preserving on
/// both sides, so only the representative had to be settled here.
fn montgomery_limbs<C: CeremonyCurve>(limbs: &[u32]) -> C::BaseField {
    let le: Vec<u8> = limbs.iter().flat_map(|l| l.to_le_bytes()).collect();
    let reduced = C::BaseField::from_le_bytes_mod_order(&le).into_bigint();
    let mont: Vec<u8> = reduced
        .as_ref()
        .iter()
        .flat_map(|l| l.to_le_bytes())
        .take(C::N8Q)
        .collect();
    C::fq_from_montgomery_le(&mont).expect("a reduced value is below q")
}

/// wasmcurves' `Fq` and its Jacobian point addition, transcribed limb for limb.
///
/// It exists for one input in the whole pipeline: the bytes [`hash_h_points`] deliberately
/// reads past ptau section 2, which are a section header and part of the next point rather
/// than a curve point. A coordinate can come out at or above `q`, and there arkworks and
/// wasmcurves stop agreeing. `f1m_add` (`build_f1m.js:69-85`) reacts to a carry out of
/// the top limb by subtracting `q` once from the *wrapped* sum, which is short by exactly
/// `2^(32 L)`, so the result is not even congruent mod `q`. Reducing the inputs first does
/// not recover it, and neither does any canonical implementation: the shipped digest is
/// defined by these exact wrapping semantics.
///
/// `build_f1m.js` generates the same code for every prime, unrolled over `n32` limbs, so
/// one transcription generic in the limb count `L` serves BN254 (8 limbs, 64 bytes read
/// past the section) and BLS12-381 (12 limbs, 96 bytes).
///
/// Nothing else may use this. Every in-range input goes through arkworks, which is both
/// faster and, on those, identical.
mod noncanonical {
    /// `L` little-endian 32-bit limbs, the layout wasm linear memory holds and the width
    /// `f1m_mul`'s inner loop works in (`build_f1m.js:236-243`).
    pub type Limbs<const L: usize> = [u32; L];

    /// The constants `buildF1m` bakes into one prime's module.
    pub struct Fq<const L: usize> {
        q: Limbs<L>,
        /// `R mod q`, `R = 2^(32 L)`, which is what `f1m_one` writes (`build_f1m.js:41`).
        one: Limbs<L>,
        /// `2^32 - (q^-1 mod 2^32)`, the Montgomery constant the 32-bit CIOS loop
        /// multiplies by.
        np32: u64,
    }

    pub const BN254: Fq<8> = Fq {
        q: [
            0xd87c_fd47,
            0x3c20_8c16,
            0x6871_ca8d,
            0x9781_6a91,
            0x8181_585d,
            0xb850_45b6,
            0xe131_a029,
            0x3064_4e72,
        ],
        one: [
            0xc58f_0d9d,
            0xd35d_438d,
            0xf5c7_0b3d,
            0x0a78_eb28,
            0x7879_462c,
            0x666e_a36f,
            0x9a07_df2f,
            0x0e0a_77c1,
        ],
        np32: 0xe486_6389,
    };

    pub const BLS12_381: Fq<12> = Fq {
        q: [
            0xffff_aaab,
            0xb9fe_ffff,
            0xb153_ffff,
            0x1eab_fffe,
            0xf6b0_f624,
            0x6730_d2a0,
            0xf385_12bf,
            0x6477_4b84,
            0x434b_acd7,
            0x4b1b_a7b6,
            0x397f_e69a,
            0x1a01_11ea,
        ],
        one: [
            0x0002_fffd,
            0x7609_0000,
            0xc40c_0002,
            0xebf4_000b,
            0x53c7_58ba,
            0x5f48_9857,
            0x7052_5745,
            0x77ce_5853,
            0xa256_ec6d,
            0x5c07_1a97,
            0xfa80_e493,
            0x15f6_5ec3,
        ],
        np32: 0xfffc_fffd,
    };

    pub fn load<const L: usize>(bytes: &[u8]) -> Limbs<L> {
        let mut out = [0; L];
        for (i, limb) in out.iter_mut().enumerate() {
            *limb = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().expect("4 bytes"));
        }
        out
    }

    pub fn is_zero<const L: usize>(x: &Limbs<L>) -> bool {
        x.iter().all(|&l| l == 0)
    }

    /// `int_add`: the wrapped sum and the carry out (`build_int.js:186-230`).
    fn int_add<const L: usize>(x: &Limbs<L>, y: &Limbs<L>) -> (Limbs<L>, bool) {
        let mut out = [0; L];
        let mut carry = 0u64;
        for i in 0..L {
            let acc = u64::from(x[i]) + u64::from(y[i]) + carry;
            out[i] = acc as u32;
            carry = acc >> 32;
        }
        (out, carry != 0)
    }

    /// `int_sub`: the wrapped difference and the borrow out (`build_int.js:232-278`).
    fn int_sub<const L: usize>(x: &Limbs<L>, y: &Limbs<L>) -> (Limbs<L>, bool) {
        let mut out = [0; L];
        let mut borrow = 0u64;
        for i in 0..L {
            let acc = u64::from(x[i])
                .wrapping_sub(u64::from(y[i]))
                .wrapping_sub(borrow);
            out[i] = acc as u32;
            borrow = (acc >> 32) & 1;
        }
        (out, borrow != 0)
    }

    /// `int_gte`, an unsigned compare from the top limb down (`build_int.js:148-180`).
    fn int_gte<const L: usize>(x: &Limbs<L>, y: &Limbs<L>) -> bool {
        for i in (0..L).rev() {
            if x[i] != y[i] {
                return x[i] > y[i];
            }
        }
        true
    }

    impl<const L: usize> Fq<L> {
        /// `f1m_add` (`build_f1m.js:69-85`). The carry branch subtracts `q` from a sum that
        /// has already lost `2^(32 L)`; that is the whole reason this module exists.
        fn add(&self, x: &Limbs<L>, y: &Limbs<L>) -> Limbs<L> {
            let (r, carry) = int_add(x, y);
            if carry || int_gte(&r, &self.q) {
                int_sub(&r, &self.q).0
            } else {
                r
            }
        }

        /// `f1m_sub` (`build_f1m.js:87-102`).
        fn sub(&self, x: &Limbs<L>, y: &Limbs<L>) -> Limbs<L> {
            let (r, borrow) = int_sub(x, y);
            if borrow {
                int_add(&r, &self.q).0
            } else {
                r
            }
        }

        fn neg(&self, x: &Limbs<L>) -> Limbs<L> {
            self.sub(&[0; L], x)
        }

        /// `f1m_mul` (`build_f1m.js:235-435`): CIOS over 32-bit limbs with a two-word
        /// accumulator, then the same carry-or-gte reduction `add` uses.
        ///
        /// The `[c0, c1] = [c1, c0]` at `:407` is a rename in the code generator, so at run
        /// time it is a value swap followed by `c1 = c0 >> 32`, in that order.
        fn mul(&self, x: &Limbs<L>, y: &Limbs<L>) -> Limbs<L> {
            let q = &self.q;
            let mut r = [0; L];
            let mut m = [0u64; L];
            let mut c0 = 0u64;
            let mut c1 = 0u64;
            for k in 0..2 * L - 1 {
                for i in (k + 1).saturating_sub(L)..=k.min(L - 1) {
                    c0 = (c0 & 0xFFFF_FFFF) + u64::from(x[i]) * u64::from(y[k - i]);
                    c1 += c0 >> 32;
                }
                for i in (k + 1).saturating_sub(L).max(1)..=k.min(L - 1) {
                    c0 = (c0 & 0xFFFF_FFFF) + u64::from(q[i]) * m[k - i];
                    c1 += c0 >> 32;
                }
                if k < L {
                    m[k] = ((c0 & 0xFFFF_FFFF) * self.np32) & 0xFFFF_FFFF;
                    c0 = (c0 & 0xFFFF_FFFF) + u64::from(q[0]) * m[k];
                    c1 += c0 >> 32;
                }
                if k >= L {
                    r[k - L] = c0 as u32;
                }
                std::mem::swap(&mut c0, &mut c1);
                c1 = c0 >> 32;
            }
            r[L - 1] = c0 as u32;
            if c1 as u32 != 0 || int_gte(&r, q) {
                int_sub(&r, q).0
            } else {
                r
            }
        }

        /// `f1m_square` is a separate function from `f1m_mul` (`build_f1m.js:437`), but only
        /// as a schedule: it accumulates the same partial products and ends in the same
        /// carry-or-gte reduction.
        ///
        /// Treating it as `mul(x, x)` is therefore an assumption, and it is the one
        /// assumption in this module. It holds on the inputs that reach here:
        /// [`Fq::sub_affine`] squares `H` and `r`, and the exact-fit circuits in
        /// `tests/setup.rs` and `tests/bls12_381.rs` all come out byte-identical to
        /// snarkjs, which they could not if a square had diverged.
        fn square(&self, x: &Limbs<L>) -> Limbs<L> {
            self.mul(x, x)
        }

        /// `g1m_subAffine` (`build_curve_jacobian_a0.js:919-932`): negate the second point,
        /// then `addAffine`, which is mmadd-2007-bl with both `Z` implicitly one
        /// (`:760-843`).
        ///
        /// Returns the Jacobian triple `batchToAffine` would be handed.
        pub fn sub_affine(&self, p1: &[u8], p2: &[u8]) -> (Limbs<L>, Limbs<L>, Limbs<L>) {
            let n8 = 4 * L;
            let (x1, y1) = (load(&p1[..n8]), load(&p1[n8..2 * n8]));
            let (x2, y2) = (load(&p2[..n8]), self.neg(&load(&p2[n8..2 * n8])));

            // `isZeroAffine` is an integer test on both coordinates, so it fires on the raw
            // limbs and not on the value.
            if is_zero(&x1) && is_zero(&y1) {
                return (x2, y2, self.one);
            }
            if is_zero(&x2) && is_zero(&y2) {
                return (x1, y1, self.one);
            }
            // Equality is on limbs too, so two representatives of the same value would miss
            // the doubling branch. That is the shipped behaviour.
            if x1 == x2 && y1 == y2 {
                return self.double_affine(&x2, &y2);
            }

            let h = self.sub(&x2, &x1);
            let y2_minus_y1 = self.sub(&y2, &y1);
            let hh = self.square(&h);
            let i = self.add(&hh, &hh);
            let i = self.add(&i, &i);
            let j = self.mul(&h, &i);
            let r = self.add(&y2_minus_y1, &y2_minus_y1);
            let v = self.mul(&x1, &i);
            let r2 = self.square(&r);
            let v2 = self.add(&v, &v);

            let x3 = self.sub(&r2, &j);
            let x3 = self.sub(&x3, &v2);

            let y1_j2 = self.mul(&y1, &j);
            let y1_j2 = self.add(&y1_j2, &y1_j2);

            let y3 = self.sub(&v, &x3);
            let y3 = self.mul(&y3, &r);
            let y3 = self.sub(&y3, &y1_j2);

            (x3, y3, self.add(&h, &h))
        }

        /// `doubleAffine`, dbl-2009-l (`build_curve_jacobian_a0.js:358-424`). Reachable from
        /// [`Fq::sub_affine`] only when the two limb patterns coincide.
        fn double_affine(&self, x: &Limbs<L>, y: &Limbs<L>) -> (Limbs<L>, Limbs<L>, Limbs<L>) {
            if is_zero(x) && is_zero(y) {
                return ([0; L], [0; L], [0; L]);
            }
            let xx = self.square(x);
            let yy = self.square(y);
            let yyyy = self.square(&yy);
            let s = self.add(x, &yy);
            let s = self.square(&s);
            let s = self.sub(&s, &xx);
            let s = self.sub(&s, &yyyy);
            let s = self.add(&s, &s);
            let m = self.add(&xx, &xx);
            let m = self.add(&m, &xx);
            let z3 = self.add(y, y);
            let x3 = self.square(&m);
            let x3 = self.sub(&x3, &s);
            let x3 = self.sub(&x3, &s);
            let eight_yyyy = self.add(&yyyy, &yyyy);
            let eight_yyyy = self.add(&eight_yyyy, &eight_yyyy);
            let eight_yyyy = self.add(&eight_yyyy, &eight_yyyy);
            let y3 = self.sub(&s, &x3);
            let y3 = self.mul(&y3, &m);
            let y3 = self.sub(&y3, &eight_yyyy);
            (x3, y3, z3)
        }
    }
}
