//! `powersoftau`: the circuit-independent phase 1 ceremony.

use std::path::{Path, PathBuf};

use crate::auto::{self, Step};
use crate::curve::CliCeremony;
use crate::{cli, log, progress, publish, CeremonyKind};
use anyhow::{Context, Result};
use clap::Subcommand;
use snarkrs_ceremony::{
    challenge, phase1, prepare, ptau as ptau_file, ptau_export, spill::Spill, CeremonyCurve,
    CeremonyError, KeySource,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::probe;

use super::{
    curve_or_bn254, entropy_or_prompt, watch_contribution, CeremonyBackend, CliLog,
    ContributeBackend, Contributor, Entropy, VerifyStrict,
};

#[derive(Subcommand)]
pub(crate) enum PtauCmd {
    /// Start a ceremony: a fresh accumulator at 2^POWER.
    ///
    /// Fully determined by the power: no randomness and no timestamps, so two runs produce
    /// identical bytes.
    New {
        /// bn128 (also bn254, alt_bn128) or bls12381.
        curve: String,
        /// log2 of the largest circuit the ceremony serves, 1 to 28.
        power: String,
        /// Defaults to powersOfTau<POWER>_0000.ptau.
        out: Option<PathBuf>,
    },
    /// Add a contribution from your own entropy.
    ///
    /// Non-deterministic by design: the entropy string is mixed with 64 bytes from the OS
    /// CSPRNG, so the same string twice gives two different keys.
    Contribute {
        /// The ptau to contribute to.
        ptau: PathBuf,
        /// Where the ptau with the new contribution goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
    /// Add the final contribution from a public beacon, the one anyone can reproduce.
    Beacon {
        /// The ptau to contribute to.
        ptau: PathBuf,
        /// Where the ptau with the beacon goes.
        out: PathBuf,
        /// Hex, even length, at most 255 bytes.
        beacon_hash: String,
        /// SHA-256 is iterated 2^N times over the beacon hash. 10 to 63.
        num_iterations_exp: String,
        #[command(flatten)]
        contributor: Contributor,
        #[command(flatten)]
        backend: CeremonyBackend,
    },
    /// Prepare a ptau for phase 2.
    Prepare {
        #[command(subcommand)]
        cmd: PrepareCmd,
    },
    /// Convert a ptau prepared by a snarkjs older than 0.3.
    ///
    /// Copies the file and recomputes its last Lagrange block.
    Convert {
        /// The old ptau.
        ptau: PathBuf,
        /// Where the converted ptau goes.
        out: PathBuf,
        /// cpu, metal, cuda or auto, as `prepare phase2`.
        #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
        backend: CeremonyKind,
    },
    /// Check the contribution chain and recompute the challenge hashes.
    ///
    /// A prepared block's check scalars that would not fit in free RAM go through a
    /// scratch file beside the ptau instead, with the same verdict:
    /// G16_CEREMONY_MEM=auto|off|<MiB> sets the limit, G16_CEREMONY_SPILL_DIR the directory.
    Verify {
        /// The ptau to check.
        ptau: PathBuf,
        #[command(flatten)]
        strict: VerifyStrict,
    },
    /// Write a prepared ptau at every smaller power.
    ///
    /// `pot.ptau` gives `pot_01.ptau` up to one below its own power, beside it.
    Truncate {
        /// Kept as given: the output names are cut from this text, as snarkjs cuts them.
        ptau: String,
        /// Write only these powers, not all of them. Repeatable or comma-separated. Every
        /// power of a power-28 file is about 300 GB. Ours, not snarkjs'.
        #[arg(long = "power", value_name = "P", value_delimiter = ',')]
        powers: Vec<u32>,
    },
    /// Export the challenge for the next contribution, or the whole file as JSON.
    Export {
        #[command(subcommand)]
        cmd: PtauExportCmd,
    },
    /// Contribute to a challenge file, without the ptau.
    Challenge {
        #[command(subcommand)]
        cmd: PtauChallengeCmd,
    },
    /// Import a response made from a challenge.
    Import {
        #[command(subcommand)]
        cmd: PtauImportCmd,
    },
}

#[derive(Subcommand)]
pub(crate) enum PtauExportCmd {
    /// Write the challenge for the next contribution.
    ///
    /// The last response hash and the points, uncompressed. Deterministic, byte for byte
    /// snarkjs'.
    Challenge {
        /// The ptau to export from.
        ptau: PathBuf,
        /// Where the challenge goes.
        #[arg(default_value = "challenge")]
        out: PathBuf,
    },
    /// Write every section as snarkjs' JSON.
    ///
    /// The points as decimal coordinates, and the contributions with their hashes.
    Json {
        /// The ptau to export.
        ptau: PathBuf,
        /// Where the JSON goes.
        out: PathBuf,
    },
}

#[derive(Subcommand)]
pub(crate) enum PtauChallengeCmd {
    /// Contribute to a challenge file, writing a response to import.
    Contribute {
        /// bn128 (also bn254, alt_bn128) or bls12381.
        curve: String,
        /// The challenge, from `powersoftau export challenge`.
        challenge: String,
        /// Defaults to the challenge name with its extension changed to `.response`.
        response: Option<PathBuf>,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
}

#[derive(Subcommand)]
pub(crate) enum PtauImportCmd {
    /// Import a response as a new contribution to the ptau its challenge came from.
    Response {
        /// The ptau the challenge was exported from.
        ptau: PathBuf,
        /// The response to import.
        response: PathBuf,
        /// Where the ptau with the new contribution goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
        /// Write only the header and the contribution chain. A later import onto the file
        /// works; nothing else that needs the points does.
        #[arg(long)]
        nopoints: bool,
        /// Accepted and ignored, as in snarkjs 0.7.6, whose check is a TODO.
        #[arg(long)]
        nocheck: bool,
    },
}

#[derive(Subcommand)]
pub(crate) enum PrepareCmd {
    /// Precompute the Lagrange sections phase 2 needs.
    ///
    /// The expensive one: every butterfly of its inverse FFT is a full point scalar
    /// multiplication. A block that would not fit in free RAM is transformed through a
    /// scratch file beside the output instead, with the same bytes out:
    /// G16_CEREMONY_MEM=auto|off|<MiB> sets the limit, G16_CEREMONY_SPILL_DIR the directory.
    Phase2 {
        /// The ptau to prepare.
        ptau: PathBuf,
        /// Where the prepared ptau goes.
        out: PathBuf,
        /// cpu, metal or cuda, or auto: the one `snarkrs speed` measured as the faster on
        /// this machine at this power, else by fixed rules (-v says which and why). All
        /// must write byte-identical output; that equivalence is what carries the snarkjs one.
        #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
        backend: CeremonyKind,
    },
}

pub(crate) fn run(cmd: PtauCmd) -> Result<u8> {
    match cmd {
        PtauCmd::New { curve, power, out } => {
            let curve = cli::check_curve(&curve)?;
            let power: u32 = power
                .parse()
                .ok()
                .filter(|p| (1..=28).contains(p))
                .ok_or_else(|| anyhow::anyhow!("Power must be between 1 and 28"))?;
            let out = out.unwrap_or_else(|| format!("powersOfTau{power}_0000.ptau").into());
            let challenge = match curve {
                CurveId::Bn254 => phase1::ptau_new::<Bn254>(power, &out),
                CurveId::Bls12_381 => phase1::ptau_new::<Bls12_381>(power, &out),
            }
            .with_context(|| format!("writing {}", out.display()))?;
            log::info(log::format_hash(&challenge, "First Contribution Hash:"));
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Contribute {
            ptau,
            out,
            contributor,
            entropy,
            backend,
        } => {
            let name = contributor.name.as_deref();
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => ptau_contribute::<Bn254>(&ptau, &out, name, entropy, backend),
                CurveId::Bls12_381 => {
                    ptau_contribute::<Bls12_381>(&ptau, &out, name, entropy, backend)
                }
            }?;
        }
        PtauCmd::Beacon {
            ptau,
            out,
            beacon_hash,
            num_iterations_exp,
            contributor,
            backend,
        } => {
            let (hash, exp) = phase1::parse_beacon_args(&beacon_hash, &num_iterations_exp)?;
            let name = contributor.name.as_deref();
            let beacon = (hash.as_slice(), exp);
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => ptau_beacon::<Bn254>(&ptau, &out, name, beacon, backend),
                CurveId::Bls12_381 => ptau_beacon::<Bls12_381>(&ptau, &out, name, beacon, backend),
            }?;
        }
        PtauCmd::Prepare {
            cmd: PrepareCmd::Phase2 { ptau, out, backend },
        } => {
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => prepare_phase2::<Bn254>(&ptau, &out, backend),
                CurveId::Bls12_381 => prepare_phase2::<Bls12_381>(&ptau, &out, backend),
            }?;
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Convert { ptau, out, backend } => {
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => ptau_convert::<Bn254>(&ptau, &out, backend),
                CurveId::Bls12_381 => ptau_convert::<Bls12_381>(&ptau, &out, backend),
            }?;
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Verify { ptau, strict } => {
            let verified = progress::watch(|progress| {
                let options = strict.ptau(progress);
                match curve_or_bn254(probe::ptau_curve(&ptau)) {
                    CurveId::Bn254 => phase1::verify::<Bn254>(&ptau, &options),
                    CurveId::Bls12_381 => phase1::verify::<Bls12_381>(&ptau, &options),
                }
            });
            let report = match verified {
                Ok(r) => r,
                // A file that cannot be read is not a verdict on it.
                Err(
                    e @ (CeremonyError::Io(_)
                    | CeremonyError::Zkey(snarkrs_formats::FormatError::Io(_))),
                ) => return Err(e).with_context(|| format!("reading {}", ptau.display())),
                // A file that does not verify is a verdict, as in snarkjs: the reason on
                // an ERROR line and exit 1.
                Err(e) => {
                    log::error(format!("{:#}", anyhow::Error::from(e)));
                    return Ok(1);
                }
            };
            log::info("Powers Of tau file OK!");
            log::debug(format!(
                "power {}, ceremony power {}, prepared {}",
                report.power, report.ceremony_power, report.prepared
            ));
            // Newest first, as `powersoftau_verify.js` prints them.
            for (i, h) in report.contribution_hashes.iter().enumerate().rev() {
                log::info("-----------------------------------------------------");
                log::info(format!("Contribution #{}:", i + 1));
                log::info(log::format_hash(h, "Response Hash:"));
            }
            log::info("-----------------------------------------------------");
            // Saying which check was skipped is the point: a truncated file cannot have
            // its final next-challenge compared, and reporting "OK" without that caveat
            // overstates what was verified.
            if !report.next_challenge_checked {
                log::warn("next challenge NOT checked: this file is truncated");
            }
            if !report.prepared {
                log::warn(
                    "this file does not contain phase2 precalculated values. Please run: \n   \
                     snarkrs \"powersoftau prepare phase2\" to prepare this file to be used in \
                     the phase2 ceremony.",
                );
            }
            log::info("Powers of Tau Ok!");
        }
        PtauCmd::Truncate { ptau, powers } => {
            let template = ptau_export::truncate_template(&ptau);
            let written = match curve_or_bn254(probe::ptau_curve(Path::new(&ptau))) {
                CurveId::Bn254 => truncate::<Bn254>(&ptau, &template, &powers),
                CurveId::Bls12_381 => truncate::<Bls12_381>(&ptau, &template, &powers),
            }?;
            for path in written {
                log::debug(format!("wrote {}", path.display()));
            }
        }
        PtauCmd::Export {
            cmd: PtauExportCmd::Challenge { ptau, out },
        } => {
            let report = match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => challenge::export_challenge::<Bn254>(&ptau, &out),
                CurveId::Bls12_381 => challenge::export_challenge::<Bls12_381>(&ptau, &out),
            }
            .with_context(|| format!("exporting from {}", ptau.display()))?;
            log::info(log::format_hash(
                &report.last_response_hash,
                "Last Response Hash: ",
            ));
            log::info(log::format_hash(
                &report.challenge_hash,
                "New Challenge Hash: ",
            ));
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Export {
            cmd: PtauExportCmd::Json { ptau, out },
        } => {
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => export_ptau_json::<Bn254>(&ptau, &out),
                CurveId::Bls12_381 => export_ptau_json::<Bls12_381>(&ptau, &out),
            }
            .with_context(|| format!("exporting from {}", ptau.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Challenge {
            cmd:
                PtauChallengeCmd::Contribute {
                    curve,
                    challenge,
                    response,
                    entropy,
                    backend,
                },
        } => {
            let curve = cli::check_curve(&curve)?;
            let response =
                response.unwrap_or_else(|| cli::change_ext(&challenge, "response").into());
            let report = match curve {
                CurveId::Bn254 => {
                    challenge_contribute::<Bn254>(&challenge, &response, entropy, backend)
                }
                CurveId::Bls12_381 => {
                    challenge_contribute::<Bls12_381>(&challenge, &response, entropy, backend)
                }
            }?;
            log::debug(format!("Power to tau size: {}", report.power));
            log::info(log::format_hash(
                &report.claimed_previous_response,
                "Claimed Previous Response Hash: ",
            ));
            log::info(log::format_hash(
                &report.challenge_hash,
                "Current Challenge Hash: ",
            ));
            log::info(log::format_hash(
                &report.response_hash,
                "Contribution Response Hash: ",
            ));
            log::debug(format!("wrote {}", response.display()));
        }
        PtauCmd::Import {
            cmd:
                PtauImportCmd::Response {
                    ptau,
                    response,
                    out,
                    contributor,
                    nopoints,
                    nocheck: _,
                },
        } => {
            let name = contributor.name.as_deref();
            let points = !nopoints;
            let report = match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => import_response::<Bn254>(&ptau, &response, &out, name, points),
                CurveId::Bls12_381 => {
                    import_response::<Bls12_381>(&ptau, &response, &out, name, points)
                }
            }
            .with_context(|| format!("importing {}", response.display()))?;
            // Without the points there is no next challenge to hash, only the `0xff`
            // placeholder, and snarkjs prints no line for it.
            if nopoints {
                log::info(log::format_hash(
                    &report.response_hash,
                    "Contribution Response Hash imported: ",
                ));
            } else {
                print_phase1(&report, &out);
            }
        }
    }
    Ok(0)
}

fn print_phase1(report: &phase1::Phase1Report, out: &Path) {
    log::info(log::format_hash(
        &report.response_hash,
        "Contribution Response Hash imported: ",
    ));
    log::info(log::format_hash(
        &report.next_challenge,
        "Next Challenge Hash: ",
    ));
    log::debug(format!(
        "contribution #{} written to {}",
        report.index,
        out.display()
    ));
}

/// `powersoftau contribute` on `C`: the engine first, so a backend this binary cannot run is
/// refused before the entropy prompt.
fn ptau_contribute<C: CliCeremony>(
    ptau: &Path,
    out: &Path,
    name: Option<&str>,
    entropy: Entropy,
    backend: ContributeBackend,
) -> Result<()> {
    let power = || auto::ptau_power::<C>(ptau);
    let key = auto::step::<C, _>(backend.backend, Step::PtauContribute, power, C::key_scale)?;
    let entropy = entropy_or_prompt(entropy.entropy)?;
    let source = KeySource::Entropy(&entropy);
    let report = watch_contribution(|options| {
        phase1::contribute_with::<C>(ptau, out, name, source, key.as_ref(), options)
    })
    .with_context(|| format!("contributing to {}", ptau.display()))?;
    print_phase1(&report, out);
    Ok(())
}

/// `powersoftau beacon` on `C`, from the beacon hash and its iteration exponent.
fn ptau_beacon<C: CliCeremony>(
    ptau: &Path,
    out: &Path,
    name: Option<&str>,
    (hash, exp): (&[u8], u8),
    backend: CeremonyBackend,
) -> Result<()> {
    let power = || auto::ptau_power::<C>(ptau);
    let key = auto::step::<C, _>(backend.backend, Step::PtauBeacon, power, C::key_scale)?;
    let source = KeySource::Beacon { hash, exp };
    let report = watch_contribution(|options| {
        phase1::contribute_with::<C>(ptau, out, name, source, key.as_ref(), options)
    })
    .with_context(|| format!("beaconing {}", ptau.display()))?;
    print_phase1(&report, out);
    Ok(())
}

/// `powersoftau prepare phase2` on `C`.
fn prepare_phase2<C: CliCeremony>(ptau: &Path, out: &Path, backend: CeremonyKind) -> Result<()> {
    let power = || auto::ptau_power::<C>(ptau);
    let fft = auto::step::<C, _>(backend, Step::Prepare, power, C::group_fft)?;
    progress::watch(|progress| {
        let options = prepare::PrepareOptions {
            spill: Spill::from_env(),
            progress,
        };
        prepare::prepare_phase2::<C>(ptau, out, fft.as_ref(), &options)
    })
    .with_context(|| format!("preparing {}", ptau.display()))
}

/// `powersoftau convert` on `C`.
fn ptau_convert<C: CliCeremony>(ptau: &Path, out: &Path, backend: CeremonyKind) -> Result<()> {
    let power = || auto::ptau_power::<C>(ptau);
    let fft = auto::step::<C, _>(backend, Step::Convert, power, C::group_fft)?;
    let convert = || -> Result<()> {
        let src = ptau_file::Ptau::<C>::open(ptau)
            .with_context(|| format!("opening {}", ptau.display()))?;
        Ok(ptau_export::ptau_convert(
            &src,
            out,
            fft.as_ref(),
            &mut CliLog,
        )?)
    };
    convert().with_context(|| format!("converting {}", ptau.display()))
}

/// `powersoftau challenge contribute` on `C`.
fn challenge_contribute<C: CliCeremony>(
    challenge: &str,
    response: &Path,
    entropy: Entropy,
    backend: ContributeBackend,
) -> Result<challenge::ChallengeResponse> {
    let power = || auto::challenge_power::<C>(Path::new(challenge));
    let key = auto::step::<C, _>(backend.backend, Step::PtauContribute, power, C::key_scale)?;
    let entropy = entropy_or_prompt(entropy.entropy)?;
    let source = KeySource::Entropy(&entropy);
    watch_contribution(|options| {
        let challenge = Path::new(challenge);
        challenge::challenge_contribute_with::<C>(
            challenge,
            response,
            source,
            key.as_ref(),
            options,
        )
    })
    .with_context(|| format!("contributing to {challenge}"))
}

/// `powersoftau import response` on `C`.
fn import_response<C: CeremonyCurve>(
    ptau: &Path,
    response: &Path,
    out: &Path,
    name: Option<&str>,
    points: bool,
) -> Result<phase1::Phase1Report, CeremonyError> {
    watch_contribution(|options| {
        challenge::import_response_with::<C>(ptau, response, out, name, points, options)
    })
}

/// `powersoftau truncate` on `C`.
fn truncate<C: CeremonyCurve>(ptau: &str, template: &str, powers: &[u32]) -> Result<Vec<PathBuf>> {
    let src =
        ptau_file::Ptau::<C>::open(Path::new(ptau)).with_context(|| format!("opening {ptau}"))?;
    match powers.is_empty() {
        true => ptau_export::ptau_truncate(&src, template, &mut CliLog),
        false => ptau_export::ptau_truncate_powers(&src, template, powers, &mut CliLog),
    }
    .with_context(|| format!("truncating {ptau}"))
}

/// `powersoftau export json` on `C`.
fn export_ptau_json<C: CeremonyCurve>(ptau: &Path, out: &Path) -> Result<()> {
    let src =
        ptau_file::Ptau::<C>::open(ptau).with_context(|| format!("opening {}", ptau.display()))?;
    publish::publish_with(out, |file| {
        ptau_export::ptau_export_json(&src, file, &mut std::io::stdout().lock()).map_err(Into::into)
    })
}
