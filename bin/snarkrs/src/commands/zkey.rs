//! `zkey`: the circuit-specific phase 2 ceremony and the key's exports.

use std::path::{Path, PathBuf};

use crate::auto::{self, Step};
use crate::curve::CliCeremony;
use crate::{cli, log, progress, publish};
use anyhow::{Context, Result};
use clap::{CommandFactory, Subcommand};
use snarkrs_ceremony::{
    bellman, contribute as zkey_mpc, phase1, setup, solidity, vkey, CeremonyCurve, CeremonyError,
    ContributionKind, KeySource,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::{calldata, export_json, probe, Blinding};

use super::{
    curve_or_bn254, entropy_or_prompt, watch_contribution, CeremonyBackend, ContributeBackend,
    Contributor, Entropy, VerifyStrict,
};
use crate::app::Cli;

#[derive(Subcommand)]
pub(crate) enum ZkeyCmd {
    /// Add a contribution from your own entropy.
    ///
    /// Sections 3 to 7 are copied verbatim, so this costs two MSM-free rescalings and
    /// nothing else.
    Contribute {
        /// The zkey to contribute to.
        zkey: PathBuf,
        /// Where the zkey with the new contribution goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
    /// Add the final contribution from a public beacon.
    Beacon {
        /// The zkey to contribute to.
        zkey: PathBuf,
        /// Where the zkey with the beacon goes.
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
    /// Check a zkey's contribution chain.
    ///
    /// Checks the chain and that the final key is a consistent rescaling of the initial
    /// one.
    Verify {
        #[command(subcommand)]
        cmd: ZkeyVerifyCmd,
    },
    /// Export the verification key, a Solidity verifier, JSON or a bellman file.
    Export {
        #[command(subcommand)]
        cmd: ZkeyExportCmd,
    },
    /// Contribute to a bellman MPCParameters file.
    Bellman {
        #[command(subcommand)]
        cmd: ZkeyBellmanCmd,
    },
    /// Import the contributions a bellman MPCParameters file adds.
    Import {
        #[command(subcommand)]
        cmd: ZkeyImportCmd,
    },
}

#[derive(Subcommand)]
pub(crate) enum ZkeyBellmanCmd {
    /// Contribute to a bellman MPCParameters file, as Zcash's phase2 tool does.
    ///
    /// The result goes back into the zkey with `zkey import bellman`.
    Contribute {
        /// bn128 (also bn254, alt_bn128) or bls12381.
        curve: String,
        /// The MPCParameters file, from `zkey export bellman`.
        input: PathBuf,
        /// Where the response goes.
        output: PathBuf,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
}

#[derive(Subcommand)]
pub(crate) enum ZkeyImportCmd {
    /// Import a bellman response onto the zkey it was exported from.
    ///
    /// Takes the contributions the MPCParameters file adds. Deterministic, byte for byte
    /// snarkjs'.
    Bellman {
        /// The zkey the MPCParameters file was exported from.
        zkey: PathBuf,
        /// The MPCParameters file with the new contributions.
        mpcparams: PathBuf,
        /// Where the zkey with them goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
    },
}

#[derive(Subcommand)]
pub(crate) enum ZkeyVerifyCmd {
    /// Check a zkey against the circuit and ptau it was set up from.
    ///
    /// Re-runs the whole setup to produce the initial key, then checks the chain from it.
    /// The only form that checks the key against the circuit, and it costs a full setup.
    ///
    /// `--backend` runs that setup's MSMs; the checks themselves always run on the CPU.
    ///
    /// The setup's term lists and the H check's scalars that would not fit in free RAM go
    /// through a scratch file beside the zkey instead, with the same verdict:
    /// G16_CEREMONY_MEM=auto|off|<MiB> sets the limit, G16_CEREMONY_SPILL_DIR the directory.
    R1cs {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// The ptau the setup used.
        #[arg(default_value = "powersoftau.ptau")]
        ptau: PathBuf,
        /// The zkey to check.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        #[command(flatten)]
        backend: CeremonyBackend,
        #[command(flatten)]
        check: VerifyCheck,
        #[command(flatten)]
        strict: VerifyStrict,
        /// Skip checking that every ptau point the key is built from is on the curve and
        /// in the order-r subgroup, for a ptau a run without this flag has already
        /// accepted. The check stops a malformed or malicious ptau from making a key whose
        /// proofs can be unsound, and it reads every point a second time: about 1.1 s of
        /// anon-aadhaar's (2^21) recompute on an M2 Max, more on larger circuits, so trusting
        /// a ptau you have checked makes every later verify on it faster. A bad ptau
        /// trusted this way can let a bad key pass.
        #[arg(long)]
        trust_ptau: bool,
    },
    /// Check a zkey's chain from a given initial key.
    ///
    /// Nothing ties that key to any circuit.
    ///
    /// The H check's scalars that would not fit in free RAM go through a scratch file
    /// beside the zkey instead, with the same verdict: G16_CEREMONY_MEM=auto|off|<MiB> sets
    /// the limit, G16_CEREMONY_SPILL_DIR the directory.
    Init {
        /// The initial zkey, from `groth16 setup`.
        #[arg(default_value = "circuit_0000.zkey")]
        init: PathBuf,
        /// The ptau the setup used.
        #[arg(default_value = "powersoftau.ptau")]
        ptau: PathBuf,
        /// The zkey to check.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        #[command(flatten)]
        check: VerifyCheck,
        #[command(flatten)]
        strict: VerifyStrict,
    },
}

impl ZkeyVerifyCmd {
    pub(crate) fn check(&self) -> &VerifyCheck {
        match self {
            ZkeyVerifyCmd::R1cs { check, .. } | ZkeyVerifyCmd::Init { check, .. } => check,
        }
    }

    fn strict(&self) -> &VerifyStrict {
        match self {
            ZkeyVerifyCmd::R1cs { strict, .. } | ZkeyVerifyCmd::Init { strict, .. } => strict,
        }
    }
}

/// What the verifier exports refuse beyond snarkjs. Ours, not snarkjs'.
#[derive(clap::Args)]
pub(crate) struct ExportStrict {
    /// Refuse a key whose phase 2 records no contribution, or beacons alone, which is
    /// exported with a warning otherwise: nothing in it shows that anyone kept delta
    /// secret. The record kind is covered by no hash, so this catches a mistake, not
    /// someone who relabels a beacon.
    #[arg(long)]
    strict: bool,
}

/// How `zkey verify` checks the A, B1 and B2 sections. Ours, not snarkjs'.
#[derive(clap::Args)]
pub(crate) struct VerifyCheck {
    /// exact, the default, compares every A, B1 and B2 point byte for byte, which in the
    /// r1cs form means composing each one. random holds one random linear combination of
    /// each section against the same combination of what it should hold, after decoding
    /// and checking every point: about twice as fast on a large circuit, and wrong with
    /// probability under 2^-126.
    #[arg(long, value_enum, value_name = "METHOD")]
    check: Vec<CheckKind>,
    /// Same as --check exact.
    #[arg(long, action = clap::ArgAction::Count)]
    check_exact: u8,
    /// Same as --check random.
    #[arg(long, action = clap::ArgAction::Count)]
    check_random: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum CheckKind {
    Exact,
    Random,
}

impl VerifyCheck {
    /// The one method every spelling on the line names. Two different ones are a usage
    /// error rather than the last one winning, because a script that says both meant one
    /// of them and this cannot tell which.
    pub(crate) fn method(&self) -> Result<zkey_mpc::Check, clap::Error> {
        let mut named = self
            .check
            .iter()
            .copied()
            .chain((self.check_exact > 0).then_some(CheckKind::Exact))
            .chain((self.check_random > 0).then_some(CheckKind::Random));
        let first = named.next();
        if named.any(|k| Some(k) != first) {
            return Err(Cli::command().error(
                clap::error::ErrorKind::ArgumentConflict,
                "--check exact and --check random contradict each other",
            ));
        }
        Ok(match first {
            None | Some(CheckKind::Exact) => zkey_mpc::Check::Exact,
            Some(CheckKind::Random) => zkey_mpc::Check::Random,
        })
    }
}

#[derive(Subcommand)]
pub(crate) enum ZkeyExportCmd {
    /// Write snarkjs' verification_key.json.
    ///
    /// The four verifier points, the precomputed pairing, and IC.
    Verificationkey {
        /// The zkey to export from.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the verification key goes.
        // snarkjs' usage line says verification_key.json; the code it runs writes
        // circuit_vk.json, and so does this.
        #[arg(default_value = "circuit_vk.json")]
        out: PathBuf,
        /// Export a key with no phase-2 contribution (gamma_2 equal to delta_2), which is
        /// refused otherwise because anyone can forge a proof its verifier accepts. snarkjs
        /// 0.7.6 exports it without asking and 0.8 always refuses it. For development keys
        /// only.
        #[arg(long)]
        allow_unblinded: bool,
        #[command(flatten)]
        strict: ExportStrict,
    },
    /// Write a Solidity verifier with snarkjs' interface.
    ///
    /// snarkjs' soliditycalldata calls it unchanged. The contract is our own MIT one, not
    /// snarkjs' GPL-3.0 template. A BLS12-381 key gets a contract on the EIP-2537
    /// precompiles, with two words per coordinate, which our soliditycalldata calls.
    Solidityverifier {
        /// The zkey to export from.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the contract goes.
        #[arg(default_value = "verifier.sol")]
        out: PathBuf,
        /// Export a key with no phase-2 contribution (gamma_2 equal to delta_2), which is
        /// refused otherwise because anyone can forge a proof its verifier accepts. snarkjs
        /// 0.7.6 exports it without asking and 0.8 always refuses it. For development keys
        /// only.
        #[arg(long)]
        allow_unblinded: bool,
        #[command(flatten)]
        strict: ExportStrict,
    },
    /// Write the zkey as a bellman MPCParameters file for Zcash's phase2 tool.
    ///
    /// Deterministic, byte for byte snarkjs'.
    Bellman {
        /// The zkey to export.
        zkey: PathBuf,
        /// Where the MPCParameters file goes.
        #[arg(default_value = "circuit.mpcparams")]
        out: PathBuf,
    },
    /// Write the whole key as snarkjs' JSON, byte for byte.
    ///
    /// Streams: a 2^20 key is about 400 MB of text.
    Json {
        /// The zkey to export.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the JSON goes.
        #[arg(default_value = "circuit_final.zkey.json")]
        out: PathBuf,
    },
    /// Print the arguments of a Solidity `verifyProof` call for a proof, as one line.
    ///
    /// snarkjs' bytes on BN254; on a BLS12-381 proof, the words our EIP-2537 contract takes.
    Soliditycalldata {
        /// The public signals.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        /// The proof.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
    },
}

pub(crate) fn run(cmd: ZkeyCmd) -> Result<u8> {
    match cmd {
        ZkeyCmd::Contribute {
            zkey,
            out,
            contributor,
            entropy,
            backend,
        } => {
            let name = contributor.name.as_deref();
            match curve_or_bn254(probe::zkey_curve(&zkey)) {
                CurveId::Bn254 => zkey_contribute::<Bn254>(&zkey, &out, name, entropy, backend),
                CurveId::Bls12_381 => {
                    zkey_contribute::<Bls12_381>(&zkey, &out, name, entropy, backend)
                }
            }?;
        }
        ZkeyCmd::Beacon {
            zkey,
            out,
            beacon_hash,
            num_iterations_exp,
            contributor,
            backend,
        } => {
            let (hash, exp) = phase1::parse_beacon_args(&beacon_hash, &num_iterations_exp)?;
            let name = contributor.name.as_deref();
            let beacon = (hash.as_slice(), exp);
            match curve_or_bn254(probe::zkey_curve(&zkey)) {
                CurveId::Bn254 => zkey_beacon::<Bn254>(&zkey, &out, name, beacon, backend),
                CurveId::Bls12_381 => zkey_beacon::<Bls12_381>(&zkey, &out, name, beacon, backend),
            }?;
        }
        ZkeyCmd::Verify { cmd } => {
            // The L and H checks run on the CPU whatever `--backend` says, because a device
            // MSM that wrongly returned equal sums on both sides would pass a bad key.
            // `--backend` moves only the r1cs form's recompute of the initial key, which
            // fails closed: a wrong point fails the byte comparison. What it gives up is
            // independence. A key set up on the same faulty backend carries the same wrong
            // points, and those compare equal, so `--backend cpu`, the default, is the
            // check that shares nothing with a GPU-built key.
            let method = cmd.check().method()?;
            // The final key names the curve; an r1cs, init key or ptau on the other one is
            // refused by name when the check opens it.
            let curve = match &cmd {
                ZkeyVerifyCmd::R1cs { zkey, .. } | ZkeyVerifyCmd::Init { zkey, .. } => {
                    curve_or_bn254(probe::zkey_curve(zkey))
                }
            };
            let (report, zkey) = match curve {
                CurveId::Bn254 => zkey_verify::<Bn254>(&cmd, method),
                CurveId::Bls12_381 => zkey_verify::<Bls12_381>(&cmd, method),
            }?;
            let report = match report {
                Ok(r) => r,
                Err(e) => {
                    let e = anyhow::Error::from(e).context(format!("verifying {}", zkey.display()));
                    log::error(format!("{e:#}"));
                    return Ok(1);
                }
            };
            log::debug(format!(
                "vars {}, public {}, domain size {}",
                report.n_vars, report.n_public, report.domain_size
            ));
            let phases: Vec<String> = report
                .phases
                .iter()
                .map(|(name, t)| format!("{name} {:.1} s", t.as_secs_f64()))
                .collect();
            if let Some(backend) = report.setup_backend {
                log::debug(format!(
                    "initial key recomputed on {backend}, checked on cpu"
                ));
            }
            log::debug(match report.check {
                zkey_mpc::Check::Exact => "check exact: A, B1 and B2 compared byte for byte",
                zkey_mpc::Check::Random => {
                    "check random: A, B1 and B2 checked by random linear combination"
                }
            });
            log::debug(format!("stages: {}", phases.join(", ")));
            if let Some(hint) = random_check_hint(report.check, &report.phases) {
                log::tip(&hint);
            }
            // Newest first, as `zkey_verify_frominit.js` prints them, each with its record's
            // type, which no hash covers.
            let records = report
                .contribution_hashes
                .iter()
                .zip(&report.contribution_kinds);
            for (i, (h, kind)) in records.enumerate().rev() {
                log::info("-------------------------");
                log::info(log::format_hash(h, &format!("contribution #{}:", i + 1)));
                log::info(match kind {
                    ContributionKind::Contribute => "Type: contribution",
                    ContributionKind::Beacon => "Type: beacon",
                });
            }
            log::info("-------------------------");
            if matches!(cmd, ZkeyVerifyCmd::Init { .. }) {
                log::debug("the init form checks the chain, not that the key matches a circuit");
            }
            log::info("ZKey Ok!");
        }
        ZkeyCmd::Export {
            cmd:
                ZkeyExportCmd::Verificationkey {
                    zkey,
                    out,
                    allow_unblinded,
                    strict,
                },
        } => {
            log::info("EXPORT VERIFICATION KEY STARTED");
            check_phase2(&zkey, strict.strict)?;
            let blinding = blinding(allow_unblinded);
            match probe::zkey_curve(&zkey) {
                // The BN254 export is snarkrs-ceremony's; formats' writes the same file, on
                // either curve.
                Ok(CurveId::Bls12_381) => publish::publish_with(&out, |file| {
                    export_json::zkey_export_verificationkey_with(&zkey, file, blinding)
                        .map_err(Into::into)
                }),
                _ => vkey::export_verification_key_with(&zkey, &out, blinding).map_err(Into::into),
            }
            .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::info("> Detected protocol: groth16");
            log::info("EXPORT VERIFICATION KEY FINISHED");
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd:
                ZkeyExportCmd::Solidityverifier {
                    zkey,
                    out,
                    allow_unblinded,
                    strict,
                },
        } => {
            // snarkjs renders its BN254 template from any key, so on BLS12-381 it writes a
            // contract that verifies nothing. A BLS12-381 key gets snarkrs' own contract on
            // the EIP-2537 precompiles instead.
            //
            // snarkjs builds the contract from the verification key, and prints that
            // export's three lines on the way.
            log::info("EXPORT VERIFICATION KEY STARTED");
            check_phase2(&zkey, strict.strict)?;
            let source = solidity::solidity_verifier_with(&zkey, blinding(allow_unblinded))
                .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::info("> Detected protocol: groth16");
            log::info("EXPORT VERIFICATION KEY FINISHED");
            publish::publish(&out, source.as_bytes())?;
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd: ZkeyExportCmd::Bellman { zkey, out },
        } => {
            match curve_or_bn254(probe::zkey_curve(&zkey)) {
                CurveId::Bn254 => bellman::export_bellman::<Bn254>(&zkey, &out),
                CurveId::Bls12_381 => bellman::export_bellman::<Bls12_381>(&zkey, &out),
            }
            .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd: ZkeyExportCmd::Json { zkey, out },
        } => {
            publish::publish_with(&out, |file| {
                export_json::zkey_export_json(&zkey, file).map_err(Into::into)
            })
            .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd: ZkeyExportCmd::Soliditycalldata { public, proof },
        } => {
            let read = |path: &Path| -> Result<serde_json::Value> {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("loading {}", path.display()))?;
                serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
            };
            let (public, proof) = (read(&public)?, read(&proof)?);
            // snarkjs picks the exporter on the proof's protocol (`cli.js:678-686`).
            match proof.get("protocol").and_then(|p| p.as_str()) {
                Some("groth16") => {}
                Some(p @ ("plonk" | "fflonk")) => {
                    anyhow::bail!("a {p} proof: snarkrs is Groth16 only")
                }
                _ => anyhow::bail!("Invalid Protocol"),
            }
            // snarkjs prints BN254-shaped words for a BLS12-381 proof too, which fit no
            // contract; this one fits `solidityverifier`'s EIP-2537 contract.
            if proof.get("curve").and_then(|c| c.as_str()) == Some("bls12381") {
                println!(
                    "{}",
                    calldata::groth16_solidity_calldata_bls12_381(&proof, &public)?
                );
            } else {
                println!("{}", calldata::groth16_solidity_calldata(&proof, &public)?);
            }
        }
        ZkeyCmd::Bellman {
            cmd:
                ZkeyBellmanCmd::Contribute {
                    curve,
                    input,
                    output,
                    entropy,
                    backend,
                },
        } => {
            let hash = match cli::check_curve(&curve)? {
                CurveId::Bn254 => bellman_contribute::<Bn254>(&input, &output, entropy, backend),
                CurveId::Bls12_381 => {
                    bellman_contribute::<Bls12_381>(&input, &output, entropy, backend)
                }
            }?;
            log::info(log::format_hash(&hash, "Contribution Hash: "));
            log::debug(format!("wrote {}", output.display()));
        }
        ZkeyCmd::Import {
            cmd:
                ZkeyImportCmd::Bellman {
                    zkey,
                    mpcparams,
                    out,
                    contributor,
                },
        } => {
            let name = contributor.name.as_deref();
            let imported = match curve_or_bn254(probe::zkey_curve(&zkey)) {
                CurveId::Bn254 => bellman::import_bellman::<Bn254>(&zkey, &mpcparams, &out, name),
                CurveId::Bls12_381 => {
                    bellman::import_bellman::<Bls12_381>(&zkey, &mpcparams, &out, name)
                }
            };
            match imported {
                Ok(report) => log::debug(format!(
                    "{} contributions imported onto {}, written to {}",
                    report.contribution_hashes.len() - report.n_prior,
                    zkey.display(),
                    out.display()
                )),
                // A file that does not continue this zkey's chain is a verdict, as in
                // `zkey_import_bellman.js`: its reason on an ERROR line and exit 1.
                Err(CeremonyError::Verification(why)) => {
                    log::error(capitalise(&why));
                    return Ok(1);
                }
                Err(e) => {
                    return Err(anyhow::Error::from(e)
                        .context(format!("importing {}", mpcparams.display())))
                }
            }
        }
    }
    Ok(0)
}

/// A verifier export's warning, or under `--strict` its refusal, for a key whose phase 2
/// records no contribution or beacons alone. A section 10 that does not read is the same.
fn check_phase2(zkey: &Path, strict: bool) -> Result<()> {
    let kinds = match curve_or_bn254(probe::zkey_curve(zkey)) {
        CurveId::Bn254 => phase2_kinds::<Bn254>(zkey),
        CurveId::Bls12_381 => phase2_kinds::<Bls12_381>(zkey),
    };
    let problem = match kinds {
        Ok(kinds) if kinds.is_empty() => format!(
            "{} records no phase-2 contribution, so nothing shows that anyone kept its delta \
             secret",
            zkey.display()
        ),
        Ok(kinds) if kinds.iter().all(|k| *k == ContributionKind::Beacon) => format!(
            "every phase-2 contribution to {} is a beacon, so its delta follows from public \
             values and anyone can forge a proof against it",
            zkey.display()
        ),
        Ok(_) => return Ok(()),
        Err(e) => format!(
            "the phase-2 contributions of {} do not read: {e}",
            zkey.display()
        ),
    };
    if strict {
        anyhow::bail!("{problem}; --strict refuses it");
    }
    log::warn(problem);
    Ok(())
}

/// The kind of each record in `zkey`'s section 10, oldest first.
fn phase2_kinds<C: CeremonyCurve>(zkey: &Path) -> Result<Vec<ContributionKind>> {
    let file =
        snarkrs_formats::binfile::BinFile::open(zkey, setup::ZKEY_MAGIC, setup::ZKEY_MAX_VERSION)?;
    zkey_mpc::check_protocol(&file)?;
    let mpc = zkey_mpc::MpcParams::<C>::read(file.unique_section(setup::S_MPC_PARAMS)?)?;
    Ok(mpc.contributions.iter().map(|c| c.kind).collect())
}

/// `zkey contribute` on `C`: the engine first, so a backend this binary cannot run is
/// refused before the entropy prompt.
fn zkey_contribute<C: CliCeremony>(
    zkey: &Path,
    out: &Path,
    name: Option<&str>,
    entropy: Entropy,
    backend: ContributeBackend,
) -> Result<()> {
    let power = || auto::zkey_power::<C>(zkey);
    let key = auto::step::<C, _>(backend.backend, Step::ZkeyContribute, power, C::key_scale)?;
    let entropy = entropy_or_prompt(entropy.entropy)?;
    let source = KeySource::Entropy(&entropy);
    let report = watch_contribution(|options| {
        zkey_mpc::contribute_with::<C>(zkey, out, name, source, key.as_ref(), options)
    })
    .with_context(|| format!("contributing to {}", zkey.display()))?;
    print_zkey_contribution(report.index, &report.hash, out);
    Ok(())
}

/// `zkey beacon` on `C`, from the beacon hash and its iteration exponent.
fn zkey_beacon<C: CliCeremony>(
    zkey: &Path,
    out: &Path,
    name: Option<&str>,
    (hash, exp): (&[u8], u8),
    backend: CeremonyBackend,
) -> Result<()> {
    let power = || auto::zkey_power::<C>(zkey);
    let key = auto::step::<C, _>(backend.backend, Step::ZkeyBeacon, power, C::key_scale)?;
    let source = KeySource::Beacon { hash, exp };
    let report = watch_contribution(|options| {
        zkey_mpc::contribute_with::<C>(zkey, out, name, source, key.as_ref(), options)
    })
    .with_context(|| format!("beaconing {}", zkey.display()))?;
    print_zkey_contribution(report.index, &report.hash, out);
    Ok(())
}

/// `--allow-unblinded`'s policy for the verifier exports.
fn blinding(allow_unblinded: bool) -> Blinding {
    if allow_unblinded {
        Blinding::AllowForBenchmarks
    } else {
        Blinding::Require
    }
}

/// What both zkey contribution commands print.
fn print_zkey_contribution(index: usize, hash: &snarkrs_ceremony::transcript::Digest, out: &Path) {
    log::info(log::format_hash(hash, "Contribution Hash: "));
    log::debug(format!(
        "contribution #{index} written to {}",
        out.display()
    ));
}

/// `zkey verify` on `C`, and the final key it checked. The checks run on the CPU's MSM,
/// `C::cpu_msm`, whatever `--backend` says; it moves only the r1cs form's recompute.
fn zkey_verify<C: CliCeremony>(
    cmd: &ZkeyVerifyCmd,
    method: zkey_mpc::Check,
) -> Result<(Result<zkey_mpc::ZkeyVerifyReport, CeremonyError>, &PathBuf)> {
    let check = C::cpu_msm();
    let verify = |from: zkey_mpc::ZkeyVerifyFrom<'_, '_, C>, ptau: &Path, zkey: &Path| {
        progress::watch(|progress| {
            let options = cmd.strict().zkey(progress);
            zkey_mpc::verify::<C>(from, ptau, zkey, check.as_ref(), method, &options)
        })
    };
    match cmd {
        ZkeyVerifyCmd::R1cs {
            r1cs,
            ptau,
            zkey,
            backend,
            trust_ptau,
            ..
        } => {
            let power = || auto::r1cs_power::<C>(r1cs);
            let setup = auto::step::<C, _>(backend.backend, Step::Setup, power, C::msm)?;
            let from = zkey_mpc::ZkeyVerifyFrom::R1cs {
                r1cs,
                setup_msm: setup.as_ref(),
                trust_ptau: *trust_ptau,
            };
            Ok((verify(from, ptau, zkey), zkey))
        }
        ZkeyVerifyCmd::Init {
            init, ptau, zkey, ..
        } => {
            let from = zkey_mpc::ZkeyVerifyFrom::Init(init);
            Ok((verify(from, ptau, zkey), zkey))
        }
    }
}

/// `zkey bellman contribute` on `C`.
fn bellman_contribute<C: CliCeremony>(
    input: &Path,
    output: &Path,
    entropy: Entropy,
    backend: ContributeBackend,
) -> Result<snarkrs_ceremony::transcript::Digest> {
    let power = || auto::bellman_power::<C>(input);
    let key = auto::step::<C, _>(backend.backend, Step::ZkeyContribute, power, C::key_scale)?;
    let entropy = entropy_or_prompt(entropy.entropy)?;
    bellman::bellman_contribute::<C>(input, output, KeySource::Entropy(&entropy), key.as_ref())
        .with_context(|| format!("contributing to {}", input.display()))
}

/// The `--check random` tip after an exact r1cs check whose composing of A, B1 and B2 took
/// over twice its H check. The random check swaps that composing for three MSMs over the
/// domain, which cost a little under twice the H check (2.0 to 2.2 s against 1.1 to 1.4 at
/// 2^19 on a c7i), so past twice it is the faster one. With +-1 coefficients composing is
/// cheap and the random check the slower: a 2^19 circuit of them verifies in 3.9 s exact,
/// 5.6 random, one of general coefficients in 21.7 exact, 13.5 random.
fn random_check_hint(
    check: zkey_mpc::Check,
    phases: &[(&'static str, std::time::Duration)],
) -> Option<String> {
    let secs = |names: &[&str]| -> f64 {
        phases
            .iter()
            .filter(|(n, _)| names.contains(n))
            .map(|(_, t)| t.as_secs_f64())
            .sum()
    };
    let compose = secs(&[setup::laps::A, setup::laps::B1, setup::laps::B2]);
    let h = secs(&[setup::laps::H_CHECK]);
    (check == zkey_mpc::Check::Exact && h > 0.0 && compose > 2.0 * h).then(|| {
        format!(
            "composing A, B1 and B2 took {compose:.1} s; --check random holds one random \
             linear combination of each instead, usually faster here, and passes a wrong key \
             with probability under 2^-126"
        )
    })
}

/// snarkjs starts its verdicts with a capital; snarkrs-ceremony's errors do not.
fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tip follows composing's share of an exact r1cs check, not the circuit's size.
    #[test]
    fn random_check_hint_only_when_composing_dominates() {
        use std::time::Duration;
        let s = Duration::from_secs_f64;
        let general = [
            ("A", s(3.0)),
            ("B1", s(3.0)),
            ("B2", s(2.5)),
            ("H check", s(1.4)),
        ];
        let unit = [
            ("A", s(0.1)),
            ("B1", s(0.1)),
            ("B2", s(0.1)),
            ("H check", s(1.4)),
        ];
        let tip = random_check_hint(zkey_mpc::Check::Exact, &general).unwrap();
        assert!(
            tip.contains("8.5 s") && tip.contains("--check random"),
            "{tip}"
        );
        assert!(random_check_hint(zkey_mpc::Check::Exact, &unit).is_none());
        assert!(random_check_hint(zkey_mpc::Check::Random, &general).is_none());
        // The init form has no composing and its H check alone.
        assert!(random_check_hint(zkey_mpc::Check::Exact, &[("H check", s(1.4))]).is_none());
    }

    /// A plonk or fflonk key's section 10 is not a groth16 one, so the verifier exports'
    /// phase-2 check names the protocol rather than reading it as broken contributions.
    #[test]
    fn phase2_kinds_refuses_another_protocol() {
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/fixtures/multiplier");
        let mut key = std::fs::read(tiny.join("circuit.zkey")).unwrap();
        // Section 1 comes first: its id at 12, its size at 16, its one u32 at 24.
        assert_eq!(key[12..16], 1u32.to_le_bytes());
        assert!(phase2_kinds::<Bn254>(&tiny.join("circuit.zkey")).is_ok());
        key[24..28].copy_from_slice(&2u32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("snarkrs-plonk-{}.zkey", std::process::id()));
        std::fs::write(&path, key).unwrap();
        let e = phase2_kinds::<Bn254>(&path).unwrap_err().to_string();
        std::fs::remove_file(&path).unwrap();
        assert!(e.contains("protocol"), "{e}");
    }
}
