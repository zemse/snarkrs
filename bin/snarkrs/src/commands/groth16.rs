//! `groth16`: setup, prove, fullprove and verify.

use std::path::{Path, PathBuf};

use crate::auto::{self, Step};
use crate::curve::{CliCeremony, CliCurve};
use crate::{json, log, progress, ProveBackend};
use anyhow::{Context, Result};
use clap::Subcommand;
use snarkrs_ceremony::{setup, spill::Spill, CeremonyError};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::{probe, Strictness, VerifyingKey};
use snarkrs_groth16::verify::{verify, VerifyError};

use super::prove::{run_fullprove, run_prove, WitnessFrom};
use super::{curve_or_bn254, CeremonyBackend, Native};

/// `groth16 prove`'s options of ours, which `fullprove` takes too.
#[derive(clap::Args)]
pub(crate) struct ProveOpts {
    /// Where to prove. `auto` takes the backend `snarkrs speed` measured as the faster on
    /// this machine for a circuit of this size. Without that, or with --constant-work, it
    /// goes by fixed rules: the CPU for a circuit too small to repay a GPU, else Metal or
    /// CUDA, whichever this binary has. -v says which and why.
    #[arg(long, value_enum, default_value_t = ProveBackend::Cpu)]
    pub(crate) backend: ProveBackend,
    /// Print the per-stage split of the proving time.
    #[arg(long)]
    pub(crate) stage_timings: bool,
    /// Verify the proof before writing it, and fail rather than emit one that does not
    /// verify. On by default; the cost is under 3% of a proof. Off, a key from someone
    /// else can read the witness out of a proof that fails it, so keep it on for any key
    /// `zkey verify` has not checked.
    #[arg(long, value_name = "BOOL", default_value_t = true, action = clap::ArgAction::Set)]
    pub(crate) self_verify: bool,
    /// The circuit's verification_key.json, from a source independent of the zkey.
    /// Checked against the zkey's public-input count before proving, and the proof is
    /// verified against it before anything is written.
    #[arg(long, value_name = "FILE")]
    pub(crate) vkey: Option<PathBuf>,
    /// When a GPU proof fails its self-verify or the device faults, prove once more on
    /// the same backend and then on the CPU, reporting each failure. A logic bug fails
    /// the same way every time; a transient accelerator fault does not. A GPU with too
    /// little free memory for the proof goes to the CPU at once. No effect with
    /// --self-verify false or --backend cpu.
    #[arg(long, value_name = "BOOL", default_value_t = true, action = clap::ArgAction::Set)]
    pub(crate) fallback: bool,
    /// Fix scalar-dependent MSM sizing and disable zero/one fast paths. cpu, metal,
    /// wgpu and cuda backends on BN254 and BLS12-381. Slower by a circuit-dependent
    /// amount; this is not a constant-time guarantee.
    #[arg(long)]
    pub(crate) constant_work: bool,
    /// Size of the rayon pool to prove on. Default: RAYON_NUM_THREADS, else the
    /// machine's logical cores.
    #[arg(long, value_name = "N")]
    pub(crate) threads: Option<usize>,
    /// Check every query point of the zkey in the prime-order subgroup as it loads, not
    /// only on the curve. Without it a bad point is still caught, as a proof the self-verify
    /// refuses. About 70 us a point over the pool: on js_16x16_d32 it adds about 5 s to a
    /// BLS12-381 proof, whose G1 and G2 points are otherwise only checked on the curve,
    /// and about 3 s to a BN254 one, whose G2 points are.
    #[arg(long)]
    pub(crate) subgroup_check: bool,
}

#[derive(Subcommand)]
pub(crate) enum Groth16Cmd {
    /// Phase 2 setup: circuit + prepared powers of tau -> an initial zkey.
    ///
    /// The key this writes has delta = 1 and is not safe to prove with. It is the input to
    /// `zkey contribute`, which is what gives it a delta nobody knows.
    ///
    /// Term lists that would not fit in free RAM go through a scratch file beside the zkey
    /// instead, with the same bytes out: G16_CEREMONY_MEM=auto|off|<MiB> sets the limit,
    /// G16_CEREMONY_SPILL_DIR the directory.
    Setup {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// A ptau prepared for phase 2, of at least the circuit's power.
        #[arg(default_value = "powersoftau.ptau")]
        ptau: PathBuf,
        /// Where the initial zkey goes.
        #[arg(default_value = "circuit_0000.zkey")]
        out: PathBuf,
        #[command(flatten)]
        backend: CeremonyBackend,
        /// Refuse a circuit with circom's custom gates (r1cs sections 4 and 5), which is
        /// set up with a warning otherwise, as snarkjs sets it up: a Groth16 key cannot hold
        /// them, so every relation they hold is left unconstrained.
        #[arg(long)]
        strict: bool,
        /// Skip checking that every ptau point the key is built from is on the curve and
        /// in the order-r subgroup, for a ptau a run without this flag has already
        /// accepted. The check stops a malformed or malicious ptau from making a key whose
        /// proofs can be unsound, and it reads every point a second time: anon-aadhaar's
        /// (2^21) CPU setup on an M2 Max is 2.3 s checked and 1.2 s trusted, and the saving
        /// grows with the circuit, so trusting a ptau you have checked makes every later run
        /// on it faster. A bad ptau trusted this way gives a bad key and no error.
        #[arg(long)]
        trust_ptau: bool,
    },
    /// Prove a witness: zkey + witness -> proof.json and public.json.
    Prove {
        /// The proving key.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// The witness, from `wtns calculate`.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        /// Where the proof goes.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
        /// Where the public signals go.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        #[command(flatten)]
        opts: ProveOpts,
        /// snarkjs' `-protocol`, which its groth16 prove accepts and never reads.
        #[arg(long, hide = true, require_equals = true, num_args = 0..=1)]
        protocol: Option<String>,
    },
    /// Compute the witness and prove it: input.json -> proof.json and public.json.
    ///
    /// The generator is circom's circuit.wasm or, with --native, the native binary
    /// `circom --c` builds, told apart by content. With the wasm the witness never touches
    /// the disk.
    Fullprove {
        /// The circuit's input signals.
        #[arg(default_value = "input.json")]
        input: PathBuf,
        /// The witness generator: circom's wasm or native binary.
        // snarkjs' usage line says circuit_final.wasm; the code it runs defaults to
        // circuit.wasm, and so does this.
        #[arg(default_value = "circuit.wasm")]
        wasm: PathBuf,
        /// The proving key.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the proof goes.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
        /// Where the public signals go.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        #[command(flatten)]
        opts: ProveOpts,
        #[command(flatten)]
        native: Native,
    },
    /// Verify a proof against snarkjs' verification_key.json.
    Verify {
        /// The verification key, from `zkey export verificationkey`.
        #[arg(default_value = "verification_key.json")]
        vkey: PathBuf,
        /// The public signals.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        /// The proof.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
        /// Refuse a field string in public.json or proof.json that snarkjs reads but never
        /// writes, a leading zero, which is taken with a warning otherwise.
        #[arg(long)]
        strict: bool,
    },
}

pub(crate) fn run(cmd: Groth16Cmd) -> Result<u8> {
    match cmd {
        Groth16Cmd::Setup {
            r1cs,
            ptau,
            out,
            backend,
            strict,
            trust_ptau,
        } => {
            // The r1cs names the curve; a ptau on the other one is refused by name when the
            // setup opens it.
            let options = setup::SetupOptions {
                trust_ptau,
                spill: Spill::from_env(),
                log: log::sink(),
                custom_gates: if strict {
                    setup::CustomGates::Refuse
                } else {
                    setup::CustomGates::Warn
                },
                ..setup::SetupOptions::default()
            };
            match curve_or_bn254(probe::r1cs_curve(&r1cs)) {
                CurveId::Bn254 => groth16_setup::<Bn254>(&r1cs, &ptau, &out, backend, &options),
                CurveId::Bls12_381 => {
                    groth16_setup::<Bls12_381>(&r1cs, &ptau, &out, backend, &options)
                }
            }
        }
        Groth16Cmd::Prove {
            zkey,
            witness,
            proof,
            public,
            opts,
            protocol: _,
        } => match curve_or_bn254(probe::zkey_curve(&zkey)) {
            CurveId::Bn254 => {
                run_prove::<Bn254>(&zkey, WitnessFrom::File(&witness), &proof, &public, &opts)
            }
            CurveId::Bls12_381 => {
                run_prove::<Bls12_381>(&zkey, WitnessFrom::File(&witness), &proof, &public, &opts)
            }
        }
        .map(|()| 0),
        Groth16Cmd::Fullprove {
            input,
            wasm,
            zkey,
            proof,
            public,
            opts,
            native,
        } => match curve_or_bn254(probe::zkey_curve(&zkey)) {
            CurveId::Bn254 => {
                run_fullprove::<Bn254>(&input, &wasm, &native, &zkey, &proof, &public, &opts)
            }
            CurveId::Bls12_381 => {
                run_fullprove::<Bls12_381>(&input, &wasm, &native, &zkey, &proof, &public, &opts)
            }
        },
        Groth16Cmd::Verify {
            vkey,
            public,
            proof,
            strict,
        } => run_verify(&vkey, &public, &proof, strictness(strict)),
    }
}

/// `groth16 setup` on `C`. The r1cs names the curve; a ptau on the other one is refused by
/// name when the setup opens it.
fn groth16_setup<C: CliCeremony>(
    r1cs: &Path,
    ptau: &Path,
    out: &Path,
    backend: CeremonyBackend,
    options: &setup::SetupOptions,
) -> Result<u8> {
    let power = || auto::r1cs_power::<C>(r1cs);
    let msm = auto::step::<C, _>(backend.backend, Step::Setup, power, C::msm)?;
    let report = match progress::watch(|progress| {
        let options = setup::SetupOptions {
            progress,
            ..options.clone()
        };
        setup::setup::<C>(r1cs, ptau, out, msm.as_ref(), &options)
    }) {
        Err(CeremonyError::CustomGates(r1cs)) => anyhow::bail!(
            "{} has custom gates (r1cs sections 4 and 5), which a Groth16 key cannot hold, and \
             --strict refuses it: every relation they hold would be left unconstrained",
            r1cs.display()
        ),
        report => report.with_context(|| format!("setting up {}", r1cs.display()))?,
    };
    log::debug(format!(
        "constraints {}, vars {}, public {}, domain size {} (2^{}), coefficients {}",
        report.n_constraints,
        report.n_vars,
        report.n_public,
        report.domain_size,
        report.cir_power,
        report.n_coefs
    ));
    let phases: Vec<String> = report
        .phases
        .iter()
        .map(|(name, t)| format!("{name} {:.1} s", t.as_secs_f64()))
        .collect();
    log::debug(format!("stages: {}", phases.join(", ")));
    log::info(log::format_hash(&report.cs_hash, "Circuit hash: "));
    log::debug(format!("wrote {}", out.display()));
    Ok(0)
}

/// `--strict` as the readers take it.
fn strictness(strict: bool) -> Strictness {
    if strict {
        Strictness::Strict
    } else {
        Strictness::Compatible
    }
}

/// `groth16 verify`: the verdict on an INFO or ERROR line and in the exit code, worded as
/// `groth16_verify.js` words it. A file that cannot be read is an error, not a verdict.
fn run_verify(vkey: &Path, public: &Path, proof: &Path, strictness: Strictness) -> Result<u8> {
    // The vkey's `curve`, as snarkjs' `getCurveFromName(vk_verifier.curve)` picks it. A
    // vkey that cannot be read or names no curve is the BN254 reader's to report.
    let curve = std::fs::read_to_string(vkey)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .and_then(|v| probe::json_curve(&v));
    match curve {
        Some(CurveId::Bls12_381) => run_verify_on::<Bls12_381>(vkey, public, proof, strictness),
        _ => run_verify_on::<Bn254>(vkey, public, proof, strictness),
    }
}

fn run_verify_on<C: CliCurve>(
    vkey: &Path,
    public: &Path,
    proof: &Path,
    strictness: Strictness,
) -> Result<u8> {
    let vk = VerifyingKey::<C>::from_json(vkey)
        .with_context(|| format!("loading {}", vkey.display()))?;
    let public = json::read_public_with::<C::ScalarField>(public, strictness)?;
    let proof = json::read_proof_with::<C>(proof, strictness)?;
    match verify(&vk, &public, &proof) {
        Ok(()) => {
            log::info("OK!");
            Ok(0)
        }
        Err(VerifyError::PairingFailed) => {
            log::error("Invalid proof");
            Ok(1)
        }
        Err(VerifyError::InvalidProof(what)) => {
            log::error("Proof commitments are not valid.");
            log::debug(format!("proof element {what}"));
            Ok(1)
        }
        Err(e) => {
            log::error(format!("Invalid proof: {e}"));
            Ok(1)
        }
    }
}
