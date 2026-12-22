//! `wtns`: compute, debug, check and export witnesses.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Subcommand;
use snarkrs_ceremony::wtns_check;
use snarkrs_cli::curve::CliCurve;
use snarkrs_cli::{cli, log, publish};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::{export_json, probe};
#[cfg(feature = "witness-wasm")]
use snarkrs_witness::Input;
use snarkrs_witness::{native, WitnessError};

use super::{curve_or_bn254, CliLog, Native, WitnessTimeout};

#[derive(Subcommand)]
pub(crate) enum WtnsCmd {
    /// Compute the witness for an input, byte for byte the file snarkjs writes.
    ///
    /// The generator is circom's circuit.wasm or, with --native, the native binary
    /// `circom --c` builds (with its .dat beside it), told apart by content and not by name.
    Calculate {
        /// The witness generator: circom's wasm or native binary.
        #[arg(default_value = "circuit.wasm")]
        wasm: PathBuf,
        /// The circuit's input signals.
        #[arg(default_value = "input.json")]
        input: PathBuf,
        /// Where the witness goes.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        #[command(flatten)]
        native: Native,
    },
    /// Compute the witness with the module's own sanity checks on. Wasm only.
    Debug {
        /// circom's wasm witness generator.
        #[arg(default_value = "circuit.wasm")]
        wasm: PathBuf,
        /// The circuit's input signals.
        #[arg(default_value = "input.json")]
        input: PathBuf,
        /// Where the witness goes.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        /// Defaults to the wasm's name with its extension changed to `.sym`.
        sym: Option<PathBuf>,
        /// Log every signal read. circom 2 modules have no hook for it, so, as in snarkjs,
        /// this prints nothing for them.
        #[arg(short, long)]
        get: bool,
        /// Log every signal write. As `--get`.
        #[arg(short, long)]
        set: bool,
        /// Log every component start and finish. As `--get`.
        #[arg(short, long)]
        trigger: bool,
        #[command(flatten)]
        timeout: WitnessTimeout,
    },
    /// Export the witness as JSON.
    Export {
        #[command(subcommand)]
        cmd: WtnsExportCmd,
    },
    /// Check that a witness satisfies every constraint of the circuit.
    ///
    /// Exit 1 names the first constraint it fails.
    Check {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// The witness to check.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
    },
}

#[derive(Subcommand)]
pub(crate) enum WtnsExportCmd {
    /// Write the witness as a JSON array of decimal strings, byte for byte snarkjs'.
    ///
    /// A new file is readable by its owner alone, as the witness is.
    Json {
        /// The witness to export.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        /// Where the JSON goes.
        #[arg(default_value = "witness.json")]
        out: PathBuf,
    },
}

/// A witness that could not be computed is an error line and exit 1. The message is
/// snarkjs', with its JavaScript class in front unless that is the plain `Error`.
pub(crate) fn witness_failed(e: &WitnessError) -> u8 {
    match e.js_name() {
        "Error" => log::error(e),
        _ => log::error(e.snarkjs_line()),
    }
    1
}

/// The witness for `input`, in memory, from either kind of generator; a native one only
/// with `--native`.
pub(crate) fn generate_witness<C: CliCurve>(
    generator: &Path,
    native: &Native,
    input: &Path,
) -> Result<Vec<C::ScalarField>, WitnessError> {
    // snarkjs reads the input before it opens the wasm, so a missing input is reported
    // first.
    let text = snarkrs_witness::read_file(input)?;
    match detect(generator, native)? {
        native::Kind::Wasm => wasm_witness(
            &calculator(generator, native.timeout.limit())?,
            &text,
            false,
        ),
        native::Kind::Native => C::native_witness(generator, input),
    }
}

/// The generator's kind, a native binary only with `--native` and never under
/// `--witness-timeout`, which only the wasm calculator can keep.
fn detect(generator: &Path, native: &Native) -> Result<native::Kind, WitnessError> {
    let kind = native::detect(generator, native.native)?;
    if kind == native::Kind::Native && native.timeout.witness_timeout.is_some() {
        return Err(WitnessError::Unsupported(format!(
            "--witness-timeout stops the wasm witness calculator, and {} is a native binary, \
             which it cannot stop. Drop the flag to run it without a limit",
            generator.display()
        )));
    }
    Ok(kind)
}

#[cfg(feature = "witness-wasm")]
fn calculator(
    wasm: &Path,
    limit: Option<std::time::Duration>,
) -> Result<snarkrs_witness::WitnessCalculator, WitnessError> {
    snarkrs_witness::WitnessCalculator::from_file_with_time_limit(wasm, limit)
}

/// The field `calc` computes in: a circuit compiled with circom's `-p bls12381` is
/// BLS12-381's, and anything else is left to the BN254 calculator, which names a prime it
/// does not know.
#[cfg(feature = "witness-wasm")]
fn wasm_curve(calc: &snarkrs_witness::WitnessCalculator) -> Result<CurveId, WitnessError> {
    Ok(calc.curve()?.unwrap_or(CurveId::Bn254))
}

#[cfg(feature = "witness-wasm")]
fn wasm_witness<F: snarkrs_field::PrimeField>(
    calc: &snarkrs_witness::WitnessCalculator,
    input: &[u8],
    sanity_check: bool,
) -> Result<Vec<F>, WitnessError> {
    let input = Input::from_json_str(&String::from_utf8_lossy(input))?;
    match sanity_check {
        true => calc.calculate_sanity_checked_of(&input),
        false => calc.calculate_of(&input),
    }
}

/// Stands in for the calculator in a build without wasmtime, so every caller fails here.
#[cfg(not(feature = "witness-wasm"))]
pub(crate) enum NoCalculator {}

#[cfg(not(feature = "witness-wasm"))]
fn calculator(wasm: &Path, _: Option<std::time::Duration>) -> Result<NoCalculator, WitnessError> {
    Err(WitnessError::Unsupported(format!(
        "{} is a wasm witness calculator, and this snarkrs was built without the \
         `witness-wasm` feature. Pass the native binary circom --c builds, or rebuild with \
         `cargo build --release --features witness-wasm`.",
        wasm.display()
    )))
}

#[cfg(not(feature = "witness-wasm"))]
fn wasm_curve(calc: &NoCalculator) -> Result<CurveId, WitnessError> {
    match *calc {}
}

#[cfg(not(feature = "witness-wasm"))]
fn wasm_witness<F>(calc: &NoCalculator, _: &[u8], _: bool) -> Result<Vec<F>, WitnessError> {
    match *calc {}
}

/// The wasm's witness for `input`, in its own curve's field, written to `out` and zeroed.
fn wasm_witness_to_file(
    wasm: &Path,
    limit: Option<std::time::Duration>,
    input: &[u8],
    sanity_check: bool,
    out: &Path,
) -> Result<(), WitnessError> {
    let calc = calculator(wasm, limit)?;
    match wasm_curve(&calc)? {
        CurveId::Bn254 => write_witness::<Bn254>(&calc, input, sanity_check, out),
        CurveId::Bls12_381 => write_witness::<Bls12_381>(&calc, input, sanity_check, out),
    }
}

#[cfg(feature = "witness-wasm")]
type Calculator = snarkrs_witness::WitnessCalculator;

#[cfg(not(feature = "witness-wasm"))]
type Calculator = NoCalculator;

fn write_witness<C: CliCurve>(
    calc: &Calculator,
    input: &[u8],
    sanity_check: bool,
    out: &Path,
) -> Result<(), WitnessError> {
    let mut w: Vec<C::ScalarField> = wasm_witness(calc, input, sanity_check)?;
    let r = snarkrs_witness::write_wtns_of(out, &w);
    snarkrs_groth16::scrub(&mut w);
    r
}

pub(crate) fn run(cmd: WtnsCmd) -> Result<u8> {
    match cmd {
        WtnsCmd::Calculate {
            wasm,
            input,
            witness,
            native,
        } => {
            let done =
                snarkrs_witness::read_file(&input).and_then(|text| match detect(&wasm, &native)? {
                    native::Kind::Wasm => {
                        let limit = native.timeout.limit();
                        wasm_witness_to_file(&wasm, limit, &text, false, &witness)
                    }
                    native::Kind::Native => native::calculate_to_file(&wasm, &input, &witness),
                });
            if let Err(e) = done {
                return Ok(witness_failed(&e));
            }
            log::debug(format!("wrote {}", witness.display()));
            log::tip_witness();
        }
        WtnsCmd::Debug {
            wasm,
            input,
            witness,
            sym,
            get: _,
            set: _,
            trigger: _,
            timeout,
        } => {
            let sym = sym.unwrap_or_else(|| cli::change_ext(&wasm.to_string_lossy(), "sym").into());
            let done = snarkrs_witness::read_file(&input).and_then(|text| {
                if native::detect(&wasm, true)? == native::Kind::Native {
                    return Err(WitnessError::Unsupported(format!(
                        "wtns debug runs the wasm witness calculator only, and {} is a native \
                         binary. Use wtns calculate with it, or pass circuit.wasm",
                        wasm.display()
                    )));
                }
                // snarkjs loads the symbols whatever the flags, so a missing .sym fails here
                // too. A circom 2 module calls none of the hooks that would print them.
                snarkrs_witness::read_file(&sym)?;
                wasm_witness_to_file(&wasm, timeout.limit(), &text, true, &witness)
            });
            if let Err(e) = done {
                return Ok(witness_failed(&e));
            }
            log::debug(format!("wrote {}", witness.display()));
        }
        WtnsCmd::Export {
            cmd: WtnsExportCmd::Json { witness, out },
        } => {
            publish::publish_private_with(&out, |file| {
                export_json::wtns_export_json(&witness, file).map_err(Into::into)
            })
            .with_context(|| format!("exporting from {}", witness.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        WtnsCmd::Check { r1cs, witness } => {
            // The r1cs names the curve; a witness on the other one is snarkjs' own refusal.
            let ok = match curve_or_bn254(probe::r1cs_curve(&r1cs)) {
                CurveId::Bn254 => {
                    wtns_check::wtns_check_of::<Bn254, _>(&r1cs, &witness, &mut CliLog)
                }
                CurveId::Bls12_381 => {
                    wtns_check::wtns_check_of::<Bls12_381, _>(&r1cs, &witness, &mut CliLog)
                }
            }
            .with_context(|| {
                format!("checking {} against {}", witness.display(), r1cs.display())
            })?;
            return Ok(u8::from(!ok));
        }
    }
    Ok(0)
}
