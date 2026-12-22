//! `r1cs`: what a circuit holds, for a person to read.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Subcommand;
use snarkrs_ceremony::{r1cs::R1csOf, r1cs_export, sym::Syms, CeremonyCurve};
use snarkrs_cli::{cli, log, publish};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::probe;

use super::{curve_or_bn254, CliLog};

#[derive(Subcommand)]
pub(crate) enum R1csCmd {
    /// Print the curve and the counts of wires, constraints, inputs, labels and outputs.
    Info {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
    },
    /// Print every constraint as `[ A ] * [ B ] - [ C ] = 0`, with signal names.
    Print {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// Defaults to the r1cs name with its extension changed to `.sym`.
        sym: Option<PathBuf>,
    },
    /// Export the circuit as JSON.
    Export {
        #[command(subcommand)]
        cmd: R1csExportCmd,
    },
}

#[derive(Subcommand)]
pub(crate) enum R1csExportCmd {
    /// Write the circuit as snarkjs' JSON, byte for byte.
    Json {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// Defaults to the r1cs name with its extension changed to `.json`.
        out: Option<PathBuf>,
    },
}

pub(crate) fn run(cmd: R1csCmd) -> Result<u8> {
    let path = match &cmd {
        R1csCmd::Info { r1cs }
        | R1csCmd::Print { r1cs, .. }
        | R1csCmd::Export {
            cmd: R1csExportCmd::Json { r1cs, .. },
        } => r1cs,
    };
    match curve_or_bn254(probe::r1cs_curve(path)) {
        CurveId::Bn254 => run_r1cs_of::<Bn254>(cmd),
        CurveId::Bls12_381 => run_r1cs_of::<Bls12_381>(cmd),
    }
}

/// The r1cs commands on a circuit over `C`'s scalar field.
fn run_r1cs_of<C: CeremonyCurve>(cmd: R1csCmd) -> Result<u8> {
    let open = |path: &Path| {
        R1csOf::<C>::open(path).with_context(|| format!("opening {}", path.display()))
    };
    match cmd {
        R1csCmd::Info { r1cs } => r1cs_export::r1cs_info(&open(&r1cs)?, &mut CliLog)?,
        R1csCmd::Print { r1cs, sym } => {
            let sym = sym.unwrap_or_else(|| cli::change_ext(&r1cs.to_string_lossy(), "sym").into());
            let syms = Syms::load(&sym).with_context(|| format!("loading {}", sym.display()))?;
            r1cs_export::r1cs_print(&open(&r1cs)?, &syms, &mut CliLog)?;
        }
        R1csCmd::Export {
            cmd: R1csExportCmd::Json { r1cs, out },
        } => {
            let out =
                out.unwrap_or_else(|| cli::change_ext(&r1cs.to_string_lossy(), "json").into());
            let circuit = open(&r1cs)?;
            publish::publish_with(&out, |file| {
                r1cs_export::r1cs_export_json(&circuit, file).map_err(Into::into)
            })
            .with_context(|| format!("exporting from {}", r1cs.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
    }
    Ok(0)
}
