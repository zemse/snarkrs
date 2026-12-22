//! `trace`: a deterministic execution trace, to diff two machines.

use std::path::Path;

use anyhow::{Context, Result};
use snarkrs_cli::curve::CliCurve;
use snarkrs_cli::{publish, BackendKind, Key};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::{probe, wtns::WitnessOf};
use snarkrs_groth16::{prove::prove_trace, StageTimings};

use super::curve_or_bn254;

/// `trace` on the zkey's curve.
pub(crate) fn run(
    zkey: &Path,
    witness: &Path,
    backend: BackendKind,
    out: Option<&Path>,
) -> Result<u8> {
    match curve_or_bn254(probe::zkey_curve(zkey)) {
        CurveId::Bn254 => run_trace::<Bn254>(zkey, witness, backend, out),
        CurveId::Bls12_381 => run_trace::<Bls12_381>(zkey, witness, backend, out),
    }
    .map(|()| 0)
}

/// Prints what two machines must agree on, given the same zkey and witness.
///
/// No `--self-verify` and no `--proof`: this is not a way to obtain a proof. The blinders are
/// fixed constants, so the proof it computes is one nobody may publish, and the only reason
/// stage 11 runs at all is that a difference which first shows up in the assembled points and
/// not in any MSM would say the fault is in `assemble` rather than on the device.
fn run_trace<C: CliCurve>(
    zkey: &std::path::Path,
    witness: &std::path::Path,
    backend: BackendKind,
    out: Option<&std::path::Path>,
) -> Result<()> {
    // The circuit `groth16 prove` would build, so through the one-pass load where the
    // backend has one.
    let one_pass = snarkrs_cli::one_pass_of::<C>(Some(backend), false, false)?;
    let context = || format!("loading {}", zkey.display());
    let circuit =
        match snarkrs_cli::load_key(zkey, one_pass.as_deref(), false, false, false, &context)? {
            Key::Prepared(circuit) => circuit,
            Key::Loaded(pk) => C::backend(backend, false)?.prepare(*pk)?,
        };
    let w = WitnessOf::<C>::load(witness)
        .with_context(|| format!("loading {}", witness.display()))?
        .0;
    let mut t = StageTimings::default();
    let trace = prove_trace(circuit.as_ref(), &w, &mut t)?;

    match out {
        Some(path) => {
            publish::publish(path, trace.to_text().as_bytes())?;
            eprintln!("wrote {}", path.display());
        }
        None => print!("{}", trace.to_text()),
    }
    Ok(())
}
