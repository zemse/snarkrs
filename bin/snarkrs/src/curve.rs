//! What `groth16 prove` needs to know per curve: which backends exist on it, what `auto`
//! picks, and where a native witness binary's output goes.
//!
//! BN254 has every engine. BLS12-381 proves on its own tuned CPU backend ([`BlsCpuBackend`])
//! and on `snarkrs_wgpu::bls12_381` (`--backend wgpu`); `auto` stays on the CPU. An explicit
//! `--backend` it has no engine for is an error rather than a quiet fall back to the CPU: a
//! benchmark that silently measures another backend is worse than no number.

use std::path::Path;

use anyhow::Result;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::ProvingKeyOf;
use snarkrs_groth16::{bls_cpu::BlsCpuBackend, Backend, Groth16Curve};
use snarkrs_witness::WitnessError;

use crate::{auto, log, BackendKind};

/// A curve the CLI proves on.
pub trait CliCurve: Groth16Curve {
    /// The backend `--backend <kind>` names, with `--constant-work`'s scheduling when
    /// `constant_work`, or why there is none.
    fn backend(kind: BackendKind, constant_work: bool) -> Result<Box<dyn Backend<Self>>>;

    /// The backend `--backend auto` picks for this key and witness on a pool of `threads`.
    fn auto(
        pk: &ProvingKeyOf<Self>,
        witness: &[Self::ScalarField],
        constant_work: bool,
        threads: usize,
    ) -> Result<Box<dyn Backend<Self>>>;

    /// The witness circom's native binary computes for `input`.
    fn native_witness(bin: &Path, input: &Path) -> Result<Vec<Self::ScalarField>, WitnessError>;
}

impl CliCurve for Bn254 {
    fn backend(kind: BackendKind, constant_work: bool) -> Result<Box<dyn Backend>> {
        match constant_work {
            true => crate::make_constant_work_backend(kind),
            false => crate::make_backend(kind),
        }
    }

    fn auto(
        pk: &ProvingKeyOf<Bn254>,
        witness: &[snarkrs_field::Fr],
        constant_work: bool,
        threads: usize,
    ) -> Result<Box<dyn Backend>> {
        let work = auto::Workload::of(pk, witness, constant_work);
        Ok(auto::make(&work, auto::Residency::OneShot, threads)?.1)
    }

    fn native_witness(bin: &Path, input: &Path) -> Result<Vec<snarkrs_field::Fr>, WitnessError> {
        snarkrs_witness::native::calculate(bin, input, None)
    }
}

impl CliCurve for Bls12_381 {
    fn backend(kind: BackendKind, constant_work: bool) -> Result<Box<dyn Backend<Self>>> {
        match kind {
            BackendKind::Cpu if constant_work => anyhow::bail!(
                "--constant-work is not yet supported on bls12381: its CPU backend skips zero \
                 witness values and zero digits"
            ),
            BackendKind::Cpu => Ok(Box::new(BlsCpuBackend::new())),
            BackendKind::Wgpu if constant_work => anyhow::bail!(
                "--constant-work is not yet supported on bls12381: its wgpu backend skips zero \
                 scalars and zero digits"
            ),
            BackendKind::Wgpu => bls_wgpu_backend(),
            other => anyhow::bail!(
                "backend `{}` is unavailable on {}: it has no {} engine yet. Use \
                 `--backend cpu` or `--backend auto`.",
                other.as_str(),
                CurveId::Bls12_381.snarkjs_name(),
                CurveId::Bls12_381
            ),
        }
    }

    fn auto(
        _: &ProvingKeyOf<Self>,
        _: &[Self::ScalarField],
        constant_work: bool,
        _: usize,
    ) -> Result<Box<dyn Backend<Self>>> {
        log::debug("backend auto: cpu (BLS12-381 proves on the cpu only)");
        Self::backend(BackendKind::Cpu, constant_work)
    }

    fn native_witness(_: &Path, _: &Path) -> Result<Vec<Self::ScalarField>, WitnessError> {
        Err(WitnessError::Unsupported(
            "a native witness binary is not yet supported on bls12381: snarkrs runs \
             circom's wasm for it. Pass the circuit.wasm instead"
                .into(),
        ))
    }
}

#[cfg(feature = "wgpu")]
fn bls_wgpu_backend() -> Result<Box<dyn Backend<Bls12_381>>> {
    Ok(Box::new(
        snarkrs_wgpu::bls12_381::BlsWgpuProver::new()
            .map_err(|e| anyhow::anyhow!("backend `wgpu` is unavailable: {e}"))?,
    ))
}

#[cfg(not(feature = "wgpu"))]
fn bls_wgpu_backend() -> Result<Box<dyn Backend<Bls12_381>>> {
    anyhow::bail!(
        "backend `wgpu` is unavailable: this binary was built WITHOUT the `wgpu` feature. \
         Rebuild with `cargo build --release --features wgpu`."
    )
}
