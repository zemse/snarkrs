//! What `groth16 prove` needs to know per curve: which backends exist on it, what `auto`
//! picks, and where a native witness binary's output goes.
//!
//! BN254 has every engine. BLS12-381 proves on its own tuned CPU backend ([`BlsCpuBackend`])
//! and on `snarkrs_wgpu::bls12_381` (`--backend wgpu`), with the `cuda` feature on its own
//! CUDA backend (`snarkrs_cuda::bls12_381::BlsCudaBackend`, `--backend cuda`), and, on macOS
//! with the `metal` feature, on its own Metal backend
//! (`snarkrs_metal::bls12_381::BlsMetalBackend`), which `auto` picks from the crossover up. An explicit `--backend` it has no engine for is an
//! error rather than a quiet fall back to the CPU: a benchmark that silently measures
//! another backend is worse than no number.

use std::path::Path;

use anyhow::Result;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;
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
            BackendKind::Metal if constant_work => anyhow::bail!(
                "--constant-work is not yet supported on bls12381: its Metal backend skips \
                 zero and one witness values"
            ),
            BackendKind::Metal => bls_metal_backend(),
            BackendKind::Cuda if constant_work => anyhow::bail!(
                "--constant-work is not yet supported on bls12381: its CUDA backend skips \
                 zero and one witness values"
            ),
            BackendKind::Cuda => bls_cuda_backend(),
        }
    }

    /// Metal where it is built and the key's domain is at least [`BLS_METAL_AUTO_MIN_DOMAIN`],
    /// the CPU otherwise, and under `--constant-work`, which only the CPU has.
    fn auto(
        pk: &ProvingKeyOf<Self>,
        _: &[Self::ScalarField],
        constant_work: bool,
        _: usize,
    ) -> Result<Box<dyn Backend<Self>>> {
        if !constant_work && pk.domain_size >= BLS_METAL_AUTO_MIN_DOMAIN {
            match bls_metal_backend() {
                Ok(b) => {
                    log::debug("backend auto: metal (BLS12-381, domain at or above 2^15)");
                    return Ok(b);
                }
                Err(e) => log::debug(format!("backend auto: cpu ({e})")),
            }
        } else {
            log::debug("backend auto: cpu (BLS12-381, domain below 2^15)");
        }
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

#[cfg(feature = "cuda")]
fn bls_cuda_backend() -> Result<Box<dyn Backend<Bls12_381>>> {
    Ok(Box::new(
        snarkrs_cuda::bls12_381::BlsCudaBackend::new()
            .map_err(|e| crate::unavailable(BackendKind::Cuda, e))?,
    ))
}

#[cfg(not(feature = "cuda"))]
fn bls_cuda_backend() -> Result<Box<dyn Backend<Bls12_381>>> {
    Err(crate::not_built(BackendKind::Cuda))
}

/// The smallest domain `auto` gives BLS12-381's Metal backend. Measured cold-process on the
/// M2 Max (one `snarkrs groth16 prove` a proof, the kernels in the OS's shader cache, 6
/// interleaved rounds of 3, medians): js_2x2_d16 (2^14) 104 ms Metal against 102 CPU, a
/// tie that stays on the CPU; js_8x8_d32 (2^17) 185 against 458; js_16x16_d32 (2^18) 282
/// against 807.
pub const BLS_METAL_AUTO_MIN_DOMAIN: usize = 1 << 15;

#[cfg(all(feature = "metal", target_os = "macos"))]
fn bls_metal_backend() -> Result<Box<dyn Backend<Bls12_381>>> {
    Ok(Box::new(
        snarkrs_metal::bls12_381::BlsMetalBackend::new()
            .map_err(|e| crate::unavailable(BackendKind::Metal, e))?,
    ))
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn bls_metal_backend() -> Result<Box<dyn Backend<Bls12_381>>> {
    Err(crate::no_metal())
}
