//! What `groth16 prove` needs to know per curve: which backends exist on it, what `auto`
//! picks, and where a native witness binary's output goes ([`CliCurve`]); and what a
//! ceremony command's `--backend` builds on it ([`CliCeremony`]).
//!
//! BN254 has every engine. BLS12-381 proves on its own tuned CPU backend
//! ([`CpuBackend<Bls12_381>`]) and on `snarkrs_wgpu::bls12_381` (`--backend wgpu`), with the `cuda` feature on its own
//! CUDA backend (`snarkrs_cuda::bls12_381::BlsCudaBackend`, `--backend cuda`), and, on macOS
//! with the `metal` feature, on its own Metal backend
//! (`snarkrs_metal::bls12_381::BlsMetalBackend`), which `auto` picks from the crossover up. An explicit `--backend` it has no engine for is an
//! error rather than a quiet fall back to the CPU: a benchmark that silently measures
//! another backend is worse than no number.

use std::path::Path;

use anyhow::Result;
use snarkrs_ceremony::CeremonyCurve;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;
use snarkrs_formats::ProvingKey;
use snarkrs_groth16::{cpu::CpuBackend, Backend, Groth16Curve};
use snarkrs_witness::WitnessError;

use crate::{auto, log, BackendKind, CeremonyKind, OnePassLoad};

/// A curve the CLI proves on.
pub trait CliCurve: Groth16Curve {
    /// The backend `--backend <kind>` names, with `--constant-work`'s scheduling when
    /// `constant_work`, or why there is none.
    fn backend(kind: BackendKind, constant_work: bool) -> Result<Box<dyn Backend<Self>>>;

    /// The backend `--backend auto` picks for this key and witness on a pool of `threads`,
    /// and its kind. `residency` is whether the prepared key serves one proof or many.
    fn auto(
        pk: &ProvingKey<Self>,
        witness: &[Self::ScalarField],
        constant_work: bool,
        residency: auto::Residency,
        threads: usize,
    ) -> Result<(BackendKind, Box<dyn Backend<Self>>)>;

    /// The witness circom's native binary computes for `input`.
    fn native_witness(bin: &Path, input: &Path) -> Result<Vec<Self::ScalarField>, WitnessError>;

    /// [`Self::backend`] where `kind` loads a key in one pass ([`OnePassLoad`]); `None`
    /// where it has no such load and the caller loads the key and prepares it.
    fn one_pass(
        kind: BackendKind,
        constant_work: bool,
    ) -> Result<Option<Box<dyn OnePassLoad<Self>>>> {
        let _ = (kind, constant_work);
        Ok(None)
    }
}

impl CliCurve for Bn254 {
    fn backend(kind: BackendKind, constant_work: bool) -> Result<Box<dyn Backend>> {
        match constant_work {
            true => crate::make_constant_work_backend(kind),
            false => crate::make_backend(kind),
        }
    }

    fn auto(
        pk: &ProvingKey<Bn254>,
        witness: &[snarkrs_field::Fr],
        constant_work: bool,
        residency: auto::Residency,
        threads: usize,
    ) -> Result<(BackendKind, Box<dyn Backend>)> {
        auto::make(
            &auto::Workload::of(pk, witness, constant_work),
            residency,
            threads,
        )
    }

    fn native_witness(bin: &Path, input: &Path) -> Result<Vec<snarkrs_field::Fr>, WitnessError> {
        snarkrs_witness::native::calculate::<Bn254>(bin, input, None)
    }

    fn one_pass(kind: BackendKind, constant_work: bool) -> Result<Option<Box<dyn OnePassLoad>>> {
        crate::one_pass_backend(kind, constant_work)
    }
}

impl CliCurve for Bls12_381 {
    fn backend(kind: BackendKind, constant_work: bool) -> Result<Box<dyn Backend<Self>>> {
        match kind {
            BackendKind::Cpu if constant_work => {
                Ok(Box::new(CpuBackend::<Bls12_381>::constant_work()))
            }
            BackendKind::Cpu => Ok(Box::new(CpuBackend::<Bls12_381>::new())),
            BackendKind::Wgpu => bls_wgpu_backend(constant_work),
            BackendKind::Metal => bls_metal_backend(constant_work),
            BackendKind::Cuda => bls_cuda_backend(constant_work),
        }
    }

    /// The first of [`bls_auto_order`]'s backends that opens: Metal, then CUDA, each where
    /// it is built and the proof is past its crossover, then the CPU, which is also all
    /// `--constant-work` gets. The crossovers were measured one proof per process, and a
    /// resident key only moves them further from the CPU, so `residency` is not weighed.
    fn auto(
        pk: &ProvingKey<Self>,
        witness: &[Self::ScalarField],
        constant_work: bool,
        _residency: auto::Residency,
        threads: usize,
    ) -> Result<(BackendKind, Box<dyn Backend<Self>>)> {
        let points = bls_cpu_points(pk.domain_size, witness);
        let order = bls_auto_order(
            pk.domain_size,
            points,
            threads,
            constant_work,
            cfg!(all(feature = "metal", target_os = "macos")),
            cfg!(feature = "cuda"),
        );
        for kind in order {
            let made = match kind {
                BackendKind::Metal => bls_metal_backend(constant_work),
                BackendKind::Cuda => bls_cuda_backend(constant_work),
                _ => break,
            };
            match made {
                Ok(b) => {
                    log::debug(format!(
                        "backend auto: {} (BLS12-381, domain 2^{}, {points} cpu points over \
                         {threads} threads)",
                        kind.as_str(),
                        pk.domain_size.trailing_zeros()
                    ));
                    return Ok((kind, b));
                }
                Err(e) => log::debug(format!("backend auto: not {} ({e})", kind.as_str())),
            }
        }
        log::debug(format!(
            "backend auto: cpu (BLS12-381, domain 2^{}, {points} cpu points over {threads} \
             threads)",
            pk.domain_size.trailing_zeros()
        ));
        Ok((
            BackendKind::Cpu,
            Self::backend(BackendKind::Cpu, constant_work)?,
        ))
    }

    fn native_witness(bin: &Path, input: &Path) -> Result<Vec<Self::ScalarField>, WitnessError> {
        snarkrs_witness::native::calculate::<Bls12_381>(bin, input, None)
    }
}

/// A curve the ceremony commands run on: the engine behind each seam, as `--backend` picks
/// it. `auto` is the CPU on BN254 and Metal, then CUDA, on BLS12-381 (see
/// [`crate::bls_key_backend`]); a named backend is always the one that runs, or the error
/// that says why it cannot.
pub trait CliCeremony: CeremonyCurve {
    /// The batch apply-key behind every contribute and beacon command.
    fn key_scale(kind: CeremonyKind) -> Result<Box<dyn snarkrs_msm::KeyScale<Self>>>;

    /// The group inverse FFT behind `ptau prepare` and `ptau convert`.
    fn group_fft(kind: CeremonyKind) -> Result<Box<Self::GroupFft<'static>>>;

    /// The multiexp behind `setup` and `zkey verify r1cs`'s recompute.
    fn msm(kind: CeremonyKind) -> Result<Box<Self::Msm<'static>>>;
}

impl CliCeremony for Bn254 {
    fn key_scale(kind: CeremonyKind) -> Result<Box<dyn snarkrs_msm::KeyScale>> {
        crate::key_backend(kind.bn254())
    }

    fn group_fft(kind: CeremonyKind) -> Result<Box<dyn snarkrs_msm::GroupFft>> {
        crate::fft_backend(kind.bn254())
    }

    fn msm(kind: CeremonyKind) -> Result<Box<dyn snarkrs_msm::MsmBackend>> {
        crate::msm_backend(kind.bn254())
    }
}

impl CliCeremony for Bls12_381 {
    fn key_scale(kind: CeremonyKind) -> Result<Box<dyn snarkrs_msm::KeyScale<Bls12_381>>> {
        crate::bls_key_backend(kind)
    }

    fn group_fft(kind: CeremonyKind) -> Result<Box<dyn snarkrs_msm::bls12_381::BlsGroupFft>> {
        crate::bls_fft_backend(kind)
    }

    fn msm(kind: CeremonyKind) -> Result<Box<dyn snarkrs_msm::bls12_381::BlsMsmBackend>> {
        crate::bls_msm_backend(kind)
    }
}

/// The BLS12-381 CPU backend's work for one proof in scalar-point products: H's dense
/// domain, and the witness entries other than 0 and 1, which its MSMs cannot skip. BN254's
/// `auto::Workload::cpu_points` on this curve.
pub fn bls_cpu_points(domain_size: usize, witness: &[snarkrs_field::bls12_381::Fr]) -> usize {
    use snarkrs_field::{One, Zero};
    domain_size
        + witness
            .iter()
            .filter(|w| !w.is_zero() && !w.is_one())
            .count()
}

/// What `--backend auto` tries on BLS12-381, in order, before the CPU: Metal from
/// [`BLS_METAL_AUTO_MIN_DOMAIN`] where this binary has it, then CUDA where the CPU's share
/// per thread is above [`BLS_CUDA_AUTO_MIN_POINTS`]. Nothing under `--constant-work`, whose
/// crossovers are unmeasured (every backend has it on this curve). Never wgpu; see
/// [`BLS_CUDA_AUTO_MIN_POINTS`].
pub fn bls_auto_order(
    domain_size: usize,
    cpu_points: usize,
    threads: usize,
    constant_work: bool,
    metal: bool,
    cuda: bool,
) -> Vec<BackendKind> {
    let mut order = Vec::new();
    if constant_work {
        return order;
    }
    if metal && domain_size >= BLS_METAL_AUTO_MIN_DOMAIN {
        order.push(BackendKind::Metal);
    }
    if cuda && cpu_points / threads.max(1) > BLS_CUDA_AUTO_MIN_POINTS {
        order.push(BackendKind::Cuda);
    }
    order
}

/// CPU points per thread ([`bls_cpu_points`] over the pool) above which `auto` gives a
/// BLS12-381 proof to CUDA. Measured one proof per process on a g4dn.xlarge (T4, 4 vCPUs, 5
/// interleaved rounds, medians): CUDA's floor is about 0.33 s (context, unit from the cache,
/// key upload), which the CPU passes between js_1x1_d8 (1,832 points a thread: 0.21 s
/// against 0.33) and js_2x2_d16 (6,572: 0.55 s against 0.37); the CPU's 0.072 ms a point
/// there puts the crossover near 3,500. js_8x8_d32 2.97 s against 0.56, js_16x16_d32 5.8
/// against 0.79.
///
/// Never wgpu: one proof per process on the M2 Max it ties the CPU at 2^17 (js_8x8_d32 about
/// 440 ms each) and wins 1.3x at 2^18 (about 600 against 800), where Metal is 2.9x, and on
/// another machine it may be a software or integrated adapter.
pub const BLS_CUDA_AUTO_MIN_POINTS: usize = 3_500;

#[cfg(feature = "wgpu")]
fn bls_wgpu_backend(constant_work: bool) -> Result<Box<dyn Backend<Bls12_381>>> {
    use snarkrs_wgpu::bls12_381::BlsWgpuProver;
    let made = match constant_work {
        true => BlsWgpuProver::constant_work(),
        false => BlsWgpuProver::new(),
    };
    Ok(Box::new(made.map_err(|e| {
        anyhow::anyhow!("backend `wgpu` is unavailable: {e}")
    })?))
}

#[cfg(not(feature = "wgpu"))]
fn bls_wgpu_backend(_constant_work: bool) -> Result<Box<dyn Backend<Bls12_381>>> {
    anyhow::bail!(
        "backend `wgpu` is unavailable: this binary was built WITHOUT the `wgpu` feature. \
         Rebuild with `cargo build --release --features wgpu`."
    )
}

#[cfg(feature = "cuda")]
fn bls_cuda_backend(constant_work: bool) -> Result<Box<dyn Backend<Bls12_381>>> {
    use snarkrs_cuda::bls12_381::BlsCudaBackend;
    let backend = match constant_work {
        true => BlsCudaBackend::constant_work(),
        false => BlsCudaBackend::new(),
    };
    Ok(Box::new(
        backend.map_err(|e| crate::unavailable(BackendKind::Cuda, e))?,
    ))
}

#[cfg(not(feature = "cuda"))]
fn bls_cuda_backend(_: bool) -> Result<Box<dyn Backend<Bls12_381>>> {
    Err(crate::not_built(BackendKind::Cuda))
}

/// The smallest domain `auto` gives BLS12-381's Metal backend. Measured cold-process on the
/// M2 Max (one `snarkrs groth16 prove` a proof, the kernels in the OS's shader cache,
/// medians of 6, 2026-12-22): js_2x2_d16 (2^14) 78 ms Metal against 46 CPU, which stays on
/// the CPU; js_8x8_d32 (2^17) 124 against 168; js_16x16_d32 (2^18) 173 against 287.
pub const BLS_METAL_AUTO_MIN_DOMAIN: usize = 1 << 15;

#[cfg(all(feature = "metal", target_os = "macos"))]
fn bls_metal_backend(constant_work: bool) -> Result<Box<dyn Backend<Bls12_381>>> {
    use snarkrs_metal::bls12_381::BlsMetalBackend;
    let backend = match constant_work {
        true => BlsMetalBackend::constant_work(),
        false => BlsMetalBackend::new(),
    };
    Ok(Box::new(
        backend.map_err(|e| crate::unavailable(BackendKind::Metal, e))?,
    ))
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn bls_metal_backend(_: bool) -> Result<Box<dyn Backend<Bls12_381>>> {
    Err(crate::no_metal())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Metal first where it is built and the domain reaches it, CUDA where it is built and
    /// the CPU's share per thread is past the crossover, nothing under constant work.
    #[test]
    fn bls_auto_tries_metal_then_cuda_past_their_crossovers() {
        use BackendKind::{Cuda, Metal};
        let big = BLS_CUDA_AUTO_MIN_POINTS * 4 + 4;
        let small = BLS_CUDA_AUTO_MIN_POINTS * 4;
        assert_eq!(
            bls_auto_order(1 << 18, big, 4, false, true, true),
            [Metal, Cuda]
        );
        assert_eq!(bls_auto_order(1 << 14, big, 4, false, true, true), [Cuda]);
        assert_eq!(bls_auto_order(1 << 18, small, 4, false, false, true), []);
        assert_eq!(bls_auto_order(1 << 18, big, 4, false, false, false), []);
        assert_eq!(bls_auto_order(1 << 18, big, 4, true, true, true), []);
        assert_eq!(bls_auto_order(1 << 18, big, 8, false, false, true), []);
        // The T4's measured sides of the crossover, 4 threads: js_1x1_d8 stays on the CPU,
        // js_2x2_d16 goes to CUDA.
        assert_eq!(bls_auto_order(1 << 12, 7_330, 4, false, false, true), []);
        assert_eq!(
            bls_auto_order(1 << 14, 26_290, 4, false, false, true),
            [Cuda]
        );
    }

    /// Every backend has `--constant-work` on BLS12-381, CUDA the last to lift its arm; a
    /// binary without CUDA still says so rather than refusing the flag.
    #[test]
    fn bls_backend_takes_constant_work() {
        use BackendKind::{Cpu, Cuda};
        assert!(Bls12_381::backend(Cpu, true).is_ok());
        if !cfg!(feature = "cuda") {
            let e = Bls12_381::backend(Cuda, true).err().unwrap().to_string();
            assert!(e.contains("backend `cuda` is unavailable"), "{e}");
        }
    }
}
