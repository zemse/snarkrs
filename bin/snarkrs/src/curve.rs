//! The curves the commands run on: [`snarkrs_lib::ProveCurve`] with the choices `auto` makes
//! on `-v` ([`CliCurve`]), and what a ceremony command's `--backend` builds
//! ([`CliCeremony`]).

use std::path::Path;

use anyhow::Result;
use snarkrs_formats::ProvingKey;
use snarkrs_groth16::Backend;
use snarkrs_witness::WitnessError;

pub use snarkrs_lib::auto::{bls_auto_order, BLS_CUDA_AUTO_MIN_POINTS, BLS_METAL_AUTO_MIN_DOMAIN};
pub use snarkrs_lib::backend::CeremonyBackends as CliCeremony;
pub use snarkrs_lib::ProveCurve;

use crate::{auto, BackendKind};

/// A curve the CLI proves on.
pub trait CliCurve: ProveCurve {
    /// The backend `--backend auto` picks for this key and witness on a pool of `threads`,
    /// and its kind. `residency` is whether the prepared key serves one proof or many.
    fn auto(
        pk: &ProvingKey<Self>,
        witness: &[Self::ScalarField],
        constant_work: bool,
        residency: auto::Residency,
        threads: usize,
    ) -> Result<(BackendKind, Box<dyn Backend<Self>>)> {
        let work = auto::Workload::of(pk, witness, constant_work);
        auto::prover::<Self>(&work, residency, threads)
    }

    /// The witness circom's native binary computes for `input`.
    fn native_witness(bin: &Path, input: &Path) -> Result<Vec<Self::ScalarField>, WitnessError> {
        snarkrs_witness::native::calculate::<Self>(bin, input, None)
    }
}

impl<C: ProveCurve> CliCurve for C {}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::bls12_381::Bls12_381;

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
