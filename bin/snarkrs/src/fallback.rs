//! The GPU to CPU fallback of `groth16 prove`: [`snarkrs_lib::fallback`], its errors as the
//! command line's.

use anyhow::Result;
use snarkrs_groth16::{Groth16Curve, PreparedCircuit, Proof, StageTimings};

pub use snarkrs_lib::fallback::*;

/// [`snarkrs_lib::fallback::prove_with_fallback`], whose `cpu` fails with any error.
pub fn prove_with_fallback<
    C: Groth16Curve,
    R: ark_std::rand::RngCore + ark_std::rand::CryptoRng,
>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    rng: &mut R,
    timings: &mut StageTimings,
    cpu: impl FnOnce() -> Result<Box<dyn PreparedCircuit<C>>>,
    report: &mut dyn FnMut(Fallback),
) -> Result<Proof<C>> {
    snarkrs_lib::prove_with_fallback(circuit, witness, rng, timings, cpu, report).map_err(|e| {
        match e {
            FallbackError::Prove(e) => e.into(),
            FallbackError::Cpu(e) => e,
            e => anyhow::anyhow!("{e}"),
        }
    })
}
