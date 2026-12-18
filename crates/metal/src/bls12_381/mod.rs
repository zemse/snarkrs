//! The Metal prover for BLS12-381: stages 0 to 9 on this curve's own kernels.
//!
//! Beside the BN254 backend rather than inside it. Nothing BN254 reads is changed: the
//! kernels here are new MSL over the field and point code `snarkrs_gpu_layout`'s emitter
//! generates (`bls12_381::emit`, bit-equal to the CPU raw layer), compiled as one library of
//! their own, and the Rust drives them through this crate's device plumbing (`cb`, `alloc`,
//! `enc`, `mtl`) without editing it.
//!
//! - [`stages`]: the CSR gather, the three coset transforms over snarkjs' `5^t` roots and
//!   `H = A*B - C` fused into the last store, written in standard form straight into the
//!   MSM's scalar buffer.
//! - [`msm`]: Pippenger over G1 and G2. A counting sort of signed-digit entries by bucket,
//!   a segmented accumulation, a merge of the slices' head runs and the per-window
//!   reduction, all on the device; the host adds a few hundred window partials and runs
//!   Horner. Scalars 0 and 1 never reach a bucket; repeated witness values are summed
//!   first; every MSM over one witness plan shares its counting sort and its dispatches.
//! - [`backend`]: `Backend` / `PreparedCircuit<Bls12_381>`. B in G2 is split: the CPU
//!   (`snarkrs_msm::bls12_381`'s GLV Pippenger) takes the bases below a share, all of them
//!   unless one is pinned or steered, the GPU the rest beside everything else.
//! - [`ceremony`]: the ceremony's products (key scaling, setup's small slots) and its
//!   inverse FFT over G1 and G2, GLV on the device, in a library of their own.

pub mod backend;
pub mod ceremony;
pub mod msm;
pub mod stages;
#[cfg(test)]
mod tests;

pub use backend::{BlsMetalBackend, BlsMetalCircuit};

use snarkrs_gpu_layout::bls12_381::emit::{self, complete, Dialect, Group, Options};

/// Stages 0 to 4 over BLS Fr. Needs the emitted field prelude in front.
pub const STAGES_MSL: &str = include_str!("../shaders/bls12_381/stages.metal");
/// Stages 5 to 9 over BLS G1. Needs the emitted field and G1 preludes in front.
pub const MSM_MSL: &str = include_str!("../shaders/bls12_381/msm.metal");

/// The name every BLS12-381 Metal circuit and error carries.
pub const NAME: &str = "bls-metal";

/// The whole BLS12-381 library as one translation unit: the emitted field and point code
/// (with `G16_BLS_POINT_STYLE` and friends applied), the complete projective formulas the
/// constant-work kernels add with, the stage and MSM kernels, the seal. G2 only when `g2`:
/// without it stage 6 runs wholly on the CPU.
pub fn source(o: &Options, g2: bool) -> String {
    let mut s = emit::field(Dialect::Msl, o);
    s.push_str(&emit::curve(Dialect::Msl, o, Group::G1));
    s.push_str(&complete::emit(Dialect::Msl, Group::G1));
    if g2 {
        s.push_str(&emit::curve(Dialect::Msl, o, Group::G2));
        s.push_str(&complete::emit(Dialect::Msl, Group::G2));
        s.push_str("\n#define G16_BLS_MSM_G2 1\n");
    }
    format!(
        "{s}\n{STAGES_MSL}\n{MSM_MSL}\n{}\n",
        crate::kernels::SEAL_MSL
    )
}

pub(crate) fn bad(reason: impl Into<String>) -> snarkrs_groth16::ProveError {
    snarkrs_groth16::ProveError::Backend {
        backend: NAME,
        reason: reason.into(),
    }
}
