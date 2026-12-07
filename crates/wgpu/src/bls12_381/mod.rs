//! The BLS12-381 prover on WebGPU, natively and in a browser: fresh engines beside the
//! BN254 ones, sharing only the device plumbing ([`crate::device`], [`crate::pipelines`],
//! [`crate::readback`]).
//!
//! Field and curve code comes from `snarkrs_gpu_layout::bls12_381::emit` (12 x 32-bit
//! `Fq`, 8 x 32-bit `Fr`, microcoded XYZZ points with one `Fq` multiply site); [`gen`] adds
//! the kernels, [`h`] stages 0 to 4, [`msm`] stages 5 to 9 and [`backend`] the
//! `Backend<Bls12_381>` over them. Every point kernel calls `bls_gN_vm` from exactly one
//! site, the WebKit 323560 rule, and every buffer is cut under the browser floor's 128 MiB
//! storage binding.

pub mod backend;
pub mod gen;
pub mod h;
pub mod msm;
pub mod pipes;
pub mod selftest;

/// The `bls_*` browser exports. Behind `wasm-bls12-381` and wasm32, so neither a native build
/// nor the BN254 browser package compiles them.
#[cfg(all(target_arch = "wasm32", feature = "wasm-bls12-381"))]
pub mod wasm;

pub use backend::{BlsHandle, BlsWgpuCircuit, BlsWgpuProver, NAME};
