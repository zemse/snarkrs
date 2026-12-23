//! Groth16 on BN254 and BLS12-381, byte-compatible with snarkjs: load a `.zkey`, prove on
//! the CPU or a GPU, verify, and write the `proof.json` and `public.json` snarkjs reads.
//!
//! The prover, the verifier, the key and witness formats and the CPU backend are always
//! compiled. Everything else is a feature, off by default:
//!
//! | feature | adds |
//! | --- | --- |
//! | `metal` | [`metal`], Apple GPUs |
//! | `cuda` | [`cuda`], NVIDIA GPUs through the driver API, no toolkit at build time |
//! | `wgpu` | [`wgpu`], WebGPU on Metal, Vulkan, DX12 or a browser |
//! | `ceremony` | [`ceremony`], powers of tau, phase 2 setup and contributions |
//! | `witness` | [`witness`], circom's native witness binary as a subprocess |
//! | `witness-wasm` | `witness` plus circom's `circuit.wasm` on wasmtime |
//!
//! Proving needs an optimised build. In a debug build [`prove`] returns
//! [`ProveError::Unoptimized`] rather than run tens of times slower, so optimise
//! dependencies there too, which keeps your own code quick to compile and debug:
//!
//! ```toml
//! [profile.dev.package."*"]
//! opt-level = 3
//! ```
//!
//! Proving from memory, with the witness already a `Vec<Fr>`:
//!
//! ```no_run
//! use snarkrs_lib::{prove, verify, Backend, CpuBackend, ProvingKey, StageTimings, Witness};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Parse and prepare once, prove many times: on a GPU backend `prepare` is the upload.
//! let pk = ProvingKey::load("circuit.zkey".as_ref())?;
//! let n_public = pk.n_public;
//! let circuit = CpuBackend::new().prepare(pk)?;
//!
//! let w = Witness::load("circuit.wtns".as_ref())?;
//! let mut t = StageTimings::default();
//! let proof = prove(circuit.as_ref(), &w, &mut snarkrs_lib::rand::thread_rng(), &mut t)?;
//!
//! let public = &w[1..=n_public];
//! verify(&circuit.key().vk, public, &proof)?;
//! snarkrs_lib::write_proof("proof.json".as_ref(), &proof)?;
//! snarkrs_lib::write_public("public.json".as_ref(), public)?;
//! # Ok(())
//! # }
//! ```
//!
//! Swap [`CpuBackend`] for `snarkrs_lib::metal::MetalBackend`, `snarkrs_lib::cuda::CudaBackend` or
//! `snarkrs_lib::wgpu::WgpuProver` to change where it runs.
//!
//! # BLS12-381
//!
//! The unsuffixed types are BN254's. [`bls12_381`] names the same types on BLS12-381, which
//! proves on its own tuned CPU backend (`bls12_381::CpuBackend`), with `metal` on macOS on
//! its own Metal backend (`bls12_381::MetalBackend`) and with `cuda` on its own CUDA backend
//! (`bls12_381::CudaBackend`). [`formats::probe`] reads which curve a file is on, as snarkjs does, so a caller
//! that takes either can dispatch on it:
//!
//! ```no_run
//! use snarkrs_lib::{bls12_381, formats::probe, prove, verify, Backend, CurveId, StageTimings};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let zkey = std::path::Path::new("circuit.zkey");
//! assert_eq!(probe::zkey_curve(zkey)?, CurveId::Bls12_381);
//! let pk = bls12_381::ProvingKey::load(zkey)?;
//! let n_public = pk.n_public;
//! let circuit = bls12_381::CpuBackend::new().prepare(pk)?;
//!
//! let w = bls12_381::Witness::load("circuit.wtns".as_ref())?;
//! let mut t = StageTimings::default();
//! let proof = prove(circuit.as_ref(), &w, &mut snarkrs_lib::rand::thread_rng(), &mut t)?;
//! verify(&circuit.key().vk, &w[1..=n_public], &proof)?;
//! snarkrs_lib::json::write_proof("proof.json".as_ref(), &proof)?;
//! snarkrs_lib::json::write_public("public.json".as_ref(), &w[1..=n_public])?;
//! # Ok(())
//! # }
//! ```

pub mod json;

pub use snarkrs_field as field;
pub use snarkrs_formats as formats;
pub use snarkrs_groth16 as groth16;
pub use snarkrs_msm as msm;
pub use snarkrs_ntt as ntt;

#[cfg(feature = "ceremony")]
pub use snarkrs_ceremony as ceremony;
#[cfg(feature = "cuda")]
pub use snarkrs_cuda as cuda;
#[cfg(feature = "metal")]
pub use snarkrs_metal as metal;
#[cfg(feature = "wgpu")]
pub use snarkrs_wgpu as wgpu;
#[cfg(feature = "witness")]
pub use snarkrs_witness as witness;

/// The RNG `prove` draws its blinders from. [`rand::thread_rng`] is seeded by the OS.
pub use ark_std::rand;

pub use json::{read_proof, read_public, write_proof, write_public};
pub use snarkrs_field::{Curve, CurveId, Fr};
pub use snarkrs_formats::{
    wtns::{Witness, WitnessOf},
    FormatError, ProvingKey, ProvingKeyOf, VerifyingKey, VerifyingKeyOf,
};
pub use snarkrs_groth16::{
    ark_cpu::ArkCpuBackend,
    cpu::CpuBackend,
    prove::prove,
    verify::{verify, VerifyError},
    Backend, Groth16Curve, MsmSplit, PreparedCircuit, Proof, ProofOf, ProveError, StageTimings,
};

/// BLS12-381's types, named as the crate root names BN254's.
pub mod bls12_381 {
    pub use snarkrs_field::bls12_381::{Bls12_381, Fr};
    pub use snarkrs_formats::bls12_381::{ProvingKey, VerifyingKey, Witness};

    /// A BLS12-381 proof.
    pub type Proof = snarkrs_groth16::ProofOf<Bls12_381>;

    /// The CPU backend for BLS12-381, tuned for this curve; `ArkCpuBackend<Bls12_381>` is
    /// the plain arkworks reference.
    pub type CpuBackend = snarkrs_groth16::bls_cpu::BlsCpuBackend;

    /// The Metal backend for BLS12-381: its own kernels, B in G2 split with the CPU.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub type MetalBackend = snarkrs_metal::bls12_381::BlsMetalBackend;

    /// The CUDA backend for BLS12-381: its own kernels, B in G2 split with the CPU.
    #[cfg(feature = "cuda")]
    pub type CudaBackend = snarkrs_cuda::bls12_381::BlsCudaBackend;
}
