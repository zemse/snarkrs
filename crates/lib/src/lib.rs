//! Groth16 on BN254 and BLS12-381, byte-compatible with snarkjs: load a `.zkey`, prove on
//! the CPU or a GPU, verify, and write the `proof.json` and `public.json` snarkjs reads.
//!
//! The prover, the verifier, the key and witness formats and the CPU backend are always
//! compiled. Everything else is a feature, off by default:
//!
//! | feature | adds |
//! | --- | --- |
//! | `metal` | `snarkrs_lib::metal`, Apple GPUs |
//! | `cuda` | `snarkrs_lib::cuda`, NVIDIA GPUs through the driver API, no toolkit at build time |
//! | `wgpu` | `snarkrs_lib::wgpu`, WebGPU on Metal, Vulkan, DX12 or a browser |
//! | `ceremony` | `snarkrs_lib::ceremony`, powers of tau, phase 2 setup and contributions |
//! | `witness` | `snarkrs_lib::witness`, circom's native witness binary as a subprocess |
//! | `witness-wasm` | `witness` plus circom's `circuit.wasm` on wasmtime |
//! | `gnark` | `snarkrs_lib::gnark` and `gnark_solver`: gnark v0.14 keys, proofs and R1CS |
//! | `gnark-convert` | `gnark` plus `gnark_convert`: gnark keys and proofs to snarkjs and back |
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
//! use snarkrs_lib::{prove, verify, Backend, Bn254, CpuBackend, ProvingKey, StageTimings, Witness};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Parse and prepare once, prove many times: on a GPU backend `prepare` is the upload.
//! let pk = ProvingKey::<Bn254>::load("circuit.zkey".as_ref())?;
//! let n_public = pk.n_public;
//! let circuit = CpuBackend::<Bn254>::new().prepare(pk)?;
//!
//! let w = Witness::<Bn254>::load("circuit.wtns".as_ref())?;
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
//! `snarkrs_lib::wgpu::WgpuProver` to change where it runs, or open one by name with
//! [`ProveCurve::backend`]. [`auto::Auto`] picks one by the size of the proof.
//!
//! [`fullprove`] and [`prove_files`] are the whole of `snarkrs groth16 fullprove` and `prove`
//! in a call: the key, the witness, the backend, its fallback to the CPU and the checks around
//! them, with the proof and the public signals in memory.
//!
//! # BLS12-381
//!
//! The key, witness, proof and backend types take the curve as a parameter, and
//! `ProvingKey`, `Proof` and `CpuBackend` default it to BN254. On BLS12-381 name it:
//! `ProvingKey<Bls12_381>` proves on its own tuned CPU backend (`CpuBackend<Bls12_381>`), with
//! `metal` on macOS on its own Metal backend (`bls12_381::MetalBackend`), with `cuda` on its
//! own CUDA backend (`bls12_381::CudaBackend`) and with `wgpu` on its own WebGPU backend
//! (`bls12_381::WgpuProver`). [`formats::probe`] reads which curve a file is on, as snarkjs
//! does, from a path or from bytes, and [`on_curve!`] runs one generic call on it:
//!
//! ```no_run
//! use snarkrs_lib::{formats::probe, on_curve, prove, verify, Backend, CpuBackend, ProvingKey};
//! use snarkrs_lib::{StageTimings, Witness};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let zkey = std::path::Path::new("circuit.zkey");
//! on_curve!(probe::zkey_curve(zkey)?, C => {
//!     let pk = ProvingKey::<C>::load(zkey)?;
//!     let n_public = pk.n_public;
//!     let circuit = CpuBackend::<C>::new().prepare(pk)?;
//!
//!     let w = Witness::<C>::load("circuit.wtns".as_ref())?;
//!     let mut t = StageTimings::default();
//!     let proof = prove(circuit.as_ref(), &w, &mut snarkrs_lib::rand::thread_rng(), &mut t)?;
//!     verify(&circuit.key().vk, &w[1..=n_public], &proof)?;
//!     snarkrs_lib::write_proof("proof.json".as_ref(), &proof)?;
//!     snarkrs_lib::write_public("public.json".as_ref(), &w[1..=n_public])?;
//! });
//! # Ok(())
//! # }
//! ```

pub mod auto;
pub mod backend;
pub mod fallback;
pub mod json;
pub mod pipeline;
pub mod profile;
mod report;

pub use snarkrs_field as field;
pub use snarkrs_formats as formats;
pub use snarkrs_groth16 as groth16;
pub use snarkrs_msm as msm;
pub use snarkrs_ntt as ntt;

#[cfg(feature = "ceremony")]
pub use snarkrs_ceremony as ceremony;
#[cfg(feature = "cuda")]
pub use snarkrs_cuda as cuda;
#[cfg(feature = "gnark")]
pub use snarkrs_gnark as gnark;
#[cfg(feature = "gnark-convert")]
pub use snarkrs_gnark_convert as gnark_convert;
#[cfg(feature = "gnark")]
pub use snarkrs_gnark_solver as gnark_solver;
#[cfg(feature = "metal")]
pub use snarkrs_metal as metal;
#[cfg(feature = "wgpu")]
pub use snarkrs_wgpu as wgpu;
#[cfg(feature = "witness")]
pub use snarkrs_witness as witness;

/// The RNG `prove` draws its blinders from. [`rand::thread_rng`] is seeded by the OS.
pub use ark_std::rand;

pub use backend::{BackendChoice, BackendError, BackendKind, ProveCurve};
pub use fallback::prove_with_fallback;
pub use json::{read_proof, read_public, write_proof, write_public, FileError};
pub use pipeline::{fullprove, prove_files, PipelineError, ProveOptions, Proved};
#[cfg(feature = "gnark")]
pub use pipeline::{prove_gnark_files, GnarkProveOptions};
pub use report::{Event, Report};
pub use snarkrs_field::{Bn254, Curve, CurveId, Fr};
pub use snarkrs_formats::{
    wtns::Witness, Blinding, FormatError, LoadOptions, PointCheck, ProvingKey, Strictness,
    VerifyingKey,
};
pub use snarkrs_groth16::{
    ark_cpu::ArkCpuBackend,
    cpu::CpuBackend,
    prove::{prove, prove_with},
    verify::{verify, verify_cached, verify_cached_with, verify_with, PreparedKey, VerifyError},
    Backend, Groth16Curve, MsmSplit, PreparedCircuit, Proof, ProveError, StageTimings,
};

/// `body` with `C` the curve type a [`CurveId`] names, so one generic call serves a file on
/// either curve. Both arms are compiled and must be of one type.
///
/// ```no_run
/// use snarkrs_lib::{formats::probe, on_curve, ProvingKey};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let zkey = std::path::Path::new("circuit.zkey");
/// let n_public = on_curve!(probe::zkey_curve(zkey)?, C => ProvingKey::<C>::load(zkey)?.n_public);
/// # Ok(())
/// # }
/// ```
#[macro_export]
macro_rules! on_curve {
    ($id:expr, $C:ident => $body:expr) => {
        match $id {
            $crate::CurveId::Bn254 => {
                type $C = $crate::Bn254;
                $body
            }
            $crate::CurveId::Bls12_381 => {
                type $C = $crate::bls12_381::Bls12_381;
                $body
            }
        }
    };
}

/// BLS12-381's curve types and its GPU backends.
pub mod bls12_381 {
    pub use snarkrs_field::bls12_381::{Bls12_381, Fr};

    /// The Metal backend for BLS12-381: its own kernels, B in G2 split with the CPU.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub type MetalBackend = snarkrs_metal::bls12_381::BlsMetalBackend;

    /// The CUDA backend for BLS12-381: its own kernels, B in G2 split with the CPU.
    #[cfg(feature = "cuda")]
    pub type CudaBackend = snarkrs_cuda::bls12_381::BlsCudaBackend;

    /// The WebGPU backend for BLS12-381: its own shaders, natively or in a browser.
    #[cfg(feature = "wgpu")]
    pub type WgpuProver = snarkrs_wgpu::bls12_381::BlsWgpuProver;
}
