//! Groth16 proving and verification, and the backend contract every accelerator implements.
//!
//! Stage numbering follows Bloemen's write-up (<https://xn--2-umb.com/22/groth16/>),
//! expanded into implementable steps:
//!
//! ```text
//!  -1  witness generation          CPU only, forever. Data-dependent control flow.
//!   0  coefficient gather          A,B,C evals = w . (A,B,C)      | backend
//!   1  3 x iNTT                    onto coefficient form          | backend
//!   2  3 x coset shift             x[i] *= g^i                    |  compute_h()
//!   3  3 x NTT on the coset        evaluations on y               |
//!   4  H = A*B - C                 elementwise                    |
//!   5  MSM A   -> G1  (zkey s5)    scalars = full witness         |
//!   6  MSM B   -> G2  (zkey s7)    scalars = full witness         | backend
//!   7  MSM B   -> G1  (zkey s6)    scalars = full witness         |  msms()
//!   8  MSM L   -> G1  (zkey s8)    scalars = private witness      |
//!   9  MSM H   -> G1  (zkey s9)    scalars = H evaluations        |
//!  10  sample r, s                 CPU only. CSPRNG, trust boundary.
//!  11  blind and assemble          CPU. ~10 group ops, O(1).
//! ```
//!
//! The backend boundary is drawn at stages 0-4 and 5-9 rather than at individual
//! primitives, because a GPU backend must keep the three domain vectors resident across
//! all six transforms and must be free to run the five MSMs concurrently on its own
//! queues. A per-primitive trait would force a host round trip between every step and
//! measure the bus instead of the arithmetic.

/// Wraps a region of the proving path in a hotpath annotation, or expands to the region
/// unchanged when the `hotpath` feature is off.
///
/// `StageTimings` already reports the five stage groups, and a sampling profile already
/// reports which functions the CPU is in. Neither can answer "of the three domain vectors,
/// which one", because all three go through the same function on the same shape of data
/// and a sampler folds them into one line. That is what these annotations are for, and it
/// is why they sit at region boundaries rather than on functions.
///
/// They cannot go finer than that. The three stage-1-3 regions separate the three vectors
/// from each other and from stages 0 and 4; the six transforms cannot be split here at
/// all, because `intt_coset_ntt` fuses them per cache block.
///
/// Two things to keep in mind when reading the report they produce:
///
/// * Several of these regions run concurrently under `rayon::join`, so their durations
///   overlap and do not sum to the proof. The five MSM annotations in particular are
///   wall-clock windows on five things running at once.
/// * The annotation itself costs something. It is off by default for that reason, and any
///   number quoted as a timing should come from a build without it.
#[cfg(feature = "hotpath")]
macro_rules! stage {
    ($label:expr, $body:expr) => {
        hotpath::measure_block!($label, $body)
    };
}

#[cfg(not(feature = "hotpath"))]
macro_rules! stage {
    ($label:expr, $body:expr) => {
        $body
    };
}

/// A plain arkworks CPU backend over any [`Groth16Curve`], for curves that have no fast
/// path of their own yet and as a reference for those that do.
pub mod ark_cpu;
/// The tuned BLS12-381 CPU backend.
pub mod bls_cpu;
pub mod cpu;
pub mod ct;
/// The split of B in G2 between the CPU and a GPU: its cell and BN254's steering law.
pub mod g2_split;
/// snarkjs' `proof.json` and `public.json` encoding, which is the interop contract the whole
/// benchmark rests on. Here rather than in the CLI because the browser prover has no
/// filesystem and still has to hand `snarkjs.groth16.verify` exactly these bytes.
pub mod json;
/// Turning off macOS malloc's large cache, which otherwise keeps freed buffers in the peak,
/// or releasing one buffer past it.
pub mod malloc;
pub mod prove;
/// A deterministic execution trace, for diffing one machine's intermediate values against
/// another's. Debugging only: it pins stage 10's blinders, which no proving path may do.
pub mod trace;
pub mod verify;

use snarkrs_field::*;
use snarkrs_formats::ProvingKeyOf;
use std::sync::{Arc, Mutex};

/// BLS12-381's proof types, named as the crate root names BN254's.
pub mod bls12_381 {
    use snarkrs_field::bls12_381::Bls12_381;

    pub type Proof = crate::ProofOf<Bls12_381>;
    pub type HPoly = crate::HPolyOf<Bls12_381>;
    pub type MsmOutputs = crate::MsmOutputsOf<Bls12_381>;
}

/// A [`Curve`] this crate proves and verifies on: the per-curve pieces of verification,
/// which on BN254 run on its raw-limb GLV and elsewhere on plain arkworks.
pub trait Groth16Curve:
    Curve<
    G1Config: ct::CtConfig,
    G2Config: ct::CtConfig<F: ct::Fe<Norm = <Self::G1Config as ct::CtConfig>::F>>,
>
{
    /// `IC[0] + sum_i public[i] * IC[i + 1]`, with `ic.len() == public.len() + 1`.
    fn aggregate_ic(ic: &[Self::G1Affine], public: &[Self::ScalarField]) -> Self::G1;

    /// This curve's cache of prepared verifying keys, see [`verify::verify_cached`].
    fn prepared_keys() -> &'static Mutex<Vec<Arc<verify::PreparedKey<Self>>>>;

    /// `k` in standard form, out of Montgomery form by one product on the raw limbs: ark's
    /// conversion ends on a branch. For [`ct::mul_sum`].
    fn fr_limbs_secret(k: &Self::ScalarField) -> [u64; 4];

    /// `a b` with a masked reduction, where ark's ends on a branch.
    fn fr_mul_secret(a: &Self::ScalarField, b: &Self::ScalarField) -> Self::ScalarField;
}

impl Groth16Curve for Bn254 {
    fn aggregate_ic(ic: &[G1Affine], public: &[Fr]) -> G1Projective {
        use snarkrs_field::raw::RawFq;
        use snarkrs_msm::glv;
        use snarkrs_msm::xyzz::{to_projective, RawCurve, Xyzz};
        // GLV on raw limbs: arkworks' affine multiply is double-and-add over all 254 bits.
        let mut acc = Xyzz::<RawFq>::ZERO;
        if !ic[0].infinity {
            let (x, y) = <g1::Config as RawCurve>::raw_xy(&ic[0]);
            acc.madd(x, y);
        }
        for (point, scalar) in ic[1..].iter().zip(public) {
            acc.add_assign(&glv::mul_affine(point, scalar));
        }
        to_projective::<g1::Config>(&acc)
    }

    fn prepared_keys() -> &'static Mutex<Vec<Arc<verify::PreparedKey<Self>>>> {
        static KEYS: Mutex<Vec<Arc<verify::PreparedKey<Bn254>>>> = Mutex::new(Vec::new());
        &KEYS
    }

    fn fr_limbs_secret(k: &Fr) -> [u64; 4] {
        snarkrs_field::ct::fr_limbs(k)
    }

    fn fr_mul_secret(a: &Fr, b: &Fr) -> Fr {
        snarkrs_field::ct::fr_mul(a, b)
    }
}

impl Groth16Curve for snarkrs_field::bls12_381::Bls12_381 {
    fn aggregate_ic(
        ic: &[snarkrs_field::bls12_381::G1Affine],
        public: &[snarkrs_field::bls12_381::Fr],
    ) -> snarkrs_field::bls12_381::G1Projective {
        // ark-bls12-381's G1 multiply is GLV already
        ic[1..]
            .iter()
            .zip(public)
            .fold(ic[0].into_group(), |acc, (p, s)| acc + *p * s)
    }

    fn prepared_keys() -> &'static Mutex<Vec<Arc<verify::PreparedKey<Self>>>> {
        static KEYS: Mutex<Vec<Arc<verify::PreparedKey<snarkrs_field::bls12_381::Bls12_381>>>> =
            Mutex::new(Vec::new());
        &KEYS
    }

    fn fr_limbs_secret(k: &snarkrs_field::bls12_381::Fr) -> [u64; 4] {
        snarkrs_field::ct::fr_limbs(k)
    }

    fn fr_mul_secret(
        a: &snarkrs_field::bls12_381::Fr,
        b: &snarkrs_field::bls12_381::Fr,
    ) -> snarkrs_field::bls12_381::Fr {
        snarkrs_field::ct::fr_mul(a, b)
    }
}

#[derive(thiserror::Error)]
#[non_exhaustive]
pub enum ProveError {
    #[error("witness has {got} entries, proving key expects {want}")]
    WitnessLength { got: usize, want: usize },
    #[error("backend {backend}: {reason}")]
    Backend {
        backend: &'static str,
        reason: String,
    },
    /// Work the backend accepted did not complete: a Metal command buffer macOS killed, a
    /// lost wgpu device. Unlike [`Self::Backend`] it says nothing about the witness or the
    /// key, so the same proof may succeed on a second attempt, unless `kind` says otherwise.
    /// Built with [`Self::device`].
    #[error("backend {backend}: device fault: {reason}")]
    #[non_exhaustive]
    Device {
        backend: &'static str,
        kind: FaultKind,
        reason: String,
    },
    /// Work the backend refused before running any of it, because the device has too
    /// little free memory for it. Not a fault: the same proof is refused again while that
    /// memory stays taken, and the CPU proves it.
    #[error("backend {backend}: not enough device memory: {reason}")]
    DeviceMemory {
        backend: &'static str,
        reason: String,
    },
    #[error("w[0] is the constant-one wire and must be 1")]
    ConstantWire,
    #[error("the RNG produced a zero blinder, which a CSPRNG does with probability 2^-254")]
    ZeroBlinder,
    /// Raised by [`prove::prove`] when the proof it just produced does not verify against
    /// the key it was proved with.
    #[error(
        "the proof does not verify against the key it was proved with ({0}). Either the \
         witness does not satisfy the circuit, the key is not what it claims to be, or the \
         prover or its accelerator computed something wrong"
    )]
    SelfVerify(verify::VerifyError),
    /// Raised by every proving entry point in [`prove`] when the crate was built at opt-level 0
    /// or 1.
    ///
    /// Not a safety rail on the arithmetic, a rail on wall clock. `cargo test` defaults to
    /// the dev profile, this workspace declares no `[profile.dev]`, and so the default is
    /// opt-level 0 with `overflow-checks` branching on every limb of the CIOS multiply. The
    /// campaign sweep that `campaign.rs` measures at under a minute took 19 minutes and
    /// 187 CPU-minutes that way before it was killed, with twelve variants still to go.
    ///
    /// The same holds for a library user's debug build, whose profile is the one our crates
    /// are compiled with, so the message is written for them: what happened, and the
    /// `Cargo.toml` lines that fix it without giving up a debug build of their own code.
    #[error(
        "refusing to prove: snarkrs was compiled without optimisation (opt-level {level}), \
         which makes proving tens of times slower, minutes where an optimised build takes \
         seconds. This is usually a debug build (`cargo run`, `cargo test`).\n\
         \nFix it in one of two ways:\n\
         \n  1. Optimise dependencies in debug builds. Your own code stays quick to compile\
         \n     and debug. Add this to the Cargo.toml at your workspace root:\n\
         \n         [profile.dev.package.\"*\"]\
         \n         opt-level = 3\n\
         \n  2. Build in release mode: `cargo run --release`, `cargo test --release`.\n\
         \nTo prove unoptimised anyway, for example in a test that has to run in a debug\
         \nbuild, set G16_ALLOW_UNOPTIMIZED_PROVING=1. That works on native targets only:\
         \nwasm32 has no environment, so there use 1 or 2.",
        level = env!("SNARKRS_OPT_LEVEL")
    )]
    Unoptimized,
}

/// What a [`ProveError::Device`] says the device did, read by the backend where it read the
/// status, so a retry decision never parses the reason text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FaultKind {
    /// Stopped or discarded for something outside the work: a Metal command buffer macOS
    /// killed so the display could have the GPU, or one discarded by the recovery from
    /// another buffer's hang. A retry runs it again.
    Interrupted,
    /// The work was running when the GPU hung.
    Hang,
    /// The queue the work went to runs nothing any more: a Metal queue macOS ignores after
    /// its buffers hung the GPU. A retry on a fresh queue runs it.
    QueueRefused,
    /// The work reported complete but did not run to its end: its completion token was
    /// never written.
    Aborted,
    /// A value read back fails its check: off the field, off the curve, or not what the
    /// host recomputes.
    BadReadback,
    /// The device context is unusable for the rest of the process, a CUDA sticky error: a
    /// retry on the same backend fails the same way.
    Sticky,
    /// The device is lost, as wgpu reports it.
    Lost,
    /// Any other fault: a status nothing above names, a driver fault that is not sticky.
    Other,
}

impl ProveError {
    /// A [`Self::Device`] from `backend`.
    pub fn device(backend: &'static str, kind: FaultKind, reason: impl Into<String>) -> Self {
        Self::Device {
            backend,
            kind,
            reason: reason.into(),
        }
    }

    /// Whether the device failed, rather than anything the caller passed. Every other variant
    /// fails the same way on a second attempt, and all but [`Self::DeviceMemory`] on the CPU
    /// too.
    pub fn is_device_fault(&self) -> bool {
        matches!(self, Self::Device { .. })
    }

    /// The kind of a [`Self::Device`], `None` for every other variant.
    pub fn fault_kind(&self) -> Option<FaultKind> {
        match self {
            Self::Device { kind, .. } => Some(*kind),
            _ => None,
        }
    }
}

/// `Debug` delegates to `Display`, because `Debug` is what `.expect()` and `.unwrap()` print
/// and the derived form throws the message away. `campaign.rs` reaches `prove` through an
/// `.expect`, and with the derive in place a variant carrying three lines of instructions
/// printed as the single word `Unoptimized`.
impl core::fmt::Debug for ProveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(self, f)
    }
}

/// A Groth16 proof. Serialises to snarkjs' `proof.json` shape so `snarkjs groth16 verify`
/// can be used as an independent oracle against our own verifier.
///
/// # A proof is not an identity
///
/// Groth16 proofs are malleable, and this is a property of the scheme rather than a defect
/// in this implementation. Anyone holding a valid `(A, B, C)` can produce a different,
/// equally valid proof of the same statement without knowing the witness: pick any nonzero
/// `z` in `Fr` and take `(A * z^-1, B * z, C)`. The pairing check is
/// `e(A, B) = e(alpha, beta) e(L_bar, gamma) e(C, delta)` and `e(A z^-1, B z) = e(A, B)` by
/// bilinearity, so the left side is unchanged and the right side never mentioned `A` or `B`.
/// There are roughly `r` such proofs for every proof, and this crate cannot prevent it.
///
/// The consequence is for the caller, not for the verifier. **Never use proof bytes as a
/// nullifier, a replay key, a deduplication key, or any kind of identity.** An attacker who
/// observes a proof can mint unlimited distinct encodings of it that all verify. Key on
/// `(verifying key, public inputs)` instead, which is what the proof actually attests to.
///
/// This is pinned by a regression test rather than left as folklore, because it is the sort
/// of property that reads as a bug and gets "fixed" by someone adding a uniqueness check
/// that does not work.
pub type Proof = ProofOf<Bn254>;

/// [`Proof`] on curve `C`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofOf<C: Curve> {
    pub a: C::G1Affine,
    pub b: C::G2Affine,
    pub c: C::G1Affine,
}

/// The result of stages 0-4, carried from [`PreparedCircuit::compute_h`] into
/// [`PreparedCircuit::msms`] without forcing it through host memory.
///
/// The CPU backend has the coefficients on the host already and stores them inline. A GPU
/// backend leaves them in device memory and returns [`HPoly::Device`], carrying a handle
/// only it knows how to interpret plus the buffer length. Stage 9's MSM then reads its
/// scalars from the buffer stage 4 wrote, which is the entire point of grouping the stages
/// this way.
///
/// The handle travels through the value rather than being stashed on the circuit, because
/// `PreparedCircuit` is `&self` and explicitly safe to prove with concurrently. A circuit
/// holding "the last H buffer" would race between two in-flight proofs, and the race would
/// produce a proof that simply fails to verify, with nothing else to go on.
pub type HPoly = HPolyOf<Bn254>;

/// [`HPoly`] on curve `C`.
pub enum HPolyOf<C: Curve> {
    /// Coefficients in host memory.
    Host(Vec<C::ScalarField>),
    /// Coefficients in backend-owned memory. `tag` identifies the owning backend so a
    /// handle cannot be handed to a backend that would misread it, and `data` is that
    /// backend's own handle: a buffer index, a wrapped device pointer, whatever it needs.
    Device {
        tag: &'static str,
        len: usize,
        data: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    },
}

/// `H` is a linear image of the witness, so a host copy is zeroed when it goes rather than
/// left in the heap for the next allocation. A device copy is the owning backend's to scrub.
impl<C: Curve> Drop for HPolyOf<C> {
    fn drop(&mut self) {
        if let HPolyOf::Host(v) = self {
            scrub(v);
        }
    }
}

/// Zero a witness-derived vector so the stores survive: volatile writes the optimiser may
/// not drop as dead, then one fence.
///
/// Not `zeroize`'s slice impl, which is correct and costs a fence per element on one
/// thread: 4-7% of a warm CPU proof on js_16x16_d32 and keccak256 for H plus stage 0's B
/// and C. This is the same writes spread over the pool, with the fence paid once.
pub fn scrub<P: ark_ff::FpConfig<4>>(v: &mut [ark_ff::Fp256<P>]) {
    use rayon::prelude::*;
    v.par_chunks_mut(1 << 12).for_each(|chunk| {
        for x in chunk {
            for limb in x.0 .0.iter_mut() {
                // SAFETY: `limb` is a valid, aligned, exclusive `&mut u64`.
                unsafe { core::ptr::write_volatile(limb, 0) };
            }
        }
    });
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

impl<C: Curve> HPolyOf<C> {
    pub fn len(&self) -> usize {
        match self {
            HPolyOf::Host(v) => v.len(),
            HPolyOf::Device { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Host-visible coefficients, copying down from the device if that is where they live.
    /// Tests and cross-checks want this; the proving path should not, since forcing the
    /// copy is exactly the round trip the enum exists to avoid.
    pub fn to_host(&self) -> Option<&[C::ScalarField]> {
        match self {
            HPolyOf::Host(v) => Some(v),
            HPolyOf::Device { .. } => None,
        }
    }

    /// The backend's own handle, if `self` came from that backend. Returns `None` for a
    /// host vector or for another backend's handle, so a backend can fall back rather
    /// than misinterpret someone else's pointer.
    pub fn device_handle<T: std::any::Any + Send + Sync>(&self, want: &'static str) -> Option<&T> {
        match self {
            HPolyOf::Device { tag, data, .. } if *tag == want => data.downcast_ref::<T>(),
            _ => None,
        }
    }

    /// [`Self::device_handle`] for a backend that has to refuse what it cannot read.
    /// `Ok(None)` for a host vector, which the caller can still upload. An error for another
    /// backend's handle, and for one carrying `want` over a payload that is not a `T`; the
    /// error is attributed to `want`, which is the backend's name as well as its tag.
    pub fn require_handle<T: std::any::Any + Send + Sync>(
        &self,
        want: &'static str,
    ) -> Result<Option<&T>, ProveError> {
        let bad = |reason: String| ProveError::Backend {
            backend: want,
            reason,
        };
        match self {
            HPolyOf::Host(_) => Ok(None),
            HPolyOf::Device { tag, data, .. } if *tag == want => {
                data.downcast_ref::<T>().map(Some).ok_or_else(|| {
                    bad(format!(
                        "H carries the \"{want}\" tag but not the backend's own handle type"
                    ))
                })
            }
            HPolyOf::Device { tag, .. } => Err(bad(format!(
                "H is a device handle tagged \"{tag}\", which this backend cannot read; \
                 it came from another backend's compute_h"
            ))),
        }
    }
}

/// The five MSM results, stages 5-9.
pub type MsmOutputs = MsmOutputsOf<Bn254>;

/// [`MsmOutputs`] on curve `C`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsmOutputsOf<C: Curve> {
    pub a_g1: C::G1,
    pub b_g2: C::G2,
    pub b_g1: C::G1,
    pub l_g1: C::G1,
    pub h_g1: C::G1,
}

/// Wall-clock for each stage group, filled in by the backend so `bench` can report the
/// split without re-running. All in microseconds.
#[derive(Default, Clone, Copy, Debug)]
pub struct StageTimings {
    pub gather_us: u64,
    pub ntt_us: u64,
    pub pointwise_us: u64,
    /// Measured wall time of stages 5-9. The CPU backend overlaps the five MSMs; under
    /// `G16_MSM_SERIAL=1` it runs them one after another and this is their sum.
    pub msm_us: u64,
    pub assemble_us: u64,
    /// The check of the result in [`prove::prove`]. Zero from [`prove::prove_unchecked`].
    pub verify_us: u64,
    /// Each MSM's cost under serial execution. Filled only by the CPU backend with
    /// `G16_MSM_SERIAL=1`; default proving overlaps the five and leaves it `None`, because
    /// overlapped they all finish near the end and no per-MSM time means anything. Metal,
    /// CUDA and wgpu submit the five as one batch and always leave it `None`.
    pub msm_split: Option<MsmSplit>,
}

/// Wall time of each MSM in stages 5-9 when the five run one after another, each still
/// parallel over the whole pool, in microseconds. A per-MSM cost, not a share of an
/// overlapped proof's `msm_us`.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsmSplit {
    /// Stage 5, A in G1.
    pub a_us: u64,
    /// Stage 6, B in G2.
    pub b_g2_us: u64,
    /// Stage 7, B in G1.
    pub b_g1_us: u64,
    /// Stage 8, L (the C query) in G1.
    pub l_us: u64,
    /// Stage 9, H in G1.
    pub h_us: u64,
}

impl MsmSplit {
    /// Adds `other` into `slot`, starting from zero if it is empty, the way the backends
    /// `+=` the other stage fields.
    pub fn accumulate(slot: &mut Option<Self>, other: Self) {
        let s = slot.get_or_insert_with(Self::default);
        s.a_us += other.a_us;
        s.b_g2_us += other.b_g2_us;
        s.b_g1_us += other.b_g1_us;
        s.l_us += other.l_us;
        s.h_us += other.h_us;
    }
}

/// Creates [`PreparedCircuit`]s. One per accelerator and curve; the default curve is
/// BN254, so `dyn Backend` is a BN254 backend.
pub trait Backend<C: Curve = Bn254>: Send + Sync {
    fn name(&self) -> &'static str;
    /// Witness-independent work: sort section 4 into CSR, build twiddles, and for a GPU
    /// backend upload every base vector and keep it resident. This is the whole of the
    /// "warm vs cold" distinction, and it is why a prover that calls this per proof
    /// measures its own key upload instead of its arithmetic.
    fn prepare(&self, pk: ProvingKeyOf<C>) -> Result<Box<dyn PreparedCircuit<C>>, ProveError>;
}

/// [`ProveError::WitnessLength`] unless a witness of `len` entries fits a circuit of `n_vars`:
/// [`PreparedCircuit::check_witness`], for a circuit that does not implement the trait.
pub fn check_witness_len(len: usize, n_vars: usize) -> Result<(), ProveError> {
    if len != n_vars {
        return Err(ProveError::WitnessLength {
            got: len,
            want: n_vars,
        });
    }
    Ok(())
}

/// [`PreparedCircuit::refuse_gnark_key`] for backend `backend` over a key of `h_basis`, for a
/// circuit that does not implement the trait.
pub fn refuse_gnark_key(
    backend: &'static str,
    h_basis: snarkrs_formats::HBasis,
) -> Result<(), ProveError> {
    if h_basis == snarkrs_formats::HBasis::GnarkBitReversed {
        return Err(ProveError::Backend {
            backend,
            reason: "a gnark key carries no constraint matrices; prove it from A.w and B.w with \
                     `h_and_msms_from_rows`"
                .to_string(),
        });
    }
    Ok(())
}

/// A circuit whose witness-independent data is loaded and (on GPU) device-resident.
/// Must be safe to call from multiple threads against the same instance.
pub trait PreparedCircuit<C: Curve = Bn254>: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn n_vars(&self) -> usize;
    fn n_public(&self) -> usize;
    fn domain_size(&self) -> usize;
    /// Read-only key data for verification and host-side blinding/assembly (stage 11).
    ///
    /// Preserves `n_vars`, `n_public`, `domain_size`, the full `vk` (including `ic`), and
    /// `alpha_g1`, `beta_g1`, `beta_g2`, `delta_g1`, `delta_g2` from the prepared key.
    /// The dimensions agree with this circuit's corresponding accessors.
    ///
    /// Bulk storage (`coeffs` and the five query vectors) is backend-dependent and may
    /// be released after upload. This is not guaranteed to be a complete proving key
    /// reusable to prepare another backend; retain or reload the original key for that.
    fn key(&self) -> &ProvingKeyOf<C>;

    /// [`ProveError::WitnessLength`] unless `witness` has [`Self::n_vars`] entries. Every
    /// stage entry point checks it, as a circuit can be driven without [`prove::prove`].
    fn check_witness(&self, witness: &[C::ScalarField]) -> Result<(), ProveError> {
        check_witness_len(witness.len(), self.n_vars())
    }

    /// Refuses a gnark key on the zkey paths (`compute_h`, `msms`, `h_and_msms`), which
    /// gather from the key's matrices and take H on the odd coset: a gnark key has neither.
    fn refuse_gnark_key(&self) -> Result<(), ProveError> {
        refuse_gnark_key(self.backend_name(), self.key().h_basis)
    }

    /// Stages 0-4. Returns `H` evaluated on the coset, length `domain_size`.
    fn compute_h(
        &self,
        witness: &[C::ScalarField],
        t: &mut StageTimings,
    ) -> Result<HPolyOf<C>, ProveError>;

    /// Stages 5-9. `h` must be the value [`Self::compute_h`] returned on this same
    /// circuit; passing one from a different circuit is a caller error and backends are
    /// entitled to reject it.
    fn msms(
        &self,
        witness: &[C::ScalarField],
        h: &HPolyOf<C>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<C>, ProveError>;

    /// Stages 0-9 in one call, which is the shape [`prove::prove`] drives.
    ///
    /// Only stage 9's MSM reads `H`; stages 5-8 read the witness, which exists before
    /// `compute_h` starts. Whether starting them early buys anything is a property of
    /// the backend, not of the proof: on the CPU backend an overlapped schedule measured
    /// even with this sequential one, because work stealing already absorbs the witness
    /// MSMs into stage 9's idle capacity either way. So the default runs the two stage
    /// groups in sequence, and a backend that has somewhere concurrent to put stages 5-8
    /// overrides this; the Metal backend does, on its second command queue.
    fn h_and_msms(
        &self,
        witness: &[C::ScalarField],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<C>, ProveError> {
        let h = stage!("stages 0-4 compute_h (generic)", self.compute_h(witness, t))?;
        stage!("stages 5-9 msms (generic)", self.msms(witness, &h, t))
    }

    /// Stages 1-9 with stage 0 done by the caller: `a_rows[i]` and `b_rows[i]` are
    /// constraint `i`'s `A.w` and `B.w`, one per constraint and at most `domain_size` of
    /// them, and every row past their end is zero. This is how a gnark witness arrives, as
    /// the solver's own A and B vectors, and a gnark key has no matrices to gather from.
    ///
    /// The default refuses, so a backend that has not implemented it says so rather than
    /// proving something else.
    fn h_and_msms_from_rows(
        &self,
        witness: &[C::ScalarField],
        a_rows: &[C::ScalarField],
        b_rows: &[C::ScalarField],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<C>, ProveError> {
        let _ = (witness, a_rows, b_rows, t);
        Err(ProveError::Backend {
            backend: self.backend_name(),
            reason: "this backend does not prove from A.w and B.w rows".to_string(),
        })
    }

    /// `H` in host memory, copying it down if that is where it is not.
    ///
    /// **Debugging only**, and the default is the honest answer for a backend that has not
    /// implemented it: `None`, rather than a silent empty vector that would read as "H is
    /// fine" in a trace. Forcing the copy is the round trip [`HPoly`] exists to avoid, and
    /// [`crate::trace`] is the only caller.
    fn h_to_host(&self, h: &HPolyOf<C>) -> Option<Vec<C::ScalarField>> {
        h.to_host().map(<[C::ScalarField]>::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn device(tag: &'static str, data: Arc<dyn std::any::Any + Send + Sync>) -> HPoly {
        HPoly::Device { tag, len: 4, data }
    }

    #[test]
    fn require_handle_refuses_another_backends_handle() {
        let foreign = device("metal", Arc::new(7u32));
        match foreign.require_handle::<u32>("cuda").unwrap_err() {
            ProveError::Backend { backend, reason } => {
                assert_eq!(backend, "cuda");
                assert!(reason.contains("\"metal\""), "{reason}");
            }
            other => panic!("wrong error: {other}"),
        }
    }

    #[test]
    fn require_handle_accepts_own_handle_and_host_vectors() {
        let own = device("cuda", Arc::new(7u32));
        assert_eq!(own.require_handle::<u32>("cuda").unwrap(), Some(&7));
        let host = HPoly::Host(vec![]);
        assert!(host.require_handle::<u32>("cuda").unwrap().is_none());
    }

    #[test]
    fn require_handle_refuses_own_tag_over_the_wrong_payload() {
        let wrong = device("cuda", Arc::new("not a u32"));
        assert!(wrong.require_handle::<u32>("cuda").is_err());
    }
}
