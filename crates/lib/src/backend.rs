//! The proving backends by name: [`BackendKind`] says which there are, [`ProveCurve`] opens
//! one on a curve, and [`load_key`] reads a key for it.
//!
//! A backend this build lacks, or one whose device does not open, is an error that says which
//! ([`BackendError`]) and never a quiet fall back to the CPU: a benchmark that silently
//! measures another backend is worse than no number. [`crate::auto`] is what may choose, and
//! [`crate::fallback`] what may go to the CPU, and both report it.

use std::path::Path;

use snarkrs_field::{bls12_381::Bls12_381, Bn254};
use snarkrs_formats::{FormatError, ProvingKey};
use snarkrs_groth16::{cpu::CpuBackend, Backend, Groth16Curve, PreparedCircuit, ProveError};

use crate::auto::{Residency, Workload};
use crate::fallback::{Cause, Fallback};
use crate::Report;

/// A backend, compiled in or not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cpu,
    Wgpu,
    Metal,
    Cuda,
}

impl BackendKind {
    /// Every one, in the order `snarkrs speed` measures them and an even pair is settled.
    pub const ALL: [BackendKind; 4] = [
        BackendKind::Cpu,
        BackendKind::Metal,
        BackendKind::Cuda,
        BackendKind::Wgpu,
    ];

    /// Whether this build has it for this system. CUDA compiles on macOS, where no driver
    /// for it exists.
    pub const fn built(self) -> bool {
        match self {
            BackendKind::Cpu => true,
            BackendKind::Wgpu => cfg!(feature = "wgpu"),
            BackendKind::Metal => cfg!(all(feature = "metal", target_os = "macos")),
            BackendKind::Cuda => cfg!(all(feature = "cuda", not(target_os = "macos"))),
        }
    }

    /// The backend [`as_str`](Self::as_str) names.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.as_str() == name)
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Cpu => "cpu",
            BackendKind::Wgpu => "wgpu",
            BackendKind::Metal => "metal",
            BackendKind::Cuda => "cuda",
        }
    }
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A backend by name, or `auto`, which picks one per proof or ceremony step
/// ([`crate::auto`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendChoice {
    Auto,
    Named(BackendKind),
}

impl BackendChoice {
    /// The backend named, or `None` for `auto`.
    pub fn kind(self) -> Option<BackendKind> {
        match self {
            BackendChoice::Auto => None,
            BackendChoice::Named(kind) => Some(kind),
        }
    }

    pub fn as_str(&self) -> &'static str {
        self.kind().map_or("auto", |k| k.as_str())
    }
}

impl From<BackendKind> for BackendChoice {
    fn from(kind: BackendKind) -> Self {
        BackendChoice::Named(kind)
    }
}

impl std::fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `auto`, or a name [`BackendKind::from_name`] knows.
impl std::str::FromStr for BackendChoice {
    type Err = BackendError;

    fn from_str(name: &str) -> Result<Self, BackendError> {
        match name {
            "auto" => Ok(BackendChoice::Auto),
            _ => BackendKind::from_name(name)
                .map(BackendChoice::Named)
                .ok_or_else(|| BackendError::Unknown(name.to_string())),
        }
    }
}

/// Why a backend is not there. Each needs another fix, so each has a variant.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BackendError {
    #[error("unknown backend `{0}`: auto, cpu, wgpu, metal or cuda")]
    Unknown(String),
    /// The backend's feature is off. Each backend's feature has the backend's own name.
    #[error(
        "backend `{kind}` is unavailable: this binary was built WITHOUT the `{kind}` \
         feature. Rebuild with `cargo build --release --features {kind}`."
    )]
    NotBuilt { kind: BackendKind },
    /// `metal` is on and the target is not macOS.
    #[error(
        "backend `metal` is unavailable: the `metal` feature is enabled but this target \
         is not macOS, so snarkrs-metal compiled to nothing"
    )]
    NotMacos,
    /// Compiled in, and its device did not open or its kernels did not build.
    #[error("backend `{kind}` is unavailable: {reason}")]
    Open { kind: BackendKind, reason: String },
    /// Metal and wgpu on BN254, which prove from a zkey's matrices alone, and a gnark key has
    /// none.
    #[cfg(feature = "gnark")]
    #[error(
        "backend `{kind}` does not prove a gnark key on {curve}: the cpu and cuda backends do, \
         and every backend on BLS12-381"
    )]
    NoGnark {
        kind: BackendKind,
        curve: snarkrs_field::CurveId,
    },
    /// wgpu, which runs no ceremony command. On BN254 this is not a "yet": a ceremony kernel
    /// is a point scalar multiplication, which inlines the point operations three or more
    /// times over a 256-byte `Xyzz<Fq2>`, and that is exactly the shape WebKit 323560
    /// miscompiles on iOS.
    #[cfg(feature = "ceremony")]
    #[error("{}", ceremony::no_ceremony(*.curve, *.seam))]
    NoCeremony {
        curve: snarkrs_field::CurveId,
        seam: CeremonySeam,
    },
    /// The backend is here and has no kernel for the command.
    #[cfg(feature = "ceremony")]
    #[error(transparent)]
    Unimplemented(#[from] snarkrs_msm::AccelError),
    /// A contributor's secret key on a backend that would apply it in variable time.
    #[cfg(feature = "ceremony")]
    #[error("backend `{kind}` does not apply a secret key in constant time on {curve}")]
    NotConstantTime {
        kind: BackendKind,
        curve: snarkrs_field::CurveId,
    },
}

/// A compiled backend that failed to open its device or build its kernels.
#[cfg(any(
    feature = "wgpu",
    feature = "cuda",
    all(feature = "metal", target_os = "macos")
))]
fn unavailable(kind: BackendKind, e: impl std::fmt::Display) -> BackendError {
    BackendError::Open {
        kind,
        reason: e.to_string(),
    }
}

/// The feature is off, or it is on and the target is not macOS. Two different fixes, so
/// two different errors, for the provers and the ceremony constructors alike.
#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn no_metal() -> BackendError {
    match cfg!(feature = "metal") {
        true => BackendError::NotMacos,
        false => BackendError::NotBuilt {
            kind: BackendKind::Metal,
        },
    }
}

/// A curve proved on by [`BackendKind`]. [`crate::on_curve`] picks one at run time.
pub trait ProveCurve: Groth16Curve {
    /// The backend `kind` names, or why there is none. `constant_work` is fixed-work MSM
    /// scheduling, which is not a constant-time guarantee; see each backend's work-mode
    /// contract.
    ///
    /// This is the expensive constructor (it opens the device and builds the kernels), so it
    /// belongs before a proving loop and never in one. [`Backend::prepare`] then takes the
    /// key.
    fn backend(
        kind: BackendKind,
        constant_work: bool,
    ) -> Result<Box<dyn Backend<Self>>, BackendError>;

    /// [`Self::backend`] where `kind` loads a key in one pass ([`OnePassLoad`]), which are
    /// Metal on BN254 and the CPU on BLS12-381; `None` where it has no such load and the caller loads the key and
    /// prepares it.
    fn one_pass(
        kind: BackendKind,
        constant_work: bool,
    ) -> Result<Option<Box<dyn OnePassLoad<Self>>>, BackendError> {
        let _ = (kind, constant_work);
        Ok(None)
    }

    /// What [`crate::auto`] picks for `work` with no profile of this machine to go by.
    fn auto_rule(work: &Workload, residency: Residency, threads: usize) -> BackendKind;
}

impl ProveCurve for Bn254 {
    fn backend(kind: BackendKind, constant_work: bool) -> Result<Box<dyn Backend>, BackendError> {
        match kind {
            BackendKind::Cpu if constant_work => Ok(Box::new(CpuBackend::<Bn254>::constant_work())),
            BackendKind::Cpu => Ok(Box::new(CpuBackend::<Bn254>::new())),
            BackendKind::Wgpu => wgpu(constant_work),
            BackendKind::Metal => metal(constant_work),
            BackendKind::Cuda => cuda(constant_work),
        }
    }

    fn one_pass(
        kind: BackendKind,
        constant_work: bool,
    ) -> Result<Option<Box<dyn OnePassLoad>>, BackendError> {
        match kind {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            BackendKind::Metal => Ok(Some(Box::new(metal_backend(constant_work)?))),
            _ => {
                let _ = constant_work;
                Ok(None)
            }
        }
    }

    fn auto_rule(work: &Workload, residency: Residency, threads: usize) -> BackendKind {
        crate::auto::bn_rule(work, residency, threads)
    }
}

impl ProveCurve for Bls12_381 {
    fn backend(
        kind: BackendKind,
        constant_work: bool,
    ) -> Result<Box<dyn Backend<Self>>, BackendError> {
        match kind {
            BackendKind::Cpu if constant_work => {
                Ok(Box::new(CpuBackend::<Bls12_381>::constant_work()))
            }
            BackendKind::Cpu => Ok(Box::new(CpuBackend::<Bls12_381>::new())),
            BackendKind::Wgpu => bls_wgpu(constant_work),
            BackendKind::Metal => bls_metal(constant_work),
            BackendKind::Cuda => bls_cuda(constant_work),
        }
    }

    fn one_pass(
        kind: BackendKind,
        constant_work: bool,
    ) -> Result<Option<Box<dyn OnePassLoad<Self>>>, BackendError> {
        Ok(match kind {
            BackendKind::Cpu if constant_work => {
                Some(Box::new(CpuBackend::<Bls12_381>::constant_work()))
            }
            BackendKind::Cpu => Some(Box::new(CpuBackend::<Bls12_381>::new())),
            _ => None,
        })
    }

    /// The first of [`bls_auto_order`](crate::auto::bls_auto_order), else the CPU, which is
    /// also all constant work gets. The crossovers were measured one proof per process, and a
    /// resident key only moves them further from the CPU, so `residency` is not weighed.
    fn auto_rule(work: &Workload, _: Residency, threads: usize) -> BackendKind {
        let order = crate::auto::bls_auto_order(
            work.domain_size,
            work.cpu_points(),
            threads,
            work.constant_work,
            crate::auto::sound(BackendKind::Metal),
            BackendKind::Cuda.built(),
        );
        order.first().copied().unwrap_or(BackendKind::Cpu)
    }
}

/// `wgpu` compiles on every target this workspace supports and picks a native backend
/// (Metal, Vulkan, DX12) at run time, so there is no "wrong operating system" arm: either the
/// feature is off, or it is on and the machine either has an adapter or does not. CUDA is the
/// same: `cudarc`'s `dynamic-loading` compiles anywhere and resolves `libcuda` and `libnvrtc`
/// with `dlopen` at run time.
#[cfg(feature = "wgpu")]
fn wgpu(constant_work: bool) -> Result<Box<dyn Backend>, BackendError> {
    let made = match constant_work {
        true => snarkrs_wgpu::WgpuProver::constant_work(),
        false => snarkrs_wgpu::WgpuProver::new(),
    };
    Ok(Box::new(
        made.map_err(|e| unavailable(BackendKind::Wgpu, e))?,
    ))
}

#[cfg(feature = "wgpu")]
fn bls_wgpu(constant_work: bool) -> Result<Box<dyn Backend<Bls12_381>>, BackendError> {
    use snarkrs_wgpu::bls12_381::BlsWgpuProver;
    let made = match constant_work {
        true => BlsWgpuProver::constant_work(),
        false => BlsWgpuProver::new(),
    };
    Ok(Box::new(
        made.map_err(|e| unavailable(BackendKind::Wgpu, e))?,
    ))
}

#[cfg(not(feature = "wgpu"))]
fn wgpu(_: bool) -> Result<Box<dyn Backend>, BackendError> {
    Err(BackendError::NotBuilt {
        kind: BackendKind::Wgpu,
    })
}

#[cfg(not(feature = "wgpu"))]
fn bls_wgpu(_: bool) -> Result<Box<dyn Backend<Bls12_381>>, BackendError> {
    Err(BackendError::NotBuilt {
        kind: BackendKind::Wgpu,
    })
}

#[cfg(feature = "cuda")]
fn cuda(constant_work: bool) -> Result<Box<dyn Backend>, BackendError> {
    let made = match constant_work {
        true => snarkrs_cuda::CudaBackend::constant_work(),
        false => snarkrs_cuda::CudaBackend::new(),
    };
    Ok(Box::new(
        made.map_err(|e| unavailable(BackendKind::Cuda, e))?,
    ))
}

#[cfg(feature = "cuda")]
fn bls_cuda(constant_work: bool) -> Result<Box<dyn Backend<Bls12_381>>, BackendError> {
    use snarkrs_cuda::bls12_381::BlsCudaBackend;
    let made = match constant_work {
        true => BlsCudaBackend::constant_work(),
        false => BlsCudaBackend::new(),
    };
    Ok(Box::new(
        made.map_err(|e| unavailable(BackendKind::Cuda, e))?,
    ))
}

#[cfg(not(feature = "cuda"))]
fn cuda(_: bool) -> Result<Box<dyn Backend>, BackendError> {
    Err(BackendError::NotBuilt {
        kind: BackendKind::Cuda,
    })
}

#[cfg(not(feature = "cuda"))]
fn bls_cuda(_: bool) -> Result<Box<dyn Backend<Bls12_381>>, BackendError> {
    Err(BackendError::NotBuilt {
        kind: BackendKind::Cuda,
    })
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn metal_backend(constant_work: bool) -> Result<snarkrs_metal::MetalBackend, BackendError> {
    match constant_work {
        true => snarkrs_metal::MetalBackend::constant_work(),
        false => snarkrs_metal::MetalBackend::new(),
    }
    .map_err(|e| unavailable(BackendKind::Metal, e))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn metal(constant_work: bool) -> Result<Box<dyn Backend>, BackendError> {
    Ok(Box::new(metal_backend(constant_work)?))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn bls_metal(constant_work: bool) -> Result<Box<dyn Backend<Bls12_381>>, BackendError> {
    use snarkrs_metal::bls12_381::BlsMetalBackend;
    let made = match constant_work {
        true => BlsMetalBackend::constant_work(),
        false => BlsMetalBackend::new(),
    };
    Ok(Box::new(
        made.map_err(|e| unavailable(BackendKind::Metal, e))?,
    ))
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn metal(_: bool) -> Result<Box<dyn Backend>, BackendError> {
    Err(no_metal())
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn bls_metal(_: bool) -> Result<Box<dyn Backend<Bls12_381>>, BackendError> {
    Err(no_metal())
}

/// A key that did not load, or that its backend refused.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    #[error(transparent)]
    Key(#[from] FormatError),
    /// [`ProveError::DeviceMemory`] for a key the device has no room for.
    #[error(transparent)]
    Prove(#[from] ProveError),
    #[error(transparent)]
    Backend(#[from] BackendError),
}

/// A backend that reads a key file straight into its own buffers: [`ProvingKey::load`]
/// and [`Backend::prepare`] in one pass, with every check `load` makes.
pub trait OnePassLoad<C: Groth16Curve = Bn254>: Send + Sync {
    fn name(&self) -> &'static str;
    /// A key the device has no room for fails with [`ProveError::DeviceMemory`], as it does
    /// in `prepare`.
    fn load(&self, zkey: &Path) -> Result<Box<dyn PreparedCircuit<C>>, LoadError>;
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl OnePassLoad for snarkrs_metal::MetalBackend {
    fn name(&self) -> &'static str {
        Backend::name(self)
    }

    fn load(&self, zkey: &Path) -> Result<Box<dyn PreparedCircuit>, LoadError> {
        match snarkrs_metal::MetalBackend::load(self, zkey) {
            Ok(circuit) => Ok(Box::new(circuit)),
            Err(snarkrs_metal::LoadError::Key(e)) => Err(e.into()),
            Err(snarkrs_metal::LoadError::Prove(e)) => Err(e.into()),
            // The type is non_exhaustive.
            Err(e) => Err(LoadError::Prove(ProveError::Backend {
                backend: "metal",
                reason: e.to_string(),
            })),
        }
    }
}

impl OnePassLoad<Bls12_381> for CpuBackend<Bls12_381> {
    fn name(&self) -> &'static str {
        Backend::name(self)
    }

    fn load(&self, zkey: &Path) -> Result<Box<dyn PreparedCircuit<Bls12_381>>, LoadError> {
        CpuBackend::<Bls12_381>::load(self, zkey).map_err(|e| match e {
            snarkrs_groth16::LoadError::Key(e) => e.into(),
            snarkrs_groth16::LoadError::Prove(e) => e.into(),
            // The type is non_exhaustive.
            e => LoadError::Prove(ProveError::Backend {
                backend: "bls-cpu",
                reason: e.to_string(),
            }),
        })
    }
}

/// What a zkey is read into for proving: the key, for a backend to prepare, or the circuit
/// itself where the backend loads a key in one pass ([`OnePassLoad`]).
pub enum Key<C: ProveCurve> {
    Loaded(Box<ProvingKey<C>>),
    Prepared(Box<dyn PreparedCircuit<C>>),
}

impl<C: ProveCurve> Key<C> {
    pub fn n_public(&self) -> usize {
        match self {
            Key::Loaded(pk) => pk.n_public,
            Key::Prepared(circuit) => circuit.n_public(),
        }
    }

    pub fn n_vars(&self) -> usize {
        match self {
            Key::Loaded(pk) => pk.n_vars,
            Key::Prepared(circuit) => circuit.n_vars(),
        }
    }
}

/// The one-pass load of `backend` on `C` ([`ProveCurve::one_pass`]). `None` for `auto`,
/// which needs the key and the witness to choose, and under `subgroup_check`: the one-pass
/// load makes every check [`ProvingKey::load`] makes but that one, so the key is loaded, then
/// prepared.
#[allow(clippy::type_complexity)]
pub fn one_pass_of<C: ProveCurve>(
    backend: Option<BackendKind>,
    constant_work: bool,
    subgroup_check: bool,
) -> Result<Option<Box<dyn OnePassLoad<C>>>, BackendError> {
    match backend {
        Some(kind) if !subgroup_check => C::one_pass(kind, constant_work),
        _ => Ok(None),
    }
}

/// `zkey` loaded for a backend to prepare, with the subgroup check under `subgroup_check`.
pub fn read_key<C: ProveCurve>(
    zkey: &Path,
    subgroup_check: bool,
) -> Result<ProvingKey<C>, FormatError> {
    match subgroup_check {
        true => ProvingKey::<C>::load_subgroup_checked(zkey),
        false => ProvingKey::<C>::load(zkey),
    }
}

/// `zkey` read for proving: through `one_pass` where the backend has one ([`one_pass_of`]),
/// else by [`read_key`], for the caller to prepare at its own point.
///
/// With a `fallback` a key the one-pass device has no room for goes to the CPU, prepared with
/// `constant_work`'s scheduling, and the step is reported there. Without one it is
/// [`ProveError::DeviceMemory`].
pub fn load_key<C: ProveCurve>(
    zkey: &Path,
    one_pass: Option<&dyn OnePassLoad<C>>,
    subgroup_check: bool,
    fallback: Option<Report<'_>>,
    constant_work: bool,
) -> Result<Key<C>, LoadError> {
    let Some(one_pass) = one_pass else {
        return Ok(Key::Loaded(Box::new(read_key(zkey, subgroup_check)?)));
    };
    match (one_pass.load(zkey), fallback) {
        (Err(LoadError::Prove(e @ ProveError::DeviceMemory { .. })), Some(report)) => {
            let backend = one_pass.name();
            let cause = Cause::DeviceMemory(e.to_string());
            report(crate::Event::Fallback(Fallback::Refused { backend, cause }));
            let cpu = C::backend(BackendKind::Cpu, constant_work)?;
            Ok(Key::Prepared(cpu.prepare(read_key(zkey, subgroup_check)?)?))
        }
        (loaded, _) => loaded.map(Key::Prepared),
    }
}

#[cfg(feature = "ceremony")]
pub use ceremony::{ceremony_backend_kind, CeremonyBackends, CeremonySeam};

#[cfg(feature = "ceremony")]
mod ceremony {
    use super::*;
    use snarkrs_ceremony::{BlsCeremony, CeremonyCurve, CpuGroupFft, CpuKeyScale};
    use snarkrs_field::CurveId;
    use snarkrs_msm::bls12_381::{BlsGroupFft, BlsMsmBackend};
    use snarkrs_msm::{AccelError, CheckedGroupFft, CpuMsm, GroupFft, KeyScale, MsmBackend};

    /// The primitive a ceremony command needs, which decides which backends can serve it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum CeremonySeam {
        Msm,
        GroupFft,
        KeyScale,
    }

    pub(super) fn no_ceremony(curve: CurveId, seam: CeremonySeam) -> String {
        if curve == CurveId::Bn254 {
            return "backend `wgpu` is unavailable for the ceremony: these kernels are Metal \
                    and CUDA only, because a scalar-multiplication ladder is the shape WebKit \
                    323560 miscompiles."
                .into();
        }
        let what = match seam {
            CeremonySeam::Msm => "its multiexp",
            CeremonySeam::GroupFft => "its group FFT",
            CeremonySeam::KeyScale => "its key scaling",
        };
        format!(
            "backend `wgpu` is unavailable for the ceremony on {}: {what} runs on the cpu, \
             metal and cuda backends.",
            curve.snarkjs_name()
        )
    }

    /// Which backend serves `seam` on BN254, without opening a device: `kind` itself or why
    /// not. A compiled backend can still fail to open.
    pub fn ceremony_backend_kind(
        kind: BackendKind,
        seam: CeremonySeam,
    ) -> Result<BackendKind, BackendError> {
        match kind {
            BackendKind::Cpu => Ok(kind),
            BackendKind::Wgpu => Err(BackendError::NoCeremony {
                curve: CurveId::Bn254,
                seam,
            }),
            BackendKind::Cuda if !cfg!(feature = "cuda") => Err(BackendError::NotBuilt { kind }),
            BackendKind::Cuda if seam == CeremonySeam::KeyScale => Err(no_cuda_key_scale()),
            BackendKind::Cuda => Ok(kind),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            BackendKind::Metal => Ok(kind),
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            BackendKind::Metal => Err(no_metal()),
        }
    }

    /// Saying "not built in" when the feature *is* on would send someone to rebuild a binary
    /// that already has everything it is going to get.
    fn no_cuda_key_scale() -> BackendError {
        BackendError::Unimplemented(AccelError::Unimplemented {
            backend: "cuda",
            reason: "snarkrs-cuda implements the prover, the `setup` MSM and the \
                     `ptau prepare` group FFT; the contribute and beacon apply-key has no \
                     CUDA kernel on bn254 yet",
        })
    }

    /// A curve the ceremony runs on by [`BackendKind`]: the engine behind each seam on a
    /// backend, or the error that says why it has none. Every backend writes the same bytes.
    /// [`Auto::step`](crate::auto::Auto::step) opens one by name or by `auto`.
    pub trait CeremonyBackends: CeremonyCurve {
        /// The batch apply-key behind every contribute and beacon command. A backend is
        /// refused here unless it applies a secret key in constant time: the CPU and Metal,
        /// and CUDA on BLS12-381 alone.
        fn key_scale(kind: BackendKind) -> Result<Box<dyn KeyScale<Self>>, BackendError>;

        /// The group inverse FFT behind `ptau prepare` and `ptau convert`.
        fn group_fft(kind: BackendKind) -> Result<Box<Self::GroupFft<'static>>, BackendError>;

        /// The multiexp behind `setup` and `zkey verify r1cs`'s recompute.
        fn msm(kind: BackendKind) -> Result<Box<Self::Msm<'static>>, BackendError>;
    }

    impl CeremonyBackends for Bn254 {
        fn key_scale(kind: BackendKind) -> Result<Box<dyn KeyScale>, BackendError> {
            match ceremony_backend_kind(kind, CeremonySeam::KeyScale)? {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                BackendKind::Metal => Ok(Box::new(
                    snarkrs_metal::MetalKeyScale::new().map_err(|e| unavailable(kind, e))?,
                )),
                BackendKind::Cpu => Ok(Box::new(CpuKeyScale)),
                kind => Err(BackendError::NotBuilt { kind }),
            }
        }

        fn group_fft(kind: BackendKind) -> Result<Box<dyn GroupFft>, BackendError> {
            let fft: Box<dyn GroupFft> = match ceremony_backend_kind(kind, CeremonySeam::GroupFft)?
            {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                BackendKind::Metal => {
                    Box::new(snarkrs_metal::MetalGroupFft::new().map_err(|e| unavailable(kind, e))?)
                }
                #[cfg(feature = "cuda")]
                BackendKind::Cuda => {
                    Box::new(snarkrs_cuda::CudaGroupFft::new().map_err(|e| unavailable(kind, e))?)
                }
                BackendKind::Cpu => Box::new(CpuGroupFft),
                kind => return Err(BackendError::NotBuilt { kind }),
            };
            Ok(Box::new(CheckedGroupFft(fft)))
        }

        fn msm(kind: BackendKind) -> Result<Box<dyn MsmBackend>, BackendError> {
            match ceremony_backend_kind(kind, CeremonySeam::Msm)? {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                BackendKind::Metal => Ok(Box::new(
                    snarkrs_metal::MetalMsmBackend::new().map_err(|e| unavailable(kind, e))?,
                )),
                #[cfg(feature = "cuda")]
                BackendKind::Cuda => Ok(Box::new(
                    snarkrs_cuda::CudaMsmBackend::new().map_err(|e| unavailable(kind, e))?,
                )),
                BackendKind::Cpu => Ok(Box::new(CpuMsm::new())),
                kind => Err(BackendError::NotBuilt { kind }),
            }
        }
    }

    impl CeremonyBackends for Bls12_381 {
        fn key_scale(kind: BackendKind) -> Result<Box<dyn KeyScale<Self>>, BackendError> {
            match kind {
                BackendKind::Cpu => Ok(Box::new(BlsCeremony)),
                BackendKind::Metal => Ok(bls_metal()?),
                BackendKind::Cuda => Ok(bls_cuda()?),
                BackendKind::Wgpu => Err(bls_wgpu(CeremonySeam::KeyScale)),
            }
        }

        fn group_fft(kind: BackendKind) -> Result<Box<dyn BlsGroupFft>, BackendError> {
            match kind {
                BackendKind::Cpu => Ok(Box::new(BlsCeremony)),
                BackendKind::Metal => Ok(bls_metal()?),
                BackendKind::Cuda => Ok(bls_cuda()?),
                BackendKind::Wgpu => Err(bls_wgpu(CeremonySeam::GroupFft)),
            }
        }

        fn msm(kind: BackendKind) -> Result<Box<dyn BlsMsmBackend>, BackendError> {
            match kind {
                BackendKind::Cpu => Ok(Box::new(BlsCeremony)),
                BackendKind::Metal => Ok(bls_metal()?),
                BackendKind::Cuda => Ok(bls_cuda()?),
                BackendKind::Wgpu => Err(bls_wgpu(CeremonySeam::Msm)),
            }
        }
    }

    fn bls_wgpu(seam: CeremonySeam) -> BackendError {
        BackendError::NoCeremony {
            curve: CurveId::Bls12_381,
            seam,
        }
    }

    /// The Metal engine, one per command: it compiles its library on construction.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    type BlsMetalEngine = snarkrs_metal::bls12_381::ceremony::BlsMetalCeremony;
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    type BlsMetalEngine = BlsCeremony;

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn bls_metal() -> Result<Box<BlsMetalEngine>, BackendError> {
        let made = BlsMetalEngine::new().map_err(|e| unavailable(BackendKind::Metal, e))?;
        Ok(Box::new(made))
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    fn bls_metal() -> Result<Box<BlsMetalEngine>, BackendError> {
        Err(no_metal())
    }

    /// The CUDA engine, one per command: it compiles (or loads from the cache) the BLS unit
    /// on construction.
    #[cfg(feature = "cuda")]
    type BlsCudaEngine = snarkrs_cuda::bls12_381::BlsCudaCeremony;
    #[cfg(not(feature = "cuda"))]
    type BlsCudaEngine = BlsCeremony;

    #[cfg(feature = "cuda")]
    fn bls_cuda() -> Result<Box<BlsCudaEngine>, BackendError> {
        let made = BlsCudaEngine::new().map_err(|e| unavailable(BackendKind::Cuda, e))?;
        Ok(Box::new(made))
    }

    #[cfg(not(feature = "cuda"))]
    fn bls_cuda() -> Result<Box<BlsCudaEngine>, BackendError> {
        Err(BackendError::NotBuilt {
            kind: BackendKind::Cuda,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use BackendKind::{Cpu, Cuda, Metal, Wgpu};

    /// Every backend has a spelling in the CSV and on the command line, and they have to be
    /// the same string: `bench/results/history.csv` is keyed on it and a row written as
    /// "webgpu" would never join a row written as "wgpu".
    #[test]
    fn every_backend_kind_has_a_stable_name() {
        for (kind, want) in [
            (Cpu, "cpu"),
            (Wgpu, "wgpu"),
            (Metal, "metal"),
            (Cuda, "cuda"),
        ] {
            assert_eq!(kind.as_str(), want);
            assert_eq!(BackendKind::from_name(want), Some(kind));
            assert_eq!(want.parse::<BackendChoice>().unwrap(), kind.into());
        }
        assert_eq!(
            "auto".parse::<BackendChoice>().unwrap(),
            BackendChoice::Auto
        );
        assert_eq!(BackendChoice::Auto.as_str(), "auto");
        let e = "webgpu".parse::<BackendChoice>().unwrap_err();
        assert!(matches!(e, BackendError::Unknown(_)), "{e}");
    }

    /// The CPU opens on any machine, and a backend this build lacks is an error that names
    /// the feature or the target, never another backend.
    #[test]
    fn a_backend_opens_or_says_why_not() {
        fn check<C: ProveCurve>() {
            for constant_work in [false, true] {
                assert!(C::backend(Cpu, constant_work).is_ok());
                let one_pass = C::one_pass(Cpu, constant_work).unwrap();
                assert_eq!(
                    one_pass.is_some(),
                    C::ID == snarkrs_field::CurveId::Bls12_381
                );
                for (kind, feature) in [
                    (Wgpu, cfg!(feature = "wgpu")),
                    (Metal, cfg!(feature = "metal")),
                    (Cuda, cfg!(feature = "cuda")),
                ] {
                    let e = match C::backend(kind, constant_work) {
                        Ok(b) => {
                            assert!(b.name().contains(kind.as_str()), "{}", b.name());
                            continue;
                        }
                        Err(e) => e,
                    };
                    match e {
                        BackendError::NotBuilt { kind: k } => assert!(!feature && k == kind),
                        BackendError::NotMacos => assert!(feature && kind == Metal),
                        BackendError::Open { kind: k, .. } => assert!(feature && k == kind),
                        _ => panic!("{e}"),
                    }
                    let e = e.to_string();
                    assert!(
                        e.contains(&format!("backend `{kind}` is unavailable")),
                        "{e}"
                    );
                }
            }
        }
        check::<Bn254>();
        check::<Bls12_381>();
    }

    /// Every seam needs a CPU implementation, because it is the file every accelerated run is
    /// `cmp`'d against and the only one already held against snarkjs byte for byte; wgpu has
    /// none, built or not; and no key scale opens where the key would be applied in variable
    /// time.
    #[cfg(feature = "ceremony")]
    #[test]
    fn a_ceremony_seam_opens_on_the_backends_that_have_it() {
        use snarkrs_field::CurveId;
        fn check<C: CeremonyBackends>() {
            assert!(C::key_scale(Cpu).is_ok() && C::group_fft(Cpu).is_ok() && C::msm(Cpu).is_ok());
            for e in [
                C::key_scale(Wgpu).err(),
                C::group_fft(Wgpu).err(),
                C::msm(Wgpu).err(),
            ] {
                let e = e.unwrap();
                assert!(matches!(e, BackendError::NoCeremony { curve, .. } if curve == C::ID));
                assert!(e.to_string().contains("for the ceremony"), "{e}");
            }
            for kind in BackendKind::ALL.into_iter().filter(|k| !k.built()) {
                assert!(C::key_scale(kind).is_err(), "{kind}");
            }
        }
        check::<Bn254>();
        check::<Bls12_381>();
        let e = Bn254::key_scale(Cuda).err().unwrap();
        match cfg!(feature = "cuda") {
            true => assert!(e.to_string().contains("no CUDA kernel on bn254"), "{e}"),
            false => assert!(matches!(e, BackendError::NotBuilt { kind: Cuda })),
        }
        for seam in [
            CeremonySeam::Msm,
            CeremonySeam::GroupFft,
            CeremonySeam::KeyScale,
        ] {
            assert_eq!(ceremony_backend_kind(Cpu, seam).unwrap(), Cpu);
            let e = ceremony_backend_kind(Wgpu, seam).unwrap_err();
            let want = seam;
            assert!(matches!(
                e,
                BackendError::NoCeremony { curve: CurveId::Bn254, seam } if seam == want
            ));
        }
    }
}
