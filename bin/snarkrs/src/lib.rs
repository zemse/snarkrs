//! Everything `snarkrs` does, and the snarkjs command line itself: [`run`] is the whole
//! binary, for a host that embeds it.
//!
//! Split out of `main.rs` so the JSON encoding and the benchmark can be tested directly
//! instead of only through the process boundary.

mod app;
pub mod artifacts;
pub mod auto;
pub mod bench;
pub mod cli;
// clap prints these doc comments as the help text, where `<MiB>` and `<POWER>` are
// placeholders rather than HTML.
#[allow(rustdoc::invalid_html_tags)]
mod commands;
pub mod curve;
pub mod fallback;
#[cfg(feature = "cuda")]
pub mod fftbench;
mod interrupt;
pub mod json;
pub mod log;
pub mod profile;
mod progress;
pub mod publish;
pub mod speed;

pub use app::{run, run_embedded};

use anyhow::{Context, Result};
use snarkrs_field::{bls12_381::Bls12_381, Bn254, CurveId};
use snarkrs_groth16::Backend;
use snarkrs_lib::backend::{self, BackendChoice, BackendError, CeremonyBackends, ProveCurve};
use snarkrs_msm::bls12_381::{BlsGroupFft, BlsMsmBackend};
use snarkrs_msm::{GroupFft, KeyScale, MsmBackend};

pub use snarkrs_lib::backend::{BackendKind, CeremonySeam, Key, OnePassLoad};

/// Whether CPUID reports BMI2 (leaf 7 EBX bit 8) and ADX (bit 19), given the highest
/// basic leaf and leaf 7 subleaf 0's EBX.
pub fn adx_bmi2(max_leaf: u32, leaf7_ebx: u32) -> bool {
    max_leaf >= 7 && leaf7_ebx & (1 << 8) != 0 && leaf7_ebx & (1 << 19) != 0
}

/// Whether this CPU has ADX and BMI2. Raw CPUID, because `is_x86_feature_detected!` folds to
/// `true` when the feature is enabled at compile time, which is exactly the build that asks.
#[cfg(target_arch = "x86_64")]
// Older toolchains declare the cpuid intrinsics unsafe and newer ones do not.
#[allow(unused_unsafe)]
pub fn cpu_has_adx_bmi2() -> bool {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    // SAFETY: every x86_64 CPU has CPUID, and leaf 7 is read only when leaf 0 lists it.
    let (max_leaf, leaf7_ebx) = unsafe {
        let max_leaf = __cpuid(0).eax;
        let ebx = if max_leaf >= 7 {
            __cpuid_count(7, 0).ebx
        } else {
            0
        };
        (max_leaf, ebx)
    };
    adx_bmi2(max_leaf, leaf7_ebx)
}

/// The names clap takes for a [`BackendKind`], which is not this crate's to derive them on.
pub(crate) fn backend_kinds() -> impl clap::builder::TypedValueParser<Value = BackendKind> {
    use clap::builder::{PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(["cpu", "wgpu", "metal", "cuda"])
        .map(|name| BackendKind::from_name(&name).expect("one of the names above"))
}

/// `--backend` of `groth16 prove`, `fullprove` and `bench`: one backend, or `auto`, which
/// picks one per proof ([`auto`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ProveBackend {
    Auto,
    Cpu,
    Wgpu,
    Metal,
    Cuda,
}

impl ProveBackend {
    /// The backend named on the command line, or `None` for `auto`.
    pub fn kind(self) -> Option<BackendKind> {
        match self {
            ProveBackend::Auto => None,
            ProveBackend::Cpu => Some(BackendKind::Cpu),
            ProveBackend::Wgpu => Some(BackendKind::Wgpu),
            ProveBackend::Metal => Some(BackendKind::Metal),
            ProveBackend::Cuda => Some(BackendKind::Cuda),
        }
    }

    pub fn as_str(&self) -> &'static str {
        self.kind().map_or("auto", |k| k.as_str())
    }
}

impl From<ProveBackend> for BackendChoice {
    fn from(backend: ProveBackend) -> Self {
        backend.kind().map_or(BackendChoice::Auto, Into::into)
    }
}

/// Construct a backend, or explain precisely why it cannot exist in this binary
/// ([`ProveCurve::backend`] on BN254).
pub fn make_backend(kind: BackendKind) -> Result<Box<dyn Backend>> {
    Ok(Bn254::backend(kind, false)?)
}

/// [`make_backend`] with fixed-work MSM scheduling behind `prove --constant-work`.
/// This is not a constant-time guarantee; see each backend's work-mode contract.
pub fn make_constant_work_backend(kind: BackendKind) -> Result<Box<dyn Backend>> {
    Ok(Bn254::backend(kind, true)?)
}

/// [`ProveCurve::one_pass`] on BN254.
pub fn one_pass_backend(
    kind: BackendKind,
    constant_work: bool,
) -> Result<Option<Box<dyn OnePassLoad>>> {
    Ok(Bn254::one_pass(kind, constant_work)?)
}

/// [`snarkrs_lib::backend::one_pass_of`].
pub fn one_pass_of<C: ProveCurve>(
    backend: Option<BackendKind>,
    constant_work: bool,
    subgroup_check: bool,
) -> Result<Option<Box<dyn OnePassLoad<C>>>> {
    let one_pass = backend::one_pass_of(backend, constant_work, subgroup_check);
    Ok(one_pass?)
}

/// [`snarkrs_lib::backend::read_key`]; an error names the key by `context`.
pub fn read_key<C: ProveCurve>(
    zkey: &std::path::Path,
    subgroup_check: bool,
    context: &dyn Fn() -> String,
) -> Result<snarkrs_formats::ProvingKey<C>> {
    backend::read_key(zkey, subgroup_check).with_context(context)
}

/// `zkey` read for proving ([`snarkrs_lib::backend::load_key`]), as `bench` and `trace` read
/// it, a fall back to the CPU under `fallback` as a warning. `bench` never falls back: a
/// benchmark that silently measures another backend is worse than no number.
pub fn load_key<C: ProveCurve>(
    zkey: &std::path::Path,
    one_pass: Option<&dyn OnePassLoad<C>>,
    subgroup_check: bool,
    fallback: bool,
    constant_work: bool,
    context: &dyn Fn() -> String,
) -> Result<Key<C>> {
    let report: snarkrs_lib::Report = &log::event;
    let fallback = fallback.then_some(report);
    backend::load_key(zkey, one_pass, subgroup_check, fallback, constant_work).with_context(context)
}

/// A backend error with the flags that would do instead, where there are any.
pub(crate) fn hinted(e: BackendError) -> anyhow::Error {
    match e {
        BackendError::NoCeremony {
            curve: CurveId::Bn254,
            ..
        } => anyhow::anyhow!("{e} Use `--backend cpu` or `--backend metal`."),
        BackendError::NoCeremony { .. } => {
            anyhow::anyhow!("{e} Use `--backend cpu`, `--backend metal` or `--backend cuda`.")
        }
        e => e.into(),
    }
}

/// Selection without opening a device, on BN254. A compiled backend can still fail to
/// initialise.
pub fn ceremony_backend_kind(kind: BackendKind, seam: CeremonySeam) -> Result<BackendKind> {
    backend::ceremony_backend_kind(kind, seam).map_err(hinted)
}

/// The MSM behind `setup` and the two same-ratio checks ([`CeremonyBackends::msm`]).
pub fn msm_backend(kind: BackendKind) -> Result<Box<dyn MsmBackend>> {
    Bn254::msm(kind).map_err(hinted)
}

/// The group inverse FFT behind `ptau prepare` ([`CeremonyBackends::group_fft`]).
pub fn fft_backend(kind: BackendKind) -> Result<Box<dyn GroupFft>> {
    Bn254::group_fft(kind).map_err(hinted)
}

/// The batch apply-key behind every contribute and beacon command
/// ([`CeremonyBackends::key_scale`]).
pub fn key_backend(kind: BackendKind) -> Result<Box<dyn KeyScale>> {
    Bn254::key_scale(kind).map_err(hinted)
}

/// [`msm_backend`] on BLS12-381.
pub fn bls_msm_backend(kind: BackendKind) -> Result<Box<dyn BlsMsmBackend>> {
    Bls12_381::msm(kind).map_err(hinted)
}

/// [`fft_backend`] on BLS12-381.
pub fn bls_fft_backend(kind: BackendKind) -> Result<Box<dyn BlsGroupFft>> {
    Bls12_381::group_fft(kind).map_err(hinted)
}

/// [`key_backend`] on BLS12-381.
pub fn bls_key_backend(kind: BackendKind) -> Result<Box<dyn KeyScale<Bls12_381>>> {
    Bls12_381::key_scale(kind).map_err(hinted)
}

/// `--backend` of the ceremony commands: one backend, or `auto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CeremonyKind {
    Auto,
    Cpu,
    Wgpu,
    Metal,
    Cuda,
}

impl CeremonyKind {
    /// The backend named, or `None` for `auto`.
    pub fn named(self) -> Option<BackendKind> {
        match self {
            CeremonyKind::Auto => None,
            CeremonyKind::Cpu => Some(BackendKind::Cpu),
            CeremonyKind::Wgpu => Some(BackendKind::Wgpu),
            CeremonyKind::Metal => Some(BackendKind::Metal),
            CeremonyKind::Cuda => Some(BackendKind::Cuda),
        }
    }
}

impl From<CeremonyKind> for BackendChoice {
    fn from(backend: CeremonyKind) -> Self {
        backend.named().map_or(BackendChoice::Auto, Into::into)
    }
}

/// Machine identification for the benchmark CSV.
///
/// `os` and `arch` are reported the way Python's `platform` module reports them, not the
/// way Rust's `std::env::consts` does, so rows written here and rows written by
/// `bench/scripts/run-comparison.py` land in the same CSV without two spellings of the
/// same machine.
pub struct HostInfo {
    pub host: String,
    pub os: &'static str,
    pub arch: &'static str,
    /// The size of the rayon pool proving runs on, which is the machine's logical cores
    /// unless `--threads` or `RAYON_NUM_THREADS` says otherwise.
    pub cores: usize,
}

/// Builds the global rayon pool with `n` threads. Must run before anything has used the
/// pool, since rayon cannot resize one that exists. Nothing to do inside a pool of `n`, which
/// is how [`run_embedded`] runs a command.
pub fn set_threads(n: usize) -> anyhow::Result<()> {
    if n == 0 {
        anyhow::bail!("--threads must be at least 1");
    }
    if rayon::current_thread_index().is_some() && rayon::current_num_threads() == n {
        return Ok(());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| {
            anyhow::anyhow!("--threads {n}: the rayon thread pool was already built ({e})")
        })
}

/// `run` on a pool of `n` threads of its own, dropped after, so a process can do it any number
/// of times and its global pool stays as it was.
fn on_threads<R: Send>(n: usize, run: impl FnOnce() -> Result<R> + Send) -> Result<R> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        // `run` was written for a main thread's stack, and rayon's default is 2 MiB.
        .stack_size(8 << 20)
        .build()
        .with_context(|| format!("--threads {n}"))?
        .install(run)
}

impl HostInfo {
    pub fn detect() -> Self {
        Self {
            host: std::process::Command::new("hostname")
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "unknown".to_string()),
            os: match std::env::consts::OS {
                "macos" => "Darwin",
                "linux" => "Linux",
                "windows" => "Windows",
                other => other,
            },
            arch: match std::env::consts::ARCH {
                "aarch64" => "arm64",
                other => other,
            },
            cores: rayon::current_num_threads(),
        }
    }
}

#[cfg(test)]
mod tests {

    /// `auto` on a ceremony command names no backend, and a named one is itself.
    #[test]
    fn only_a_ceremonys_auto_names_no_backend() {
        assert_eq!(CeremonyKind::Auto.named(), None);
        assert_eq!(CeremonyKind::Metal.named(), Some(BackendKind::Metal));
        assert_eq!(CeremonyKind::Cuda.named(), Some(BackendKind::Cuda));
    }

    use super::*;

    #[test]
    fn cpu_backend_is_always_available() {
        assert_eq!(make_backend(BackendKind::Cpu).unwrap().name(), "cpu");
    }

    #[test]
    fn adx_bmi2_needs_both_bits_and_leaf_7() {
        let both = (1 << 8) | (1 << 19);
        assert!(adx_bmi2(7, both));
        assert!(adx_bmi2(0x20, both | 0xffff_0000));
        assert!(!adx_bmi2(6, both), "leaf 7 is garbage below max leaf 7");
        assert!(!adx_bmi2(7, 1 << 8), "bmi2 alone (x86-64-v3)");
        assert!(!adx_bmi2(7, 1 << 19), "adx alone");
        assert!(!adx_bmi2(7, !both));
    }

    /// The machine running the tests built this binary, so a `+adx,+bmi2` build must see both.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "adx",
        target_feature = "bmi2"
    ))]
    #[test]
    fn adx_bmi2_build_runs_on_a_cpu_with_both() {
        assert!(cpu_has_adx_bmi2());
    }

    /// Every backend has a spelling in the CSV and on the command line, and they have to be
    /// the same string: `bench/results/history.csv` is keyed on it and a row written as
    /// "webgpu" would never join a row written as "wgpu".
    #[test]
    fn every_backend_kind_has_a_stable_name() {
        for (kind, want) in [
            (BackendKind::Cpu, "cpu"),
            (BackendKind::Wgpu, "wgpu"),
            (BackendKind::Metal, "metal"),
            (BackendKind::Cuda, "cuda"),
        ] {
            assert_eq!(kind.as_str(), want);
        }
    }

    /// `--backend` of a proof names the same backend as everywhere else, and `auto` is the
    /// only spelling that leaves the choice to `auto.rs`.
    #[test]
    fn a_named_prove_backend_is_exactly_that_backend() {
        use clap::ValueEnum;
        for b in ProveBackend::value_variants() {
            let name = b.to_possible_value().unwrap().get_name().to_string();
            assert_eq!(b.as_str(), name);
            match b.kind() {
                None => assert_eq!(*b, ProveBackend::Auto),
                Some(k) => assert_eq!(k.as_str(), name),
            }
        }
    }

    /// Without the feature the error must name the feature, so the fix is obvious from the
    /// message alone. With it, the backend either builds or explains that the machine has no
    /// adapter; both are acceptable on a headless box and neither may be a silent CPU proof.
    #[test]
    fn wgpu_either_builds_or_says_why_not() {
        match make_backend(BackendKind::Wgpu) {
            Ok(b) => assert_eq!(b.name(), "wgpu"),
            Err(e) => {
                let e = e.to_string();
                assert!(e.contains("wgpu"), "{e}");
                assert!(
                    !e.contains("cpu"),
                    "a wgpu failure must not mention a fallback: {e}"
                );
            }
        }
    }

    /// Without the feature the error must name the feature, so the fix is obvious from
    /// the message alone.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_without_the_feature_says_so() {
        match make_backend(BackendKind::Cuda) {
            Ok(_) => panic!("built a cuda backend without the cuda feature"),
            Err(e) => {
                let e = e.to_string();
                assert!(e.contains("cuda"), "{e}");
                assert!(e.contains("--features cuda"), "{e}");
            }
        }
    }

    #[cfg(not(feature = "metal"))]
    #[test]
    fn metal_without_the_feature_says_so() {
        let e = match make_backend(BackendKind::Metal) {
            Ok(_) => panic!("built a metal backend without the metal feature"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("metal"), "{e}");
        assert!(e.contains("--features metal"), "{e}");
    }

    /// Every seam needs a CPU implementation under the same spelling, because
    /// `--backend cpu` is the file every accelerated run is `cmp`'d against and the only
    /// one already held against snarkjs byte for byte.
    #[test]
    fn every_ceremony_seam_has_a_cpu_backend() {
        assert_eq!(msm_backend(BackendKind::Cpu).unwrap().name(), "cpu");
        assert_eq!(fft_backend(BackendKind::Cpu).unwrap().name(), "cpu");
        assert_eq!(key_backend(BackendKind::Cpu).unwrap().name(), "cpu");
    }

    fn backend_error<T>(result: Result<T>) -> String {
        match result {
            Ok(_) => panic!("selected an unavailable ceremony backend"),
            Err(e) => e.to_string(),
        }
    }

    /// All three real constructors must reject WebGPU, even when its feature is on.
    #[test]
    fn wgpu_rejects_every_ceremony_seam() {
        for e in [
            backend_error(msm_backend(BackendKind::Wgpu)),
            backend_error(fft_backend(BackendKind::Wgpu)),
            backend_error(key_backend(BackendKind::Wgpu)),
        ] {
            assert!(
                e.contains("backend `wgpu` is unavailable for the ceremony"),
                "{e}"
            );
            assert!(e.contains("--backend cpu"), "{e}");
        }
    }

    #[test]
    fn cuda_rejects_ceremony_key_scaling() {
        let e = backend_error(key_backend(BackendKind::Cuda));
        assert!(e.contains("backend `cuda` is unavailable"), "{e}");
        if cfg!(feature = "cuda") {
            assert!(e.contains("apply-key has no CUDA kernel"), "{e}");
            assert!(!e.contains("WITHOUT"), "{e}");
        } else {
            assert!(e.contains("WITHOUT the `cuda` feature"), "{e}");
            assert!(e.contains("--features cuda"), "{e}");
        }
    }

    #[test]
    fn cuda_msm_and_group_fft_selection_respects_the_feature() {
        if cfg!(feature = "cuda") {
            // Selection only: this test must not load a CUDA driver.
            for seam in [CeremonySeam::Msm, CeremonySeam::GroupFft] {
                assert!(matches!(
                    ceremony_backend_kind(BackendKind::Cuda, seam),
                    Ok(BackendKind::Cuda)
                ));
            }
            assert!(ceremony_backend_kind(BackendKind::Cuda, CeremonySeam::KeyScale).is_err());
        } else {
            for e in [
                backend_error(msm_backend(BackendKind::Cuda)),
                backend_error(fft_backend(BackendKind::Cuda)),
            ] {
                assert!(e.contains("WITHOUT the `cuda` feature"), "{e}");
                assert!(e.contains("--features cuda"), "{e}");
            }
        }
    }

    #[test]
    fn supported_ceremony_selection_keeps_the_requested_backend() {
        for seam in [
            CeremonySeam::Msm,
            CeremonySeam::GroupFft,
            CeremonySeam::KeyScale,
        ] {
            assert!(matches!(
                ceremony_backend_kind(BackendKind::Cpu, seam),
                Ok(BackendKind::Cpu)
            ));
            if cfg!(all(feature = "metal", target_os = "macos")) {
                assert!(matches!(
                    ceremony_backend_kind(BackendKind::Metal, seam),
                    Ok(BackendKind::Metal)
                ));
            } else {
                assert!(ceremony_backend_kind(BackendKind::Metal, seam).is_err());
            }
        }
    }

    /// Feature and target failures need different fixes, and both must name Metal.
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    #[test]
    fn unavailable_metal_reports_the_feature_or_target() {
        for e in [
            backend_error(msm_backend(BackendKind::Metal)),
            backend_error(fft_backend(BackendKind::Metal)),
            backend_error(key_backend(BackendKind::Metal)),
        ] {
            assert!(e.contains("backend `metal` is unavailable"), "{e}");
            if cfg!(feature = "metal") {
                assert!(e.contains("not macOS"), "{e}");
            } else {
                assert!(e.contains("WITHOUT the `metal` feature"), "{e}");
                assert!(e.contains("--features metal"), "{e}");
            }
        }
    }
    #[test]
    fn host_info_is_populated() {
        let h = HostInfo::detect();
        assert!(!h.host.is_empty());
        assert!(h.cores >= 1);
        assert!(!h.os.is_empty() && !h.arch.is_empty());
    }
}
