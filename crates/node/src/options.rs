//! The options object of every call, as `index.js` passes it, and what a file argument is.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};
use napi::bindgen_prelude::{Buffer, Either};
use napi_derive::napi;
use snarkrs_cli::auto::{self, Step};
use snarkrs_cli::curve::CliCeremony;
use snarkrs_cli::{BackendKind, CeremonyKind, ProveBackend};
use snarkrs_lib::ceremony::contribute::{Check, ZkeyVerifyOptions};
use snarkrs_lib::ceremony::phase1::{PtauVerifyOptions, BEACON_ITERATIONS_MAX};
use snarkrs_lib::ceremony::spill::{RamPolicy, Spill};
use snarkrs_lib::{Blinding, CurveId, Strictness};

use crate::report::Report;

/// Every option of every call; `index.d.ts` says which take which. An absent one is the
/// CLI's default, but for `backend`, which is `auto`.
#[napi(object, object_to_js = false)]
#[derive(Clone, Default)]
pub struct Options {
    pub backend: Option<String>,
    pub strict: Option<bool>,
    pub max_beacon_exp: Option<u32>,
    pub check: Option<String>,
    pub trust_ptau: Option<bool>,
    pub allow_unblinded: Option<bool>,
    pub powers: Option<Vec<u32>>,
    /// `auto`, `off` or MiB, as `G16_CEREMONY_MEM`.
    pub memory_limit: Option<String>,
    pub spill_dir: Option<String>,
    pub native_witness: Option<bool>,
    /// Seconds.
    pub witness_timeout: Option<f64>,
    pub sanity_check: Option<bool>,
    pub self_verify: Option<bool>,
    /// verification_key.json's text.
    pub vkey: Option<String>,
    pub fallback: Option<bool>,
    pub constant_work: Option<bool>,
    pub threads: Option<u32>,
    pub subgroup_check: Option<bool>,
}

fn unknown_backend(name: &str) -> anyhow::Error {
    anyhow::anyhow!("unknown backend `{name}`: auto, cpu, wgpu, metal or cuda")
}

impl Options {
    pub fn prove_backend(&self) -> Result<ProveBackend> {
        Ok(match self.backend.as_deref().unwrap_or("auto") {
            "auto" => ProveBackend::Auto,
            "cpu" => ProveBackend::Cpu,
            "wgpu" => ProveBackend::Wgpu,
            "metal" => ProveBackend::Metal,
            "cuda" => ProveBackend::Cuda,
            other => return Err(unknown_backend(other)),
        })
    }

    pub fn ceremony_backend(&self) -> Result<CeremonyKind> {
        Ok(match self.backend.as_deref().unwrap_or("auto") {
            "auto" => CeremonyKind::Auto,
            "cpu" => CeremonyKind::Cpu,
            "wgpu" => CeremonyKind::Wgpu,
            "metal" => CeremonyKind::Metal,
            "cuda" => CeremonyKind::Cuda,
            other => return Err(unknown_backend(other)),
        })
    }

    pub fn strict(&self) -> bool {
        self.strict.unwrap_or(false)
    }

    pub fn strictness(&self) -> Strictness {
        match self.strict() {
            true => Strictness::Strict,
            false => Strictness::Compatible,
        }
    }

    pub fn blinding(&self) -> Blinding {
        match self.allow_unblinded.unwrap_or(false) {
            true => Blinding::AllowForBenchmarks,
            false => Blinding::Require,
        }
    }

    pub fn check(&self) -> Result<Check> {
        Ok(match self.check.as_deref().unwrap_or("exact") {
            "exact" => Check::Exact,
            "random" => Check::Random,
            other => bail!("unknown check `{other}`: exact or random"),
        })
    }

    /// The memory limit and scratch directory: these options, else the CLI's environment
    /// variables, one by one.
    pub fn spill(&self) -> Result<Spill> {
        let mut spill = Spill::from_env();
        if let Some(limit) = &self.memory_limit {
            spill.policy = RamPolicy::parse(limit).ok_or_else(|| {
                anyhow::anyhow!("memoryLimit `{limit}` is not auto, off or a number of MiB")
            })?;
        }
        if let Some(dir) = &self.spill_dir {
            spill.dir = Some(dir.into());
        }
        Ok(spill)
    }

    fn max_beacon_exp(&self, default: u8) -> Result<u8> {
        match self.max_beacon_exp {
            None => Ok(default),
            Some(n) => u8::try_from(n)
                .ok()
                .filter(|n| *n <= BEACON_ITERATIONS_MAX)
                .ok_or_else(|| {
                    anyhow::anyhow!("maxBeaconExp must be at most {BEACON_ITERATIONS_MAX}")
                }),
        }
    }

    pub fn ptau_verify(&self, report: &Report) -> Result<PtauVerifyOptions> {
        let default = PtauVerifyOptions::default();
        Ok(PtauVerifyOptions {
            strict: self.strict(),
            max_beacon_exp: self.max_beacon_exp(default.max_beacon_exp)?,
            spill: self.spill()?,
            log: report.sink(),
            progress: report.progress(),
        })
    }

    pub fn zkey_verify(&self, report: &Report) -> Result<ZkeyVerifyOptions> {
        let default = ZkeyVerifyOptions::default();
        Ok(ZkeyVerifyOptions {
            strict: self.strict(),
            max_beacon_exp: self.max_beacon_exp(default.max_beacon_exp)?,
            spill: self.spill()?,
            log: report.sink(),
            progress: report.progress(),
        })
    }

    pub fn time_limit(&self) -> Result<Option<Duration>> {
        self.witness_timeout
            .map(|s| {
                Duration::try_from_secs_f64(s)
                    .ok()
                    .filter(|d| !d.is_zero())
                    .ok_or_else(|| anyhow::anyhow!("witnessTimeout must be a number of seconds"))
            })
            .transpose()
    }

    /// The engine `backend` names for a ceremony step, through [`auto::step`], which gives a
    /// contribution's secret key only to a backend that scales by it in constant time. A
    /// device `auto` chose that does not open is said to `report` and the CPU opened here,
    /// since [`auto::step`] would say it on stderr.
    pub fn engine<C: CliCeremony, E: ?Sized>(
        &self,
        step: Step,
        power: impl FnOnce() -> Option<f64>,
        open: impl Fn(BackendKind) -> Result<Box<E>>,
        report: &Report,
    ) -> Result<Box<E>> {
        let named = self.ceremony_backend()?;
        auto::step::<C, E>(named, step, power, |kind| match open(kind) {
            Err(e) if named == CeremonyKind::Auto && kind != BackendKind::Cpu => {
                report.warn(format_args!("{e}; backend auto uses the cpu"));
                open(BackendKind::Cpu)
            }
            opened => {
                report.debug(format_args!("backend {}", kind.as_str()));
                opened
            }
        })
    }
}

/// A file on disk, or its bytes.
#[derive(Clone)]
pub enum Source {
    Path(PathBuf),
    Bytes(Arc<Vec<u8>>),
}

impl From<Either<String, Buffer>> for Source {
    fn from(v: Either<String, Buffer>) -> Self {
        match v {
            Either::A(path) => Source::Path(path.into()),
            Either::B(bytes) => Source::Bytes(Arc::new(bytes.to_vec())),
        }
    }
}

/// The bytes, copied only while something else still holds them.
pub fn owned(bytes: Arc<Vec<u8>>) -> Vec<u8> {
    Arc::try_unwrap(bytes).unwrap_or_else(|shared| shared.to_vec())
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Source::Path(path) => path.display().fmt(f),
            Source::Bytes(_) => f.write_str("the bytes given"),
        }
    }
}

/// The curve a caller names, by any name snarkjs folds to one.
pub fn curve_of(name: &str) -> Result<CurveId> {
    CurveId::from_snarkjs_name(name).ok_or_else(|| anyhow::anyhow!("Curve not supported: {name}"))
}

/// The curve a file's header names. One that cannot be read is left to the BN254 reader,
/// whose own open says what is wrong with it.
pub fn or_bn254<E>(curve: Result<CurveId, E>) -> CurveId {
    curve.unwrap_or(CurveId::Bn254)
}

/// `f::<C>(args)` on the curve `curve` is.
#[macro_export]
macro_rules! on_curve {
    ($curve:expr, $f:ident($($arg:expr),* $(,)?)) => {
        match $curve {
            snarkrs_lib::CurveId::Bn254 => $f::<snarkrs_lib::Bn254>($($arg),*),
            snarkrs_lib::CurveId::Bls12_381 => {
                $f::<snarkrs_lib::bls12_381::Bls12_381>($($arg),*)
            }
        }
    };
}
