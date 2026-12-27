//! The options object of every call, as `index.js` passes it, and what a file argument is.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use napi::bindgen_prelude::{Buffer, Either, Uint8Array};
use napi_derive::napi;
use snarkrs_cli::auto::{self, Auto, Step};
use snarkrs_cli::curve::CliCeremony;
use snarkrs_cli::{profile, BackendKind, CeremonyKind, ProveBackend};
use snarkrs_lib::ceremony::contribute::{Check, ZkeyVerifyOptions};
use snarkrs_lib::ceremony::memory::SecretMemory;
use snarkrs_lib::ceremony::phase1::{PtauVerifyOptions, BEACON_ITERATIONS_MAX};
use snarkrs_lib::ceremony::spill::{RamPolicy, Spill};
use snarkrs_lib::ceremony::transcript::parse_digest;
use snarkrs_lib::ceremony::ContributeOptions;
use snarkrs_lib::formats::{io::Output, stage};
use snarkrs_lib::{BackendError, Blinding, CurveId, Strictness};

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
    /// The hash of the state a contribution must build on, in hex.
    pub expect: Option<String>,
    /// `best-effort`, `locked-or-no-swap` or `locked`.
    pub secret_memory: Option<String>,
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

    /// How a contribution runs: `expect`, `secretMemory`, and `report` told how far it is.
    pub fn contribute(&self, report: &Report) -> Result<ContributeOptions> {
        let memory = match self.secret_memory.as_deref().unwrap_or("best-effort") {
            "best-effort" => SecretMemory::BestEffort,
            "locked-or-no-swap" => SecretMemory::LockedOrNoSwap,
            "locked" => SecretMemory::Locked,
            other => {
                bail!("unknown secretMemory `{other}`: best-effort, locked-or-no-swap or locked")
            }
        };
        let options = ContributeOptions::default()
            .with_progress(report.progress())
            .with_memory(memory);
        Ok(match &self.expect {
            Some(hash) => options.expecting(parse_digest(hash).context("expect")?),
            None => options,
        })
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

    /// The engine `backend` names for a ceremony step, through [`Auto::step`], which gives a
    /// contribution's secret key only to a backend that scales by it in constant time.
    pub fn engine<C: CliCeremony, E: ?Sized>(
        &self,
        step: Step,
        power: impl FnOnce() -> Option<f64>,
        open: impl Fn(BackendKind) -> Result<Box<E>, BackendError>,
        report: &Report,
    ) -> Result<Box<E>> {
        let named = self.ceremony_backend()?.into();
        let event = |e| report.event(e);
        Ok(here(auto::pool_threads(None)).step::<C, E>(named, step, power, open, &event)?)
    }
}

/// `auto` on a pool of `threads`, by what `snarkrs speed` measured on this machine.
pub fn here(threads: usize) -> Auto<'static> {
    Auto {
        threads,
        profile: profile::current(),
    }
}

/// A file on disk, or its bytes.
pub use snarkrs_lib::formats::Input as Source;

/// A file argument, as `index.js` passes it.
pub type File = Either<String, Buffer>;

/// `file` for a job, its bytes copied here, on the JS thread, so that the caller may change
/// its buffer as soon as the call has returned.
pub fn source(file: File) -> Source {
    match file {
        Either::A(path) => Source::Path(path.into()),
        Either::B(bytes) => bytes.to_vec().into(),
    }
}

/// What a call that writes a file resolves to: snarkjs' return value, and the file where it
/// was asked for in memory.
#[napi(object, object_from_js = false)]
#[derive(Default)]
pub struct Written {
    pub hash: Option<Uint8Array>,
    pub ok: Option<bool>,
    pub data: Option<Uint8Array>,
}

/// `write` to the path `out`, or to memory where there is none, and what was written there.
pub fn written<T, E>(
    out: Option<&str>,
    write: impl FnOnce(Output<'_>) -> Result<T, E>,
) -> Result<(T, Option<Vec<u8>>), E> {
    match out {
        Some(path) => Ok((write(Path::new(path).into())?, None)),
        None => {
            let mut bytes = Vec::new();
            let done = write((&mut bytes).into())?;
            Ok((done, Some(bytes)))
        }
    }
}

/// Where a JSON export goes: to the path `out`, or back to `index.js`, which parses it, up to
/// the `limit` of the longest string V8 holds.
#[napi(object, object_to_js = false)]
pub struct JsonOut {
    pub out: Option<String>,
    pub limit: u32,
}

impl JsonOut {
    /// What `write` writes: its text, or nothing where it went to a file. The file is staged
    /// and renamed, and `private` makes a new one 0600, for a witness.
    pub fn export(
        &self,
        private: bool,
        write: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<Option<Vec<u8>>> {
        let Some(out) = &self.out else {
            let mut text = Text {
                bytes: Vec::new(),
                limit: self.limit as usize,
                over: false,
            };
            let done = write(&mut text);
            if text.over {
                bail!(
                    "the JSON is longer than the {} bytes a JavaScript string can hold: write it \
                     to a file with the option `out`, a path",
                    self.limit
                );
            }
            return done.map(|()| Some(text.bytes));
        };
        let to = &[Path::new(out)];
        let staged =
            |stages: &[PathBuf]| write(&mut std::fs::File::create(&stages[0])?).map_err(Failed);
        match private {
            true => stage::staged_all(to, staged),
            false => stage::staged_all_default_mode(to, staged),
        }
        .map_err(|Failed(e)| e)
        .with_context(|| format!("writing {out}"))?;
        Ok(None)
    }
}

/// An error on its way through the staging, whose own are I/O's.
struct Failed(anyhow::Error);

impl From<std::io::Error> for Failed {
    fn from(e: std::io::Error) -> Self {
        Failed(e.into())
    }
}

/// The text of an export, which stops the export once it is over the limit.
struct Text {
    bytes: Vec<u8>,
    limit: usize,
    over: bool,
}

impl Write for Text {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() > self.limit.saturating_sub(self.bytes.len()) {
            self.over = true;
            return Err(std::io::ErrorKind::FileTooLarge.into());
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The bytes, copied only while something else still holds them.
pub fn owned(bytes: Arc<Vec<u8>>) -> Vec<u8> {
    Arc::try_unwrap(bytes).unwrap_or_else(|shared| shared.to_vec())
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
        snarkrs_lib::on_curve!($curve, C => $f::<C>($($arg),*))
    };
}
