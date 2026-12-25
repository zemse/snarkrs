//! The Node addon behind the `snarkrs` npm package: the command line in-process
//! ([`run_cli`]), and a prover that keeps one prepared circuit for many proofs ([`load`],
//! [`NativeProver`]), which is the warm column of the README's tables.
//!
//! `npm/snarkrs/index.js` wraps these: it turns paths and buffers into the arguments below
//! and parses the JSON strings that come back, so the shapes a user sees are snarkjs'.
//! Loading and proving run on libuv's pool ([`AsyncTask`]), never on the JS thread.

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::Context;
use napi::bindgen_prelude::{AsyncTask, Buffer, Either};
use napi::{Env, Task};
use napi_derive::napi;
use snarkrs_cli::curve::CliCurve;
use snarkrs_cli::{auto, BackendKind, ProveBackend};
use snarkrs_lib::bls12_381::Bls12_381;
use snarkrs_lib::formats::probe;
use snarkrs_lib::groth16::prove::prove_unchecked;
use snarkrs_lib::{
    prove, Bn254, CurveId, PreparedCircuit, ProvingKey, StageTimings, VerifyingKey, Witness,
};

/// The `snarkrs` command line on `argv`, the arguments after the program name, as the binary
/// runs it: output on the process's stdout and stderr, and its exit code (0, 1, or 99 for bad
/// usage). Synchronous, as a command line is. Unlike the binary it never re-executes the
/// process to drop macOS malloc's large cache, since the process is Node.
#[napi]
pub fn run_cli(argv: Vec<String>) -> u32 {
    let args = std::iter::once(OsString::from("snarkrs")).chain(argv.into_iter().map(Into::into));
    let code = snarkrs_cli::run_embedded(args);
    // Rust's stdout is line buffered, and nothing flushes it when Node exits.
    let _ = std::io::stdout().flush();
    u32::from(code)
}

/// A file on disk, or its bytes.
enum Source {
    Path(PathBuf),
    Bytes(Vec<u8>),
}

impl From<Either<String, Buffer>> for Source {
    fn from(v: Either<String, Buffer>) -> Self {
        match v {
            Either::A(path) => Source::Path(path.into()),
            Either::B(bytes) => Source::Bytes(bytes.to_vec()),
        }
    }
}

enum Circuit {
    Bn254(Box<dyn PreparedCircuit<Bn254>>),
    Bls12_381(Box<dyn PreparedCircuit<Bls12_381>>),
}

pub struct Loaded {
    circuit: Circuit,
    backend: BackendKind,
}

fn reason(e: anyhow::Error) -> napi::Error {
    napi::Error::from_reason(format!("{e:#}"))
}

fn backend_of(name: Option<&str>) -> anyhow::Result<ProveBackend> {
    Ok(match name.unwrap_or("auto") {
        "auto" => ProveBackend::Auto,
        "cpu" => ProveBackend::Cpu,
        "wgpu" => ProveBackend::Wgpu,
        "metal" => ProveBackend::Metal,
        "cuda" => ProveBackend::Cuda,
        other => anyhow::bail!("unknown backend `{other}`: auto, cpu, wgpu, metal or cuda"),
    })
}

/// The key on `C`, prepared on `backend`, as `groth16 prove` loads it: one pass where the
/// backend reads a key file straight into its buffers (Metal on BN254), else parsed and then
/// prepared. `auto` decides on the key alone, as if every wire were 0 or 1, since there is no
/// witness yet; the circuit then serves many proofs, so the choice is `bench --mode warm`'s.
fn load_on<C: CliCurve>(
    source: Source,
    backend: ProveBackend,
) -> anyhow::Result<(Box<dyn PreparedCircuit<C>>, BackendKind)> {
    let kind = backend.kind();
    let threads = auto::pool_threads(None);
    if let Source::Path(path) = &source {
        let one_pass = match kind {
            Some(kind) => {
                snarkrs_cli::one_pass_of::<C>(Some(kind), false, false)?.map(|load| (kind, load))
            }
            None => auto::one_pass::<C>(path, false, auto::Residency::Resident, threads),
        };
        if let Some((kind, one_pass)) = one_pass {
            let circuit = one_pass
                .load(path)
                .with_context(|| format!("loading {}", path.display()))?;
            return Ok((circuit, kind));
        }
    }
    // Before the key is read, so a backend this build cannot run costs no load.
    let explicit = kind
        .map(|k| C::backend(k, false).map(|b| (k, b)))
        .transpose()?;
    let pk = match source {
        Source::Path(path) => {
            ProvingKey::<C>::load(&path).with_context(|| format!("loading {}", path.display()))?
        }
        Source::Bytes(bytes) => ProvingKey::<C>::from_bytes(bytes).context("loading the zkey")?,
    };
    let (kind, prover) = match explicit {
        Some(chosen) => chosen,
        None => C::auto(&pk, &[], false, auto::Residency::Resident, threads)?,
    };
    Ok((prover.prepare(pk)?, kind))
}

/// The zkey's curve from its header, as the CLI reads it. Bytes are tried on BN254 first:
/// a BLS12-381 key fails its header check there before anything large is read.
fn load_source(source: Source, backend: ProveBackend) -> anyhow::Result<Loaded> {
    let curve = match &source {
        Source::Path(path) => probe::zkey_curve(path).unwrap_or(CurveId::Bn254),
        Source::Bytes(_) => CurveId::Bn254,
    };
    let bls = |source| {
        load_on::<Bls12_381>(source, backend).map(|(c, backend)| Loaded {
            circuit: Circuit::Bls12_381(c),
            backend,
        })
    };
    match (curve, source) {
        (CurveId::Bls12_381, source) => bls(source),
        (CurveId::Bn254, Source::Bytes(bytes)) => {
            match load_on::<Bn254>(Source::Bytes(bytes.clone()), backend) {
                Ok((c, backend)) => Ok(Loaded {
                    circuit: Circuit::Bn254(c),
                    backend,
                }),
                Err(e) => bls(Source::Bytes(bytes)).map_err(|_| e),
            }
        }
        (CurveId::Bn254, source) => load_on::<Bn254>(source, backend).map(|(c, backend)| Loaded {
            circuit: Circuit::Bn254(c),
            backend,
        }),
    }
}

pub struct Load {
    source: Option<Source>,
    backend: ProveBackend,
}

impl Task for Load {
    type Output = Loaded;
    type JsValue = NativeProver;

    fn compute(&mut self) -> napi::Result<Loaded> {
        let source = self.source.take().expect("a load task runs once");
        load_source(source, self.backend).map_err(reason)
    }

    fn resolve(&mut self, _: Env, loaded: Loaded) -> napi::Result<NativeProver> {
        let (curve, n_public, n_vars, domain_size) = match &loaded.circuit {
            Circuit::Bn254(c) => ("bn128", c.n_public(), c.n_vars(), c.domain_size()),
            Circuit::Bls12_381(c) => ("bls12381", c.n_public(), c.n_vars(), c.domain_size()),
        };
        Ok(NativeProver {
            curve: curve.into(),
            backend: loaded.backend.as_str().into(),
            n_public: n_public as u32,
            n_vars: n_vars as u32,
            domain_size: domain_size as u32,
            shared: Arc::new(Shared {
                circuit: Mutex::new(Some(Arc::new(loaded.circuit))),
                proving: Mutex::new(()),
            }),
        })
    }
}

/// Reads `zkey` (a path or the file's bytes) and prepares it on `backend` (`auto`, `cpu`,
/// `wgpu`, `metal` or `cuda`; `auto` when absent), off the JS thread.
#[napi(ts_return_type = "Promise<NativeProver>")]
pub fn load(
    zkey: Either<String, Buffer>,
    backend: Option<String>,
) -> napi::Result<AsyncTask<Load>> {
    // `runCli` makes the same check: a `+adx,+bmi2` build would die on SIGILL instead.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "adx",
        target_feature = "bmi2"
    ))]
    if !snarkrs_cli::cpu_has_adx_bmi2() {
        return Err(napi::Error::from_reason(
            "this snarkrs build needs a CPU with ADX and BMI2 (Intel Broadwell, AMD Zen or newer)",
        ));
    }
    let backend = backend_of(backend.as_deref()).map_err(reason)?;
    Ok(AsyncTask::new(Load {
        source: Some(zkey.into()),
        backend,
    }))
}

struct Shared {
    /// `None` once closed. An `Arc` so `close` never waits for a proof in flight: the
    /// circuit goes when that proof lets go of it.
    circuit: Mutex<Option<Arc<Circuit>>>,
    /// One proof at a time per prover, as one device's buffers serve them all.
    proving: Mutex<()>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A prepared circuit: the key parsed and, on a GPU backend, uploaded once.
#[napi]
pub struct NativeProver {
    /// snarkjs' curve name: `bn128` or `bls12381`.
    #[napi(readonly)]
    pub curve: String,
    /// The backend the circuit was prepared on, `auto` resolved.
    #[napi(readonly)]
    pub backend: String,
    #[napi(readonly)]
    pub n_public: u32,
    #[napi(readonly)]
    pub n_vars: u32,
    #[napi(readonly)]
    pub domain_size: u32,
    shared: Arc<Shared>,
}

#[napi]
impl NativeProver {
    /// A proof of `witness` (a .wtns path or its bytes), resolving to `[proof.json,
    /// public.json]` as snarkjs writes them. The proof is checked against the key before it
    /// is returned unless `self_verify` is false, as `groth16 prove --self-verify false`.
    #[napi(ts_return_type = "Promise<[string, string]>")]
    pub fn prove(
        &self,
        witness: Either<String, Buffer>,
        self_verify: Option<bool>,
    ) -> napi::Result<AsyncTask<Prove>> {
        let circuit = lock(&self.shared.circuit)
            .clone()
            .ok_or_else(|| napi::Error::from_reason("the prover is closed"))?;
        Ok(AsyncTask::new(Prove {
            shared: self.shared.clone(),
            circuit,
            witness: Some(witness.into()),
            self_verify: self_verify.unwrap_or(true),
        }))
    }

    /// Releases the circuit, its device buffers with it, once any proof in flight is done.
    #[napi]
    pub fn close(&self) {
        lock(&self.shared.circuit).take();
    }
}

pub struct Prove {
    shared: Arc<Shared>,
    circuit: Arc<Circuit>,
    witness: Option<Source>,
    self_verify: bool,
}

impl Task for Prove {
    type Output = (String, String);
    type JsValue = Vec<String>;

    fn compute(&mut self) -> napi::Result<(String, String)> {
        let witness = self.witness.take().expect("a prove task runs once");
        let _one = lock(&self.shared.proving);
        match self.circuit.as_ref() {
            Circuit::Bn254(c) => prove_on(c.as_ref(), witness, self.self_verify),
            Circuit::Bls12_381(c) => prove_on(c.as_ref(), witness, self.self_verify),
        }
        .map_err(reason)
    }

    fn resolve(&mut self, _: Env, (proof, public): (String, String)) -> napi::Result<Vec<String>> {
        Ok(vec![proof, public])
    }
}

/// `groth16 prove`'s checks and proof, from a .wtns already in memory or on disk.
fn prove_on<C: CliCurve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: Source,
    self_verify: bool,
) -> anyhow::Result<(String, String)> {
    let (n_public, n_vars) = (circuit.n_public(), circuit.n_vars());
    // The key's n_public decides how much of the witness is published; see `groth16 prove`.
    anyhow::ensure!(
        n_public + 1 < n_vars,
        "the zkey declares all {} witness wires public, so public.json would hold the \
         entire witness",
        n_vars - 1
    );
    let w = match witness {
        Source::Path(path) => {
            Witness::<C>::load(&path).with_context(|| format!("loading {}", path.display()))?
        }
        Source::Bytes(bytes) => Witness::<C>::from_bytes(bytes).context("loading the witness")?,
    };
    anyhow::ensure!(
        w.len() > n_public,
        "witness has {} entries, too short for {n_public} public signals",
        w.len()
    );
    let mut rng = snarkrs_lib::rand::thread_rng();
    let mut t = StageTimings::default();
    let proof = match self_verify {
        true => prove(circuit, &w, &mut rng, &mut t)?,
        false => prove_unchecked(circuit, &w, &mut rng, &mut t)?,
    };
    Ok((
        snarkrs_lib::json::proof_to_string(&proof),
        snarkrs_lib::json::public_to_string(&w[1..=n_public]),
    ))
}

/// `groth16 verify` on the three files' JSON text: true for a proof that verifies, false for
/// one that does not, an error for text that cannot be read. The curve is the vkey's.
#[napi]
pub fn verify(vkey: String, public: String, proof: String) -> napi::Result<bool> {
    let curve = serde_json::from_str(&vkey)
        .ok()
        .and_then(|v| probe::json_curve(&v));
    match curve {
        Some(CurveId::Bls12_381) => verify_on::<Bls12_381>(&vkey, &public, &proof),
        _ => verify_on::<Bn254>(&vkey, &public, &proof),
    }
    .map_err(reason)
}

fn verify_on<C: CliCurve>(vkey: &str, public: &str, proof: &str) -> anyhow::Result<bool> {
    let vk = VerifyingKey::<C>::from_json_str(vkey).context("reading the verification key")?;
    let public = snarkrs_lib::json::public_from_str::<C::ScalarField>(public)
        .context("reading the public signals")?;
    let proof = snarkrs_lib::json::proof_from_str::<C>(proof).context("reading the proof")?;
    // Every verify error is a verdict, as `groth16 verify` exits 1 on each.
    Ok(snarkrs_lib::verify(&vk, &public, &proof).is_ok())
}
