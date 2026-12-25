//! snarkjs' `groth16`, and `Prover`, which keeps one prepared circuit for many proofs.

use std::sync::{Arc, Mutex};

use anyhow::{ensure, Context, Result};
use napi::bindgen_prelude::{Buffer, Either, Object};
use napi::Env;
use napi_derive::napi;
use rayon::ThreadPool;
use snarkrs_cli::auto::{self, Residency};
use snarkrs_cli::curve::CliCurve;
use snarkrs_cli::fallback::{prove_with_fallback, Cause, Fallback};
use snarkrs_cli::{profile, BackendKind, OnePassLoad, ProveBackend};
use snarkrs_lib::bls12_381::Bls12_381;
use snarkrs_lib::formats::{calldata, probe, Keep, LoadOptions, PointCheck};
use snarkrs_lib::groth16::prove::prove_unchecked;
use snarkrs_lib::json::{
    proof_from_str_with, proof_to_string, public_from_str_with, public_to_string, JsonError,
};
use snarkrs_lib::{
    prove, Backend, Bn254, CurveId, PreparedCircuit, ProveError, ProvingKey, StageTimings,
    Strictness, VerifyError, VerifyingKey, Witness,
};

use crate::info::curve_in;
use crate::on_curve;
use crate::options::{or_bn254, owned, Options, Source};
use crate::report::{Callback, Report};
use crate::task::{lock, promise, reason, Lane, HEAVY, QUICK};
use crate::witness::Generate;

/// The rayon pool of a call with `threads`, or the process's own.
struct Pool(Option<ThreadPool>);

impl Pool {
    fn new(threads: Option<u32>) -> Result<Self> {
        let build = |n: u32| {
            ensure!(n > 0, "threads must be at least 1");
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n as usize);
            pool.build().context("starting the thread pool")
        };
        threads.map(build).transpose().map(Self)
    }

    fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.0 {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }
}

/// How a key is loaded and proved with.
struct Settings {
    backend: ProveBackend,
    constant_work: bool,
    subgroup_check: bool,
    fallback: bool,
    /// The size of the pool, for `auto`.
    threads: usize,
}

impl Settings {
    fn of(options: &Options) -> Result<Self> {
        Ok(Self {
            backend: options.prove_backend()?,
            constant_work: options.constant_work.unwrap_or(false),
            subgroup_check: options.subgroup_check.unwrap_or(false),
            fallback: options.fallback.unwrap_or(true),
            threads: auto::pool_threads(options.threads.map(|n| n as usize)),
        })
    }

    /// The key read again from `source` and prepared on the CPU, for a proof its device
    /// did not finish.
    fn on_cpu<C: CliCurve>(&self, source: Source) -> Result<Box<dyn PreparedCircuit<C>>> {
        let cpu = C::backend(BackendKind::Cpu, self.constant_work)?;
        Ok(cpu.prepare(self.parse(source)?)?)
    }

    fn parse<C: CliCurve>(&self, source: Source) -> Result<ProvingKey<C>> {
        let context = format!("loading {source}");
        match source {
            Source::Path(path) => {
                snarkrs_cli::read_key::<C>(&path, self.subgroup_check, &|| context.clone())
            }
            Source::Bytes(bytes) => {
                let points = match self.subgroup_check {
                    true => PointCheck::Subgroup,
                    false => PointCheck::default(),
                };
                let options = LoadOptions {
                    points,
                    ..LoadOptions::default()
                };
                ProvingKey::from_bytes_with(owned(bytes), options, &mut Keep).context(context)
            }
        }
    }
}

/// A step the fallback took, as `prove`'s result lists it.
#[napi(object)]
#[derive(Clone)]
pub struct Fell {
    pub backend: String,
    /// `retry` on the same backend, `cpu`, or `suspect`: the CPU's proof verified, so the
    /// backend failed the same proof twice.
    pub action: String,
    pub cause: Option<String>,
}

/// What the fallback did for one proof, or for the load of a key.
#[derive(Clone, Default)]
struct Falls(Vec<Fell>);

impl Falls {
    fn add(&mut self, report: &Report, kind: BackendKind, action: &str, cause: Option<&Cause>) {
        let backend = kind.as_str();
        match (action, cause) {
            ("retry", Some(cause)) => report.warn(format_args!(
                "the {backend} proof {cause}; proving again on {backend}"
            )),
            (_, Some(cause)) => report.warn(format_args!(
                "the {backend} proof {cause}; proving on the cpu"
            )),
            (_, None) => report.warn(format_args!(
                "the cpu proof verified, so {backend} failed the same proof twice; treat that \
                 device as suspect"
            )),
        }
        self.0.push(Fell {
            backend: backend.into(),
            action: action.into(),
            cause: cause.map(Cause::to_string),
        });
    }

    /// The step's own name for the backend is the engine's, `bls-metal`; `kind` is what the
    /// caller knows it by.
    fn step(&mut self, report: &Report, kind: BackendKind, step: &Fallback) {
        let (action, cause) = match step {
            Fallback::Retry { cause, .. } => ("retry", Some(cause)),
            Fallback::Refused { cause, .. } | Fallback::Cpu { cause, .. } => ("cpu", Some(cause)),
            Fallback::DeviceSuspect { .. } => ("suspect", None),
        };
        self.add(report, kind, action, cause);
    }

    fn on_cpu(&self) -> bool {
        self.0.iter().any(|f| f.action == "cpu")
    }
}

/// A key that is read, and prepared too where its backend does both in one pass.
enum Opened<C: CliCurve> {
    Prepared(Box<dyn PreparedCircuit<C>>, BackendKind),
    /// With the backend the caller named, `None` for `auto`, which wants the key first.
    Loaded(
        Box<ProvingKey<C>>,
        Option<(BackendKind, Box<dyn Backend<C>>)>,
    ),
}

impl<C: CliCurve> Opened<C> {
    /// As `groth16 prove` reads a key: a backend this build cannot run is refused before the
    /// key is read, and one that reads a key file straight into its buffers does.
    fn read(
        source: Source,
        residency: Residency,
        s: &Settings,
        report: &Report,
        falls: &mut Falls,
    ) -> Result<Self> {
        let named = s.backend.kind();
        if let Source::Path(path) = &source {
            let one_pass: Option<(BackendKind, Box<dyn OnePassLoad<C>>)> = match named {
                None if s.subgroup_check => None,
                None => auto::one_pass::<C>(path, s.constant_work, residency, s.threads),
                Some(kind) => snarkrs_cli::one_pass_of(named, s.constant_work, s.subgroup_check)?
                    .map(|load| (kind, load)),
            };
            if let Some((kind, load)) = one_pass {
                return match load.load(path) {
                    Err(e) if s.fallback && out_of_memory(e.downcast_ref()) => {
                        let cause = Cause::DeviceMemory(e.to_string());
                        falls.add(report, kind, "cpu", Some(&cause));
                        Ok(Self::Prepared(s.on_cpu(source)?, BackendKind::Cpu))
                    }
                    loaded => loaded
                        .map(|circuit| Self::Prepared(circuit, kind))
                        .with_context(|| format!("loading {}", path.display())),
                };
            }
        }
        let named = named
            .map(|kind| C::backend(kind, s.constant_work).map(|b| (kind, b)))
            .transpose()?;
        Ok(Self::Loaded(Box::new(s.parse(source)?), named))
    }

    fn sizes(&self) -> (usize, usize) {
        match self {
            Self::Prepared(circuit, _) => (circuit.n_public(), circuit.n_vars()),
            Self::Loaded(pk, _) => (pk.n_public, pk.n_vars),
        }
    }

    /// The circuit on its backend. `auto` decides on the key and `witness`, which is empty
    /// for a prover that has none yet: it then counts every wire as 0 or 1.
    fn prepare(
        self,
        source: Option<&Source>,
        witness: &[C::ScalarField],
        residency: Residency,
        s: &Settings,
        report: &Report,
        falls: &mut Falls,
    ) -> Result<(Box<dyn PreparedCircuit<C>>, BackendKind)> {
        let (pk, named) = match self {
            Self::Prepared(circuit, kind) => return Ok((circuit, kind)),
            Self::Loaded(pk, named) => (pk, named),
        };
        let (kind, backend) = match named {
            Some(named) => named,
            None => auto_backend::<C>(&pk, witness, residency, s, report)?,
        };
        report.debug(format_args!("backend {}", kind.as_str()));
        match (backend.prepare(*pk), source) {
            (Err(e), Some(source)) if s.fallback && out_of_memory(Some(&e)) => {
                let cause = Cause::DeviceMemory(e.to_string());
                falls.add(report, kind, "cpu", Some(&cause));
                Ok((s.on_cpu(source.clone())?, BackendKind::Cpu))
            }
            (prepared, _) => Ok((prepared?, kind)),
        }
    }
}

fn out_of_memory(e: Option<&ProveError>) -> bool {
    matches!(e, Some(ProveError::DeviceMemory { .. }))
}

/// `CliCurve::auto`. Without a speed profile that is the fixed rule, opened here so that a
/// device which does not open is said to `report` and not on stderr.
fn auto_backend<C: CliCurve>(
    pk: &ProvingKey<C>,
    witness: &[C::ScalarField],
    residency: Residency,
    s: &Settings,
    report: &Report,
) -> Result<(BackendKind, Box<dyn Backend<C>>)> {
    if profile::current().is_some() {
        return C::auto(pk, witness, s.constant_work, residency, s.threads);
    }
    let work = auto::Workload::of(pk, witness, s.constant_work);
    let kind = C::auto_rule(&work, residency, s.threads);
    match C::backend(kind, s.constant_work) {
        Err(e) if kind != BackendKind::Cpu => {
            report.warn(format_args!("{e}; backend auto uses the cpu"));
            let cpu = C::backend(BackendKind::Cpu, s.constant_work)?;
            Ok((BackendKind::Cpu, cpu))
        }
        opened => opened.map(|backend| (kind, backend)),
    }
}

/// Microseconds of each stage of the attempt that made the proof, as `--stage-timings`
/// prints them, and of the whole call from the first attempt on.
#[napi(object)]
#[derive(Clone)]
pub struct Timings {
    pub gather_us: f64,
    pub ntt_us: f64,
    pub pointwise_us: f64,
    pub msm_us: f64,
    pub assemble_us: f64,
    pub verify_us: f64,
    pub total_us: f64,
}

/// A proof: the text of snarkjs' proof.json and public.json, and how it was made.
#[napi(object)]
#[derive(Clone)]
pub struct Proved {
    pub proof: String,
    pub public_signals: String,
    pub backend: String,
    pub timings: Timings,
    pub fallbacks: Vec<Fell>,
}

/// The caller's own verification key, checked against the zkey's public input count: that
/// count decides how much of the witness is published, and a zkey that overstates it agrees
/// with its own key, so self-verify cannot tell.
fn vkey_of<C: CliCurve>(
    text: Option<&str>,
    (n_public, n_vars): (usize, usize),
) -> Result<Option<VerifyingKey<C>>> {
    let Some(text) = text else {
        // The one lie that can be refused without a second key.
        ensure!(
            n_public + 1 < n_vars,
            "the zkey declares all {} witness wires public, so the public signals would be the \
             entire witness; pass vkey to confirm the circuit really has no private inputs",
            n_vars - 1
        );
        return Ok(None);
    };
    let vk = VerifyingKey::<C>::from_json_str(text).context("reading vkey")?;
    ensure!(
        vk.ic.len() == n_public + 1,
        "the zkey says {n_public} public inputs and vkey says {}: they are not the same \
         circuit, and proving would publish {}",
        vk.ic.len() - 1,
        if n_public + 1 > vk.ic.len() {
            "private wires"
        } else {
            "too few signals"
        }
    );
    Ok(Some(vk))
}

fn load_witness<C: CliCurve>(source: Source) -> Result<Witness<C>> {
    let context = format!("loading {source}");
    match source {
        Source::Path(path) => Witness::load(&path),
        Source::Bytes(bytes) => Witness::from_bytes(owned(bytes)),
    }
    .context(context)
}

/// `groth16 prove`'s proof on a prepared circuit, with its checks and its fallback. `source`
/// is what the CPU reloads the key from; without it there is no fallback.
#[allow(clippy::too_many_arguments)]
fn prove_on<C: CliCurve>(
    (circuit, kind): (&dyn PreparedCircuit<C>, BackendKind),
    w: &Witness<C>,
    vkey: Option<&VerifyingKey<C>>,
    source: Option<&Source>,
    self_verify: bool,
    s: &Settings,
    report: &Report,
    mut falls: Falls,
) -> Result<Proved> {
    let n_public = circuit.n_public();
    ensure!(
        w.len() > n_public,
        "the witness has {} entries, too short for {n_public} public signals",
        w.len()
    );
    // The blinders come from the OS's generator, and there is no option for a seed: the same
    // (r, s) in two proofs of different witnesses gives the witness away.
    let mut rng = snarkrs_lib::rand::thread_rng();
    let mut t = StageTimings::default();
    let start = std::time::Instant::now();
    let proof = match (self_verify, source.filter(|_| s.fallback)) {
        (false, _) => prove_unchecked(circuit, w, &mut rng, &mut t)?,
        (true, None) => prove(circuit, w, &mut rng, &mut t)?,
        (true, Some(source)) => {
            let cpu = || s.on_cpu::<C>(source.clone());
            let step = &mut |step: Fallback| falls.step(report, kind, &step);
            prove_with_fallback(circuit, w, &mut rng, &mut t, cpu, step)?
        }
    };
    let total = start.elapsed();
    let public = &w[1..=n_public];
    if let (true, Some(vk)) = (self_verify, vkey) {
        snarkrs_lib::verify(vk, public, &proof).map_err(|e| {
            anyhow::anyhow!("the proof verifies against the zkey's own key but not vkey: {e}")
        })?;
    }
    let backend = match falls.on_cpu() {
        true => BackendKind::Cpu,
        false => kind,
    };
    Ok(Proved {
        proof: proof_to_string(&proof),
        public_signals: public_to_string(public),
        backend: backend.as_str().into(),
        timings: Timings {
            gather_us: t.gather_us as f64,
            ntt_us: t.ntt_us as f64,
            pointwise_us: t.pointwise_us as f64,
            msm_us: t.msm_us as f64,
            assemble_us: t.assemble_us as f64,
            verify_us: t.verify_us as f64,
            total_us: total.as_micros() as f64,
        },
        fallbacks: falls.0,
    })
}

/// The hint on a proof the self-verify refused.
fn explain(e: anyhow::Error) -> anyhow::Error {
    match e.downcast_ref() {
        Some(ProveError::SelfVerify(_)) => e.context(
            "a proof that fails its own key is a wrong witness, a bad key or a faulty backend: \
             check the witness with wtns.check and the key with zKey.verifyFromR1cs",
        ),
        _ => e,
    }
}

fn zkey_curve(source: &Source) -> CurveId {
    match source {
        Source::Path(path) => or_bn254(probe::zkey_curve(path)),
        Source::Bytes(bytes) => or_bn254(curve_in(bytes, 2)),
    }
}

/// Where a one-off proof gets its witness.
enum From {
    File(Source),
    Generate(Generate),
}

/// `groth16.prove`: the key loaded, one proof, and the key dropped.
#[napi]
pub fn groth16_prove<'e>(
    env: &'e Env,
    zkey: Either<String, Buffer>,
    witness: Either<String, Buffer>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let (zkey, witness) = (Source::from(zkey), From::File(witness.into()));
    once(env, zkey, witness, options, report)
}

/// `groth16.fullProve`: [`groth16_prove`] with the witness computed here, never on disk where
/// the generator is a wasm module.
#[napi]
pub fn groth16_full_prove<'e>(
    env: &'e Env,
    input: Option<String>,
    input_file: Option<String>,
    generator: Either<String, Buffer>,
    zkey: Either<String, Buffer>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let generate = Generate::new(input, input_file, generator)?;
    once(env, zkey.into(), From::Generate(generate), options, report)
}

fn once<'e>(
    env: &'e Env,
    zkey: Source,
    witness: From,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    Settings::of(&options).map_err(reason)?;
    let job = move |report: &Report| {
        on_curve!(zkey_curve(&zkey), once_on(zkey, witness, &options, report)).map_err(explain)
    };
    promise(env, &HEAVY, Report::new(report)?, job, |proved| proved)
}

fn once_on<C: CliCurve>(
    zkey: Source,
    witness: From,
    options: &Options,
    report: &Report,
) -> Result<Proved> {
    let s = Settings::of(options)?;
    let pool = Pool::new(options.threads)?;
    let shot = Residency::OneShot;
    let mut falls = Falls::default();
    // Bytes stay for as long as a device may still fail, so the CPU has them to read.
    let keep = (s.fallback && s.backend != ProveBackend::Cpu).then(|| zkey.clone());
    let read = || pool.run(|| Opened::<C>::read(zkey, shot, &s, report, &mut falls));
    let (key, witness) = match witness {
        From::File(source) => (read()?, Err(source)),
        // The key loads on a second thread beside the witness, which one thread computes. A
        // bad input is reported ahead of anything wrong with the key.
        From::Generate(generate) => {
            let (w, key) = std::thread::scope(|scope| {
                let key = scope.spawn(read);
                (generate.witness::<C>(options, report), key.join())
            });
            let w = w?;
            (key.expect("the key load does not panic")?, Ok(w))
        }
    };
    let sizes = key.sizes();
    let vkey = vkey_of::<C>(options.vkey.as_deref(), sizes)?;
    let w = match witness {
        Err(source) => load_witness::<C>(source)?,
        Ok(w) => {
            ensure!(
                w.len() == sizes.1,
                "the witness generator produced {} wires and the zkey has {}: they are not the \
                 same circuit",
                w.len(),
                sizes.1
            );
            w
        }
    };
    let self_verify = options.self_verify.unwrap_or(true);
    pool.run(|| {
        let source = keep.as_ref();
        let (circuit, kind) = key.prepare(source, &w, shot, &s, report, &mut falls)?;
        let on = (circuit.as_ref(), kind);
        prove_on(
            on,
            &w,
            vkey.as_ref(),
            source,
            self_verify,
            &s,
            report,
            falls,
        )
    })
}

/// A circuit prepared for many proofs.
struct Warm<C: CliCurve> {
    circuit: Box<dyn PreparedCircuit<C>>,
    kind: BackendKind,
    /// What the CPU reloads the key from when the device fails.
    source: Option<Source>,
    settings: Settings,
    /// The load's own pool, which its proofs run on unless they ask for another.
    pool: Pool,
    /// The load's fallback, which every proof then carries.
    falls: Falls,
    /// The options of the load, for the ones a proof leaves out.
    options: Options,
}

enum Circuit {
    Bn254(Warm<Bn254>),
    Bls12_381(Warm<Bls12_381>),
}

fn warm<C: CliCurve>(source: Source, options: Options, report: &Report) -> Result<Warm<C>> {
    let settings = Settings::of(&options)?;
    let pool = Pool::new(options.threads)?;
    let mut falls = Falls::default();
    let keep = (settings.fallback && settings.backend != ProveBackend::Cpu).then(|| source.clone());
    let (circuit, kind) = pool.run(|| {
        let many = Residency::Resident;
        let key = Opened::<C>::read(source, many, &settings, report, &mut falls)?;
        key.prepare(keep.as_ref(), &[], many, &settings, report, &mut falls)
    })?;
    // Checked here as well as at each proof, so a mismatched vkey fails the load.
    if options.vkey.is_some() {
        vkey_of::<C>(
            options.vkey.as_deref(),
            (circuit.n_public(), circuit.n_vars()),
        )?;
    }
    Ok(Warm {
        circuit,
        kind,
        source: keep.filter(|_| kind != BackendKind::Cpu),
        settings,
        pool,
        falls,
        options,
    })
}

impl<C: CliCurve> Warm<C> {
    fn prove(&self, witness: Source, options: &Options, report: &Report) -> Result<Proved> {
        let circuit = self.circuit.as_ref();
        let sizes = (circuit.n_public(), circuit.n_vars());
        let vkey = options.vkey.as_deref().or(self.options.vkey.as_deref());
        let vkey = vkey_of::<C>(vkey, sizes)?;
        let w = load_witness::<C>(witness)?;
        let own = options.threads.map(|n| Pool::new(Some(n))).transpose()?;
        let source = self
            .source
            .as_ref()
            .filter(|_| options.fallback.unwrap_or(true));
        let self_verify = options.self_verify.or(self.options.self_verify);
        own.as_ref().unwrap_or(&self.pool).run(|| {
            prove_on(
                (circuit, self.kind),
                &w,
                vkey.as_ref(),
                source,
                self_verify.unwrap_or(true),
                &self.settings,
                report,
                self.falls.clone(),
            )
        })
    }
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
    /// `None` once closed. An `Arc` so `close` never waits for a proof in flight: the circuit
    /// goes when that proof lets go of it.
    circuit: Mutex<Option<Arc<Circuit>>>,
    /// One proof at a time per prover, as one device's buffers serve them all.
    lane: Arc<Lane>,
}

/// Reads `zkey` (a path or the file's bytes) and prepares it. The curve is its header's.
#[napi]
pub fn load<'e>(
    env: &'e Env,
    zkey: Either<String, Buffer>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    Settings::of(&options).map_err(reason)?;
    let zkey = Source::from(zkey);
    let job = move |report: &Report| {
        Ok(match zkey_curve(&zkey) {
            CurveId::Bn254 => Circuit::Bn254(warm(zkey, options, report)?),
            CurveId::Bls12_381 => Circuit::Bls12_381(warm(zkey, options, report)?),
        })
    };
    promise(env, &HEAVY, Report::new(report)?, job, NativeProver::around)
}

impl NativeProver {
    fn around(circuit: Circuit) -> Self {
        fn sizes<C: CliCurve>(c: &Warm<C>) -> (BackendKind, usize, usize, usize) {
            let on = &c.circuit;
            (c.kind, on.n_public(), on.n_vars(), on.domain_size())
        }
        let (curve, (kind, n_public, n_vars, domain_size)) = match &circuit {
            Circuit::Bn254(c) => (CurveId::Bn254, sizes(c)),
            Circuit::Bls12_381(c) => (CurveId::Bls12_381, sizes(c)),
        };
        Self {
            curve: curve.snarkjs_name().into(),
            backend: kind.as_str().into(),
            n_public: n_public as u32,
            n_vars: n_vars as u32,
            domain_size: domain_size as u32,
            circuit: Mutex::new(Some(Arc::new(circuit))),
            lane: Lane::new(1),
        }
    }
}

#[napi]
impl NativeProver {
    /// A proof of `witness` (a .wtns path or its bytes). It is checked against the key before
    /// it is returned unless `selfVerify` is false, as `groth16 prove --self-verify false`.
    #[napi]
    pub fn prove<'e>(
        &self,
        env: &'e Env,
        witness: Either<String, Buffer>,
        options: Options,
        report: Option<Callback<'_>>,
    ) -> napi::Result<Object<'e>> {
        let circuit = lock(&self.circuit)
            .clone()
            .ok_or_else(|| napi::Error::from_reason("the prover is closed"))?;
        let witness = Source::from(witness);
        let job = move |report: &Report| {
            match circuit.as_ref() {
                Circuit::Bn254(c) => c.prove(witness, &options, report),
                Circuit::Bls12_381(c) => c.prove(witness, &options, report),
            }
            .map_err(explain)
        };
        promise(env, &self.lane, Report::new(report)?, job, |proved| proved)
    }

    /// Releases the circuit, its device buffers with it, once any proof in flight is done.
    #[napi]
    pub fn close(&self) {
        lock(&self.circuit).take();
    }
}

/// The three files' JSON text and how to read it.
struct Claim {
    vkey: String,
    public: String,
    proof: String,
    strictness: Strictness,
}

/// Why a claim does not hold.
enum Refused {
    /// The public signals or the proof do not read, as `what` says.
    Unreadable(&'static str, JsonError),
    Invalid(VerifyError),
}

impl Claim {
    /// The curve is the vkey's. A vkey that does not read is an error, not a verdict.
    fn check(&self) -> Result<Result<(), Refused>> {
        let curve = serde_json::from_str(&self.vkey)
            .ok()
            .and_then(|v| probe::json_curve(&v));
        on_curve!(curve.unwrap_or(CurveId::Bn254), check_on(self))
    }
}

fn check_on<C: CliCurve>(claim: &Claim) -> Result<Result<(), Refused>> {
    let vk =
        VerifyingKey::<C>::from_json_str(&claim.vkey).context("reading the verification key")?;
    let public = match public_from_str_with::<C::ScalarField>(&claim.public, claim.strictness) {
        Ok(public) => public,
        Err(e) => return Ok(Err(Refused::Unreadable("the public signals", e))),
    };
    let proof = match proof_from_str_with::<C>(&claim.proof, claim.strictness) {
        Ok(proof) => proof,
        Err(e) => return Ok(Err(Refused::Unreadable("the proof", e))),
    };
    Ok(snarkrs_lib::verify(&vk, &public, &proof).map_err(Refused::Invalid))
}

/// `groth16 verify` on the three files' JSON text: true for a proof that verifies, false for
/// one that does not, an error for text that cannot be read.
#[napi]
pub fn verify(vkey: String, public: String, proof: String, options: Options) -> napi::Result<bool> {
    let claim = Claim {
        vkey,
        public,
        proof,
        strictness: options.strictness(),
    };
    match claim.check().map_err(reason)? {
        Err(Refused::Unreadable(what, e)) => Err(reason(
            anyhow::Error::from(e).context(format!("reading {what}")),
        )),
        checked => Ok(checked.is_ok()),
    }
}

/// [`verify`] as snarkjs' `groth16.verify` answers: false too for signals or a proof that do
/// not read, and the reason logged.
#[napi]
pub fn groth16_verify<'e>(
    env: &'e Env,
    vkey: String,
    public: String,
    proof: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let claim = Claim {
        vkey,
        public,
        proof,
        strictness: options.strictness(),
    };
    let job = move |report: &Report| {
        let refused = match claim.check()? {
            Ok(()) => {
                report.info("OK!");
                return Ok(true);
            }
            Err(refused) => refused,
        };
        match refused {
            Refused::Unreadable(what, e) => report.error(format_args!("{what} is not valid: {e}")),
            Refused::Invalid(VerifyError::PairingFailed) => report.error("Invalid proof"),
            Refused::Invalid(e) => report.error(format_args!("Invalid proof: {e}")),
        }
        Ok(false)
    };
    promise(env, &QUICK, Report::new(report)?, job, |ok| ok)
}

/// The arguments of a Solidity `verifyProof` call: snarkjs' text on BN254, and on BLS12-381
/// the words of the EIP-2537 contract.
#[napi]
pub fn solidity_calldata<'e>(
    env: &'e Env,
    proof: String,
    public: String,
) -> napi::Result<Object<'e>> {
    let job = move |_: &Report| {
        let proof = serde_json::from_str(&proof).context("reading the proof")?;
        let public = serde_json::from_str(&public).context("reading the public signals")?;
        Ok(match probe::json_curve(&proof) {
            Some(CurveId::Bls12_381) => {
                calldata::groth16_solidity_calldata_bls12_381(&proof, &public)?
            }
            _ => calldata::groth16_solidity_calldata(&proof, &public)?,
        })
    };
    promise(env, &QUICK, Report::new(None)?, job, |text| text)
}
