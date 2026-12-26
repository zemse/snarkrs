//! `groth16 prove` and `fullprove` as one call each, the proof and the public signals in
//! memory: [`prove_files`] from a zkey and a .wtns, [`fullprove`] from a zkey and whatever
//! computes the witness, with the key loading on a second thread meanwhile.
//!
//! Both load the key once a proof. A caller that proves many times on one key prepares it
//! once ([`crate::backend`]) and calls [`crate::prove`]; [`check_public`] is the check to make
//! there before it publishes `w[1..=n_public]`.
//!
//! With the `gnark` feature, `prove_gnark_files` is the same call for gnark's key and solved
//! witness.
//!
//! ```no_run
//! use snarkrs_lib::{formats::probe, fullprove, on_curve, BackendChoice, ProveOptions};
//!
//! # fn witness<C: snarkrs_lib::Curve>() -> Result<Vec<C::ScalarField>, std::io::Error> {
//! #     unimplemented!()
//! # }
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let zkey = std::path::Path::new("circuit.zkey");
//! let options = ProveOptions {
//!     backend: BackendChoice::Auto,
//!     report: &|event| eprintln!("{event}"),
//!     ..ProveOptions::default()
//! };
//! on_curve!(probe::zkey_curve(zkey)?, C => {
//!     // Any source of `Vec<C::ScalarField>`; with the `witness` feature, circom's own is
//!     // `snarkrs_lib::witness::generate::<C>(wasm, input, &generate_options)`.
//!     let proved = fullprove::<C, _>(zkey, witness::<C>, &options)?;
//!     snarkrs_lib::write_proof("proof.json".as_ref(), &proved.proof)?;
//!     snarkrs_lib::write_public("public.json".as_ref(), &proved.public)?;
//! });
//! # Ok(())
//! # }
//! ```

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use snarkrs_field::Curve;
use snarkrs_formats::{wtns::Witness, FormatError, VerifyingKey};
use snarkrs_groth16::{
    prove::{prove, prove_unchecked},
    verify::{verify, VerifyError},
    Proof, ProveError, StageTimings,
};

use crate::auto::{Auto, Residency, Workload};
use crate::backend::{
    load_key, one_pass_of, read_key, BackendChoice, BackendError, BackendKind, Key, LoadError,
    ProveCurve,
};
use crate::fallback::{prove_with_fallback, Cause, Fallback, FallbackError};
use crate::{Event, Report};

#[cfg(feature = "gnark")]
mod gnark;
#[cfg(feature = "gnark")]
pub use gnark::{prove_gnark_files, GnarkProveOptions};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// How [`fullprove`] and [`prove_files`] prove. The default is `groth16 prove`'s: on the CPU,
/// with the proof checked before it is returned.
#[derive(Clone, Copy)]
pub struct ProveOptions<'a> {
    pub backend: BackendChoice,
    /// What `auto` goes by; [`Auto::here`] when `None`. Not read for a named backend.
    pub auto: Option<Auto<'a>>,
    /// Fixed-work MSM scheduling, slower by a circuit-dependent amount. Not a constant-time
    /// guarantee.
    pub constant_work: bool,
    /// Check every query point of the zkey in the prime-order subgroup as it loads
    /// ([`snarkrs_formats::ProvingKey::load_subgroup_checked`]).
    pub subgroup_check: bool,
    /// Verify the proof before it is returned. Off, a key from someone else can read the
    /// witness out of a proof that fails it ([`crate::prove`]), so leave it on for any key
    /// that was not verified against its circuit.
    pub self_verify: bool,
    /// When a GPU proof fails its self-verify or the device faults, prove once more there and
    /// then on the CPU, and go to the CPU at once where the device has too little memory
    /// ([`crate::fallback`]).
    pub fallback: bool,
    /// The circuit's verification_key.json, from a source independent of the zkey. Its
    /// public-input count is held against the zkey's before proving, and under `self_verify`
    /// the proof is verified against it too.
    pub vkey: Option<&'a Path>,
    /// Where the backend `auto` picked and each fallback are reported.
    pub report: Report<'a>,
}

impl Default for ProveOptions<'_> {
    fn default() -> Self {
        ProveOptions {
            backend: BackendChoice::Named(BackendKind::Cpu),
            auto: None,
            constant_work: false,
            subgroup_check: false,
            self_verify: true,
            fallback: true,
            vkey: None,
            report: &|_| {},
        }
    }
}

/// A proof and what it proves.
#[derive(Clone, Debug)]
pub struct Proved<C: Curve> {
    pub proof: Proof<C>,
    /// The public signals, `w[1..=n_public]`, as snarkjs publishes them.
    pub public: Vec<C::ScalarField>,
    /// The name of the backend the proof came from.
    pub backend: &'static str,
    /// The backend that failed the proof first, where [`crate::fallback`] moved it to the CPU.
    pub fell_back_from: Option<&'static str>,
    pub domain_size: usize,
    /// Of the attempt that gave the proof.
    pub timings: StageTimings,
    /// Proving and the self-verify, failed attempts included, and no loading.
    pub elapsed: Duration,
}

/// Inputs refused before any proving, since the proof would publish private wires or be of
/// another circuit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Refusal {
    /// The zkey's public-input count is not the independent vkey's.
    #[error(
        "the zkey says {zkey} public inputs and the vkey says {vkey}; they are not the same \
         circuit, and proving would publish {}",
        if zkey > vkey { "private wires" } else { "too few signals" }
    )]
    PublicCount { zkey: usize, vkey: usize },
    /// With no vkey to say otherwise, a zkey that declares all of its `wires` public.
    #[error(
        "the zkey declares all {wires} witness wires public, so the public signals would hold \
         the entire witness; a verification key from another source confirms a circuit that \
         really has no private inputs"
    )]
    AllPublic { wires: usize },
    /// A witness generator built from another circuit than the zkey.
    #[error(
        "the witness generator produced {generated} wires and the zkey has {zkey}: they are \
         not the same circuit"
    )]
    OtherCircuit { generated: usize, zkey: usize },
    #[error("witness has {len} entries, too short for {n_public} public signals")]
    ShortWitness { len: usize, n_public: usize },
}

/// Whether a key's own `n_public` of its `n_vars` wires may be published.
///
/// `n_public` comes from the zkey and decides how much of the witness is. A key that
/// overstates it publishes private wires, and its own vk agrees with it, so self-verify cannot
/// tell. An independent `vkey` can: its IC has exactly one point per public input plus the
/// constant wire. With none, the one lie that can be refused without one is: a key that calls
/// every wire public.
pub fn check_public<C: Curve>(
    n_public: usize,
    n_vars: usize,
    vkey: Option<&VerifyingKey<C>>,
) -> Result<(), Refusal> {
    match vkey {
        Some(vk) if vk.ic.len() != n_public + 1 => Err(Refusal::PublicCount {
            zkey: n_public,
            vkey: vk.ic.len().saturating_sub(1),
        }),
        None if n_public + 1 >= n_vars => Err(Refusal::AllPublic {
            wires: n_vars.saturating_sub(1),
        }),
        _ => Ok(()),
    }
}

/// Why [`fullprove`] or [`prove_files`] gave no proof.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PipelineError {
    #[error(transparent)]
    Backend(#[from] BackendError),
    /// The zkey did not load.
    #[error("loading {}: {error}", path.display())]
    Zkey { path: PathBuf, error: LoadError },
    /// The .wtns or the independent vkey did not load.
    #[error("loading {}: {error}", path.display())]
    File { path: PathBuf, error: FormatError },
    /// A gnark key or solved witness that did not load, or that is of another circuit.
    #[cfg(feature = "gnark")]
    #[error("loading {}: {error}", path.display())]
    Gnark {
        path: PathBuf,
        error: snarkrs_gnark::GnarkError,
    },
    /// The witness could not be computed: the caller's own error, to downcast. Not a
    /// `source`, since the message is already it.
    #[error("{0}")]
    Witness(BoxError),
    #[error(transparent)]
    Refused(#[from] Refusal),
    /// The backend did not take the key.
    #[error(transparent)]
    Prepare(ProveError),
    /// No proof, or one that did not verify against the zkey's own key.
    #[error(transparent)]
    Prove(ProveError),
    /// The proof went to the CPU, which could not be had for it.
    #[error(transparent)]
    Fallback(Box<FallbackError<PipelineError>>),
    #[error(
        "the proof verifies against the zkey's own key but not against the independent vkey \
         ({0}). The two keys disagree, or the zkey was misread"
    )]
    Vkey(VerifyError),
}

/// A proof of the witness in the .wtns at `witness` under the zkey at `zkey`.
pub fn prove_files<C: ProveCurve>(
    zkey: &Path,
    witness: &Path,
    options: &ProveOptions,
) -> Result<Proved<C>, PipelineError> {
    run(zkey, Source::File(witness), options)
}

/// A proof of the witness `generate` computes under the zkey at `zkey`, which loads on a
/// second thread meanwhile. The witness never touches the disk and is zeroed once proved. An
/// error of `generate`'s comes back as [`PipelineError::Witness`], ahead of anything wrong
/// with the key.
pub fn fullprove<C: ProveCurve, E: Into<Box<dyn std::error::Error + Send + Sync>>>(
    zkey: &Path,
    generate: impl FnOnce() -> Result<Vec<C::ScalarField>, E>,
    options: &ProveOptions,
) -> Result<Proved<C>, PipelineError> {
    let generate = Box::new(|| generate().map_err(Into::into));
    run(zkey, Source::Generate(generate), options)
}

type Generate<'a, F> = Box<dyn FnOnce() -> Result<Vec<F>, BoxError> + 'a>;

enum Source<'a, F> {
    File(&'a Path),
    Generate(Generate<'a, F>),
}

fn run<C: ProveCurve>(
    zkey: &Path,
    source: Source<C::ScalarField>,
    options: &ProveOptions,
) -> Result<Proved<C>, PipelineError> {
    let ProveOptions {
        backend,
        auto,
        constant_work,
        subgroup_check,
        self_verify,
        fallback,
        vkey,
        report,
    } = *options;
    // Before the key is read: a backend this build cannot run is refused without the load.
    let backend_of = |kind| C::backend(kind, constant_work);
    let auto = (backend == BackendChoice::Auto).then(|| auto.unwrap_or_else(Auto::here));
    // A backend that loads the key in one pass (Metal on BN254, the CPU on BLS12-381) is the named one, or `auto`'s
    // where the key's size alone settles it.
    let one_pass = match &auto {
        Some(auto) if !subgroup_check => auto
            .one_pass::<C>(zkey, constant_work, Residency::OneShot, report)
            .map(|(_, load)| load),
        _ => one_pass_of::<C>(backend.kind(), constant_work, subgroup_check)?,
    };
    // Any other `auto` needs the key and the witness to choose, so it is built below, at
    // prepare.
    let named = match one_pass {
        Some(_) => None,
        None => backend.kind().map(backend_of).transpose()?,
    };
    let zkey_error = |error| PipelineError::Zkey {
        path: zkey.to_path_buf(),
        error,
    };
    let read = || read_key::<C>(zkey, subgroup_check).map_err(|e| zkey_error(e.into()));
    let load = || {
        let one_pass = one_pass.as_deref();
        let fallback = fallback.then_some(report);
        load_key(zkey, one_pass, subgroup_check, fallback, constant_work).map_err(zkey_error)
    };
    let (witness, key) = match source {
        Source::File(path) => (Loaded::At(path), load()?),
        // The wasm calculator runs single threaded, so the load's parallel decode has the
        // rest of the machine. A witness error still wins, once the load has been waited out.
        Source::Generate(generate) => {
            let (w, key) = beside(load, || generate().map(Witness::<C>::from));
            (Loaded::Generated(w.map_err(PipelineError::Witness)?), key?)
        }
    };
    let (n_public, n_vars) = (key.n_public(), key.n_vars());
    let file_error = |path: &Path| {
        let path = path.to_path_buf();
        move |error| PipelineError::File { path, error }
    };
    let vk = vkey
        .map(|path| VerifyingKey::<C>::from_json(path).map_err(file_error(path)))
        .transpose()?;
    check_public(n_public, n_vars, vk.as_ref())?;
    let witness = match witness {
        Loaded::At(path) => Witness::<C>::load(path).map_err(file_error(path))?,
        // A .wtns of another circuit is left to the prover to trip over.
        Loaded::Generated(w) if w.len() != n_vars => {
            return Err(Refusal::OtherCircuit {
                generated: w.len(),
                zkey: n_vars,
            }
            .into())
        }
        Loaded::Generated(w) => w,
    };
    let w: &[C::ScalarField] = &witness;
    // Checked here, not at the slice below, so a witness that does not match the key costs
    // the load and nothing else. On a large circuit the proof is tens of seconds.
    if w.len() <= n_public {
        return Err(Refusal::ShortWitness {
            len: w.len(),
            n_public,
        }
        .into());
    }
    let cpu = || {
        let cpu = backend_of(BackendKind::Cpu)?;
        cpu.prepare(read()?).map_err(PipelineError::Prepare)
    };
    // A key the device has no room for is refused before anything is uploaded and would be
    // refused again, so under `fallback` it goes straight to the CPU, as a proof refused for
    // memory does.
    let circuit = match key {
        Key::Prepared(circuit) => circuit,
        Key::Loaded(pk) => {
            let prover = match named {
                Some(prover) => prover,
                None => {
                    let work = Workload::of(&pk, w, constant_work);
                    let auto = auto.unwrap_or_else(Auto::here);
                    auto.prover::<C>(&work, Residency::OneShot, report)?.1
                }
            };
            match prover.prepare(*pk) {
                Err(e @ ProveError::DeviceMemory { .. }) if fallback => {
                    report(Event::Fallback(Fallback::Refused {
                        backend: prover.name(),
                        cause: Cause::DeviceMemory(e.to_string()),
                    }));
                    cpu()?
                }
                prepared => prepared.map_err(PipelineError::Prepare)?,
            }
        }
    };

    // Stage 10's blinders come from the OS CSPRNG, and no option seeds them: a reused (r, s)
    // across two proofs of different witnesses leaks the witness.
    let mut rng = crate::rand::thread_rng();
    let mut timings = StageTimings::default();
    let mut fell_back = false;
    let started = Instant::now();
    let proof = if self_verify && fallback {
        // The key moved into the accelerator at prepare, so the CPU loads its own, and under
        // `constant_work` keeps that promise too.
        prove_with_fallback(
            circuit.as_ref(),
            w,
            &mut rng,
            &mut timings,
            cpu,
            &mut |step| {
                fell_back |= matches!(step, Fallback::Cpu { .. } | Fallback::Refused { .. });
                report(Event::Fallback(step));
            },
        )
        .map_err(|e| match e {
            FallbackError::Prove(e) => PipelineError::Prove(e),
            e => PipelineError::Fallback(Box::new(e)),
        })?
    } else if self_verify {
        prove(circuit.as_ref(), w, &mut rng, &mut timings).map_err(PipelineError::Prove)?
    } else {
        prove_unchecked(circuit.as_ref(), w, &mut rng, &mut timings)
            .map_err(PipelineError::Prove)?
    };
    let elapsed = started.elapsed();
    // The public signals are the witness prefix, which is what snarkjs publishes.
    let public = &w[1..=n_public];
    if let (true, Some(vk)) = (self_verify, &vk) {
        verify(vk, public, &proof).map_err(PipelineError::Vkey)?;
    }
    let prepared_on = circuit.backend_name();
    Ok(Proved {
        proof,
        public: public.to_vec(),
        backend: if fell_back { "cpu" } else { prepared_on },
        fell_back_from: fell_back.then_some(prepared_on),
        domain_size: circuit.domain_size(),
        timings,
        elapsed,
    })
}

/// Where the witness is once the key has loaded.
enum Loaded<'a, C: Curve> {
    At(&'a Path),
    Generated(Witness<C>),
}

/// `here` on this thread while `load` runs on another. In a rayon pool that one is the
/// pool's, so the load decodes on the pool the caller installed and not on the global one.
fn beside<T, L: Send>(load: impl FnOnce() -> L + Send, here: impl FnOnce() -> T) -> (T, L) {
    if rayon::current_thread_index().is_none() {
        return std::thread::scope(|s| {
            let load = s.spawn(load);
            let here = here();
            (here, load.join().expect("the key load does not panic"))
        });
    }
    let mut loaded = None;
    let here = rayon::in_place_scope(|s| {
        s.spawn(|_| loaded = Some(load()));
        here()
    });
    (here, loaded.expect("the scope waits for the load"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::Bn254;

    /// The key's own count against an independent vkey's, and with none the one count that
    /// would publish everything.
    #[test]
    fn a_key_that_publishes_too_much_is_refused() {
        let multiplier = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/fixtures/multiplier/verification_key.json");
        let vk = VerifyingKey::<Bn254>::from_json(&multiplier).unwrap();
        let check = |n_public, vk| check_public::<Bn254>(n_public, 6, vk);
        assert_eq!(check(3, Some(&vk)), Ok(()));
        for zkey in [2, 4, 5] {
            assert_eq!(
                check(zkey, Some(&vk)),
                Err(Refusal::PublicCount { zkey, vkey: 3 })
            );
        }
        assert_eq!(check(4, None), Ok(()));
        for all in [5, 6] {
            assert_eq!(check(all, None), Err(Refusal::AllPublic { wires: 5 }));
        }
        let e = Refusal::PublicCount { zkey: 4, vkey: 3 }.to_string();
        assert!(e.contains("private wires"), "{e}");
        let e = Refusal::PublicCount { zkey: 2, vkey: 3 }.to_string();
        assert!(e.contains("too few signals"), "{e}");
    }

    #[cfg(feature = "ceremony")]
    mod on_a_key {
        use super::*;
        use crate::backend::CeremonyBackends;
        use snarkrs_ceremony::{contribute, phase1, prepare, setup, KeySource};
        use snarkrs_field::bls12_381::Bls12_381;
        use snarkrs_formats::{export_json, wtns::wtns_bytes};
        use std::sync::Mutex;

        mod multiplier {
            include!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../test-support/multiplier.rs"
            ));
        }

        /// The multiplier's keys on `C`: `zkey` and `other`, of two contributions, each with
        /// its vkey, and `wtns`.
        struct Files(PathBuf);

        impl Files {
            fn new<C: CeremonyBackends>(test: &str) -> Self {
                let dir = format!("snarkrs-pipeline-{test}-{:?}-{}", C::ID, std::process::id());
                let files = Files(std::env::temp_dir().join(dir));
                std::fs::create_dir_all(&files.0).unwrap();
                let at = |name: &str| files.at(name);
                std::fs::write(at("r1cs"), multiplier::r1cs(C::ID)).unwrap();
                std::fs::write(at("wtns"), wtns_bytes(&multiplier::witness::<C>())).unwrap();
                phase1::ptau_new::<C>(3, &at("new")).unwrap();
                let cpu = BackendKind::Cpu;
                let (fft, msm) = (C::group_fft(cpu).unwrap(), C::msm(cpu).unwrap());
                let options = prepare::PrepareOptions::default();
                prepare::prepare_phase2::<C>(&at("new"), &at("ptau"), &fft, &options).unwrap();
                let options = setup::SetupOptions::default();
                setup::setup::<C>(&at("r1cs"), &at("ptau"), &at("0"), &msm, &options).unwrap();
                for (zkey, vkey) in [("zkey", "vkey"), ("other", "other_vkey")] {
                    let (key, options) = (C::key_scale(cpu).unwrap(), Default::default());
                    let source = KeySource::Entropy(zkey);
                    contribute::contribute_with::<C>(
                        &at("0"),
                        &at(zkey),
                        None,
                        source,
                        key.as_ref(),
                        &options,
                    )
                    .unwrap();
                    let mut out = std::fs::File::create(at(vkey)).unwrap();
                    export_json::zkey_export_verificationkey(&at(zkey), &mut out).unwrap();
                }
                files
            }

            fn at(&self, name: &str) -> PathBuf {
                self.0.join(name)
            }
        }

        impl Drop for Files {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn witness<C: Curve>() -> Result<Vec<C::ScalarField>, std::io::Error> {
            Ok(multiplier::witness::<C>())
        }

        fn proves<C: ProveCurve + CeremonyBackends>() {
            let files = Files::new::<C>("proves");
            let (zkey, vkey) = (files.at("zkey"), files.at("vkey"));
            let vk = VerifyingKey::<C>::from_json(&vkey).unwrap();
            let public: Vec<_> = [105u64, 3, 5].map(C::ScalarField::from).to_vec();
            let holds = |proved: Proved<C>, backend: Option<&str>| {
                assert_eq!(proved.public, public);
                assert_eq!((proved.domain_size, proved.fell_back_from), (8, None));
                assert!(backend.is_none_or(|b| b == proved.backend));
                verify(&vk, &proved.public, &proved.proof).unwrap();
            };
            let cpu = C::backend(BackendKind::Cpu, false).unwrap().name();
            for constant_work in [false, true] {
                for subgroup_check in [false, true] {
                    let options = ProveOptions {
                        constant_work,
                        subgroup_check,
                        vkey: Some(&vkey),
                        report: &|e| panic!("{e}"),
                        ..Default::default()
                    };
                    let files = prove_files::<C>(&zkey, &files.at("wtns"), &options);
                    holds(files.unwrap(), Some(cpu));
                    holds(
                        fullprove::<C, _>(&zkey, witness::<C>, &options).unwrap(),
                        Some(cpu),
                    );
                }
            }
            // On a pool of the caller's, the load among its one thread's work.
            let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
            let on_pool =
                || fullprove::<C, _>(&zkey, witness::<C>, &ProveOptions::default()).unwrap();
            holds(pool.unwrap().install(on_pool), Some(cpu));
            // `auto` says what it picked.
            let said = Mutex::new(Vec::new());
            let options = ProveOptions {
                backend: BackendChoice::Auto,
                auto: Some(Auto {
                    threads: 1,
                    profile: None,
                }),
                report: &|e| said.lock().unwrap().push(e.to_string()),
                ..Default::default()
            };
            let proved = fullprove::<C, _>(&zkey, witness::<C>, &options).unwrap();
            holds(proved, None);
            let said = said.into_inner().unwrap();
            assert!(said[0].starts_with("backend auto: "), "{said:?}");
            assert!(said[0].contains("groth16 prove at 2^"), "{said:?}");
        }

        #[test]
        fn a_file_and_a_generator_prove_the_same_on_bn254() {
            proves::<Bn254>();
        }

        #[test]
        fn a_file_and_a_generator_prove_the_same_on_bls12_381() {
            proves::<Bls12_381>();
        }

        fn refuses<C: ProveCurve + CeremonyBackends>() {
            let files = Files::new::<C>("refuses");
            let zkey = files.at("zkey");
            let options = ProveOptions::default();
            let error = |zkey: &Path, w: Vec<C::ScalarField>, options: &ProveOptions| {
                fullprove::<C, std::io::Error>(zkey, || Ok(w), options).unwrap_err()
            };
            let good = multiplier::witness::<C>;

            // The generator's own error comes back, ahead of the key's.
            let generate = || Err(std::io::Error::other("no input"));
            let e = fullprove::<C, _>(&files.at("missing"), generate, &options).unwrap_err();
            let PipelineError::Witness(e) = e else {
                panic!("{e}")
            };
            assert_eq!(
                e.downcast::<std::io::Error>().unwrap().to_string(),
                "no input"
            );
            let e = error(&files.at("missing"), good(), &options);
            assert!(matches!(e, PipelineError::Zkey { .. }), "{e}");
            assert!(e.to_string().contains("missing: "), "{e}");

            // Another circuit's witness, by a generator and in a file.
            let e = error(&zkey, good()[..5].to_vec(), &options);
            let want = Refusal::OtherCircuit {
                generated: 5,
                zkey: 6,
            };
            assert!(
                matches!(e, PipelineError::Refused(r) if r == want),
                "{want}"
            );
            std::fs::write(files.at("short"), wtns_bytes(&good()[..3])).unwrap();
            let e = prove_files::<C>(&zkey, &files.at("short"), &options).unwrap_err();
            let want = Refusal::ShortWitness {
                len: 3,
                n_public: 3,
            };
            assert!(
                matches!(e, PipelineError::Refused(r) if r == want),
                "{want}"
            );
            let e = prove_files::<C>(&zkey, &files.at("missing"), &options).unwrap_err();
            assert!(matches!(e, PipelineError::File { .. }), "{e}");

            // A witness that does not satisfy the circuit is no proof, unless nobody looks.
            let mut wrong = good();
            wrong[5] += C::ScalarField::from(1u64);
            for fallback in [false, true] {
                let options = ProveOptions {
                    fallback,
                    ..options
                };
                let e = error(&zkey, wrong.clone(), &options);
                let unverified = |e: &ProveError| matches!(e, ProveError::SelfVerify(_));
                assert!(
                    matches!(&e, PipelineError::Prove(e) if unverified(e)),
                    "{e}"
                );
            }
            let unchecked = ProveOptions {
                self_verify: false,
                ..options
            };
            let made = fullprove::<C, std::io::Error>(&zkey, || Ok(wrong), &unchecked).unwrap();
            let vk = VerifyingKey::<C>::from_json(&files.at("vkey")).unwrap();
            assert!(verify(&vk, &made.public, &made.proof).is_err());

            // An independent vkey: of another contribution, and of another circuit's count.
            let other = files.at("other_vkey");
            let held = ProveOptions {
                vkey: Some(&other),
                ..options
            };
            let e = error(&zkey, good(), &held);
            assert!(matches!(e, PipelineError::Vkey(_)), "{e}");
            let mut fewer = VerifyingKey::<C>::from_json(&other).unwrap();
            fewer.ic.pop();
            let e = check_public::<C>(3, 6, Some(&fewer)).unwrap_err();
            assert_eq!(e, Refusal::PublicCount { zkey: 3, vkey: 2 });

            // A backend this build lacks, before the key is looked for.
            for kind in BackendKind::ALL.into_iter().filter(|k| !k.built()) {
                let options = ProveOptions {
                    backend: kind.into(),
                    report: &|e| panic!("{e}"),
                    ..options
                };
                let e = error(&files.at("missing"), good(), &options);
                assert!(matches!(e, PipelineError::Backend(_)), "{e}");
            }
        }

        #[test]
        fn what_cannot_be_proved_is_refused_by_name() {
            refuses::<Bn254>();
            refuses::<Bls12_381>();
        }
    }
}
