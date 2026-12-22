//! `groth16 prove` and `fullprove`: load the key, get the witness, prove, verify, write.

use std::path::Path;

use anyhow::{Context, Result};
use snarkrs_cli::curve::CliCurve;
use snarkrs_cli::{log, publish, BackendKind, Key, ProveBackend};
use snarkrs_formats::{wtns::WitnessOf, VerifyingKeyOf};
use snarkrs_groth16::{
    prove::{prove, prove_unchecked},
    verify::verify,
    ProveError, StageTimings,
};
use snarkrs_witness::WitnessError;

use super::groth16::ProveOpts;
use super::wtns::{generate_witness, witness_failed};
use super::Native;

/// `groth16 fullprove`: `prove`, with the witness computed here instead of read from a file.
/// From the wasm it stays in memory; a native binary writes it to a private temp file that
/// is zeroed and removed before the key is even loaded.
pub(crate) fn run_fullprove<C: CliCurve>(
    input: &Path,
    generator: &Path,
    native: &Native,
    zkey: &Path,
    proof: &Path,
    public: &Path,
    opts: &ProveOpts,
) -> Result<u8> {
    let generate = || generate_witness::<C>(generator, native, input).map_err(anyhow::Error::from);
    match run_prove::<C>(
        zkey,
        WitnessFrom::Generate(Box::new(generate)),
        proof,
        public,
        opts,
    ) {
        Ok(()) => {
            log::tip_witness();
            Ok(0)
        }
        Err(e) => match e.downcast_ref::<WitnessError>() {
            Some(we) => Ok(witness_failed(we)),
            None => Err(e),
        },
    }
}

/// Where `run_prove` gets its witness, in the field `F`.
pub(crate) enum WitnessFrom<'a, F> {
    /// A `.wtns`, as `groth16 prove` takes it.
    File(&'a Path),
    /// Computed in this process, as `groth16 fullprove` does. Called once the process can
    /// no longer dump core, while the key loads beside it; a bad input is reported ahead
    /// of anything wrong with the key.
    Generate(Box<dyn FnOnce() -> Result<Vec<F>> + 'a>),
}

/// A witness that is zeroed when it drops, on the error paths as well.
struct Scrubbed<P: ark_ff::FpConfig<4>>(Vec<ark_ff::Fp256<P>>);

impl<P: ark_ff::FpConfig<4>> Drop for Scrubbed<P> {
    fn drop(&mut self) {
        snarkrs_groth16::scrub(&mut self.0);
    }
}

pub(crate) fn run_prove<C: CliCurve>(
    zkey: &Path,
    witness: WitnessFrom<C::ScalarField>,
    proof_out: &Path,
    public_out: &Path,
    opts: &ProveOpts,
) -> Result<()> {
    let ProveOpts {
        backend,
        stage_timings,
        self_verify,
        ref vkey,
        fallback,
        constant_work,
        threads,
        subgroup_check,
    } = *opts;
    if let Some(n) = threads {
        snarkrs_cli::set_threads(n)?;
    }
    // Before the key is read: a backend this binary cannot run, or one that cannot keep
    // --constant-work's promise, is refused without the load.
    let backend_of = |kind| C::backend(kind, constant_work);
    // A backend that loads the key in one pass (Metal on BN254) is the explicit one.
    let one_pass = snarkrs_cli::one_pass_of::<C>(backend.kind(), constant_work, subgroup_check)?;
    // `auto` needs the key and the witness to choose, so it is built below, at prepare.
    let explicit = match one_pass {
        Some(_) => None,
        None => backend.kind().map(backend_of).transpose()?,
    };
    let context = || format!("loading {}", zkey.display());
    let load = || snarkrs_cli::read_key::<C>(zkey, subgroup_check, &context);
    // A key the one-pass device has no room for goes to the CPU, as a key refused for memory
    // at prepare does below.
    let load_key = || {
        let one_pass = one_pass.as_deref();
        snarkrs_cli::load_key(
            zkey,
            one_pass,
            subgroup_check,
            fallback,
            constant_work,
            &context,
        )
    };
    let (generated, witness, key) = match witness {
        WitnessFrom::File(path) => (None, Some(path), load_key()?),
        // The key loads on a second thread while the witness is computed on this one: the
        // wasm calculator runs single threaded, so the load's parallel decode has the rest
        // of the machine. A witness error still wins, once the load has been waited out.
        WitnessFrom::Generate(generate) => {
            let (w, pk) = std::thread::scope(|s| {
                let pk = s.spawn(load_key);
                let w = generate().map(Scrubbed);
                (w, pk.join().expect("the key load does not panic"))
            });
            (Some(w?), None, pk?)
        }
    };
    let (n_public, n_vars) = (key.n_public(), key.n_vars());
    // `n_public` comes from the zkey and decides how much of the witness is written to
    // public.json. A key that overstates it publishes private wires, and its own vk agrees
    // with it, so self-verify cannot tell. An independent vkey can: its IC has exactly one
    // point per public input plus the constant wire.
    let vk = vkey
        .as_deref()
        .map(|path| {
            VerifyingKeyOf::<C>::from_json(path)
                .with_context(|| format!("loading {}", path.display()))
        })
        .transpose()?;
    match &vk {
        Some(vk) => anyhow::ensure!(
            vk.ic.len() == n_public + 1,
            "the zkey says {n_public} public inputs and the vkey says {}; they are not the \
             same circuit, and proving would write {} to public.json",
            vk.ic.len() - 1,
            if n_public + 1 > vk.ic.len() {
                "private wires"
            } else {
                "too few signals"
            }
        ),
        // With no vkey, the one lie that can be refused without one: a key that calls every
        // wire public would write the whole witness out.
        None => anyhow::ensure!(
            n_public + 1 < n_vars,
            "the zkey declares all {} witness wires public, so public.json would hold the \
             entire witness; pass --vkey to confirm the circuit really has no private inputs",
            n_vars - 1
        ),
    }
    let owned = match (generated, witness) {
        (Some(w), _) => {
            // A generator built from another circuit, which a .wtns cannot be checked for
            // until the prover trips over it.
            anyhow::ensure!(
                w.0.len() == n_vars,
                "the witness generator produced {} wires and the zkey has {}: they are not \
                 the same circuit",
                w.0.len(),
                n_vars
            );
            w
        }
        (None, Some(path)) => Scrubbed(
            WitnessOf::<C>::load(path)
                .with_context(|| format!("loading {}", path.display()))?
                .0,
        ),
        (None, None) => unreachable!("a witness is either a file or generated"),
    };
    let w: &[C::ScalarField] = &owned.0;
    // Checked here, not at the slice below, so a witness that does not match the key costs
    // the load and nothing else. On a large circuit the proof is tens of seconds.
    anyhow::ensure!(
        w.len() > n_public,
        "witness has {} entries, too short for {n_public} public signals",
        w.len()
    );
    // A key the device has no room for is refused before anything is uploaded and would be
    // refused again, so under --fallback it goes straight to the CPU, as a proof refused for
    // memory does.
    let circuit = match key {
        Key::Prepared(circuit) => circuit,
        Key::Loaded(pk) => {
            let prover = match explicit {
                Some(prover) => prover,
                None => {
                    C::auto(
                        &pk,
                        w,
                        constant_work,
                        snarkrs_cli::auto::Residency::OneShot,
                        snarkrs_cli::auto::pool_threads(threads),
                    )?
                    .1
                }
            };
            match prover.prepare(*pk) {
                Err(e @ ProveError::DeviceMemory { .. }) if fallback => {
                    let cause = snarkrs_cli::fallback::Cause::DeviceMemory(e.to_string());
                    eprintln!(
                        "warning: the {} proof {cause}; proving on the cpu",
                        prover.name()
                    );
                    backend_of(BackendKind::Cpu)?.prepare(load()?)?
                }
                prepared => prepared?,
            }
        }
    };

    // Stage 10's blinders come from the OS CSPRNG. Nothing on this command offers a seed
    // override: a reused (r, s) across two proofs of different witnesses leaks the witness.
    // `snarkrs trace` does fix them, and writes no proof.json for exactly that reason.
    let mut rng = ark_std::rand::thread_rng();
    let mut t = StageTimings::default();
    let started = std::time::Instant::now();
    // Verify before writing, not after, so a bad proof never reaches the filesystem where
    // something downstream might pick it up. `prove` does it, and validates the proof's
    // points first; see its docs for why that check is also what keeps a hostile key from
    // reading the witness out of `C`.
    // Set when the proof came from the CPU fallback, so --stage-timings names the backend
    // that actually produced the numbers it prints.
    let fell_back = std::cell::Cell::new(false);
    let proof = if self_verify {
        let attempt = if fallback {
            snarkrs_cli::fallback::prove_with_fallback_of(
                circuit.as_ref(),
                w,
                &mut rng,
                &mut t,
                || {
                    // The key moved into the accelerator at prepare, so the CPU loads its
                    // own. Under --constant-work the fallback keeps the promise too.
                    Ok(backend_of(BackendKind::Cpu)?.prepare(load()?)?)
                },
                &mut |step| {
                    use snarkrs_cli::fallback::Fallback::*;
                    if matches!(step, Cpu { .. } | Refused { .. }) {
                        fell_back.set(true);
                    }
                    match step {
                        Retry { backend, cause } => eprintln!(
                            "warning: the {backend} proof {cause}; proving again on {backend}"
                        ),
                        Refused { backend, cause } => {
                            eprintln!("warning: the {backend} proof {cause}; proving on the cpu")
                        }
                        Cpu { backend, cause } => eprintln!(
                            "warning: the second {backend} proof {cause}; proving on the cpu"
                        ),
                        DeviceSuspect { backend } => eprintln!(
                            "warning: the cpu proof verified, so {backend} failed the same \
                             proof twice; treat that device as suspect"
                        ),
                    }
                },
            )
        } else {
            prove(circuit.as_ref(), w, &mut rng, &mut t).map_err(Into::into)
        };
        // No hint to turn the check off: from a hostile key, an unverified proof is what
        // carries the witness out (`prove`'s docs).
        attempt.map_err(|e| {
            e.context(
                "Nothing has been written. A proof that fails its own key is a wrong witness, a \
                 bad key or a faulty backend: check the witness with `snarkrs wtns check`, the \
                 key with `snarkrs zkey verify` against the circuit and the ptau, and retry \
                 with --backend cpu.",
            )
        })?
    } else {
        prove_unchecked(circuit.as_ref(), w, &mut rng, &mut t)?
    };
    let elapsed = started.elapsed();

    // The public signals are the witness prefix, which is what snarkjs publishes. Taken
    // from the witness rather than copied from an existing public.json so that `prove`
    // needs nothing but the zkey and the witness.
    let public = &w[1..=n_public];
    if let (true, Some(vk)) = (self_verify, &vk) {
        verify(vk, public, &proof).map_err(|e| {
            anyhow::anyhow!(
                "the proof verifies against the zkey's own key but not against --vkey ({e}). \
                 Nothing has been written. The two keys disagree, or the zkey was misread."
            )
        })?;
    }

    // As one set, so a failure on public.json does not leave a new proof beside the old
    // signals, as snarkjs can.
    publish::publish_proof(proof_out, &proof, public_out, public)?;
    // Written out, so the in-memory copy has nothing left to do. `Scrubbed` zeroes it as
    // it drops, and the backend's own scratch (H, stage 0's B and C) is zeroed by
    // `snarkrs-groth16` as it drops.

    if stage_timings {
        let total = elapsed.as_micros() as u64;
        let known =
            t.gather_us + t.ntt_us + t.pointwise_us + t.msm_us + t.assemble_us + t.verify_us;
        let auto = match backend {
            ProveBackend::Auto => ", auto",
            _ => "",
        };
        match fell_back.get() {
            true => println!(
                "backend        cpu (fallback from {}{auto})",
                circuit.backend_name()
            ),
            false if auto.is_empty() => println!("backend        {}", circuit.backend_name()),
            false => println!("backend        {} (auto)", circuit.backend_name()),
        }
        println!("domain size    {}", circuit.domain_size());
        println!("gather      us {:>10}", t.gather_us);
        println!("ntt         us {:>10}", t.ntt_us);
        println!("pointwise   us {:>10}", t.pointwise_us);
        println!("msm         us {:>10}", t.msm_us);
        println!("assemble    us {:>10}", t.assemble_us);
        println!("verify      us {:>10}", t.verify_us);
        // Only under `G16_MSM_SERIAL=1` on the cpu backend, where `msm` above is their sum,
        // so they are not added to `attributed` again.
        if let Some(m) = t.msm_split {
            println!("msm a       us {:>10}", m.a_us);
            println!("msm b_g2    us {:>10}", m.b_g2_us);
            println!("msm b_g1    us {:>10}", m.b_g1_us);
            println!("msm l       us {:>10}", m.l_us);
            println!("msm h       us {:>10}", m.h_us);
        }
        // Attributed and total are printed separately rather than one being derived from
        // the other, so any stage that forgets to report shows up as a gap.
        println!("attributed  us {:>10}", known);
        println!("total       us {:>10}", total);
        println!("proved in {:.1} ms", elapsed.as_secs_f64() * 1000.0);
    }
    Ok(())
}
