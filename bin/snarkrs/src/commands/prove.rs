//! `groth16 prove` and `fullprove`: [`snarkrs_lib::pipeline`] under the command line's
//! options, then the proof written.

use std::path::Path;

use crate::curve::CliCurve;
use crate::{auto, log, publish, ProveBackend};
use anyhow::{anyhow, Result};
use snarkrs_lib::field::stages;
use snarkrs_lib::pipeline::{PipelineError, Refusal};
use snarkrs_lib::{fullprove, prove_files, ProveOptions, Proved};
use snarkrs_witness::WitnessError;

use super::groth16::ProveOpts;
use super::wtns::witness_failed;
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
    let generate = || snarkrs_witness::generate::<C>(generator, input, &native.options());
    let proved = match with_options(opts, |o| fullprove::<C, _>(zkey, generate, o))? {
        Err(PipelineError::Witness(e)) => {
            return match e.downcast::<WitnessError>() {
                Ok(e) => Ok(witness_failed(&e)),
                Err(e) => Err(anyhow!("{e}")),
            }
        }
        proved => proved.map_err(|e| worded(e, opts))?,
    };
    finish(proved, proof, public, opts)?;
    log::tip_witness();
    Ok(0)
}

/// `groth16 prove`, from a .wtns.
pub(crate) fn run_prove<C: CliCurve>(
    zkey: &Path,
    witness: &Path,
    proof: &Path,
    public: &Path,
    opts: &ProveOpts,
) -> Result<()> {
    let proved = with_options(opts, |o| prove_files::<C>(zkey, witness, o))?;
    finish(proved.map_err(|e| worded(e, opts))?, proof, public, opts)
}

/// `prove` under `opts` as the library takes them.
fn with_options<R>(opts: &ProveOpts, prove: impl FnOnce(&ProveOptions) -> R) -> Result<R> {
    if let Some(n) = opts.threads {
        crate::set_threads(n)?;
    }
    let pool = auto::pool_threads(opts.threads);
    if opts.stage_timings {
        stages::record();
    }
    Ok(prove(&ProveOptions {
        backend: opts.backend.into(),
        // A named backend asks no profile, and says nothing of one.
        auto: (opts.backend == ProveBackend::Auto).then(|| auto::here(pool)),
        constant_work: opts.constant_work,
        subgroup_check: opts.subgroup_check,
        self_verify: opts.self_verify,
        fallback: opts.fallback,
        vkey: opts.vkey.as_deref(),
        report: &log::event,
    }))
}

/// A refusal or a failure in the command line's words, its flags and its files.
fn worded(e: PipelineError, opts: &ProveOpts) -> anyhow::Error {
    match e {
        PipelineError::Refused(Refusal::PublicCount { zkey, vkey }) => anyhow!(
            "the zkey says {zkey} public inputs and the vkey says {vkey}; they are not the \
             same circuit, and proving would write {} to public.json",
            if zkey > vkey {
                "private wires"
            } else {
                "too few signals"
            }
        ),
        PipelineError::Refused(Refusal::AllPublic { wires }) => anyhow!(
            "the zkey declares all {wires} witness wires public, so public.json would hold the \
             entire witness; pass --vkey to confirm the circuit really has no private inputs"
        ),
        PipelineError::Vkey(e) => anyhow!(
            "the proof verifies against the zkey's own key but not against --vkey ({e}). \
             Nothing has been written. The two keys disagree, or the zkey was misread."
        ),
        // No hint to turn the check off: from a hostile key, an unverified proof is what
        // carries the witness out (`prove`'s docs).
        e @ (PipelineError::Prove(_) | PipelineError::Fallback(_)) if opts.self_verify => {
            anyhow::Error::from(e).context(
                "Nothing has been written. A proof that fails its own key is a wrong witness, a \
                 bad key or a faulty backend: check the witness with `snarkrs wtns check`, the \
                 key with `snarkrs zkey verify` against the circuit and the ptau, and retry \
                 with --backend cpu.",
            )
        }
        e => e.into(),
    }
}

/// proof.json and public.json, and [`print_timings`] under `--stage-timings`.
fn finish<C: CliCurve>(
    proved: Proved<C>,
    proof_out: &Path,
    public_out: &Path,
    opts: &ProveOpts,
) -> Result<()> {
    // As one set, so a failure on public.json does not leave a new proof beside the old
    // signals, as snarkjs can.
    publish::publish_proof(proof_out, &proved.proof, public_out, &proved.public)?;
    if opts.stage_timings {
        print_timings(&proved, opts.backend == ProveBackend::Auto);
    }
    Ok(())
}

/// What `--stage-timings` prints. `auto` is whether `--backend auto` picked the backend.
pub(crate) fn print_timings<C: CliCurve>(proved: &Proved<C>, auto: bool) {
    let t = proved.timings;
    let total = proved.elapsed.as_micros() as u64;
    let known = t.gather_us + t.ntt_us + t.pointwise_us + t.msm_us + t.assemble_us + t.verify_us;
    match proved.fell_back_from {
        Some(from) if auto => println!("backend        cpu (fallback from {from}, auto)"),
        Some(from) => println!("backend        cpu (fallback from {from})"),
        None if auto => println!("backend        {} (auto)", proved.backend),
        None => println!("backend        {}", proved.backend),
    }
    println!("domain size    {}", proved.domain_size);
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
    println!("proved in {:.1} ms", proved.elapsed.as_secs_f64() * 1000.0);
    // Before the proof, and overlapping, so in no sum above.
    let load = stages::finish();
    if !load.is_empty() {
        println!("load stage                        start us    took us");
    }
    for s in load {
        println!("{:<32}{:>10} {:>10}", s.name, s.start_us, s.us);
    }
}
