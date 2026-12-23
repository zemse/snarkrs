//! U11's acceptance tests: whole proofs, on a real GPU, against the CPU backend and against
//! our own verifier.
//!
//! Everything before this unit checked a stage. This file checks the thing the project is
//! for. Native only, for the reason in `tests/device.rs`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_field::{AffineRepr, Bn254, Fr, One, Zero};
use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::prove::{prove, prove_with_blinders};
use snarkrs_groth16::verify::verify;
use snarkrs_groth16::{Backend, HPoly, ProveError, StageTimings};
use snarkrs_wgpu::backend::WgpuProver;
use snarkrs_wgpu::{Bases, G1Curve, G2Curve, Group, Job, MontConvert, MsmResult, Source};
use snarkrs_wgpu::{LimitsProfile, WgpuBackend, Work};

#[path = "gpulock/mod.rs"]
mod gpulock;

/// Serialises the tests in this binary against each other.
///
/// # This is not tidiness, and the reason is a measurement nobody expected
///
/// Every test here proves on the one device [`device`] hands out, and
/// `WgpuBackend::exclusive` already serialises the GPU section of a proof, so a lock here
/// buys nothing for correctness *on one device*. What it buys is that
/// `a_whole_proof_submits_once_for_h_then_per_msm_slab_and_the_readback_is_bounded` can read
/// a device-global submit counter and get the number this binary's own proof made rather
/// than the number four concurrent tests made: the first draft of that test read 18 where
/// the answer was 2.
///
/// The obvious fix was to give that one test a **second** `WgpuBackend`, so its counter was
/// private. That is what the second draft did, and it made three unrelated tests fail with
/// `PairingFailed` about one run in two. Bisected:
///
/// ```text
/// one device, 4 threads proving          12 runs, 0 wrong   <- see below
/// two processes, one device each         2 runs,  0 wrong
/// two devices in one process, tiny load  3 runs,  0 wrong
/// two devices in one process, serialised 24 reps, 0 wrong
/// two devices in one process, concurrent 36 reps, 7 wrong
/// ```
///
/// **Two `wgpu::Device`s in one process, both under load, silently produce wrong results on
/// this machine.** The same two workloads in two *processes* are fine, so it is neither GPU
/// contention nor total memory. No uncaptured error is raised and the device-lost callback
/// (added in `crate::device` while chasing this) never fires. The wrong values are always
/// whole stage outputs: H identical to the previous proof's, or four of the five MSMs wrong
/// with the first one right. M2 Max, wgpu 30.0.1, Metal, `STRICT_WEBGPU_COMPLIANCE` on,
/// `LimitsProfile::Floor`.
///
/// **The first row of that table does not mean what it was written to mean, and U11's
/// mutation round is what said so.** Deleting `WgpuBackend::exclusive` from `compute_h` and
/// `msms` and running `two_proofs_in_parallel_on_one_prepared_circuit_both_verify` alone,
/// which is four threads on *one* device, gave `verify: PairingFailed` on **run 2 of 3**.
/// So one device driven from four unguarded threads is not fine either; 12 runs was a small
/// sample of a roughly one-in-three event and it came up empty. Whatever else is going on
/// with two devices, the guard `crate::backend` takes is load bearing for correctness on one,
/// and not only for attributing an uncaptured error or a timing.
///
/// Nothing this crate ships opens two devices, so the product is not affected: a
/// `WgpuProver` owns one, and every proof through it holds the guard. It is written up in
/// `TASKS.local.md` because it is worth reporting upstream and because the next person to reach
/// for a private device in a test needs to know. Here, the answer is one device and this
/// lock.
fn exclusive() -> std::sync::MutexGuard<'static, ()> {
    static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// One device for the whole binary. Opening an adapter is not free and every test here wants
/// the same one; sharing it is also what makes the submit counter meaningful across tests.
fn device() -> &'static Arc<WgpuBackend> {
    static B: OnceLock<Arc<WgpuBackend>> = OnceLock::new();
    B.get_or_init(|| {
        Arc::new(
            pollster::block_on(WgpuBackend::with_profile(LimitsProfile::Floor))
                .expect("no wgpu device at the Floor profile"),
        )
    })
}

/// One `WgpuProver`, therefore one set of MSM pipelines, for the whole binary.
fn prover() -> &'static WgpuProver {
    static P: OnceLock<WgpuProver> = OnceLock::new();
    P.get_or_init(|| {
        WgpuProver::with_device(Arc::clone(device()), Work::Variable)
            .expect("the wgpu backend did not build")
    })
}

struct Artifact {
    name: String,
    dir: PathBuf,
}

impl Artifact {
    fn key(&self) -> ProvingKey {
        ProvingKey::<Bn254>::load(&self.dir.join("circuit.zkey")).expect("circuit.zkey")
    }
    fn witness(&self) -> Witness<Bn254> {
        Witness::<Bn254>::load(&self.dir.join("circuit.wtns")).expect("circuit.wtns")
    }
    fn vkey(&self) -> VerifyingKey<Bn254> {
        VerifyingKey::<Bn254>::from_json(&self.dir.join("vkey.json")).expect("vkey.json")
    }
    /// Constraint count from snarkjs' `r1cs-info.txt`, the same field
    /// `snarkrs_cli::artifacts::Variant::constraints` reads, so the crossover this file publishes
    /// is quoted in the same units as `bench/results/history.csv`. -1 when it is missing.
    fn constraints(&self) -> i64 {
        let Ok(text) = std::fs::read_to_string(self.dir.join("r1cs-info.txt")) else {
            return -1;
        };
        text.lines()
            .find(|l| l.contains("# of Constraints"))
            .and_then(|l| l.split_whitespace().last())
            .and_then(|t| t.parse().ok())
            .unwrap_or(-1)
    }
}

/// Every artifact on disk. That includes `anon-aadhaar`, whose 1,101,048 variables put its
/// G2 bases at 140,934,144 bytes against the floor's 134,217,728 byte storage binding: the
/// backend uploads a base vector in buffers that fit and runs a job over it as several
/// sub-MSMs (`snarkrs_wgpu::batch`), so it proves at the floor like every other key here.
fn artifacts() -> Vec<Artifact> {
    let Ok(root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts")
        .canonicalize()
    else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut out: Vec<Artifact> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|d| {
            ["circuit.zkey", "circuit.wtns", "vkey.json"]
                .iter()
                .all(|f| d.join(f).is_file())
        })
        .map(|dir| Artifact {
            name: dir.file_name().unwrap().to_string_lossy().into_owned(),
            dir,
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Runs `f` over every artifact. An empty artifact directory reports a skip on stderr rather
/// than passing silently, because `bench/artifacts` is a gitignored symlink and a green test
/// over nothing is the failure mode that hides.
fn for_each_artifact(test: &str, f: impl Fn(&Artifact)) {
    let found = artifacts();
    if found.is_empty() {
        resources::skip(format_args!("{test}: no artifacts under bench/artifacts"));
        return;
    }
    let mut ran = 0usize;
    for a in &found {
        eprintln!("{test}: {}", a.name);
        f(a);
        ran += 1;
    }
    assert!(
        ran > 0,
        "{test}: every artifact was skipped, so this test asserted nothing"
    );
}

fn public_of(witness: &[Fr], n_public: usize) -> Vec<Fr> {
    witness[1..=n_public].to_vec()
}

// ---------------------------------------------------------------------------
// 1. The acceptance: a proof, on every artifact, through our own verifier
// ---------------------------------------------------------------------------

/// The test the whole backend exists for.
#[test]
fn every_artifact_proves_and_verifies_on_the_device() {
    let _one_at_a_time = exclusive();
    for_each_artifact("every_artifact_proves_and_verifies_on_the_device", |a| {
        let pk = a.key();
        let n_public = pk.n_public;
        let circuit = prover().prepare(pk).expect("prepare");
        let witness = a.witness();
        let public = public_of(&witness, n_public);
        let vk = a.vkey();

        let mut t = StageTimings::default();
        let mut rng = StdRng::from_seed([7u8; 32]);
        let proof = prove(circuit.as_ref(), &witness, &mut rng, &mut t).expect("prove");
        verify(&vk, &public, &proof).expect("our verifier rejected our own proof");

        assert_eq!(circuit.backend_name(), "wgpu");
        // A prover that reported no time would make `bench` claim a free proof.
        assert!(
            t.gather_us > 0 && t.ntt_us > 0 && t.msm_us > 0,
            "{}: stage timings are {t:?}",
            a.name
        );
        eprintln!(
            "  {} gather {} us, ntt {} us, msm {} us, assemble {} us",
            a.name, t.gather_us, t.ntt_us, t.msm_us, t.assemble_us
        );
    });
}

/// The claim `README.md` already makes for CPU against Metal, made for WGSL or not made.
///
/// With `r` and `s` pinned the proof is a deterministic function of the witness, so the two
/// backends have to agree on all three points *exactly* and not merely up to the group law.
/// Every MSM in both combines its windows high to low with `c` doublings between, and stage 4
/// is exact field arithmetic either way, so a single differing bit is a bug and never an
/// association difference.
#[test]
fn cpu_and_wgpu_proofs_are_bit_identical_at_pinned_blinders() {
    let _one_at_a_time = exclusive();
    for_each_artifact(
        "cpu_and_wgpu_proofs_are_bit_identical_at_pinned_blinders",
        |a| {
            let witness = a.witness();
            let (r, s) = (Fr::from(12345u64), Fr::from(67890u64));

            let mut t = StageTimings::default();
            let cpu = CpuBackend::<Bn254>::new()
                .prepare(a.key())
                .expect("cpu prepare");
            let want =
                prove_with_blinders(cpu.as_ref(), &witness, r, s, &mut t).expect("cpu prove");

            let gpu = prover().prepare(a.key()).expect("wgpu prepare");
            let got =
                prove_with_blinders(gpu.as_ref(), &witness, r, s, &mut t).expect("wgpu prove");

            assert_eq!(got.a, want.a, "{}: pi_a differs", a.name);
            assert_eq!(got.b, want.b, "{}: pi_b differs", a.name);
            assert_eq!(got.c, want.c, "{}: pi_c differs", a.name);

            // And it is not vacuously true because both are the identity.
            assert!(!got.a.is_zero(), "{}: pi_a is infinity", a.name);
            assert!(!got.b.is_zero(), "{}: pi_b is infinity", a.name);
            assert!(!got.c.is_zero(), "{}: pi_c is infinity", a.name);

            verify(&a.vkey(), &public_of(&witness, cpu.n_public()), &got).expect("verify");
        },
    );
}

/// B in G2 split between the CPU pool and the device gives the proof the CPU backend gives,
/// whatever the split: none of the query on the device, one base, a seventh, half, all but
/// one, all of it. The share is pinned (`WgpuProver::pin_g2_share`) because the steering
/// moves it with the clock; the device's part is its own G2 job over the end of the query,
/// through B's live index where the key has one.
#[test]
fn a_share_of_b_in_g2_on_the_device_gives_the_same_proof() {
    let _one_at_a_time = exclusive();
    if !prover().b_g2_on_cpu() {
        resources::skip(
            "a_share_of_b_in_g2_on_the_device_gives_the_same_proof: B in G2 is the device's",
        );
        return;
    }
    struct Unpin;
    impl Drop for Unpin {
        fn drop(&mut self) {
            prover().pin_g2_share(None);
        }
    }
    let _unpin = Unpin;
    for_each_artifact(
        "a_share_of_b_in_g2_on_the_device_gives_the_same_proof",
        |a| {
            let witness = a.witness();
            let (r, s) = (Fr::from(12345u64), Fr::from(67890u64));
            let mut t = StageTimings::default();
            let cpu = CpuBackend::<Bn254>::new()
                .prepare(a.key())
                .expect("cpu prepare");
            let want =
                prove_with_blinders(cpu.as_ref(), &witness, r, s, &mut t).expect("cpu prove");
            let gpu = prover().prepare(a.key()).expect("wgpu prepare");
            let n = witness.len() as f64;
            for share in [0.0, 1.0 / n, 1.0 / 7.0, 0.5, (n - 1.0) / n, 1.0] {
                prover().pin_g2_share(Some(share));
                let got = prove_with_blinders(gpu.as_ref(), &witness, r, s, &mut t)
                    .unwrap_or_else(|e| panic!("{}: share {share}: {e}", a.name));
                assert_eq!(
                    (got.a, got.b, got.c),
                    (want.a, want.b, want.c),
                    "{}: share {share} of {n}",
                    a.name
                );
            }
        },
    );
}

/// Two proofs of the same witness on one circuit must be identical, and so must the H
/// buffer's contribution to them. Pooled scratch that leaked state between proofs shows here
/// and nowhere else.
#[test]
fn proving_the_same_witness_twice_is_stable() {
    let _one_at_a_time = exclusive();
    for_each_artifact("proving_the_same_witness_twice_is_stable", |a| {
        let circuit = prover().prepare(a.key()).expect("prepare");
        let witness = a.witness();
        let (r, s) = (Fr::from(3u64), Fr::from(5u64));
        let mut t = StageTimings::default();
        let p1 = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).expect("1");
        let p2 = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).expect("2");
        assert_eq!((p1.a, p1.b, p1.c), (p2.a, p2.b, p2.c), "{}", a.name);
    });
}

/// Holds the MSM batch's pace at 1, this M2 Max's, until dropped, so the submission budget
/// and with it the plan stay the same from proof to proof. The tests below count
/// submissions exactly, and another process's load on the GPU can push the measured pace
/// past `PACE_SLACK` between two of their proofs, which shortens the budget and re-cuts the
/// plan.
struct PinnedPace;

impl PinnedPace {
    fn hold() -> Self {
        prover().msm().pin_pace(Some(1.0));
        PinnedPace
    }
}

impl Drop for PinnedPace {
    fn drop(&mut self) {
        prover().msm().pin_pace(None);
    }
}

/// A proof in which every submission was refused once and run again is the same proof.
///
/// The GPU cuts a submission short only under another process's load (`snarkrs_wgpu::Seal`),
/// so the retry paths, `retry_aborted` around stages 0 to 4 in `snarkrs_wgpu::backend` and the
/// per-submission loop in `snarkrs_wgpu::batch`, ran only by accident until this. Here
/// `REFUSE_NEXT` stales the token of the first attempt at stages 0 to 4 and at each MSM
/// submission in turn, so every retry path runs on every artifact, and the proof has to be
/// bit for bit the one an unrefused run gives at the same blinders. The submit count is
/// held to exactly twice the unrefused one, so a retry that re-ran more than its own
/// submission, or that was silently skipped, shows here.
///
/// Written after three CLI proofs whose stage 0 to 4 pass was aborted under load came back
/// wrong with every token in place (BUG-32's lane, `security/README.md` finding 7). This
/// test passing says the retry itself is exact and the wrong proofs are something the GPU
/// does that the token does not see.
///
/// Under the cross-process lock, like the timing tests: a submission another process's
/// load gets killed for real is a retry this test did not plan, and the counts below are
/// exact. With the pace pinned ([`PinnedPace`]) for the same reason: that load also slows
/// the proofs it measures the pace from, and past `PACE_SLACK` the plan is cut again.
#[test]
fn a_proof_whose_every_submission_was_refused_once_is_the_same_proof() {
    let _one_at_a_time = exclusive();
    let _lock = gpulock::exclusive_gpu();
    let _pace = PinnedPace::hold();
    let device = device();
    for_each_artifact(
        "a_proof_whose_every_submission_was_refused_once_is_the_same_proof",
        |a| {
            let circuit = prover().prepare(a.key()).expect("prepare");
            let witness = a.witness();
            let (r, s) = (Fr::from(7u64), Fr::from(11u64));
            let mut t = StageTimings::default();
            // Warm, so the pools are allocated and the count below is a proof's own.
            prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).expect("warm");
            let before = device.submits();
            let want =
                prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).expect("clean");
            let plain = device.submits() - before;
            let msm = prover().msm().last_submits();
            assert_eq!(plain, 1 + u64::from(msm), "{}", a.name);
            assert!(
                msm <= 15,
                "{}: {msm} MSM submits do not fit the 32-bit knob",
                a.name
            );

            // Closes, in order: stages 0 to 4 (refused), its retry, then for each MSM
            // submission its first attempt (refused) and its retry.
            let mut mask = 1u32;
            for k in 0..msm {
                mask |= 1 << (2 + 2 * k);
            }
            snarkrs_wgpu::REFUSE_NEXT.store(mask, std::sync::atomic::Ordering::Relaxed);
            let before = device.submits();
            let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t);
            let left = snarkrs_wgpu::REFUSE_NEXT.swap(0, std::sync::atomic::Ordering::Relaxed);
            let got = match got {
                Ok(p) => p,
                Err(e) => panic!(
                    "{}: the refused proof failed with {left:#b} left: {e}",
                    a.name
                ),
            };
            assert_eq!(
                left, 0,
                "{}: refusals left over, the proof made fewer closes",
                a.name
            );
            assert_eq!(
                device.submits() - before,
                2 * plain,
                "{}: {} submits for a proof of {plain} with every one refused once",
                a.name,
                device.submits() - before
            );
            assert_eq!(
                prover().msm().last_submits(),
                2 * msm,
                "{}: the batch counted its retries differently",
                a.name
            );
            assert_eq!(
                (got.a, got.b, got.c),
                (want.a, want.b, want.c),
                "{}",
                a.name
            );
            verify(&a.vkey(), &public_of(&witness, circuit.n_public()), &got).expect("verify");
        },
    );
}

/// BUG-33's deterministic half: `CUT_NEXT` stops one submission's pass at every point it
/// can stop, the way a macOS abort does (the first `k` dispatches whole, the next half done,
/// nothing after it and no token), and the retry has to give the unfaulted proof bit for
/// bit. Stages 0 to 4 first, then each MSM submission in turn; a `k` at which nothing was
/// cut is one past that pass's end and ends its sweep. `REFUSE_NEXT` above stales the token
/// of a pass that ran whole, so a retry that reads what a half-run pass left behind, an
/// in-place batch stopped partway or an accumulator half filled, is only tested here.
///
/// Four artifacts rather than all: one proof per cut point is about 120 proofs on
/// `js_16x16_d32`, and these four cover a single-batch transform, a multi-batch one, a
/// point stage in several submissions and a `ones`-heavy key. Under the cross-process lock
/// for the reason the test above gives.
#[test]
fn a_submission_cut_short_at_every_dispatch_is_retried_exactly() {
    use std::sync::atomic::Ordering::Relaxed;
    let _one_at_a_time = exclusive();
    let _lock = gpulock::exclusive_gpu();
    let _pace = PinnedPace::hold();
    let picked = ["tiny_mul", "js_2x2_d32", "js_16x16_d32", "keccak256"];
    let found: Vec<Artifact> = artifacts()
        .into_iter()
        .filter(|a| picked.contains(&a.name.as_str()))
        .collect();
    if found.is_empty() {
        resources::skip(
            "a_submission_cut_short_at_every_dispatch_is_retried_exactly: no artifacts",
        );
        return;
    }
    for a in &found {
        let circuit = prover().prepare(a.key()).expect("prepare");
        let witness = a.witness();
        let vkey = a.vkey();
        let public = public_of(&witness, circuit.n_public());
        let (r, s) = (Fr::from(7u64), Fr::from(11u64));
        let mut t = StageTimings::default();
        prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).expect("warm");
        let want = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).expect("clean");
        let msm = prover().msm().last_submits();

        // Submission 0 is stages 0 to 4, then the MSM batch's in order.
        for sub in 0..=msm {
            let mut k = 0u32;
            loop {
                let before = snarkrs_wgpu::CUTS.load(Relaxed);
                snarkrs_wgpu::CUT_NEXT.store((u64::from(sub) << 32) | u64::from(k + 1), Relaxed);
                let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t);
                let left = snarkrs_wgpu::CUT_NEXT.swap(0, Relaxed);
                assert_eq!(
                    left, 0,
                    "{}: submission {sub} never closed, the proof made fewer submissions",
                    a.name
                );
                let cuts = snarkrs_wgpu::CUTS.load(Relaxed) - before;
                if cuts == 0 {
                    // Past the end of the pass: nothing left out, nothing to retry.
                    break;
                }
                assert_eq!(cuts, 1, "{}: one cut asked for, {cuts} made", a.name);
                let got = match got {
                    Ok(p) => p,
                    Err(e) => panic!(
                        "{}: submission {sub} cut after {k} dispatches did not recover: {e}",
                        a.name
                    ),
                };
                assert_eq!(
                    (got.a, got.b, got.c),
                    (want.a, want.b, want.c),
                    "{}: submission {sub} cut after {k} dispatches, the retry proved something else",
                    a.name
                );
                verify(&vkey, &public, &got).expect("verify");
                k += 1;
            }
            // Every pass holds at least one dispatch of its own plus the seal.
            assert!(
                k >= 2,
                "{}: submission {sub} was cut at {k} points, so the knob did not see its pass",
                a.name
            );
            eprintln!(
                "{}: submission {sub} of {} cut at each of its {k} points, retried exactly",
                a.name,
                msm + 1
            );
        }
    }
}

/// BUG-33's fix: the key's uploads land in a sealed submission of their own inside
/// `prepare`, and one the GPU cut short is uploaded again rather than left as the cut copy
/// while the first proof's own retry re-uploads only its witness. `REFUSE_NEXT` refuses the
/// first close after it is set, which is that submission's, so `prepare` has to make a
/// second one and the proof on the re-uploaded key has to be the clean one bit for bit.
#[test]
fn a_key_upload_the_gpu_cut_short_is_uploaded_again() {
    let _one_at_a_time = exclusive();
    let device = device();
    for_each_artifact("a_key_upload_the_gpu_cut_short_is_uploaded_again", |a| {
        let witness = a.witness();
        let (r, s) = (Fr::from(7u64), Fr::from(11u64));
        let mut t = StageTimings::default();
        let before = device.submits();
        let clean = prover().prepare(a.key()).expect("prepare");
        assert_eq!(
            device.submits() - before,
            1,
            "{}: prepare is one sealed submission",
            a.name
        );
        let want = prove_with_blinders(clean.as_ref(), &witness, r, s, &mut t).expect("clean");

        snarkrs_wgpu::REFUSE_NEXT.store(1, std::sync::atomic::Ordering::Relaxed);
        let before = device.submits();
        let circuit = prover().prepare(a.key());
        let left = snarkrs_wgpu::REFUSE_NEXT.swap(0, std::sync::atomic::Ordering::Relaxed);
        let circuit = circuit.unwrap_or_else(|e| {
            panic!(
                "{}: prepare did not recover from a refused key upload: {e}",
                a.name
            )
        });
        assert_eq!(left, 0, "{}: the key upload never closed", a.name);
        assert_eq!(
            device.submits() - before,
            2,
            "{}: a refused key upload is one more submission",
            a.name
        );
        let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).expect("proof");
        assert_eq!(
            (got.a, got.b, got.c),
            (want.a, want.b, want.c),
            "{}: the proof on the re-uploaded key differs",
            a.name
        );
        verify(&a.vkey(), &public_of(&witness, circuit.n_public()), &got).expect("verify");
    });
}

// ---------------------------------------------------------------------------
// 2. The contract: `&self`, from several threads
// ---------------------------------------------------------------------------

/// `PreparedCircuit` is documented as safe to call from several threads against one instance,
/// and U11 had to make that true rather than leave it as a claim.
///
/// The piece that was not safe is not a buffer: it is the device's single uncaptured-error
/// slot, which `take_error` empties, so with two proofs in flight one proof's dropped
/// dispatch was reported against the other and the proof that caused it returned `Ok` over
/// buffers whose contents nobody could describe. `WgpuBackend::exclusive` now serialises the
/// GPU section of a proof, so concurrent proofs are correct and serialised rather than
/// parallel.
///
/// This asserts the outcome: four threads, one circuit, four proofs that verify. It is also
/// the test that showed the guard is not merely tidiness. Run with both
/// `let _gpu = self.device.exclusive();` lines deleted from `crate::backend` it fails with
/// `verify: PairingFailed` about one run in three, which is written up on [`exclusive`].
/// `the_gpu_section_of_a_proof_is_behind_the_device_guard` asserts the mechanism instead,
/// deterministically, because one run in three is not a gate anyone should rely on.
#[test]
fn two_proofs_in_parallel_on_one_prepared_circuit_both_verify() {
    let _one_at_a_time = exclusive();
    for_each_artifact("two_proofs_in_parallel_on_one_prepared_circuit", |a| {
        let pk = a.key();
        let n_public = pk.n_public;
        let circuit = prover().prepare(pk).expect("prepare");
        let witness = a.witness();
        let public = public_of(&witness, n_public);
        let vk = a.vkey();
        let circuit = circuit.as_ref();
        let (witness, vk, public) = (&witness, &vk, &public);

        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4u8)
                .map(|seed| {
                    scope.spawn(move || {
                        let mut t = StageTimings::default();
                        let mut rng = StdRng::from_seed([seed; 32]);
                        let proof = prove(circuit, witness, &mut rng, &mut t).expect("prove");
                        verify(vk, public, &proof).expect("verify");
                    })
                })
                .collect();
            for t in threads {
                t.join().expect("a proving thread panicked");
            }
        });
    });
}

/// The other half of the same contract: the GPU section of a proof really is behind
/// [`snarkrs_wgpu::WgpuBackend::exclusive`], and not merely documented as being.
///
/// `two_proofs_in_parallel_on_one_prepared_circuit_both_verify` cannot see this. Four threads
/// on **one** device were measured correct with the lock and correct without it (12 runs, 0
/// wrong; the bisect is on [`exclusive`]), because the thing the lock defends against is the
/// device's single uncaptured-error slot being emptied by the wrong proof, and that needs a
/// device error to happen at all. A test that waits for one is a test that never fails on a
/// working machine.
///
/// So this asserts the mechanism instead of the symptom. Hold the backend guard on this
/// thread, call `compute_h` on another, and it must **not** finish; release, and it must.
/// That is deterministic in both directions: a guard that is taken blocks whatever the GPU is
/// doing, and a guard that is not taken lets the smallest artifact through in about 20 ms.
///
/// Both entry points are checked. Deleting the guard from `compute_h` and leaving it in
/// `msms` is exactly the shape a careless edit takes, and one assertion would pass it.
///
/// The smallest artifact, on purpose: this waits 300 ms for a call that must not complete,
/// and `js_16x16_d32`'s `msms` takes 900 ms all by itself, so the largest artifact would
/// "pass" with no guard at all.
#[test]
fn the_gpu_section_of_a_proof_is_behind_the_device_guard() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let _one_at_a_time = exclusive();
    /// Long enough that the smallest artifact's `compute_h` and `msms` both finish inside it
    /// with no guard (20 ms and 21 ms warm), short enough to pay twice.
    const BLOCKED_FOR: std::time::Duration = std::time::Duration::from_millis(300);

    let found = artifacts();
    let Some(a) = found.iter().min_by_key(|a| a.witness().len()) else {
        resources::skip("the_gpu_section_of_a_proof_is_behind_the_device_guard: no artifacts");
        return;
    };
    eprintln!(
        "the_gpu_section_of_a_proof_is_behind_the_device_guard: {}",
        a.name
    );

    let circuit = prover().prepare(a.key()).expect("prepare");
    let witness = a.witness();
    let mut t = StageTimings::default();
    // Warm the pools and take an H to hand `msms`, both while nothing holds the guard.
    let h = circuit.compute_h(&witness, &mut t).expect("compute_h");
    circuit.msms(&witness, &h, &mut t).expect("msms");

    let circuit = circuit.as_ref();
    let (witness, h) = (&witness, &h);
    for (what, call) in [("compute_h", 0u8), ("msms", 1u8)] {
        let done = AtomicBool::new(false);
        let done = &done;
        let guard = device().exclusive();
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                let mut t = StageTimings::default();
                match call {
                    0 => {
                        circuit.compute_h(witness, &mut t).expect("compute_h");
                    }
                    _ => {
                        circuit.msms(witness, h, &mut t).expect("msms");
                    }
                }
                done.store(true, Ordering::SeqCst);
            });
            std::thread::sleep(BLOCKED_FOR);
            assert!(
                !done.load(Ordering::SeqCst),
                "{what} finished while another thread held WgpuBackend::exclusive, so the \
                 GPU section of a proof is not serialised and one proof can take another's \
                 uncaptured error"
            );
            drop(guard);
            worker.join().expect("the blocked call panicked");
        });
        assert!(done.load(Ordering::SeqCst), "{what} never finished");
    }
}

// ---------------------------------------------------------------------------
// 3. Rejections
// ---------------------------------------------------------------------------

#[test]
fn wrong_witness_lengths_are_all_rejected() {
    let _one_at_a_time = exclusive();
    for_each_artifact("wrong_witness_lengths_are_all_rejected", |a| {
        let circuit = prover().prepare(a.key()).expect("prepare");
        let witness = a.witness();
        let n = witness.len();
        let mut t = StageTimings::default();

        for bad in [0usize, 1, n - 1, n + 1] {
            let mut w = witness.to_vec();
            w.resize(bad, Fr::from(1u64));
            assert!(
                matches!(
                    circuit.compute_h(&w, &mut t),
                    Err(ProveError::WitnessLength { .. })
                ),
                "{}: compute_h accepted a {bad} element witness where {n} was wanted",
                a.name
            );
        }

        // `msms` has its own check, and it has to: a caller can reach it directly with an H
        // from a correct `compute_h` and a witness from somewhere else.
        let h = circuit.compute_h(&witness, &mut t).expect("compute_h");
        let short = &witness[..n - 1];
        assert!(matches!(
            circuit.msms(short, &h, &mut t),
            Err(ProveError::WitnessLength { .. })
        ));
        // And an H of the wrong length is a backend error rather than a wrong proof.
        let wrong = HPoly::Host(vec![Fr::from(1u64); 3]);
        assert!(matches!(
            circuit.msms(&witness, &wrong, &mut t),
            Err(ProveError::Backend { .. })
        ));
    });
}

/// Stages 5 to 9 alone, against stages 0 to 4 from the CPU backend.
///
/// This is what `crate::batch::Source::Host` is for, and it is the only way to say "the MSM
/// half is right" without the transform half being right too. It also exercises the fallback
/// itself, which the proving path never touches and which would otherwise ship untested.
#[test]
fn the_device_msms_finish_a_cpu_computed_h() {
    let _one_at_a_time = exclusive();
    for_each_artifact("the_device_msms_finish_a_cpu_computed_h", |a| {
        let witness = a.witness();
        let mut t = StageTimings::default();

        let cpu = CpuBackend::<Bn254>::new()
            .prepare(a.key())
            .expect("cpu prepare");
        let h = cpu.compute_h(&witness, &mut t).expect("cpu compute_h");
        assert!(h.to_host().is_some(), "the CPU backend stopped being Host");

        let want = cpu.msms(&witness, &h, &mut t).expect("cpu msms");
        let gpu = prover().prepare(a.key()).expect("wgpu prepare");
        let got = gpu.msms(&witness, &h, &mut t).expect("wgpu msms");

        assert_eq!(got.a_g1, want.a_g1, "{}: A", a.name);
        assert_eq!(got.b_g2, want.b_g2, "{}: B in G2", a.name);
        assert_eq!(got.b_g1, want.b_g1, "{}: B in G1", a.name);
        assert_eq!(got.l_g1, want.l_g1, "{}: L", a.name);
        assert_eq!(got.h_g1, want.h_g1, "{}: H", a.name);
    });
}

/// A [`Group`] with `n == 0` dispatches nothing and still owns its own result slots.
///
/// `MsmBatch::run` returns one result per job, flat, in group then job order, but it only
/// *computes* the jobs of non-empty groups. So the two loops that fill the output disagree
/// about indexing on purpose: the computed jobs are placed at `first_job[group] + job`, a
/// prefix sum, and a second pass fills the identity into whatever is left. Indexing the first
/// pass by the running count of computed jobs instead would be correct on every artifact we
/// have and wrong the first time a group is empty, and the symptom would be a proof that does
/// not verify with nothing else to go on.
///
/// The case is real and is the reason the code is written that way: an empty L query is a
/// circuit whose wires are all public. No artifact under `bench/artifacts` has one, and no
/// test had one either until this, which is how the mutation that collapses the two indexings
/// survived U11's first mutation round.
///
/// The oracle is the same batch without the empty group, so this asserts the placement and
/// nothing about the curve arithmetic that four other tests already cover. Both arms of the
/// identity fill are exercised, G1 and G2, because they are two separate match arms.
#[test]
fn an_empty_group_dispatches_nothing_and_keeps_its_result_slots() {
    let _one_at_a_time = exclusive();
    for_each_artifact(
        "an_empty_group_dispatches_nothing_and_keeps_its_slots",
        |a| {
            let pk = a.key();
            let witness = a.witness();
            let n_vars = pk.n_vars as u32;
            let b = device();
            let batch = prover().msm();
            let a_bases = Bases::<G1Curve>::upload(b, &pk.a_query).expect("a bases");
            let l_bases = Bases::<G1Curve>::upload(b, &pk.l_query).expect("l bases");
            let g2_bases = Bases::<G2Curve>::upload(b, &pk.b_g2_query).expect("b_g2 bases");

            let first = [Job::G1 {
                bases: &a_bases,
                base_off: 0,
            }];
            // Two jobs and two curves, so both arms of the identity fill are covered.
            let empty = [
                Job::G1 {
                    bases: &l_bases,
                    base_off: 0,
                },
                Job::G2 {
                    bases: &g2_bases,
                    base_off: 0,
                },
            ];
            let last = [Job::G2 {
                bases: &g2_bases,
                base_off: 0,
            }];

            let g_first = || Group {
                scalars: Source::Host(&witness),
                scalar_off: 0,
                n: n_vars,
                jobs: &first,
                work: Work::Variable,
                live: None,
            };
            let g_last = || Group {
                scalars: Source::Host(&witness),
                scalar_off: 0,
                n: n_vars,
                jobs: &last,
                work: Work::Variable,
                live: None,
            };

            let want = pollster::block_on(batch.run(b, None, &[g_first(), g_last()])).expect("two");
            assert_eq!(want.len(), 2, "{}", a.name);

            let got = pollster::block_on(batch.run(
                b,
                None,
                &[
                    g_first(),
                    Group {
                        scalars: Source::Host(&witness),
                        scalar_off: 0,
                        n: 0,
                        jobs: &empty,
                        work: Work::Variable,
                        live: None,
                    },
                    g_last(),
                ],
            ))
            .expect("three");

            assert_eq!(
                got.len(),
                4,
                "{}: one result per job, empty group included",
                a.name
            );
            let g1 = |r: &MsmResult| r.g1().expect("a G1 result");
            let g2 = |r: &MsmResult| r.g2().expect("a G2 result");
            assert_eq!(
                g1(&got[0]),
                g1(&want[0]),
                "{}: the job before the empty group",
                a.name
            );
            assert!(
                g1(&got[1]).is_zero(),
                "{}: the empty group's G1 job is not the identity",
                a.name
            );
            assert!(
                g2(&got[2]).is_zero(),
                "{}: the empty group's G2 job is not the identity",
                a.name
            );
            assert_eq!(
                g2(&got[3]),
                g2(&want[1]),
                "{}: the job after the empty group",
                a.name
            );
            // And the oracle is not vacuous.
            assert!(
                !g1(&want[0]).is_zero() && !g2(&want[1]).is_zero(),
                "{}",
                a.name
            );
        },
    );
}

// ---------------------------------------------------------------------------
// 4. The budgets the design writes down
// ---------------------------------------------------------------------------

/// Design §3 put a whole proof in **two** submits, one for `compute_h` and one for `msms`.
/// Since BUG-32 the second is several: `snarkrs_wgpu::batch` cuts stages 5 to 9 into
/// submissions of about `SUBMISSION_US` of estimated GPU time so that the one macOS kills
/// under load is the only one run again, and reports how many it made. What this pins is
/// that the count is one for `compute_h` plus exactly what the batch reports: nothing else in
/// a proof submits, a readback or a parameter ring that opened a submission of its own would
/// show here, and the batch's number is the one `snarkrs groth16 prove --stage-timings` can
/// be held to. The batch's own count is pinned from the other side: at least one, at most
/// one per sub-MSM window plus one, and one when the whole batch fits the budget, which the
/// small artifacts do.
///
/// Design §3 also caps the whole per-proof readback at 64 KiB. That is wrong, see below;
/// the bound held here is `SUB_MSM_READBACK_G1` and `_G2` per sub-MSM.
///
/// # Why the submit count needs [`exclusive`] and not a second device
///
/// `WgpuBackend::submits` is a counter on the device that every test in this binary shares,
/// and tests in a binary run in parallel by default, so reading it either side of a proof
/// measures whatever else was proving at the same time: the first draft of this test read 18
/// where the answer is 2. The obvious fix, a private device for this test, corrupts other
/// tests' results; see [`exclusive`], which carries the bisect.
///
/// # Design §3's 64 KiB readback budget does not hold, and the reason is not a bug
///
/// The readback is `n_windows * reduce_groups` window partials per sub-MSM plus up to
/// `ones_groups` partials, and `n_windows` is `ceil(255 / c)`. Design §3 quotes "20 window
/// sums plus up to 64 `ones_groups` partials per MSM, four G1 and one G2", which is `c = 13`
/// with one group. But `c` is chosen from the count of scalars that are neither 0 nor 1, and a
/// circuit whose witness is mostly bits gets a **small** `c` however many constraints it has:
/// the bucket clear and reduction dominate its cost model, so `msm::window_size` picks 3 and
/// each of A, B and L reads back 85 window sums. The reduce also splits a wide window into up
/// to 8 groups (`reduce_groups_for`), and `ones_groups` grew with `n` to 64 when this was
/// measured, over the artifacts on an M2 Max, 2026-11-10 (it is 218 over G1 and 128 over G2
/// since, and none on a witness whose few ones are sorted with the rest, so `keccak256`
/// reads back 209,408 B):
///
/// ```text
/// artifact       constraints  sub-MSMs   readback B
/// tiny_mul                 2       4+1        67072   <- over 65536
/// js_1x1_d8             3359       4+1        25856
/// js_2x2_d16           10153       4+1        27392
/// js_2x2_d32           17929       4+1        29184
/// railgun-01x01        20135       4+1        29184
/// tornado              28275       4+1        30464
/// sha256               59281       4+1        70912   <- over
/// js_8x8_d32           70357       4+1        40192
/// js_16x16_d32        140261       4+1        61696
/// railgun-13x01       141276       4+1        61696
/// rsa2048             190945       4+1        69376   <- over
/// keccak256           239176       4+1       111360   <- over, c = 3 on A, B, L
/// anon-aadhaar       1115080      10+2       164352   <- cut, so more sub-MSMs
/// ```
///
/// `keccak256` is 3 x 18,560 B for A, B-in-G1 and L (85 window sums and 59 ones partials at
/// 128 B), 36,864 for B-in-G2 (the same at 256 B) and 18,432 for H (c = 13, 20 windows by 4
/// groups and 64 ones partials): 41% of it is ones partials. Cutting it under 64 KiB would
/// take a second reduction on the device for both the ones partials and the window sums, and
/// it would buy nothing measurable. The cost of a readback is one `mapAsync` round trip at
/// about 0.3 ms, not the byte count, and the wasm cost that is per byte (`get_mapped_range`
/// copies the whole mapped `ArrayBuffer` into linear memory, 33.8 ms for 64 MiB, 0.5 ns a
/// byte) is 56 us for `keccak256`'s 111,360 B against 33 us at 64 KiB.
///
/// So the bound is the code's, per sub-MSM: the largest `windows * groups` over every `c`
/// `msm::window_size` searches (16 windows by 8 groups at c = 16), aligned, plus the most
/// ones partials `ones_groups_for` gives, which is `SUB_MSM_READBACK_G1` (44,288 B) and
/// `SUB_MSM_READBACK_G2` (64 KiB), 237 KiB for a key that fits the binding limit as four G1
/// sub-MSMs and one G2. This derives
/// both from the planners and fails if either constant disagrees, then holds every artifact's
/// readback to them over the sub-MSMs the batch reports it ran.
#[test]
fn a_whole_proof_submits_once_for_h_then_per_msm_slab_and_the_readback_is_bounded() {
    let _one_at_a_time = exclusive();
    /// The narrowest window `msm::window_size` will return.
    const C_MIN: u32 = 3;
    /// The widest window `msm::window_size` will return, so the fewest windows a sub-MSM
    /// can have and the most submissions one can take: one per window and one more for a
    /// submission holding only the conversion.
    const C_MAX: u32 = snarkrs_wgpu::msm::MAX_WINDOW;

    let windows = u64::from(snarkrs_wgpu::msm::RECODE_BITS.div_ceil(C_MIN));
    // The reduce writes one partial per window per group, and the group count follows the
    // window count and the curve's reduction width, so the most points a sub-MSM can read
    // back is the largest `windows * groups` over every width the cost model can pick.
    let sum_points = |curve: snarkrs_wgpu::gen::points::Curve| -> u64 {
        (C_MIN..=C_MAX)
            .map(|c| {
                let nw = snarkrs_wgpu::msm::RECODE_BITS.div_ceil(c);
                u64::from(nw)
                    * u64::from(snarkrs_wgpu::points::reduce_groups_for(
                        nw,
                        1 << (c - 1),
                        curve.wg.tg,
                    ))
            })
            .max()
            .unwrap()
    };
    let per_job = |curve: snarkrs_wgpu::gen::points::Curve| {
        let pt = curve.point_bytes;
        let ones = snarkrs_wgpu::points::ones_groups_for(u32::MAX, curve, curve.wg.tg, true);
        (sum_points(curve) * pt).div_ceil(256) * 256 + u64::from(ones) * pt
    };
    let ceiling = |g1: u32, g2: u32| {
        u64::from(g1) * per_job(snarkrs_wgpu::gen::points::G1)
            + u64::from(g2) * per_job(snarkrs_wgpu::gen::points::G2)
    };

    assert_eq!(
        (
            per_job(snarkrs_wgpu::gen::points::G1),
            per_job(snarkrs_wgpu::gen::points::G2)
        ),
        (
            snarkrs_wgpu::points::SUB_MSM_READBACK_G1,
            snarkrs_wgpu::points::SUB_MSM_READBACK_G2
        ),
        "the planners' per sub-MSM readback ceiling moved; update SUB_MSM_READBACK_G1 and _G2 \
         and the docs that quote them"
    );

    let found = artifacts();
    if found.is_empty() {
        resources::skip(
            "a_whole_proof_submits_once_for_h_then_per_msm_slab: no artifacts under \
             bench/artifacts",
        );
        return;
    }
    let device = device();
    let prover = prover();

    println!("artifact       constraints  submits  msm submits  sub-MSMs   readback B   ceiling B");
    for a in &found {
        let circuit = prover.prepare(a.key()).expect("prepare");
        let witness = a.witness();
        let mut t = StageTimings::default();
        let mut rng = StdRng::from_seed([1u8; 32]);
        // One warm proof first. The pools allocate on the first proof, and a future version
        // that cleared a buffer with a dispatch of its own would otherwise be counted here.
        prove(circuit.as_ref(), &witness, &mut rng, &mut t).expect("warm");

        let before = device.submits();
        let proof = prove(circuit.as_ref(), &witness, &mut rng, &mut t).expect("prove");
        let after = device.submits();
        let msm_submits = prover.msm().last_submits();
        let (g1, g2) = prover.msm().last_sub_msms();
        assert_eq!(
            after - before,
            1 + u64::from(msm_submits),
            "{}: a proof took {} submits against one for compute_h plus the {msm_submits} \
             the MSM batch reports",
            a.name,
            after - before
        );
        let most = (g1 + g2) * snarkrs_wgpu::msm::RECODE_BITS.div_ceil(C_MAX) + 1;
        assert!(
            msm_submits >= 1 && msm_submits <= most,
            "{}: the MSM batch took {msm_submits} submits over {g1} G1 and {g2} G2 sub-MSMs; \
             one to {most} is possible",
            a.name
        );
        // Under 2^14 constraints the whole batch is a few milliseconds and stays one
        // submission: the cut is for the long batch, and a short one must not pay for it.
        if a.constraints() > 0 && a.constraints() < 1 << 14 {
            assert_eq!(
                msm_submits,
                1,
                "{}: {} constraints is far under the budget and still took {msm_submits} MSM \
                 submits",
                a.name,
                a.constraints()
            );
        }

        let read = prover.msm().last_readback_bytes();
        // B in G2 is the CPU's beside the device unless the prover keeps it on the GPU.
        assert!(
            g1 >= 4 && (g2 >= 1 || prover.b_g2_on_cpu()),
            "{}: {g1} G1 and {g2} G2 sub-MSMs",
            a.name
        );
        let ceiling = ceiling(g1, g2);
        assert!(
            read > 0 && read <= ceiling,
            "{}: the MSM readback is {read} bytes, over the {ceiling} byte ceiling that \
             {windows} windows at c = {C_MIN}, the reduce's groups and the ones groups \
             allow over {g1} G1 and {g2} G2 sub-MSMs",
            a.name
        );
        verify(&a.vkey(), &public_of(&witness, circuit.n_public()), &proof).expect("verify");
        println!(
            "{:14} {:>11}  {:>7}  {:>11}  {:>5}+{:<3}  {:>10}  {:>10}",
            a.name,
            a.constraints(),
            after - before,
            msm_submits,
            g1,
            g2,
            read,
            ceiling
        );
    }
    println!(
        "ceiling from the constants: {} bytes for one sub-MSM per job",
        ceiling(4, 1)
    );
}

// ---------------------------------------------------------------------------
// 4b. The cut path, forced on keys that fit
// ---------------------------------------------------------------------------

/// A base vector over the storage binding limit is uploaded in several buffers and a job
/// over it runs as several sub-MSMs, and so does a group whose sort or point scratch would
/// not fit (`snarkrs_wgpu::batch`). Every artifact under 2^21 variables fits at the floor, so
/// both cuts are forced here: bases in buffers of about a seventh of the vector, at a size
/// that is not a power of two so the buffer boundaries land at odd offsets, and a binding
/// limit of 2 MiB for the scratch, which cuts the pieces again on their entry arrays. The
/// answer has to be the CPU's, exactly.
///
/// Two more shapes a whole proof never reaches: a job whose `base_off` is not zero, so the
/// first piece is short and the buffer boundaries do not line up with the scalar range, and
/// a group of two such jobs whose boundaries differ from each other.
#[test]
fn a_group_cut_into_sub_msms_matches_the_cpu() {
    use snarkrs_msm::{CpuMsm, MsmBackend};

    let _one_at_a_time = exclusive();
    /// Small enough that `js_1x1_d8`'s 3,234 general scalars are cut on their entry array.
    const LIMIT: u64 = 2 << 20;
    for_each_artifact("a_group_cut_into_sub_msms_matches_the_cpu", |a| {
        let pk = a.key();
        let witness = a.witness();
        let n_vars = pk.n_vars as u32;
        // Under 2^21 variables the default cut is one piece, and the test is about the cut.
        if n_vars > 1 << 20 {
            eprintln!(
                "  {}: {n_vars} variables is cut at the floor already, skipped",
                a.name
            );
            return;
        }
        let private_from = pk.n_public + 1;
        let l_len = pk.l_query.len() as u32;
        let b = device();
        let batch = prover().msm();

        let chunk = (n_vars / 7).max(3) | 1;
        let a_bases = Bases::<G1Curve>::upload_chunked(b, &pk.a_query, chunk).expect("a");
        let b_g1_bases = Bases::<G1Curve>::upload_chunked(b, &pk.b_g1_query, chunk).expect("b_g1");
        let b_g2_bases = Bases::<G2Curve>::upload_chunked(b, &pk.b_g2_query, chunk).expect("b_g2");
        let l_bases = Bases::<G1Curve>::upload_chunked(b, &pk.l_query, chunk + 2).expect("l");
        assert!(
            a_bases.chunks() >= 2,
            "{} buffers of {chunk}",
            a_bases.chunks()
        );

        // `tail` is zero on `tiny_mul`, whose six variables leave no room; the group then
        // has `n == 0` and both jobs come back as the identity, which is checked too.
        let off = 91u32.min(n_vars / 2);
        let tail = n_vars.saturating_sub(off + 7);
        let w_jobs = [
            Job::G1 {
                bases: &a_bases,
                base_off: 0,
            },
            Job::G2 {
                bases: &b_g2_bases,
                base_off: 0,
            },
            Job::G1 {
                bases: &b_g1_bases,
                base_off: 0,
            },
        ];
        let l_jobs = [Job::G1 {
            bases: &l_bases,
            base_off: 0,
        }];
        // Bases from `off` and `off + 7` against the same scalars, so the two jobs' buffer
        // boundaries fall at different scalar indices and the group is cut at both.
        let off_jobs = [
            Job::G1 {
                bases: &a_bases,
                base_off: off,
            },
            Job::G1 {
                bases: &b_g1_bases,
                base_off: off + 7,
            },
        ];
        let groups = vec![
            Group {
                scalars: Source::Host(&witness),
                scalar_off: 0,
                n: n_vars,
                jobs: &w_jobs,
                work: Work::Variable,
                live: None,
            },
            Group {
                scalars: Source::Host(&witness),
                scalar_off: private_from as u32,
                n: l_len,
                jobs: &l_jobs,
                work: Work::Variable,
                live: None,
            },
            Group {
                scalars: Source::Host(&witness),
                scalar_off: off,
                n: tail,
                jobs: &off_jobs,
                work: Work::Variable,
                live: None,
            },
        ];
        let got =
            pollster::block_on(batch.run_with_limits(b, None, &groups, LIMIT, batch.budget_us()))
                .expect("run");
        let (g1, g2) = batch.last_sub_msms();
        assert!(
            g1 >= 5 && g2 >= 2,
            "{}: {g1} G1 and {g2} G2 sub-MSMs over {} base buffers, so nothing was cut",
            a.name,
            a_bases.chunks()
        );

        let cpu = CpuMsm::new();
        // `tail == 0` makes `off + 7` a slice start past the end of a six element key.
        let range = |lo: u32, n: u32| {
            if n == 0 {
                0..0
            } else {
                lo as usize..(lo + n) as usize
            }
        };
        let want = [
            MsmResult::G1(cpu.msm_g1(&pk.a_query, &witness)),
            MsmResult::G2(cpu.msm_g2(&pk.b_g2_query, &witness)),
            MsmResult::G1(cpu.msm_g1(&pk.b_g1_query, &witness)),
            MsmResult::G1(cpu.msm_g1(&pk.l_query, &witness[range(private_from as u32, l_len)])),
            MsmResult::G1(cpu.msm_g1(&pk.a_query[range(off, tail)], &witness[range(off, tail)])),
            MsmResult::G1(cpu.msm_g1(
                &pk.b_g1_query[range(off + 7, tail)],
                &witness[range(off, tail)],
            )),
        ];
        assert_eq!(got.len(), want.len(), "{}", a.name);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let vacuous = i >= 4 && tail == 0;
            match (g, w) {
                (MsmResult::G1(g), MsmResult::G1(w)) => {
                    assert_eq!(g, w, "{}: job {i}", a.name);
                    assert!(vacuous || !w.is_zero(), "{}: job {i} is vacuous", a.name);
                }
                (MsmResult::G2(g), MsmResult::G2(w)) => {
                    assert_eq!(g, w, "{}: job {i}", a.name);
                    assert!(!w.is_zero(), "{}: job {i} is vacuous", a.name);
                }
                _ => panic!("{}: job {i} came back in the wrong group", a.name),
            }
        }
        eprintln!(
            "  {}: {n_vars} variables in {} base buffers of {chunk}, {g1} G1 and {g2} G2 \
             sub-MSMs at a {LIMIT} byte limit, all six jobs match the CPU",
            a.name,
            a_bases.chunks()
        );
    });
}

/// A point stage cut into window slabs over several submissions (`snarkrs_wgpu::batch`, BUG-32)
/// is the same dispatches with encoder boundaries between them, and the boundaries are the
/// whole risk: a slab whose clear or merge reached into a neighbour's rows, or a reduction
/// that ran before the last slab's merge, is a wrong point with no error anywhere. So the
/// cut is forced to its finest here, a budget of one microsecond, which is one window per
/// slab and one slab per submission, and the answer has to be the CPU's exactly. Every
/// artifact, since the shapes differ: `tiny_mul` has three windows at c = 3 in a batch the
/// budget would otherwise never cut, `anon-aadhaar` is cut into pieces as well.
#[test]
fn a_point_stage_cut_into_one_window_per_submission_matches_the_cpu() {
    use snarkrs_msm::{CpuMsm, MsmBackend};

    let _one_at_a_time = exclusive();
    for_each_artifact(
        "a_point_stage_cut_into_one_window_per_submission_matches_the_cpu",
        |a| {
            let pk = a.key();
            let witness = a.witness();
            let n_vars = pk.n_vars as u32;
            let private_from = pk.n_public + 1;
            let l_len = pk.l_query.len() as u32;
            let b = device();
            let batch = prover().msm();
            let limit = b.granted_limits().max_storage_buffer_binding_size;

            let a_bases = Bases::<G1Curve>::upload(b, &pk.a_query).expect("a");
            let b_g2_bases = Bases::<G2Curve>::upload(b, &pk.b_g2_query).expect("b_g2");
            let l_bases = Bases::<G1Curve>::upload(b, &pk.l_query).expect("l");
            let w_jobs = [
                Job::G1 {
                    bases: &a_bases,
                    base_off: 0,
                },
                Job::G2 {
                    bases: &b_g2_bases,
                    base_off: 0,
                },
            ];
            let l_jobs = [Job::G1 {
                bases: &l_bases,
                base_off: 0,
            }];
            let groups = vec![
                Group {
                    scalars: Source::Host(&witness),
                    scalar_off: 0,
                    n: n_vars,
                    jobs: &w_jobs,
                    work: Work::Variable,
                    live: None,
                },
                Group {
                    scalars: Source::Host(&witness),
                    scalar_off: private_from as u32,
                    n: l_len,
                    jobs: &l_jobs,
                    work: Work::Variable,
                    live: None,
                },
            ];
            let before = b.submits();
            let got = pollster::block_on(batch.run_with_limits(b, None, &groups, limit, 1.0))
                .expect("run");
            let submits = b.submits() - before;
            let msm_submits = batch.last_submits();
            let (g1, g2) = batch.last_sub_msms();
            // One window per submission: at least the fewest windows a sub-MSM can have.
            let fewest =
                (g1 + g2) * snarkrs_wgpu::msm::RECODE_BITS.div_ceil(snarkrs_wgpu::msm::MAX_WINDOW);
            assert_eq!(
                submits,
                u64::from(msm_submits),
                "{}: {submits} submits on the device, the batch reports {msm_submits}",
                a.name
            );
            assert!(
                msm_submits >= fewest,
                "{}: {msm_submits} submits over {g1} G1 and {g2} G2 sub-MSMs is not one per \
                 window",
                a.name
            );

            let cpu = CpuMsm::new();
            let l_range = if l_len == 0 {
                0..0
            } else {
                private_from..private_from + l_len as usize
            };
            let want = [
                MsmResult::G1(cpu.msm_g1(&pk.a_query, &witness)),
                MsmResult::G2(cpu.msm_g2(&pk.b_g2_query, &witness)),
                MsmResult::G1(cpu.msm_g1(&pk.l_query, &witness[l_range])),
            ];
            assert_eq!(got.len(), want.len(), "{}", a.name);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                match (g, w) {
                    (MsmResult::G1(g), MsmResult::G1(w)) => {
                        assert_eq!(g, w, "{}: job {i}", a.name);
                        assert!(!w.is_zero(), "{}: job {i} is vacuous", a.name);
                    }
                    (MsmResult::G2(g), MsmResult::G2(w)) => {
                        assert_eq!(g, w, "{}: job {i}", a.name);
                        assert!(!w.is_zero(), "{}: job {i} is vacuous", a.name);
                    }
                    _ => panic!("{}: job {i} came back in the wrong group", a.name),
                }
            }
            eprintln!(
                "  {}: {g1} G1 and {g2} G2 sub-MSMs over {msm_submits} submissions, all \
                 three jobs match the CPU",
                a.name
            );
        },
    );
}

/// A GPU slower than this M2 Max gets proportionally shorter submissions, and the cut it
/// gets gives the same points.
///
/// `MsmBatch::budget_us` prices submissions in M2 Max microseconds and scales the budget by
/// the pace stages 0 to 4 ran at, so a phone's first MSM submission is not seconds long. A
/// real slow GPU is not available here, so the pace is forced through `observe_h`, which is
/// what `crate::backend` calls with the measured time, and restored after.
#[test]
fn a_gpu_slower_than_the_constants_gets_shorter_submissions_and_the_same_answer() {
    use ark_std::UniformRand;
    use snarkrs_field::{G1Affine, G1Projective, G2Affine, G2Projective};
    use snarkrs_msm::{CpuMsm, MsmBackend};
    use snarkrs_wgpu::batch::{PACE_SLACK, SUBMISSION_US};
    let _one_at_a_time = exclusive();
    let b = device();
    let batch = prover().msm();
    let n = 1usize << 12;
    let mut rng = StdRng::from_seed([11u8; 32]);
    let g1: Vec<G1Affine> = (0..n)
        .map(|_| G1Projective::rand(&mut rng).into())
        .collect();
    let g2: Vec<G2Affine> = (0..n)
        .map(|_| G2Projective::rand(&mut rng).into())
        .collect();
    let scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    let g1_bases = Bases::<G1Curve>::upload(b, &g1).expect("g1");
    let g2_bases = Bases::<G2Curve>::upload(b, &g2).expect("g2");
    let jobs = [
        Job::G1 {
            bases: &g1_bases,
            base_off: 0,
        },
        Job::G2 {
            bases: &g2_bases,
            base_off: 0,
        },
    ];
    let groups = [Group {
        scalars: Source::Host(&scalars),
        scalar_off: 0,
        n: n as u32,
        jobs: &jobs,
        work: Work::Variable,
        live: None,
    }];

    // Halved when the scratch was new, whose zeroing the reading also paid.
    batch.observe_h(n, 1_000_000_000, false);
    let warm = batch.pace();
    batch.observe_h(n, 1_000_000_000, true);
    assert_eq!(batch.pace(), warm / 2.0);

    // A thousand seconds for stages 0 to 4 at 2^12: every window its own submission.
    batch.observe_h(n, 1_000_000_000_000, false);
    let pace = batch.pace();
    assert!(pace > 1e5, "pace {pace}");
    let want_budget = SUBMISSION_US * PACE_SLACK / pace;
    assert!((batch.budget_us() - want_budget).abs() <= 1e-9 * want_budget);
    let got = pollster::block_on(batch.run(b, None, &groups));
    let slow = batch.last_submits();
    batch.observe_h(n, 0, false);
    let got = got.expect("paced run");
    if batch.pace() < PACE_SLACK {
        assert_eq!(batch.budget_us(), SUBMISSION_US);
    }
    pollster::block_on(batch.run(b, None, &groups)).expect("unpaced run");
    let fast = batch.last_submits();
    assert!(
        slow > fast && slow >= 2 * snarkrs_wgpu::msm::RECODE_BITS.div_ceil(16),
        "{slow} submissions at pace {pace} against {fast} unpaced"
    );

    let cpu = CpuMsm::new();
    assert_eq!(got[0].g1().expect("g1"), cpu.msm_g1(&g1, &scalars));
    assert_eq!(got[1].g2().expect("g2"), cpu.msm_g2(&g2, &scalars));
}

/// A new witness of a circuit reuses the scratch the last one left in the pool.
///
/// Two witnesses almost never have equal plans: the general and ones counts set `cap`, often
/// `c`, the slice length and the ones pass. So the pool keeps buffers that are large enough
/// rather than ones of an equal plan, and this alternates two scalar vectors whose counts
/// differ (and so whose plans differ) and requires the third and fourth runs to allocate
/// nothing and every run to match the CPU.
#[test]
fn a_new_witness_reuses_the_pooled_scratch_of_the_last_one() {
    use ark_std::rand::Rng;
    use ark_std::UniformRand;
    use snarkrs_field::{G1Affine, G1Projective, G2Affine, G2Projective};
    use snarkrs_msm::{CpuMsm, MsmBackend};
    let _one_at_a_time = exclusive();
    let b = device();
    let batch = prover().msm();
    let n = 1usize << 12;
    let mut rng = StdRng::from_seed([12u8; 32]);
    let g1: Vec<G1Affine> = (0..n)
        .map(|_| G1Projective::rand(&mut rng).into())
        .collect();
    let g2: Vec<G2Affine> = (0..n)
        .map(|_| G2Projective::rand(&mut rng).into())
        .collect();
    let g1_bases = Bases::<G1Curve>::upload(b, &g1).expect("g1");
    let g2_bases = Bases::<G2Curve>::upload(b, &g2).expect("g2");
    let jobs = [
        Job::G1 {
            bases: &g1_bases,
            base_off: 0,
        },
        Job::G2 {
            bases: &g2_bases,
            base_off: 0,
        },
    ];
    // Some zeros and ones, in different shares, so the two plans differ.
    let mut witness = |zeros: f64, ones: f64| -> Vec<Fr> {
        (0..n)
            .map(|_| {
                let u: f64 = rng.gen();
                if u < zeros {
                    Fr::zero()
                } else if u < zeros + ones {
                    Fr::one()
                } else {
                    Fr::rand(&mut rng)
                }
            })
            .collect()
    };
    let xs = [witness(0.05, 0.02), witness(0.30, 0.10)];
    let cpu = CpuMsm::new();
    let mut allocs = Vec::new();
    for (run, x) in xs.iter().chain(&xs).enumerate() {
        let (words, general) = snarkrs_wgpu::msm::pack_scalars(x);
        let ones = x.iter().filter(|s| s.is_one()).count() as u32;
        let buf = b.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("test scalars"),
            size: (words.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        b.queue()
            .write_buffer(&buf, 0, bytemuck::cast_slice(&words));
        let groups = [Group {
            scalars: Source::Device {
                buf: &buf,
                general: Some(general),
                ones: Some(ones),
            },
            scalar_off: 0,
            n: n as u32,
            jobs: &jobs,
            work: Work::Variable,
            live: None,
        }];
        let got = pollster::block_on(batch.run(b, None, &groups)).expect("run");
        allocs.push(batch.last_allocs());
        assert_eq!(got[0].g1().expect("g1"), cpu.msm_g1(&g1, x), "run {run} G1");
        assert_eq!(got[1].g2().expect("g2"), cpu.msm_g2(&g2, x), "run {run} G2");
    }
    assert_eq!(
        &allocs[2..],
        &[0, 0],
        "buffers allocated per run: {allocs:?}"
    );
}

// ---------------------------------------------------------------------------
// 5. The denominator: where a proof's time actually goes, and against what
// ---------------------------------------------------------------------------

/// Which of the five MSMs owns the 907 ms.
///
/// `msms` is 98% of a warm proof at 2^18, so "the MSM is slow" is not a useful statement and
/// the split is. This runs the three digit groups one at a time as their own batches, which
/// costs three fences instead of one (about 70 microseconds against 900 ms, so it changes
/// nothing), and then all three together to confirm the parts add up.
///
/// It builds the base vectors itself rather than reaching into `WgpuCircuit`, so nothing had
/// to become public for a report to exist.
///
/// # What it says, measured on an M2 Max at the Floor profile, best of three
///
/// ```text
/// artifact       n_vars   general   domain   A+B2+B1     L        H      sum   batched
/// tiny_mul            6         5        8     12.71   3.31     5.79    21.82    21.14
/// js_1x1_d8        3373      3234     4096    189.78  38.62    36.75   265.15   264.12
/// js_2x2_d16      10194      9906    16384    192.52  40.47    38.86   271.85   269.43
/// js_2x2_d32      18002     17682    32768    194.20  39.68    45.53   279.41   278.69
/// js_8x8_d32      70640     69372   131072    485.99  69.42    97.41   652.82   645.77
/// js_16x16_d32   140824    138292   262144    666.34 100.09   156.90   923.32   957.56
/// ```
///
/// Two things, and the second is the one that matters.
///
/// **The batch costs what the parts cost.** Three submissions and one submission agree to
/// within 1% at every artifact except the largest, where the single batch is 3.7% *slower*
/// and the run-to-run spread on a 900 ms number is wider than that. So `msm_batch` adds no
/// arithmetic and hides none: what it saves is two fences and two map round trips, which is
/// about 0.7 ms and invisible next to this.
///
/// **The cost barely moves with `n`.** From 3,373 variables to 18,002, a 5.3x increase, the
/// three witness MSMs go from 189.8 ms to 194.2, 2.3%. That is U9's finding reproduced at
/// whole-proof scale and it is worth doing the division: 189.8 ms for A, B-G2 and B-G1 is
/// 38 ms per G1-equivalent MSM (B-G2 costs 3.05x a G1 one, so the three are five units),
/// against the 38.3 ms `tests/msm_g1.rs::what_one_g1_msm_costs_against_the_cpu` measured for
/// **one** G1 MSM at n = 4096 standing alone. The two agree to the last figure. Whatever is
/// wrong is not in this file: batching five MSMs is free, and each of the five costs exactly
/// what U9 measured it costing on its own. The fix is the occupancy item in `TASKS.local.md`.
#[test]
fn where_the_msm_time_goes() {
    let _one_at_a_time = exclusive();
    let _lock = gpulock::exclusive_gpu();
    for_each_artifact("where_the_msm_time_goes", |a| {
        let pk = a.key();
        let witness = a.witness();
        let n_vars = pk.n_vars as u32;
        let n_public = pk.n_public;
        let domain = pk.domain_size as u32;
        let l_len = pk.l_query.len() as u32;
        let private_from = (n_public + 1) as u32;

        let b = device();
        let batch = prover().msm();
        let a_bases = Bases::<G1Curve>::upload(b, &pk.a_query).expect("a");
        let b_g1_bases = Bases::<G1Curve>::upload(b, &pk.b_g1_query).expect("b_g1");
        let b_g2_bases = Bases::<G2Curve>::upload(b, &pk.b_g2_query).expect("b_g2");
        let l_bases = Bases::<G1Curve>::upload(b, &pk.l_query).expect("l");
        let h_bases = Bases::<G1Curve>::upload(b, &pk.h_query).expect("h");

        // Stage 4's own output, so the H group reads the buffer the prover would.
        let circuit = prover().prepare(a.key()).expect("prepare");
        let mut t = StageTimings::default();
        let h = circuit.compute_h(&witness, &mut t).expect("compute_h");
        let handle = h
            .device_handle::<snarkrs_wgpu::stages::WgpuHandle>(snarkrs_wgpu::stages::TAG)
            .expect("a wgpu handle");

        let (g_all, g_priv) = {
            let mut all = 0u32;
            let mut private = 0u32;
            for (i, x) in witness.iter().enumerate() {
                if !(x.is_zero() || x.is_one()) {
                    all += 1;
                    if i >= private_from as usize {
                        private += 1;
                    }
                }
            }
            (all, private)
        };

        let w_jobs = [
            Job::G1 {
                bases: &a_bases,
                base_off: 0,
            },
            Job::G2 {
                bases: &b_g2_bases,
                base_off: 0,
            },
            Job::G1 {
                bases: &b_g1_bases,
                base_off: 0,
            },
        ];
        let l_jobs = [Job::G1 {
            bases: &l_bases,
            base_off: 0,
        }];
        let h_jobs = [Job::G1 {
            bases: &h_bases,
            base_off: 0,
        }];
        let ws = handle.witness_std();
        let mont = || MontConvert {
            src: handle.witness_mont(),
            dst: ws,
            n: n_vars,
        };
        let w_group = || Group {
            scalars: Source::Device {
                buf: ws,
                general: Some(g_all),
                ones: None,
            },
            scalar_off: 0,
            n: n_vars,
            jobs: &w_jobs,
            work: Work::Variable,
            live: None,
        };
        let l_group = || Group {
            scalars: Source::Device {
                buf: ws,
                general: Some(g_priv),
                ones: None,
            },
            scalar_off: private_from,
            n: l_len,
            jobs: &l_jobs,
            work: Work::Variable,
            live: None,
        };
        let h_group = || Group {
            scalars: Source::Device {
                buf: handle.h_std(),
                general: None,
                ones: None,
            },
            scalar_off: 0,
            n: domain,
            jobs: &h_jobs,
            work: Work::Variable,
            live: None,
        };

        // Warm the pools and the pipelines before anything is timed.
        let all = vec![w_group(), l_group(), h_group()];
        pollster::block_on(batch.run(b, Some(mont()), &all)).expect("warm");

        let once = |groups: Vec<Group<'_>>, mont: Option<MontConvert<'_>>| -> f64 {
            let start = std::time::Instant::now();
            pollster::block_on(batch.run(b, mont, &groups)).expect("run");
            start.elapsed().as_secs_f64() * 1000.0
        };

        // Five interleaved rounds, and the median of each configuration. Interleaved because
        // the lock only keeps out other timing tests: other lanes' correctness tests still
        // load this GPU in spells, and timed back to back one configuration can sit inside a
        // spell while another misses it. Medians rather than minima because the witness
        // group's own time is bimodal, 543 and 624 to 657 ms at js_16x16_d32 within one run
        // with correct results each time, so a minimum sets one configuration's lucky run
        // against another's typical one. Three-sample minima taken back to back failed this by
        // 11 to 12% on three whole-file runs in three.
        let mut samples = [const { Vec::new() }; 4];
        for _ in 0..5 {
            samples[0].push(once(vec![w_group()], Some(mont())));
            samples[1].push(once(vec![l_group()], None));
            samples[2].push(once(vec![h_group()], None));
            samples[3].push(once(vec![w_group(), l_group(), h_group()], Some(mont())));
        }
        let [t_w, t_l, t_h, t_all] = samples.map(|mut xs| {
            xs.sort_by(|a, b| a.total_cmp(b));
            xs[xs.len() / 2]
        });

        println!(
            "{:14} n_vars {:>7} general {:>7} domain {:>7} | A+B2+B1 {:8.2} ms  L {:8.2}  \
             H {:8.2}  sum {:8.2}  batched {:8.2}",
            a.name,
            n_vars,
            g_all,
            domain,
            t_w,
            t_l,
            t_h,
            t_w + t_l + t_h,
            t_all
        );
        // The batch cannot be slower than running the same work in three submissions, which
        // is the claim `msm_batch` is built on. Allowed 10% of slack for these being
        // five-sample medians on a machine that is not idle.
        assert!(
            t_all <= 1.10 * (t_w + t_l + t_h),
            "{}: one batch took {t_all:.2} ms where three took {:.2}",
            a.name,
            t_w + t_l + t_h
        );
    });
}

// ---------------------------------------------------------------------------
// 6. The verifier round: eight threads, not four
// ---------------------------------------------------------------------------

/// Eight, not four.
///
/// `two_proofs_in_parallel_on_one_prepared_circuit_both_verify` runs four threads, and four
/// is the number the pool happened to be sized around while `crate::batch::Scratch` was being
/// written. Nothing in that file says why four is enough. It is, and for a reason worth
/// stating rather than discovering: `WgpuBackend::exclusive` covers the whole of `msms`, so
/// at most **one** thread is ever inside `MsmBatch::run` and the pool never holds more than
/// one scratch set however many threads are proving. Eight threads therefore cost eight times
/// the wall clock and no extra device memory at all, which is the property this asserts.
///
/// It also doubles the number of times the guard is contended, which is where the
/// one-in-three `PairingFailed` of the unguarded build showed up.
#[test]
fn eight_proofs_in_parallel_on_one_prepared_circuit_all_verify() {
    let _one_at_a_time = exclusive();
    for_each_artifact("eight_proofs_in_parallel_on_one_prepared_circuit", |a| {
        let pk = a.key();
        let n_public = pk.n_public;
        let circuit = prover().prepare(pk).expect("prepare");
        let witness = a.witness();
        let public = public_of(&witness, n_public);
        let vk = a.vkey();
        let batch = prover().msm();
        let circuit = circuit.as_ref();
        let (witness, vk, public) = (&witness, &vk, &public);

        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..8u8)
                .map(|seed| {
                    scope.spawn(move || {
                        let mut t = StageTimings::default();
                        // A different seed per thread, so the eight proofs are eight
                        // different points and a pooled buffer leaking between them shows as
                        // a failed pairing rather than as two identical answers.
                        let mut rng = StdRng::from_seed([seed; 32]);
                        let proof = prove(circuit, witness, &mut rng, &mut t).expect("prove");
                        verify(vk, public, &proof).expect("verify");
                    })
                })
                .collect();
            for t in threads {
                t.join().expect("a proving thread panicked");
            }
        });
        // One scratch set for eight threads, because the guard admits one at a time. If this
        // ever reads more than one, the guard has been narrowed and the memory cost of a
        // concurrent prover has changed by a factor of eight without anyone saying so.
        assert_eq!(
            batch.pooled(),
            1,
            "{}: eight concurrent proofs left {} scratch sets in the pool",
            a.name,
            batch.pooled()
        );
    });
}

// ---------------------------------------------------------------------------
// 7. StageTimings honesty
// ---------------------------------------------------------------------------

/// `StageTimings::msm_us` must not be charged for the time this proof spent waiting for
/// another proof's GPU section.
///
/// `compute_h` starts its clock inside `HStages::compute_h`, after the guard, so it is
/// already honest. `msms` started its clock in `crate::backend` **before**
/// `WgpuBackend::exclusive`, so a proof that queued behind another one billed itself for the
/// other one's whole GPU section: at `js_16x16_d32` that is 900 ms of somebody else's MSM in
/// a number this repo publishes as `msm_us`. The two halves of one proof disagreed about what
/// they were measuring, and `WgpuBackend::exclusive`'s own doc gives "another proof's GPU
/// time would land in a stage timing" as one of the two reasons the guard exists.
///
/// Deterministic in both directions, like `the_gpu_section_of_a_proof_is_behind_the_device_
/// guard`: hold the guard for a known interval, have another thread call `msms` inside it,
/// and require the reported `msm_us` to be near the uncontended one rather than near the
/// uncontended one plus the interval. The smallest artifact, so the interval dominates.
#[test]
fn the_msm_stage_timing_is_not_charged_for_another_proofs_gpu_section() {
    let _one_at_a_time = exclusive();
    /// Long enough to dwarf the smallest artifact's own `msms` (about 21 ms warm), short
    /// enough to pay once.
    const BLOCKED_FOR: std::time::Duration = std::time::Duration::from_millis(500);

    let found = artifacts();
    let Some(a) = found.iter().min_by_key(|a| a.witness().len()) else {
        resources::skip("the_msm_stage_timing_is_not_charged_for_another_proofs_gpu_section");
        return;
    };
    eprintln!(
        "the_msm_stage_timing_is_not_charged_for_another_proofs_gpu_section: {}",
        a.name
    );

    let circuit = prover().prepare(a.key()).expect("prepare");
    let witness = a.witness();

    // Warm every pool, then take the uncontended cost of one `msms` on its own.
    let mut warm = StageTimings::default();
    let h = circuit.compute_h(&witness, &mut warm).expect("compute_h");
    circuit.msms(&witness, &h, &mut warm).expect("msms");
    let mut alone = StageTimings::default();
    circuit.msms(&witness, &h, &mut alone).expect("msms");

    let circuit = circuit.as_ref();
    let (witness, h) = (&witness, &h);
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let blocked = std::thread::scope(|scope| {
        let guard = device().exclusive();
        let worker = scope.spawn(move || {
            let mut t = StageTimings::default();
            // Announced immediately before the call, so the sleep below starts from a point
            // where this thread is about to reach the guard rather than from thread spawn.
            tx.send(()).expect("the main thread went away");
            circuit.msms(witness, h, &mut t).expect("msms");
            t.msm_us
        });
        rx.recv().expect("the worker never started");
        std::thread::sleep(BLOCKED_FOR);
        drop(guard);
        worker.join().expect("the blocked call panicked")
    });

    let wait_us = BLOCKED_FOR.as_micros() as u64;
    println!(
        "msms alone {} us, msms behind a {} ms guard {} us",
        alone.msm_us,
        BLOCKED_FOR.as_millis(),
        blocked
    );
    assert!(
        blocked < alone.msm_us + wait_us / 2,
        "msms reported {blocked} us while it was blocked for {wait_us} us behind another \
         proof's guard and its own work costs {} us: the wait is inside the stage timing",
        alone.msm_us
    );
}

// ---------------------------------------------------------------------------
// 8. A key nobody validated
// ---------------------------------------------------------------------------

/// `security/README.md` accepts a malicious zkey as out of scope and validates only the O(1)
/// header points, so the query sections reach this backend unchecked. That is a decision
/// about *soundness*. It is not a licence to fault the device, and a GPU backend has two
/// failure modes the CPU one does not: an out-of-range storage read, which WebGPU turns into
/// a zero rather than a signal, and an out-of-range storage write, which it drops in silence.
///
/// So: every section length that disagrees with the header must be refused **before** a
/// buffer is sized from it, by name, at `prepare` rather than as an offset arithmetic error
/// mid-proof.
#[test]
fn a_key_whose_sections_disagree_with_its_header_is_refused_at_prepare() {
    let _one_at_a_time = exclusive();
    let found = artifacts();
    let Some(a) = found.iter().min_by_key(|a| a.witness().len()) else {
        resources::skip("a_key_whose_sections_disagree_with_its_header_is_refused_at_prepare");
        return;
    };
    eprintln!(
        "a_key_whose_sections_disagree_with_its_header_is_refused_at_prepare: {}",
        a.name
    );

    // The honest key first, so a rejection below is the mutation talking and not the artifact.
    prover().prepare(a.key()).expect("the unmodified key");

    /// One way to break a key, and its name for the failure message.
    type Break = (&'static str, fn(&mut ProvingKey));
    let cases: [Break; 8] = [
        ("a_query one short", |pk| {
            pk.a_query.pop();
        }),
        ("a_query one long", |pk| {
            let p = pk.a_query[0];
            pk.a_query.push(p);
        }),
        ("b_g1_query one short", |pk| {
            pk.b_g1_query.pop();
        }),
        ("b_g2_query one short", |pk| {
            pk.b_g2_query.pop();
        }),
        ("l_query one short", |pk| {
            pk.l_query.pop();
        }),
        ("h_query one short", |pk| {
            pk.h_query.pop();
        }),
        ("h_query one long", |pk| {
            let p = pk.h_query[0];
            pk.h_query.push(p);
        }),
        // n_public past n_vars makes the private witness length underflow, which is the one
        // shape here that is a subtraction and not a comparison.
        ("n_public past n_vars", |pk| {
            pk.n_public = pk.n_vars + 1;
        }),
    ];

    for (what, break_it) in cases {
        let mut pk = a.key();
        break_it(&mut pk);
        let got = prover().prepare(pk);
        assert!(
            got.is_err(),
            "{what}: a key with a section the header does not describe was accepted"
        );
    }
    println!("8 malformed key shapes refused at prepare, none of them by a panic");
}

/// A base that is not on the curve, which no zkey section is checked for.
///
/// The claim being pinned is narrow and it is the only honest one: the device must be **no
/// worse than the CPU backend**. Neither can detect this (a subgroup check per base is the
/// cost `security/README.md` declines to pay), so both produce a proof, both proofs fail
/// verification, and the interesting part is that the device raises no uncaptured error and
/// does not panic on the way. An off-curve point is still a well-defined input to the
/// addition formulas; what it is not is a group element, so the two backends' answers are
/// allowed to differ, and this deliberately does not assert they agree: the bucket order the
/// scatter produces is arbitrary and associativity is exactly the property that fails here.
#[test]
fn an_off_curve_base_is_no_worse_on_the_device_than_on_the_cpu() {
    let _one_at_a_time = exclusive();
    let found = artifacts();
    let Some(a) = found.iter().min_by_key(|a| a.witness().len()) else {
        resources::skip("an_off_curve_base_is_no_worse_on_the_device_than_on_the_cpu");
        return;
    };
    eprintln!(
        "an_off_curve_base_is_no_worse_on_the_device_than_on_the_cpu: {}",
        a.name
    );

    let witness = a.witness();
    let (r, s) = (Fr::from(7u64), Fr::from(11u64));

    // (1, 1) is off curve on BN254 G1: y^2 = x^3 + 3 gives 1 against 4. Placed in the A
    // query, which every proof reads, at an index whose witness value is general so it
    // reaches a bucket rather than the ones path.
    let at = witness
        .iter()
        .position(|x| !(x.is_zero() || x.is_one()))
        .expect("the witness has a general scalar");
    let off_curve = snarkrs_field::G1Affine::new_unchecked(
        snarkrs_field::Fq::from(1u64),
        snarkrs_field::Fq::from(1u64),
    );
    assert!(!off_curve.is_on_curve(), "(1, 1) is on BN254 G1 after all");
    // `prepare` takes the key by value, so each backend gets its own copy of the same
    // corruption rather than a clone of a struct that is deliberately not `Clone`.
    let poisoned = || {
        let mut pk = a.key();
        pk.a_query[at] = off_curve;
        pk
    };
    let n_public = a.key().n_public;

    let mut t = StageTimings::default();
    let cpu = CpuBackend::<Bn254>::new()
        .prepare(poisoned())
        .expect("cpu prepare");
    let cpu_proof = prove_with_blinders(cpu.as_ref(), &witness, r, s, &mut t).expect("cpu prove");
    let gpu = prover().prepare(poisoned()).expect("wgpu prepare");
    let gpu_proof = prove_with_blinders(gpu.as_ref(), &witness, r, s, &mut t).expect("wgpu prove");

    // No uncaptured device error anywhere in that proof.
    assert!(
        device().take_error().is_none(),
        "an off-curve base raised an uncaptured device error"
    );
    let vk = a.vkey();
    let public = public_of(&witness, n_public);
    assert!(
        verify(&vk, &public, &cpu_proof).is_err(),
        "an off-curve base in the A query still verified on the CPU backend, so this test \
         proves nothing about the device"
    );
    assert!(
        verify(&vk, &public, &gpu_proof).is_err(),
        "an off-curve base in the A query produced a proof the verifier accepted"
    );
    println!("an off-curve A-query base: both backends prove, both proofs are rejected");
}
