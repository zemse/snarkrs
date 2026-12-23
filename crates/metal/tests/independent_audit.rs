//! Independent verification pass. Written by a reviewer, not by the backend author.
//!
//! Three things the crate's own tests do not establish:
//!
//! 1. `distinct_witnesses_concurrently_do_not_cross_talk` - the existing concurrency
//!    test runs the SAME witness with the SAME blinders in all eight threads, so two
//!    threads handed the same scratch buffer would still agree. This one gives every
//!    thread a different witness, so a shared buffer produces a wrong answer.
//! 2. `dump_h_and_points` - writes both backends' H and MSM points to disk so the
//!    comparison can be done outside this crate's assertions.
//! 3. `gpu_output_is_load_bearing` - shows the proof depends on what the GPU wrote, by
//!    scribbling on the device H buffer between compute_h and msms.

#![cfg(target_os = "macos")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use objc2_metal::MTLBuffer;
use snarkrs_field::{Bn254, CurveGroup, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::{
    cpu::CpuBackend, prove::prove_with_blinders, verify::verify, Backend, PreparedCircuit,
    StageTimings,
};
use snarkrs_metal::stages::{HHandle, TAG};
use snarkrs_metal::MetalBackend;

/// Every artifact under `bench/artifacts`, named by its path relative to that root.
///
/// Two levels, not one: the csp set is grouped under `csp/`, and a flat walk skipped it
/// entirely while `assert!(!found.is_empty())` stayed green on the `js_*` set. Those are
/// the circuits the one-window host tail, the wide merge and c = 15 were tuned on, so
/// they are exactly the ones that must not go unaudited.
fn artifacts() -> Vec<(String, PathBuf)> {
    fn walk(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<(String, PathBuf)>) {
        for d in std::fs::read_dir(dir).expect("read_dir").flatten() {
            let d = d.path();
            if !d.is_dir() {
                continue;
            }
            let name = format!("{prefix}{}", d.file_name().unwrap().to_string_lossy());
            // `large/` is tests/large.rs's, at 2^22 far too slow for a per-artifact loop.
            if name == "large" {
                continue;
            }
            if d.join("circuit.zkey").is_file() && d.join("circuit.wtns").is_file() {
                out.push((name, d));
            } else if depth > 0 {
                walk(&d, &format!("{name}/"), depth - 1, out);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts")
        .canonicalize()
        .expect("bench/artifacts");
    let mut out = Vec::new();
    walk(&root, "", 1, &mut out);
    out.sort();
    out
}

/// [`artifacts`], reporting a skip for `test` when there are none.
fn artifacts_for(test: &str) -> Vec<(String, PathBuf)> {
    let found = artifacts();
    if found.is_empty() {
        resources::skip(format_args!("{test}: no artifacts under bench/artifacts"));
    }
    found
}

/// Eight threads, eight DIFFERENT witnesses, one circuit. Each thread's answer is
/// compared against that witness's own serially computed answer.
///
/// The perturbed witnesses are not valid R1CS assignments, so the proofs they produce
/// do not verify and are not asked to. What is being tested is that the backend is a
/// function of its input under concurrency, which a shared scratch buffer would break.
#[test]
fn distinct_witnesses_concurrently_do_not_cross_talk() {
    let metal = MetalBackend::new().unwrap();
    for (name, dir) in artifacts_for("distinct_witnesses_concurrently_do_not_cross_talk") {
        let pk = ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap();
        let base = Witness::<Bn254>::load(&dir.join("circuit.wtns")).unwrap().0;
        let c = metal.prepare(pk).unwrap();

        // Eight distinct inputs: the real witness, then seven perturbations at
        // different positions so no two share an H vector.
        let mut inputs: Vec<Vec<Fr>> = vec![base.clone()];
        for k in 1..8u64 {
            let mut w = base.clone();
            let i = (k as usize * 7 + 1) % w.len();
            w[i] += Fr::from(k * 1_000_003);
            inputs.push(w);
        }

        // Serial reference for each.
        let mut want = Vec::new();
        for (i, w) in inputs.iter().enumerate() {
            let mut t = StageTimings::default();
            let h = c
                .compute_h(w, &mut t)
                .unwrap_or_else(|e| panic!("{name}: witness {i}: compute_h: {e}"));
            let hv = h.device_handle::<HHandle>(TAG).unwrap().to_host().unwrap();
            let m = c
                .msms(w, &h, &mut t)
                .unwrap_or_else(|e| panic!("{name}: witness {i}: msms: {e}"));
            drop(h);
            want.push((hv, m.a_g1, m.b_g2, m.b_g1, m.l_g1, m.h_g1));
        }

        let c: &dyn PreparedCircuit = c.as_ref();
        let (name, inputs, want) = (&name, &inputs, &want);
        // A failure names the artifact, the thread, the repetition and the error, and the join
        // rethrows it rather than replacing it with `Any { .. }`.
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..8usize)
                .map(|i| {
                    let thread = std::thread::Builder::new().name(format!("{name} thread {i}"));
                    thread
                        .spawn_scoped(s, move || {
                            // A few repetitions so the threads genuinely overlap.
                            for rep in 0..3 {
                                let at = format!("{name}: thread {i} rep {rep}");
                                let mut t = StageTimings::default();
                                let w = &inputs[i];
                                let h = c
                                    .compute_h(w, &mut t)
                                    .unwrap_or_else(|e| panic!("{at}: compute_h: {e}"));
                                let hv =
                                    h.device_handle::<HHandle>(TAG).unwrap().to_host().unwrap();
                                let m = c
                                    .msms(w, &h, &mut t)
                                    .unwrap_or_else(|e| panic!("{at}: msms: {e}"));
                                drop(h);
                                let e = &want[i];
                                assert_eq!(hv, e.0, "{at}: H differs under concurrency");
                                assert_eq!(m.a_g1, e.1, "{at}: A differs");
                                assert_eq!(m.b_g2, e.2, "{at}: B G2 differs");
                                assert_eq!(m.b_g1, e.3, "{at}: B G1 differs");
                                assert_eq!(m.l_g1, e.4, "{at}: L differs");
                                assert_eq!(m.h_g1, e.5, "{at}: H MSM differs");
                            }
                        })
                        .unwrap()
                })
                .collect();
            for h in hs {
                h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            }
        });
        println!("CROSSTALK {name}: 8 distinct witnesses x 3 reps, every result matched its own serial reference");
    }
}

/// Writes both backends' stage outputs to `$G16_DUMP_DIR` so they can be diffed by
/// something that is not this file's `assert_eq!`.
#[test]
fn dump_h_and_points() {
    let Some(out) = std::env::var_os("G16_DUMP_DIR") else {
        eprintln!("SKIPPED dump_h_and_points: set G16_DUMP_DIR");
        return;
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    let metal = MetalBackend::new().unwrap();
    for (name, dir) in artifacts() {
        let witness = Witness::<Bn254>::load(&dir.join("circuit.wtns")).unwrap().0;
        let cpu = CpuBackend::<Bn254>::new()
            .prepare(ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap())
            .unwrap();
        let gpu = metal
            .prepare(ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap())
            .unwrap();

        for (tag, c) in [("cpu", &cpu), ("metal", &gpu)] {
            let mut t = StageTimings::default();
            let h = c.compute_h(&witness, &mut t).unwrap();
            let hv = match h.device_handle::<HHandle>(TAG) {
                Some(d) => d.to_host().unwrap(),
                None => h.to_host().unwrap().to_vec(),
            };
            let mut s = String::new();
            for x in &hv {
                s.push_str(&format!("{x}\n"));
            }
            std::fs::write(out.join(format!("{name}.{tag}.h.txt")), s).unwrap();

            let m = c.msms(&witness, &h, &mut t).unwrap();
            let pts = format!(
                "A {:?}\nBG2 {:?}\nBG1 {:?}\nL {:?}\nH {:?}\n",
                m.a_g1.into_affine(),
                m.b_g2.into_affine(),
                m.b_g1.into_affine(),
                m.l_g1.into_affine(),
                m.h_g1.into_affine(),
            );
            std::fs::write(out.join(format!("{name}.{tag}.pts.txt")), pts).unwrap();
        }
        println!("DUMPED {name}");
    }
}

/// If the H the GPU wrote were not what stage 9 reads, corrupting it would change
/// nothing. It must break the proof.
#[test]
fn gpu_output_is_load_bearing() {
    let metal = MetalBackend::new().unwrap();
    for (name, dir) in artifacts_for("gpu_output_is_load_bearing") {
        let pk = ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap();
        let witness = Witness::<Bn254>::load(&dir.join("circuit.wtns")).unwrap().0;
        let vk = VerifyingKey::<Bn254>::from_json(&dir.join("vkey.json")).unwrap();
        let c = metal.prepare(pk).unwrap();
        let public = witness[1..=c.n_public()].to_vec();
        let mut t = StageTimings::default();

        // Clean run first, to be sure the artifact is good, and to record the honest
        // H MSM before anything is touched.
        let good =
            prove_with_blinders(c.as_ref(), &witness, Fr::from(3u64), Fr::from(4u64), &mut t)
                .unwrap();
        verify(&vk, &public, &good).unwrap();
        let want_h_msm = {
            let h = c.compute_h(&witness, &mut t).unwrap();
            let m = c.msms(&witness, &h, &mut t).unwrap();
            m.h_g1
        };

        // Now scribble one bit on the H buffer the MSM reads, `h_std`:
        // `MetalCircuit::msms` wraps stage 4's standard-form output directly through
        // `scalars_from_device_std`. (It used to read a Montgomery copy, when `msms`
        // re-derived standard form with its own `fr_mont_to_std` dispatch; this test
        // flipped the corrupted buffer the day that dispatch was removed, which is
        // exactly the drift it exists to catch.)
        let h = c.compute_h(&witness, &mut t).unwrap();
        {
            let handle = h.device_handle::<HHandle>(TAG).unwrap();
            let buf = handle.h_std();
            // SAFETY: shared storage, no GPU work in flight against this scratch, and a
            // u32 has no invalid bit patterns.
            unsafe {
                let p = buf.contents().as_ptr() as *mut u32;
                *p ^= 1;
            }
        }
        let m = c.msms(&witness, &h, &mut t).unwrap();
        drop(h);
        assert!(
            m.h_g1 != want_h_msm,
            "{name}: corrupting the device H changed nothing, so stage 9 is not reading it"
        );
        println!("LOAD-BEARING {name}: flipping one bit of the device H buffer changed the H MSM");
    }
}
