//! The BLS12-381 WebGPU prover under constant work, against `CpuBackend<Bls12_381>` on every
//! artifact under `bench/artifacts-bls12381`.
//!
//! The deterministic trace (H, the five MSM results, the proof at the trace's blinders)
//! must equal `bls-cpu`'s, variable and constant, on the real witness and on witnesses of
//! all zeros, all ones, bits, one value repeated and dense values, B in G2 on the CPU pool
//! and on the device; the merged `h_and_msms` path must give the same proof; a randomly
//! blinded proof must verify, and with `SNARKJS` set to snarkjs 0.7.6 or 0.8.1, verify there too.
//! `constant_work_timing_follows_the_key` (ignored) prints the per-witness times.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use ark_std::UniformRand;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{json, prove, verify, Backend, StageTimings};
use snarkrs_wgpu::bls12_381::BlsWgpuProver;
use snarkrs_wgpu::msm::Work;

fn artifacts(test: &str) -> Vec<(String, PathBuf)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381");
    let only = std::env::var("G16_BLS_ONLY").ok();
    let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(&root)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|d| d.join("circuit.zkey").is_file() && d.join("circuit.wtns").is_file())
                .map(|d| (d.file_name().unwrap().to_string_lossy().into_owned(), d))
                .filter(|(n, _)| only.as_deref().is_none_or(|o| o.split(',').any(|x| x == n)))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    if out.is_empty() {
        resources::skip(format_args!(
            "{test}: no artifacts under {}",
            root.display()
        ));
    }
    out
}

fn load(dir: &Path) -> (ProvingKey<Bls12_381>, Witness<Bls12_381>) {
    let pk = ProvingKey::<Bls12_381>::load_unchecked(&dir.join("circuit.zkey")).unwrap();
    let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns")).unwrap();
    (pk, w)
}

/// Serialises setting `G16_WGPU_CPU_G2` with building a prover on it: the tests here run in
/// parallel and want different values.
static ENV: Mutex<()> = Mutex::new(());

/// `build` with `G16_WGPU_CPU_G2` set to `cpu_g2`, under [`ENV`].
fn with_cpu_g2<T>(cpu_g2: bool, build: impl FnOnce() -> T) -> T {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: every write of it in this file is under `ENV`, and the backend reads it only
    // while a prover is built; the value only steers B in G2.
    unsafe { std::env::set_var("G16_WGPU_CPU_G2", if cpu_g2 { "1" } else { "0" }) };
    build()
}

fn prover(cpu_g2: bool) -> BlsWgpuProver {
    let p = with_cpu_g2(cpu_g2, || BlsWgpuProver::constant_work().unwrap());
    assert_eq!(p.g2_on_device(), !cpu_g2);
    assert_eq!(p.work(), Work::Constant);
    p
}

/// The real witness, then the five shapes `bls-cpu`'s own constant-work test uses, wire 0
/// kept at one. Only the first satisfies the circuit; the rest have an H that is no
/// quotient, but MSMs and a proof that still compare.
fn patterns(w: Vec<Fr>) -> Vec<(&'static str, Vec<Fr>)> {
    let mut rng = StdRng::seed_from_u64(0xc0);
    let n = w.len();
    let v = Fr::rand(&mut rng);
    let mut out: Vec<(&str, Vec<Fr>)> = vec![
        ("witness", w),
        ("zeros", vec![Fr::from(0u64); n]),
        ("ones", vec![Fr::from(1u64); n]),
        ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
        ("one value", vec![v; n]),
        ("dense", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
    ];
    for (_, w) in &mut out {
        w[0] = Fr::from(1u64);
    }
    out
}

fn trace_matches(cpu_g2: bool) {
    let gpu = prover(cpu_g2);
    let side = if cpu_g2 { "CPU" } else { "device" };
    for (name, dir) in artifacts("constant_work_trace_equals_bls_cpu") {
        let (pk, w) = load(&dir);
        let wg = gpu.prepare(pk).unwrap();
        let cpu = CpuBackend::<Bls12_381>::new()
            .prepare(load(&dir).0)
            .unwrap();
        let cpu_cw = CpuBackend::<Bls12_381>::constant_work()
            .prepare(load(&dir).0)
            .unwrap();
        for (pattern, w) in patterns(w.to_vec()) {
            let mut t = StageTimings::default();
            let a = prove::prove_trace(wg.as_ref(), &w, &mut t).unwrap();
            for oracle in [&cpu, &cpu_cw] {
                let b = prove::prove_trace(oracle.as_ref(), &w, &mut t).unwrap();
                assert_eq!(
                    snarkrs_groth16::trace::diff(&a, &b),
                    vec![(
                        "shape.backend".to_string(),
                        "bls-wgpu".to_string(),
                        "bls-cpu".to_string()
                    )],
                    "{name} {pattern} (B in G2 on the {side})"
                );
            }
            // The merged path: H and L as one MSM.
            let (r, s) = snarkrs_groth16::trace::blinders::<Fr>();
            let p1 = prove::prove_with_blinders(wg.as_ref(), &w, r, s, &mut t).unwrap();
            let p2 = prove::prove_with_blinders(cpu.as_ref(), &w, r, s, &mut t).unwrap();
            assert_eq!(p1, p2, "{name} {pattern}: merged path");
        }
        eprintln!(
            "{name}: constant-work bls-wgpu trace and merged proof equal bls-cpu's on six \
             witnesses (B in G2 on the {side})"
        );
    }
}

#[test]
fn constant_work_trace_equals_bls_cpu_with_b_g2_on_the_cpu() {
    trace_matches(true);
}

#[test]
fn constant_work_trace_equals_bls_cpu_with_b_g2_on_the_device() {
    trace_matches(false);
}

/// B in G2 split at a pinned share, 40% of it (the tail) on the device.
#[test]
fn constant_work_trace_equals_bls_cpu_with_b_g2_split() {
    // SAFETY: as in `prover`; read per proof by the backend and nowhere else.
    unsafe { std::env::set_var("G16_BLS_G2_SHARE", "400") };
    trace_matches(true);
    unsafe { std::env::remove_var("G16_BLS_G2_SHARE") };
}

/// Every MSM piece cut into submissions of at most 0.3 M additions, as a browser cuts them
/// at its own budget: every level 0 several dispatches, its sums carried from one to the
/// next, B in G2 on the device.
#[test]
fn constant_work_trace_equals_bls_cpu_with_pieces_cut() {
    // SAFETY: as in `prover`; read per proof by the backend and nowhere else, and a cut
    // changes no result, so a test running beside this one is unaffected.
    unsafe { std::env::set_var("G16_BLS_SUBMIT", "0.3") };
    trace_matches(false);
    unsafe { std::env::remove_var("G16_BLS_SUBMIT") };
}

/// snarkjs 0.7.6 or 0.8.1 as `SNARKJS` names it, or a skip.
fn snarkjs(test: &str) -> Option<String> {
    let p = resources::snarkjs_bin();
    match resources::snarkjs_at(&p).arg("--version").output() {
        Ok(o) if resources::snarkjs_version(&o.stdout).is_some() => Some(p),
        _ => {
            resources::skip(format_args!(
                "{test}: set SNARKJS to snarkjs 0.7.6 or 0.8.1"
            ));
            None
        }
    }
}

#[test]
fn constant_work_proofs_verify_here_and_in_snarkjs() {
    let sj = snarkjs("constant_work_proofs_verify_here_and_in_snarkjs");
    let tmp = std::env::temp_dir().join(format!("snarkrs-bls-wgpu-cw-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut rng = StdRng::seed_from_u64(0x0b15_c90c);
    let gpu = prover(true);
    for (name, dir) in artifacts("constant_work_proofs_verify_here_and_in_snarkjs") {
        if !dir.join("vkey.json").is_file() {
            continue;
        }
        let (pk, w) = load(&dir);
        let circuit = gpu.prepare(pk).unwrap();
        let vk = VerifyingKey::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
        let mut t = StageTimings::default();
        let proof = prove::prove(circuit.as_ref(), &w, &mut rng, &mut t).unwrap();
        let pubs = w[1..=circuit.n_public()].to_vec();
        verify::verify(&vk, &pubs, &proof).unwrap();
        if let Some(sj) = &sj {
            let (p, q) = (
                tmp.join(format!("{name}.proof.json")),
                tmp.join(format!("{name}.public.json")),
            );
            std::fs::write(&p, json::proof_to_string(&proof)).unwrap();
            std::fs::write(&q, json::public_to_string(&pubs)).unwrap();
            let o = resources::snarkjs_at(sj)
                .args([
                    "groth16".as_ref(),
                    "verify".as_ref(),
                    dir.join("vkey.json").as_os_str(),
                ])
                .args([q.as_os_str(), p.as_os_str()])
                .output()
                .unwrap();
            let out = String::from_utf8_lossy(&o.stdout);
            assert!(
                o.status.success() && out.contains("OK!"),
                "{name}: snarkjs rejected the constant-work proof: {out}"
            );
            eprintln!("{name}: snarkjs verifies the constant-work bls-wgpu proof");
        }
    }
    std::fs::remove_dir_all(tmp).ok();
}

/// Median milliseconds of `h_and_msms` per witness shape, `G16_BLS_REPS` interleaved
/// rounds after two warm ones, constant and variable, on `G16_BLS_ONLY` (default
/// js_8x8_d32), B in G2 on the device or, with `G16_BLS_TIMING_G2=cpu`, on the CPU pool
/// for both. A measurement, not a check; ignored by default. Take the bench lock first.
#[test]
#[ignore]
fn constant_work_timing_follows_the_key() {
    let reps: usize = std::env::var("G16_BLS_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let want = std::env::var("G16_BLS_ONLY").unwrap_or_else(|_| "js_8x8_d32".into());
    let Some((name, dir)) = artifacts("constant_work_timing_follows_the_key")
        .into_iter()
        .find(|(n, _)| *n == want)
    else {
        return;
    };
    let cpu_g2 = std::env::var("G16_BLS_TIMING_G2").is_ok_and(|v| v == "cpu");
    let cw = prover(cpu_g2);
    let var = with_cpu_g2(cpu_g2, || BlsWgpuProver::new().unwrap());
    let (pk, w) = load(&dir);
    let circuits = [
        ("constant", cw.prepare(pk).unwrap()),
        ("variable", var.prepare(load(&dir).0).unwrap()),
    ];
    let pats = patterns(w.to_vec());
    let mut times = vec![vec![Vec::new(); pats.len()]; circuits.len()];
    for round in 0..reps + 2 {
        for (pi, (_, w)) in pats.iter().enumerate() {
            for (ci, (_, c)) in circuits.iter().enumerate() {
                let start = std::time::Instant::now();
                c.h_and_msms(w, &mut StageTimings::default()).unwrap();
                if round >= 2 {
                    times[ci][pi].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
    }
    for (ci, (mode, _)) in circuits.iter().enumerate() {
        for (pi, (pattern, _)) in pats.iter().enumerate() {
            let t = &mut times[ci][pi];
            t.sort_by(f64::total_cmp);
            eprintln!(
                "{name} {mode} {pattern}: median {:.1} ms (min {:.1}, max {:.1})",
                t[t.len() / 2],
                t[0],
                t[t.len() - 1]
            );
        }
    }
}
