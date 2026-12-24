//! The BLS12-381 WebGPU prover against the tuned CPU backend, on every artifact under
//! `bench/artifacts-bls12381`.
//!
//! The deterministic trace (H, the five MSM results, the proof at the trace's blinders)
//! must equal `CpuBackend<Bls12_381>`'s row for row, B in G2 both on the CPU pool and on the
//! device; the merged `h_and_msms` path must give the same proof as `compute_h` then
//! `msms`; a randomly blinded proof must verify, and with `SNARKJS` set to snarkjs 0.7.6 or 0.8.1,
//! verify there too.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{json, prove, verify, Backend, StageTimings};
use snarkrs_wgpu::bls12_381::BlsWgpuProver;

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
    let p = with_cpu_g2(cpu_g2, || BlsWgpuProver::new().unwrap());
    assert_eq!(p.g2_on_device(), !cpu_g2);
    p
}

fn trace_matches(cpu_g2: bool) {
    let gpu = prover(cpu_g2);
    for (name, dir) in artifacts("trace_equals_bls_cpu") {
        let (pk, w) = load(&dir);
        let wg = gpu.prepare(pk).unwrap();
        let cpu = CpuBackend::<Bls12_381>::new()
            .prepare(load(&dir).0)
            .unwrap();
        let mut t = StageTimings::default();
        let a = prove::prove_trace(wg.as_ref(), &w, &mut t).unwrap();
        let b = prove::prove_trace(cpu.as_ref(), &w, &mut t).unwrap();
        let d = snarkrs_groth16::trace::diff(&a, &b);
        assert_eq!(
            d,
            vec![(
                "shape.backend".to_string(),
                "bls-wgpu".to_string(),
                "bls-cpu".to_string()
            )],
            "{name} (B in G2 on the {})",
            if cpu_g2 { "CPU" } else { "device" }
        );
        // The merged path: H and L as one MSM.
        let (r, s) = snarkrs_groth16::trace::blinders::<Fr>();
        let p1 = prove::prove_with_blinders(wg.as_ref(), &w, r, s, &mut t).unwrap();
        let p2 = prove::prove_with_blinders(cpu.as_ref(), &w, r, s, &mut t).unwrap();
        assert_eq!(p1, p2, "{name}: merged path");
        eprintln!(
            "{name}: bls-wgpu trace and merged proof equal bls-cpu's (B in G2 on the {})",
            if cpu_g2 { "CPU" } else { "device" }
        );
    }
}

#[test]
fn trace_equals_bls_cpu_with_b_g2_on_the_cpu() {
    trace_matches(true);
}

/// B in G2 split, 40% of it (the tail) on the device and the rest on the CPU pool.
#[test]
fn trace_equals_bls_cpu_with_b_g2_split() {
    // SAFETY: as in `prover`; read per proof by the backend and nowhere else.
    unsafe { std::env::set_var("G16_BLS_G2_SHARE", "400") };
    trace_matches(true);
    unsafe { std::env::remove_var("G16_BLS_G2_SHARE") };
}

#[test]
fn trace_equals_bls_cpu_with_b_g2_on_the_device() {
    trace_matches(false);
}

/// Every MSM piece cut into submissions of at most 0.3 M additions, as a browser cuts them
/// at its own budget, B in G2 on the device.
#[test]
fn trace_equals_bls_cpu_with_pieces_cut() {
    // SAFETY: as in `prover`; read per proof by the backend and nowhere else, and a cut
    // changes no result, so a test running beside this one is unaffected.
    unsafe { std::env::set_var("G16_BLS_SUBMIT", "0.3") };
    trace_matches(false);
    unsafe { std::env::remove_var("G16_BLS_SUBMIT") };
}

/// snarkjs 0.7.6 or 0.8.1 as `SNARKJS` names it, or a skip.
/// The witness MSMs over the witness grouped by value, and not, whatever the planner's
/// costs say of each artifact, B in G2 on the device and beside the CPU pool; the grouped
/// run cut into submissions too.
#[test]
fn trace_equals_bls_cpu_grouped_and_not() {
    // SAFETY: as in `prover`; read per proof by the backend and nowhere else, and the
    // grouping changes no result, so a test running beside this one is unaffected.
    for group in ["1", "0"] {
        unsafe { std::env::set_var("G16_BLS_WGPU_GROUP", group) };
        trace_matches(false);
        trace_matches(true);
    }
    unsafe { std::env::set_var("G16_BLS_WGPU_GROUP", "1") };
    unsafe { std::env::set_var("G16_BLS_SUBMIT", "0.3") };
    trace_matches(false);
    unsafe { std::env::remove_var("G16_BLS_SUBMIT") };
    unsafe { std::env::remove_var("G16_BLS_WGPU_GROUP") };
}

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
fn proofs_verify_here_and_in_snarkjs() {
    let sj = snarkjs("proofs_verify_here_and_in_snarkjs");
    let tmp = std::env::temp_dir().join(format!("snarkrs-bls-wgpu-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut rng = StdRng::seed_from_u64(0x0b15_c9b0);
    let gpu = BlsWgpuProver::new().unwrap();
    for (name, dir) in artifacts("proofs_verify_here_and_in_snarkjs") {
        if !dir.join("vkey.json").is_file() {
            continue;
        }
        let (pk, w) = load(&dir);
        let circuit = gpu.prepare(pk).unwrap();
        let vk = VerifyingKey::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
        let mut t = StageTimings::default();
        let start = std::time::Instant::now();
        let proof = prove::prove(circuit.as_ref(), &w, &mut rng, &mut t).unwrap();
        eprintln!("{name}: proved in {:?} ({t:?})", start.elapsed());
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
                "{name}: snarkjs rejected the proof: {out}"
            );
            eprintln!("{name}: snarkjs verifies the bls-wgpu proof");
        }
    }
}

/// A prepared circuit is safe to prove with from several threads at once.
#[test]
fn concurrent_proofs_on_one_circuit_agree() {
    let gpu = BlsWgpuProver::new().unwrap();
    let Some((name, dir)) = artifacts("concurrent_proofs_on_one_circuit_agree")
        .into_iter()
        .find(|(n, _)| n == "js_2x2_d16")
    else {
        return;
    };
    let (pk, w) = load(&dir);
    let circuit = gpu.prepare(pk).unwrap();
    let (r, s) = snarkrs_groth16::trace::blinders::<Fr>();
    let want = prove::prove_with_blinders(circuit.as_ref(), &w, r, s, &mut StageTimings::default())
        .unwrap();
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                for _ in 0..3 {
                    let mut t = StageTimings::default();
                    let got =
                        prove::prove_with_blinders(circuit.as_ref(), &w, r, s, &mut t).unwrap();
                    assert_eq!(got, want, "{name}");
                }
            });
        }
    });
}

/// `G16_BLS_REPEAT` rounds of `msms` on one artifact (`G16_BLS_ONLY`, default
/// js_16x16_d32) against the CPU's, reporting every mismatching output. A hunt for
/// run-to-run differences; ignored by default.
#[test]
#[ignore]
fn repeated_msms_agree_with_the_cpu() {
    let rounds: usize = std::env::var("G16_BLS_REPEAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let want_name = std::env::var("G16_BLS_ONLY").unwrap_or_else(|_| "js_16x16_d32".into());
    let gpu = BlsWgpuProver::new().unwrap();
    let Some((name, dir)) = artifacts("repeated_msms_agree_with_the_cpu")
        .into_iter()
        .find(|(n, _)| *n == want_name)
    else {
        return;
    };
    let (pk, w) = load(&dir);
    let wg = gpu.prepare(pk).unwrap();
    let cpu = CpuBackend::<Bls12_381>::new()
        .prepare(load(&dir).0)
        .unwrap();
    let mut t = StageTimings::default();
    let h = cpu.compute_h(&w, &mut t).unwrap();
    let want = cpu.msms(&w, &h, &mut t).unwrap();
    let mut bad = 0;
    for round in 0..rounds {
        let hg = wg.compute_h(&w, &mut t).unwrap();
        let got = wg.msms(&w, &hg, &mut t).unwrap();
        let rows = [
            ("a", got.a_g1 == want.a_g1),
            ("b1", got.b_g1 == want.b_g1),
            ("b2", got.b_g2 == want.b_g2),
            ("l", got.l_g1 == want.l_g1),
            ("h", got.h_g1 == want.h_g1),
        ];
        let wrong: Vec<_> = rows.iter().filter(|r| !r.1).map(|r| r.0).collect();
        if !wrong.is_empty() {
            bad += 1;
            eprintln!("{name} round {round}: wrong {wrong:?}");
        }
    }
    assert_eq!(bad, 0, "{name}: {bad} of {rounds} rounds wrong");
}

/// The browser's `bls_selftest`, natively: the emitted field and point code on this device
/// against the CPU oracle, through the backend's own async runner.
#[test]
fn the_device_selftest_passes() {
    let gpu = BlsWgpuProver::new().unwrap();
    let o = snarkrs_wgpu::bls12_381::gen::options();
    let r =
        pollster::block_on(snarkrs_wgpu::bls12_381::selftest::run(gpu.device(), &o, 64)).unwrap();
    eprintln!("{}", r.to_json());
    assert!(r.ok(), "{}", r.to_json());
    assert!(r.elements > 5_000, "{} elements", r.elements);
}
