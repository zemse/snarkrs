//! The tuned BLS12-381 CPU backend against the plain arkworks one and snarkjs 0.7.6.
//!
//! On every artifact under `bench/artifacts-bls12381`: the batched subgroup check accepts
//! the key; the deterministic trace (H chunk by chunk, all five MSM results, the proof
//! under the trace's fixed blinders) equals `ArkCpuBackend`'s row for row; a randomly
//! blinded proof verifies here and, with `SNARKJS` set to 0.7.6, in snarkjs.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::Command;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::bls12_381::{ProvingKey, VerifyingKey, Witness};
use snarkrs_groth16::ark_cpu::ArkCpuBackend;
use snarkrs_groth16::bls_cpu::{check_key, BlsCpuBackend};
use snarkrs_groth16::{json, prove, verify, Backend, StageTimings};

fn artifacts(test: &str) -> Vec<(String, PathBuf)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381");
    let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(&root)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|d| d.join("circuit.zkey").is_file() && d.join("circuit.wtns").is_file())
                .map(|d| (d.file_name().unwrap().to_string_lossy().into_owned(), d))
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

fn load(dir: &Path) -> (ProvingKey, Vec<Fr>) {
    let pk = ProvingKey::load_unchecked(&dir.join("circuit.zkey")).unwrap();
    let w = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
    (pk, w)
}

#[test]
fn keys_pass_the_batched_subgroup_check() {
    let mut rng = StdRng::seed_from_u64(0x5eed);
    for (name, dir) in artifacts("keys_pass_the_batched_subgroup_check") {
        let (pk, _) = load(&dir);
        let t = std::time::Instant::now();
        check_key(&pk, &mut rng).unwrap();
        eprintln!(
            "{name}: every query point in the subgroup ({:?})",
            t.elapsed()
        );
    }
}

#[test]
fn trace_equals_ark_cpu() {
    for (name, dir) in artifacts("trace_equals_ark_cpu") {
        let (pk, w) = load(&dir);
        let fast = BlsCpuBackend::new().prepare(pk).unwrap();
        let ark = ArkCpuBackend::<Bls12_381>::new()
            .prepare(load(&dir).0)
            .unwrap();
        let mut t = StageTimings::default();
        let a = prove::prove_trace(fast.as_ref(), &w, &mut t).unwrap();
        let b = prove::prove_trace(ark.as_ref(), &w, &mut t).unwrap();
        let d = snarkrs_groth16::trace::diff(&a, &b);
        assert_eq!(
            d,
            vec![(
                "shape.backend".to_string(),
                "bls-cpu".to_string(),
                "ark-cpu".to_string()
            )],
            "{name}"
        );
        eprintln!("{name}: bls-cpu trace equals ark-cpu's");
    }
}

/// snarkjs 0.7.6 as `SNARKJS` names it, or a skip.
fn snarkjs(test: &str) -> Option<String> {
    let p = std::env::var("SNARKJS").unwrap_or_else(|_| "snarkjs".into());
    match Command::new(&p).arg("--version").output() {
        Ok(o) if String::from_utf8_lossy(&o.stdout).starts_with("snarkjs@0.7.6") => Some(p),
        _ => {
            resources::skip(format_args!("{test}: set SNARKJS to snarkjs 0.7.6"));
            None
        }
    }
}

#[test]
fn proofs_verify_here_and_in_snarkjs() {
    let sj = snarkjs("proofs_verify_here_and_in_snarkjs");
    let tmp = std::env::temp_dir().join(format!("snarkrs-bls-cpu-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut rng = StdRng::seed_from_u64(0xb15c);
    for (name, dir) in artifacts("proofs_verify_here_and_in_snarkjs") {
        if !dir.join("vkey.json").is_file() {
            continue;
        }
        let (pk, w) = load(&dir);
        let circuit = BlsCpuBackend::new().prepare(pk).unwrap();
        let vk = VerifyingKey::from_json(&dir.join("vkey.json")).unwrap();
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
            let o = Command::new(sj)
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
                "{name}: snarkjs rejects the proof: {out}{}",
                String::from_utf8_lossy(&o.stderr)
            );
            eprintln!("{name}: snarkjs groth16 verify OK");
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
