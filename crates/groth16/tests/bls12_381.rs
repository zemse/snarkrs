//! BLS12-381 end to end on the plain arkworks backend, with snarkjs 0.7.6 or 0.8.1 as the oracle.
//!
//! Fixtures are `bench/artifacts-bls12381` from `bench/scripts/gen-artifacts-bls12381.sh`:
//! each has snarkjs' key, witness, reference proof and verifying key, and the small ones
//! also `h_expected.json` and `msm_expected.json` from the ffjavascript replays in
//! `bench/scripts/oracle`. The snarkjs half needs `SNARKJS` pointing at 0.7.6 or 0.8.1 and skips
//! otherwise, as `snarkrs-formats`' export tests do.
//!
//! The BN254 half checks the same generic backend against the tuned CPU backend: proved
//! with the trace's fixed blinders, the two must agree on every row.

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
use snarkrs_field::{AffineRepr, Bn254, CurveGroup, PrimeField};
use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::ark_cpu::ArkCpuBackend;
use snarkrs_groth16::{json, prove, verify, Backend, PreparedCircuit, StageTimings};

fn artifacts(test: &str, files: &[&str]) -> Vec<(String, PathBuf)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381");
    let mut out: Vec<(String, PathBuf)> = std::fs::read_dir(&root)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|d| d.is_dir() && d.join("circuit.zkey").is_file())
                .filter(|d| files.iter().all(|f| d.join(f).is_file()))
                .map(|d| (d.file_name().unwrap().to_string_lossy().into_owned(), d))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    if out.is_empty() {
        resources::skip(format_args!(
            "{test}: no artifacts with {files:?} under {}",
            root.display()
        ));
    }
    out
}

fn prepared(dir: &Path) -> (Box<dyn PreparedCircuit<Bls12_381>>, Witness<Bls12_381>) {
    let pk = ProvingKey::<Bls12_381>::load(&dir.join("circuit.zkey")).unwrap();
    let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns")).unwrap();
    (ArkCpuBackend::new().prepare(pk).unwrap(), w)
}

fn public(dir: &Path) -> Vec<Fr> {
    json::public_from_str(&std::fs::read_to_string(dir.join("public.json")).unwrap()).unwrap()
}

fn decimal(s: &serde_json::Value) -> Fr {
    let n: num_bigint::BigUint = s.as_str().unwrap().parse().unwrap();
    snarkrs_field::biguint::from_biguint(&n)
}

/// snarkjs 0.7.6 or 0.8.1 as `SNARKJS` names it, or a skip.
fn snarkjs(test: &str) -> Option<Command> {
    match resources::snarkjs().arg("--version").output() {
        Ok(o) if resources::snarkjs_version(&o.stdout).is_some() => Some(resources::snarkjs()),
        _ => {
            resources::skip(format_args!(
                "{test}: set SNARKJS to snarkjs 0.7.6 or 0.8.1"
            ));
            None
        }
    }
}

/// Stages 0-4 against ffjavascript's replay of snarkjs' prover, element by element. This
/// is the test that sees a wrong root of unity: with ark-bls12-381's own root every
/// element differs.
#[test]
fn h_matches_snarkjs_element_by_element() {
    for (name, dir) in artifacts("h_matches_snarkjs", &["h_expected.json"]) {
        let (circuit, w) = prepared(&dir);
        let h = circuit.compute_h(&w, &mut StageTimings::default()).unwrap();
        let h = h.to_host().unwrap();
        let want: Vec<serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("h_expected.json")).unwrap())
                .unwrap();
        assert_eq!(h.len(), want.len(), "{name}: H length");
        for (i, (g, e)) in h.iter().zip(&want).enumerate() {
            assert_eq!(*g, decimal(e), "{name}: H[{i}]");
        }
        eprintln!("{name}: H matches snarkjs at all {} indices", h.len());
    }
}

/// Stages 5-9 against ffjavascript's multiexps over the same scalars.
#[test]
fn msms_match_snarkjs() {
    for (name, dir) in artifacts("msms_match_snarkjs", &["msm_expected.json"]) {
        let (circuit, w) = prepared(&dir);
        let mut t = StageTimings::default();
        let h = circuit.compute_h(&w, &mut t).unwrap();
        let m = circuit.msms(&w, &h, &mut t).unwrap();
        let e: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("msm_expected.json")).unwrap())
                .unwrap();
        let g1 = |p: snarkrs_field::bls12_381::G1Projective| {
            let p = p.into_affine();
            match p.xy() {
                Some((x, y)) => vec![x.into_bigint().to_string(), y.into_bigint().to_string()],
                None => vec!["0".into(), "1".into()],
            }
        };
        let theirs = |k: &str| -> Vec<String> {
            e[k].as_array().unwrap()[..2]
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(g1(m.a_g1), theirs("a_g1"), "{name}: A");
        assert_eq!(g1(m.b_g1), theirs("b_g1"), "{name}: B1");
        assert_eq!(g1(m.l_g1), theirs("l_g1"), "{name}: L");
        assert_eq!(g1(m.h_g1), theirs("h_g1"), "{name}: H");
        let b2 = m.b_g2.into_affine();
        let (x, y) = b2.xy().unwrap();
        let ours = [
            [x.c0, x.c1].map(|c| c.into_bigint().to_string()),
            [y.c0, y.c1].map(|c| c.into_bigint().to_string()),
        ];
        for (k, coord) in ours.iter().enumerate() {
            let t: Vec<String> = e["b_g2"][k]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            assert_eq!(coord.to_vec(), t, "{name}: B2 coordinate {k}");
        }
        eprintln!("{name}: the five MSMs match snarkjs");
    }
}

/// A proof of every artifact verifies here against snarkjs' `vkey.json`, and snarkjs
/// verifies it; snarkjs' own reference proof verifies here; a wrong public input does not.
#[test]
fn proofs_verify_both_ways() {
    let mut sj = snarkjs("proofs_verify_both_ways");
    let tmp = std::env::temp_dir().join(format!("snarkrs-bls-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut rng = StdRng::seed_from_u64(0xb15);
    for (name, dir) in artifacts(
        "proofs_verify_both_ways",
        &["circuit.wtns", "vkey.json", "public.json", "proof.json"],
    ) {
        let (circuit, w) = prepared(&dir);
        let vk = VerifyingKey::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
        let mut t = StageTimings::default();
        let start = std::time::Instant::now();
        let proof = prove::prove(circuit.as_ref(), &w, &mut rng, &mut t).unwrap();
        eprintln!("{name}: proved in {:?} ({t:?})", start.elapsed());

        let pubs = public(&dir);
        assert_eq!(
            pubs,
            w[1..=circuit.n_public()].to_vec(),
            "{name}: public.json"
        );
        verify::verify(&vk, &pubs, &proof).unwrap();
        let mut bent = pubs.clone();
        if let Some(x) = bent.first_mut() {
            *x += Fr::from(1u64);
            assert!(
                verify::verify(&vk, &bent, &proof).is_err(),
                "{name}: bent input"
            );
        }

        let theirs =
            json::proof_from_str(&std::fs::read_to_string(dir.join("proof.json")).unwrap())
                .unwrap();
        verify::verify(&vk, &pubs, &theirs).unwrap();

        if let Some(sj) = sj.as_mut() {
            let (p, q) = (
                tmp.join(format!("{name}.proof.json")),
                tmp.join(format!("{name}.public.json")),
            );
            std::fs::write(&p, json::proof_to_string(&proof)).unwrap();
            std::fs::write(&q, json::public_to_string(&pubs)).unwrap();
            let o = Command::new(sj.get_program())
                .args(sj.get_args())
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

/// The proof and public files name the curve as snarkjs writes it.
#[test]
fn proof_json_names_bls12381() {
    for (_, dir) in artifacts("proof_json_names_bls12381", &["proof.json"]) {
        let text = std::fs::read_to_string(dir.join("proof.json")).unwrap();
        let proof = json::proof_from_str::<Bls12_381>(&text).unwrap();
        let ours = json::proof_to_string(&proof);
        assert!(ours.contains("\"curve\": \"bls12381\""), "{ours}");
        assert!(
            json::proof_from_str::<snarkrs_field::Bn254>(&text).is_err(),
            "read as BN254"
        );
        assert_eq!(json::proof_from_str::<Bls12_381>(&ours).unwrap(), proof);
    }
}

/// The generic backend at `C = Bn254` against the tuned CPU backend, on every BN254
/// artifact small enough to prove quickly with plain arkworks: same trace, row for row.
#[test]
fn ark_cpu_on_bn254_is_the_cpu_backend() {
    use snarkrs_groth16::cpu::CpuBackend;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts");
    let mut found = 0;
    for name in ["tiny_mul", "js_1x1_d8", "js_2x2_d16"] {
        let dir = root.join(name);
        if !dir.join("circuit.zkey").is_file() || !dir.join("circuit.wtns").is_file() {
            continue;
        }
        found += 1;
        let pk = || {
            snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load(&dir.join("circuit.zkey"))
                .unwrap()
        };
        let w =
            snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&dir.join("circuit.wtns"))
                .unwrap()
                .0;
        let fast = CpuBackend::<Bn254>::new().prepare(pk()).unwrap();
        let ark = ArkCpuBackend::new().prepare(pk()).unwrap();
        let mut t = StageTimings::default();
        let a = prove::prove_trace(fast.as_ref(), &w, &mut t).unwrap();
        let b = prove::prove_trace(ark.as_ref(), &w, &mut t).unwrap();
        let d = snarkrs_groth16::trace::diff(&a, &b);
        // the backend name is the one row that must differ
        assert_eq!(
            d,
            vec![(
                "shape.backend".to_string(),
                "cpu".to_string(),
                "ark-cpu".to_string()
            )],
            "{name}"
        );
        eprintln!("{name}: ark-cpu trace equals cpu's");
    }
    if found == 0 {
        resources::skip("ark_cpu_on_bn254_is_the_cpu_backend: no BN254 artifacts");
    }
}
