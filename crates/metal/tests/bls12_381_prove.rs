//! The BLS12-381 Metal prover against the BLS CPU backend, on every artifact under
//! `bench/artifacts-bls12381`: the deterministic trace (H chunk by chunk, all five MSM
//! results, the proof under the trace's fixed blinders) equals `CpuBackend<Bls12_381>`'s row for row,
//! the one-submission path (`h_and_msms`, H and L merged) gives the CPU's points, and a
//! proof under other blinders verifies. The same for `BlsMetalBackend::constant_work`, on
//! the real witness and five patterned ones.

#![cfg(target_os = "macos")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use ark_std::UniformRand;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{prove, verify, Backend, StageTimings};
use snarkrs_metal::bls12_381::BlsMetalBackend;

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

fn load(dir: &Path) -> (ProvingKey<Bls12_381>, Witness<Bls12_381>) {
    let pk = ProvingKey::<Bls12_381>::load_unchecked(&dir.join("circuit.zkey")).unwrap();
    let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns")).unwrap();
    (pk, w)
}

#[test]
fn trace_equals_bls_cpu() {
    let metal = BlsMetalBackend::new().unwrap();
    for (name, dir) in artifacts("trace_equals_bls_cpu") {
        let (pk, w) = load(&dir);
        let gpu = metal.prepare(pk).unwrap();
        let cpu = CpuBackend::<Bls12_381>::new()
            .prepare(load(&dir).0)
            .unwrap();
        let mut t = StageTimings::default();
        let a = prove::prove_trace(gpu.as_ref(), &w, &mut t).unwrap();
        let b = prove::prove_trace(cpu.as_ref(), &w, &mut t).unwrap();
        let d = snarkrs_groth16::trace::diff(&a, &b);
        assert_eq!(
            d,
            vec![(
                "shape.backend".to_string(),
                "bls-metal".to_string(),
                "bls-cpu".to_string()
            )],
            "{name}"
        );
        // The merged path: H and L as one MSM, the sum in `l_g1`.
        let mut t = StageTimings::default();
        let m = gpu.h_and_msms(&w, &mut t).unwrap();
        let c = cpu.h_and_msms(&w, &mut t).unwrap();
        assert_eq!(m.a_g1, c.a_g1, "{name}: a_g1");
        assert_eq!(m.b_g1, c.b_g1, "{name}: b_g1");
        assert_eq!(m.b_g2, c.b_g2, "{name}: b_g2");
        assert_eq!(m.l_g1 + m.h_g1, c.l_g1 + c.h_g1, "{name}: l_g1 + h_g1");
        eprintln!("{name}: bls-metal trace and merged MSMs equal bls-cpu's");
    }
}

#[test]
fn proofs_verify() {
    let metal = BlsMetalBackend::new().unwrap();
    for (name, dir) in artifacts("proofs_verify") {
        let (pk, w) = load(&dir);
        let circuit = metal.prepare(pk).unwrap();
        for k in 0..2u64 {
            let (r, s) = (Fr::from(0x5eed_0001 + k), Fr::from(0x5eed_1001 + 3 * k));
            let mut t = StageTimings::default();
            let start = std::time::Instant::now();
            let proof = prove::prove_with_blinders(circuit.as_ref(), &w, r, s, &mut t).unwrap();
            eprintln!("{name}: proved in {:?} ({t:?})", start.elapsed());
            verify::verify(&circuit.key().vk, &w[1..=circuit.n_public()], &proof).unwrap();
        }
    }
}

/// Constant work changes what runs and not what comes out: on every artifact, for the real
/// witness and witnesses of all zeros, all ones, bits, one value repeated and dense values
/// (wire 0 kept at one; only the first has H a quotient), the deterministic trace equals
/// the variable CPU backend's but for the name, and so does the merged path; on the real
/// witness proofs at two blinder pairs verify and equal the variable Metal backend's.
#[test]
fn constant_work_trace_equals_bls_cpu() {
    let metal = BlsMetalBackend::constant_work().unwrap();
    let variable = BlsMetalBackend::new().unwrap();
    for (name, dir) in artifacts("constant_work_trace_equals_bls_cpu") {
        let (pk, w) = load(&dir);
        let gpu = metal.prepare(pk).unwrap();
        let cpu = CpuBackend::<Bls12_381>::new()
            .prepare(load(&dir).0)
            .unwrap();
        let mut rng = ark_std::test_rng();
        let n = w.len();
        let v = Fr::rand(&mut rng);
        let patterns: Vec<(&str, Vec<Fr>)> = vec![
            ("witness", w.to_vec()),
            ("zeros", vec![Fr::from(0u64); n]),
            ("ones", vec![Fr::from(1u64); n]),
            ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
            ("one value", vec![v; n]),
            ("dense", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
        ];
        for (pattern, mut w) in patterns {
            w[0] = Fr::from(1u64);
            let mut t = StageTimings::default();
            let a = prove::prove_trace(gpu.as_ref(), &w, &mut t).unwrap();
            let b = prove::prove_trace(cpu.as_ref(), &w, &mut t).unwrap();
            let d = snarkrs_groth16::trace::diff(&a, &b);
            assert_eq!(
                d,
                vec![(
                    "shape.backend".to_string(),
                    "bls-metal".to_string(),
                    "bls-cpu".to_string()
                )],
                "{name} {pattern}"
            );
            let m = gpu.h_and_msms(&w, &mut t).unwrap();
            let c = cpu.h_and_msms(&w, &mut t).unwrap();
            assert_eq!(
                (m.a_g1, m.b_g1, m.b_g2, m.l_g1 + m.h_g1),
                (c.a_g1, c.b_g1, c.b_g2, c.l_g1 + c.h_g1),
                "{name} {pattern}: merged"
            );
        }
        let var = variable.prepare(load(&dir).0).unwrap();
        for k in 0..2u64 {
            let (r, s) = (Fr::from(0x5eed_0001 + k), Fr::from(0x5eed_1001 + 3 * k));
            let mut t = StageTimings::default();
            let start = std::time::Instant::now();
            let proof = prove::prove_with_blinders(gpu.as_ref(), &w, r, s, &mut t).unwrap();
            eprintln!(
                "{name}: constant work proved in {:?} ({t:?})",
                start.elapsed()
            );
            verify::verify(&gpu.key().vk, &w[1..=gpu.n_public()], &proof).unwrap();
            let want = prove::prove_with_blinders(var.as_ref(), &w, r, s, &mut t).unwrap();
            assert_eq!(
                (proof.a, proof.b, proof.c),
                (want.a, want.b, want.c),
                "{name}"
            );
        }
        eprintln!("{name}: bls-metal constant-work trace equals bls-cpu on six witnesses");
    }
}
