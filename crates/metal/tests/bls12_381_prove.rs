//! The BLS12-381 Metal prover against the BLS CPU backend, on every artifact under
//! `bench/artifacts-bls12381`: the deterministic trace (H chunk by chunk, all five MSM
//! results, the proof under the trace's fixed blinders) equals `BlsCpuBackend`'s row for row,
//! the one-submission path (`h_and_msms`, H and L merged) gives the CPU's points, and a
//! proof under other blinders verifies.

#![cfg(target_os = "macos")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use snarkrs_field::bls12_381::Fr;
use snarkrs_formats::bls12_381::{ProvingKey, Witness};
use snarkrs_groth16::bls_cpu::BlsCpuBackend;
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

fn load(dir: &Path) -> (ProvingKey, Vec<Fr>) {
    let pk = ProvingKey::load_unchecked(&dir.join("circuit.zkey")).unwrap();
    let w = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
    (pk, w)
}

#[test]
fn trace_equals_bls_cpu() {
    let metal = BlsMetalBackend::new().unwrap();
    for (name, dir) in artifacts("trace_equals_bls_cpu") {
        let (pk, w) = load(&dir);
        let gpu = metal.prepare(pk).unwrap();
        let cpu = BlsCpuBackend::new().prepare(load(&dir).0).unwrap();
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
