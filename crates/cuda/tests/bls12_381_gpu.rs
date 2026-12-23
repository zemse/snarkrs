//! The BLS12-381 CUDA prover against the BLS CPU backend, on every artifact under
//! `G16_BLS_ARTIFACTS` (default `bench/artifacts-bls12381`): the deterministic trace (H chunk
//! by chunk, all five MSM results, the proof under the trace's fixed blinders) equals
//! `CpuBackend<Bls12_381>`'s row for row with B in G2 on the CPU, on the GPU and split, over plain
//! and grouped witness plans; the one-launch path (`h_and_msms`, H and L merged) gives the
//! CPU's points while the split steers; proofs under other blinders verify; and proofs from
//! several threads on one circuit agree. The same for `BlsCudaBackend::constant_work`, on the
//! real witness and five patterned ones.
//!
//! Needs an NVIDIA device; skips without one unless `G16_REQUIRE_TESTS=1`.

#![cfg(feature = "cuda")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use ark_std::UniformRand;
use snarkrs_cuda::bls12_381::BlsCudaBackend;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{prove, verify, Backend, PreparedCircuit, StageTimings};

fn root() -> PathBuf {
    std::env::var_os("G16_BLS_ARTIFACTS").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381"),
        PathBuf::from,
    )
}

fn artifacts(test: &str) -> Vec<(String, PathBuf)> {
    let root = root();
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

fn backend(test: &str) -> Option<BlsCudaBackend> {
    match BlsCudaBackend::new() {
        Ok(b) => Some(b),
        Err(e) => {
            resources::skip(format_args!("{test}: no usable CUDA device: {e}"));
            None
        }
    }
}

#[test]
fn trace_equals_bls_cpu() {
    let Some(cuda) = backend("trace_equals_bls_cpu") else {
        return;
    };
    for (name, dir) in artifacts("trace_equals_bls_cpu") {
        let w = load(&dir).1;
        let cpu = CpuBackend::<Bls12_381>::new()
            .prepare(load(&dir).0)
            .unwrap();
        let mut t = StageTimings::default();
        let want = prove::prove_trace(cpu.as_ref(), &w, &mut t).unwrap();
        let gpu = cuda.prepare_circuit(load(&dir).0).unwrap();
        for grouped in [None, Some(false), Some(true)] {
            for share in [0, 333, 1000] {
                gpu.pin_grouping(grouped);
                gpu.pin_g2_share(Some(share));
                let got = prove::prove_trace(&gpu, &w, &mut t).unwrap();
                let d = snarkrs_groth16::trace::diff(&got, &want);
                assert_eq!(
                    d,
                    vec![(
                        "shape.backend".to_string(),
                        "bls-cuda".to_string(),
                        "bls-cpu".to_string()
                    )],
                    "{name}: grouped {grouped:?}, G2 share {share}"
                );
            }
        }
        // The merged path, the split steering from its start between proofs.
        gpu.pin_grouping(None);
        gpu.pin_g2_share(None);
        let c = cpu.h_and_msms(&w, &mut t).unwrap();
        for _ in 0..4 {
            let m = gpu.h_and_msms(&w, &mut t).unwrap();
            assert_eq!(m.a_g1, c.a_g1, "{name}: a_g1");
            assert_eq!(m.b_g1, c.b_g1, "{name}: b_g1");
            assert_eq!(m.b_g2, c.b_g2, "{name}: b_g2 at share {}", gpu.g2_share());
            assert_eq!(m.l_g1 + m.h_g1, c.l_g1 + c.h_g1, "{name}: l_g1 + h_g1");
        }
        eprintln!(
            "{name}: bls-cuda traces equal bls-cpu's (3 plans x 3 shares), merged path too \
             (share now {})",
            gpu.g2_share()
        );
    }
}

#[test]
fn proofs_verify() {
    let Some(cuda) = backend("proofs_verify") else {
        return;
    };
    for (name, dir) in artifacts("proofs_verify") {
        let (pk, w) = load(&dir);
        let circuit = cuda.prepare(pk).unwrap();
        for k in 0..2u64 {
            let (r, s) = (Fr::from(0x5eed_0001 + k), Fr::from(0x5eed_1001 + 3 * k));
            let mut t = StageTimings::default();
            let start = std::time::Instant::now();
            let proof = prove::prove_with_blinders(circuit.as_ref(), &w, r, s, &mut t).unwrap();
            eprintln!("{name}: proved in {:?}", start.elapsed());
            verify::verify(&circuit.key().vk, &w[1..=circuit.n_public()], &proof).unwrap();
        }
    }
}

#[test]
fn one_circuit_proves_from_several_threads() {
    let Some(cuda) = backend("one_circuit_proves_from_several_threads") else {
        return;
    };
    let Some((_, dir)) = artifacts("one_circuit_proves_from_several_threads")
        .into_iter()
        .find(|(n, _)| n == "js_2x2_d16")
    else {
        return;
    };
    let (pk, w) = load(&dir);
    let circuit = cuda.prepare_circuit(pk).unwrap();
    let want = circuit
        .h_and_msms(&w, &mut StageTimings::default())
        .unwrap();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..3)
            .map(|_| {
                s.spawn(|| {
                    (0..2)
                        .map(|_| {
                            circuit
                                .h_and_msms(&w, &mut StageTimings::default())
                                .unwrap()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in hs {
            for got in h.join().unwrap() {
                assert_eq!(got, want);
            }
        }
    });
}

/// Constant work changes what runs and not what comes out: on every artifact, for the real
/// witness and witnesses of all zeros, all ones, bits, one value repeated and dense values
/// (wire 0 kept at one; only the first has H a quotient), the deterministic trace equals
/// the variable CPU backend's but for the name with B in G2 on the CPU, on the GPU and
/// split, and so does the merged path; on the real witness proofs at two blinder pairs
/// verify and equal the variable CUDA backend's.
#[test]
fn constant_work_trace_equals_bls_cpu() {
    let Some(variable) = backend("constant_work_trace_equals_bls_cpu") else {
        return;
    };
    let cuda = BlsCudaBackend::constant_work().unwrap();
    for (name, dir) in artifacts("constant_work_trace_equals_bls_cpu") {
        let (pk, w) = load(&dir);
        let gpu = cuda.prepare_circuit(pk).unwrap();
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
            let b = prove::prove_trace(cpu.as_ref(), &w, &mut t).unwrap();
            for share in [0, 333, 1000] {
                gpu.pin_g2_share(Some(share));
                let a = prove::prove_trace(&gpu, &w, &mut t).unwrap();
                let d = snarkrs_groth16::trace::diff(&a, &b);
                assert_eq!(
                    d,
                    vec![(
                        "shape.backend".to_string(),
                        "bls-cuda".to_string(),
                        "bls-cpu".to_string()
                    )],
                    "{name} {pattern}: G2 share {share}"
                );
            }
            // The share is not steered under constant work, so it stays where it was put.
            gpu.pin_g2_share(Some(500));
            gpu.pin_g2_share(None);
            let m = gpu.h_and_msms(&w, &mut t).unwrap();
            let c = cpu.h_and_msms(&w, &mut t).unwrap();
            assert_eq!(
                (m.a_g1, m.b_g1, m.b_g2, m.l_g1 + m.h_g1),
                (c.a_g1, c.b_g1, c.b_g2, c.l_g1 + c.h_g1),
                "{name} {pattern}: merged"
            );
            assert_eq!(gpu.g2_share(), 500, "{name} {pattern}: steered");
        }
        let var = variable.prepare(load(&dir).0).unwrap();
        for k in 0..2u64 {
            let (r, s) = (Fr::from(0x5eed_0001 + k), Fr::from(0x5eed_1001 + 3 * k));
            let mut t = StageTimings::default();
            let start = std::time::Instant::now();
            let proof = prove::prove_with_blinders(&gpu, &w, r, s, &mut t).unwrap();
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
        eprintln!("{name}: bls-cuda constant-work trace equals bls-cpu on six witnesses");
    }
}
