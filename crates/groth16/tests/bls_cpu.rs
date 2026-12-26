//! The tuned BLS12-381 CPU backend against the plain arkworks one and snarkjs 0.7.6 or 0.8.1.
//!
//! On every artifact under `bench/artifacts-bls12381`: the batched subgroup check accepts
//! the key; the deterministic trace (H chunk by chunk, all five MSM results, the proof
//! under the trace's fixed blinders) equals `ArkCpuBackend`'s row for row; a randomly
//! blinded proof verifies here and, with `SNARKJS` set to 0.7.6 or 0.8.1, in snarkjs. The same for
//! `CpuBackend::<Bls12_381>::constant_work`, whose trace equals the variable backend's.
//! `G16_BLS_ARTIFACTS` names another directory of artifacts.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use ark_std::rand::{rngs::StdRng, SeedableRng};
use ark_std::UniformRand;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::ark_cpu::ArkCpuBackend;
use snarkrs_groth16::{bls_cpu::check_key, cpu::CpuBackend};
use snarkrs_groth16::{json, prove, verify, Backend, StageTimings};

/// Every artifact under `G16_BLS_ARTIFACTS`, else the checkout's `bench/artifacts-bls12381`;
/// `examples/bls_bit_heavy.rs` makes a bit-heavy one.
fn artifacts(test: &str) -> Vec<(String, PathBuf)> {
    let root = std::env::var_os("G16_BLS_ARTIFACTS").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381"),
        PathBuf::from,
    );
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
        let fast = CpuBackend::<Bls12_381>::new().prepare(pk).unwrap();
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

/// A key loaded straight into the bases is the circuit of the same key loaded and then
/// prepared: the traces are equal under both kinds of work, on the real witness and on a
/// dense one, which reads the images the first left out.
#[test]
fn a_loaded_circuit_is_the_prepared_one() {
    for (name, dir) in artifacts("a_loaded_circuit_is_the_prepared_one") {
        for backend in [
            CpuBackend::<Bls12_381>::new(),
            CpuBackend::<Bls12_381>::constant_work(),
        ] {
            let (pk, w) = load(&dir);
            let loaded = backend.load(&dir.join("circuit.zkey")).unwrap();
            let prepared = backend.prepare(pk).unwrap();
            assert_eq!(loaded.n_vars(), prepared.n_vars());
            assert_eq!(loaded.n_public(), prepared.n_public());
            assert_eq!(loaded.key().vk, prepared.key().vk);
            let mut rng = StdRng::seed_from_u64(0x10ad);
            let mut dense: Vec<Fr> = w.iter().map(|_| Fr::rand(&mut rng)).collect();
            dense[0] = Fr::from(1u64);
            for w in [&w[..], &dense, &w] {
                let mut t = StageTimings::default();
                let a = prove::prove_trace(loaded.as_ref(), w, &mut t).unwrap();
                let b = prove::prove_trace(prepared.as_ref(), w, &mut t).unwrap();
                assert!(snarkrs_groth16::trace::diff(&a, &b).is_empty(), "{name}");
            }
        }
    }
}

/// The first byte of section `id`'s payload in a zkey, and the payload's length.
fn section(b: &[u8], id: u32) -> (usize, usize) {
    let u32_at = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let mut at = 12;
    for _ in 0..u32_at(8) {
        let len = u64::from_le_bytes(b[at + 4..at + 12].try_into().unwrap()) as usize;
        if u32_at(at) == id {
            return (at + 12, len);
        }
        at += 12 + len;
    }
    panic!("no section {id}");
}

/// Every key `ProvingKey::load` refuses is refused by the load into the bases, in the same
/// words: canonical limbs, the curve, whole sections of infinity, the header's points, the
/// IC's, gamma against delta, the counts and the coefficients.
#[test]
fn a_loaded_circuit_refuses_what_the_key_does() {
    type Edit = Box<dyn Fn(&mut Vec<u8>)>;
    type Other = fn(&mut Vec<u8>);
    const FQ: usize = 48;
    let q = {
        use snarkrs_field::{BigInteger, PrimeField};
        snarkrs_field::bls12_381::Fq::MODULUS.to_bytes_le()
    };
    let mut edits: Vec<(String, Edit)> = Vec::new();
    // Sections 5 to 9: a point off the curve, first and last, a limb set at the modulus, and
    // no finite point at all, which section 8 may be.
    for (id, size) in [
        (5, 2 * FQ),
        (6, 2 * FQ),
        (7, 4 * FQ),
        (8, 2 * FQ),
        (9, 2 * FQ),
    ] {
        edits.push((
            format!("section {id} last point off the curve"),
            Box::new(move |b| {
                let (at, len) = section(b, id);
                b[at + len - size + 1] ^= 1;
            }),
        ));
        let q = q.clone();
        edits.push((
            format!("section {id} at the modulus"),
            Box::new(move |b| {
                let (at, len) = section(b, id);
                b[at + len - FQ..at + len].copy_from_slice(&q);
                // And a later-checked section's point off the curve too.
                let (at, _) = section(b, 9);
                b[at + 1] ^= 1;
            }),
        ));
        if id != 8 {
            edits.push((
                format!("section {id} zeroed"),
                Box::new(move |b| {
                    let (at, len) = section(b, id);
                    b[at..at + len].fill(0);
                }),
            ));
        }
        edits.push((
            format!("section {id} missing"),
            Box::new(move |b| {
                let (at, _) = section(b, id);
                b[at - 12] = 99;
            }),
        ));
    }
    // The header's points, from byte 100 on: alpha1, beta1, beta2, gamma2, delta1, delta2.
    for (what, at, len) in [
        ("alpha1", 100, 96),
        ("beta1", 196, 96),
        ("beta2", 292, 192),
        ("gamma2", 484, 192),
        ("delta1", 676, 96),
        ("delta2", 772, 192),
    ] {
        edits.push((
            format!("{what} zeroed"),
            Box::new(move |b| {
                let s = section(b, 2).0;
                b[s + at..s + at + len].fill(0);
            }),
        ));
        edits.push((
            format!("{what} off the curve"),
            Box::new(move |b| {
                let s = section(b, 2).0;
                b[s + at] ^= 1;
            }),
        ));
    }
    let others: [(&str, Other); 7] = [
        ("gamma2 is delta2", |b| {
            let s = section(b, 2).0;
            b.copy_within(s + 484..s + 676, s + 772);
        }),
        ("n_vars", |b| {
            let s = section(b, 2).0;
            b[s + 88] ^= 1;
        }),
        ("n_public", |b| {
            let s = section(b, 2).0;
            b[s + 92..s + 96].fill(0xff);
        }),
        ("domain size", |b| {
            let s = section(b, 2).0;
            b[s + 96..s + 100].copy_from_slice(&(1u32 << 31).to_le_bytes());
        }),
        ("ic", |b| {
            let s = section(b, 3).0;
            b[s + 1] ^= 1;
        }),
        ("coefficient signal", |b| {
            let s = section(b, 4).0;
            b[s + 4 + 8..s + 4 + 12].fill(0xff);
        }),
        ("coefficient value", |b| {
            let s = section(b, 4).0;
            b[s + 4 + 12..s + 4 + 44].fill(0xff);
        }),
    ];
    for (what, edit) in others {
        edits.push((what.into(), Box::new(edit)));
    }
    let tmp = std::env::temp_dir().join(format!("snarkrs-bls-load-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = tmp.join("bad.zkey");
    for (name, dir) in artifacts("a_loaded_circuit_refuses_what_the_key_does") {
        let good = std::fs::read(dir.join("circuit.zkey")).unwrap();
        if good.len() > 10 << 20 {
            continue;
        }
        for (what, edit) in &edits {
            let mut bytes = good.clone();
            edit(&mut bytes);
            std::fs::write(&path, &bytes).unwrap();
            let key = ProvingKey::<Bls12_381>::load(&path).map(|_| ());
            let loaded = CpuBackend::<Bls12_381>::new().load(&path).map(|_| ());
            let (Err(want), Err(got)) = (key, loaded) else {
                panic!("{name}: {what} accepted");
            };
            assert_eq!(got.to_string(), want.to_string(), "{name}: {what}");
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Constant work changes what runs and not what comes out: the deterministic trace equals
/// the variable backend's on the real witness, and on witnesses of all zeros, all ones,
/// bits, one value repeated and dense values (wire 0 kept at one), whose H is not a
/// quotient but whose MSMs and proof are still comparable.
#[test]
fn constant_work_trace_equals_variable() {
    for (name, dir) in artifacts("constant_work_trace_equals_variable") {
        let (pk, w) = load(&dir);
        let constant = CpuBackend::<Bls12_381>::constant_work()
            .prepare(pk)
            .unwrap();
        let variable = CpuBackend::<Bls12_381>::new()
            .prepare(load(&dir).0)
            .unwrap();
        let mut rng = StdRng::seed_from_u64(0xc0);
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
            let a = prove::prove_trace(constant.as_ref(), &w, &mut t).unwrap();
            let b = prove::prove_trace(variable.as_ref(), &w, &mut t).unwrap();
            assert!(
                snarkrs_groth16::trace::diff(&a, &b).is_empty(),
                "{name} {pattern}"
            );
        }
        eprintln!("{name}: bls-cpu constant-work trace equals variable on six witnesses");
    }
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
fn proofs_verify_here_and_in_snarkjs() {
    let sj = snarkjs("proofs_verify_here_and_in_snarkjs");
    let tmp = std::env::temp_dir().join(format!("snarkrs-bls-cpu-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let mut rng = StdRng::seed_from_u64(0xb15c);
    for (name, dir) in artifacts("proofs_verify_here_and_in_snarkjs") {
        if !dir.join("vkey.json").is_file() {
            continue;
        }
        for constant_work in [false, true] {
            let (pk, w) = load(&dir);
            let (circuit, name) = match constant_work {
                // The one pass `groth16 prove` takes.
                false => (
                    CpuBackend::<Bls12_381>::new()
                        .load(&dir.join("circuit.zkey"))
                        .unwrap(),
                    name.clone(),
                ),
                true => (
                    CpuBackend::<Bls12_381>::constant_work()
                        .prepare(pk)
                        .unwrap(),
                    format!("{name}-constant"),
                ),
            };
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
                    "{name}: snarkjs rejects the proof: {out}{}",
                    String::from_utf8_lossy(&o.stderr)
                );
                eprintln!("{name}: snarkjs groth16 verify OK");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
