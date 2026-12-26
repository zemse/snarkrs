//! BLS12-381 keys and witnesses, read against what snarkjs 0.7.6 wrote for the same files.
//!
//! The fixtures are `bench/artifacts-bls12381`, built by
//! `bench/scripts/gen-artifacts-bls12381.sh`, which also leaves snarkjs' own `zkey export
//! json` and `wtns export json` of the small ones beside them. Every test skips when they
//! are absent, and fails under `G16_REQUIRE_TESTS=1`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use snarkrs_field::bls12_381::{Bls12_381, Fq, Fr};
use snarkrs_field::{AffineRepr, CurveId, PrimeField};
use snarkrs_formats::export_json::{
    wtns_export_json, zkey_export_json, zkey_export_verificationkey,
};
use snarkrs_formats::probe;
use snarkrs_formats::{wtns::Witness, FormatError, ProvingKey, VerifyingKey};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381")
}

/// The artifacts holding every one of `files`, or a skip and none.
fn artifacts(test: &str, files: &[&str]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root())
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|d| d.is_dir() && d.join("circuit.zkey").is_file())
                .collect()
        })
        .unwrap_or_default();
    dirs.sort();
    dirs.retain(|d| files.iter().all(|f| d.join(f).is_file()));
    if dirs.is_empty() {
        resources::skip(format_args!(
            "{test}: no artifacts with {files:?} under {}",
            root().display()
        ));
    }
    dirs
}

fn json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn dec<F: PrimeField>(x: F) -> String {
    x.into_bigint().to_string()
}

#[test]
fn zkey_export_json_matches_snarkjs() {
    for dir in artifacts("zkey_export_json_matches_snarkjs", &["zkey.json"]) {
        let mut ours = Vec::new();
        zkey_export_json(&dir.join("circuit.zkey"), &mut ours).unwrap();
        assert!(
            ours == std::fs::read(dir.join("zkey.json")).unwrap(),
            "{}: zkey export json differs from snarkjs'",
            dir.display()
        );
    }
}

#[test]
fn wtns_export_json_matches_snarkjs() {
    for dir in artifacts("wtns_export_json_matches_snarkjs", &["wtns.json"]) {
        let mut ours = Vec::new();
        wtns_export_json(&dir.join("circuit.wtns"), &mut ours).unwrap();
        assert!(
            ours == std::fs::read(dir.join("wtns.json")).unwrap(),
            "{}: wtns export json differs from snarkjs'",
            dir.display()
        );
    }
}

/// Every point and coefficient of the parsed key against snarkjs' export of it, which is
/// out of Montgomery and in file order, and the verifying key against `vkey.json`.
#[test]
fn the_key_is_what_snarkjs_exports() {
    for dir in artifacts(
        "the_key_is_what_snarkjs_exports",
        &["zkey.json", "vkey.json"],
    ) {
        let pk = ProvingKey::<Bls12_381>::load(&dir.join("circuit.zkey")).unwrap();
        let z = json(&dir.join("zkey.json"));
        assert_eq!(z["n8q"], 48);
        assert_eq!(pk.n_vars, z["nVars"].as_u64().unwrap() as usize);
        assert_eq!(pk.domain_size, z["domainSize"].as_u64().unwrap() as usize);
        let g1 = |p: &snarkrs_field::bls12_381::G1Affine| -> serde_json::Value {
            if p.is_zero() {
                serde_json::json!(["0", "1", "0"])
            } else {
                serde_json::json!([dec(p.x), dec(p.y), "1"])
            }
        };
        let g2 = |p: &snarkrs_field::bls12_381::G2Affine| -> serde_json::Value {
            if p.is_zero() {
                serde_json::json!([["0", "0"], ["1", "0"], ["0", "0"]])
            } else {
                serde_json::json!([
                    [dec(p.x.c0), dec(p.x.c1)],
                    [dec(p.y.c0), dec(p.y.c1)],
                    ["1", "0"]
                ])
            }
        };
        assert_eq!(g1(&pk.alpha_g1), z["vk_alpha_1"]);
        assert_eq!(g2(&pk.delta_g2), z["vk_delta_2"]);
        for (name, ours) in [
            ("A", &pk.a_query),
            ("B1", &pk.b_g1_query),
            ("hExps", &pk.h_query),
        ] {
            let theirs = z[name].as_array().unwrap();
            assert_eq!(ours.len(), theirs.len(), "{name}");
            for (i, (p, t)) in ours.iter().zip(theirs).enumerate() {
                assert_eq!(g1(p), *t, "{} {name}[{i}]", dir.display());
            }
        }
        let b2 = z["B2"].as_array().unwrap();
        for (i, (p, t)) in pk.b_g2_query.iter().zip(b2).enumerate() {
            assert_eq!(g2(p), *t, "{} B2[{i}]", dir.display());
        }
        // C starts with a hole per public signal and the constant wire
        let c = &z["C"].as_array().unwrap()[pk.n_public + 1..];
        for (i, (p, t)) in pk.l_query.iter().zip(c).enumerate() {
            assert_eq!(g1(p), *t, "{} C[{i}]", dir.display());
        }
        // Section 4 as records: (matrix, constraint, signal) -> value, against the CSR.
        let mut ours = Vec::new();
        for m in 0..2 {
            let rp = &pk.coeffs.row_ptr[m];
            for row in 0..pk.domain_size {
                for k in rp[row] as usize..rp[row + 1] as usize {
                    let v = pk.coeffs.value(m, k);
                    ours.push((m, row, pk.coeffs.signal[m][k] as usize, dec(v)));
                }
            }
        }
        let mut theirs: Vec<_> = z["ccoefs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let n = |k: &str| r[k].as_u64().unwrap() as usize;
                let v = r["value"].as_str().unwrap().to_string();
                (n("matrix"), n("constraint"), n("signal"), v)
            })
            .collect();
        ours.sort();
        theirs.sort();
        assert_eq!(ours, theirs, "{} section 4", dir.display());

        let vk = VerifyingKey::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
        assert_eq!(vk.alpha_g1, pk.vk.alpha_g1);
        assert_eq!(vk.beta_g2, pk.vk.beta_g2);
        assert_eq!(vk.gamma_g2, pk.vk.gamma_g2);
        assert_eq!(vk.delta_g2, pk.vk.delta_g2);
        assert_eq!(vk.ic, pk.vk.ic);
    }
}

#[test]
fn the_witness_is_what_snarkjs_exports() {
    for dir in artifacts("the_witness_is_what_snarkjs_exports", &["wtns.json"]) {
        let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;
        let theirs: Vec<String> = serde_json::from_value(json(&dir.join("wtns.json"))).unwrap();
        let ours: Vec<String> = w.iter().map(|x| dec(*x)).collect();
        assert_eq!(ours, theirs, "{}", dir.display());
    }
}

/// Every key loads with its points checked, and every witness with its prime.
#[test]
fn every_artifact_loads_checked() {
    for dir in artifacts("every_artifact_loads_checked", &["circuit.wtns"]) {
        let t = std::time::Instant::now();
        let pk = ProvingKey::<Bls12_381>::load(&dir.join("circuit.zkey")).unwrap();
        let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;
        eprintln!(
            "{}: {} vars, domain {}, checked load {:?}",
            dir.display(),
            pk.n_vars,
            pk.domain_size,
            t.elapsed()
        );
        assert_eq!(w.len(), pk.n_vars);
        assert_eq!(w[0], Fr::from(1u64));
    }
}

/// A file read as the other curve names the curve it is on, as snarkjs' `getCurveFromQ`
/// would find it.
#[test]
fn a_file_of_the_other_curve_is_refused_by_name() {
    for dir in artifacts(
        "a_file_of_the_other_curve_is_refused_by_name",
        &["circuit.wtns"],
    ) {
        let wrong = |e: FormatError, expected, found| match e {
            FormatError::WrongCurve {
                expected: x,
                found: f,
            } => assert_eq!((x, f), (expected, Some(found)), "{}", dir.display()),
            other => panic!("{}: {other}", dir.display()),
        };
        let bn = |e| wrong(e, CurveId::Bn254, CurveId::Bls12_381);
        bn(
            snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load(&dir.join("circuit.zkey"))
                .err()
                .unwrap(),
        );
        bn(
            snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&dir.join("circuit.wtns"))
                .err()
                .unwrap(),
        );
        let e =
            snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load(&dir.join("circuit.zkey"))
                .err()
                .unwrap()
                .to_string();
        assert_eq!(
            e,
            "unsupported curve: expected BN254, the file is on BLS12-381"
        );
    }
    let bn254 = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    if bn254.join("circuit.zkey").is_file() {
        match ProvingKey::<Bls12_381>::load(&bn254.join("circuit.zkey")) {
            Err(FormatError::WrongCurve { expected, found }) => {
                assert_eq!(
                    (expected, found),
                    (CurveId::Bls12_381, Some(CurveId::Bn254))
                )
            }
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("a BN254 key loaded as BLS12-381"),
        }
        assert!(Witness::<Bls12_381>::load(&bn254.join("circuit.wtns")).is_err());
    }
}

/// The vkey reader takes snarkjs' name for the curve and refuses the other one.
#[test]
fn a_vkey_names_its_curve() {
    for dir in artifacts("a_vkey_names_its_curve", &["vkey.json"]) {
        let text = std::fs::read_to_string(dir.join("vkey.json")).unwrap();
        assert!(text.contains("\"curve\": \"bls12381\""));
        let e = snarkrs_formats::VerifyingKey::<snarkrs_field::Bn254>::from_json_str(&text)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("expected bn128"), "{e}");
        // a coordinate past 381 bits is refused, not reduced
        let big = format!("\"{}\"", num_bigint::BigUint::from(1u8) << 384);
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let x = v["vk_alpha_1"][0].to_string();
        let e = VerifyingKey::<Bls12_381>::from_json_str(&text.replacen(&x, &big, 1))
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("not less than the field modulus"), "{e}");
        let q = format!("\"{}\"", snarkrs_field::biguint::modulus::<Fq>());
        let e = VerifyingKey::<Bls12_381>::from_json_str(&text.replacen(&x, &q, 1))
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("not less than the field modulus"), "{e}");
    }
}

/// `zkey export verificationkey` on either curve is the file snarkjs wrote, byte for byte.
#[test]
fn zkey_export_verificationkey_matches_snarkjs() {
    let mut dirs = artifacts(
        "zkey_export_verificationkey_matches_snarkjs",
        &["vkey.json"],
    );
    let bn254 = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    if bn254.join("vkey.json").is_file() {
        dirs.push(bn254);
    }
    for dir in dirs {
        let mut ours = Vec::new();
        zkey_export_verificationkey(&dir.join("circuit.zkey"), &mut ours).unwrap();
        let want = std::fs::read(dir.join("vkey.json")).unwrap();
        assert!(
            ours == want,
            "{}: vkey differs from snarkjs'",
            dir.display()
        );
    }
}

/// Each probe names the curve its file's header names, on both curves.
#[test]
fn probes_name_the_curve_of_every_file() {
    let bn254 = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    let mut cases: Vec<(PathBuf, CurveId)> = artifacts("probes_name_the_curve_of_every_file", &[])
        .into_iter()
        .map(|d| (d, CurveId::Bls12_381))
        .collect();
    if bn254.join("circuit.zkey").is_file() {
        cases.push((bn254, CurveId::Bn254));
    }
    for (dir, id) in cases {
        assert_eq!(probe::zkey_curve(&dir.join("circuit.zkey")).unwrap(), id);
        assert_eq!(probe::r1cs_curve(&dir.join("circuit.r1cs")).unwrap(), id);
        for f in ["vkey.json", "proof.json"] {
            assert_eq!(probe::json_curve(&json(&dir.join(f))), Some(id), "{f}");
        }
    }
    let ptau = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ptau");
    for (f, id) in [
        ("bls12381_local_18.ptau", CurveId::Bls12_381),
        ("local_13.ptau", CurveId::Bn254),
    ] {
        if ptau.join(f).is_file() {
            assert_eq!(probe::ptau_curve(&ptau.join(f)).unwrap(), id, "{f}");
        }
    }
    assert!(probe::zkey_curve(Path::new("/nonexistent.zkey")).is_err());
    assert_eq!(
        probe::json_curve(&serde_json::json!({"curve": "BN-254"})),
        Some(CurveId::Bn254)
    );
    assert_eq!(
        probe::json_curve(&serde_json::json!({"curve": "secp256k1"})),
        None
    );
}

/// The byte offset of section `id`'s payload in a binfile.
fn section_offset(bytes: &[u8], id: u32) -> usize {
    let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let mut at = 12;
    for _ in 0..n {
        let sid = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[at + 4..at + 12].try_into().unwrap()) as usize;
        if sid == id {
            return at + 12;
        }
        at += 12 + len;
    }
    panic!("no section {id}");
}

/// A finite G1 point on the curve and outside the prime-order subgroup.
fn outside_the_subgroup() -> snarkrs_field::bls12_381::G1Affine {
    use ark_ec::short_weierstrass::Affine;
    use snarkrs_field::bls12_381::g1;
    use snarkrs_field::AffineRepr;
    let point = (1u64..)
        .find_map(|x| {
            Affine::<g1::Config>::get_point_from_x_unchecked(Fq::from(x), false)
                .filter(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        })
        .unwrap();
    assert!(point.is_on_curve() && !point.is_zero());
    point
}

/// Every IC point is on the curve and in the subgroup on every load, and of several bad
/// ones the first is named, whichever thread finds its own first.
#[test]
fn the_first_bad_ic_point_is_the_one_refused() {
    use snarkrs_field::Curve;
    let found = artifacts("the_first_bad_ic_point_is_the_one_refused", &[]);
    let long = |dir: &PathBuf| json(&dir.join("vkey.json"))["IC"].as_array().unwrap().len() > 40;
    let Some(dir) = found.into_iter().find(long) else {
        return;
    };
    let good = std::fs::read(dir.join("circuit.zkey")).unwrap();
    let at = section_offset(&good, 3);
    let point = outside_the_subgroup();
    for bad in [&[0][..], &[7, 8, 40], &[31], &[40, 33]] {
        let mut bytes = good.clone();
        for (k, i) in bad.iter().enumerate() {
            let at = at + 96 * i;
            if k % 2 == 0 {
                Bls12_381::fq_to_montgomery_le(&point.x, &mut bytes[at..]);
                Bls12_381::fq_to_montgomery_le(&point.y, &mut bytes[at + 48..]);
            } else {
                // Off the curve.
                bytes[at + 48] ^= 1;
            }
        }
        let want = format!("ic[{}] is not a valid G1 point", bad.iter().min().unwrap());
        for load in [
            ProvingKey::<Bls12_381>::from_bytes,
            ProvingKey::<Bls12_381>::from_bytes_unchecked,
        ] {
            let e = load(bytes.clone()).err().unwrap().to_string();
            assert!(e.contains("section 3") && e.contains(&want), "{bad:?}: {e}");
        }
    }
}

/// A G1 query point on the curve but outside the prime-order subgroup loads by default,
/// which checks on the curve only, and is refused by the subgroup-checked load. The
/// default load is the fast one: the subgroup check is what makes a checked BLS load
/// seconds long.
#[test]
fn the_default_load_checks_the_curve_and_the_opt_in_the_subgroup() {
    use snarkrs_field::Curve;
    // One artifact is enough; the rest only add load time.
    let Some(dir) = artifacts(
        "the_default_load_checks_the_curve_and_the_opt_in_the_subgroup",
        &["circuit.wtns"],
    )
    .into_iter()
    .next() else {
        return;
    };
    let zkey = dir.join("circuit.zkey");
    ProvingKey::<Bls12_381>::load_subgroup_checked(&zkey).unwrap();
    let point = outside_the_subgroup();
    let mut bytes = std::fs::read(&zkey).unwrap();
    let at = section_offset(&bytes, 5);
    Bls12_381::fq_to_montgomery_le(&point.x, &mut bytes[at..]);
    Bls12_381::fq_to_montgomery_le(&point.y, &mut bytes[at + 48..]);
    let dir = std::env::temp_dir().join(format!("snarkrs-subgroup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("bad.zkey");
    std::fs::write(&bad, &bytes).unwrap();
    ProvingKey::<Bls12_381>::load(&bad).unwrap();
    let e = ProvingKey::<Bls12_381>::load_subgroup_checked(&bad)
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("section 5") && e.contains("point 0 is not in the prime-order subgroup"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).ok();
}
