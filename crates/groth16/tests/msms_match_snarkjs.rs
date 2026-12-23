//! Cross-check stages 5-9 against snarkjs' own five multiexps, point by point.
//!
//! `msm_expected.json` is produced by replaying snarkjs' prover in ffjavascript up to but
//! not including the blinding, and dumping the five raw MSM results. This is the test
//! that isolates an l_query offset error or an h_query length error: both still produce
//! a proof, and both are invisible to any check that only looks at the final pairing when
//! the pairing itself is wrong for a second reason.
//!
//! `bench/artifacts/` is gitignored, so a fresh clone has nothing to replay and this test
//! skips. Set `G16_REQUIRE_VECTORS` to make that a failure instead: a test that reports
//! `ok` having asserted nothing is worse than one that is absent.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use snarkrs_field::*;
use snarkrs_formats::binfile::{BinFile, Cursor};
use snarkrs_formats::{wtns::Witness, ProvingKey};
use snarkrs_groth16::{cpu::CpuBackend, Backend, StageTimings};
use std::path::{Path, PathBuf};

const ORACLE_MAXPOW: u32 = 15;

/// Whether the key's domain is one the ffjavascript oracle covers, `2^ORACLE_MAXPOW` or
/// less, the limit `bench/scripts/gen-artifacts-bls12381.sh` puts on it. Past that no
/// vector is generated, so the directory is left out with a note rather than a skip.
fn oracle_sized(dir: &Path, test: &str) -> bool {
    let file = BinFile::open(&dir.join("circuit.zkey"), b"zkey", 2).unwrap();
    let mut c = Cursor::new(file.unique_section(2).unwrap(), 2);
    let n8q = c.u32().unwrap() as usize;
    c.take(n8q).unwrap();
    let n8r = c.u32().unwrap() as usize;
    c.take(n8r).unwrap();
    let (_n_vars, _n_public) = (c.u32().unwrap(), c.u32().unwrap());
    let domain = c.u32().unwrap();
    if domain > 1 << ORACLE_MAXPOW {
        eprintln!(
            "{test}: {} has domain {domain}, past the oracle's 2^{ORACLE_MAXPOW}, not replayed",
            dir.display()
        );
        return false;
    }
    true
}

/// Whether `dir` holds a key to replay. A directory with none of an artifact's files
/// (`csp`, `large`: subdirectories and a manifest) is not an artifact and is passed over;
/// one with them but no `circuit.zkey` is a broken fixture, which strict mode fails on.
fn keyed(dir: &Path, test: &str) -> bool {
    if dir.join("circuit.zkey").is_file() {
        return true;
    }
    let fixture = [
        "circuit.wtns",
        "h_expected.json",
        "msm_expected.json",
        "input.json",
        "r1cs-info.txt",
    ];
    if fixture.iter().any(|f| dir.join(f).is_file()) {
        resources::skip(format_args!(
            "{test}: {} has fixture files but no circuit.zkey",
            dir.display()
        ));
    }
    false
}

fn artifacts() -> Vec<(String, PathBuf)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts")
        .canonicalize();
    let Ok(root) = root else { return Vec::new() };
    let Ok(entries) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut out: Vec<(String, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|d| keyed(d, "five_msms_match_snarkjs"))
        .filter(|d| oracle_sized(d, "five_msms_match_snarkjs"))
        .filter(|d| {
            resources::complete_files(
                d,
                &["msm_expected.json", "circuit.wtns"],
                "five_msms_match_snarkjs",
            )
        })
        .map(|d| (d.file_name().unwrap().to_string_lossy().into_owned(), d))
        .collect();
    out.sort();
    out
}

fn fq(s: &serde_json::Value) -> Fq {
    let n: num_bigint::BigUint = s.as_str().unwrap().parse().unwrap();
    Fq::from_le_bytes_mod_order(&n.to_bytes_le())
}

/// snarkjs writes affine points as `[x, y, 1]` (or `[0, 1, 0]` for infinity).
fn g1(v: &serde_json::Value) -> G1Affine {
    let a = v.as_array().unwrap();
    let z = fq(&a[2]);
    if z.is_zero() {
        G1Affine::identity()
    } else {
        assert_eq!(z, Fq::ONE, "expected an affine point");
        G1Affine::new(fq(&a[0]), fq(&a[1]))
    }
}

fn g2(v: &serde_json::Value) -> G2Affine {
    let a = v.as_array().unwrap();
    let c = |i: usize| {
        let p = a[i].as_array().unwrap();
        Fq2::new(fq(&p[0]), fq(&p[1]))
    };
    let z = c(2);
    if z.is_zero() {
        G2Affine::identity()
    } else {
        assert_eq!(z, Fq2::ONE, "expected an affine point");
        G2Affine::new(c(0), c(1))
    }
}

#[test]
fn five_msms_match_snarkjs() {
    let found = artifacts();
    if found.is_empty() {
        resources::skip_vector("five_msms_match_snarkjs: no complete artifact with msm_expected.json under bench/artifacts");
        return;
    }
    for (name, dir) in found {
        let pk = ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap();
        let w = Witness::<Bn254>::load(&dir.join("circuit.wtns")).unwrap().0;
        let circuit = CpuBackend::<Bn254>::new().prepare(pk).unwrap();
        let mut t = StageTimings::default();
        let h = circuit.compute_h(&w, &mut t).unwrap();
        let m = circuit.msms(&w, &h, &mut t).unwrap();

        let text = std::fs::read_to_string(dir.join("msm_expected.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();

        assert_eq!(m.a_g1.into_affine(), g1(&v["a_g1"]), "{name}: A MSM");
        assert_eq!(m.b_g1.into_affine(), g1(&v["b_g1"]), "{name}: B1 MSM");
        assert_eq!(m.b_g2.into_affine(), g2(&v["b_g2"]), "{name}: B2 MSM");
        assert_eq!(m.l_g1.into_affine(), g1(&v["l_g1"]), "{name}: L MSM");
        assert_eq!(m.h_g1.into_affine(), g1(&v["h_g1"]), "{name}: H MSM");
        eprintln!("{name}: all five MSMs match snarkjs");
    }
}
