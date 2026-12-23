//! Cross-check stages 0-4 against snarkjs' own pipeline, element by element.
//!
//! `h_expected.json` is produced by replaying snarkjs' `buildABC1` + `ifft` +
//! `batchApplyKey(inc)` + `fft` + `joinABC` in ffjavascript and dumping the resulting
//! scalars as decimal strings. If our H agrees with that vector at every index then the
//! coset shift, the transform ordering, the iNTT normalisation and the "no Z division"
//! convention are all right; a pairing check alone cannot separate those.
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

use snarkrs_field::{Bn254, Fr};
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
        .filter(|d| keyed(d, "h_matches_snarkjs_element_by_element"))
        .filter(|d| oracle_sized(d, "h_matches_snarkjs_element_by_element"))
        .filter(|d| {
            resources::complete_files(
                d,
                &["h_expected.json", "circuit.wtns"],
                "h_matches_snarkjs_element_by_element",
            )
        })
        .map(|d| (d.file_name().unwrap().to_string_lossy().into_owned(), d))
        .collect();
    out.sort();
    out
}

#[test]
fn h_matches_snarkjs_element_by_element() {
    let found = artifacts();
    if found.is_empty() {
        resources::skip_vector("h_matches_snarkjs_element_by_element: no complete artifact with h_expected.json under bench/artifacts");
        return;
    }
    for (name, dir) in found {
        let pk = ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap();
        let w = Witness::<Bn254>::load(&dir.join("circuit.wtns")).unwrap().0;
        let circuit = CpuBackend::<Bn254>::new().prepare(pk).unwrap();
        let mut t = StageTimings::default();
        let got = circuit.compute_h(&w, &mut t).unwrap();
        let got = got.to_host().unwrap();

        let text = std::fs::read_to_string(dir.join("h_expected.json")).unwrap();
        let want: Vec<String> = serde_json::from_str(&text).unwrap();
        assert_eq!(got.len(), want.len(), "{name}: H length");
        for (i, (g, wexp)) in got.iter().zip(&want).enumerate() {
            let n: num_bigint::BigUint = wexp.parse().unwrap();
            let expected = snarkrs_field::biguint::from_biguint::<Fr>(&n);
            assert_eq!(*g, expected, "{name}: H[{i}]");
        }
        eprintln!("{name}: H matches snarkjs at all {} indices", got.len());
    }
}
