//! BLS12-381 circuits (`circom -p bls12381`) in `bench/artifacts-bls12381`: the witness we
//! compute from each `input.json` is byte for byte the `circuit.wtns` that `snarkjs wtns
//! calculate` wrote there, and the BN254 entry points refuse the circuit by name.
#![cfg(feature = "wasm")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::Path;

use snarkrs_field::bls12_381::Fr;
use snarkrs_field::CurveId;
use snarkrs_witness::{wtns_bytes_of, Input, WitnessCalculator};

#[test]
fn every_artifact_matches_snarkjs_wtns_calculate() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381");
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .map(|it| it.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    dirs.retain(|d: &std::path::PathBuf| d.join("circuit_js/circuit.wasm").is_file());
    dirs.sort();
    if dirs.is_empty() {
        resources::skip(format_args!("no circuits under {}", root.display()));
        return;
    }
    for dir in dirs {
        let calc = WitnessCalculator::from_file(&dir.join("circuit_js/circuit.wasm")).unwrap();
        assert_eq!(calc.curve().unwrap(), Some(CurveId::Bls12_381));
        let text = std::fs::read_to_string(dir.join("input.json")).unwrap();
        let input = Input::from_json_str(&text).unwrap();
        let w = calc.calculate::<Fr>(&input).unwrap();
        assert!(
            wtns_bytes_of(&w) == std::fs::read(dir.join("circuit.wtns")).unwrap(),
            "{}: witness differs from snarkjs'",
            dir.display()
        );
        let e = calc
            .calculate::<snarkrs_field::Fr>(&input)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("over BLS12-381's scalar field, not BN254's"),
            "{e}"
        );
        eprintln!(
            "{}: {} wires, as snarkjs wrote them",
            dir.display(),
            w.len()
        );
    }
}
