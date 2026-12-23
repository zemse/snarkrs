//! Every seed and every minimized crash, run through its target's body without libFuzzer.
//! `seeds/<target>` starts the corpus; `regressions/<target>` holds inputs that once
//! panicked, aborted or ran out of memory, each fixed since.

use std::path::Path;

fn run(target: &str, body: fn(&[u8])) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut ran = 0;
    for dir in ["seeds", "regressions"] {
        let Ok(entries) = std::fs::read_dir(root.join(dir).join(target)) else {
            continue;
        };
        for entry in entries {
            let path = entry.expect("directory entry").path();
            body(&std::fs::read(&path).expect("input"));
            ran += 1;
        }
    }
    assert!(ran > 0, "no inputs for {target}");
}

macro_rules! targets {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                run(stringify!($name), snarkrs_fuzz::$name);
            }
        )*
    };
}

targets!(
    ptau,
    ptau_verify,
    zkey,
    r1cs,
    wtns,
    gnark_vk,
    gnark_proof,
    gnark_witness,
    gnark_pk,
    json_proof,
    json_public,
    json_vkey,
    input_json,
    bellman,
);

fn seed(target: &str, name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("seeds")
        .join(target)
        .join(name);
    std::fs::read(path).expect("seed")
}

/// The seeds are worth starting from only if the readers take them on their own curve, so
/// the fuzzer begins past the magic and the header.
#[test]
fn seeds_reach_the_readers() {
    use snarkrs_field::bls12_381::Bls12_381;
    use snarkrs_field::Bn254;

    let ptau = snarkrs_ceremony::ptau::Ptau::<Bn254>::from_bytes(seed("ptau", "bn128_final"));
    assert!(ptau.expect("bn128 ptau").is_prepared());
    let ptau = snarkrs_ceremony::ptau::Ptau::<Bls12_381>::from_bytes(seed("ptau", "bls12381_2"));
    assert_eq!(
        ptau.expect("bls12381 ptau").contributions().unwrap().len(),
        2
    );
    snarkrs_formats::ProvingKeyOf::<Bn254>::from_bytes(seed("zkey", "tiny_mul_bn254")).unwrap();
    snarkrs_formats::ProvingKeyOf::<Bls12_381>::from_bytes(seed("zkey", "tiny_mul_bls12_381"))
        .unwrap();
    let r1cs = snarkrs_ceremony::r1cs::R1cs::<Bn254>::from_bytes(seed("r1cs", "tiny_mul_bn254"));
    assert_eq!(r1cs.unwrap().constraints().unwrap().len(), 2);
    let w = snarkrs_formats::wtns::WitnessOf::<Bls12_381>::from_bytes(seed(
        "wtns",
        "tiny_mul_bls12_381",
    ));
    assert_eq!(w.unwrap().0.len(), 6);
    snarkrs_gnark::GnarkVerifyingKeyOf::<Bls12_381>::from_bytes(&seed("gnark_vk", "toy_bls12_381"))
        .unwrap();
    snarkrs_gnark::proof::read_proof_of::<Bn254>(&seed("gnark_proof", "toy_bn254")).unwrap();
    snarkrs_gnark::GnarkWitnessOf::<Bn254>::from_bytes(&seed("gnark_witness", "toy_bn254_small"))
        .unwrap();
    let text = String::from_utf8(seed("json_vkey", "tiny_mul_bn254")).unwrap();
    snarkrs_formats::VerifyingKeyOf::<Bn254>::from_json_str(&text).unwrap();
    let text = String::from_utf8(seed("json_proof", "tiny_mul_bls12_381")).unwrap();
    snarkrs_groth16::json::proof_from_str::<Bls12_381>(&text).unwrap();
    let text = String::from_utf8(seed("input_json", "tiny_mul")).unwrap();
    let input = snarkrs_witness::Input::from_json_str(&text).unwrap();
    let wasm = include_bytes!("../fixtures/tiny_mul_bn254.wasm");
    let w = snarkrs_witness::WitnessCalculator::new(wasm).unwrap();
    assert_eq!(w.calculate::<snarkrs_field::Fr>(&input).unwrap().len(), 6);

    let dir = std::env::temp_dir().join(format!("snarkrs-fuzz-seeds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (zkey, mpc) = (dir.join("old.zkey"), dir.join("in.mpcparams"));
    std::fs::write(&zkey, include_bytes!("../fixtures/tiny_mul_bn254.zkey.bin")).unwrap();
    std::fs::write(&mpc, seed("bellman", "tiny_mul_bn254")).unwrap();
    snarkrs_ceremony::bellman::import_bellman::<Bn254>(&zkey, &mpc, &dir.join("new.zkey"), None)
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
