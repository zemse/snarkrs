//! The bodies of the fuzz targets, one function per target, so `fuzz_targets/` and the
//! regression tests in `tests/` run the same code. Each takes untrusted bytes, hands them to
//! the public reader on both curves and walks whatever it accepts. An `Err` is the right
//! answer to garbage; a panic, an abort or an allocation past libFuzzer's limit is a bug.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use snarkrs_ceremony::bellman;
use snarkrs_ceremony::phase1::{self, PtauVerifyOptions};
use snarkrs_ceremony::ptau::PtauOf;
use snarkrs_ceremony::r1cs::R1csOf;
use snarkrs_ceremony::transcript::CeremonyRng;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{BlsCeremony, CeremonyCurve, CpuKeyScale};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, Curve};
use snarkrs_formats::wtns::WitnessOf;
use snarkrs_formats::{ProvingKeyOf, Strictness, VerifyingKeyOf};
use snarkrs_gnark::{GnarkCurve, GnarkProvingKeyOf, GnarkVerifyingKeyOf, GnarkWitnessOf};
use snarkrs_groth16::json;
use snarkrs_witness::{Console, Input, WitnessCalculator};

/// Points decoded from each ptau section: enough to reach the decoder, few enough that a
/// header claiming 2^28 powers does not turn one input into seconds of curve checks.
const PTAU_POINTS: usize = 8;

/// The ptau sections and whether each holds G2 points.
const PTAU_SECTIONS: [(u32, bool); 9] = [
    (2, false),
    (3, true),
    (4, false),
    (5, false),
    (6, true),
    (12, false),
    (13, true),
    (14, false),
    (15, false),
];

pub fn ptau(data: &[u8]) {
    ptau_of::<Bn254>(data);
    ptau_of::<Bls12_381>(data);
}

fn ptau_of<C: CeremonyCurve>(data: &[u8]) {
    let Ok(ptau) = PtauOf::<C>::from_bytes(data.to_vec()) else {
        return;
    };
    let _ = ptau.header().is_truncated_ceremony();
    let _ = ptau.power();
    let _ = ptau.domain();
    let _ = ptau.info();
    let _ = ptau.contributions();
    let _ = ptau.last_challenge();
    for (id, g2) in PTAU_SECTIONS {
        if g2 {
            let _ = ptau.g2_points(id, 0, PTAU_POINTS);
        } else {
            let _ = ptau.g1_points(id, 0, PTAU_POINTS);
        }
    }
    if ptau.is_prepared() {
        for domain in [1, 2, 4] {
            let _ = ptau.lagrange_block_g1(12, domain);
            let _ = ptau.lagrange_block_g2(domain);
        }
    }
}

/// A scratch directory per process, removed by nobody: libFuzzer runs one process and the
/// files are overwritten on every input.
fn scratch() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("snarkrs-fuzz-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch directory");
        dir
    })
}

fn write_scratch(name: &str, data: &[u8]) -> PathBuf {
    let path = scratch().join(name);
    let mut f = std::fs::File::create(&path).expect("scratch file");
    f.write_all(data).expect("scratch write");
    path
}

pub fn ptau_verify(data: &[u8]) {
    // A beacon is SHA-256 rounds that libFuzzer would read as a hang; 2^12 is enough for
    // the seeds' 2^10 and still refuses everything past it before a round runs.
    let options = PtauVerifyOptions {
        strict: false,
        max_beacon_exp: 12,
        ..Default::default()
    };
    let path = write_scratch("verify.ptau", data);
    let _ = phase1::verify_options_of::<Bn254>(&path, &options);
    let _ = phase1::verify_options_of::<Bls12_381>(&path, &options);
}

pub fn zkey(data: &[u8]) {
    zkey_of::<Bn254>(data);
    zkey_of::<Bls12_381>(data);
}

fn zkey_of<C: Curve>(data: &[u8]) {
    if let Ok(pk) = ProvingKeyOf::<C>::from_bytes_unchecked(data.to_vec()) {
        let _ = pk.vk.check_structure();
        let _ = pk.coeffs.check_structure(pk.domain_size, pk.n_vars);
    }
    let _ = ProvingKeyOf::<C>::from_bytes(data.to_vec());
}

pub fn r1cs(data: &[u8]) {
    r1cs_of::<Bn254>(data);
    r1cs_of::<Bls12_381>(data);
}

fn r1cs_of<C: CeremonyCurve>(data: &[u8]) {
    let Ok(r1cs) = R1csOf::<C>::from_bytes(data.to_vec()) else {
        return;
    };
    let header = *r1cs.header();
    let _ = header.n_public();
    let _ = header.cir_power();
    let _ = r1cs.uses_custom_gates();
    let _ = r1cs.nonzeros();
    let _ = r1cs.label_map();
    if let Ok(constraints) = r1cs.constraints() {
        for c in &constraints {
            for t in c.a.iter().chain(&c.b).chain(&c.c) {
                let _ = r1cs.coef(t.coef_ptr);
            }
        }
    }
}

pub fn wtns(data: &[u8]) {
    let _ = WitnessOf::<Bn254>::from_bytes(data.to_vec());
    let _ = WitnessOf::<Bls12_381>::from_bytes(data.to_vec());
}

pub fn gnark_vk(data: &[u8]) {
    gnark_vk_of::<Bn254>(data);
    gnark_vk_of::<Bls12_381>(data);
}

fn gnark_vk_of<C: GnarkCurve>(data: &[u8]) {
    if let Ok(vk) = GnarkVerifyingKeyOf::<C>::from_bytes_with(data, Strictness::Compatible) {
        let _ = vk.n_public();
        let _ = vk.to_verifying_key().check_structure();
    }
    let _ = GnarkVerifyingKeyOf::<C>::from_bytes_with(data, Strictness::Strict);
}

pub fn gnark_proof(data: &[u8]) {
    let _ = snarkrs_gnark::proof::read_proof_of::<Bn254>(data);
    let _ = snarkrs_gnark::proof::read_proof_of::<Bls12_381>(data);
    let _ = snarkrs_gnark::proof::read_public_of::<Bn254>(data);
    let _ = snarkrs_gnark::proof::read_public_of::<Bls12_381>(data);
}

pub fn gnark_witness(data: &[u8]) {
    gnark_witness_of::<Bn254>(data);
    gnark_witness_of::<Bls12_381>(data);
}

fn gnark_witness_of<C: Curve>(data: &[u8]) {
    if let Ok(w) = GnarkWitnessOf::<C>::from_bytes(data) {
        let _ = w.n_constraints();
        for n in [0, 1, w.w().len()] {
            let _ = w.public(n);
        }
    }
}

pub fn gnark_pk(data: &[u8]) {
    let _ = GnarkProvingKeyOf::<Bn254>::from_bytes(data);
    let _ = GnarkProvingKeyOf::<Bls12_381>::from_bytes(data);
}

pub fn json_proof(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    for strictness in [Strictness::Compatible, Strictness::Strict] {
        let _ = json::proof_from_str_with::<Bn254>(text, strictness);
        let _ = json::proof_from_str_with::<Bls12_381>(text, strictness);
    }
}

pub fn json_public(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    for strictness in [Strictness::Compatible, Strictness::Strict] {
        let _ = json::public_from_str_with::<snarkrs_field::Fr>(text, strictness);
        let _ = json::public_from_str_with::<snarkrs_field::bls12_381::Fr>(text, strictness);
    }
}

pub fn json_vkey(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    json_vkey_of::<Bn254>(text);
    json_vkey_of::<Bls12_381>(text);
}

fn json_vkey_of<C: Curve>(text: &str) {
    if let Ok(vk) = VerifyingKeyOf::<C>::from_json_str_unchecked(text) {
        let _ = vk.check_structure();
    }
}

struct Quiet;

impl Console for Quiet {
    fn log(&self, _line: &str) {}
    fn error(&self, _line: &str) {}
}

/// tiny_mul compiled for each curve, so an accepted input goes on through the calculator's
/// value conversion (`BigInt(v) % p`), which `Input` alone never reaches.
fn calculator(bls: bool) -> &'static WitnessCalculator {
    static BN: OnceLock<WitnessCalculator> = OnceLock::new();
    static BLS: OnceLock<WitnessCalculator> = OnceLock::new();
    let (cell, wasm): (_, &[u8]) = if bls {
        (&BLS, include_bytes!("../fixtures/tiny_mul_bls12_381.wasm"))
    } else {
        (&BN, include_bytes!("../fixtures/tiny_mul_bn254.wasm"))
    };
    cell.get_or_init(|| {
        WitnessCalculator::new(wasm)
            .expect("tiny_mul compiles")
            .with_console(Arc::new(Quiet))
    })
}

pub fn input_json(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(input) = Input::from_json_str(text) else {
        return;
    };
    let _ = input.names().count();
    let _ = calculator(false).calculate_of::<snarkrs_field::Fr>(&input);
    let _ = calculator(true).calculate_of::<snarkrs_field::bls12_381::Fr>(&input);
}

pub fn bellman(data: &[u8]) {
    let mpc = write_scratch("in.mpcparams", data);
    let out = scratch().join("out.mpcparams");
    let zkey_new = scratch().join("new.zkey");

    let zkey = write_scratch(
        "bn254.zkey",
        include_bytes!("../fixtures/tiny_mul_bn254.zkey.bin"),
    );
    let _ = bellman::import_bellman_of::<Bn254>(&zkey, &mpc, &zkey_new, Some("fuzz"));
    let _ = bellman::bellman_contribute_source_of::<Bn254>(
        &mpc,
        &out,
        KeySource::Rng(rng()),
        &CpuKeyScale,
    );

    let zkey = write_scratch(
        "bls12_381.zkey",
        include_bytes!("../fixtures/tiny_mul_bls12_381.zkey.bin"),
    );
    let _ = bellman::import_bellman_of::<Bls12_381>(&zkey, &mpc, &zkey_new, Some("fuzz"));
    let _ = bellman::bellman_contribute_source_of::<Bls12_381>(
        &mpc,
        &out,
        KeySource::Rng(rng()),
        &BlsCeremony,
    );
}

fn rng() -> CeremonyRng {
    CeremonyRng::from_seed_words([1, 2, 3, 4, 5, 6, 7, 8])
}
