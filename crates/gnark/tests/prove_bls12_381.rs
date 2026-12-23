//! The gate for proving a BLS12-381 gnark key: snarkrs proves the `toy-bls12-381` fixture on
//! the BLS CPU backend, and both gnark's own `groth16.Verify` (through `test-support/gnark`
//! with `-curve bls12-381`) and snarkrs' verifier accept the proof against gnark's
//! verifying key. gnark's own proof passes snarkrs' verifier. A tampered witness does not
//! prove.
//!
//! The gnark half needs `go` on `PATH`; without it that half skips with a message, or fails
//! under `G16_REQUIRE_TESTS=1`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{Domain, Field};
use snarkrs_gnark::proof::{read_proof, read_public, write_proof, write_public};
use snarkrs_gnark::{GnarkProvingKey, GnarkVerifyingKey, GnarkWitness};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::verify::verify;
use snarkrs_groth16::{Backend, PreparedCircuit, ProveError, StageTimings};
use std::path::{Path, PathBuf};
use std::process::Command;

type Vk = GnarkVerifyingKey<Bls12_381>;
type Pk = GnarkProvingKey<Bls12_381>;
type Witness = GnarkWitness<'static, Bls12_381>;

fn harness() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-support/gnark")
}

fn toy(name: &str) -> PathBuf {
    harness().join("toy-bls12-381").join(name)
}

fn circuit() -> (Box<dyn PreparedCircuit<Bls12_381>>, Vk) {
    let vk = Vk::read(&toy("vk.bin")).unwrap();
    let pk = Pk::read_dump(&toy("pk.dump"))
        .unwrap()
        .into_proving_key(&vk)
        .unwrap();
    (CpuBackend::<Bls12_381>::new().prepare(pk).unwrap(), vk)
}

/// `go run . -curve bls12-381 verify` in the harness: `Some(true)` when gnark accepts,
/// `None` without Go.
fn gnark_verify(dir: &Path, public: &[u8], proof: &[u8]) -> Option<bool> {
    if Command::new("go").arg("version").output().is_err() {
        resources::skip("gnark verify: no `go` on PATH, so gnark's own verifier was not run");
        return None;
    }
    std::fs::write(dir.join("public.bin"), public).unwrap();
    std::fs::write(dir.join("proof.bin"), proof).unwrap();
    let out = Command::new("go")
        .current_dir(harness())
        .args(["run", ".", "-curve", "bls12-381", "verify"])
        .arg(toy("vk.bin"))
        .arg(dir.join("public.bin"))
        .arg(dir.join("proof.bin"))
        .output()
        .expect("go run");
    if !out.status.success() {
        eprintln!("gnark: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    Some(out.status.success())
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-gnark-bls-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The dump's domain is gnark-crypto's, a power of 7, which `read_dump` checked; snarkjs'
/// domain of the same size is another one.
#[test]
fn the_key_is_on_gnarks_domain() {
    let pk = Pk::read_dump(&toy("pk.dump")).unwrap();
    assert_eq!(pk.header.domain_size, 4096);
    assert_eq!(pk.header.n_wires, 3072);
    assert_eq!(pk.header.n_public_wires(), 5);
    let (s, g) = (
        Domain::<Bls12_381>::new(4096).unwrap(),
        Domain::<Bls12_381>::gnark(4096).unwrap(),
    );
    assert_ne!(s.group_gen(), g.group_gen());
    // The generator the dump records, big-endian after the cardinality and its inverse.
    let dump = std::fs::read(toy("pk.dump")).unwrap();
    let generator = &dump[8 + 8 + 32..8 + 8 + 64];
    assert_eq!(write_public(&[g.group_gen()]), generator);
}

#[test]
fn a_snarkrs_proof_passes_gnark_verify() {
    let (circuit, vk) = circuit();
    let witness = Witness::read_dump(&toy("witness.bin")).unwrap();
    let mut rng = StdRng::seed_from_u64(7);
    // `prove` checks the proof against the circuit's key, which is gnark's vk, so a proof
    // that comes back has already passed snarkrs' verifier once.
    let proof =
        snarkrs_gnark::prove(&*circuit, &witness, &mut rng, &mut StageTimings::default()).unwrap();

    let public = witness.public(vk.n_public()).unwrap();
    verify(&vk.to_verifying_key(), public, &proof).unwrap();
    let bytes = write_proof(&proof);
    assert_eq!(bytes.len(), 484);
    assert_eq!(read_proof::<Bls12_381>(&bytes).unwrap(), proof);

    let dir = scratch("accept");
    let public_bytes = write_public(public);
    assert_eq!(public_bytes, std::fs::read(toy("public.bin")).unwrap());
    assert_eq!(read_public::<Bls12_381>(&public_bytes).unwrap(), public);
    if let Some(accepted) = gnark_verify(&dir, &public_bytes, &bytes) {
        assert!(accepted, "gnark's groth16.Verify rejected snarkrs' proof");
        // And it is a real check: the same proof under another public input is refused.
        let mut other = public.to_vec();
        other[0] += Fr::ONE;
        let refused = gnark_verify(&dir, &write_public(&other), &bytes);
        assert_eq!(refused, Some(false), "gnark accepted a wrong public input");
    }
    std::fs::remove_dir_all(dir).ok();
}

/// gnark's own proof of the same witness passes snarkrs' verifier against the same key,
/// and the same proof under another public input does not.
#[test]
fn a_gnark_proof_passes_snarkrs_verify() {
    let vk = Vk::read(&toy("vk.bin")).unwrap();
    let witness = Witness::read_dump(&toy("witness.bin")).unwrap();
    let bytes = std::fs::read(toy("proof.bin")).unwrap();
    let proof = read_proof::<Bls12_381>(&bytes).unwrap();
    let public = witness.public(vk.n_public()).unwrap();
    verify(&vk.to_verifying_key(), public, &proof).unwrap();
    // gnark's raw infinity CommitmentPok is the flagged one, which write_proof writes too.
    assert_eq!(write_proof(&proof), bytes);
    let mut other = public.to_vec();
    other[3] += Fr::ONE;
    assert!(verify(&vk.to_verifying_key(), &other, &proof).is_err());
}

#[test]
fn a_tampered_witness_does_not_prove() {
    let (circuit, _) = circuit();
    let witness = Witness::read_dump(&toy("witness.bin")).unwrap();
    let mut rng = StdRng::seed_from_u64(8);
    let n = witness.w().len();
    for (what, wire, row_a, row_b) in [
        ("private wire", Some(n - 1), None, None),
        ("public wire", Some(1), None, None),
        ("A.w row", None, Some(0), None),
        ("B.w row", None, None, Some(witness.n_constraints() - 1)),
    ] {
        let (mut w, mut aw, mut bw) = (
            witness.w().to_vec(),
            witness.aw().to_vec(),
            witness.bw().to_vec(),
        );
        if let Some(i) = wire {
            w[i] += Fr::ONE;
        }
        if let Some(i) = row_a {
            aw[i] += Fr::ONE;
        }
        if let Some(i) = row_b {
            bw[i] += Fr::ONE;
        }
        let tampered = GnarkWitness::<Bls12_381>::from_parts(&w, &aw, &bw).unwrap();
        let got =
            snarkrs_gnark::prove(&*circuit, &tampered, &mut rng, &mut StageTimings::default());
        assert!(
            matches!(got, Err(ProveError::SelfVerify(_))),
            "{what}: {:?}",
            got.map(|_| ())
        );
    }
}

/// Rows past the domain, or A and B of different lengths, are refused before any work, and
/// the zkey path refuses a gnark key.
#[test]
fn what_the_bls_backend_refuses() {
    let (circuit, _) = circuit();
    let witness = Witness::read_dump(&toy("witness.bin")).unwrap();
    let too_many = vec![Fr::ONE; circuit.domain_size() + 1];
    let err = circuit
        .h_and_msms_from_rows(
            witness.w(),
            &too_many,
            &too_many,
            &mut StageTimings::default(),
        )
        .err()
        .unwrap();
    assert!(err.to_string().contains("at most the domain size"), "{err}");
    let err = circuit
        .h_and_msms_from_rows(
            witness.w(),
            witness.aw(),
            &witness.bw()[1..],
            &mut StageTimings::default(),
        )
        .err()
        .unwrap();
    assert!(err.to_string().contains("one per constraint"), "{err}");
    for err in [
        circuit
            .compute_h(witness.w(), &mut StageTimings::default())
            .err()
            .unwrap(),
        circuit
            .h_and_msms(witness.w(), &mut StageTimings::default())
            .err()
            .unwrap(),
    ] {
        assert!(err.to_string().contains("no constraint matrices"), "{err}");
    }
}

/// A BN254 reader refuses the BLS12-381 files rather than misreading them.
#[test]
fn the_bn254_readers_refuse_bls_files() {
    assert!(
        snarkrs_gnark::GnarkVerifyingKey::<snarkrs_field::Bn254>::read(&toy("vk.bin")).is_err()
    );
    assert!(
        snarkrs_gnark::GnarkProvingKey::<snarkrs_field::Bn254>::read_dump(&toy("pk.dump")).is_err()
    );
    assert!(snarkrs_gnark::proof::read_proof::<snarkrs_field::Bn254>(
        &std::fs::read(toy("proof.bin")).unwrap()
    )
    .is_err());
}
