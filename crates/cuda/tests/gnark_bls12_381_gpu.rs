//! BLS12-381 gnark keys on a real NVIDIA device: `bls-cuda`'s rows path against `bls-cpu`'s,
//! point for point, and its proofs through snarkrs' verifier, with the bytes gnark's own
//! `groth16.Verify` takes written out for it.
//!
//! `bls-cpu` is the oracle, as in `gnark_gpu.rs`: its gnark path passes gnark's verifier
//! (`crates/gnark/tests/prove_bls12_381.rs`). It folds H into L, so the two are compared
//! with `l_g1 + h_g1` together. Two kinds of key: gnark's own `toy-bls12-381`, and BLS circom
//! zkeys converted to gnark keys (`snarkrs_gnark_convert::to_gnark`), proved from their rows
//! in gnark's order, which reach sizes the toy does not.
//!
//! `G16_GNARK_OUT=<dir>` keeps each proof as `<case>/{vk,public,proof}.bin` for
//! `go run . -curve bls12-381 verify` on a machine with Go; with `go` on `PATH` the test
//! runs it itself. `G16_GNARK_HARNESS` and `G16_BLS_ARTIFACTS` find the fixtures from a
//! binary shipped to another machine. Without a device every test skips with a line on
//! stderr, or fails under `G16_REQUIRE_TESTS=1`.

#![cfg(feature = "cuda")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::Command;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_ceremony::CeremonyCurve;
use snarkrs_cuda::bls12_381::BlsCudaBackend;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{CurveGroup, Field};
use snarkrs_formats::wtns::WitnessOf;
use snarkrs_formats::ProvingKeyOf;
use snarkrs_gnark::proof::write_public;
use snarkrs_gnark::{GnarkProvingKeyOf, GnarkVerifyingKeyOf, GnarkWitnessOf};
use snarkrs_gnark_convert::gnark_rows;
use snarkrs_gnark_convert::proof::{gnark_proof, gnark_vk};
use snarkrs_gnark_convert::to_gnark::{gnark_keys_of, write_dump_of};
use snarkrs_groth16::bls_cpu::BlsCpuBackend;
use snarkrs_groth16::verify::verify;
use snarkrs_groth16::{Backend, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};

type Vk = GnarkVerifyingKeyOf<Bls12_381>;
type Pk = GnarkProvingKeyOf<Bls12_381>;

fn harness() -> PathBuf {
    std::env::var_os("G16_GNARK_HARNESS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test-support/gnark")
        })
}

fn toy(name: &str) -> PathBuf {
    harness().join("toy-bls12-381").join(name)
}

fn artifacts() -> PathBuf {
    std::env::var_os("G16_BLS_ARTIFACTS").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381"),
        PathBuf::from,
    )
}

fn backend() -> Option<BlsCudaBackend> {
    match BlsCudaBackend::new() {
        Ok(b) => Some(b),
        Err(e) => {
            resources::skip(format_args!("bls-cuda gnark test, no usable device: {e}"));
            None
        }
    }
}

fn toy_key() -> (ProvingKeyOf<Bls12_381>, Vk) {
    let vk = Vk::read(&toy("vk.bin")).unwrap();
    let pk = Pk::read_dump(&toy("pk.dump"))
        .unwrap()
        .into_proving_key(&vk)
        .unwrap();
    (pk, vk)
}

fn rows(
    c: &dyn PreparedCircuit<Bls12_381>,
    w: &GnarkWitnessOf<'_, Bls12_381>,
) -> MsmOutputsOf<Bls12_381> {
    c.h_and_msms_from_rows(w.w(), w.aw(), w.bw(), &mut StageTimings::default())
        .unwrap()
}

fn assert_same(got: &MsmOutputsOf<Bls12_381>, want: &MsmOutputsOf<Bls12_381>, what: &str) {
    assert_eq!(got.a_g1.into_affine(), want.a_g1.into_affine(), "{what}: A");
    assert_eq!(
        got.b_g2.into_affine(),
        want.b_g2.into_affine(),
        "{what}: B2"
    );
    assert_eq!(
        got.b_g1.into_affine(),
        want.b_g1.into_affine(),
        "{what}: B1"
    );
    assert_eq!(
        (got.l_g1 + got.h_g1).into_affine(),
        (want.l_g1 + want.h_g1).into_affine(),
        "{what}: L + H"
    );
}

/// Where a case's gnark files go: `G16_GNARK_OUT/<case>`, or a scratch directory removed
/// after the test.
fn out_dir(case: &str) -> (PathBuf, bool) {
    match std::env::var_os("G16_GNARK_OUT") {
        Some(d) => (PathBuf::from(d).join(case), true),
        None => (
            std::env::temp_dir().join(format!("bls-cuda-gnark-{case}-{}", std::process::id())),
            false,
        ),
    }
}

/// `go run . -curve bls12-381 verify` in the harness: `Some(true)` when gnark accepts,
/// `None` without Go.
fn gnark_verify(dir: &Path) -> Option<bool> {
    if Command::new("go").arg("version").output().is_err() {
        resources::skip("gnark verify: no `go` on PATH; verify the kept files elsewhere");
        return None;
    }
    let out = Command::new("go")
        .current_dir(harness())
        .args(["run", ".", "-curve", "bls12-381", "verify"])
        .arg(dir.join("vk.bin"))
        .arg(dir.join("public.bin"))
        .arg(dir.join("proof.bin"))
        .output()
        .expect("go run");
    Some(out.status.success())
}

/// Proves `w` on `circuit` (checked against `vk` inside `snarkrs_gnark::prove`), checks the
/// proof against `vk` again, and writes the three files gnark's verifier reads.
fn prove_and_keep(
    case: &str,
    circuit: &dyn PreparedCircuit<Bls12_381>,
    vk: &Vk,
    vk_bin: &[u8],
    w: &GnarkWitnessOf<'_, Bls12_381>,
) {
    let mut rng = StdRng::seed_from_u64(31);
    let proof = snarkrs_gnark::prove(circuit, w, &mut rng, &mut StageTimings::default()).unwrap();
    let public = w.public(vk.n_public()).unwrap();
    verify(&vk.to_verifying_key(), public, &proof).unwrap();
    let (dir, keep) = out_dir(case);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("vk.bin"), vk_bin).unwrap();
    std::fs::write(dir.join("public.bin"), write_public(public)).unwrap();
    std::fs::write(dir.join("proof.bin"), gnark_proof(&proof, false)).unwrap();
    if let Some(ok) = gnark_verify(&dir) {
        assert!(
            ok,
            "{case}: gnark's groth16.Verify refused the bls-cuda proof"
        );
    }
    if !keep {
        std::fs::remove_dir_all(dir).ok();
    }
}

/// gnark's toy key: the rows path gives bls-cpu's points (twice, the second on pooled
/// scratch), its proof verifies, a tampered witness does not prove, and the zkey path and
/// bad row counts are refused.
#[test]
fn the_toy_key_proves_as_bls_cpu_does() {
    let Some(b) = backend() else { return };
    let (pk, vk) = toy_key();
    let witness = GnarkWitnessOf::<Bls12_381>::read_dump(&toy("witness.bin")).unwrap();
    let want = rows(
        &*BlsCpuBackend::new().prepare(toy_key().0).unwrap(),
        &witness,
    );
    let circuit = b.prepare_circuit(pk).unwrap();
    for (share, plan) in [
        (None, None),
        (Some(0), Some(false)),
        (Some(500), Some(true)),
    ] {
        circuit.pin_g2_share(share);
        circuit.pin_grouping(plan);
        for k in 0..2 {
            assert_same(
                &rows(&circuit, &witness),
                &want,
                &format!("toy, share {share:?}, grouped {plan:?}, run {k}"),
            );
        }
    }
    circuit.pin_g2_share(None);
    circuit.pin_grouping(None);
    prove_and_keep(
        "toy-bls12-381",
        &circuit,
        &vk,
        &std::fs::read(toy("vk.bin")).unwrap(),
        &witness,
    );

    let mut rng = StdRng::seed_from_u64(8);
    let n = witness.w().len();
    let (mut w, mut aw) = (witness.w().to_vec(), witness.aw().to_vec());
    w[n - 1] += Fr::ONE;
    aw[0] += Fr::ONE;
    for (what, w, aw) in [
        ("private wire", &w[..], witness.aw()),
        ("A.w row", witness.w(), &aw[..]),
    ] {
        let t = GnarkWitnessOf::<Bls12_381>::from_parts(w, aw, witness.bw()).unwrap();
        let got = snarkrs_gnark::prove(&circuit, &t, &mut rng, &mut StageTimings::default());
        assert!(
            matches!(got, Err(ProveError::SelfVerify(_))),
            "{what}: {:?}",
            got.map(|_| ())
        );
    }

    let mut t = StageTimings::default();
    for err in [
        circuit.compute_h(witness.w(), &mut t).err().unwrap(),
        circuit.h_and_msms(witness.w(), &mut t).err().unwrap(),
    ] {
        assert!(err.to_string().contains("no constraint matrices"), "{err}");
    }
    let too_many = vec![Fr::ONE; circuit.domain_size() + 1];
    let err = circuit
        .h_and_msms_from_rows(witness.w(), &too_many, &too_many, &mut t)
        .err()
        .unwrap();
    assert!(err.to_string().contains("at most the domain size"), "{err}");
}

/// BLS circom zkeys converted to gnark keys, proved from their rows in gnark's order: the
/// rows path gives bls-cpu's points, and the proof verifies against the converted vk.
/// `G16_BLS_GNARK_CASES` (comma separated) replaces the default list.
#[test]
fn converted_circom_keys_prove_as_bls_cpu_does() {
    let Some(b) = backend() else { return };
    let cases = std::env::var("G16_BLS_GNARK_CASES")
        .unwrap_or_else(|_| "tiny_mul,js_1x1_d8,js_2x2_d16".into());
    for name in cases.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let dir = artifacts().join(name);
        if !dir.join("circuit.zkey").is_file() {
            resources::skip(format_args!("no {}", dir.display()));
            continue;
        }
        let zkey = ProvingKeyOf::<Bls12_381>::load(&dir.join("circuit.zkey")).unwrap();
        let w = WitnessOf::<Bls12_381>::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;
        let [aw, bw] = gnark_rows(&zkey, &w).unwrap();
        let t = std::time::Instant::now();
        let (gpk, gvk) = gnark_keys_of(&zkey, Bls12_381::cpu_group_fft()).unwrap();
        eprintln!("{name}: converted in {:.1} s", t.elapsed().as_secs_f64());
        drop(zkey);
        let vk_bin = gnark_vk(&gvk, false);
        let vk = Vk::from_bytes(&vk_bin).unwrap();
        // Through a dump on disk, read once per backend.
        let (out, keep) = out_dir(&format!("from-zkey-{name}"));
        std::fs::create_dir_all(&out).unwrap();
        let dump = out.join("pk.dump");
        write_dump_of(
            &gpk,
            std::io::BufWriter::new(std::fs::File::create(&dump).unwrap()),
        )
        .unwrap();
        drop(gpk);
        let key = || Pk::read_dump(&dump).unwrap().into_proving_key(&vk).unwrap();
        let witness = GnarkWitnessOf::<Bls12_381>::from_parts(&w, &aw, &bw).unwrap();

        let want = rows(&*BlsCpuBackend::new().prepare(key()).unwrap(), &witness);
        let circuit = b.prepare_circuit(key()).unwrap();
        if !keep {
            std::fs::remove_file(&dump).ok();
        }
        for k in 0..3 {
            assert_same(
                &rows(&circuit, &witness),
                &want,
                &format!("{name}, run {k}"),
            );
        }
        prove_and_keep(
            &format!("from-zkey-{name}"),
            &circuit,
            &vk,
            &vk_bin,
            &witness,
        );
        eprintln!("{name}: same as bls-cpu, proof verifies");
    }
}
