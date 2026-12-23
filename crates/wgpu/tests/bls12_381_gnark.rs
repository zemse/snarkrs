//! gnark keys on the BLS12-381 WebGPU prover, with `bls-cpu` as the oracle: stages 1 to 9
//! from A.w and B.w rows give the CPU's five MSM results on the `toy-bls12-381` dump and on
//! BLS circom zkeys converted to gnark keys, B in G2 on the CPU pool and on the device, a
//! zkey proved from its own rows gives the CPU's too, and the proofs pass gnark's
//! `groth16.Verify` (`go run . -curve bls12-381 verify` through `test-support/gnark`),
//! which refuses one under another public input. Each outside verifier skips with a
//! message when its tool is missing, or fails under `G16_REQUIRE_TESTS=1`.

#[path = "../../gnark-convert/tests/common/mod.rs"]
mod common;

use std::sync::Mutex;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use common::*;
use snarkrs_ceremony::CeremonyCurve;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{CurveGroup, Field};
use snarkrs_formats::wtns::Witness;
use snarkrs_formats::{ProvingKey, VerifyingKey};
use snarkrs_gnark::proof::write_public;
use snarkrs_gnark::{GnarkProvingKey, GnarkVerifyingKey, GnarkWitness};
use snarkrs_gnark_convert::proof::{gnark_proof, gnark_vk};
use snarkrs_gnark_convert::to_gnark::{gnark_keys, write_dump};
use snarkrs_gnark_convert::{gnark_rows, zkey_rows};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::verify::verify;
use snarkrs_groth16::{Backend, MsmOutputs, PreparedCircuit, ProveError, StageTimings};
use snarkrs_wgpu::bls12_381::BlsWgpuProver;

type Pk = GnarkProvingKey<Bls12_381>;
type Vk = GnarkVerifyingKey<Bls12_381>;
type Zkey = ProvingKey<Bls12_381>;
type Circuit = Box<dyn PreparedCircuit<Bls12_381>>;

fn rows(
    c: &dyn PreparedCircuit<Bls12_381>,
    w: &[Fr],
    aw: &[Fr],
    bw: &[Fr],
) -> MsmOutputs<Bls12_381> {
    c.h_and_msms_from_rows(w, aw, bw, &mut StageTimings::default())
        .unwrap()
}

/// The five results as points, H and L summed: `bls-cpu` merges them into `l_g1`.
fn assert_same(got: &MsmOutputs<Bls12_381>, want: &MsmOutputs<Bls12_381>, what: &str) {
    assert_eq!(got.a_g1.into_affine(), want.a_g1.into_affine(), "{what}: A");
    assert_eq!(
        got.b_g1.into_affine(),
        want.b_g1.into_affine(),
        "{what}: B in G1"
    );
    assert_eq!(
        got.b_g2.into_affine(),
        want.b_g2.into_affine(),
        "{what}: B in G2"
    );
    assert_eq!(
        (got.l_g1 + got.h_g1).into_affine(),
        (want.l_g1 + want.h_g1).into_affine(),
        "{what}: H + L"
    );
}

/// Serialises setting `G16_WGPU_CPU_G2` with building a prover on it: the tests here run in
/// parallel and want different values.
static ENV: Mutex<()> = Mutex::new(());

/// `build` with `G16_WGPU_CPU_G2` set to `cpu_g2`, under [`ENV`].
fn with_cpu_g2<T>(cpu_g2: bool, build: impl FnOnce() -> T) -> T {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: every write of it in this file is under `ENV`, and the backend reads it only
    // while a prover is built; the value only steers B in G2.
    unsafe { std::env::set_var("G16_WGPU_CPU_G2", if cpu_g2 { "1" } else { "0" }) };
    build()
}

fn prover(cpu_g2: bool) -> BlsWgpuProver {
    let p = with_cpu_g2(cpu_g2, || BlsWgpuProver::new().unwrap());
    assert_eq!(p.g2_on_device(), !cpu_g2);
    p
}

fn toy_circuits(wgpu: &BlsWgpuProver) -> (Circuit, Circuit, Vk) {
    let vk = Vk::read(&toy_bls("vk.bin")).unwrap();
    let key = || {
        Pk::read_dump(&toy_bls("pk.dump"))
            .unwrap()
            .into_proving_key(&vk)
            .unwrap()
    };
    let gpu = wgpu.prepare(key()).unwrap();
    let cpu = CpuBackend::<Bls12_381>::new().prepare(key()).unwrap();
    (gpu, cpu, vk)
}

/// gnark's toy key: the rows path equals `bls-cpu`'s twice, B in G2 on the CPU pool and on
/// the device, and a wgpu proof passes gnark's verifier and snarkrs', but not under another
/// input.
#[test]
fn the_toy_key_proves_on_wgpu() {
    for cpu_g2 in [true, false] {
        toy_key_proves(cpu_g2);
    }
}

fn toy_key_proves(cpu_g2: bool) {
    let wgpu = prover(cpu_g2);
    let (gpu, cpu, vk) = toy_circuits(&wgpu);
    let witness = GnarkWitness::<Bls12_381>::read_dump(&toy_bls("witness.bin")).unwrap();
    let (w, aw, bw) = (witness.w(), witness.aw(), witness.bw());
    let want = rows(&*cpu, w, aw, bw);
    assert_same(&rows(&*gpu, w, aw, bw), &want, "toy");
    assert_same(&rows(&*gpu, w, aw, bw), &want, "toy again");

    let mut rng = StdRng::seed_from_u64(11);
    let proof =
        snarkrs_gnark::prove(&*gpu, &witness, &mut rng, &mut StageTimings::default()).unwrap();
    let public = witness.public(vk.n_public()).unwrap();
    verify(&vk.to_verifying_key(), public, &proof).unwrap();

    let dir = scratch(&format!("wgpu-toy-{cpu_g2}"));
    let (public_bin, proof_bin) = (dir.join("public.bin"), dir.join("proof.bin"));
    std::fs::write(&public_bin, write_public(public)).unwrap();
    std::fs::write(&proof_bin, snarkrs_gnark::proof::write_proof(&proof)).unwrap();
    if let Some(ok) = gnark_verify_bls(&toy_bls("vk.bin"), &public_bin, &proof_bin) {
        assert!(ok, "gnark's groth16.Verify rejected the wgpu proof");
        let mut other = public.to_vec();
        other[0] += Fr::ONE;
        std::fs::write(&public_bin, write_public(&other)).unwrap();
        let refused = gnark_verify_bls(&toy_bls("vk.bin"), &public_bin, &proof_bin);
        assert_eq!(refused, Some(false), "gnark accepted a wrong public input");
    }
    std::fs::remove_dir_all(dir).ok();
}

/// The toy key under constant work: the rows path equals `bls-cpu`'s, and the proof passes
/// gnark's verifier.
#[test]
fn the_toy_key_proves_on_wgpu_under_constant_work() {
    let wgpu = with_cpu_g2(true, || BlsWgpuProver::constant_work().unwrap());
    let (gpu, cpu, vk) = toy_circuits(&wgpu);
    let witness = GnarkWitness::<Bls12_381>::read_dump(&toy_bls("witness.bin")).unwrap();
    let (w, aw, bw) = (witness.w(), witness.aw(), witness.bw());
    assert_same(&rows(&*gpu, w, aw, bw), &rows(&*cpu, w, aw, bw), "toy");
    let mut rng = StdRng::seed_from_u64(14);
    let proof =
        snarkrs_gnark::prove(&*gpu, &witness, &mut rng, &mut StageTimings::default()).unwrap();
    let public = witness.public(vk.n_public()).unwrap();
    verify(&vk.to_verifying_key(), public, &proof).unwrap();
    let dir = scratch("wgpu-toy-cw");
    let (public_bin, proof_bin) = (dir.join("public.bin"), dir.join("proof.bin"));
    std::fs::write(&public_bin, write_public(public)).unwrap();
    std::fs::write(&proof_bin, snarkrs_gnark::proof::write_proof(&proof)).unwrap();
    if let Some(ok) = gnark_verify_bls(&toy_bls("vk.bin"), &public_bin, &proof_bin) {
        assert!(
            ok,
            "gnark's groth16.Verify rejected the constant-work wgpu proof"
        );
    }
    std::fs::remove_dir_all(dir).ok();
}

/// What a gnark key refuses on wgpu, as on `bls-cpu`: the zkey paths (no matrices), rows
/// past the domain or of two lengths; and a tampered row or wire does not prove.
#[test]
fn what_a_gnark_key_refuses_on_wgpu() {
    let wgpu = prover(true);
    let (gpu, _, _) = toy_circuits(&wgpu);
    let witness = GnarkWitness::<Bls12_381>::read_dump(&toy_bls("witness.bin")).unwrap();
    let w = witness.w();
    let mut t = StageTimings::default();
    for err in [
        gpu.compute_h(w, &mut t).err().unwrap(),
        gpu.h_and_msms(w, &mut t).err().unwrap(),
    ] {
        assert!(err.to_string().contains("no constraint matrices"), "{err}");
    }
    let too_many = vec![Fr::ONE; gpu.domain_size() + 1];
    let err = gpu
        .h_and_msms_from_rows(w, &too_many, &too_many, &mut t)
        .err()
        .unwrap();
    assert!(err.to_string().contains("at most the domain size"), "{err}");
    let err = gpu
        .h_and_msms_from_rows(w, witness.aw(), &witness.bw()[1..], &mut t)
        .err()
        .unwrap();
    assert!(err.to_string().contains("one per constraint"), "{err}");

    let mut rng = StdRng::seed_from_u64(12);
    let n = w.len();
    for (what, wire, row_a) in [
        ("private wire", Some(n - 1), None),
        ("A.w row", None, Some(0)),
    ] {
        let (mut w, mut aw) = (w.to_vec(), witness.aw().to_vec());
        if let Some(i) = wire {
            w[i] += Fr::ONE;
        }
        if let Some(i) = row_a {
            aw[i] += Fr::ONE;
        }
        let tampered = GnarkWitness::<Bls12_381>::from_parts(&w, &aw, witness.bw()).unwrap();
        let got = snarkrs_gnark::prove(&*gpu, &tampered, &mut rng, &mut t);
        assert!(
            matches!(
                got,
                Err(ProveError::SelfVerify(_)) | Err(ProveError::Backend { .. })
            ),
            "{what}: {:?}",
            got.map(|_| ())
        );
    }
}

/// BLS circom zkeys: each proved from its own rows on wgpu gives the CPU's points, and as
/// a gnark key (rows in gnark's order) too; the wgpu proof of the gnark key passes
/// snarkrs' verifier against the original `vkey.json` and gnark's against the exported
/// `vk.bin`.
#[test]
fn bls_circom_zkeys_prove_on_wgpus_gnark_path() {
    let wgpu = prover(true);
    let fft = Bls12_381::cpu_group_fft();
    for name in ["tiny_mul", "js_1x1_d8", "js_2x2_d16", "js_8x8_d32"] {
        let files = ["circuit.zkey", "circuit.wtns", "vkey.json", "public.json"];
        let Some(dir) = artifact_bls(name, &files) else {
            continue;
        };
        let zkey = || Zkey::load_unchecked(&dir.join("circuit.zkey")).unwrap();
        let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;

        // The zkey from its own rows.
        let z = zkey();
        let [zaw, zbw] = zkey_rows(&z, &w);
        let cpu = CpuBackend::<Bls12_381>::new().prepare(zkey()).unwrap();
        let gpu = wgpu.prepare(z).unwrap();
        let want = rows(&*cpu, &w, &zaw, &zbw);
        assert_same(&rows(&*gpu, &w, &zaw, &zbw), &want, name);
        let mut t = StageTimings::default();
        assert_same(&gpu.h_and_msms(&w, &mut t).unwrap(), &want, name);
        drop((cpu, gpu));

        // The zkey as a gnark key.
        let z = zkey();
        let [aw, bw] = gnark_rows(&z, &w).unwrap();
        let (pk, vk) = gnark_keys(&z, fft).unwrap();
        drop(z);
        let out = scratch(&format!("wgpu-bls-from-zkey-{name}"));
        let (dump, vk_bin) = (out.join("pk.dump"), out.join("vk.bin"));
        write_dump(
            &pk,
            std::io::BufWriter::new(std::fs::File::create(&dump).unwrap()),
        )
        .unwrap();
        std::fs::write(&vk_bin, gnark_vk(&vk, true)).unwrap();
        let vk = Vk::read(&vk_bin).unwrap();
        let key = || Pk::read_dump(&dump).unwrap().into_proving_key(&vk).unwrap();
        let cpu = CpuBackend::<Bls12_381>::new().prepare(key()).unwrap();
        let gpu = wgpu.prepare(key()).unwrap();
        let want = rows(&*cpu, &w, &aw, &bw);
        assert_same(
            &rows(&*gpu, &w, &aw, &bw),
            &want,
            &format!("{name} as gnark"),
        );

        let witness = GnarkWitness::<Bls12_381>::from_parts(&w, &aw, &bw).unwrap();
        let mut rng = StdRng::seed_from_u64(13);
        let proof =
            snarkrs_gnark::prove(&*gpu, &witness, &mut rng, &mut StageTimings::default()).unwrap();
        let vkey = VerifyingKey::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
        let public = snarkrs_groth16::json::public_from_str::<Fr>(
            &std::fs::read_to_string(dir.join("public.json")).unwrap(),
        )
        .unwrap();
        verify(&vkey, &public, &proof).unwrap();
        let (public_bin, proof_bin) = (out.join("public.bin"), out.join("proof.bin"));
        std::fs::write(&public_bin, write_public(&public)).unwrap();
        std::fs::write(&proof_bin, gnark_proof(&proof, false)).unwrap();
        if let Some(ok) = gnark_verify_bls(&vk_bin, &public_bin, &proof_bin) {
            assert!(
                ok,
                "{name}: gnark refused the wgpu proof of the converted key"
            );
        }
        std::fs::remove_dir_all(out).ok();
        eprintln!("{name}: wgpu rows path equals bls-cpu's, zkey and gnark key");
    }
}

/// Median milliseconds of stages 1 to 9 from rows on a converted gnark key, wgpu (B in G2
/// on the device and on the CPU pool) against `bls-cpu`, `G16_BLS_REPS` interleaved rounds
/// after two warm ones, on `G16_BLS_ONLY` (default js_8x8_d32). A measurement, not a check;
/// ignored by default. Take the bench lock first.
#[test]
#[ignore]
fn gnark_key_timing() {
    let reps: usize = std::env::var("G16_BLS_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let name = std::env::var("G16_BLS_ONLY").unwrap_or_else(|_| "js_8x8_d32".into());
    let Some(dir) = artifact_bls(&name, &["circuit.zkey", "circuit.wtns"]) else {
        return;
    };
    let z = Zkey::load_unchecked(&dir.join("circuit.zkey")).unwrap();
    let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns"))
        .unwrap()
        .0;
    let [aw, bw] = gnark_rows(&z, &w).unwrap();
    let (pk, vk) = gnark_keys(&z, Bls12_381::cpu_group_fft()).unwrap();
    drop(z);
    let out = scratch(&format!("wgpu-gnark-timing-{name}"));
    let (dump, vk_bin) = (out.join("pk.dump"), out.join("vk.bin"));
    write_dump(
        &pk,
        std::io::BufWriter::new(std::fs::File::create(&dump).unwrap()),
    )
    .unwrap();
    std::fs::write(&vk_bin, gnark_vk(&vk, true)).unwrap();
    let vk = Vk::read(&vk_bin).unwrap();
    let key = || Pk::read_dump(&dump).unwrap().into_proving_key(&vk).unwrap();
    let (on_device, on_pool) = (prover(false), prover(true));
    let circuits: [(&str, Circuit); 3] = [
        ("bls-wgpu (B-G2 device)", on_device.prepare(key()).unwrap()),
        ("bls-wgpu (B-G2 pool)", on_pool.prepare(key()).unwrap()),
        (
            "bls-cpu",
            CpuBackend::<Bls12_381>::new().prepare(key()).unwrap(),
        ),
    ];
    std::fs::remove_dir_all(out).ok();
    let mut times = vec![Vec::new(); circuits.len()];
    for round in 0..reps + 2 {
        for (i, (_, c)) in circuits.iter().enumerate() {
            let start = std::time::Instant::now();
            rows(&**c, &w, &aw, &bw);
            if round >= 2 {
                times[i].push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    for ((what, _), t) in circuits.iter().zip(&mut times) {
        t.sort_by(f64::total_cmp);
        eprintln!(
            "{name} as a gnark key, {what}: median {:.1} ms (min {:.1}, max {:.1})",
            t[t.len() / 2],
            t[0],
            t[t.len() - 1]
        );
    }
}
