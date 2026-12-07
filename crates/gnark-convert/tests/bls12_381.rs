//! The conversions on BLS12-381, where gnark-crypto's domain is not snarkjs': the
//! `toy-bls12-381` gnark key to a zkey that snarkrs and snarkjs prove and gnark's
//! `groth16.Verify` accepts; BLS circom zkeys to gnark keys that snarkrs proves from rows
//! and gnark and snarkjs both accept; dumps and keys rewritten to gnark's bytes through a
//! zkey and back; proofs and keys across the two forms. Each outside verifier skips with a
//! message when its tool is missing, or fails under `G16_REQUIRE_TESTS=1`.

mod common;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use common::*;
use snarkrs_ceremony::CeremonyCurve;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{Bn254, Field, Zero};
use snarkrs_formats::wtns::WitnessOf;
use snarkrs_formats::{ProvingKeyOf, VerifyingKeyOf};
use snarkrs_gnark::proof::{read_proof_of, write_public};
use snarkrs_gnark::{GnarkProvingKeyOf, GnarkVerifyingKeyOf, GnarkWitnessOf};
use snarkrs_gnark_convert::proof::*;
use snarkrs_gnark_convert::to_gnark::{gnark_keys_of, write_dump_of};
use snarkrs_gnark_convert::to_zkey::write_zkey_of;
use snarkrs_gnark_convert::{gnark_rows, zkey_rows, RowMap};
use snarkrs_gnark_solver::GnarkR1csOf;
use snarkrs_groth16::bls_cpu::BlsCpuBackend;
use snarkrs_groth16::json::{
    proof_from_str_of, proof_to_string, public_from_str_of, public_to_string,
};
use snarkrs_groth16::verify::verify;
use snarkrs_groth16::{Backend, StageTimings};
use std::path::{Path, PathBuf};

type Pk = GnarkProvingKeyOf<Bls12_381>;
type Vk = GnarkVerifyingKeyOf<Bls12_381>;
type Zkey = ProvingKeyOf<Bls12_381>;

fn fft() -> &'static <Bls12_381 as CeremonyCurve>::GroupFft<'static> {
    Bls12_381::cpu_group_fft()
}

fn toy_keys() -> (Pk, Vk, GnarkR1csOf<Fr>) {
    let vk = Vk::read(&toy_bls("vk.bin")).unwrap();
    let pk = Pk::read_dump(&toy_bls("pk.dump")).unwrap();
    let r1cs = GnarkR1csOf::<Fr>::read(&toy_bls("circuit.r1cs")).unwrap();
    (pk, vk, r1cs)
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

/// gnark's constraint `c` sits on snarkjs' row `k c`, `k` odd and the same at every size
/// once reduced; on BN254 the map is the identity.
#[test]
fn the_row_map_is_gnarks_root_in_snarkjs_terms() {
    let map = RowMap::new::<Bls12_381>(1 << 12).unwrap();
    assert!(!map.is_identity());
    let k = map.zkey_row(1);
    assert_eq!(k % 2, 1);
    assert_eq!(
        k,
        0xb766bfd & 0xfff,
        "gnark's 2^32-th root is snarkjs' to the 0xb766bfd"
    );
    let (s, g) = (
        snarkrs_field::DomainOf::<Bls12_381>::new(1 << 12).unwrap(),
        snarkrs_field::DomainOf::<Bls12_381>::gnark(1 << 12).unwrap(),
    );
    for c in [0usize, 1, 2, 7, 2070, 4095] {
        assert_eq!(
            g.group_gen().pow([c as u64]),
            s.group_gen().pow([map.zkey_row(c) as u64]),
            "c = {c}"
        );
    }
    assert!(RowMap::new::<Bn254>(1 << 12).unwrap().is_identity());
}

#[test]
fn a_bls_dump_rewrites_to_gnarks_bytes() {
    let bytes = std::fs::read(toy_bls("pk.dump")).unwrap();
    let pk = Pk::from_bytes(&bytes).unwrap();
    let mut out = Vec::new();
    write_dump_of(&pk, &mut out).unwrap();
    assert!(out == bytes, "the rewritten dump differs from gnark's");
    let vk_bytes = std::fs::read(toy_bls("vk.bin")).unwrap();
    let vk = Vk::from_bytes(&vk_bytes).unwrap();
    assert_eq!(gnark_vk(&vk, true), vk_bytes, "WriteTo");
    assert_eq!(
        Vk::from_bytes(&gnark_vk(&vk, false)).unwrap(),
        vk,
        "WriteRawTo"
    );
    let proof_bytes = std::fs::read(toy_bls("proof.bin")).unwrap();
    let proof = read_proof_of::<Bls12_381>(&proof_bytes).unwrap();
    assert_eq!(gnark_proof(&proof, false), proof_bytes, "WriteRawTo");
    let compressed = gnark_proof(&proof, true);
    assert_eq!(compressed.len(), compressed_proof_bytes::<Bls12_381>());
    assert_eq!(
        read_proof_of::<Bls12_381>(&compressed).unwrap(),
        proof,
        "WriteTo"
    );
}

/// gnark to zkey to gnark gives gnark's dump back byte for byte, the row map and the
/// basis change undone exactly.
#[test]
fn bls_gnark_to_zkey_and_back_is_the_identity() {
    let bytes = std::fs::read(toy_bls("pk.dump")).unwrap();
    let (pk, vk, r1cs) = toy_keys();
    let out = scratch("bls-round-trip");
    let zkey = out.join("toy.zkey");
    write_zkey_of(&pk, &vk, &r1cs, &zkey, fft()).unwrap();
    let (back, back_vk) = gnark_keys_of(&Zkey::load(&zkey).unwrap(), fft()).unwrap();
    let mut dump = Vec::new();
    write_dump_of(&back, &mut dump).unwrap();
    assert!(
        dump == bytes,
        "the dump through a zkey differs from gnark's"
    );
    assert_eq!(
        gnark_vk(&back_vk, true),
        std::fs::read(toy_bls("vk.bin")).unwrap()
    );
    std::fs::remove_dir_all(out).unwrap();
}

/// The toy key as a zkey: section 4 holds gnark's rows at their snarkjs places, snarkrs'
/// zkey path proves it and gnark's verifier takes the proof against gnark's own vk.bin;
/// snarkjs proves the same zkey, and that proof passes gnark's verifier too and snarkjs'
/// own against the exported key, which is gnark's key as snarkjs JSON.
#[test]
fn the_bls_toy_zkey_proves_against_gnarks_own_vk() {
    let (pk, vk, r1cs) = toy_keys();
    let out = scratch("bls-toy-zkey");
    let zkey = out.join("toy.zkey");
    let report = write_zkey_of(&pk, &vk, &r1cs, &zkey, fft()).unwrap();
    assert_eq!(report.n_constraints, 2071);
    assert_eq!((report.n_public, report.domain_size), (4, 4096));

    let key = Zkey::load_subgroup_checked(&zkey).unwrap();
    assert!(key.vk.ic == vk.k && key.vk.gamma_g2 == vk.gamma_g2);

    let witness = GnarkWitnessOf::<Bls12_381>::read_dump(&toy_bls("witness.bin")).unwrap();
    let w = witness.w().to_vec();
    let [aw, bw] = zkey_rows(&key, &w);
    let map = RowMap::new::<Bls12_381>(4096).unwrap();
    let nc = witness.n_constraints();
    for c in 0..nc {
        let r = map.zkey_row(c);
        assert!(
            aw[r] == witness.aw()[c] && bw[r] == witness.bw()[c],
            "row {c}"
        );
    }
    let used: std::collections::HashSet<usize> = (0..nc).map(|c| map.zkey_row(c)).collect();
    assert_eq!(used.len(), nc);
    assert!((0..4096)
        .filter(|r| !used.contains(r))
        .all(|r| aw[r].is_zero() && bw[r].is_zero()));
    // And gnark_rows puts them back in gnark's order.
    let [gaw, gbw] = gnark_rows(&key, &w).unwrap();
    assert!(gaw[..nc] == *witness.aw() && gbw[..nc] == *witness.bw());

    let circuit = BlsCpuBackend::new().prepare(key).unwrap();
    let mut rng = StdRng::seed_from_u64(11);
    let proof =
        snarkrs_groth16::prove::prove(&*circuit, &w, &mut rng, &mut StageTimings::default())
            .unwrap();
    let public = witness.public(vk.n_public()).unwrap();
    let public_bin = write(&out, "public.bin", &write_public(public));
    let proof_bin = write(&out, "proof.bin", &gnark_proof(&proof, false));
    if let Some(ok) = gnark_verify_bls(&toy_bls("vk.bin"), &public_bin, &proof_bin) {
        assert!(ok, "gnark refused a proof from the converted BLS zkey");
    }

    // The exported verification key is gnark's key as snarkjs JSON, byte for byte.
    let mut exported = Vec::new();
    snarkrs_formats::export_json::zkey_export_verificationkey(&zkey, &mut exported).unwrap();
    let exported = String::from_utf8(exported).unwrap();
    assert_eq!(exported, snarkjs_vk_of(&vk));
    let vkey_json = write(&out, "vkey.json", exported.as_bytes());
    let public_json = write(&out, "public.json", public_to_string(public).as_bytes());

    // snarkjs proves the same zkey from a .wtns of the gnark witness.
    let wtns = out.join("toy.wtns");
    snarkrs_witness::write_wtns_of(&wtns, &w).unwrap();
    let (sj_proof, sj_public) = (out.join("sj_proof.json"), out.join("sj_public.json"));
    let proved = snarkjs_run(&[
        "groth16".as_ref(),
        "prove".as_ref(),
        zkey.as_os_str(),
        wtns.as_os_str(),
        sj_proof.as_os_str(),
        sj_public.as_os_str(),
    ]);
    if proved == Some(true) {
        let p =
            proof_from_str_of::<Bls12_381>(&std::fs::read_to_string(&sj_proof).unwrap()).unwrap();
        verify(&vk.to_verifying_key(), public, &p).unwrap();
        let bin = write(&out, "snarkjs.bin", &gnark_proof(&p, true));
        if let Some(ok) = gnark_verify_bls(&toy_bls("vk.bin"), &public_bin, &bin) {
            assert!(
                ok,
                "gnark refused snarkjs' proof from the converted BLS zkey"
            );
        }
        if let Some(ok) = snarkjs_verify(&vkey_json, &sj_public, &sj_proof) {
            assert!(ok, "snarkjs refused its own proof against the exported key");
        }
    } else if proved == Some(false) {
        panic!("snarkjs could not prove the converted BLS zkey");
    }
    // snarkrs' proof as snarkjs JSON, against gnark's key as snarkjs JSON.
    let ours = write(&out, "proof.json", proof_to_string(&proof).as_bytes());
    if let Some(ok) = snarkjs_verify(&vkey_json, &public_json, &ours) {
        assert!(
            ok,
            "snarkjs refused snarkrs' proof against the exported key"
        );
    }
    std::fs::remove_dir_all(out).unwrap();
}

/// BLS circom zkeys to gnark keys: snarkrs proves the dump from gnark-order rows of the
/// zkey's section 4, and the proof passes snarkrs' and snarkjs' verifiers against the
/// original `vkey.json`, and gnark's `groth16.Verify` against the exported `vk.bin`.
#[test]
fn bls_circom_zkeys_prove_on_the_gnark_path() {
    for name in ["tiny_mul", "js_1x1_d8"] {
        let files = ["circuit.zkey", "circuit.wtns", "vkey.json", "public.json"];
        let Some(dir) = artifact_bls(name, &files) else {
            continue;
        };
        let zkey = Zkey::load(&dir.join("circuit.zkey")).unwrap();
        let w = WitnessOf::<Bls12_381>::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;
        let [aw, bw] = gnark_rows(&zkey, &w).unwrap();
        let (pk, vk) = gnark_keys_of(&zkey, fft()).unwrap();
        drop(zkey);

        let out = scratch(&format!("bls-from-zkey-{name}"));
        let (dump, vk_bin) = (out.join("pk.dump"), out.join("vk.bin"));
        write_dump_of(
            &pk,
            std::io::BufWriter::new(std::fs::File::create(&dump).unwrap()),
        )
        .unwrap();
        std::fs::write(&vk_bin, gnark_vk(&vk, true)).unwrap();

        let vk = Vk::read(&vk_bin).unwrap();
        let key = Pk::read_dump(&dump).unwrap().into_proving_key(&vk).unwrap();
        let circuit = BlsCpuBackend::new().prepare(key).unwrap();
        let witness = GnarkWitnessOf::<Bls12_381>::from_parts(&w, &aw, &bw).unwrap();
        let mut rng = StdRng::seed_from_u64(5);
        let proof =
            snarkrs_gnark::prove(&*circuit, &witness, &mut rng, &mut StageTimings::default())
                .unwrap();

        let vkey = VerifyingKeyOf::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
        let public_json = std::fs::read_to_string(dir.join("public.json")).unwrap();
        let public = public_from_str_of::<Fr>(&public_json).unwrap();
        verify(&vkey, &public, &proof).unwrap();
        let proof_json = out.join("proof.json");
        std::fs::write(&proof_json, proof_to_string(&proof)).unwrap();
        if let Some(ok) = snarkjs_verify(
            &dir.join("vkey.json"),
            &dir.join("public.json"),
            &proof_json,
        ) {
            assert!(ok, "{name}: snarkjs refused the BLS gnark-path proof");
        }
        let (public_bin, proof_bin) = (out.join("public.bin"), out.join("proof.bin"));
        std::fs::write(&public_bin, write_public(&public)).unwrap();
        std::fs::write(&proof_bin, gnark_proof(&proof, false)).unwrap();
        if let Some(ok) = gnark_verify_bls(&vk_bin, &public_bin, &proof_bin) {
            assert!(ok, "{name}: gnark refused the BLS gnark-path proof");
        }
        std::fs::remove_dir_all(out).unwrap();
    }
}

/// snarkjs' BLS proofs converted to gnark's forms pass gnark's verifier, against the
/// vkey.json converted too; each vkey.json comes back byte for byte through gnark's key.
/// gnark's toy proof as snarkjs JSON passes snarkjs against gnark's key as snarkjs JSON.
#[test]
fn bls_proofs_and_keys_cross_both_ways() {
    for name in ["tiny_mul", "js_1x1_d8"] {
        let files = ["circuit.zkey", "vkey.json", "proof.json", "public.json"];
        let Some(dir) = artifact_bls(name, &files) else {
            continue;
        };
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        let vk = VerifyingKeyOf::<Bls12_381>::from_json_str(&read("vkey.json")).unwrap();
        assert_eq!(
            snarkjs_vk_of(&gnark_vk_from_snarkjs(&vk, None, None)),
            read("vkey.json")
        );
        let proof = proof_from_str_of::<Bls12_381>(&read("proof.json")).unwrap();
        let public = public_from_str_of::<Fr>(&read("public.json")).unwrap();
        verify(&vk, &public, &proof).unwrap();
        let zkey = Zkey::load(&dir.join("circuit.zkey")).unwrap();
        let gvk = gnark_vk_from_snarkjs(&vk, Some(zkey.beta_g1), Some(zkey.delta_g1));
        let out = scratch(&format!("bls-proof-{name}"));
        let vk_bin = write(&out, "vk.bin", &gnark_vk(&gvk, false));
        for (public_bytes, what) in [
            (write_public(&public), "raw public"),
            (gnark_public_witness(&public), "public witness"),
        ] {
            let public_bin = write(&out, "public.bin", &public_bytes);
            for compressed in [false, true] {
                let proof_bin = write(&out, "proof.bin", &gnark_proof(&proof, compressed));
                if let Some(ok) = gnark_verify_bls(&vk_bin, &public_bin, &proof_bin) {
                    assert!(
                        ok,
                        "{name}: gnark refused snarkjs' proof ({what}, {compressed})"
                    );
                }
            }
        }
        assert_eq!(
            read_gnark_public_witness_of::<Bls12_381>(&gnark_public_witness(&public)).unwrap(),
            public
        );
        std::fs::remove_dir_all(out).unwrap();
    }

    let vk = Vk::read(&toy_bls("vk.bin")).unwrap();
    let proof = read_proof_of::<Bls12_381>(&std::fs::read(toy_bls("proof.bin")).unwrap()).unwrap();
    let witness = GnarkWitnessOf::<Bls12_381>::read_dump(&toy_bls("witness.bin")).unwrap();
    let public = witness.public(vk.n_public()).unwrap();
    let out = scratch("bls-gnark-proof");
    let vkey = write(&out, "vkey.json", snarkjs_vk_of(&vk).as_bytes());
    let public_json = write(&out, "public.json", public_to_string(public).as_bytes());
    let proof_json = write(&out, "proof.json", proof_to_string(&proof).as_bytes());
    if let Some(ok) = snarkjs_verify(&vkey, &public_json, &proof_json) {
        assert!(ok, "snarkjs refused gnark's BLS proof");
    }
    // And it is a real check: another public input is refused.
    let mut other = public.to_vec();
    other[0] += Fr::ONE;
    let other_json = write(&out, "other.json", public_to_string(&other).as_bytes());
    if let Some(ok) = snarkjs_verify(&vkey, &other_json, &proof_json) {
        assert!(
            !ok,
            "snarkjs accepted gnark's BLS proof under a wrong input"
        );
    }
    std::fs::remove_dir_all(out).unwrap();
}

/// The generic snarkjs JSON of a BN254 key is the BN254 writer's, byte for byte.
#[test]
fn the_generic_vk_text_is_bn254s_on_bn254() {
    let vk = snarkrs_gnark::GnarkVerifyingKey::read(&toy("vk.bin")).unwrap();
    assert_eq!(snarkjs_vk_of(&vk), snarkjs_vk(&vk));
}
