//! `--strict` on the commands that read what snarkjs accepts but never writes: by default
//! each takes it with a warning on stderr, as snarkjs takes it, and under `--strict` each
//! refuses it with exit 1. Driven through the binary, because the exit status and stderr
//! are the contract.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn scratch(test: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("snarkrs-strict-cli-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn artifacts(name: &str, files: &[&str], test: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts")
        .join(name);
    resources::complete_files(&dir, files, test).then_some(dir)
}

fn snarkrs(dir: &Path, line: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_snarkrs"))
        .args(line.split_whitespace())
        .current_dir(dir)
        .env("SNARKRS_NO_TIPS", "1")
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

#[track_caller]
fn run(dir: &Path, line: &str, code: i32) -> String {
    let o = snarkrs(dir, line);
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(
        o.status.code(),
        Some(code),
        "`{line}`:\n{}{err}",
        String::from_utf8_lossy(&o.stdout),
    );
    err
}

/// A public.json with a leading zero on one signal verifies with a warning and is refused
/// under `--strict`, in both spellings; a proof.json with one likewise. snarkjs' own files
/// pass `--strict`.
#[test]
fn groth16_verify_strict_refuses_leading_zeros() {
    let Some(art) = artifacts(
        "tiny_mul",
        &["vkey.json", "public.json", "proof.json"],
        "groth16_verify_strict_refuses_leading_zeros",
    ) else {
        return;
    };
    let dir = scratch("verify");
    for f in ["vkey.json", "public.json", "proof.json"] {
        std::fs::copy(art.join(f), dir.join(f)).unwrap();
    }
    let public = std::fs::read_to_string(dir.join("public.json")).unwrap();
    std::fs::write(
        dir.join("public0.json"),
        public.replacen("\"3\"", "\"03\"", 1),
    )
    .unwrap();
    let proof = std::fs::read_to_string(dir.join("proof.json")).unwrap();
    std::fs::write(
        dir.join("proof0.json"),
        proof.replacen("\"1\"", "\"01\"", 1),
    )
    .unwrap();

    let e = run(
        &dir,
        "groth16 verify vkey.json public.json proof.json --strict",
        0,
    );
    assert!(!e.contains("leading zeros"), "{e}");
    for (public, proof) in [
        ("public0.json", "proof.json"),
        ("public.json", "proof0.json"),
    ] {
        let e = run(
            &dir,
            &format!("groth16 verify vkey.json {public} {proof}"),
            0,
        );
        assert!(e.contains("leading zeros"), "{public} {proof}: {e}");
        let e = run(
            &dir,
            &format!("groth16 verify vkey.json {public} {proof} --strict"),
            1,
        );
        assert!(e.contains("has leading zeros"), "{public} {proof}: {e}");
        run(&dir, &format!("g16v vkey.json {public} {proof} -strict"), 1);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `from` with an empty section 4, circom's custom-gate list, appended, at `to`. An iden3
/// file's header counts its sections at byte 8, and a section is an id, a u64 size and its
/// bytes.
fn with_custom_gates(from: &Path, to: &Path) {
    let mut bytes = std::fs::read(from).unwrap();
    let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    bytes[8..12].copy_from_slice(&(n + 1).to_le_bytes());
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    std::fs::write(to, bytes).unwrap();
}

/// A circuit with custom gates is set up with a warning, as snarkjs sets it up, and refused
/// under `--strict`, which still sets up one without them.
#[test]
fn groth16_setup_strict_refuses_custom_gates() {
    let Some(art) = artifacts(
        "tiny_mul",
        &["circuit.r1cs"],
        "groth16_setup_strict_refuses_custom_gates",
    ) else {
        return;
    };
    let dir = scratch("setup");
    std::fs::copy(art.join("circuit.r1cs"), dir.join("plain.r1cs")).unwrap();
    with_custom_gates(&dir.join("plain.r1cs"), &dir.join("gates.r1cs"));
    run(&dir, "ptn bn128 4 p0.ptau", 0);
    run(&dir, "pt2 p0.ptau p.ptau", 0);

    let e = run(&dir, "groth16 setup gates.r1cs p.ptau g.zkey", 0);
    assert!(e.contains("has custom gates"), "{e}");
    let e = run(&dir, "groth16 setup gates.r1cs p.ptau gs.zkey --strict", 1);
    assert!(e.contains("--strict refuses it"), "{e}");
    assert!(!dir.join("gs.zkey").exists());
    run(&dir, "g16s gates.r1cs p.ptau gs.zkey -strict", 1);

    let e = run(&dir, "groth16 setup plain.r1cs p.ptau k.zkey --strict", 0);
    assert!(!e.contains("custom gates"), "{e}");
    assert_eq!(
        std::fs::read(dir.join("k.zkey")).unwrap(),
        std::fs::read(dir.join("g.zkey")).unwrap(),
        "the ignored section changed the key"
    );
    std::fs::remove_dir_all(&dir).ok();
}

const HASH: &str = "abababababababababababababababababababababababababababababababab";

/// The verification key and Solidity exports warn on a phase 2 of beacons alone or of no
/// contribution, and refuse it under `--strict`, writing nothing; a key with a contribution
/// exports the same bytes either way.
#[test]
fn verifier_exports_strict_refuse_a_phase2_without_a_contribution() {
    let Some(art) = artifacts(
        "tiny_mul",
        &["circuit.r1cs"],
        "verifier_exports_strict_refuse_a_phase2_without_a_contribution",
    ) else {
        return;
    };
    let dir = scratch("export");
    let r1cs = art.join("circuit.r1cs");
    run(&dir, "ptn bn128 4 p0.ptau", 0);
    run(&dir, "ptc p0.ptau p1.ptau -e=some", 0);
    run(&dir, "pt2 p1.ptau p.ptau", 0);
    run(&dir, &format!("g16s {} p.ptau k0.zkey", r1cs.display()), 0);
    run(&dir, &format!("zkb k0.zkey b.zkey {HASH} 10"), 0);
    run(&dir, "zkc k0.zkey k1.zkey -e=other", 0);

    for (cmd, out) in [
        ("zkey export verificationkey", "vk.json"),
        ("zkey export solidityverifier", "v.sol"),
    ] {
        let e = run(&dir, &format!("{cmd} b.zkey {out}"), 0);
        assert!(
            e.contains("warning: every phase-2 contribution"),
            "{cmd}: {e}"
        );
        std::fs::remove_file(dir.join(out)).unwrap();
        let e = run(&dir, &format!("{cmd} b.zkey {out} --strict"), 1);
        assert!(e.contains("is a beacon"), "{cmd}: {e}");
        assert!(e.contains("--strict refuses it"), "{cmd}: {e}");
        assert!(!dir.join(out).exists(), "{cmd} wrote {out}");

        let e = run(&dir, &format!("{cmd} k0.zkey {out} --allow-unblinded"), 0);
        assert!(e.contains("records no phase-2 contribution"), "{cmd}: {e}");
        std::fs::remove_file(dir.join(out)).unwrap();
        run(
            &dir,
            &format!("{cmd} k0.zkey {out} --allow-unblinded --strict"),
            1,
        );
        assert!(!dir.join(out).exists(), "{cmd} wrote {out}");

        let e = run(&dir, &format!("{cmd} k1.zkey {out}"), 0);
        assert!(!e.contains("warning"), "{cmd}: {e}");
        let plain = std::fs::read(dir.join(out)).unwrap();
        let e = run(&dir, &format!("{cmd} k1.zkey {out} -strict"), 0);
        assert!(!e.contains("warning"), "{cmd}: {e}");
        assert_eq!(std::fs::read(dir.join(out)).unwrap(), plain, "{cmd}");
    }
    run(&dir, "zkev b.zkey vk.json --strict", 1);
    run(&dir, "zkesv b.zkey v.sol --strict", 1);
    std::fs::remove_dir_all(&dir).ok();
}
