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
