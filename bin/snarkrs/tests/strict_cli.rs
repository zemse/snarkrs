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
