//! `zkey export verificationkey` and `zkey export solidityverifier` refuse a key with no
//! phase-2 contribution, on both curves.
//!
//! Such a key has `gamma_2 == delta_2`, and any verifier built from it accepts `A = alpha`,
//! `B = beta`, `C = -L` for every public input. `groth16 prove` already refused it; the
//! exports wrote it out, exit 0. snarkjs 0.7.6 still exports it, so this is a deliberate
//! divergence, and `--allow-unblinded` is the development escape. A contributed key exports
//! exactly as before, with or without the flag.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const EXPORTS: [&str; 2] = ["verificationkey", "solidityverifier"];

fn artifact(root: &str, name: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench")
        .join(root)
        .join(name);
    dir.join("circuit.zkey").is_file().then_some(dir)
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-unblinded-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn snarkrs(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_snarkrs"))
        .args(args)
        .current_dir(dir)
        .env("SNARKRS_NO_TIPS", "1")
        .output()
        .unwrap()
}

fn said(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// Each export refuses `zkey`, exit 1, says why and writes nothing; with `--allow-unblinded`
/// it writes the file.
fn refuses_unless_allowed(dir: &Path, zkey: &Path) {
    let zkey = zkey.to_str().unwrap();
    for what in EXPORTS {
        let out = format!("refused.{what}");
        let o = snarkrs(dir, &["zkey", "export", what, zkey, &out]);
        assert_eq!(o.status.code(), Some(1), "{what} {zkey}: {}", said(&o));
        assert!(
            said(&o).contains("gamma_g2 equals delta_g2") && said(&o).contains("--allow-unblinded"),
            "{what} {zkey}: the error did not name the problem: {}",
            said(&o)
        );
        assert!(
            !dir.join(&out).exists(),
            "{what} {zkey}: a refused export wrote {out}"
        );

        let out = format!("allowed.{what}");
        let o = snarkrs(
            dir,
            &["zkey", "export", what, zkey, &out, "--allow-unblinded"],
        );
        assert!(
            o.status.success(),
            "{what} {zkey} --allow-unblinded: {}",
            said(&o)
        );
        assert!(dir.join(&out).is_file(), "{what} {zkey}: nothing written");
    }
}

/// A contributed key exports with and without the flag, the same bytes both ways.
fn contributed_exports_unchanged(dir: &Path, zkey: &Path) -> Vec<Vec<u8>> {
    let zkey = zkey.to_str().unwrap();
    EXPORTS
        .iter()
        .map(|what| {
            let plain = format!("plain.{what}");
            let o = snarkrs(dir, &["zkey", "export", what, zkey, &plain]);
            assert!(o.status.success(), "{what} {zkey}: {}", said(&o));
            let flagged = format!("flagged.{what}");
            let o = snarkrs(
                dir,
                &["zkey", "export", what, zkey, &flagged, "--allow-unblinded"],
            );
            assert!(
                o.status.success(),
                "{what} {zkey} --allow-unblinded: {}",
                said(&o)
            );
            let bytes = std::fs::read(dir.join(&plain)).unwrap();
            assert_eq!(
                bytes,
                std::fs::read(dir.join(&flagged)).unwrap(),
                "{what} {zkey}: the flag changed a contributed key's export"
            );
            bytes
        })
        .collect()
}

/// `tiny_mul/c0.zkey` is the BN254 setup output before any contribution.
#[test]
fn bn254_pre_contribution_key_is_refused() {
    let Some(tiny) = artifact("artifacts", "tiny_mul") else {
        resources::skip("unblinded_export: no BN254 tiny_mul");
        return;
    };
    let c0 = tiny.join("c0.zkey");
    if !c0.is_file() {
        resources::skip("unblinded_export: no tiny_mul/c0.zkey");
        return;
    }
    let dir = scratch("bn254");
    refuses_unless_allowed(&dir, &c0);

    // The checked-in vkey.json is snarkjs 0.7.6's export of the contributed key.
    let got = contributed_exports_unchanged(&dir, &tiny.join("circuit.zkey"));
    assert_eq!(got[0], std::fs::read(tiny.join("vkey.json")).unwrap());
    std::fs::remove_dir_all(&dir).ok();
}

/// No BLS12-381 pre-contribution key is checked in, so this makes one: a fresh ptau, prepared,
/// then `groth16 setup`. One contribution later the same key exports.
#[test]
fn bls12_381_pre_contribution_key_is_refused() {
    let Some(tiny) = artifact("artifacts-bls12381", "tiny_mul") else {
        resources::skip("unblinded_export: no BLS12-381 tiny_mul");
        return;
    };
    let dir = scratch("bls12_381");
    let r1cs = tiny.join("circuit.r1cs");
    for args in [
        &["powersoftau", "new", "bls12381", "4", "pot_0000.ptau"][..],
        &[
            "powersoftau",
            "prepare",
            "phase2",
            "pot_0000.ptau",
            "pot_final.ptau",
        ],
        &[
            "groth16",
            "setup",
            r1cs.to_str().unwrap(),
            "pot_final.ptau",
            "c0.zkey",
        ],
        &[
            "zkey",
            "contribute",
            "c0.zkey",
            "c1.zkey",
            "--name=First",
            "-e=some",
        ],
    ] {
        let o = snarkrs(&dir, args);
        assert!(o.status.success(), "{args:?}: {}", said(&o));
    }
    refuses_unless_allowed(&dir, &dir.join("c0.zkey"));
    contributed_exports_unchanged(&dir, &dir.join("c1.zkey"));

    let got = contributed_exports_unchanged(&dir, &tiny.join("circuit.zkey"));
    assert_eq!(got[0], std::fs::read(tiny.join("vkey.json")).unwrap());
    std::fs::remove_dir_all(&dir).ok();
}
