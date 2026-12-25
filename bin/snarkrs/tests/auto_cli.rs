//! `--backend auto` and the profile `speed` keeps for it, through the binary: whatever is at
//! `SNARKRS_SPEED_PROFILE`, the command runs, writes the CPU's bytes and says on `-v` what it
//! went by.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const BEACON: &str = "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-auto-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn snarkrs(dir: &Path, profile: &str, args: &[&str]) -> Output {
    let out = Command::new(env!("CARGO_BIN_EXE_snarkrs"))
        .current_dir(dir)
        .env("SNARKRS_SPEED_PROFILE", profile)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", err(&out));
    out
}

fn err(o: &Output) -> String {
    String::from_utf8(o.stderr.clone()).unwrap()
}

#[test]
fn no_profile_however_broken_stops_auto() {
    let dir = scratch("broken");
    let ptn = ["ptn", "bn128", "6", "new.ptau"];
    snarkrs(&dir, "0", &ptn);
    let prepare = |profile: &str, backend: &str, out: &str| {
        let line = ["pt2", "new.ptau", out, "--backend", backend, "-v"];
        err(&snarkrs(&dir, profile, &line))
    };
    prepare("0", "cpu", "cpu.ptau");
    let want = std::fs::read(dir.join("cpu.ptau")).unwrap();
    std::fs::write(dir.join("garbage"), b"\x00{not json").unwrap();
    std::fs::write(dir.join("large"), vec![b' '; 1 << 20]).unwrap();
    std::fs::write(dir.join("other"), br#"{"format": 99}"#).unwrap();
    std::fs::create_dir(dir.join("directory")).unwrap();
    for profile in ["0", "missing", "garbage", "large", "other", "directory"] {
        let said = prepare(profile, "auto", "auto.ptau");
        let rule = "backend auto: cpu for BN254 powersoftau prepare phase2 at 2^6 (fixed rule, \
                    no speed profile)";
        assert!(said.contains(rule), "{profile}: {said}");
        assert!(said.contains("speed profile: "), "{profile}: {said}");
        assert!(!said.contains("warning"), "{profile}: {said}");
        assert_eq!(std::fs::read(dir.join("auto.ptau")).unwrap(), want);
    }
    // A named backend asks no profile.
    assert!(!prepare("garbage", "cpu", "cpu.ptau").contains("profile"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// A contribution under `auto` is one the chain takes, and a beacon's is the CPU's to the byte.
#[test]
fn auto_contributes() {
    let dir = scratch("contribute");
    let run = |args: &[&str]| snarkrs(&dir, "0", args);
    run(&["ptn", "bls12381", "4", "new.ptau"]);
    let auto = ["--backend", "auto"];
    run(&[&["ptc", "new.ptau", "one.ptau", "-e=x"][..], &auto].concat());
    run(&[&["ptb", "one.ptau", "auto.ptau", BEACON, "10"][..], &auto].concat());
    run(&["ptb", "one.ptau", "cpu.ptau", BEACON, "10"]);
    run(&["ptv", "auto.ptau"]);
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    assert_eq!(read("auto.ptau"), read("cpu.ptau"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// `speed` with nothing to compare, or told not to, leaves no file.
#[test]
fn speed_saves_only_a_comparison() {
    let dir = scratch("speed");
    let short = [
        "speed",
        "--curve",
        "bn128",
        "--backend",
        "cpu",
        "--seconds",
        "0.001",
    ];
    let short = [&short[..], &["--power", "10", "--json"]].concat();
    let said = err(&snarkrs(&dir, "profile.json", &short));
    assert!(said.contains("no profile saved"), "{said}");
    let said = err(&snarkrs(
        &dir,
        "profile.json",
        &[&short[..], &["--no-save"]].concat(),
    ));
    assert!(!said.contains("profile"), "{said}");
    assert!(!dir.join("profile.json").exists());
    std::fs::remove_dir_all(dir).unwrap();
}
