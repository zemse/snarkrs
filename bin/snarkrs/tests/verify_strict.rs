//! `powersoftau verify` and `zkey verify` under `--strict` and `--max-beacon-exp`: a file
//! of beacons alone verifies with a warning and is refused under `--strict`, and a beacon
//! exponent over the bound is refused before a round runs. Driven through the binary,
//! because the exit status and stderr are the contract.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const HASH: &str = "abababababababababababababababababababababababababababababababab";

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-strict-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[track_caller]
fn expect(o: &Output, code: i32, line: &str) {
    assert_eq!(
        o.status.code(),
        Some(code),
        "`{line}`:\n{}{}",
        String::from_utf8_lossy(&o.stdout),
        err(o)
    );
}

#[track_caller]
fn run(dir: &Path, line: &str, code: i32) -> String {
    let o = snarkrs(dir, line);
    expect(&o, code, line);
    err(&o)
}

/// `from` with its last beacon record's `numIterationsExp`, 10 as written, set to `exp`, at
/// `to`. A beacon without a name has params `2, exp, 3, len, hash`, and no hash covers them.
fn with_exp(from: &Path, to: &Path, exp: u8) {
    let mut bytes = std::fs::read(from).unwrap();
    let mut tail = vec![2u8, 10, 3, (HASH.len() / 2) as u8];
    tail.extend(std::iter::repeat_n(0xab, HASH.len() / 2));
    let at = bytes
        .windows(tail.len())
        .rposition(|w| w == tail)
        .expect("the beacon's params");
    bytes[at + 1] = exp;
    std::fs::write(to, bytes).unwrap();
}

/// A refusal of an exponent over the bound, which has to come back at once: 2^37 rounds
/// would be over an hour.
#[track_caller]
fn refused_at_once(dir: &Path, line: &str) -> String {
    let started = Instant::now();
    let e = run(dir, line, 1);
    assert!(
        started.elapsed() < Duration::from_secs(60),
        "`{line}` ran the beacon"
    );
    e
}

const PTAU_BEACONS: &str = "every contribution to this file is a beacon";
const ZKEY_BEACONS: &str = "every contribution to this key is a beacon";

#[test]
fn powersoftau_verify_strict_and_beacon_bound() {
    let dir = scratch("ptau");
    run(&dir, "ptn bn128 4 p0.ptau", 0);
    run(&dir, &format!("ptb p0.ptau b.ptau {HASH} 10"), 0);

    // A chain of beacons alone: verified with a warning, as in snarkjs, refused strictly.
    let e = run(&dir, "ptv b.ptau", 0);
    assert!(e.contains(&format!("WARNING: {PTAU_BEACONS}")), "{e}");
    let e = run(&dir, "ptv b.ptau --strict", 1);
    assert!(e.contains(PTAU_BEACONS), "{e}");

    // A contribution, then a beacon: nothing to warn about, strict or not.
    run(&dir, "ptc p0.ptau c1.ptau -e=some", 0);
    run(&dir, &format!("ptb c1.ptau c2.ptau {HASH} 10"), 0);
    let e = run(&dir, "powersoftau verify c2.ptau --strict", 0);
    assert!(!e.contains(PTAU_BEACONS), "{e}");

    // The bound: the written exponent passes at 10 and is refused at 9, in either spelling.
    run(&dir, "ptv c2.ptau --max-beacon-exp 10", 0);
    let e = run(&dir, "ptv c2.ptau --max-beacon-exp 9", 1);
    assert!(e.contains("2^10 rounds"), "{e}");
    run(&dir, "ptv c2.ptau -max_beacon_exp=10", 0);

    // An exponent raised past the default bound is refused before a round runs; past
    // snarkjs' 63 the flag is a usage error.
    with_exp(&dir.join("c2.ptau"), &dir.join("c37.ptau"), 37);
    let e = refused_at_once(&dir, "ptv c37.ptau");
    assert!(e.contains("2^37 rounds"), "{e}");
    assert!(e.contains("max_beacon_exp"), "{e}");
    run(&dir, "ptv c2.ptau --max-beacon-exp 64", 99);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn zkey_verify_strict_and_beacon_bound() {
    let r1cs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    if !resources::complete_files(&r1cs, &["circuit.r1cs"], "verify_strict") {
        return;
    }
    let r1cs = r1cs.join("circuit.r1cs");
    let dir = scratch("zkey");
    run(&dir, "ptn bn128 4 p0.ptau", 0);
    run(&dir, "ptc p0.ptau p1.ptau -e=some", 0);
    run(&dir, "pt2 p1.ptau p.ptau", 0);
    run(&dir, &format!("g16s {} p.ptau k0.zkey", r1cs.display()), 0);
    run(&dir, &format!("zkb k0.zkey b.zkey {HASH} 10"), 0);

    // A phase 2 of one beacon: verified with a warning in both forms, refused strictly.
    let r1cs_form = |zkey: &str| format!("zkey verify r1cs {} p.ptau {zkey}", r1cs.display());
    for line in [
        r1cs_form("b.zkey"),
        "zkvi k0.zkey p.ptau b.zkey".to_string(),
    ] {
        let e = run(&dir, &line, 0);
        assert!(
            e.contains(&format!("WARNING: {ZKEY_BEACONS}")),
            "{line}: {e}"
        );
        let e = run(&dir, &format!("{line} --strict"), 1);
        assert!(e.contains(ZKEY_BEACONS), "{line}: {e}");
    }

    // A contribution, then a beacon, passes strict.
    run(&dir, "zkc k0.zkey k1.zkey -e=other", 0);
    run(&dir, &format!("zkb k1.zkey k2.zkey {HASH} 10"), 0);
    for line in [
        r1cs_form("k2.zkey"),
        "zkvi k0.zkey p.ptau k2.zkey".to_string(),
    ] {
        let e = run(&dir, &format!("{line} --strict"), 0);
        assert!(!e.contains(ZKEY_BEACONS), "{line}: {e}");
        let e = run(&dir, &format!("{line} --max-beacon-exp 9"), 1);
        assert!(e.contains("2^10 rounds"), "{line}: {e}");
    }

    with_exp(&dir.join("k2.zkey"), &dir.join("k37.zkey"), 37);
    for line in [
        r1cs_form("k37.zkey"),
        "zkvi k0.zkey p.ptau k37.zkey".to_string(),
    ] {
        let e = refused_at_once(&dir, &line);
        assert!(e.contains("2^37 rounds"), "{line}: {e}");
    }
    run(&dir, "zkvi k0.zkey p.ptau k2.zkey --max-beacon-exp 64", 99);
    std::fs::remove_dir_all(&dir).ok();
}

/// Each record's type follows its hash on stdout, newest first, in both forms.
#[test]
fn zkey_verify_prints_each_record_type() {
    let r1cs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    if !resources::complete_files(&r1cs, &["circuit.r1cs"], "verify_strict") {
        return;
    }
    let r1cs = r1cs.join("circuit.r1cs");
    let dir = scratch("types");
    run(&dir, "ptn bn128 4 p0.ptau", 0);
    run(&dir, "ptc p0.ptau p1.ptau -e=some", 0);
    run(&dir, "pt2 p1.ptau p.ptau", 0);
    run(&dir, &format!("g16s {} p.ptau k0.zkey", r1cs.display()), 0);
    run(&dir, "zkc k0.zkey k1.zkey -e=other", 0);
    run(&dir, &format!("zkb k1.zkey k2.zkey {HASH} 10"), 0);
    for line in [
        format!("zkey verify r1cs {} p.ptau k2.zkey", r1cs.display()),
        "zkvi k0.zkey p.ptau k2.zkey".to_string(),
    ] {
        let o = snarkrs(&dir, &line);
        expect(&o, 0, &line);
        let out = String::from_utf8_lossy(&o.stdout);
        let types: Vec<&str> = out.lines().filter(|l| l.starts_with("Type: ")).collect();
        assert_eq!(
            types,
            ["Type: beacon", "Type: contribution"],
            "{line}: {out}"
        );
        let at = |s: &str| out.find(s).unwrap_or_else(|| panic!("{line}: {s}: {out}"));
        assert!(at("contribution #2:") < at("Type: beacon"), "{line}: {out}");
        assert!(at("Type: beacon") < at("contribution #1:"), "{line}: {out}");
        assert!(
            at("contribution #1:") < at("Type: contribution"),
            "{line}: {out}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
