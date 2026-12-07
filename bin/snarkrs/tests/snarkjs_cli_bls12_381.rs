//! The `snarkrs` binary on BLS12-381 files, against snarkjs 0.7.6 on the same ones.
//!
//! The fixtures are `bench/artifacts-bls12381`, built by
//! `bench/scripts/gen-artifacts-bls12381.sh` with snarkjs' own witness, proof, vkey and
//! exports beside each circuit. Every test skips when they are absent, and fails under
//! `G16_REQUIRE_TESTS=1`. The snarkjs halves need `SNARKJS` naming 0.7.6, as in
//! `snarkjs_cli.rs`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381")
}

/// Every BLS12-381 artifact, smallest first, or a skip and none.
fn artifacts(test: &str) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root())
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|d| {
                    ["circuit.zkey", "circuit.wtns", "vkey.json", "proof.json"]
                        .iter()
                        .all(|f| d.join(f).is_file())
                })
                .collect()
        })
        .unwrap_or_default();
    dirs.sort_by_key(|d| std::fs::metadata(d.join("circuit.zkey")).map_or(0, |m| m.len()));
    if dirs.is_empty() {
        resources::skip(format_args!(
            "{test}: no BLS12-381 artifacts under {}",
            root().display()
        ));
    }
    dirs
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-bls-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// One line, split on spaces, run in `dir` with stdin closed.
fn snarkrs(dir: &Path, line: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_snarkrs"))
        .args(line.split_whitespace())
        .current_dir(dir)
        .env("SNARKRS_NO_TIPS", "1")
        .stdin(Stdio::null())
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

#[track_caller]
fn expect(o: &Output, code: i32, line: &str) {
    assert_eq!(o.status.code(), Some(code), "`{line}`: {}", said(o));
}

/// snarkjs 0.7.6, named by `SNARKJS` because the one on PATH may be another version.
fn snarkjs_bin() -> Option<String> {
    let bin = std::env::var("SNARKJS").unwrap_or_else(|_| "snarkjs".to_owned());
    let Ok(out) = Command::new(&bin).arg("--help").output() else {
        resources::skip("snarkjs is not installed");
        return None;
    };
    if !String::from_utf8_lossy(&out.stdout).contains("snarkjs@0.7.6") {
        resources::skip(format_args!("{bin} is not snarkjs 0.7.6; set SNARKJS"));
        return None;
    }
    Some(bin)
}

/// One line through snarkjs in `dir`: its exit code and its stdout. Stdout goes through a
/// file, because snarkjs calls `process.exit` before a pipe has drained.
fn snarkjs(bin: &str, dir: &Path, line: &str) -> (i32, String) {
    let log = dir.join(".snarkjs.log");
    let status = Command::new(bin)
        .args(line.split_whitespace())
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(std::fs::File::create(&log).unwrap())
        .stderr(Stdio::inherit())
        .status()
        .unwrap_or_else(|e| panic!("running snarkjs {line}: {e}"));
    (
        status.code().unwrap_or(-1),
        std::fs::read_to_string(&log).unwrap(),
    )
}

#[track_caller]
fn same_bytes(ours: &Path, theirs: &Path) {
    let (got, want) = (std::fs::read(ours).unwrap(), std::fs::read(theirs).unwrap());
    assert!(
        got == want,
        "{} differs from {}",
        ours.display(),
        theirs.display()
    );
}

/// The same JSON. Ours ends in a newline where snarkjs' does not, on BN254 as well.
#[track_caller]
fn same_json(ours: &Path, theirs: &Path) {
    let read = |p: &Path| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    assert_eq!(read(ours), read(theirs), "{}", ours.display());
}

/// Each artifact's files, copied into one scratch directory under their own names.
fn stage(dir: &Path, art: &Path) {
    for f in [
        "circuit.zkey",
        "circuit.wtns",
        "circuit.r1cs",
        "input.json",
        "vkey.json",
        "proof.json",
        "public.json",
    ] {
        std::fs::copy(art.join(f), dir.join(f)).unwrap();
    }
    std::fs::copy(
        art.join("circuit_js/circuit.wasm"),
        dir.join("circuit.wasm"),
    )
    .unwrap();
}

/// `wtns calculate` writes snarkjs' witness, `groth16 prove` proves it, and snarkjs
/// verifies the proof, on every artifact. `public.json` holds snarkjs' signals.
#[test]
fn every_artifact_proves_from_the_wasm_and_snarkjs_verifies() {
    let js = snarkjs_bin();
    for art in artifacts("every_artifact_proves_from_the_wasm_and_snarkjs_verifies") {
        let dir = scratch("prove");
        stage(&dir, &art);
        for line in [
            "wtns calculate circuit.wasm input.json w.wtns",
            "groth16 prove circuit.zkey w.wtns ours.json ours_public.json",
            "groth16 verify vkey.json ours_public.json ours.json",
        ] {
            expect(&snarkrs(&dir, line), 0, line);
        }
        same_bytes(&dir.join("w.wtns"), &art.join("circuit.wtns"));
        same_json(&dir.join("ours_public.json"), &art.join("public.json"));
        let proof = std::fs::read_to_string(dir.join("ours.json")).unwrap();
        assert!(proof.contains("\"curve\": \"bls12381\""), "{proof}");
        if let Some(js) = &js {
            let (code, out) = snarkjs(
                js,
                &dir,
                "groth16 verify vkey.json ours_public.json ours.json",
            );
            assert_eq!(code, 0, "{}: snarkjs: {out}", art.display());
            assert!(out.contains("OK!"), "{out}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `groth16 fullprove` from the wasm, and `--backend auto`, on every artifact; snarkjs
/// verifies the smallest one's.
#[test]
fn fullprove_proves_on_every_artifact() {
    let js = snarkjs_bin();
    for (i, art) in artifacts("fullprove_proves_on_every_artifact")
        .into_iter()
        .enumerate()
    {
        let dir = scratch("fullprove");
        stage(&dir, &art);
        for line in [
            "g16f input.json circuit.wasm circuit.zkey f.json f_public.json --backend auto",
            "g16v vkey.json f_public.json f.json",
        ] {
            expect(&snarkrs(&dir, line), 0, line);
        }
        same_json(&dir.join("f_public.json"), &art.join("public.json"));
        if let (0, Some(js)) = (i, &js) {
            let (code, out) = snarkjs(js, &dir, "g16v vkey.json f_public.json f.json");
            assert_eq!(code, 0, "{}: snarkjs: {out}", art.display());
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `groth16 verify` takes snarkjs' own proofs, and refuses one with a public signal or a
/// proof element changed, exit 1 as snarkjs.
#[test]
fn verify_takes_snarkjs_proofs_and_refuses_tampered_ones() {
    for art in artifacts("verify_takes_snarkjs_proofs_and_refuses_tampered_ones") {
        let dir = scratch("verify");
        stage(&dir, &art);
        let line = "g16v vkey.json public.json proof.json";
        let o = snarkrs(&dir, line);
        expect(&o, 0, line);
        assert_eq!(String::from_utf8_lossy(&o.stdout), "OK!\n");

        let mut public: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(dir.join("public.json")).unwrap())
                .unwrap();
        let first: num_bigint::BigUint = public[0].parse().unwrap();
        public[0] = (first + 1u32).to_string();
        std::fs::write(
            dir.join("tampered_public.json"),
            serde_json::to_string(&public).unwrap(),
        )
        .unwrap();
        let line = "g16v vkey.json tampered_public.json proof.json";
        let o = snarkrs(&dir, line);
        expect(&o, 1, line);
        assert_eq!(String::from_utf8_lossy(&o.stderr), "error: Invalid proof\n");

        // A valid point in the wrong place: C := A.
        let mut proof: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("proof.json")).unwrap())
                .unwrap();
        proof["pi_c"] = proof["pi_a"].clone();
        std::fs::write(dir.join("tampered.json"), proof.to_string()).unwrap();
        let line = "g16v vkey.json public.json tampered.json";
        let o = snarkrs(&dir, line);
        expect(&o, 1, line);
        assert_eq!(String::from_utf8_lossy(&o.stderr), "error: Invalid proof\n");
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// The exports snarkjs has for a BLS12-381 file, byte for byte: the verification key, the
/// zkey and the witness as JSON, the Solidity call data, and `file info`.
#[test]
fn exports_match_snarkjs() {
    let js = snarkjs_bin();
    for (i, art) in artifacts("exports_match_snarkjs").into_iter().enumerate() {
        let dir = scratch("exports");
        stage(&dir, &art);
        for line in [
            "zkey export verificationkey circuit.zkey vk.json",
            "zkey export json circuit.zkey zkey.json",
            "wtns export json circuit.wtns wtns.json",
        ] {
            expect(&snarkrs(&dir, line), 0, line);
        }
        same_bytes(&dir.join("vk.json"), &art.join("vkey.json"));
        for f in ["zkey.json", "wtns.json"] {
            if art.join(f).is_file() {
                same_bytes(&dir.join(f), &art.join(f));
            }
        }
        // snarkjs is slow to start on BLS12-381, so the rest runs on the smallest only.
        let (0, Some(js)) = (i, &js) else {
            std::fs::remove_dir_all(&dir).ok();
            continue;
        };
        for line in [
            "zkey export soliditycalldata public.json proof.json",
            "file info circuit.zkey",
            "file info circuit.wtns",
            "file info circuit.r1cs",
        ] {
            let o = snarkrs(&dir, line);
            expect(&o, 0, line);
            let (code, theirs) = snarkjs(js, &dir, line);
            assert_eq!(code, 0, "snarkjs {line}: {theirs}");
            assert_eq!(String::from_utf8_lossy(&o.stdout), theirs, "{line}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// What BLS12-381 does not have yet says so, exit 1, and writes nothing: an accelerator,
/// constant work, the Solidity verifier, and every command on `snarkrs-ceremony`'s code.
/// A BLS12-381 key with a BN254 witness names both curves.
#[test]
fn what_bls12_381_lacks_is_refused_by_name() {
    let Some(art) = artifacts("what_bls12_381_lacks_is_refused_by_name")
        .into_iter()
        .next()
    else {
        return;
    };
    let dir = scratch("refusals");
    stage(&dir, &art);
    let bn254 = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    let bls_ptau =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ptau/bls12381_local_18.ptau");
    let mut lines: Vec<(String, &str)> = [
        (
            "g16p circuit.zkey circuit.wtns p.json q.json --backend metal",
            "backend `metal` is unavailable on bls12381",
        ),
        (
            "g16p circuit.zkey circuit.wtns p.json q.json --backend cuda",
            "backend `cuda` is unavailable on bls12381",
        ),
        (
            "g16p circuit.zkey circuit.wtns p.json q.json --backend wgpu",
            "backend `wgpu` is unavailable on bls12381",
        ),
        (
            "g16p circuit.zkey circuit.wtns p.json q.json --constant-work",
            "--constant-work is not yet supported on bls12381",
        ),
        (
            "zkey export solidityverifier circuit.zkey v.sol",
            "not supported on bls12381",
        ),
        (
            "ptn bls12381 4 p.ptau",
            "powersoftau new is not yet supported on bls12381",
        ),
        ("r1cs info circuit.r1cs", "not yet supported on bls12381"),
        (
            "r1cs export json circuit.r1cs r.json",
            "not yet supported on bls12381",
        ),
        (
            "wtns check circuit.r1cs circuit.wtns",
            "wtns check is not yet supported on bls12381",
        ),
        (
            "zkey contribute circuit.zkey z.zkey -e=x",
            "zkey contribute is not yet supported on bls12381",
        ),
        (
            "zkey beacon circuit.zkey z.zkey 0102 10",
            "zkey beacon is not yet supported on bls12381",
        ),
        (
            "zkey export bellman circuit.zkey m.mpcparams",
            "zkey export bellman is not yet supported on bls12381",
        ),
        (
            "zkey verify init circuit.zkey missing.ptau circuit.zkey",
            "zkey verify is not yet supported on bls12381",
        ),
        (
            "groth16 setup circuit.r1cs missing.ptau z.zkey",
            "groth16 setup is not yet supported on bls12381",
        ),
    ]
    .into_iter()
    .map(|(l, n)| (l.to_string(), n))
    .collect();
    // 450 MB, so named where it is rather than copied.
    let ptau = bls_ptau.display();
    if bls_ptau.is_file() {
        lines.extend([
            (
                format!("ptv {ptau}"),
                "powersoftau verify is not yet supported on bls12381",
            ),
            (
                format!("ptec {ptau} c.bin"),
                "powersoftau export challenge is not yet supported on bls12381",
            ),
            (
                format!("pt2 {ptau} p.ptau"),
                "powersoftau prepare phase2 is not yet supported on bls12381",
            ),
        ]);
    }
    if bn254.join("circuit.wtns").is_file() {
        std::fs::copy(bn254.join("circuit.wtns"), dir.join("bn254.wtns")).unwrap();
        lines.push((
            "g16p circuit.zkey bn254.wtns p.json q.json".into(),
            "expected BLS12-381, the file is on BN254",
        ));
    }
    let before: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    for (line, needle) in &lines {
        let o = snarkrs(&dir, line);
        expect(&o, 1, line);
        assert!(said(&o).contains(needle), "`{line}` said: {}", said(&o));
    }
    let after: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(before, after, "a refused command wrote a file");
    if bls_ptau.is_file() {
        let line = format!("file info {ptau}");
        let o = snarkrs(&dir, &line);
        expect(&o, 0, &line);
        assert!(said(&o).contains("File type:       ptau"), "{}", said(&o));
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `--subgroup-check` proves, and `trace` runs, on BLS12-381 keys.
#[test]
fn subgroup_check_and_trace_run() {
    let Some(art) = artifacts("subgroup_check_and_trace_run").into_iter().next() else {
        return;
    };
    let dir = scratch("subgroup");
    stage(&dir, &art);
    for line in [
        "g16p circuit.zkey circuit.wtns p.json q.json --subgroup-check",
        "g16v vkey.json q.json p.json",
        "trace --zkey circuit.zkey --witness circuit.wtns --out t.txt",
    ] {
        expect(&snarkrs(&dir, line), 0, line);
    }
    assert!(!std::fs::read_to_string(dir.join("t.txt"))
        .unwrap()
        .is_empty());
    std::fs::remove_dir_all(&dir).ok();
}
