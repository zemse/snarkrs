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

/// `wtns calculate` writes snarkjs' witness, `groth16 prove` proves it, with and without
/// `--constant-work`, and snarkjs verifies both proofs, on every artifact. `public.json`
/// holds snarkjs' signals.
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
            "groth16 prove circuit.zkey w.wtns cw.json cw_public.json --constant-work",
            "groth16 verify vkey.json cw_public.json cw.json",
        ] {
            expect(&snarkrs(&dir, line), 0, line);
        }
        same_bytes(&dir.join("w.wtns"), &art.join("circuit.wtns"));
        same_json(&dir.join("ours_public.json"), &art.join("public.json"));
        same_json(&dir.join("cw_public.json"), &art.join("public.json"));
        let proof = std::fs::read_to_string(dir.join("ours.json")).unwrap();
        assert!(proof.contains("\"curve\": \"bls12381\""), "{proof}");
        if let Some(js) = &js {
            for line in [
                "groth16 verify vkey.json ours_public.json ours.json",
                "groth16 verify vkey.json cw_public.json cw.json",
            ] {
                let (code, out) = snarkjs(js, &dir, line);
                assert_eq!(code, 0, "{}: snarkjs {line}: {out}", art.display());
                assert!(out.contains("OK!"), "{out}");
            }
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

/// A stand-in for circom's native binary that copies `fixture` to its output.
#[cfg(unix)]
fn stand_in(dir: &Path, name: &str, fixture: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let bin = dir.join(name);
    std::fs::write(
        &bin,
        format!("#!/bin/sh\ncp '{}' \"$2\"\n", fixture.display()),
    )
    .unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(dir.join(format!("{name}.dat")), b"").unwrap();
    bin
}

/// `wtns calculate` and `groth16 fullprove` take a native binary built with `circom --c -p
/// bls12381`, here a stand-in writing snarkjs' witness, and refuse a BN254 one by name;
/// snarkjs verifies the proof.
#[cfg(unix)]
#[test]
fn native_binaries_prove_on_bls12_381() {
    let js = snarkjs_bin();
    let Some(art) = artifacts("native_binaries_prove_on_bls12_381")
        .into_iter()
        .next()
    else {
        return;
    };
    let dir = scratch("native");
    stage(&dir, &art);
    stand_in(&dir, "circuit", &art.join("circuit.wtns"));
    for line in [
        "wtns calculate circuit input.json w.wtns",
        "g16f input.json circuit circuit.zkey f.json f_public.json",
        "g16v vkey.json f_public.json f.json",
    ] {
        expect(&snarkrs(&dir, line), 0, line);
    }
    same_bytes(&dir.join("w.wtns"), &art.join("circuit.wtns"));
    same_json(&dir.join("f_public.json"), &art.join("public.json"));
    if let Some(js) = &js {
        let (code, out) = snarkjs(js, &dir, "g16v vkey.json f_public.json f.json");
        assert_eq!(code, 0, "{}: snarkjs: {out}", art.display());
    }

    let bn254 =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul/circuit.wtns");
    if bn254.is_file() {
        stand_in(&dir, "bn", &bn254);
        let line = "g16f input.json bn circuit.zkey p.json q.json";
        let o = snarkrs(&dir, line);
        expect(&o, 1, line);
        assert!(
            said(&o).contains("not a BLS12-381 witness: unsupported curve: expected BLS12-381, the file is on BN254"),
            "{}",
            said(&o)
        );
        assert!(!dir.join("p.json").exists());
    }
    std::fs::remove_dir_all(&dir).ok();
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
/// zkey and the witness as JSON, and `file info`. Not the Solidity call data: snarkjs
/// prints BN254-shaped words that fit no contract, and ours fits the EIP-2537 verifier
/// (`solidity_bls12_381.rs`).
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

/// What BLS12-381 does not have says so, exit 1, and writes nothing: the ceremony on
/// wgpu.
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
        // A binary without Metal says so; one with it proves (see `metal_proves_...`).
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        (
            "g16p circuit.zkey circuit.wtns p.json q.json --backend metal",
            "backend `metal` is unavailable",
        ),
        // A binary without CUDA says so; one with it proves where there is a device.
        #[cfg(not(feature = "cuda"))]
        (
            "g16p circuit.zkey circuit.wtns p.json q.json --backend cuda",
            "backend `cuda` is unavailable",
        ),
        #[cfg(not(feature = "cuda"))]
        (
            "g16p circuit.zkey circuit.wtns p.json q.json --backend cuda --constant-work",
            "backend `cuda` is unavailable",
        ),
        // The ceremony runs on the CPU, Metal and CUDA; wgpu is refused by name.
        (
            "zkey contribute circuit.zkey z.zkey -e=x --backend wgpu",
            "backend `wgpu` is unavailable for the ceremony on bls12381: its key scaling",
        ),
        #[cfg(not(feature = "cuda"))]
        (
            "zkey beacon circuit.zkey z.zkey 0102 10 --backend cuda",
            "backend `cuda` is unavailable",
        ),
        (
            "groth16 setup circuit.r1cs missing.ptau z.zkey --backend wgpu",
            "backend `wgpu` is unavailable for the ceremony on bls12381: its multiexp",
        ),
        (
            "ptcc bls12381 missing.challenge r.bin -e=x --backend wgpu",
            "backend `wgpu` is unavailable for the ceremony on bls12381: its key scaling",
        ),
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        (
            "groth16 setup circuit.r1cs missing.ptau z.zkey --backend metal",
            "backend `metal` is unavailable",
        ),
        #[cfg(not(feature = "cuda"))]
        (
            "groth16 setup circuit.r1cs missing.ptau z.zkey --backend cuda",
            "backend `cuda` is unavailable",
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
                format!("ptc {ptau} p.ptau -e=x --backend wgpu"),
                "backend `wgpu` is unavailable for the ceremony on bls12381: its key scaling",
            ),
            (
                format!("pt2 {ptau} p.ptau --backend wgpu"),
                "backend `wgpu` is unavailable for the ceremony on bls12381: its group FFT",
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

/// `groth16 prove --backend metal`, with and without `--constant-work`, on every artifact:
/// both proofs verify here and in snarkjs, and the Metal trace is the CPU's but for the
/// backend's name.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_proves_every_artifact_and_traces_as_the_cpu() {
    let js = snarkjs_bin();
    for art in artifacts("metal_proves_every_artifact_and_traces_as_the_cpu") {
        let dir = scratch("metal");
        stage(&dir, &art);
        for line in [
            "groth16 prove circuit.zkey circuit.wtns m.json m_public.json --backend metal",
            "groth16 verify vkey.json m_public.json m.json",
            "groth16 prove circuit.zkey circuit.wtns cw.json cw_public.json --backend metal \
             --constant-work",
            "groth16 verify vkey.json cw_public.json cw.json",
            "trace --zkey circuit.zkey --witness circuit.wtns --backend metal --out tm.txt",
            "trace --zkey circuit.zkey --witness circuit.wtns --backend cpu --out tc.txt",
        ] {
            expect(&snarkrs(&dir, line), 0, line);
        }
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        assert_eq!(
            read("tm.txt").replacen("bls-metal", "bls-cpu", 1),
            read("tc.txt"),
            "{}",
            art.display()
        );
        if let Some(js) = &js {
            for line in [
                "groth16 verify vkey.json m_public.json m.json",
                "groth16 verify vkey.json cw_public.json cw.json",
            ] {
                let (code, out) = snarkjs(js, &dir, line);
                assert_eq!(code, 0, "{}: snarkjs {line}: {out}", art.display());
                assert!(out.contains("OK!"), "{out}");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `bench` takes the curve from the zkey: on the smallest BLS12-381 artifact every mode
/// writes its verified rows on every backend this binary has, snarkjs accepts each mode's
/// first proof, and `--constant-work` benches on the CPU, Metal and wgpu (CUDA's is
/// `cuda_proves_every_artifact_under_constant_work`).
#[test]
fn bench_runs_every_mode_and_backend() {
    let Some(art) = artifacts("bench_runs_every_mode_and_backend")
        .into_iter()
        .next()
    else {
        return;
    };
    let js = snarkjs_bin();
    let dir = scratch("bench");
    let name = art.file_name().unwrap().to_str().unwrap();
    let mut runs = vec![
        ("cpu", "both", ""),
        ("cpu", "cold-process", ""),
        ("auto", "both", ""),
        ("cpu", "both", " --constant-work"),
        ("auto", "cold-process", " --constant-work"),
    ];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    runs.extend([("metal", "both", ""), ("metal", "both", " --constant-work")]);
    #[cfg(feature = "wgpu")]
    runs.push(("wgpu", "both", ""));
    #[cfg(feature = "wgpu")]
    runs.push(("wgpu", "both", " --constant-work"));
    for (backend, mode, cw) in runs {
        let mut line = format!(
            "bench --artifacts {} --variant {name} --reps 2 --backend {backend} --mode {mode} \
             --csv b.csv{cw}",
            root().display()
        );
        if let Some(js) = &js {
            line.push_str(&format!(" --snarkjs {js}"));
        }
        let o = snarkrs(&dir, &line);
        expect(&o, 0, &line);
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(out.contains(&format!("=== {name} (")), "{out}");
        let work = if cw.is_empty() { "" } else { ", constant work" };
        assert!(out.contains(&format!("{work}, bls12381) ===")), "{out}");
        let csv = std::fs::read_to_string(dir.join("b.csv")).unwrap();
        let rows: Vec<Vec<&str>> = csv
            .lines()
            .skip(1)
            .map(|l| l.split(',').collect())
            .collect();
        let want: &[&str] = match mode {
            "both" => &["cold-inprocess", "cold-inprocess", "warm", "warm"],
            _ => &["cold-process", "cold-process"],
        };
        assert_eq!(
            rows.iter().map(|r| r[8]).collect::<Vec<_>>(),
            want,
            "{line}"
        );
        for r in &rows {
            assert_eq!((r[4], r[6], r[7], r[17]), (name, "ours", backend, "yes"));
            assert!(r[10].parse::<f64>().unwrap() > 0.0, "{line}");
        }
        if js.is_some() {
            assert!(out.contains("snarkjs accepted the"), "{out}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// `groth16 prove --backend wgpu --constant-work` on every artifact: the proof verifies
/// here and in snarkjs.
#[cfg(feature = "wgpu")]
#[test]
fn wgpu_proves_every_artifact_under_constant_work() {
    let js = snarkjs_bin();
    for art in artifacts("wgpu_proves_every_artifact_under_constant_work") {
        let dir = scratch("wgpu-cw");
        stage(&dir, &art);
        for line in [
            "groth16 prove circuit.zkey circuit.wtns g.json g_public.json --backend wgpu \
             --constant-work",
            "groth16 verify vkey.json g_public.json g.json",
        ] {
            expect(&snarkrs(&dir, line), 0, line);
        }
        if let Some(js) = &js {
            let (code, out) = snarkjs(js, &dir, "groth16 verify vkey.json g_public.json g.json");
            assert_eq!(code, 0, "{}: snarkjs: {out}", art.display());
            assert!(out.contains("OK!"), "{out}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `groth16 prove --backend cuda --constant-work` on every artifact, and `bench` under it
/// on the first: the proofs verify here and in snarkjs. Skips on a host with no NVIDIA
/// driver, where a release build aborts in cudarc's loader (`panic = "abort"` leaves
/// `libcuda_loadable` nothing to catch), and where the binary opens no CUDA device.
#[cfg(feature = "cuda")]
#[test]
fn cuda_proves_every_artifact_under_constant_work() {
    if !Path::new("/dev/nvidiactl").exists() {
        resources::skip("cuda_proves_every_artifact_under_constant_work: no NVIDIA driver");
        return;
    }
    let js = snarkjs_bin();
    for (i, art) in artifacts("cuda_proves_every_artifact_under_constant_work")
        .into_iter()
        .enumerate()
    {
        let dir = scratch("cuda-cw");
        stage(&dir, &art);
        let first = "groth16 prove circuit.zkey circuit.wtns c.json c_public.json --backend cuda \
                     --constant-work";
        let o = snarkrs(&dir, first);
        if said(&o).contains("backend `cuda` is unavailable") {
            resources::skip(format_args!("no usable CUDA device: {}", said(&o)));
            return;
        }
        expect(&o, 0, first);
        let line = "groth16 verify vkey.json c_public.json c.json";
        expect(&snarkrs(&dir, line), 0, line);
        if let Some(js) = &js {
            let (code, out) = snarkjs(js, &dir, "groth16 verify vkey.json c_public.json c.json");
            assert_eq!(code, 0, "{}: snarkjs: {out}", art.display());
            assert!(out.contains("OK!"), "{out}");
        }
        if i == 0 {
            let name = art.file_name().unwrap().to_str().unwrap();
            let line = format!(
                "bench --artifacts {} --variant {name} --reps 2 --backend cuda --mode both \
                 --csv b.csv --constant-work",
                root().display()
            );
            let o = snarkrs(&dir, &line);
            expect(&o, 0, &line);
            let out = String::from_utf8_lossy(&o.stdout);
            assert!(out.contains(", constant work, bls12381) ==="), "{out}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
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

/// The ceremony on BLS12-381 through the command lines snarkjs' README uses, run by both
/// binaries side by side: every deterministic step writes snarkjs' bytes, each side's
/// contribution passes the other's verify, and snarkjs proves and verifies with the key
/// snarkrs made. Then `r1cs info`, `r1cs export json` and `wtns check` print what snarkjs
/// prints.
#[test]
fn ceremony_lines_match_snarkjs() {
    let Some(js) = snarkjs_bin() else {
        return;
    };
    let tiny = root().join("tiny_mul");
    if !tiny.join("circuit.r1cs").is_file() {
        resources::skip("ceremony_lines_match_snarkjs: no tiny_mul under bench/artifacts-bls12381");
        return;
    }
    let dir = scratch("ceremony");
    stage(&dir, &tiny);
    let ours = |line: &str| {
        let o = snarkrs(&dir, line);
        expect(&o, 0, line);
        said(&o)
    };
    let theirs = |line: &str| {
        let (code, out) = snarkjs(&js, &dir, line);
        assert_eq!(code, 0, "snarkjs `{line}`: {out}");
        assert!(!out.contains("[ERROR]"), "snarkjs `{line}`: {out}");
        out
    };
    let both = |ours_line: &str, theirs_line: &str, a: &str, b: &str| {
        ours(ours_line);
        theirs(theirs_line);
        same_bytes(&dir.join(a), &dir.join(b));
    };

    both(
        "powersoftau new bls12381 6 pot_0000.ptau",
        "powersoftau new bls12381 6 js_0000.ptau",
        "pot_0000.ptau",
        "js_0000.ptau",
    );
    ours("powersoftau contribute pot_0000.ptau pot_0001.ptau --name=First -e=some");
    theirs("powersoftau verify pot_0001.ptau");
    theirs("powersoftau contribute pot_0001.ptau pot_0002.ptau --name=Second -e=other");
    assert!(ours("powersoftau verify pot_0002.ptau").contains("Powers of Tau Ok!"));
    both(
        "powersoftau beacon pot_0002.ptau pot_beacon.ptau 0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f 10 -n=Final",
        "powersoftau beacon pot_0002.ptau js_beacon.ptau 0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f 10 -n=Final",
        "pot_beacon.ptau",
        "js_beacon.ptau",
    );
    both(
        "powersoftau prepare phase2 pot_beacon.ptau pot_final.ptau",
        "powersoftau prepare phase2 pot_beacon.ptau js_final.ptau",
        "pot_final.ptau",
        "js_final.ptau",
    );

    both(
        "groth16 setup circuit.r1cs pot_final.ptau circuit_0000.zkey",
        "groth16 setup circuit.r1cs pot_final.ptau js_0000.zkey",
        "circuit_0000.zkey",
        "js_0000.zkey",
    );
    ours("zkey contribute circuit_0000.zkey circuit_0001.zkey --name=First -e=some");
    theirs("zkey verify circuit.r1cs pot_final.ptau circuit_0001.zkey");
    theirs("zkey contribute circuit_0001.zkey circuit_0002.zkey --name=Second -e=other");
    assert!(ours("zkey verify circuit.r1cs pot_final.ptau circuit_0002.zkey").contains("ZKey Ok!"));
    assert!(
        ours("zkey verify init circuit_0000.zkey pot_final.ptau circuit_0002.zkey")
            .contains("ZKey Ok!")
    );
    both(
        "zkey beacon circuit_0002.zkey circuit_final.zkey 0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f 10 -n=Final",
        "zkey beacon circuit_0002.zkey js_final.zkey 0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f 10 -n=Final",
        "circuit_final.zkey",
        "js_final.zkey",
    );
    both(
        "zkey export bellman circuit_final.zkey ours.mpcparams",
        "zkey export bellman circuit_final.zkey js.mpcparams",
        "ours.mpcparams",
        "js.mpcparams",
    );
    ours("zkey bellman contribute bls12381 ours.mpcparams ours2.mpcparams -e=some");
    both(
        "zkey import bellman circuit_final.zkey ours2.mpcparams imported.zkey -n=Bellman",
        "zkey import bellman circuit_final.zkey ours2.mpcparams js_imported.zkey -n=Bellman",
        "imported.zkey",
        "js_imported.zkey",
    );
    theirs("zkey verify circuit.r1cs pot_final.ptau imported.zkey");

    ours("zkey export verificationkey imported.zkey v.json");
    theirs("groth16 prove imported.zkey circuit.wtns p.json q.json");
    assert!(theirs("groth16 verify v.json q.json p.json").contains("OK!"));
    ours("groth16 prove imported.zkey circuit.wtns p2.json q2.json");
    assert!(theirs("groth16 verify v.json q2.json p2.json").contains("OK!"));

    // snarkrs prints the messages without the logger's colour framing.
    let unframed = |text: String| -> String {
        text.lines()
            .map(|l| l.split_once("snarkJS\u{1b}[0m: ").map_or(l, |(_, m)| m))
            .map(|l| format!("{l}\n"))
            .collect()
    };
    for line in [
        "r1cs info circuit.r1cs",
        "wtns check circuit.r1cs circuit.wtns",
    ] {
        let o = snarkrs(&dir, line);
        expect(&o, 0, line);
        assert_eq!(
            String::from_utf8_lossy(&o.stdout),
            unframed(theirs(line)),
            "{line}"
        );
    }
    both(
        "r1cs export json circuit.r1cs ours_r1cs.json",
        "r1cs export json circuit.r1cs js_r1cs.json",
        "ours_r1cs.json",
        "js_r1cs.json",
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The ceremony with `--backend metal` writes the CPU's bytes: a 2^10 phase 1 (beacon and
/// prepare phase2 on the device's blocks and keys), setup of the first artifact against
/// it, and a zkey beacon, and `--backend auto` the same; `zkey verify` passes the Metal key
/// with `--backend metal`.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_ceremony_writes_the_cpus_bytes() {
    let Some(art) = artifacts("metal_ceremony_writes_the_cpus_bytes")
        .into_iter()
        .find(|a| a.ends_with("tiny_mul"))
    else {
        return;
    };
    let dir = scratch("metal-ceremony");
    stage(&dir, &art);
    let beacon = "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";
    let run = |line: &str| expect(&snarkrs(&dir, line), 0, line);
    run("powersoftau new bls12381 10 p0.ptau");
    for b in ["cpu", "metal", "auto"] {
        run(&format!(
            "powersoftau beacon p0.ptau p1.{b}.ptau {beacon} 10 -n=b --backend {b}"
        ));
        run(&format!(
            "powersoftau prepare phase2 p1.cpu.ptau p2.{b}.ptau --backend {b}"
        ));
        run(&format!(
            "groth16 setup circuit.r1cs p2.cpu.ptau z0.{b}.zkey --backend {b}"
        ));
        run(&format!(
            "zkey beacon z0.cpu.zkey z1.{b}.zkey {beacon} 10 -n=b --backend {b}"
        ));
    }
    for (f, ext) in [
        ("p1", "ptau"),
        ("p2", "ptau"),
        ("z0", "zkey"),
        ("z1", "zkey"),
    ] {
        let cpu = std::fs::read(dir.join(format!("{f}.cpu.{ext}"))).unwrap();
        for b in ["metal", "auto"] {
            let other = std::fs::read(dir.join(format!("{f}.{b}.{ext}"))).unwrap();
            assert!(
                cpu == other,
                "{f}: --backend {b} wrote other bytes than cpu"
            );
        }
    }
    run("zkey verify circuit.r1cs p2.cpu.ptau z1.metal.zkey --backend metal");
    std::fs::remove_dir_all(&dir).ok();
}
