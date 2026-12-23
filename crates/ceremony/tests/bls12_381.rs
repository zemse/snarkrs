//! The whole ceremony on BLS12-381, held against snarkjs 0.7.6 in both directions.
//!
//! Every command that is deterministic given its inputs is compared byte for byte with
//! snarkjs' own output: `powersoftau new`, `beacon`, `export challenge`, `import
//! response`, `prepare phase2`, `truncate`, `convert` and `export json`, then `groth16
//! setup`, `zkey beacon`, `zkey export bellman`, `zkey import bellman` and `zkey export
//! verificationkey`. The ones that draw OS entropy are crossed instead: a contribution made
//! here has to pass `snarkjs powersoftau verify` or `zkey verify`, and one snarkjs made has
//! to pass ours. Last, snarkjs proves with a key this crate made and verifies the proof.
//!
//! snarkjs is `$SNARKJS` (an executable, or a `cli.js` run under node), `snarkjs` on `PATH`
//! otherwise; anything but 0.7.6 skips, as does a missing `bench/artifacts-bls12381`. The
//! ceremony powers are small (phase 1 at 2^7, phase 2 on circuits up to 2^12) so snarkjs
//! finishes each step in seconds.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::{beacon_bytes, BEACON_HEX};
use snarkrs_ceremony::contribute::{self, Check};
use snarkrs_ceremony::ptau::Ptau;
use snarkrs_ceremony::ptau_export::{
    ptau_convert, ptau_export_json, ptau_truncate, ptau_truncate_powers,
};
use snarkrs_ceremony::r1cs::{R1cs, R1CS_MAGIC};
use snarkrs_ceremony::r1cs_export::{r1cs_export_json, r1cs_info};
use snarkrs_ceremony::snarkjs_log::Logplease;
use snarkrs_ceremony::spill::{RamPolicy, Spill};
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::write::BinFileWriter;
use snarkrs_ceremony::wtns_check::wtns_check_of;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{
    bellman, challenge, phase1, prepare, setup, CeremonyCurve, CeremonyError, ContributionParams,
    Group, G1,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};

type C = Bls12_381;

/// Phase 1's power: big enough that every point section spans several hash chunks of
/// `import`'s and `prepare`'s, small enough that snarkjs' BLS12-381 transform is quick.
const POWER: u32 = 7;

const BEACON_EXP: &str = "10";

fn artifacts_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381")
}

fn snarkjs() -> Command {
    resources::snarkjs()
}

fn have_snarkjs(test: &str) -> bool {
    match snarkjs().arg("--version").output() {
        Ok(o) if String::from_utf8_lossy(&o.stdout).starts_with("snarkjs@0.7.6") => true,
        _ => {
            resources::skip(format_args!(
                "{test}: need snarkjs@0.7.6 (point $SNARKJS at its cli.js)"
            ));
            false
        }
    }
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-bls-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run with stdout and stderr in files, which snarkjs' `process.exit` cannot truncate.
fn run(cmd: &mut Command) -> Output {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("snarkjs-bls-out-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (out, err) = (dir.join("stdout"), dir.join("stderr"));
    let status = cmd
        .stdout(std::fs::File::create(&out).unwrap())
        .stderr(std::fs::File::create(&err).unwrap())
        .status()
        .unwrap_or_else(|e| panic!("failed to run {cmd:?}: {e}"));
    let o = Output {
        status,
        stdout: std::fs::read(&out).unwrap(),
        stderr: std::fs::read(&err).unwrap(),
    };
    let _ = std::fs::remove_dir_all(&dir);
    o
}

/// A snarkjs command that must succeed; its stdout. snarkjs exits 0 from some failed
/// checks after logging an error, so the log is checked for one too.
fn sj<S: AsRef<std::ffi::OsStr>>(args: &[S]) -> Vec<u8> {
    let o = run(snarkjs().args(args));
    let text = String::from_utf8_lossy(&o.stdout);
    let shown: Vec<_> = args.iter().map(|a| a.as_ref().to_owned()).collect();
    assert!(
        o.status.success() && !text.contains("[ERROR]"),
        "snarkjs {shown:?} failed:\n{text}{}",
        String::from_utf8_lossy(&o.stderr)
    );
    o.stdout
}

fn p(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn assert_same_file(what: &str, ours: &Path, theirs: &Path) {
    assert_same(
        what,
        &std::fs::read(ours).unwrap(),
        &std::fs::read(theirs).unwrap(),
    );
}

fn assert_same(what: &str, ours: &[u8], theirs: &[u8]) {
    if ours == theirs {
        eprintln!("{what}: byte-identical ({} bytes)", ours.len());
        return;
    }
    let at = ours
        .iter()
        .zip(theirs)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(theirs.len()));
    panic!(
        "{what}: {} bytes against snarkjs' {}, first difference at byte {at}",
        ours.len(),
        theirs.len()
    );
}

/// The pinned stand-in for the 64 OS bytes a contribution mixes in.
fn os_bytes() -> [u8; 64] {
    std::array::from_fn(|i| i as u8)
}

/// The whole of phase 1 at [`POWER`], leaving `prepared.ptau` (made by us, checked against
/// snarkjs' own) in `dir` for phase 2.
fn phase1_against_snarkjs(dir: &Path) -> PathBuf {
    let f = |name: &str| dir.join(name);
    let pw = POWER.to_string();

    // new: no randomness at all, so the files are one file.
    phase1::ptau_new_of::<C>(POWER, &f("new.ptau")).unwrap();
    sj(&["powersoftau", "new", "bls12381", &pw, p(&f("new.sj.ptau"))]);
    assert_same_file("powersoftau new", &f("new.ptau"), &f("new.sj.ptau"));

    // contribute here, verify there.
    let params = ContributionParams {
        name: Some("snarkrs".into()),
        ..Default::default()
    };
    phase1::contribute_with_of::<C>(
        &f("new.ptau"),
        &f("c1.ptau"),
        params,
        rng_from_entropy_with(&os_bytes(), "bls entropy"),
        C::cpu_key_scale(),
    )
    .unwrap();
    sj(&["powersoftau", "verify", p(&f("c1.ptau"))]);

    // contribute there, verify here.
    sj(&[
        "powersoftau",
        "contribute",
        p(&f("c1.ptau")),
        p(&f("c2.ptau")),
        "-n=snarkjs",
        "-e=snarkjs entropy",
    ]);
    let report =
        phase1::verify_options_of::<C>(&f("c2.ptau"), &phase1::PtauVerifyOptions::default())
            .unwrap();
    assert_eq!(report.contribution_hashes.len(), 2);

    // beacon: deterministic, so byte for byte.
    phase1::contribute_source_of::<C>(
        &f("c2.ptau"),
        &f("b3.ptau"),
        Some("beacon"),
        KeySource::Beacon {
            hash: &beacon_bytes(),
            exp: 10,
        },
        C::cpu_key_scale(),
    )
    .unwrap();
    sj(&[
        "powersoftau",
        "beacon",
        p(&f("c2.ptau")),
        p(&f("b3.sj.ptau")),
        BEACON_HEX,
        BEACON_EXP,
        "-n=beacon",
    ]);
    assert_same_file("powersoftau beacon", &f("b3.ptau"), &f("b3.sj.ptau"));

    // The challenge exchange: export both ways, one response from each side, each
    // imported by both.
    challenge::export_challenge_of::<C>(&f("b3.ptau"), &f("challenge")).unwrap();
    sj(&[
        "powersoftau",
        "export",
        "challenge",
        p(&f("b3.ptau")),
        p(&f("challenge.sj")),
    ]);
    assert_same_file("export challenge", &f("challenge"), &f("challenge.sj"));

    challenge::challenge_contribute_source_of::<C>(
        &f("challenge"),
        &f("response"),
        KeySource::Rng(rng_from_entropy_with(&os_bytes(), "challenge entropy")),
        C::cpu_key_scale(),
    )
    .unwrap();
    sj(&[
        "powersoftau",
        "challenge",
        "contribute",
        "bls12381",
        p(&f("challenge")),
        p(&f("response.sj")),
        "-e=snarkjs challenge entropy",
    ]);
    for (response, tag) in [("response", "ours"), ("response.sj", "snarkjs'")] {
        let ours = f(&format!("i4-{response}.ptau"));
        let theirs = f(&format!("i4-{response}.sj.ptau"));
        challenge::import_response_of::<C>(
            &f("b3.ptau"),
            &f(response),
            &ours,
            Some("imported"),
            true,
        )
        .unwrap();
        sj(&[
            "powersoftau",
            "import",
            "response",
            p(&f("b3.ptau")),
            p(&f(response)),
            p(&theirs),
            "-n=imported",
        ]);
        assert_same_file(
            &format!("import response of {tag} response"),
            &ours,
            &theirs,
        );
    }
    sj(&["powersoftau", "verify", p(&f("i4-response.ptau"))]);
    phase1::verify_options_of::<C>(
        &f("i4-response.sj.ptau"),
        &phase1::PtauVerifyOptions::default(),
    )
    .unwrap();

    // prepare, then the three commands that reshape a prepared file.
    prepare::prepare_phase2_options_of::<C>(
        &f("i4-response.ptau"),
        &f("prepared.ptau"),
        C::cpu_group_fft(),
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    sj(&[
        "powersoftau",
        "prepare",
        "phase2",
        p(&f("i4-response.ptau")),
        p(&f("prepared.sj.ptau")),
    ]);
    assert_same_file(
        "prepare phase2",
        &f("prepared.ptau"),
        &f("prepared.sj.ptau"),
    );
    let report =
        phase1::verify_options_of::<C>(&f("prepared.ptau"), &phase1::PtauVerifyOptions::default())
            .unwrap();
    assert!(report.prepared);
    sj(&["powersoftau", "verify", p(&f("prepared.ptau"))]);

    let prepared = Ptau::<C>::open(&f("prepared.ptau")).unwrap();
    let mut json = Vec::new();
    ptau_export_json(&prepared, &mut json, &mut std::io::sink()).unwrap();
    sj(&[
        "powersoftau",
        "export",
        "json",
        p(&f("prepared.ptau")),
        p(&f("prepared.sj.json")),
    ]);
    assert_same(
        "powersoftau export json",
        &json,
        &std::fs::read(f("prepared.sj.json")).unwrap(),
    );

    let template = format!("{}/trunc_", dir.display());
    let ours = ptau_truncate(&prepared, &template, &mut Vec::new()).unwrap();
    let sj_dir = f("sj-trunc");
    std::fs::create_dir_all(&sj_dir).unwrap();
    std::fs::copy(f("prepared.ptau"), sj_dir.join("trunc.ptau")).unwrap();
    sj(&["powersoftau", "truncate", p(&sj_dir.join("trunc.ptau"))]);
    for path in &ours {
        let name = path.file_name().unwrap();
        assert_same_file(
            &format!("truncate {}", name.to_string_lossy()),
            path,
            &sj_dir.join(name),
        );
    }

    ptau_convert(
        &prepared,
        &f("converted.ptau"),
        C::cpu_group_fft(),
        &mut Vec::new(),
    )
    .unwrap();
    sj(&[
        "powersoftau",
        "convert",
        p(&f("prepared.ptau")),
        p(&f("converted.sj.ptau")),
    ]);
    assert_same_file(
        "powersoftau convert",
        &f("converted.ptau"),
        &f("converted.sj.ptau"),
    );
    f("prepared.ptau")
}

/// Phase 2 on one circuit against one prepared ptau.
fn phase2_against_snarkjs(dir: &Path, circuit: &Path, ptau: &Path) {
    let f = |name: &str| dir.join(name);
    let r1cs = circuit.join("circuit.r1cs");
    let msm = C::cpu_msm();

    // setup: deterministic, byte for byte.
    setup::setup_options_of::<C>(
        &r1cs,
        ptau,
        &f("init.zkey"),
        msm.as_ref(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    sj(&["groth16", "setup", p(&r1cs), p(ptau), p(&f("init.sj.zkey"))]);
    assert_same_file("groth16 setup", &f("init.zkey"), &f("init.sj.zkey"));

    // contribute here, verify there; contribute there, verify here.
    contribute::contribute_source_of::<C>(
        &f("init.zkey"),
        &f("z1.zkey"),
        Some("snarkrs"),
        KeySource::Rng(rng_from_entropy_with(&os_bytes(), "zkey entropy")),
        C::cpu_key_scale(),
    )
    .unwrap();
    sj(&["zkey", "verify", p(&r1cs), p(ptau), p(&f("z1.zkey"))]);
    sj(&[
        "zkey",
        "contribute",
        p(&f("z1.zkey")),
        p(&f("z2.zkey")),
        "-n=snarkjs",
        "-e=snarkjs zkey entropy",
    ]);
    for check in [Check::Exact, Check::Random] {
        contribute::verify_options_of::<C>(
            contribute::ZkeyVerifyFrom::R1cs {
                r1cs: &r1cs,
                setup_msm: msm.as_ref(),
                trust_ptau: false,
            },
            ptau,
            &f("z2.zkey"),
            msm.as_ref(),
            check,
            &contribute::ZkeyVerifyOptions::default(),
        )
        .unwrap();
        contribute::verify_options_of::<C>(
            contribute::ZkeyVerifyFrom::Init(&f("init.zkey")),
            ptau,
            &f("z2.zkey"),
            msm.as_ref(),
            check,
            &contribute::ZkeyVerifyOptions::default(),
        )
        .unwrap();
    }

    // beacon: byte for byte.
    contribute::contribute_source_of::<C>(
        &f("z2.zkey"),
        &f("z3.zkey"),
        Some("beacon"),
        KeySource::Beacon {
            hash: &beacon_bytes(),
            exp: 10,
        },
        C::cpu_key_scale(),
    )
    .unwrap();
    sj(&[
        "zkey",
        "beacon",
        p(&f("z2.zkey")),
        p(&f("z3.sj.zkey")),
        BEACON_HEX,
        BEACON_EXP,
        "-n=beacon",
    ]);
    assert_same_file("zkey beacon", &f("z3.zkey"), &f("z3.sj.zkey"));

    // bellman: export byte for byte, then a contribution from each side imported by both.
    bellman::export_bellman_of::<C>(&f("z3.zkey"), &f("z3.mpc")).unwrap();
    sj(&[
        "zkey",
        "export",
        "bellman",
        p(&f("z3.zkey")),
        p(&f("z3.sj.mpc")),
    ]);
    assert_same_file("zkey export bellman", &f("z3.mpc"), &f("z3.sj.mpc"));
    bellman::bellman_contribute_source_of::<C>(
        &f("z3.mpc"),
        &f("z4.mpc"),
        KeySource::Rng(rng_from_entropy_with(&os_bytes(), "bellman entropy")),
        C::cpu_key_scale(),
    )
    .unwrap();
    sj(&[
        "zkey",
        "bellman",
        "contribute",
        "bls12381",
        p(&f("z3.mpc")),
        p(&f("z4.sj.mpc")),
        "-e=snarkjs bellman entropy",
    ]);
    for (mpc, tag) in [("z4.mpc", "ours"), ("z4.sj.mpc", "snarkjs'")] {
        let ours = f(&format!("z5-{mpc}.zkey"));
        let theirs = f(&format!("z5-{mpc}.sj.zkey"));
        bellman::import_bellman_of::<C>(&f("z3.zkey"), &f(mpc), &ours, Some("bellman")).unwrap();
        sj(&[
            "zkey",
            "import",
            "bellman",
            p(&f("z3.zkey")),
            p(&f(mpc)),
            p(&theirs),
            "-n=bellman",
        ]);
        assert_same_file(
            &format!("zkey import bellman of {tag} mpcparams"),
            &ours,
            &theirs,
        );
    }
    let last = f("z5-z4.mpc.zkey");
    sj(&["zkey", "verify", p(&r1cs), p(ptau), p(&last)]);
    contribute::verify_options_of::<C>(
        contribute::ZkeyVerifyFrom::R1cs {
            r1cs: &r1cs,
            setup_msm: msm.as_ref(),
            trust_ptau: false,
        },
        ptau,
        &last,
        msm.as_ref(),
        contribute::Check::Exact,
        &contribute::ZkeyVerifyOptions::default(),
    )
    .unwrap();

    // The verification key, and a proof made by snarkjs with our key.
    snarkrs_formats::export_json::zkey_export_verificationkey(
        &last,
        std::fs::File::create(f("vkey.json")).unwrap(),
    )
    .unwrap();
    sj(&[
        "zkey",
        "export",
        "verificationkey",
        p(&last),
        p(&f("vkey.sj.json")),
    ]);
    assert_same_file(
        "zkey export verificationkey",
        &f("vkey.json"),
        &f("vkey.sj.json"),
    );
    sj(&[
        "groth16",
        "prove",
        p(&last),
        p(&circuit.join("circuit.wtns")),
        p(&f("proof.json")),
        p(&f("public.json")),
    ]);
    let out = sj(&[
        "groth16",
        "verify",
        p(&f("vkey.json")),
        p(&f("public.json")),
        p(&f("proof.json")),
    ]);
    assert!(String::from_utf8_lossy(&out).contains("OK!"));
}

/// `bench/ptau/bls12381_local_18.ptau`, which `bench/scripts/gen-artifacts-bls12381.sh`
/// makes with snarkjs in tens of minutes. Missing, it is made here instead, by this crate:
/// `powersoftau new`, one contribution and `prepare phase2` at power 18, a few minutes on
/// the CPU. The tests on it hold this crate and snarkjs to the same file, so either maker
/// serves. Tests of this binary that ask at once wait for the one making it.
fn local_ptau_18(test: &str) -> PathBuf {
    static MAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let ptau =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ptau/bls12381_local_18.ptau");
    let _one = MAKING.lock().unwrap_or_else(|p| p.into_inner());
    if ptau.is_file() {
        return ptau;
    }
    eprintln!(
        "{test}: making {} (power 18, a few minutes; gen-artifacts-bls12381.sh makes it with \
         snarkjs instead)",
        ptau.display()
    );
    let dir = ptau.parent().unwrap();
    std::fs::create_dir_all(dir).unwrap();
    // Beside the file and named by process, so a test binary running at the same time
    // makes its own and the rename leaves one whole file either way.
    let f = |step: &str| dir.join(format!("bls12381_local_18.{step}-{}", std::process::id()));
    phase1::ptau_new_of::<C>(18, &f("new")).unwrap();
    let params = ContributionParams {
        name: Some("bench".into()),
        ..Default::default()
    };
    phase1::contribute_with_of::<C>(
        &f("new"),
        &f("c1"),
        params,
        rng_from_entropy_with(&os_bytes(), "bls entropy"),
        C::cpu_key_scale(),
    )
    .unwrap();
    prepare::prepare_phase2_options_of::<C>(
        &f("c1"),
        &f("prepared"),
        C::cpu_group_fft(),
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    std::fs::rename(f("prepared"), &ptau).unwrap();
    for step in ["new", "c1"] {
        let _ = std::fs::remove_file(f(step));
    }
    ptau
}

fn circuit(test: &str, name: &str) -> Option<PathBuf> {
    let dir = artifacts_root().join(name);
    resources::complete_files(&dir, &["circuit.r1cs", "circuit.wtns"], test).then_some(dir)
}

/// Phase 1 here and in snarkjs, then phase 2 on `tiny_mul` against the ptau phase 1 made,
/// at its own power: `cirPower` below it, so setup reads the `2*domainSize` block of
/// section 12 that only this crate's transform wrote.
#[test]
fn ceremony_matches_snarkjs() {
    if !have_snarkjs("ceremony_matches_snarkjs") {
        return;
    }
    let Some(tiny) = circuit("ceremony_matches_snarkjs", "tiny_mul") else {
        return;
    };
    let dir = scratch("ceremony");
    let ptau = phase1_against_snarkjs(&dir);
    let p2 = dir.join("phase2");
    std::fs::create_dir_all(&p2).unwrap();
    phase2_against_snarkjs(&p2, &tiny, &ptau);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Phase 2 on a circuit of 2^12 constraints against the 2^18 ptau ([`local_ptau_18`]).
#[test]
fn phase2_on_a_larger_circuit_matches_snarkjs() {
    let test = "phase2_on_a_larger_circuit_matches_snarkjs";
    if !have_snarkjs(test) {
        return;
    }
    let Some(circuit) = circuit(test, "js_1x1_d8") else {
        return;
    };
    let ptau = local_ptau_18(test);
    let dir = scratch("phase2-js");
    phase2_against_snarkjs(&dir, &circuit, &ptau);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `r1cs info`, `r1cs export json` and `wtns check` print what snarkjs prints for a
/// BLS12-381 circuit.
#[test]
fn r1cs_and_wtns_commands_match_snarkjs() {
    let test = "r1cs_and_wtns_commands_match_snarkjs";
    if !have_snarkjs(test) {
        return;
    }
    let dir = scratch("r1cs");
    for name in ["tiny_mul", "js_1x1_d8"] {
        let Some(c) = circuit(test, name) else {
            continue;
        };
        let path = c.join("circuit.r1cs");
        let r1cs = R1cs::<C>::open(&path).unwrap();

        let theirs = sj(&["r1cs", "info", p(&path)]);
        let mut log = Logplease::new(Vec::new());
        r1cs_info(&r1cs, &mut log).unwrap();
        assert_same(&format!("{name} r1cs info"), &log.out, &theirs);

        let json = dir.join(format!("{name}.json"));
        sj(&["r1cs", "export", "json", p(&path), p(&json)]);
        let mut ours = Vec::new();
        r1cs_export_json(&r1cs, &mut ours).unwrap();
        assert_same(
            &format!("{name} r1cs export json"),
            &ours,
            &std::fs::read(&json).unwrap(),
        );

        let wtns = c.join("circuit.wtns");
        let theirs = sj(&["wtns", "check", p(&path), p(&wtns)]);
        let mut log = Logplease::new(Vec::new());
        assert!(wtns_check_of::<C, _>(&path, &wtns, &mut log).unwrap());
        assert_same(&format!("{name} wtns check"), &log.out, &theirs);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A BLS12-381 file is named by its header and refused by name on the BN254 entry points,
/// and the Solidity verifier renders the EIP-2537 contract for it.
#[test]
fn files_name_their_curve_and_bn254_refuses_them() {
    let test = "files_name_their_curve_and_bn254_refuses_them";
    let Some(tiny) = circuit(test, "tiny_mul") else {
        return;
    };
    let zkey = tiny.join("circuit.zkey");
    let r1cs = tiny.join("circuit.r1cs");
    let dir = scratch("names");
    let ptau = dir.join("new.ptau");
    phase1::ptau_new_of::<C>(4, &ptau).unwrap();

    assert_eq!(
        snarkrs_formats::probe::ptau_curve(&ptau).unwrap(),
        CurveId::Bls12_381
    );
    assert_eq!(
        snarkrs_formats::probe::r1cs_curve(&r1cs).unwrap(),
        CurveId::Bls12_381
    );
    assert_eq!(
        snarkrs_formats::probe::zkey_curve(&zkey).unwrap(),
        CurveId::Bls12_381
    );

    let wrong = |e: CeremonyError| {
        assert!(
            matches!(
                e,
                CeremonyError::Zkey(snarkrs_formats::ZkeyError::WrongCurve {
                    expected: CurveId::Bn254,
                    found: Some(CurveId::Bls12_381)
                })
            ),
            "{e}"
        )
    };
    wrong(
        snarkrs_ceremony::ptau::Ptau::<Bn254>::open(&ptau)
            .err()
            .unwrap(),
    );
    wrong(
        snarkrs_ceremony::r1cs::R1cs::<Bn254>::open(&r1cs)
            .err()
            .unwrap(),
    );
    wrong(
        phase1::verify_options_of::<Bn254>(&ptau, &phase1::PtauVerifyOptions::default())
            .unwrap_err(),
    );
    let sol = snarkrs_ceremony::solidity::solidity_verifier(&zkey).unwrap();
    assert!(sol.contains("PAIRING_CHECK"), "{sol}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// An r1cs of `n_constraints` constraints, one public output and one private input: a
/// squaring chain from the input to the output, each `A` with the constant one at a
/// coefficient of its own. Its domain is `2^(floor(log2(n_constraints + 1)) + 1)`.
fn chain_r1cs(path: &Path, n_constraints: u32) {
    let n = n_constraints;
    let coef = |v: u32| {
        let mut b = [0u8; 32];
        b[..4].copy_from_slice(&v.to_le_bytes());
        b
    };
    let mut w = BinFileWriter::create(path, R1CS_MAGIC, 1, 3).unwrap();
    w.start_section(1).unwrap();
    w.write_prime(&CurveId::Bls12_381.r_le()).unwrap();
    // nWires, nPubOut, nPubIn, nPrvIn, nLabels, nConstraints.
    for v in [n + 2, 1, 0, 1] {
        w.write_u32(v).unwrap();
    }
    w.write_u64(u64::from(n + 2)).unwrap();
    w.write_u32(n).unwrap();
    w.end_section().unwrap();
    w.start_section(2).unwrap();
    for k in 0..n {
        // Wire 2 is the input, 3.. the chain, 1 the output the last constraint writes.
        let (from, to) = (k + 2, if k + 1 == n { 1 } else { k + 3 });
        w.write_u32(2).unwrap();
        for (wire, c) in [(0, k + 1), (from, 1)] {
            w.write_u32(wire).unwrap();
            w.write_bytes(&coef(c)).unwrap();
        }
        for (wire, c) in [(from, 1), (to, 1)] {
            w.write_u32(1).unwrap();
            w.write_u32(wire).unwrap();
            w.write_bytes(&coef(c)).unwrap();
        }
    }
    w.end_section().unwrap();
    w.start_section(3).unwrap();
    for label in 0..u64::from(n + 2) {
        w.write_u64(label).unwrap();
    }
    w.end_section().unwrap();
    w.finish().unwrap();
}

/// A `2^15` circuit against a ptau of power exactly 15, the smallest shape where snarkjs'
/// `hashHPoints` hashes one G1 point past the end of section 2: section 3's header and the
/// start of `tauG2[0]`, whose `y` is at or above `q`, so `csHash` depends on wasmcurves'
/// 381-bit wrapping arithmetic. `groth16 setup` writes snarkjs' key byte for byte, in RAM
/// and through the scratch file; snarkjs' `zkey verify` accepts a contribution to it, and
/// ours accepts a snarkjs contribution to snarkjs' key under both checks, in RAM and
/// spilled.
///
/// The ptau is [`local_ptau_18`]'s truncated to power 15.
#[test]
fn exact_power_setup_matches_snarkjs() {
    let test = "exact_power_setup_matches_snarkjs";
    if !have_snarkjs(test) {
        return;
    }
    let big = local_ptau_18(test);
    let dir = scratch("exact-power");
    let f = |name: &str| dir.join(name);
    let template = format!("{}/p_", dir.display());
    let ptau = ptau_truncate_powers(
        &Ptau::<C>::open(&big).unwrap(),
        &template,
        &[15],
        &mut Vec::new(),
    )
    .unwrap()
    .remove(0);
    let r1cs = f("chain.r1cs");
    chain_r1cs(&r1cs, 20_000);
    assert_eq!(R1cs::<C>::open(&r1cs).unwrap().header().cir_power(), 15);
    let msm = C::cpu_msm();
    let msm = msm.as_ref();
    let spilled = Spill {
        policy: RamPolicy::Limit(1),
        dir: None,
    };

    sj(&[
        "groth16",
        "setup",
        p(&r1cs),
        p(&ptau),
        p(&f("init.sj.zkey")),
    ]);
    for (name, spill) in [
        ("init.zkey", Spill::off()),
        ("init.spill.zkey", spilled.clone()),
    ] {
        setup::setup_options_of::<C>(
            &r1cs,
            &ptau,
            &f(name),
            msm,
            &setup::SetupOptions {
                spill: spill.clone(),
                ..setup::SetupOptions::default()
            },
        )
        .unwrap();
        assert_same_file(
            &format!("groth16 setup ({name})"),
            &f(name),
            &f("init.sj.zkey"),
        );
    }
    // A contribution on each side, since a key with none is refused here; csHash, which
    // carries the overrun, is what both verifiers recompute from the r1cs and the ptau.
    contribute::contribute_source_of::<C>(
        &f("init.zkey"),
        &f("z1.zkey"),
        Some("snarkrs"),
        KeySource::Rng(rng_from_entropy_with(&os_bytes(), "zkey entropy")),
        C::cpu_key_scale(),
    )
    .unwrap();
    sj(&["zkey", "verify", p(&r1cs), p(&ptau), p(&f("z1.zkey"))]);
    sj(&[
        "zkey",
        "contribute",
        p(&f("init.sj.zkey")),
        p(&f("z1.sj.zkey")),
        "-n=snarkjs",
        "-e=snarkjs zkey entropy",
    ]);
    for spill in [Spill::off(), spilled] {
        for check in [Check::Exact, Check::Random] {
            contribute::verify_options_of::<C>(
                contribute::ZkeyVerifyFrom::R1cs {
                    r1cs: &r1cs,
                    setup_msm: msm,
                    trust_ptau: false,
                },
                &ptau,
                &f("z1.sj.zkey"),
                msm,
                check,
                &contribute::ZkeyVerifyOptions {
                    spill: spill.clone(),
                    ..contribute::ZkeyVerifyOptions::default()
                },
            )
            .unwrap_or_else(|e| panic!("zkey verify ({check:?}, {spill:?}): {e}"));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A G1 point of order prime to `r`: a curve point outside the subgroup, times `r`. Added
/// to a point of the subgroup it changes nothing a pairing sees.
fn cofactor_point() -> snarkrs_field::bls12_381::G1Affine {
    use snarkrs_field::bls12_381::{Fq, Fr, G1Affine};
    use snarkrs_field::{AffineRepr, CurveGroup, One, PrimeField};
    let mut x = Fq::one();
    loop {
        if let Some(p) = G1Affine::get_point_from_x_unchecked(x, false) {
            let t = p.mul_bigint(Fr::MODULUS).into_affine();
            if !t.infinity {
                assert!(t.is_on_curve() && !t.is_in_correct_subgroup_assuming_on_curve());
                return t;
            }
        }
        x += Fq::one();
    }
}

/// `zkey verify` refuses a final key whose L (section 8) or H (section 9) holds a point
/// outside the order-r subgroup, in both forms and under both checks. The point is the
/// right one plus a point of order prime to `r`, which the two sections' ratio checks
/// cannot see: a pairing is blind to that part, and section 8 only meets 32-bit scalars,
/// which take no endomorphism and so no subgroup check on the way to the sum.
#[test]
fn zkey_verify_refuses_an_l_or_h_point_outside_the_subgroup() {
    use snarkrs_field::CurveGroup;
    let test = "zkey_verify_refuses_an_l_or_h_point_outside_the_subgroup";
    let Some(circuit) = circuit(test, "js_1x1_d8") else {
        return;
    };
    let ptau = local_ptau_18(test);
    let dir = scratch("subgroup-l-h");
    let f = |name: &str| dir.join(name);
    let r1cs = circuit.join("circuit.r1cs");
    let msm = C::cpu_msm();
    let msm = msm.as_ref();
    setup::setup_options_of::<C>(
        &r1cs,
        &ptau,
        &f("init.zkey"),
        msm,
        &setup::SetupOptions::default(),
    )
    .unwrap();
    contribute::contribute_source_of::<C>(
        &f("init.zkey"),
        &f("z1.zkey"),
        Some("snarkrs"),
        KeySource::Rng(rng_from_entropy_with(&os_bytes(), "zkey entropy")),
        C::cpu_key_scale(),
    )
    .unwrap();
    contribute::contribute_source_of::<C>(
        &f("z1.zkey"),
        &f("final.zkey"),
        Some("beacon"),
        KeySource::Beacon {
            hash: &beacon_bytes(),
            exp: 10,
        },
        C::cpu_key_scale(),
    )
    .unwrap();
    let verify_all = |key: &Path| {
        let mut out = Vec::new();
        for check in [Check::Exact, Check::Random] {
            out.push((
                format!("init, {}", check.name()),
                contribute::verify_options_of::<C>(
                    contribute::ZkeyVerifyFrom::Init(&f("init.zkey")),
                    &ptau,
                    key,
                    msm,
                    check,
                    &contribute::ZkeyVerifyOptions::default(),
                ),
            ));
            out.push((
                format!("r1cs, {}", check.name()),
                contribute::verify_options_of::<C>(
                    contribute::ZkeyVerifyFrom::R1cs {
                        r1cs: &r1cs,
                        setup_msm: msm,
                        trust_ptau: false,
                    },
                    &ptau,
                    key,
                    msm,
                    check,
                    &contribute::ZkeyVerifyOptions::default(),
                ),
            ));
        }
        out
    };
    for (form, verdict) in verify_all(&f("final.zkey")) {
        verdict.unwrap_or_else(|e| panic!("the untouched key, {form}: {e}"));
    }

    let pristine = std::fs::read(f("final.zkey")).unwrap();
    let sections: Vec<(u32, usize, usize)> = {
        let file = snarkrs_formats::binfile::BinFile::open(&f("final.zkey"), b"zkey", 2).unwrap();
        file.sections()
            .iter()
            .map(|s| (s.id, s.start, s.len))
            .collect()
    };
    let sg1 = C::SG1;
    let t = cofactor_point();
    let mut wrong = Vec::new();
    for (id, what) in [(8u32, "L"), (9, "H")] {
        let &(_, start, len) = sections.iter().find(|s| s.0 == id).unwrap();
        let points = len / sg1;
        // The first, one inside and the last, so no chunk's edge hides one.
        for at in [0, points / 2, points - 1] {
            let mut bytes = pristine.clone();
            let slot = &mut bytes[start + at * sg1..][..sg1];
            let p = <G1 as Group<C>>::decode_lem(slot).unwrap();
            let moved = (p + t).into_affine();
            assert!(moved.is_on_curve() && !moved.is_in_correct_subgroup_assuming_on_curve());
            <G1 as Group<C>>::encode_lem(&moved, slot);
            std::fs::write(f("bad.zkey"), &bytes).unwrap();
            let want = format!(
                "{what} section does not match: point {at} is off the curve or outside the \
                 order-r subgroup"
            );
            for (form, verdict) in verify_all(&f("bad.zkey")) {
                match verdict {
                    Ok(_) => wrong.push(format!("{what} point {at}, {form}: accepted")),
                    Err(e) if !e.to_string().contains(&want) => {
                        wrong.push(format!("{what} point {at}, {form}: {e}"))
                    }
                    Err(_) => {}
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}
