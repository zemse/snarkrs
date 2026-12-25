//! The r1cs, witness and ptau commands this crate backs, diffed byte for byte against
//! snarkjs itself.
//!
//! Every test runs snarkjs and our function on the same input and compares the whole
//! output: the JSON or ptau file, or the text printed to stdout. Logged lines are framed
//! with [`Logplease`], so the comparison covers snarkjs' colour codes too.
//!
//! snarkjs is `$SNARKJS` when set, either an executable or a `cli.js` to run under node,
//! and `snarkjs` on `PATH` otherwise. The reference is 0.7.6 or 0.8.1, and any other version skips,
//! as does everything when snarkjs or the artifacts under `bench/artifacts` are absent.
//! The circom-compiled cases additionally need `circom` on `PATH`, since the artifacts
//! carry no `.sym` and no custom gates.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use snarkrs_ceremony::contribute;
use snarkrs_ceremony::ptau::Ptau;
use snarkrs_ceremony::ptau_export::{
    ptau_convert, ptau_export_json, ptau_truncate, truncate_template,
};
use snarkrs_ceremony::r1cs::{R1cs, R1CS_MAGIC};
use snarkrs_ceremony::r1cs_export::{r1cs_export_json, r1cs_info, r1cs_print};
use snarkrs_ceremony::snarkjs_log::Logplease;
use snarkrs_ceremony::sym::Syms;
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::write::BinFileWriter;
use snarkrs_ceremony::wtns_check::wtns_check;
use snarkrs_ceremony::{phase1, prepare, setup};
use snarkrs_ceremony::{CeremonyCurve, CeremonyError, CpuGroupFft, KeySource};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{BigInteger, Bn254, PrimeField};
use snarkrs_formats::wtns::wtns_bytes;

/// Small enough that snarkjs finishes each in a second or two.
const VARIANTS: [&str; 2] = ["tiny_mul", "js_1x1_d8"];

fn artifacts_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts")
}

fn snarkjs() -> Command {
    resources::snarkjs()
}

/// Whether the reference snarkjs runs, printing the skip when it does not. Only 0.7.6
/// and 0.8.1 count: the outputs are pinned to them, and 0.7.2 already differs (`wtns check` there
/// logs "Ouputs:").
fn have_snarkjs(test: &str) -> bool {
    match snarkjs().arg("--version").output() {
        Ok(o) if resources::snarkjs_version(&o.stdout).is_some() => true,
        Ok(o) => {
            let banner = String::from_utf8_lossy(&o.stdout);
            resources::skip(format_args!(
                "{test}: found {}, need snarkjs 0.7.6 or 0.8.1 (point $SNARKJS at its cli.js)",
                banner.lines().next().unwrap_or("an unknown snarkjs")
            ));
            false
        }
        Err(_) => {
            resources::skip(format_args!("{test}: snarkjs not found"));
            false
        }
    }
}

fn variants(test: &str) -> Vec<PathBuf> {
    let dirs: Vec<PathBuf> = VARIANTS
        .iter()
        .map(|v| artifacts_root().join(v))
        .filter(|d| resources::complete_files(d, &["circuit.r1cs"], test))
        .collect();
    if dirs.is_empty() {
        resources::skip(format_args!("{test}: no artifacts under bench/artifacts"));
    }
    dirs
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-ceremony-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run with stdout and stderr sent to files rather than pipes. snarkjs ends with
/// `process.exit`, and Node writes to a pipe asynchronously, so a pipe loses the tail of a
/// large print (`r1cs print` on js_1x1_d8 came back 460 KB short); writes to a file are
/// synchronous.
fn run(cmd: &mut Command) -> Output {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("snarkjs-out-{}-{n}", std::process::id()));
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

/// Run a snarkjs command that must succeed and return its stdout.
fn snarkjs_ok(args: &[&std::ffi::OsStr]) -> Vec<u8> {
    let o = run(snarkjs().args(args));
    assert!(o.status.success(), "snarkjs {args:?} failed: {o:?}");
    o.stdout
}

/// First differing byte, with context, so a mismatch in a megabyte of output is readable.
fn assert_same(what: &str, ours: &[u8], theirs: &[u8]) {
    if ours == theirs {
        return;
    }
    let at = ours
        .iter()
        .zip(theirs)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(theirs.len()));
    let ctx = |b: &[u8]| {
        String::from_utf8_lossy(&b[at.saturating_sub(80).min(b.len())..(at + 80).min(b.len())])
            .into_owned()
    };
    panic!(
        "{what}: differs at byte {at} ({} vs {} bytes)\n--- ours\n{}\n--- snarkjs\n{}",
        ours.len(),
        theirs.len(),
        ctx(ours),
        ctx(theirs)
    );
}

/// A circuit with one custom gate, so sections 4 and 5 exist. circom accepts it for R1CS
/// output; snarkjs' setup would ignore the gate, but the exporters do not.
const CUSTOM_GATE_CIRCOM: &str = r#"pragma circom 2.0.6;
pragma custom_templates;

template custom Gate(k) {
    signal input a;
    signal input b;
    signal output c;
    c <-- a * b + k;
}

template Main() {
    signal input a;
    signal input b;
    signal output c;
    signal t;
    t <== a * b;
    component g = Gate(7);
    g.a <== t;
    g.b <== b;
    c <== g.c;
}
component main {public [a]} = Main();
"#;

/// `(r1cs, sym)` pairs circom compiles into `out`: the tiny_mul source and the custom-gate
/// circuit. Empty, with a message, when circom is not installed.
fn circom_circuits(test: &str, out: &Path) -> Vec<(PathBuf, PathBuf)> {
    if Command::new("circom").arg("--version").output().is_err() {
        resources::skip(format_args!(
            "{test}: circom not found, skipping the compiled circuits"
        ));
        return Vec::new();
    }
    let mut sources = vec![("custom_gate".to_string(), CUSTOM_GATE_CIRCOM.to_string())];
    let tiny = artifacts_root().join("tiny_mul/circuit.circom");
    match std::fs::read_to_string(&tiny) {
        Ok(src) => sources.push(("tiny_mul".to_string(), src)),
        Err(_) => resources::skip(format_args!("{test}: missing {}", tiny.display())),
    }
    sources
        .into_iter()
        .map(|(name, src)| {
            let file = out.join(format!("{name}.circom"));
            std::fs::write(&file, src).unwrap();
            let o = run(Command::new("circom")
                .arg(&file)
                .args(["--r1cs", "--sym", "-o"])
                .arg(out));
            assert!(o.status.success(), "circom {name} failed: {o:?}");
            (
                out.join(format!("{name}.r1cs")),
                out.join(format!("{name}.sym")),
            )
        })
        .collect()
}

#[test]
fn r1cs_info_matches_snarkjs() {
    if !have_snarkjs("r1cs_info_matches_snarkjs") {
        return;
    }
    for dir in variants("r1cs_info_matches_snarkjs") {
        let path = dir.join("circuit.r1cs");
        let theirs = snarkjs_ok(&["r1cs".as_ref(), "info".as_ref(), path.as_os_str()]);
        let mut log = Logplease::new(Vec::new());
        r1cs_info(&R1cs::<Bn254>::open(&path).unwrap(), &mut log).unwrap();
        assert_same(&format!("{} r1cs info", path.display()), &log.out, &theirs);
    }
}

#[test]
fn r1cs_export_json_matches_snarkjs() {
    if !have_snarkjs("r1cs_export_json_matches_snarkjs") {
        return;
    }
    let out = scratch("r1cs-json");
    let mut r1cs_files: Vec<PathBuf> = variants("r1cs_export_json_matches_snarkjs")
        .into_iter()
        .map(|d| d.join("circuit.r1cs"))
        .collect();
    r1cs_files.extend(
        circom_circuits("r1cs_export_json_matches_snarkjs", &out)
            .into_iter()
            .map(|(r1cs, _)| r1cs),
    );
    for path in r1cs_files {
        let theirs = out.join("snarkjs.json");
        snarkjs_ok(&[
            "r1cs".as_ref(),
            "export".as_ref(),
            "json".as_ref(),
            path.as_os_str(),
            theirs.as_os_str(),
        ]);
        let mut ours = Vec::new();
        r1cs_export_json(&R1cs::<Bn254>::open(&path).unwrap(), &mut ours).unwrap();
        assert_same(
            &format!("{} r1cs export json", path.display()),
            &ours,
            &std::fs::read(&theirs).unwrap(),
        );
    }
}

/// A `.sym` for the artifact circuits that exercises every quirk of `loadsyms.js` the
/// printer can see: a CRLF line, an alias appended with `|`, a line for wire 0, a name
/// with a comma (dropped), a padded index (never looked up), an empty name replaced by a
/// later one, and wires left unnamed so they print as `undefined`.
const QUIRKY_SYM: &str = "\u{feff}1,1,0,main.out\n2,2,0,main.a\r\n3,2,0,main.alias\n\
    4,-1,0,main.gone\n5,03,0,main.padded\n6,3,0,has,comma\n7,4,0,\n8,4,0,main.late\n\
    9,0,0,main.const\n";

#[test]
fn r1cs_print_matches_snarkjs() {
    if !have_snarkjs("r1cs_print_matches_snarkjs") {
        return;
    }
    let out = scratch("r1cs-print");
    let quirky = out.join("quirky.sym");
    std::fs::write(&quirky, QUIRKY_SYM).unwrap();
    let mut cases: Vec<(PathBuf, PathBuf)> = variants("r1cs_print_matches_snarkjs")
        .into_iter()
        .map(|d| (d.join("circuit.r1cs"), quirky.clone()))
        .collect();
    cases.extend(circom_circuits("r1cs_print_matches_snarkjs", &out));
    for (r1cs, sym) in cases {
        let theirs = snarkjs_ok(&[
            "r1cs".as_ref(),
            "print".as_ref(),
            r1cs.as_os_str(),
            sym.as_os_str(),
        ]);
        let mut log = Logplease::new(Vec::new());
        r1cs_print(
            &R1cs::<Bn254>::open(&r1cs).unwrap(),
            &Syms::load(&sym).unwrap(),
            &mut log,
        )
        .unwrap();
        assert_same(
            &format!("{} with {} r1cs print", r1cs.display(), sym.display()),
            &log.out,
            &theirs,
        );
    }
}

/// The terms of one linear combination, signal then coefficient.
type Terms = &'static [(u32, i64)];

/// An r1cs of these constraints over signals 0 to 3: ONE, an output and two private
/// inputs, the names of [`HAND_SYM`].
fn hand_r1cs<C: CeremonyCurve>(path: &Path, constraints: &[[Terms; 3]]) {
    let mut w = BinFileWriter::create(path, R1CS_MAGIC, 1, 3).unwrap();
    w.start_section(1).unwrap();
    w.write_prime(&C::ID.r_le()).unwrap();
    for v in [4, 1, 0, 2] {
        w.write_u32(v).unwrap();
    }
    w.write_u64(4).unwrap();
    w.write_u32(constraints.len() as u32).unwrap();
    w.end_section().unwrap();
    w.start_section(2).unwrap();
    for terms in constraints.iter().flatten() {
        w.write_u32(terms.len() as u32).unwrap();
        for &(signal, coef) in *terms {
            w.write_u32(signal).unwrap();
            let coef = C::ScalarField::from(coef).into_bigint().to_bytes_le();
            w.write_bytes(&coef).unwrap();
        }
    }
    w.end_section().unwrap();
    w.start_section(3).unwrap();
    for label in 0..4 {
        w.write_u64(label).unwrap();
    }
    w.end_section().unwrap();
    w.finish().unwrap();
}

const HAND_SYM: &str = "1,1,0,main.out\n2,2,0,main.a\n3,3,0,main.b\n";

/// A constant is its value alone, first or last, 1 and -1 included, as 0.8 prints it;
/// 0.7.6 wrote a 5 as `51`.
#[test]
fn r1cs_print_writes_a_constant_as_its_value() {
    r1cs_print_constants::<Bn254>("bn254");
    r1cs_print_constants::<Bls12_381>("bls12_381");
}

fn r1cs_print_constants<C: CeremonyCurve>(curve: &str) {
    let out = scratch(&format!("r1cs-print-constants-{curve}"));
    let (r1cs, sym) = (out.join("hand.r1cs"), out.join("hand.sym"));
    std::fs::write(&sym, HAND_SYM).unwrap();
    hand_r1cs::<C>(
        &r1cs,
        &[
            [&[(0, 5), (2, 1)], &[(3, 1), (0, 7)], &[(0, 1)]],
            [&[(0, 1), (2, 1)], &[(0, -1)], &[]],
            [&[(2, -1)], &[(0, 0)], &[(1, 2), (0, -3)]],
        ],
    );
    let mut lines = Vec::new();
    r1cs_print(
        &R1cs::<C>::open(&r1cs).unwrap(),
        &Syms::load(&sym).unwrap(),
        &mut lines,
    )
    .unwrap();
    let minus = |v: i64| C::ScalarField::from(-v).to_string();
    assert_eq!(
        lines.iter().map(|(_, l)| l.as_str()).collect::<Vec<_>>(),
        [
            "[ 5 +main.a ] * [ 7 +main.b ] - [ 1 ] = 0".to_owned(),
            format!("[ 1 +main.a ] * [ {} ] - [  ] = 0", minus(1)),
            format!(
                "[ {}main.a ] * [ 0 ] - [ {} +2main.out ] = 0",
                minus(1),
                minus(3)
            ),
        ]
    );
    if have_snarkjs("r1cs_print_writes_a_constant_as_its_value") && resources::snarkjs_is("0.8.1") {
        let theirs = snarkjs_ok(&[
            "r1cs".as_ref(),
            "print".as_ref(),
            r1cs.as_os_str(),
            sym.as_os_str(),
        ]);
        let mut log = Logplease::new(Vec::new());
        r1cs_print(
            &R1cs::<C>::open(&r1cs).unwrap(),
            &Syms::load(&sym).unwrap(),
            &mut log,
        )
        .unwrap();
        assert_same(&format!("{curve} r1cs print"), &log.out, &theirs);
    }
    let _ = std::fs::remove_dir_all(&out);
}

/// A signal twice in one linear combination, in A, B or C and wherever in it, is refused by
/// `groth16 setup`, `zkey verify r1cs` and `wtns check`, with the constraint named, as is a
/// signal the circuit does not have; 0.7.6 takes both. The same signal in two combinations
/// is no repeat, and a combination in any order is read as the ascending one.
#[test]
fn a_signal_repeated_in_a_combination_is_refused() {
    refuses_repeats::<Bn254>("bn128");
    refuses_repeats::<Bls12_381>("bls12381");
}

fn refuses_repeats<C: CeremonyCurve>(curve: &str) {
    const PRODUCT: [Terms; 3] = [&[(2, 1)], &[(3, 1)], &[(1, 1)]];
    let out = scratch(&format!("r1cs-repeats-{curve}"));
    let f = |name: &str| out.join(name);
    let msm = C::cpu_msm();
    let msm = msm.as_ref();
    phase1::ptau_new::<C>(3, &f("new.ptau")).unwrap();
    prepare::prepare_phase2::<C>(
        &f("new.ptau"),
        &f("p.ptau"),
        C::cpu_group_fft(),
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    // 2 * 3 = 6.
    let w = [1i64, 6, 2, 3].map(C::ScalarField::from);
    std::fs::write(f("w.wtns"), wtns_bytes(&w)).unwrap();
    let setup = |r1cs: &Path, key: &Path| {
        setup::setup::<C>(
            r1cs,
            &f("p.ptau"),
            key,
            msm,
            &setup::SetupOptions::default(),
        )
    };
    let theirs = have_snarkjs("a_signal_repeated_in_a_combination_is_refused")
        && resources::snarkjs_is("0.8.1");

    let good = f("good.r1cs");
    // Shares signals between combinations and lists one out of order.
    hand_r1cs::<C>(
        &good,
        &[PRODUCT, [&[(3, 1), (0, 0), (2, 0)], &[(2, 1)], &[(1, 1)]]],
    );
    setup(&good, &f("good.zkey")).unwrap();
    assert!(wtns_check::<C, _>(&good, &f("w.wtns"), &mut Vec::new()).unwrap());
    contribute::contribute::<C>(
        &f("good.zkey"),
        &f("final.zkey"),
        None,
        KeySource::Rng(rng_from_entropy_with(&[7; 64], "entropy")),
        C::cpu_key_scale(),
    )
    .unwrap();

    const REPEATED: Terms = &[(2, 1), (0, 5), (2, 3)];
    const ADJACENT: Terms = &[(0, 1), (2, 1), (2, 1)];
    let cases: [(&str, [Terms; 3], &str); 5] = [
        (
            "a",
            [REPEATED, &[(3, 1)], &[(1, 1)]],
            "signal 2 is repeated in linear combination A",
        ),
        (
            "b",
            [&[(2, 1)], REPEATED, &[(1, 1)]],
            "signal 2 is repeated in linear combination B",
        ),
        (
            "c",
            [&[(2, 1)], &[(3, 1)], REPEATED],
            "signal 2 is repeated in linear combination C",
        ),
        (
            "adjacent",
            [ADJACENT, &[(3, 1)], &[]],
            "signal 2 is repeated in linear combination A",
        ),
        (
            "range",
            [&[(2, 1)], &[(9, 1)], &[]],
            "constraint 1 references signal 9 of 4",
        ),
    ];
    for (name, second, want) in cases {
        let want = match name {
            "range" => want.to_owned(),
            _ => format!("{want} of constraint 1"),
        };
        let r1cs = f(&format!("{name}.r1cs"));
        hand_r1cs::<C>(&r1cs, &[PRODUCT, second]);
        let key = f("refused.zkey");
        for (command, result) in [
            ("groth16 setup", setup(&r1cs, &key).map(|_| ())),
            (
                "zkey verify r1cs",
                contribute::verify::<C>(
                    contribute::ZkeyVerifyFrom::R1cs {
                        r1cs: &r1cs,
                        setup_msm: msm,
                        trust_ptau: false,
                    },
                    &f("p.ptau"),
                    &f("final.zkey"),
                    msm,
                    contribute::Check::Exact,
                    &contribute::ZkeyVerifyOptions::default(),
                )
                .map(|_| ()),
            ),
            (
                "wtns check",
                wtns_check::<C, _>(&r1cs, &f("w.wtns"), &mut Vec::new()).map(|_| ()),
            ),
        ] {
            let err = result.expect_err(command).to_string();
            assert!(err.contains(&want), "{curve} {name} {command}: {err}");
        }
        assert!(!key.exists(), "{curve} {name}: a refused setup left a key");
        if !theirs {
            continue;
        }
        let (r1cs, ptau) = (r1cs.as_os_str(), f("p.ptau"));
        for args in [
            [
                "groth16".as_ref(),
                "setup".as_ref(),
                r1cs,
                ptau.as_os_str(),
                f("js.zkey").as_os_str(),
            ],
            [
                "zkey".as_ref(),
                "verify".as_ref(),
                r1cs,
                ptau.as_os_str(),
                f("final.zkey").as_os_str(),
            ],
            [
                "wtns".as_ref(),
                "check".as_ref(),
                r1cs,
                f("w.wtns").as_os_str(),
                "-v".as_ref(),
            ],
        ] {
            let o = run(snarkjs().args(args));
            let said = String::from_utf8_lossy(&o.stdout);
            assert!(!o.status.success(), "snarkjs took {name}: {said}");
            assert!(said.contains("r1cs file is not valid. Signal"), "{said}");
        }
    }
    let _ = std::fs::remove_dir_all(&out);
}

/// The witness bytes with value `k` of section 2 rewritten by `f`, which gets its 32 bytes.
fn edit_witness(wtns: &[u8], k: usize, f: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let file = snarkrs_formats::binfile::BinFile::from_bytes(wtns.to_vec(), b"wtns", 2).unwrap();
    let start = file.sections().iter().find(|s| s.id == 2).unwrap().start;
    let mut out = wtns.to_vec();
    f(&mut out[start + 32 * k..start + 32 * (k + 1)]);
    out
}

/// `v + r` in place, which fits in 256 bits for any `v < r` and is the same field element.
fn add_modulus(v: &mut [u8]) {
    let r = snarkrs_field::CurveId::Bn254.r_le();
    let mut carry = 0u16;
    for (b, m) in v.iter_mut().zip(r) {
        let s = *b as u16 + m as u16 + carry;
        *b = s as u8;
        carry = s >> 8;
    }
    assert_eq!(carry, 0);
}

/// A good witness passes, one with a wire nudged by one fails at the constraint snarkjs
/// names, and one holding `v + r` for a wire passes, because both sides reduce it.
#[test]
fn wtns_check_matches_snarkjs() {
    if !have_snarkjs("wtns_check_matches_snarkjs") {
        return;
    }
    let out = scratch("wtns-check");
    for dir in variants("wtns_check_matches_snarkjs") {
        let r1cs = dir.join("circuit.r1cs");
        let good = std::fs::read(dir.join("circuit.wtns")).unwrap();
        let n = (good.len() - 76) / 32;
        let cases = [
            ("good", good.clone(), true),
            (
                "nudged",
                edit_witness(&good, n - 1, |v| v[0] = v[0].wrapping_add(1)),
                false,
            ),
            ("plus_r", edit_witness(&good, n - 1, add_modulus), true),
        ];
        for (name, bytes, want) in cases {
            let wtns = out.join(format!("{name}.wtns"));
            std::fs::write(&wtns, bytes).unwrap();
            let o = run(snarkjs().args([
                "wtns".as_ref(),
                "check".as_ref(),
                r1cs.as_os_str(),
                wtns.as_os_str(),
            ]));
            assert_eq!(o.status.success(), want, "{name}: snarkjs said {o:?}");
            let mut log = Logplease::new(Vec::new());
            let got = wtns_check::<Bn254, _>(&r1cs, &wtns, &mut log).unwrap();
            assert_eq!(got, want, "{} {name}", dir.display());
            assert_same(
                &format!("{} {name} wtns check", dir.display()),
                &log.out,
                &o.stdout,
            );
        }
    }
}

/// A witness for another field is refused before any constraint is read, with the lines
/// snarkjs logs up to its throw and its message.
#[test]
fn wtns_check_refuses_another_curve_like_snarkjs() {
    if !have_snarkjs("wtns_check_refuses_another_curve_like_snarkjs") {
        return;
    }
    let Some(dir) = variants("wtns_check_refuses_another_curve_like_snarkjs")
        .into_iter()
        .next()
    else {
        return;
    };
    let out = scratch("wtns-curve");
    let r1cs = dir.join("circuit.r1cs");
    let mut bytes = std::fs::read(dir.join("circuit.wtns")).unwrap();
    // Section 1's payload starts at 24: `n8`, then the prime.
    bytes[28] ^= 1;
    let wtns = out.join("other.wtns");
    std::fs::write(&wtns, bytes).unwrap();
    let o = run(snarkjs().args([
        "wtns".as_ref(),
        "check".as_ref(),
        r1cs.as_os_str(),
        wtns.as_os_str(),
    ]));
    assert!(!o.status.success());
    let mut log = Logplease::new(Vec::new());
    let err = wtns_check::<Bn254, _>(&r1cs, &wtns, &mut log).unwrap_err();
    assert!(matches!(err, CeremonyError::WitnessCurveMismatch), "{err}");
    let theirs = String::from_utf8_lossy(&o.stdout);
    let ours = String::from_utf8(log.out).unwrap();
    assert!(
        theirs.starts_with(&ours),
        "ours:\n{ours}\nsnarkjs:\n{theirs}"
    );
    assert!(
        theirs.contains(&format!("Error: {err}")),
        "snarkjs:\n{theirs}"
    );
}

/// A prepared power-4 ptau made by snarkjs itself, with one named contribution and one
/// beacon whose hash is two bytes long, which is the only way a value shorter than 32
/// bytes reaches the JSON exporter. Plus `bench/ptau/local_13.ptau` when it is there, the
/// one file big enough for the every-10,000-points progress line.
fn ptau_fixtures(test: &str, out: &Path) -> Vec<PathBuf> {
    let p = |name: &str| out.join(name);
    for args in [
        vec![
            "powersoftau",
            "new",
            "bn128",
            "4",
            p("p0.ptau").to_str().unwrap(),
        ],
        vec![
            "powersoftau",
            "contribute",
            p("p0.ptau").to_str().unwrap(),
            p("p1.ptau").to_str().unwrap(),
            "--name=alice",
            "-e=some entropy",
        ],
        vec![
            "powersoftau",
            "beacon",
            p("p1.ptau").to_str().unwrap(),
            p("p2.ptau").to_str().unwrap(),
            "0a0b",
            "10",
            "-n=short beacon",
        ],
        vec![
            "powersoftau",
            "prepare",
            "phase2",
            p("p2.ptau").to_str().unwrap(),
            p("tiny.ptau").to_str().unwrap(),
        ],
    ] {
        let args: Vec<&std::ffi::OsStr> = args.iter().map(|a| a.as_ref()).collect();
        snarkjs_ok(&args);
    }
    let mut files = vec![p("tiny.ptau")];
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ptau/local_13.ptau");
    if local.is_file() {
        files.push(local);
    } else {
        resources::skip(format_args!(
            "{test}: no bench/ptau/local_13.ptau, running the power-4 file only"
        ));
    }
    files
}

#[test]
fn ptau_export_json_matches_snarkjs() {
    if !have_snarkjs("ptau_export_json_matches_snarkjs") {
        return;
    }
    if !resources::snarkjs_is("0.8.1") {
        eprintln!("ptau export json: ours is 0.8's layout, 0.7.6 writes one number a point");
        return;
    }
    let out = scratch("ptau-json");
    let mut files = ptau_fixtures("ptau_export_json_matches_snarkjs", &out);
    // Not prepared, so without the Lagrange sections.
    files.push(out.join("p2.ptau"));
    for ptau in files {
        let theirs = out.join("snarkjs.json");
        let printed = snarkjs_ok(&[
            "powersoftau".as_ref(),
            "export".as_ref(),
            "json".as_ref(),
            ptau.as_os_str(),
            theirs.as_os_str(),
        ]);
        let (mut ours, mut progress) = (Vec::new(), Vec::new());
        ptau_export_json(
            &Ptau::<Bn254>::open(&ptau).unwrap(),
            &mut ours,
            &mut progress,
        )
        .unwrap();
        let what = format!("{} ptau export json", ptau.display());
        assert_same(&what, &ours, &std::fs::read(&theirs).unwrap());
        assert_same(&format!("{what} progress"), &progress, &printed);
    }
}

/// Every file `truncate` writes, compared whole, for a fresh file and for a file that is
/// itself a truncation (so its `ceremonyPower` differs from `power`).
#[test]
fn ptau_truncate_matches_snarkjs() {
    if !have_snarkjs("ptau_truncate_matches_snarkjs") {
        return;
    }
    let out = scratch("ptau-truncate");
    let mut sources = ptau_fixtures("ptau_truncate_matches_snarkjs", &out);
    // A power-3 truncation of the fixture, which snarkjs writes below.
    sources.insert(1, out.join("theirs").join("tiny_03.ptau"));
    for (k, src) in sources.iter().enumerate() {
        let theirs_dir = out.join("theirs");
        let ours_dir = out.join(format!("ours{k}"));
        std::fs::create_dir_all(&theirs_dir).unwrap();
        std::fs::create_dir_all(&ours_dir).unwrap();
        let stem = src.file_stem().unwrap().to_str().unwrap();
        // snarkjs names its output after its input, so give it a copy in its own dir.
        let their_src = theirs_dir.join(format!("{stem}.ptau"));
        if *src != their_src {
            std::fs::copy(src, &their_src).unwrap();
        }
        snarkjs_ok(&[
            "powersoftau".as_ref(),
            "truncate".as_ref(),
            their_src.as_os_str(),
        ]);
        let template = ours_dir.join(format!("{stem}.ptau"));
        let template = truncate_template(template.to_str().unwrap());
        let mut log = Vec::new();
        let written =
            ptau_truncate(&Ptau::<Bn254>::open(src).unwrap(), &template, &mut log).unwrap();
        let power = Ptau::<Bn254>::open(src).unwrap().power();
        assert_eq!(written.len(), power as usize - 1);
        for (p, ours) in (1..power).zip(&written) {
            let name = format!("{stem}_{p:02}.ptau");
            assert_eq!(ours, &ours_dir.join(&name));
            assert_same(
                &format!("{} truncate to {p}", src.display()),
                &std::fs::read(ours).unwrap(),
                &std::fs::read(theirs_dir.join(&name)).unwrap(),
            );
        }
    }
}

/// `convert` on a current prepared file, which doubles section 12's last block exactly as
/// snarkjs does, and on a truncated one, whose `ceremonyPower` it resets.
#[test]
fn ptau_convert_matches_snarkjs() {
    if !have_snarkjs("ptau_convert_matches_snarkjs") {
        return;
    }
    let out = scratch("ptau-convert");
    let mut sources = ptau_fixtures("ptau_convert_matches_snarkjs", &out);
    snarkjs_ok(&[
        "powersoftau".as_ref(),
        "truncate".as_ref(),
        out.join("tiny.ptau").as_os_str(),
    ]);
    sources.push(out.join("tiny_03.ptau"));
    for src in sources {
        let theirs = out.join("snarkjs.ptau");
        let ours = out.join("ours.ptau");
        snarkjs_ok(&[
            "powersoftau".as_ref(),
            "convert".as_ref(),
            src.as_os_str(),
            theirs.as_os_str(),
        ]);
        let mut log = Vec::new();
        ptau_convert(
            &Ptau::<Bn254>::open(&src).unwrap(),
            &ours,
            &CpuGroupFft,
            &mut log,
        )
        .unwrap();
        assert_same(
            &format!("{} convert", src.display()),
            &std::fs::read(&ours).unwrap(),
            &std::fs::read(&theirs).unwrap(),
        );
    }
}
