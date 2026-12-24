//! `wtns calculate`, `wtns debug` and `groth16 fullprove` through the binary, against
//! snarkjs 0.7.6 or 0.8.1 where it is installed (`SNARKJS`), circom where a test needs a circuit of
//! its own, and `bench/artifacts/tiny_mul`. Each piece that is missing skips loudly.
//!
//! The byte-for-byte check over every artifact's wasm is `snarkrs-witness`'s own test; this
//! one is about what a script sees: exit codes, stdout, stderr, and which files appear.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-wtns-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// One line through snarkrs in `dir`, with `envs` added and tips on unless asked.
fn snarkrs_env(dir: &Path, line: &str, envs: &[(&str, &Path)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_snarkrs"));
    c.args(line.split_whitespace())
        .current_dir(dir)
        .env_remove("SNARKRS_NO_TIPS")
        .stdin(Stdio::null());
    for (k, v) in envs {
        c.env(k, v);
    }
    c.output().unwrap()
}

fn snarkrs(dir: &Path, line: &str) -> Output {
    snarkrs_env(dir, line, &[])
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// stderr without the tip, which snarkjs does not print.
fn err_less_tip(o: &Output) -> String {
    let e = err(o);
    match e.find("tip: ") {
        Some(i) => e[..i].to_string(),
        None => e,
    }
}

#[track_caller]
fn expect(o: &Output, code: i32, line: &str) {
    assert_eq!(
        o.status.code(),
        Some(code),
        "`{line}`:\n{}{}",
        out(o),
        err(o)
    );
}

fn snarkjs_bin() -> Option<String> {
    let bin = resources::snarkjs_bin();
    let Ok(o) = resources::snarkjs_at(&bin).arg("--help").output() else {
        resources::skip("snarkjs is not installed");
        return None;
    };
    if resources::snarkjs_version(&o.stdout).is_none() {
        resources::skip(format_args!(
            "{bin} is not snarkjs 0.7.6 or 0.8.1; set SNARKJS"
        ));
        return None;
    }
    Some(bin)
}

/// snarkjs' exit code, stdout and stderr. Both streams go through files, because snarkjs
/// calls `process.exit` before a pipe has drained. Colours and the stack trace of a thrown
/// error are taken out: the trace names node_modules paths, and is not what a script
/// matches on. Its log lines are put in our form: INFO bare on stdout, and a warning or an
/// error moved to the end of stderr behind its label, without the `Error: ` its logger
/// puts in front of a thrown error.
fn snarkjs(bin: &str, dir: &Path, line: &str) -> (i32, String, String) {
    let (o, e) = (dir.join(".js.out"), dir.join(".js.err"));
    let status = resources::snarkjs_at(bin)
        .args(line.split_whitespace())
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(std::fs::File::create(&o).unwrap())
        .stderr(std::fs::File::create(&e).unwrap())
        .status()
        .unwrap();
    // 0.8's errors carry a `cause`, which node prints after the trace, up to a closing brace.
    let read = |p: &Path| {
        let mut cause = false;
        strip_colour(&std::fs::read_to_string(p).unwrap())
            .lines()
            .filter(|l| {
                cause |= l.starts_with("    ... ") || l.starts_with("  [cause]: ");
                let trace = cause || l.starts_with("    at ");
                cause &= *l != "}";
                !trace
            })
            .map(|l| format!("{l}\n"))
            .collect::<String>()
    };
    // A message's continuation lines follow it to whichever stream it went to.
    let (mut out, mut err, mut to_err) = (String::new(), read(&e), false);
    for l in read(&o).lines() {
        let line = match l.split_once(" snarkJS: ") {
            Some(("[INFO] ", msg)) => {
                to_err = false;
                msg.to_string()
            }
            Some(("[WARN] ", msg)) => {
                to_err = true;
                format!("warning: {msg}")
            }
            Some(("[ERROR]", msg)) => {
                to_err = true;
                format!("error: {}", msg.strip_prefix("Error: ").unwrap_or(msg))
            }
            _ => l.to_string(),
        };
        let stream = if to_err { &mut err } else { &mut out };
        stream.push_str(&format!("{line}\n"));
    }
    (status.code().unwrap_or(-1), out, err)
}

fn strip_colour(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn tiny_mul() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    let ok = [
        "circuit_js/circuit.wasm",
        "input.json",
        "circuit.wtns",
        "circuit.zkey",
        "vkey.json",
    ]
    .iter()
    .all(|f| dir.join(f).is_file());
    if !ok {
        resources::skip("no bench/artifacts/tiny_mul");
    }
    ok.then_some(dir)
}

/// A circuit with array inputs, `log()` and an assert, compiled by circom into `dir`.
fn logging_circuit(dir: &Path) -> Option<PathBuf> {
    std::fs::write(
        dir.join("t.circom"),
        r#"pragma circom 2.0.0;
template T() {
    signal input a;
    signal input x[2][3];
    signal output b;
    log("hello", a, x[1][2]);
    log(a);
    assert(a < 100);
    b <== a * x[0][0];
}
component main {public [a]} = T();
"#,
    )
    .unwrap();
    let o = Command::new("circom")
        .args(["t.circom", "--wasm", "--sym", "-o", "."])
        .current_dir(dir)
        .output();
    match o {
        Ok(o) if o.status.success() => Some(dir.join("t_js/t.wasm")),
        _ => {
            resources::skip("circom is not installed or failed");
            None
        }
    }
}

const TIP: &str = "tip: for faster witness generation";

/// Defaults, bytes, and the tip: on stderr, silenced by the variable, stdout unchanged.
#[test]
fn wtns_calculate_writes_snarkjs_bytes_and_tips_on_stderr() {
    let Some(tiny) = tiny_mul() else { return };
    let dir = scratch("calc");
    std::fs::copy(
        tiny.join("circuit_js/circuit.wasm"),
        dir.join("circuit.wasm"),
    )
    .unwrap();
    std::fs::copy(tiny.join("input.json"), dir.join("input.json")).unwrap();
    let want = std::fs::read(tiny.join("circuit.wtns")).unwrap();

    // circuit.wasm, input.json and witness.wtns are the defaults.
    let o = snarkrs(&dir, "wtns calculate");
    expect(&o, 0, "wtns calculate");
    assert_eq!(std::fs::read(dir.join("witness.wtns")).unwrap(), want);
    assert_eq!(out(&o), "", "stdout is snarkjs': nothing");
    assert!(err(&o).starts_with(TIP), "{}", err(&o));
    assert!(err(&o).contains("witness from memory"), "{}", err(&o));
    assert!(err(&o).lines().count() <= 3, "{}", err(&o));

    let o = snarkrs_env(
        &dir,
        "wc circuit.wasm input.json quiet.wtns",
        &[("SNARKRS_NO_TIPS", Path::new("1"))],
    );
    expect(&o, 0, "wc");
    assert_eq!((out(&o).as_str(), err(&o).as_str()), ("", ""));
    assert_eq!(std::fs::read(dir.join("quiet.wtns")).unwrap(), want);

    // `wtns debug` writes the same bytes, and needs the .sym.
    let o = snarkrs(&dir, "wd circuit.wasm input.json debug.wtns");
    expect(&o, 1, "wd without a sym");
    assert_eq!(
        err(&o),
        "error: ENOENT: no such file or directory, open 'circuit.sym'\n"
    );
    std::fs::write(dir.join("circuit.sym"), "1,1,0,main.out\n").unwrap();
    let o = snarkrs(
        &dir,
        "wtns debug circuit.wasm input.json debug.wtns -g -s -t",
    );
    expect(&o, 0, "wd");
    assert_eq!(std::fs::read(dir.join("debug.wtns")).unwrap(), want);

    std::fs::remove_dir_all(&dir).ok();
}

/// A circuit's `log()` lines and its failures, line for line against snarkjs.
#[test]
fn witness_errors_and_logs_match_snarkjs() {
    let Some(js) = snarkjs_bin() else { return };
    let dir = scratch("errors");
    let Some(_) = logging_circuit(&dir) else {
        std::fs::remove_dir_all(&dir).ok();
        return;
    };
    for (what, input) in [
        ("good", r#"{"a":"3","x":[[1,2,3],[4,5,6]]}"#),
        ("negative", r#"{"a":"-1","x":[[1,2,"0x3"],[4,5,6]]}"#),
        ("missing input", r#"{"x":[[1,2,3],[4,5,6]]}"#),
        ("too few values", r#"{"a":"3","x":[[1,2,3],[4,5]]}"#),
        ("extra value", r#"{"a":"3","x":[[1,2,3],[4,5,6,7]]}"#),
        (
            "unknown signal",
            r#"{"a":"3","x":[[1,2,3],[4,5,6]],"zz":1}"#,
        ),
        ("assert", r#"{"a":"300","x":[[1,2,3],[4,5,6]]}"#),
        ("not an integer", r#"{"a":1.5,"x":[[1,2,3],[4,5,6]]}"#),
        ("not a number", r#"{"x":[[1,2,3],[4,5,6]],"a":"abc"}"#),
        ("null", r#"{"a":null,"x":[[1,2,3],[4,5,6]]}"#),
    ] {
        std::fs::write(dir.join("in.json"), input).unwrap();
        let o = snarkrs_env(
            &dir,
            "wc t_js/t.wasm in.json ours.wtns",
            &[("SNARKRS_NO_TIPS", Path::new("1"))],
        );
        let (code, js_out, js_err) = snarkjs(&js, &dir, "wc t_js/t.wasm in.json js.wtns");
        assert_eq!(
            o.status.code(),
            Some(code),
            "{what}: {}{}",
            out(&o),
            err(&o)
        );
        assert_eq!(out(&o), js_out, "{what}: stdout");
        assert_eq!(err(&o), js_err, "{what}: stderr");
        if code == 0 {
            assert_eq!(
                std::fs::read(dir.join("ours.wtns")).unwrap(),
                std::fs::read(dir.join("js.wtns")).unwrap(),
                "{what}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The proof from `fullprove` verifies under snarkjs, and with the wasm no witness file
/// is written anywhere: not in the working directory, not in the temp directory.
#[test]
fn fullprove_from_wasm_verifies_and_writes_no_witness() {
    let Some(tiny) = tiny_mul() else { return };
    let dir = scratch("fullprove");
    let tmp = dir.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let wasm = tiny.join("circuit_js/circuit.wasm");
    let line = format!(
        "g16f {} {} {} proof.json public.json",
        tiny.join("input.json").display(),
        wasm.display(),
        tiny.join("circuit.zkey").display()
    );
    let o = snarkrs_env(&dir, &line, &[("TMPDIR", &tmp)]);
    expect(&o, 0, &line);
    assert_eq!(out(&o), "");
    assert!(err(&o).starts_with(TIP), "{}", err(&o));
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0, "temp dir");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["proof.json", "public.json", "tmp"]);
    let public = |p: &Path| -> Vec<String> {
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    };
    assert_eq!(
        public(&dir.join("public.json")),
        public(&tiny.join("public.json"))
    );

    std::fs::copy(tiny.join("vkey.json"), dir.join("vkey.json")).unwrap();
    let o = snarkrs(&dir, "g16v vkey.json public.json proof.json");
    assert_eq!(out(&o), "OK!\n");
    if let Some(js) = snarkjs_bin() {
        let (code, js_out, _) =
            snarkjs(&js, &dir, "groth16 verify vkey.json public.json proof.json");
        assert_eq!((code, js_out.as_str()), (0, "OK!\n"));
    }

    // An input the circuit rejects is snarkjs' error line and exit 1, and nothing is
    // written.
    std::fs::write(dir.join("bad.json"), r#"{"a":"3"}"#).unwrap();
    let line = format!(
        "g16f bad.json {} {} p2.json s2.json",
        wasm.display(),
        tiny.join("circuit.zkey").display()
    );
    let o = snarkrs(&dir, &line);
    expect(&o, 1, &line);
    assert!(
        err(&o).starts_with("error: Not all inputs have been set."),
        "{}",
        err(&o)
    );
    assert!(!err(&o).contains(TIP));
    assert!(!dir.join("p2.json").exists());
    std::fs::remove_dir_all(&dir).ok();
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

/// The same commands with a native binary where the wasm was and `--native`: detected by
/// content, not by name.
#[cfg(unix)]
#[test]
fn native_binaries_work_where_the_wasm_did() {
    let Some(tiny) = tiny_mul() else { return };
    let dir = scratch("native");
    let tmp = dir.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let bin = stand_in(&dir, "circuit", &tiny.join("circuit.wtns"));
    let input = tiny.join("input.json");
    let zkey = tiny.join("circuit.zkey");

    let line = format!("wc circuit {} w.wtns --native", input.display());
    let o = snarkrs(&dir, &line);
    expect(&o, 0, &line);
    assert!(err(&o).starts_with(TIP), "{}", err(&o));
    assert_eq!(
        std::fs::read(dir.join("w.wtns")).unwrap(),
        std::fs::read(tiny.join("circuit.wtns")).unwrap()
    );

    let line = format!(
        "groth16 fullprove {} {} {} proof.json public.json --native",
        input.display(),
        bin.display(),
        zkey.display()
    );
    let o = snarkrs_env(&dir, &line, &[("TMPDIR", &tmp)]);
    expect(&o, 0, &line);
    assert!(err(&o).starts_with(TIP), "{}", err(&o));
    assert_eq!(
        std::fs::read_dir(&tmp).unwrap().count(),
        0,
        "temp witness left"
    );
    std::fs::copy(tiny.join("vkey.json"), dir.join("vkey.json")).unwrap();
    let o = snarkrs(&dir, "g16v vkey.json public.json proof.json");
    assert_eq!(out(&o), "OK!\n");

    // A binary from another circuit: the witness has the wrong number of wires.
    let other = dir.join("other.wtns");
    let mut w =
        snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&tiny.join("circuit.wtns"))
            .unwrap()
            .0;
    w.push(w[1]);
    std::fs::write(&other, snarkrs_witness::wtns_bytes(&w)).unwrap();
    let wrong = stand_in(&dir, "wrong", &other);
    let line = format!(
        "g16f {} {} {} p2.json s2.json --native",
        input.display(),
        wrong.display(),
        zkey.display()
    );
    let o = snarkrs_env(&dir, &line, &[("TMPDIR", &tmp)]);
    expect(&o, 1, &line);
    assert!(err(&o).contains("not the same circuit"), "{}", err(&o));
    assert!(!dir.join("p2.json").exists());
    assert_eq!(
        std::fs::read_dir(&tmp).unwrap().count(),
        0,
        "temp witness left"
    );

    // `wtns debug` is the wasm's alone.
    let line = format!("wd circuit {} d.wtns", input.display());
    let o = snarkrs(&dir, &line);
    expect(&o, 1, &line);
    assert!(
        err(&o).contains("wasm witness calculator only"),
        "{}",
        err(&o)
    );

    // Neither wasm nor executable.
    let line = format!("wc {} {} w.wtns", input.display(), input.display());
    let o = snarkrs(&dir, &line);
    expect(&o, 1, &line);
    assert!(err(&o).contains("neither a wasm module"), "{}", err(&o));
    std::fs::remove_dir_all(&dir).ok();
}

/// stderr of a failing native binary reaches the user, before our own error line.
#[cfg(unix)]
#[test]
fn a_native_failure_forwards_its_stderr() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("native-fail");
    std::fs::write(dir.join("input.json"), "{}").unwrap();
    let bin = dir.join("circuit");
    std::fs::write(
        &bin,
        "#!/bin/sh\necho 'Not all inputs have been set. Only 0 out of 2' >&2\nkill -ABRT $$\n",
    )
    .unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(dir.join("circuit.dat"), b"").unwrap();
    let o = snarkrs(&dir, "wc circuit input.json w.wtns --native");
    expect(&o, 1, "wc");
    assert!(err_less_tip(&o).contains("Only 0 out of 2"), "{}", err(&o));
    assert!(err(&o).contains("killed by SIGABRT"), "{}", err(&o));
    assert!(!err(&o).contains(TIP));
    assert!(!dir.join("w.wtns").exists());
    std::fs::remove_dir_all(&dir).ok();
}

/// cli-supply-chain-4: an executable under the wasm's name, `circuit.wasm` with an empty
/// `.dat` beside it, is not run by `wtns calculate` or `fullprove` without `--native`. The
/// refusal names the flag and the script leaves no marker; with `--native` it runs.
#[cfg(unix)]
#[test]
fn a_native_binary_runs_only_with_native() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("native-opt-in");
    std::fs::write(dir.join("input.json"), "{}").unwrap();
    let marker = dir.join("ran");
    let bin = dir.join("circuit.wasm");
    std::fs::write(
        &bin,
        format!("#!/bin/sh\ntouch '{}'\nexit 1\n", marker.display()),
    )
    .unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(dir.join("circuit.wasm.dat"), b"").unwrap();

    for line in [
        "wc",
        "wtns calculate circuit.wasm input.json w.wtns",
        "g16f",
    ] {
        let o = snarkrs(&dir, line);
        expect(&o, 1, line);
        assert!(err(&o).contains("--native"), "{line}: {}", err(&o));
        assert!(
            err(&o).contains("outside the wasm sandbox"),
            "{line}: {}",
            err(&o)
        );
        assert!(!marker.exists(), "{line} ran the executable");
        assert!(!dir.join("w.wtns").exists());
    }

    let line = "wc circuit.wasm input.json w.wtns --native";
    let o = snarkrs(&dir, line);
    expect(&o, 1, line);
    assert!(marker.exists(), "{line} did not run the executable");
    std::fs::remove_dir_all(&dir).ok();
}

/// cli-supply-chain-5: `wtns calculate` runs with no core file allowed, as `prove` always
/// did, and so does the native binary it starts. The shell raises the soft limit first, so
/// the binary would see it unless snarkrs had lowered it.
#[cfg(unix)]
#[test]
fn wtns_calculate_leaves_no_core_file() {
    use std::os::unix::fs::PermissionsExt;
    let Some(tiny) = tiny_mul() else { return };
    let dir = scratch("no-core");
    let limit = dir.join("limit");
    let bin = dir.join("circuit");
    std::fs::write(
        &bin,
        format!(
            "#!/bin/sh\nulimit -c > '{}'\ncp '{}' \"$2\"\n",
            limit.display(),
            tiny.join("circuit.wtns").display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(dir.join("circuit.dat"), b"").unwrap();
    let line = format!(
        "ulimit -c 1024 || exit 77; exec '{}' wc circuit '{}' w.wtns --native",
        env!("CARGO_BIN_EXE_snarkrs"),
        tiny.join("input.json").display()
    );
    let o = Command::new("sh")
        .args(["-c", &line])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    if o.status.code() == Some(77) {
        resources::skip("the hard core-file limit is under 1024 blocks");
        return;
    }
    expect(&o, 0, &line);
    assert_eq!(std::fs::read_to_string(&limit).unwrap().trim(), "0");
    std::fs::remove_dir_all(&dir).ok();
}

/// A circom 2.1-shaped module over BN254's prime whose `init` loops forever:
/// `readSharedRWMemory(j)` reads word `j` of memory, which holds the prime, so the curve is
/// found and the witness starts. Encoded by hand, as `snarkrs-witness`'s own `fake` does
/// with wasm-encoder.
fn spinning_wasm() -> Vec<u8> {
    use snarkrs_field::*;
    fn leb(mut n: usize, out: &mut Vec<u8>) {
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            out.push(if n == 0 { b } else { b | 0x80 });
            if n == 0 {
                break;
            }
        }
    }
    fn vec(items: &[Vec<u8>]) -> Vec<u8> {
        let mut v = Vec::new();
        leb(items.len(), &mut v);
        items.iter().for_each(|i| v.extend(i));
        v
    }
    fn section(id: u8, body: Vec<u8>, out: &mut Vec<u8>) {
        out.push(id);
        leb(body.len(), out);
        out.extend(body);
    }
    fn name(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        leb(s.len(), &mut v);
        v.extend(s.as_bytes());
        v
    }
    const I32: u8 = 0x7f;
    let types = [
        (vec![], vec![I32]),
        (vec![], vec![]),
        (vec![I32], vec![I32]),
        (vec![I32, I32], vec![]),
        (vec![I32], vec![]),
        (vec![I32, I32, I32], vec![]),
    ]
    .map(|(p, r): (Vec<u8>, Vec<u8>)| {
        let mut t = vec![0x60];
        t.extend(vec(&p.iter().map(|&b| vec![b]).collect::<Vec<_>>()));
        t.extend(vec(&r.iter().map(|&b| vec![b]).collect::<Vec<_>>()));
        t
    });
    let konst = |v: u8| vec![0x41, v];
    // (name, type, body): i32.const, local.get 0 * 4 then i32.load, and loop { br 0 }.
    let funcs: Vec<(&str, u8, Vec<u8>)> = vec![
        ("getVersion", 0, konst(2)),
        ("getMinorVersion", 0, konst(1)),
        ("getPatchVersion", 0, konst(0)),
        ("getFieldNumLen32", 0, konst(8)),
        ("getRawPrime", 1, vec![]),
        (
            "readSharedRWMemory",
            2,
            vec![0x20, 0, 0x41, 4, 0x6c, 0x28, 2, 0],
        ),
        ("writeSharedRWMemory", 3, vec![]),
        ("init", 4, vec![0x03, 0x40, 0x0c, 0, 0x0b]),
        ("setInputSignal", 5, vec![]),
        ("getInputSize", 0, konst(0)),
        ("getWitnessSize", 0, konst(1)),
        ("getWitness", 4, vec![]),
    ];
    let mut m = b"\0asm\x01\0\0\0".to_vec();
    section(1, vec(&types), &mut m);
    let fn_types: Vec<_> = funcs.iter().map(|f| vec![f.1]).collect();
    section(3, vec(&fn_types), &mut m);
    section(5, vec(&[vec![0x00, 1]]), &mut m);
    let mut exports: Vec<_> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| [name(f.0), vec![0x00, i as u8]].concat())
        .collect();
    exports.push([name("memory"), vec![0x02, 0]].concat());
    section(7, vec(&exports), &mut m);
    let bodies: Vec<_> = funcs
        .iter()
        .map(|f| {
            let body = [vec![0], f.2.clone(), vec![0x0b]].concat();
            let mut b = Vec::new();
            leb(body.len(), &mut b);
            b.extend(body);
            b
        })
        .collect();
    section(10, vec(&bodies), &mut m);
    let prime = Fr::MODULUS.to_bytes_le();
    let mut segment = vec![0x00, 0x41, 0, 0x0b];
    leb(prime.len(), &mut segment);
    segment.extend(prime);
    section(11, vec(&[segment]), &mut m);
    m
}

/// `--witness-timeout` stops a wasm that never finishes, in `wtns calculate`, `wtns debug`
/// and `groth16 fullprove`, where without it the same module runs on; it is refused for a
/// native binary, which it could not stop, and must be at least a second.
#[test]
fn witness_timeout_stops_a_wasm_that_never_finishes() {
    let Some(tiny) = tiny_mul() else { return };
    let dir = scratch("timeout");
    std::fs::write(dir.join("spin.wasm"), spinning_wasm()).unwrap();
    std::fs::write(dir.join("spin.sym"), b"").unwrap();
    std::fs::write(dir.join("input.json"), "{}").unwrap();
    std::fs::copy(tiny.join("circuit.zkey"), dir.join("k.zkey")).unwrap();

    for line in [
        "wtns calculate spin.wasm input.json w.wtns --witness-timeout 1",
        "wc spin.wasm input.json w.wtns -witness-timeout=1",
        "wtns debug spin.wasm input.json w.wtns --witness-timeout 1",
        "groth16 fullprove input.json spin.wasm k.zkey p.json s.json --witness-timeout 1",
    ] {
        let started = std::time::Instant::now();
        let o = snarkrs(&dir, line);
        expect(&o, 1, line);
        assert!(err(&o).contains("time limit"), "{line}: {}", err(&o));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "{line}"
        );
        for f in ["w.wtns", "p.json", "s.json"] {
            assert!(!dir.join(f).exists(), "{line} wrote {f}");
        }
    }

    // Without the flag the module is still running when it is killed.
    let mut child = Command::new(env!("CARGO_BIN_EXE_snarkrs"))
        .args(["wc", "spin.wasm", "input.json", "w.wtns"])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    std::thread::sleep(std::time::Duration::from_secs(3));
    let still = child.try_wait().unwrap().is_none();
    child.kill().ok();
    child.wait().ok();
    assert!(still, "the module stopped without a time limit");

    #[cfg(unix)]
    {
        let bin = stand_in(&dir, "circuit", &tiny.join("circuit.wtns"));
        let line = format!(
            "wc {} input.json w.wtns --native --witness-timeout 5",
            bin.display()
        );
        let o = snarkrs(&dir, &line);
        expect(&o, 1, &line);
        assert!(err(&o).contains("cannot stop"), "{line}: {}", err(&o));
        assert!(!dir.join("w.wtns").exists());
    }
    let line = "wc spin.wasm input.json w.wtns --witness-timeout 0";
    expect(&snarkrs(&dir, line), 99, line);
    std::fs::remove_dir_all(&dir).ok();
}

/// `wtns export json` writes the witness 0600 whatever the umask, as `wtns calculate`
/// writes the .wtns, and the bytes are snarkjs'.
#[cfg(unix)]
#[test]
fn wtns_export_json_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let Some(tiny) = tiny_mul() else { return };
    let dir = scratch("export-mode");
    let line = format!(
        "umask 022; exec '{}' wtns export json '{}' w.json",
        env!("CARGO_BIN_EXE_snarkrs"),
        tiny.join("circuit.wtns").display()
    );
    let o = Command::new("sh")
        .args(["-c", &line])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    expect(&o, 0, &line);
    let mode = std::fs::metadata(dir.join("w.json"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600, "{mode:o}");
    if tiny.join("wtns.json").is_file() {
        assert_eq!(
            std::fs::read(dir.join("w.json")).unwrap(),
            std::fs::read(tiny.join("wtns.json")).unwrap()
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
