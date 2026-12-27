//! How far a long ceremony command is, on stderr: plain lines where that is not a terminal,
//! one line redrawn in place where it is, nothing from a short command and never a byte on
//! stdout. Driven through the binary, on a beacon whose rounds take a few seconds whatever
//! the machine; the terminal is `script`'s.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// 2^27 rounds of SHA-256: 4 s on an M2 Max, over the 2 s a command may take in silence.
const LONG: &str = "27";
const SHORT: &str = "10";

const ROUNDS: &str = "running the beacon's SHA-256 rounds";

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("snarkrs-progress-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    expect(&snarkrs(&dir, &["ptn", "bn128", "4", "new.ptau"], &[]), 0);
    dir
}

fn command(program: &str, dir: &Path, env: &[(&str, &str)]) -> Command {
    let mut cmd = Command::new(program);
    cmd.current_dir(dir)
        .env_remove("SNARKRS_NO_PROGRESS")
        .env_remove("NO_COLOR")
        .env("TERM", "xterm")
        .envs(env.iter().copied())
        .stdin(Stdio::null());
    cmd
}

fn snarkrs(dir: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    command(env!("CARGO_BIN_EXE_snarkrs"), dir, env)
        .args(args)
        .output()
        .unwrap()
}

#[track_caller]
fn expect(o: &Output, code: i32) {
    assert_eq!(o.status.code(), Some(code), "{}{}", out(o), err(o));
}

fn out(o: &Output) -> String {
    String::from_utf8(o.stdout.clone()).unwrap()
}

fn err(o: &Output) -> String {
    String::from_utf8(o.stderr.clone()).unwrap()
}

/// What `snarkrs args` writes to a terminal, or `None` without a `script` to run it under.
fn on_a_terminal(dir: &Path, args: &[&str], env: &[(&str, &str)]) -> Option<String> {
    let bin = env!("CARGO_BIN_EXE_snarkrs");
    let mut cmd = command("script", dir, env);
    if cfg!(target_os = "linux") {
        // util-linux takes the command as one string for the shell.
        let words: Vec<_> = std::iter::once(&bin).chain(args).collect();
        let line: Vec<_> = words.iter().map(|w| format!("'{w}'")).collect();
        cmd.args(["-qec", &line.join(" "), "typescript"]);
    } else if cfg!(target_os = "macos") {
        cmd.args(["-q", "typescript", bin]).args(args);
    } else {
        return None;
    }
    if cmd.output().is_err() {
        return None;
    }
    let text = std::fs::read(dir.join("typescript")).unwrap();
    Some(String::from_utf8_lossy(&text).into_owned())
}

/// The lines of a log, and the same stdout and file as without them.
#[test]
fn a_long_command_logs_plain_lines_and_leaves_stdout_alone() {
    let dir = scratch("lines");
    let beacon = |to, env: &[_]| snarkrs(&dir, &["-v", "ptb", "new.ptau", to, "0102", LONG], env);
    let told = beacon("told.ptau", &[]);
    let quiet = beacon("told.ptau", &[("SNARKRS_NO_PROGRESS", "1")]);
    expect(&told, 0);
    expect(&quiet, 0);
    assert_eq!(out(&told), out(&quiet));

    let (told, quiet) = (err(&told), err(&quiet));
    assert!(!told.contains(['\r', '\x1b']), "{told:?}");
    let (lines, rest): (Vec<_>, Vec<_>) = told
        .lines()
        .partition(|line| line.starts_with("progress: "));
    assert_eq!(lines[0], format!("progress: {ROUNDS}, 0 s"));
    for phase in ["scaling the powers of tau", "hashing the next challenge"] {
        let starts = lines.iter().filter(|line| line.contains(phase));
        assert_eq!(starts.count(), 1, "{phase}: {told}");
    }
    // `-v` still prints what it did.
    assert_eq!(rest, quiet.lines().collect::<Vec<_>>());
    assert_eq!(rest, ["debug: contribution #1 written to told.ptau"]);

    // Its rounds run again, and a point of section 2 is not the one that was hashed: the
    // reason is the last line.
    let mut file = std::fs::read(dir.join("told.ptau")).unwrap();
    let at = file.len() / 4;
    file[at] ^= 1;
    std::fs::write(dir.join("bad.ptau"), file).unwrap();
    let bad = snarkrs(&dir, &["ptv", "bad.ptau"], &[]);
    expect(&bad, 1);
    assert_eq!(out(&bad), "");
    let bad = err(&bad);
    let (last, before) = bad
        .lines()
        .collect::<Vec<_>>()
        .split_last()
        .map(|(l, b)| (l.to_string(), b.join("\n")))
        .unwrap();
    assert!(last.starts_with("error: "), "{bad}");
    assert!(
        before.contains("progress: recomputing the beacons"),
        "{bad}"
    );

    if let Some(text) = on_a_terminal(&dir, &["ptv", "bad.ptau"], &[]) {
        assert_cleared(&text, "\x1b[31;1merror:");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The bytes that clear the progress line, and the ones that start one.
const CLEAR: &str = "\r\x1b[K";
const DRAW: &str = "\r\x1b[?7l";

/// `text` drew a progress line, cleared the last one, and then printed `next` at once.
#[track_caller]
fn assert_cleared(text: &str, next: &str) {
    let last = text
        .rfind(DRAW)
        .unwrap_or_else(|| panic!("no progress line in {text:?}"));
    let after = &text[last + DRAW.len()..];
    let (line, rest) = after
        .split_once(CLEAR)
        .unwrap_or_else(|| panic!("the line stays: {after:?}"));
    assert!(line.ends_with("\x1b[K\x1b[?7h"), "{line:?}");
    assert!(!line.contains('\n'), "{line:?}");
    assert!(rest.starts_with(next), "{rest:?}");
}

#[test]
fn a_terminal_has_one_line_and_it_goes() {
    let dir = scratch("terminal");
    let line = ["ptb", "new.ptau", "out.ptau", "0102", LONG];
    let Some(text) = on_a_terminal(&dir, &line, &[]) else {
        resources::skip(format_args!("no `script` to give the command a terminal"));
        return;
    };
    assert!(
        text.contains(&format!("{DRAW}\x1b[36;1mprogress:\x1b[0m {ROUNDS}, 1 s")),
        "{text:?}"
    );
    assert_cleared(&text, "Contribution Response Hash imported: ");

    let text = on_a_terminal(&dir, &line, &[("NO_COLOR", "1")]).unwrap();
    assert!(text.contains(&format!("{DRAW}progress: {ROUNDS}, 1 s")));
    assert!(!text.contains("\x1b[36"), "{text:?}");

    // One that cannot go back over a line gets a log's.
    let text = on_a_terminal(&dir, &line, &[("TERM", "dumb"), ("NO_COLOR", "1")]).unwrap();
    assert!(!text.contains('\x1b'), "{text:?}");
    assert!(
        text.contains(&format!("progress: {ROUNDS}, 0 s")),
        "{text:?}"
    );

    let text = on_a_terminal(&dir, &line, &[("SNARKRS_NO_PROGRESS", "1")]).unwrap();
    assert!(!text.contains("progress"), "{text:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every command that reports, done well within the quiet time: not a word of it, and of a
/// contribution only what it builds on and that its `-e` can be seen.
#[test]
fn short_commands_are_silent() {
    let dir = scratch("short");
    for line in [
        "ptc new.ptau one.ptau -e=x",
        &format!("ptb one.ptau two.ptau 0102 {SHORT}"),
        "pt2 two.ptau prepared.ptau",
        "ptec two.ptau challenge",
        "ptcc bn128 challenge response -e=x",
        "ptir two.ptau response three.ptau",
        "ptv prepared.ptau",
    ] {
        let args: Vec<_> = line.split(' ').collect();
        let o = snarkrs(&dir, &args, &[]);
        expect(&o, 0);
        let mut said = err(&o);
        if line.ends_with("-e=x") {
            assert!(said.starts_with("building on"), "{line}: {said}");
            assert!(!said.contains("progress"), "{line}: {said}");
            said.clear();
        }
        assert_eq!(said, "", "{line}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
