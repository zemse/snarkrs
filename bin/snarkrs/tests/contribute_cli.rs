//! The four contributions at the command line, up to the key and out of it: what they say
//! they build on, the hash they are held to, the text they ask for and hide, the memory they
//! insist on, and what an interruption leaves.

#![cfg(unix)]

use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-contribute-cli-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn snarkrs(dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_snarkrs"));
    c.current_dir(dir).args(args).stdin(Stdio::null());
    c
}

fn text(out: &Output) -> (String, String) {
    let s = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (s(&out.stdout), s(&out.stderr))
}

fn ok(dir: &Path, args: &[&str]) -> (String, String) {
    let out = snarkrs(dir, args).output().unwrap();
    let (stdout, stderr) = text(&out);
    assert!(out.status.success(), "{args:?}: {stdout}{stderr}");
    (stdout, stderr)
}

/// The names in `dir`, hidden ones too.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// The sixteen words `out` prints under `title`, one space apart.
fn hash(out: &str, title: &str) -> String {
    let at = out
        .find(title)
        .unwrap_or_else(|| panic!("no {title} in {out}"));
    let words = out[at + title.len()..].split_whitespace().take(16);
    let words: Vec<&str> = words.collect();
    assert!(words.iter().all(|w| w.len() == 8), "{words:?}");
    words.join(" ")
}

/// Each contribution says on stderr what it builds on, by the hash the one before it
/// printed, refuses another without a prompt, and prints on stdout what it always has.
#[test]
fn the_state_is_said_and_held_to() {
    let dir = scratch("state");
    let first = ok(&dir, &["ptn", "bn128", "4", "0.ptau"]).0;
    let first = hash(&first, "First Contribution Hash:");
    let line = ["ptc", "0.ptau", "1.ptau", "-e=x", "-n=Alice"];
    let (stdout, stderr) = ok(&dir, &line);
    assert_eq!(hash(&stderr, "Current Challenge Hash:"), first);
    assert!(stderr.contains("no contributions yet"), "{stderr}");
    assert!(stderr.contains("the process list"), "{stderr}");
    assert!(stdout.starts_with("Contribution Response Hash imported: \n\t\t"));
    assert_eq!(stdout.lines().count(), 10, "{stdout}");
    let next = hash(&stdout, "Next Challenge Hash: ");

    // The published block, pasted, and in capitals; and a stale one, with no `-e`, which would
    // be an error about the closed stdin if it were reached.
    let block = format!("\n\t\t{}\n", next.to_uppercase().replace(' ', "\n"));
    let line = ["ptc", "1.ptau", "2.ptau", "-e=x", "--expect", &block];
    let (_, stderr) = ok(&dir, &line);
    assert!(stderr.contains("1 contribution, \"Alice\""), "{stderr}");
    assert_eq!(hash(&stderr, "Current Challenge Hash:"), next);
    let stale = |line: &[&str]| {
        let before = names(&dir);
        let out = snarkrs(&dir, line).output().unwrap();
        let (stdout, stderr) = text(&out);
        assert_eq!(out.status.code(), Some(1), "{line:?}: {stderr}");
        assert!(
            stderr.contains("not the one expected"),
            "{line:?}: {stderr}"
        );
        assert_eq!((stdout.as_str(), names(&dir)), ("", before), "{line:?}");
    };
    stale(&["ptc", "2.ptau", "3.ptau", "--expect", &next]);

    ok(&dir, &["ptec", "1.ptau", "challenge"]);
    let line = [
        "ptcc",
        "bn128",
        "challenge",
        "response",
        "-e=x",
        "--expect",
        &next,
    ];
    let (stdout, stderr) = ok(&dir, &line);
    assert_eq!(hash(&stdout, "Current Challenge Hash: "), next);
    let claimed = hash(&stdout, "Claimed Previous Response Hash: ");
    assert_eq!(hash(&stderr, "Response Hash is:"), claimed);
    stale(&["ptcc", "bn128", "challenge", "r2", "--expect", &first]);

    let r1cs = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/fixtures/multiplier/circuit.r1cs"
    );
    ok(&dir, &["pt2", "2.ptau", "f.ptau"]);
    let circuit = ok(&dir, &["g16s", r1cs, "f.ptau", "0.zkey"]).0;
    let circuit = hash(&circuit, "Circuit hash: ");
    let line = ["zkc", "0.zkey", "1.zkey", "-e=x", "--expect", &circuit];
    let (stdout, stderr) = ok(&dir, &line);
    assert_eq!(hash(&stderr, "Circuit Hash:"), circuit);
    let one = hash(&stdout, "Contribution Hash: ");
    stale(&["zkc", "1.zkey", "2.zkey", "--expect", &circuit]);
    ok(&dir, &["zkeb", "1.zkey", "1.params"]);
    let line = [
        "zkbc", "bn128", "1.params", "2.params", "-e=x", "--expect", &one,
    ];
    let (_, stderr) = ok(&dir, &line);
    assert_eq!(hash(&stderr, "Its Contribution Hash:"), one);
    stale(&[
        "zkbc", "bn128", "1.params", "3.params", "--expect", &circuit,
    ]);

    let out = snarkrs(&dir, &["ptc", "2.ptau", "3.ptau", "--expect", "12ab"]);
    let out = { out }.output().unwrap();
    assert_eq!(out.status.code(), Some(99), "{}", text(&out).1);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A text down a pipe: asked for again while it is empty, taken without its line's end, and
/// an error when the pipe closes first.
#[test]
fn a_piped_text_is_read_a_line_at_a_time() {
    let dir = scratch("piped");
    ok(&dir, &["ptn", "bn128", "3", "0.ptau"]);
    let run = |typed: &str, to: &str| {
        let mut c = snarkrs(&dir, &["ptc", "0.ptau", to]);
        let mut c = (c.stdin(Stdio::piped()).stdout(Stdio::piped()))
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        c.stdin.take().unwrap().write_all(typed.as_bytes()).unwrap();
        c.wait_with_output().unwrap()
    };
    let prompt = "Enter a random text. (Entropy): ";
    let out = run("\n\r\nsome text\r\nmore", "1.ptau");
    let (stdout, stderr) = text(&out);
    assert!(out.status.success(), "{stderr}");
    assert!(stdout.starts_with(&format!("{prompt}{prompt}{prompt}Contribution")));
    assert!(!stderr.contains("not shown"), "{stderr}");
    let out = run("no line end", "2.ptau");
    assert!(out.status.success(), "{}", text(&out).1);
    let out = run("\n", "3.ptau");
    let (stdout, stderr) = text(&out);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(stdout, format!("{prompt}{prompt}"));
    assert!(stderr.contains("stdin closed before a line"), "{stderr}");
    assert_eq!(names(&dir), ["0.ptau", "1.ptau", "2.ptau"]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A terminal of the test's own: the end that types, the end the command gets, and what is
/// shown on it, read as it comes, since a Mac's command does not end before its last lines
/// are.
struct Terminal {
    keys: std::fs::File,
    theirs: OwnedFd,
    screen: Arc<Mutex<String>>,
}

impl Terminal {
    fn new() -> Self {
        let (mut ours, mut theirs) = (0, 0);
        let null = core::ptr::null_mut();
        // SAFETY: two descriptors into locals, and nothing asked for beside them.
        let e = unsafe { libc::openpty(&mut ours, &mut theirs, null, null as _, null as _) };
        assert_eq!(e, 0, "{}", std::io::Error::last_os_error());
        // SAFETY: both were just opened and belong to nobody else.
        let (keys, theirs) = unsafe {
            (
                std::fs::File::from_raw_fd(ours),
                OwnedFd::from_raw_fd(theirs),
            )
        };
        let (screen, mut shown) = (Arc::<Mutex<String>>::default(), keys.try_clone().unwrap());
        let to = screen.clone();
        std::thread::spawn(move || {
            let mut b = [0u8; 256];
            while let Ok(n @ 1..) = shown.read(&mut b) {
                let text = String::from_utf8_lossy(&b[..n]);
                to.lock().unwrap().push_str(&text);
            }
        });
        Terminal {
            keys,
            theirs,
            screen,
        }
    }

    /// The screen, once it shows `until`.
    fn shown(&self, until: &str) -> String {
        let start = Instant::now();
        loop {
            let seen = self.screen.lock().unwrap().clone();
            if seen.contains(until) {
                return seen;
            }
            assert!(start.elapsed() < Duration::from_secs(120), "{seen}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn echoes(terminal: &OwnedFd) -> bool {
    // SAFETY: `t` is plain data the call fills.
    let t = unsafe {
        let mut t: libc::termios = core::mem::zeroed();
        assert_eq!(libc::tcgetattr(terminal.as_raw_fd(), &mut t), 0);
        t
    };
    t.c_lflag & libc::ECHO != 0
}

/// `ptc` with its three streams on `theirs`, which is its controlling terminal.
fn at_terminal(dir: &Path, theirs: &OwnedFd) -> Child {
    let end = || Stdio::from(theirs.try_clone().unwrap());
    let mut c = snarkrs(dir, &["ptc", "0.ptau", "1.ptau"]);
    c.stdin(end()).stdout(end()).stderr(end());
    c.env("NO_COLOR", "1").env("TERM", "xterm");
    c.env("RAYON_NUM_THREADS", "1");
    // SAFETY: `signal`, `setsid` and an `ioctl` on the child's own standard input, all of
    // which may be called between a fork and an exec.
    unsafe {
        c.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::setsid();
            libc::ioctl(0, libc::TIOCSCTTY as _, 0);
            Ok(())
        })
    };
    c.spawn().unwrap()
}

#[test]
fn a_typed_text_is_not_shown_and_the_echo_comes_back() {
    let dir = scratch("typed");
    ok(&dir, &["ptn", "bls12381", "12", "0.ptau"]);
    let mut t = Terminal::new();
    assert!(echoes(&t.theirs));
    let mut child = at_terminal(&dir, &t.theirs);
    let seen = t.shown("(Entropy): ");
    assert!(seen.contains("not shown as you type"), "{seen}");
    assert!(!echoes(&t.theirs));
    t.keys.write_all(b"my secret text\n").unwrap();
    // While it still runs, for seconds on one thread: a Mac takes the terminal from everyone
    // when its session's leader ends.
    let start = Instant::now();
    while !echoes(&t.theirs) {
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(1));
    }
    let seen = t.shown("Next Challenge Hash");
    assert!(!seen.contains("my secret text"), "{seen}");
    assert!(child.wait().unwrap().success());

    // Ctrl-C at the prompt.
    std::fs::remove_file(dir.join("1.ptau")).unwrap();
    let mut t = Terminal::new();
    let mut child = at_terminal(&dir, &t.theirs);
    t.shown("(Entropy): ");
    assert!(!echoes(&t.theirs));
    t.keys.write_all(b"half a te\x03").unwrap();
    assert_eq!(child.wait().unwrap().code(), Some(130));
    if cfg!(target_os = "linux") {
        assert!(echoes(&t.theirs));
    }
    assert_eq!(names(&dir), ["0.ptau"]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// TERM at the prompt of a terminal nobody reads, where a write or a drain never returns: the
/// secrets are zeroed and the process ends all the same. A Mac's stays, exiting, until the
/// terminal is read or closed.
#[test]
fn a_terminal_nobody_reads_does_not_hold_up_the_end() {
    let dir = scratch("unread");
    ok(&dir, &["ptn", "bls12381", "12", "0.ptau"]);
    let (mut ours, mut theirs) = (0, 0);
    let null = core::ptr::null_mut();
    // SAFETY: two descriptors into locals, which belong to nobody else.
    let (ours, theirs) = unsafe {
        let e = libc::openpty(&mut ours, &mut theirs, null, null as _, null as _);
        assert_eq!(e, 0, "{}", std::io::Error::last_os_error());
        // Not the child's too, or closing them here closes nothing.
        for fd in [ours, theirs] {
            libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        (OwnedFd::from_raw_fd(ours), OwnedFd::from_raw_fd(theirs))
    };
    let mut child = at_terminal(&dir, &theirs);
    let start = Instant::now();
    while echoes(&theirs) {
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(5));
    }
    // SAFETY: a signal to the child this test holds.
    assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGTERM) }, 0);
    let start = Instant::now();
    let exiting = || {
        let pid = child.id().to_string();
        let mut ps = Command::new("ps");
        let stat = ps
            .args(["-o", "stat=", "-p", &pid])
            .output()
            .unwrap()
            .stdout;
        // Exiting on a Mac, a zombie elsewhere.
        stat.iter().any(|c| b"EZ".contains(c))
    };
    while !exiting() {
        assert!(start.elapsed() < Duration::from_secs(20), "still running");
        std::thread::sleep(Duration::from_millis(20));
    }
    drop((ours, theirs));
    assert_eq!(child.wait().unwrap().code(), Some(128 + libc::SIGTERM));
    assert_eq!(names(&dir), ["0.ptau"]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// TERM and INT while the points are being scaled: gone at once, its status the signal's, and
/// neither the output nor its stage left.
#[test]
fn an_interrupted_contribution_leaves_nothing() {
    let dir = scratch("interrupted");
    ok(&dir, &["ptn", "bls12381", "14", "0.ptau"]);
    for signal in [libc::SIGTERM, libc::SIGINT] {
        let mut c = snarkrs(&dir, &["ptc", "0.ptau", "1.ptau", "-e=x"]);
        // On one thread there are seconds of scaling left once the first section is written.
        c.env("RAYON_NUM_THREADS", "1").stdout(Stdio::null());
        // A shell has INT ignored in what it runs in the background, these tests too, and
        // what is ignored stays ignored.
        // SAFETY: `signal` may be called between a fork and an exec.
        unsafe {
            c.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                Ok(())
            })
        };
        let mut child = c.stderr(Stdio::null()).spawn().unwrap();
        let start = Instant::now();
        let stage = |dir: &Path| {
            let all = names(dir);
            let stage = all.into_iter().find(|n| n.contains("stage"));
            stage.and_then(|s| std::fs::metadata(dir.join(s)).ok())
        };
        // Points are in the output, so the key is in use.
        while stage(&dir).is_none_or(|m| m.len() < 1 << 20) {
            assert!(start.elapsed() < Duration::from_secs(120));
            assert!(
                child.try_wait().unwrap().is_none(),
                "over before the signal"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        // SAFETY: a signal to the child this test holds.
        assert_eq!(unsafe { libc::kill(child.id() as i32, signal) }, 0);
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(128 + signal), "{:?}", status.signal());
        assert_eq!(names(&dir), ["0.ptau"]);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// With almost nothing to be locked, a machine that has swap refuses before it asks for a
/// text, and says what to do; `--allow-swap` goes on. One without swap goes on by itself.
#[test]
fn a_key_that_cannot_be_locked_is_refused_unless_allowed() {
    let dir = scratch("limit");
    ok(&dir, &["ptn", "bn128", "3", "0.ptau"]);
    let run = |args: &[&str]| {
        let mut c = snarkrs(&dir, args);
        // SAFETY: `setrlimit` may be called between a fork and an exec.
        unsafe {
            c.pre_exec(|| {
                let l = libc::rlimit {
                    rlim_cur: 64 << 10,
                    rlim_max: 64 << 10,
                };
                assert_eq!(libc::setrlimit(libc::RLIMIT_MEMLOCK, &l), 0);
                Ok(())
            })
        };
        c.output().unwrap()
    };
    let out = run(&["ptc", "0.ptau", "1.ptau"]);
    let (stdout, stderr) = text(&out);
    assert_eq!(out.status.code(), Some(1));
    if snarkrs_field::secmem::swap_present() {
        for word in ["cannot be locked", "ulimit -l", "--allow-swap", "RAYON_NUM"] {
            assert!(stderr.contains(word), "{word}: {stderr}");
        }
        assert_eq!(stdout, "", "it asked");
    } else {
        assert!(stderr.contains("no swap to write it to"), "{stderr}");
        assert!(stderr.contains("stdin closed"), "{stderr}");
    }
    assert_eq!(names(&dir), ["0.ptau"]);
    let out = run(&["ptc", "0.ptau", "1.ptau", "-e=x", "--allow-swap"]);
    let stderr = text(&out).1;
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.contains("memory is not locked"), "{stderr}");
    std::fs::remove_dir_all(dir).unwrap();
}
