//! The CLI's log lines, in the shape of a Rust command line tool.
//!
//! An INFO line is the bare message on stdout, so a script that wants a verdict reads
//! `OK!` and nothing else. Warnings, errors and `-v` debug lines go to stderr behind a
//! `warning:`, `error:` or `debug:` label, which is coloured when stderr is a terminal and
//! `NO_COLOR` is unset.

use std::fmt::Display;
use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use snarkrs_ceremony::snarkjs_log::{self, SnarkjsLog};
use snarkrs_lib::Event;

static VERBOSE: AtomicBool = AtomicBool::new(false);

/// Whether a progress line is on the terminal, and the lock every line is written under.
static DRAWN: Mutex<bool> = Mutex::new(false);

/// `-v`: debug lines print too. INFO and above print regardless.
pub fn set_verbose(on: bool) {
    VERBOSE.store(on, Ordering::Relaxed);
}

pub fn verbose() -> bool {
    VERBOSE.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    /// The label and its SGR colour: cyan, yellow and red, bold. INFO has none.
    fn label(self) -> Option<(&'static str, &'static str)> {
        match self {
            Level::Debug => Some(("debug", "36")),
            Level::Info => None,
            Level::Warn => Some(("warning", "33")),
            Level::Error => Some(("error", "31")),
        }
    }
}

/// One line as printed, without the newline.
pub fn line(level: Level, msg: &str, colour: bool) -> String {
    match level.label() {
        None => msg.to_string(),
        Some((name, sgr)) if colour => format!("\x1b[{sgr};1m{name}:\x1b[0m {msg}"),
        Some((name, _)) => format!("{name}: {msg}"),
    }
}

/// The lock on the output, any progress line cleared.
fn cleared() -> MutexGuard<'static, bool> {
    let mut drawn = DRAWN.lock().unwrap_or_else(|p| p.into_inner());
    if std::mem::take(&mut *drawn) {
        let _ = write!(std::io::stderr().lock(), "\r\x1b[K");
    }
    drawn
}

/// Clear the progress line, if there is one.
pub(crate) fn clear() {
    drop(cleared());
}

/// `msg` as the progress line of a terminal, over the one there is. It wraps nowhere: a
/// second row would stay behind.
pub(crate) fn draw(msg: &str) {
    let mut drawn = DRAWN.lock().unwrap_or_else(|p| p.into_inner());
    let line = labelled("progress", msg);
    // One write, so a line another process prints does not land inside it.
    let line = format!("\r\x1b[?7l{line}\x1b[K\x1b[?7h");
    let _ = std::io::stderr().lock().write_all(line.as_bytes());
    *drawn = true;
}

/// A progress line where there is no terminal to redraw one on.
pub(crate) fn progress(msg: &str) {
    raw(&labelled("progress", msg));
}

/// `msg` on stderr as it is.
pub(crate) fn raw(msg: &str) {
    let _lock = cleared();
    let _ = std::io::stderr()
        .lock()
        .write_all(format!("{msg}\n").as_bytes());
}

/// `msg` behind `name:`, cyan where stderr takes colour.
fn labelled(name: &str, msg: &str) -> String {
    match colour() {
        true => format!("\x1b[36;1m{name}:\x1b[0m {msg}"),
        false => format!("{name}: {msg}"),
    }
}

/// Whether stderr takes colour: a terminal, and `NO_COLOR` unset.
fn colour() -> bool {
    std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

/// Whether the switch `name` is set, to anything but `0` or nothing.
pub(crate) fn env_set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

/// Where a ceremony step's warnings go: [`raw`], so they do not land in a progress line.
pub(crate) fn sink() -> snarkjs_log::LogSink {
    struct Raw;
    impl SnarkjsLog for Raw {
        fn log(&mut self, _: snarkjs_log::Level, msg: &str) -> std::io::Result<()> {
            raw(msg);
            Ok(())
        }
    }
    snarkjs_log::LogSink::shared(std::sync::Arc::new(Mutex::new(Raw)))
}

fn write(level: Level, msg: &str) {
    if level == Level::Debug && !verbose() {
        return;
    }
    let _lock = cleared();
    // A closed pipe is not worth a panic: the verdict is in the exit code as well.
    if level == Level::Info {
        let _ = writeln!(std::io::stdout().lock(), "{msg}");
        return;
    }
    let line = line(level, msg, colour());
    // The macro, so the test harness captures it: `make test` fails on a warning printed.
    #[cfg(test)]
    eprintln!("{line}");
    #[cfg(not(test))]
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

pub fn debug(msg: impl Display) {
    write(Level::Debug, &msg.to_string());
}

pub fn info(msg: impl Display) {
    write(Level::Info, &msg.to_string());
}

pub fn warn(msg: impl Display) {
    write(Level::Warn, &msg.to_string());
}

pub fn error(msg: impl Display) {
    write(Level::Error, &msg.to_string());
}

/// What `auto` decides on `-v`, and what it and `--fallback` could not do as a warning.
pub(crate) fn event(e: Event) {
    match e {
        Event::Auto(_) => debug(e),
        // Uncoloured, as these lines always were.
        Event::Fallback(_) => eprintln!("warning: {e}"),
        _ => warn(e),
    }
}

/// Printed after a witness is computed: the file round trip is what a Rust caller skips.
pub const WITNESS_TIP: &str = "for faster witness generation, rewrite it in optimised Rust and \
use snarkrs as a library:\n     pass the witness from memory to snarkrs_groth16::prove::prove, which \
takes &[Fr], and skip writing\n     and re-reading the .wtns. See examples/rust in the \
repository. SNARKRS_NO_TIPS=1 hides this.";

/// A tip for whoever is at the terminal. On stderr, so stdout keeps only the result, and
/// off when `SNARKRS_NO_TIPS` is set to anything but `0` or nothing.
pub fn tip(msg: &str) {
    if env_set("SNARKRS_NO_TIPS") {
        return;
    }
    raw(&labelled("tip", msg));
}

pub fn tip_witness() {
    tip(WITNESS_TIP);
}

/// `misc.formatHash`: the title, then four tab-indented rows of four big-endian 32-bit
/// words. Every ceremony hash snarkjs prints goes through it, and a contributor copies the
/// result into a public attestation, so the layout is part of the interface.
pub fn format_hash(hash: &[u8], title: &str) -> String {
    let mut s = String::new();
    for (i, row) in hash.chunks(16).take(4).enumerate() {
        if i > 0 {
            s.push('\n');
        }
        s.push_str("\t\t");
        for (j, word) in row.chunks(4).enumerate() {
            if j > 0 {
                s.push(' ');
            }
            s.push_str(&hex::encode(word));
        }
    }
    if title.is_empty() {
        s
    } else {
        format!("{title}\n{s}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_lines_are_bare_info_and_labelled_otherwise() {
        assert_eq!(line(Level::Info, "OK!", false), "OK!");
        assert_eq!(
            line(Level::Error, "Invalid proof", false),
            "error: Invalid proof"
        );
        assert_eq!(line(Level::Warn, "w", false), "warning: w");
        assert_eq!(line(Level::Debug, "d", false), "debug: d");
    }

    #[test]
    fn colour_is_on_the_label_only() {
        assert_eq!(line(Level::Info, "OK!", true), "OK!");
        assert_eq!(
            line(Level::Error, "Invalid proof", true),
            "\x1b[31;1merror:\x1b[0m Invalid proof"
        );
        assert_eq!(line(Level::Warn, "w", true), "\x1b[33;1mwarning:\x1b[0m w");
    }

    /// `snarkjs ptn bn128 4`'s first challenge hash, as it printed it.
    #[test]
    fn hashes_print_as_four_rows_of_four_words() {
        let h = hex::decode(
            "2054432085403180e1678602c83562f1f4ddefafb4b9e7171b53070455a4cc6d\
             b11b2e5bfe5e89c0cb9ab4a7b3b9fd5a17bad62ad5ba013c34e7dd2fbb4f143b",
        )
        .unwrap();
        assert_eq!(
            format_hash(&h, "First Contribution Hash:"),
            "First Contribution Hash:\n\
             \t\t20544320 85403180 e1678602 c83562f1\n\
             \t\tf4ddefaf b4b9e717 1b530704 55a4cc6d\n\
             \t\tb11b2e5b fe5e89c0 cb9ab4a7 b3b9fd5a\n\
             \t\t17bad62a d5ba013c 34e7dd2f bb4f143b"
        );
    }
}
