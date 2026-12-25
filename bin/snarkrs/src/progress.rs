//! How far a long ceremony command is, on stderr.
//!
//! On a terminal it is one line rewritten in place: the phase, its share done where the
//! whole is known, and the time since the command started. `log.rs` clears it before any
//! other line. Anywhere else (a CI log, a parent process) it is plain lines, one as each
//! phase starts and one every [`HEARTBEAT`] within a phase, none of them before the command
//! has run for [`QUIET`]. `SNARKRS_NO_PROGRESS` turns both off, and `NO_COLOR` the colour.

use std::io::IsTerminal;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use snarkrs_ceremony::progress::{Progress, ProgressSink};

use crate::log;

/// A command done within this prints no progress line where stderr is not a terminal.
const QUIET: Duration = Duration::from_secs(2);
/// The longest silence after that.
const HEARTBEAT: Duration = Duration::from_secs(10);
/// On a terminal, how long before the line first shows, so a short command draws none, and
/// how often it is redrawn.
const FIRST_DRAW: Duration = Duration::from_millis(300);
const REDRAW: Duration = Duration::from_millis(100);

/// Run `command` with a sink that reports it on stderr. The line is gone, and nothing more
/// is printed, when this returns, whatever `command` returned.
pub(crate) fn watch<R>(command: impl FnOnce(ProgressSink) -> R) -> R {
    watched(|watched| command(watched.map_or(ProgressSink::none(), ProgressSink::shared)))
}

/// [`watch`] for a command that reports to it itself.
pub(crate) fn report<R>(command: impl FnOnce(&dyn Progress) -> R) -> R {
    struct Nobody;
    impl Progress for Nobody {
        fn phase(&self, _: &str, _: Option<u64>) {}
        fn advance(&self, _: u64) {}
    }
    watched(|watched| match watched {
        Some(watched) => command(watched.as_ref()),
        None => command(&Nobody),
    })
}

fn watched<R>(command: impl FnOnce(Option<Arc<Watched>>) -> R) -> R {
    if log::env_set("SNARKRS_NO_PROGRESS") {
        return command(None);
    }
    // A dumb terminal cannot go back over a line.
    let in_place =
        std::io::stderr().is_terminal() && std::env::var_os("TERM").is_none_or(|t| t != "dumb");
    let watched = Arc::new(Watched::new(in_place));
    // Without a thread to redraw it, there is no progress rather than no command.
    let ticker = {
        let watched = watched.clone();
        std::thread::Builder::new()
            .name("progress".into())
            .spawn(move || watched.tick())
    };
    let _over = Over(&watched, ticker.ok());
    command(Some(watched.clone()))
}

/// Stops the ticker and clears its line when the command ends, by a panic too.
struct Over<'a>(&'a Watched, Option<JoinHandle<()>>);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.0.state().over = true;
        self.0.wake.notify_all();
        if let Some(ticker) = self.1.take() {
            let _ = ticker.join();
        }
        log::clear();
    }
}

struct Watched {
    in_place: bool,
    start: Instant,
    /// Work of the phase done so far.
    done: AtomicU64,
    state: Mutex<State>,
    wake: Condvar,
}

#[derive(Default)]
struct State {
    phase: String,
    total: Option<u64>,
    /// Lines of phases that started within [`QUIET`].
    early: Vec<String>,
    /// When the last line went out.
    last: Option<Instant>,
    over: bool,
}

impl Watched {
    fn new(in_place: bool) -> Self {
        Self {
            in_place,
            start: Instant::now(),
            done: AtomicU64::new(0),
            state: Mutex::default(),
            wake: Condvar::new(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The line for `state` now.
    fn line(&self, state: &State) -> String {
        let done = self.done.load(Ordering::Relaxed);
        text(&state.phase, done, state.total, self.start.elapsed())
    }

    /// Print what is due until the command is over.
    fn tick(&self) {
        let mut state = self.state();
        while !state.over {
            let wait = if self.in_place {
                self.redraw(&state)
            } else {
                self.heartbeat(&mut state)
            };
            state = self
                .wake
                .wait_timeout(state, wait)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Redraw the line, and how long until the next time.
    fn redraw(&self, state: &State) -> Duration {
        let ran = self.start.elapsed();
        if ran < FIRST_DRAW {
            return FIRST_DRAW - ran;
        }
        if !state.phase.is_empty() {
            log::draw(&self.line(state));
        }
        REDRAW
    }

    /// Print the lines held back once [`QUIET`] is up, or one more after [`HEARTBEAT`] of
    /// silence, and how long until the next is due.
    fn heartbeat(&self, state: &mut State) -> Duration {
        let ran = self.start.elapsed();
        if ran < QUIET {
            return QUIET - ran;
        }
        match state.last {
            None if state.early.is_empty() => return HEARTBEAT,
            None => {
                for line in std::mem::take(&mut state.early) {
                    log::progress(&line);
                }
            }
            Some(at) if at.elapsed() < HEARTBEAT => return HEARTBEAT - at.elapsed(),
            Some(_) => log::progress(&self.line(state)),
        }
        state.last = Some(Instant::now());
        HEARTBEAT
    }
}

impl Progress for Watched {
    fn phase(&self, name: &str, total: Option<u64>) {
        let mut state = self.state();
        self.done.store(0, Ordering::Relaxed);
        state.phase = name.to_string();
        state.total = total;
        if self.in_place {
            return;
        }
        let line = text(name, 0, None, self.start.elapsed());
        if self.start.elapsed() < QUIET {
            state.early.push(line);
            return;
        }
        for early in std::mem::take(&mut state.early) {
            log::progress(&early);
        }
        log::progress(&line);
        state.last = Some(Instant::now());
        drop(state);
        // The ticker may be asleep on an earlier or a longer wait.
        self.wake.notify_all();
    }

    fn advance(&self, work: u64) {
        self.done.fetch_add(work, Ordering::Relaxed);
    }

    fn note(&self, msg: &str) {
        log::raw(msg);
    }
}

/// `phase`, the share of `total` that `done` is, and the time the command has run.
fn text(phase: &str, done: u64, total: Option<u64>, ran: Duration) -> String {
    let share = match total {
        Some(total) if total > 0 => {
            let percent = (done as u128 * 100 / total as u128).min(100);
            format!(", {percent}%")
        }
        _ => String::new(),
    };
    let s = ran.as_secs();
    let ran = match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} min {:02} s", s / 60, s % 60),
        _ => format!("{} h {:02} min", s / 3600, s / 60 % 60),
    };
    format!("{phase}{share}, {ran}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_has_a_share_only_of_a_known_whole() {
        let s = Duration::from_secs;
        assert_eq!(text("a", 5, None, s(3)), "a, 3 s");
        assert_eq!(text("a", 5, Some(0), s(3)), "a, 3 s");
        assert_eq!(text("a", 1, Some(3), s(72)), "a, 33%, 1 min 12 s");
        assert_eq!(text("a", 4, Some(3), s(3_725)), "a, 100%, 1 h 02 min");
        assert_eq!(text("a", u64::MAX, Some(u64::MAX), s(0)), "a, 100%, 0 s");
    }

    /// Phases that start within the quiet time are held, so a command that ends in it has
    /// printed none.
    #[test]
    fn early_phases_are_held_back() {
        let w = Watched::new(false);
        w.phase("one", Some(10));
        w.advance(4);
        w.phase("two", Some(10));
        w.advance(5);
        let state = w.state();
        assert_eq!(state.early, ["one, 0 s", "two, 0 s"]);
        assert!(state.last.is_none());
        assert_eq!(w.line(&state), "two, 50%, 0 s");
    }
}
