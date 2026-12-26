//! Where the time of a key's load and preparation goes: [`stage`] times a named step while a
//! recording is on, and is one relaxed load of a flag and the call itself while none is.
//!
//! The steps come from every crate a key passes through, which is why this is in the lowest
//! one. A recording is the process's, so two keys loaded at once are recorded together.
//! Steps nest and run side by side, and a step's thread may take another step's task from the
//! pool while it waits for its own, so the lengths overlap and do not add up to the whole.

use std::fmt::Display;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// One step, in microseconds from [`record`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub name: String,
    pub start_us: u64,
    pub us: u64,
}

static ON: AtomicBool = AtomicBool::new(false);
static SPANS: Mutex<Option<(Instant, Vec<Span>)>> = Mutex::new(None);

/// Starts a recording, dropping whatever an earlier one still held.
pub fn record() {
    let mut spans = SPANS.lock().unwrap_or_else(PoisonError::into_inner);
    *spans = Some((Instant::now(), Vec::new()));
    ON.store(true, Ordering::Relaxed);
}

/// Ends the recording: its steps in the order they started, none if there was none.
pub fn finish() -> Vec<Span> {
    ON.store(false, Ordering::Relaxed);
    let mut spans = SPANS.lock().unwrap_or_else(PoisonError::into_inner);
    let mut spans = spans.take().map_or_else(Vec::new, |(_, spans)| spans);
    // The longer first where two start together, and the later to end where they are as long:
    // the outer of a nested pair.
    spans.reverse();
    spans.sort_by_key(|s| (s.start_us, u64::MAX - s.us));
    spans
}

/// `f`'s result, its time recorded under `name` while a recording is on.
#[inline]
pub fn stage<T>(name: impl Display, f: impl FnOnce() -> T) -> T {
    if !ON.load(Ordering::Relaxed) {
        return f();
    }
    let start = Instant::now();
    let out = f();
    let end = Instant::now();
    let mut spans = SPANS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((origin, spans)) = spans.as_mut() {
        spans.push(Span {
            name: name.to_string(),
            start_us: start.saturating_duration_since(*origin).as_micros() as u64,
            us: end.saturating_duration_since(start).as_micros() as u64,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing is kept with no recording on, the name not even formatted; a recording keeps
    /// its steps, the outer before the inner, and ends once.
    #[test]
    fn steps_are_kept_only_while_recording() {
        struct Never;
        impl Display for Never {
            fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                panic!("formatted with no recording on")
            }
        }
        assert_eq!(stage(Never, || 7), 7);
        assert!(finish().is_empty());
        record();
        let out = stage("outer", || {
            stage(format_args!("inner {}", 1), || {
                std::thread::sleep(std::time::Duration::from_millis(2));
                8
            })
        });
        assert_eq!(out, 8);
        let spans = finish();
        let names: Vec<&str> = spans.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["outer", "inner 1"]);
        assert!(spans[0].us >= spans[1].us && spans[1].us >= 2000);
        assert!(finish().is_empty());
    }
}
