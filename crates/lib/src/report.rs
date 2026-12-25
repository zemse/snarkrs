//! What this crate decides on its own, handed to the caller instead of printed.

use crate::auto::Choice;
use crate::backend::BackendError;
use crate::fallback::Fallback;

/// Where an [`Event`] goes, from whichever thread it happens on. `&|_| {}` drops them.
pub type Report<'a> = &'a (dyn Fn(Event) + Sync);

/// A choice made for the caller. `Display` is one line for a log.
#[derive(Debug)]
#[non_exhaustive]
pub enum Event {
    /// `auto` picked a backend. For a debug log.
    Auto(Choice),
    /// What `auto` picked did not open, so the CPU runs instead. Worth a warning.
    Unavailable(BackendError),
    /// A proof is tried again or goes to the CPU. Worth a warning, and its rate an alarm.
    Fallback(Fallback),
}

impl std::fmt::Display for Event {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Event::Auto(choice) => write!(f, "backend auto: {choice}"),
            Event::Unavailable(e) => write!(f, "{e}; backend auto uses the cpu"),
            Event::Fallback(step) => step.fmt(f),
        }
    }
}
