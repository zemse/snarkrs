//! What a call says while it runs, handed to one JavaScript function: log lines, progress, and
//! where a panic was.

use std::cell::{Cell, RefCell};
use std::fmt::Display;
use std::sync::{Arc, Mutex};

use js_sys::{Array, Function};
use snarkrs_ceremony::progress::{Progress, ProgressSink};
use snarkrs_ceremony::snarkjs_log::{Level, LogSink, SnarkjsLog};
use snarkrs_ceremony::ContributeOptions;
use wasm_bindgen::JsValue;
use web_time::Instant;

/// The least time between two progress reports of one phase, in milliseconds.
const THROTTLE_MS: u128 = 100;

thread_local! {
    /// `(kind, text, done, total)`: a log line at the level `kind` names, `progress` with the
    /// phase and the work of it done so far, or `panic` with its place in the source.
    static TO: RefCell<Option<Function>> = const { RefCell::new(None) };
    static PHASE: RefCell<(String, Option<u64>)> = const { RefCell::new((String::new(), None)) };
    static DONE: Cell<u64> = const { Cell::new(0) };
    static SENT: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// Reports to `to` from now on, a panic too. Its message stays out: the place says enough, and
/// a message can quote what the call was given.
pub fn set(to: Function) {
    TO.set(Some(to));
    std::panic::set_hook(Box::new(|info| {
        let at = info.location().map(ToString::to_string);
        send("panic", &at.unwrap_or_default(), 0, None);
    }));
}

fn send(kind: &str, text: &str, done: u64, total: Option<u64>) {
    let Some(to) = TO.with_borrow(Clone::clone) else {
        return;
    };
    let total = total.map_or(JsValue::UNDEFINED, |t| (t as f64).into());
    let args = Array::of4(&kind.into(), &text.into(), &(done as f64).into(), &total);
    // ceremony-run.js' function, which does not throw.
    let _ = to.apply(&JsValue::UNDEFINED, &args);
}

/// The call's way to say something.
pub struct Report;

impl Report {
    pub fn log(&self, level: Level, text: impl Display) {
        let kind = match level {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Error => "error",
        };
        send(kind, &text.to_string(), 0, None);
    }

    pub fn debug(&self, text: impl Display) {
        self.log(Level::Debug, text);
    }

    pub fn info(&self, text: impl Display) {
        self.log(Level::Info, text);
    }

    pub fn warn(&self, text: impl Display) {
        self.log(Level::Warn, text);
    }

    pub fn error(&self, text: impl Display) {
        self.log(Level::Error, text);
    }
}

impl SnarkjsLog for Report {
    fn log(&mut self, level: Level, msg: &str) -> std::io::Result<()> {
        Report::log(self, level, msg);
        Ok(())
    }
}

impl Progress for Report {
    fn phase(&self, name: &str, total: Option<u64>) {
        PHASE.set((name.to_string(), total));
        DONE.set(0);
        SENT.set(Some(Instant::now()));
        send("progress", name, 0, total);
    }

    fn advance(&self, work: u64) {
        DONE.set(DONE.get() + work);
        if SENT
            .get()
            .is_some_and(|at| at.elapsed().as_millis() < THROTTLE_MS)
        {
            return;
        }
        SENT.set(Some(Instant::now()));
        PHASE.with_borrow(|(name, total)| send("progress", name, DONE.get(), *total));
    }

    fn note(&self, msg: &str) {
        self.info(msg);
    }
}

/// Where a step's warnings go.
pub fn sink() -> LogSink {
    LogSink::shared(Arc::new(Mutex::new(Report)))
}

/// Where a step says how far it is.
pub fn progress() -> ProgressSink {
    ProgressSink::shared(Arc::new(Report))
}

pub fn contribute_options() -> ContributeOptions {
    ContributeOptions::default().with_progress(progress())
}
