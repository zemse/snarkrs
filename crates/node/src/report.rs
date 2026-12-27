//! What a call says while it runs: log lines and progress, handed to one JavaScript function
//! and never printed.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use napi::bindgen_prelude::{FnArgs, Function};
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi::Status;
use snarkrs_lib::ceremony::memory::MemoryReport;
use snarkrs_lib::ceremony::progress::{Progress, ProgressSink};
use snarkrs_lib::ceremony::snarkjs_log::{Level, LogSink, SnarkjsLog};
use snarkrs_lib::witness::Console;
use snarkrs_lib::Event;

use crate::task::lock;

/// `(kind, text, done, total)`: a log line at the level `kind` names, or `progress` with the
/// phase and the work of it done so far. `flush` carries nothing. `index.js` passes a function
/// that never throws, since an exception out of it would end the process.
type Args = FnArgs<(&'static str, String, f64, Option<f64>)>;
pub type Callback<'a> = Function<'a, Args, ()>;

/// The least time between two progress reports of one phase.
const THROTTLE_MS: u64 = 100;

/// One call's way to say something, to nobody when it was given no function.
#[derive(Clone)]
pub struct Report(Option<Arc<ThreadsafeFunction<Args, (), Args, Status, false>>>);

impl Report {
    pub fn new(callback: Option<Callback<'_>>) -> napi::Result<Self> {
        let build = |f: Callback<'_>| f.build_threadsafe_function().build().map(Arc::new);
        callback.map(build).transpose().map(Self)
    }

    fn send(&self, kind: &'static str, text: String, done: f64, total: Option<f64>) {
        if let Some(f) = &self.0 {
            f.call(
                (kind, text, done, total).into(),
                ThreadsafeFunctionCallMode::NonBlocking,
            );
        }
    }

    pub fn log(&self, level: Level, text: impl std::fmt::Display) {
        let kind = match level {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Error => "error",
        };
        if self.0.is_some() {
            self.send(kind, text.to_string(), 0.0, None);
        }
    }

    pub fn debug(&self, text: impl std::fmt::Display) {
        self.log(Level::Debug, text);
    }

    pub fn info(&self, text: impl std::fmt::Display) {
        self.log(Level::Info, text);
    }

    pub fn warn(&self, text: impl std::fmt::Display) {
        self.log(Level::Warn, text);
    }

    pub fn error(&self, text: impl std::fmt::Display) {
        self.log(Level::Error, text);
    }

    /// What snarkrs-lib decides on its own: a choice of `auto`'s, or a device that did not open.
    pub fn event(&self, event: Event) {
        let level = match event {
            Event::Auto(_) => Level::Debug,
            _ => Level::Warn,
        };
        self.log(level, event);
    }

    /// Returns once JavaScript has had everything sent before, or is shutting down.
    pub fn flush(&self) {
        let Some(f) = &self.0 else { return };
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let status = f.call_with_return_value(
            ("flush", String::new(), 0.0, None).into(),
            ThreadsafeFunctionCallMode::NonBlocking,
            move |_, _| {
                let _ = tx.send(());
                Ok(())
            },
        );
        if status == Status::Ok {
            let _ = rx.recv();
        }
    }

    /// Where a ceremony step's warnings go.
    pub fn sink(&self) -> LogSink {
        LogSink::shared(Arc::new(Mutex::new(self.clone())))
    }

    /// Where a ceremony step says how far it is. One with nobody to tell still takes the
    /// step's notes, which would go to stderr without it.
    pub fn progress(&self) -> ProgressSink {
        ProgressSink::shared(Arc::new(Meter {
            report: self.clone(),
            start: Instant::now(),
            done: AtomicU64::new(0),
            sent_ms: AtomicU64::new(0),
            phase: Mutex::default(),
            unlocked: AtomicU64::new(0),
        }))
    }
}

impl SnarkjsLog for Report {
    fn log(&mut self, level: Level, msg: &str) -> std::io::Result<()> {
        Report::log(self, level, msg);
        Ok(())
    }
}

/// A circuit's `log()` lines and its exception reports, which snarkjs prints on the console.
impl Console for Report {
    fn log(&self, line: &str) {
        self.info(line);
    }

    fn error(&self, line: &str) {
        Report::error(self, line);
    }
}

struct Meter {
    report: Report,
    start: Instant,
    /// Work of the phase done so far.
    done: AtomicU64,
    /// When the last report went out, in milliseconds since `start`.
    sent_ms: AtomicU64,
    phase: Mutex<(String, Option<u64>)>,
    /// Whether it was said that a key's memory is not locked.
    unlocked: AtomicU64,
}

impl Meter {
    fn ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}

impl Progress for Meter {
    fn phase(&self, name: &str, total: Option<u64>) {
        let mut phase = lock(&self.phase);
        *phase = (name.to_string(), total);
        self.done.store(0, Ordering::Relaxed);
        self.sent_ms.store(self.ms(), Ordering::Relaxed);
        self.report
            .send("progress", phase.0.clone(), 0.0, total.map(|t| t as f64));
    }

    fn advance(&self, work: u64) {
        self.done.fetch_add(work, Ordering::Relaxed);
        let (now, sent) = (self.ms(), self.sent_ms.load(Ordering::Relaxed));
        if now < sent + THROTTLE_MS {
            return;
        }
        let claim = self
            .sent_ms
            .compare_exchange(sent, now, Ordering::Relaxed, Ordering::Relaxed);
        if claim.is_ok() {
            let phase = lock(&self.phase);
            let done = self.done.load(Ordering::Relaxed) as f64;
            let total = phase.1.map(|t| t as f64);
            self.report.send("progress", phase.0.clone(), done, total);
        }
    }

    fn note(&self, msg: &str) {
        self.report.info(msg);
    }

    fn memory(&self, memory: &MemoryReport) {
        if let (Some(why), 0) = (&memory.failure, self.unlocked.swap(1, Ordering::Relaxed)) {
            let warning = format!("the memory of the contribution's key is not locked: {why}");
            self.report.log(Level::Warn, warning);
        }
    }
}
