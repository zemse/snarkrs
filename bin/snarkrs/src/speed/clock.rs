//! Where a run of `speed` goes, measurement by measurement, for `-v`.

use std::cell::{Cell, RefCell};
use std::time::Instant;

use crate::bench::process_cpu_ms;
use crate::log;

/// What the time of a measurement goes to.
#[derive(Clone, Copy, Debug)]
pub enum Part {
    /// Opening engines, their shaders compiled the first time.
    Open,
    /// Processes started to time their start.
    Start,
    /// Points, ptaus, circuits, keys and witnesses made and loaded.
    Files,
    /// The CPU's runs that find the size, which count.
    Size,
    /// The other runs.
    Run,
}

const PARTS: [&str; 5] = ["open", "start", "files", "size", "run"];

/// Wall and CPU seconds by [`Part`].
type Spent = [[f64; 2]; PARTS.len()];

/// The time of the measurement under way, and of all of them.
#[derive(Default)]
pub struct Clock {
    now: Cell<Spent>,
    all: Cell<Spent>,
    /// What parts inside the one being timed took, which is not that one's.
    inside: RefCell<[f64; 2]>,
}

impl Clock {
    /// `f`, its time `part`'s but for the parts it times itself.
    pub fn part<R>(&self, part: Part, f: impl FnOnce() -> R) -> R {
        let outer = self.inside.replace([0.0; 2]);
        let (start, cpu) = (Instant::now(), process_cpu_ms());
        let out = f();
        let took = [
            start.elapsed().as_secs_f64(),
            (process_cpu_ms() - cpu) / 1e3,
        ];
        let inside = self.inside.replace(outer);
        let mut now = self.now.get();
        for (i, took) in took.into_iter().enumerate() {
            now[part as usize][i] += took - inside[i];
            self.inside.borrow_mut()[i] += took;
        }
        self.now.set(now);
        out
    }

    /// The measurement `what` is over: a debug line of its parts.
    pub fn lap(&self, what: &str) {
        let now = self.now.take();
        let mut all = self.all.get();
        for (all, now) in all.iter_mut().zip(now) {
            all[0] += now[0];
            all[1] += now[1];
        }
        self.all.set(all);
        log::debug(line(what, now));
    }

    /// A debug line of everything since the start.
    pub fn total(&self, what: &str) {
        log::debug(line(what, self.all.get()));
    }
}

fn line(what: &str, spent: Spent) -> String {
    let parts = PARTS
        .iter()
        .zip(spent)
        .filter(|(_, [wall, _])| *wall > 5e-4);
    let parts: Vec<String> = parts
        .map(|(name, [wall, cpu])| format!("{name} {wall:.2} s ({cpu:.2} cpu)"))
        .collect();
    format!("{what}: {}", parts.join(", "))
}
