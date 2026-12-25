//! Where the work runs: threads of this addon's own, never the JS thread and never libuv's
//! pool, whose four threads also serve the process's file system and DNS calls and would
//! wait out a ceremony step of minutes.

use std::collections::VecDeque;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use napi::bindgen_prelude::{Object, ToNapiValue};
use napi::Env;

use crate::report::Report;

type Job = Box<dyn FnOnce() + Send>;

/// A queue run by at most `limit` threads, which start with work and end without it.
pub struct Lane {
    limit: usize,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    running: usize,
}

/// Ceremony steps, witnesses, key loads and one-off proofs. As many at once as libuv ran of
/// the loads, so a caller that starts hundreds does not map or parse hundreds of keys.
pub static HEAVY: LazyLock<Arc<Lane>> = LazyLock::new(|| Lane::new(4));

/// What takes milliseconds, so that a verify never waits for a ceremony step.
pub static QUICK: LazyLock<Arc<Lane>> = LazyLock::new(|| Lane::new(4));

/// The stack of a libuv thread and of the CLI's main thread, which this work ran on before.
const STACK: usize = 8 << 20;

impl Lane {
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            state: Mutex::default(),
        })
    }

    fn push(self: &Arc<Self>, job: Job) -> std::io::Result<()> {
        let mut state = lock(&self.state);
        state.jobs.push_back(job);
        if state.running == self.limit {
            return Ok(());
        }
        let lane = self.clone();
        let thread = std::thread::Builder::new()
            .name("snarkrs".into())
            .stack_size(STACK);
        match thread.spawn(move || lane.drain()) {
            Ok(_) => state.running += 1,
            // Whoever is running takes it later.
            Err(_) if state.running > 0 => {}
            Err(e) => {
                state.jobs.pop_back();
                return Err(e);
            }
        }
        Ok(())
    }

    fn drain(&self) {
        loop {
            let job = {
                let mut state = lock(&self.state);
                match state.jobs.pop_front() {
                    Some(job) => job,
                    None => {
                        state.running -= 1;
                        return;
                    }
                }
            };
            job();
        }
    }
}

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn reason(e: anyhow::Error) -> napi::Error {
    napi::Error::from_reason(format!("{e:#}"))
}

/// A promise of `job` run on `lane`, its value turned into JavaScript's by `into`. Every line
/// and every progress report of the job is delivered before the promise settles.
pub fn promise<'e, T, V>(
    env: &'e Env,
    lane: &Arc<Lane>,
    report: Report,
    job: impl FnOnce(&Report) -> anyhow::Result<T> + Send + 'static,
    into: impl FnOnce(T) -> V + Send + 'static,
) -> napi::Result<Object<'e>>
where
    T: Send + 'static,
    V: ToNapiValue + 'static,
{
    cpu_check()?;
    let (deferred, promise) = env.create_deferred()?;
    lane.push(Box::new(move || {
        let done = job(&report);
        report.flush();
        match done {
            Ok(value) => deferred.resolve(move |_| Ok(into(value))),
            Err(e) => deferred.reject(reason(e)),
        }
    }))
    .map_err(|e| napi::Error::from_reason(format!("starting a thread: {e}")))?;
    Ok(promise)
}

/// `runCli` makes the same check: a `+adx,+bmi2` build would die on SIGILL instead.
fn cpu_check() -> napi::Result<()> {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "adx",
        target_feature = "bmi2"
    ))]
    if !snarkrs_cli::cpu_has_adx_bmi2() {
        return Err(napi::Error::from_reason(
            "this snarkrs build needs a CPU with ADX and BMI2 (Intel Broadwell, AMD Zen or newer)",
        ));
    }
    Ok(())
}
