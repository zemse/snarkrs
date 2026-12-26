//! What this crate needs of a machine with one thread, which is what wasm is: no
//! `std::thread::spawn`, no clock in `std`, and a rayon pool that is the calling thread
//! alone. A step with work beside its own checks [`AVAILABLE`] and does it in turn.

/// Whether threads can be spawned.
pub(crate) const AVAILABLE: bool = cfg!(not(target_family = "wasm"));

/// `side` on a thread of its own while `here` runs, or before it where there are no threads.
pub(crate) fn beside<S: Send, H>(
    side: impl FnOnce() -> S + Send,
    here: impl FnOnce() -> H,
) -> (S, H) {
    if !AVAILABLE {
        let side = side();
        return (side, here());
    }
    std::thread::scope(|s| {
        let side = s.spawn(side);
        let here = here();
        let side = side.join();
        (side.unwrap_or_else(|e| std::panic::resume_unwind(e)), here)
    })
}

/// A pool of `threads` named `name`, for work that would wait behind the global pool's.
/// `None` where there are no threads, and the global pool is all there is.
pub(crate) fn pool(
    name: &'static str,
    threads: usize,
) -> std::io::Result<Option<rayon::ThreadPool>> {
    if !AVAILABLE {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(move |i| format!("{name}-{i}"))
        .build()
        .map(Some)
        .map_err(std::io::Error::other)
}

/// `work` on `pool`, or here without one.
pub(crate) fn install<R: Send>(
    pool: Option<&rayon::ThreadPool>,
    work: impl FnOnce() -> R + Send,
) -> R {
    match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }
}
