//! Memory for secrets: pages of their own, locked in RAM, left out of core dumps and of
//! forked children, and zeroed before they are given back.
//!
//! Two shapes. [`Locked`] and [`LockedBox`] hold what outlives one function: a scalar, a
//! hash state, a ladder's scratch. A [`Session`] is a rayon pool whose threads' stacks are
//! such pages too, for the work itself: what the compiler spills or moves while it computes
//! on a secret lands there, and the stacks are zeroed whole once their threads have ended.
//! What runs inside [`Session::run`] and keeps its heap in [`Locked`] leaves no copy.
//!
//! A lock can fail: Linux caps an unprivileged process (`ulimit -l`, often 8 MB). Nothing
//! here refuses then. The pages are used unlocked, and [`Session::report`] says how many;
//! whether that is an error is the caller's policy. wasm has no locks and no threads: the
//! same types zero what they held, and [`Session::run`] zeroes the stack under it.

use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use std::cell::RefCell;
use std::sync::atomic::{compiler_fence, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::wipe::zero;

#[cfg_attr(unix, path = "secmem/unix.rs")]
#[cfg_attr(windows, path = "secmem/windows.rs")]
#[cfg_attr(not(any(unix, windows)), path = "secmem/none.rs")]
mod sys;

pub use sys::{lock_limit, swap_present};

/// The live regions, for [`wipe_all`]: address, bytes, and whether a thread runs on them.
static LIVE: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());

fn live() -> MutexGuard<'static, Vec<(usize, usize, bool)>> {
    LIVE.lock().unwrap_or_else(|p| p.into_inner())
}

/// What a [`Session`]'s threads mapped, shared by them and the session.
#[derive(Default)]
struct Tally {
    locked: AtomicUsize,
    peak: AtomicUsize,
    unlocked: AtomicUsize,
    reason: Mutex<Option<String>>,
}

impl Tally {
    fn add(&self, bytes: usize, lock: &Result<(), std::io::Error>) {
        match lock {
            Ok(()) => {
                let now = self.locked.fetch_add(bytes, Ordering::Relaxed) + bytes;
                self.peak.fetch_max(now, Ordering::Relaxed);
            }
            Err(e) => {
                self.unlocked.fetch_max(bytes, Ordering::Relaxed);
                let mut reason = self.reason.lock().unwrap_or_else(|p| p.into_inner());
                reason.get_or_insert_with(|| e.to_string());
            }
        }
    }
}

/// Whole pages holding secrets, zeroed when mapped and before they are unmapped. One of no
/// bytes has none, rather than an `Option` around it: an empty array is moved about before it
/// is used, and a `None` with room for a region would carry off what the stack held there.
struct Region {
    at: NonNull<u8>,
    len: usize,
    locked: bool,
    tally: Option<Arc<Tally>>,
}

// SAFETY: plain memory with one owner; the handles over it say what may be shared.
unsafe impl Send for Region {}
// SAFETY: as above.
unsafe impl Sync for Region {}

impl Region {
    /// `bytes` rounded up to whole pages, locked if the system allows it. `stack` puts an
    /// unmapped page below.
    fn new(bytes: usize, stack: bool, tally: Option<Arc<Tally>>) -> std::io::Result<Self> {
        let len = bytes.max(1).next_multiple_of(sys::page());
        let at = sys::map(len, stack)?;
        // SAFETY: `len` bytes just mapped at `at`.
        let lock = unsafe { sys::lock(at.as_ptr(), len) };
        if let Some(t) = &tally {
            t.add(len, &lock);
        }
        live().push((at.as_ptr() as usize, len, stack));
        Ok(Region {
            at,
            len,
            locked: lock.is_ok(),
            tally,
        })
    }

    /// No pages, at an address aligned as theirs are.
    const fn none() -> Self {
        Region {
            // SAFETY: not zero.
            at: unsafe { NonNull::new_unchecked(core::ptr::without_provenance_mut(4096)) },
            len: 0,
            locked: true,
            tally: None,
        }
    }

    fn stack(&self) -> bool {
        let at = self.at.as_ptr() as usize;
        live().iter().any(|r| r.0 == at && r.2)
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        let stack = self.stack();
        // SAFETY: the region is this value's alone and nothing reads it again.
        unsafe { zero(self.at.as_ptr(), self.len) };
        compiler_fence(Ordering::SeqCst);
        let at = self.at.as_ptr() as usize;
        let mut live = live();
        if let Some(i) = live.iter().position(|r| r.0 == at) {
            live.swap_remove(i);
        }
        drop(live);
        if let (true, Some(t)) = (self.locked, &self.tally) {
            t.locked.fetch_sub(self.len, Ordering::Relaxed);
        }
        // SAFETY: mapped by `sys::map` with these arguments, and not used after.
        unsafe { sys::unmap(self.at.as_ptr(), self.len, stack, self.locked) };
    }
}

thread_local! {
    /// The session this thread is one of.
    static CURRENT: RefCell<Option<Arc<Shared>>> = const { RefCell::new(None) };
}

fn current() -> Option<Arc<Shared>> {
    CURRENT.try_with(|c| c.borrow().clone()).ok().flatten()
}

/// A growable array of plain values in locked pages. Growing moves it to new pages and
/// zeroes the old; dropping it zeroes it. `Debug` prints the length, not the values.
pub struct Locked<T: Copy> {
    region: Region,
    len: usize,
    cap: usize,
    of: PhantomData<T>,
}

impl<T: Copy> core::fmt::Debug for Locked<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Locked")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<T: Copy> Default for Locked<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> Locked<T> {
    pub const fn new() -> Self {
        Locked {
            region: Region::none(),
            len: 0,
            cap: 0,
            of: PhantomData,
        }
    }

    pub fn with_capacity(n: usize) -> Self {
        let mut v = Self::new();
        v.reserve(n);
        v
    }

    /// `n` elements, `f(i)` written straight into place.
    pub fn from_fn(n: usize, mut f: impl FnMut(usize) -> T) -> Self {
        let mut v = Self::with_capacity(n);
        for i in 0..n {
            v.push(f(i));
        }
        v
    }

    /// `n` zeros, straight from the system.
    pub fn zeroed(n: usize) -> Self
    where
        T: crate::pages::ZeroBytes,
    {
        let mut v = Self::with_capacity(n);
        // A new region is zero bytes, which `ZeroBytes` says are a `T`.
        v.len = n;
        v
    }

    #[inline(always)]
    fn ptr(&self) -> *mut T {
        self.region.at.as_ptr().cast()
    }

    /// Room for `more` past the length.
    #[inline(always)]
    pub fn reserve(&mut self, more: usize) {
        if self.cap - self.len < more {
            self.grow(more);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, more: usize) {
        const { assert!(size_of::<T>() > 0 && align_of::<T>() <= 4096) };
        let want = (self.len + more).max(2 * self.cap);
        let layout = std::alloc::Layout::array::<T>(want).expect("the buffer overflows memory");
        let region = Region::new(layout.size(), false, current().map(|s| s.tally.clone()))
            .unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
        let cap = region.len / size_of::<T>();
        // SAFETY: `len` initialised elements into a new region with room for `cap >= len`.
        unsafe { core::ptr::copy_nonoverlapping(self.ptr(), region.at.as_ptr().cast(), self.len) };
        self.region = region;
        self.cap = cap;
    }

    #[inline(always)]
    pub fn push(&mut self, x: T) {
        self.reserve(1);
        // SAFETY: `len < cap` after the reserve.
        unsafe { self.ptr().add(self.len).write(x) };
        self.len += 1;
    }

    pub fn extend_from_slice(&mut self, s: &[T]) {
        self.reserve(s.len());
        // SAFETY: room for `s.len()` past `len`, in a region `s` cannot be part of while
        // this value is borrowed mutably.
        unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), self.ptr().add(self.len), s.len()) };
        self.len += s.len();
    }

    pub fn resize(&mut self, n: usize, x: T) {
        self.reserve(n.saturating_sub(self.len));
        while self.len < n {
            self.push(x);
        }
        self.len = n;
    }

    /// The length to 0; what was there stays until it is written over or [`Self::wipe`]d.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Zero every byte of the pages and leave the array empty, its room kept.
    pub fn wipe(&mut self) {
        self.len = 0;
        // SAFETY: the region is this value's, and with the length at 0 no byte is read as a
        // `T` before it is written.
        unsafe { zero(self.region.at.as_ptr(), self.region.len) };
        compiler_fence(Ordering::SeqCst);
    }

    /// Every byte of the pages, past the length too: whole pages, and none without a
    /// region. For a device that is to work on them in place.
    pub fn pages(&mut self) -> (*mut u8, usize) {
        (self.region.at.as_ptr(), self.region.len)
    }

    /// Whether the pages are locked; an empty array has none to lock.
    pub fn is_locked(&self) -> bool {
        self.region.locked
    }
}

impl<T: Copy> Deref for Locked<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: the first `len` elements are initialised.
        unsafe { core::slice::from_raw_parts(self.ptr(), self.len) }
    }
}

impl<T: Copy> DerefMut for Locked<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and the pages are this value's alone.
        unsafe { core::slice::from_raw_parts_mut(self.ptr(), self.len) }
    }
}

/// What a ladder needs of its scratch, so that one body runs on a `Vec` for public scalars
/// and on [`Locked`] pages for secret ones.
pub trait Buf<T>: DerefMut<Target = [T]> {
    fn clear(&mut self);
    fn push(&mut self, x: T);
    fn resize(&mut self, n: usize, x: T);
    /// Emptied, then every item of `it` pushed.
    fn refill(&mut self, it: impl ExactSizeIterator<Item = T>);
}

impl<T: Copy> Buf<T> for Vec<T> {
    #[inline(always)]
    fn clear(&mut self) {
        self.clear()
    }
    #[inline(always)]
    fn push(&mut self, x: T) {
        self.push(x)
    }
    #[inline(always)]
    fn resize(&mut self, n: usize, x: T) {
        self.resize(n, x)
    }
    #[inline(always)]
    fn refill(&mut self, it: impl ExactSizeIterator<Item = T>) {
        self.clear();
        self.extend(it);
    }
}

impl<T: Copy> Buf<T> for Locked<T> {
    #[inline(always)]
    fn clear(&mut self) {
        self.clear()
    }
    #[inline(always)]
    fn push(&mut self, x: T) {
        self.push(x)
    }
    #[inline(always)]
    fn resize(&mut self, n: usize, x: T) {
        self.resize(n, x)
    }
    #[inline(always)]
    fn refill(&mut self, it: impl ExactSizeIterator<Item = T>) {
        self.clear();
        self.reserve(it.len());
        // No growth in the loop: `cap` is past what `it` says it holds.
        for x in it {
            self.push(x);
        }
    }
}

/// One value in locked pages of its own. Moving the box moves a pointer; dropping it drops
/// the value and zeroes the pages.
pub struct LockedBox<T> {
    region: Region,
    of: PhantomData<T>,
}

// SAFETY: it owns a `T` and nothing else.
unsafe impl<T: Send> Send for LockedBox<T> {}
// SAFETY: a shared box gives out `&T` alone.
unsafe impl<T: Sync> Sync for LockedBox<T> {}

impl<T> LockedBox<T> {
    /// `x`, moved in. The frame it came from keeps its bytes, so a secret is made on a
    /// [`Session`]'s thread.
    pub fn new(x: T) -> Self {
        const { assert!(align_of::<T>() <= 4096) };
        let layout = std::alloc::Layout::new::<T>();
        let region = Region::new(layout.size(), false, current().map(|s| s.tally.clone()))
            .unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
        // SAFETY: a new region with room for a `T`, page aligned.
        unsafe { region.at.as_ptr().cast::<T>().write(x) };
        LockedBox {
            region,
            of: PhantomData,
        }
    }

    pub fn is_locked(&self) -> bool {
        self.region.locked
    }
}

impl<T> Deref for LockedBox<T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: written by `new` and dropped only with the box.
        unsafe { self.region.at.cast().as_ref() }
    }
}

impl<T> DerefMut for LockedBox<T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as in `deref`, and the box is borrowed alone.
        unsafe { self.region.at.cast().as_mut() }
    }
}

impl<T> Drop for LockedBox<T> {
    fn drop(&mut self) {
        // SAFETY: the value is not used again; the region zeroes its bytes after.
        unsafe { self.region.at.cast::<T>().drop_in_place() };
    }
}

/// How a [`Session`]'s pages fared.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LockReport {
    /// The most bytes locked at one time.
    pub locked: usize,
    /// The largest piece the system refused to lock, 0 when it locked all of them.
    pub unlocked: usize,
    /// Why, in the system's words.
    pub reason: Option<String>,
}

impl LockReport {
    pub fn complete(&self) -> bool {
        self.unlocked == 0
    }
}

struct Shared {
    tally: Arc<Tally>,
    stack: usize,
    /// The pools [`pool`] made for this session, by name and size.
    pools: Mutex<Vec<(&'static str, usize, Arc<Pool>)>>,
}

/// A rayon pool on locked stacks, joined and zeroed when it drops.
pub struct Pool {
    pool: Option<rayon::ThreadPool>,
    threads: Mutex<Vec<sys::Thread>>,
}

impl Pool {
    fn new(threads: usize, shared: &Arc<Shared>) -> std::io::Result<Self> {
        let made = Mutex::new(Vec::new());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .spawn_handler(|thread| {
                let ours = shared.clone();
                let run = Box::new(move || {
                    CURRENT.with(|c| *c.borrow_mut() = Some(ours));
                    thread.run();
                    CURRENT.with(|c| c.borrow_mut().take());
                });
                let t = sys::Thread::spawn(shared.stack, shared.tally.clone(), run)?;
                made.lock().unwrap_or_else(|p| p.into_inner()).push(t);
                Ok(())
            })
            .build();
        // Dropped after the pool: a thread ends once its pool is gone.
        let threads = Mutex::new(made.into_inner().unwrap_or_else(|p| p.into_inner()));
        match pool {
            Ok(pool) => Ok(Pool {
                pool: Some(pool),
                threads,
            }),
            Err(e) => Err(std::io::Error::other(e)),
        }
    }
}

impl Deref for Pool {
    type Target = rayon::ThreadPool;
    fn deref(&self) -> &rayon::ThreadPool {
        self.pool.as_ref().expect("held until the drop")
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        drop(self.pool.take());
        let threads = self.threads.get_mut().unwrap_or_else(|p| p.into_inner());
        for t in threads.drain(..) {
            t.join();
        }
    }
}

/// Bytes of stack a session's threads have, unless the caller says otherwise. A contribution
/// at 2^14 used 27 KB of it on aarch64 Linux and 67 KB on macOS, on the threads that call
/// Metal; x86_64's lanes were not measured. Unoptimised frames are larger.
pub const STACK: usize = if cfg!(debug_assertions) {
    2 << 20
} else if cfg!(target_vendor = "apple") {
    // What macOS gives a thread that asks for nothing, so what its frameworks count on.
    512 << 10
} else {
    256 << 10
};

/// Threads for work on secrets. Dropping it ends them and zeroes everything they stood on.
pub struct Session {
    shared: Arc<Shared>,
    /// `None` where there are no threads.
    pool: Option<Pool>,
}

impl Session {
    /// `threads` of them with `stack` bytes each, and `scratch` bytes more tried for size:
    /// locked and given back, so that [`Self::report`] already says whether the
    /// [`Locked`] memory of the work to come will be.
    pub fn open(threads: usize, stack: usize, scratch: usize) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            tally: Arc::default(),
            stack,
            pools: Mutex::default(),
        });
        let pool = if sys::THREADS {
            Some(Pool::new(threads, &shared)?)
        } else {
            None
        };
        drop(Region::new(scratch, false, Some(shared.tally.clone()))?);
        Ok(Session { shared, pool })
    }

    /// `f` on one of the session's threads, and what it hands to rayon on the others. `f`
    /// itself is moved there from this thread's stack, so it captures references to what is
    /// secret and never the values. What it returns is moved back, and a move copies the holes
    /// in a value too, the room an `Err` has in a large `Result`, with whatever the locked
    /// stack held there: nothing over a pointer's size is let through, and `f` writes the rest
    /// to where the caller has room for it.
    pub fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        const { assert!(size_of::<R>() <= size_of::<usize>()) };
        match &self.pool {
            Some(pool) => pool.install(f),
            None => {
                let before = CURRENT.with(|c| c.borrow_mut().replace(self.shared.clone()));
                let r = f();
                CURRENT.with(|c| *c.borrow_mut() = before);
                burn();
                r
            }
        }
    }

    pub fn report(&self) -> LockReport {
        let t = &self.shared.tally;
        LockReport {
            locked: t.peak.load(Ordering::Relaxed),
            unlocked: t.unlocked.load(Ordering::Relaxed),
            reason: t.reason.lock().unwrap_or_else(|p| p.into_inner()).clone(),
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let pools =
            core::mem::take(&mut *(self.shared.pools.lock()).unwrap_or_else(|p| p.into_inner()));
        drop(pools);
    }
}

/// Whether this thread is one of a [`Session`]'s.
pub fn on_locked_stack() -> bool {
    CURRENT.try_with(|c| c.borrow().is_some()).unwrap_or(false)
}

/// A second pool of the calling thread's session, `threads` of them under `name`: for host
/// threads that wait on a device beside the session's own. Made once a session and ended
/// with it; outside a session it is made for the caller and ends with what is returned.
pub fn pool(name: &'static str, threads: usize) -> std::io::Result<Arc<Pool>> {
    let Some(shared) = current() else {
        let shared = Arc::new(Shared {
            tally: Arc::default(),
            stack: STACK,
            pools: Mutex::default(),
        });
        return Pool::new(threads, &shared).map(Arc::new);
    };
    let mut pools = shared.pools.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((_, _, p)) = pools.iter().find(|p| p.0 == name && p.1 == threads) {
        return Ok(p.clone());
    }
    // rayon builds the pool on this stack and moves it to the heap, holes and all.
    burn();
    let made = Arc::new(Pool::new(threads, &shared)?);
    pools.push((name, threads, made.clone()));
    Ok(made)
}

/// `f` on a thread of its own with `stack` bytes of locked stack, zeroed when it is done, its
/// result no larger than [`Session::run`]'s:
/// for a call into a driver that needs more than [`STACK`]. On this thread, and the stack
/// under it zeroed after, where there are no threads. The thread is of the caller's session
/// but not of its pool.
pub fn on_thread<R: Send>(stack: usize, f: impl FnOnce() -> R + Send) -> std::io::Result<R> {
    const { assert!(size_of::<R>() <= size_of::<usize>()) };
    if !sys::THREADS {
        let r = f();
        burn();
        return Ok(r);
    }
    let shared = current();
    let tally = shared.as_ref().map(|s| s.tally.clone()).unwrap_or_default();
    let mut out: Option<std::thread::Result<R>> = None;
    {
        let slot = SendPtr(&raw mut out);
        let run: Box<dyn FnOnce() + Send + '_> = Box::new(move || {
            let slot = slot;
            CURRENT.with(|c| *c.borrow_mut() = shared);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            CURRENT.with(|c| c.borrow_mut().take());
            // SAFETY: `out` outlives the thread, which is joined below, and nothing else
            // touches it before then.
            unsafe { slot.0.write(Some(r)) };
        });
        // SAFETY: the thread is joined before anything `run` borrows goes away.
        let run: Box<dyn FnOnce() + Send + 'static> = unsafe { core::mem::transmute(run) };
        sys::Thread::spawn(stack, tally, run)?.join();
    }
    match out.expect("the thread wrote its result") {
        Ok(r) => Ok(r),
        Err(e) => std::panic::resume_unwind(e),
    }
}

/// A pointer one thread hands another, which writes it once.
struct SendPtr<T>(*mut T);
// SAFETY: see its one use, in `on_thread`.
unsafe impl<T: Send> Send for SendPtr<T> {}

/// Zero the 64 KB of stack under the caller's frame, where the calls it made kept theirs.
#[inline(never)]
pub fn burn() {
    let mut under = [core::mem::MaybeUninit::<u8>::uninit(); 64 << 10];
    // SAFETY: the array is this frame's own.
    unsafe { zero(under.as_mut_ptr().cast(), under.len()) };
    core::hint::black_box(&mut under);
    compiler_fence(Ordering::SeqCst);
}

/// Zero every live page of this module, the stacks of running sessions last, and never let
/// another be mapped: for a process that is about to end without unwinding, on a signal or
/// a panic that aborts. The threads that stand on those stacks fail in any way they like
/// after it, so the caller ends the process at once and keeps their faults from doing so
/// first. The calling thread's own stack is left.
pub fn wipe_all() {
    let live = live();
    let here = core::hint::black_box(&live) as *const _ as usize;
    for stacks in [false, true] {
        for &(at, len, stack) in live.iter() {
            if stack == stacks && !(at..at + len).contains(&here) {
                // SAFETY: a live region of `len` bytes. Whoever is using it races with
                // this, which is the point: the process ends next.
                unsafe { zero(at as *mut u8, len) };
            }
        }
    }
    compiler_fence(Ordering::SeqCst);
    // Held for good: nobody maps, frees or reuses a region from here on.
    core::mem::forget(live);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn an_array_grows_and_keeps_its_contents() {
        let mut v: Locked<u64> = Locked::new();
        assert!(v.is_empty() && v.is_locked());
        for i in 0..10_000u64 {
            v.push(i);
        }
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as u64));
        v.extend_from_slice(&[7; 5]);
        assert_eq!(&v[10_000..], [7; 5]);
        v.resize(3, 0);
        v.resize(5, 9);
        assert_eq!(&v[..], [0, 1, 2, 9, 9]);
        let (at, cap) = (v.ptr(), v.cap);
        v.wipe();
        assert!(v.is_empty() && v.ptr() == at && v.cap == cap);
        // SAFETY: test only; the wipe wrote every byte.
        let bytes = unsafe { core::slice::from_raw_parts(at.cast::<u8>(), cap * 8) };
        assert!(bytes.iter().all(|&b| b == 0));
        assert_eq!(format!("{v:?}"), "Locked { len: 0, .. }");
    }

    #[test]
    fn a_box_drops_its_value() {
        let shared = Arc::new(());
        let b = LockedBox::new((shared.clone(), 5u8));
        assert_eq!((Arc::strong_count(&shared), b.1), (2, 5));
        drop(b);
        assert_eq!(Arc::strong_count(&shared), 1);
    }

    /// The work of a session, nested joins and a second pool included, is on its threads,
    /// and a panic in it reaches the caller.
    #[test]
    fn a_session_runs_on_its_own_threads() {
        let s = Session::open(3, STACK, 1 << 16).unwrap();
        assert!(!on_locked_stack());
        let sum: usize = s.run(|| {
            assert!(on_locked_stack());
            assert_eq!(rayon::current_num_threads(), 3);
            let side = pool("side", 2).unwrap();
            assert!(Arc::ptr_eq(&side, &pool("side", 2).unwrap()));
            let other = side.install(|| (0..100u64).into_par_iter().sum::<u64>());
            let ours = (0..10_000u64).into_par_iter().map(|i| {
                assert!(on_locked_stack());
                i
            });
            (other + ours.sum::<u64>()) as usize
        });
        assert_eq!(sum, 4950 + 49_995_000);
        if sys::THREADS {
            assert_eq!(s.run(|| on_thread(4 << 20, || 5).unwrap()), 5);
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                s.run(|| panic!("in the session"))
            }));
            assert!(caught.is_err());
        }
        let report = s.report();
        assert!(report.locked >= 3 * STACK || !report.complete());
    }
}
