//! `VirtualAlloc` and `VirtualLock`. A thread cannot be given a stack here, so it locks the
//! one it has once every page of it is committed, and zeroes what it used of it last.

use core::ffi::c_void;
use core::ptr::NonNull;
use std::io;
use std::sync::Arc;

use super::{burn, Tally};

pub const THREADS: bool = true;

#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(at: *mut c_void, len: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(at: *mut c_void, len: usize, kind: u32) -> i32;
    fn VirtualLock(at: *mut c_void, len: usize) -> i32;
    fn VirtualUnlock(at: *mut c_void, len: usize) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn GetProcessWorkingSetSize(process: *mut c_void, min: *mut usize, max: *mut usize) -> i32;
    fn SetProcessWorkingSetSize(process: *mut c_void, min: usize, max: usize) -> i32;
    fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
}

const COMMIT_RESERVE: u32 = 0x3000;
const RELEASE: u32 = 0x8000;
const READWRITE: u32 = 4;

pub fn page() -> usize {
    4096
}

pub fn map(len: usize, _stack: bool) -> io::Result<NonNull<u8>> {
    // SAFETY: a new allocation, zeroed by the system.
    let at = unsafe { VirtualAlloc(core::ptr::null_mut(), len, COMMIT_RESERVE, READWRITE) };
    NonNull::new(at.cast()).ok_or_else(io::Error::last_os_error)
}

/// # Safety
/// `at` came from [`map`] with these arguments and is not used after.
pub unsafe fn unmap(at: *mut u8, len: usize, _stack: bool, locked: bool) {
    // SAFETY: the caller's.
    unsafe {
        if locked {
            VirtualUnlock(at.cast(), len);
        }
        VirtualFree(at.cast(), 0, RELEASE);
    }
}

/// `VirtualLock`, the process's working set raised first when it has no room: a process
/// may lock a little less than its minimum, which is 200 KB until it asks for more.
///
/// # Safety
/// `at..at + len` is mapped.
pub unsafe fn lock(at: *mut u8, len: usize) -> io::Result<()> {
    static RAISING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // SAFETY: the caller's range; the out parameters are locals.
    unsafe {
        if VirtualLock(at.cast(), len) != 0 {
            return Ok(());
        }
        let _one = RAISING.lock().unwrap_or_else(|p| p.into_inner());
        let (mut min, mut max) = (0, 0);
        let more = len + (1 << 20);
        if GetProcessWorkingSetSize(GetCurrentProcess(), &mut min, &mut max) != 0 {
            SetProcessWorkingSetSize(GetCurrentProcess(), min + more, max + more);
        }
        match VirtualLock(at.cast(), len) {
            0 => Err(io::Error::last_os_error()),
            _ => Ok(()),
        }
    }
}

/// Bytes this process may lock: the working set grows with what is asked, so `None`.
pub fn lock_limit() -> Option<u64> {
    None
}

/// Whether memory may be written to disk: the page file is on unless someone removed it.
pub fn swap_present() -> bool {
    true
}

pub struct Thread(std::thread::JoinHandle<()>);

/// Commit every page of this thread's stack but the last few, which are the guard's, and
/// lock them.
#[inline(never)]
fn lock_stack() -> (usize, io::Result<()>) {
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: the out parameters are locals. The pages from the stack pointer down are
    // touched in order, each the guard page's turn, and stop short of the reserve's end.
    unsafe {
        GetCurrentThreadStackLimits(&mut low, &mut high);
        let low = low + 16 * page();
        let here = (&raw const low as usize) / page() * page();
        let mut at = here;
        while at > low {
            at -= page();
            core::ptr::read_volatile(at as *const u8);
        }
        (high - low, lock(low as *mut u8, high - low))
    }
}

impl Thread {
    pub fn spawn(
        stack: usize,
        tally: Arc<Tally>,
        main: Box<dyn FnOnce() + Send>,
    ) -> io::Result<Self> {
        let (sent, locked) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .stack_size(stack + 16 * page())
            .spawn(move || {
                let (len, lock) = lock_stack();
                tally.add(len, &lock);
                let _ = sent.send(());
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(main));
                burn();
            })?;
        let _ = locked.recv();
        Ok(Thread(thread))
    }

    pub fn join(self) {
        let _ = self.0.join();
    }
}
