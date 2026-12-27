//! No locks and no threads: pages from the allocator, which are zeroed and nothing more.

use core::ptr::NonNull;
use std::io;
use std::sync::Arc;

use super::Tally;

pub const THREADS: bool = false;

pub fn page() -> usize {
    4096
}

fn layout(len: usize) -> std::alloc::Layout {
    std::alloc::Layout::from_size_align(len, page()).expect("whole pages")
}

pub fn map(len: usize, _stack: bool) -> io::Result<NonNull<u8>> {
    // SAFETY: a region is never empty.
    let at = unsafe { std::alloc::alloc_zeroed(layout(len)) };
    NonNull::new(at).ok_or_else(|| io::ErrorKind::OutOfMemory.into())
}

/// # Safety
/// `at` came from [`map`] with these arguments and is not used after.
pub unsafe fn unmap(at: *mut u8, len: usize, _stack: bool, _locked: bool) {
    // SAFETY: the caller's.
    unsafe { std::alloc::dealloc(at, layout(len)) };
}

/// # Safety
/// None: nothing is touched.
pub unsafe fn lock(_at: *mut u8, _len: usize) -> io::Result<()> {
    Err(io::Error::other("this platform cannot lock memory"))
}

/// Bytes this process may lock.
pub fn lock_limit() -> Option<u64> {
    Some(0)
}

/// Whether memory may be written to disk: unknown here, so yes.
pub fn swap_present() -> bool {
    true
}

pub struct Thread;

impl Thread {
    pub fn spawn(_: usize, _: Arc<Tally>, _: Box<dyn FnOnce() + Send>) -> io::Result<Self> {
        Err(io::ErrorKind::Unsupported.into())
    }
    pub fn join(self) {}
}
