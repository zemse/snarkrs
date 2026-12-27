//! `mmap` and `mlock`, and threads on stacks of ours through `pthread_attr_setstack`, which
//! std's builder has no way to ask for.

use core::ptr::NonNull;
use std::io;
use std::sync::Arc;

use super::{Region, Tally};

pub const THREADS: bool = true;

pub fn page() -> usize {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: no pointers.
    *PAGE.get_or_init(|| unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize)
}

/// Bytes unmapped below a stack.
fn guard(stack: bool) -> usize {
    if stack {
        page()
    } else {
        0
    }
}

pub fn map(len: usize, stack: bool) -> io::Result<NonNull<u8>> {
    let guard = guard(stack);
    // SAFETY: a new anonymous mapping, its first page then closed if it is a stack's guard.
    unsafe {
        let at = libc::mmap(
            core::ptr::null_mut(),
            guard + len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        if at == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        if guard > 0 && libc::mprotect(at, guard, libc::PROT_NONE) != 0 {
            let e = io::Error::last_os_error();
            libc::munmap(at, guard + len);
            return Err(e);
        }
        let at = at.cast::<u8>().add(guard);
        // Neither is what the lock is for, and an old kernel may know neither: a refusal is
        // left at that.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            libc::madvise(at.cast(), len, libc::MADV_DONTDUMP);
            libc::madvise(at.cast(), len, libc::MADV_WIPEONFORK);
        }
        #[cfg(target_vendor = "apple")]
        {
            extern "C" {
                fn minherit(
                    addr: *mut libc::c_void,
                    len: libc::size_t,
                    inherit: libc::c_int,
                ) -> libc::c_int;
            }
            const VM_INHERIT_NONE: libc::c_int = 2;
            minherit(at.cast(), len, VM_INHERIT_NONE);
        }
        Ok(NonNull::new_unchecked(at))
    }
}

/// # Safety
/// `at` came from [`map`] with these arguments and is not used after.
pub unsafe fn unmap(at: *mut u8, len: usize, stack: bool, locked: bool) {
    let guard = guard(stack);
    // SAFETY: the caller's.
    unsafe {
        if locked {
            libc::munlock(at.cast(), len);
        }
        libc::munmap(at.sub(guard).cast(), guard + len);
    }
}

/// # Safety
/// `at..at + len` is mapped.
pub unsafe fn lock(at: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: the caller's; locking changes no contents.
    match unsafe { libc::mlock(at.cast(), len) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// Bytes this process may lock, `None` for no limit.
pub fn lock_limit() -> Option<u64> {
    let mut l = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `l` is a valid `rlimit` to write.
    let ok = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut l) } == 0;
    #[allow(clippy::unnecessary_cast)]
    (ok && l.rlim_cur != libc::RLIM_INFINITY).then_some(l.rlim_cur as u64)
}

/// Whether the machine may write memory to disk. Linux lists its swap areas; macOS makes
/// its swap files as it needs them, so there it is whether it may. Yes where it is unknown.
pub fn swap_present() -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        std::fs::read_to_string("/proc/swaps").map_or(true, |s| s.lines().count() > 1)
    }
    #[cfg(target_vendor = "apple")]
    {
        let mut on: libc::c_int = 1;
        let mut len = size_of::<libc::c_int>();
        // SAFETY: the name is NUL terminated and `on` has room for the `len` bytes asked.
        let ok = unsafe {
            libc::sysctlbyname(
                c"vm.swap_enabled".as_ptr(),
                (&raw mut on).cast(),
                &mut len,
                core::ptr::null_mut(),
                0,
            )
        } == 0;
        !ok || on != 0
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        true
    }
}

/// A thread on a [`Region`].
pub struct Thread {
    id: libc::pthread_t,
    stack: Region,
}

// SAFETY: a `pthread_t` may be joined from any thread.
unsafe impl Send for Thread {}

type Main = Box<dyn FnOnce() + Send>;

// POSIX, and missing from `libc` on Apple.
extern "C" {
    fn pthread_attr_setstack(
        attr: *mut libc::pthread_attr_t,
        at: *mut libc::c_void,
        len: libc::size_t,
    ) -> libc::c_int;
}

extern "C" fn start(main: *mut libc::c_void) -> *mut libc::c_void {
    // SAFETY: the box `spawn` leaked, taken once.
    let main = unsafe { Box::from_raw(main.cast::<Main>()) };
    // An unwind out of an `extern "C"` function aborts; the callers' closures catch theirs.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(*main));
    core::ptr::null_mut()
}

impl Thread {
    pub fn spawn(stack: usize, tally: Arc<Tally>, main: Main) -> io::Result<Self> {
        let stack = Region::new(stack, true, Some(tally))?;
        let main = Box::into_raw(Box::new(main));
        let check = |e: libc::c_int| match e {
            0 => Ok(()),
            e => Err(io::Error::from_raw_os_error(e)),
        };
        // SAFETY: the attributes are initialised before use and destroyed once; the stack
        // is whole pages the thread owns until it is joined; `main` is taken by `start`, or
        // here when there is no thread.
        unsafe {
            let mut attr: libc::pthread_attr_t = core::mem::zeroed();
            let mut id: libc::pthread_t = core::mem::zeroed();
            let made = check(libc::pthread_attr_init(&mut attr)).and_then(|()| {
                let made = check(pthread_attr_setstack(
                    &mut attr,
                    stack.at.as_ptr().cast(),
                    stack.len,
                ))
                .and_then(|()| check(libc::pthread_create(&mut id, &attr, start, main.cast())));
                libc::pthread_attr_destroy(&mut attr);
                made
            });
            if let Err(e) = made {
                drop(Box::from_raw(main));
                return Err(e);
            }
            Ok(Thread { id, stack })
        }
    }

    /// Wait for the thread, then zero and free its stack.
    pub fn join(self) {
        // SAFETY: joined once, since this takes the value.
        unsafe { libc::pthread_join(self.id, core::ptr::null_mut()) };
        drop(self.stack);
    }
}
