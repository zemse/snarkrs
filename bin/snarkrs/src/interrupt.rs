//! A contribution that is interrupted: Ctrl-C, a TERM or HUP signal, or a panic, none of
//! which runs a destructor here. Its secrets are zeroed, its unfinished output removed and
//! the terminal's echo put back before the process ends.
//!
//! A signal handler may do almost nothing, so ours writes the signal's number down a pipe and
//! a thread that waits at the other end does the work.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(crate) use sys::Quiet;

/// The longest the secrets wait on a terminal or a disk to be zeroed.
const PATIENCE: Duration = Duration::from_secs(1);

/// Whether the process is this command line's, and not a host's that runs it.
static OURS: AtomicBool = AtomicBool::new(false);

/// The process is the command line ([`crate::run`]).
pub(crate) fn ours() {
    OURS.store(true, Ordering::Relaxed);
}

/// Watch for an interruption from here on, where the process is ours: a host's signals are
/// its own.
pub(crate) fn watch_if_ours() {
    if OURS.load(Ordering::Relaxed) {
        sys::watch();
    }
}

/// Everything that must not outlive the process. The secrets go last, since a thread whose
/// stack is zeroed may hold a lock the rest needs, and the rest has [`PATIENCE`] on a thread
/// of its own: a terminal nobody reads blocks whoever writes to it.
fn clean() {
    let (done, tidied) = std::sync::mpsc::channel();
    let tidy = move || {
        sys::restore();
        snarkrs_formats::stage::abandon();
        crate::log::clear();
        let _ = done.send(());
    };
    if std::thread::Builder::new().spawn(tidy).is_ok() {
        let _ = tidied.recv_timeout(PATIENCE);
    }
    snarkrs_field::secmem::wipe_all();
}

/// Run `end` in [`PATIENCE`], should what the caller does next, print a panic, block.
fn end_soon(end: fn()) {
    let _ = std::thread::Builder::new().spawn(move || {
        std::thread::sleep(PATIENCE);
        end();
    });
}

#[cfg(unix)]
mod sys {
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::{Mutex, Once};

    use libc::c_int;

    /// The pipe's end the handler writes to.
    static TO: AtomicI32 = AtomicI32::new(-1);

    /// The signals that end a contribution, unless whoever started us has them ignored, as
    /// `nohup` does with HUP.
    const ENDS: [c_int; 4] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT];

    /// What a thread dies of when its stack is zeroed under it.
    const FAULTS: [c_int; 6] = [
        libc::SIGSEGV,
        libc::SIGBUS,
        libc::SIGILL,
        libc::SIGTRAP,
        libc::SIGFPE,
        libc::SIGABRT,
    ];

    extern "C" fn tell(signal: c_int) {
        let byte = signal as u8;
        // SAFETY: `write` may be called here, on a byte of this frame. `errno` is this
        // thread's, put back for the code the signal came between.
        unsafe {
            let errno = errno();
            let saved = *errno;
            libc::write(TO.load(Ordering::Relaxed), (&raw const byte).cast(), 1);
            *errno = saved;
        }
    }

    fn errno() -> *mut c_int {
        // SAFETY: no arguments, and it answers for this thread.
        unsafe {
            #[cfg(target_vendor = "apple")]
            {
                libc::__error()
            }
            #[cfg(not(target_vendor = "apple"))]
            {
                libc::__errno_location()
            }
        }
    }

    /// Wait for the end, which another thread is bringing about.
    extern "C" fn park(_: c_int) {
        loop {
            // SAFETY: no arguments, and it may be called here.
            unsafe { libc::pause() };
        }
    }

    fn handle(signal: c_int, handler: extern "C" fn(c_int), unless_ignored: bool) {
        // SAFETY: both structures are plain data the calls fill or read, and the handlers
        // call nothing but what a handler may.
        unsafe {
            let mut old: libc::sigaction = core::mem::zeroed();
            libc::sigaction(signal, core::ptr::null(), &mut old);
            if unless_ignored && old.sa_sigaction == libc::SIG_IGN {
                return;
            }
            let mut new: libc::sigaction = core::mem::zeroed();
            new.sa_sigaction = handler as *const () as usize;
            new.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut new.sa_mask);
            libc::sigaction(signal, &new, core::ptr::null_mut());
        }
    }

    /// End now. The status is the shell's for a process a signal ended.
    fn end(signal: c_int) -> ! {
        for fault in FAULTS {
            handle(fault, park, false);
        }
        super::clean();
        // SAFETY: ends the process without running anything of ours.
        unsafe { libc::_exit(128 + signal) }
    }

    pub(super) fn watch() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let mut ends = [0; 2];
            // SAFETY: room for the two descriptors.
            if unsafe { libc::pipe(ends.as_mut_ptr()) } != 0 {
                return;
            }
            for fd in ends {
                // SAFETY: descriptors this function just opened, kept to this process.
                unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
            }
            TO.store(ends[1], Ordering::Relaxed);
            let waiting = std::thread::Builder::new()
                .name("interrupt".into())
                .spawn(move || {
                    let mut byte = 0u8;
                    // SAFETY: one byte into a local.
                    while unsafe { libc::read(ends[0], (&raw mut byte).cast(), 1) } != 1 {}
                    end(c_int::from(byte));
                });
            // Without the thread a signal does what it did.
            if waiting.is_err() {
                return;
            }
            for signal in ENDS {
                handle(signal, tell, true);
            }
            let printed = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                // A panic aborts in the shipped build, without a destructor run.
                if cfg!(panic = "abort") {
                    super::end_soon(|| end(libc::SIGABRT));
                }
                restore();
                printed(info);
                if cfg!(panic = "abort") {
                    end(libc::SIGABRT);
                }
            }));
        });
    }

    /// The terminal as it was before [`Quiet`].
    static WAS: Mutex<Option<libc::termios>> = Mutex::new(None);

    /// Standard input's terminal without echo, but for the line's end, until this drops.
    pub(crate) struct Quiet(());

    impl Quiet {
        /// `None` when standard input is no terminal, or one that will not change.
        pub(crate) fn new() -> Option<Self> {
            // SAFETY: `t` is plain data the first call fills and the second reads.
            unsafe {
                let mut t: libc::termios = core::mem::zeroed();
                if libc::tcgetattr(0, &mut t) != 0 {
                    return None;
                }
                *WAS.lock().unwrap_or_else(|p| p.into_inner()) = Some(t);
                t.c_lflag &= !libc::ECHO;
                t.c_lflag |= libc::ECHONL;
                // At once: to drain waits for whoever reads the terminal.
                if libc::tcsetattr(0, libc::TCSANOW, &t) != 0 {
                    WAS.lock().unwrap_or_else(|p| p.into_inner()).take();
                    return None;
                }
            }
            Some(Quiet(()))
        }
    }

    impl Drop for Quiet {
        fn drop(&mut self) {
            restore();
        }
    }

    pub(super) fn restore() {
        let was = WAS.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(t) = was {
            // SAFETY: what `tcgetattr` answered for the same descriptor.
            unsafe { libc::tcsetattr(0, libc::TCSANOW, &t) };
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Once;

    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, add: i32) -> i32;
        fn GetStdHandle(which: u32) -> *mut core::ffi::c_void;
        fn GetConsoleMode(console: *mut core::ffi::c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(console: *mut core::ffi::c_void, mode: u32) -> i32;
        fn TerminateProcess(process: *mut core::ffi::c_void, status: u32) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }

    const INPUT: u32 = -10i32 as u32;
    const ECHO: u32 = 4;
    /// No mode a console has: nothing to put back.
    const NONE: u32 = u32::MAX;

    static WAS: AtomicU32 = AtomicU32::new(NONE);

    /// The system runs this on a thread of its own.
    extern "system" fn end(_: u32) -> i32 {
        super::clean();
        // SAFETY: this process, which ends here.
        unsafe { TerminateProcess(GetCurrentProcess(), 130) };
        1
    }

    pub(super) fn watch() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            // SAFETY: a function that lives as long as the process.
            unsafe { SetConsoleCtrlHandler(end, 1) };
            let printed = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                if cfg!(panic = "abort") {
                    super::end_soon(|| {
                        end(0);
                    });
                }
                restore();
                printed(info);
                if cfg!(panic = "abort") {
                    super::clean();
                }
            }));
        });
    }

    /// The console's input without echo until this drops.
    pub(crate) struct Quiet(());

    impl Quiet {
        /// `None` when standard input is no console.
        pub(crate) fn new() -> Option<Self> {
            // SAFETY: the standard handle, and a mode in a local.
            unsafe {
                let (console, mut mode) = (GetStdHandle(INPUT), 0);
                if GetConsoleMode(console, &mut mode) == 0 {
                    return None;
                }
                WAS.store(mode, Ordering::Relaxed);
                SetConsoleMode(console, mode & !ECHO);
            }
            Some(Quiet(()))
        }
    }

    impl Drop for Quiet {
        fn drop(&mut self) {
            restore();
        }
    }

    pub(super) fn restore() {
        let was = WAS.swap(NONE, Ordering::Relaxed);
        if was != NONE {
            // SAFETY: the mode the same handle had.
            unsafe { SetConsoleMode(GetStdHandle(INPUT), was) };
        }
    }
}
