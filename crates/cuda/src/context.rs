//! Device handle and runtime kernel compilation.
//!
//! Mirrors `snarkrs-metal`'s use of `newLibraryWithSource`: the kernel sources are `include_str!`
//! into the binary and compiled by NVRTC for the GPU that is actually present. The
//! alternative, compiling `.cu` files with `nvcc` in a `build.rs`, would mean the build host
//! needs a CUDA toolkit and the resulting binary carries a fixed set of architectures. This
//! way `cargo build --features cuda` works on a laptop with no CUDA at all, and the binary
//! runs on whatever card it finds.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use cudarc::driver::sys::{self, CUctx_flags, CUresult};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError,
};
use snarkrs_groth16::{FaultKind, ProveError};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CudaError {
    #[error("no CUDA device: {0}")]
    NoDevice(String),
    #[error("CUDA driver error: {0}")]
    Driver(#[from] cudarc::driver::DriverError),
    #[error("NVRTC failed to compile {unit}: {log}")]
    Compile { unit: &'static str, log: String },
    #[error("unsupported compute capability {0}.{1}; this backend needs at least 7.0 (Volta)")]
    UnsupportedArch(i32, i32),
    #[error("{0}")]
    Other(String),
}

impl From<CudaError> for ProveError {
    fn from(e: CudaError) -> Self {
        let reason = e.to_string();
        match e {
            CudaError::Driver(d) => fault(reason, d),
            _ => bad(reason),
        }
    }
}

/// The name every error from this crate reports, and the spelling `--backend cuda` uses.
pub(crate) const BACKEND: &str = "cuda";

/// A [`ProveError::Backend`] from this crate.
pub(crate) fn bad(reason: impl Into<String>) -> ProveError {
    ProveError::Backend {
        backend: BACKEND,
        reason: reason.into(),
    }
}

/// Wraps a driver failure with the operation that produced it. The driver's own message is
/// `CUDA_ERROR_ILLEGAL_ADDRESS` and nothing else, so without the `what` there is no way to
/// tell which launch died. [`ProveError::Device`] or `Backend` by the code, per
/// [`is_device_fault`].
pub(crate) fn drv(what: &str, e: DriverError) -> ProveError {
    fault(format!("{what}: {e}"), e)
}

/// Uploads `data`, padding an empty slice to one word, and waits.
///
/// Two things to know. `cuMemAlloc` of zero bytes is documented to fail with
/// `CUDA_ERROR_INVALID_VALUE`, and real inputs reach here empty: `l_query` is empty for a
/// circuit whose every signal is public, a CSR matrix can be all zero, and a size-1 domain
/// has no twiddles. No kernel reads the padding word, because every loop that could is
/// bounded by a length that is itself zero. And the copy is issued from pageable host
/// memory, which `cudarc` does not synchronize after (`SyncOnDrop::Sync(None)` for a plain
/// slice), so the wait has to happen before the caller's source `Vec` is dropped at the end
/// of its statement. Making it asynchronous means staging through page-locked memory, which
/// is what `stages::CudaStages` does for the witness.
pub(crate) fn upload_words(
    stream: &Arc<CudaStream>,
    data: &[u32],
) -> Result<CudaSlice<u32>, ProveError> {
    let src: &[u32] = if data.is_empty() { &[0u32] } else { data };
    let buf = stream
        .clone_htod(src)
        .map_err(|e| drv("upload to device", e))?;
    stream
        .synchronize()
        .map_err(|e| drv("synchronize upload", e))?;
    Ok(buf)
}

/// Device to host, then wait. The wait is not optional: `cudarc` issues the copy into a
/// plain `Vec` asynchronously and does not synchronize afterwards, so reading the `Vec`
/// without this returns whatever was in the uninitialised allocation. `what` names the
/// buffer in the error.
pub(crate) fn download(
    stream: &Arc<CudaStream>,
    buf: &CudaSlice<u32>,
    what: &str,
) -> Result<Vec<u32>, ProveError> {
    let v = stream
        .clone_dtoh(buf)
        .map_err(|e| drv(&format!("download {what}"), e))?;
    stream
        .synchronize()
        .map_err(|e| drv(&format!("synchronize {what} readback"), e))?;
    Ok(v)
}

/// Event-pair elapsed time in microseconds. `elapsed_ms` is GPU measured with about half a
/// microsecond of resolution, so rounding to whole microseconds loses nothing real.
pub(crate) fn elapsed_us(start: &CudaEvent, end: &CudaEvent) -> Result<u64, ProveError> {
    let ms = start
        .elapsed_ms(end)
        .map_err(|e| drv("read event elapsed time", e))?;
    Ok((f64::from(ms) * 1000.0).round().max(0.0) as u64)
}

/// A driver failure as a [`ProveError`]: [`ProveError::Device`] when [`is_device_fault`]
/// says the device failed, [`ProveError::Backend`] when this crate misused the driver. A
/// sticky code is [`FaultKind::Sticky`] and its reason also says the context is gone,
/// because nothing here rebuilds it.
pub(crate) fn fault(reason: String, e: DriverError) -> ProveError {
    if is_device_fault(e.0) {
        if is_sticky(e.0) {
            ProveError::device(BACKEND, FaultKind::Sticky, format!("{reason}; {STICKY}"))
        } else {
            ProveError::device(BACKEND, FaultKind::Other, reason)
        }
    } else {
        bad(reason)
    }
}

/// Whether `code` says the device failed, rather than that this crate passed the driver
/// something it rejects every time. The quotes are from the driver API's `CUresult` docs.
///
/// Every kernel exception is here, although a bug in a kernel raises the same codes: a
/// hardware fault surfaces as one too (`LAUNCH_FAILED`'s "less common cases can be system
/// specific"), and nothing on the host tells the two apart. A kernel bug then costs one
/// failed retry and a CPU proof, as a kernel bug that yields a wrong proof already does
/// through the self-verify.
///
/// The codes the docs call sticky ("leaves the process in an inconsistent state and any
/// further CUDA work will return the same error") poison the context for the life of the
/// process, so a retry on the same circuit fails at its first driver call and the proof goes
/// to the CPU.
pub(crate) fn is_device_fault(code: CUresult) -> bool {
    use CUresult::*;
    matches!(
        code,
        // "unable to allocate enough memory": another process holding the card's memory,
        // or a key too big for it, which the CPU proves either way. Not sticky.
        CUDA_ERROR_OUT_OF_MEMORY
            // "unavailable at the current time": an exclusive-process card in use.
            | CUDA_ERROR_DEVICE_UNAVAILABLE
            // Hardware: "uncorrectable ECC error", "uncorrectable NVLink error", and an
            // error the GPU's error containment caught. Only the last is sticky.
            | CUDA_ERROR_ECC_UNCORRECTABLE
            | CUDA_ERROR_NVLINK_UNCORRECTABLE
            | CUDA_ERROR_CONTAINED
            // The display watchdog killed a kernel, the twin of the interactivity kill
            // snarkrs-metal's cb.rs retries. Sticky.
            | CUDA_ERROR_LAUNCH_TIMEOUT
            // Kernel exceptions, all sticky. The kernels carry no device assert, so
            // `ASSERT` cannot come from this crate's code.
            | CUDA_ERROR_ILLEGAL_ADDRESS
            | CUDA_ERROR_ASSERT
            | CUDA_ERROR_HARDWARE_STACK_ERROR
            | CUDA_ERROR_ILLEGAL_INSTRUCTION
            | CUDA_ERROR_MISALIGNED_ADDRESS
            | CUDA_ERROR_INVALID_ADDRESS_SPACE
            | CUDA_ERROR_INVALID_PC
            | CUDA_ERROR_LAUNCH_FAILED
            // Daemons: "the system is not yet ready to start any CUDA work", and every MPS
            // failure, which is the MPS server's state and not this process's.
            | CUDA_ERROR_SYSTEM_NOT_READY
            | CUDA_ERROR_MPS_CONNECTION_FAILED
            | CUDA_ERROR_MPS_RPC_FAILURE
            | CUDA_ERROR_MPS_SERVER_NOT_READY
            | CUDA_ERROR_MPS_MAX_CLIENTS_REACHED
            | CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED
            | CUDA_ERROR_MPS_CLIENT_TERMINATED
            // "the wait operation has timed out", and an external device's async error.
            | CUDA_ERROR_TIMEOUT
            | CUDA_ERROR_EXTERNAL_DEVICE
            // "an unknown internal error": the driver's own state, not this call's.
            | CUDA_ERROR_UNKNOWN
    )
}

/// What a sticky fault's error adds to its reason.
const STICKY: &str = "the CUDA context is unusable for the rest of this process, and a new \
                      CUDA backend in it fails the same way: prove on another backend or in \
                      a new process";

/// Whether `code` is one the driver docs say poisons the context: "leaves the process in an
/// inconsistent state and any further CUDA work will return the same error", or, for a
/// device assert, "the context cannot be used anymore". This crate neither rebuilds the
/// context nor retries the call, and its error says so.
fn is_sticky(code: CUresult) -> bool {
    use CUresult::*;
    matches!(
        code,
        CUDA_ERROR_CONTAINED
            | CUDA_ERROR_LAUNCH_TIMEOUT
            | CUDA_ERROR_ILLEGAL_ADDRESS
            | CUDA_ERROR_ASSERT
            | CUDA_ERROR_HARDWARE_STACK_ERROR
            | CUDA_ERROR_ILLEGAL_INSTRUCTION
            | CUDA_ERROR_MISALIGNED_ADDRESS
            | CUDA_ERROR_INVALID_ADDRESS_SPACE
            | CUDA_ERROR_INVALID_PC
            | CUDA_ERROR_LAUNCH_FAILED
    )
}

/// An open CUDA context plus its default stream.
pub struct Cuda {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    arch: &'static str,
    name: String,
    cc: (i32, i32),
    sm_count: i32,
    /// Held from reading the free device memory to allocating against it; see
    /// [`Self::plan_memory`]. Shared with every object built on this context.
    memory: Arc<Mutex<()>>,
}

impl Cuda {
    /// Opens a context on `ordinal`, or says why it could not.
    ///
    /// The one reason this can fail without the driver having said so is a missing
    /// `libcuda`, which `cudarc` reports by panicking; see `libcuda_loadable`. Once that
    /// has answered, everything here has a real driver behind it and a real error channel.
    pub fn new(ordinal: usize) -> Result<Self, CudaError> {
        Self::open(ordinal, false)
    }

    /// [`Self::new`] on a stream of its own rather than the context's default one, for a
    /// process where something else already uses the device.
    ///
    /// `CudaContext::new` retains the device's primary context, which the CUDA runtime in
    /// the same process shares, and its default stream is the legacy one that every
    /// blocking stream in that context waits on and is waited on by. Another tenant's work
    /// and this backend's would then serialize against each other. A non-blocking stream
    /// orders only what is issued on it, which is all the ordering this crate relies on.
    /// Event tracking is turned off before anything is allocated: it exists to order one
    /// buffer's uses across streams, and here every use is on the one stream.
    pub fn new_private(ordinal: usize) -> Result<Self, CudaError> {
        Self::open(ordinal, true)
    }

    fn open(ordinal: usize, private: bool) -> Result<Self, CudaError> {
        let t_open = std::time::Instant::now();
        libcuda_loadable()?;
        let ctx = CudaContext::new(ordinal).map_err(|e| CudaError::NoDevice(e.to_string()))?;
        if let Some(flags) = sync_flags(std::env::var("G16_CUDA_SYNC").ok().as_deref())? {
            ctx.set_flags(flags)?;
        }
        let stream = if private {
            // SAFETY: nothing has been allocated on this context handle yet, and every
            // allocation and launch made through it goes to the one stream below, so no
            // buffer is ever used from two streams for tracking to order.
            unsafe { ctx.disable_event_tracking() };
            ctx.new_stream()?
        } else {
            // Not on a private stream: the pool is the device's, one a process, and there
            // it is the other tenant's too. A hint, so a driver that refuses it is not an
            // error.
            let _ = keep_pool(&ctx);
            ctx.default_stream()
        };
        let cc = ctx.compute_capability()?;
        let arch = arch_flag(cc)?;
        let name = ctx.name()?;
        let sm_count = ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?;
        // Context creation is a fixed per-process cost the FFT numbers say is worth
        // knowing: on a box without nvidia-persistenced it includes bringing the whole
        // GPU up, which is seconds, not milliseconds.
        if time_enabled() {
            eprintln!(
                "snarkrs-cuda time: open context {:.1} ms ({name}, cc {}.{})",
                t_open.elapsed().as_secs_f64() * 1e3,
                cc.0,
                cc.1
            );
        }
        trace_memory(&ctx, &stream, "after context open")?;
        Ok(Self {
            ctx,
            stream,
            arch,
            name,
            cc,
            sm_count,
            memory: Arc::new(Mutex::new(())),
        })
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// The lock every allocation planned against the free device memory holds, from the
    /// query until its buffers are allocated (an MSM batch: until they are freed), so two
    /// proofs on this context, or a proof and a prepare, never plan against the same free
    /// bytes. Each object built here keeps a clone.
    pub(crate) fn plan_memory(&self) -> Arc<Mutex<()>> {
        self.memory.clone()
    }

    pub fn compute_capability(&self) -> (i32, i32) {
        self.cc
    }

    /// Streaming multiprocessor count. The CUDA analogue of the Metal backend's core
    /// count, and the number a dispatch has to fill before the card is busy at all.
    pub fn sm_count(&self) -> i32 {
        self.sm_count
    }

    /// Compile one translation unit and load it, going through the on-disk PTX cache.
    ///
    /// `--use_fast_math` is deliberately NOT passed. There is not a single floating point
    /// operation in any of these kernels, so it could only change integer codegen for the
    /// worse, and a flag that relaxes numerical guarantees has no business anywhere near
    /// a proof system.
    ///
    /// # Why there is a cache at all, with the numbers
    ///
    /// Getting the MSM kernels onto a T4 for the first time costs roughly **270 to 300
    /// seconds**. It is worth being precise about where that goes, because the obvious
    /// summary is wrong in both directions.
    ///
    /// There are two expensive stages, not one:
    ///
    /// | stage | cold | warm |
    /// |---|---:|---:|
    /// | NVRTC, source to PTX | 113.6 s | 0.18 s |
    /// | driver JIT, PTX to SASS, inside `cuModuleLoad` | about 175 s | 0.12 s |
    ///
    /// Both figures were measured on the same T4, and the NVRTC one is corroborated
    /// offline: `nvcc -arch=compute_75 -ptx` on the identical source takes 108 s and emits
    /// byte-identical PTX. The stages unit, for contrast, is 1.3 s.
    ///
    /// **`~/.nv/ComputeCache` caches both stages, not just the JIT.** Deleting it and
    /// recompiling reproduces the 113.6 s NVRTC figure; the next run is 0.18 s. That is the
    /// single most important fact here, and it is why a cold-start number for any CUDA
    /// prover taken on a machine that has run it before is measuring a cache hit. On a
    /// fresh CI runner with no persistent `$HOME`, every run is cold.
    ///
    /// **So what does this cache buy, honestly.** It covers the NVRTC stage only. With
    /// `~/.nv` warm it saves nothing measurable: 0.30 s either way, verified by running
    /// with `G16_CUDA_NO_CACHE=1`. With `~/.nv` cold it removes 113 s of the 283 and leaves
    /// the 175 s of driver JIT on the table. That half is cacheable too and this does not do
    /// it: `cuLinkCreate_v2` / `cuLinkAddData_v2(CU_JIT_INPUT_PTX)` / `cuLinkComplete`
    /// hand back the assembled cubin in host memory, and `Ptx::from_binary` plus
    /// `load_module` already take one. Tried and not shipped (OPT-24): cold -180 ms, but
    /// warm proofs +3-4% from a different register allocation. Even a warm `~/.nv` hit is
    /// not free: loading costs about 3.8 ms per MB of PTX, 110 ms for the variable MSM unit.
    ///
    /// So this is a real but partial win, and it is the reason to keep it rather than a
    /// reason to have built it: the driver's cache is a fixed-size LRU shared by every CUDA
    /// process on the machine (`CUDA_CACHE_MAXSIZE`, one gigabyte by default), a 30 MB entry
    /// in it is evictable by unrelated work, and an entry that survives here is one that
    /// cannot be evicted by someone else's job.
    ///
    /// Two ways to shrink the generated code were measured and neither is worth taking:
    ///
    /// * Removing every `#pragma unroll` changes nothing: 109.7 s against 108.0 s.
    /// * Demoting `__forceinline__` to `__inline__` cuts NVRTC to 25.7 s and the PTX from
    ///   787,873 lines to 235,000, and is a **trap**. The smaller PTX leaves 4 functions out
    ///   of line with 350 call sites, and the driver JIT then takes **29.6 s** on a warm
    ///   `~/.nv` where the fully inlined version takes **120 ms**. Inlined PTX is
    ///   straight-line code the JIT merely assembles; PTX with calls makes it redo the
    ///   interprocedural work. Total cost is worse and the generated code is worse, so
    ///   `__forceinline__` stays.
    ///
    /// A cache miss is never an error. A corrupt, truncated or unreadable entry falls
    /// through to a real compile, and a cache directory that cannot be written is ignored.
    /// So does one another user could have written: whoever can put PTX in the directory
    /// runs device code over this process's buffers, the key split of a contribution among
    /// them, so the directory must be this user's and writable by nobody else, and an
    /// entry a regular file of this user's, private, with one link, opened without
    /// following a symlink (`private_dir`, `open_cached`).
    /// `G16_CUDA_NO_CACHE=1` bypasses only *this* cache; measuring a genuine cold compile
    /// also needs `~/.nv` cleared, and `CUDA_CACHE_DISABLE=1` disables only the driver's.
    pub fn compile(&self, unit: &'static str, src: &str) -> Result<Arc<CudaModule>, CudaError> {
        let key = cache_key(src, self.arch);
        let path = if cache_disabled() {
            None
        } else {
            cache_path(unit, &key)
        };

        if let Some(p) = path.as_ref() {
            let read = open_cached(p).and_then(|mut f| {
                let mut text = String::new();
                std::io::Read::read_to_string(&mut f, &mut text)
                    .ok()
                    .map(|_| text)
            });
            if let Some(cached) = read {
                // Only a non-empty entry that ends the way NVRTC ends one is trusted. The
                // write below is atomic, so a torn file should be impossible; this is here
                // because "should be impossible" and "is impossible" differ on a machine
                // that lost power mid-write, and the failure mode of a truncated PTX is a
                // confusing driver error rather than a clean miss.
                if cached.len() > 64 && cached.contains(".visible .entry") {
                    let bytes = cached.len();
                    let t_load = std::time::Instant::now();
                    if let Ok(m) = self.ctx.load_module(cudarc::nvrtc::Ptx::from_src(cached)) {
                        // With a warm ~/.nv this is a load of already-JITted SASS; with
                        // a cold one it is the full PTX-to-SASS pass, which is where the
                        // startup seconds hide.
                        if time_enabled() {
                            eprintln!(
                                "snarkrs-cuda time: unit {unit}: ptx cache hit ({bytes} bytes), \
                                 load_module {:.1} ms",
                                t_load.elapsed().as_secs_f64() * 1e3
                            );
                        }
                        return Ok(m);
                    }
                }
            }
        }

        let opts = cudarc::nvrtc::CompileOptions {
            arch: Some(self.arch),
            // C++17 for the `if constexpr` ladder choice in `fft.cu`. Nothing else: no
            // warning flag would be visible anyway, because `compile_ptx_with_opts`
            // discards the program log on a successful compile.
            options: vec!["--std=c++17".into()],
            ..Default::default()
        };
        nvrtc_loadable().map_err(|log| CudaError::Compile { unit, log })?;
        let t_nvrtc = std::time::Instant::now();
        let ptx =
            cudarc::nvrtc::compile_ptx_with_opts(src, opts).map_err(|e| CudaError::Compile {
                unit,
                log: compile_log(e),
            })?;
        let nvrtc_ms = t_nvrtc.elapsed().as_secs_f64() * 1e3;

        if let Some(p) = path.as_ref() {
            let text = ptx.to_src();
            if let Some(dir) = p.parent() {
                // Write to a unique temporary and rename, so two provers racing on the same
                // cache entry cannot leave a half-written file for a third to read. Rename
                // is atomic within a filesystem, and both paths are in the same directory.
                // The temporary is a new file, never one already at the name or a
                // symlink's target.
                let tmp = dir.join(format!(
                    "{}.{}.tmp",
                    p.file_name().unwrap().to_string_lossy(),
                    std::process::id()
                ));
                let mut opts = std::fs::OpenOptions::new();
                opts.write(true).create_new(true);
                #[cfg(unix)]
                std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
                let written = opts
                    .open(&tmp)
                    .and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes()));
                if written.is_err() || std::fs::rename(&tmp, p).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }

        let t_load = std::time::Instant::now();
        let module = self.ctx.load_module(ptx)?;
        if time_enabled() {
            eprintln!(
                "snarkrs-cuda time: unit {unit}: nvrtc {nvrtc_ms:.1} ms, load_module {:.1} ms",
                t_load.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(module)
    }

    /// Compile and pull out a named set of kernels in one go.
    pub fn functions(
        &self,
        unit: &'static str,
        src: &str,
        names: &[&str],
    ) -> Result<Vec<CudaFunction>, CudaError> {
        let module = self.compile(unit, src)?;
        names
            .iter()
            .map(|n| module.load_function(n).map_err(CudaError::from))
            .collect()
    }
}

/// The NVRTC diagnostic with its line breaks intact.
///
/// `CompileError`'s `Display` is `write!(f, "{self:?}")` and the log inside it is a
/// `CString`, so `to_string` escapes every newline and a multi-line diagnostic arrives as
/// one long `\n`-separated line. Given what a compile costs to reach on a real card, the
/// one error worth reading should not have to be unescaped by hand first.
fn compile_log(e: cudarc::nvrtc::CompileError) -> String {
    match e {
        cudarc::nvrtc::CompileError::CompileError { log, .. } => log.to_string_lossy().into_owned(),
        other => other.to_string(),
    }
}

/// Whether `libnvrtc` can be loaded, probed once: `cudarc` unwraps its `dlopen` as it does
/// `libcuda`'s (see [`libcuda_loadable`]), and a cache miss is the first thing that needs it.
fn nvrtc_loadable() -> Result<(), String> {
    static PROBE: OnceLock<bool> = OnceLock::new();
    // SAFETY: loads and drops the library; no symbol is resolved or called.
    if *PROBE.get_or_init(|| unsafe { cudarc::nvrtc::sys::is_culib_present() }) {
        Ok(())
    } else {
        Err(format!(
            "{}; put the CUDA toolkit's lib64 on LD_LIBRARY_PATH",
            no_library("nvrtc")
        ))
    }
}

/// Names the first of the candidates `cudarc` tries for `lib` and counts the rest.
fn no_library(lib: &str) -> String {
    let names = cudarc::get_lib_name_candidates(lib);
    format!(
        "{} not found (nor {} other names)",
        names[0],
        names.len() - 1
    )
}

/// Whether `libcuda` can be loaded at all, probed once for the whole process.
///
/// # This returns `Err` where `cudarc` panics
///
/// With the `dynamic-loading` feature, `cudarc` resolves `libcuda` lazily on first use and
/// **unwraps** the `dlopen`. On a machine with no NVIDIA driver at all, which is every
/// macOS host in this workspace, the first driver call therefore aborts the process instead
/// of returning the error its signature promises. That defeats the whole skip-if-no-device
/// pattern the test suites are written around, so the unwind is caught here and turned back
/// into a [`CudaError`]. The default hook would also print a panic message and a backtrace
/// for something that is not a crash, so it is silenced across the probe.
///
/// The unwind alone is not enough: the release profile sets `panic = "abort"`, where there
/// is nothing to catch and a cuda-featured `snarkrs` died by SIGABRT with no output. So the
/// `dlopen` is tried first through `is_culib_present`, the same candidate names `cudarc`
/// loads from, which returns `false` instead of panicking.
///
/// # Why once, and not around each open
///
/// The panic hook is a single process-global slot with no lock of its own, so a take/set
/// pair is only safe if no other thread is in one at the same time. Two threads that
/// interleave can each restore the *other's* no-op and leave the process silent for good,
/// and this crate has the threads to do it: `backend`'s two open tests both reach here and
/// libtest runs them concurrently. `OnceLock::get_or_init` blocks the second caller and
/// runs the swap exactly once, and every later open reads the stored answer.
///
/// [`CudaContext::device_count`] is the cheapest call that goes through the loader: `cuInit`
/// and `cuDeviceGetCount`, no context and no device bring-up. Whether it then reports a
/// driver error is not this function's business, because the library loaded and answered;
/// `CudaContext::new` surfaces whatever is actually wrong through its own error channel.
pub(crate) fn libcuda_loadable() -> Result<(), CudaError> {
    static PROBE: OnceLock<Option<String>> = OnceLock::new();
    let failure = PROBE.get_or_init(|| {
        // SAFETY: loads and drops the library; no symbol is resolved or called.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Some(format!(
                "{}; is the NVIDIA driver installed?",
                no_library("cuda")
            ));
        }
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let probed = std::panic::catch_unwind(CudaContext::device_count);
        std::panic::set_hook(hook);
        probed.err().map(|payload| {
            payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panic with a non-string payload".to_string())
        })
    });
    match failure {
        None => Ok(()),
        Some(what) => Err(CudaError::NoDevice(format!(
            "the CUDA driver library could not be loaded: {what}"
        ))),
    }
}

fn cache_disabled() -> bool {
    std::env::var_os("G16_CUDA_NO_CACHE").is_some_and(|v| v != "0")
}

/// `G16_CUDA_TIME=1` prints the fixed per-process costs (context open, compile, module
/// load) to stderr. This is the breakdown of the flat seconds a `ptau prepare` pays
/// before the first kernel runs, which at small powers is most of the command.
pub(crate) fn time_enabled() -> bool {
    std::env::var("G16_CUDA_TIME").as_deref() == Ok("1")
}

pub(crate) fn memory_trace_enabled() -> bool {
    std::env::var("G16_CUDA_MEMORY_TRACE").as_deref() == Ok("1")
}

/// A synchronized free/total snapshot under `G16_CUDA_MEMORY_TRACE=1`, not a timing probe.
pub(crate) fn trace_memory(
    ctx: &CudaContext,
    stream: &CudaStream,
    phase: &str,
) -> Result<(), DriverError> {
    if memory_trace_enabled() {
        stream.synchronize()?;
        let (free, total) = ctx.mem_get_info()?;
        let (reserved, used) = pool_bytes(ctx)?;
        eprintln!(
            "cuda memory {phase}: free {free}, total {total} bytes, pool reserved {reserved}, \
             used {used}"
        );
    }
    Ok(())
}

/// The pool `cuMemAllocAsync` serves this device's buffers from, which is where every
/// `CudaStream::alloc` here goes. `None` on a driver without one, where `cudarc` falls
/// back to `cuMemAlloc` and nothing is retained.
fn pool(ctx: &CudaContext) -> Result<Option<sys::CUmemoryPool>, DriverError> {
    if !ctx.has_async_alloc() {
        return Ok(None);
    }
    ctx.bind_to_thread()?;
    let mut pool = std::mem::MaybeUninit::uninit();
    // SAFETY: the device is this context's own and `pool` is written before it is read.
    unsafe {
        sys::cuDeviceGetMemPool(pool.as_mut_ptr(), ctx.cu_device()).result()?;
        Ok(Some(pool.assume_init()))
    }
}

/// Keeps freed buffers in the pool across a synchronize. The default release threshold is
/// zero, under which the pool unmaps every free block at the next synchronize: a proof's
/// MSM scratch, freed at its end, was unmapped inside the next proof's wait for H and
/// mapped again for its MSMs, 5.3 ms a proof at 2^18 on a T4. The threshold counts what
/// the pool holds in use as well, the resident keys included, so no finite one keeps the
/// scratch of a key larger than itself; `u64::MAX` is the driver's own spelling of "never
/// shrink at a synchronize". What bounds the pool instead is [`PoolTrim`] and the driver,
/// which releases idle blocks itself before it fails an allocation.
fn keep_pool(ctx: &CudaContext) -> Result<(), DriverError> {
    let Some(pool) = pool(ctx)? else {
        return Ok(());
    };
    let mut keep = u64::MAX;
    // SAFETY: the attribute is a `cuuint64_t`, which `keep` is.
    unsafe {
        sys::cuMemPoolSetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&raw mut keep).cast(),
        )
        .result()
    }
}

/// Bytes the pool holds from the device, and bytes of those in live buffers. Both zero
/// without a pool.
pub(crate) fn pool_bytes(ctx: &CudaContext) -> Result<(u64, u64), DriverError> {
    let Some(pool) = pool(ctx)? else {
        return Ok((0, 0));
    };
    let read = |attr| {
        let mut bytes = 0u64;
        // SAFETY: both attributes read here are a `cuuint64_t`, which `bytes` is.
        unsafe { sys::cuMemPoolGetAttribute(pool, attr, (&raw mut bytes).cast()).result()? };
        Ok(bytes)
    };
    Ok((
        read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
        read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
    ))
}

/// Gives the pool's idle blocks back to the device when dropped. Declared last in what
/// owns a key's device buffers, so their frees are queued by then: under [`keep_pool`] no
/// synchronize returns them, and a dropped key would otherwise stay mapped until the
/// process ends.
pub(crate) struct PoolTrim(pub(crate) Arc<CudaStream>);

impl Drop for PoolTrim {
    /// A free is stream ordered, so the pool counts a buffer idle only once the stream has
    /// drained. A failure here leaves memory mapped and nothing wrong.
    fn drop(&mut self) {
        let _ = self.0.synchronize();
        if let Ok(Some(pool)) = pool(self.0.context()) {
            // SAFETY: the pool is the device's current one. Blocks backing a live buffer
            // are not released, whoever owns it.
            let _ = unsafe { sys::cuMemPoolTrimTo(pool, 0) };
        }
    }
}

/// `G16_CUDA_SYNC=spin|yield|blocking`: how a host thread waits in a synchronize, as the
/// context's `CU_CTX_SCHED_*` flag. Unset leaves the driver's choice, which spins while
/// the process has fewer contexts than cores, so a waiting proof holds a whole core.
/// Blocking frees it for about 1% of a warm proof on a T4, but costs 5 to 13% when other
/// work keeps every host core busy, since the woken thread then waits for a core.
fn sync_flags(v: Option<&str>) -> Result<Option<CUctx_flags>, CudaError> {
    use CUctx_flags::*;
    match v.map(str::trim) {
        None => Ok(None),
        Some("spin") => Ok(Some(CU_CTX_SCHED_SPIN)),
        Some("yield") => Ok(Some(CU_CTX_SCHED_YIELD)),
        Some("blocking") => Ok(Some(CU_CTX_SCHED_BLOCKING_SYNC)),
        Some(other) => Err(CudaError::Other(format!(
            "G16_CUDA_SYNC={other:?} is not spin, yield or blocking"
        ))),
    }
}

/// `lock`, whether or not a thread panicked while holding it: it guards no data, only the
/// ordering of queries and allocations.
pub(crate) fn plan_lock(lock: &Mutex<()>) -> MutexGuard<'_, ()> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

/// FNV-1a over the source and the architecture.
///
/// Written out rather than using `DefaultHasher` because that is explicitly not stable
/// across Rust releases, and a hash that changes under the reader's feet turns the cache
/// into a directory that only ever grows. FNV is not cryptographic and does not need to be:
/// the cache is per user, and the worst case for a collision is loading kernels that do not
/// match the source, which the `.visible .entry` check does not catch. That risk is
/// accepted because the input is this crate's own `include_str!` sources, not attacker
/// input, and a 128-bit FNV over them will not collide by accident.
fn cache_key(src: &str, arch: &str) -> String {
    let mut lo: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hi: u64 = 0x9e37_79b9_7f4a_7c15;
    for b in src.as_bytes().iter().chain(b"|").chain(arch.as_bytes()) {
        lo ^= u64::from(*b);
        lo = lo.wrapping_mul(0x0000_0100_0000_01b3);
        hi = hi.rotate_left(7) ^ lo;
        hi = hi.wrapping_mul(0x8864_3f65_ef0d_9b1d);
    }
    format!("{lo:016x}{hi:016x}")
}

/// `$G16_CUDA_CACHE`, else `$XDG_CACHE_HOME/snarkrs-cuda`, else `$HOME/.cache/snarkrs-cuda`.
/// `None` when none of those can be determined, which disables caching rather than
/// guessing at a writable directory, and when the directory cannot be made private to
/// this user.
fn cache_path(unit: &str, key: &str) -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("G16_CUDA_CACHE")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(|c| std::path::PathBuf::from(c).join("snarkrs-cuda"))
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| std::path::PathBuf::from(h).join(".cache/snarkrs-cuda"))
        })?;
    Some(private_dir(dir)?.join(format!("{unit}-{key}.ptx")))
}

/// `dir`, made if it is missing, or `None` unless it is a directory of this user's that
/// nobody else can write.
fn private_dir(dir: std::path::PathBuf) -> Option<std::path::PathBuf> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(&dir).ok()?;
    // `create` is Ok on a directory that was there already, or a symlink to one, whoever
    // made it.
    #[cfg(unix)]
    {
        let meta = std::fs::symlink_metadata(&dir).ok()?;
        if !meta.is_dir() || !private(&meta) {
            return None;
        }
    }
    Some(dir)
}

/// This user's, and writable by nobody else.
#[cfg(unix)]
fn private(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: geteuid takes nothing and cannot fail.
    meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o022 == 0
}

/// The cache entry at `path`, opened without following a symlink and checked on the open
/// file: a regular file, [`private`], with one link, so it is not another user's file nor
/// a second name for one of this user's.
#[cfg(unix)]
fn open_cached(path: &std::path::Path) -> Option<std::fs::File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    (meta.is_file() && private(&meta) && meta.nlink() == 1).then_some(file)
}

#[cfg(not(unix))]
fn open_cached(path: &std::path::Path) -> Option<std::fs::File> {
    let file = std::fs::File::open(path).ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

/// Map a compute capability to the NVRTC `--gpu-architecture` value.
///
/// `compute_XY` rather than `sm_XY` on purpose: NVRTC emits PTX, and the driver JIT
/// specialises it for the exact chip at load time. Asking for `sm_XY` would produce a
/// cubin pinned to one architecture for no benefit here.
///
/// Unknown newer capabilities fall back to the highest entry this table knows rather than
/// failing, because PTX for an older architecture is forward compatible through the JIT.
/// The floor is 7.0: below that there is no independent thread scheduling, and the MSM
/// kernels' warp-level reductions would need rewriting.
fn arch_flag(cc: (i32, i32)) -> Result<&'static str, CudaError> {
    Ok(match cc {
        (7, 0) => "compute_70",
        (7, 2) => "compute_72",
        (7, 5) => "compute_75", // Turing, the T4 this was developed against
        (8, 0) => "compute_80", // Ampere, A100
        (8, 6) => "compute_86", // Ampere, A10G / RTX 30xx
        (8, 7) => "compute_87",
        (8, 9) => "compute_89", // Ada, L4 / L40S / RTX 40xx
        (9, 0) => "compute_90", // Hopper
        (major, minor) if major > 9 || (major == 9 && minor > 0) => "compute_90",
        (major, minor) => return Err(CudaError::UnsupportedArch(major, minor)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_flags_cover_the_cards_this_will_meet() {
        assert_eq!(arch_flag((7, 5)).unwrap(), "compute_75");
        assert_eq!(arch_flag((8, 6)).unwrap(), "compute_86");
        assert_eq!(arch_flag((8, 9)).unwrap(), "compute_89");
        // Forward compatibility: a card newer than this table still gets usable PTX.
        assert_eq!(arch_flag((10, 0)).unwrap(), "compute_90");
        assert_eq!(arch_flag((12, 3)).unwrap(), "compute_90");
        // And anything older than Volta is refused rather than silently miscompiled.
        assert!(arch_flag((6, 1)).is_err());
        assert!(arch_flag((5, 0)).is_err());
    }

    /// A private directory and entry pass; a directory or entry another user could
    /// write, a symlink to either, and a second name for an entry are refused.
    #[cfg(unix)]
    #[test]
    fn the_cache_takes_only_private_entries() {
        use std::os::unix::fs::PermissionsExt;
        let set = |p: &std::path::Path, mode: u32| {
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap()
        };
        let root = std::env::temp_dir().join(format!("snarkrs-cuda-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = private_dir(root.join("a/b")).expect("a new directory is private");
        assert!(private_dir(dir.clone()).is_some());
        let entry = dir.join("unit.ptx");
        std::fs::write(&entry, "ptx").unwrap();
        set(&entry, 0o600);
        assert!(open_cached(&entry).is_some());
        set(&entry, 0o620);
        assert!(open_cached(&entry).is_none());
        set(&entry, 0o602);
        assert!(open_cached(&entry).is_none());
        set(&entry, 0o644);
        assert!(open_cached(&entry).is_some());
        let link = dir.join("link.ptx");
        std::os::unix::fs::symlink(&entry, &link).unwrap();
        assert!(open_cached(&link).is_none());
        let second = dir.join("second.ptx");
        std::fs::hard_link(&entry, &second).unwrap();
        assert!(open_cached(&entry).is_none());
        assert!(open_cached(&second).is_none());
        assert!(open_cached(&dir).is_none());
        let shared = root.join("shared");
        std::fs::create_dir(&shared).unwrap();
        set(&shared, 0o777);
        assert!(private_dir(shared.clone()).is_none());
        set(&shared, 0o770);
        assert!(private_dir(shared).is_none());
        let to_dir = root.join("to-dir");
        std::os::unix::fs::symlink(&dir, &to_dir).unwrap();
        assert!(private_dir(to_dir).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn sync_mode_parses_the_three_modes_and_refuses_the_rest() {
        use CUctx_flags::*;
        assert_eq!(sync_flags(None).unwrap(), None);
        assert_eq!(sync_flags(Some("spin")).unwrap(), Some(CU_CTX_SCHED_SPIN));
        assert_eq!(sync_flags(Some("yield")).unwrap(), Some(CU_CTX_SCHED_YIELD));
        assert_eq!(
            sync_flags(Some(" blocking\n")).unwrap(),
            Some(CU_CTX_SCHED_BLOCKING_SYNC)
        );
        for bad in ["", "auto", "Blocking", "block"] {
            let e = sync_flags(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("G16_CUDA_SYNC"), "{e}");
        }
    }

    /// The mapping `g16 prove --fallback` retries on, checked code by code so it runs on a
    /// host with no card.
    #[test]
    fn device_faults_are_retried_and_misuse_is_not() {
        use CUresult::*;
        for code in [
            CUDA_ERROR_OUT_OF_MEMORY,
            CUDA_ERROR_DEVICE_UNAVAILABLE,
            CUDA_ERROR_ECC_UNCORRECTABLE,
            CUDA_ERROR_NVLINK_UNCORRECTABLE,
            CUDA_ERROR_CONTAINED,
            CUDA_ERROR_LAUNCH_TIMEOUT,
            CUDA_ERROR_ILLEGAL_ADDRESS,
            CUDA_ERROR_ASSERT,
            CUDA_ERROR_HARDWARE_STACK_ERROR,
            CUDA_ERROR_ILLEGAL_INSTRUCTION,
            CUDA_ERROR_MISALIGNED_ADDRESS,
            CUDA_ERROR_INVALID_ADDRESS_SPACE,
            CUDA_ERROR_INVALID_PC,
            CUDA_ERROR_LAUNCH_FAILED,
            CUDA_ERROR_SYSTEM_NOT_READY,
            CUDA_ERROR_MPS_CONNECTION_FAILED,
            CUDA_ERROR_MPS_RPC_FAILURE,
            CUDA_ERROR_MPS_SERVER_NOT_READY,
            CUDA_ERROR_MPS_MAX_CLIENTS_REACHED,
            CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED,
            CUDA_ERROR_MPS_CLIENT_TERMINATED,
            CUDA_ERROR_TIMEOUT,
            CUDA_ERROR_EXTERNAL_DEVICE,
            CUDA_ERROR_UNKNOWN,
        ] {
            let e = fault("op".into(), DriverError(code));
            assert!(e.is_device_fault(), "{code:?} gave {e}");
            assert_eq!(
                e.to_string().contains(STICKY),
                is_sticky(code),
                "{code:?} gave {e}"
            );
            assert_eq!(
                e.fault_kind() == Some(FaultKind::Sticky),
                is_sticky(code),
                "{code:?} gave {e}"
            );
        }
        // Launch geometry, bad arguments and handles, a missing kernel, a context this
        // crate destroyed: each fails the same way on a second attempt.
        for code in [
            CUDA_ERROR_INVALID_VALUE,
            CUDA_ERROR_NOT_INITIALIZED,
            CUDA_ERROR_INVALID_DEVICE,
            CUDA_ERROR_INVALID_IMAGE,
            CUDA_ERROR_INVALID_CONTEXT,
            CUDA_ERROR_INVALID_PTX,
            CUDA_ERROR_INVALID_HANDLE,
            CUDA_ERROR_NOT_FOUND,
            CUDA_ERROR_NOT_READY,
            CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES,
            CUDA_ERROR_CONTEXT_IS_DESTROYED,
            CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE,
            CUDA_ERROR_NOT_SUPPORTED,
        ] {
            let e = fault("op".into(), DriverError(code));
            assert!(
                matches!(
                    e,
                    ProveError::Backend {
                        backend: "cuda",
                        ..
                    }
                ),
                "{code:?} gave {e}"
            );
        }
    }

    /// The rest of [`CudaError`] is this crate's or the host's, never the device's. Its
    /// `Driver` arm is [`fault`], untested here because formatting a `DriverError` asks
    /// `libcuda` for the message, and a host without one panics in `cudarc`.
    #[test]
    fn other_cuda_errors_are_not_device_faults() {
        for e in [
            CudaError::NoDevice("none".into()),
            CudaError::Compile {
                unit: "msm",
                log: "error".into(),
            },
            CudaError::UnsupportedArch(6, 1),
            CudaError::Other("other".into()),
        ] {
            let e = ProveError::from(e);
            assert!(
                matches!(
                    e,
                    ProveError::Backend {
                        backend: "cuda",
                        ..
                    }
                ),
                "{e}"
            );
        }
    }
}
