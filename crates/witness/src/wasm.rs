//! circom 2's wasm witness calculator on wasmtime, after circom_runtime 0.1.28's
//! `WitnessCalculatorCircom2` (`js/witness_calculator.js`).
//!
//! The protocol is small. The host writes each input value into the module's shared
//! read/write buffer a 32-bit word at a time and calls `setInputSignal` with the FNV hash of
//! the signal's name and the index into it. Setting the last input runs the circuit, inside
//! that call. `getWitness(i)` then puts wire `i` in the buffer. The module calls back into
//! the host to report an exception (`exceptionHandler`), to hand over an error message
//! (`printErrorMessage`) and to print a `log()` (`writeBufferMessage`,
//! `showSharedRWMemory`), and those four are all it may import.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use num_bigint::BigUint;
use snarkrs_field::{BigInteger, CurveId, Fr, PrimeField};
use wasmtime::{
    Caller, Config, Engine, Instance, InstancePre, Linker, Module, Store, StoreLimits,
    StoreLimitsBuilder, TypedFunc,
};
use zeroize::{Zeroize, Zeroizing};

use crate::input::{flatten, fnv_hash, to_field};
use crate::{Input, WitnessError};

/// Where a circuit's `log()` lines and its exception reports go. snarkjs sends the first
/// to `console.log` and the second to `console.error`, which is what [`StdConsole`] does.
pub trait Console: Send + Sync {
    /// One `log()` call, its items joined by spaces.
    fn log(&self, line: &str);
    /// circom_runtime's `ERROR:  <code> <message>` report, printed before the exception is
    /// returned as an error.
    fn error(&self, line: &str);
}

/// stdout and stderr, as snarkjs prints them.
pub struct StdConsole;

impl Console for StdConsole {
    fn log(&self, line: &str) {
        use std::io::Write;
        let _ = writeln!(std::io::stdout().lock(), "{line}");
    }
    fn error(&self, line: &str) {
        use std::io::Write;
        let _ = writeln!(std::io::stderr().lock(), "{line}");
    }
}

/// The only imports a circom 2 module has, all under `runtime`.
const IMPORTS: [&str; 4] = [
    "exceptionHandler",
    "printErrorMessage",
    "writeBufferMessage",
    "showSharedRWMemory",
];

/// How often the clock behind the time limit ticks.
const TICK: Duration = Duration::from_millis(100);

/// The most linear memory a module may grow to: wasm32's whole 4 GiB.
const MEMORY_LIMIT: usize = 4 << 30;

/// The most elements a module's table may hold.
const TABLE_ELEMENTS: usize = 1 << 20;

/// The most 32-bit words a field element may take, `getFieldNumLen32`: a 2048-bit prime.
/// The witness itself must take exactly its field's.
const MAX_N32: usize = 64;

/// The longest message the module may hand over, in UTF-16 units, and the longest `log()`
/// line or error text it may build from them, in bytes.
const MAX_MESSAGE: usize = 1 << 20;

/// A compiled `circuit.wasm`, ready to compute witnesses. Compile once and call
/// [`calculate`](Self::calculate) per input: each call gets a fresh instance, so nothing of
/// one witness is left in the module's memory for the next.
pub struct WitnessCalculator {
    engine: Engine,
    pre: InstancePre<Host>,
    console: Arc<dyn Console>,
    /// How long one witness may run, when the module was compiled with epoch checks.
    time_limit: Option<Duration>,
    /// Started by the first witness under a time limit, stopped when this drops.
    ticker: OnceLock<Ticker>,
}

/// A thread that advances the engine's epoch every [`TICK`], so a store's epoch deadline is
/// a time limit.
struct Ticker {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Ticker {
    fn start(engine: Engine) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::Builder::new()
            .name("snarkrs-wasm-clock".into())
            .spawn(move || {
                while !flag.load(Ordering::Acquire) {
                    std::thread::park_timeout(TICK);
                    engine.increment_epoch();
                }
            })
            .ok();
        Ticker { stop, thread }
    }
}

impl Drop for Ticker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

struct Host {
    console: Arc<dyn Console>,
    /// `msgStr`: the `log()` line being assembled.
    msg: String,
    /// `errStr`: messages the module handed over ahead of an exception.
    err: String,
    /// major, minor, patch. Decides how `showSharedRWMemory` prints.
    version: (i32, i32, i32),
    limits: StoreLimits,
}

/// An exception the circuit raised through `exceptionHandler`, carried out of the wasm
/// call as the error that ends it.
#[derive(Debug)]
struct Thrown {
    code: i32,
    message: String,
}

impl std::fmt::Display for Thrown {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Thrown {}

/// `wasm` compiled, or the code an earlier run compiled from the same bytes, from the
/// cache [`cache_dir`] names. A 10 MB circuit wasm is seconds of Cranelift on every run
/// without it.
fn compile(
    engine: &Engine,
    wasm: &[u8],
    cache: Option<&std::path::Path>,
) -> Result<Module, WitnessError> {
    let cached = cache.map(|dir| dir.join(format!("{}.cwasm", cache_key(engine, wasm))));
    if let Some(file) = cached.as_deref().and_then(open_cached) {
        // SAFETY: `deserialize_open_file` trusts the file to be wasmtime's own output, and
        // it is: `store` wrote it, under a SHA-256 of the engine's configuration and the
        // wasm it was compiled from, and `open_cached` takes it only as a regular file of
        // this user's that nobody else can write and that has no other name, in a
        // directory `cache_dir` checked the same way. wasmtime refuses a file from another
        // version or configuration, and that falls through to compiling.
        if let Ok(m) = unsafe { Module::deserialize_open_file(engine, file) } {
            return Ok(m);
        }
    }
    // `**` with the exponent's zero top bytes skipped (see pow.rs). Should the rewritten
    // module fail to compile, the one as given is what runs.
    let trimmed = crate::pow::trim_exponent(wasm).and_then(|w| Module::new(engine, w).ok());
    let module = match trimmed {
        Some(m) => m,
        None => Module::new(engine, wasm)
            .map_err(|e| WitnessError::Wasm(format!("CompileError: {e:#}")))?,
    };
    if let Some(path) = cached {
        store(&module, &path);
    }
    Ok(module)
}

/// Bumped when what [`compile`] makes of the same bytes changes, such as pow.rs's rewrite,
/// so a cache an older build wrote is not read back.
const CACHE_FORMAT: &str = "1";

/// SHA-256 over the format, this crate's version, the engine's compatibility hash (the
/// target, the compiler's flags, the configuration and wasmtime's version) and the wasm.
fn cache_key(engine: &Engine, wasm: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::hash::Hash;
    /// A `Hasher` that feeds the digest, so the engine's `Hash` goes into the key whole.
    struct Feed<'a>(&'a mut Sha256);
    impl std::hash::Hasher for Feed<'_> {
        fn write(&mut self, bytes: &[u8]) {
            self.0.update(bytes);
        }
        fn finish(&self) -> u64 {
            0
        }
    }
    let mut h = Sha256::new();
    h.update(format!("{CACHE_FORMAT}|{}|", env!("CARGO_PKG_VERSION")));
    engine
        .precompile_compatibility_hash()
        .hash(&mut Feed(&mut h));
    h.update(wasm);
    format!("{:x}-{}", h.finalize(), wasm.len())
}

/// `$G16_WASM_CACHE`, else `$XDG_CACHE_HOME/snarkrs-wasm`, else `$HOME/.cache/snarkrs-wasm`.
/// `G16_WASM_CACHE=0` turns the cache off. `None` also when the directory cannot be made
/// private to this user, since whoever can write to it can run code in this process, and
/// always off unix, where nothing checks who owns the directory or its entries.
fn cache_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    let dir = match std::env::var_os("G16_WASM_CACHE") {
        Some(v) if v == "0" => return None,
        Some(v) => PathBuf::from(v),
        None => std::env::var_os("XDG_CACHE_HOME")
            .map(|c| PathBuf::from(c).join("snarkrs-wasm"))
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/snarkrs-wasm"))
            })?,
    };
    private_dir(dir)
}

/// `dir`, made if it is missing, or `None` unless it is a directory of this user's that
/// nobody else can write. Always `None` off unix.
fn private_dir(dir: std::path::PathBuf) -> Option<std::path::PathBuf> {
    if cfg!(not(unix)) {
        return None;
    }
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

/// Off unix nothing checks who wrote the entry, so none is trusted.
#[cfg(not(unix))]
fn open_cached(_: &std::path::Path) -> Option<std::fs::File> {
    None
}

/// Best effort: a cache that cannot be written costs the next run a compile, nothing more.
/// Written beside its final name and renamed, so a concurrent run never reads half a file.
fn store(module: &Module, path: &std::path::Path) {
    let Ok(bytes) = module.serialize() else {
        return;
    };
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    // A new file, never one already at the name, or a symlink's target.
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let written = opts
        .open(&tmp)
        .and_then(|mut f| std::io::Write::write_all(&mut f, &bytes));
    if written.is_err() || std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// wasmtime's defaults, bounds-checked linear memory behind guard pages and no WASI, with
/// one 32-bit memory: a circom module has one and is wasm32. `timed` puts an epoch check in
/// every loop and function entry, which a time limit needs and which costs 15 to 20% of a
/// witness's time. The module gets the host functions [`WitnessCalculator::compiled`]
/// links and nothing else.
fn engine(timed: bool) -> Result<Engine, WitnessError> {
    let mut config = Config::new();
    config
        .epoch_interruption(timed)
        .wasm_multi_memory(false)
        .wasm_memory64(false);
    Engine::new(&config).map_err(wasm_err)
}

impl WitnessCalculator {
    /// Compile a circom 2 `circuit.wasm`. A circom 1 module, or a module that imports
    /// anything circom 2 does not, is refused here rather than at the first witness.
    pub fn new(wasm: &[u8]) -> Result<Self, WitnessError> {
        Self::new_with_time_limit(wasm, None)
    }

    /// [`new`](Self::new), and every witness stopped once it has run for `limit`, as
    /// [`WitnessError::Wasm`]. A module compiled for a time limit checks the clock in every
    /// loop and call, which costs 15 to 20% of a witness's time, so `None` compiles it
    /// without and never stops it.
    pub fn new_with_time_limit(wasm: &[u8], limit: Option<Duration>) -> Result<Self, WitnessError> {
        Self::compiled(wasm, cache_dir().as_deref(), limit)
    }

    /// [`WitnessCalculator::new_with_time_limit`] with the compiled-module cache in
    /// `cache`, or none.
    fn compiled(
        wasm: &[u8],
        cache: Option<&std::path::Path>,
        time_limit: Option<Duration>,
    ) -> Result<Self, WitnessError> {
        let engine = engine(time_limit.is_some())?;
        let module = compile(&engine, wasm, cache)?;

        if module.get_export("getVersion").is_none() {
            let circom1 = module.get_export("getNVars").is_some();
            return Err(WitnessError::Unsupported(if circom1 {
                "this wasm was compiled by circom 1, which snarkrs does not run: recompile the \
                 circuit with circom 2"
                    .into()
            } else {
                "this wasm is not a circom witness calculator: it has no getVersion export".into()
            }));
        }
        for i in module.imports() {
            if i.module() != "runtime" || !IMPORTS.contains(&i.name()) {
                return Err(WitnessError::Unsupported(format!(
                    "this wasm imports {}.{}, which no circom 2 witness calculator does; it \
                     gets circom's own imports and nothing else",
                    i.module(),
                    i.name()
                )));
            }
        }

        let mut linker = Linker::<Host>::new(&engine);
        linker
            .func_wrap(
                "runtime",
                "exceptionHandler",
                |caller: Caller<'_, Host>, code: i32| -> wasmtime::Result<()> {
                    let err = match code {
                        1 => "Signal not found. ",
                        2 => "Too many signals set. ",
                        3 => "Signal already set. ",
                        4 => "Assert Failed. ",
                        5 => "Not enough memory. ",
                        6 => "Input signal array access exceeds the size. ",
                        _ => "Unknown error. ",
                    };
                    let host = caller.data();
                    // `console.error("ERROR: ", code, errStr)`: three items, space separated.
                    host.console.error(&format!("ERROR:  {code} {}", host.err));
                    Err(wasmtime::Error::new(Thrown {
                        code,
                        message: format!("{err}{}", host.err),
                    }))
                },
            )
            .map_err(wasm_err)?;
        linker
            .func_wrap(
                "runtime",
                "printErrorMessage",
                |mut caller: Caller<'_, Host>| -> wasmtime::Result<()> {
                    let m = message(&mut caller)?;
                    let err = &mut caller.data_mut().err;
                    append(err, &m, false)?;
                    append(err, "\n", false)
                },
            )
            .map_err(wasm_err)?;
        linker
            .func_wrap(
                "runtime",
                "writeBufferMessage",
                |mut caller: Caller<'_, Host>| -> wasmtime::Result<()> {
                    let m = message(&mut caller)?;
                    let host = caller.data_mut();
                    // Every `log()` ends with a lone "\n", which is when the line prints.
                    if m == "\n" {
                        let line = std::mem::take(&mut host.msg);
                        host.console.log(&line);
                    } else {
                        append(&mut host.msg, &m, true)?;
                    }
                    Ok(())
                },
            )
            .map_err(wasm_err)?;
        linker
            .func_wrap(
                "runtime",
                "showSharedRWMemory",
                |mut caller: Caller<'_, Host>| -> wasmtime::Result<()> {
                    let n32 = export::<(), i32>(&mut caller, "getFieldNumLen32")?
                        .call(&mut caller, ())?;
                    let n32 = field_words(n32).map_err(wasmtime::Error::msg)?;
                    let read = export::<i32, i32>(&mut caller, "readSharedRWMemory")?;
                    let mut words = Vec::with_capacity(n32);
                    for j in 0..n32 {
                        words.push(read.call(&mut caller, j as i32)? as u32);
                    }
                    let value = BigUint::from_slice(&words).to_string();
                    let host = caller.data_mut();
                    // circom 2.0.7 made `log()` take several items; before it, each value
                    // printed on a line of its own.
                    let (major, minor, patch) = host.version;
                    if major >= 2 && (minor >= 1 || patch >= 7) {
                        append(&mut host.msg, &value, true)?;
                    } else {
                        host.console.log(&value);
                    }
                    Ok(())
                },
            )
            .map_err(wasm_err)?;
        let pre = linker.instantiate_pre(&module).map_err(wasm_err)?;
        Ok(Self {
            engine,
            pre,
            console: Arc::new(StdConsole),
            time_limit,
            ticker: OnceLock::new(),
        })
    }

    /// [`new`](Self::new) from a file, failing with node's message if it cannot be read.
    pub fn from_file(path: &std::path::Path) -> Result<Self, WitnessError> {
        Self::new(&crate::read_file(path)?)
    }

    /// [`new_with_time_limit`](Self::new_with_time_limit) from a file.
    pub fn from_file_with_time_limit(
        path: &std::path::Path,
        limit: Option<Duration>,
    ) -> Result<Self, WitnessError> {
        Self::new_with_time_limit(&crate::read_file(path)?, limit)
    }

    /// Send `log()` output and exception reports somewhere other than stdout and stderr.
    pub fn with_console(mut self, console: Arc<dyn Console>) -> Self {
        self.console = console;
        self
    }

    /// The witness for `input`: `w[0] = 1`, then the public signals, then the rest.
    pub fn calculate(&self, input: &Input) -> Result<Vec<Fr>, WitnessError> {
        self.run(input, false)
    }

    /// [`calculate`](Self::calculate) with the module's own sanity checks on, which is what
    /// `snarkjs wtns debug` asks for (`init(1)`).
    pub fn calculate_sanity_checked(&self, input: &Input) -> Result<Vec<Fr>, WitnessError> {
        self.run(input, true)
    }

    /// [`calculate`](Self::calculate) over the scalar field `F`, which must be the circuit's.
    pub fn calculate_of<F: PrimeField>(&self, input: &Input) -> Result<Vec<F>, WitnessError> {
        self.run(input, false)
    }

    /// [`calculate_sanity_checked`](Self::calculate_sanity_checked) over the scalar field
    /// `F`.
    pub fn calculate_sanity_checked_of<F: PrimeField>(
        &self,
        input: &Input,
    ) -> Result<Vec<F>, WitnessError> {
        self.run(input, true)
    }

    /// The curve whose scalar field the circuit was compiled for (circom's `-p`), or `None`
    /// for a prime snarkrs has no curve for. Runs the module's `getRawPrime` and nothing
    /// else.
    pub fn curve(&self) -> Result<Option<CurveId>, WitnessError> {
        let mut store = self.store();
        let instance = self.pre.instantiate(&mut store).map_err(wasm_err)?;
        let s = Session::new(&mut store, &instance)?;
        Ok(CurveId::from_r_le(&s.prime_le()))
    }

    /// A store for one instance: its memory, tables and instance count under the limits
    /// above, and under a time limit its epoch deadline that limit from now.
    fn store(&self) -> Store<Host> {
        let limits = StoreLimitsBuilder::new()
            .memory_size(MEMORY_LIMIT)
            .table_elements(TABLE_ELEMENTS)
            .memories(1)
            .tables(1)
            .instances(1)
            .build();
        let mut store = Store::new(
            &self.engine,
            Host {
                console: self.console.clone(),
                msg: String::new(),
                err: String::new(),
                version: (1, 0, 0),
                limits,
            },
        );
        store.limiter(|h| &mut h.limits);
        if let Some(limit) = self.time_limit {
            self.ticker
                .get_or_init(|| Ticker::start(self.engine.clone()));
            let ticks = (limit.as_millis() / TICK.as_millis()).min(u64::MAX as u128 / 4) as u64;
            store.set_epoch_deadline(ticks + 1);
        }
        store
    }

    fn run<F: PrimeField>(
        &self,
        input: &Input,
        sanity_check: bool,
    ) -> Result<Vec<F>, WitnessError> {
        let mut store = self.store();
        let instance = self.pre.instantiate(&mut store).map_err(wasm_err)?;
        let result = Session::new(&mut store, &instance)
            .and_then(|mut s| s.witness(&mut store, input, sanity_check));
        // The inputs and every wire are in the module's memory. It is unmapped when the
        // store drops, but not before whatever runs next in this process.
        if let Some(m) = instance.get_memory(&mut store, "memory") {
            m.data_mut(&mut store).fill(0);
        }
        result
    }
}

/// One instance's exports, typed.
struct Session {
    n32: usize,
    /// The circuit's prime, `getRawPrime`.
    prime: BigUint,
    shared: Option<usize>,
    read: TypedFunc<i32, i32>,
    write: TypedFunc<(i32, i32), ()>,
    init: TypedFunc<i32, ()>,
    set_input: TypedFunc<(i32, i32, i32), ()>,
    input_size_of: Option<TypedFunc<(i32, i32), i32>>,
    input_size: TypedFunc<(), i32>,
    witness_size: TypedFunc<(), i32>,
    get_witness: TypedFunc<i32, ()>,
    memory: Option<wasmtime::Memory>,
}

impl Session {
    fn new(store: &mut Store<Host>, inst: &Instance) -> Result<Self, WitnessError> {
        let version = |store: &mut Store<Host>, name| -> Result<Option<i32>, WitnessError> {
            match inst.get_func(&mut *store, name) {
                None => Ok(None),
                Some(f) => {
                    let f = f.typed::<(), i32>(&*store).map_err(wasm_err)?;
                    f.call(&mut *store, ())
                        .map(Some)
                        .map_err(|e| call_err(e, false))
                }
            }
        };
        let major = version(store, "getVersion")?.unwrap_or(1);
        let minor = version(store, "getMinorVersion")?.unwrap_or(0);
        let patch = version(store, "getPatchVersion")?.unwrap_or(0);
        store.data_mut().version = (major, minor, patch);
        if major != 2 {
            return Err(WitnessError::Unsupported(format!(
                "Unsupported circom version: {major}"
            )));
        }

        let s = Session {
            n32: 0,
            prime: BigUint::default(),
            shared: None,
            read: typed(store, inst, "readSharedRWMemory")?,
            write: typed(store, inst, "writeSharedRWMemory")?,
            init: typed(store, inst, "init")?,
            set_input: typed(store, inst, "setInputSignal")?,
            input_size_of: match inst.get_func(&mut *store, "getInputSignalSize") {
                Some(_) => Some(typed(store, inst, "getInputSignalSize")?),
                None => None,
            },
            input_size: typed(store, inst, "getInputSize")?,
            witness_size: typed(store, inst, "getWitnessSize")?,
            get_witness: typed(store, inst, "getWitness")?,
            memory: inst.get_memory(&mut *store, "memory"),
        };
        let call0 = |store: &mut Store<Host>, name| -> Result<i32, WitnessError> {
            typed::<(), i32>(store, inst, name)?
                .call(&mut *store, ())
                .map_err(|e| call_err(e, false))
        };
        let n32 =
            field_words(call0(store, "getFieldNumLen32")?).map_err(WitnessError::Malformed)?;
        typed::<(), ()>(store, inst, "getRawPrime")?
            .call(&mut *store, ())
            .map_err(|e| call_err(e, false))?;
        let mut prime = Vec::with_capacity(n32);
        for j in 0..n32 {
            prime.push(
                s.read
                    .call(&mut *store, j as i32)
                    .map_err(|e| call_err(e, false))? as u32,
            );
        }
        let prime = BigUint::from_slice(&prime);
        // Where `readSharedRWMemory(j)` reads, so a wire can be copied out of memory rather
        // than fetched one call per word.
        let shared = match inst.get_func(&mut *store, "getSharedRWMemoryStart") {
            Some(_) => Some(call0(store, "getSharedRWMemoryStart")? as u32 as usize),
            None => None,
        };
        Ok(Session {
            n32,
            prime,
            shared,
            ..s
        })
    }

    /// The prime little-endian over 32 bytes, as `CurveId::from_r_le` compares it.
    fn prime_le(&self) -> Vec<u8> {
        let mut b = self.prime.to_bytes_le();
        b.resize(b.len().max(32), 0);
        b
    }

    /// Refuses a circuit whose prime is not `F`'s.
    fn check_prime<F: PrimeField>(&self) -> Result<(), WitnessError> {
        let want = F::MODULUS.to_bytes_le();
        if self.prime == BigUint::from_bytes_le(&want) {
            return Ok(());
        }
        let expected = CurveId::from_r_le(&want).map_or("this", CurveId::display_name);
        Err(WitnessError::Unsupported(
            match CurveId::from_r_le(&self.prime_le()) {
                Some(found) => format!(
                    "this circuit is over {found}'s scalar field, not {expected}'s; prove it \
                     on {found}"
                ),
                None => format!(
                    "this circuit is over the prime {}, not {expected}'s scalar field; snarkrs \
                     is Groth16 on BN254 and BLS12-381 only",
                    self.prime
                ),
            },
        ))
    }

    fn witness<F: PrimeField>(
        &mut self,
        store: &mut Store<Host>,
        input: &Input,
        sanity_check: bool,
    ) -> Result<Vec<F>, WitnessError> {
        self.check_prime::<F>()?;
        // The prime fits fewer words with its top ones zero; more would not fit `F::BigInt`.
        let words = 2 * F::BigInt::default().as_ref().len();
        if self.n32 > words {
            return Err(WitnessError::Malformed(format!(
                "the module reports field elements of {} 32-bit words, and its prime's take {words}",
                self.n32
            )));
        }
        self.init
            .call(&mut *store, sanity_check as i32)
            .map_err(|e| call_err(e, false))?;
        let mut set = 0u32;
        for (name, value) in &input.signals {
            let (msb, lsb) = fnv_hash(name);
            let (msb, lsb) = (msb as i32, lsb as i32);
            let values = flatten(value);
            if let Some(size_of) = &self.input_size_of {
                let size = size_of
                    .call(&mut *store, (msb, lsb))
                    .map_err(|e| call_err(e, false))?;
                if size < 0 {
                    return Err(WitnessError::SignalNotFound(name.clone()));
                }
                if values.len() < size as usize {
                    return Err(WitnessError::NotEnoughValues(name.clone()));
                }
                if values.len() > size as usize {
                    return Err(WitnessError::TooManyValues(name.clone()));
                }
            }
            for (i, v) in values.into_iter().enumerate() {
                // The value is below the prime, which takes n32 words.
                let digits = Zeroizing::new(to_field(v, &self.prime)?.to_u32_digits());
                let mut words = Zeroizing::new(vec![0u32; self.n32]);
                words
                    .iter_mut()
                    .zip(digits.iter())
                    .for_each(|(w, d)| *w = *d);
                for (j, w) in words.iter().enumerate() {
                    self.write
                        .call(&mut *store, (j as i32, *w as i32))
                        .map_err(|e| call_err(e, false))?;
                }
                self.set_input
                    .call(&mut *store, (msb, lsb, i as i32))
                    .map_err(|e| call_err(e, true))?;
                set += 1;
            }
        }
        let total = self
            .input_size
            .call(&mut *store, ())
            .map_err(|e| call_err(e, false))? as u32;
        if set < total {
            return Err(WitnessError::NotAllInputsSet { set, total });
        }

        let n = self
            .witness_size
            .call(&mut *store, ())
            .map_err(|e| call_err(e, false))?;
        // Every wire is a signal in the module's memory, so the memory bounds the count.
        let held = self
            .memory
            .map_or(usize::MAX, |m| m.data_size(&*store) / (4 * self.n32));
        let n = usize::try_from(n)
            .ok()
            .filter(|n| *n <= held)
            .ok_or_else(|| {
                WitnessError::Malformed(format!(
                    "the module reports a witness of {n} wires, more than its memory holds"
                ))
            })?;
        let mut w = Partial(Vec::new());
        w.0.try_reserve_exact(n).map_err(|_| {
            WitnessError::Malformed(format!("a witness of {n} wires does not fit in memory"))
        })?;
        let mut limbs = Zeroizing::new(vec![0u32; self.n32]);
        for i in 0..n {
            self.get_witness
                .call(&mut *store, i as i32)
                .map_err(|e| call_err(e, false))?;
            match (self.shared, self.memory) {
                (Some(at), Some(mem)) => {
                    let bytes = mem
                        .data(&*store)
                        .get(at..at + 4 * self.n32)
                        .ok_or_else(|| {
                            WitnessError::Wasm(
                                "the shared buffer lies outside the module's memory".into(),
                            )
                        })?;
                    for (l, b) in limbs.iter_mut().zip(bytes.as_chunks::<4>().0) {
                        *l = u32::from_le_bytes(*b);
                    }
                }
                _ => {
                    for (j, l) in limbs.iter_mut().enumerate() {
                        *l = self
                            .read
                            .call(&mut *store, j as i32)
                            .map_err(|e| call_err(e, false))? as u32;
                    }
                }
            }
            let mut big = F::BigInt::default();
            for (k, pair) in limbs.chunks(2).enumerate() {
                big.as_mut()[k] = pair[0] as u64 | (pair.get(1).copied().unwrap_or(0) as u64) << 32;
            }
            let x = F::from_bigint(big).ok_or_else(|| {
                WitnessError::Malformed(format!(
                    "wire {i} of the witness is not below the field's prime"
                ))
            })?;
            w.0.push(x);
        }
        if w.0.first() != Some(&F::from(1u64)) {
            return Err(WitnessError::Malformed("witness[0] is not 1".into()));
        }
        Ok(std::mem::take(&mut w.0))
    }
}

/// A witness being read out of the module, zeroed if it is dropped before it is handed
/// over: on every error between its first wire and its last check.
struct Partial<F: Zeroize>(Vec<F>);

impl<F: Zeroize> Drop for Partial<F> {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

fn typed<P, R>(
    store: &mut Store<Host>,
    inst: &Instance,
    name: &str,
) -> Result<TypedFunc<P, R>, WitnessError>
where
    P: wasmtime::WasmParams,
    R: wasmtime::WasmResults,
{
    inst.get_typed_func::<P, R>(&mut *store, name)
        .map_err(|e| WitnessError::Unsupported(format!("not a circom 2 module: {name}: {e:#}")))
}

/// An export of the calling instance, from inside a host function.
fn export<P, R>(caller: &mut Caller<'_, Host>, name: &str) -> wasmtime::Result<TypedFunc<P, R>>
where
    P: wasmtime::WasmParams,
    R: wasmtime::WasmResults,
{
    caller
        .get_export(name)
        .and_then(|e| e.into_func())
        .ok_or_else(|| wasmtime::Error::msg(format!("the module does not export {name}")))?
        .typed::<P, R>(&*caller)
}

/// `getMessage`: `getMessageChar` until it returns 0, one UTF-16 unit each, at most
/// [`MAX_MESSAGE`] of them.
fn message(caller: &mut Caller<'_, Host>) -> wasmtime::Result<String> {
    let next = export::<(), i32>(caller, "getMessageChar")?;
    let mut units = Vec::new();
    loop {
        let c = next.call(&mut *caller, ())?;
        if c == 0 {
            break;
        }
        if units.len() == MAX_MESSAGE {
            return Err(too_long());
        }
        units.push(c as u16);
    }
    Ok(String::from_utf16_lossy(&units))
}

/// `m` added to the line or error text being assembled, after a space if `spaced` and it
/// is not empty, while the whole is at most [`MAX_MESSAGE`] bytes.
fn append(line: &mut String, m: &str, spaced: bool) -> wasmtime::Result<()> {
    let space = spaced && !line.is_empty();
    if line.len() + usize::from(space) + m.len() > MAX_MESSAGE {
        return Err(too_long());
    }
    if space {
        line.push(' ');
    }
    line.push_str(m);
    Ok(())
}

fn too_long() -> wasmtime::Error {
    wasmtime::Error::msg(format!(
        "the module's message is longer than {MAX_MESSAGE} characters"
    ))
}

/// `getFieldNumLen32`, refused unless it is 1 to [`MAX_N32`].
fn field_words(n32: i32) -> Result<usize, String> {
    usize::try_from(n32)
        .ok()
        .filter(|n| (1..=MAX_N32).contains(n))
        .ok_or_else(|| format!("the module reports field elements of {n32} 32-bit words"))
}

fn wasm_err(e: wasmtime::Error) -> WitnessError {
    WitnessError::Wasm(format!("{e:#}"))
}

/// A failed call into the module. An exception thrown inside `setInputSignal` reaches
/// snarkjs through `throw new Error(err)`, which prefixes its text with `Error: `.
fn call_err(e: wasmtime::Error, in_set_input: bool) -> WitnessError {
    let wrap = if in_set_input { "Error: " } else { "" };
    if let Some(t) = e.downcast_ref::<Thrown>() {
        return WitnessError::Circuit {
            code: t.code,
            message: format!("{wrap}{}", t.message),
        };
    }
    match e.downcast_ref::<wasmtime::Trap>() {
        Some(wasmtime::Trap::Interrupt) => WitnessError::Wasm(format!(
            "{wrap}RuntimeError: the witness ran past its time limit"
        )),
        Some(trap) => WitnessError::Wasm(format!("{wrap}RuntimeError: {trap}")),
        None => WitnessError::Wasm(format!("{wrap}{e:#}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cold cache, a warm one and a corrupt entry all compute the uncached witness, and
    /// the corrupt entry is replaced; so does a module compiled for a time limit.
    #[test]
    fn the_compile_cache_gives_the_same_witness() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts");
        let dir = root.join("tiny_mul");
        let wasm = dir.join("circuit_js/circuit.wasm");
        let Ok(bytes) = std::fs::read(&wasm) else {
            eprintln!("SKIPPED: missing {}", wasm.display());
            return;
        };
        let input = Input::from_json_str(&std::fs::read_to_string(dir.join("input.json")).unwrap())
            .unwrap();
        let cache = std::env::temp_dir().join(format!("snarkrs-wasm-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        std::fs::create_dir_all(&cache).unwrap();
        let entry = cache.join(format!(
            "{}.cwasm",
            cache_key(&engine(false).unwrap(), &bytes)
        ));
        let want = WitnessCalculator::compiled(&bytes, None, None)
            .unwrap()
            .calculate(&input)
            .unwrap();
        let timed = WitnessCalculator::compiled(&bytes, None, Some(Duration::from_secs(600)))
            .unwrap()
            .calculate(&input)
            .unwrap();
        assert_eq!(timed, want);
        for case in ["cold", "warm", "corrupt"] {
            if case == "corrupt" {
                std::fs::write(&entry, b"not a module").unwrap();
            }
            let got = WitnessCalculator::compiled(&bytes, Some(&cache), None)
                .unwrap()
                .calculate(&input)
                .unwrap();
            assert_eq!(got, want, "{case}");
            assert!(std::fs::metadata(&entry).unwrap().len() > 64, "{case}");
        }
        std::fs::remove_dir_all(&cache).unwrap();
    }

    /// Another circuit's compiled module at the entry's name, as a symlink, as a file others
    /// can write and as a second name for a file, is compiled over rather than run, and the
    /// entry left behind is this run's own.
    #[cfg(unix)]
    #[test]
    fn a_cache_entry_nobody_vouches_for_is_compiled_over() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts");
        let dir = root.join("tiny_mul");
        let (Ok(bytes), Ok(other)) = (
            std::fs::read(dir.join("circuit_js/circuit.wasm")),
            std::fs::read(root.join("js_1x1_d8/circuit_js/circuit.wasm")),
        ) else {
            eprintln!("SKIPPED: missing bench/artifacts");
            return;
        };
        let input = Input::from_json_str(&std::fs::read_to_string(dir.join("input.json")).unwrap())
            .unwrap();
        let want = WitnessCalculator::compiled(&bytes, None, None)
            .unwrap()
            .calculate(&input)
            .unwrap();
        let engine = engine(false).unwrap();
        let planted = Module::new(&engine, &other).unwrap().serialize().unwrap();
        let scratch =
            std::env::temp_dir().join(format!("snarkrs-wasm-untrusted-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        let cache = scratch.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o700)).unwrap();
        let elsewhere = scratch.join("elsewhere.cwasm");
        let entry = cache.join(format!("{}.cwasm", cache_key(&engine, &bytes)));
        for case in ["symlink", "group-writable", "world-writable", "hard link"] {
            let _ = std::fs::remove_file(&entry);
            let _ = std::fs::remove_file(&elsewhere);
            std::fs::write(&elsewhere, &planted).unwrap();
            std::fs::set_permissions(&elsewhere, std::fs::Permissions::from_mode(0o600)).unwrap();
            match case {
                "symlink" => std::os::unix::fs::symlink(&elsewhere, &entry).unwrap(),
                "hard link" => std::fs::hard_link(&elsewhere, &entry).unwrap(),
                _ => {
                    std::fs::rename(&elsewhere, &entry).unwrap();
                    let mode = if case == "group-writable" {
                        0o620
                    } else {
                        0o602
                    };
                    std::fs::set_permissions(&entry, std::fs::Permissions::from_mode(mode))
                        .unwrap();
                }
            }
            let got = WitnessCalculator::compiled(&bytes, Some(&cache), None)
                .unwrap()
                .calculate(&input);
            assert_eq!(got.ok().as_ref(), Some(&want), "{case}");
            let meta = std::fs::symlink_metadata(&entry).unwrap();
            assert!(meta.is_file(), "{case}");
            assert_eq!(meta.mode() & 0o777, 0o600, "{case}");
            assert_eq!(meta.nlink(), 1, "{case}");
        }
        std::fs::remove_dir_all(&scratch).unwrap();
    }

    /// The cache directory is refused as a symlink to a directory and when others can write
    /// it, and taken when it is this user's alone.
    #[cfg(unix)]
    #[test]
    fn a_cache_directory_others_can_write_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let scratch =
            std::env::temp_dir().join(format!("snarkrs-wasm-cache-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();
        let made = scratch.join("made");
        assert_eq!(private_dir(made.clone()), Some(made.clone()));
        let link = scratch.join("link");
        std::os::unix::fs::symlink(&made, &link).unwrap();
        assert_eq!(private_dir(link), None);
        let open = scratch.join("open");
        std::fs::create_dir(&open).unwrap();
        for mode in [0o770, 0o707, 0o777] {
            std::fs::set_permissions(&open, std::fs::Permissions::from_mode(mode)).unwrap();
            assert_eq!(private_dir(open.clone()), None, "{mode:o}");
        }
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o750)).unwrap();
        assert_eq!(private_dir(open.clone()), Some(open));
        std::fs::remove_dir_all(&scratch).unwrap();
    }

    /// Off unix no cache directory is taken and no entry is read back, not even this
    /// build's own module under its own key.
    #[cfg(not(unix))]
    #[test]
    fn off_unix_the_cache_is_never_used() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts");
        let Ok(bytes) = std::fs::read(root.join("tiny_mul/circuit_js/circuit.wasm")) else {
            eprintln!("SKIPPED: missing bench/artifacts");
            return;
        };
        let cache =
            std::env::temp_dir().join(format!("snarkrs-wasm-off-unix-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        std::fs::create_dir_all(&cache).unwrap();
        assert_eq!(private_dir(cache.clone()), None);
        let engine = engine(false).unwrap();
        let entry = cache.join(format!("{}.cwasm", cache_key(&engine, &bytes)));
        std::fs::write(
            &entry,
            Module::new(&engine, &bytes).unwrap().serialize().unwrap(),
        )
        .unwrap();
        assert!(open_cached(&entry).is_none());
        std::fs::remove_dir_all(&cache).unwrap();
    }

    /// What a hand-built circom-shaped module does differently from a good one.
    #[derive(Clone, Copy, Default)]
    struct Fake {
        n32: i32,
        witness_size: i32,
        /// `init` loops forever.
        spins: bool,
        /// `init` hands over a message that never ends, then throws.
        chatters: bool,
        tables: u32,
    }

    /// A module with circom 2.1's exports over BN254's prime: `readSharedRWMemory(j)` reads
    /// word `j` of memory, which holds the prime and then zeros, and `getWitness` does
    /// nothing, so the first wire it reports is the prime itself.
    fn fake(f: Fake) -> Vec<u8> {
        use wasm_encoder::{
            CodeSection, ConstExpr, DataSection, EntityType, ExportKind, ExportSection, Function,
            FunctionSection, ImportSection, Instruction as I, MemArg, MemorySection, MemoryType,
            RefType, TableSection, TableType, TypeSection, ValType,
        };
        let i32s = |n: usize| vec![ValType::I32; n];
        let mut types = TypeSection::new();
        for (params, results) in [(0, 1), (0, 0), (1, 1), (2, 0), (1, 0), (3, 0)] {
            types.ty().function(i32s(params), i32s(results));
        }
        let mut imports = ImportSection::new();
        imports.import("runtime", "printErrorMessage", EntityType::Function(1));
        imports.import("runtime", "exceptionHandler", EntityType::Function(4));
        let konst = |v: i32| vec![I::I32Const(v)];
        let init = if f.spins {
            vec![I::Loop(wasm_encoder::BlockType::Empty), I::Br(0), I::End]
        } else if f.chatters {
            vec![I::Call(0), I::I32Const(4), I::Call(1)]
        } else {
            vec![]
        };
        let load = vec![
            I::LocalGet(0),
            I::I32Const(4),
            I::I32Mul,
            I::I32Load(MemArg {
                offset: 0,
                align: 2,
                memory_index: 0,
            }),
        ];
        // (name, type, body), from function 2 on.
        let funcs: Vec<(&str, u32, Vec<I>)> = vec![
            ("getVersion", 0, konst(2)),
            ("getMinorVersion", 0, konst(1)),
            ("getPatchVersion", 0, konst(0)),
            ("getFieldNumLen32", 0, konst(f.n32)),
            ("getRawPrime", 1, vec![]),
            ("readSharedRWMemory", 2, load),
            ("writeSharedRWMemory", 3, vec![]),
            ("init", 4, init),
            ("setInputSignal", 5, vec![]),
            ("getInputSize", 0, konst(0)),
            ("getWitnessSize", 0, konst(f.witness_size)),
            ("getWitness", 4, vec![]),
            ("getMessageChar", 0, konst(0x61)),
        ];
        let mut functions = FunctionSection::new();
        let mut exports = ExportSection::new();
        let mut code = CodeSection::new();
        for (i, (name, ty, body)) in funcs.iter().enumerate() {
            functions.function(*ty);
            exports.export(name, ExportKind::Func, 2 + i as u32);
            let mut func = Function::new([]);
            for ins in body {
                func.instruction(ins);
            }
            func.instruction(&I::End);
            code.function(&func);
        }
        exports.export("memory", ExportKind::Memory, 0);
        let mut tables = TableSection::new();
        for _ in 0..f.tables {
            tables.table(TableType {
                element_type: RefType::FUNCREF,
                table64: false,
                minimum: 1,
                maximum: None,
                shared: false,
            });
        }
        let mut memories = MemorySection::new();
        memories.memory(MemoryType {
            minimum: 1,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });
        let prime = Fr::MODULUS.to_bytes_le();
        let mut data = DataSection::new();
        data.active(0, &ConstExpr::i32_const(0), prime);
        let mut m = wasm_encoder::Module::new();
        m.section(&types).section(&imports).section(&functions);
        if f.tables > 0 {
            m.section(&tables);
        }
        m.section(&memories)
            .section(&exports)
            .section(&code)
            .section(&data);
        m.finish()
    }

    fn fake_error(f: Fake) -> String {
        let limit = f.spins.then_some(Duration::from_millis(300));
        let calc = WitnessCalculator::compiled(&fake(f), None, limit).unwrap();
        calc.calculate(&Input::from_json_str("{}").unwrap())
            .unwrap_err()
            .to_string()
    }

    /// A module that runs forever is stopped at its time limit, and one whose sizes or
    /// messages are out of bounds is an error, where each was a hang, an abort or an
    /// allocation without end.
    #[test]
    fn a_module_out_of_bounds_is_an_error() {
        let good = Fake {
            n32: 8,
            witness_size: 1,
            ..Fake::default()
        };
        // The baseline: the module runs to its first wire, which is the prime.
        let e = fake_error(good);
        assert!(e.contains("wire 0 of the witness is not below"), "{e}");

        let started = std::time::Instant::now();
        let e = fake_error(Fake {
            spins: true,
            ..good
        });
        assert!(e.contains("time limit"), "{e}");
        assert!(started.elapsed() < Duration::from_secs(10));

        for n32 in [-1, 0, 65, i32::MAX] {
            let e = fake_error(Fake { n32, ..good });
            assert!(e.contains(&format!("{n32} 32-bit words")), "{n32}: {e}");
        }
        // Two zero words over the prime pass the prime check, and would not fit Fr.
        let e = fake_error(Fake { n32: 10, ..good });
        assert!(e.contains("its prime's take 8"), "{e}");

        // One page of memory holds 2,048 wires of 8 words.
        assert!(fake_error(Fake {
            witness_size: 2048,
            ..good
        })
        .contains("wire 0"));
        for witness_size in [2049, -1, i32::MIN] {
            let e = fake_error(Fake {
                witness_size,
                ..good
            });
            assert!(
                e.contains("more than its memory holds"),
                "{witness_size}: {e}"
            );
        }

        let e = fake_error(Fake {
            chatters: true,
            ..good
        });
        assert!(e.contains("longer than"), "{e}");

        assert!(fake_error(Fake { tables: 1, ..good }).contains("wire 0"));
        let e = fake_error(Fake { tables: 2, ..good });
        assert!(e.contains("table"), "{e}");
    }

    /// Every wire of a partial witness is zeroed when it drops on an error, and none of a
    /// witness handed over is.
    #[test]
    fn a_partial_witness_is_zeroed_unless_handed_over() {
        use std::sync::atomic::AtomicUsize;
        struct Probe(Arc<AtomicUsize>);
        impl Zeroize for Probe {
            fn zeroize(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let zeroed = Arc::new(AtomicUsize::new(0));
        let wires = || (0..3).map(|_| Probe(zeroed.clone())).collect::<Vec<_>>();
        drop(Partial(wires()));
        assert_eq!(zeroed.load(Ordering::Relaxed), 3);
        let mut w = Partial(wires());
        let handed = std::mem::take(&mut w.0);
        drop(w);
        assert_eq!(zeroed.load(Ordering::Relaxed), 3);
        assert_eq!(handed.len(), 3);
    }
}
