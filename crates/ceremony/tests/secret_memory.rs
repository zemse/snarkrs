//! No byte of a contribution's secrets is left in the process, and while it runs every copy
//! of them is in locked memory.
//!
//! A test here works out the secrets of a contribution whose RNG it pins, hides them under a
//! mask, and runs the contribution in a process of its own, which searches all of its
//! writable memory for eight consecutive bytes of any of them: the OS bytes, the entropy
//! text, the digest, the stream's key and output, tau, alpha, beta or delta, 1/delta, and
//! every scalar a point is multiplied by, canonical and Montgomery, each limb in both byte
//! orders. The search runs beside the contribution, where a copy is a failure unless the
//! system says its page is wired, and once more after it, where any copy is. It has to find
//! a copy put there on purpose, so a search that sees nothing is not taken for a clean one.

#![cfg(unix)]

mod multiplier {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/multiplier.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ark_ff::{AdditiveGroup, Field, PrimeField};
use snarkrs_ceremony::memory::{MemoryReport, SecretMemory};
use snarkrs_ceremony::progress::{ContributeOptions, Progress, ProgressSink};
use snarkrs_ceremony::transcript::{blake2b512, fr_from_rng, rng_from_entropy_with};
use snarkrs_ceremony::{
    bellman, challenge, contribute, phase1, setup, CeremonyCurve, CeremonyError, KeySource,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::secmem::Locked;
use snarkrs_field::Bn254;
use snarkrs_msm::KeyScale;

/// Over every secret this file holds itself.
const MASK: u64 = 0x5bd1_e995_9e37_79b9;

/// Phase 1's, for a key scale long enough to search beside.
const POWER: u32 = 11;
const TEXT: &[u8] = b"jq7XzR0vWkP4mHs9TbLcEu2YdNf6GaQo8iVx3KrJw5MtZp1";
const CASE: &str = "SNARKRS_SECRET_MEMORY_CASE";

fn os_bytes() -> [u8; 64] {
    core::array::from_fn(|i| (i as u8).wrapping_mul(151) ^ 0xa7)
}

// ---------------------------------------------------------------------------
// The secrets, in the parent
// ---------------------------------------------------------------------------

/// `x`'s limbs, canonical and Montgomery.
fn limbs<C: CeremonyCurve>(x: &C::ScalarField) -> [u64; 8] {
    let (c, m) = (x.into_bigint().0, x.0 .0);
    core::array::from_fn(|i| if i < 4 { c[i] } else { m[i - 4] })
}

/// Everything the search looks for, masked: the seed, and what a key of `phase` 1 or 2 drawn
/// from it multiplies the points of a file of `n` powers by.
fn needles<C: CeremonyCurve>(phase: u8, n: usize) -> Vec<u64> {
    let (os, text) = (os_bytes(), std::str::from_utf8(TEXT).unwrap());
    let mut out = Vec::new();
    let mut words = |b: &[u8], step: usize| {
        for w in b.windows(8).step_by(step) {
            out.push(u64::from_le_bytes(w.try_into().unwrap()));
        }
    };
    let digest = blake2b512(&[&os[..], TEXT].concat());
    let mut key = digest;
    key.as_chunks_mut::<4>()
        .0
        .iter_mut()
        .for_each(|w| w.reverse());
    words(&os, 8);
    words(TEXT, 1);
    words(&digest, 8);
    words(&key[..32], 8);

    // The words of the stream that became scalars, and those drawn and refused before them.
    let mut rng = rng_from_entropy_with(&os, text);
    let keys: Vec<C::ScalarField> = (0..if phase == 1 { 3 } else { 1 })
        .map(|_| fr_from_rng::<C>(&mut rng))
        .collect();
    let mut stream = rng_from_entropy_with(&os, text);
    for k in &keys {
        loop {
            let w: [u32; 8] = core::array::from_fn(|_| stream.next_u32());
            for p in w.chunks(2) {
                out.push(u64::from(p[1]) << 32 | u64::from(p[0]));
                out.push(u64::from(p[0]) << 32 | u64::from(p[1]));
            }
            if w[1] == limbs::<C>(k)[4] as u32 {
                break;
            }
        }
    }

    let mut scalar = |x: &C::ScalarField| {
        for l in limbs::<C>(x) {
            out.extend([l, l.swap_bytes()]);
        }
    };
    if phase == 1 {
        let tau = keys[0];
        let mut t = tau;
        for _ in 1..2 * n {
            scalar(&t);
            t *= tau;
        }
        for first in &keys[1..] {
            let mut t = *first;
            for _ in 0..n {
                scalar(&t);
                t *= tau;
            }
        }
    } else {
        scalar(&keys[0]);
        scalar(&keys[0].inverse().unwrap());
    }
    assert!(keys.iter().all(|k| *k != C::ScalarField::ZERO));
    // A limb this short is no evidence of anything.
    out.retain(|w| *w >> 40 != 0 && w.swap_bytes() >> 40 != 0);
    out.iter_mut().for_each(|w| *w ^= MASK);
    out.sort_unstable();
    out.dedup();
    out
}

// ---------------------------------------------------------------------------
// The search, in the child
// ---------------------------------------------------------------------------

/// A mapping of this process it may write: where, how long, whether its pages are locked.
type Map = (usize, usize, bool);

#[cfg(target_os = "linux")]
mod os {
    use super::Map;

    pub fn maps() -> Vec<Map> {
        let text = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let mut out: Vec<Map> = Vec::new();
        let mut writable = false;
        for line in text.lines() {
            let first = line.split(' ').next().unwrap();
            if let Some((a, b)) = first.split_once('-') {
                if let (Ok(a), Ok(b)) = (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16))
                {
                    writable = line[first.len()..].trim_start().starts_with("rw");
                    if writable {
                        out.push((a, b - a, false));
                    }
                }
            } else if let Some(flags) = line.strip_prefix("VmFlags:") {
                if writable {
                    out.last_mut().unwrap().2 = flags.split(' ').any(|f| f == "lo");
                }
            }
        }
        out
    }

    pub fn backed(_: usize, _: usize) -> bool {
        true
    }

    pub fn read(at: usize, into: &mut [u8]) -> bool {
        use std::os::unix::fs::FileExt;
        thread_local!(static MEM: std::fs::File = std::fs::File::open("/proc/self/mem").unwrap());
        MEM.with(|m| m.read_exact_at(into, at as u64).is_ok())
    }
}

#[cfg(target_vendor = "apple")]
mod os {
    use super::Map;

    extern "C" {
        fn mach_task_self() -> u32;
        fn mach_vm_region(
            task: u32,
            at: *mut u64,
            len: *mut u64,
            flavor: i32,
            info: *mut i32,
            count: *mut u32,
            object: *mut u32,
        ) -> i32;
        fn mach_vm_read_overwrite(task: u32, at: u64, len: u64, to: u64, got: *mut u64) -> i32;
    }

    /// Pages of the mapping at `at` that hold anything of this process, in RAM or in swap: the
    /// third and fifth of `vm_region_extended_info`'s nine words, and none for a file no page
    /// of which was written to, by the sixth and a byte of the eighth. Metal reserves
    /// gigabytes, and maps its cache of compiled shaders.
    fn pages(mut at: u64) -> i32 {
        let (mut len, mut info, mut count, mut object) = (0u64, [0i32; 9], 9u32, 0u32);
        // SAFETY: as in `maps`.
        let e = unsafe {
            mach_vm_region(
                mach_task_self(),
                &mut at,
                &mut len,
                13,
                info.as_mut_ptr(),
                &mut count,
                &mut object,
            )
        };
        match e {
            0 if info[7] >> 16 & 0xff != 0 && info[4] + info[5] == 0 => 0,
            0 => info[2] + info[4],
            _ => 1,
        }
    }

    /// `vm_region_basic_info_64`: the protection is its first word and the count of `mlock`s
    /// the last half word of its nine.
    pub fn maps() -> Vec<Map> {
        let (mut at, mut out) = (0u64, Vec::new());
        loop {
            let (mut len, mut info, mut count, mut object) = (0u64, [0i32; 9], 9u32, 0u32);
            // SAFETY: every pointer is to a local of the size the call takes.
            let e = unsafe {
                mach_vm_region(
                    mach_task_self(),
                    &mut at,
                    &mut len,
                    9,
                    info.as_mut_ptr(),
                    &mut count,
                    &mut object,
                )
            };
            if e != 0 {
                return out;
            }
            if info[0] & 3 == 3 && pages(at) > 0 {
                out.push((at as usize, len as usize, info[8] as u32 & 0xffff != 0));
            }
            at += len;
        }
    }

    /// Whether any page of the `n` bytes at `at` is in RAM or in swap. The rest read as
    /// zeros, and Metal maps hundreds of gigabytes of those.
    pub fn backed(at: usize, n: usize) -> bool {
        let mut pages = [0 as libc::c_char; 1 << 9];
        // SAFETY: a flag a page, and `pages` has room for more than a step of the search has
        // of the smallest.
        let e = unsafe { libc::mincore((at as *const u8).cast(), n, pages.as_mut_ptr()) };
        // `MINCORE_INCORE` and `MINCORE_PAGED_OUT`: others are set on pages with neither.
        e != 0 || pages.iter().any(|p| *p & 0x21 != 0)
    }

    pub fn read(at: usize, into: &mut [u8]) -> bool {
        let mut got = 0;
        // SAFETY: the kernel writes `into` and reports what it cannot read.
        let e = unsafe {
            mach_vm_read_overwrite(
                mach_task_self(),
                at as u64,
                into.len() as u64,
                into.as_mut_ptr() as u64,
                &mut got,
            )
        };
        e == 0 && got == into.len() as u64
    }
}

struct Search {
    masked: Vec<u64>,
    /// A bit for each value the top [`Self::TOP`] bits of a needle take.
    maybe: Vec<u64>,
    window: Vec<u8>,
}

impl Search {
    const STEP: usize = 1 << 20;
    const TOP: u32 = 24;

    /// The words either side of `at`, marked where they are needles, to tell by what else is
    /// there who wrote them.
    fn around(&self, at: usize) -> String {
        let mut b = [0u8; 384];
        os::read(at - 192, &mut b);
        let line = |(i, w): (usize, &[u8; 8])| {
            let w = u64::from_le_bytes(*w);
            let known = self.masked.binary_search(&(w ^ MASK)).is_ok();
            format!(
                "{:5} {w:016x} {}\n",
                i as i64 * 8 - 192,
                if known { "<" } else { "" }
            )
        };
        b.as_chunks::<8>().0.iter().enumerate().map(line).collect()
    }

    fn new(masked: Vec<u64>) -> Self {
        let mut maybe = vec![0u64; 1 << (Self::TOP - 6)];
        for m in &masked {
            let top = (m >> (64 - Self::TOP)) as usize;
            maybe[top / 64] |= 1 << (top % 64);
        }
        Search {
            masked,
            maybe,
            window: vec![0; Self::STEP + 7],
        }
    }

    /// Where the needles are outside this thread's stack and `self`: the address, the
    /// needle's index and whether the page is locked.
    fn run(&mut self) -> Vec<(usize, usize, bool)> {
        let mut found = Vec::new();
        let here = &raw const found as usize;
        let own = self.window.as_ptr() as usize;
        let own = own..own + self.window.len();
        for (at, len, locked) in os::maps() {
            if (at..at + len).contains(&here) {
                continue;
            }
            for from in (0..len).step_by(Self::STEP) {
                let n = (len - from).min(self.window.len());
                if !os::backed(at + from, n) {
                    continue;
                }
                if !os::read(at + from, &mut self.window[..n]) {
                    // A hole or a mapping gone since: page by page.
                    self.window.fill(0);
                    for p in (0..n).step_by(4096) {
                        let m = (n - p).min(4096);
                        let _ = os::read(at + from + p, &mut self.window[p..p + m]);
                    }
                }
                // Most of what is mapped is zeros nobody wrote; no needle is in those.
                let last = n.saturating_sub(7);
                let live = |p: &usize| self.window[*p..n.min(p + 4103)].iter().any(|b| *b != 0);
                let places = (0..last).step_by(4096).filter(live);
                for i in places.flat_map(|p| p..last.min(p + 4096)) {
                    let w = u64::from_le_bytes(self.window[i..i + 8].try_into().unwrap()) ^ MASK;
                    let top = (w >> (64 - Self::TOP)) as usize;
                    if self.maybe[top / 64] >> (top % 64) & 1 != 0 {
                        if let Ok(k) = self.masked.binary_search(&w) {
                            let where_ = at + from + i;
                            if !own.contains(&where_) {
                                found.push((where_, k, locked));
                            }
                        }
                    }
                }
            }
        }
        self.window.fill(0);
        found
    }
}

/// Whether `at` is in no mapping that is not locked: a search reads after it listed the
/// mappings, and where one was unlocked then, a locked one may have been made since.
fn moved(at: usize) -> bool {
    let maps = os::maps();
    let now = maps.iter().find(|m| (m.0..m.0 + m.1).contains(&at));
    now.is_none_or(|m| m.2)
}

/// The search on a thread of its own, whose stack it skips.
fn search(s: &mut Search) -> Vec<(usize, usize, bool)> {
    std::thread::scope(|t| t.spawn(|| s.run()).join().unwrap())
}

// ---------------------------------------------------------------------------
// The contributions
// ---------------------------------------------------------------------------

/// What the memory reports said, the last one kept.
#[derive(Default)]
struct Reports(Mutex<Option<MemoryReport>>);

impl Progress for Reports {
    fn phase(&self, _: &str, _: Option<u64>) {}
    fn advance(&self, _: u64) {}
    fn memory(&self, report: &MemoryReport) {
        *self.0.lock().unwrap() = Some(report.clone());
    }
}

fn run<C: CeremonyCurve>(
    command: &str,
    (from, to): (&Path, &Path),
    source: KeySource<'_>,
    key: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<(), CeremonyError> {
    match command {
        "ptau" => phase1::contribute_with::<C>(from, to, None, source, key, options).map(drop),
        "challenge" => {
            challenge::challenge_contribute_with::<C>(from, to, source, key, options).map(drop)
        }
        "zkey" => contribute::contribute_with::<C>(from, to, None, source, key, options).map(drop),
        "bellman" => {
            bellman::bellman_contribute_with::<C>(from, to, source, key, options).map(drop)
        }
        other => panic!("no command {other}"),
    }
}

/// The CPU engine and, on a Mac with the feature, the device's.
fn engine<C: Engines>(name: &str) -> Option<Box<dyn KeyScale<C>>> {
    match name {
        "cpu" => Some(Box::new(Cpu)),
        "metal" => C::metal(),
        other => panic!("no engine {other}"),
    }
}

struct Cpu;

impl<C: CeremonyCurve> KeyScale<C> for Cpu {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn apply_key_g1(
        &self,
        p: &mut [C::G1Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), snarkrs_msm::AccelError> {
        C::cpu_key_scale().apply_key_g1(p, first, inc)
    }
    fn apply_key_g2(
        &self,
        p: &mut [C::G2Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), snarkrs_msm::AccelError> {
        C::cpu_key_scale().apply_key_g2(p, first, inc)
    }
}

trait Engines: CeremonyCurve {
    const NAME: &'static str;
    fn metal() -> Option<Box<dyn KeyScale<Self>>>;
}

impl Engines for Bn254 {
    const NAME: &'static str = "bn254";
    fn metal() -> Option<Box<dyn KeyScale<Self>>> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let key = snarkrs_metal::MetalKeyScale::new().ok()?;
            Some(Box::new(key.with_secret(1, 300)))
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        None
    }
}

impl Engines for Bls12_381 {
    const NAME: &'static str = "bls12381";
    fn metal() -> Option<Box<dyn KeyScale<Self>>> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let key = snarkrs_metal::bls12_381::ceremony::BlsMetalCeremony::new().ok()?;
            Some(Box::new(key.with_min_points(1)))
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        None
    }
}

/// The child: `command engine curve ending from to needles`.
#[test]
fn child() {
    let Ok(case) = std::env::var(CASE) else {
        return;
    };
    let case: Vec<&str> = case.split('\n').collect();
    match case[2] {
        "bn254" => child_on::<Bn254>(&case),
        _ => child_on::<Bls12_381>(&case),
    }
}

fn child_on<C: Engines>(case: &[&str]) {
    let (command, ending) = (case[0], case[3]);
    let (from, to) = (Path::new(case[4]), Path::new(case[5]));
    let masked: Vec<u64> = std::fs::read(case[6])
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| u64::from_le_bytes(*w))
        .collect();
    let Some(key) = engine::<C>(case[1]) else {
        println!("no device");
        return;
    };
    let mut s = Search::new(masked);
    assert_eq!(search(&mut s), [], "the secrets are here before the run");

    // The seed as its masked bytes, unmasked into the memory under test.
    let hidden = std::fs::read(format!("{}.seed", case[6])).unwrap();
    let rng = {
        let seed = Locked::from_fn(hidden.len(), |i| {
            core::hint::black_box(hidden[i]) ^ MASK.to_le_bytes()[i % 8]
        });
        let (os, text) = seed.split_at(64);
        rng_from_entropy_with(os.try_into().unwrap(), std::str::from_utf8(text).unwrap())
    };

    let reports = Arc::new(Reports::default());
    let options = ContributeOptions::default()
        .with_progress(ProgressSink::shared(reports.clone()))
        .with_memory(SecretMemory::Locked);
    let over = AtomicBool::new(false);
    let [rounds, seen] = [const { AtomicU64::new(0) }; 2];
    let ran = std::thread::scope(|t| {
        t.spawn(|| {
            // The run waits for this thread, so one that fails takes the process with it.
            struct Bail;
            impl Drop for Bail {
                fn drop(&mut self) {
                    if std::thread::panicking() {
                        std::process::exit(101);
                    }
                }
            }
            let _bail = Bail;
            while !over.load(Ordering::Relaxed) {
                for (at, k, locked) in s.run() {
                    assert!(
                        locked || moved(at),
                        "needle {k} at {at:#x}, in memory that is not locked:\n{}",
                        s.around(at)
                    );
                    seen.fetch_add(1, Ordering::Relaxed);
                }
                rounds.fetch_add(1, Ordering::Relaxed);
            }
        });
        let key = Watched {
            key: key.as_ref(),
            rounds: &rounds,
            panics: ending == "panics",
        };
        let source = KeySource::Rng(rng);
        // The search's thread ends whatever becomes of the run.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run::<C>(command, (from, to), source, &key, &options)
        }));
        over.store(true, Ordering::Relaxed);
        match ran {
            Ok(r) => r.map_err(|e| e.to_string()),
            Err(_) => Err("panicked".to_string()),
        }
    });
    match ending {
        "done" => ran.unwrap(),
        _ => println!("refused: {}", ran.unwrap_err()),
    }
    assert_eq!(to.exists(), ending == "done");
    drop(key);

    let left = search(&mut s);
    let maps = os::maps();
    for (at, k, _) in &left {
        let map = maps.iter().find(|m| (m.0..m.0 + m.1).contains(at));
        eprintln!("needle {k} left at {at:#x}, in {map:x?}");
    }
    assert!(left.is_empty(), "{} copies left", left.len());

    let report = reports.0.lock().unwrap().clone().unwrap();
    assert!(report.failure.is_none(), "{report:?}");
    // The most locked at one time, which opening them already comes to.
    assert!(report.locked <= report.needed, "{report:?}");

    // The search can see: one limb put on the heap, and one in a static.
    let planted = vec![core::hint::black_box(s.masked[3]) ^ MASK; 1];
    static PLANTED: AtomicU64 = AtomicU64::new(0);
    PLANTED.store(core::hint::black_box(s.masked[5]) ^ MASK, Ordering::Relaxed);
    let found: Vec<usize> = search(&mut s).iter().map(|f| f.1).collect();
    assert!(found.contains(&3) && found.contains(&5), "{found:?}");
    drop((planted, PLANTED.swap(0, Ordering::Relaxed)));
    println!(
        "{} needles, {} rounds beside the run saw {} copies, all locked; {} KB locked of {} \
         KB said",
        s.masked.len(),
        rounds.load(Ordering::Relaxed),
        seen.load(Ordering::Relaxed),
        report.locked >> 10,
        report.needed >> 10,
    );
}

/// `key`, each call of it followed by a whole round of the search while the contribution
/// stands where the call returned, its key in hand; or by a panic.
struct Watched<'a, C: CeremonyCurve> {
    key: &'a dyn KeyScale<C>,
    rounds: &'a AtomicU64,
    panics: bool,
}

impl<C: CeremonyCurve> Watched<'_, C> {
    fn after(&self) {
        // The round under way may have been past the pages by now; the next has not.
        let seen = self.rounds.load(Ordering::Relaxed);
        while self.rounds.load(Ordering::Relaxed) < seen + 2 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(!self.panics, "an engine's bug");
    }
}

impl<C: CeremonyCurve> KeyScale<C> for Watched<'_, C> {
    fn name(&self) -> &'static str {
        self.key.name()
    }
    fn secret_megabytes(&self) -> usize {
        self.key.secret_megabytes()
    }
    fn secret_bytes(&self) -> usize {
        self.key.secret_bytes()
    }
    fn apply_key_g1(
        &self,
        _: &mut [C::G1Affine],
        _: C::ScalarField,
        _: C::ScalarField,
    ) -> Result<(), snarkrs_msm::AccelError> {
        unreachable!()
    }
    fn apply_key_g2(
        &self,
        _: &mut [C::G2Affine],
        _: C::ScalarField,
        _: C::ScalarField,
    ) -> Result<(), snarkrs_msm::AccelError> {
        unreachable!()
    }
    fn apply_secret_key_g1(
        &self,
        p: &mut [C::G1Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), snarkrs_msm::AccelError> {
        self.key.apply_secret_key_g1(p, first, inc)?;
        self.after();
        Ok(())
    }
    fn apply_secret_key_g2(
        &self,
        p: &mut [C::G2Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), snarkrs_msm::AccelError> {
        self.key.apply_secret_key_g2(p, first, inc)?;
        self.after();
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The parent
// ---------------------------------------------------------------------------

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-secret-memory-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run `command` on `from` in a child and hold it to `ending`. What it printed.
fn hunt<C: Engines>(dir: &Path, command: &str, engine: &str, ending: &str, from: &Path) -> String {
    let phase = if matches!(command, "ptau" | "challenge") {
        1
    } else {
        2
    };
    let list = dir.join(format!("{command}-{engine}-{ending}.needles"));
    let masked = needles::<C>(phase, 1 << POWER);
    let bytes: Vec<u8> = masked.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&list, bytes).unwrap();
    let hidden: Vec<u8> = (os_bytes().iter().chain(TEXT).enumerate())
        .map(|(i, b)| b ^ MASK.to_le_bytes()[i % 8])
        .collect();
    std::fs::write(format!("{}.seed", list.display()), hidden).unwrap();
    let to = dir.join(format!("{command}-{engine}-{ending}.out"));
    let case = [
        command,
        engine,
        C::NAME,
        ending,
        from.to_str().unwrap(),
        to.to_str().unwrap(),
        list.to_str().unwrap(),
    ];
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--nocapture", "--test-threads=1"])
        .env(CASE, case.join("\n"))
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success(),
        "{} {command} on {engine}, {ending}:\n{text}",
        C::NAME
    );
    // No stage of an output is left beside it either.
    let stages = std::fs::read_dir(dir)
        .unwrap()
        .filter(|f| {
            let name = f.as_ref().unwrap().file_name();
            name.to_string_lossy().contains("snarkrs-stage")
        })
        .count();
    assert_eq!(stages, 0);
    text
}

/// A ptau of [`POWER`] and the challenge exported from it.
fn phase1_files<C: CeremonyCurve>(dir: &Path) -> (PathBuf, PathBuf) {
    let (ptau, ch) = (dir.join("0.ptau"), dir.join("challenge"));
    phase1::ptau_new::<C>(POWER, &ptau).unwrap();
    challenge::export_challenge::<C>(&ptau, &ch).unwrap();
    (ptau, ch)
}

/// `file` with the bytes `at` from its end for `bytes.len()` replaced.
fn tampered(file: &Path, to: &Path, at: usize, bytes: &[u8]) {
    let mut b = std::fs::read(file).unwrap();
    let from = b.len() - at;
    b[from..from + bytes.len()].copy_from_slice(bytes);
    std::fs::write(to, b).unwrap();
}

/// `circuit_0000.zkey` as setup leaves it, and the `.mpcparams` exported from it.
fn phase2_files<C: CeremonyCurve>(dir: &Path) -> (PathBuf, PathBuf) {
    let (r1cs, ptau) = (dir.join("c.r1cs"), dir.join("p.ptau"));
    std::fs::write(&r1cs, multiplier::r1cs(C::ID)).unwrap();
    let (a, b) = (dir.join("a.ptau"), dir.join("b.ptau"));
    phase1::ptau_new::<C>(5, &a).unwrap();
    let source = KeySource::Rng(rng_from_entropy_with(&[9; 64], "another"));
    phase1::contribute::<C>(&a, &b, None, source, C::cpu_key_scale()).unwrap();
    snarkrs_ceremony::prepare::prepare_phase2::<C>(
        &b,
        &ptau,
        C::cpu_group_fft(),
        &Default::default(),
    )
    .unwrap();
    let (zkey, params) = (dir.join("0.zkey"), dir.join("0.mpcparams"));
    let msm = C::cpu_msm();
    setup::setup::<C>(&r1cs, &ptau, &zkey, &msm, &Default::default()).unwrap();
    bellman::export_bellman::<C>(&zkey, &params).unwrap();
    (zkey, params)
}

fn contributions<C: Engines>(engine: &str) {
    let dir = scratch(&format!("{}-{engine}", C::NAME));
    let (ptau, ch) = phase1_files::<C>(&dir);
    let (zkey, params) = phase2_files::<C>(&dir);
    for (command, from) in [
        ("ptau", &ptau),
        ("challenge", &ch),
        ("zkey", &zkey),
        ("bellman", &params),
    ] {
        let text = hunt::<C>(&dir, command, engine, "done", from);
        if text.contains("no device") {
            println!("skipping: no Metal device");
            break;
        }
        let line = text.lines().find(|l| l.contains("needles")).unwrap();
        println!("{} {command} {engine}: {line}", C::NAME);
    }
    // A point that must not meet the secret in the last section, after the others have, and
    // an engine that panics half way.
    let (bad, bad_ch) = (dir.join("bad.ptau"), dir.join("bad.challenge"));
    let zero = vec![0u8; C::SG2];
    // The last of betaTauG1: behind it are section 6, one G2 point, and 7, a count.
    let at = C::SG1 + 12 + C::SG2 + 16;
    tampered(&ptau, &bad, at, &zero[..C::SG1]);
    let refused = hunt::<C>(&dir, "ptau", engine, "refused", &bad);
    if !refused.contains("no device") {
        assert!(refused.contains("is the point at infinity"), "{refused}");
    }
    tampered(&ch, &bad_ch, C::SG2, &zero);
    let refused = hunt::<C>(&dir, "challenge", engine, "refused", &bad_ch);
    if !refused.contains("no device") {
        assert!(refused.contains("is the point at infinity"), "{refused}");
    }
    hunt::<C>(&dir, "ptau", engine, "panics", &ptau);
    hunt::<C>(&dir, "zkey", engine, "panics", &zkey);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn nothing_is_left_bn254() {
    contributions::<Bn254>("cpu");
}

#[test]
fn nothing_is_left_bls12_381() {
    contributions::<Bls12_381>("cpu");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn nothing_is_left_bn254_metal() {
    contributions::<Bn254>("metal");
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn nothing_is_left_bls12_381_metal() {
    contributions::<Bls12_381>("metal");
}
