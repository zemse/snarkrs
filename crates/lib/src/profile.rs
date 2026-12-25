//! What `snarkrs speed` measured on this machine, kept for `--backend auto`
//! ([`crate::auto`]): each command's seconds on each backend by size, and how sure they are.
//!
//! One JSON file of this user's: `$SNARKRS_SPEED_PROFILE`, else
//! `$XDG_CACHE_HOME/snarkrs-speed/profile.json`, else
//! `$HOME/.cache/snarkrs-speed/profile.json`, beside the witness calculator's module cache
//! and checked as that is: a directory and a regular file of this user's that nobody else
//! can write. `SNARKRS_SPEED_PROFILE=0` neither reads nor writes one, and off unix, where
//! nothing checks who owns it, there is none.
//!
//! It is read only on the machine that made it and by the same version of this crate
//! ([`Machine`]), and one that is missing, foreign, too large or not what [`Profile::parse`]
//! expects is no profile ([`Unread`]) and `auto` goes by its fixed rules. It chooses between backends that write the same
//! bytes, so a wrong one costs time and nothing else.

use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::{json, Map, Value};
use snarkrs_field::CurveId;

use crate::{auto, BackendKind};
use compare::Pick;

#[doc(hidden)]
pub mod compare;

/// Bumped when the file's layout or what its numbers mean changes.
const FORMAT: u64 = 1;

/// The largest file read. Both curves on four backends are about 20 KB.
const MAX_BYTES: u64 = 1 << 18;

/// The powers a command's seconds are kept at.
const POWERS: RangeInclusive<u32> = 8..=28;

/// A command `speed` times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Timed {
    PtauContribute,
    Prepare,
    Setup,
    ZkeyContribute,
    /// One proof a process.
    Prove,
    /// A proof on a key already loaded.
    WarmProof,
}

impl Timed {
    pub const ALL: [Timed; 6] = [
        Timed::PtauContribute,
        Timed::Prepare,
        Timed::Setup,
        Timed::ZkeyContribute,
        Timed::Prove,
        Timed::WarmProof,
    ];

    /// What `speed` prints and the file calls it.
    pub const fn name(self) -> &'static str {
        match self {
            Timed::PtauContribute => "powersoftau contribute",
            Timed::Prepare => "powersoftau prepare phase2",
            Timed::Setup => "groth16 setup",
            Timed::ZkeyContribute => "zkey contribute",
            Timed::Prove => "groth16 prove",
            Timed::WarmProof => "a proof, the key loaded",
        }
    }
}

/// What a profile is of: the machine and the build that made it.
#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    /// The version of snarkrs-lib, whose backends were measured.
    pub snarkrs: String,
    pub arch: String,
    pub cpu: String,
    pub threads: usize,
    pub gpus: Vec<String>,
    /// The backends compiled in.
    pub backends: Vec<BackendKind>,
}

impl Machine {
    /// This one, on a pool of `threads`.
    pub fn here(threads: usize) -> Self {
        Machine {
            snarkrs: env!("CARGO_PKG_VERSION").to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu: cpu_model().unwrap_or_default(),
            threads,
            gpus: gpus(),
            backends: BackendKind::ALL.into_iter().filter(|k| k.built()).collect(),
        }
    }

    /// The first thing `other` has another of.
    fn differs(&self, other: &Machine) -> Option<&'static str> {
        [
            (self.snarkrs != other.snarkrs, "snarkrs version"),
            (self.backends != other.backends, "build's backends"),
            (self.arch != other.arch, "architecture"),
            (self.cpu != other.cpu, "CPU"),
            (self.gpus != other.gpus, "GPU"),
            (self.threads != other.threads, "thread count"),
        ]
        .into_iter()
        .find_map(|(differs, what)| differs.then_some(what))
    }

    /// What a profile of this one differs from `here` in, its backends as `serves` says.
    fn foreign(&self, mut here: Machine, serves: Serves) -> Option<&'static str> {
        if serves(&here.backends, &self.backends) {
            here.backends.clone_from(&self.backends);
        }
        self.differs(&here)
    }

    fn to_json(&self) -> Value {
        let backends: Vec<_> = self.backends.iter().map(BackendKind::as_str).collect();
        json!({
            "snarkrs": self.snarkrs,
            "arch": self.arch,
            "cpu": self.cpu,
            "threads": self.threads,
            "gpus": self.gpus,
            "backends": backends,
        })
    }

    fn parse(v: &Value) -> Option<Self> {
        let text = |key: &str| Some(v.get(key)?.as_str()?.to_string());
        let list = |key: &str| -> Option<Vec<&str>> {
            v.get(key)?.as_array()?.iter().map(Value::as_str).collect()
        };
        Some(Machine {
            snarkrs: text("snarkrs")?,
            arch: text("arch")?,
            cpu: text("cpu")?,
            threads: v.get("threads")?.as_u64()?.try_into().ok()?,
            gpus: list("gpus")?.into_iter().map(String::from).collect(),
            backends: list("backends")?
                .into_iter()
                .map(BackendKind::from_name)
                .collect::<Option<_>>()?,
        })
    }
}

/// The CPU's model name.
fn cpu_model() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        sysctl(c"machdep.cpu.brand_string")
    }
    #[cfg(not(target_os = "macos"))]
    {
        cpuinfo_model(&std::fs::read_to_string("/proc/cpuinfo").ok()?)
    }
}

/// A string the system keeps under `name`.
#[cfg(target_os = "macos")]
pub(crate) fn sysctl(name: &std::ffi::CStr) -> Option<String> {
    let mut text = [0u8; 256];
    let mut len = text.len();
    // SAFETY: `len` is the size of `text`, and sysctl writes no more than that.
    let failed = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            text.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    let text = text.get(..len).filter(|_| failed == 0)?;
    let text = String::from_utf8_lossy(text);
    Some(text.trim_end_matches('\0').trim().to_string())
}

/// The model of the first CPU in `/proc/cpuinfo`: x86's name, or Arm's part numbers.
#[cfg(any(test, not(target_os = "macos")))]
fn cpuinfo_model(info: &str) -> Option<String> {
    let first = info.split("\n\n").next()?;
    let field = |name: &str| {
        let mut lines = first.lines().filter_map(|l| l.split_once(':'));
        lines.find_map(|(key, value)| (key.trim() == name).then(|| value.trim().to_string()))
    };
    field("model name").or_else(|| {
        let parts = ["CPU implementer", "CPU part", "CPU variant"];
        Some(
            parts
                .map(&field)
                .into_iter()
                .collect::<Option<Vec<_>>>()?
                .join(" "),
        )
    })
}

/// The GPUs, named without opening a driver: the chip on Apple silicon, where Metal gives its
/// device the same name and takes 15 ms to, Metal's device on another Mac, and on Linux the
/// PCI ids of the display and 3D controllers, `10de:1eb8` for a T4.
fn gpus() -> Vec<String> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        cpu_model().into_iter().collect()
    }
    #[cfg(all(feature = "metal", target_os = "macos", not(target_arch = "aarch64")))]
    {
        use snarkrs_metal::objc2_metal::MTLDevice;
        let device = snarkrs_metal::mtl::system_default();
        device.map(|d| d.name().to_string()).into_iter().collect()
    }
    #[cfg(not(target_os = "macos"))]
    {
        pci_gpus(Path::new("/sys/bus/pci/devices"))
    }
    #[cfg(all(
        not(feature = "metal"),
        target_os = "macos",
        not(target_arch = "aarch64")
    ))]
    {
        Vec::new()
    }
}

#[cfg(any(test, not(target_os = "macos")))]
fn pci_gpus(devices: &Path) -> Vec<String> {
    let id = |dir: &Path, name: &str| {
        let text = std::fs::read_to_string(dir.join(name)).ok()?;
        Some(text.trim().trim_start_matches("0x").to_string())
    };
    let gpu = |entry: std::io::Result<std::fs::DirEntry>| {
        let dir = entry.ok()?.path();
        // Class 03 is a display controller, the T4's 0302 among them.
        id(&dir, "class").filter(|c| c.starts_with("03"))?;
        Some(format!("{}:{}", id(&dir, "vendor")?, id(&dir, "device")?))
    };
    let entries = std::fs::read_dir(devices).into_iter().flatten();
    let mut gpus: Vec<String> = entries.filter_map(gpu).collect();
    gpus.sort();
    gpus
}

/// A command's seconds on one backend.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    /// The least an idle machine may take, as a share of it: [`compare::Range::of`].
    pub sure: f64,
    /// The largest power that ran; `None` for what was worked out from a kernel's rate.
    pub ran: Option<u32>,
    /// At each of [`POWERS`].
    seconds: Vec<f64>,
}

impl Estimate {
    pub fn new(sure: f64, ran: Option<u32>, at: impl Fn(u32) -> f64) -> Self {
        // Four figures, which is more than was measured.
        let short = |x: f64| format!("{x:.3e}").parse().unwrap_or(x);
        Estimate {
            sure: short(sure.clamp(0.01, 1.0)),
            ran,
            seconds: POWERS.map(|p| short(at(p).max(1e-9))).collect(),
        }
    }

    /// The seconds at a size of `2^power`, which need not be whole: between two powers the
    /// time goes with the size. Under the smallest it is the smallest's, which is all fixed
    /// cost on a device; `None` past the largest.
    pub fn at(&self, power: f64) -> Option<f64> {
        let x = power - f64::from(*POWERS.start());
        if x <= 0.0 {
            return self.seconds.first().copied();
        }
        let below = x.floor();
        let from = *self.seconds.get(below as usize)?;
        let share = (x - below).exp2() - 1.0;
        if share == 0.0 {
            return Some(from);
        }
        Some(from + share * (self.seconds.get(below as usize + 1)? - from))
    }

    fn to_json(&self) -> Value {
        json!({ "sure": self.sure, "ran": self.ran, "seconds": self.seconds })
    }

    fn parse(v: &Value) -> Option<Self> {
        let sure = v.get("sure")?.as_f64()?;
        let ran = match v.get("ran")? {
            Value::Null => None,
            p => Some(p.as_u64().filter(|p| *p <= 64)? as u32),
        };
        let seconds = v.get("seconds")?.as_array()?;
        let seconds: Vec<f64> = seconds.iter().map(Value::as_f64).collect::<Option<_>>()?;
        let sound = sure > 0.0
            && sure <= 1.0
            && seconds.len() == POWERS.count()
            && seconds.iter().all(|s| s.is_finite() && *s > 0.0);
        sound.then_some(Estimate { sure, ran, seconds })
    }
}

/// A command on one curve, every backend from the same run, the CPU's among them.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub curve: CurveId,
    pub timed: Timed,
    /// The run's `--seconds`.
    pub budget: f64,
    pub times: Vec<(BackendKind, Estimate)>,
}

/// What an [`Entry`] says of one size.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// The backend that wins by more than a tenth ([`compare::EVEN`]) however far off the runs may be.
    pub clear: Option<BackendKind>,
    /// The predicted seconds.
    pub times: Vec<(BackendKind, f64)>,
}

impl Verdict {
    /// `cpu 1.230 s, metal 0.410 s`.
    pub fn text(&self) -> String {
        let each = self.times.iter();
        let each = each.map(|(k, t)| format!("{} {t:.3} s", k.as_str()));
        each.collect::<Vec<_>>().join(", ")
    }
}

impl Entry {
    /// Which of `able` to run on at a size of `2^power`.
    /// `None` without the CPU and another to compare, or past the sizes kept.
    pub fn verdict(&self, power: f64, able: impl Fn(BackendKind) -> bool) -> Option<Verdict> {
        let able = self.times.iter().filter(|(k, _)| able(*k));
        let at = able.map(|(k, e)| Some((*k, e.at(power)?, e.sure)));
        let times: Vec<_> = at.collect::<Option<_>>()?;
        let seconds: Vec<_> = times.iter().map(|t| (t.0, t.1)).collect();
        let kinds = match Pick::of(&seconds) {
            Pick::Alone => return None,
            Pick::Even(_) => Vec::new(),
            Pick::Faster(kinds, _) => kinds,
        };
        let ran = self.times.iter().find(|t| t.0 == BackendKind::Cpu)?.1.ran;
        let margin = compare::margin(ran, power.max(0.0).ceil() as u32);
        let clear = compare::speedup(&times, margin).is_some_and(|by| !by.open());
        Some(Verdict {
            clear: kinds.first().copied().filter(|_| clear),
            times: seconds,
        })
    }

    /// Whether the runs agreed and had the cores: closer than a quarter between the best
    /// and the worst they allow, as a speedup is given as one figure.
    fn sure(&self) -> bool {
        let sure = self.times.iter().map(|t| t.1.sure);
        sure.product::<f64>() >= 0.8
    }

    /// Whether `self`, of an earlier run, is worth more than `new`: it is sure, and `new` is
    /// rough, was given less time or compares fewer backends.
    fn outranks(&self, new: &Entry) -> bool {
        let has = |k: &BackendKind| new.times.iter().any(|t| t.0 == *k);
        self.sure()
            && (!new.sure() || new.budget < self.budget || !self.times.iter().all(|(k, _)| has(k)))
    }
}

/// The file.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub machine: Machine,
    pub entries: Vec<Entry>,
}

impl Profile {
    pub fn get(&self, curve: CurveId, timed: Timed) -> Option<&Entry> {
        let mut entries = self.entries.iter();
        entries.find(|e| e.curve == curve && e.timed == timed)
    }

    /// `new` over what `self` has, and how many of its entries were kept over one of `new`'s
    /// ([`Entry::outranks`]).
    fn updated(mut self, new: Vec<Entry>) -> (Profile, usize) {
        let mut kept = 0;
        for new in new {
            let same = |e: &Entry| e.curve == new.curve && e.timed == new.timed;
            match self.entries.iter_mut().find(|e| same(e)) {
                Some(old) if old.outranks(&new) => kept += 1,
                Some(old) => *old = new,
                None => self.entries.push(new),
            }
        }
        (self, kept)
    }

    pub fn to_json(&self) -> Value {
        let curves = CurveId::ALL.iter().map(|curve| {
            let entries = self.entries.iter().filter(|e| e.curve == *curve);
            let entries = entries.map(|e| {
                let times = e.times.iter();
                let times = times.map(|(k, t)| (k.as_str().to_string(), t.to_json()));
                let entry = json!({
                    "budget": e.budget,
                    "backends": Value::Object(times.collect()),
                });
                (e.timed.name().to_string(), entry)
            });
            let entries: Map<_, _> = entries.collect();
            (curve.snarkjs_name().to_string(), Value::Object(entries))
        });
        json!({
            "format": FORMAT,
            "machine": self.machine.to_json(),
            "powers": [POWERS.start(), POWERS.end()],
            "curves": Value::Object(curves.collect()),
        })
    }

    /// The file's contents, or what is wrong with them.
    pub fn parse(bytes: &[u8]) -> Result<Profile, &'static str> {
        let v: Value = serde_json::from_slice(bytes).map_err(|_| "not JSON")?;
        if v.get("format").and_then(Value::as_u64) != Some(FORMAT) {
            return Err("of another format");
        }
        let machine = v.get("machine").and_then(Machine::parse);
        let machine = machine.ok_or("corrupt")?;
        let entries = parse_curves(&v).ok_or("corrupt")?;
        Ok(Profile { machine, entries })
    }
}

fn parse_curves(v: &Value) -> Option<Vec<Entry>> {
    if v.get("powers")? != &json!([POWERS.start(), POWERS.end()]) {
        return None;
    }
    let mut entries = Vec::new();
    for (curve, commands) in v.get("curves")?.as_object()? {
        let curve = CurveId::from_snarkjs_name(curve)?;
        for (name, entry) in commands.as_object()? {
            let mut times = Vec::new();
            // The CPU first, the others as `speed` orders them.
            for (kind, time) in entry.get("backends")?.as_object()? {
                times.push((BackendKind::from_name(kind)?, Estimate::parse(time)?));
            }
            times.sort_by_key(|t| BackendKind::ALL.iter().position(|k| *k == t.0));
            entries.push(Entry {
                curve,
                timed: Timed::ALL.into_iter().find(|t| t.name() == name)?,
                budget: entry.get("budget")?.as_f64()?,
                times,
            });
        }
    }
    // As `speed` orders them, which the object's keys do not say.
    entries.sort_by_key(|e| {
        let curve = CurveId::ALL.iter().position(|c| *c == e.curve);
        (curve, Timed::ALL.iter().position(|t| *t == e.timed))
    });
    Some(entries)
}

/// Where the profile is, and whether its directory is this module's to make; `None` when
/// there is none to read or write.
fn location() -> Option<(PathBuf, bool)> {
    let (path, own) = match std::env::var_os("SNARKRS_SPEED_PROFILE") {
        Some(v) if v == "0" => return None,
        Some(v) if !v.is_empty() => (v.into(), false),
        _ => {
            let cache = match std::env::var_os("XDG_CACHE_HOME") {
                Some(c) => PathBuf::from(c),
                None => PathBuf::from(std::env::var_os("HOME")?).join(".cache"),
            };
            (cache.join("snarkrs-speed/profile.json"), true)
        }
    };
    cfg!(unix).then_some((path, own))
}

/// Whether a build with the first backends goes by a profile of one with the second.
type Serves = fn(&[BackendKind], &[BackendKind]) -> bool;

const COVERS: Serves = |here, made| here.iter().all(|k| made.contains(k));
const SAME: Serves = |here, made| here == made;

/// Why there is no profile to go by.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Unread {
    /// `SNARKRS_SPEED_PROFILE=0`, no home directory or no unix.
    #[error("none, SNARKRS_SPEED_PROFILE=0 or no cache directory")]
    Off,
    /// No file at `path`, or not one that can be trusted or read.
    #[error("{why} ({})", path.display())]
    File { path: PathBuf, why: &'static str },
    /// Of another machine or build, by the first thing that differs.
    #[error(
        "ignored, of another {what}; run `snarkrs speed` again ({})",
        path.display()
    )]
    Foreign { path: PathBuf, what: &'static str },
}

impl Profile {
    /// The profile `snarkrs speed` left for this machine and version. One made by a build
    /// with more backends than this one serves too, since [`Entry::verdict`] is asked about
    /// the ones this build has. Its thread count is left to the caller to compare, whose pool
    /// may be of another size.
    pub fn load() -> Result<Profile, Unread> {
        Self::load_as(COVERS)
    }

    /// [`Self::load`] of a build with exactly this one's backends, which is what the
    /// `snarkrs` binary goes by.
    pub fn load_of_this_build() -> Result<Profile, Unread> {
        Self::load_as(SAME)
    }

    fn load_as(serves: Serves) -> Result<Profile, Unread> {
        let (path, _) = location().ok_or(Unread::Off)?;
        let profile = match read(&path) {
            Ok(profile) => profile,
            Err(why) => return Err(Unread::File { path, why }),
        };
        let here = Machine::here(profile.machine.threads);
        match profile.machine.foreign(here, serves) {
            Some(what) => Err(Unread::Foreign { path, what }),
            None => Ok(profile),
        }
    }
}

/// [`Profile::load`], read once a process.
pub fn current() -> Option<&'static Profile> {
    static READ: OnceLock<Option<Profile>> = OnceLock::new();
    READ.get_or_init(|| Profile::load().ok()).as_ref()
}

fn read(path: &Path) -> Result<Profile, &'static str> {
    use std::io::Read;
    let file = match open_private(path) {
        Ok(Some(file)) => file,
        Ok(None) => return Err("ignored, not a file of this user's that others cannot write"),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err("none, `snarkrs speed` makes one")
        }
        Err(_) => return Err("ignored, it does not open"),
    };
    let mut bytes = Vec::new();
    let read = file.take(MAX_BYTES + 1).read_to_end(&mut bytes);
    if read.is_err() || bytes.len() as u64 > MAX_BYTES {
        return Err("ignored, it does not read or is too large");
    }
    Profile::parse(&bytes).map_err(|_| "ignored, not a profile this version reads")
}

/// The file at `path`, opened without following a symlink and checked on the open file: a
/// regular file with one link, of this user's and writable by nobody else. `None` when it is
/// not that.
#[cfg(unix)]
fn open_private(path: &Path) -> std::io::Result<Option<std::fs::File>> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let file = std::fs::OpenOptions::new()
        .read(true)
        // Nonblocking, so a FIFO at the name does not hang the open.
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    Ok((meta.is_file() && private(&meta) && meta.nlink() == 1).then_some(file))
}

/// Off unix nothing checks who wrote it, so none is taken.
#[cfg(not(unix))]
fn open_private(_: &Path) -> std::io::Result<Option<std::fs::File>> {
    Ok(None)
}

/// This user's, and writable by nobody else.
#[cfg(unix)]
fn private(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: geteuid takes nothing and cannot fail.
    meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o022 == 0
}

/// What [`save`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Saved {
    /// Nothing: there is no profile to write ([`Unread::Off`]).
    Off,
    /// Nothing: no entry has a GPU backend beside the CPU, so there is nothing to choose
    /// between.
    NothingToCompare,
    /// Written, though of the `of` new entries `kept` lost to an earlier run's surer one.
    At {
        path: PathBuf,
        kept: usize,
        of: usize,
    },
}

/// A profile that could not be written.
#[derive(Debug, thiserror::Error)]
#[error("{}: {error}", path.display())]
pub struct SaveError {
    pub path: PathBuf,
    pub error: std::io::Error,
}

/// Keeps `new` for `auto`, with what an earlier run of this machine and build left that is
/// worth more. What `snarkrs speed` ends with.
pub fn save(new: Vec<Entry>) -> Result<Saved, SaveError> {
    let Some((path, own)) = location() else {
        return Ok(Saved::Off);
    };
    // One backend is nothing to choose between.
    let new: Vec<Entry> = new.into_iter().filter(|e| e.times.len() > 1).collect();
    if new.is_empty() {
        return Ok(Saved::NothingToCompare);
    }
    let machine = Machine::here(auto::pool_threads(None));
    let of = new.len();
    let saved = match own {
        true => private_dir(&path).and_then(|()| store(&path, machine, new)),
        false => store(&path, machine, new),
    };
    match saved {
        Ok(kept) => Ok(Saved::At { path, kept, of }),
        Err(error) => Err(SaveError { path, error }),
    }
}

/// [`save`] at `path`, and how many of `new` an earlier entry outranked.
fn store(path: &Path, machine: Machine, new: Vec<Entry>) -> std::io::Result<usize> {
    let old = read(path).ok().filter(|p| p.machine == machine);
    let empty = Profile {
        machine,
        entries: Vec::new(),
    };
    let (profile, kept) = old.unwrap_or(empty).updated(new);
    write_private(path, format!("{}\n", profile.to_json()).as_bytes())?;
    Ok(kept)
}

/// Makes the directory of `path`, or an error unless it is one of this user's that nobody
/// else can write.
#[cfg(unix)]
fn private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    let dir = path.parent().unwrap_or(Path::new("/"));
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true).mode(0o700).create(dir)?;
    // `create` is Ok on a directory that was there already, or a symlink to one, whoever
    // made it.
    let meta = std::fs::symlink_metadata(dir)?;
    match meta.is_dir() && private(&meta) {
        true => Ok(()),
        false => Err(std::io::Error::other("others can write its directory")),
    }
}

/// `bytes` at `path`, 0600, written beside it and renamed over it, so no reader sees half a
/// file.
#[cfg(unix)]
fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    // A new file, never one already at the name, or a symlink's target.
    let mut opts = std::fs::OpenOptions::new();
    let mut file = opts.write(true).create_new(true).mode(0o600).open(&tmp)?;
    let written = file
        .write_all(bytes)
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[cfg(not(unix))]
fn private_dir(_: &Path) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(not(unix))]
fn write_private(_: &Path, _: &[u8]) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use BackendKind::{Cpu, Cuda, Metal, Wgpu};

    pub fn machine() -> Machine {
        Machine {
            snarkrs: "1.2.3".into(),
            arch: "aarch64".into(),
            cpu: "a CPU".into(),
            threads: 8,
            gpus: vec!["a GPU".into()],
            backends: vec![Cpu, Metal],
        }
    }

    /// `fixed + per_point * 2^p` seconds a backend, all as sure as `sure`, run at 2^15.
    pub fn entry(timed: Timed, sure: f64, lines: &[(BackendKind, f64, f64)]) -> Entry {
        let estimate = |&(kind, fixed, per_point): &(BackendKind, f64, f64)| {
            let at = |p: u32| fixed + per_point * f64::from(p).exp2();
            (kind, Estimate::new(sure, Some(15), at))
        };
        Entry {
            curve: CurveId::Bn254,
            timed,
            budget: 0.25,
            times: lines.iter().map(estimate).collect(),
        }
    }

    /// Metal costs 0.1 s to open and is five times the CPU after: even at 2^13.6.
    pub const CROSSING: [(BackendKind, f64, f64); 2] = [(Cpu, 0.0, 1e-5), (Metal, 0.1, 2e-6)];

    pub fn profile(entries: Vec<Entry>) -> Profile {
        Profile {
            machine: machine(),
            entries,
        }
    }

    #[test]
    fn a_time_between_two_powers_goes_with_the_size() {
        let e = Estimate::new(1.0, None, |p| f64::from(p).exp2());
        assert_eq!(e.at(10.0), Some(1024.0));
        assert!((e.at(10.5).unwrap() - 10.5f64.exp2()).abs() < 1.0);
        assert_eq!(e.at(-3.0), Some(256.0));
        assert_eq!(e.at(28.0), Some(2.684e8));
        assert_eq!(e.at(28.1), None);
        assert_eq!(e.at(40.0), None);
    }

    #[test]
    fn a_verdict_is_clear_only_past_the_noise() {
        let clear = |e: &Entry, power: f64| e.verdict(power, |_| true).unwrap().clear;
        let e = entry(Timed::Setup, 1.0, &CROSSING);
        for (power, want) in [
            (8.0, Some(Cpu)),
            (12.0, Some(Cpu)),
            // 0.12 s against 0.124, and 0.143 against 0.129: within a tenth, or just past it.
            (13.6, None),
            (14.0, Some(Metal)),
            (15.0, Some(Metal)),
            (20.0, Some(Metal)),
        ] {
            assert_eq!(clear(&e, power), want, "{power}");
        }
        // Runs that leave half of each time open tell only what is far apart.
        let rough = entry(Timed::Setup, 0.5, &CROSSING);
        for (power, want) in [
            (8.0, Some(Cpu)),
            (12.0, Some(Cpu)),
            (14.0, None),
            (15.0, None),
        ] {
            assert_eq!(clear(&rough, power), want, "{power}");
        }
        // Far past what ran, the margin eats a small lead.
        let near = entry(Timed::Setup, 1.0, &[(Cpu, 0.0, 1.4e-5), (Metal, 0.0, 1e-5)]);
        assert_eq!(clear(&near, 15.0), Some(Metal));
        assert_eq!(clear(&near, 22.0), None);
        assert!(e.verdict(29.0, |_| true).is_none());
    }

    #[test]
    fn a_verdict_is_over_what_is_able() {
        let lines = [CROSSING[0], (Metal, 0.0, 1e-6), (Cuda, 0.0, 1e-7)];
        let e = entry(Timed::PtauContribute, 1.0, &lines);
        let clear = |able: &[BackendKind]| {
            let verdict = e.verdict(16.0, |k| able.contains(&k));
            verdict.map(|v| v.clear)
        };
        assert_eq!(clear(&[Cpu, Metal, Cuda]), Some(Some(Cuda)));
        assert_eq!(clear(&[Cpu, Metal]), Some(Some(Metal)));
        assert_eq!(clear(&[Cpu]), None);
    }

    #[test]
    fn a_profile_reads_back_what_it_wrote() {
        let mut other = entry(Timed::Prepare, 0.7, &[(Cpu, 0.0, 1e-4), (Wgpu, 1.0, 1e-5)]);
        other.curve = CurveId::Bls12_381;
        other.times[1].1.ran = None;
        let p = profile(vec![entry(Timed::Setup, 0.97, &CROSSING), other]);
        assert_eq!(Profile::parse(p.to_json().to_string().as_bytes()), Ok(p));
    }

    #[test]
    fn anything_else_is_refused() {
        let good = profile(vec![entry(Timed::Setup, 0.97, &CROSSING)]).to_json();
        let text = good.to_string();
        assert!(Profile::parse(&text.as_bytes()[..text.len() / 2]).is_err());
        for bad in ["", "[]", "null", "{}", "\u{0}\u{1}"] {
            assert!(Profile::parse(bad.as_bytes()).is_err(), "{bad:?}");
        }
        let cpu = "/curves/bn128/groth16 setup/backends/cpu";
        for (at, value) in [
            ("/format".to_string(), json!(2)),
            ("/format".to_string(), json!("1")),
            ("/powers".to_string(), json!([8, 27])),
            ("/machine/threads".to_string(), json!(-1)),
            ("/machine/backends/0".to_string(), json!("abacus")),
            (format!("{cpu}/sure"), json!(0)),
            (format!("{cpu}/sure"), json!(1.5)),
            (format!("{cpu}/ran"), json!(1u64 << 40)),
            (format!("{cpu}/seconds"), json!([1.0])),
            (format!("{cpu}/seconds/3"), json!(-1.0)),
            (format!("{cpu}/seconds/3"), json!(null)),
            ("/curves/bn128/groth16 setup".to_string(), json!(7)),
        ] {
            let mut v = good.clone();
            *v.pointer_mut(&at).unwrap() = value;
            assert!(Profile::parse(v.to_string().as_bytes()).is_err(), "{at}");
        }
        let unknown = text.replace("groth16 setup", "groth16 teardown");
        assert!(Profile::parse(unknown.as_bytes()).is_err());
    }

    #[test]
    fn a_profile_is_of_one_machine_and_binary() {
        assert_eq!(machine().differs(&machine()), None);
        let change = |f: fn(&mut Machine)| {
            let mut m = machine();
            f(&mut m);
            m.differs(&machine())
        };
        for (what, f) in [
            (
                "snarkrs version",
                (|m| m.snarkrs.clear()) as fn(&mut Machine),
            ),
            ("build's backends", |m| m.backends.push(Cuda)),
            ("architecture", |m| m.arch.clear()),
            ("CPU", |m| m.cpu.clear()),
            ("GPU", |m| m.gpus.clear()),
            ("thread count", |m| m.threads = 4),
        ] {
            assert_eq!(change(f), Some(what));
        }
        // This machine is itself, and says what it is.
        let here = Machine::here(8);
        assert_eq!(here, Machine::here(8));
        assert_eq!(here.backends[0], Cpu);
        if cfg!(target_os = "macos") {
            assert!(!here.cpu.is_empty());
        }
    }

    /// A library build of Metal alone goes by the binary's profile, which has wgpu as well; the
    /// binary only by its own build's; neither by one that never measured what it has.
    #[test]
    fn a_profile_serves_a_build_with_fewer_backends() {
        let build = |backends: &[BackendKind]| Machine {
            backends: backends.to_vec(),
            ..machine()
        };
        let made = build(&[Cpu, Metal, Wgpu]);
        let less = || build(&[Cpu, Metal]);
        assert_eq!(made.foreign(less(), COVERS), None);
        assert_eq!(made.foreign(less(), SAME), Some("build's backends"));
        for serves in [COVERS, SAME] {
            assert_eq!(made.foreign(made.clone(), serves), None);
            let more = build(&[Cpu, Metal, Cuda, Wgpu]);
            assert_eq!(made.foreign(more, serves), Some("build's backends"));
            let mut elsewhere = less();
            elsewhere.arch.clear();
            assert!(made.foreign(elsewhere, serves).is_some());
        }
    }

    #[test]
    fn a_sure_entry_outlives_a_worse_one() {
        let of = |sure, budget| Entry {
            budget,
            ..entry(Timed::Setup, sure, &CROSSING)
        };
        let with_wgpu = entry(
            Timed::Setup,
            0.97,
            &[CROSSING[0], CROSSING[1], (Wgpu, 0.0, 1.0)],
        );
        for (old, new, stays) in [
            // Sure over sure, rough over rough and sure over rough are replaced.
            (of(0.95, 0.25), of(0.97, 0.25), false),
            (of(0.5, 0.25), of(0.4, 0.25), false),
            (of(0.5, 1.0), of(0.97, 0.25), false),
            // A rough run, a shorter one and one of fewer backends replace no sure one.
            (of(0.95, 0.25), of(0.5, 0.25), true),
            (of(0.95, 1.0), of(0.97, 0.25), true),
            (with_wgpu.clone(), of(0.97, 0.25), true),
            (of(0.97, 0.25), with_wgpu, false),
        ] {
            let (after, kept) = profile(vec![old.clone()]).updated(vec![new.clone()]);
            assert_eq!(kept, usize::from(stays));
            assert_eq!(after.entries, [if stays { old } else { new }]);
        }
        // Another command is added beside it.
        let (both, kept) =
            profile(vec![of(0.95, 1.0)]).updated(vec![entry(Timed::Prove, 0.5, &CROSSING)]);
        assert_eq!((both.entries.len(), kept), (2, 0));
    }

    #[test]
    fn a_cpu_and_its_gpus_are_named_from_linux_files() {
        let x86 = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU\n\nprocessor\t: 1\n";
        assert_eq!(cpuinfo_model(x86).as_deref(), Some("Intel(R) Xeon(R) CPU"));
        let arm = "processor\t: 0\nCPU implementer\t: 0x41\nCPU variant\t: 0x0\n\
                   CPU part\t: 0xd4f\n";
        assert_eq!(cpuinfo_model(arm).as_deref(), Some("0x41 0xd4f 0x0"));
        assert_eq!(cpuinfo_model(""), None);

        let dir = scratch("pci");
        for (slot, class, id) in [
            ("00:1e.0", "0x030200", ["0x10de", "0x1eb8"]),
            ("00:03.0", "0x030000", ["0x1d0f", "0x1111"]),
            ("00:04.0", "0x010802", ["0x1d0f", "0x8061"]),
        ] {
            let slot = dir.join(slot);
            std::fs::create_dir_all(&slot).unwrap();
            for (name, text) in [("class", class), ("vendor", id[0]), ("device", id[1])] {
                std::fs::write(slot.join(name), format!("{text}\n")).unwrap();
            }
        }
        assert_eq!(pci_gpus(&dir), ["10de:1eb8", "1d0f:1111"]);
        assert!(pci_gpus(&dir.join("missing")).is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    pub fn scratch(name: &str) -> PathBuf {
        let dir = format!("snarkrs-profile-{name}-{}", std::process::id());
        let dir = std::env::temp_dir().join(dir);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Written 0600 with no stage left, merged into what this machine left there and over
    /// what it did not.
    #[cfg(unix)]
    #[test]
    fn a_stored_profile_is_private_and_whole() {
        use std::os::unix::fs::MetadataExt;
        let dir = scratch("store");
        let path = dir.join("cache/profile.json");
        private_dir(&path).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().mode() & 0o777;
        assert_eq!(mode(path.parent().unwrap()), 0o700);
        let setup = entry(Timed::Setup, 0.97, &CROSSING);
        assert_eq!(store(&path, machine(), vec![setup.clone()]).unwrap(), 0);
        assert_eq!(mode(&path), 0o600);
        assert_eq!(read(&path).unwrap(), profile(vec![setup.clone()]));
        let rough = entry(Timed::Setup, 0.5, &CROSSING);
        let prove = entry(Timed::Prove, 0.5, &CROSSING);
        let new = vec![rough.clone(), prove.clone()];
        assert_eq!(store(&path, machine(), new).unwrap(), 1);
        assert_eq!(read(&path).unwrap(), profile(vec![setup, prove]));
        // Another machine's figures are not this one's to keep.
        let mut elsewhere = machine();
        elsewhere.cpu = "another CPU".into();
        assert_eq!(store(&path, elsewhere, vec![rough]).unwrap(), 0);
        assert_eq!(read(&path).unwrap().entries.len(), 1);
        // Nor is a file that does not read.
        std::fs::write(&path, b"{").unwrap();
        assert!(read(&path).is_err());
        let prove = entry(Timed::Prove, 0.5, &CROSSING);
        assert_eq!(store(&path, machine(), vec![prove]).unwrap(), 0);
        assert!(read(&path).is_ok());
        let left = std::fs::read_dir(path.parent().unwrap()).unwrap();
        assert_eq!(left.count(), 1, "a stage was left");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A good profile is not read as a symlink, as a second name for a file, where others
    /// can write it, as anything but a file or past the size a profile has.
    #[cfg(unix)]
    #[test]
    fn a_file_nobody_vouches_for_is_not_read() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("untrusted");
        let (path, elsewhere) = (dir.join("profile.json"), dir.join("elsewhere.json"));
        let good = profile(vec![entry(Timed::Setup, 0.97, &CROSSING)]);
        let text = good.to_json().to_string();
        for case in [
            "good",
            "symlink",
            "hard link",
            "0620",
            "0602",
            "directory",
            "large",
        ] {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(&elsewhere);
            std::fs::write(&elsewhere, &text).unwrap();
            let chmod = |mode| {
                std::fs::rename(&elsewhere, &path).unwrap();
                std::fs::set_permissions(&path, PermissionsExt::from_mode(mode)).unwrap();
            };
            match case {
                "symlink" => std::os::unix::fs::symlink(&elsewhere, &path).unwrap(),
                "hard link" => std::fs::hard_link(&elsewhere, &path).unwrap(),
                "directory" => std::fs::create_dir(&path).unwrap(),
                "large" => {
                    let padded = text.clone() + &" ".repeat(MAX_BYTES as usize);
                    std::fs::write(&elsewhere, padded).unwrap();
                    chmod(0o600);
                }
                "0620" => chmod(0o620),
                "0602" => chmod(0o602),
                _ => chmod(0o644),
            }
            assert_eq!(read(&path).is_ok(), case == "good", "{case}");
            let _ = std::fs::remove_dir(&path);
        }
        assert!(read(&dir.join("missing")).is_err());
        // The directory: a symlink to one, or one others can write.
        let own = dir.join("own");
        private_dir(&own.join("f")).unwrap();
        std::os::unix::fs::symlink(&own, dir.join("link")).unwrap();
        assert!(private_dir(&dir.join("link/f")).is_err());
        std::fs::set_permissions(&own, PermissionsExt::from_mode(0o770)).unwrap();
        assert!(private_dir(&own.join("f")).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
