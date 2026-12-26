//! `prepare phase2` past RAM: the group inverse FFT of a block that does not fit, through a
//! scratch file, and the gate that decides when one does not.
//!
//! A prepared section's top block is `2^(power+1)` points transformed in place, so the
//! in-RAM path holds the whole block in working coordinates: 128 bytes a point on BN254's
//! G1, 2^29 of them at power 28. Past what the machine has, the OS would page that array
//! in and out at random, once per pass. This module instead schedules the block between RAM
//! and disk itself, in a few large sequential sweeps, and only when the gate says the
//! in-RAM path would not fit; otherwise nothing here runs.
//!
//! The transform is the four-step FFT (Gentleman and Sande 1966, as Bailey lays it out for
//! external memory in "FFTs in external or hierarchical memory", J. Supercomputing 4,
//! 1990, pp. 23-35). With `n = n1 n2`, input index `k = k1 + n1 k2` and output index
//! `j = j2 + n2 j1`, the root `w` of the block's own transform splits as
//!
//! ```text
//!   y[j2 + n2 j1] = sum_k1 w_n1^(-k1 j1) [w^(-k1 j2)] (sum_k2 w_n2^(-k2 j2) x[k1 + n1 k2])
//! ```
//!
//! (times `1/n`), with `w_n1 = w^n2` and `w_n2 = w^n1` the roots the shorter transforms
//! already use. So the block is `n1` inverse transforms of length `n2` down the columns, a
//! twiddle multiplication, and `n2` of length `n1` along the rows. Each sub-transform
//! carries its own `1/length`, and their product is the `1/n`. Two sweeps:
//!
//! 1. **Columns**, `b` at a time: row `k2` of a slab is `b` consecutive input points, read
//!    from the mapped section. The columns are transformed and twiddled, and written to
//!    the scratch file transposed, point `(k1, j2)` at `j2 n1 + k1`, so that a row of the
//!    second sweep lies contiguous there.
//! 2. **Rows**, `r` at a time, read contiguously from the scratch file, transformed, and
//!    written into the output section at `j2 + n2 j1`, one run of `r` points per `j1`.
//!
//! The sub-transforms are the in-RAM path's own, many at once (`SpillGroup::ifft_each`),
//! so a device backend keeps the work through the same seam and a sub-transform fits its
//! memory. The twiddles are `n` more products on top of the transform's `n/2 log n`.
//! Disk traffic is the block twice each way, which next to a scalar multiplication per
//! point per pass is noise: at 2^20 a G1 point costs about 300 us of ladder work against a
//! microsecond of I/O, so the sweeps read and write synchronously rather than overlapping.
//!
//! The scratch records are the ptau's own encoding, affine with the identity as zeros, so a
//! sweep reads them through the same decoder as the input and the bytes are canonical
//! whatever coordinates the transform works in. Every output is affine too, so the file
//! this writes is the in-RAM path's byte for byte.
//!
//! The verifiers hold a block of scalars where `prepare` holds points: `ptau verify` checks
//! a prepared block as `<raw, r> = <lagrange, fft(r)>` and `zkey verify`'s H check is the
//! same shape, so each keeps `r` (32 bytes a point) and its NTT's twiddles (16) for the
//! whole domain. `scalar_ntt` is the same split for them, forward and over the field:
//! the scalars go to a `ScalarFile` as they are drawn, and the transform's output is
//! never assembled, only handed out a piece at a time with the positions it belongs to
//! (`Runs`), which is all an inner product with a mapped section needs. The sums are the
//! same group elements, so the verdict is the in-RAM one.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ark_ff::{Field, PrimeField};
use rayon::prelude::*;
use snarkrs_msm::accel::ifft_ladders;

use crate::progress::{Meter, ProgressSink};
use crate::write::Region;
use crate::CeremonyError;

/// The variable that sets [`RamPolicy`]: `auto` (the default), `off`, or a limit in MiB.
pub const MEM_ENV: &str = "G16_CEREMONY_MEM";

/// The variable that moves the scratch file out of the output's directory.
pub const DIR_ENV: &str = "G16_CEREMONY_SPILL_DIR";

/// How much RAM a ceremony step may hold before it spills to disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamPolicy {
    /// What the machine has free now, less a margin; see [`RamPolicy::limit`].
    Auto,
    /// Never spill, whatever the block.
    Off,
    /// At most this many bytes, whatever the machine has.
    Limit(u64),
}

impl RamPolicy {
    /// [`MEM_ENV`], [`RamPolicy::Auto`] when it is unset or unreadable.
    pub fn from_env() -> Self {
        std::env::var(MEM_ENV)
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(RamPolicy::Auto)
    }

    /// `auto`, `off` or `0`, or a limit in MiB.
    pub fn parse(v: &str) -> Option<Self> {
        Some(match v.trim() {
            "auto" => RamPolicy::Auto,
            "0" | "off" => RamPolicy::Off,
            mib => RamPolicy::Limit(mib.parse::<u64>().ok()?.saturating_mul(1 << 20)),
        })
    }

    /// The bytes a step may hold, `None` for no limit.
    ///
    /// `Auto` takes what the kernel could hand out now without swapping, less a tenth of
    /// physical memory for everything else the machine runs meanwhile, and never more than
    /// three quarters of physical memory: macOS's `memorystatus_level` counts compressible
    /// and purgeable pages as free, and filling all of that is what starts the compressor
    /// and then swap. Where the platform does not say, there is no limit, which is the
    /// in-RAM path this module exists beside.
    pub fn limit(self) -> Option<u64> {
        match self {
            RamPolicy::Off => None,
            RamPolicy::Limit(b) => Some(b),
            RamPolicy::Auto => {
                let total = snarkrs_formats::memory::total()?;
                let free = snarkrs_formats::memory::available()?;
                Some(free.saturating_sub(total / 10).min(total / 4 * 3))
            }
        }
    }
}

/// Where a step may spill and how much it may hold: [`RamPolicy`] and a scratch directory,
/// the output's own when `dir` is `None`. A step whose output is in memory, or a verify whose
/// file is, spills only into a `dir` that is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spill {
    pub policy: RamPolicy,
    pub dir: Option<PathBuf>,
}

impl Spill {
    /// [`MEM_ENV`] and [`DIR_ENV`].
    pub fn from_env() -> Self {
        Spill {
            policy: RamPolicy::from_env(),
            dir: std::env::var_os(DIR_ENV).map(PathBuf::from),
        }
    }

    /// Never spill.
    pub fn off() -> Self {
        Spill {
            policy: RamPolicy::Off,
            dir: None,
        }
    }

    /// This spill with `bytes` the caller holds meanwhile taken off a [`RamPolicy::Limit`].
    /// `Auto` reads free memory with them already resident, so it stays as it is.
    pub(crate) fn reserve(&self, bytes: u64) -> Spill {
        Spill {
            policy: match self.policy {
                RamPolicy::Limit(limit) => RamPolicy::Limit(limit.saturating_sub(bytes)),
                policy => policy,
            },
            dir: self.dir.clone(),
        }
    }

    /// This spill for a step whose file is at `out`, its directory settled: the one given, or
    /// `out`'s own. A file in memory has none, so without one given nothing spills and nothing
    /// is written to a disk nobody named. On wasm nothing ever does.
    pub(crate) fn beside(&self, out: Option<&Path>) -> Spill {
        if cfg!(target_family = "wasm") {
            return Spill::off();
        }
        let dir = match (&self.dir, out.map(Path::parent)) {
            (Some(d), _) => d.clone(),
            (None, Some(Some(p))) if !p.as_os_str().is_empty() => p.to_path_buf(),
            (None, Some(_)) => PathBuf::from("."),
            (None, None) => return Spill::off(),
        };
        Spill {
            policy: self.policy,
            dir: Some(dir),
        }
    }

    /// The directory of a scratch file, once [`Spill::beside`] has settled it.
    pub(crate) fn dir(&self) -> &Path {
        self.dir.as_deref().unwrap_or(Path::new("."))
    }
}

/// `prepare phase2`'s line, through [`ProgressSink::note`], for section `from`'s block of `2^p` points, which
/// needs `need` bytes in RAM and goes through a scratch file in `dir` under `budget`.
pub(crate) fn announce(
    sink: &ProgressSink,
    from: u32,
    p: usize,
    need: u64,
    budget: u64,
    dir: &Path,
) {
    sink.note(&format!(
        "prepare: section {from}'s block of 2^{p} points needs {} MiB in RAM against a limit \
         of {} MiB; transforming it through a scratch file in {}",
        need >> 20,
        budget >> 20,
        dir.display()
    ));
}

/// Blocks [`release_freed`] allocates, and the bytes of each: on macOS 27 a freed block
/// over 2 MB goes to a cache of about 128 entries, whatever its size, so this many push
/// every older entry out.
#[cfg(target_vendor = "apple")]
const FLUSH_BLOCKS: usize = 256;
#[cfg(target_vendor = "apple")]
const FLUSH_BLOCK_BYTES: usize = 4 << 20;

/// Hand the allocator's freed blocks back to the system, where the platform keeps them.
///
/// macOS malloc keeps a freed block over 2 MB mapped and dirty in a cache, a gigabyte one
/// as readily as a 3 MB one, so it stays in the footprint a limit is set against: a spilled
/// setup at 2^25 sat 0.6 to 0.8 GB over its live set, in the lists of ranges already
/// composed, the counting walk's vectors and a hundred of each chunk's. Nothing asks the
/// cache to let go: `malloc_zone_pressure_relief` frees nothing of it, and
/// `MallocLargeCache=0` is read before `main`. What does empty it is its own eviction,
/// oldest entry first, so this frees [`FLUSH_BLOCKS`] blocks it never wrote to, which
/// leaves the cache holding address space and no memory. About 30 ms with gigabytes to
/// unmap, so the steps that spill call it between chunks and ranges, and nothing in RAM
/// calls it. Elsewhere it does nothing.
pub(crate) fn release_freed() {
    #[cfg(target_vendor = "apple")]
    {
        let mut blocks: Vec<Vec<u8>> = Vec::new();
        if blocks.try_reserve_exact(FLUSH_BLOCKS).is_err() {
            return;
        }
        // Held together: one freed before the next is allocated would be the same entry
        // each time.
        for _ in 0..FLUSH_BLOCKS {
            let mut block = Vec::new();
            if block.try_reserve_exact(FLUSH_BLOCK_BYTES).is_err() {
                break;
            }
            std::hint::black_box(block.as_ptr());
            blocks.push(block);
        }
    }
}

/// What the out-of-core transform needs of one group: its working coordinates, the
/// on-disk record, and the in-RAM transform it runs the pieces through.
pub(crate) trait SpillGroup: Sync {
    /// A point in the coordinates the transform works in.
    type W: Copy + Send + Sync;
    /// The scalar field.
    type F: Field;
    /// Bytes of one record, the ptau's own encoding.
    const SG: usize;

    fn decode(&self, b: &[u8]) -> Result<Self::W, CeremonyError>;
    /// `ws` as records into `out`, `SG` bytes each, affine.
    fn encode(&self, ws: &[Self::W], out: &mut [u8]);
    /// The inverse FFT of every block of `n` in `a`, `1/n` included, `done` told the ladders
    /// as they are run.
    fn ifft_each(
        &self,
        a: &mut [Self::W],
        n: usize,
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), CeremonyError>;
    /// `ws[i] <- [base^(first + i)] ws[i]`.
    fn scale_powers(&self, ws: &mut [Self::W], base: Self::F, first: u64);
    /// The inverse of the primitive `n`-th root the in-RAM transform of `n` points uses,
    /// whose powers the shorter transforms' roots are: snarkjs' on both curves, which on
    /// BLS12-381 is not arkworks'.
    fn root_inv(&self, n: usize) -> Self::F;
    /// Who is told of the work.
    fn meter(&self) -> Meter<'_>;
}

/// The work of a block that goes through [`ifft`], told as the same transform's in RAM: the
/// ladders of its columns, its rows and the twiddles between them are not the ones of the
/// passes they stand for, so each counts for its share of those.
struct Share<'a> {
    meter: Meter<'a>,
    /// Ladders of the block here, and in RAM.
    here: u64,
    whole: u64,
    ran: AtomicU64,
}

impl Share<'_> {
    fn add(&self, ladders: u64) {
        let told = |ran: u64| (ran as u128 * self.whole as u128 / self.here as u128) as u64;
        let ran = self.ran.fetch_add(ladders, Ordering::Relaxed);
        self.meter.add(told(ran + ladders) - told(ran));
    }
}

/// Where a transform reads its input.
pub(crate) enum Source<'a> {
    /// Records of a mapped section; those past its end are the point at infinity, which is
    /// how section 12's top block gets its padding.
    Mapped(&'a [u8]),
    /// Records of a scratch file from record `at` on.
    Scratch(&'a Scratch, u64),
}

impl Source<'_> {
    /// Records `start..` into `buf`, a whole number of `sg`-byte records.
    pub(crate) fn read(
        &self,
        sg: usize,
        start: usize,
        buf: &mut [u8],
    ) -> Result<(), CeremonyError> {
        match self {
            Source::Mapped(bytes) => {
                let from = (start * sg).min(bytes.len());
                let have = (bytes.len() - from).min(buf.len());
                buf[..have].copy_from_slice(&bytes[from..from + have]);
                buf[have..].fill(0);
                Ok(())
            }
            Source::Scratch(s, at) => s.read_at((at + start as u64) * sg as u64, buf),
        }
    }
}

/// A scratch file, removed when dropped, so an error or a panic part way through a
/// transform leaves nothing behind.
///
/// Readable by its owner alone, and on Unix unlinked as soon as it is open, since `zkey
/// verify` keeps the H check's random coefficients here, which whoever wrote the key must
/// not learn before the check is done.
pub(crate) struct Scratch {
    /// The file's name while it still has one.
    path: Option<PathBuf>,
    file: File,
}

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    /// A new file in `dir`, refused up front when the disk there has less than `need`
    /// bytes free: the scratch the caller will write, and the output still to come.
    pub(crate) fn create(dir: &Path, need: u64) -> Result<Self, CeremonyError> {
        if let Some(free) = free_space(dir) {
            if free < need {
                return Err(CeremonyError::BadParams(format!(
                    "spilling needs {} MiB of scratch and output in {} and the disk has {} \
                     MiB free; set {DIR_ENV} to a roomier directory or {MEM_ENV} to a larger \
                     limit",
                    need >> 20,
                    dir.display(),
                    free >> 20,
                )));
            }
        }
        let name = format!(
            ".g16-spill-{}-{}",
            std::process::id(),
            SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let path = dir.join(name);
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&path)?;
        // Windows refuses to unlink an open file, so there the name goes when it drops.
        #[cfg(unix)]
        let path = std::fs::remove_file(&path).err().map(|_| path);
        #[cfg(not(unix))]
        let path = Some(path);
        Ok(Scratch { path, file })
    }

    pub(crate) fn write_at(&self, offset: u64, bytes: &[u8]) -> Result<(), CeremonyError> {
        #[cfg(unix)]
        std::os::unix::fs::FileExt::write_all_at(&self.file, bytes, offset)?;
        // No scratch file opens there ([`Spill::beside`]), and these refuse if one did.
        #[cfg(target_family = "wasm")]
        {
            use std::io::{Seek, SeekFrom, Write};
            (&self.file).seek(SeekFrom::Start(offset))?;
            (&self.file).write_all(bytes)?;
        }
        #[cfg(windows)]
        {
            let (mut done, mut at) = (0, offset);
            while done < bytes.len() {
                let n = std::os::windows::fs::FileExt::seek_write(&self.file, &bytes[done..], at)?;
                done += n;
                at += n as u64;
            }
        }
        Ok(())
    }

    pub(crate) fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), CeremonyError> {
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(&self.file, buf, offset)?;
        #[cfg(target_family = "wasm")]
        {
            use std::io::{Read, Seek, SeekFrom};
            (&self.file).seek(SeekFrom::Start(offset))?;
            (&self.file).read_exact(buf)?;
        }
        #[cfg(windows)]
        {
            let (mut done, mut at) = (0, offset);
            while done < buf.len() {
                let n = std::os::windows::fs::FileExt::seek_read(&self.file, &mut buf[done..], at)?;
                if n == 0 {
                    return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
                }
                done += n;
                at += n as u64;
            }
        }
        Ok(())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Bytes free to an unprivileged writer on the filesystem holding `dir`, where the platform
/// says.
fn free_space(dir: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `c` is NUL-terminated and `st` is a writable statvfs.
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
            return None;
        }
        #[allow(clippy::unnecessary_cast)]
        Some(st.f_bavail as u64 * st.f_frsize as u64)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
}

/// Bytes a sweep reads or encodes per step: large enough that the syscalls stop mattering,
/// small next to any budget.
const STEP_BYTES: usize = 4 << 20;

/// `n1` and `n2` for a block of `n` points and a slab of `slab` points: columns of `n2`
/// near `sqrt(n)`, the larger half, so both sweeps' transforms are long enough to batch,
/// unless the slab cannot hold a whole column (then shorter) or a whole row (then longer).
/// `None` when no split fits, which needs a slab under `sqrt(n)`.
pub(crate) fn shape(n: usize, slab: usize) -> Option<(usize, usize)> {
    let bits = n.trailing_zeros();
    let lo = (n / slab.max(1)).max(1);
    let hi = slab.min(n);
    if lo > hi {
        return None;
    }
    let n2 = (1usize << bits.div_ceil(2)).clamp(lo, hi);
    Some((n / n2, n2))
}

/// The points of working memory a budget of `budget` bytes buys: one working point and
/// one record each, the record for the staging the sweeps encode through.
pub(crate) fn slab_points<S: SpillGroup>(budget: u64) -> usize {
    let per = (size_of::<S::W>() + S::SG) as u64;
    let points = (budget / per).max(1) as usize;
    1 << points.ilog2()
}

/// The inverse FFT of the `n` points `src` holds, into records `at..at + n` of `out`,
/// holding about `budget` bytes, with its scratch in `dir`.
pub(crate) fn ifft<S: SpillGroup>(
    g: &S,
    n: usize,
    src: &Source<'_>,
    out: &mut Region<'_>,
    at: u64,
    budget: u64,
    dir: &Path,
) -> Result<(), CeremonyError> {
    let slab = slab_points::<S>(budget);
    let (n1, n2) = shape(n, slab).ok_or_else(|| {
        CeremonyError::BadParams(format!(
            "a group FFT of 2^{} points cannot be split to fit {} MiB",
            n.trailing_zeros(),
            budget >> 20
        ))
    })?;
    let sg = S::SG;
    let z = Scratch::create(dir, (2 * n * sg) as u64)?;
    let w_inv = g.root_inv(n);
    let share = Share {
        meter: g.meter(),
        // Every column but the first takes a twiddle a point.
        here: n1 as u64 * ifft_ladders(n2) + n2 as u64 * ifft_ladders(n1) + (n - n2) as u64,
        whole: ifft_ladders(n),
        ran: AtomicU64::new(0),
    };
    let done = |ladders: u64| share.add(ladders);

    // Sweep 1: the columns, `b` at a time, out to `z` transposed. Column `j` of the slab
    // is `cols[j n2..(j + 1) n2]`.
    {
        let b = (slab / n2).clamp(1, n1);
        let mut cols: Vec<S::W> = Vec::new();
        let rows_per_read = (STEP_BYTES / (b * sg)).clamp(1, n2);
        let mut buf = vec![0u8; rows_per_read * b * sg];
        for c0 in (0..n1).step_by(b) {
            if cols.is_empty() {
                cols = vec![g.decode(&vec![0u8; sg])?; b * n2];
            }
            for k0 in (0..n2).step_by(rows_per_read) {
                let rows = rows_per_read.min(n2 - k0);
                for i in 0..rows {
                    src.read(sg, c0 + n1 * (k0 + i), &mut buf[i * b * sg..][..b * sg])?;
                }
                let buf = &buf;
                cols.par_chunks_mut(n2).enumerate().try_for_each(
                    |(j, col)| -> Result<(), CeremonyError> {
                        for i in 0..rows {
                            col[k0 + i] = g.decode(&buf[(i * b + j) * sg..][..sg])?;
                        }
                        Ok(())
                    },
                )?;
            }
            g.ifft_each(&mut cols, n2, &done)?;
            cols.par_chunks_mut(n2).enumerate().for_each(|(j, col)| {
                let k1 = (c0 + j) as u64;
                if k1 != 0 {
                    g.scale_powers(col, w_inv.pow([k1]), 0);
                    done(n2 as u64);
                }
            });
            emit(g, &cols, n2, |j2, bytes| {
                z.write_at(((j2 * n1 + c0) * sg) as u64, bytes)
            })?;
        }
    }

    // Sweep 2: the rows, `r` at a time, into the output at `j2 + n2 j1`. They lie
    // contiguous in `z`, so a slab is one read.
    let r = (slab / n1).clamp(1, n2);
    let mut rows: Vec<S::W> = Vec::new();
    let per_read = (STEP_BYTES / sg).clamp(1, r * n1);
    let mut buf = vec![0u8; per_read * sg];
    for r0 in (0..n2).step_by(r) {
        if rows.is_empty() {
            rows = vec![g.decode(&vec![0u8; sg])?; r * n1];
        }
        for k0 in (0..r * n1).step_by(per_read) {
            let m = per_read.min(r * n1 - k0);
            let bytes = &mut buf[..m * sg];
            z.read_at(((r0 * n1 + k0) * sg) as u64, bytes)?;
            let bytes = &*bytes;
            rows[k0..k0 + m]
                .par_chunks_mut(1 << 10)
                .zip(bytes.par_chunks((1 << 10) * sg))
                .try_for_each(|(o, b)| -> Result<(), CeremonyError> {
                    for (o, b) in o.iter_mut().zip(b.chunks_exact(sg)) {
                        *o = g.decode(b)?;
                    }
                    Ok(())
                })?;
        }
        g.ifft_each(&mut rows, n1, &done)?;
        emit(g, &rows, n1, |j1, bytes| {
            out.write_at((at + (r0 + n2 * j1) as u64) * sg as u64, bytes)
        })?;
    }
    Ok(())
}

/// For each position `t` along the blocks of `len` in `slab`, the run of the `t`-th point
/// of every block as records, handed to `put(t, bytes)` in ascending `t`: the transposed
/// write both sweeps end in.
fn emit<S: SpillGroup>(
    g: &S,
    slab: &[S::W],
    len: usize,
    mut put: impl FnMut(usize, &[u8]) -> Result<(), CeremonyError>,
) -> Result<(), CeremonyError> {
    let (w, sg) = (slab.len() / len, S::SG);
    let per = (STEP_BYTES / (w * sg)).clamp(1, len);
    let mut buf = vec![0u8; per * w * sg];
    for t0 in (0..len).step_by(per) {
        let m = per.min(len - t0);
        buf[..m * w * sg]
            .par_chunks_mut(w * sg)
            .enumerate()
            .for_each_init(Vec::new, |run, (i, bytes)| {
                run.clear();
                run.extend((0..w).map(|j| slab[j * len + t0 + i]));
                g.encode(run, bytes);
            });
        for i in 0..m {
            put(t0 + i, &buf[i * w * sg..][..w * sg])?;
        }
    }
    Ok(())
}

/// Scalars on disk as little-endian integers of `width` bytes each, for a transform whose
/// input is narrower than the field: 128-bit coefficients, 32-bit weights.
pub(crate) struct ScalarFile {
    file: Scratch,
    width: usize,
}

impl ScalarFile {
    /// Room for `n` scalars of `width` bytes in `dir`, refused when the disk there has not
    /// that and `beside` bytes more, what the caller writes next to it.
    pub(crate) fn create(
        dir: &Path,
        n: usize,
        width: usize,
        beside: u64,
    ) -> Result<Self, CeremonyError> {
        let file = Scratch::create(dir, (n * width) as u64 + beside)?;
        Ok(ScalarFile { file, width })
    }

    /// `xs` as scalars `at..`. One that does not fit `width` bytes is an error, not a
    /// truncation.
    pub(crate) fn write<F: PrimeField>(&self, at: usize, xs: &[F]) -> Result<(), CeremonyError> {
        let w = self.width;
        let mut buf = vec![0u8; xs.len() * w];
        let fits = buf
            .par_chunks_mut(w << 10)
            .zip(xs.par_chunks(1 << 10))
            .all(|(b, xs)| xs.iter().zip(b.chunks_exact_mut(w)).all(|(x, b)| put(x, b)));
        if !fits {
            return Err(CeremonyError::BadParams(format!(
                "a scalar for the scratch file is wider than {w} bytes"
            )));
        }
        self.file.write_at((at * w) as u64, &buf)
    }

    /// Scalars `at..at + out.len()` into `out`, through `buf`.
    fn read<F: PrimeField>(
        &self,
        at: usize,
        out: &mut [F],
        buf: &mut Vec<u8>,
    ) -> Result<(), CeremonyError> {
        buf.resize(out.len() * self.width, 0);
        self.file.read_at((at * self.width) as u64, buf)?;
        decode_scalars(buf, self.width, out)
    }
}

/// `x` as a little-endian integer into `out`; false when it does not fit.
fn put<F: PrimeField>(x: &F, out: &mut [u8]) -> bool {
    let v = x.into_bigint();
    let mut bytes = v.as_ref().iter().flat_map(|limb| limb.to_le_bytes());
    for o in out.iter_mut() {
        *o = bytes.next().unwrap_or(0);
    }
    bytes.all(|b| b == 0)
}

/// The scalars `bytes` holds, `width` each, as [`put`] wrote them.
fn decode_scalars<F: PrimeField>(
    bytes: &[u8],
    width: usize,
    out: &mut [F],
) -> Result<(), CeremonyError> {
    out.par_chunks_mut(1 << 10)
        .zip(bytes.par_chunks(width << 10))
        .try_for_each(|(out, bytes)| {
            for (o, b) in out.iter_mut().zip(bytes.chunks_exact(width)) {
                let mut v = F::BigInt::default();
                for (limb, b) in v.as_mut().iter_mut().zip(b.chunks(8)) {
                    let mut le = [0u8; 8];
                    le[..b.len()].copy_from_slice(b);
                    *limb = u64::from_le_bytes(le);
                }
                *o = F::from_bigint(v).ok_or_else(|| {
                    CeremonyError::BadParams("a spilled scalar came back changed".into())
                })?;
            }
            Ok(())
        })
}

/// Where a piece of a spilled transform's output lies: `count` runs of `len` consecutive
/// elements, run `t` from element `first + t stride`, in the order their scalars come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Runs {
    pub first: usize,
    pub len: usize,
    pub stride: usize,
    pub count: usize,
}

impl Runs {
    /// The element ranges, in scalar order.
    pub(crate) fn ranges(&self) -> impl Iterator<Item = std::ops::Range<usize>> {
        let Runs {
            first, len, stride, ..
        } = *self;
        (0..self.count).map(move |t| first + t * stride..first + t * stride + len)
    }

    /// The element scalar `i` of the piece belongs to.
    pub(crate) fn element(&self, i: usize) -> usize {
        self.first + i / self.len * self.stride + i % self.len
    }
}

/// The least a slab is, when the block is that long: a budget under it still gets sweeps
/// that read and write a few kilobytes a call rather than a scalar.
const SLAB_MIN: usize = 1 << 16;

/// The least a piece is, when the block is that long: a multiexp of fewer points pays for
/// its windows.
const PIECE_MIN: usize = 1 << 14;

/// How [`scalar_ntt`] spends `limit` bytes on a block of `n`: the scalars of a slab and of
/// a piece, powers of two. A piece, with the `point_bytes` the caller holds beside each of
/// its scalars, takes up to half the limit and at most `piece_max` scalars; the slab takes
/// the rest, and at least the `sqrt(n)` a four-step split needs.
pub(crate) fn scalar_plan<F: PrimeField>(
    n: usize,
    limit: u64,
    piece_max: usize,
    point_bytes: u64,
) -> (usize, usize) {
    let fr = size_of::<F>() as u64;
    let floor = |points: u64| 1usize << points.max(1).ilog2();
    let piece = floor(limit / 2 / (point_bytes + fr))
        .clamp(PIECE_MIN, piece_max.max(PIECE_MIN))
        .min(n);
    let left = limit.saturating_sub(piece as u64 * (point_bytes + fr));
    let least = (1usize << n.trailing_zeros().div_ceil(2)).max(SLAB_MIN.min(n));
    (floor(left / fr).clamp(least, n.max(least)), piece)
}

/// The forward NTT of the `n` scalars `input` holds, out of core: the same four-step split
/// as [`ifft`], with the scalar transform the in-RAM path uses for the pieces. The output
/// is never whole anywhere. It goes to `out` in pieces of about `piece` scalars, each with
/// the [`Runs`] its scalars belong to, which is all an inner product with a mapped section
/// needs.
///
/// `root` is the primitive `n`-th root the in-RAM transform of `n` uses, and `sub` that
/// transform for one block of a shorter power-of-two length, on state `make` builds per
/// task. With `coset`, input `k` is first multiplied by `first inc^k`. Holds `slab` scalars
/// and a piece ([`scalar_plan`]); the scratch in `dir` is `n` field elements.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scalar_ntt<F, T>(
    n: usize,
    root: F,
    coset: Option<(F, F)>,
    input: &ScalarFile,
    make: impl Fn() -> T + Sync + Send,
    sub: impl Fn(&mut T, &mut [F]) + Sync + Send,
    slab: usize,
    piece: usize,
    dir: &Path,
    mut out: impl FnMut(Runs, &[F]) -> Result<(), CeremonyError>,
) -> Result<(), CeremonyError>
where
    F: PrimeField,
{
    let fb = size_of::<F::BigInt>();
    let (n1, n2) = shape(n, slab).ok_or_else(|| {
        CeremonyError::BadParams(format!(
            "a scalar NTT of 2^{} points cannot be split into slabs of {slab}",
            n.trailing_zeros()
        ))
    })?;
    let z = Scratch::create(dir, (n * fb) as u64)?;
    let each = |a: &mut [F], len: usize| {
        if len > 1 {
            a.par_chunks_mut(len)
                .for_each_init(&make, |state, block| sub(state, block));
        }
    };

    // Sweep 1: the columns, `b` at a time, out to `z` transposed. Column `j` of the slab
    // is `cols[j n2..(j + 1) n2]`, input `(c0 + j) + n1 k2` at its `k2`.
    {
        let b = (slab / n2).clamp(1, n1);
        let mut cols = vec![F::zero(); b * n2];
        let rows_per_read = (STEP_BYTES / (b * fb)).clamp(1, n2);
        let mut rows = vec![F::zero(); rows_per_read * b];
        let (mut bytes, mut buf) = (Vec::new(), vec![0u8; rows_per_read.min(n2) * b * fb]);
        let step = coset.map(|(_, inc)| inc.pow([n1 as u64]));
        for c0 in (0..n1).step_by(b) {
            for k0 in (0..n2).step_by(rows_per_read) {
                let m = rows_per_read.min(n2 - k0);
                if b == n1 {
                    input.read(n1 * k0, &mut rows[..m * b], &mut bytes)?;
                } else {
                    for i in 0..m {
                        let row = &mut rows[i * b..(i + 1) * b];
                        input.read(c0 + n1 * (k0 + i), row, &mut bytes)?;
                    }
                }
                let rows = &rows;
                cols.par_chunks_mut(n2).enumerate().for_each(|(j, col)| {
                    for i in 0..m {
                        col[k0 + i] = rows[i * b + j];
                    }
                });
            }
            cols.par_chunks_mut(n2).enumerate().for_each(|(j, col)| {
                let k1 = (c0 + j) as u64;
                if let (Some((first, inc)), Some(step)) = (coset, step) {
                    let mut t = first * inc.pow([k1]);
                    for x in col.iter_mut() {
                        *x *= t;
                        t *= step;
                    }
                }
            });
            each(&mut cols, n2);
            cols.par_chunks_mut(n2).enumerate().for_each(|(j, col)| {
                let k1 = (c0 + j) as u64;
                if k1 != 0 {
                    let w = root.pow([k1]);
                    let mut t = F::one();
                    for x in col.iter_mut() {
                        *x *= t;
                        t *= w;
                    }
                }
            });
            // Row `j2` of the slab is the `j2`-th scalar of every column, `b` of them.
            for t0 in (0..n2).step_by(rows_per_read) {
                let m = rows_per_read.min(n2 - t0);
                let cols = &cols;
                buf[..m * b * fb]
                    .par_chunks_mut(b * fb)
                    .enumerate()
                    .for_each(|(i, bytes)| {
                        for (j, o) in bytes.chunks_exact_mut(fb).enumerate() {
                            put(&cols[j * n2 + t0 + i], o);
                        }
                    });
                if b == n1 {
                    z.write_at((t0 * n1 * fb) as u64, &buf[..m * b * fb])?;
                } else {
                    for i in 0..m {
                        let at = ((t0 + i) * n1 + c0) * fb;
                        z.write_at(at as u64, &buf[i * b * fb..][..b * fb])?;
                    }
                }
            }
        }
    }

    // Sweep 2: the rows, `r` at a time, contiguous in `z`. Scalar `j1` of row `j2` is
    // output `j2 + n2 j1`, so a piece is `r` consecutive outputs for each of some `j1`.
    let r = (slab / n1).clamp(1, n2);
    let mut rows = vec![F::zero(); r * n1];
    let per_read = (STEP_BYTES / fb).clamp(1, r * n1);
    let mut buf = vec![0u8; per_read * fb];
    // A run longer than a piece goes out in parts of a piece each.
    let len = r.min(piece.max(1));
    let runs_per_piece = (piece / len).clamp(1, n1);
    let mut held = vec![F::zero(); runs_per_piece * len];
    for r0 in (0..n2).step_by(r) {
        for k0 in (0..r * n1).step_by(per_read) {
            let m = per_read.min(r * n1 - k0);
            let bytes = &mut buf[..m * fb];
            z.read_at(((r0 * n1 + k0) * fb) as u64, bytes)?;
            decode_scalars(bytes, fb, &mut rows[k0..k0 + m])?;
        }
        each(&mut rows, n1);
        for i0 in (0..r).step_by(len) {
            let len = len.min(r - i0);
            for j0 in (0..n1).step_by(runs_per_piece) {
                let count = runs_per_piece.min(n1 - j0);
                let rows = &rows;
                held[..count * len]
                    .par_chunks_mut(len)
                    .enumerate()
                    .for_each(|(t, run)| {
                        for (i, o) in run.iter_mut().enumerate() {
                            *o = rows[(i0 + i) * n1 + j0 + t];
                        }
                    });
                let runs = Runs {
                    first: r0 + i0 + n2 * j0,
                    len,
                    stride: n2,
                    count,
                };
                out(runs, &held[..count * len])?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_splits_near_the_square_root_and_fits_the_slab() {
        assert_eq!(shape(1 << 20, 1 << 16), Some((1 << 10, 1 << 10)));
        assert_eq!(shape(1 << 21, 1 << 16), Some((1 << 10, 1 << 11)));
        // At the smallest slab that fits, a column or a row of it is the whole slab.
        assert_eq!(shape(1 << 21, 1 << 11), Some((1 << 10, 1 << 11)));
        assert_eq!(shape(1 << 20, 1 << 10), Some((1 << 10, 1 << 10)));
        assert_eq!(shape(1 << 21, 1 << 10), None);
        assert_eq!(shape(4, 2), Some((2, 2)));
    }

    /// ceremony-phase2-setup-5: the scratch was created 0644 beside the key and kept its
    /// name, so another user could read the H check's coefficients while verify ran.
    #[cfg(unix)]
    #[test]
    fn scratch_is_private_and_nameless() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("snarkrs-scratch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let scratch = Scratch::create(&dir, 0).unwrap();
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let mode = scratch.file.metadata().unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "{mode:o}");
        scratch.write_at(4096, b"coefficients").unwrap();
        let mut back = [0u8; 12];
        scratch.read_at(4096, &mut back).unwrap();
        assert_eq!(&back, b"coefficients");
        drop(scratch);
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn policy_parses() {
        assert_eq!(RamPolicy::parse("auto"), Some(RamPolicy::Auto));
        assert_eq!(RamPolicy::parse(" off "), Some(RamPolicy::Off));
        assert_eq!(RamPolicy::parse("0"), Some(RamPolicy::Off));
        assert_eq!(RamPolicy::parse("64"), Some(RamPolicy::Limit(64 << 20)));
        assert_eq!(RamPolicy::parse("lots"), None);
        assert_eq!(RamPolicy::Off.limit(), None);
        assert_eq!(RamPolicy::Limit(5).limit(), Some(5));
    }

    /// The spilled scalar transform against the in-RAM one on both curves' roots, at slabs
    /// from the least a split allows (a column a slab, a row a piece) to the whole block,
    /// with and without the H check's coset, 128-bit inputs in 16 bytes.
    #[test]
    fn scalar_ntt_is_the_in_ram_transform() {
        use crate::CeremonyCurve;
        use ark_ff::{One, Zero};
        use snarkrs_field::bls12_381::Bls12_381;
        use snarkrs_field::{Bn254, Domain};

        fn case<C: CeremonyCurve>(bits: u32, slab: usize, piece: usize, coset: bool) {
            let n = 1usize << bits;
            let dir = std::env::temp_dir();
            let domain = Domain::<C>::new(n).unwrap();
            let x: Vec<C::ScalarField> = (0..n as u128)
                .map(|i| C::ScalarField::from((i * i + 3) << 90 | i))
                .collect();
            let coset = coset.then(|| {
                let inc = Domain::<C>::new(2 * n).unwrap().group_gen();
                (-C::ScalarField::from(2u64), inc)
            });
            let mut want = x.clone();
            if let Some((first, inc)) = coset {
                let mut t = first;
                for c in want.iter_mut() {
                    *c *= t;
                    t *= inc;
                }
            }
            C::ntt_forward(&C::new_ntt(), &domain, &mut want);

            let file = ScalarFile::create(&dir, n, 16, 0).unwrap();
            for (k, part) in x.chunks(37).enumerate() {
                file.write(37 * k, part).unwrap();
            }
            let mut got = vec![C::ScalarField::zero(); n];
            let mut seen = 0;
            scalar_ntt(
                n,
                domain.group_gen(),
                coset,
                &file,
                C::new_ntt,
                |ntt, a| C::ntt_forward(ntt, &Domain::<C>::new(a.len()).unwrap(), a),
                slab,
                piece,
                &dir,
                |runs, s| {
                    assert_eq!(s.len(), runs.len * runs.count);
                    assert!(s.len() <= piece.max(1) || runs.count == 1);
                    for (i, v) in runs.ranges().flatten().zip(s) {
                        assert!(got[i].is_zero());
                        got[i] = *v + C::ScalarField::one();
                    }
                    for i in [0, s.len() / 2, s.len() - 1] {
                        assert_eq!(got[runs.element(i)], s[i] + C::ScalarField::one());
                    }
                    seen += s.len();
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(seen, n);
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(*g, *w + C::ScalarField::one(), "2^{bits} slab {slab}");
            }
        }

        for bits in [1u32, 2, 7, 10] {
            let n = 1usize << bits;
            let least = 1usize << bits.div_ceil(2);
            for slab in [least, 2 * least, n] {
                for piece in [1, 5, 64, 4 * n] {
                    case::<Bn254>(bits, slab.min(n), piece, bits % 2 == 0);
                    case::<Bls12_381>(bits, slab.min(n), piece, bits % 2 == 1);
                }
            }
        }
        // A scalar wider than the file's records is refused, not cut.
        let file = ScalarFile::create(&std::env::temp_dir(), 1, 4, 0).unwrap();
        let wide = snarkrs_field::Fr::from(1u64 << 32);
        assert!(file.write(0, &[wide]).is_err());
        assert!(file.write(0, &[wide - wide]).is_ok());
    }

    #[test]
    fn scalar_plan_keeps_a_piece_and_a_slab_inside_the_limit() {
        type F = snarkrs_field::Fr;
        // 1 GiB on a 2^25 block with 320-byte points: the 2^19 piece asked for (176 MiB)
        // and a 2^24 slab (512 MiB).
        assert_eq!(
            scalar_plan::<F>(1 << 25, 1 << 30, 1 << 19, 320),
            (1 << 24, 1 << 19)
        );
        // 64 MiB: half of it buys a 2^16 piece (23 MiB), the rest a 2^20 slab (32 MiB).
        assert_eq!(
            scalar_plan::<F>(1 << 21, 64 << 20, 1 << 20, 320),
            (1 << 20, 1 << 16)
        );
        // No limit to speak of: the floors, and never more than the block.
        assert_eq!(
            scalar_plan::<F>(1 << 25, 1, 1 << 19, 320),
            (1 << 16, 1 << 14)
        );
        assert_eq!(
            scalar_plan::<F>(1 << 28, 1, 1 << 19, 320),
            (1 << 16, 1 << 14)
        );
        assert_eq!(
            scalar_plan::<F>(1 << 10, 1, 1 << 19, 320),
            (1 << 10, 1 << 10)
        );
        assert_eq!(scalar_plan::<F>(1, 1 << 40, 1 << 19, 320), (1, 1));
    }
}
