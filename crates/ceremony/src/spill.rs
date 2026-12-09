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
//! The sub-transforms are the in-RAM path's own, many at once ([`SpillGroup::ifft_each`]),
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

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ark_ff::Field;
use rayon::prelude::*;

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
/// the output's own when `dir` is `None`.
#[derive(Clone, Debug)]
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

    /// The directory a scratch file beside `out` goes in.
    pub(crate) fn dir_for(&self, out: &Path) -> PathBuf {
        match &self.dir {
            Some(d) => d.clone(),
            None => match out.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
                _ => PathBuf::from("."),
            },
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
    /// The inverse FFT of every block of `n` in `a`, `1/n` included.
    fn ifft_each(&self, a: &mut [Self::W], n: usize) -> Result<(), CeremonyError>;
    /// `ws[i] <- [base^(first + i)] ws[i]`.
    fn scale_powers(&self, ws: &mut [Self::W], base: Self::F, first: u64);
    /// The inverse of the primitive `n`-th root the in-RAM transform of `n` points uses,
    /// whose powers the shorter transforms' roots are: snarkjs' on both curves, which on
    /// BLS12-381 is not arkworks'.
    fn root_inv(&self, n: usize) -> Self::F;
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
pub(crate) struct Scratch {
    path: PathBuf,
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
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok(Scratch { path, file })
    }

    pub(crate) fn write_at(&self, offset: u64, bytes: &[u8]) -> Result<(), CeremonyError> {
        #[cfg(unix)]
        std::os::unix::fs::FileExt::write_all_at(&self.file, bytes, offset)?;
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
        let _ = std::fs::remove_file(&self.path);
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
            g.ifft_each(&mut cols, n2)?;
            cols.par_chunks_mut(n2).enumerate().for_each(|(j, col)| {
                let k1 = (c0 + j) as u64;
                if k1 != 0 {
                    g.scale_powers(col, w_inv.pow([k1]), 0);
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
        g.ifft_each(&mut rows, n1)?;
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
}
