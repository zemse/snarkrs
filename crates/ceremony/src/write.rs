//! The binfile writer, and the on-disk encodings every section body uses.
//!
//! `nSections` is declared before any section exists (`binfileutils.js:46`) and is never
//! revised, so [`BinFileWriter::create`] takes the true count and [`BinFileWriter::finish`]
//! refuses a file that emitted a different number. A writer that lies here produces a file
//! whose reader either stops early or runs off the end, with no error from either side.
//!
//! Section lengths are written as zero and backfilled: `startWriteSection` reserves the u64
//! (`binfileutils.js:57`) and `endWriteSection` seeks back to fill it in (`:63-67`). A file
//! whose write was interrupted therefore has a `0` length in the middle of its chain, which
//! a scanner reads as an empty section and then misparses everything after. That is one of
//! the two truncation shapes [`crate::ptau::Ptau::open_lenient`] looks for.
//!
//! Three of the encoders below carry the same numbers in different forms, and this is the
//! module where they must not be confused:
//!
//! * [`fq_lem`] and the point writers store `x*R mod q` little-endian, which is what
//!   ffjavascript's `toRprLEM` dumps: the internal Montgomery limbs, verbatim.
//! * [`fr_plain`] strips Montgomery; it is what a `.r1cs` coefficient and both header
//!   primes use.
//! * [`fr_double_montgomery`] writes `v * R^2`, which is what and only what zkey section 4
//!   wants. snarkjs' own reader confirms it by multiplying back by `R^-2`
//!   (`readFr2`, `zkey_utils.js:443-446`).
//!
//! Nothing here writes the big-endian non-Montgomery form. That encoding never reaches a
//! file body, only a hash or a challenge file, and it lives in [`crate::transcript`] on
//! purpose.

#[cfg(target_os = "linux")]
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use snarkrs_field::{BigInteger, PrimeField};
use snarkrs_formats::io::{Draft, Reader};

use crate::{CeremonyCurve, CeremonyError};

/// Points per buffered write in the slice and repeat helpers. 8192 G2 points is a 1 MB
/// staging buffer, which is small enough to stay resident and large enough that the
/// syscall count stops mattering on a 2^28 section.
const POINT_BATCH: usize = 8192;

/// Output bytes between two requests to start writeback, see [`Writeback`].
#[cfg(target_os = "linux")]
const WRITEBACK_STEP: u64 = 8 << 20;

/// Starts the device on a file's bytes while the rest of the file is still being
/// computed. Without it every page of a key is still dirty when the stage is synced, and
/// the whole device write waits behind the last point: 2.3 s of a 429 MB key on a 125
/// MiB/s volume, with the pool idle.
///
/// Linux only: `sync_file_range(SYNC_FILE_RANGE_WRITE)` on each `WRITEBACK_STEP` of
/// finished bytes, from a thread of its own because the call sleeps while the device's
/// queue is full, which is whenever the writer is ahead of the device. The thread starts
/// with the first step, so a small file never has one. Elsewhere this does nothing.
///
/// It is a hint and nothing reads its result: a call that fails stops the requests, and
/// the stage's fsync, which [`snarkrs_formats::stage`] still runs on every byte before
/// the rename, is what writes, waits and reports, exactly as when the kernel's own flusher
/// got to the pages first.
struct Writeback {
    /// End of the last range requested, a multiple of the page size.
    #[cfg(target_os = "linux")]
    upto: u64,
    /// The thread and its queue of `(offset, len)`, or why there is none.
    #[cfg(target_os = "linux")]
    worker: Worker,
}

#[cfg(target_os = "linux")]
enum Worker {
    NotStarted,
    Running(
        std::sync::mpsc::Sender<(u64, u64)>,
        std::thread::JoinHandle<()>,
    ),
    Stopped,
}

#[cfg(target_os = "linux")]
impl Writeback {
    fn new() -> Self {
        Self {
            upto: 0,
            worker: Worker::NotStarted,
        }
    }

    /// `end` bytes of `draft` have reached the kernel and all but the last page of them
    /// are final, apart from a section's length, which is rewritten in place later.
    fn written(&mut self, draft: &Draft, end: u64) {
        let Some(file) = draft.file() else { return };
        let end = end & !4095;
        if end < self.upto + WRITEBACK_STEP {
            return;
        }
        if matches!(self.worker, Worker::NotStarted) {
            self.worker = Self::start(file).unwrap_or(Worker::Stopped);
        }
        if let Worker::Running(queue, _) = &self.worker {
            if queue.send((self.upto, end - self.upto)).is_err() {
                self.stop();
            }
        }
        self.upto = end;
    }

    fn start(file: &File) -> std::io::Result<Worker> {
        use std::os::fd::AsRawFd;
        let file = file.try_clone()?;
        let (queue, ranges) = std::sync::mpsc::channel::<(u64, u64)>();
        let thread = std::thread::Builder::new()
            .name("snarkrs-writeback".into())
            .spawn(move || {
                for (offset, len) in ranges {
                    // SAFETY: `sync_file_range` takes a descriptor and three integers, and
                    // `file` keeps the descriptor open for the call.
                    let failed = unsafe {
                        libc::sync_file_range(
                            file.as_raw_fd(),
                            offset as libc::off64_t,
                            len as libc::off64_t,
                            libc::SYNC_FILE_RANGE_WRITE,
                        )
                    } != 0;
                    if failed {
                        break;
                    }
                }
            })?;
        Ok(Worker::Running(queue, thread))
    }

    /// Wait for the thread to hand over what is queued and close its handle on the file.
    fn stop(&mut self) {
        if let Worker::Running(queue, thread) = std::mem::replace(&mut self.worker, Worker::Stopped)
        {
            drop(queue);
            let _ = thread.join();
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for Writeback {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(not(target_os = "linux"))]
impl Writeback {
    fn new() -> Self {
        Self {}
    }

    fn written(&mut self, _draft: &Draft, _end: u64) {}
}

/// Run a complete output operation on an exclusively reserved sibling, then rename it.
///
/// The one-destination case of [`staged_all`], with the ceremony's error type. The
/// staging itself, and what it does and does not promise, is [`snarkrs_formats::stage`].
/// A new file and the in-progress stage are 0600 on Unix and platform defaults
/// elsewhere.
///
/// [`BinFileWriter::create`] itself still creates or truncates its path directly.
#[cfg(not(target_family = "wasm"))]
pub fn staged<T>(
    destination: &Path,
    operation: impl FnOnce(&Path) -> Result<T, CeremonyError>,
) -> Result<T, CeremonyError> {
    staged_all(&[destination], |stages| operation(&stages[0]))
}

#[cfg(not(target_family = "wasm"))]
pub use snarkrs_formats::stage::{staged_all, staged_all_default_mode};

/// A binfile under construction.
///
/// The handle is private on purpose: the length backfill seeks behind the caller's back,
/// so anything that could reach the file could also leave a section header claiming a
/// length that is not there.
pub struct BinFileWriter {
    out: BufWriter<Draft>,
    /// What `create` promised in the preamble.
    declared: u32,
    /// How many sections have actually been closed.
    written: u32,
    /// File offset of the reserved length u64 of the open section, if one is open.
    open_at: Option<u64>,
    /// Payload bytes written into the open section so far.
    section_len: u64,
    /// Length of the file so far, counting what `out` still buffers.
    end: u64,
    writeback: Writeback,
}

impl BinFileWriter {
    /// Create the file and write `magic`, `version` and `n_sections`. `n_sections` is a
    /// promise: [`BinFileWriter::finish`] checks it.
    #[cfg(not(target_family = "wasm"))]
    pub fn create(
        path: &Path,
        magic: &[u8; 4],
        version: u32,
        n_sections: u32,
    ) -> Result<Self, CeremonyError> {
        Self::on(Draft::create(path)?, magic, version, n_sections)
    }

    /// [`BinFileWriter::create`] on an empty draft, of a file on disk or in memory.
    pub fn on(
        draft: Draft,
        magic: &[u8; 4],
        version: u32,
        n_sections: u32,
    ) -> Result<Self, CeremonyError> {
        let mut out = BufWriter::new(draft);
        out.write_all(magic)?;
        out.write_all(&version.to_le_bytes())?;
        out.write_all(&n_sections.to_le_bytes())?;
        Ok(Self {
            out,
            declared: n_sections,
            written: 0,
            open_at: None,
            section_len: 0,
            end: 12,
            writeback: Writeback::new(),
        })
    }

    /// Write the entry header for `id` and reserve its length. One section may be open at
    /// a time; opening a second is a programming error, not a format one.
    pub fn start_section(&mut self, id: u32) -> Result<(), CeremonyError> {
        if self.open_at.is_some() {
            return Err(CeremonyError::malformed(
                id,
                "a section is already open; call end_section first",
            ));
        }
        self.out.write_all(&id.to_le_bytes())?;
        let at = self.out.stream_position()?;
        self.out.write_all(&0u64.to_le_bytes())?;
        self.open_at = Some(at);
        self.section_len = 0;
        self.end += 12;
        Ok(())
    }

    /// Seek back over the payload, write the real length, and return to the end.
    pub fn end_section(&mut self) -> Result<(), CeremonyError> {
        let at = self
            .open_at
            .take()
            .ok_or_else(|| CeremonyError::malformed(0, "end_section without start_section"))?;
        let end = self.out.stream_position()?;
        self.out.seek(SeekFrom::Start(at))?;
        self.out.write_all(&self.section_len.to_le_bytes())?;
        self.out.seek(SeekFrom::Start(end))?;
        self.written += 1;
        self.section_len = 0;
        Ok(())
    }

    /// Flush, and check the section count matches what `create` declared.
    pub fn finish(self) -> Result<(), CeremonyError> {
        self.into_draft().map(drop)
    }

    /// [`BinFileWriter::finish`], handing back what was written to be published.
    pub fn into_draft(self) -> Result<Draft, CeremonyError> {
        if self.open_at.is_some() {
            return Err(CeremonyError::malformed(
                0,
                "finish with a section still open",
            ));
        }
        if self.written != self.declared {
            return Err(CeremonyError::malformed(
                0,
                format!(
                    "declared {} sections, wrote {}",
                    self.declared, self.written
                ),
            ));
        }
        Ok(self.out.into_inner().map_err(|e| e.into_error())?)
    }

    /// The path the file is being written at, an empty one for a file in memory.
    pub fn path(&self) -> &Path {
        self.disk_path().unwrap_or(Path::new(""))
    }

    /// The path of a file on disk, beside which a step that spills puts its scratch.
    pub(crate) fn disk_path(&self) -> Option<&Path> {
        self.out.get_ref().path()
    }

    /// Room in memory for a file of `len` bytes ([`Draft::reserve`]).
    pub(crate) fn reserve(&mut self, len: u64) -> Result<(), CeremonyError> {
        Ok(self.out.get_mut().reserve(len)?)
    }

    /// The file so far, from its start, for a step that hashes what it wrote. The length of
    /// a section still open reads as zero.
    pub(crate) fn reader(&mut self) -> Result<Reader<'_>, CeremonyError> {
        self.out.flush()?;
        Ok(self.out.get_ref().reader()?)
    }

    /// The next `len` payload bytes of the open section, written through `fill` at offsets
    /// of its choosing and in any order: the out-of-core transform produces a block in the
    /// order of its passes, not the file's. `fill` must write every byte, because the
    /// region is not zeroed first.
    pub fn write_region(
        &mut self,
        len: u64,
        fill: impl FnOnce(&mut Region<'_>) -> Result<(), CeremonyError>,
    ) -> Result<(), CeremonyError> {
        if self.open_at.is_none() {
            return Err(CeremonyError::malformed(
                0,
                "write outside a section; call start_section first",
            ));
        }
        self.out.flush()?;
        let file = self.out.get_mut();
        let base = file.stream_position()?;
        fill(&mut Region { file, base, len })?;
        let file = self.out.get_mut();
        file.seek(SeekFrom::Start(base + len))?;
        self.section_len += len;
        self.end += len;
        self.writeback.written(self.out.get_ref(), self.end);
        Ok(())
    }

    /// Payload bytes written into the open section so far. Both contribution writers need
    /// it, because `paramLength` is a count they emit before the params themselves.
    pub fn section_len(&self) -> u64 {
        self.section_len
    }

    /// Every payload byte goes through here, which is why the "is a section open" check
    /// lives here and not in each typed writer. Writing outside a section would land bytes
    /// between two entry headers, where the scanner reads them as the next entry's id and
    /// length: the file then parses, into sections that are not the ones written.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), CeremonyError> {
        if self.open_at.is_none() {
            return Err(CeremonyError::malformed(
                0,
                "write outside a section; call start_section first",
            ));
        }
        self.out.write_all(bytes)?;
        self.section_len += bytes.len() as u64;
        self.end += bytes.len() as u64;
        let buffered = self.out.buffer().len() as u64;
        self.writeback
            .written(self.out.get_ref(), self.end - buffered);
        Ok(())
    }

    pub fn write_u8(&mut self, v: u8) -> Result<(), CeremonyError> {
        self.write_bytes(&[v])
    }

    /// Little-endian, like every integer in these formats except `hashU32`, which is a
    /// hash input and not a file field. See
    /// [`crate::transcript::Transcript::update_u32_be`].
    pub fn write_u32(&mut self, v: u32) -> Result<(), CeremonyError> {
        self.write_bytes(&v.to_le_bytes())
    }

    pub fn write_u64(&mut self, v: u64) -> Result<(), CeremonyError> {
        self.write_bytes(&v.to_le_bytes())
    }

    /// `u32 n8` then the modulus as a plain little-endian integer. Both headers store the
    /// prime this way and neither stores a curve name, so this field is the only thing
    /// identifying the curve.
    pub fn write_prime(&mut self, modulus_le: &[u8]) -> Result<(), CeremonyError> {
        self.write_u32(modulus_le.len() as u32)?;
        self.write_bytes(modulus_le)
    }

    /// A scalar in ordinary form, which is what a `.r1cs` coefficient uses: [`fr_plain`].
    pub fn write_fr_plain<C: CeremonyCurve>(
        &mut self,
        v: &C::ScalarField,
    ) -> Result<(), CeremonyError> {
        self.write_bytes(&fr_plain::<C>(v))
    }

    /// One G1 point, [`g1_lem`].
    pub fn write_g1<C: CeremonyCurve>(&mut self, p: &C::G1Affine) -> Result<(), CeremonyError> {
        let mut out = vec![0u8; C::SG1];
        g1_lem_into::<C>(p, &mut out);
        self.write_bytes(&out)
    }

    /// One G2 point, [`g2_lem`].
    pub fn write_g2<C: CeremonyCurve>(&mut self, p: &C::G2Affine) -> Result<(), CeremonyError> {
        let mut out = vec![0u8; C::SG2];
        g2_lem_into::<C>(p, &mut out);
        self.write_bytes(&out)
    }

    /// A run of G1 points through one staging buffer. The point sections are the bulk of
    /// both file formats, so they are not written a [`Self::write_g1`] at a time.
    pub fn write_g1_slice<C: CeremonyCurve>(
        &mut self,
        points: &[C::G1Affine],
    ) -> Result<(), CeremonyError> {
        self.write_points_into(points, C::SG1, g1_lem_into::<C>)
    }

    /// [`Self::write_g1_slice`] for G2.
    pub fn write_g2_slice<C: CeremonyCurve>(
        &mut self,
        points: &[C::G2Affine],
    ) -> Result<(), CeremonyError> {
        self.write_points_into(points, C::SG2, g2_lem_into::<C>)
    }

    /// The same point `n` times, which is exactly what `powersoftau new` writes into
    /// sections 2 to 6 (`powersoftau_new.js:84-126`). A fresh file is fully determined by
    /// `power`: no randomness, no timestamps, nothing derived from the challenge hash it
    /// returns.
    pub fn write_g1_repeated<C: CeremonyCurve>(
        &mut self,
        p: &C::G1Affine,
        n: usize,
    ) -> Result<(), CeremonyError> {
        let mut one = vec![0u8; C::SG1];
        g1_lem_into::<C>(p, &mut one);
        self.write_repeated_bytes(&one, n)
    }

    /// [`Self::write_g1_repeated`] for G2.
    pub fn write_g2_repeated<C: CeremonyCurve>(
        &mut self,
        p: &C::G2Affine,
        n: usize,
    ) -> Result<(), CeremonyError> {
        let mut one = vec![0u8; C::SG2];
        g2_lem_into::<C>(p, &mut one);
        self.write_repeated_bytes(&one, n)
    }

    /// `points` through one staging buffer, `enc` filling `stride` bytes a point.
    fn write_points_into<T>(
        &mut self,
        points: &[T],
        stride: usize,
        enc: impl Fn(&T, &mut [u8]),
    ) -> Result<(), CeremonyError> {
        let mut buf = vec![0u8; POINT_BATCH.min(points.len().max(1)) * stride];
        for batch in points.chunks(POINT_BATCH) {
            let out = &mut buf[..batch.len() * stride];
            for (p, o) in batch.iter().zip(out.chunks_exact_mut(stride)) {
                enc(p, o);
            }
            self.write_bytes(out)?;
        }
        Ok(())
    }

    fn write_repeated_bytes(&mut self, one: &[u8], n: usize) -> Result<(), CeremonyError> {
        let width = one.len();
        let mut buf = Vec::with_capacity(POINT_BATCH.min(n.max(1)) * width);
        for _ in 0..POINT_BATCH.min(n.max(1)) {
            buf.extend_from_slice(one);
        }
        let mut left = n;
        while left > 0 {
            let take = left.min(POINT_BATCH);
            self.write_bytes(&buf[..take * width])?;
            left -= take;
        }
        Ok(())
    }

    /// Copy a section body straight from another file. `zkey contribute` copies sections
    /// 3 to 7 verbatim (`zkey_contribute.js:76-88`), and `zkey verify` then requires them
    /// to be byte-identical (`zkey_verify_frominit.js:169-197`), so a re-encode here would
    /// fail a check whose error message says nothing about re-encoding.
    pub fn write_section_verbatim(&mut self, id: u32, body: &[u8]) -> Result<(), CeremonyError> {
        self.start_section(id)?;
        self.write_bytes(body)?;
        self.end_section()
    }
}

/// A run of payload bytes [`BinFileWriter::write_region`] reserved.
pub struct Region<'a> {
    file: &'a mut Draft,
    base: u64,
    len: u64,
}

impl Region<'_> {
    /// `bytes` at `offset` from the start of the region.
    pub fn write_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), CeremonyError> {
        if offset + bytes.len() as u64 > self.len {
            return Err(CeremonyError::malformed(
                0,
                format!(
                    "{} bytes at {offset} run past a region of {}",
                    bytes.len(),
                    self.len
                ),
            ));
        }
        self.file.seek(SeekFrom::Start(self.base + offset))?;
        self.file.write_all(bytes)?;
        Ok(())
    }
}

pub use snarkrs_formats::binfile::{fq_lem_into, g1_lem_into, g2_lem_into};
pub use snarkrs_formats::binfile::{fr_double_montgomery_into, r_value};

/// `x * R mod q`, little-endian: the Montgomery limbs as ffjavascript stores them, and the
/// exact inverse of [`snarkrs_formats::binfile::fq`]. `C::N8Q` bytes.
pub fn fq_lem<C: CeremonyCurve>(v: &C::BaseField) -> Vec<u8> {
    let mut out = vec![0u8; C::N8Q];
    fq_lem_into::<C>(v, &mut out);
    out
}

/// The ordinary value, little-endian, `C::N8R` bytes. No Montgomery: what a `.r1cs`
/// coefficient uses.
pub fn fr_plain<C: CeremonyCurve>(v: &C::ScalarField) -> Vec<u8> {
    v.into_bigint().to_bytes_le()
}

/// `v * R^2`, little-endian, `C::N8R` bytes. zkey section 4 only.
///
/// The stored integer is the Montgomery representation of the element whose *value* is
/// `v * R`, since a Montgomery representation is `value * R`. So multiply by `R` and take
/// the limbs rather than the value. Round-trips against
/// [`snarkrs_formats::binfile::fr_double_montgomery`], which reads the limbs back as
/// Montgomery (landing on `v * R`) and multiplies by `R^-1`. Inverts `R` on the spot.
pub fn fr_double_montgomery<C: CeremonyCurve>(v: &C::ScalarField) -> Vec<u8> {
    let mut out = vec![0u8; C::N8R];
    fr_double_montgomery_into::<C>(v, &r_value::<C>(), &mut out);
    out
}

/// Affine `x` then `y`, each [`fq_lem`]. The point at infinity is all zero bytes, which is
/// not a curve point and carries no flag bit: `g1m_isZeroAffine` tests `x == 0 && y == 0`
/// (`build_curve_jacobian_a0.js:50-71`), and `0 * R = 0` so Montgomery form does not
/// change it. `C::SG1` bytes.
pub fn g1_lem<C: CeremonyCurve>(p: &C::G1Affine) -> Vec<u8> {
    let mut out = vec![0u8; C::SG1];
    g1_lem_into::<C>(p, &mut out);
    out
}

/// `x.c0, x.c1, y.c0, y.c1`, each [`fq_lem`]. Note `c0` first: the big-endian hashing form
/// in [`crate::transcript`] puts `c1` first, and the two orders are one function apart.
/// `C::SG2` bytes.
pub fn g2_lem<C: CeremonyCurve>(p: &C::G2Affine) -> Vec<u8> {
    let mut out = vec![0u8; C::SG2];
    g2_lem_into::<C>(p, &mut out);
    out
}

/// [`snarkrs_formats::zkey::Header::write`] straight into a started section.
impl snarkrs_formats::zkey::SectionWrite for BinFileWriter {
    type Error = CeremonyError;
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), CeremonyError> {
        BinFileWriter::write_bytes(self, bytes)
    }
}

#[cfg(test)]
mod publication_tests {
    use super::*;

    fn dir(name: &str) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("snarkrs-publication-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn error_after_finish_preserves_destination_and_cleans_stage() {
        let dir = dir("error");
        let out = dir.join("output");
        for existing in [false, true] {
            if existing {
                std::fs::write(&out, b"old").unwrap();
            }
            let result: Result<(), CeremonyError> = staged(&out, |path| {
                let w = BinFileWriter::create(path, b"test", 1, 0)?;
                w.finish()?;
                assert_eq!(std::fs::read(path)?.len(), 12);
                if existing {
                    assert_eq!(std::fs::read(&out)?, b"old");
                } else {
                    assert!(!out.exists());
                }
                Err(snarkrs_msm::AccelError::device("fake", "late readback", "lost device").into())
            });
            assert!(matches!(
                result,
                Err(CeremonyError::Accel(snarkrs_msm::AccelError::Device { .. }))
            ));
            assert_eq!(
                std::fs::read_dir(&dir).unwrap().count(),
                usize::from(existing)
            );
            if existing {
                assert_eq!(std::fs::read(&out).unwrap(), b"old");
            } else {
                assert!(!out.exists());
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_file_past_a_writeback_step_holds_the_bytes_written() {
        let dir = dir("writeback");
        let out = dir.join("output");
        let step = 8usize << 20;
        let body: Vec<u8> = (0..2 * step + step / 2 + 5)
            .map(|i| ((i * 31) >> 3) as u8)
            .collect();
        staged(&out, |path| {
            let mut w = BinFileWriter::create(path, b"test", 1, 2)?;
            w.start_section(1)?;
            for piece in body.chunks(777_777) {
                w.write_bytes(piece)?;
            }
            w.end_section()?;
            #[cfg(target_os = "linux")]
            assert!((2 * step as u64..=body.len() as u64 + 24).contains(&w.writeback.upto));
            w.start_section(2)?;
            w.write_region(body.len() as u64, |region| {
                let (head, tail) = body.split_at(step + 1);
                region.write_at(head.len() as u64, tail)?;
                region.write_at(0, head)
            })?;
            w.end_section()?;
            #[cfg(target_os = "linux")]
            assert_eq!(
                w.writeback.upto,
                (2 * (body.len() as u64 + 12) + 12) & !4095
            );
            w.finish()
        })
        .unwrap();
        let mut expected = b"test\x01\0\0\0\x02\0\0\0".to_vec();
        for id in [1u32, 2] {
            expected.extend_from_slice(&id.to_le_bytes());
            expected.extend_from_slice(&(body.len() as u64).to_le_bytes());
            expected.extend_from_slice(&body);
        }
        assert!(std::fs::read(&out).unwrap() == expected);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn publishes_empty_data_and_returns_report() {
        let dir = dir("empty");
        let out = dir.join("output");
        std::fs::write(&out, b"old").unwrap();
        assert_eq!(
            staged(&out, |path| {
                std::fs::write(path, [])?;
                Ok(7)
            })
            .unwrap(),
            7
        );
        assert!(std::fs::read(&out).unwrap().is_empty());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rename_failure_cleans_stage_without_touching_directory() {
        let dir = dir("rename");
        let out = dir.join("output");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(out.join("sentinel"), b"old").unwrap();
        let result = staged(&out, |path| {
            std::fs::write(path, b"new")?;
            Ok(())
        });
        assert!(matches!(result, Err(CeremonyError::Io(_))));
        assert_eq!(std::fs::read(out.join("sentinel")).unwrap(), b"old");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn operation_io_error_is_preserved() {
        let dir = dir("io-error");
        let out = dir.join("output");
        std::fs::write(&out, b"old").unwrap();
        let result: Result<(), CeremonyError> = staged(&out, |path| {
            std::fs::write(path, b"partial")?;
            Err(std::io::Error::new(std::io::ErrorKind::WriteZero, "injected write failure").into())
        });
        assert!(
            matches!(result, Err(CeremonyError::Io(e)) if e.kind() == std::io::ErrorKind::WriteZero)
        );
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalid_paths_return_errors_without_running_operation() {
        for path in [Path::new(""), Path::new("/"), Path::new("\0")] {
            let result: Result<(), CeremonyError> = staged(path, |_| panic!("invalid destination"));
            assert!(matches!(result, Err(CeremonyError::Io(_))));
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_path_follows_filesystem_support_without_panicking() {
        use std::os::unix::ffi::OsStringExt;
        let dir = dir("non-unicode");
        let out = dir.join(std::ffi::OsString::from_vec(vec![0xff]));
        match std::fs::write(&out, b"old") {
            Ok(()) => {
                staged(&out, |path| {
                    std::fs::write(path, b"new")?;
                    Ok(())
                })
                .unwrap();
                assert_eq!(std::fs::read(&out).unwrap(), b"new");
                assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
            }
            Err(expected) => {
                eprintln!("non-Unicode publication unavailable on this filesystem: {expected}");
                let result = staged(&out, |path| {
                    std::fs::write(path, b"new")?;
                    Ok(())
                });
                assert!(
                    matches!(result, Err(CeremonyError::Io(e)) if e.raw_os_error() == expected.raw_os_error())
                );
                assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn private_stage_preserves_final_mode() {
        use std::os::unix::fs::PermissionsExt;
        let dir = dir("mode");
        let out = dir.join("output");
        for existing in [false, true] {
            if existing {
                std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o640)).unwrap();
            }
            staged(&out, |path| {
                assert_eq!(std::fs::metadata(path)?.permissions().mode() & 0o777, 0o600);
                std::fs::write(path, b"new")?;
                Ok(())
            })
            .unwrap();
            assert_eq!(
                std::fs::metadata(&out).unwrap().permissions().mode() & 0o777,
                if existing { 0o640 } else { 0o600 }
            );
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_written_through_and_loops_refused() {
        use std::os::unix::fs::symlink;
        let dir = dir("symlinks");
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        // A chain of two links, the second dangling into another directory.
        symlink("sub/middle", dir.join("link")).unwrap();
        symlink("target", sub.join("middle")).unwrap();
        for content in [&b"first"[..], b"second"] {
            staged(&dir.join("link"), |stage| {
                assert_eq!(stage.parent().unwrap(), sub);
                std::fs::write(stage, content)?;
                Ok(())
            })
            .unwrap();
            assert_eq!(std::fs::read(sub.join("target")).unwrap(), content);
            assert!(std::fs::symlink_metadata(dir.join("link"))
                .unwrap()
                .file_type()
                .is_symlink());
            assert_eq!(std::fs::read_dir(&sub).unwrap().count(), 2);
        }
        symlink("loop-b", dir.join("loop-a")).unwrap();
        symlink("loop-a", dir.join("loop-b")).unwrap();
        let result: Result<(), CeremonyError> =
            staged(&dir.join("loop-a"), |_| panic!("loop destination"));
        assert!(matches!(result, Err(CeremonyError::Io(_))));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
