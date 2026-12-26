//! Where a file is read from and written to: a path, or memory.
//!
//! Every command that takes files has one body, over [`Input`] and [`Output`], and a form
//! that takes paths around it. A path is what it always was: an input is mapped, an output
//! is staged beside its destination and renamed over it ([`crate::stage`]). In memory an
//! input is a shared buffer nothing copies, and an output is a buffer the caller's vector is
//! replaced by only once the operation has succeeded, so a failure leaves the vector as it
//! was, as it leaves a file. Nothing of either touches the disk.
//!
//! On wasm there is no filesystem, so neither has a path there.

#[cfg(not(target_family = "wasm"))]
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
#[cfg(not(target_family = "wasm"))]
use std::path::PathBuf;
use std::sync::Arc;

use crate::binfile::{BinFile, Scan};
use crate::FormatError;

/// A file to read. Cloning it copies no bytes.
#[derive(Clone)]
pub enum Input {
    #[cfg(not(target_family = "wasm"))]
    Path(PathBuf),
    Bytes(Arc<Vec<u8>>),
}

#[cfg(not(target_family = "wasm"))]
impl From<&Path> for Input {
    fn from(path: &Path) -> Self {
        Input::Path(path.to_path_buf())
    }
}

#[cfg(not(target_family = "wasm"))]
impl From<&PathBuf> for Input {
    fn from(path: &PathBuf) -> Self {
        Input::Path(path.clone())
    }
}

#[cfg(not(target_family = "wasm"))]
impl From<PathBuf> for Input {
    fn from(path: PathBuf) -> Self {
        Input::Path(path)
    }
}

impl From<Vec<u8>> for Input {
    fn from(bytes: Vec<u8>) -> Self {
        Input::Bytes(Arc::new(bytes))
    }
}

impl From<Arc<Vec<u8>>> for Input {
    fn from(bytes: Arc<Vec<u8>>) -> Self {
        Input::Bytes(bytes)
    }
}

impl From<&Input> for Input {
    fn from(input: &Input) -> Self {
        input.clone()
    }
}

/// The path, or how many bytes: they may be a witness.
impl std::fmt::Debug for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Input::Path(path) => f.debug_tuple("Path").field(path).finish(),
            Input::Bytes(bytes) => write!(f, "Bytes({})", bytes.len()),
        }
    }
}

/// The path, for a message, or words for a file that has none.
impl std::fmt::Display for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Input::Path(path) => path.display().fmt(f),
            Input::Bytes(_) => f.write_str("the bytes given"),
        }
    }
}

impl Input {
    /// The path of a file on disk.
    pub fn path(&self) -> Option<&Path> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Input::Path(path) => Some(path),
            Input::Bytes(_) => None,
        }
    }

    /// The file as a binfile, a path mapped and bytes shared.
    pub fn binfile(&self, magic: &[u8; 4], max_version: u32) -> Result<BinFile, FormatError> {
        self.binfile_with(magic, max_version, Scan::Strict)
    }

    /// [`Input::binfile`] with the scan mode spelled out.
    pub fn binfile_with(
        &self,
        magic: &[u8; 4],
        max_version: u32,
        scan: Scan,
    ) -> Result<BinFile, FormatError> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Input::Path(path) => BinFile::open_with(path, magic, max_version, scan),
            Input::Bytes(bytes) => {
                BinFile::from_shared_with(bytes.clone(), magic, max_version, scan)
            }
        }
    }

    /// The file from its start, unbuffered.
    pub fn reader(&self) -> io::Result<Reader<'_>> {
        Ok(match self {
            #[cfg(not(target_family = "wasm"))]
            Input::Path(path) => Reader::File(File::open(path)?),
            Input::Bytes(bytes) => Reader::Bytes(io::Cursor::new(bytes)),
        })
    }

    /// The whole file, copied out of memory only while something else still holds it.
    pub fn into_bytes(self) -> io::Result<Vec<u8>> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Input::Path(path) => std::fs::read(path),
            Input::Bytes(bytes) => {
                Ok(Arc::try_unwrap(bytes).unwrap_or_else(|shared| shared.to_vec()))
            }
        }
    }
}

/// A file being read front to back.
pub enum Reader<'a> {
    #[cfg(not(target_family = "wasm"))]
    File(File),
    Bytes(io::Cursor<&'a [u8]>),
}

impl Reader<'_> {
    /// Bytes of the whole file, wherever the reader is in it.
    pub fn total_len(&self) -> io::Result<u64> {
        Ok(match self {
            #[cfg(not(target_family = "wasm"))]
            Reader::File(file) => file.metadata()?.len(),
            Reader::Bytes(bytes) => bytes.get_ref().len() as u64,
        })
    }
}

impl Read for Reader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Reader::File(file) => file.read(buf),
            Reader::Bytes(bytes) => bytes.read(buf),
        }
    }
}

impl Seek for Reader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Reader::File(file) => file.seek(pos),
            Reader::Bytes(bytes) => bytes.seek(pos),
        }
    }
}

/// A file to write.
pub enum Output<'a> {
    #[cfg(not(target_family = "wasm"))]
    Path(PathBuf),
    /// Replaced by the file once it is complete, and left as it was on an error.
    Bytes(&'a mut Vec<u8>),
}

#[cfg(not(target_family = "wasm"))]
impl From<&Path> for Output<'_> {
    fn from(path: &Path) -> Self {
        Output::Path(path.to_path_buf())
    }
}

#[cfg(not(target_family = "wasm"))]
impl From<&PathBuf> for Output<'_> {
    fn from(path: &PathBuf) -> Self {
        Output::Path(path.clone())
    }
}

#[cfg(not(target_family = "wasm"))]
impl From<PathBuf> for Output<'_> {
    fn from(path: PathBuf) -> Self {
        Output::Path(path)
    }
}

impl<'a> From<&'a mut Vec<u8>> for Output<'a> {
    fn from(bytes: &'a mut Vec<u8>) -> Self {
        Output::Bytes(bytes)
    }
}

impl std::fmt::Debug for Output<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Output::Path(path) => f.debug_tuple("Path").field(path).finish(),
            Output::Bytes(_) => f.write_str("Bytes"),
        }
    }
}

impl Output<'_> {
    /// Run `operation` on an empty [`Draft`] and publish what it hands back: a path through
    /// [`crate::stage::staged_all`], whose new files are 0600 on Unix, and memory by
    /// replacing the caller's vector. An error publishes nothing.
    pub fn write<T, E: From<io::Error>>(
        self,
        operation: impl FnOnce(Draft) -> Result<(T, Draft), E>,
    ) -> Result<T, E> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Output::Path(path) => crate::stage::staged_all(&[&path], |stages| {
                // The draft's handle is closed here, before the rename.
                let (result, _) = operation(Draft::create(&stages[0])?)?;
                Ok(result)
            }),
            Output::Bytes(out) => {
                let (result, draft) = operation(Draft::memory())?;
                #[allow(irrefutable_let_patterns)]
                if let Store::Memory(bytes) = draft.0 {
                    *out = bytes.into_inner();
                }
                Ok(result)
            }
        }
    }

    /// [`Output::write`] of a file already whole.
    pub fn write_all(self, bytes: &[u8]) -> io::Result<()> {
        self.write(|mut draft| {
            draft.write_all(bytes)?;
            Ok(((), draft))
        })
    }

    /// [`Output::write`] through a buffer, which is flushed after `operation`.
    pub fn write_buffered<T, E: From<io::Error>>(
        self,
        operation: impl FnOnce(&mut BufWriter<Draft>) -> Result<T, E>,
    ) -> Result<T, E> {
        self.write(|draft| {
            let mut w = BufWriter::new(draft);
            let result = operation(&mut w)?;
            Ok((result, w.into_inner().map_err(|e| e.into_error())?))
        })
    }
}

/// A file being written, not yet where it was asked for: a stage on disk, or a buffer.
pub struct Draft(Store);

enum Store {
    #[cfg(not(target_family = "wasm"))]
    File {
        file: File,
        path: PathBuf,
    },
    Memory(io::Cursor<Vec<u8>>),
}

impl Draft {
    /// The file at `path` itself, created or truncated.
    #[cfg(not(target_family = "wasm"))]
    pub fn create(path: &Path) -> io::Result<Self> {
        Ok(Self(Store::File {
            file: File::create(path)?,
            path: path.to_path_buf(),
        }))
    }

    fn memory() -> Self {
        Self(Store::Memory(io::Cursor::new(Vec::new())))
    }

    /// Where it is being written, for one on disk.
    pub fn path(&self) -> Option<&Path> {
        match &self.0 {
            #[cfg(not(target_family = "wasm"))]
            Store::File { path, .. } => Some(path),
            Store::Memory(_) => None,
        }
    }

    /// The open file, for one on disk.
    #[cfg(not(target_family = "wasm"))]
    pub fn file(&self) -> Option<&File> {
        match &self.0 {
            Store::File { file, .. } => Some(file),
            Store::Memory(_) => None,
        }
    }

    /// Room for a file of `len` bytes, so one in memory is not copied as it grows. Nothing
    /// for one on disk.
    pub fn reserve(&mut self, len: u64) -> io::Result<()> {
        match &mut self.0 {
            #[cfg(not(target_family = "wasm"))]
            Store::File { .. } => Ok(()),
            Store::Memory(bytes) => {
                let len = usize::try_from(len).map_err(|_| too_large())?;
                let bytes = bytes.get_mut();
                bytes
                    .try_reserve_exact(len.saturating_sub(bytes.len()))
                    .map_err(|_| too_large())
            }
        }
    }

    /// What has been written so far, from the start, on a handle of its own.
    pub fn reader(&self) -> io::Result<Reader<'_>> {
        Ok(match &self.0 {
            #[cfg(not(target_family = "wasm"))]
            Store::File { path, .. } => Reader::File(File::open(path)?),
            Store::Memory(bytes) => Reader::Bytes(io::Cursor::new(bytes.get_ref())),
        })
    }
}

/// Memory for the file ran out: an error, where a vector left to grow would abort.
fn too_large() -> io::Error {
    io::Error::new(
        io::ErrorKind::OutOfMemory,
        "the file does not fit in memory",
    )
}

impl Write for Draft {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match &mut self.0 {
            #[cfg(not(target_family = "wasm"))]
            Store::File { file, .. } => file.write(buf),
            Store::Memory(bytes) => {
                let end = usize::try_from(bytes.position())
                    .ok()
                    .and_then(|at| at.checked_add(buf.len()))
                    .ok_or_else(too_large)?;
                let vec = bytes.get_mut();
                vec.try_reserve(end.saturating_sub(vec.len()))
                    .map_err(|_| too_large())?;
                bytes.write(buf)
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.0 {
            #[cfg(not(target_family = "wasm"))]
            Store::File { file, .. } => file.flush(),
            Store::Memory(_) => Ok(()),
        }
    }
}

impl Seek for Draft {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match &mut self.0 {
            #[cfg(not(target_family = "wasm"))]
            Store::File { file, .. } => file.seek(pos),
            Store::Memory(bytes) => bytes.seek(pos),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn both(name: &str, check: impl Fn(&dyn Fn(Op) -> io::Result<()>, &dyn Fn() -> Vec<u8>)) {
        let dir = std::env::temp_dir().join(format!("snarkrs-io-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out");
        std::fs::write(&path, b"old").unwrap();
        check(&|op| Output::from(&path).write(op), &|| {
            std::fs::read(&path).unwrap()
        });
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();

        let out = std::cell::RefCell::new(b"old".to_vec());
        check(
            &|op| Output::from(&mut *out.borrow_mut()).write(op),
            &|| out.borrow().clone(),
        );
    }

    type Op = fn(Draft) -> io::Result<((), Draft)>;

    /// A draft written out of order, read back and backfilled is the same file either way.
    #[test]
    fn a_draft_seeks_and_reads_back() {
        both("seek", |write, read| {
            write(|mut d| {
                d.reserve(9)?;
                d.write_all(b"0123")?;
                d.seek(SeekFrom::Start(6))?;
                d.write_all(b"678")?;
                d.seek(SeekFrom::Start(4))?;
                d.write_all(b"45")?;
                let mut back = String::new();
                let mut r = d.reader()?;
                assert_eq!(r.total_len()?, 9);
                r.seek(SeekFrom::Start(3))?;
                r.read_to_string(&mut back)?;
                assert_eq!(back, "345678");
                assert_eq!(d.stream_position()?, 6);
                Ok(((), d))
            })
            .unwrap();
            assert_eq!(read(), b"012345678");
        });
    }

    #[test]
    fn a_failure_leaves_the_output_as_it_was() {
        both("failure", |write, read| {
            let failed = write(|mut d| {
                d.write_all(b"partial")?;
                Err(io::Error::other("injected"))
            });
            assert_eq!(failed.unwrap_err().to_string(), "injected");
            assert_eq!(read(), b"old");
        });
    }

    #[test]
    fn a_buffer_that_cannot_grow_is_an_error() {
        let mut out = Vec::new();
        let r = Output::from(&mut out).write::<(), io::Error>(|mut d| {
            d.reserve(u64::MAX)?;
            Ok(((), d))
        });
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::OutOfMemory);
        let r = Output::from(&mut out).write::<(), io::Error>(|mut d| {
            d.seek(SeekFrom::Start(u64::MAX - 1))?;
            d.write_all(b"abc")?;
            Ok(((), d))
        });
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::OutOfMemory);
        assert!(out.is_empty());
    }

    #[test]
    fn an_input_reads_the_same_from_a_path_and_from_bytes() {
        let path = std::env::temp_dir().join(format!("snarkrs-io-input-{}", std::process::id()));
        std::fs::write(&path, b"hello").unwrap();
        for input in [Input::from(&path), Input::from(b"hello".to_vec())] {
            let mut r = input.reader().unwrap();
            assert_eq!(r.total_len().unwrap(), 5);
            let mut text = String::new();
            r.read_to_string(&mut text).unwrap();
            assert_eq!(text, "hello");
            assert_eq!(input.clone().into_bytes().unwrap(), b"hello");
        }
        assert_eq!(format!("{:?}", Input::from(b"secret".to_vec())), "Bytes(6)");
        std::fs::remove_file(path).unwrap();
    }
}
