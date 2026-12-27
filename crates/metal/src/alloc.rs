//! Allocating a shared buffer, and finding out whether it worked.
//!
//! `newBufferWithLength:` returns nil when the allocation fails. Every allocation the
//! prover makes goes through this module, so a failure is an error here rather than a
//! nil handle further on: `contents()` on one answers null, and the next
//! `from_raw_parts_mut` over it writes through address 0, or an encoder binds nil and the
//! command buffer faults, which [`crate::cb::wait_ok`] can only report as an opaque "did
//! not complete".
//!
//! The sizes make that a real condition rather than a theoretical one. An H plan at a
//! 2^20 domain picks c = 15, so its entry array alone is 17 * 2^20 * 8 bytes = 143 MB,
//! with another 36 MB of spill points and 36 MB of buckets beside it: a fifth of a
//! gigabyte of scratch for one job, on a machine that may have 8 GB for everything.
//!
//! A zero-byte request is not a valid `MTLBuffer` either, so a buffer whose `length` is 0
//! is refused the same way. A request above the device's `maxBufferLength` is refused
//! before it reaches the driver, so the error names the limit rather than only the size.
//! A size is the product of its `factors` through [`bytes`], so a product that wraps is
//! refused the same way rather than slipping under that check as a small request.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLDevice, MTLResource, MTLResourceOptions,
};
use snarkrs_groth16::ProveError;

use crate::mtl::{Buffer, CommandQueue, CommandQueueRef, Device, DeviceRef};

/// The product of `factors`, the byte count of a buffer of that shape. One that does not
/// fit in a `usize` is refused with the error an oversized request gets.
pub(crate) fn bytes(factors: &[usize]) -> Result<usize, ProveError> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(|| ProveError::Backend {
            backend: "metal",
            reason: format!("a shared buffer of {factors:?} bytes overflows a usize"),
        })
}

/// `bytes` of shared storage, zeroed by the driver.
pub(crate) fn shared(device: &DeviceRef, bytes: usize) -> Result<Buffer, ProveError> {
    fits(device, bytes)?;
    checked(
        crate::mtl::buffer(device, bytes, MTLResourceOptions::StorageModeShared),
        bytes,
    )
}

/// `bytes` of shared storage holding a copy of what `src` points at. Same contract as
/// `newBufferWithBytes:length:options:`: `src` must be readable for `bytes`.
pub(crate) fn shared_with_data(
    device: &DeviceRef,
    src: *const c_void,
    bytes: usize,
) -> Result<Buffer, ProveError> {
    fits(device, bytes)?;
    let src = NonNull::new(src.cast_mut()).expect("a buffer copied from a null pointer");
    // SAFETY: the caller's contract above.
    let buf = unsafe {
        crate::mtl::buffer_with_data(device, src, bytes, MTLResourceOptions::StorageModeShared)
    };
    checked(buf, bytes)
}

/// A shared buffer over locked pages ([`snarkrs_field::secmem`]), for what follows a secret
/// scalar: never written to swap or a core dump, zeroed when it drops.
pub(crate) struct Locked {
    // Dropped before the pages under it.
    buf: Buffer,
    _pages: snarkrs_field::secmem::Locked<u8>,
}

impl core::ops::Deref for Locked {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        &self.buf
    }
}

/// `bytes` of locked shared storage, zeroed.
pub(crate) fn locked(device: &DeviceRef, bytes: usize) -> Result<Locked, ProveError> {
    fits(device, bytes)?;
    let mut pages = snarkrs_field::secmem::Locked::with_capacity(bytes);
    let (at, len) = pages.pages();
    let at = NonNull::new(at.cast()).expect("a region is not at null");
    // SAFETY: whole pages, held beside the buffer for as long as it lives; every submission
    // that uses a buffer is waited on before the buffer goes.
    let buf =
        unsafe { crate::mtl::buffer_over(device, at, len, MTLResourceOptions::StorageModeShared) };
    Ok(Locked {
        buf: checked(buf, bytes)?,
        _pages: pages,
    })
}

/// Zero a shared buffer from the host. For scratch that held witness-derived data and is
/// going back to a pool, where it would otherwise sit readable until a same-sized proof
/// overwrote it. The caller guarantees the GPU is done with it: every pooled buffer comes
/// back only after its command buffer completed.
pub(crate) fn scrub(buf: &Buffer) {
    let ptr = buf.contents().cast::<u8>().as_ptr();
    let len = buf.length();
    // Split over the pool: one thread's memset left 8 ms on an anon-aadhaar proof's
    // critical path, which is hundreds of MB of scratch. The address travels as a `usize`
    // because a raw pointer is not `Send`.
    const CHUNK: usize = 1 << 20;
    let at = ptr as usize;
    use rayon::prelude::*;
    (0..len.div_ceil(CHUNK)).into_par_iter().for_each(|i| {
        let lo = i * CHUNK;
        let n = CHUNK.min(len - lo);
        // SAFETY: `contents` of a shared buffer is host-visible and `len` bytes long, no
        // command buffer holds it (see above), and the chunks are disjoint.
        unsafe { core::ptr::write_bytes((at + lo) as *mut u8, 0, n) };
    });
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

/// [`scrub`] on the device: one blit fill per buffer in one command buffer, waited on
/// before this returns, so no buffer goes back to a pool or is freed holding what it held.
///
/// A host write to a page the GPU wrote maps that page into the process, so the CPU scrub
/// of a keccak_2048 proof's scratch grew RSS by about 270 MB at an unchanged footprint; a
/// fill leaves the pages where they are. Should the fill not complete, or complete with an
/// error or with a byte it was to zero left as it was, each buffer is zeroed from the host
/// instead, and the queue is replaced, since a queue that refused one submission may refuse
/// every later one. Same caller guarantee as [`scrub`].
pub(crate) fn scrub_on_device(bufs: &[&Buffer]) {
    let Some(first) = bufs.first() else { return };
    if !fill_zero(&first.device(), bufs) {
        for b in bufs {
            scrub(b);
        }
    }
}

/// The queue the fills go on, one per device, made on first use.
static SCRUB_QUEUE: Mutex<Option<(Device, CommandQueue)>> = Mutex::new(None);

/// Whether a fill of every buffer in `bufs` completed: the status `Completed`, no error,
/// and each buffer's first, middle and last byte zero. Metal has returned `Completed` with
/// no error for a buffer whose encoders never ran (BUG-28), so the status alone says
/// nothing about the stores; three bytes a buffer map three pages at most.
fn fill_zero(device: &Device, bufs: &[&Buffer]) -> bool {
    #[cfg(test)]
    if tests::FILL_FAILS.with(|f| f.get()) {
        return false;
    }
    let queue = {
        let mut slot = SCRUB_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        match &*slot {
            Some((d, q)) if core::ptr::eq::<DeviceRef>(&**d, &**device) => q.clone(),
            _ => {
                let Some(q) = crate::mtl::command_queue(device) else {
                    return false;
                };
                *slot = Some((device.clone(), q.clone()));
                q
            }
        }
    };
    let Some(cb) = queue.commandBuffer() else {
        return false;
    };
    let Some(enc) = cb.blitCommandEncoder() else {
        return false;
    };
    #[cfg(test)]
    let skip = tests::FILL_SKIPPED.with(|f| f.get());
    #[cfg(not(test))]
    let skip = false;
    for b in bufs {
        if !skip {
            enc.fillBuffer_range_value(b, NSRange::new(0, b.length()), 0);
        }
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if cb.status() == MTLCommandBufferStatus::Completed
        && cb.error().is_none()
        && bufs.iter().all(|b| spot_zero(b))
    {
        return true;
    }
    let mut slot = SCRUB_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(&*slot, Some((_, q)) if core::ptr::eq::<CommandQueueRef>(&**q, &*queue)) {
        *slot = None;
    }
    false
}

/// Whether the first, middle and last byte of `buf` are zero.
fn spot_zero(buf: &Buffer) -> bool {
    let n = buf.length();
    let p = buf.contents().cast::<u8>().as_ptr();
    // SAFETY: a shared buffer of `n` bytes whose fill has completed, read at offsets
    // under `n`.
    n == 0
        || [0, n / 2, n - 1]
            .iter()
            .all(|&i| unsafe { p.add(i).read_volatile() } == 0)
}

fn fits(device: &DeviceRef, bytes: usize) -> Result<(), ProveError> {
    let max = device.maxBufferLength();
    if bytes > max {
        return Err(ProveError::Backend {
            backend: "metal",
            reason: format!("a {bytes}-byte shared buffer is over the device's {max}-byte limit"),
        });
    }
    Ok(())
}

fn checked(buf: Option<Buffer>, bytes: usize) -> Result<Buffer, ProveError> {
    match buf {
        Some(buf) if buf.length() != 0 => Ok(buf),
        _ => Err(ProveError::Backend {
            backend: "metal",
            reason: format!("could not allocate a {bytes}-byte shared buffer"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Set, [`fill_zero`] reports a fill that did not complete, without submitting it.
        pub(super) static FILL_FAILS: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
        /// Set, [`fill_zero`] commits its command buffer with no fill in it, which
        /// completes with no error and zeroes nothing.
        pub(super) static FILL_SKIPPED: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    fn filled(device: &DeviceRef, bytes: usize) -> Buffer {
        let buf = shared(device, bytes).unwrap();
        // SAFETY: a fresh shared buffer of `bytes`, which no command buffer holds.
        unsafe { core::ptr::write_bytes(buf.contents().cast::<u8>().as_ptr(), 0xa5, bytes) };
        buf
    }

    fn zeroed(buf: &Buffer) -> bool {
        // SAFETY: a shared buffer no command buffer holds, `length` bytes long.
        let got = unsafe {
            core::slice::from_raw_parts(buf.contents().cast::<u8>().as_ptr(), buf.length())
        };
        got.iter().all(|&b| b == 0)
    }

    /// Every byte of every buffer, an odd length and one past 2^20 among them, whether the
    /// fill completes or the host takes over.
    #[test]
    fn a_device_scrub_zeroes_every_buffer() {
        let device = crate::mtl::system_default().expect("no Metal device");
        for fails in [false, true] {
            FILL_FAILS.with(|f| f.set(fails));
            let bufs: Vec<Buffer> = [4usize, 4099, (1 << 20) + 12]
                .iter()
                .map(|&n| filled(&device, n))
                .collect();
            assert_eq!(fill_zero(&device, &bufs.iter().collect::<Vec<_>>()), !fails);
            for b in &bufs {
                assert_eq!(zeroed(b), !fails, "{} bytes, fill alone", b.length());
            }
            let bufs: Vec<Buffer> = [4usize, 4099, (1 << 20) + 12]
                .iter()
                .map(|&n| filled(&device, n))
                .collect();
            scrub_on_device(&bufs.iter().collect::<Vec<_>>());
            for b in &bufs {
                assert!(zeroed(b), "{} bytes, fill fails: {fails}", b.length());
            }
        }
        FILL_FAILS.with(|f| f.set(false));
        scrub_on_device(&[]);
    }

    /// A fill that completes with no error and stores nothing is not a scrub: the host
    /// zeroes every buffer.
    #[test]
    fn a_completed_fill_that_stored_nothing_is_not_trusted() {
        let device = crate::mtl::system_default().expect("no Metal device");
        FILL_SKIPPED.with(|f| f.set(true));
        let bufs: Vec<Buffer> = [4usize, 4099, (1 << 20) + 12]
            .iter()
            .map(|&n| filled(&device, n))
            .collect();
        let refs: Vec<&Buffer> = bufs.iter().collect();
        assert!(!fill_zero(&device, &refs));
        assert!(bufs.iter().all(|b| !zeroed(b)));
        scrub_on_device(&refs);
        FILL_SKIPPED.with(|f| f.set(false));
        for b in &bufs {
            assert!(zeroed(b), "{} bytes", b.length());
        }
    }

    #[test]
    fn a_request_over_max_buffer_length_is_refused() {
        let device = crate::mtl::system_default().expect("no Metal device");
        let max = device.maxBufferLength();
        for bytes in [max + 1, usize::MAX] {
            let err = shared(&device, bytes).err().expect("refused");
            assert!(
                matches!(
                    err,
                    ProveError::Backend {
                        backend: "metal",
                        ..
                    }
                ),
                "{err}"
            );
            // Never read: the size check refuses first.
            let src = [0u8; 4];
            let err = shared_with_data(&device, src.as_ptr().cast(), bytes)
                .err()
                .expect("refused");
            assert!(
                matches!(
                    err,
                    ProveError::Backend {
                        backend: "metal",
                        ..
                    }
                ),
                "{err}"
            );
        }
    }

    #[test]
    fn a_wrapping_byte_count_is_refused() {
        assert_eq!(bytes(&[3, 32, 8]).unwrap(), 768);
        assert_eq!(bytes(&[]).unwrap(), 1);
        assert_eq!(bytes(&[usize::MAX, 0]).unwrap(), 0);
        // 2^60 x 32 wraps to 0, and 2^62 + 1 x 4 to 4: both would pass the size check
        // as small requests if multiplied with `*`.
        for factors in [[1usize << 60, 32], [(1 << 62) + 1, 4], [usize::MAX, 2]] {
            let err = bytes(&factors).expect_err("refused");
            assert!(
                matches!(
                    err,
                    ProveError::Backend {
                        backend: "metal",
                        ..
                    }
                ),
                "{err}"
            );
        }
        assert_eq!(bytes(&[1 << 30, 1 << 30, 1 << 3]).unwrap(), 1 << 63);
        assert!(bytes(&[1 << 30, 1 << 30, 1 << 3, 2]).is_err());
    }

    #[test]
    fn an_ordinary_request_is_allocated() {
        let device = crate::mtl::system_default().expect("no Metal device");
        assert_eq!(shared(&device, 4096).unwrap().length(), 4096);
        let src = [7u8; 64];
        let buf = shared_with_data(&device, src.as_ptr().cast(), src.len()).unwrap();
        assert_eq!(buf.length(), 64);
        // SAFETY: a fresh shared buffer of 64 bytes, which no command buffer holds.
        let got = unsafe { core::slice::from_raw_parts(buf.contents().cast::<u8>().as_ptr(), 64) };
        assert_eq!(got, src);
    }
}
