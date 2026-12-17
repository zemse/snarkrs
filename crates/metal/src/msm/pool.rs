//! The scratch buffer pool every batch takes its digit, bucket and partial-sum
//! buffers from, and returns them to scrubbed.

use std::sync::Mutex;

use objc2_metal::MTLBuffer;
use snarkrs_groth16::ProveError;

use crate::mtl::{Buffer, Device};

/// Scratch buffers, kept between calls.
///
/// Two measured facts make this worth the code. A `memcpy` into a freshly allocated
/// shared buffer runs at 15.2 GB/s against 54.8 GB/s into one that has already been
/// touched, because the first write to every page faults it in; and the same first-touch
/// cost applies to a kernel's first write. Allocating the counting-sort scratch on every
/// proof would pay that every time, so buffers go back to the pool instead.
pub(super) struct Pool {
    pub(super) device: Device,
    pub(super) free: Mutex<Vec<Buffer>>,
}

impl Pool {
    /// A buffer of at least the product of `factors` bytes, through [`crate::alloc::bytes`].
    ///
    /// The lock is taken back from a poisoned mutex rather than panicked on, the same as
    /// `stages::HResident`'s pool: the vector holds plain buffer handles, so a panic
    /// while it was held leaves nothing half-updated for the next caller to trip over.
    pub(super) fn take(&self, factors: &[usize]) -> Result<Buffer, ProveError> {
        let bytes = crate::alloc::bytes(factors)?.max(4);
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        // Smallest buffer that fits, so a single huge allocation cannot be handed out
        // for every small request and then be unavailable for the one that needs it,
        // and none that would be more than a fifth unused, for the same reason one
        // size down: the first batch with a G2 job beside G1 ones the pool already had
        // buffers for put its 3.4 MB buckets in a 5.5 MB spill buffer, the spill in a
        // 10.5 MB bucket buffer, and so on up, and the pool grew by 32 MB where the
        // job's own scratch is 7 (js_16x16_d32), 240 MB at 2^22.
        let mut best: Option<usize> = None;
        for (i, b) in free.iter().enumerate() {
            if b.length() >= bytes && b.length() - bytes <= bytes / 4 {
                match best {
                    Some(j) if free[j].length() <= b.length() => {}
                    _ => best = Some(i),
                }
            }
        }
        if let Some(i) = best {
            return Ok(free.swap_remove(i));
        }
        drop(free);
        crate::alloc::shared(&self.device, bytes)
    }

    pub(super) fn give(&self, bufs: Vec<Buffer>) {
        // Every one of these held the witness's digits, buckets or partial sums. Zeroed
        // here, outside the lock, rather than on `take`, so what sits in the pool between
        // proofs is zeros. A zeroed page stays resident, so the first-touch cost the pool
        // exists to avoid is not paid again.
        crate::alloc::scrub_on_device(&bufs.iter().collect::<Vec<_>>());
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.extend(bufs);
        // Unbounded reuse would keep every shape any circuit ever asked for. This is a
        // cache, not an arena.
        if free.len() > 48 {
            free.sort_by_key(|b| std::cmp::Reverse(b.length()));
            free.truncate(48);
        }
    }
}
