//! The memory of the prover's large buffers: [`zeroed`], which leaves the first touch to
//! whoever fills it, and transparent huge pages ([`huge`]) on Linux where the kernel grants
//! them on request (`madvise` or `always` in
//! `/sys/kernel/mm/transparent_hugepage/enabled`); nothing anywhere else. A cold proof
//! touches hundreds of MB of fresh memory once, a fault every 4 KiB of it otherwise.

/// A huge page on x86_64, and on aarch64 with 4 KiB pages.
pub const HUGE: usize = 2 << 20;

/// `v` as it is, the huge pages that lie whole inside its allocation asked for. For a buffer
/// about to be filled to its capacity: only pages nobody has written fault in as huge ones,
/// and since none reaches past the buffer it takes no more memory than it did. A buffer that
/// holds no whole one, which any under 2 MiB is, is left alone.
#[inline]
pub fn huge<T>(mut v: Vec<T>) -> Vec<T> {
    let bytes = v.capacity() * size_of::<T>();
    if bytes >= HUGE {
        let start = v.as_mut_ptr().cast::<u8>();
        if let Some((from, len)) = whole(start as usize, bytes) {
            // SAFETY: `whole` answers with a range inside the allocation, which `v` owns.
            unsafe { advise(start.add(from), len) };
        }
    }
    v
}

/// A type whose zero is all zero bytes, so zeroed memory holds one.
///
/// # Safety
///
/// Memory of zero bytes, of the type's size and alignment, is a valid value of the type.
pub unsafe trait ZeroBytes: Copy {}

// SAFETY: `K` values side by side, each of zero bytes.
unsafe impl<T: ZeroBytes, const K: usize> ZeroBytes for [T; K] {}

/// `n` zeros straight from the allocator, [`huge`], which at a large size hands out pages the
/// OS has already zeroed. A `vec![ZERO; n]` writes every one of them on the calling thread
/// first; here the parallel pass that fills them is the first to touch them.
pub fn zeroed<T: ZeroBytes>(n: usize) -> Vec<T> {
    let layout = std::alloc::Layout::array::<T>(n).expect("the buffer overflows memory");
    if layout.size() == 0 {
        return Vec::new();
    }
    // SAFETY: `layout` has a nonzero size. The pointer comes from the global allocator with
    // the layout a `Vec<T>` of capacity `n` has, so the `Vec` may own and free it, and its
    // `n` elements are zero bytes, which `ZeroBytes` says are a `T`.
    huge(unsafe {
        let p = std::alloc::alloc_zeroed(layout).cast::<T>();
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(p, n, n)
    })
}

/// The whole huge pages among the `bytes` at address `start`, as an offset and a length.
fn whole(start: usize, bytes: usize) -> Option<(usize, usize)> {
    let from = start.next_multiple_of(HUGE) - start;
    let len = bytes.checked_sub(from)? / HUGE * HUGE;
    (len > 0).then_some((from, len))
}

/// Asks for huge pages under the `len` bytes at `p`, a page boundary. A refusal only costs
/// the huge pages.
///
/// # Safety
/// The range lies inside one live allocation of the caller's.
pub unsafe fn advise(p: *mut u8, len: usize) {
    #[cfg(target_os = "linux")]
    {
        // Declared here rather than taken from `libc`, for one call.
        extern "C" {
            fn madvise(
                addr: *mut core::ffi::c_void,
                len: usize,
                advice: core::ffi::c_int,
            ) -> core::ffi::c_int;
        }
        const MADV_HUGEPAGE: core::ffi::c_int = 14;
        // SAFETY: the caller's range, and the advice changes no contents.
        unsafe { madvise(p.cast(), len, MADV_HUGEPAGE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (p, len);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The range asked for is whole huge pages, inside the buffer, and leaves less than one
    /// at either end.
    #[test]
    fn only_whole_pages_inside_the_buffer() {
        let at = 7 * HUGE;
        for start in [at, at + 16, at + HUGE - 16] {
            for bytes in [0, 1, HUGE - 1, HUGE, 2 * HUGE - 1, 2 * HUGE, 5 * HUGE + 48] {
                let Some((from, len)) = whole(start, bytes) else {
                    assert!(bytes < 2 * HUGE, "{start} {bytes}");
                    continue;
                };
                assert!(len > 0 && len % HUGE == 0 && (start + from) % HUGE == 0);
                assert!(from + len <= bytes && from < HUGE && bytes - from - len < HUGE);
            }
        }
    }

    /// Zeroed memory is the fields' zero at every length, writable to its end, and freed as
    /// the `Vec` it is, grown or not.
    #[test]
    fn zeroed_is_zeros() {
        use crate::bls12_381::raw::{RawFq, RawFq2};
        for n in [0, 1, 1000, 1 << 17] {
            let mut g1 = zeroed::<[RawFq; 2]>(n);
            assert_eq!((g1.len(), g1.capacity()), (n, n));
            assert!(g1.iter().all(|p| *p == [RawFq::ZERO; 2]), "n {n}");
            g1.fill([RawFq::ONE; 2]);
            g1.push([RawFq::ZERO; 2]);
            assert!(g1[..n].iter().all(|p| *p == [RawFq::ONE; 2]));
            let g2 = zeroed::<[RawFq2; 2]>(n);
            assert!(g2.iter().all(|p| *p == [RawFq2::ZERO; 2]), "n {n}");
        }
    }

    /// The contents, the length and the capacity stay as they were.
    #[test]
    fn a_buffer_is_left_as_it_was() {
        let n = 3 * HUGE / 8;
        let v = huge((0..n as u64).collect::<Vec<_>>());
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as u64));
        let mut v = huge(Vec::<u64>::with_capacity(n));
        let (at, room) = (v.as_ptr(), v.capacity());
        v.resize(n, 9);
        assert_eq!((v.as_ptr(), v.capacity()), (at, room));
        assert!(huge(Vec::<[u64; 0]>::new()).is_empty());
    }
}
