//! Room for a key's bases: zeroed memory nobody has written yet.

use snarkrs_field::bls12_381::raw::ZeroBytes;

/// `n` zeros straight from the allocator, which at this size hands out pages the OS has
/// already zeroed. A `vec![ZERO; n]` writes every one of them on the calling thread first;
/// here the parallel pass that fills them is the first to touch them.
pub(super) fn zeroed<T: ZeroBytes>(n: usize) -> Vec<T> {
    let layout = std::alloc::Layout::array::<T>(n).expect("the bases overflow the address space");
    if layout.size() == 0 {
        return Vec::new();
    }
    // SAFETY: `layout` has a nonzero size. The pointer comes from the global allocator with
    // the layout a `Vec<T>` of capacity `n` has, so the `Vec` may own and free it, and its
    // `n` elements are zero bytes, which `ZeroBytes` says are a `T`.
    unsafe {
        let p = std::alloc::alloc_zeroed(layout).cast::<T>();
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(p, n, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};

    /// Zeroed memory is the fields' zero at every length, writable to its end, and freed as
    /// the `Vec` it is, grown or not.
    #[test]
    fn zeroed_is_zeros() {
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
}
