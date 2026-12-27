//! Scratch that is zeroed before it goes back to the allocator. Bucket arrays, a round's
//! pending entries and denominators, inversion prefixes and running sums hold partial sums
//! of the bases weighted by the scalars, a witness's in a proof, and the scan holds the
//! scalars themselves (the class of findings 14 and 25).

use core::sync::atomic::{compiler_fence, Ordering};
use rayon::prelude::*;

use crate::pages::huge;

/// Bytes past which a wipe spreads its writes over the pool: a scan, never a bucket array.
const PAR_BYTES: usize = 16 << 20;

/// Bytes per task of a parallel wipe.
const PAR_CHUNK: usize = 1 << 20;

/// Zero `n` bytes at `p` by volatile writes, eight bytes a store where aligned.
///
/// # Safety
/// `p..p + n` is one allocation this thread may write, and nothing reads it as a `T`
/// afterwards unless zero bytes are a valid `T`.
pub(crate) unsafe fn zero(p: *mut u8, n: usize) {
    let head = p.align_offset(8).min(n);
    let words = (n - head) / 8;
    // SAFETY: every offset is below `n`, inside the allocation; the words are aligned.
    unsafe {
        for i in 0..head {
            core::ptr::write_volatile(p.add(i), 0);
        }
        let w = p.add(head).cast::<u64>();
        for i in 0..words {
            core::ptr::write_volatile(w.add(i), 0);
        }
        for i in head + 8 * words..n {
            core::ptr::write_volatile(p.add(i), 0);
        }
    }
}

/// Zero field elements in place so the stores survive: volatile writes the optimiser may
/// not drop as dead, then one fence. A zero element is a valid one, so the slice stays
/// readable.
///
/// Not `zeroize`'s slice impl, which is correct and costs a fence per element on one
/// thread: 4-7% of a warm CPU proof on js_16x16_d32 and keccak256 for H plus stage 0's B
/// and C. This is the same writes spread over the pool, with the fence paid once.
pub fn scrub_slice<P: ark_ff::FpConfig<N>, const N: usize>(v: &mut [ark_ff::Fp<P, N>]) {
    v.par_chunks_mut(1 << 12).for_each(|chunk| {
        for x in chunk {
            for limb in x.0 .0.iter_mut() {
                // SAFETY: `limb` is a valid, aligned, exclusive `&mut u64`.
                unsafe { core::ptr::write_volatile(limb, 0) };
            }
        }
    });
    compiler_fence(Ordering::SeqCst);
}

/// Zero `v`'s whole allocation, the capacity past its length too, and leave it empty:
/// volatile writes the optimiser may not drop, then one fence, as [`scrub_slice`].
pub fn wipe<T: Copy>(v: &mut Vec<T>) {
    v.clear();
    let bytes = v.capacity() * size_of::<T>();
    let p = v.as_mut_ptr().cast::<u8>();
    if bytes < PAR_BYTES {
        // SAFETY: the allocation is `bytes` long and `v`'s alone; with the length at 0
        // every byte is spare capacity, which any bytes may fill.
        unsafe { zero(p, bytes) };
    } else {
        let at = p as usize;
        (0..bytes.div_ceil(PAR_CHUNK))
            .into_par_iter()
            .for_each(|i| {
                let lo = i * PAR_CHUNK;
                // SAFETY: as above; the tasks write disjoint ranges of it.
                unsafe { zero((at + lo) as *mut u8, PAR_CHUNK.min(bytes - lo)) };
            });
    }
    compiler_fence(Ordering::SeqCst);
}

/// A `Vec` that [`wipe`]s itself when it drops, and wipes the buffer it outgrows rather than
/// handing it back as it is: `push`, `extend_from_slice`, `extend` and `resize` here grow by
/// hand. The rest is the `Vec`'s, through `Deref`. `Debug` prints the length, not the values.
pub struct Wiped<T: Copy>(Vec<T>);

impl<T: Copy> core::fmt::Debug for Wiped<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Wiped")
            .field("len", &self.0.len())
            .finish_non_exhaustive()
    }
}

impl<T: Copy> Wiped<T> {
    pub const fn new() -> Self {
        Wiped(Vec::new())
    }

    pub fn with_capacity(n: usize) -> Self {
        Wiped(huge(Vec::with_capacity(n)))
    }

    /// Room for `more` past the length, in a new buffer when the old one is short.
    #[inline(always)]
    fn room(&mut self, more: usize) {
        if self.0.capacity() - self.0.len() < more {
            self.grow(more);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, more: usize) {
        let want = (self.0.len() + more).max(2 * self.0.capacity()).max(4);
        let mut grown = huge(Vec::with_capacity(want));
        grown.extend_from_slice(&self.0);
        wipe(&mut self.0);
        self.0 = grown;
    }

    /// Room for `more` past the length, as `Vec::reserve`, for a callee that grows the
    /// `Vec` itself.
    pub fn reserve(&mut self, more: usize) {
        self.room(more);
    }

    #[inline(always)]
    pub fn push(&mut self, x: T) {
        self.room(1);
        self.0.push(x);
    }

    pub fn extend_from_slice(&mut self, s: &[T]) {
        self.room(s.len());
        self.0.extend_from_slice(s);
    }

    pub fn extend(&mut self, it: impl IntoIterator<Item = T>) {
        let it = it.into_iter();
        self.room(it.size_hint().0);
        for x in it {
            self.push(x);
        }
    }

    pub fn resize(&mut self, n: usize, x: T) {
        self.room(n.saturating_sub(self.0.len()));
        self.0.resize(n, x);
    }
}

impl<T: Copy> Default for Wiped<T> {
    fn default() -> Self {
        Wiped::new()
    }
}

impl<T: Copy> From<Vec<T>> for Wiped<T> {
    fn from(v: Vec<T>) -> Self {
        Wiped(v)
    }
}

impl<T: Copy> FromIterator<T> for Wiped<T> {
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        let mut v = Wiped::new();
        v.extend(it);
        v
    }
}

impl<T: Copy> core::ops::Deref for Wiped<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T: Copy> core::ops::DerefMut for Wiped<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}

impl<'a, T: Copy> IntoIterator for &'a Wiped<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a, T: Copy> IntoIterator for &'a mut Wiped<T> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}

impl<T: Copy> Drop for Wiped<T> {
    fn drop(&mut self) {
        wipe(&mut self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes of `v`'s allocation, its spare capacity included.
    fn bytes<T: Copy>(v: &Vec<T>) -> Vec<u8> {
        let n = v.capacity() * size_of::<T>();
        // SAFETY: test only; every byte read was written by the test or by `zero`.
        unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), n) }.to_vec()
    }

    /// A wipe zeroes the capacity past the length and odd-sized elements, serial and split.
    #[test]
    fn wipe_zeroes_the_whole_allocation() {
        let mut v: Vec<[u8; 3]> = vec![[0xff; 3]; 1001];
        v.truncate(10);
        wipe(&mut v);
        assert!(v.is_empty());
        assert!(bytes(&v).iter().all(|&b| b == 0));
        let mut big: Vec<u64> = vec![u64::MAX; (PAR_BYTES + 12345) / 8];
        big.truncate(1);
        wipe(&mut big);
        assert!(bytes(&big).iter().all(|&b| b == 0));
    }

    /// A scrub zeroes every element, on one task and split over the pool.
    #[test]
    fn scrub_slice_zeroes_every_element() {
        use ark_ff::{AdditiveGroup, Field};
        for n in [3, 3 << 12] {
            let mut v = vec![crate::Fr::ONE; n];
            scrub_slice(&mut v);
            assert!(v.iter().all(|x| *x == crate::Fr::ZERO));
            let mut w = vec![crate::bls12_381::Fq::ONE; n];
            scrub_slice(&mut w);
            assert!(w.iter().all(|x| *x == crate::bls12_381::Fq::ZERO));
        }
    }

    /// Growing by hand moves to a new buffer and keeps every element.
    #[test]
    fn growth_keeps_the_contents() {
        let mut v: Wiped<u64> = Wiped::with_capacity(4);
        v.extend_from_slice(&[u64::MAX; 4]);
        let old = v.as_ptr();
        v.push(7);
        assert_ne!(old, v.as_ptr());
        assert_eq!(&v[..], &[u64::MAX, u64::MAX, u64::MAX, u64::MAX, 7]);
        v.resize(100, 1);
        v.extend((0..50).map(|i| i as u64));
        assert_eq!(v.len(), 150);
        assert_eq!(v[149], 49);
    }
}
