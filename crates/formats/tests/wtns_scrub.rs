//! A `.wtns` that fails to read leaves no copy of the witness behind, and one that reads
//! leaves none once the witness drops.
//!
//! Its own test binary, because the check is an allocator: every block of a watched size
//! is searched for the witness's bytes as it is freed, which is the last moment anything
//! can see them and the first at which a later allocation can.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use snarkrs_field::{Bn254, CurveId, Fr, PrimeField};
use snarkrs_formats::wtns::WitnessOf;

struct Watch;

static SIZE: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);
static DIRTY: AtomicUsize = AtomicUsize::new(0);
static NEEDLE: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Watch {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == SIZE.load(Ordering::SeqCst) {
            // Safety: the block is still allocated and `layout.size()` bytes long.
            let block = unsafe { std::slice::from_raw_parts(ptr, layout.size()) };
            let needle = NEEDLE.load(Ordering::SeqCst).to_le_bytes();
            FREED.fetch_add(1, Ordering::SeqCst);
            if block.windows(needle.len()).any(|w| w == needle) {
                DIRTY.fetch_add(1, Ordering::SeqCst);
            }
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Watch = Watch;

const N: usize = 37;

/// A secret value below r, distinct in every byte from the file's framing.
fn secret() -> [u8; 32] {
    let mut s = [0x5a; 32];
    s[31] = 0x01;
    s
}

/// A `.wtns` of `N` elements, `w[0] = one` and every other the secret, its `Vec` exactly
/// as long as the file.
fn wtns(one: [u8; 32], last: [u8; 32]) -> Vec<u8> {
    let mut f = b"wtns".to_vec();
    f.extend(2u32.to_le_bytes());
    f.extend(2u32.to_le_bytes());
    f.extend(1u32.to_le_bytes());
    f.extend(40u64.to_le_bytes());
    f.extend(32u32.to_le_bytes());
    f.extend(CurveId::Bn254.r_le());
    f.extend((N as u32).to_le_bytes());
    f.extend(2u32.to_le_bytes());
    f.extend((32 * N as u64).to_le_bytes());
    f.extend(one);
    for _ in 1..N - 1 {
        f.extend(secret());
    }
    f.extend(last);
    f.into_boxed_slice().into_vec()
}

/// Read `bytes` as a witness, expect it refused, and count what was freed at `size` with
/// `needle` in it.
fn freed(bytes: Vec<u8>, size: usize, needle: [u8; 8]) -> (usize, usize) {
    SIZE.store(size, Ordering::SeqCst);
    NEEDLE.store(u64::from_le_bytes(needle), Ordering::SeqCst);
    FREED.store(0, Ordering::SeqCst);
    DIRTY.store(0, Ordering::SeqCst);
    let refused = WitnessOf::<Bn254>::from_bytes(bytes).is_err();
    SIZE.store(0, Ordering::SeqCst);
    assert!(refused);
    (FREED.load(Ordering::SeqCst), DIRTY.load(Ordering::SeqCst))
}

/// One test, because the watch is global and the cases must not overlap.
#[test]
fn a_refused_wtns_is_scrubbed() {
    let mut one = [0u8; 32];
    one[0] = 1;
    let mut two = one;
    two[0] = 2;
    let good = wtns(one, secret());
    assert_eq!(
        WitnessOf::<Bn254>::from_bytes(good.clone()).unwrap()[N - 1],
        Fr::from_le_bytes_mod_order(&secret())
    );
    let raw: [u8; 8] = secret()[..8].try_into().unwrap();

    // The section chain refuses it, so the file's own buffer is all there is.
    let mut bad_magic = good.clone();
    bad_magic[0] = b'x';
    let mut past_end = good.clone();
    let at = past_end.len() - 32 * N - 8;
    past_end[at..at + 8].copy_from_slice(&(32 * N as u64 + 1).to_le_bytes());
    for (case, bytes) in [("bad magic", bad_magic), ("section past EOF", past_end)] {
        let size = bytes.len();
        assert_eq!(freed(bytes, size, raw), (1, 0), "{case}");
    }

    // The records decode, then the witness is refused: the decoded vector is the copy.
    let decoded = Fr::from_le_bytes_mod_order(&secret());
    // Safety: `Fr` is 32 bytes of plain limbs.
    let limbs = unsafe { std::slice::from_raw_parts(&decoded as *const Fr as *const u8, 32) };
    let limbs: [u8; 8] = limbs[..8].try_into().unwrap();
    for (case, bytes) in [
        ("w[0] is not 1", wtns(two, secret())),
        ("an element is not below r", wtns(one, [0xff; 32])),
    ] {
        let (n, dirty) = freed(bytes.clone(), 32 * N, limbs);
        assert!(n >= 1 && dirty == 0, "{case}: {n} freed, {dirty} dirty");
        let size = bytes.len();
        assert_eq!(freed(bytes, size, raw), (1, 0), "{case}: the file");
    }

    // Read, then dropped: the witness zeroes its own buffer, with no holder's help.
    SIZE.store(32 * N, Ordering::SeqCst);
    NEEDLE.store(u64::from_le_bytes(limbs), Ordering::SeqCst);
    FREED.store(0, Ordering::SeqCst);
    DIRTY.store(0, Ordering::SeqCst);
    drop(WitnessOf::<Bn254>::from_bytes(good.clone()).unwrap());
    SIZE.store(0, Ordering::SeqCst);
    let (n, dirty) = (FREED.load(Ordering::SeqCst), DIRTY.load(Ordering::SeqCst));
    assert!(
        n >= 1 && dirty == 0,
        "a read witness: {n} freed, {dirty} dirty"
    );
}
