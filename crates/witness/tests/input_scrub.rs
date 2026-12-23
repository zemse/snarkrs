//! Reading an input's values leaves no copy of them behind: no block freed while a witness
//! is computed holds a limb of any input value, reduced mod p.
//!
//! Its own test binary, because the check is an allocator: while armed, every block freed
//! is searched for the values' limbs, which is the last moment anything can see them and
//! the first at which a later allocation can.
#![cfg(feature = "wasm")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use snarkrs_field::PrimeField;
use snarkrs_witness::{Input, WitnessCalculator};

struct Watch;

const MAX_NEEDLES: usize = 64;

static ARMED: AtomicBool = AtomicBool::new(false);
static NEEDLES: [AtomicU64; MAX_NEEDLES] = [const { AtomicU64::new(0) }; MAX_NEEDLES];
static N_NEEDLES: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);
static DIRTY: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Watch {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ARMED.load(Ordering::SeqCst) {
            // Safety: the block is still allocated and `layout.size()` bytes long.
            let block = unsafe { std::slice::from_raw_parts(ptr, layout.size()) };
            FREED.fetch_add(1, Ordering::SeqCst);
            let n = N_NEEDLES.load(Ordering::SeqCst);
            let dirty = block.as_chunks::<8>().0.iter().any(|w| {
                let w = u64::from_le_bytes(*w);
                NEEDLES[..n].iter().any(|x| x.load(Ordering::SeqCst) == w)
            });
            if dirty {
                DIRTY.fetch_add(1, Ordering::SeqCst);
            }
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Watch = Watch;

/// tiny_mul's three inputs as a 2,000-digit decimal, a negative decimal and a hex string:
/// each reduced value's four limbs are watched, and no block freed during the witness holds
/// one, where the BigUint each value was read into was freed unscrubbed. The module works
/// in Montgomery form, and wasmtime's store frees that unscrubbed; only the reading is
/// checked here.
#[test]
fn reading_the_inputs_frees_no_copy_of_them() {
    let wasm = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts/tiny_mul/circuit_js/circuit.wasm");
    let Ok(bytes) = std::fs::read(&wasm) else {
        resources::skip(format_args!("missing {}", wasm.display()));
        return;
    };
    let calc = WitnessCalculator::new(&bytes).unwrap();
    let decimal: String = (0..2000)
        .map(|i: u32| char::from(b'1' + (i.wrapping_mul(7919) % 9) as u8))
        .collect();
    let negative = "-98765432109876543210987654321098765432109876543210987654321";
    let hex = "0x1d2c3b4a5968778695a4b3c2d1e0f1e2d3c4b5a69788796a5b4c3d2e1f0e1d2c";
    let text = format!(r#"{{"a":"{decimal}","b":"{negative}","c":"{hex}"}}"#);
    let input = Input::from_json_str(&text).unwrap();
    let want = calc.calculate::<snarkrs_field::Fr>(&input).unwrap();
    let mut n = 0;
    // Wires 2, 3 and 4 are a, b and c.
    for x in &want[2..5] {
        for limb in x.into_bigint().0 {
            NEEDLES[n].store(limb, Ordering::SeqCst);
            n += 1;
        }
    }
    N_NEEDLES.store(n, Ordering::SeqCst);

    FREED.store(0, Ordering::SeqCst);
    DIRTY.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);
    let got = calc.calculate::<snarkrs_field::Fr>(&input);
    ARMED.store(false, Ordering::SeqCst);
    let got = got.unwrap();
    assert_eq!(got, want);
    assert!(FREED.load(Ordering::SeqCst) > 0);
    assert_eq!(DIRTY.load(Ordering::SeqCst), 0);
}
