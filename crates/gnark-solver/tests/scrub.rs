//! A solve leaves no copy of the secret inputs behind: not in the solution once it drops,
//! not in a solve that fails, not in a hint's inputs and outputs, not in the dump buffer.
//!
//! Its own test binary, because the check is an allocator: while armed, every block freed
//! is searched for the secrets' bytes, which is the last moment anything can see them and
//! the first at which a later allocation can.

use snarkrs_field::{BigInteger, Fr, PrimeField};
use snarkrs_gnark_solver::{hints, sp1, GnarkR1cs, Solver};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

struct Watch;

const MAX_NEEDLES: usize = 256;

static ARMED: AtomicBool = AtomicBool::new(false);
static NEEDLES: [AtomicU64; MAX_NEEDLES] = [const { AtomicU64::new(0) }; MAX_NEEDLES];
static N_NEEDLES: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);
static DIRTY: AtomicUsize = AtomicUsize::new(0);
/// Freed blocks of exactly this size must be all zero.
static ZERO_SIZE: AtomicUsize = AtomicUsize::new(0);
static ZERO_FREED: AtomicUsize = AtomicUsize::new(0);
static ZERO_DIRTY: AtomicUsize = AtomicUsize::new(0);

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
            if layout.size() == ZERO_SIZE.load(Ordering::SeqCst) {
                ZERO_FREED.fetch_add(1, Ordering::SeqCst);
                if block.iter().any(|&b| b != 0) {
                    ZERO_DIRTY.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Watch = Watch;

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

/// The circuit, public and secret inputs of a fixture.
fn case(name: &str) -> (GnarkR1cs<Fr>, Vec<Fr>, Vec<Fr>) {
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(testdata(&format!("{name}.json"))).unwrap()).unwrap();
    let values = |k: &str| -> Vec<Fr> {
        json[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| sp1::parse_go_int(v.as_str().unwrap()).unwrap())
            .collect()
    };
    let circuit = json["circuit"].as_str().unwrap();
    let r1cs = GnarkR1cs::<Fr>::read(&testdata(&format!("{circuit}.r1cs"))).unwrap();
    (r1cs, values("public"), values("secret"))
}

/// Watch for every secret above 16 by its low Montgomery limb, and for those of 2^20 and up
/// by their low canonical limb too: a smaller integer turns up in any block as a count.
fn watch(secret: &[Fr]) {
    let mut n = 0;
    let mut add = |needle: u64| {
        NEEDLES[n].store(needle, Ordering::SeqCst);
        n += 1;
    };
    for x in secret {
        let canonical = x.into_bigint();
        let small = |max: u64| canonical.0[1..].iter().all(|&l| l == 0) && canonical.0[0] < max;
        if !small(17) {
            add(x.0 .0[0]);
        }
        if !small(1 << 20) {
            add(canonical.0[0]);
        }
    }
    assert!(n > 0);
    N_NEEDLES.store(n, Ordering::SeqCst);
}

/// Run `f` armed and count what was freed and what of that held a secret.
fn freed(f: impl FnOnce()) -> (usize, usize) {
    FREED.store(0, Ordering::SeqCst);
    DIRTY.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);
    f();
    ARMED.store(false, Ordering::SeqCst);
    (FREED.load(Ordering::SeqCst), DIRTY.load(Ordering::SeqCst))
}

/// One test, because the watch is global and the cases must not overlap.
#[test]
fn a_solve_leaves_no_secret_behind() {
    // Every hint the solver ships and all four of SP1's run on lowlevel.
    let (r1cs, public, secret) = case("lowlevel");
    assert!(secret.iter().any(|x| !x.into_bigint().is_zero()));
    watch(&secret);
    let solver = Solver::<Fr>::sp1();
    let (n, dirty) = freed(|| {
        let s = solver.solve(&r1cs, &public, &secret).unwrap();
        assert_eq!(s.w[2..2 + secret.len()], secret[..]);
    });
    assert!(n >= 3 && dirty == 0, "solved: {n} freed, {dirty} dirty");

    for name in [
        "lowlevel_unsatisfied",
        "lowlevel_hint_error",
        "frontend_unsatisfied",
    ] {
        let (r1cs, public, secret) = case(name);
        watch(&secret);
        let (n, dirty) = freed(|| {
            assert!(solver.solve(&r1cs, &public, &secret).is_err());
        });
        assert!(n >= 3 && dirty == 0, "{name}: {n} freed, {dirty} dirty");
    }

    // nTrits of a full-width input.
    let x = -Fr::from(12345u64);
    watch(&[x]);
    let mut trits = vec![Fr::from(0u64); 161];
    let (n, dirty) = freed(|| hints::n_trits(&[x], &mut trits).unwrap());
    assert_eq!((n, dirty), (0, 0), "nTrits");

    // The dump's buffer holds the last chunk it wrote, B's tail here.
    let (r1cs, public, secret) = case("frontend");
    let s = solver.solve(&r1cs, &public, &secret).unwrap();
    let mut out = Vec::with_capacity(1 << 21);
    ZERO_SIZE.store(1 << 20, Ordering::SeqCst);
    ZERO_FREED.store(0, Ordering::SeqCst);
    ZERO_DIRTY.store(0, Ordering::SeqCst);
    freed(|| s.write_dump(&mut out).unwrap());
    ZERO_SIZE.store(0, Ordering::SeqCst);
    assert_eq!(
        (
            ZERO_FREED.load(Ordering::SeqCst),
            ZERO_DIRTY.load(Ordering::SeqCst)
        ),
        (1, 0)
    );
    assert_eq!(
        out,
        std::fs::read(testdata("frontend.solution.bin")).unwrap()
    );
}
