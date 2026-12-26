//! Pippenger multi-scalar multiplication over BLS12-381 G1 and G2.
//!
//! Fresh for this curve, on `snarkrs_field::bls12_381`'s raw layer; BN254's MSM above is
//! untouched. The shape:
//!
//! - **GLV on both groups** with the 128-bit eigenvalue `lambda = z^2 - 1`
//!   ([`glv::split`]): every base comes with its endomorphism image `(beta x, y)`, every
//!   255-bit scalar becomes two below `2^128`, so a window pass covers twice the points and
//!   half the bits. The split is one Barrett division, no lattice.
//! - **Signed digits** over 129 bits, `2^(c-1)` buckets a window, a negative digit a negated
//!   `y`.
//! - **Batched affine buckets** ([`snarkrs_field::bls12_381::fill`]): one shared inversion a
//!   round, about 5M + 1S a bucket visit against the XYZZ madd's 8M + 2S.
//! - **Windows and point ranges in parallel**: each task fills its own buckets for one
//!   window over one range and reduces them; the window sums are recombined by Horner.
//! - **AVX-512 IFMA** on x86_64 where the CPU has it ([`MsmCurve`]): the same fill eight
//!   entries a vector in radix 2^52, on bases converted once per key; the window sums are
//!   the same points, in another XYZZ form.
//!
//! The GLV image of a base is only `[lambda] P` when `P` is in the prime-order subgroup;
//! keys are checked for that at load (`snarkrs_field::bls12_381::subgroup`). Points at
//! infinity and zero scalars cost nothing past the prescan, except under [`Work::Constant`].
//!
//! [`glv::split`]: crate::bls12_381::glv::split
//! [`MsmCurve`]: crate::bls12_381::MsmCurve

pub mod accel;
pub mod batch;
pub mod device;
pub mod glv;
mod grouped;
#[cfg(target_arch = "x86_64")]
mod ifma;
mod shifted;
pub mod subgroup;

pub use accel::{BlsAccelGroup, BlsGroupFft, BlsMsmBackend};
pub use grouped::{msm_grouped_on, Groups};
pub use shifted::{msm_shifted, ShiftedBases, ShiftedG1};

use ark_ec::short_weierstrass::{Affine, Projective};
use ark_ec::AffineRepr;
use ark_ff::{PrimeField, Zero};
use rayon::prelude::*;
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::point::{glv_endo, BlsCurve, Xyzz, GLV_LAMBDA};
use snarkrs_field::bls12_381::subgroup::SubgroupError;
use snarkrs_field::bls12_381::{g1, g2, Fr};
use snarkrs_field::mont::MontField;
use snarkrs_field::raw::RawField;
use snarkrs_field::stages::stage;

use crate::wipe::Wiped;

/// Bits the signed recoding of a half-scalar is laid out over: the halves are below
/// `2^128`, and one more bit absorbs the top window's carry, so it is always zero.
const RECODE_BITS: usize = 129;

/// Widest window. 2^15 buckets of G1 is 3 MiB of affine coordinates per task.
const MAX_WINDOW: u32 = 16;

/// Most entries per shared inversion.
const BATCH: usize = 1024;

/// A range must hold at least this many entries per bucket to be split off: every extra
/// range pays another bucket reduction.
const CHUNK_BUCKET_RATIO: usize = 8;

/// The bases of one MSM in the layout the bucket loop reads: for base `i`, its raw affine
/// coordinates at `2i` and its GLV image at `2i + 1`, or, built [`Bases::from_parts_with`]
/// no images, the coordinates alone at `i` and the image made as a slot is read. A base at
/// infinity is stored as zeros and flagged in `infinity`.
pub struct Bases<P: BlsCurve> {
    /// Empty where `rows` holds the slots: the IFMA fill reads nothing else.
    xy: Vec<[P::F; 2]>,
    /// Whether `xy` holds a base alone, its image made on each read: one more field
    /// multiplication a slot read, for half the scalar fill's bytes.
    bare: bool,
    infinity: Vec<bool>,
    /// The slots as [`MsmCurve::pack_parts`] lays them out, `row` u64 each from element `skew`
    /// on, which is a cache line boundary; empty where the IFMA fill does not run.
    rows: Vec<u64>,
    row: usize,
    skew: usize,
}

/// A contiguous range of a [`Bases`], which is what [`msm`] reads.
pub struct BasesView<'a, P: BlsCurve> {
    xy: &'a [[P::F; 2]],
    /// As [`Bases::bare`]: slot `s` is `xy[s / 2]`, its GLV image when `s` is odd.
    bare: bool,
    infinity: &'a [bool],
    rows: &'a [u64],
    /// Whether the scalars the view is summed under are public ([`msm_affine_public`]).
    /// Only the IFMA fill asks.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    public: bool,
}

impl<P: BlsCurve> Clone for BasesView<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P: BlsCurve> Copy for BasesView<'_, P> {}

impl<P: BlsCurve> BasesView<'_, P> {
    pub fn len(&self) -> usize {
        self.infinity.len()
    }

    /// The raw affine coordinates of slot `s` in the scalar fill's layout. Which slots are
    /// read is the scan's, so under [`Work::Constant`] the key's alone.
    #[inline(always)]
    fn slot(&self, s: usize) -> [P::F; 2] {
        if !self.bare {
            return self.xy[s];
        }
        let p = self.xy[s / 2];
        if s & 1 == 0 {
            p
        } else {
            glv_endo::<P>(p)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.infinity.is_empty()
    }
}

/// The groups [`msm`] runs on. Each takes the x86 AVX-512 IFMA fill where the CPU has it
/// and the scalar [`BucketFill`] everywhere else.
pub trait MsmCurve: BlsCurve {
    /// Every slot of a [`Bases`] over `parts` as a row of the IFMA fill, the row's length
    /// in u64 and the element the first row starts at, or `None` where that fill does not
    /// run.
    fn pack_parts(parts: &[&[Affine<Self>]]) -> Option<(Vec<u64>, usize, usize)>;

    /// One window over the scan entries `idx` and `val` on the IFMA fill, or `None` where
    /// `bases` carries no rows.
    fn fast_window(
        bases: BasesView<'_, Self>,
        idx: &[u32],
        val: &[u128],
        w: usize,
        c: u32,
        copies: usize,
        work: Work,
    ) -> Option<Xyzz<Self::F>>;

    /// `Self::pack` from affine points, a row a point, no GLV image.
    fn pack_points(points: &[Affine<Self>]) -> Option<(Vec<u64>, usize, usize)>;

    /// The batched subgroup check of `points` on the IFMA fill, or `None` where that fill
    /// does not run.
    fn fast_subgroup_check(points: &[Affine<Self>]) -> Option<Result<(), SubgroupError>>;
}

macro_rules! msm_curve {
    ($cfg:ty) => {
        impl MsmCurve for $cfg {
            fn pack_parts(parts: &[&[Affine<Self>]]) -> Option<(Vec<u64>, usize, usize)> {
                #[cfg(target_arch = "x86_64")]
                {
                    use ifma::Lanes;
                    let row = 2 * <<Self as ifma::IfmaCurve>::L as Lanes>::LIMBS;
                    ifma::pack_parts::<Self>(parts).map(|(rows, skew)| (rows, row, skew))
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = parts;
                    None
                }
            }

            fn fast_window(
                bases: BasesView<'_, Self>,
                idx: &[u32],
                val: &[u128],
                w: usize,
                c: u32,
                copies: usize,
                work: Work,
            ) -> Option<Xyzz<Self::F>> {
                if bases.rows.is_empty() {
                    return None;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    Some(ifma::window_range::<Self>(
                        bases, idx, val, w, c, copies, work,
                    ))
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = (idx, val, w, c, copies, work);
                    unreachable!("rows are only packed on x86_64")
                }
            }

            fn pack_points(points: &[Affine<Self>]) -> Option<(Vec<u64>, usize, usize)> {
                #[cfg(target_arch = "x86_64")]
                {
                    use ifma::Lanes;
                    let row = 2 * <<Self as ifma::IfmaCurve>::L as Lanes>::LIMBS;
                    ifma::pack_points::<Self>(points).map(|(rows, skew)| (rows, row, skew))
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = points;
                    None
                }
            }

            fn fast_subgroup_check(points: &[Affine<Self>]) -> Option<Result<(), SubgroupError>> {
                #[cfg(target_arch = "x86_64")]
                {
                    ifma::available().then(|| ifma::subgroup::check::<Self>(points))
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = points;
                    None
                }
            }
        }
    };
}

msm_curve!(g1::Config);
msm_curve!(g2::Config);

impl<P: MsmCurve> Bases<P> {
    pub fn new(points: &[Affine<P>]) -> Self {
        Self::from_parts(&[points])
    }

    /// The parts one after another, as one set of bases.
    pub fn from_parts(parts: &[&[Affine<P>]]) -> Self {
        Self::build(parts, true, true)
    }

    /// [`Self::from_parts`], the GLV images stored only if `images`; see [`Self::image_bytes`].
    /// The IFMA fill's rows always carry them.
    pub fn from_parts_with(parts: &[&[Affine<P>]], images: bool) -> Self {
        Self::build(parts, true, images)
    }

    /// The bytes storing the GLV images of `n` bases adds to a [`Bases`]: half its scalar
    /// layout, nothing where the IFMA fill's rows are built instead.
    pub fn image_bytes(n: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        if ifma::available() {
            return 0;
        }
        n * core::mem::size_of::<[P::F; 2]>()
    }

    /// [`Self::from_parts`], with `packed` false for the raw coordinates even where the
    /// IFMA fill runs, and `images` false for the bare layout.
    fn build(parts: &[&[Affine<P>]], packed: bool, images: bool) -> Self {
        let n = parts.iter().map(|p| p.len()).sum();
        let mut infinity = vec![false; n];
        let packed = packed
            .then(|| {
                stage(format_args!("  {n} bases: IFMA rows"), || {
                    P::pack_parts(parts)
                })
            })
            .flatten();
        if let Some((rows, row, skew)) = packed {
            // The rows are all the IFMA fill reads: 128 bytes a G1 slot where the raw
            // coordinates beside them made it 224, 256 for 448 in G2.
            let mut at = 0;
            for points in parts {
                infinity[at..at + points.len()]
                    .par_iter_mut()
                    .zip(points.par_iter())
                    .with_min_len(1 << 12)
                    .for_each(|(i, p)| *i = p.is_zero());
                at += points.len();
            }
            return Bases {
                xy: Vec::new(),
                bare: false,
                infinity,
                rows,
                row,
                skew,
            };
        }
        let per = if images { 2 } else { 1 };
        let mut xy = stage(format_args!("  {n} bases x {per}: allocate"), || {
            vec![[P::F::ZERO; 2]; per * n]
        });
        let mut at = 0;
        for points in parts {
            let len = points.len();
            xy[per * at..per * (at + len)]
                .par_chunks_mut(per * 1024)
                .zip(infinity[at..at + len].par_chunks_mut(1024))
                .zip(points.par_chunks(1024))
                .for_each(|((xy, inf), pts)| {
                    for ((slots, i), p) in xy.chunks_exact_mut(per).zip(inf).zip(pts) {
                        *i = p.is_zero();
                        if !p.is_zero() {
                            let raw = P::raw_xy(p);
                            slots[0] = raw;
                            if images {
                                slots[1] = glv_endo::<P>(raw);
                            }
                        }
                    }
                });
            at += len;
        }
        Bases {
            xy,
            bare: !images,
            infinity,
            rows: Vec::new(),
            row: 0,
            skew: 0,
        }
    }

    /// [`Self::new`] without the IFMA rows, so every MSM on it takes the scalar fill.
    #[cfg(all(test, target_arch = "x86_64"))]
    fn scalar_only(points: &[Affine<P>]) -> Self {
        Self::build(&[points], false, true)
    }
}

impl<P: BlsCurve> Bases<P> {
    pub fn len(&self) -> usize {
        self.infinity.len()
    }

    pub fn is_empty(&self) -> bool {
        self.infinity.is_empty()
    }

    /// Whether the bases are held as raw coordinates, which [`msm_grouped_on`] sums, and
    /// not as the IFMA fill's rows.
    pub fn raw(&self) -> bool {
        self.rows.is_empty()
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.xy.len() * core::mem::size_of::<[P::F; 2]>()
            + self.infinity.len()
            + self.rows.len() * 8
    }

    /// Bases `range`.
    pub fn view(&self, range: core::ops::Range<usize>) -> BasesView<'_, P> {
        let rows = if self.rows.is_empty() {
            &[][..]
        } else {
            &self.rows[self.skew..][2 * range.start * self.row..2 * range.end * self.row]
        };
        let per = if self.bare { 1 } else { 2 };
        let xy = if self.xy.is_empty() {
            &[][..]
        } else {
            &self.xy[per * range.start..per * range.end]
        };
        BasesView {
            xy,
            bare: self.bare,
            infinity: &self.infinity[range],
            rows,
            public: false,
        }
    }

    /// Every base.
    pub fn all(&self) -> BasesView<'_, P> {
        self.view(0..self.len())
    }
}

/// The MSM policy, as the BLS12-381 CPU MSM plans it, which BN254's
/// `CpuMsm::constant_work` also picks.
///
/// [`Work::Constant`]: both GLV halves of every scalar whose base is not at infinity go
/// through the bucket loop, a zero half included, and a zero digit costs a mixed addition
/// into a bucket nobody reads. Which bases are at infinity is fixed by the key, so the entry
/// count, the window width, the ranges, every allocation and the number of additions depend
/// on the key and not on the witness.
///
/// Not constant time: the batched fill's conflict rounds, the order of bucket hits and the
/// GLV split's final correction (zero to two subtractions) still follow the scalar values,
/// and a dummy addition is an XYZZ madd where a bucket visit is a batched affine one.
///
/// [`Work::Variable`]: zero scalars, zero halves and zero digits are skipped, so running
/// time and allocation size follow how many witness entries are zero.
pub use snarkrs_field::Work;

/// The scalars that reach the buckets: `idx[k]` is the slot in [`Bases::xy`] that the
/// half-scalar `val[k]` multiplies. Bases at infinity are already gone, and under
/// [`Work::Variable`] zero scalars and zero halves too.
struct Scan {
    idx: Wiped<u32>,
    val: Wiped<u128>,
}

/// Scalars per prescan task.
const SCAN_CHUNK: usize = 1 << 12;

fn prescan<P: BlsCurve>(bases: BasesView<'_, P>, scalars: &[Fr], work: Work) -> Scan {
    assert_eq!(
        bases.len(),
        scalars.len(),
        "MSM length mismatch: {} bases, {} scalars",
        bases.len(),
        scalars.len()
    );
    assert!(
        2 * bases.len() <= u32::MAX as usize,
        "too many bases for 32-bit indices"
    );
    let parts: Vec<(Wiped<u32>, Wiped<u128>)> = scalars
        .par_chunks(SCAN_CHUNK)
        .enumerate()
        .map(|(c, chunk)| {
            let base = c * SCAN_CHUNK;
            let mut idx = Wiped::with_capacity(2 * chunk.len());
            let mut val = Wiped::with_capacity(2 * chunk.len());
            for (j, s) in chunk.iter().enumerate() {
                let i = base + j;
                if bases.infinity[i] || (work == Work::Variable && s.is_zero()) {
                    continue;
                }
                let (k1, k2) = glv::split(&s.into_bigint().0);
                if work == Work::Constant || k1 != 0 {
                    idx.push(2 * i as u32);
                    val.push(k1);
                }
                if work == Work::Constant || k2 != 0 {
                    idx.push(2 * i as u32 + 1);
                    val.push(k2);
                }
            }
            (idx, val)
        })
        .collect();
    let total = parts.iter().map(|p| p.0.len()).sum();
    let mut idx = Wiped::with_capacity(total);
    let mut val = Wiped::with_capacity(total);
    for (i, v) in &parts {
        idx.extend_from_slice(i);
        val.extend_from_slice(v);
    }
    // Each part wipes its chunk as it drops; in parallel, not inside the serial merge.
    parts.into_par_iter().for_each(drop);
    Scan { idx, val }
}

/// Digit `w` of the width-`c` signed recoding of `v`, in `[-2^(c-1), 2^(c-1)]`: the raw
/// window, less `2^c` when its top bit is set, plus the borrow the window below hands up,
/// which is the bit just below this window. No carry chain, so windows stay independent.
#[inline(always)]
fn signed_digit(v: u128, w: usize, c: u32) -> i32 {
    let off = w * c as usize;
    // The window with the bit below it under it, in one shift.
    let x = match off {
        0 => (v as u64) << 1,
        1..=128 => (v >> (off - 1)) as u64,
        _ => 0,
    } & ((2 << c) - 1);
    let b = (x >> 1) as i32;
    b - ((b >> (c - 1)) << c) + (x & 1) as i32
}

/// What a bucket costs against one batched addition: its share of the running sum, which
/// runs in lanes on the IFMA fill. Measured on a c7i.2xlarge at 2.69 GHz (js_16x16_d32's
/// H+L, 1.65 M entries, is faster at `c = 16` than 15, and at 0.82 M about even).
const BUCKET_WEIGHT: u128 = 2;

/// Window width for `m` entries of `bits` bits: `windows * (m + BUCKET_WEIGHT * 2^(c-1) *
/// ranges)`, less the top window's zero digits under [`Work::Variable`]. That window holds
/// the `t` bits left over, the carry among them, so `2^-t` of uniform entries have a zero
/// digit there and skip it: at `c = 16` the ninth window of a 129-bit recoding is the
/// carry alone, which half of them skip. Under
/// [`Work::Constant`] a zero digit is a mixed addition and saves nothing.
fn window_size(m: usize, bits: usize, threads: usize, work: Work) -> u32 {
    let mut best = (4, u128::MAX);
    for c in 4..=MAX_WINDOW {
        let windows = (bits + 1).div_ceil(c as usize);
        let ranges = ranges(m, c, windows, threads);
        let buckets = BUCKET_WEIGHT * (1u128 << (c - 1)) * ranges as u128;
        let mut cost = windows as u128 * (m as u128 + buckets);
        if work == Work::Variable {
            let top = bits + 1 - (windows - 1) * c as usize;
            cost -= (m as u128).checked_shr(top as u32).unwrap_or(0);
        }
        if cost < best.1 {
            best = (c, cost);
        }
    }
    best.0
}

/// Point ranges per window: enough that windows times ranges is twice the pool, no range
/// shorter than [`CHUNK_BUCKET_RATIO`] entries a bucket.
fn ranges(m: usize, c: u32, windows: usize, threads: usize) -> usize {
    (2 * threads.max(1))
        .div_ceil(windows)
        .clamp(1, (m / (CHUNK_BUCKET_RATIO << (c - 1))).max(1))
}

/// Copies of each bucket that window `w` of width `c` spreads its entries over, the
/// entries below `2^bits`. The top window holds only the bits left of `bits` plus a carry,
/// so its digits stop at `2^(bits - off)`. It keeps a full window's `2^(c-1)` buckets by
/// giving each digit `copies` of them, entry `i` of a range in copy `i mod copies`, so its
/// rounds fill as any other window's instead of retrying nearly every insert; the running
/// sum adds the copies of a digit up before weighting them.
fn window_copies(w: usize, c: u32, bits: usize) -> usize {
    let off = w * c as usize;
    1 << (c as usize - 1).saturating_sub(bits.saturating_sub(off))
}

/// One window over one range of the scan: fill, then the running sum.
fn window_range<P: MsmCurve>(
    bases: BasesView<'_, P>,
    scan: &Scan,
    range: core::ops::Range<usize>,
    w: usize,
    c: u32,
    copies: usize,
    work: Work,
) -> Xyzz<P::F> {
    let (idx, val) = (&scan.idx[range.clone()], &scan.val[range.clone()]);
    if let Some(sum) = P::fast_window(bases, idx, val, w, c, copies, work) {
        return sum;
    }
    let n_buckets = 1usize << (c - 1);
    let mut fill = BucketFill::<P>::new(n_buckets, BATCH.min(n_buckets / 2));
    // Where a zero digit's addition goes under `Work::Constant`, XYZZ rather than a batched
    // slot as on BN254. Never read into the result; `black_box` keeps the additions.
    let mut dummy = Xyzz::<P::F>::ZERO;
    for (i, k) in range.enumerate() {
        let d = signed_digit(scan.val[k], w, c);
        if d == 0 {
            if work == Work::Constant {
                let [x, y] = bases.slot(scan.idx[k] as usize);
                dummy.madd(x, y);
            }
            continue;
        }
        let [x, y] = bases.slot(scan.idx[k] as usize);
        let b = (d.unsigned_abs() as usize - 1) * copies + (i & (copies - 1));
        if d > 0 {
            fill.insert(b, [x, y]);
        } else {
            fill.insert(b, [x, y.neg()]);
        }
    }
    core::hint::black_box(&dummy);
    fill.running_sum_grouped(copies)
}

/// `sum_i scalars[i] * bases[i]`.
pub fn msm<P: MsmCurve>(bases: &Bases<P>, scalars: &[Fr]) -> Projective<P> {
    msm_view(bases.all(), scalars)
}

/// [`msm`] over a range of a [`Bases`].
pub fn msm_view<P: MsmCurve>(bases: BasesView<'_, P>, scalars: &[Fr]) -> Projective<P> {
    msm_view_with(bases, scalars, Work::Variable)
}

/// [`msm_view`] with the given [`Work`].
pub fn msm_view_with<P: MsmCurve>(
    bases: BasesView<'_, P>,
    scalars: &[Fr],
    work: Work,
) -> Projective<P> {
    msm_view_on(bases, scalars, work, rayon::current_num_threads())
}

/// [`msm_view_with`] planned for `threads` threads rather than the whole pool, for an MSM
/// that runs beside others: fewer threads mean fewer point ranges, so fewer bucket
/// reductions, while the other MSMs' windows keep the rest of the pool busy. Only the
/// window width and the ranges follow `threads`; the tasks still run on the whole pool.
pub fn msm_view_on<P: MsmCurve>(
    bases: BasesView<'_, P>,
    scalars: &[Fr],
    work: Work,
    threads: usize,
) -> Projective<P> {
    let scan = prescan(bases, scalars, work);
    msm_scan(bases, &scan, RECODE_BITS - 1, work, threads)
}

/// The windows over a scan whose entries are below `2^bits`: `bits + 1` bits of signed
/// digits, the one more for the top window's carry.
fn msm_scan<P: MsmCurve>(
    bases: BasesView<'_, P>,
    scan: &Scan,
    bits: usize,
    work: Work,
    threads: usize,
) -> Projective<P> {
    let m = scan.idx.len();
    if m == 0 {
        return Projective::zero();
    }
    let c = window_size(m, bits, threads, work);
    let windows = (bits + 1).div_ceil(c as usize);
    let ranges = ranges(m, c, windows, threads);
    let per = m.div_ceil(ranges);
    let tasks: Vec<(usize, usize)> = (0..windows)
        .flat_map(|w| (0..ranges).map(move |r| (w, r)))
        .collect();
    let parts: Vec<(usize, Xyzz<P::F>)> = tasks
        .into_par_iter()
        .map(|(w, r)| {
            let lo = r * per;
            let hi = ((r + 1) * per).min(m);
            let copies = window_copies(w, c, bits);
            (w, window_range(bases, scan, lo..hi, w, c, copies, work))
        })
        .collect();
    let parts = Wiped::from(parts);
    let mut sums = Wiped::from(vec![Xyzz::<P::F>::ZERO; windows]);
    for &(w, s) in &parts {
        sums[w].add_assign(&s);
    }
    let mut acc = sums[windows - 1];
    for w in (0..windows - 1).rev() {
        for _ in 0..c {
            acc = acc.dbl();
        }
        acc.add_assign(&sums[w]);
    }
    P::projective(&acc)
}

/// [`msm`] over ark affine bases, building the GLV layout on the way, or, when every scalar
/// is below `lambda`, [`msm_below_lambda`]'s.
pub fn msm_affine<P: MsmCurve>(bases: &[Affine<P>], scalars: &[Fr]) -> Projective<P> {
    match below_lambda(bases, scalars, false) {
        Some(sum) => sum,
        None => msm(&Bases::new(bases), scalars),
    }
}

/// [`msm_affine`] for scalars that are public, a verifier's challenges or a circuit's
/// coefficients: the same sum, with the IFMA fill's one inversion a round in variable time
/// ([`RawFq::inv_vartime`](snarkrs_field::bls12_381::raw::RawFq::inv_vartime)). Never for
/// a witness or a contributor's secret.
pub fn msm_affine_public<P: MsmCurve>(bases: &[Affine<P>], scalars: &[Fr]) -> Projective<P> {
    match below_lambda(bases, scalars, true) {
        Some(sum) => sum,
        None => {
            let bases = Bases::new(bases);
            let view = BasesView {
                public: true,
                ..bases.all()
            };
            msm_view(view, scalars)
        }
    }
}

/// `sum_i scalars[i] * bases[i]` when every scalar is below `lambda`, `None` when one is
/// not. Such a scalar is its own short half, so no base's GLV image is built, converted
/// or read, a slot is a base, and the windows cover the longest scalar and no more: three
/// of width 11 over 2^18 scalars of 32 bits, where the 129-bit plan reduces ten. With no
/// image in it the sum is the literal one on any points, in the subgroup or not.
pub fn msm_below_lambda<P: MsmCurve>(bases: &[Affine<P>], scalars: &[Fr]) -> Option<Projective<P>> {
    below_lambda(bases, scalars, false)
}

/// [`msm_below_lambda`], the scalars `public` as [`msm_affine_public`] takes them.
fn below_lambda<P: MsmCurve>(
    bases: &[Affine<P>],
    scalars: &[Fr],
    public: bool,
) -> Option<Projective<P>> {
    assert_eq!(
        bases.len(),
        scalars.len(),
        "MSM length mismatch: {} bases, {} scalars",
        bases.len(),
        scalars.len()
    );
    assert!(
        bases.len() <= u32::MAX as usize,
        "too many bases for 32-bit indices"
    );
    let parts: Vec<(Wiped<u32>, Wiped<u128>)> = scalars
        .par_chunks(SCAN_CHUNK)
        .zip(bases.par_chunks(SCAN_CHUNK))
        .enumerate()
        .map(|(c, (chunk, points))| {
            let mut idx = Wiped::with_capacity(chunk.len());
            let mut val = Wiped::with_capacity(chunk.len());
            for (j, (s, p)) in chunk.iter().zip(points).enumerate() {
                let l = s.into_bigint().0;
                let k = u128::from(l[1]) << 64 | u128::from(l[0]);
                if l[2] != 0 || l[3] != 0 || k >= GLV_LAMBDA {
                    return None;
                }
                if k != 0 && !p.is_zero() {
                    idx.push((c * SCAN_CHUNK + j) as u32);
                    val.push(k);
                }
            }
            Some((idx, val))
        })
        .collect::<Option<_>>()?;
    let total = parts.iter().map(|p| p.0.len()).sum();
    let mut scan = Scan {
        idx: Wiped::with_capacity(total),
        val: Wiped::with_capacity(total),
    };
    let mut longest = 0;
    for (i, v) in &parts {
        scan.idx.extend_from_slice(i);
        scan.val.extend_from_slice(v);
        longest |= v.iter().fold(0, |a, b| a | b);
    }
    let bits = (u128::BITS - longest.leading_zeros()) as usize;
    // The IFMA fill reads its rows and nothing else; the scalar one the raw coordinates.
    let (rows, row, skew) = P::pack_points(bases).unwrap_or_default();
    let xy: Vec<[P::F; 2]> = if rows.is_empty() {
        bases
            .par_iter()
            .map(|p| {
                if p.is_zero() {
                    [P::F::ZERO; 2]
                } else {
                    P::raw_xy(p)
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let view = BasesView {
        xy: &xy,
        // A slot is a base: no image is read.
        bare: false,
        // The scan has dropped the bases at infinity, and nothing past it asks.
        infinity: &[],
        rows: if rows.is_empty() {
            &[]
        } else {
            &rows[skew..][..bases.len() * row]
        },
        public,
    };
    Some(msm_scan(
        view,
        &scan,
        bits,
        Work::Variable,
        rayon::current_num_threads(),
    ))
}

/// G1 bases, for the backend.
pub type G1Bases = Bases<g1::Config>;
/// G2 bases, for the backend.
pub type G2Bases = Bases<g2::Config>;

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup, PrimeGroup, VariableBaseMSM};
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
    use snarkrs_field::bls12_381::G1Affine;

    #[test]
    fn signed_digits_rebuild_the_value() {
        let mut rng = StdRng::seed_from_u64(1);
        let vals: Vec<u128> = [
            0u128,
            1,
            2,
            u128::MAX,
            1 << 127,
            (1 << 127) - 1,
            0xac45a4010001a40200000000ffffffff,
        ]
        .into_iter()
        .chain((0..2000).map(|_| rng.gen::<u128>()))
        .collect();
        for c in 2..=MAX_WINDOW {
            let windows = RECODE_BITS.div_ceil(c as usize);
            for &v in &vals {
                for w in 0..windows {
                    let d = signed_digit(v, w, c);
                    assert!(d.abs() <= 1 << (c - 1));
                    assert!(
                        d.unsigned_abs() as usize * window_copies(w, c, 128) <= 1 << (c - 1),
                        "c {c} w {w}"
                    );
                }
                // the top digit carries nothing out: it is below 2^(c-1) in magnitude and
                // the digits rebuild v exactly modulo 2^128
                assert!(signed_digit(v, windows - 1, c) >= 0);
                // rebuild with u128 arithmetic modulo 2^128 and check the high part is 0
                let mut r: u128 = 0;
                for w in (0..windows).rev() {
                    r = r
                        .wrapping_shl(c)
                        .wrapping_add(signed_digit(v, w, c) as i128 as u128);
                }
                assert_eq!(r, v, "v {v:x} c {c}");
            }
        }
    }

    fn rand_points<P: BlsCurve>(n: usize, rng: &mut impl Rng) -> Vec<Affine<P>>
    where
        P::ScalarField: UniformRand,
    {
        let g = Projective::<P>::generator() * P::ScalarField::rand(rng);
        let mut acc = g;
        let mut v: Vec<Projective<P>> = (0..n)
            .map(|_| {
                acc += g;
                acc.double_in_place();
                acc
            })
            .collect();
        if n > 10 {
            v[3] = Projective::zero();
            v[5] = v[4];
            v[7] = -v[6];
        }
        Projective::normalize_batch(&v)
    }

    fn scalars(n: usize, rng: &mut impl Rng) -> Vec<Fr> {
        (0..n)
            .map(|i| match i % 7 {
                0 => Fr::from(0u64),
                1 => Fr::from(1u64),
                2 => Fr::from(rng.gen::<u64>()),
                3 => -Fr::from(1u64),
                _ => Fr::rand(rng),
            })
            .collect()
    }

    fn case<P: MsmCurve<ScalarField = Fr>>(n: usize, rng: &mut impl Rng) {
        let b = rand_points::<P>(n, rng);
        let s = scalars(n, rng);
        let want = Projective::<P>::msm_unchecked(&b, &s);
        assert_eq!(msm_affine(&b, &s), want, "n {n}");
        assert_eq!(msm_affine_public(&b, &s), want, "n {n}");
        // equal scalars over equal bases, the hot-bucket degenerate case
        let same = vec![b[n / 2]; n];
        let k = vec![s[(n / 3 + 4) % n]; n];
        assert_eq!(
            msm_affine(&same, &k),
            Projective::<P>::msm_unchecked(&same, &k)
        );
    }

    #[test]
    fn matches_ark_g1() {
        let mut rng = StdRng::seed_from_u64(2);
        for n in [1, 2, 3, 17, 100, 1000, 5000, 1 << 15] {
            case::<g1::Config>(n, &mut rng);
        }
    }

    #[test]
    fn matches_ark_g2() {
        let mut rng = StdRng::seed_from_u64(3);
        for n in [1, 5, 100, 3000] {
            case::<g2::Config>(n, &mut rng);
        }
    }

    /// `Work::Constant`'s promise, checked where it is decided: what reaches the bucket
    /// loop is two entries per base not at infinity, whatever the scalars, so the window
    /// width, the ranges and the allocations are the same for zeros, ones, bits, a dense
    /// witness and one value repeated; and the result is the variable path's and ark's.
    fn constant_work_ignores_the_scalar_values<P: MsmCurve<ScalarField = Fr>>(n: usize) {
        let mut rng = StdRng::seed_from_u64(4);
        let b = rand_points::<P>(n, &mut rng);
        let bases = Bases::new(&b);
        let finite = b.iter().filter(|p| !p.is_zero()).count();
        assert!(finite < n);
        let v = Fr::rand(&mut rng);
        let patterns: [(&str, Vec<Fr>); 5] = [
            ("zeros", vec![Fr::from(0u64); n]),
            ("ones", vec![Fr::from(1u64); n]),
            ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
            ("dense", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
            ("one value", vec![v; n]),
        ];
        for (name, s) in &patterns {
            let scan = prescan(bases.all(), s, Work::Constant);
            assert_eq!(scan.idx.len(), 2 * finite, "{name}");
            assert_eq!(scan.val.len(), 2 * finite, "{name}");
            let want = Projective::<P>::msm_unchecked(&b, s);
            assert_eq!(
                msm_view_with(bases.all(), s, Work::Constant),
                want,
                "{name}"
            );
            assert_eq!(
                msm_view_with(bases.all(), s, Work::Variable),
                want,
                "{name}"
            );
        }
        assert!(prescan(bases.all(), &patterns[0].1, Work::Variable)
            .idx
            .is_empty());
    }

    #[test]
    fn constant_work_ignores_the_scalar_values_g1() {
        for n in [11, 100, 3 * SCAN_CHUNK + 5] {
            constant_work_ignores_the_scalar_values::<g1::Config>(n);
        }
    }

    #[test]
    fn constant_work_ignores_the_scalar_values_g2() {
        constant_work_ignores_the_scalar_values::<g2::Config>(1000);
    }

    /// Scalars below lambda take [`msm_below_lambda`], whose sum is ark's at every length
    /// of the longest scalar, on bases at infinity, repeated and opposite, and on a point
    /// outside the subgroup; one scalar at lambda sends the call back to the GLV plan.
    fn below_lambda_matches_ark<P: MsmCurve<ScalarField = Fr>>(n: usize, outside: Affine<P>) {
        let mut rng = StdRng::seed_from_u64(6);
        let mut b = rand_points::<P>(n, &mut rng);
        b[n / 2] = outside;
        assert!(!b[n / 2].is_in_correct_subgroup_assuming_on_curve());
        for bits in [1u32, 2, 13, 32, 33, 64, 100, 127] {
            let mut s: Vec<Fr> = (0..n)
                .map(|i| match i % 5 {
                    0 => Fr::from(0u64),
                    _ => Fr::from(rng.gen::<u128>() >> (128 - bits)),
                })
                .collect();
            s[n / 2] = Fr::from(u128::MAX >> (128 - bits));
            let want = Projective::<P>::msm_unchecked(&b, &s);
            assert_eq!(msm_below_lambda(&b, &s), Some(want), "n {n} bits {bits}");
            assert_eq!(msm_affine(&b, &s), want, "n {n} bits {bits}");
            assert_eq!(msm_affine_public(&b, &s), want, "n {n} bits {bits}");
        }
        let mut s = vec![Fr::from(GLV_LAMBDA - 1); n];
        assert_eq!(
            msm_below_lambda(&b, &s),
            Some(Projective::<P>::msm_unchecked(&b, &s))
        );
        s[n - 1] = Fr::from(GLV_LAMBDA);
        assert_eq!(msm_below_lambda(&b, &s), None);
        assert_eq!(msm_below_lambda::<P>(&[], &[]), Some(Projective::zero()));
    }

    /// The first point from `x = 1` up that is on the curve and outside the subgroup.
    fn outside<P: BlsCurve>() -> Affine<P> {
        use ark_ff::Field;
        let mut x = P::BaseField::ONE;
        loop {
            match Affine::<P>::get_point_from_x_unchecked(x, false) {
                Some(p) if !p.is_in_correct_subgroup_assuming_on_curve() => return p,
                _ => x += P::BaseField::ONE,
            }
        }
    }

    #[test]
    fn below_lambda_matches_ark_g1() {
        for n in [11, 100, 3000, SCAN_CHUNK + 9, 1 << 15] {
            below_lambda_matches_ark::<g1::Config>(n, outside());
        }
    }

    #[test]
    fn below_lambda_matches_ark_g2() {
        for n in [11, 1000] {
            below_lambda_matches_ark::<g2::Config>(n, outside());
        }
    }

    /// Bases built without their GLV images sum to what the stored layout sums to, ark's,
    /// on both kinds of work, over the whole set and a range of two parts, and hold half its
    /// scalar bytes.
    fn bare_bases_match_stored<P: MsmCurve<ScalarField = Fr>>(n: usize) {
        let mut rng = StdRng::seed_from_u64(7);
        let b = rand_points::<P>(n, &mut rng);
        let s = scalars(n, &mut rng);
        let (lo, hi) = b.split_at(n / 3);
        let stored = Bases::from_parts_with(&[lo, hi], true);
        let bare = Bases::from_parts_with(&[lo, hi], false);
        if Bases::<P>::image_bytes(n) > 0 {
            assert!(bare.bare && !stored.bare);
            assert_eq!(stored.bytes() - bare.bytes(), Bases::<P>::image_bytes(n));
        }
        let want = Projective::<P>::msm_unchecked(&b, &s);
        let r = n / 4..n - 3;
        let want_r = Projective::<P>::msm_unchecked(&b[r.clone()], &s[r.clone()]);
        for work in [Work::Variable, Work::Constant] {
            assert_eq!(msm_view_with(bare.all(), &s, work), want, "n {n} {work:?}");
            assert_eq!(
                msm_view_with(stored.all(), &s, work),
                want,
                "n {n} {work:?}"
            );
            let got = msm_view_with(bare.view(r.clone()), &s[r.clone()], work);
            assert_eq!(got, want_r, "n {n} {work:?} range");
        }
    }

    #[test]
    fn bare_bases_match_stored_g1() {
        for n in [11, 1000, 3 * SCAN_CHUNK + 5] {
            bare_bases_match_stored::<g1::Config>(n);
        }
    }

    #[test]
    fn bare_bases_match_stored_g2() {
        bare_bases_match_stored::<g2::Config>(1000);
    }

    #[test]
    fn empty_and_zero() {
        assert!(msm_affine::<g1::Config>(&[], &[]).is_zero());
        let p = [G1Affine::generator(); 4];
        assert!(msm_affine(&p, &[Fr::from(0u64); 4]).is_zero());
        assert!(msm_affine(&[G1Affine::identity(); 4], &[Fr::from(5u64); 4]).is_zero());
    }
}
