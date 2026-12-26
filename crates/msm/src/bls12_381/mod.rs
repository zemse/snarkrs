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
//! - **Windows shared out in pieces**, as BN254's batch-affine windows are: a thread takes
//!   a window of its own while there is one and then joins another's, each with its own
//!   buckets, which are added up and reduced once a window; the window sums are recombined
//!   by Horner.
//! - **AVX-512 IFMA** on x86_64 where the CPU has it ([`MsmCurve`]): the same fill eight
//!   entries a vector in radix 2^52, on bases converted once per key; the window sums are
//!   the same points, in another XYZZ form. There a task is a window over a point range,
//!   its buckets reduced on their own.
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
use std::sync::OnceLock;

use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::point::{glv_mul_x, BlsCurve, Xyzz, GLV_LAMBDA};
use snarkrs_field::bls12_381::subgroup::SubgroupError;
use snarkrs_field::bls12_381::{g1, g2, Fr};
use snarkrs_field::mont::MontField;
use snarkrs_field::pages::zeroed;
use snarkrs_field::raw::RawField;
use snarkrs_field::stages::stage;

use crate::wipe::Wiped;
use crate::{ganged_windows, split_grain};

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

/// Buckets a task of a window's reduction: every fill's buckets of that range added up and
/// reduced.
const REDUCE_PART: usize = 1 << 10;

/// The bases of one MSM in the layout the bucket loop reads, two slots a base: slot `2i` is
/// base `i` and slot `2i + 1` its GLV image. The scalar fill's bases are their raw affine
/// coordinates and, beside them, the images' x, whose y is the base's own; an x that is not
/// stored is made as its slot is read. A base at infinity is stored as zeros and flagged in
/// `infinity`.
pub struct Bases<P: BlsCurve> {
    /// Empty where `rows` holds the slots: the IFMA fill reads nothing else.
    xy: Vec<[P::F; 2]>,
    /// The images' x of the first part of the bases, up to `split`, and of the rest, each
    /// empty until [`Bases::store_images`]: a field multiplication less a slot read, for half
    /// as many bytes again as the coordinates.
    images: [OnceLock<Vec<P::F>>; 2],
    split: usize,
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
    /// `None` where there are no images: slot `s` is `xy[s]`.
    images: Option<Images<'a, P::F>>,
    infinity: &'a [bool],
    rows: &'a [u64],
    /// Whether the scalars the view is summed under are public ([`msm_affine_public`]).
    /// Only the IFMA fill asks.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    public: bool,
}

/// Where a view's images' x are: `lo` those of the first `split` bases and `hi` of the rest,
/// either of them empty if it is not stored.
#[derive(Clone, Copy)]
struct Images<'a, F> {
    lo: &'a [F],
    hi: &'a [F],
    split: usize,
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
        let Some(images) = self.images else {
            return self.xy[s];
        };
        let i = s / 2;
        let [x, y] = self.xy[i];
        if s & 1 == 0 {
            return [x, y];
        }
        let stored = match i.checked_sub(images.split) {
            None => images.lo.get(i),
            Some(i) => images.hi.get(i),
        };
        [stored.copied().unwrap_or_else(|| glv_mul_x::<P>(x)), y]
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
    /// `bases` carries no rows and [`window_fill`] runs.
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

    /// [`Self::from_parts`], the GLV images stored only if `images`; see [`Self::image_bytes`]
    /// and [`Self::store_images`]. The IFMA fill's rows always carry them.
    pub fn from_parts_with(parts: &[&[Affine<P>]], images: bool) -> Self {
        Self::build(parts, true, images)
    }

    /// The bytes storing the GLV images of `n` bases adds to a [`Bases`]: an x a base,
    /// nothing where the IFMA fill's rows are built instead.
    pub fn image_bytes(n: usize) -> usize {
        if ifma_fill() {
            return 0;
        }
        n * core::mem::size_of::<P::F>()
    }

    /// [`Self::from_parts`], with `packed` false for the raw coordinates even where the
    /// IFMA fill runs, and `images` false for those alone.
    fn build(parts: &[&[Affine<P>]], packed: bool, images: bool) -> Self {
        let n = parts.iter().map(|p| p.len()).sum();
        let split = parts.first().map_or(0, |p| p.len());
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
            let mut infinity = vec![false; n];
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
                images: Default::default(),
                split,
                infinity,
                rows,
                row,
                skew,
            };
        }
        let mut bases = Self::zeroed([split, n - split]);
        let mut at = 0;
        for points in parts {
            let len = points.len();
            bases.xy[at..at + len]
                .par_chunks_mut(1024)
                .zip(bases.infinity[at..at + len].par_chunks_mut(1024))
                .zip(points.par_chunks(1024))
                .for_each(|((xy, inf), pts)| {
                    for ((xy, i), p) in xy.iter_mut().zip(inf).zip(pts) {
                        *i = p.is_zero();
                        if !p.is_zero() {
                            *xy = P::raw_xy(p);
                        }
                    }
                });
            at += len;
        }
        if images {
            bases.store_images(0);
            bases.store_images(1);
        }
        bases
    }

    /// Room for raw bases, `parts` of them in the two parts, for a loader to write through
    /// [`Self::part_mut`]: zeros, which is no point, none of them written yet and none
    /// flagged at infinity.
    pub fn zeroed(parts: [usize; 2]) -> Self {
        let n = parts[0] + parts[1];
        stage(format_args!("  {n} bases: allocate"), || Bases {
            xy: zeroed(n),
            images: Default::default(),
            split: parts[0],
            infinity: vec![false; n],
            rows: Vec::new(),
            row: 0,
            skew: 0,
        })
    }

    /// Part `part`'s coordinates, [`BlsCurve::raw_xy`] of each point, and infinity flags, a
    /// point at infinity being zeros and flagged. Drops the part's stored images.
    pub fn part_mut(&mut self, part: usize) -> (&mut [[P::F; 2]], &mut [bool]) {
        assert!(self.raw(), "the bases are the IFMA fill's rows");
        self.images[part].take();
        let (xy, infinity) = (&mut self.xy[..], &mut self.infinity[..]);
        let (xy, infinity) = (
            xy.split_at_mut(self.split),
            infinity.split_at_mut(self.split),
        );
        match part {
            0 => (xy.0, infinity.0),
            _ => (xy.1, infinity.1),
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

    /// Stores the GLV images of part `part`, 0 the first the bases were built of and 1 all
    /// after it, for every view taken from now on, if they are not and the bases are raw.
    pub fn store_images(&self, part: usize) {
        if !self.raw() || self.images[part].get().is_some() {
            return;
        }
        let xy = match part {
            0 => &self.xy[..self.split],
            _ => &self.xy[self.split..],
        };
        let mut images = zeroed::<P::F>(xy.len());
        stage(format_args!("  {} images", xy.len()), || {
            images
                .par_chunks_mut(1024)
                .zip(xy.par_chunks(1024))
                .for_each(|(images, xy)| {
                    for (image, [x, _]) in images.iter_mut().zip(xy) {
                        if !x.is_zero() {
                            *image = glv_mul_x::<P>(*x);
                        }
                    }
                });
        });
        // Not `get_or_init`: while it waited for the pool above, this thread may have taken
        // up another proof's MSM that is after the same images, which would wait for itself.
        // Two proofs at once may both make them, and the first to be done stores its own.
        let _ = self.images[part].set(images);
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        let images = self.images.iter().filter_map(|i| i.get());
        self.xy.len() * core::mem::size_of::<[P::F; 2]>()
            + images.map(Vec::len).sum::<usize>() * core::mem::size_of::<P::F>()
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
        let xy = if self.xy.is_empty() {
            &[][..]
        } else {
            &self.xy[range.clone()]
        };
        let stored = |part: usize, from: usize, to: usize| {
            self.images[part].get().map_or(&[][..], |x| &x[from..to])
        };
        let (from, to, split) = (range.start, range.end, self.split);
        let images = Images {
            lo: stored(0, from.min(split), to.min(split)),
            hi: stored(1, from.max(split) - split, to.max(split) - split),
            split: split.clamp(from, to) - from,
        };
        BasesView {
            xy,
            images: Some(images),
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
/// on the key and not on the witness. How many fills share a window is the pool's timing,
/// and a fill is made with a thread's first piece of the window, whatever its digits are.
///
/// Not constant time: the batched fill's conflict rounds, the order of bucket hits and the
/// GLV split's final correction (zero to two subtractions) still follow the scalar values,
/// and a dummy addition is an XYZZ madd where a bucket visit is a batched affine one.
///
/// [`Work::Variable`]: zero scalars, zero halves and zero digits are skipped, so running
/// time and allocation size follow how many witness entries are zero.
pub use snarkrs_field::Work;

/// The scalars that reach the buckets: `idx[k]` is the slot of the [`Bases`] that the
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

/// Point ranges per window of the IFMA fill: enough that windows times ranges is twice the
/// pool, no range shorter than [`CHUNK_BUCKET_RATIO`] entries a bucket. The scalar fill's
/// windows are shared out in pieces and reduced once, which is one range.
fn ranges(m: usize, c: u32, windows: usize, threads: usize) -> usize {
    (2 * threads.max(1))
        .div_ceil(windows)
        .clamp(1, (m / (CHUNK_BUCKET_RATIO << (c - 1))).max(1))
}

/// Copies of each bucket that window `w` of width `c` spreads its entries over, the
/// entries below `2^bits`. The top window holds only the bits left of `bits` plus a carry,
/// so its digits stop at `2^(bits - off)`. It keeps a full window's `2^(c-1)` buckets by
/// giving each digit `copies` of them, entry `i` in copy `i mod copies`, so its
/// rounds fill as any other window's instead of retrying nearly every insert; the running
/// sum adds the copies of a digit up before weighting them.
fn window_copies(w: usize, c: u32, bits: usize) -> usize {
    let off = w * c as usize;
    1 << (c as usize - 1).saturating_sub(bits.saturating_sub(off))
}

/// One range of the scan into `fill`, a thread's buckets for window `w`.
#[allow(clippy::too_many_arguments)]
fn window_fill<P: MsmCurve>(
    fill: &mut BucketFill<P>,
    bases: BasesView<'_, P>,
    scan: &Scan,
    range: core::ops::Range<usize>,
    w: usize,
    c: u32,
    copies: usize,
    work: Work,
) {
    // Where a zero digit's addition goes under `Work::Constant`, XYZZ rather than a batched
    // slot as on BN254. Never read into the result; `black_box` keeps the additions.
    let mut dummy = Xyzz::<P::F>::ZERO;
    for k in range {
        let d = signed_digit(scan.val[k], w, c);
        if d == 0 {
            if work == Work::Constant {
                let [x, y] = bases.slot(scan.idx[k] as usize);
                dummy.madd(x, y);
            }
            continue;
        }
        let [x, y] = bases.slot(scan.idx[k] as usize);
        let b = (d.unsigned_abs() as usize - 1) * copies + (k & (copies - 1));
        if d > 0 {
            fill.insert(b, [x, y]);
        } else {
            fill.insert(b, [x, y.neg()]);
        }
    }
    core::hint::black_box(&dummy);
}

/// The window's sum over the threads' `fills` of it: `sum_j (j + 1) B_j`, `B_j` the buckets
/// `j group` to `(j + 1) group - 1` of all of them. A bucket's first fill is a copy, so the
/// fills together make the additions one over all their entries would have. They are added up
/// and reduced `part` buckets a task.
fn sum_fills<P: BlsCurve>(mut fills: Vec<BucketFill<P>>, group: usize, part: usize) -> Xyzz<P::F> {
    fills.par_iter_mut().for_each(BucketFill::settle_affine);
    let n_buckets = fills.first().map_or(0, BucketFill::len);
    let part = part.min(n_buckets).max(1);
    // Buckets `[lo, lo + part)` of every fill into one small fill: their weighted sum from
    // the range's own first group, and their plain one, which the range owes for every
    // group below that.
    let parts: Vec<[Xyzz<P::F>; 2]> = (0..n_buckets / part)
        .into_par_iter()
        .map(|p| {
            let lo = p * part;
            if let [fill] = &fills[..] {
                let (weighted, plain) = fill.range_sums(lo..lo + part, group);
                return [weighted, plain];
            }
            let mut sum = BucketFill::<P>::new(part, BATCH.min(part / 2));
            for fill in &fills {
                for b in 0..part {
                    if let (Some(xy), _) = fill.bucket(lo + b) {
                        sum.insert(b, xy);
                    }
                }
            }
            let (weighted, plain) = sum.running_sums(group);
            [weighted, plain]
        })
        .collect();
    let parts = Wiped::from(parts);
    // `sum_p (p / wide) S_p` by its own running sum, `wide` ranges a group, then times the
    // groups a range holds.
    let wide = (group / part).max(1);
    let mut total = Xyzz::<P::F>::ZERO;
    let mut running = Xyzz::<P::F>::ZERO;
    let mut owed = Xyzz::<P::F>::ZERO;
    for (p, [weighted, plain]) in parts.iter().enumerate().rev() {
        total.add_assign(weighted);
        if p >= wide {
            running.add_assign(plain);
            if p % wide == 0 {
                owed.add_assign(&running);
            }
        }
    }
    for _ in 0..(part / group).max(1).trailing_zeros() {
        owed = owed.dbl();
    }
    total.add_assign(&owed);
    // Each fill wipes its buckets as it drops, on the pool rather than this thread.
    fills.into_par_iter().for_each(drop);
    total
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
/// window width and the ranges of the IFMA fill follow `threads`; the tasks still run on
/// the whole pool, and the scalar fill's plan is one whatever the pool.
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
    let shared = bases.rows.is_empty();
    let c = window_size(m, bits, if shared { 1 } else { threads }, work);
    let windows = (bits + 1).div_ceil(c as usize);
    let sums = if shared {
        let n_buckets = 1usize << (c - 1);
        Wiped::from(ganged_windows(
            m,
            windows,
            rayon::current_num_threads(),
            split_grain(n_buckets),
            |_| BucketFill::<P>::new(n_buckets, BATCH.min(n_buckets / 2)),
            |fill, range, w| {
                let copies = window_copies(w, c, bits);
                window_fill(fill, bases, scan, range, w, c, copies, work)
            },
            |w, fills, last| {
                // One fill in one part while there is other work: a part costs inversions.
                let part = match fills.len() {
                    1 if !last => n_buckets,
                    _ => REDUCE_PART,
                };
                sum_fills(fills, window_copies(w, c, bits), part)
            },
        ))
    } else {
        let ranges = ranges(m, c, windows, threads);
        let per = m.div_ceil(ranges);
        let tasks: Vec<(usize, usize)> = (0..windows)
            .flat_map(|w| (0..ranges).map(move |r| (w, r)))
            .collect();
        let parts: Vec<(usize, Xyzz<P::F>)> = tasks
            .into_par_iter()
            .map(|(w, r)| {
                let range = r * per..((r + 1) * per).min(m);
                let (idx, val) = (&scan.idx[range.clone()], &scan.val[range]);
                let sum = P::fast_window(bases, idx, val, w, c, window_copies(w, c, bits), work);
                (w, sum.expect("the bases are the IFMA fill's rows"))
            })
            .collect();
        let parts = Wiped::from(parts);
        let mut sums = Wiped::from(vec![Xyzz::<P::F>::ZERO; windows]);
        for &(w, s) in &parts {
            sums[w].add_assign(&s);
        }
        sums
    };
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
        images: None,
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

/// Whether [`Bases`] are built as the AVX-512 IFMA fill's rows on this machine.
pub fn ifma_fill() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        ifma::available()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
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
    /// on both kinds of work, over the whole set and ranges that hold and that split the two
    /// parts, and so do bases with either part's images or, stored late, both.
    fn bare_bases_match_stored<P: MsmCurve<ScalarField = Fr>>(n: usize) {
        let mut rng = StdRng::seed_from_u64(7);
        let b = rand_points::<P>(n, &mut rng);
        let s = scalars(n, &mut rng);
        let (lo, hi) = b.split_at(n / 3);
        let stored = Bases::from_parts_with(&[lo, hi], true);
        let bare = Bases::from_parts_with(&[lo, hi], false);
        if Bases::<P>::image_bytes(n) > 0 {
            assert_eq!(stored.bytes() - bare.bytes(), Bases::<P>::image_bytes(n));
        }
        let ranges = [0..n, n / 4..n - 3, 0..n / 3, n / 3..n, n / 2..n];
        let want = ranges
            .clone()
            .map(|r| Projective::<P>::msm_unchecked(&b[r.clone()], &s[r]));
        let check = |bases: &Bases<P>, what: &str| {
            for (r, want) in ranges.iter().zip(&want) {
                for work in [Work::Variable, Work::Constant] {
                    let got = msm_view_with(bases.view(r.clone()), &s[r.clone()], work);
                    assert_eq!(got, *want, "n {n} {work:?} {r:?} {what}");
                }
            }
        };
        check(&stored, "stored");
        check(&bare, "bare");
        for part in [0, 1] {
            let one = Bases::from_parts_with(&[lo, hi], false);
            one.store_images(part);
            check(&one, ["the first part's", "the rest's"][part]);
        }
        // From several threads at once, as two first proofs would, and once more.
        rayon::scope(|scope| {
            for part in [0, 1, 0, 1] {
                let bare = &bare;
                scope.spawn(move |_| bare.store_images(part));
            }
        });
        assert_eq!(stored.bytes(), bare.bytes());
        check(&bare, "stored late");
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

    /// Fills that share a window's buckets sum to what one fill of all their points does,
    /// for groups below, at and past a task's buckets, with a fill that is empty, one of a
    /// single point and points that double and cancel across fills.
    fn shared_fills_match_one<P: MsmCurve>(n_buckets: usize, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let raw: Vec<[P::F; 2]> = rand_points::<P>(40, &mut rng)
            .iter()
            .filter(|p| !p.is_zero())
            .map(P::raw_xy)
            .collect();
        let new = || BucketFill::<P>::new(n_buckets, BATCH.min(n_buckets / 2));
        for part in [1, 2, 16, 64, 4 * n_buckets] {
            for group in [1, 2, 8, n_buckets / 2, n_buckets] {
                let mut one = new();
                let mut fills: Vec<_> = (0..5).map(|_| new()).collect();
                for i in 0..3 * n_buckets + 1 {
                    let mut p = raw[rng.gen_range(0..raw.len())];
                    if rng.gen() {
                        p[1] = p[1].neg();
                    }
                    // Fill 3 stays empty and fill 4 gets one point.
                    let to = if i == 0 { 4 } else { rng.gen_range(0..3) };
                    let b = rng.gen_range(0..n_buckets).min(rng.gen_range(0..n_buckets));
                    one.insert(b, p);
                    fills[to].insert(b, p);
                }
                let want = P::projective(&one.running_sum_grouped(group));
                let got = P::projective(&sum_fills(fills, group, part));
                assert_eq!(got, want, "{n_buckets} buckets, part {part}, group {group}");
                let got = P::projective(&sum_fills(vec![one], group, part));
                assert_eq!(got, want, "one of {n_buckets}, part {part}, group {group}");
            }
        }
    }

    #[test]
    fn shared_fills_match_one_fill() {
        for (n_buckets, seed) in [(8, 20), (64, 21), (512, 22)] {
            shared_fills_match_one::<g1::Config>(n_buckets, seed);
        }
        shared_fills_match_one::<g2::Config>(128, 23);
    }

    /// The scalar fill's sum is ark's whatever the pool: windows of a thread each, windows
    /// several threads share and more threads than windows, over scalars a witness can be
    /// and one bucket that takes every entry.
    fn every_pool_matches<P: MsmCurve<ScalarField = Fr>>(sizes: &[usize]) {
        let mut rng = StdRng::seed_from_u64(24);
        let pools: Vec<_> = [1, 2, 3, 6, 8, 12, 16]
            .map(|t| rayon::ThreadPoolBuilder::new().num_threads(t).build())
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        for &n in sizes {
            let b = rand_points::<P>(n, &mut rng);
            let v = Fr::rand(&mut rng);
            let mixes: [(&str, Vec<Fr>); 6] = [
                ("mixed", scalars(n, &mut rng)),
                ("dense", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
                ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
                (
                    "short",
                    (0..n).map(|_| Fr::from(rng.gen::<u32>())).collect(),
                ),
                ("one value", vec![v; n]),
                (
                    "a value and its negative",
                    (0..n).map(|i| [v, -v][i % 2]).collect(),
                ),
            ];
            let bases = Bases::<P>::build(&[&b], false, true);
            for (name, s) in &mixes {
                let want = Projective::<P>::msm_unchecked(&b, s);
                for pool in &pools {
                    for work in [Work::Variable, Work::Constant] {
                        let got = pool.install(|| msm_view_with(bases.all(), s, work));
                        let threads = pool.current_num_threads();
                        assert_eq!(got, want, "{name} n {n} {work:?} on {threads}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_pool_matches_ark_g1() {
        every_pool_matches::<g1::Config>(&[1, 2, 9, 300, 5000, 40_000]);
    }

    #[test]
    fn every_pool_matches_ark_g2() {
        every_pool_matches::<g2::Config>(&[1, 40, 6000]);
    }

    #[test]
    fn empty_and_zero() {
        assert!(msm_affine::<g1::Config>(&[], &[]).is_zero());
        let p = [G1Affine::generator(); 4];
        assert!(msm_affine(&p, &[Fr::from(0u64); 4]).is_zero());
        assert!(msm_affine(&[G1Affine::identity(); 4], &[Fr::from(5u64); 4]).is_zero());
    }
}
