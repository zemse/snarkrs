//! The batched subgroup check's windows on the IFMA fill: the bucket additions of
//! [`snarkrs_field::bls12_381::subgroup`] eight a vector, and the bit-plane sums of the
//! buckets by the same batched affine additions instead of XYZZ ones.
//!
//! The coins and the test of each subset sum stay in the field crate
//! ([`check_on`](snarkrs_field::bls12_381::subgroup::check_on)). The sums are computed
//! here, and they are the same points, so the check accepts and refuses what the scalar
//! one does, with the same `2^-64` bound a call; so is the on-curve pass, on the lanes the
//! points are converted through, and the plan, which only sets the cost.

use super::sum::LaneXyzz;
use super::*;
use ark_ec::short_weierstrass::Affine;
use ark_ec::AffineRepr;
use snarkrs_field::bls12_381::subgroup::{check_on, os_rng, SubgroupError, SECURITY_BITS};

/// Bytes of rows a block of the check holds at once: 2^19 G1 points or 2^18 G2 ones.
const BLOCK_BYTES: usize = 64 << 20;

/// Buckets from which a bit plane is summed in lanes.
const LANE_PLANE_MIN: usize = 64;

/// Most bytes of buckets a window of a chunk holds: 2^16 G1 buckets, 2^15 G2 ones.
const BUCKET_BYTES: usize = 8 << 20;

/// What a bucket costs a window of a chunk in [`Fill::bit_sums`], in tenths of an insert,
/// as measured on a Sapphire Rapids core: one lane addition and one batched affine one.
const BUCKET_TENTHS: u128 = 17;

/// Window width and chunk count for a block of `n` points: the least work, `windows * (n
/// inserts + chunks * 2^c buckets)`, over the widths, each with the fewest chunks that make
/// the tasks, one a window of a chunk, a multiple of the threads, so that none waits on
/// the last ones.
pub(super) fn shape(n: usize, threads: usize, row: usize) -> (u32, usize) {
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let mut best = (6, 1, u128::MAX);
    for c in 6..=16u32 {
        if (8 * row) << c > BUCKET_BYTES {
            break;
        }
        let windows = SECURITY_BITS.div_ceil(c as usize);
        let chunks = (threads / gcd(windows, threads)).clamp(1, n.div_ceil(1 << c).max(1));
        let cost = windows as u128 * (10 * n as u128 + chunks as u128 * (BUCKET_TENTHS << c));
        if cost < best.2 {
            best = (c, chunks, cost);
        }
    }
    (best.0, best.1)
}

/// [`subgroup::check`](snarkrs_field::bls12_381::subgroup::check) on the IFMA fill. The
/// caller has checked [`available`]. The coins are the OS's. The points go a block at a
/// time, each with its own coins, so the rows held are [`BLOCK_BYTES`] whatever the batch;
/// a point outside the subgroup is in one block, which passes with probability at most
/// `2^-64`.
pub(crate) fn check<P: IfmaCurve>(points: &[Affine<P>]) -> Result<(), SubgroupError> {
    check_blocks(points, BLOCK_BYTES / (16 * P::L::LIMBS))
}

/// [`check`] in blocks of `block` points.
pub(super) fn check_blocks<P: IfmaCurve>(
    points: &[Affine<P>],
    block: usize,
) -> Result<(), SubgroupError> {
    assert!(available());
    let mut rng = os_rng();
    let row = 2 * P::L::LIMBS;
    let mut buf = vec![0u64; points.len().min(block) * row + 7];
    // As `Fill::buckets`.
    let skew = buf.as_ptr().align_offset(64) & 7;
    for (k, pts) in points.chunks(block).enumerate() {
        let rows = &mut buf[skew..][..pts.len() * row];
        let off = rows
            .par_chunks_mut(CONVERT_CHUNK * row)
            .zip(pts.par_chunks(CONVERT_CHUNK))
            .enumerate()
            // SAFETY: `available` holds, and `out` has a row per point.
            .filter_map(|(j, (out, pts))| unsafe {
                convert_points::<P>(pts, out).map(|i| j * CONVERT_CHUNK + i)
            })
            .min();
        if let Some(i) = off {
            return Err(SubgroupError::NotOnCurve(k * block + i));
        }
        let rows = &*rows;
        let shape = shape(pts.len(), rayon::current_num_threads().max(1), row);
        check_on(pts, &mut rng, shape, &|from, bits, c| {
            window_bit_sums::<P>(rows, &pts[from..from + bits.len()], from, bits, c)
        })
        .map_err(|e| e.offset(k * block))?;
    }
    Ok(())
}

/// [`convert`] from affine points, and the first of them off the curve: `y^2 = x^3 + b`
/// eight points a vector, on the lanes the rows are stored from. A point at infinity is on
/// the curve and leaves a row no window reads.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) unsafe fn convert_points<P: IfmaCurve>(
    points: &[Affine<P>],
    out: &mut [u64],
) -> Option<usize> {
    let w = P::L::LIMBS;
    let off: [usize; 8] = core::array::from_fn(|l| l * 2 * w);
    // The curve's `b` by the conversion the coordinates take.
    let b = P::raw_xy(&Affine::new_unchecked(P::COEFF_B, P::COEFF_B))[0];
    let b = P::L::enter(&[b; 8]);
    let mut first = None;
    for (g, group) in points.chunks(8).enumerate() {
        let mut xs = [P::F::ZERO; 8];
        let mut ys = [P::F::ZERO; 8];
        let mut finite = 0u8;
        for (l, p) in group.iter().enumerate() {
            if !p.is_zero() {
                [xs[l], ys[l]] = P::raw_xy(p);
                finite |= 1 << l;
            }
        }
        let at = out.as_mut_ptr().add(8 * g * 2 * w);
        let (x, y) = (P::L::enter(&xs), P::L::enter(&ys));
        x.store(at, &off, 0, group.len());
        y.store(at, &off, w, group.len());
        // `x^3 + b` is below `(MUL_B + 1) p`, so the difference is in `(p, 32 p)`.
        let rhs = x.sqr().mul(&x).add(&b);
        let on = y.sqr().sub(&rhs, P::L::MUL_B + 2).is_zero();
        let bad = finite & !on;
        if bad != 0 && first.is_none() {
            first = Some(8 * g + bad.trailing_zeros() as usize);
        }
    }
    first
}

/// One window of one chunk, as the scalar check's: `chunk` starts at row `from` of `rows`.
pub(super) fn window_bit_sums<P: IfmaCurve>(
    rows: &[u64],
    chunk: &[Affine<P>],
    from: usize,
    bits: &[u16],
    c: u32,
) -> Vec<Xyzz<P::F>> {
    let n_buckets = (1usize << c) - 1;
    let mut fill = Fill::<P>::new(rows, n_buckets, 1024.min(n_buckets / 2));
    // The points are public, and the coins have done their work once the points are fixed.
    fill.vartime = true;
    for (i, (p, &v)) in chunk.iter().zip(bits).enumerate() {
        if v != 0 && !p.is_zero() {
            fill.insert(v as usize - 1, (from + i) as u32);
        }
    }
    fill.bit_sums(c)
}

impl<P: IfmaCurve> Fill<'_, P> {
    /// For buckets `0..2^c - 1`, bucket `b` standing for the value `b + 1`: the sum of the
    /// buckets whose value has bit `j` set, for each `j` below `c`. Settles first, and
    /// leaves the buckets folded.
    ///
    /// From the top bit down: the buckets with the bit set are the top half of what is
    /// left, their sum is that bit's, and each is then added into the bucket its value
    /// without the bit names, by a round of the fill's own additions. The targets of a
    /// bit are distinct, so its rounds never wait on a busy bucket.
    pub(super) fn bit_sums(&mut self, c: u32) -> Vec<Xyzz<P::F>> {
        debug_assert_eq!(self.n, (1usize << c) - 1);
        self.settle();
        let mut out = vec![Xyzz::<P::F>::ZERO; c as usize];
        for j in (0..c as usize).rev() {
            let half = 1usize << j;
            // SAFETY: see the type's doc.
            out[j] = unsafe { self.range_sum(half - 1, half) };
            self.folding = true;
            for l in 1..half {
                let (t, e) = (l - 1, half + l - 1);
                if self.state[e] == 0 {
                    continue;
                }
                if self.state[t] == 0 {
                    let row = 2 * Self::W;
                    let at = self.skew + e * row;
                    self.buckets.copy_within(at..at + row, self.skew + t * row);
                    self.state[t] = OCCUPIED;
                    continue;
                }
                self.pend_b.push(t as u32);
                self.pend_k.push(e as u32);
                if self.pend_b.len() >= self.batch {
                    self.flush();
                }
            }
            self.flush();
            self.folding = false;
        }
        out
    }

    /// The sum of the occupied buckets among the `len` from `start`, everything settled.
    /// From [`LANE_PLANE_MIN`] of them, a multiple of eight, lane `l` sums the `l`-th
    /// eighth as [`running_sum_lanes`](Fill::running_sum_lanes) does.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn range_sum(&self, start: usize, len: usize) -> Xyzz<P::F> {
        let w = Self::W;
        let row = 2 * w;
        let bk = self.buckets.as_ptr().add(self.skew);
        let mut sum = Xyzz::<P::F>::ZERO;
        if len < LANE_PLANE_MIN || !len.is_multiple_of(8) {
            for b in (start..start + len).filter(|&b| self.state[b] != 0) {
                let off = [b * row; 8];
                let x = P::L::load(bk, &off, 0).leave()[0];
                let y = P::L::load(bk, &off, w).leave()[0];
                sum.madd(x, y);
            }
            return sum;
        }
        let m = len / 8;
        let mut running = LaneXyzz::<P::L>::identity();
        for j in 0..m {
            let off: [usize; 8] = core::array::from_fn(|l| (start + l * m + j) * row);
            let mut occ = 0;
            for l in 0..8 {
                occ |= (self.state[start + l * m + j] & OCCUPIED) << l;
            }
            if occ == 0 {
                continue;
            }
            let bx = P::L::load(bk, &off, 0);
            let by = P::L::load(bk, &off, w);
            let before = running;
            let redo = running.madd(&bx, &by, occ);
            if redo != 0 {
                // Rare: a bucket equal or opposite to the sum before it.
                let (xs, ys) = (bx.leave(), by.leave());
                for l in (0..8).filter(|l| redo >> l & 1 != 0) {
                    let mut pt = before.lane(l);
                    pt.madd(xs[l], ys[l]);
                    running.set_lane(l, &pt);
                }
            }
        }
        for l in 0..8 {
            sum.add_assign(&running.lane(l));
        }
        sum
    }
}
