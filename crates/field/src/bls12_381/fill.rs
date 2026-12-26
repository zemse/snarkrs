//! Affine buckets filled by batched affine additions that share one field inversion
//! (Montgomery's trick), for the BLS12-381 MSM and the batched subgroup check.
//!
//! An affine addition with its denominator's inverse in hand is 2M + 1S and the shared
//! inversion costs about 3M per entry, so a bucket visit is about 5M + 1S against the XYZZ
//! madd's 8M + 2S, and a bucket is two coordinates instead of four.
//!
//! One round may hold at most one pending addition per bucket, because every entry reads
//! its bucket when the round is flushed. `busy` enforces it: a second point for a busy
//! bucket waits in `retry` and is rescheduled after the next flush. A retry that finds its
//! bucket busy again (two retries for one bucket) waits for the round after, up to half a
//! round of them; past that it goes to an XYZZ side bucket, which bounds the degenerate
//! case of a whole chunk landing in one bucket at one madd a point.
//!
//! The running sum over the filled buckets is batched the same way past 128 buckets: the
//! bucket range in segments that step together, two affine additions a bucket behind one
//! inversion a step (`segmented_running_sum`).
//!
//! Every input point must be finite and on the curve. Equal points, opposite points and
//! repeated buckets are all handled: the case split runs before the inversion, so a zero
//! never reaches it.

use super::point::{affine_add, affine_dbl, batch_invert, BlsCurve, Xyzz};
use super::raw::RawFq;
use crate::mont::MontField;
use crate::raw::RawField;
use crate::wipe::Wiped;

/// What one pending entry is, decided before the shared inversion and replayed after it.
#[derive(Clone, Copy)]
enum Op {
    Add,
    Dbl,
    Cancel,
}

/// The XYZZ buckets a [`BucketFill`] falls back to, stored only for the buckets that need
/// one: a slot per bucket, 0 the shared identity.
struct Side<F: Copy> {
    slot: Wiped<u32>,
    points: Wiped<Xyzz<F>>,
}

impl<F: MontField<Norm = RawFq>> Side<F> {
    fn new(n: usize) -> Self {
        Side {
            slot: vec![0; n].into(),
            points: vec![Xyzz::ZERO].into(),
        }
    }

    fn entry(&mut self, b: usize) -> &mut Xyzz<F> {
        if self.slot[b] == 0 {
            self.slot[b] = self.points.len() as u32;
            self.points.push(Xyzz::ZERO);
        }
        &mut self.points[self.slot[b] as usize]
    }
}

/// A settled bucket: its affine part and its XYZZ side part, either of which may be absent.
pub type Bucket<'a, F> = (Option<[F; 2]>, Option<&'a Xyzz<F>>);

/// Buckets filled through batched affine additions. See the module doc. Every buffer is
/// [`Wiped`]: in a proof the buckets and a round's entries are partial sums of a witness.
pub struct BucketFill<P: BlsCurve> {
    xy: Wiped<[P::F; 2]>,
    occupied: Wiped<bool>,
    busy: Wiped<bool>,
    pending: Wiped<(u32, [P::F; 2])>,
    retry: Wiped<(u32, [P::F; 2])>,
    side: Option<Side<P::F>>,
    dens: Wiped<P::F>,
    ops: Wiped<Op>,
    scratch: Wiped<RawFq>,
    batch: usize,
}

impl<P: BlsCurve> BucketFill<P> {
    /// `n` buckets, flushed every `batch` pending entries. `batch` must stay below `n`, or a
    /// round that can hold at most one entry per bucket never reaches its trigger.
    pub fn new(n: usize, batch: usize) -> Self {
        let batch = batch.clamp(1, n.max(2) / 2);
        let cap = batch + batch / 2;
        BucketFill {
            xy: vec![[P::F::ZERO; 2]; n].into(),
            occupied: vec![false; n].into(),
            busy: vec![false; n].into(),
            pending: Wiped::with_capacity(cap),
            retry: Wiped::new(),
            side: None,
            dens: Wiped::with_capacity(cap),
            ops: Wiped::with_capacity(cap),
            scratch: Wiped::with_capacity(cap),
            batch,
        }
    }

    pub fn len(&self) -> usize {
        self.xy.len()
    }

    pub fn is_empty(&self) -> bool {
        self.xy.is_empty()
    }

    /// `bucket b += p`, eventually.
    #[inline]
    pub fn insert(&mut self, b: usize, p: [P::F; 2]) {
        if !self.occupied[b] {
            self.xy[b] = p;
            self.occupied[b] = true;
            return;
        }
        if self.busy[b] {
            self.retry.push((b as u32, p));
            if self.retry.len() >= self.batch {
                self.flush();
                self.reschedule(self.batch / 2);
            }
            return;
        }
        self.busy[b] = true;
        self.pending.push((b as u32, p));
        if self.pending.len() >= self.batch {
            self.flush();
            self.reschedule(self.batch / 2);
        }
    }

    /// Every retry into this round, the first `keep` that find their bucket busy again back
    /// into `retry` for the next one, the rest to the side buckets.
    fn reschedule(&mut self, keep: usize) {
        let mut retry = core::mem::take(&mut self.retry);
        let mut kept = 0;
        retry.retain(|&(b, p)| {
            let b = b as usize;
            if !self.occupied[b] {
                self.xy[b] = p;
                self.occupied[b] = true;
            } else if !self.busy[b] {
                self.busy[b] = true;
                self.pending.push((b as u32, p));
            } else if kept < keep {
                kept += 1;
                return true;
            } else {
                let n = self.xy.len();
                self.side
                    .get_or_insert_with(|| Side::new(n))
                    .entry(b)
                    .madd(p[0], p[1]);
            }
            false
        });
        self.retry = retry;
    }

    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        self.dens.clear();
        self.ops.clear();
        for &(b, p) in &self.pending {
            let a = self.xy[b as usize];
            let dx = p[0].sub(a[0]);
            let (op, den) = if !dx.is_zero() {
                (Op::Add, dx)
            } else if p[1] == a[1] {
                (Op::Dbl, a[1].double())
            } else {
                (Op::Cancel, P::F::ONE)
            };
            self.ops.push(op);
            self.dens.push(den);
        }
        // The shared inversion runs as two product chains, one per half, walked side by
        // side: a single chain is a dependent multiply per entry, latency bound, and two
        // independent ones keep the multiplier busy. On the backward walk each step then
        // holds two entries, whose additions are interleaved too ([`Self::add2`]). The
        // chains run over the norms, in `Fq` on G2 as on G1.
        let n = self.pending.len();
        let h = n / 2;
        let pre = &mut self.scratch;
        pre.clear();
        pre.resize(n, RawFq::ONE);
        let (mut a, mut c) = (RawFq::ONE, RawFq::ONE);
        for k in 0..h {
            pre[k] = a;
            pre[h + k] = c;
            a = a.mul(self.dens[k].norm());
            c = c.mul(self.dens[h + k].norm());
        }
        if n % 2 == 1 {
            pre[n - 1] = c;
            c = c.mul(self.dens[n - 1].norm());
        }
        let ac = Some(a.mul(c))
            .filter(|ac| !ac.is_zero())
            .expect("a zero denominator reached the inversion")
            .inv_ct();
        let (mut ia, mut ic) = (ac.mul(c), ac.mul(a));
        if n % 2 == 1 {
            let d = self.dens[n - 1];
            let inv = d.inv_from_norm(ic.mul(self.scratch[n - 1]));
            self.apply(n - 1, inv);
            ic = ic.mul(d.norm());
        }
        for k in (0..h).rev() {
            let (dk, dh) = (self.dens[k], self.dens[h + k]);
            let ik = dk.inv_from_norm(ia.mul(self.scratch[k]));
            let ih = dh.inv_from_norm(ic.mul(self.scratch[h + k]));
            if matches!(self.ops[k], Op::Add) && matches!(self.ops[h + k], Op::Add) {
                self.add2(k, ik, h + k, ih);
            } else {
                self.apply(k, ik);
                self.apply(h + k, ih);
            }
            ia = ia.mul(dk.norm());
            ic = ic.mul(dh.norm());
        }
        self.pending.clear();
    }

    /// Pending entry `i`, its denominator's inverse in hand.
    #[inline(always)]
    fn apply(&mut self, i: usize, d_inv: P::F) {
        let (b, p) = self.pending[i];
        let b = b as usize;
        let a = self.xy[b];
        match self.ops[i] {
            Op::Add => self.xy[b] = affine_add(a, p, d_inv),
            Op::Dbl => self.xy[b] = affine_dbl(a, d_inv),
            Op::Cancel => self.occupied[b] = false,
        }
        self.busy[b] = false;
    }

    /// Two additions into two different buckets, the formulas interleaved step by step so
    /// each multiply has an independent one beside it.
    #[inline(always)]
    fn add2(&mut self, i: usize, di: P::F, j: usize, dj: P::F) {
        let (bi, pi) = self.pending[i];
        let (bj, pj) = self.pending[j];
        let (bi, bj) = (bi as usize, bj as usize);
        let [xi, yi] = self.xy[bi];
        let [xj, yj] = self.xy[bj];
        let li = pi[1].sub(yi).mul(di);
        let lj = pj[1].sub(yj).mul(dj);
        let si = li.sqr();
        let sj = lj.sqr();
        let x3i = si.sub(xi).sub(pi[0]);
        let x3j = sj.sub(xj).sub(pj[0]);
        let y3i = li.mul(xi.sub(x3i)).sub(yi);
        let y3j = lj.mul(xj.sub(x3j)).sub(yj);
        self.xy[bi] = [x3i, y3i];
        self.xy[bj] = [x3j, y3j];
        self.busy[bi] = false;
        self.busy[bj] = false;
    }

    /// Flush the stragglers: one more round for the retries that wait, then a last one where
    /// a retry either schedules or drops to the side buckets, so three flushes settle
    /// everything.
    pub fn settle(&mut self) {
        self.flush();
        self.reschedule(self.batch / 2);
        self.flush();
        self.reschedule(0);
        self.flush();
    }

    /// Bucket `b` after [`Self::settle`]: its affine part and its side part, either of
    /// which may be absent.
    #[inline(always)]
    pub fn bucket(&self, b: usize) -> Bucket<'_, P::F> {
        let a = self.occupied[b].then(|| self.xy[b]);
        let s = self.side.as_ref().and_then(|s| {
            let k = s.slot[b] as usize;
            (k != 0).then(|| &s.points[k])
        });
        (a, s)
    }

    /// Bucket `b` added into `acc`.
    #[inline(always)]
    pub fn add_bucket_to(&self, b: usize, acc: &mut Xyzz<P::F>) {
        let (a, s) = self.bucket(b);
        if let Some([x, y]) = a {
            acc.madd(x, y);
        }
        if let Some(s) = s {
            acc.add_assign(s);
        }
    }

    /// `sum_j (j + 1) B_j`, the Pippenger window sum, by the running sum: two additions a
    /// bucket. Settles first.
    pub fn running_sum(&mut self) -> Xyzz<P::F> {
        self.running_sum_grouped(1)
    }

    /// [`Self::running_sum`] with `B_j` the sum of buckets `j group` to `(j + 1) group - 1`:
    /// one addition a bucket and one a group. `group` must be a power of two and divide
    /// [`Self::len`]. The side buckets are folded into the affine ones first.
    pub fn running_sum_grouped(&mut self, group: usize) -> Xyzz<P::F> {
        self.settle_affine();
        segmented_running_sum(&self.xy, &self.occupied, group, false).0
    }

    /// `sum_b (b / group + 1) B_b` as [`Self::running_sum_grouped`], and the plain sum of
    /// the buckets beside it, `sum_b B_b`, which a range of a larger bucket set owes once
    /// for every group below it. `group` is a power of two, and may be past [`Self::len`].
    pub fn running_sums(&mut self, group: usize) -> (Xyzz<P::F>, Xyzz<P::F>) {
        self.settle_affine();
        segmented_running_sum(&self.xy, &self.occupied, group, true)
    }

    /// [`Self::running_sums`] of buckets `range` alone, as if they were the whole set. After
    /// [`Self::settle_affine`].
    pub fn range_sums(
        &self,
        range: core::ops::Range<usize>,
        group: usize,
    ) -> (Xyzz<P::F>, Xyzz<P::F>) {
        debug_assert!(self.pending.is_empty() && self.side.is_none());
        segmented_running_sum(&self.xy[range.clone()], &self.occupied[range], group, true)
    }

    /// [`Self::settle`], then every side bucket folded into its affine one, so
    /// [`Self::bucket`] has no side part.
    pub fn settle_affine(&mut self) {
        self.settle();
        self.fold_side();
    }

    /// Add every live side bucket into its affine bucket, so the running sum only sees
    /// affine points. Two inversions for the lot: one takes the side points to affine, with
    /// `1 / ZZ = (ZZ / ZZZ)^2` by the XYZZ invariant, the other is the additions'.
    fn fold_side(&mut self) {
        let Some(side) = self.side.take() else {
            return;
        };
        let live: Wiped<u32> = (0..self.xy.len() as u32)
            .filter(|&b| !side.points[side.slot[b as usize] as usize].is_zero())
            .collect();
        self.scratch.reserve(live.len());
        let mut inv: Wiped<P::F> = live
            .iter()
            .map(|&b| side.points[side.slot[b as usize] as usize].zzz)
            .collect();
        batch_invert(&mut inv, &mut self.scratch);
        let mut adds: Wiped<(u32, [P::F; 2], Op)> = Wiped::with_capacity(live.len());
        let mut dens: Wiped<P::F> = Wiped::with_capacity(live.len());
        for (&b, &izzz) in live.iter().zip(&inv) {
            let s = &side.points[side.slot[b as usize] as usize];
            let p = [s.x.mul(s.zz.mul(izzz).sqr()), s.y.mul(izzz)];
            let a = self.xy[b as usize];
            let dx = p[0].sub(a[0]);
            if !self.occupied[b as usize] {
                self.xy[b as usize] = p;
                self.occupied[b as usize] = true;
            } else if !dx.is_zero() {
                adds.push((b, p, Op::Add));
                dens.push(dx);
            } else if p[1] == a[1] {
                adds.push((b, p, Op::Dbl));
                dens.push(a[1].double());
            } else {
                self.occupied[b as usize] = false;
            }
        }
        batch_invert(&mut dens, &mut self.scratch);
        for (&(b, p, op), &d_inv) in adds.iter().zip(&dens) {
            let a = self.xy[b as usize];
            self.xy[b as usize] = match op {
                Op::Add => affine_add(a, p, d_inv),
                _ => affine_dbl(a, d_inv),
            };
        }
    }

    /// Empty every bucket for reuse, keeping the allocations.
    pub fn clear(&mut self) {
        self.occupied.iter_mut().for_each(|o| *o = false);
        self.side = None;
        self.pending.clear();
        self.retry.clear();
    }
}

/// A bucket range this short keeps the XYZZ running sum: the segmented one would pay an
/// inversion a step for a handful of segments.
const REDUCE_XYZZ: usize = 128;

/// Segment length of [`segmented_running_sum`] over `n` buckets, a power of two near
/// `sqrt(n) / 2`, as BN254's `reduce_segment`.
fn reduce_segment(n: usize) -> usize {
    1 << (n.next_power_of_two().trailing_zeros() / 2).saturating_sub(1)
}

/// `sum_b (b / group + 1) B_b` over the occupied buckets in XYZZ: one dependent chain, a
/// madd a bucket and an add a group (20M + 4S a bucket at `group` 1). The plain sum of the
/// buckets comes with it.
fn xyzz_running_sum<F: MontField<Norm = RawFq>>(
    xy: &[[F; 2]],
    occupied: &[bool],
    group: usize,
) -> (Xyzz<F>, Xyzz<F>) {
    let mut running = Xyzz::<F>::ZERO;
    let mut total = Xyzz::<F>::ZERO;
    for b in (0..xy.len()).rev() {
        if occupied[b] {
            running.madd(xy[b][0], xy[b][1]);
        }
        if b % group == 0 {
            total.add_assign(&running);
        }
    }
    (total, running)
}

/// What one side of a segment's step needs from the shared inversion. A first point and a
/// cancellation need nothing and are settled before it.
#[derive(Clone, Copy, PartialEq)]
enum Step {
    Skip,
    Add,
    Dbl,
}

/// [`xyzz_running_sum`] in affine coordinates past [`REDUCE_XYZZ`] buckets, as BN254's
/// `segmented_running_sum_at`. The bucket range is cut into segments of
/// [`reduce_segment`], each with its own running sum and total, and all segments step
/// together: per bucket two affine additions, `running += B_b` and `total += running`,
/// with one inversion shared by the whole step as in [`BucketFill::flush`]. That is
/// 12M + 2S a bucket with every multiply independent of its neighbours. The total lags the
/// running sum by a step, so both additions of a step read the same settled values; one
/// last step catches it up.
///
/// A segment's total counts the groups from its own first bucket, so segment `s` still
/// owes its final running sum `R_s` once for every group that starts below it:
/// `s seg / group` times where a segment holds whole groups, which is this same sum over
/// the segments and `log2(seg / group)` doublings, and where a group holds
/// `group / seg` segments, this sum over the segments in groups of that many.
///
/// With `plain` the second point is the plain sum of the buckets, the segments' running
/// sums added up; without, whatever the recursion's last level left there.
fn segmented_running_sum<F: MontField<Norm = RawFq>>(
    xy: &[[F; 2]],
    occupied: &[bool],
    group: usize,
    plain: bool,
) -> (Xyzz<F>, Xyzz<F>) {
    debug_assert!(group.is_power_of_two());
    let n = xy.len();
    if n <= REDUCE_XYZZ {
        return xyzz_running_sum(xy, occupied, group);
    }
    let seg = reduce_segment(n);
    let k = n.div_ceil(seg);
    let mut run = Wiped::from(vec![[F::ZERO; 2]; k]);
    let mut tot = Wiped::from(vec![[F::ZERO; 2]; k]);
    let mut run_occ = Wiped::from(vec![false; k]);
    let mut tot_occ = Wiped::from(vec![false; k]);
    // The segments with an addition in the current step: segment, total side, running
    // side. The two sides' denominators go to one product chain each.
    let mut steps: Wiped<(u32, Step, Step)> = Wiped::with_capacity(k);
    let mut dens: Wiped<[F; 2]> = Wiped::with_capacity(k);
    let mut norms: Wiped<[RawFq; 2]> = Wiped::with_capacity(k);
    let mut prefix: Wiped<[RawFq; 2]> = Wiped::with_capacity(k);

    for t in 0..=seg {
        steps.clear();
        dens.clear();
        for s in 0..k {
            let [rx, ry] = run[s];
            let (mut step_t, mut den_t) = (Step::Skip, F::ONE);
            // The running sum as the step before left it, if a group starts at that
            // step's bucket.
            if run_occ[s] && (s * seg + seg - t).is_multiple_of(group) {
                let [tx, ty] = tot[s];
                let dx = rx.sub(tx);
                if !tot_occ[s] {
                    tot[s] = run[s];
                    tot_occ[s] = true;
                } else if !dx.is_zero() {
                    (step_t, den_t) = (Step::Add, dx);
                } else if ry == ty {
                    (step_t, den_t) = (Step::Dbl, ty.double());
                } else {
                    tot_occ[s] = false;
                }
            }
            let (mut step_r, mut den_r) = (Step::Skip, F::ONE);
            // High bucket first; the last step has no bucket, it only settles the totals.
            let b = s * seg + (seg - 1).wrapping_sub(t);
            if t < seg && b < n && occupied[b] {
                let [bx, by] = xy[b];
                let dx = bx.sub(rx);
                if !run_occ[s] {
                    run[s] = xy[b];
                    run_occ[s] = true;
                } else if !dx.is_zero() {
                    (step_r, den_r) = (Step::Add, dx);
                } else if by == ry {
                    (step_r, den_r) = (Step::Dbl, ry.double());
                } else {
                    // The xy stays: a pending total still reads it below.
                    run_occ[s] = false;
                }
            }
            if step_t != Step::Skip || step_r != Step::Skip {
                steps.push((s as u32, step_t, step_r));
                dens.push([den_t, den_r]);
            }
        }
        if steps.is_empty() {
            continue;
        }

        // Two product chains over the norms sharing the inversion, as in
        // `BucketFill::flush`, so the backward walk holds a segment's two additions at once.
        prefix.clear();
        norms.clear();
        let (mut a, mut c) = (RawFq::ONE, RawFq::ONE);
        for d in &dens {
            let nd = [d[0].norm(), d[1].norm()];
            prefix.push([a, c]);
            norms.push(nd);
            a = a.mul(nd[0]);
            c = c.mul(nd[1]);
        }
        let ac = Some(a.mul(c))
            .filter(|ac| !ac.is_zero())
            .expect("a zero denominator reached the inversion")
            .inv_ct();
        let (mut ia, mut ic) = (ac.mul(c), ac.mul(a));
        for i in (0..steps.len()).rev() {
            let (s, step_t, step_r) = steps[i];
            let s = s as usize;
            let dt = dens[i][0].inv_from_norm(ia.mul(prefix[i][0]));
            let dr = dens[i][1].inv_from_norm(ic.mul(prefix[i][1]));
            ia = ia.mul(norms[i][0]);
            ic = ic.mul(norms[i][1]);
            let (r, tt) = (run[s], tot[s]);
            if step_t == Step::Add && step_r == Step::Add {
                // Both formulas interleaved, see `BucketFill::add2`.
                let [bx, by] = xy[s * seg + seg - 1 - t];
                let lt = r[1].sub(tt[1]).mul(dt);
                let lr = by.sub(r[1]).mul(dr);
                let st = lt.sqr();
                let sr = lr.sqr();
                let x3t = st.sub(tt[0]).sub(r[0]);
                let x3r = sr.sub(r[0]).sub(bx);
                let y3t = lt.mul(tt[0].sub(x3t)).sub(tt[1]);
                let y3r = lr.mul(r[0].sub(x3r)).sub(r[1]);
                tot[s] = [x3t, y3t];
                run[s] = [x3r, y3r];
                continue;
            }
            match step_t {
                Step::Add => tot[s] = affine_add(tt, r, dt),
                Step::Dbl => tot[s] = affine_dbl(tt, dt),
                Step::Skip => {}
            }
            match step_r {
                Step::Add => run[s] = affine_add(r, xy[s * seg + seg - 1 - t], dr),
                Step::Dbl => run[s] = affine_dbl(r, dr),
                Step::Skip => {}
            }
        }
    }

    let mut sum = Xyzz::<F>::ZERO;
    for s in 0..k {
        if tot_occ[s] {
            sum.madd(tot[s][0], tot[s][1]);
        }
    }
    // Segment 0 owes nothing, and segment 1 is bucket 0 of the recursion.
    let (mut owed, mut all) =
        segmented_running_sum(&run[1..], &run_occ[1..], (group / seg).max(1), plain);
    for _ in 0..(seg / group).max(1).trailing_zeros() {
        owed = owed.dbl();
    }
    sum.add_assign(&owed);
    if plain && run_occ[0] {
        all.madd(run[0][0], run[0][1]);
    }
    (sum, all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bls12_381::{g1, g2, G1Affine, G1Projective};
    use crate::{AffineRepr, CurveGroup, PrimeGroup, Zero};
    use ark_ec::short_weierstrass::Projective;
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};

    /// The segmented running sum is the XYZZ one's point: over ranges past
    /// [`REDUCE_XYZZ`] that are and are not whole segments, sparse and full, with equal and
    /// opposite neighbours (a doubling and a cancellation on either side), and for groups
    /// below, at and above a segment.
    fn segmented_matches_xyzz<P: BlsCurve>(sizes: &[usize], seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator();
        for &n in sizes {
            let mut acc = g;
            let points: Vec<Projective<P>> = (0..n)
                .map(|_| {
                    acc += g;
                    acc
                })
                .collect();
            let points = Projective::<P>::normalize_batch(&points);
            for fill in [1, 2, 10] {
                let mut xy: Vec<[P::F; 2]> = points.iter().map(P::raw_xy).collect();
                let mut occupied: Vec<bool> = (0..n).map(|_| rng.gen_range(0..10) < fill).collect();
                for _ in 0..n / 8 {
                    let b = rng.gen_range(1..n);
                    let near = b - 1 - rng.gen_range(0..b.min(3));
                    xy[near] = xy[b];
                    if rng.gen() {
                        xy[near][1] = xy[near][1].neg();
                    }
                    (occupied[b], occupied[near]) = (true, true);
                }
                for group in [1, 2, 8, 64, 1024] {
                    let (want, want_plain) = xyzz_running_sum(&xy, &occupied, group);
                    let (sum, plain) = segmented_running_sum(&xy, &occupied, group, true);
                    assert!(
                        P::projective(&sum) == P::projective(&want)
                            && P::projective(&plain) == P::projective(&want_plain),
                        "n {n} fill {fill} group {group}"
                    );
                    assert!(
                        P::projective(&segmented_running_sum(&xy, &occupied, group, false).0)
                            == P::projective(&want),
                        "n {n} fill {fill} group {group}, no plain sum"
                    );
                }
            }
        }
    }

    /// Buckets that took their points through the side buckets weigh in the running sum
    /// as any other, on the XYZZ sum and on the segmented one.
    #[test]
    fn side_buckets_fold_into_the_running_sum() {
        for n in [16, 256] {
            let mut f = BucketFill::<g1::Config>::new(n, 4);
            let g = G1Affine::generator();
            let mut p = G1Projective::zero();
            let mut want = G1Projective::zero();
            for i in 0..200usize {
                p += g;
                let b = if i % 8 == 7 {
                    i % n
                } else {
                    3 + (i % 2) * (n - 4)
                };
                for _ in 0..=b {
                    want += p;
                }
                f.insert(b, g1::Config::raw_xy(&p.into_affine()));
            }
            f.settle();
            assert!(f.side.is_some(), "no side bucket");
            assert_eq!(g1::Config::projective(&f.running_sum()), want, "n {n}");
        }
    }

    #[test]
    fn segmented_matches_xyzz_g1() {
        segmented_matches_xyzz::<g1::Config>(&[129, 256, 1000, 4096, 5000], 1);
    }

    #[test]
    fn segmented_matches_xyzz_g2() {
        segmented_matches_xyzz::<g2::Config>(&[130, 2048], 2);
    }

    fn wiped<T: Copy>(_: &Wiped<T>) {}

    /// Every buffer is a [`Wiped`], the side buckets' too, and one bucket taking every point
    /// (retries grown by hand, then the side bucket) still sums to the points' total.
    #[test]
    fn buffers_are_wiped() {
        let mut f = BucketFill::<g1::Config>::new(16, 4);
        let g = G1Affine::generator();
        let mut p = G1Projective::zero();
        let mut want = G1Projective::zero();
        for _ in 0..64 {
            p += g;
            want += p;
            f.insert(0, g1::Config::raw_xy(&p.into_affine()));
        }
        f.settle();
        let mut acc = Xyzz::ZERO;
        f.add_bucket_to(0, &mut acc);
        assert_eq!(g1::Config::projective(&acc), want);
        let side = f.side.as_ref().expect("no side bucket");
        wiped(&side.slot);
        wiped(&side.points);
        wiped(&f.xy);
        wiped(&f.occupied);
        wiped(&f.busy);
        wiped(&f.pending);
        wiped(&f.retry);
        wiped(&f.dens);
        wiped(&f.ops);
        wiped(&f.scratch);
    }
}
