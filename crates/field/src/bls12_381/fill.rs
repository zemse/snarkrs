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
//! Every input point must be finite and on the curve. Equal points, opposite points and
//! repeated buckets are all handled: the case split runs before the inversion, so a zero
//! never reaches it.

use super::point::{affine_add, affine_dbl, BlsCurve, Xyzz};
use super::raw::{BlsField, RawFq};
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

impl<F: BlsField> Side<F> {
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
        let ac = a
            .mul(c)
            .inv()
            .expect("a zero denominator reached the inversion");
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
    /// one addition a bucket and one a group. `group` must divide [`Self::len`].
    pub fn running_sum_grouped(&mut self, group: usize) -> Xyzz<P::F> {
        self.settle();
        let mut running = Xyzz::<P::F>::ZERO;
        let mut total = Xyzz::<P::F>::ZERO;
        for b in (0..self.xy.len()).rev() {
            self.add_bucket_to(b, &mut running);
            if b % group == 0 {
                total.add_assign(&running);
            }
        }
        total
    }

    /// Empty every bucket for reuse, keeping the allocations.
    pub fn clear(&mut self) {
        self.occupied.iter_mut().for_each(|o| *o = false);
        self.side = None;
        self.pending.clear();
        self.retry.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bls12_381::{g1, G1Affine, G1Projective};
    use crate::{AffineRepr, CurveGroup, Zero};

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
