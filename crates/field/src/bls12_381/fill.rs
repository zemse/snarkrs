//! Affine buckets filled by batched affine additions that share one field inversion
//! (Montgomery's trick), for the BLS12-381 MSM and the batched subgroup check.
//!
//! An affine addition with its denominator's inverse in hand is 2M + 1S and the shared
//! inversion costs about 3M per entry, so a bucket visit is about 5M + 1S against the XYZZ
//! madd's 8M + 2S, and a bucket is two coordinates instead of four.
//!
//! One round may hold at most one pending addition per bucket, because every entry reads
//! its bucket when the round is flushed. `busy` enforces it: a second point for a busy
//! bucket waits in `retry` and is rescheduled after the next flush, and a retry that finds
//! its bucket busy again (two retries for one bucket) goes to an XYZZ side bucket, which
//! bounds the degenerate case of a whole chunk landing in one bucket at one madd a point.
//!
//! Every input point must be finite and on the curve. Equal points, opposite points and
//! repeated buckets are all handled: the case split runs before the inversion, so a zero
//! never reaches it.

use super::point::{batch_invert, BlsCurve, Xyzz};
use super::raw::{BlsField, RawFq};

/// What one pending entry is, decided before the shared inversion and replayed after it.
#[derive(Clone, Copy)]
enum Op {
    Add,
    Dbl,
    Cancel,
}

/// The XYZZ buckets a [`BucketFill`] falls back to, stored only for the buckets that need
/// one: a slot per bucket, 0 the shared identity.
struct Side<F> {
    slot: Vec<u32>,
    points: Vec<Xyzz<F>>,
}

impl<F: BlsField> Side<F> {
    fn new(n: usize) -> Self {
        Side {
            slot: vec![0; n],
            points: vec![Xyzz::ZERO],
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

/// Buckets filled through batched affine additions. See the module doc.
pub struct BucketFill<P: BlsCurve> {
    xy: Vec<[P::F; 2]>,
    occupied: Vec<bool>,
    busy: Vec<bool>,
    pending: Vec<(u32, [P::F; 2])>,
    retry: Vec<(u32, [P::F; 2])>,
    side: Option<Side<P::F>>,
    dens: Vec<P::F>,
    ops: Vec<Op>,
    scratch: Vec<RawFq>,
    batch: usize,
}

impl<P: BlsCurve> BucketFill<P> {
    /// `n` buckets, flushed every `batch` pending entries. `batch` must stay below `n`, or a
    /// round that can hold at most one entry per bucket never reaches its trigger.
    pub fn new(n: usize, batch: usize) -> Self {
        let batch = batch.clamp(1, n.max(2) / 2);
        let cap = batch + batch / 2;
        BucketFill {
            xy: vec![[P::F::ZERO; 2]; n],
            occupied: vec![false; n],
            busy: vec![false; n],
            pending: Vec::with_capacity(cap),
            retry: Vec::new(),
            side: None,
            dens: Vec::with_capacity(cap),
            ops: Vec::with_capacity(cap),
            scratch: Vec::with_capacity(cap),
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
                self.reschedule();
            }
            return;
        }
        self.busy[b] = true;
        self.pending.push((b as u32, p));
        if self.pending.len() >= self.batch {
            self.flush();
            self.reschedule();
        }
    }

    fn reschedule(&mut self) {
        while let Some((b, p)) = self.retry.pop() {
            let b = b as usize;
            if !self.occupied[b] {
                self.xy[b] = p;
                self.occupied[b] = true;
            } else if self.busy[b] {
                let n = self.xy.len();
                self.side
                    .get_or_insert_with(|| Side::new(n))
                    .entry(b)
                    .madd(p[0], p[1]);
            } else {
                self.busy[b] = true;
                self.pending.push((b as u32, p));
            }
        }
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
        batch_invert(&mut self.dens, &mut self.scratch);
        for i in 0..self.pending.len() {
            let (b, p) = self.pending[i];
            let b = b as usize;
            let a = self.xy[b];
            match self.ops[i] {
                Op::Add => self.xy[b] = super::point::affine_add(a, p, self.dens[i]),
                Op::Dbl => self.xy[b] = super::point::affine_dbl(a, self.dens[i]),
                Op::Cancel => self.occupied[b] = false,
            }
            self.busy[b] = false;
        }
        self.pending.clear();
    }

    /// Flush the stragglers: after the first flush a retry either schedules or drops to the
    /// side buckets, so two flushes settle everything.
    pub fn settle(&mut self) {
        self.flush();
        self.reschedule();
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
        self.settle();
        let mut running = Xyzz::<P::F>::ZERO;
        let mut total = Xyzz::<P::F>::ZERO;
        for b in (0..self.xy.len()).rev() {
            self.add_bucket_to(b, &mut running);
            total.add_assign(&running);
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
