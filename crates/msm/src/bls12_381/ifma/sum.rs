//! The fill's running sum, eight bucket ranges a vector: lane `l` sums the buckets of the
//! `l`-th eighth of the window in XYZZ, the same additions `BucketFill` makes over its one
//! range, and the eight partial sums are joined on the scalar layer.

use super::*;

/// An XYZZ point a lane, the identity where `inf` is set whatever the coordinates hold.
/// Per Fq component `x` stays below `XR p`, `y` below `YR p` and `zz`, `zzz` below
/// `MUL_B p`.
#[derive(Clone, Copy)]
struct LaneXyzz<L> {
    x: L,
    y: L,
    zz: L,
    zzz: L,
    inf: __mmask8,
}

impl<L: Lanes> LaneXyzz<L> {
    /// `ppp + 2 q` is below this many `p`, and a folded `x` below one more.
    const XW: usize = 3 * L::MUL_B;
    const XR: usize = Self::XW + 1;
    const YR: usize = 2 * L::MUL_B + 1;

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn identity() -> Self {
        let one = L::one();
        LaneXyzz {
            x: one,
            y: one,
            zz: one,
            zzz: one,
            inf: 0xff,
        }
    }

    /// What madd-2008-s and add-2008-s share: `x3`, `y3`, `pp` and `ppp` from `p`, `r` and
    /// the first point's `u1`, `s1`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn tail(p: &L, r: &L, u1: &L, s1: &L) -> (L, L, L, L) {
        let pp = p.sqr();
        let ppp = p.mul(&pp);
        let q = u1.mul(&pp);
        let x = r
            .sqr_wide()
            .sub_fold(&ppp.add_lazy(&q).add_lazy(&q), Self::XR, Self::XW, 3);
        let y = r
            .mul_wide(&q.sub(&x, Self::XR + 1))
            .sub(&s1.mul(&ppp), L::MUL_B + 1);
        (x, y, pp, ppp)
    }

    /// `self += (bx, by)` in the lanes of `occ`, for bucket coordinates under the fill's
    /// bounds. Returns the lanes that may have met their own x: their result is wrong and
    /// the caller redoes them from the value before.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn madd(&mut self, bx: &L, by: &L, occ: __mmask8) -> __mmask8 {
        let u2 = bx.mul(&self.zz);
        let s2 = by.mul(&self.zzz);
        // In `(0, (MUL_B + XR + 1) p)`.
        let p = u2.sub(&self.x, Self::XR + 1);
        let r = s2.sub(&self.y, Self::YR + 1);
        let (x, y, pp, ppp) = Self::tail(&p, &r, &self.x, &self.y);
        let (zz, zzz) = (self.zz.mul(&pp), self.zzz.mul(&ppp));
        let (add, set) = (occ & !self.inf, occ & self.inf);
        let one = L::one();
        self.x = L::select(set, bx, &L::select(add, &x, &self.x));
        self.y = L::select(set, by, &L::select(add, &y, &self.y));
        self.zz = L::select(set, &one, &L::select(add, &zz, &self.zz));
        self.zzz = L::select(set, &one, &L::select(add, &zzz, &self.zzz));
        self.inf &= !occ;
        add & p.maybe_zero(1, L::MUL_B + Self::XR)
    }

    /// `self += o`, returning the lanes to redo as [`madd`](Self::madd) does.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add(&mut self, o: &Self) -> __mmask8 {
        let u1 = self.x.mul(&o.zz);
        let u2 = o.x.mul(&self.zz);
        let s1 = self.y.mul(&o.zzz);
        let s2 = o.y.mul(&self.zzz);
        // In `(0, (2 MUL_B + 1) p)`.
        let p = u2.sub(&u1, L::MUL_B + 1);
        let r = s2.sub(&s1, L::MUL_B + 1);
        let (x, y, pp, ppp) = Self::tail(&p, &r, &u1, &s1);
        let zz = self.zz.mul(&o.zz).mul(&pp);
        let zzz = self.zzz.mul(&o.zzz).mul(&ppp);
        let (add, set) = (!self.inf & !o.inf, self.inf & !o.inf);
        self.x = L::select(set, &o.x, &L::select(add, &x, &self.x));
        self.y = L::select(set, &o.y, &L::select(add, &y, &self.y));
        self.zz = L::select(set, &o.zz, &L::select(add, &zz, &self.zz));
        self.zzz = L::select(set, &o.zzz, &L::select(add, &zzz, &self.zzz));
        self.inf &= o.inf;
        add & p.maybe_zero(1, 2 * L::MUL_B)
    }

    /// Lane `l` on the scalar layer.
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn lane(&self, l: usize) -> Xyzz<L::Raw> {
        if self.inf >> l & 1 != 0 {
            return Xyzz::ZERO;
        }
        Xyzz {
            x: self.x.leave()[l],
            y: self.y.leave()[l],
            zz: self.zz.leave()[l],
            zzz: self.zzz.leave()[l],
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn set_lane(&mut self, l: usize, p: &Xyzz<L::Raw>) {
        let m = 1 << l;
        if p.is_zero() {
            self.inf |= m;
            return;
        }
        self.inf &= !m;
        self.x = L::select(m, &L::enter(&[p.x; 8]), &self.x);
        self.y = L::select(m, &L::enter(&[p.y; 8]), &self.y);
        self.zz = L::select(m, &L::enter(&[p.zz; 8]), &self.zz);
        self.zzz = L::select(m, &L::enter(&[p.zzz; 8]), &self.zzz);
    }
}

impl<P: IfmaCurve> Fill<'_, P> {
    /// [`running_sum`](Fill::running_sum) for settled buckets, their count a multiple of
    /// `8 group`. Lane `l` runs `BucketFill`'s loop over buckets `l m..(l + 1) m` for
    /// `m` an eighth of them, which weights bucket `b` by `(b - l m) / group + 1`; the
    /// `l m / group` that leaves out is `m / group` times `sum_l l R_l` over the lanes'
    /// plain sums `R_l`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(super) unsafe fn running_sum_lanes(&self, group: usize) -> Xyzz<P::F> {
        let w = Self::W;
        let row = 2 * w;
        let m = self.occupied.len() / 8;
        debug_assert!(m.is_multiple_of(group) && group.is_power_of_two());
        let bk = self.buckets.as_ptr().add(self.skew);
        let mut running = LaneXyzz::<P::L>::identity();
        let mut total = LaneXyzz::<P::L>::identity();
        for j in (0..m).rev() {
            let off: [usize; 8] = core::array::from_fn(|l| (l * m + j) * row);
            let mut occ = 0;
            for l in 0..8 {
                occ |= (self.occupied[l * m + j] as u8) << l;
            }
            let bx = P::L::load(bk, &off, 0);
            let by = P::L::load(bk, &off, w);
            let before = running;
            let redo = running.madd(&bx, &by, occ);
            if redo != 0 {
                // Rare: a bucket equal or opposite to the sum above it.
                let (xs, ys) = (bx.leave(), by.leave());
                for l in (0..8).filter(|l| redo >> l & 1 != 0) {
                    let mut pt = before.lane(l);
                    pt.madd(xs[l], ys[l]);
                    running.set_lane(l, &pt);
                }
            }
            if let Some(side) = &self.side {
                for l in 0..8 {
                    let k = side.slot[l * m + j] as usize;
                    if k != 0 {
                        let mut pt = running.lane(l);
                        pt.add_assign(&side.points[k]);
                        running.set_lane(l, &pt);
                    }
                }
            }
            if j % group == 0 {
                let before = total;
                let redo = total.add(&running);
                if redo != 0 {
                    for l in (0..8).filter(|l| redo >> l & 1 != 0) {
                        let mut pt = before.lane(l);
                        pt.add_assign(&running.lane(l));
                        total.set_lane(l, &pt);
                    }
                }
            }
        }
        let mut sum = Xyzz::<P::F>::ZERO;
        for l in 0..8 {
            sum.add_assign(&total.lane(l));
        }
        let (mut above, mut weighted) = (Xyzz::<P::F>::ZERO, Xyzz::<P::F>::ZERO);
        for l in (1..8).rev() {
            above.add_assign(&running.lane(l));
            weighted.add_assign(&above);
        }
        for _ in 0..(m / group).trailing_zeros() {
            weighted = weighted.dbl();
        }
        sum.add_assign(&weighted);
        sum
    }
}
