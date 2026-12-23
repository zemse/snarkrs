//! BLS12-381 point arithmetic over [`super::raw`]: extended Jacobian (XYZZ) accumulators,
//! the affine formulas a shared inversion pays for, and the endomorphisms.
//!
//! XYZZ is `x = X/ZZ`, `y = Y/ZZZ` with `ZZ^3 = ZZZ^2`, the identity encoded as `ZZ == 0`;
//! the stanzas are madd-2008-s, mdbl-2008-s, add-2008-s and dbl-2008-s-1 with `a = 0`, which
//! both BLS12-381 groups have. Both groups also have odd order (the G1 and G2 cofactors are
//! odd), so no finite point has `y = 0` and a doubling denominator `2y` is never zero.
//!
//! Every formula is checked against `ark_ec` in `tests/bls12_381_point.rs`, the doubling and
//! cancellation corners included.

use super::raw::{RawFq, RawFq2};
use super::{g1, g2, Fq, Fq2};
use crate::mont::MontField;
use crate::raw::RawField;
use ark_ec::short_weierstrass::{Affine, Projective, SWCurveConfig};
use ark_ff::{MontFp, Zero};

/// The accumulator. `ZZ == 0` is the identity.
#[derive(Clone, Copy, Debug)]
pub struct Xyzz<F> {
    pub x: F,
    pub y: F,
    pub zz: F,
    pub zzz: F,
}

impl<F: MontField<Norm = RawFq>> Xyzz<F> {
    pub const ZERO: Xyzz<F> = Xyzz {
        x: F::ZERO,
        y: F::ZERO,
        zz: F::ZERO,
        zzz: F::ZERO,
    };

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        self.zz.is_zero()
    }

    #[inline(always)]
    pub fn from_affine(x: F, y: F) -> Self {
        Xyzz {
            x,
            y,
            zz: F::ONE,
            zzz: F::ONE,
        }
    }

    /// mdbl-2008-s: an affine point doubled straight into XYZZ.
    #[inline(always)]
    pub fn dbl_affine(px: F, py: F) -> Self {
        let u = py.double();
        let v = u.sqr();
        let w = u.mul(v);
        let s = px.mul(v);
        let xx = px.sqr();
        let m = xx.double().add(xx);
        let x = m.sqr().sub(s.double());
        let y = m.mul(s.sub(x)).sub(w.mul(py));
        Xyzz {
            x,
            y,
            zz: v,
            zzz: w,
        }
    }

    /// dbl-2008-s-1.
    #[inline(always)]
    pub fn dbl(&self) -> Self {
        if self.is_zero() {
            return Self::ZERO;
        }
        let u = self.y.double();
        let v = u.sqr();
        let w = u.mul(v);
        let s = self.x.mul(v);
        let xx = self.x.sqr();
        let m = xx.double().add(xx);
        let x = m.sqr().sub(s.double());
        let y = m.mul(s.sub(x)).sub(w.mul(self.y));
        Xyzz {
            x,
            y,
            zz: v.mul(self.zz),
            zzz: w.mul(self.zzz),
        }
    }

    /// madd-2008-s: `self += (px, py)` for a finite affine point, 8M + 2S.
    #[inline(always)]
    pub fn madd(&mut self, px: F, py: F) {
        if self.is_zero() {
            *self = Self::from_affine(px, py);
            return;
        }
        let u2 = px.mul(self.zz);
        let s2 = py.mul(self.zzz);
        let p = u2.sub(self.x);
        let r = s2.sub(self.y);
        if p.is_zero() {
            *self = if r.is_zero() {
                Self::dbl_affine(px, py)
            } else {
                Self::ZERO
            };
            return;
        }
        let pp = p.sqr();
        let ppp = p.mul(pp);
        let q = self.x.mul(pp);
        let x = r.sqr().sub(ppp).sub(q.double());
        let y = r.mul(q.sub(x)).sub(self.y.mul(ppp));
        self.x = x;
        self.y = y;
        self.zz = self.zz.mul(pp);
        self.zzz = self.zzz.mul(ppp);
    }

    /// add-2008-s: `self += o`, 12M + 2S.
    #[inline(always)]
    pub fn add_assign(&mut self, o: &Self) {
        if o.is_zero() {
            return;
        }
        if self.is_zero() {
            *self = *o;
            return;
        }
        let u1 = self.x.mul(o.zz);
        let u2 = o.x.mul(self.zz);
        let s1 = self.y.mul(o.zzz);
        let s2 = o.y.mul(self.zzz);
        let p = u2.sub(u1);
        let r = s2.sub(s1);
        if p.is_zero() {
            *self = if r.is_zero() { self.dbl() } else { Self::ZERO };
            return;
        }
        let pp = p.sqr();
        let ppp = p.mul(pp);
        let q = u1.mul(pp);
        let x = r.sqr().sub(ppp).sub(q.double());
        let y = r.mul(q.sub(x)).sub(s1.mul(ppp));
        self.x = x;
        self.y = y;
        self.zz = self.zz.mul(o.zz).mul(pp);
        self.zzz = self.zzz.mul(o.zzz).mul(ppp);
    }

    #[inline(always)]
    pub fn neg(&self) -> Self {
        Xyzz {
            y: self.y.neg(),
            ..*self
        }
    }
}

/// `a + p` for affine `a != ±p`, with `d_inv = 1 / (p.x - a.x)` in hand: 2M + 1S.
#[inline(always)]
pub fn affine_add<F: MontField<Norm = RawFq>>(a: [F; 2], p: [F; 2], d_inv: F) -> [F; 2] {
    let lambda = p[1].sub(a[1]).mul(d_inv);
    let x3 = lambda.sqr().sub(a[0]).sub(p[0]);
    [x3, lambda.mul(a[0].sub(x3)).sub(a[1])]
}

/// `2a` for finite affine `a`, with `d_inv = 1 / (2 a.y)` in hand: 2M + 2S.
#[inline(always)]
pub fn affine_dbl<F: MontField<Norm = RawFq>>(a: [F; 2], d_inv: F) -> [F; 2] {
    let xx = a[0].sqr();
    let lambda = xx.double().add(xx).mul(d_inv);
    let x3 = lambda.sqr().sub(a[0].double());
    [x3, lambda.mul(a[0].sub(x3)).sub(a[1])]
}

/// Invert every element of `v` in place with one field inversion (Montgomery's trick),
/// the product chain over the norms in `Fq`. Every element must be nonzero.
pub fn batch_invert<F: MontField<Norm = RawFq>>(v: &mut [F], scratch: &mut Vec<RawFq>) {
    batch_invert_by(v, scratch, |x| (!x.is_zero()).then(|| x.inv_ct()))
}

/// [`batch_invert`] on the variable-time [`RawFq::inv_vartime`], for public values only.
pub fn batch_invert_vartime<F: MontField<Norm = RawFq>>(v: &mut [F], scratch: &mut Vec<RawFq>) {
    batch_invert_by(v, scratch, RawFq::inv_vartime)
}

#[inline(always)]
fn batch_invert_by<F: MontField<Norm = RawFq>>(
    v: &mut [F],
    scratch: &mut Vec<RawFq>,
    inv: fn(RawFq) -> Option<RawFq>,
) {
    scratch.clear();
    let mut acc = RawFq::ONE;
    for x in v.iter() {
        scratch.push(acc);
        acc = acc.mul(x.norm());
    }
    let mut inv = inv(acc).expect("batch_invert over a zero element");
    for (x, pre) in v.iter_mut().zip(scratch.iter()).rev() {
        let n = x.norm();
        *x = x.inv_from_norm(inv.mul(*pre));
        inv = inv.mul(n);
    }
}

/// The per-group glue between ark's types and the raw layer.
pub trait BlsCurve: SWCurveConfig + 'static {
    type F: MontField<Norm = RawFq, Ark = Self::BaseField>;

    /// `(x, y)` of a finite point as raw limbs.
    #[inline(always)]
    fn raw_xy(p: &Affine<Self>) -> [Self::F; 2] {
        [Self::F::from_ark(&p.x), Self::F::from_ark(&p.y)]
    }

    /// The affine point, or the identity for `None`.
    #[inline(always)]
    fn affine(p: Option<[Self::F; 2]>) -> Affine<Self> {
        match p {
            Some([x, y]) => Affine::new_unchecked(x.to_ark(), y.to_ark()),
            None => Affine::identity(),
        }
    }

    /// XYZZ to ark's Jacobian with no inversion: `(X ZZ^2, Y ZZ^3, ZZZ)`, which is the same
    /// point because `ZZ^3 = ZZZ^2`.
    #[inline]
    fn projective(p: &Xyzz<Self::F>) -> Projective<Self> {
        if p.is_zero() {
            return Projective::zero();
        }
        let zz2 = p.zz.sqr();
        Projective::new_unchecked(
            p.x.mul(zz2).to_ark(),
            p.y.mul(zz2.mul(p.zz)).to_ark(),
            p.zzz.to_ark(),
        )
    }

    /// XYZZ from ark's Jacobian `(X, Y, Z)`: `(X, Y, Z^2, Z^3)`.
    #[inline]
    fn from_projective(p: &Projective<Self>) -> Xyzz<Self::F> {
        if p.z.is_zero() {
            return Xyzz::ZERO;
        }
        let z = Self::F::from_ark(&p.z);
        let zz = z.sqr();
        Xyzz {
            x: Self::F::from_ark(&p.x),
            y: Self::F::from_ark(&p.y),
            zz,
            zzz: zz.mul(z),
        }
    }

    /// `y^2 == x^3 + b`.
    fn on_curve(p: [Self::F; 2]) -> bool;

    /// The GLV endomorphism `(beta x, y)` whose eigenvalue on the prime-order subgroup is
    /// `x^2 - 1` (128 bits, [`GLV_LAMBDA`]), as the cube root of unity it multiplies `x` by.
    fn glv_beta() -> Self::F;
}

/// `z^2 - 1` for the BLS parameter `x = -z`: `0xac45a4010001a40200000000ffffffff`. On both
/// groups the GLV endomorphism of [`BlsCurve::glv_beta`] acts on the prime-order subgroup
/// as multiplication by it, and `r = lambda^2 + lambda + 1`, so a scalar below `r` splits
/// into `k mod lambda` and `k / lambda`, both below `2^128`.
pub const GLV_LAMBDA: u128 = 0xac45a4010001a40200000000ffffffff;

/// `beta^2` for ark's G1 `beta`: ark-bls12-381's G1 endomorphism has eigenvalue `-z^2`,
/// and its square, this one, has `z^2 - 1`.
const G1_BETA: Fq = MontFp!("4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939436");

/// ark's G2 `beta`, eigenvalue `z^2 - 1` already.
const G2_BETA: Fq = MontFp!(
    "793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620350"
);

impl BlsCurve for g1::Config {
    type F = RawFq;

    #[inline(always)]
    fn on_curve(p: [RawFq; 2]) -> bool {
        const B: RawFq = RawFq::from_fq_const(MontFp!("4"));
        p[1].sqr() == p[0].sqr().mul(p[0]).add(B)
    }

    #[inline(always)]
    fn glv_beta() -> RawFq {
        RawFq::from_fq_const(G1_BETA)
    }
}

impl BlsCurve for g2::Config {
    type F = RawFq2;

    #[inline(always)]
    fn on_curve(p: [RawFq2; 2]) -> bool {
        // b' = 4 (1 + u)
        const B: RawFq2 = RawFq2 {
            c0: RawFq::from_fq_const(MontFp!("4")),
            c1: RawFq::from_fq_const(MontFp!("4")),
        };
        p[1].sqr() == p[0].sqr().mul(p[0]).add(B)
    }

    #[inline(always)]
    fn glv_beta() -> RawFq2 {
        RawFq2 {
            c0: RawFq::from_fq_const(G2_BETA),
            c1: RawFq::ZERO,
        }
    }
}

/// The GLV endomorphism on raw affine coordinates.
#[inline(always)]
pub fn glv_endo<P: BlsCurve>(p: [P::F; 2]) -> [P::F; 2] {
    [glv_mul_x::<P>(p[0]), p[1]]
}

#[inline(always)]
fn glv_mul_x<P: BlsCurve>(x: P::F) -> P::F {
    x.mul(P::glv_beta())
}

/// ψ on G2, the untwist-Frobenius-twist endomorphism, on raw affine coordinates:
/// `(conj(x) cx, conj(y) cy)` with ark-bls12-381's constants. On the prime-order subgroup
/// it is multiplication by the BLS parameter `x`.
#[inline(always)]
pub fn psi(p: [RawFq2; 2]) -> [RawFq2; 2] {
    // PSI_X = 1/(u+1)^((p-1)/3) = c u, PSI_Y = 1/(u+1)^((p-1)/2)
    const CX: RawFq = RawFq::from_fq_const(MontFp!("4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939437"));
    const CY: RawFq2 = RawFq2 {
        c0: RawFq::from_fq_const(MontFp!("2973677408986561043442465346520108879172042883009249989176415018091420807192182638567116318576472649347015917690530")),
        c1: RawFq::from_fq_const(MontFp!("1028732146235106349975324479215795277384839936929757896155643118032610843298655225875571310552543014690878354869257")),
    };
    let x = p[0].conj();
    let y = p[1].conj();
    // x * (CX u) = (x0 + x1 u) CX u = -x1 CX + x0 CX u
    [
        RawFq2 {
            c0: x.c1.mul(CX).neg(),
            c1: x.c0.mul(CX),
        },
        y.mul(CY),
    ]
}

impl RawFq {
    /// The limbs of an ark constant, for `const` items.
    pub const fn from_fq_const(x: Fq) -> RawFq {
        RawFq(x.0 .0)
    }
}

impl RawFq2 {
    /// The limbs of an ark constant, for `const` items.
    pub const fn from_fq2_const(x: Fq2) -> RawFq2 {
        RawFq2 {
            c0: RawFq(x.c0.0 .0),
            c1: RawFq(x.c1.0 .0),
        }
    }
}
