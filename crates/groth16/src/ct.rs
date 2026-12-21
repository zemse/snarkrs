//! Stage 11's point arithmetic in constant time: homogeneous projective points on the raw
//! limbs, added by the complete formulas for `a = 0` (Renes, Costello and Batina 2016,
//! algorithms 7 and 9) and made affine by one constant-time inversion shared by the batch.
//!
//! ark's projective addition tests both inputs for the identity and the two for equality
//! before it adds, and its field product ends on a compare and branch against the modulus.
//! The blinded points of stage 11 follow `r` and `s`, so here every addition is the same
//! products whatever the points, the identity `(0 : 1 : 0)` and a doubling included, and the
//! field layer is the raw one, which does not branch on a value. The one test left is
//! whether a result is the identity, made on the proof itself, which is published.
//!
//! The formulas are complete on a curve with no point of order two, which holds for both
//! groups of both curves here: their orders are odd.

use ark_ec::short_weierstrass::{Affine, Projective, SWCurveConfig};

/// A field element on raw Montgomery limbs: the operations stage 11 runs, none of which
/// branches on a value.
pub trait Fe: Copy + Send + Sync + 'static {
    type Ark;
    /// The field [`Fe::norm`] lands in: the base field on both groups.
    type Norm: Fe;
    const ZERO: Self;
    /// The Montgomery representative of 1.
    const ONE: Self;
    fn from_ark(x: &Self::Ark) -> Self;
    fn to_ark(self) -> Self::Ark;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn sqr(self) -> Self;
    fn double(self) -> Self;
    /// `a` where `m` is all ones, `b` where it is zero.
    fn select(m: u64, a: &Self, b: &Self) -> Self;
    /// All ones for zero, without the early exit a comparison may take.
    fn zero_mask(&self) -> u64;
    /// `x conj(x)`: `x` itself in the base field.
    fn norm(self) -> Self::Norm;
    /// `1 / x` from `1 / norm(x)`.
    fn inv_from_norm(self, n: Self::Norm) -> Self;
    /// The inverse of a nonzero element in constant time.
    fn inv_secret(self) -> Self;
    /// Zero the limbs where they are, past the optimiser.
    fn wipe(&mut self);
}

/// All ones for `true`.
#[inline(always)]
pub(crate) fn mask(b: bool) -> u64 {
    (b as u64).wrapping_neg()
}

#[inline(always)]
fn select_limbs<const N: usize>(m: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    // Through `black_box`: a mask the compiler can see is all ones or zero makes the blend
    // a select, and a select a branch.
    let m = core::hint::black_box(m);
    core::array::from_fn(|i| b[i] ^ ((a[i] ^ b[i]) & m))
}

#[inline(always)]
fn zero_mask_limbs<const N: usize>(a: &[u64; N]) -> u64 {
    let or = a.iter().fold(0, |acc, w| acc | w);
    ((or | or.wrapping_neg()) >> 63).wrapping_sub(1)
}

macro_rules! base_field {
    ($t:ty, $ark:ty, $from:ident, $to:ident, $inv:expr) => {
        impl Fe for $t {
            type Ark = $ark;
            type Norm = $t;
            const ZERO: Self = <$t>::ZERO;
            const ONE: Self = <$t>::ONE;
            #[inline(always)]
            fn from_ark(x: &$ark) -> Self {
                <$t>::$from(x)
            }
            #[inline(always)]
            fn to_ark(self) -> $ark {
                self.$to()
            }
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                <$t>::add(self, o)
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                <$t>::sub(self, o)
            }
            #[inline(always)]
            fn neg(self) -> Self {
                <$t>::neg(self)
            }
            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                <$t>::mul(self, o)
            }
            #[inline(always)]
            fn sqr(self) -> Self {
                <$t>::sqr(self)
            }
            #[inline(always)]
            fn double(self) -> Self {
                <$t>::double(self)
            }
            #[inline(always)]
            fn select(m: u64, a: &Self, b: &Self) -> Self {
                Self(select_limbs(m, &a.0, &b.0))
            }
            #[inline(always)]
            fn zero_mask(&self) -> u64 {
                zero_mask_limbs(&self.0)
            }
            #[inline(always)]
            fn norm(self) -> Self {
                self
            }
            #[inline(always)]
            fn inv_from_norm(self, n: Self) -> Self {
                n
            }
            fn inv_secret(self) -> Self {
                $inv(self)
            }
            fn wipe(&mut self) {
                zeroize::Zeroize::zeroize(&mut self.0);
            }
        }
    };
}

macro_rules! quadratic_field {
    ($t:ty, $base:ty, $ark:ty) => {
        /// `u^2 = -1`.
        impl Fe for $t {
            type Ark = $ark;
            type Norm = $base;
            const ZERO: Self = <$t>::ZERO;
            const ONE: Self = <$t>::ONE;
            #[inline(always)]
            fn from_ark(x: &$ark) -> Self {
                <$t>::from_fq2(x)
            }
            #[inline(always)]
            fn to_ark(self) -> $ark {
                self.to_fq2()
            }
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                <$t>::add(self, o)
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                <$t>::sub(self, o)
            }
            #[inline(always)]
            fn neg(self) -> Self {
                <$t>::neg(self)
            }
            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                <$t>::mul(self, o)
            }
            #[inline(always)]
            fn sqr(self) -> Self {
                <$t>::sqr(self)
            }
            #[inline(always)]
            fn double(self) -> Self {
                <$t>::double(self)
            }
            #[inline(always)]
            fn select(m: u64, a: &Self, b: &Self) -> Self {
                Self {
                    c0: Fe::select(m, &a.c0, &b.c0),
                    c1: Fe::select(m, &a.c1, &b.c1),
                }
            }
            #[inline(always)]
            fn zero_mask(&self) -> u64 {
                self.c0.zero_mask() & self.c1.zero_mask()
            }
            #[inline(always)]
            fn norm(self) -> $base {
                self.c0.sqr().add(self.c1.sqr())
            }
            #[inline(always)]
            fn inv_from_norm(self, n: $base) -> Self {
                Self {
                    c0: self.c0.mul(n),
                    c1: self.c1.mul(n).neg(),
                }
            }
            fn inv_secret(self) -> Self {
                self.inv_from_norm(Fe::inv_secret(Fe::norm(self)))
            }
            fn wipe(&mut self) {
                self.c0.wipe();
                self.c1.wipe();
            }
        }
    };
}

base_field!(
    snarkrs_field::raw::RawFq,
    snarkrs_field::Fq,
    from_fq,
    to_fq,
    snarkrs_field::raw::RawFq::inv_secret
);
quadratic_field!(
    snarkrs_field::raw::RawFq2,
    snarkrs_field::raw::RawFq,
    snarkrs_field::Fq2
);
// BLS12-381's `RawFq::inv` is the constant-time safegcd; its one test is for zero, which
// a product of nonzero norms never is.
base_field!(
    snarkrs_field::bls12_381::raw::RawFq,
    snarkrs_field::bls12_381::Fq,
    from_fq,
    to_fq,
    |x: snarkrs_field::bls12_381::raw::RawFq| x.inv().expect("a product of nonzero norms")
);
quadratic_field!(
    snarkrs_field::bls12_381::raw::RawFq2,
    snarkrs_field::bls12_381::raw::RawFq,
    snarkrs_field::bls12_381::Fq2
);

/// A group whose points stage 11 adds here.
pub trait CtConfig: SWCurveConfig {
    type F: Fe<Ark = Self::BaseField>;
}

impl CtConfig for snarkrs_field::g1::Config {
    type F = snarkrs_field::raw::RawFq;
}
impl CtConfig for snarkrs_field::g2::Config {
    type F = snarkrs_field::raw::RawFq2;
}
impl CtConfig for snarkrs_field::bls12_381::g1::Config {
    type F = snarkrs_field::bls12_381::raw::RawFq;
}
impl CtConfig for snarkrs_field::bls12_381::g2::Config {
    type F = snarkrs_field::bls12_381::raw::RawFq2;
}

/// `(X : Y : Z)`, the point `(X / Z, Y / Z)`, the identity `(0 : 1 : 0)`.
pub struct Pt<P: CtConfig> {
    pub x: P::F,
    pub y: P::F,
    pub z: P::F,
}

impl<P: CtConfig> Clone for Pt<P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P: CtConfig> Copy for Pt<P> {}

impl<P: CtConfig> Pt<P> {
    pub const IDENTITY: Self = Pt {
        x: P::F::ZERO,
        y: P::F::ONE,
        z: P::F::ZERO,
    };

    pub fn from_affine(p: &Affine<P>) -> Self {
        let m = mask(p.infinity);
        Pt {
            x: P::F::select(m, &P::F::ZERO, &P::F::from_ark(&p.x)),
            y: P::F::select(m, &P::F::ONE, &P::F::from_ark(&p.y)),
            z: P::F::select(m, &P::F::ZERO, &P::F::ONE),
        }
    }

    /// From ark's Jacobian `(X, Y, Z)`, the point `(X / Z^2, Y / Z^3)`: `(X Z : Y : Z^3)`.
    pub fn from_jacobian(p: &Projective<P>) -> Self {
        let (x, y, z) = (
            P::F::from_ark(&p.x),
            P::F::from_ark(&p.y),
            P::F::from_ark(&p.z),
        );
        Pt {
            x: x.mul(z),
            y: P::F::select(z.zero_mask(), &P::F::ONE, &y),
            z: z.mul(z.sqr()),
        }
    }

    pub fn select(m: u64, a: &Self, b: &Self) -> Self {
        Pt {
            x: P::F::select(m, &a.x, &b.x),
            y: P::F::select(m, &a.y, &b.y),
            z: P::F::select(m, &a.z, &b.z),
        }
    }

    pub fn neg(&self) -> Self {
        Pt {
            x: self.x,
            y: self.y.neg(),
            z: self.z,
        }
    }

    /// `3 b`, the one constant the formulas take.
    #[inline(always)]
    pub fn b3() -> P::F {
        let b = P::F::from_ark(&P::COEFF_B);
        b.double().add(b)
    }

    /// `self + o`, algorithm 7: 12 products and two by `3 b`, for every pair of points.
    pub fn add(&self, o: &Self, b3: P::F) -> Self {
        let (x1, y1, z1) = (self.x, self.y, self.z);
        let (x2, y2, z2) = (o.x, o.y, o.z);
        let mut t0 = x1.mul(x2);
        let mut t1 = y1.mul(y2);
        let mut t2 = z1.mul(z2);
        let mut t3 = x1.add(y1).mul(x2.add(y2));
        let mut t4 = t0.add(t1);
        t3 = t3.sub(t4);
        t4 = y1.add(z1).mul(y2.add(z2));
        t4 = t4.sub(t1.add(t2));
        let mut x3 = x1.add(z1).mul(x2.add(z2));
        let mut y3 = x3.sub(t0.add(t2));
        t0 = t0.double().add(t0);
        t2 = b3.mul(t2);
        let mut z3 = t1.add(t2);
        t1 = t1.sub(t2);
        y3 = b3.mul(y3);
        x3 = t3.mul(t1).sub(t4.mul(y3));
        y3 = t1.mul(z3).add(y3.mul(t0));
        z3 = z3.mul(t4).add(t0.mul(t3));
        Pt {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// `2 self`, algorithm 9: 6 products, 2 squares and one by `3 b`.
    pub fn dbl(&self, b3: P::F) -> Self {
        let (x, y, z) = (self.x, self.y, self.z);
        let t0 = y.sqr();
        let z3 = t0.double().double().double();
        let t1 = y.mul(z);
        let t2 = b3.mul(z.sqr());
        let x3 = t2.mul(z3);
        let y3 = t0.add(t2);
        let z3 = t1.mul(z3);
        let t0 = t0.sub(t2.double().add(t2));
        let y3 = x3.add(t0.mul(y3));
        let x3 = t0.mul(x.mul(y)).double();
        Pt {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// `z`'s norm, the identity's taken as zero.
    pub fn z_norm(&self) -> <P::F as Fe>::Norm {
        self.z.norm()
    }

    /// The affine point from `1 / norm(z)`, as [`invert_norms`] gives it.
    pub fn to_affine(&self, n_inv: <P::F as Fe>::Norm) -> Affine<P> {
        self.to_affine_by(self.z.inv_from_norm(n_inv))
    }

    /// The affine point from `1 / z`. Whether the result is the identity is the one branch:
    /// the caller publishes the point.
    pub fn to_affine_by(&self, zi: P::F) -> Affine<P> {
        if self.z.zero_mask() != 0 {
            return Affine::identity();
        }
        Affine::new_unchecked(self.x.mul(zi).to_ark(), self.y.mul(zi).to_ark())
    }

    pub fn wipe(&mut self) {
        self.x.wipe();
        self.y.wipe();
        self.z.wipe();
    }
}

/// Every `n_i` inverted by one constant-time inversion of their product, a zero left zero
/// under a mask: Montgomery's trick with the same products whatever the values.
pub fn invert_norms<N: Fe, const K: usize>(ns: [N; K]) -> [N; K] {
    let zero: [u64; K] = core::array::from_fn(|i| ns[i].zero_mask());
    let v: [N; K] = core::array::from_fn(|i| N::select(zero[i], &N::ONE, &ns[i]));
    // `pre[i]` is the product of `v[..i]`.
    let mut pre = [N::ONE; K];
    for i in 1..K {
        pre[i] = pre[i - 1].mul(v[i - 1]);
    }
    let mut acc = pre[K - 1].mul(v[K - 1]).inv_secret();
    let mut out = [N::ZERO; K];
    for i in (0..K).rev() {
        out[i] = N::select(zero[i], &N::ZERO, &acc.mul(pre[i]));
        acc = acc.mul(v[i]);
    }
    acc.wipe();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup, PrimeGroup};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use ark_std::UniformRand;

    fn affine<P: CtConfig>(p: &Pt<P>) -> Affine<P> {
        let [n] = invert_norms([p.z_norm()]);
        p.to_affine(n)
    }

    /// Addition and doubling against ark's on random points and on every case ark
    /// branches on: the identity on either side or both, equal points and opposite ones.
    fn complete_formulas_match_ark<P: CtConfig>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let b3 = Pt::<P>::b3();
        for _ in 0..8 {
            let p = Projective::<P>::generator() * P::ScalarField::rand(&mut rng);
            let q = Projective::<P>::generator() * P::ScalarField::rand(&mut rng);
            let o = Projective::<P>::default();
            let cases = [(p, q), (p, p), (p, -p), (o, p), (p, o), (o, o)];
            for (i, (a, b)) in cases.into_iter().enumerate() {
                let (x, y) = (Pt::from_jacobian(&a), Pt::from_jacobian(&b));
                let (xa, ya) = (
                    Pt::from_affine(&a.into_affine()),
                    Pt::from_affine(&b.into_affine()),
                );
                let want = (a + b).into_affine();
                assert_eq!(affine(&x.add(&y, b3)), want, "add, case {i}");
                assert_eq!(affine(&xa.add(&ya, b3)), want, "add from affine, case {i}");
                assert_eq!(
                    affine(&x.dbl(b3)),
                    a.double().into_affine(),
                    "dbl, case {i}"
                );
                assert_eq!(affine(&x.neg()), (-a).into_affine(), "neg, case {i}");
            }
        }
        assert!(affine(&Pt::<P>::IDENTITY).is_zero());
    }

    #[test]
    fn complete_formulas_match_ark_on_both_groups_of_both_curves() {
        complete_formulas_match_ark::<snarkrs_field::g1::Config>(1);
        complete_formulas_match_ark::<snarkrs_field::g2::Config>(2);
        complete_formulas_match_ark::<snarkrs_field::bls12_381::g1::Config>(3);
        complete_formulas_match_ark::<snarkrs_field::bls12_381::g2::Config>(4);
    }

    /// One shared inversion gives every inverse, and a zero stays zero without breaking
    /// the others.
    #[test]
    fn invert_norms_inverts_each_and_leaves_zero() {
        use snarkrs_field::raw::RawFq;
        let mut rng = StdRng::seed_from_u64(5);
        let x: [RawFq; 4] = core::array::from_fn(|i| {
            if i == 2 {
                RawFq::ZERO
            } else {
                RawFq::from_fq(&snarkrs_field::Fq::rand(&mut rng))
            }
        });
        let inv = invert_norms(x);
        for i in 0..4 {
            if i == 2 {
                assert_eq!(inv[i], RawFq::ZERO);
            } else {
                assert_eq!(x[i].mul(inv[i]), RawFq::ONE, "{i}");
            }
        }
    }
}
