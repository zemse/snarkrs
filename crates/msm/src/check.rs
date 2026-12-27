//! Host-side checks of points a GPU backend read back, shared by the Metal and CUDA
//! ceremony seams.
//!
//! A device that reports a dispatch complete says nothing about the values its kernels
//! stored (Metal has returned buffers `Completed` with values it did not store, BUG-28),
//! so each backend holds every ceremony readback to two kinds of check. Every point is held
//! against the curve equation, which catches a wrong word anywhere in it (the addition
//! formulas are rational maps, so a point off the curve stays off through everything
//! downstream). One point per readback is also recomputed on the host and compared
//! exactly, which is what catches a readback that is on the curve and wrong: the previous
//! pass's points left in a destination, or a buffer that was never written. The position
//! comes from the readback, not from the OS, so a failure replays. A readback of products
//! is held to one more: no product is the identity unless its point is or its scalar is
//! zero, since a buffer the kernel never stored into reads back as the identity, which is
//! on the curve, at every position the spot check does not land on. Products by a secret
//! scalar are recomputed at one position in 1024 more, from the OS ([`sample`]): the
//! contributor cannot redo them, and nobody else can before the file is out.
//!
//! The range check that comes first is `snarkrs_gpu_layout::Reduced`; the error a failure
//! is refused with stays in each backend, which names itself in it.

use ark_ec::short_weierstrass::SWCurveConfig;
use snarkrs_field::raw::{RawField, RawFq, RawFq2};

use crate::glv::GlvField;
use crate::xyzz::Xyzz;

/// Points a secret key scale's readback has a product recomputed for, one in this many.
const SAMPLE: usize = 1024;

/// Which of a readback's `n` products of a secret scale the host recomputes with its own
/// ladder: the two ends, the middle, and one in [`SAMPLE`] more at positions from the OS,
/// which nothing a device does can follow and no secret enters. Sorted, each once.
pub fn sample(n: usize) -> Vec<usize> {
    use ark_ff::UniformRand;
    if n == 0 {
        return Vec::new();
    }
    let mut rng = snarkrs_field::bls12_381::subgroup::os_rng();
    let mut at = vec![0, n / 2, n - 1];
    at.extend((0..n.div_ceil(SAMPLE)).map(|_| u64::rand(&mut rng) as usize % n));
    at.sort_unstable();
    at.dedup();
    at
}

/// Why a readback of a secret scale is refused.
#[derive(Debug)]
pub enum Refused<E> {
    /// It is no set of products at all, which a killed or half-run submission leaves: worth
    /// another run.
    Broken(E),
    /// A product is a point of the curve and not the host's. A device that computes wrong
    /// now and then would pass a second sample, so there is no second run.
    Wrong(E),
}

/// The coordinate field of one of the two groups, with its curve constant.
pub trait CurveField: GlvField {
    /// `b` in `y^2 = x^3 + b`, Montgomery form. Built from arkworks on each call, so a
    /// scan takes it once and passes it down.
    fn b() -> Self;
}

impl CurveField for RawFq {
    fn b() -> Self {
        RawFq::from_fq(&snarkrs_field::g1::Config::COEFF_B)
    }
}

impl CurveField for RawFq2 {
    fn b() -> Self {
        RawFq2::from_fq2(&snarkrs_field::g2::Config::COEFF_B)
    }
}

/// Whether `p` is a point of the curve.
///
/// `ZZ == 0` is the identity whatever the other coordinates hold: the GLV ladder leaves
/// the FFT through Jacobian, and a Jacobian identity's `X` and `Y` come along. Otherwise
/// `ZZZ^2 == ZZ^3`, the representation's invariant, and `Y^2 == X^3 + b ZZ^3`, the curve
/// equation at `x = X/ZZ`, `y = Y/ZZZ` with the denominators cleared. Six multiplications.
pub fn xyzz_on_curve<F: RawField>(p: &Xyzz<F>, b: F) -> bool {
    // ZZZ is not held to 0: CUDA's and wgpu's MSM bucket clears zero ZZ alone.
    if p.is_zero() {
        return true;
    }
    let zz3 = p.zz.sqr().mul(p.zz);
    if p.zzz.sqr() != zz3 {
        return false;
    }
    p.y.sqr() == p.x.sqr().mul(p.x).add(b.mul(zz3))
}

/// Whether a product `k P` read back as the identity although it cannot be: `P` is not
/// the identity and `k`, in any word order, is not zero. In a group of prime order that
/// product is never the identity, so it is a store the kernel did not make.
///
/// No branch on the scalar's words, which may be a secret's: a caller folds the answers
/// of a whole readback with `|` and branches once on the result.
#[inline]
pub fn lost(out_zero: bool, in_zero: bool, scalar: &[u64; 4]) -> bool {
    let nonzero = (scalar[0] | scalar[1] | scalar[2] | scalar[3]) != 0;
    out_zero & !in_zero & nonzero
}

/// Whether two XYZZ representatives are the same point: `X1 ZZ2 == X2 ZZ1` and
/// `Y1 ZZZ2 == Y2 ZZZ1`, or both the identity. No inversion.
pub fn same_point<F: RawField>(a: &Xyzz<F>, b: &Xyzz<F>) -> bool {
    if a.is_zero() || b.is_zero() {
        return a.is_zero() && b.is_zero();
    }
    a.x.mul(b.zz) == b.x.mul(a.zz) && a.y.mul(b.zzz) == b.y.mul(a.zzz)
}

/// The position a spot check recomputes, in `0..n`, from `salt`.
///
/// splitmix64's finaliser over the salt: a chunk index or a dispatch's parameters, so
/// consecutive readbacks probe different positions and the same readback probes the same
/// one on every run and every attempt.
pub fn spot(n: usize, salt: u64) -> usize {
    debug_assert!(n > 0, "a spot check over nothing");
    let mut z = salt.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z % n as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::{AffineRepr, CurveGroup, Fq, Fr, G1Affine, G2Affine};

    fn scaled_g1(k: u64, u: u64) -> Xyzz<RawFq> {
        let p = (G1Affine::generator() * Fr::from(k)).into_affine();
        let u = RawFq::from_fq(&Fq::from(u | 1));
        let zz = u.sqr();
        let zzz = zz.mul(u);
        Xyzz {
            x: RawFq::from_fq(&p.x).mul(zz),
            y: RawFq::from_fq(&p.y).mul(zzz),
            zz,
            zzz,
        }
    }

    fn scaled_g2(k: u64, u: u64) -> Xyzz<RawFq2> {
        let p = (G2Affine::generator() * Fr::from(k)).into_affine();
        let u = RawFq2 {
            c0: RawFq::from_fq(&Fq::from(u | 1)),
            c1: RawFq::ONE,
        };
        let zz = u.sqr();
        let zzz = zz.mul(u);
        Xyzz {
            x: RawFq2::from_fq2(&p.x).mul(zz),
            y: RawFq2::from_fq2(&p.y).mul(zzz),
            zz,
            zzz,
        }
    }

    /// Any representative passes, the identity passes with garbage beside its zero `ZZ`,
    /// and one wrong word in any coordinate fails: the invariant catches `ZZ` and `ZZZ`,
    /// the curve equation `X` and `Y`.
    #[test]
    fn the_curve_check_takes_every_representative_and_refuses_one_wrong_word() {
        let b1 = RawFq::b();
        let b2 = RawFq2::b();
        assert!(xyzz_on_curve(&Xyzz::<RawFq>::ZERO, b1));
        assert!(xyzz_on_curve(
            &Xyzz {
                x: RawFq::ONE,
                y: RawFq::ONE,
                zz: RawFq::ZERO,
                zzz: RawFq::ZERO
            },
            b1
        ));
        for (k, u) in [(1, 1), (7, 3), (11, 0x5eed), (1 << 40, 99)] {
            let p = scaled_g1(k, u);
            assert!(xyzz_on_curve(&p, b1), "G1 [{k}] at u={u}");
            let q = scaled_g2(k, u);
            assert!(xyzz_on_curve(&q, b2), "G2 [{k}] at u={u}");
            let flip = |f: RawFq| RawFq([f.0[0] ^ 1, f.0[1], f.0[2], f.0[3]]);
            assert!(!xyzz_on_curve(&Xyzz { x: flip(p.x), ..p }, b1));
            assert!(!xyzz_on_curve(&Xyzz { y: flip(p.y), ..p }, b1));
            assert!(!xyzz_on_curve(
                &Xyzz {
                    zz: flip(p.zz),
                    ..p
                },
                b1
            ));
            assert!(!xyzz_on_curve(
                &Xyzz {
                    zzz: flip(p.zzz),
                    ..p
                },
                b1
            ));
            let flip2 = |f: RawFq2| RawFq2 {
                c0: flip(f.c0),
                ..f
            };
            assert!(!xyzz_on_curve(&Xyzz { x: flip2(q.x), ..q }, b2));
            assert!(!xyzz_on_curve(
                &Xyzz {
                    zzz: flip2(q.zzz),
                    ..q
                },
                b2
            ));
        }
    }

    /// Only an identity product of a point that is not the identity and a scalar that is
    /// not zero is lost, whichever word of the scalar is set.
    #[test]
    fn an_identity_product_is_lost_only_for_a_point_and_a_nonzero_scalar() {
        for w in 0..4 {
            let mut k = [0u64; 4];
            k[w] = 1 << (17 * w);
            assert!(lost(true, false, &k));
            assert!(!lost(false, false, &k));
            assert!(!lost(true, true, &k));
            assert!(!lost(false, true, &k));
        }
        assert!(lost(true, false, &[u64::MAX; 4]));
        for (out_zero, in_zero) in [(true, false), (true, true), (false, false)] {
            assert!(!lost(out_zero, in_zero, &[0; 4]));
        }
    }

    #[test]
    fn same_point_sees_through_the_representative() {
        let a = scaled_g1(7, 3);
        let b = scaled_g1(7, 1000);
        let c = scaled_g1(8, 3);
        assert!(same_point(&a, &b));
        assert!(!same_point(&a, &c));
        assert!(!same_point(&a, &Xyzz::ZERO));
        assert!(same_point(&Xyzz::<RawFq>::ZERO, &Xyzz::ZERO));
    }

    #[test]
    fn a_spot_is_in_range_and_moves_with_the_salt() {
        assert_eq!(spot(1, 0), 0);
        assert_eq!(spot(1, 12345), 0);
        let picks: std::collections::BTreeSet<usize> = (0..64).map(|s| spot(1 << 18, s)).collect();
        assert!(picks.len() > 60, "{} distinct of 64", picks.len());
        for s in 0..1000u64 {
            assert!(spot(65, s) < 65);
        }
        assert_eq!(spot(65, 7), spot(65, 7));
    }
}
