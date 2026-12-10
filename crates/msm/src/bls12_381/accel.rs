//! The three seams of BLS12-381's ceremony, beside BN254's [`crate::KeyScale`],
//! [`crate::GroupFft`] and [`crate::MsmBackend`].
//!
//! Here rather than in `snarkrs-ceremony` for the reason [`crate::accel`] gives: a backend
//! crate implements them without depending on the ceremony's file readers. They take ark
//! affines, not BN254's raw XYZZ, which the BLS raw layer converts for free, and are cut
//! where a device wants them:
//!
//! - [`BlsKeyScale`]: `P_i *= first * inc^i`, every contribute and beacon.
//! - [`BlsGroupFft`]: one whole block of `G.lagrangeEvaluations`, `prepare phase2` and
//!   `convert`.
//! - [`BlsMsmBackend`]: the multiexp of `ptau verify`, `zkey verify` and setup's large
//!   slots, and [`BlsMsmBackend::mul_sums_g1`], setup's millions of small ones: N terms in,
//!   one sum per slot out, which on BLS12-381 is most of `groth16 setup`.
//!
//! Each says how much work is worth it ([`BlsKeyScale::min_points`],
//! [`BlsGroupFft::min_block`], [`BlsMsmBackend::min_points`]); the ceremony keeps anything
//! shorter on its CPU path, and the defaults (`usize::MAX`) send nothing, which is what the
//! CPU engine wants. Whatever reaches an engine has passed the ceremony's subgroup check
//! (or, for a multiexp, has every scalar below `lambda`), so an engine may use the GLV
//! endomorphism as the CPU's own arithmetic does; the ceremony takes arkworks' literal
//! arithmetic for anything that fails, so every engine writes the bytes the CPU does.

use std::cell::RefCell;

use ark_ec::short_weierstrass::{Affine, Projective};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};

use super::batch::{self, BatchCurve, BatchState};
use super::MsmCurve;
use crate::AccelError;

/// `batchApplyKey`: replace `P_i` by `P_i * (first * inc^i)` in place, affine out.
pub trait BlsKeyScale: Send + Sync {
    fn name(&self) -> &'static str;

    /// The fewest points a call should bring; shorter ones stay on the CPU.
    fn min_points(&self) -> usize {
        usize::MAX
    }

    fn apply_key_g1(&self, points: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError>;
    fn apply_key_g2(&self, points: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError>;

    /// [`Self::apply_key_g1`] when `first` and `inc` are a contribution's private scalars:
    /// every point in the prime-order subgroup. The CPU's constant-time ladders
    /// ([`scale_secret`]) whatever the engine, unless it overrides this with a path that
    /// makes the same promise.
    fn apply_secret_key_g1(
        &self,
        points: &mut [G1Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        scale_secret(points, first, inc);
        Ok(())
    }
    /// [`Self::apply_secret_key_g1`] on G2.
    fn apply_secret_key_g2(
        &self,
        points: &mut [G2Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        scale_secret(points, first, inc);
        Ok(())
    }
}

/// Points per task of [`scale_secret`], which is also the batch its ladders share an
/// inversion across.
const SECRET_TASK: usize = 1024;

/// `P_i *= first * inc^i` in place for secret `first` and `inc`, every point in the
/// prime-order subgroup: [`batch::scale_secret_in`] over the pool. The scalars themselves
/// are ark's products, which end on a conditional subtraction.
pub fn scale_secret<P: BatchCurve>(points: &mut [Affine<P>], first: Fr, inc: Fr) {
    use ark_ff::{Field, Zero};
    use rayon::prelude::*;
    points
        .par_chunks_mut(SECRET_TASK)
        .enumerate()
        .for_each_init(BatchState::default, |st, (k, chunk)| {
            let mut t = first * inc.pow([(k * SECRET_TASK) as u64]);
            let mut scalars: Vec<Fr> = (0..chunk.len())
                .map(|_| {
                    let s = t;
                    t *= inc;
                    s
                })
                .collect();
            batch::scale_secret_in(st, chunk, &scalars);
            scalars.fill(Fr::zero());
        });
}

/// What a device engine's own secret key scale ([`BlsKeyScale::apply_secret_key_g1`]) does
/// on the host, so the engines share it: the scalars, their split and the way back to
/// affine, none of it following a scalar.
pub mod secret {
    use ark_ec::short_weierstrass::Affine;
    use rayon::prelude::*;
    use snarkrs_field::bls12_381::raw::{BlsField, RawFq, RawFr};
    use snarkrs_field::bls12_381::Fr;

    use super::super::batch::secret::{digits, inv_fermat, WIN};
    use super::super::batch::BatchCurve;

    /// Bits a digit of the device ladders, the CPU ladder's: radix 16, every digit odd.
    pub const WINDOW: u32 = WIN;

    /// Digits a part of `P` takes, the last always `+1`.
    pub fn part_digits<P: BatchCurve>() -> usize {
        digits::<P>()
    }

    /// `base^e` for a public `e`: which products run follows `e` alone.
    fn pow_public(base: RawFr, e: u64) -> RawFr {
        let mut r = RawFr::ONE;
        for i in (0..64 - e.leading_zeros()).rev() {
            r = r.sqr();
            if e >> i & 1 == 1 {
                r = r.mul(base);
            }
        }
        r
    }

    /// `first * inc^(start + i)` for `i < n`, in parallel runs, on the raw layer, whose
    /// products end on a masked subtraction where ark's end on a branch. The positions are
    /// public.
    pub fn powers(first: Fr, inc: Fr, start: usize, n: usize) -> Vec<RawFr> {
        const RUN: usize = 1 << 12;
        let (first, inc) = (RawFr::from_fr(&first), RawFr::from_fr(&inc));
        let mut v = vec![RawFr::ZERO; n];
        v.par_chunks_mut(RUN).enumerate().for_each(|(c, run)| {
            let mut t = first.mul(pow_public(inc, (start + c * RUN) as u64));
            for x in run {
                *x = t;
                t = t.mul(inc);
            }
        });
        v
    }

    /// `k`'s parts as a device reads them, little-endian words: [`BatchCurve::split_secret`]
    /// of the standard form, `8 / DIMS` words a part (G1's two halves along lambda, G2's
    /// four base-z digits), the signs [`BatchCurve::PART_NEG`]'s.
    pub fn split_words<P: BatchCurve>(k: &RawFr) -> [u32; 8] {
        let parts = P::split_secret(&k.mul(RawFr([1, 0, 0, 0])).0);
        let per = 8 / P::DIMS;
        let mut w = [0u32; 8];
        for d in 0..P::DIMS {
            for i in 0..per {
                w[per * d + i] = (parts[d] >> (32 * i)) as u32;
            }
        }
        w
    }

    /// Homogeneous `(X : Y : Z)` to affine, `Z = 0` the identity, for results whose
    /// representative followed a secret: one inversion a chunk, `x^(p - 2)` by the fixed
    /// chain, and raw products. Which outputs are the identity is the result's, public.
    pub fn normalize<P: BatchCurve>(v: &[[P::F; 3]]) -> Vec<Affine<P>> {
        v.par_chunks(1024)
            .flat_map_iter(|c| {
                let mut pre = Vec::with_capacity(c.len());
                let mut acc = RawFq::ONE;
                let norm = |p: &[P::F; 3]| {
                    if p[2].is_zero() {
                        RawFq::ONE
                    } else {
                        p[2].norm()
                    }
                };
                for p in c {
                    pre.push(acc);
                    acc = acc.mul(norm(p));
                }
                let mut inv = inv_fermat(acc);
                let mut out = vec![Affine::<P>::identity(); c.len()];
                for ((p, pre), o) in c.iter().zip(&pre).zip(out.iter_mut()).rev() {
                    let z = p[2].inv_from_norm(inv.mul(*pre));
                    inv = inv.mul(norm(p));
                    if !p[2].is_zero() {
                        *o = P::affine(Some([p[0].mul(z), p[1].mul(z)]));
                    }
                }
                out
            })
            .collect()
    }
}

/// `G.lagrangeEvaluations` of one block: `a_j = (1/n) sum_k a_k w^(-jk)` over the group,
/// natural order in and out, `w` snarkjs' primitive `n`-th root (`DomainOf::new`) and `n`
/// a power of two, affine out.
pub trait BlsGroupFft: Send + Sync {
    fn name(&self) -> &'static str;

    /// The smallest block worth sending; shorter ones go to the CPU transform.
    fn min_block(&self) -> usize {
        usize::MAX
    }

    /// The CPU's throughput on a G1 block against this engine's, permille. The ceremony
    /// then gives the CPU a section's smaller blocks beside the engine's larger ones, as
    /// many as finish by the time the engine does. 0, the default, gives it only those
    /// below [`Self::min_block`].
    fn cpu_rate_g1(&self) -> usize {
        0
    }
    /// [`Self::cpu_rate_g1`] on G2.
    fn cpu_rate_g2(&self) -> usize {
        0
    }

    fn lagrange_g1(&self, points: &[G1Affine]) -> Result<Vec<G1Affine>, AccelError>;
    fn lagrange_g2(&self, points: &[G2Affine]) -> Result<Vec<G2Affine>, AccelError>;
}

/// `sum_i bases[i] * scalars[i]` over either group, and setup's slot sums.
pub trait BlsMsmBackend: Send + Sync {
    fn name(&self) -> &'static str;

    /// The fewest bases (or, for [`Self::mul_sums_g1`], terms) a call should bring; the
    /// ceremony keeps shorter ones on its CPU path, where a device's fixed cost per call is
    /// more than the arithmetic.
    fn min_points(&self) -> usize {
        usize::MAX
    }

    fn msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> Result<G1Projective, AccelError>;
    fn msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> Result<G2Projective, AccelError>;

    /// `out[i] = sum_t scalars[t] * points[t]` over `t` in `ends[i - 1]..ends[i]` (from 0
    /// for `i = 0`), affine: `ends` is nondecreasing and ends at `points.len()`, and an
    /// empty range is the identity. The default is the CPU's batched ladders.
    fn mul_sums_g1(
        &self,
        points: &[G1Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G1Affine>, AccelError> {
        cpu_mul_sums("mul_sums_g1", points, scalars, ends)
    }
    fn mul_sums_g2(
        &self,
        points: &[G2Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G2Affine>, AccelError> {
        cpu_mul_sums("mul_sums_g2", points, scalars, ends)
    }

    /// Terms setup gathers before each [`Self::mul_sums_g1`]: 0, the default, leaves its
    /// own task size to decide; a device wants a real number, its per-call round trip.
    fn batch_terms(&self) -> usize {
        0
    }
}

/// One group's call into each seam, so code generic over the group reaches the method of
/// its own.
pub trait BlsAccelGroup: BatchCurve + MsmCurve {
    fn accel_msm(
        msm: &dyn BlsMsmBackend,
        bases: &[Affine<Self>],
        scalars: &[Fr],
    ) -> Result<Projective<Self>, AccelError>;
    fn accel_mul_sums(
        msm: &dyn BlsMsmBackend,
        points: &[Affine<Self>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<Affine<Self>>, AccelError>;
    fn accel_lagrange(
        fft: &dyn BlsGroupFft,
        points: &[Affine<Self>],
    ) -> Result<Vec<Affine<Self>>, AccelError>;
    /// [`BlsGroupFft::cpu_rate_g1`] or `_g2`.
    fn accel_cpu_rate(fft: &dyn BlsGroupFft) -> usize;
    fn accel_apply_key(
        key: &dyn BlsKeyScale,
        points: &mut [Affine<Self>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError>;
    /// [`BlsKeyScale::apply_secret_key_g1`] or `_g2`.
    fn accel_apply_secret_key(
        key: &dyn BlsKeyScale,
        points: &mut [Affine<Self>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError>;
    /// `f` on this thread's ladder state for the group.
    fn with_state<R>(f: impl FnOnce(&mut BatchState<Self::F>) -> R) -> R;
}

thread_local! {
    static STATE_G1: RefCell<BatchState<RawFq>> = RefCell::default();
    static STATE_G2: RefCell<BatchState<RawFq2>> = RefCell::default();
}

impl BlsAccelGroup for g1::Config {
    fn accel_msm(
        msm: &dyn BlsMsmBackend,
        bases: &[G1Affine],
        scalars: &[Fr],
    ) -> Result<G1Projective, AccelError> {
        msm.msm_g1(bases, scalars)
    }
    fn accel_mul_sums(
        msm: &dyn BlsMsmBackend,
        points: &[G1Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G1Affine>, AccelError> {
        msm.mul_sums_g1(points, scalars, ends)
    }
    fn accel_lagrange(
        fft: &dyn BlsGroupFft,
        points: &[G1Affine],
    ) -> Result<Vec<G1Affine>, AccelError> {
        fft.lagrange_g1(points)
    }
    fn accel_cpu_rate(fft: &dyn BlsGroupFft) -> usize {
        fft.cpu_rate_g1()
    }
    fn accel_apply_key(
        key: &dyn BlsKeyScale,
        points: &mut [G1Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        key.apply_key_g1(points, first, inc)
    }
    fn accel_apply_secret_key(
        key: &dyn BlsKeyScale,
        points: &mut [G1Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        key.apply_secret_key_g1(points, first, inc)
    }
    fn with_state<R>(f: impl FnOnce(&mut BatchState<RawFq>) -> R) -> R {
        STATE_G1.with_borrow_mut(f)
    }
}

impl BlsAccelGroup for g2::Config {
    fn accel_msm(
        msm: &dyn BlsMsmBackend,
        bases: &[G2Affine],
        scalars: &[Fr],
    ) -> Result<G2Projective, AccelError> {
        msm.msm_g2(bases, scalars)
    }
    fn accel_mul_sums(
        msm: &dyn BlsMsmBackend,
        points: &[G2Affine],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<G2Affine>, AccelError> {
        msm.mul_sums_g2(points, scalars, ends)
    }
    fn accel_lagrange(
        fft: &dyn BlsGroupFft,
        points: &[G2Affine],
    ) -> Result<Vec<G2Affine>, AccelError> {
        fft.lagrange_g2(points)
    }
    fn accel_cpu_rate(fft: &dyn BlsGroupFft) -> usize {
        fft.cpu_rate_g2()
    }
    fn accel_apply_key(
        key: &dyn BlsKeyScale,
        points: &mut [G2Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        key.apply_key_g2(points, first, inc)
    }
    fn accel_apply_secret_key(
        key: &dyn BlsKeyScale,
        points: &mut [G2Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        key.apply_secret_key_g2(points, first, inc)
    }
    fn with_state<R>(f: impl FnOnce(&mut BatchState<RawFq2>) -> R) -> R {
        STATE_G2.with_borrow_mut(f)
    }
}

/// The CPU's slot sums: [`batch::mul_sums_in`] on this thread's ladder state, ark points in
/// and out, every finite point in the prime-order subgroup.
pub fn cpu_mul_sums<P: BlsAccelGroup>(
    op: &'static str,
    points: &[Affine<P>],
    scalars: &[Fr],
    ends: &[usize],
) -> Result<Vec<Affine<P>>, AccelError> {
    check_terms(op, points.len(), scalars.len(), ends)?;
    let raw: Vec<batch::Pt<P::F>> = points
        .iter()
        .map(|p| (!p.infinity).then(|| P::raw_xy(p)))
        .collect();
    let mut out = vec![None; ends.len()];
    P::with_state(|st| batch::mul_sums_in::<P>(st, &raw, scalars, ends, &mut out));
    Ok(out.into_iter().map(P::affine).collect())
}

/// The shape [`BlsMsmBackend::mul_sums_g1`] takes, for implementations: `Shape` unless
/// there is one scalar a point and `ends` rises to the term count.
pub fn check_terms(
    op: &'static str,
    points: usize,
    scalars: usize,
    ends: &[usize],
) -> Result<(), AccelError> {
    if points != scalars {
        return Err(AccelError::Shape {
            op,
            reason: format!("{points} points but {scalars} scalars"),
        });
    }
    if ends.windows(2).any(|w| w[0] > w[1]) || ends.last().map_or(0, |&e| e) != points {
        return Err(AccelError::Shape {
            op,
            reason: format!("ends must rise to the term count {points}"),
        });
    }
    Ok(())
}
