//! BLS12-381's ceremony engines on the raw BLS layer: batched GLV ladders for the key
//! scaling, the group FFT and setup's small slots, the GLV Pippenger for the multiexps,
//! and the batched subgroup check in front of them.
//!
//! A GLV ladder multiplies by the eigenvalue of the endomorphism, which is the scalar only
//! on the prime-order subgroup, while snarkjs multiplies by double-and-add on whatever point
//! it reads. So the key scale, the transform and the multiexp check their input against
//! the subgroup first ([`snarkrs_msm::bls12_381::subgroup`], about six affine additions
//! a point) and hand a batch that fails to [`crate::ark`]'s literal arithmetic, which is
//! snarkjs' answer on any point. Setup instead refuses a ptau whose Lagrange blocks fail
//! it, and so does a contribution, whose secret must not meet such a point at all
//! (`crate::secret`). On a subgroup point the two agree, and every output is affine,
//! which is canonical, so the bytes are the same either way.
//!
//! The group FFT keeps every point affine between passes: a butterfly `u +- t` shares the
//! one denominator `t.x - u.x` between its sum and difference, and the batch shares one
//! inversion across its butterflies, so the pair costs about `7M + 2S` against two mixed
//! additions' `16M + 4S`; the twiddle products come out of the ladder affine already.
//!
//! [`BlsCeremony`] is the CPU engine behind the three seams of
//! [`snarkrs_msm::bls12_381::accel`]; a device engine implements the same traits. The
//! subgroup checks and the literal fallbacks sit in front of whichever engine runs, in the
//! functions here that take one.

use ark_ec::short_weierstrass::{Affine, Projective};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{FftField, Field, One, PrimeField, Zero};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::{self, affine_add, affine_dbl, BlsCurve, Xyzz, GLV_LAMBDA};
use snarkrs_field::bls12_381::raw::RawFq;
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr, G1Projective};
use snarkrs_field::mont::MontField;
use snarkrs_field::raw::RawField;
use snarkrs_field::Domain;
use snarkrs_msm::accel::{ifft_ladders, pass_ladders};
use snarkrs_msm::bls12_381::accel::cpu_mul_sums;
use snarkrs_msm::bls12_381::batch::{self, BatchCurve, BatchState, Pt};
use snarkrs_msm::bls12_381::{subgroup, BlsAccelGroup, BlsGroupFft, BlsMsmBackend, MsmCurve};
use snarkrs_msm::{AccelError, KeyScale};

use crate::prepare::{PrepareOptions, WRITING};
use crate::progress::{Meter, ProgressSink};
use crate::ptau::{Ptau, S_TAU_G1};
use crate::setup::{PointTerm, SlotRange, MULTIEXP_MIN_TERMS};
use crate::spill::{self, Source, Spill, SpillGroup};
use crate::write::BinFileWriter;
use crate::{CeremonyError, Group};
use std::ops::Range;
use std::path::Path;

/// The CPU engine of BLS12-381, behind all three seams of [`crate::CeremonyCurve`]. Its
/// thresholds are the defaults, so the ceremony never sends it anything and runs this
/// module's own CPU paths instead; the trait methods are those paths for a direct caller.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlsCeremony;

impl BlsCeremony {
    /// The name a report prints for it, the same as BN254's CPU engines.
    pub const NAME: &'static str = "cpu";
}

impl KeyScale<Bls12_381> for BlsCeremony {
    fn name(&self) -> &'static str {
        Self::NAME
    }
    fn apply_key_g1(
        &self,
        points: &mut [Affine<g1::Config>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        scale(points, first, inc);
        Ok(())
    }
    fn apply_key_g2(
        &self,
        points: &mut [Affine<g2::Config>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        scale(points, first, inc);
        Ok(())
    }
}

impl BlsGroupFft for BlsCeremony {
    fn name(&self) -> &'static str {
        Self::NAME
    }
    fn lagrange_g1(
        &self,
        points: &[Affine<g1::Config>],
    ) -> Result<Vec<Affine<g1::Config>>, AccelError> {
        Ok(cpu_transform(points, &|_| ()))
    }
    fn lagrange_g2(
        &self,
        points: &[Affine<g2::Config>],
    ) -> Result<Vec<Affine<g2::Config>>, AccelError> {
        Ok(cpu_transform(points, &|_| ()))
    }
}

impl BlsMsmBackend for BlsCeremony {
    fn name(&self) -> &'static str {
        Self::NAME
    }
    fn msm_g1(
        &self,
        bases: &[Affine<g1::Config>],
        scalars: &[Fr],
    ) -> Result<Projective<g1::Config>, AccelError> {
        Ok(snarkrs_msm::bls12_381::msm_affine_public(bases, scalars))
    }
    fn msm_g2(
        &self,
        bases: &[Affine<g2::Config>],
        scalars: &[Fr],
    ) -> Result<Projective<g2::Config>, AccelError> {
        Ok(snarkrs_msm::bls12_381::msm_affine_public(bases, scalars))
    }
}

/// Points per task of [`apply_key`], which is also the batch the ladder shares its
/// inversions across.
const KEY_TASK: usize = 1024;

/// Most butterflies per task of a group FFT pass, which is also the ladder's batch.
const BUTTERFLIES_PER_TASK: usize = 1024;

/// Largest block [`prepare_section`] transforms side by side with the smaller ones.
const CONCURRENT_MAX: usize = 1 << 20;

/// Fewest butterflies per task while the pass has enough to give each thread four tasks
/// of at least this. Below it a batch pays more for its inversions than the threads gain.
const MIN_PER_TASK: usize = 64;

/// The index of the first point of `points` off the curve or outside the prime-order
/// subgroup, or `None`. Checked in one batch with fresh OS randomness, sound to `2^-64`,
/// on the IFMA fill where the CPU has it ([`snarkrs_msm::bls12_381::subgroup`]).
pub fn first_outside<P: MsmCurve>(points: &[Affine<P>]) -> Option<usize> {
    subgroup::check(points).err().map(|e| e.index())
}

/// `hi[i] - lo[i]` into `out` in affine coordinates, the slice under one inversion: 5M +
/// 1S a pair against a mixed addition and a normalisation. The formulas are the chord and
/// the tangent ark's Jacobian addition computes, neither of which reads the curve's `b`,
/// so the result is ark's on any coordinates: equal `x` is a doubling when the `y` agree
/// and are nonzero, and the identity otherwise.
pub fn differences<P: BlsCurve>(hi: &[Affine<P>], lo: &[Affine<P>], out: &mut [Affine<P>]) {
    assert!(hi.len() == lo.len() && hi.len() == out.len());
    let negated = |p: &Affine<P>| {
        let [x, y] = P::raw_xy(p);
        [x, y.neg()]
    };
    // The pairs that need the inversion, a doubling flagged, and their denominators.
    let mut who = Vec::with_capacity(hi.len());
    let mut den = Vec::with_capacity(hi.len());
    for (i, ((a, b), o)) in hi.iter().zip(lo).zip(out.iter_mut()).enumerate() {
        *o = Affine::identity();
        if b.is_zero() {
            *o = *a;
        } else if a.is_zero() {
            *o = P::affine(Some(negated(b)));
        } else {
            let (p, q) = (P::raw_xy(a), negated(b));
            let d = q[0].sub(p[0]);
            if !d.is_zero() {
                who.push((i, false));
                den.push(d);
            } else if p[1] == q[1] && !p[1].is_zero() {
                who.push((i, true));
                den.push(p[1].double());
            }
        }
    }
    // Public points: a ptau's tauG1 section.
    snarkrs_field::bls12_381::point::batch_invert_vartime(&mut den, &mut Vec::new());
    for (&(i, dbl), &inv) in who.iter().zip(&den) {
        let p = P::raw_xy(&hi[i]);
        out[i] = P::affine(Some(if dbl {
            affine_dbl(p, inv)
        } else {
            affine_add(p, negated(&lo[i]), inv)
        }));
    }
}

fn raw<P: BlsCurve>(p: &Affine<P>) -> Pt<P::F> {
    (!p.is_zero()).then(|| P::raw_xy(p))
}

/// `P_i *= first * inc^i` in place, `batchApplyKey`, on the CPU: [`apply_key_with`] and
/// [`BlsCeremony`].
pub fn apply_key<P: BlsAccelGroup>(points: &mut [Affine<P>], first: Fr, inc: Fr) {
    apply_key_with(&BlsCeremony, points, first, inc).expect("the CPU engine does not fail")
}

/// `P_i *= first * inc^i` in place on `key`, or on [`crate::ark`]'s literal arithmetic
/// when a point is outside the subgroup: [`crate::Group::apply_key`]'s policy, for a
/// caller generic over the curve config rather than the group.
pub fn apply_key_with<P: BlsAccelGroup>(
    key: &dyn KeyScale<Bls12_381>,
    points: &mut [Affine<P>],
    first: Fr,
    inc: Fr,
) -> Result<(), AccelError> {
    if first_outside(points).is_some() {
        crate::ark::apply_key(points, first, inc);
        return Ok(());
    }
    if points.len() < key.min_points() {
        scale(points, first, inc);
        return Ok(());
    }
    P::accel_apply_key(key, points, first, inc)
}

/// The CPU engine's key scale, every point in the subgroup: batched GLV ladders, one `inc`
/// power a task and a running product inside it.
fn scale<P: BatchCurve>(points: &mut [Affine<P>], first: Fr, inc: Fr) {
    points.par_chunks_mut(KEY_TASK).enumerate().for_each_init(
        BatchState::default,
        |st, (k, chunk)| {
            let mut t = first * inc.pow([(k * KEY_TASK) as u64]);
            let scalars: Vec<Fr> = (0..chunk.len())
                .map(|_| {
                    let s = t;
                    t *= inc;
                    s
                })
                .collect();
            batch::scale_in(st, chunk, &scalars);
        },
    );
}

/// `sum_i bases[i] * scalars[i]` on `msm` (the CPU's is the GLV Pippenger), or arkworks'
/// literal one when a base the endomorphism would be applied to is outside the subgroup.
///
/// A scalar below `lambda` splits into itself and a zero half, and the Pippenger drops
/// zero halves, so no endomorphism image enters the sum and it is the literal one on any
/// point. `ptau verify`'s 32-bit scalars are all like that and skip the check, which costs
/// about what the multiexp does.
pub fn msm<P: BlsAccelGroup>(
    op: &'static str,
    msm: &dyn BlsMsmBackend,
    bases: &[Affine<P>],
    scalars: &[Fr],
) -> Result<Projective<P>, AccelError> {
    same_len(op, bases, scalars)?;
    let short = scalars.par_iter().with_min_len(1 << 12).all(below_lambda);
    if short || first_outside(bases).is_none() {
        multiexp(msm, bases, scalars)
    } else {
        crate::ark::msm(op, bases, scalars)
    }
}

/// [`msm`] over bases the caller has itself had checked against the subgroup, in this
/// process and from the bytes it decoded them from: the same sum without asking again.
pub fn msm_in_subgroup<P: BlsAccelGroup>(
    op: &'static str,
    msm: &dyn BlsMsmBackend,
    bases: &[Affine<P>],
    scalars: &[Fr],
) -> Result<Projective<P>, AccelError> {
    same_len(op, bases, scalars)?;
    multiexp(msm, bases, scalars)
}

fn same_len<P: BlsCurve>(
    op: &'static str,
    bases: &[Affine<P>],
    scalars: &[Fr],
) -> Result<(), AccelError> {
    if bases.len() != scalars.len() {
        return Err(AccelError::Shape {
            op,
            reason: format!("{} bases but {} scalars", bases.len(), scalars.len()),
        });
    }
    Ok(())
}

/// `msm` from its [`BlsMsmBackend::min_points`] up, the CPU's GLV Pippenger below.
fn multiexp<P: BlsAccelGroup>(
    msm: &dyn BlsMsmBackend,
    bases: &[Affine<P>],
    scalars: &[Fr],
) -> Result<Projective<P>, AccelError> {
    if bases.len() < msm.min_points() {
        return Ok(snarkrs_msm::bls12_381::msm_affine_public(bases, scalars));
    }
    P::accel_msm(msm, bases, scalars)
}

/// `msm`'s slot sums from its [`BlsMsmBackend::min_points`] terms up, the CPU's ladders
/// below.
fn slot_sums<P: BlsAccelGroup>(
    msm: &dyn BlsMsmBackend,
    points: &[Affine<P>],
    scalars: &[Fr],
    ends: &[usize],
) -> Result<Vec<Affine<P>>, AccelError> {
    if points.len() < msm.min_points() {
        return cpu_mul_sums("mul_sums", points, scalars, ends);
    }
    P::accel_mul_sums(msm, points, scalars, ends)
}

fn below_lambda(k: &Fr) -> bool {
    let l = k.into_bigint().0;
    l[2] == 0 && l[3] == 0 && (u128::from(l[1]) << 64 | u128::from(l[0])) < GLV_LAMBDA
}

// ---------------------------------------------------------------------------
// The group FFT
// ---------------------------------------------------------------------------

/// A pass task's working memory, kept per rayon worker.
struct Work<F: MontField<Norm = RawFq>> {
    batch: BatchState<F>,
    pts: Vec<Pt<F>>,
    ks: Vec<Fr>,
    ends: Vec<usize>,
    prods: Vec<Pt<F>>,
    twiddled: Vec<bool>,
    us: Vec<Pt<F>>,
    ts: Vec<Pt<F>>,
    res: Vec<(Pt<F>, Pt<F>)>,
    den: Vec<F>,
    who: Vec<usize>,
    norm: Vec<RawFq>,
    pre: Vec<RawFq>,
}

impl<F: MontField<Norm = RawFq>> Default for Work<F> {
    fn default() -> Self {
        Work {
            batch: BatchState::default(),
            pts: Vec::new(),
            ks: Vec::new(),
            ends: Vec::new(),
            prods: Vec::new(),
            twiddled: Vec::new(),
            us: Vec::new(),
            ts: Vec::new(),
            res: Vec::new(),
            den: Vec::new(),
            who: Vec::new(),
            norm: Vec::new(),
            pre: Vec::new(),
        }
    }
}

fn bit_reverse<T>(a: &mut [T]) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let log = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log);
        if i < j {
            a.swap(i, j);
        }
    }
}

fn prev_power_of_two(x: usize) -> usize {
    1 << (usize::BITS - 1 - x.leading_zeros())
}

/// In-place inverse FFT over the group: `a_j <- (1/n) sum_k a_k w^(-jk)`, `w_inv` the
/// inverse of the primitive `n`-th root and `size_inv` `1/n`. Every finite point must be in
/// the prime-order subgroup. Decimation in time over a bit-reversed input, the `1/n` riding
/// on the last pass. The passes go in pairs through [`mix_pass4`]; an odd count leaves the
/// first, which multiplies nothing, on its own.
///
/// `a` may hold several blocks of `n`, each transformed on its own in one set of passes
/// over all of them: a pass's groups are at most `n` long and never cross a block, and the
/// passes batch over the whole of `a` however short the blocks, which the out-of-core
/// transform's columns are.
///
/// `done` is told the ladders of each task as it ends, [`ifft_ladders`] of `n` a block.
pub(crate) fn ifft<P: BatchCurve>(
    a: &mut [Pt<P::F>],
    n: usize,
    w_inv: Fr,
    size_inv: Fr,
    done: &(dyn Fn(u64) + Sync),
) {
    if n <= 1 {
        return;
    }
    let bits = n.trailing_zeros() as usize;
    a.par_chunks_mut(n).for_each(bit_reverse);
    // `roots[e]` is the inverse primitive `2^e`-th root.
    let mut roots = vec![Fr::one(); bits + 1];
    roots[bits] = w_inv;
    for e in (1..bits).rev() {
        roots[e] = roots[e + 1].square();
    }
    let pass = |e: usize| move |n: usize| done(pass_ladders(n, e as u32, bits as u32));
    let mut e = 1;
    if bits % 2 == 1 {
        mix_pass::<P>(a, 1, roots[1], (bits == 1).then_some(size_inv), &pass(1));
        e = 2;
    }
    while e < bits {
        let (first, second) = (pass(e), pass(e + 1));
        let both = |n: usize| {
            first(n);
            second(n);
        };
        let scale = (e + 1 == bits).then_some(size_inv);
        mix_pass4::<P>(a, e, roots[e + 1], scale, &both);
        e += 2;
    }
}

/// The passes at `exp` and `exp + 1` as one radix-4 pass, `w` the primitive `2^(exp+1)`-th
/// root of the second. With `h = 2^(exp-1)`, `v = w^j` and `i = w^h`, they take
/// `x0..x3 = a[g+j], a[g+j+h], a[g+j+2h], a[g+j+3h]` to
///
/// ```text
///   A = [v^2] x1,   B = [v] x2 + [v^3] x3,   C = [v i] x2 - [v^3 i] x3
///   x0 + A + B,   x0 - A + C,   x0 + A - B,   x0 - A - C
/// ```
///
/// three ladders for the four products of the two passes, since the two terms of `B` and
/// of `C` share their doublings. On G1, whose 128 doublings are most of a product, that is
/// about a fifth less work; G2 takes [`butterflies4_psi`] instead. A `scale` multiplies
/// all four outputs, `[s] x0` taking a ladder of its own. `done` is told the butterflies of
/// each task as it ends, of one of its two passes.
fn mix_pass4<P: BatchCurve>(
    a: &mut [Pt<P::F>],
    exp: usize,
    w: Fr,
    scale: Option<Fr>,
    done: &(dyn Fn(usize) + Sync),
) {
    let h = 1usize << (exp - 1);
    let fill = a.len() / 4 / (4 * rayon::current_num_threads().max(1));
    let per_task = prev_power_of_two(fill.clamp(MIN_PER_TASK, BUTTERFLIES_PER_TASK / 2));
    let i4 = w.pow([h as u64]);
    #[allow(clippy::type_complexity)]
    let both = |st: &mut Work<P::F>, runs: Vec<([&mut [Pt<P::F>]; 4], usize)>| {
        if P::DIMS == 4 {
            butterflies4_psi::<P>(st, runs, w, i4, scale)
        } else {
            butterflies4::<P>(st, runs, w, i4, scale)
        }
    };
    if h <= per_task {
        let groups_per_task = per_task / h;
        a.par_chunks_mut(4 * h * groups_per_task)
            .for_each_init(Work::default, |st, slab| {
                let n = slab.len() / 2;
                let runs = slab
                    .chunks_mut(4 * h)
                    .map(|g| (quarters(g, h), 0))
                    .collect();
                both(st, runs);
                done(n);
            });
    } else {
        a.par_chunks_mut(4 * h).for_each(|group| {
            let [q0, q1, q2, q3] = quarters(group, h);
            q0.par_chunks_mut(per_task)
                .zip(q1.par_chunks_mut(per_task))
                .zip(q2.par_chunks_mut(per_task))
                .zip(q3.par_chunks_mut(per_task))
                .enumerate()
                .for_each_init(Work::default, |st, (c, (((q0, q1), q2), q3))| {
                    let n = 2 * q0.len();
                    both(st, vec![([q0, q1, q2, q3], c * per_task)]);
                    done(n);
                });
        });
    }
}

fn quarters<T>(g: &mut [T], h: usize) -> [&mut [T]; 4] {
    let (q0, rest) = g.split_at_mut(h);
    let (q1, rest) = rest.split_at_mut(h);
    let (q2, q3) = rest.split_at_mut(h);
    [q0, q1, q2, q3]
}

/// [`mix_pass4`]'s butterflies over every run, `([x0, x1, x2, x3], j of the first)`: every
/// ladder in one batch of sums, then two rounds of shared-inversion `+-`.
#[allow(clippy::type_complexity)]
fn butterflies4<P: BatchCurve>(
    st: &mut Work<P::F>,
    mut runs: Vec<([&mut [Pt<P::F>]; 4], usize)>,
    w: Fr,
    i4: Fr,
    scale: Option<Fr>,
) {
    let s = scale.unwrap_or(Fr::one());
    st.pts.clear();
    st.ks.clear();
    st.ends.clear();
    // Per butterfly, in order: `[s] x0` when scaled, then A, B and C.
    for ([x0, x1, x2, x3], first) in &runs {
        let mut v = w.pow([*first as u64]);
        for k in 0..x0.len() {
            let (v2, v3) = (v * v, v * v * v);
            if scale.is_some() {
                st.pts.push(x0[k]);
                st.ks.push(s);
                st.ends.push(st.pts.len());
            }
            st.pts.push(x1[k]);
            st.ks.push(s * v2);
            st.ends.push(st.pts.len());
            st.pts.extend([x2[k], x3[k]]);
            st.ks.extend([s * v, s * v3]);
            st.ends.push(st.pts.len());
            st.pts.extend([x2[k], x3[k]]);
            st.ks.extend([s * v * i4, -(s * v3 * i4)]);
            st.ends.push(st.pts.len());
            v *= w;
        }
    }
    st.prods.clear();
    st.prods.resize(st.ends.len(), None);
    batch::mul_sums_in::<P>(&mut st.batch, &st.pts, &st.ks, &st.ends, &mut st.prods);

    // x0 +- A, then (x0 + A) +- B and (x0 - A) +- C.
    let per = if scale.is_some() { 4 } else { 3 };
    st.us.clear();
    st.ts.clear();
    let mut o = 0;
    for ([x0, ..], _) in &runs {
        for x in x0.iter() {
            st.us.push(if scale.is_some() { st.prods[o] } else { *x });
            st.ts.push(st.prods[o + per - 3]);
            o += per;
        }
    }
    pm_batch(st);
    let m = st.res.len();
    let first: Vec<(Pt<P::F>, Pt<P::F>)> = std::mem::take(&mut st.res);
    st.us.clear();
    st.ts.clear();
    for (k, (plus, _)) in first.iter().enumerate() {
        st.us.push(*plus);
        st.ts.push(st.prods[k * per + per - 2]);
    }
    for (k, (_, minus)) in first.iter().enumerate() {
        st.us.push(*minus);
        st.ts.push(st.prods[k * per + per - 1]);
    }
    pm_batch(st);
    let mut k = 0;
    for ([x0, x1, x2, x3], _) in runs.iter_mut() {
        for i in 0..x0.len() {
            (x0[i], x2[i]) = st.res[k];
            (x1[i], x3[i]) = st.res[m + k];
            k += 1;
        }
    }
}

/// The BLS parameter's magnitude: `psi` acts on G2's prime-order subgroup as
/// multiplication by `x = -z`.
const Z: u64 = 0xd201_0000_0001_0000;

/// [`butterflies4`] on G2, where the fourth root of unity `i` is an endomorphism: `r =
/// x^4 - x^2 + 1` divides `x^6 + 1`, so `x^3` is a primitive fourth root modulo `r` and
/// `psi^3` multiplies a point by it. With `P = [v] x2` and `Q = [v^3] x3`,
///
/// ```text
///   B = P + Q,   C = [i] (P - Q) = +- psi^3(P - Q)
/// ```
///
/// so a butterfly takes three single ladders, `A`, `P` and `Q`, where the two radix-2
/// passes take four, and `P +- Q` is one more pair on a shared denominator.
#[allow(clippy::type_complexity)]
fn butterflies4_psi<P: BatchCurve>(
    st: &mut Work<P::F>,
    mut runs: Vec<([&mut [Pt<P::F>]; 4], usize)>,
    w: Fr,
    i4: Fr,
    scale: Option<Fr>,
) {
    // Which of the two primitive fourth roots `psi^3` is.
    let x3 = -Fr::from(Z).pow([3]);
    let negate = x3 != i4;
    assert!(x3 == i4 || x3 == -i4, "psi^3 is a fourth root of unity");
    let turn = |p: Pt<P::F>| {
        p.map(|q| {
            let [x, y] = P::endo(P::endo(P::endo(q)));
            [x, if negate { y.neg() } else { y }]
        })
    };
    let s = scale.unwrap_or(Fr::one());
    st.pts.clear();
    st.ks.clear();
    // Per butterfly, in order: `[s] x0` when scaled, then A, P and Q.
    for ([x0, x1, x2, x3], first) in &runs {
        let mut v = w.pow([*first as u64]);
        for k in 0..x0.len() {
            let (v2, v3) = (v * v, v * v * v);
            if scale.is_some() {
                st.pts.push(x0[k]);
                st.ks.push(s);
            }
            st.pts.extend([x1[k], x2[k], x3[k]]);
            st.ks.extend([s * v2, s * v, s * v3]);
            v *= w;
        }
    }
    st.prods.clear();
    st.prods.resize(st.pts.len(), None);
    batch::mul_batch_in::<P>(&mut st.batch, &st.pts, &st.ks, &mut st.prods);

    // x0 +- A and P +- Q, then (x0 + A) +- B and (x0 - A) +- C.
    let per = if scale.is_some() { 4 } else { 3 };
    st.us.clear();
    st.ts.clear();
    let mut o = 0;
    for ([x0, ..], _) in &runs {
        for x in x0.iter() {
            st.us.push(if scale.is_some() { st.prods[o] } else { *x });
            st.ts.push(st.prods[o + per - 3]);
            o += per;
        }
    }
    let m = st.us.len();
    for k in 0..m {
        st.us.push(st.prods[k * per + per - 2]);
        st.ts.push(st.prods[k * per + per - 1]);
    }
    pm_batch(st);
    let first: Vec<(Pt<P::F>, Pt<P::F>)> = std::mem::take(&mut st.res);
    st.us.clear();
    st.ts.clear();
    for k in 0..m {
        st.us.push(first[k].0);
        st.ts.push(first[m + k].0);
    }
    for k in 0..m {
        st.us.push(first[k].1);
        st.ts.push(turn(first[m + k].1));
    }
    pm_batch(st);
    let mut k = 0;
    for ([x0, x1, x2, x3], _) in runs.iter_mut() {
        for i in 0..x0.len() {
            (x0[i], x2[i]) = st.res[k];
            (x1[i], x3[i]) = st.res[m + k];
            k += 1;
        }
    }
}

/// One pass at exponent `exp`, `w` the pass's root: `lo, hi <- lo + w^j hi, lo - w^j hi`
/// for the `j`-th butterfly of every group of `2^exp`, both outputs times `s` when `scale`
/// is `Some(s)`. Tasks are sized in butterflies, not groups, so the first pass (a
/// butterfly a group) and the last (one group) both spread, and `done` is told each one's
/// as it ends.
fn mix_pass<P: BatchCurve>(
    a: &mut [Pt<P::F>],
    exp: u32,
    w: Fr,
    scale: Option<Fr>,
    done: &(dyn Fn(usize) + Sync),
) {
    let per_group = 1usize << exp;
    let half = per_group >> 1;
    let fill = a.len() / 2 / (4 * rayon::current_num_threads().max(1));
    let per_task = prev_power_of_two(fill.clamp(MIN_PER_TASK, BUTTERFLIES_PER_TASK));
    if half <= per_task {
        let groups_per_task = per_task / half;
        a.par_chunks_mut(per_group * groups_per_task)
            .for_each_init(Work::default, |st, slab| {
                let n = slab.len() / 2;
                let runs = slab
                    .chunks_mut(per_group)
                    .map(|group| {
                        let (lo, hi) = group.split_at_mut(half);
                        (lo, hi, 0)
                    })
                    .collect();
                butterflies::<P>(st, runs, w, scale);
                done(n);
            });
    } else {
        a.par_chunks_mut(per_group).for_each(|group| {
            let (lo, hi) = group.split_at_mut(half);
            lo.par_chunks_mut(per_task)
                .zip(hi.par_chunks_mut(per_task))
                .enumerate()
                .for_each_init(Work::default, |st, (c, (lo, hi))| {
                    let n = lo.len();
                    butterflies::<P>(st, vec![(lo, hi, c * per_task)], w, scale);
                    done(n);
                });
        });
    }
}

/// Every butterfly of `runs`, `(lo, hi, j of the first)`: the products in one batch of
/// ladders (each `hi` whose twiddle is not one, and each `lo` when scaled), then the sums
/// and differences with one shared inversion.
#[allow(clippy::type_complexity)]
fn butterflies<P: BatchCurve>(
    st: &mut Work<P::F>,
    mut runs: Vec<(&mut [Pt<P::F>], &mut [Pt<P::F>], usize)>,
    w: Fr,
    scale: Option<Fr>,
) {
    st.pts.clear();
    st.ks.clear();
    st.twiddled.clear();
    for (_, hi, first) in &runs {
        let mut tw = w.pow([*first as u64]);
        if let Some(s) = scale {
            tw *= s;
        }
        for v in hi.iter() {
            let one = tw.is_one();
            st.twiddled.push(!one);
            if !one {
                st.pts.push(*v);
                st.ks.push(tw);
            }
            tw *= w;
        }
    }
    let twiddles = st.pts.len();
    if let Some(s) = scale {
        for (lo, _, _) in &runs {
            st.pts.extend(lo.iter().copied());
            st.ks.extend(std::iter::repeat_n(s, lo.len()));
        }
    }
    st.prods.clear();
    st.prods.resize(st.pts.len(), None);
    batch::mul_batch_in::<P>(&mut st.batch, &st.pts, &st.ks, &mut st.prods);

    st.us.clear();
    st.ts.clear();
    let (mut k, mut j) = (0, 0);
    for (lo, hi, _) in &runs {
        for (u, v) in lo.iter().zip(hi.iter()) {
            st.ts.push(if st.twiddled[j] {
                k += 1;
                st.prods[k - 1]
            } else {
                *v
            });
            st.us.push(if scale.is_some() {
                st.prods[twiddles + j]
            } else {
                *u
            });
            j += 1;
        }
    }

    pm_batch(st);
    let mut j = 0;
    for (lo, hi, _) in runs.iter_mut() {
        for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
            (*u, *v) = st.res[j];
            j += 1;
        }
    }
}

/// `res[i] = (us[i] + ts[i], us[i] - ts[i])` for every `i`, the generic pairs sharing one
/// inversion: the sum and the difference have the one denominator `t.x - u.x`.
fn pm_batch<F: MontField<Norm = RawFq>>(st: &mut Work<F>) {
    st.res.clear();
    st.den.clear();
    st.who.clear();
    for (i, (u, t)) in st.us.iter().zip(&st.ts).enumerate() {
        match (u, t) {
            (Some(u), Some(t)) if u[0] != t[0] => {
                st.den.push(t[0].sub(u[0]));
                st.who.push(i);
                st.res.push((None, None));
            }
            _ => st.res.push(plus_minus_special(*u, *t)),
        }
    }
    let (us, ts, who, res) = (&st.us, &st.ts, &st.who, &mut st.res);
    let mut one = |k: usize, inv: F| {
        let i = who[k];
        let (u, t) = (us[i].unwrap(), ts[i].unwrap());
        let sx = u[0].add(t[0]);
        let l1 = t[1].sub(u[1]).mul(inv);
        let x1 = l1.sqr().sub(sx);
        let y1 = l1.mul(u[0].sub(x1)).sub(u[1]);
        let l2 = t[1].add(u[1]).mul(inv).neg();
        let x2 = l2.sqr().sub(sx);
        let y2 = l2.mul(u[0].sub(x2)).sub(u[1]);
        res[i] = (Some([x1, y1]), Some([x2, y2]));
    };
    batch::invert_pairs(&st.den, &mut st.norm, &mut st.pre, |k, inv, other| {
        one(k, inv);
        if let Some((k2, inv2)) = other {
            one(k2, inv2);
        }
    });
}

/// `(u + t, u - t)` where an input is the identity or the two share an `x`, which the
/// shared denominator cannot take.
fn plus_minus_special<F: MontField<Norm = RawFq>>(u: Pt<F>, t: Pt<F>) -> (Pt<F>, Pt<F>) {
    let neg = |p: Pt<F>| p.map(|[x, y]| [x, y.neg()]);
    match (u, t) {
        (None, t) => (t, neg(t)),
        (u, None) => (u, u),
        (Some(u), Some(t)) => {
            // Same `x`: `t = u` or `t = -u`. No point of either group has `y = 0`.
            let inv = u[1].double().inv_ct();
            let xx = u[0].sqr();
            let l = xx.double().add(xx).mul(inv);
            let x3 = l.sqr().sub(u[0].double());
            let two_u = Some([x3, l.mul(u[0].sub(x3)).sub(u[1])]);
            if u[1] == t[1] {
                (two_u, None)
            } else {
                (None, two_u)
            }
        }
    }
}

/// `G.lagrangeEvaluations` over one block on the CPU: [`lagrange_evaluations_with`] and
/// [`BlsCeremony`].
pub fn lagrange_evaluations<P: BlsAccelGroup>(
    points: &[Affine<P>],
) -> Result<Vec<Affine<P>>, CeremonyError> {
    lagrange_evaluations_with(&BlsCeremony, points)
}

/// `G.lagrangeEvaluations` over one block: the group iFFT of the block, in affine, on
/// `fft` from its [`BlsGroupFft::min_block`] up and the CPU below. A block with a point
/// outside the subgroup goes to [`crate::ark`]'s literal transform instead.
///
/// The two-coset split ffjavascript takes at `bits == TWO_ADICITY + 1` is not needed:
/// BLS12-381's `Fr` has 2-adicity 32, and the largest block a power-28 ceremony prepares is
/// 2^29.
pub fn lagrange_evaluations_with<P: BlsAccelGroup>(
    fft: &dyn BlsGroupFft,
    points: &[Affine<P>],
) -> Result<Vec<Affine<P>>, CeremonyError> {
    let n = points.len();
    if !n.is_power_of_two() {
        return Err(CeremonyError::BadParams(format!(
            "lagrange evaluations need a power-of-two block, got {n} points"
        )));
    }
    let bits = n.trailing_zeros();
    if bits > Fr::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(bits));
    }
    let in_subgroup = first_outside(points).is_none();
    transform(fft, points, in_subgroup, &|_| ())
}

/// [`lagrange_evaluations_with`] with the subgroup verdict on `points` already in hand, and
/// `done` told the ladders behind it, [`ifft_ladders`] in all: as they go on the CPU, and
/// at the end on `fft` or in the literal transform.
fn transform<P: BlsAccelGroup>(
    fft: &dyn BlsGroupFft,
    points: &[Affine<P>],
    in_subgroup: bool,
    done: &(dyn Fn(u64) + Sync),
) -> Result<Vec<Affine<P>>, CeremonyError> {
    if in_subgroup && points.len() < fft.min_block() {
        return Ok(cpu_transform(points, done));
    }
    let out = if in_subgroup {
        P::accel_lagrange(fft, points)?
    } else {
        crate::ark::lagrange_evaluations::<Bls12_381, P>(points)?
    };
    done(ifft_ladders(points.len()));
    Ok(out)
}

/// The CPU's transform of a power-of-two block whose points are all in the subgroup.
fn cpu_transform<P: BatchCurve>(
    points: &[Affine<P>],
    done: &(dyn Fn(u64) + Sync),
) -> Vec<Affine<P>> {
    let mut a: Vec<Pt<P::F>> = points.par_iter().map(raw::<P>).collect();
    cpu_ifft::<P>(&mut a, done);
    a.par_iter().map(|p| P::affine(*p)).collect()
}

/// The CPU's transform in place on a power-of-two block already in [`Pt`], every point in
/// the subgroup.
fn cpu_ifft<P: BatchCurve>(a: &mut [Pt<P::F>], done: &(dyn Fn(u64) + Sync)) {
    let domain = Domain::<Bls12_381>::new(a.len()).expect("a block of at most 2^32");
    let n = a.len();
    ifft::<P>(a, n, domain.group_gen_inv(), domain.size_inv(), done);
}

/// In-place inverse FFT over G1, projective in and out: `zkey export bellman` and `zkey
/// import bellman`'s `H` transforms.
pub fn group_ifft_g1(a: &mut [G1Projective]) -> Result<(), CeremonyError> {
    if a.len() <= 1 {
        return Ok(());
    }
    let affine = crate::setup::to_affine(a);
    let out = lagrange_evaluations::<g1::Config>(&affine)?;
    a.par_iter_mut()
        .zip(out.par_iter())
        .for_each(|(o, p)| *o = (*p).into());
    Ok(())
}

/// `processSection` of `prepare phase2` for one pair of sections: one block per power,
/// ascending, and one extra block for section 2, whose last input is the point at infinity.
///
/// Every block's input is a prefix of the section. The section is checked against the
/// subgroup once, a chunk at a time, the check's fixed cost (a subgroup test per subset
/// sum) not paid again for each of the small blocks, and each block is then decoded from
/// the mapping as it comes, so the resident set is the block being transformed rather than
/// the whole section beside it.
///
/// The blocks below `fft`'s [`BlsGroupFft::min_block`] are the CPU's, side by side up to
/// `CONCURRENT_MAX`; the rest go to `fft` one at a time. A block too big for `spill`'s
/// limit goes through a scratch file ([`crate::spill`]) after them, unless a point is
/// outside the subgroup: the literal transform that takes those has no out-of-core form.
pub fn prepare_section<G>(
    src: &Ptau<Bls12_381>,
    out: &mut BinFileWriter,
    from: u32,
    to: u32,
    fft: &dyn BlsGroupFft,
    spill: &Spill,
) -> Result<(), CeremonyError>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    prepare_section_with::<G>(src, out, from, to, fft, &PrepareOptions::spilling(spill))
}

/// [`prepare_section`] under all of `options`, its progress told as each block goes.
fn prepare_section_with<G>(
    src: &Ptau<Bls12_381>,
    out: &mut BinFileWriter,
    from: u32,
    to: u32,
    fft: &dyn BlsGroupFft,
    options: &PrepareOptions,
) -> Result<(), CeremonyError>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    let spill = &options.spill.beside(out.disk_path());
    let power = src.header().power;
    let top = if from == S_TAU_G1 { power + 1 } else { power };
    if top > Fr::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(top));
    }
    let have = if top > power {
        (1usize << top) - 1
    } else {
        1 << top
    };
    let in_subgroup = section_in_subgroup::<G>(src, from, have)?;
    let blocks = Blocks::<G> {
        src,
        from,
        have,
        in_subgroup,
        sink: &options.progress,
        group: std::marker::PhantomData,
    };
    let limit = spill.policy.limit().filter(|_| in_subgroup);
    let fits = |p: usize| p < 2 || limit.is_none_or(|l| in_ram_bytes::<G>(1 << p) <= l);
    let last = (0..=top)
        .take_while(|&p| fits(p as usize))
        .last()
        .unwrap_or(0);
    out.start_section(to)?;
    in_ram_blocks(&blocks, out, last as usize, fft, &fits)?;
    for p in last + 1..=top {
        let budget = limit.expect("a block past the gate means a limit");
        blocks.spill(out, p as usize, fft, budget, spill.dir())?;
    }
    out.end_section()
}

/// `prepare phase2`'s four pairs of sections, in the file's order: `(from, to)` of tau in
/// G1, tau in G2, alpha tau and beta tau.
///
/// On the CPU engine, and on a device without a rate ([`BlsGroupFft::cpu_rate_g1`]), a
/// section after another through [`prepare_section`]. With a rate the device and the pool
/// are two sides of one queue over every block of the four (`Queue`): each starts on the
/// group it is better at by the two rates and neither waits for the other's section to
/// end. The blocks are held until all are done and written in the file's order, so this
/// takes the four sections' points in RAM at once; a file whose sections would not fit
/// `spill`'s limit that way, or with a point outside the subgroup, goes a section after
/// another as before.
pub fn prepare_sections(
    src: &Ptau<Bls12_381>,
    out: &mut BinFileWriter,
    pairs: [(u32, u32); 4],
    fft: &dyn BlsGroupFft,
    spill: &Spill,
) -> Result<(), CeremonyError> {
    prepare_sections_with(src, out, pairs, fft, &PrepareOptions::spilling(spill))
}

/// [`prepare_sections`] under all of `options`, its progress told as each block goes.
pub(crate) fn prepare_sections_with(
    src: &Ptau<Bls12_381>,
    out: &mut BinFileWriter,
    pairs: [(u32, u32); 4],
    fft: &dyn BlsGroupFft,
    options: &PrepareOptions,
) -> Result<(), CeremonyError> {
    let (spill, sink) = (options.spill.beside(out.disk_path()), &options.progress);
    let [tau1, tau2, alpha, beta] = pairs;
    if crate::threads::AVAILABLE && fft.cpu_rate_g1() != 0 && fft.cpu_rate_g2() != 0 {
        let power = src.header().power;
        if power < Fr::TWO_ADICITY && spill.policy.limit().is_none_or(|l| held_bytes(power) <= l) {
            let lanes = (
                Lane::<crate::G1>::open(src, tau1, sink)?,
                Lane::<crate::G2>::open(src, tau2, sink)?,
                Lane::<crate::G1>::open(src, alpha, sink)?,
                Lane::<crate::G1>::open(src, beta, sink)?,
            );
            let all: [&dyn Section; 4] = [&lanes.0, &lanes.1, &lanes.2, &lanes.3];
            if all.iter().all(|s| s.in_subgroup()) {
                together(&all, fft)?;
                sink.phase(WRITING, None);
                return all.iter().try_for_each(|s| s.write(out));
            }
        }
    }
    prepare_section_with::<crate::G1>(src, out, tau1.0, tau1.1, fft, options)?;
    prepare_section_with::<crate::G2>(src, out, tau2.0, tau2.1, fft, options)?;
    prepare_section_with::<crate::G1>(src, out, alpha.0, alpha.1, fft, options)?;
    prepare_section_with::<crate::G1>(src, out, beta.0, beta.1, fft, options)
}

/// Bytes [`prepare_sections`] holds at `power` with the blocks side by side: every block
/// of the four sections transformed, in affine, and the ones in flight, for which it
/// counts twelve times the points of tau's top block in G1 (a device's block is its
/// input, the two buffers of its passes, the points read back in XYZZ and the affine ones,
/// and the next block is there beside it) and four of G2's (the pool's, in [`Pt`] and
/// affine).
fn held_bytes(power: u32) -> u64 {
    let g1 = size_of::<Affine<g1::Config>>() as u64;
    let g2 = size_of::<Affine<g2::Config>>() as u64;
    // The blocks of a section are twice its top one, less a point.
    let done = ((2 * g1) << (power + 1)) + ((2 * g2) << power) + 2 * ((2 * g1) << power);
    done + ((12 * g1) << (power + 1)) + ((4 * g2) << power)
}

/// Threads of the device's side of [`together`] that each keep a block on the engine, so
/// it has one's passes to run while the other decodes its input or normalises its output.
const DEVICE_TAKERS: usize = 2;

/// Threads of the pool's side of [`together`] that each take a block: the passes of two
/// more fill the threads one leaves idle at its pass barriers.
const POOL_TAKERS: usize = 3;

/// One section of [`prepare_sections`] with its blocks side by side, either group's.
trait Section: Sync {
    fn g2(&self) -> bool;
    /// The largest block, `2^top` points.
    fn top(&self) -> usize;
    fn in_subgroup(&self) -> bool;
    /// Block `p` transformed on `fft` and kept: on the pool's threads, or with `host`,
    /// the device's side, with its input decoded on those and none of the pool's taken.
    fn run(
        &self,
        fft: &dyn BlsGroupFft,
        p: usize,
        host: Option<&rayon::ThreadPool>,
    ) -> Result<(), CeremonyError>;
    /// The section, every block in ascending order.
    fn write(&self, out: &mut BinFileWriter) -> Result<(), CeremonyError>;
}

/// A section's blocks and each one's transform once it is done.
struct Lane<'a, G: Group<Bls12_381>> {
    blocks: Blocks<'a, G>,
    to: u32,
    #[allow(clippy::type_complexity)]
    done: Vec<std::sync::OnceLock<Vec<Affine<G::Config>>>>,
}

impl<'a, G> Lane<'a, G>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    fn open(
        src: &'a Ptau<Bls12_381>,
        (from, to): (u32, u32),
        sink: &'a ProgressSink,
    ) -> Result<Self, CeremonyError> {
        let power = src.header().power;
        let top = if from == S_TAU_G1 { power + 1 } else { power };
        let have = if top > power {
            (1usize << top) - 1
        } else {
            1 << top
        };
        Ok(Lane {
            blocks: Blocks {
                src,
                from,
                have,
                in_subgroup: section_in_subgroup::<G>(src, from, have)?,
                sink,
                group: std::marker::PhantomData,
            },
            to,
            done: (0..=top).map(|_| std::sync::OnceLock::new()).collect(),
        })
    }
}

impl<G> Section for Lane<'_, G>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    fn g2(&self) -> bool {
        <G::Config as BatchCurve>::DIMS == 4
    }

    fn top(&self) -> usize {
        self.done.len() - 1
    }

    fn in_subgroup(&self) -> bool {
        self.blocks.in_subgroup
    }

    fn run(
        &self,
        fft: &dyn BlsGroupFft,
        p: usize,
        host: Option<&rayon::ThreadPool>,
    ) -> Result<(), CeremonyError> {
        let block = match host {
            Some(host) => {
                let input = host.install(|| self.blocks.input(p))?;
                let meter = self.blocks.meter();
                transform::<G::Config>(fft, &input, self.blocks.in_subgroup, &|n| meter.add(n))?
            }
            None => self.blocks.transform(fft, p)?,
        };
        assert!(self.done[p].set(block).is_ok(), "a block is taken once");
        Ok(())
    }

    fn write(&self, out: &mut BinFileWriter) -> Result<(), CeremonyError> {
        out.start_section(self.to)?;
        for block in &self.done {
            G::write_slice(out, block.get().expect("every block was taken"))?;
        }
        out.end_section()
    }
}

/// The blocks of [`prepare_sections`] nobody has taken: section `i`'s are
/// `2^left[i].start .. 2^left[i].end`, the pool taking from the front and the device from
/// the back.
///
/// A side takes the blocks of its own group first, the pool's being the one where its rate
/// against the device is the higher, the pool the smallest there is and the device the
/// largest. Out of those, it takes one of the other group's only if it would be done with
/// it before the other side is with all that is left there by the rates, so that the last
/// blocks are not held by the slower side while the faster one idles.
struct Queue {
    left: Vec<Range<usize>>,
    g2: Vec<bool>,
    /// Whether the pool's own group is G2.
    pool_g2: bool,
    /// The pool's throughput against the device's on G1 and on G2, permille.
    rate: [usize; 2],
    /// The smallest block the device takes, as a power.
    min: usize,
}

impl Queue {
    fn new(sections: &[&dyn Section], fft: &dyn BlsGroupFft) -> Self {
        let rate = [fft.cpu_rate_g1(), fft.cpu_rate_g2()];
        Queue {
            left: sections.iter().map(|s| 0..s.top() + 1).collect(),
            g2: sections.iter().map(|s| s.g2()).collect(),
            pool_g2: rate[1] >= rate[0],
            rate,
            min: (fft.min_block().max(1) - 1)
                .checked_ilog2()
                .map_or(0, |b| b as usize + 1),
        }
    }

    /// Butterflies of a block of `2^p`.
    fn cost(p: usize) -> u128 {
        (p.max(1) as u128) << p
    }

    /// The butterflies nobody has taken in the sections of one group.
    fn unclaimed(&self, g2: bool) -> u128 {
        (self.left.iter().zip(&self.g2))
            .filter(|(_, &g)| g == g2)
            .flat_map(|(r, _)| r.clone().map(Self::cost))
            .sum()
    }

    /// The pool's next block, as (section, power).
    fn pool(&mut self) -> Option<(usize, usize)> {
        let pick = |q: &Self, g2: bool| {
            (0..q.left.len())
                .filter(|&i| q.g2[i] == g2 && !q.left[i].is_empty())
                .min_by_key(|&i| q.left[i].start)
        };
        let i = pick(self, self.pool_g2).or_else(|| {
            let other = !self.pool_g2;
            let i = pick(self, other)?;
            let p = self.left[i].start;
            // The pool's time for it against the device's for all of them, in the
            // device's units; a block under the device's crossover is the pool's anyway.
            let mine = Self::cost(p) * 1000 / self.rate[usize::from(other)].max(1) as u128;
            (p < self.min || mine < self.unclaimed(other)).then_some(i)
        })?;
        let p = self.left[i].start;
        self.left[i].start += 1;
        Some((i, p))
    }

    /// The device's next block, as (section, power).
    fn device(&mut self) -> Option<(usize, usize)> {
        let min = self.min;
        let pick = |q: &Self, g2: bool| {
            (0..q.left.len())
                .filter(|&i| q.g2[i] == g2 && q.left[i].end > q.left[i].start.max(min))
                // The largest, the earlier section on a tie.
                .max_by_key(|&i| (q.left[i].end, std::cmp::Reverse(i)))
        };
        let i = pick(self, !self.pool_g2).or_else(|| {
            let i = pick(self, self.pool_g2)?;
            let p = self.left[i].end - 1;
            let pools = self.unclaimed(self.pool_g2) * 1000
                / self.rate[usize::from(self.pool_g2)].max(1) as u128;
            (Self::cost(p) < pools).then_some(i)
        })?;
        self.left[i].end -= 1;
        Some((i, self.left[i].end))
    }
}

/// Every block of `sections` transformed, the device's and the pool's side by side off one
/// [`Queue`]. A side that finds nothing to take while the other still has blocks in flight
/// leaves: what is left is then the other's.
fn together(sections: &[&dyn Section], fft: &dyn BlsGroupFft) -> Result<(), CeremonyError> {
    let queue = std::sync::Mutex::new(Queue::new(sections, fft));
    let failed = FirstError::new();
    let stop = std::sync::atomic::AtomicBool::new(false);
    // The device's side decodes its blocks on threads of its own: the pool's are the
    // takers' transforms, which keep one another in work, so a decode queued behind them
    // waited for seconds with the device idle.
    let host = rayon::ThreadPoolBuilder::new()
        .num_threads(2 * DEVICE_TAKERS)
        .thread_name(|i| format!("ceremony-device-{i}"))
        .build()
        .map_err(|e| CeremonyError::Io(std::io::Error::other(e)))?;
    let side = |device: bool| {
        let engine: &dyn BlsGroupFft = if device { fft } else { &BlsCeremony };
        let host = device.then_some(&host);
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            let got = {
                let mut q = queue.lock().expect("no panic");
                if device {
                    q.device()
                } else {
                    q.pool()
                }
            };
            let Some((i, p)) = got else { break };
            if let Err(e) = sections[i].run(engine, p, host) {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                failed.fail(i, e);
            }
        }
    };
    // The device's side is no thread of the pool: one waiting on the engine would take a
    // pool taker meanwhile and keep the device's block until the pool's are all done.
    std::thread::scope(|scope| {
        let devices: Vec<_> = (0..DEVICE_TAKERS)
            .map(|_| scope.spawn(|| side(true)))
            .collect();
        (0..POOL_TAKERS).into_par_iter().for_each(|_| side(false));
        for device in devices {
            if let Err(panic) = device.join() {
                std::panic::resume_unwind(panic);
            }
        }
    });
    failed.take()?;
    // What a side declined for the other and the other had left by then.
    let rest: Vec<(usize, usize)> = {
        let q = queue.lock().expect("no panic");
        (0..sections.len())
            .flat_map(|i| q.left[i].clone().map(move |p| (i, p)))
            .collect()
    };
    for (i, p) in rest {
        sections[i].run(&BlsCeremony, p, None)?;
    }
    Ok(())
}

/// Bytes the in-RAM path holds for a block of `points`: the block in [`Pt`], and the
/// affine chunk [`Blocks::write_cpu`] converts through.
fn in_ram_bytes<G>(points: usize) -> u64
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    let pt = size_of::<Pt<<G::Config as BlsCurve>::F>>();
    let chunk = points.min(SECTION_CHUNK);
    (points * pt + chunk * (size_of::<Affine<G::Config>>() + G::SG)) as u64
}

/// [`prepare_section`]'s blocks `0..=last`, the ones the gate keeps in RAM.
fn in_ram_blocks<G>(
    blocks: &Blocks<'_, G>,
    out: &mut BinFileWriter,
    last: usize,
    fft: &dyn BlsGroupFft,
    fits: &(dyn Fn(usize) -> bool + Sync),
) -> Result<(), CeremonyError>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    let last = last as u32;
    let split = cpu_blocks(
        last as usize,
        fft.min_block(),
        G::Config::accel_cpu_rate(fft),
    );
    // The CPU's blocks up to CONCURRENT_MAX run side by side, so the passes of the small
    // ones fill the threads a large one leaves idle at its pass barriers; the larger ones
    // have threads enough alone and go one at a time, keeping the resident set near the top
    // block's. The engine's run beside them, one at a time. Side by side they are resident
    // together, about twice the largest, so that has to fit too.
    let together = split
        .min(CONCURRENT_MAX.trailing_zeros() as usize + 1)
        .min((0..=last as usize).take_while(|&p| fits(p + 1)).count());
    let cpu = &BlsCeremony;
    let host = || -> Result<Vec<Vec<Affine<G::Config>>>, CeremonyError> {
        (0..together)
            .into_par_iter()
            .map(|p| blocks.transform(cpu, p))
            .collect()
    };
    if split > last as usize {
        // The CPU's alone: the concurrent ones, then each larger block as it comes, so the
        // resident set stays near the top block's.
        for block in host()? {
            G::write_slice(out, &block)?;
        }
        for p in together..=last as usize {
            blocks.write_cpu(out, p)?;
        }
        return Ok(());
    }
    // The engine's blocks, one at a time, beside the CPU's; both held until the CPU's are
    // written, which with a device's share is the top two or three blocks.
    let (small, device) = rayon::join(
        || -> Result<Vec<Vec<Affine<G::Config>>>, CeremonyError> {
            let mut out = host()?;
            for p in together..split {
                out.push(blocks.transform(cpu, p)?);
            }
            Ok(out)
        },
        || -> Result<Vec<Vec<Affine<G::Config>>>, CeremonyError> {
            (split..=last as usize)
                .map(|p| blocks.transform(fft, p))
                .collect()
        },
    );
    for block in small?.into_iter().chain(device?) {
        G::write_slice(out, &block)?;
    }
    Ok(())
}

/// Points per chunk of [`section_in_subgroup`] and of [`Blocks::write_cpu`]'s output.
const SECTION_CHUNK: usize = 1 << 16;

/// Whether the first `have` points of section `from` are all in the prime-order subgroup,
/// checked a chunk at a time so the section is never decoded whole.
fn section_in_subgroup<G>(
    src: &Ptau<Bls12_381>,
    from: u32,
    have: usize,
) -> Result<bool, CeremonyError>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    let chunk = SECTION_CHUNK * 16;
    for start in (0..have).step_by(chunk) {
        let points = src.points::<G>(from, start, chunk.min(have - start))?;
        if first_outside(&points).is_some() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A section's blocks, each decoded from the mapping when it is wanted: block `p` is the
/// first `2^p` points, the one past `have` the point at infinity.
struct Blocks<'a, G: Group<Bls12_381>> {
    src: &'a Ptau<Bls12_381>,
    from: u32,
    have: usize,
    in_subgroup: bool,
    sink: &'a ProgressSink,
    group: std::marker::PhantomData<G>,
}

impl<G> Blocks<'_, G>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    fn meter(&self) -> Meter<'_> {
        Meter {
            sink: self.sink,
            g2: <G::Config as BatchCurve>::DIMS == 4,
        }
    }

    /// Block `p` in affine.
    fn input(&self, p: usize) -> Result<Vec<Affine<G::Config>>, CeremonyError> {
        let n = 1usize << p;
        let mut points = self.src.points::<G>(self.from, 0, n.min(self.have))?;
        points.resize(n, Affine::identity());
        Ok(points)
    }

    /// Block `p` straight into [`Pt`], without the affine copy.
    fn work(&self, p: usize) -> Result<Vec<Pt<<G::Config as BlsCurve>::F>>, CeremonyError> {
        let n = 1usize << p;
        let have = n.min(self.have);
        let bytes = self.src.section_elements(self.from, G::SG, 0, have)?;
        let mut a = vec![None; n];
        a[..have]
            .par_chunks_mut(SECTION_CHUNK / 16)
            .zip(bytes.par_chunks(SECTION_CHUNK / 16 * G::SG))
            .try_for_each(|(out, bytes)| -> Result<(), CeremonyError> {
                for (o, b) in out.iter_mut().zip(bytes.chunks_exact(G::SG)) {
                    *o = raw::<G::Config>(&G::decode_lem(b)?);
                }
                Ok(())
            })?;
        Ok(a)
    }

    /// Block `p` transformed on `fft`, as [`transform`] would from its input.
    fn transform(
        &self,
        fft: &dyn BlsGroupFft,
        p: usize,
    ) -> Result<Vec<Affine<G::Config>>, CeremonyError> {
        let meter = self.meter();
        let done = |n| meter.add(n);
        if self.in_subgroup && (1usize << p) < fft.min_block() {
            let mut a = self.work(p)?;
            cpu_ifft::<G::Config>(&mut a, &done);
            return Ok(a.par_iter().map(|p| G::Config::affine(*p)).collect());
        }
        transform::<G::Config>(fft, &self.input(p)?, self.in_subgroup, &done)
    }

    /// Block `p` through [`spill::ifft`], sub-transforms on `fft` from its crossover up,
    /// with `budget` bytes of RAM and its scratch in `dir`.
    fn spill(
        &self,
        out: &mut BinFileWriter,
        p: usize,
        fft: &dyn BlsGroupFft,
        budget: u64,
        dir: &Path,
    ) -> Result<(), CeremonyError> {
        let n = 1usize << p;
        let bytes = self
            .src
            .section_elements(self.from, G::SG, 0, n.min(self.have))?;
        spill::announce(self.sink, self.from, p, in_ram_bytes::<G>(n), budget, dir);
        let g = BlsSpill::<G> {
            fft,
            meter: self.meter(),
            group: std::marker::PhantomData,
        };
        out.write_region((n * G::SG) as u64, |region| {
            spill::ifft(&g, n, &Source::Mapped(bytes), region, 0, budget, dir)
        })
    }

    /// Block `p` transformed on the CPU and written, converted to affine a chunk at a
    /// time.
    fn write_cpu(&self, out: &mut BinFileWriter, p: usize) -> Result<(), CeremonyError> {
        if !self.in_subgroup {
            return G::write_slice(out, &self.transform(&BlsCeremony, p)?);
        }
        let mut a = self.work(p)?;
        let meter = self.meter();
        cpu_ifft::<G::Config>(&mut a, &|n| meter.add(n));
        for chunk in a.chunks(SECTION_CHUNK) {
            let block: Vec<_> = chunk.par_iter().map(|p| G::Config::affine(*p)).collect();
            G::write_slice(out, &block)?;
        }
        Ok(())
    }
}

/// [`spill::SpillGroup`] for BLS12-381's groups: the sub-transforms on `fft` from its
/// crossover up, on the CPU side by side below it. Every point is in the subgroup, which
/// the gate made sure of.
struct BlsSpill<'a, G> {
    fft: &'a dyn BlsGroupFft,
    meter: Meter<'a>,
    group: std::marker::PhantomData<G>,
}

impl<G> SpillGroup for BlsSpill<'_, G>
where
    G: Group<Bls12_381>,
    G::Config: BlsAccelGroup,
{
    type W = Pt<<G::Config as BlsCurve>::F>;
    type F = Fr;
    const SG: usize = G::SG;

    fn decode(&self, b: &[u8]) -> Result<Self::W, CeremonyError> {
        Ok(raw::<G::Config>(&G::decode_lem(b)?))
    }

    fn encode(&self, ws: &[Self::W], out: &mut [u8]) {
        for (p, o) in ws.iter().zip(out.chunks_exact_mut(G::SG)) {
            G::encode_lem(&G::Config::affine(*p), o);
        }
    }

    fn meter(&self) -> Meter<'_> {
        self.meter
    }

    fn ifft_each(
        &self,
        a: &mut [Self::W],
        n: usize,
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), CeremonyError> {
        if n >= self.fft.min_block() {
            for b in a.chunks_mut(n) {
                let points: Vec<_> = b.par_iter().map(|p| G::Config::affine(*p)).collect();
                let out = G::Config::accel_lagrange(self.fft, &points)?;
                b.par_iter_mut()
                    .zip(out.par_iter())
                    .for_each(|(o, p)| *o = raw::<G::Config>(p));
                done(ifft_ladders(n));
            }
            return Ok(());
        }
        let domain = Domain::<Bls12_381>::new(n).expect("a block of at most 2^32");
        ifft::<G::Config>(a, n, domain.group_gen_inv(), domain.size_inv(), done);
        Ok(())
    }

    fn root_inv(&self, n: usize) -> Fr {
        Domain::<Bls12_381>::new(n)
            .expect("a block of at most 2^32")
            .group_gen_inv()
    }

    fn scale_powers(&self, ws: &mut [Self::W], base: Fr, first: u64) {
        ws.par_chunks_mut(KEY_TASK).enumerate().for_each_init(
            BatchState::default,
            |st, (c, chunk)| {
                let mut t = base.pow([first + (c * KEY_TASK) as u64]);
                let ks: Vec<Fr> = (0..chunk.len())
                    .map(|_| {
                        let k = t;
                        t *= base;
                        k
                    })
                    .collect();
                let input = chunk.to_vec();
                batch::mul_batch_in::<G::Config>(st, &input, &ks, chunk);
            },
        );
    }
}

/// How many of a section's blocks, `2^0 .. 2^last`, the CPU transforms: every one below
/// `min_block`, and then, with the CPU `rate` permille of the engine's throughput, the
/// smallest ones until the two would finish together (a block of `2^p` costs `p 2^p`).
fn cpu_blocks(last: usize, min_block: usize, rate: usize) -> usize {
    let below = (min_block.max(1) - 1)
        .checked_ilog2()
        .map_or(0, |b| b as usize + 1)
        .min(last + 1);
    if rate == 0 || below > last {
        return below;
    }
    let cost = |p: usize| (p.max(1) as u128) << p;
    let total: u128 = (0..=last).map(cost).sum();
    let mut best = (below, u128::MAX);
    let mut cpu: u128 = (0..below).map(cost).sum();
    for k in below..=last {
        // The CPU's time in the engine's units, against the engine's own.
        let t = (cpu * 1000 / rate as u128).max(total - cpu);
        if t < best.1 {
            best = (k, t);
        }
        cpu += cost(k);
    }
    best.0
}

// ---------------------------------------------------------------------------
// groth16 setup
// ---------------------------------------------------------------------------

/// Most terms per rayon task in [`compose`], counting a slot that goes to the multiexp as
/// none.
const TERMS_PER_TASK: usize = 4096;

/// Tasks a thread that [`compose`] cuts a section into while they are no shorter than
/// [`TERMS_PER_TASK_MIN`] terms: a section of three tasks leaves nine threads of twelve
/// idle. A task's ladders share its inversions, about 2 ms of a thread a task of G1 on the
/// M2 Max whatever its length, which is a fifth of a task of 512 terms.
const TASKS_PER_THREAD: usize = 4;
const TERMS_PER_TASK_MIN: usize = 512;

/// A slot of this many terms or more, no fewer than [`MULTIEXP_MIN_TERMS`], is composed
/// before the tasks, its multiexp the whole pool's: in a task it is one thread's while the
/// others have ladders to run, and the slots after it in the task wait behind it.
const TERMS_FIRST: usize = TERMS_PER_TASK;

/// Most terms under one ladder in [`compose`]; a larger slot is several sums, since a
/// step of the batch takes as many inversion rounds as its busiest sum has digits there.
const TERMS_PER_SUM: usize = 16;

/// One output point per slot of `groth16 setup`, each the sum of its terms: a coefficient
/// of 1 or -1 an addition, a slot of `MULTIEXP_MIN_TERMS` or more one multiexp on `msm`,
/// and the rest [`BlsMsmBackend::mul_sums_g1`] on it, at most `TERMS_PER_SUM` terms a sum (the
/// CPU's batched ladders share a sum's doublings). An error is the one of the lowest
/// failing slot. The bases must be in the prime-order subgroup, which setup checks of the
/// whole Lagrange blocks when it opens them.
///
/// The CPU gathers, ladders and sums a task of at most about `TERMS_PER_TASK` terms in one
/// go on each thread. An engine with a [`BlsMsmBackend::batch_terms`] gets the tasks' terms together,
/// that many or more a call: the tasks of a batch are gathered side by side, the batch goes
/// out as one call, and its sums come back to the tasks.
///
/// Where the CPU's ladders share a base's table ([`batch::mul_sums_of_shares`]) and no
/// engine asks for the terms, the slots go to `compose_named` instead. `base` must then
/// give one point for a tag and an index, whatever the term's coefficient.
pub fn compose<P, B, S>(
    slots: SlotRange<'_>,
    base: B,
    scalar: S,
    msm: &dyn BlsMsmBackend,
) -> Result<Vec<Affine<P>>, CeremonyError>
where
    P: BlsAccelGroup,
    B: Fn(&PointTerm) -> Result<Affine<P>, CeremonyError> + Sync,
    S: Fn(&PointTerm) -> Result<Fr, CeremonyError> + Sync,
{
    if msm.batch_terms() == 0 && msm.min_points() == usize::MAX && batch::mul_sums_of_shares() {
        return compose_named(slots, base, scalar, msm);
    }
    compose_tasks(slots, base, scalar, msm)
}

/// Slots per rayon task in [`compose_named`], and the G1 terms a task stops at before
/// that: a task's tables are 2 KiB a base at the narrowest window, and a G2 base's four
/// times that, so G2 stops at a quarter of the terms.
const NAMED_SLOTS_PER_TASK: usize = 1024;
const NAMED_TERMS_PER_TASK: usize = 16384;

/// Slots of a task of [`compose_named`] that may be cut into several sums.
const NAMED_LONGEST: usize = 256;

/// The operations a sum of a task may run to, given its slots' (`weights`, reordered): a
/// longer slot is cut into sums of that many.
///
/// The task's ladders run in lockstep for as many rounds as the longest has operations,
/// and every round is one field inversion, which costs what about 26 G1 lane operations
/// do, or 11 of G2's, however few ladders are still running. Cutting a slot in two costs
/// the second sum's doublings instead. The length that makes the two together cheapest is
/// one of the [`NAMED_LONGEST`] longest slots' own.
fn longest_sum<P: BatchCurve>(weights: &mut [usize]) -> usize {
    let (round, cut) = match P::DIMS {
        2 => (26, 127),
        _ => (11, 63),
    };
    weights.sort_unstable_by(|a, b| b.cmp(a));
    let top = &weights[..weights.len().min(NAMED_LONGEST)];
    let cost = |at: usize| {
        let most = top[at].max(1);
        round * most
            + cut
                * top[..at]
                    .iter()
                    .map(|w| w.saturating_sub(1) / most)
                    .sum::<usize>()
    };
    (0..top.len())
        .min_by_key(|&at| cost(at))
        .map_or(usize::MAX, |at| top[at].max(1))
}

/// The lowest failing slot's error, as [`compose`] returns it.
struct FirstError(std::sync::Mutex<Option<(usize, CeremonyError)>>);

impl FirstError {
    fn new() -> Self {
        Self(std::sync::Mutex::new(None))
    }

    fn fail(&self, i: usize, e: CeremonyError) {
        let mut slot = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if slot.as_ref().is_none_or(|(j, _)| i < *j) {
            *slot = Some((i, e));
        }
    }

    fn take(self) -> Result<(), CeremonyError> {
        match self.0.into_inner().unwrap_or_else(|p| p.into_inner()) {
            Some((_, e)) => Err(e),
            None => Ok(()),
        }
    }
}

/// A task's terms of one coefficient in one slot, each group one term on the sum of its
/// bases: `k P + k Q - k R` is `k (P + Q - R)`. A linear combination that enters several
/// products (an S-box's `x x` and `x^4 x`) gives each of its signals its coefficient on a
/// base for each, two terms in B1 and B2 and three in C on circomlib's Poseidon, and the
/// signals of one combination all ask for the same sum of bases, which is made once a task.
#[derive(Default)]
struct Merged {
    /// The groups met so far, by their bases in order ([`Self::NEG`] set on one taken with
    /// the opposite sign to the first).
    ids: std::collections::HashMap<Vec<u32>, u32>,
    /// The groups as sums of unit terms for [`batch::mul_sums_of_in`].
    which: Vec<u32>,
    neg: Vec<bool>,
    ends: Vec<usize>,
    keyed: Vec<([u64; 4], u32)>,
    group: Vec<u32>,
}

impl Merged {
    /// On a term's base: the group of that number, a base of its own once the task's
    /// groups are summed. On a group's member: the opposite sign to its first.
    const NEG: u32 = 1 << 31;
    const GROUP: u32 = 1 << 31;

    /// Merges the terms from `start` on, one slot's, in place.
    fn slot(&mut self, which: &mut Vec<u32>, scalars: &mut Vec<Fr>, start: usize) {
        let minus_one = -Fr::one();
        self.keyed.clear();
        for (u, k) in scalars.iter().enumerate().skip(start) {
            if !k.is_one() && *k != minus_one {
                // The Montgomery form is as unique as the value: `k` and `-k` under one key.
                self.keyed.push((k.0 .0.min((-*k).0 .0), u as u32));
            }
        }
        self.keyed.sort_unstable();
        if self.keyed.windows(2).all(|w| w[0].0 != w[1].0) {
            return;
        }
        let mut at = 0;
        while at < self.keyed.len() {
            let run = self.keyed[at..]
                .iter()
                .take_while(|x| x.0 == self.keyed[at].0)
                .count();
            if run > 1 {
                // By base, the first one's coefficient the group's.
                let members = &mut self.keyed[at..at + run];
                members.sort_unstable_by_key(|&(_, u)| which[u as usize]);
                let first = members[0].1 as usize;
                let k = scalars[first];
                self.group.clear();
                self.group.extend(members.iter().map(|&(_, u)| {
                    let neg = scalars[u as usize] != k;
                    which[u as usize] | if neg { Self::NEG } else { 0 }
                }));
                // Zeroed, a term is dropped below.
                for &(_, u) in &members[1..] {
                    scalars[u as usize] = Fr::zero();
                }
                let next = self.ids.len() as u32;
                let id = *self.ids.entry(self.group.clone()).or_insert_with(|| {
                    for &t in &self.group {
                        self.which.push(t & !Self::NEG);
                        self.neg.push(t & Self::NEG != 0);
                    }
                    self.ends.push(self.which.len());
                    next
                });
                which[first] = Self::GROUP | id;
            }
            at += run;
        }
        let mut to = start;
        for u in start..which.len() {
            if !scalars[u].is_zero() {
                (which[to], scalars[to]) = (which[u], scalars[u]);
                to += 1;
            }
        }
        which.truncate(to);
        scalars.truncate(to);
    }

    /// Empty, for the next task.
    fn clear(&mut self) {
        self.ids.clear();
        self.which.clear();
        self.neg.clear();
        self.ends.clear();
        self.keyed.clear();
        self.group.clear();
    }

    /// The groups' sums as bases after `bases`, and the terms on a group renamed to them. A
    /// group that sums to the identity takes its terms with it.
    fn finish<P: BlsAccelGroup>(
        &self,
        bases: &mut Vec<[P::F; 2]>,
        which: &mut [u32],
        scalars: &mut [Fr],
    ) {
        if self.ends.is_empty() {
            return;
        }
        let one = Fr::one();
        let units: Vec<Fr> = self
            .neg
            .iter()
            .map(|&neg| if neg { -one } else { one })
            .collect();
        let mut sums = vec![None; self.ends.len()];
        P::with_state(|st| {
            batch::mul_sums_of_in::<P>(st, bases, &self.which, &units, &self.ends, &mut sums)
        });
        let first = bases.len() as u32;
        for (t, k) in which.iter_mut().zip(scalars) {
            if *t & Self::GROUP != 0 {
                let id = *t & !Self::GROUP;
                match sums[id as usize] {
                    Some(_) => *t = first + id,
                    None => (*t, *k) = (0, Fr::zero()),
                }
            }
        }
        // An identity keeps its place under any finite point: no term names it.
        let any = bases[0];
        bases.extend(sums.into_iter().map(|p| p.unwrap_or(any)));
    }
}

/// [`compose`] on [`batch::mul_sums_of_in`]: a slot under [`MULTIEXP_MIN_TERMS`] is one
/// sum, its terms of coefficient 1 or -1 additions in the same ladder and its terms of one
/// coefficient one term ([`Merged`]), and it comes out affine.
///
/// A task is [`NAMED_SLOTS_PER_TASK`] consecutive slots, or the ones [`NAMED_TERMS_PER_TASK`]
/// terms fill: a constraint's base is in the slots of its signals, declared near each
/// other, so its terms mostly fall in one task and share its table there. The ladders of a
/// task run in lockstep, longest first, so a slot much longer than the rest is cut into
/// several sums ([`longest_sum`]), which are added up after.
fn compose_named<P, B, S>(
    slots: SlotRange<'_>,
    base: B,
    scalar: S,
    msm: &dyn BlsMsmBackend,
) -> Result<Vec<Affine<P>>, CeremonyError>
where
    P: BlsAccelGroup,
    B: Fn(&PointTerm) -> Result<Affine<P>, CeremonyError> + Sync,
    S: Fn(&PointTerm) -> Result<Fr, CeremonyError> + Sync,
{
    let first_err = FirstError::new();
    let minus_one = -Fr::one();
    let task_terms = NAMED_TERMS_PER_TASK * 96 / (P::DIMS * std::mem::size_of::<P::F>());
    let mut out = vec![Affine::<P>::identity(); slots.len()];
    let mut parts = Vec::new();
    let mut rest = out.as_mut_slice();
    let (mut from, mut terms) = (0, 0);
    for (i, slot) in slots.iter().enumerate() {
        if slot.len() < MULTIEXP_MIN_TERMS {
            terms += slot.len();
        }
        if i + 1 - from >= NAMED_SLOTS_PER_TASK || terms >= task_terms || i + 1 == slots.len() {
            let (head, tail) = rest.split_at_mut(i + 1 - from);
            parts.push((from..i + 1, head));
            rest = tail;
            (from, terms) = (i + 1, 0);
        }
    }
    // An addition for a coefficient of 1 or -1, and about forty for any other.
    let ops = |k: &Fr| if k.is_one() || *k == minus_one { 1 } else { 40 };
    // A worker's tasks share its buffers rather than allocating them a task each time.
    let tasks = parts.into_par_iter();
    tasks.for_each_init(NamedBufs::<P>::default, |b, (range, out)| {
        b.clear();
        let NamedBufs {
            ids,
            bases,
            which,
            scalars,
            ends,
            merged,
            weights,
            sum_ends,
            owners,
            sums,
            p,
            s,
        } = b;
        for (k, slot) in slots.sub(range.clone()).iter().enumerate() {
            let i = range.start + k;
            if slot.len() >= MULTIEXP_MIN_TERMS {
                p.clear();
                s.clear();
                let gathered = slot.iter().try_for_each(|term| {
                    p.push(base(term)?);
                    s.push(scalar(term)?);
                    Ok::<_, CeremonyError>(())
                });
                match gathered.and_then(|()| Ok(multiexp(msm, p, s)?)) {
                    Ok(sum) => out[k] = sum.into(),
                    Err(e) => first_err.fail(i, e),
                }
                ends.push(which.len());
                continue;
            }
            let start = which.len();
            let gathered = slot.iter().try_for_each(|term| {
                let key = (term.tag() as u32) << 30 | term.index();
                let t = match ids.get(&key) {
                    Some(&t) => t,
                    None => {
                        let q = base(term)?;
                        // The identity takes no table: every term of it is dropped.
                        let t = if q.is_zero() {
                            u32::MAX
                        } else {
                            bases.push(P::raw_xy(&q));
                            bases.len() as u32 - 1
                        };
                        ids.insert(key, t);
                        t
                    }
                };
                let s = scalar(term)?;
                if t != u32::MAX && !s.is_zero() {
                    which.push(t);
                    scalars.push(s);
                }
                Ok::<_, CeremonyError>(())
            });
            if let Err(e) = gathered {
                first_err.fail(i, e);
                which.truncate(start);
                scalars.truncate(start);
            }
            if which.len() == start + 1 && ops(&scalars[start]) == 1 {
                // One unit term is its base.
                let [x, y] = bases[which[start] as usize];
                let y = if scalars[start].is_one() { y } else { y.neg() };
                out[k] = P::affine(Some([x, y]));
                which.truncate(start);
                scalars.truncate(start);
            }
            merged.slot(which, scalars, start);
            ends.push(which.len());
        }
        merged.finish::<P>(bases, which, scalars);

        // The sums: a slot each, a long one several.
        let weigh = |r: Range<usize>| scalars[r].iter().map(ops).sum::<usize>();
        weights
            .extend((0..ends.len()).map(|k| weigh(if k == 0 { 0 } else { ends[k - 1] }..ends[k])));
        let most = longest_sum::<P>(weights);
        // Per slot with a term (`owners`): its place in the task, and its sums.
        let mut start = 0;
        for (k, &end) in ends.iter().enumerate() {
            let slot = start..end;
            start = end;
            if slot.is_empty() {
                continue;
            }
            let first = sum_ends.len();
            let mut weight = 0;
            for u in slot.clone() {
                weight += ops(&scalars[u]);
                if weight >= most && u + 1 < slot.end {
                    sum_ends.push(u + 1);
                    weight = 0;
                }
            }
            sum_ends.push(slot.end);
            owners.push((k, first..sum_ends.len()));
        }
        sums.resize(sum_ends.len(), None);
        P::with_state(|st| batch::mul_sums_of_in::<P>(st, bases, which, scalars, sum_ends, sums));
        // A slot cut into several sums is their sum.
        let (mut parts, mut part_ends, mut cut_slots) = (Vec::new(), Vec::new(), Vec::new());
        for (k, of) in owners.drain(..) {
            if of.len() == 1 {
                out[k] = P::affine(sums[of.start]);
                continue;
            }
            parts.extend(sums[of].iter().flatten().copied());
            part_ends.push(parts.len());
            cut_slots.push(k);
        }
        if !cut_slots.is_empty() {
            let which: Vec<u32> = (0..parts.len() as u32).collect();
            let units = vec![Fr::one(); parts.len()];
            let mut joined = vec![None; cut_slots.len()];
            P::with_state(|st| {
                batch::mul_sums_of_in::<P>(st, &parts, &which, &units, &part_ends, &mut joined)
            });
            for (k, sum) in cut_slots.into_iter().zip(joined) {
                out[k] = P::affine(sum);
            }
        }
        slots.done(range);
    });
    first_err.take()?;
    Ok(out)
}

/// What a task of [`compose_named`] works in, kept across the tasks of one worker.
struct NamedBufs<P: BlsAccelGroup> {
    /// A base's place in `bases` by its tag and index.
    ids: std::collections::HashMap<u32, u32>,
    bases: Vec<[P::F; 2]>,
    which: Vec<u32>,
    scalars: Vec<Fr>,
    ends: Vec<usize>,
    merged: Merged,
    weights: Vec<usize>,
    sum_ends: Vec<usize>,
    owners: Vec<(usize, Range<usize>)>,
    sums: Vec<Pt<P::F>>,
    /// A multiexp slot's bases and scalars.
    p: Vec<Affine<P>>,
    s: Vec<Fr>,
}

impl<P: BlsAccelGroup> Default for NamedBufs<P> {
    fn default() -> Self {
        Self {
            ids: Default::default(),
            bases: Vec::new(),
            which: Vec::new(),
            scalars: Vec::new(),
            ends: Vec::new(),
            merged: Merged::default(),
            weights: Vec::new(),
            sum_ends: Vec::new(),
            owners: Vec::new(),
            sums: Vec::new(),
            p: Vec::new(),
            s: Vec::new(),
        }
    }
}

impl<P: BlsAccelGroup> NamedBufs<P> {
    fn clear(&mut self) {
        self.ids.clear();
        self.bases.clear();
        self.which.clear();
        self.scalars.clear();
        self.ends.clear();
        self.merged.clear();
        self.weights.clear();
        self.sum_ends.clear();
        self.owners.clear();
        self.sums.clear();
    }
}

/// [`compose`] in tasks of consecutive slots, for [`BlsMsmBackend::mul_sums_g1`], after the
/// slots of [`TERMS_FIRST`] terms or more.
/// A multiexp's slot is a term a coefficient ([`merged`]), and a task's slots come out
/// affine on one inversion ([`Gathered::settle`]).
fn compose_tasks<P, B, S>(
    slots: SlotRange<'_>,
    base: B,
    scalar: S,
    msm: &dyn BlsMsmBackend,
) -> Result<Vec<Affine<P>>, CeremonyError>
where
    P: BlsAccelGroup,
    B: Fn(&PointTerm) -> Result<Affine<P>, CeremonyError> + Sync,
    S: Fn(&PointTerm) -> Result<Fr, CeremonyError> + Sync,
{
    let first_err = std::sync::Mutex::new(None::<(usize, CeremonyError)>);
    let fail = |i: usize, e: CeremonyError| {
        let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
        if slot.as_ref().is_none_or(|(j, _)| i < *j) {
            *slot = Some((i, e));
        }
    };
    // By slot, in order. A slot that fails here is left to its task, which reports its
    // first failing term.
    let mut first = Vec::new();
    for (i, slot) in slots.iter().enumerate() {
        if slot.len() < TERMS_FIRST {
            continue;
        }
        let gathered = slot
            .par_iter()
            .map(|term| Ok((base(term)?, scalar(term)?)))
            .collect::<Result<(Vec<_>, Vec<_>), CeremonyError>>();
        if let Ok((p, s)) = gathered {
            if let Ok(sum) = merged(msm, &p, &s) {
                first.push((i, sum));
            }
        }
    }
    let first = first.as_slice();
    let ladders = slots.iter().map(<[_]>::len);
    let ladders: usize = ladders.filter(|&n| n < MULTIEXP_MIN_TERMS).sum();
    let per_task = (ladders / (TASKS_PER_THREAD * rayon::current_num_threads()))
        .clamp(TERMS_PER_TASK_MIN, TERMS_PER_TASK);
    let mut tasks = Vec::new();
    let mut task_terms = Vec::new();
    let (mut from, mut terms) = (0, 0);
    for (i, slot) in slots.iter().enumerate() {
        if slot.len() < MULTIEXP_MIN_TERMS {
            terms += slot.len();
        }
        if terms >= per_task {
            tasks.push(from..i + 1);
            task_terms.push(terms);
            (from, terms) = (i + 1, 0);
        }
    }
    if from < slots.len() {
        tasks.push(from..slots.len());
        task_terms.push(terms);
    }
    let mut acc = vec![Affine::<P>::identity(); slots.len()];
    let mut rest = acc.as_mut_slice();
    let mut parts = Vec::with_capacity(tasks.len());
    for t in &tasks {
        let (head, tail) = rest.split_at_mut(t.len());
        parts.push((t.clone(), head));
        rest = tail;
    }
    let minus_one = -Fr::one();
    // A slot's terms go through `p` and `s`, which the caller keeps from slot to slot.
    let gather =
        |range: Range<usize>, g: &mut Gathered<P>, p: &mut Vec<Affine<P>>, s: &mut Vec<Fr>| {
            g.reset(range.clone());
            for (k, slot) in slots.sub(range.clone()).iter().enumerate() {
                let i = range.start + k;
                if let Ok(at) = first.binary_search_by_key(&i, |f| f.0) {
                    g.whole[k] = Some(first[at].1);
                    continue;
                }
                p.clear();
                s.clear();
                let gathered = slot.iter().try_for_each(|term| {
                    p.push(base(term)?);
                    s.push(scalar(term)?);
                    Ok::<_, CeremonyError>(())
                });
                if let Err(e) = gathered {
                    fail(i, e);
                    continue;
                }
                if p.len() >= MULTIEXP_MIN_TERMS {
                    match merged(msm, p, s) {
                        Ok(sum) => g.whole[k] = Some(sum),
                        Err(e) => fail(i, e.into()),
                    }
                    continue;
                }
                let start = g.points.len();
                for (q, &s) in p.iter().zip(s.iter()) {
                    if q.is_zero() || s.is_zero() {
                        continue;
                    }
                    if s.is_one() || s == minus_one {
                        let [x, y] = P::raw_xy(q);
                        g.sum[k].madd(x, if s.is_one() { y } else { y.neg() });
                    } else {
                        g.points.push(*q);
                        g.scalars.push(s);
                    }
                }
                g.merge_slot(start);
                let mut end = start;
                while end < g.points.len() {
                    end = (end + TERMS_PER_SUM).min(g.points.len());
                    g.ends.push(end);
                    g.which.push(k);
                }
            }
            g.merge();
        };
    let finish =
        |g: &mut Gathered<P>, out: &mut dyn Iterator<Item = Pt<P::F>>, acc: &mut [Affine<P>]| {
            for (o, &k) in out.zip(&g.which) {
                if let Some([x, y]) = o {
                    g.sum[k].madd(x, y);
                }
            }
            g.settle(acc);
        };
    let batch = msm.batch_terms();
    if batch == 0 {
        // A worker's tasks share its buffers, the CPU's ladders included, rather than
        // allocating them a task (and the gather's a slot) each time.
        parts
            .into_par_iter()
            .for_each_init(TaskBufs::<P>::default, |b, (range, acc)| {
                let TaskBufs { g, p, s, raw, out } = b;
                gather(range.clone(), g, p, s);
                if g.points.len() < msm.min_points() {
                    raw.clear();
                    raw.extend(
                        g.points
                            .iter()
                            .map(|p| (!p.is_zero()).then(|| P::raw_xy(p))),
                    );
                    out.clear();
                    out.resize(g.ends.len(), None);
                    P::with_state(|st| batch::mul_sums_in::<P>(st, raw, &g.scalars, &g.ends, out));
                    finish(g, &mut out.iter().copied(), acc);
                    slots.done(range);
                    return;
                }
                match P::accel_mul_sums(msm, &g.points, &g.scalars, &g.ends) {
                    Ok(out) => finish(
                        g,
                        &mut out.iter().map(|o| (!o.is_zero()).then(|| P::raw_xy(o))),
                        acc,
                    ),
                    Err(e) => fail(g.range.start, e.into()),
                }
                slots.done(range);
            });
    } else {
        let mut parts = parts.into_iter();
        let mut at = 0;
        while at < task_terms.len() {
            let (mut len, mut terms) = (0, 0);
            while at + len < task_terms.len() && (len == 0 || terms < batch) {
                terms += task_terms[at + len];
                len += 1;
            }
            at += len;
            let group: Vec<_> = parts.by_ref().take(len).collect();
            let gathered: Vec<Gathered<P>> = group
                .par_iter()
                .map(|(range, _)| {
                    let mut g = Gathered::default();
                    gather(range.clone(), &mut g, &mut Vec::new(), &mut Vec::new());
                    g
                })
                .collect();
            let (mut points, mut scalars, mut ends) = (Vec::new(), Vec::new(), Vec::new());
            for g in &gathered {
                let base = points.len();
                points.extend_from_slice(&g.points);
                scalars.extend_from_slice(&g.scalars);
                ends.extend(g.ends.iter().map(|e| base + e));
            }
            let out = match slot_sums(msm, &points, &scalars, &ends) {
                Ok(out) => out,
                Err(e) => {
                    fail(group[0].0.start, e.into());
                    continue;
                }
            };
            let mut outs = Vec::with_capacity(gathered.len());
            let mut rest = out.as_slice();
            for g in &gathered {
                let (head, tail) = rest.split_at(g.ends.len());
                outs.push(head);
                rest = tail;
            }
            gathered.into_par_iter().zip(outs).zip(group).for_each(
                |((mut g, out), (range, acc))| {
                    let mut out = out.iter().map(|o| (!o.is_zero()).then(|| P::raw_xy(o)));
                    finish(&mut g, &mut out, acc);
                    slots.done(range);
                },
            );
        }
    }
    if let Some((_, e)) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(e);
    }
    Ok(acc)
}

/// Terms of a multiexp's slot keyed and summed per rayon task in [`merged`].
const MERGE_TASK: usize = 1 << 12;

/// [`multiexp`] of a slot of [`compose_tasks`]: the terms of one coefficient, up to its
/// sign, as one term on the sum of their bases, as [`Gathered::merge_slot`] has a
/// ladder's, the wire ONE's slot being where a circuit's constants meet. Those of 1 and
/// -1 are summed and no term at all. A sum that is the identity takes its terms with it,
/// and a slot no two of whose coefficients agree goes to `msm` as it came.
fn merged<P: BlsAccelGroup>(
    msm: &dyn BlsMsmBackend,
    bases: &[Affine<P>],
    scalars: &[Fr],
) -> Result<Projective<P>, AccelError> {
    // The Montgomery form is as unique as the value: `k` and `-k` under one key, the
    // lesser of the two, and a term is added where its coefficient is the key's.
    let mut keyed: Vec<([u64; 4], u32)> = scalars
        .par_iter()
        .enumerate()
        .with_min_len(MERGE_TASK)
        .map(|(u, k)| (k.0 .0.min((-*k).0 .0), u as u32))
        .collect();
    keyed.par_sort_unstable();
    if bases.len() != scalars.len() || keyed.windows(2).all(|w| w[0].0 != w[1].0) {
        return multiexp(msm, bases, scalars);
    }
    // A run of one key is cut where the tasks are, and put together again below.
    let parts: Vec<_> = keyed
        .par_chunks(MERGE_TASK)
        .map(|chunk| {
            let mut sums: Vec<([u64; 4], Xyzz<P::F>)> = Vec::new();
            for &(key, u) in chunk {
                if sums.last().is_none_or(|l| l.0 != key) {
                    sums.push((key, Xyzz::ZERO));
                }
                let q = &bases[u as usize];
                if q.is_zero() {
                    continue;
                }
                let [x, y] = P::raw_xy(q);
                let y = if scalars[u as usize].0 .0 == key {
                    y
                } else {
                    y.neg()
                };
                if let Some(l) = sums.last_mut() {
                    l.1.madd(x, y);
                }
            }
            sums
        })
        .collect();
    let mut sums: Vec<([u64; 4], Xyzz<P::F>)> = Vec::new();
    for (key, sum) in parts.into_iter().flatten() {
        match sums.last_mut() {
            Some(l) if l.0 == key => l.1.add_assign(&sum),
            _ => sums.push((key, sum)),
        }
    }
    let unit = Fr::one().0 .0.min((-Fr::one()).0 .0);
    let mut total = Xyzz::<P::F>::ZERO;
    let mut points = Vec::with_capacity(sums.len());
    let mut coefs = Vec::with_capacity(sums.len());
    for (key, sum) in sums {
        let k = Fr::new_unchecked(ark_ff::BigInt(key));
        if sum.is_zero() || k.is_zero() {
            continue;
        }
        if key == unit {
            total.add_assign(&if k.is_one() { sum } else { sum.neg() });
        } else {
            points.push(P::projective(&sum));
            coefs.push(k);
        }
    }
    if points.is_empty() {
        return Ok(P::projective(&total));
    }
    let points = Projective::normalize_batch(&points);
    Ok(multiexp(msm, &points, &coefs)? + P::projective(&total))
}

/// What a task of [`compose`] gathered: each slot's sum of its terms of coefficient 1 or
/// -1, the large slots' multiexps, and the terms left to [`BlsMsmBackend::mul_sums_g1`], `ends`
/// and `which` saying which slot each of its sums belongs to.
struct Gathered<P: BlsAccelGroup> {
    range: Range<usize>,
    sum: Vec<Xyzz<P::F>>,
    whole: Vec<Option<Projective<P>>>,
    points: Vec<Affine<P>>,
    scalars: Vec<Fr>,
    ends: Vec<usize>,
    which: Vec<usize>,
    /// One slot's terms by coefficient up to its sign, for [`Self::merge_slot`].
    keyed: Vec<([u64; 4], u32)>,
    /// The terms that stand for several of one coefficient, by their place in `points`,
    /// and the sum of those terms' bases, which [`Self::merge`] puts there.
    merged: Vec<(usize, Xyzz<P::F>)>,
    /// [`Self::settle`]'s denominators and its inversion's products.
    den: Vec<P::F>,
    products: Vec<RawFq>,
}

impl<P: BlsAccelGroup> Default for Gathered<P> {
    fn default() -> Self {
        Self {
            range: 0..0,
            sum: Vec::new(),
            whole: Vec::new(),
            points: Vec::new(),
            scalars: Vec::new(),
            ends: Vec::new(),
            which: Vec::new(),
            keyed: Vec::new(),
            merged: Vec::new(),
            den: Vec::new(),
            products: Vec::new(),
        }
    }
}

impl<P: BlsAccelGroup> Gathered<P> {
    /// Empty, for the slots `range`.
    fn reset(&mut self, range: Range<usize>) {
        self.sum.clear();
        self.sum.resize(range.len(), Xyzz::ZERO);
        self.whole.clear();
        self.whole.resize(range.len(), None);
        self.points.clear();
        self.scalars.clear();
        self.ends.clear();
        self.which.clear();
        self.merged.clear();
        self.range = range;
    }

    /// The terms from `start` on, one slot's, those of one coefficient up to its sign as
    /// one term on the sum of their bases, as [`Merged`] has them: an addition a base
    /// where each was a ladder. The term is the first one's, and its base comes in
    /// [`Self::merge`]; a sum that is the identity takes its terms with it.
    fn merge_slot(&mut self, start: usize) {
        self.keyed.clear();
        for (u, k) in self.scalars.iter().enumerate().skip(start) {
            // The Montgomery form is as unique as the value: `k` and `-k` under one key.
            self.keyed.push((k.0 .0.min((-*k).0 .0), u as u32));
        }
        self.keyed.sort_unstable();
        if self.keyed.windows(2).all(|w| w[0].0 != w[1].0) {
            return;
        }
        let from = self.merged.len();
        let mut at = 0;
        while at < self.keyed.len() {
            let run = self.keyed[at..]
                .iter()
                .take_while(|x| x.0 == self.keyed[at].0)
                .count();
            if run > 1 {
                let first = self.keyed[at].1 as usize;
                let k = self.scalars[first];
                let mut sum = Xyzz::ZERO;
                for &(_, u) in &self.keyed[at..at + run] {
                    let [x, y] = P::raw_xy(&self.points[u as usize]);
                    sum.madd(
                        x,
                        if self.scalars[u as usize] == k {
                            y
                        } else {
                            y.neg()
                        },
                    );
                    // Zeroed, a term is dropped below.
                    self.scalars[u as usize] = Fr::zero();
                }
                if !sum.is_zero() {
                    self.scalars[first] = k;
                    self.merged.push((first, sum));
                }
            }
            at += run;
        }
        self.merged[from..].sort_unstable_by_key(|m| m.0);
        let (mut to, mut next) = (start, from);
        for u in start..self.points.len() {
            if self.scalars[u].is_zero() {
                continue;
            }
            if self.merged.get(next).is_some_and(|m| m.0 == u) {
                self.merged[next].0 = to;
                next += 1;
            }
            (self.points[to], self.scalars[to]) = (self.points[u], self.scalars[u]);
            to += 1;
        }
        self.points.truncate(to);
        self.scalars.truncate(to);
    }

    /// The bases of the merged terms, normalised together.
    fn merge(&mut self) {
        if self.merged.is_empty() {
            return;
        }
        let sums: Vec<Projective<P>> = self.merged.iter().map(|m| P::projective(&m.1)).collect();
        for (m, q) in self.merged.iter().zip(Projective::normalize_batch(&sums)) {
            self.points[m.0] = q;
        }
    }

    /// The slots' sums as the affine points [`compose`] returns, where they are not the
    /// identity: a multiexp's as it came, a sum of one base that base as it was read, and
    /// the rest on one inversion, of every `ZZ ZZZ`.
    fn settle(&mut self, acc: &mut [Affine<P>]) {
        let affine = |s: &Xyzz<P::F>| s.zz == P::F::ONE && s.zzz == P::F::ONE;
        let divided = |s: &&Xyzz<P::F>| !s.is_zero() && !affine(s);
        self.den.clear();
        self.den
            .extend(self.sum.iter().filter(divided).map(|s| s.zz.mul(s.zzz)));
        point::batch_invert_vartime(&mut self.den, &mut self.products);
        let mut inv = self.den.iter();
        for ((s, whole), a) in self.sum.iter().zip(&self.whole).zip(acc) {
            if let Some(whole) = whole {
                *a = (*whole).into();
            } else if affine(s) {
                *a = P::affine(Some([s.x, s.y]));
            } else if !s.is_zero() {
                let t = *inv.next().expect("an inverse a divided sum");
                *a = P::affine(Some([s.x.mul(s.zzz).mul(t), s.y.mul(s.zz).mul(t)]));
            }
        }
    }
}

/// What a task of [`compose_tasks`] works in, kept across the tasks of one worker: the
/// task's [`Gathered`], one slot's terms, and the CPU ladders' input and output.
struct TaskBufs<P: BlsAccelGroup> {
    g: Gathered<P>,
    p: Vec<Affine<P>>,
    s: Vec<Fr>,
    raw: Vec<Pt<P::F>>,
    out: Vec<Pt<P::F>>,
}

impl<P: BlsAccelGroup> Default for TaskBufs<P> {
    fn default() -> Self {
        Self {
            g: Gathered::default(),
            p: Vec::new(),
            s: Vec::new(),
            raw: Vec::new(),
            out: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::bls12_381::{g2, G2Projective};
    use snarkrs_field::{AffineRepr, CurveGroup, PrimeGroup};

    /// The split of a section's blocks: the CPU engine keeps them all, a device without a
    /// rate takes everything from its smallest block, and with a rate the CPU stops where
    /// the two times cross.
    #[test]
    fn cpu_blocks_balance_the_two_sides() {
        assert_eq!(cpu_blocks(20, usize::MAX, 0), 21);
        assert_eq!(cpu_blocks(20, 1 << 10, 0), 10);
        assert_eq!(cpu_blocks(5, 1 << 10, 500), 6);
        // Equal rates: the top block is about half the work, so the CPU takes the rest.
        assert_eq!(cpu_blocks(20, 1 << 10, 1000), 20);
        // A CPU a third as fast takes about a quarter: everything below the top two.
        assert_eq!(cpu_blocks(20, 1 << 10, 333), 19);
        assert!(cpu_blocks(20, 1 << 10, 50) < 19);
    }

    /// A queue over `prepare phase2`'s four sections at `power`, the device's crossover
    /// 2^10.
    fn queue(power: usize, rate: [usize; 2]) -> Queue {
        Queue {
            left: vec![0..power + 2, 0..power + 1, 0..power + 1, 0..power + 1],
            g2: vec![false, true, false, false],
            pool_g2: rate[1] >= rate[0],
            rate,
            min: 10,
        }
    }

    /// Each side starts on its own group, the pool from the smallest block and the device
    /// from the largest, and whatever the rates and the order the two come in, every block
    /// is handed out once and none is left.
    #[test]
    fn queue_hands_out_every_block_once() {
        let mut q = queue(17, [590, 2260]);
        assert_eq!(q.pool(), Some((1, 0)));
        assert_eq!(q.device(), Some((0, 18)));
        assert_eq!(q.device(), Some((0, 17)));
        assert_eq!(q.device(), Some((2, 17)));
        let mut q = queue(17, [1500, 300]);
        assert_eq!(q.pool(), Some((0, 0)));
        assert_eq!(q.device(), Some((1, 17)));

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for rate in [
            [590, 2260],
            [2260, 590],
            [1, 1],
            [50, 60],
            [100_000, 90_000],
        ] {
            for power in [1, 9, 10, 12, 17] {
                let mut q = queue(power, rate);
                let mut seen = std::collections::HashSet::new();
                let (mut pool, mut device) = (true, true);
                while pool || device {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let got = if pool && (!device || !seed.is_multiple_of(3)) {
                        let got = q.pool();
                        pool = got.is_some();
                        got
                    } else {
                        let got = q.device();
                        device = got.is_some();
                        if let Some((_, p)) = got {
                            assert!(p >= q.min, "a block of 2^{p} on the device");
                        }
                        got
                    };
                    if let Some(block) = got {
                        assert!(seen.insert(block), "{block:?} twice at {rate:?}");
                    }
                }
                assert!(
                    q.left.iter().all(|r| r.is_empty()),
                    "{:?} left at {rate:?}, power {power}",
                    q.left
                );
                assert_eq!(seen.len(), 4 * power + 5);
            }
        }
    }

    /// Out of its own group, a side takes the other's blocks while it would be done with
    /// one before the other is with all of them, and leaves the last ones to it.
    #[test]
    fn queue_leaves_the_other_side_its_last_blocks() {
        // The pool at 0.59 of the device on G1: with G2 gone it takes G1 from the bottom,
        // and not the last block.
        let mut q = queue(17, [590, 2260]);
        q.left[1] = 0..0;
        q.left[0] = 18..19;
        q.left[2] = 17..18;
        q.left[3] = 17..18;
        assert_eq!(q.pool(), Some((2, 17)));
        assert_eq!(q.pool(), Some((3, 17)));
        assert_eq!(q.pool(), None);
        assert_eq!(q.device(), Some((0, 18)));
        assert_eq!(q.device(), None);
        // The device at 1 / 2.26 of the pool on G2: with G1 gone it takes a G2 block that
        // is under 1 / 2.26 of what is left there, so not the top one of a whole section.
        let mut q = queue(17, [590, 2260]);
        for i in [0, 2, 3] {
            q.left[i] = 0..0;
        }
        assert_eq!(q.device(), None);
        q.left[1] = 0..17;
        assert_eq!(q.device(), None);
        q.left[1] = 0..16;
        assert_eq!(q.device(), None);
        let mut q = queue(17, [590, 400]);
        for i in [0, 2, 3] {
            q.left[i] = 0..0;
        }
        assert_eq!(q.device(), Some((1, 17)));
    }

    /// The gate of the side-by-side schedule grows with the file: four times a power more.
    #[test]
    fn held_bytes_follow_the_power() {
        assert_eq!(held_bytes(19), 4 * held_bytes(17));
        // 2^17: the four sections' 1.6 M points and the blocks in flight, under a GiB.
        assert!((1 << 29..1 << 30).contains(&held_bytes(17)));
    }

    /// [`compose_named`] and [`compose_tasks`] against the literal sums: empty slots,
    /// slots of one term, of units alone, of a base twice, of the identity, a slot for the
    /// multiexp and one for the multiexp before the tasks, zero coefficients, a coefficient
    /// on several terms of a slot with either sign, and bases shared by slots near and far.
    fn composes<P: BlsAccelGroup>(n: usize, seed: u64) {
        use crate::setup::{BaseTag, Slots};
        use ark_ff::UniformRand;
        use ark_std::rand::{RngCore, SeedableRng};
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator() * Fr::rand(&mut rng);
        let tags = [BaseTag::TauG1, BaseTag::AlphaTauG1, BaseTag::BetaTauG1];
        let points = 64;
        let table: Vec<Affine<P>> = Projective::normalize_batch(
            &(0..3 * points)
                .map(|i| g * Fr::from(if i == 5 { 0 } else { i as u64 + 2 }))
                .collect::<Vec<_>>(),
        );
        let mut coefs = vec![Fr::zero(), -Fr::one(), Fr::from(77u64)];
        coefs.extend((0..40).map(|_| Fr::rand(&mut rng)));
        coefs[9] = -coefs[8];
        let mut pick = |m: usize| (rng.next_u32() as usize) % m;
        let mut term = |near: usize| {
            let index = if pick(3) == 0 {
                pick(points)
            } else {
                (near + pick(4)) % points
            };
            let coef = match pick(8) {
                0 => None,
                1 => Some(1),
                2 => Some(pick(3) as u64),
                _ => Some(3 + pick(40) as u64),
            };
            PointTerm::new(tags[pick(3)], index as u32, coef)
        };
        let lists: Vec<Vec<PointTerm>> = (0..n)
            .map(|i| {
                let len = match i % 11 {
                    0 => 0,
                    1 | 2 => 1,
                    3 => 2,
                    7 if i % 77 == 7 => MULTIEXP_MIN_TERMS + 3,
                    9 if i == 9 => TERMS_FIRST + 1,
                    8 => 40,
                    _ => 3 + i % 6,
                };
                let mut list: Vec<PointTerm> = (0..len).map(|_| term(i)).collect();
                match i % 13 {
                    // A base twice under one coefficient, and under opposite ones.
                    4 if len > 1 => list[1] = list[0],
                    5 if len > 1 => {
                        list[0] = PointTerm::new(BaseTag::TauG1, 9, None);
                        list[1] = PointTerm::new(BaseTag::TauG1, 9, Some(1));
                    }
                    6 => list.iter_mut().for_each(|t| {
                        *t = PointTerm::new(t.tag(), t.index(), None);
                    }),
                    // One coefficient on three bases, one of them negated, and on one
                    // base twice with opposite signs.
                    7 if len > 3 => {
                        for (j, k) in [8, 9, 8].into_iter().enumerate() {
                            list[j] = PointTerm::new(list[j].tag(), list[j].index(), Some(k));
                        }
                    }
                    8 if len > 1 => {
                        list[0] = PointTerm::new(BaseTag::BetaTauG1, 11, Some(8));
                        list[1] = PointTerm::new(BaseTag::BetaTauG1, 11, Some(9));
                    }
                    _ => {}
                }
                list
            })
            .collect();
        let slots = Slots::from_lists(&lists);
        let base = |t: &PointTerm| {
            let tag = tags.iter().position(|&x| x == t.tag()).expect("a G1 tag");
            Ok(table[tag * points + t.index() as usize])
        };
        let scalar = |t: &PointTerm| Ok(t.coef_ptr().map_or(Fr::one(), |p| coefs[p as usize]));
        let want: Vec<Affine<P>> = Projective::normalize_batch(
            &lists
                .iter()
                .map(|list| {
                    list.iter()
                        .map(|t| base(t).unwrap() * scalar(t).unwrap())
                        .sum::<Projective<P>>()
                })
                .collect::<Vec<_>>(),
        );
        let msm = &BlsCeremony;
        assert_eq!(compose_named(slots.all(), base, scalar, msm).unwrap(), want);
        assert_eq!(compose_tasks(slots.all(), base, scalar, msm).unwrap(), want);
        assert_eq!(compose(slots.all(), base, scalar, msm).unwrap(), want);
        // A range of the slots, and the lowest failing slot's error from either path.
        let some = slots.range(n / 3..n / 2);
        assert_eq!(
            compose_named(some, base, scalar, msm).unwrap(),
            want[n / 3..n / 2]
        );
        let bad_at = |slot: usize| {
            let first = lists[slot][0];
            move |t: &PointTerm| {
                if *t == first {
                    return Err(CeremonyError::malformed(S_TAU_G1, format!("slot {slot}")));
                }
                base(t)
            }
        };
        let (low, high) = (n / 2 + 1, n - 2);
        assert!(!lists[low].is_empty() && !lists[high].is_empty());
        let failing = |t: &PointTerm| bad_at(low)(t).and_then(|_| bad_at(high)(t));
        let named = compose_named(slots.all(), failing, scalar, msm).unwrap_err();
        let tasks = compose_tasks(slots.all(), failing, scalar, msm).unwrap_err();
        assert_eq!(named.to_string(), tasks.to_string());
        // And from the slot composed before the tasks.
        let named = compose_named(slots.all(), bad_at(9), scalar, msm).unwrap_err();
        let tasks = compose_tasks(slots.all(), bad_at(9), scalar, msm).unwrap_err();
        assert_eq!(named.to_string(), tasks.to_string());
    }

    /// A slot far longer than its task's others is cut to their length, one a few
    /// operations longer is not, and empty slots weigh nothing either way.
    #[test]
    fn longest_sum_cuts_the_slots_far_past_the_rest() {
        let longest = |w: &[usize]| longest_sum::<g1::Config>(&mut w.to_vec());
        assert_eq!(longest(&[]), usize::MAX);
        assert_eq!(longest(&[0, 0]), 1);
        assert_eq!(longest(&[2, 0, 2, 0, 0]), 2);
        let mut task = vec![241; 1000];
        task[17] = 8000;
        assert_eq!(longest(&task), 241);
        task[17] = 243;
        assert_eq!(longest(&task), 243);
        task.extend([0; 500]);
        assert_eq!(longest(&task), 243);
        assert_eq!(longest_sum::<g2::Config>(&mut task), 243);
    }

    /// An engine that takes every multiexp and keeps what it was handed.
    #[derive(Default)]
    struct Seen(std::sync::Mutex<Vec<(usize, Vec<Fr>)>>);

    impl Seen {
        fn see<P: MsmCurve>(&self, bases: &[Affine<P>], scalars: &[Fr]) -> Projective<P> {
            let finite = bases.iter().filter(|b| !b.is_zero()).count();
            self.0.lock().unwrap().push((finite, scalars.to_vec()));
            snarkrs_msm::bls12_381::msm_affine_public(bases, scalars)
        }
    }

    impl BlsMsmBackend for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn min_points(&self) -> usize {
            0
        }
        fn msm_g1(
            &self,
            bases: &[Affine<g1::Config>],
            scalars: &[Fr],
        ) -> Result<G1Projective, AccelError> {
            Ok(self.see(bases, scalars))
        }
        fn msm_g2(
            &self,
            bases: &[Affine<g2::Config>],
            scalars: &[Fr],
        ) -> Result<G2Projective, AccelError> {
            Ok(self.see(bases, scalars))
        }
    }

    /// [`merged`] on a multiexp's slot: repeated, opposite, cancelling and unique
    /// coefficients, units, zeros and bases at the identity sum to what they did, the
    /// engine is handed one term a coefficient and no identity, and a slot no two of
    /// whose coefficients agree as it came.
    fn merges<P: BlsAccelGroup>(seed: u64) {
        use ark_ff::UniformRand;
        use ark_std::rand::SeedableRng;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator() * Fr::rand(&mut rng);
        let point = |i: usize| (g * Fr::from(i as u64)).into_affine();
        let literal = |b: &[Affine<P>], s: &[Fr]| -> Affine<P> {
            let terms = b.iter().zip(s).map(|(b, s)| *b * *s);
            terms.sum::<Projective<P>>().into_affine()
        };
        let (one, identity) = (Fr::one(), Affine::<P>::identity());
        let [a, c, d, e, f] = [(); 5].map(|()| Fr::rand(&mut rng));
        // `a` on five bases and `-a` on two, one of them a base `a` is on; `c` on a base
        // and its own negation, `d` on a base and on that base negated; `e` on one base
        // twice; units of both signs, one base twice; the identity under a repeated
        // coefficient, one of its own and a unit; a coefficient of zero.
        let mut terms: Vec<(Affine<P>, Fr)> = (2..7).map(|i| (point(i), a)).collect();
        terms.extend([(point(3), -a), (point(50), -a)]);
        terms.extend([(point(60), c), (point(60), -c)]);
        terms.extend([(point(61), d), ((-point(61).into_group()).into_affine(), d)]);
        terms.extend([(point(70), e), (point(70), e)]);
        terms.extend((0..40).map(|i| (point(100 + i), if i % 3 == 0 { -one } else { one })));
        terms.extend([(point(100), -one), (point(101), one)]);
        terms.extend([(identity, a), (identity, f), (identity, one)]);
        terms.push((point(7), Fr::zero()));
        let fixed = terms.len();
        for unique in [0, 10, MULTIEXP_MIN_TERMS + 20] {
            terms.truncate(fixed);
            terms.extend((0..unique).map(|i| (point(1000 + i), Fr::rand(&mut rng))));
            // The repeats apart from each other.
            let n = terms.len();
            let (bases, scalars): (Vec<_>, Vec<_>) = (0..n).map(|i| terms[i * 89 % n]).unzip();
            let seen = Seen::default();
            let got = merged::<P>(&seen, &bases, &scalars).unwrap();
            assert_eq!(got.into_affine(), literal(&bases, &scalars), "{unique}");
            let seen = seen.0.into_inner().unwrap();
            // `a` and `e`, and each coefficient of its own.
            assert_eq!(seen.len(), 1);
            let (finite, mut ks) = seen[0].clone();
            assert_eq!((finite, ks.len()), (unique + 2, unique + 2));
            ks.iter_mut().for_each(|k| *k = (*k).min(-*k));
            ks.sort_unstable();
            assert!(ks.windows(2).all(|w| w[0] != w[1]));
            assert!(ks.iter().all(|k| !k.is_zero() && *k != one.min(-one)));
        }
        // Nothing to merge: the slot as it came.
        let (bases, scalars): (Vec<_>, Vec<_>) = (0..MULTIEXP_MIN_TERMS + 5)
            .map(|i| {
                (
                    if i == 9 { identity } else { point(i + 2) },
                    Fr::rand(&mut rng),
                )
            })
            .unzip();
        let seen = Seen::default();
        let got = merged::<P>(&seen, &bases, &scalars).unwrap();
        assert_eq!(got.into_affine(), literal(&bases, &scalars));
        assert_eq!(seen.0.into_inner().unwrap(), [(bases.len() - 1, scalars)]);
        // Runs longer than a task: one term is left, and then none.
        let (bases, scalars): (Vec<_>, Vec<_>) = (0..5 * MERGE_TASK + 7)
            .map(|i| match i % 5 {
                0 | 1 => (point(2 + i % 300), a),
                2 => (point(2 + i % 301), -one),
                _ => (point(2 + i % 302), one),
            })
            .unzip();
        let seen = Seen::default();
        let got = merged::<P>(&seen, &bases, &scalars).unwrap();
        assert_eq!(got.into_affine(), literal(&bases, &scalars));
        assert_eq!(seen.0.into_inner().unwrap().len(), 1);
        let (bases, scalars): (Vec<_>, Vec<_>) = (0..MULTIEXP_MIN_TERMS)
            .map(|i| {
                (
                    point(2 + i / 2),
                    [one, -one, a, -a][(i + i / 2) % 2 + i / 2 % 2 * 2],
                )
            })
            .unzip();
        let seen = Seen::default();
        assert!(merged::<P>(&seen, &bases, &scalars).unwrap().is_zero());
        assert!(seen.0.into_inner().unwrap().is_empty());
    }

    #[test]
    fn merged_keeps_the_sum_g1() {
        merges::<g1::Config>(6);
    }

    #[test]
    fn merged_keeps_the_sum_g2() {
        merges::<g2::Config>(7);
    }

    #[test]
    fn compose_named_matches_the_literal_sums_g1() {
        for (n, seed) in [(12, 1), (300, 2), (5000, 3)] {
            composes::<g1::Config>(n, seed);
        }
    }

    #[test]
    fn compose_named_matches_the_literal_sums_g2() {
        for (n, seed) in [(12, 4), (600, 5)] {
            composes::<g2::Config>(n, seed);
        }
    }

    /// Against the plain-arkworks transform at every size up to 2^9 on G1 and 2^6 on G2,
    /// with the point at infinity, repeated and negated inputs among them.
    #[test]
    fn group_ifft_matches_ark() {
        fn inputs<P: BatchCurve>(n: usize) -> Vec<Affine<P>> {
            let g = Projective::<P>::generator();
            let mut v: Vec<Projective<P>> =
                (0..n).map(|i| g * Fr::from(7 * i as u64 + 3)).collect();
            if n >= 8 {
                v[n - 1] = Projective::zero();
                v[2] = v[1];
                v[5] = -v[4];
            }
            Projective::normalize_batch(&v)
        }
        for bits in 0..10 {
            let x = inputs::<g1::Config>(1 << bits);
            assert_eq!(
                lagrange_evaluations(&x).unwrap(),
                crate::ark::lagrange_evaluations::<Bls12_381, _>(&x).unwrap(),
                "G1 bits={bits}"
            );
        }
        for bits in 0..7 {
            let x = inputs::<g2::Config>(1 << bits);
            assert_eq!(
                lagrange_evaluations(&x).unwrap(),
                crate::ark::lagrange_evaluations::<Bls12_381, _>(&x).unwrap(),
                "G2 bits={bits}"
            );
        }
        let _ = G2Projective::generator();
    }

    /// The key scale against plain double-and-add, and a block with a point outside the
    /// subgroup taking the literal path on both the key and the transform.
    #[test]
    fn off_subgroup_input_takes_the_literal_path() {
        let g = G1Projective::generator();
        let mut pts: Vec<Affine<g1::Config>> = (0..300u64)
            .map(|i| (g * Fr::from(i + 1)).into_affine())
            .collect();
        let (first, inc) = (Fr::from(5u64), Fr::from(1234567u64));
        let mut want = pts.clone();
        crate::ark::apply_key(&mut want, first, inc);
        let mut got = pts.clone();
        apply_key(&mut got, first, inc);
        assert_eq!(got, want);

        // A point of order 3 times a subgroup point: on the curve, off the subgroup.
        let x = ark_ff::MontFp!("0");
        let t = Affine::<g1::Config>::new_unchecked(x, ark_ff::MontFp!("2"));
        assert!(t.is_on_curve() && !t.is_in_correct_subgroup_assuming_on_curve());
        pts[17] = (pts[17].into_group() + t).into_affine();
        assert_eq!(first_outside(&pts), Some(17));
        let mut want = pts.clone();
        crate::ark::apply_key(&mut want, first, inc);
        let mut got = pts.clone();
        apply_key(&mut got, first, inc);
        assert_eq!(got, want);
        let block = &pts[..256];
        assert_eq!(
            lagrange_evaluations(block).unwrap(),
            crate::ark::lagrange_evaluations::<Bls12_381, _>(block).unwrap()
        );
    }

    /// Scalars below lambda take no endomorphism, so [`msm`] over them is the literal sum
    /// on a point outside the subgroup too, which `zkey verify`'s H check relies on for
    /// the ptau differences; and [`msm_in_subgroup`] is [`msm`] on bases of the subgroup.
    #[test]
    fn scalars_below_lambda_sum_literally_on_any_point() {
        let g = G1Projective::generator();
        let t = Affine::<g1::Config>::new_unchecked(ark_ff::MontFp!("0"), ark_ff::MontFp!("2"));
        for n in [1usize, 2, 300, 5000] {
            let good: Vec<Affine<g1::Config>> = Projective::normalize_batch(
                &(0..n as u64)
                    .map(|i| g * Fr::from(11 * i + 2))
                    .collect::<Vec<_>>(),
            );
            let mut pts = good.clone();
            pts[n / 2] = (pts[n / 2].into_group() + t).into_affine();
            if n > 1 {
                pts[0] = (pts[0].into_group() - t).into_affine();
            }
            assert!(first_outside(&pts).is_some());
            let short: Vec<Fr> = (0..n as u128)
                .map(|i| match i % 4 {
                    0 => Fr::from(GLV_LAMBDA - 1 - i),
                    1 => Fr::from(i),
                    2 => Fr::from(GLV_LAMBDA / (i + 2)),
                    _ => Fr::from((i * 0x9e3779b97f4a7c15) % GLV_LAMBDA),
                })
                .collect();
            assert!(short.iter().all(below_lambda));
            assert_eq!(
                msm("t", &BlsCeremony, &pts, &short).unwrap(),
                crate::ark::msm("t", &pts, &short).unwrap(),
                "n {n}"
            );
            let full: Vec<Fr> = (0..n as u64).map(|i| -Fr::from(7 * i + 1)).collect();
            assert!(!full.iter().all(below_lambda));
            assert_eq!(
                msm_in_subgroup("t", &BlsCeremony, &good, &full).unwrap(),
                msm("t", &BlsCeremony, &good, &full).unwrap(),
                "n {n}"
            );
            assert_eq!(
                msm_in_subgroup("t", &BlsCeremony, &good, &full).unwrap(),
                crate::ark::msm("t", &good, &full).unwrap(),
                "n {n}"
            );
            assert!(msm_in_subgroup("t", &BlsCeremony, &good, &full[1..]).is_err());
        }
    }

    /// [`differences`] is ark's mixed subtraction normalised, on every case: distinct
    /// points, equal ones (the identity), opposite ones (a doubling), either side at
    /// infinity, a point of order two, and coordinates off the curve with equal `x`.
    #[test]
    fn differences_match_ark() {
        fn case<P: BlsCurve>(seed: u64)
        where
            P::ScalarField: From<u64>,
        {
            let g = Projective::<P>::generator();
            let pts: Vec<Affine<P>> = Projective::normalize_batch(
                &(0..40u64)
                    .map(|i| g * P::ScalarField::from(seed + 3 * i + 1))
                    .collect::<Vec<_>>(),
            );
            let off = |p: &Affine<P>, y: P::BaseField| Affine::<P>::new_unchecked(p.x, y);
            let zero = P::BaseField::zero();
            let one = P::BaseField::one();
            let mut hi = pts[..20].to_vec();
            let mut lo = pts[20..].to_vec();
            lo[1] = hi[1];
            lo[2] = -hi[2];
            lo[3] = Affine::identity();
            hi[4] = Affine::identity();
            (hi[5], lo[5]) = (Affine::identity(), Affine::identity());
            // Off the curve: y = 0 on both sides, y = 0 against its own negation, and
            // equal x with unrelated y.
            (hi[6], lo[6]) = (off(&pts[6], zero), off(&pts[6], zero));
            (hi[7], lo[7]) = (off(&pts[7], one), off(&pts[7], one + one));
            (hi[8], lo[8]) = (off(&pts[8], one), off(&pts[8], -one));
            (hi[9], lo[9]) = (off(&pts[9], one), off(&pts[9], one));
            lo[10] = off(&pts[30], one);
            let want: Vec<Projective<P>> = hi
                .iter()
                .zip(&lo)
                .map(|(a, b)| Projective::<P>::from(*a) - *b)
                .collect();
            let want = Projective::normalize_batch(&want);
            let mut got = vec![Affine::<P>::identity(); hi.len()];
            differences(&hi, &lo, &mut got);
            assert_eq!(got, want);
            assert!(got[1].is_zero() && !got[2].is_zero() && got[5].is_zero());
            assert!(got[6].is_zero() && got[7].is_zero() && !got[8].is_zero() && got[9].is_zero());
        }
        case::<g1::Config>(5);
        case::<g2::Config>(9);
    }
}
