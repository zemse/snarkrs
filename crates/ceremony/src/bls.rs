//! BLS12-381's ceremony engines on the raw BLS layer: batched GLV ladders for the key
//! scaling, the group FFT and setup's small slots, the GLV Pippenger for the multiexps,
//! and the batched subgroup check in front of them.
//!
//! A GLV ladder multiplies by the eigenvalue of the endomorphism, which is the scalar only
//! on the prime-order subgroup, while snarkjs multiplies by double-and-add on whatever point
//! it reads. So the key scale, the transform and the multiexp check their input against
//! the subgroup first ([`snarkrs_field::bls12_381::subgroup`], about six affine additions
//! a point) and hand a batch that fails to [`crate::ark`]'s literal arithmetic, which is
//! snarkjs' answer on any point. Setup instead refuses a ptau whose Lagrange blocks fail
//! it. On a subgroup point the two agree, and every output is affine, which is canonical,
//! so the bytes are the same either way.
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
use ark_ff::{FftField, Field, One, PrimeField, Zero};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::{BlsCurve, Xyzz, GLV_LAMBDA};
use snarkrs_field::bls12_381::raw::{BlsField, RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, subgroup, Bls12_381, Fr, G1Projective};
use snarkrs_field::DomainOf;
use snarkrs_msm::bls12_381::accel::check_ends;
use snarkrs_msm::bls12_381::batch::{self, BatchCurve, BatchState, Pt};
use snarkrs_msm::bls12_381::{BlsGroupFft, BlsKeyScale, BlsMsm};
use snarkrs_msm::AccelError;

use crate::ptau::{PtauOf, S_TAU_G1};
use crate::setup::{PointTerm, SlotRange, MULTIEXP_MIN_TERMS};
use crate::write::BinFileWriter;
use crate::{CeremonyError, Group};
use std::ops::Range;

/// The CPU engine of BLS12-381, behind all three seams of [`crate::CeremonyCurve`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BlsCeremony;

impl BlsCeremony {
    /// The name a report prints for it, the same as BN254's CPU engines.
    pub const NAME: &'static str = "cpu";
}

impl BlsKeyScale for BlsCeremony {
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
    /// Every block up to [`CONCURRENT_MAX`] goes to [`prepare_section`]'s concurrent set.
    fn min_block(&self) -> usize {
        2 * CONCURRENT_MAX
    }
    fn lagrange_g1(
        &self,
        points: &[Affine<g1::Config>],
    ) -> Result<Vec<Affine<g1::Config>>, AccelError> {
        Ok(cpu_transform(points))
    }
    fn lagrange_g2(
        &self,
        points: &[Affine<g2::Config>],
    ) -> Result<Vec<Affine<g2::Config>>, AccelError> {
        Ok(cpu_transform(points))
    }
}

impl BlsMsm for BlsCeremony {
    fn name(&self) -> &'static str {
        Self::NAME
    }
    fn msm_g1(
        &self,
        bases: &[Affine<g1::Config>],
        scalars: &[Fr],
    ) -> Result<Projective<g1::Config>, AccelError> {
        Ok(snarkrs_msm::bls12_381::msm_affine(bases, scalars))
    }
    fn msm_g2(
        &self,
        bases: &[Affine<g2::Config>],
        scalars: &[Fr],
    ) -> Result<Projective<g2::Config>, AccelError> {
        Ok(snarkrs_msm::bls12_381::msm_affine(bases, scalars))
    }
    fn mul_sums_g1(
        &self,
        points: &[Affine<g1::Config>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<Affine<g1::Config>>, AccelError> {
        cpu_mul_sums("mul_sums_g1", points, scalars, ends)
    }
    fn mul_sums_g2(
        &self,
        points: &[Affine<g2::Config>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<Affine<g2::Config>>, AccelError> {
        cpu_mul_sums("mul_sums_g2", points, scalars, ends)
    }
}

/// The two groups as the engines see them: which trait method each seam calls.
pub trait BlsGroup: BatchCurve {
    fn apply_key_on(
        key: &dyn BlsKeyScale,
        points: &mut [Affine<Self>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError>;
    fn lagrange_on(
        fft: &dyn BlsGroupFft,
        points: &[Affine<Self>],
    ) -> Result<Vec<Affine<Self>>, AccelError>;
    fn msm_on(
        msm: &dyn BlsMsm,
        bases: &[Affine<Self>],
        scalars: &[Fr],
    ) -> Result<Projective<Self>, AccelError>;
    fn mul_sums_on(
        msm: &dyn BlsMsm,
        points: &[Affine<Self>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<Affine<Self>>, AccelError>;
    /// `f` on this thread's ladder state for the group.
    fn with_state<R>(f: impl FnOnce(&mut BatchState<Self::F>) -> R) -> R;
}

impl BlsGroup for g1::Config {
    fn apply_key_on(
        key: &dyn BlsKeyScale,
        points: &mut [Affine<Self>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        key.apply_key_g1(points, first, inc)
    }
    fn lagrange_on(
        fft: &dyn BlsGroupFft,
        points: &[Affine<Self>],
    ) -> Result<Vec<Affine<Self>>, AccelError> {
        fft.lagrange_g1(points)
    }
    fn msm_on(
        msm: &dyn BlsMsm,
        bases: &[Affine<Self>],
        scalars: &[Fr],
    ) -> Result<Projective<Self>, AccelError> {
        msm.msm_g1(bases, scalars)
    }
    fn mul_sums_on(
        msm: &dyn BlsMsm,
        points: &[Affine<Self>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<Affine<Self>>, AccelError> {
        msm.mul_sums_g1(points, scalars, ends)
    }
    fn with_state<R>(f: impl FnOnce(&mut BatchState<RawFq>) -> R) -> R {
        STATE_G1.with_borrow_mut(f)
    }
}

impl BlsGroup for g2::Config {
    fn apply_key_on(
        key: &dyn BlsKeyScale,
        points: &mut [Affine<Self>],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        key.apply_key_g2(points, first, inc)
    }
    fn lagrange_on(
        fft: &dyn BlsGroupFft,
        points: &[Affine<Self>],
    ) -> Result<Vec<Affine<Self>>, AccelError> {
        fft.lagrange_g2(points)
    }
    fn msm_on(
        msm: &dyn BlsMsm,
        bases: &[Affine<Self>],
        scalars: &[Fr],
    ) -> Result<Projective<Self>, AccelError> {
        msm.msm_g2(bases, scalars)
    }
    fn mul_sums_on(
        msm: &dyn BlsMsm,
        points: &[Affine<Self>],
        scalars: &[Fr],
        ends: &[usize],
    ) -> Result<Vec<Affine<Self>>, AccelError> {
        msm.mul_sums_g2(points, scalars, ends)
    }
    fn with_state<R>(f: impl FnOnce(&mut BatchState<RawFq2>) -> R) -> R {
        STATE_G2.with_borrow_mut(f)
    }
}

thread_local! {
    static STATE_G1: std::cell::RefCell<BatchState<RawFq>> = Default::default();
    static STATE_G2: std::cell::RefCell<BatchState<RawFq2>> = Default::default();
}

/// [`batch::mul_sums_in`] on this thread's ladder state, ark points in and out.
fn cpu_mul_sums<P: BlsGroup>(
    op: &'static str,
    points: &[Affine<P>],
    scalars: &[Fr],
    ends: &[usize],
) -> Result<Vec<Affine<P>>, AccelError> {
    if points.len() != scalars.len() {
        return Err(AccelError::Shape {
            op,
            reason: format!("{} points but {} scalars", points.len(), scalars.len()),
        });
    }
    check_ends(op, points.len(), ends)?;
    let raw: Vec<Pt<P::F>> = points.iter().map(raw::<P>).collect();
    let mut out = vec![None; ends.len()];
    P::with_state(|st| batch::mul_sums_in::<P>(st, &raw, scalars, ends, &mut out));
    Ok(out.into_iter().map(P::affine).collect())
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
/// subgroup, or `None`. Checked in one batch with fresh OS randomness, sound to `2^-64`.
pub fn first_outside<P: BlsCurve>(points: &[Affine<P>]) -> Option<usize> {
    subgroup::check::<P, _>(points, &mut subgroup::os_rng())
        .err()
        .map(|e| e.index())
}

fn raw<P: BlsCurve>(p: &Affine<P>) -> Pt<P::F> {
    (!p.infinity).then(|| P::raw_xy(p))
}

/// `P_i *= first * inc^i` in place, `batchApplyKey`, on the CPU: [`apply_key_with`] and
/// [`BlsCeremony`].
pub fn apply_key<P: BlsGroup>(points: &mut [Affine<P>], first: Fr, inc: Fr) {
    apply_key_with(&BlsCeremony, points, first, inc).expect("the CPU engine does not fail")
}

/// `P_i *= first * inc^i` in place on `key`, or on [`crate::ark`]'s literal arithmetic
/// when a point is outside the subgroup.
pub fn apply_key_with<P: BlsGroup>(
    key: &dyn BlsKeyScale,
    points: &mut [Affine<P>],
    first: Fr,
    inc: Fr,
) -> Result<(), AccelError> {
    if first_outside(points).is_some() {
        crate::ark::apply_key(points, first, inc);
        return Ok(());
    }
    P::apply_key_on(key, points, first, inc)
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
pub fn msm<P: BlsGroup>(
    op: &'static str,
    msm: &dyn BlsMsm,
    bases: &[Affine<P>],
    scalars: &[Fr],
) -> Result<Projective<P>, AccelError> {
    if bases.len() != scalars.len() {
        return Err(AccelError::Shape {
            op,
            reason: format!("{} bases but {} scalars", bases.len(), scalars.len()),
        });
    }
    let short = scalars.par_iter().with_min_len(1 << 12).all(below_lambda);
    if short || first_outside(bases).is_none() {
        P::msm_on(msm, bases, scalars)
    } else {
        crate::ark::msm(op, bases, scalars)
    }
}

fn below_lambda(k: &Fr) -> bool {
    let l = k.into_bigint().0;
    l[2] == 0 && l[3] == 0 && (u128::from(l[1]) << 64 | u128::from(l[0])) < GLV_LAMBDA
}

// ---------------------------------------------------------------------------
// The group FFT
// ---------------------------------------------------------------------------

/// A pass task's working memory, kept per rayon worker.
struct Work<F: BlsField> {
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

impl<F: BlsField> Default for Work<F> {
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
/// on the last pass. On G1 the passes go in pairs through [`mix_pass4`]; an odd count
/// leaves the first, which multiplies nothing, on its own.
fn ifft<P: BatchCurve>(a: &mut [Pt<P::F>], w_inv: Fr, size_inv: Fr) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let bits = n.trailing_zeros() as usize;
    bit_reverse(a);
    // `roots[e]` is the inverse primitive `2^e`-th root.
    let mut roots = vec![Fr::one(); bits + 1];
    roots[bits] = w_inv;
    for e in (1..bits).rev() {
        roots[e] = roots[e + 1].square();
    }
    if P::DIMS != 2 {
        for (e, w) in roots.iter().enumerate().skip(1) {
            mix_pass::<P>(a, e as u32, *w, (e == bits).then_some(size_inv));
        }
        return;
    }
    let mut e = 1;
    if bits % 2 == 1 {
        mix_pass::<P>(a, 1, roots[1], (bits == 1).then_some(size_inv));
        e = 2;
    }
    while e < bits {
        mix_pass4::<P>(a, e, roots[e + 1], (e + 1 == bits).then_some(size_inv));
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
/// about a fifth less work; G2's four-part ladders are half as long and keep radix 2. A
/// `scale` multiplies all four outputs, `[s] x0` taking a ladder of its own.
fn mix_pass4<P: BatchCurve>(a: &mut [Pt<P::F>], exp: usize, w: Fr, scale: Option<Fr>) {
    let h = 1usize << (exp - 1);
    let fill = a.len() / 4 / (4 * rayon::current_num_threads().max(1));
    let per_task = prev_power_of_two(fill.clamp(MIN_PER_TASK, BUTTERFLIES_PER_TASK / 2));
    let i4 = w.pow([h as u64]);
    if h <= per_task {
        let groups_per_task = per_task / h;
        a.par_chunks_mut(4 * h * groups_per_task)
            .for_each_init(Work::default, |st, slab| {
                let runs = slab
                    .chunks_mut(4 * h)
                    .map(|g| (quarters(g, h), 0))
                    .collect();
                butterflies4::<P>(st, runs, w, i4, scale)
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
                    butterflies4::<P>(st, vec![([q0, q1, q2, q3], c * per_task)], w, i4, scale)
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

/// One pass at exponent `exp`, `w` the pass's root: `lo, hi <- lo + w^j hi, lo - w^j hi`
/// for the `j`-th butterfly of every group of `2^exp`, both outputs times `s` when `scale`
/// is `Some(s)`. Tasks are sized in butterflies, not groups, so the first pass (a
/// butterfly a group) and the last (one group) both spread.
fn mix_pass<P: BatchCurve>(a: &mut [Pt<P::F>], exp: u32, w: Fr, scale: Option<Fr>) {
    let per_group = 1usize << exp;
    let half = per_group >> 1;
    let fill = a.len() / 2 / (4 * rayon::current_num_threads().max(1));
    let per_task = prev_power_of_two(fill.clamp(MIN_PER_TASK, BUTTERFLIES_PER_TASK));
    if half <= per_task {
        let groups_per_task = per_task / half;
        a.par_chunks_mut(per_group * groups_per_task)
            .for_each_init(Work::default, |st, slab| {
                let runs = slab
                    .chunks_mut(per_group)
                    .map(|group| {
                        let (lo, hi) = group.split_at_mut(half);
                        (lo, hi, 0)
                    })
                    .collect();
                butterflies::<P>(st, runs, w, scale)
            });
    } else {
        a.par_chunks_mut(per_group).for_each(|group| {
            let (lo, hi) = group.split_at_mut(half);
            lo.par_chunks_mut(per_task)
                .zip(hi.par_chunks_mut(per_task))
                .enumerate()
                .for_each_init(Work::default, |st, (c, (lo, hi))| {
                    butterflies::<P>(st, vec![(lo, hi, c * per_task)], w, scale)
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
fn pm_batch<F: BlsField>(st: &mut Work<F>) {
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
fn plus_minus_special<F: BlsField>(u: Pt<F>, t: Pt<F>) -> (Pt<F>, Pt<F>) {
    let neg = |p: Pt<F>| p.map(|[x, y]| [x, y.neg()]);
    match (u, t) {
        (None, t) => (t, neg(t)),
        (u, None) => (u, u),
        (Some(u), Some(t)) => {
            // Same `x`: `t = u` or `t = -u`. No point of either group has `y = 0`.
            let inv = u[1].double().inv();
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
pub fn lagrange_evaluations<P: BlsGroup>(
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
pub fn lagrange_evaluations_with<P: BlsGroup>(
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
    transform(fft, points, in_subgroup)
}

/// [`lagrange_evaluations_with`] with the subgroup verdict on `points` already in hand.
fn transform<P: BlsGroup>(
    fft: &dyn BlsGroupFft,
    points: &[Affine<P>],
    in_subgroup: bool,
) -> Result<Vec<Affine<P>>, CeremonyError> {
    if !in_subgroup {
        return crate::ark::lagrange_evaluations::<Bls12_381, P>(points);
    }
    if points.len() < fft.min_block() {
        return Ok(cpu_transform(points));
    }
    Ok(P::lagrange_on(fft, points)?)
}

/// The CPU's transform of a power-of-two block whose points are all in the subgroup.
fn cpu_transform<P: BatchCurve>(points: &[Affine<P>]) -> Vec<Affine<P>> {
    let n = points.len();
    let domain = DomainOf::<Bls12_381>::new(n).expect("a block of at most 2^32");
    let mut a: Vec<Pt<P::F>> = points.par_iter().map(raw::<P>).collect();
    ifft::<P>(&mut a, domain.group_gen_inv(), domain.size_inv());
    a.par_iter().map(|p| P::affine(*p)).collect()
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
/// Every block's input is a prefix of the section, so the section is read and checked
/// against the subgroup once, the check's fixed cost (a subgroup test per subset sum) not
/// paid again for each of the small blocks.
///
/// The blocks below `fft`'s [`BlsGroupFft::min_block`] are the CPU's, side by side up to
/// [`CONCURRENT_MAX`]; the rest go to `fft` one at a time.
pub fn prepare_section<G>(
    src: &PtauOf<Bls12_381>,
    out: &mut BinFileWriter,
    from: u32,
    to: u32,
    fft: &dyn BlsGroupFft,
) -> Result<(), CeremonyError>
where
    G: Group<Bls12_381>,
    G::Config: BlsGroup,
{
    let power = src.header().power;
    let last = if from == S_TAU_G1 { power + 1 } else { power };
    if last > Fr::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(last));
    }
    let top = 1usize << last;
    let mut points = src.points::<G>(from, 0, if last > power { top - 1 } else { top })?;
    let in_subgroup = first_outside(&points).is_none();
    points.resize(top, Affine::identity());
    out.start_section(to)?;
    // The blocks up to CONCURRENT_MAX run side by side, so the passes of the small ones
    // fill the threads a large one leaves idle at its pass barriers; the larger ones have
    // threads enough alone and go one at a time, keeping the resident set near the top
    // block's.
    let below = (fft.min_block().max(1) - 1)
        .checked_ilog2()
        .map_or(0, |b| b as usize + 1);
    let together = (last as usize + 1)
        .min(CONCURRENT_MAX.trailing_zeros() as usize + 1)
        .min(below);
    let cpu = &BlsCeremony;
    let small: Vec<Vec<Affine<G::Config>>> = (0..together)
        .into_par_iter()
        .map(|p| transform::<G::Config>(cpu, &points[..1usize << p], in_subgroup))
        .collect::<Result<_, _>>()?;
    for block in small {
        G::write_slice(out, &block)?;
    }
    for p in together..=last as usize {
        let block = transform::<G::Config>(fft, &points[..1usize << p], in_subgroup)?;
        G::write_slice(out, &block)?;
    }
    out.end_section()
}

// ---------------------------------------------------------------------------
// groth16 setup
// ---------------------------------------------------------------------------

/// Terms per rayon task in [`compose`], counting a slot that goes to the multiexp as none.
const TERMS_PER_TASK: usize = 4096;

/// Most terms under one ladder in [`compose`]; a larger slot is several sums, since a
/// step of the batch takes as many inversion rounds as its busiest sum has digits there.
const TERMS_PER_SUM: usize = 16;

/// One output point per slot of `groth16 setup`, each the sum of its terms: a coefficient
/// of 1 or -1 an addition, a slot of [`MULTIEXP_MIN_TERMS`] or more one multiexp on `msm`,
/// and the rest [`BlsMsm::mul_sums_g1`] on it, at most [`TERMS_PER_SUM`] terms a sum (the
/// CPU's batched ladders share a sum's doublings). An error is the one of the lowest
/// failing slot. The bases must be in the prime-order subgroup, which setup checks of the
/// whole Lagrange blocks when it opens them.
///
/// The CPU gathers, ladders and sums a task of about [`TERMS_PER_TASK`] terms in one go on
/// each thread. An engine with a [`BlsMsm::batch_terms`] gets the tasks' terms together,
/// that many or more a call: the tasks of a batch are gathered side by side, the batch goes
/// out as one call, and its sums come back to the tasks.
pub fn compose<P, B, S>(
    slots: SlotRange<'_>,
    base: B,
    scalar: S,
    msm: &dyn BlsMsm,
) -> Result<Vec<Affine<P>>, CeremonyError>
where
    P: BlsGroup,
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
    let mut tasks = Vec::new();
    let mut task_terms = Vec::new();
    let (mut from, mut terms) = (0, 0);
    for (i, slot) in slots.iter().enumerate() {
        if slot.len() < MULTIEXP_MIN_TERMS {
            terms += slot.len();
        }
        if terms >= TERMS_PER_TASK {
            tasks.push(from..i + 1);
            task_terms.push(terms);
            (from, terms) = (i + 1, 0);
        }
    }
    if from < slots.len() {
        tasks.push(from..slots.len());
        task_terms.push(terms);
    }
    let mut acc = vec![Projective::<P>::zero(); slots.len()];
    let mut rest = acc.as_mut_slice();
    let mut parts = Vec::with_capacity(tasks.len());
    for t in &tasks {
        let (head, tail) = rest.split_at_mut(t.len());
        parts.push((t.clone(), head));
        rest = tail;
    }
    let minus_one = -Fr::one();
    let gather = |range: Range<usize>| -> Gathered<P> {
        let mut g = Gathered {
            sum: vec![Xyzz::<P::F>::ZERO; range.len()],
            whole: vec![None; range.len()],
            points: Vec::new(),
            scalars: Vec::new(),
            ends: Vec::new(),
            which: Vec::new(),
            range: range.clone(),
        };
        for (k, slot) in slots.sub(range.clone()).iter().enumerate() {
            let i = range.start + k;
            let mut p = Vec::with_capacity(slot.len());
            let mut s = Vec::with_capacity(slot.len());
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
                match P::msm_on(msm, &p, &s) {
                    Ok(sum) => g.whole[k] = Some(sum),
                    Err(e) => fail(i, e.into()),
                }
                continue;
            }
            let start = g.points.len();
            for (q, s) in p.iter().zip(s) {
                if q.infinity || s.is_zero() {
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
            let mut end = start;
            while end < g.points.len() {
                end = (end + TERMS_PER_SUM).min(g.points.len());
                g.ends.push(end);
                g.which.push(k);
            }
        }
        g
    };
    let finish = |mut g: Gathered<P>, out: &[Affine<P>], acc: &mut [Projective<P>]| {
        for (o, &k) in out.iter().zip(&g.which) {
            if !o.infinity {
                let [x, y] = P::raw_xy(o);
                g.sum[k].madd(x, y);
            }
        }
        for (k, (s, whole)) in g.sum.iter().zip(g.whole).enumerate() {
            acc[k] = whole.unwrap_or_else(|| P::projective(s));
        }
    };
    let batch = msm.batch_terms();
    if batch == 0 {
        parts.into_par_iter().for_each(|(range, acc)| {
            let g = gather(range);
            match P::mul_sums_on(msm, &g.points, &g.scalars, &g.ends) {
                Ok(out) => finish(g, &out, acc),
                Err(e) => fail(g.range.start, e.into()),
            }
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
                .map(|(range, _)| gather(range.clone()))
                .collect();
            let (mut points, mut scalars, mut ends) = (Vec::new(), Vec::new(), Vec::new());
            for g in &gathered {
                let base = points.len();
                points.extend_from_slice(&g.points);
                scalars.extend_from_slice(&g.scalars);
                ends.extend(g.ends.iter().map(|e| base + e));
            }
            let out = match P::mul_sums_on(msm, &points, &scalars, &ends) {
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
            gathered
                .into_par_iter()
                .zip(outs)
                .zip(group)
                .for_each(|((g, out), (_, acc))| finish(g, out, acc));
        }
    }
    if let Some((_, e)) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(e);
    }
    Ok(crate::setup::to_affine(&acc))
}

/// What a task of [`compose`] gathered: each slot's sum of its terms of coefficient 1 or
/// -1, the large slots' multiexps, and the terms left to [`BlsMsm::mul_sums_g1`], `ends`
/// and `which` saying which slot each of its sums belongs to.
struct Gathered<P: BlsGroup> {
    range: Range<usize>,
    sum: Vec<Xyzz<P::F>>,
    whole: Vec<Option<Projective<P>>>,
    points: Vec<Affine<P>>,
    scalars: Vec<Fr>,
    ends: Vec<usize>,
    which: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::bls12_381::{g2, G2Projective};
    use snarkrs_field::{AffineRepr, CurveGroup, PrimeGroup};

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
}
