//! `powersoftau prepare phase2`: sections 12 to 15 from sections 2 to 5.
//!
//! This is the expensive command in the whole ceremony, and the reason is one line of
//! ffjavascript. `G.lagrangeEvaluations` (`powersoftau_preparephase2.js:87`) routes to
//! `_fft` with `fnFFTMix = "g1m_fftMix"`, and `build_bn128.js:76` wires that FFT with
//! `opGtimesF = "g1m_timesFr"`. So this is an **inverse FFT over the group**, not over the
//! scalar field: every butterfly twiddle is a full 254-bit point scalar multiplication.
//! [`snarkrs_ntt`] operates on `&mut [Fr]` and cannot express it, which is why the transform
//! lives here rather than there.
//!
//! The output layout is a concatenation of per-power blocks in ascending `p`, each holding
//! `2^p` points, so block `2^k` starts at element `2^k - 1`
//! (`powersoftau_preparephase2.js:56-62`). Section 12 gets one extra block at `power+1`
//! and sections 13 to 15 stop at `power`, which is exactly why `writeHs` can ask section
//! 12 for `2*domainSize` points when `cirPower == power` and the other three are only ever
//! read at the `domainSize` block.
//!
//! Three details that are easy to lose:
//!
//! * **The `power+1` block of section 12 is padded with the point at infinity.** Section 2
//!   holds `2n - 1` points but the block wants `2n`, so snarkjs reads `(nPoints-1)` points
//!   and writes `G1.zeroAffine` into the last slot
//!   (`powersoftau_preparephase2.js:78-81`). That is the *input* to the transform; no
//!   point of the stored block is infinity.
//! * **At `bits == Fr::TWO_ADICITY + 1` the transform splits into two cosets**
//!   (`engine_fft.js:483-497`) and the block comes out as two contiguous halves rather
//!   than interleaved. `writeHs` knows this and reads the second half directly instead of
//!   striding (`zkey_new.js:192-194`), so the two must agree.
//! * **The new header is written with no `ceremonyPower`**, and `writePTauHeader` then
//!   defaults it to `power` (`powersoftau_utils.js:30`). Preparing a `powersoftau
//!   truncate` output therefore *erases* the mark that says it was truncated. Copying the
//!   old `ceremonyPower` through would be the more sensible file, and it would also not be
//!   the file snarkjs writes.
//!
//! # What the transform actually is, once the worker plumbing is removed
//!
//! `_fft` splits the buffer into chunks, runs `fftMix` inside each and `fftJoin` between
//! them, then reassembles. Both are the same decimation-in-time butterfly at different
//! strides (`build_fft.js:657-748` and `:1114-1237`), and the chunking changes nothing
//! about the result, so the whole of it is one in-place radix-2 DIT pass set over a
//! bit-reversed input. The tail is where it gets non-obvious: `fftFinal`
//! (`build_fft.js:1239-1348`) reverses each chunk and scales it by `1/n`, and then the
//! inverse branch of the reassembly rotates the chunks (`engine_fft.js:229-237`). The two
//! together are the textbook identity
//!
//! ```text
//!   ifft(a)[0] = X[0]/n,   ifft(a)[i] = X[n-i]/n
//! ```
//!
//! with `X` the forward transform. Reading either half of that on its own gives an output
//! that is a rotation away from correct, which is a shape a spot check on element 0 does
//! not catch.
//!
//! Everything below the command is BN254's tuned transform. [`prepare_phase2`] runs the
//! command on any [`CeremonyCurve`], whose `prepare_sections` picks the transform: this one
//! on BN254, [`crate::bls`]'s on BLS12-381.

use std::ops::Range;
use std::path::Path;

use ark_ec::short_weierstrass::{Affine, Projective};
use rayon::prelude::*;
use snarkrs_field::raw::{RawFq, RawFq2};
use snarkrs_field::{
    raw::RawField, AffineRepr, Bn254, FftField, Field, Fq, Fq2, Fr, G1Affine, G1Projective,
    G2Affine, One, Zero,
};
use snarkrs_msm::accel::{ifft_ladders, pass_ladders};
use snarkrs_msm::glv::{self, GlvField};
use snarkrs_msm::xyzz::{to_projective, RawCurve, Xyzz};
use snarkrs_msm::{AccelError, GroupFft};

use crate::progress::{prepare_work, Meter, ProgressSink};
use crate::ptau::{
    Ptau, LAGRANGE_SECTIONS, PTAU_MAGIC, S_ALPHA_TAU_G1, S_BETA_TAU_G1, S_CONTRIBUTIONS, S_HEADER,
    S_LAGRANGE_ALPHA_TAU_G1, S_LAGRANGE_BETA_TAU_G1, S_LAGRANGE_TAU_G1, S_LAGRANGE_TAU_G2,
    S_TAU_G1, S_TAU_G2,
};
use crate::spill::{self, Scratch, Source, Spill, SpillGroup};
use crate::write::{BinFileWriter, Region};
use crate::{ptau, threads, CeremonyCurve, CeremonyError, Input, Output, SG1, SG2};
use snarkrs_formats::io::Draft;
use snarkrs_formats::{binfile, FormatError};

/// `createBinFile(newPTauFilename, "ptau", 1, 11)` (`powersoftau_preparephase2.js:29`).
/// Not `PTAU_MAX_VERSION`: that is the highest version this crate will *read*.
const PTAU_VERSION: u32 = 1;

/// Most butterflies per rayon task, which is also the batch [`glv::mul_batch_xyzz`]
/// shares its inversions across: an addition step of that ladder involves the sixth of the
/// batch whose digit is nonzero, so the batch wants to be large. Single thread on an M2
/// Max a G1 multiplication is 35.5 us alone in XYZZ against 44.6, 31.6 and 28.5 us a point
/// in batches of 64, 256 and 1024 (G2: 136 against 70, 57 and 54).
const BUTTERFLIES_PER_TASK: usize = 1024;

/// Below this many butterflies a task multiplies one point at a time instead, which is
/// what a pass too small to give every thread a full batch gets. Where a batch starts to
/// pay differs by group: single thread on an M2 Max, a G1 multiplication is 26.1 us alone
/// against 30.6 and 25.4 a point in batches of 128 and 256, a G2 one 75.8 against 72.8
/// and 54.5 in batches of 32 and 64.
///
/// Where the batch runs eight points a vector it pays much sooner: single thread on a
/// 4-core Xeon with IFMA, a G1 multiplication is 40.5 us alone against 38.6, 26.1 and
/// 18.0 a point in batches of 32, 64 and 128, a G2 one 141.5 against 105.3, 73.3 and
/// 43.8 in batches of 16, 32 and 64.
fn min_batch<F: GlvField>() -> usize {
    match (F::DIMS == 4, glv::batch_is_vectorised::<F>()) {
        (true, true) => 32,
        (false, true) => 64,
        (true, false) => 64,
        (false, false) => 256,
    }
}

/// Butterflies per task on the one-point path. Each one is a point scalar multiplication
/// in the tens of microseconds, so this keeps the task count high enough to balance
/// rather than amortising the fork: at 32 a task is on the order of a millisecond.
const SINGLE_PER_TASK: usize = 32;

/// Points per [`batch_to_affine`] inversion. Montgomery's trick trades one inversion for
/// three multiplications a point, so the batch only has to be long enough that the
/// inversion disappears; past a few hundred it buys nothing and costs residency.
const AFFINE_BATCH: usize = 1024;

/// Largest block [`process_section`] hands to the backend together with its smaller
/// neighbours in one [`PrepareCurve::ifft_many`] call. Blocks above it go one at a time,
/// for two reasons that stop at the same size: one pass of such a block is already a
/// dispatch big enough to fill a device on its own, and the co-submitted blocks are
/// resident together, so the cap is what keeps the resident set near the largest block
/// rather than the whole section.
const COSCHEDULE_MAX: usize = 1 << 18;

/// The coset generator ffjavascript uses for the two-coset split, `nqr^2` with `nqr` the
/// smallest quadratic non-residue (`f1field.js:55`, `build_fft.js:79`). On BN254's `Fr`
/// that is `5^2`.
fn shift() -> Fr {
    Fr::from(25u64)
}

/// The two directions [`RawCurve`] does not carry, because the MSM's bucket loop needs
/// neither: a base field element back into raw limbs, and a single inversion.
///
/// Both are per batch, not per point. `invert` runs once per `AFFINE_BATCH` points and
/// goes through arkworks rather than [`snarkrs_field::raw`], which has no inversion at all.
pub trait PrepareCurve: RawCurve<RF: GlvField> {
    fn raw(f: &Self::BaseField) -> Self::RF;
    fn invert(f: Self::RF) -> Option<Self::RF>;
    /// The one call the transform cannot express generically: [`GroupFft`] has a separate
    /// entry point per group, the same way [`snarkrs_msm::MsmBackend`] does.
    fn ifft(fft: &dyn GroupFft, a: &mut [Xyzz<Self::RF>]) -> Result<(), AccelError>;
    /// [`PrepareCurve::ifft`] counted: see [`GroupFft::ifft_g1_counted`].
    fn ifft_counted(
        fft: &dyn GroupFft,
        a: &mut [Xyzz<Self::RF>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        Self::ifft(fft, a)?;
        done(ifft_ladders(a.len()));
        Ok(())
    }
    /// [`PrepareCurve::ifft`] over several blocks in one call, so a device backend can
    /// co-schedule them. See [`GroupFft::ifft_g1_many`].
    fn ifft_many(
        fft: &dyn GroupFft,
        blocks: &mut [&mut [Xyzz<Self::RF>]],
    ) -> Result<(), AccelError>;
    /// The section read and write, which [`Ptau`] and [`BinFileWriter`] also split per
    /// group. Carried here so `process_section` is one function rather than a pair.
    fn read_points(
        src: &Ptau<Bn254>,
        id: u32,
        n: usize,
    ) -> Result<Vec<Affine<Self>>, CeremonyError>;
    fn write_block(out: &mut BinFileWriter, block: &[Affine<Self>]) -> Result<(), CeremonyError>;
    /// Bytes of one point on disk.
    const SG: usize;
    /// One point from its bytes on disk, for the blocks decoded straight into [`Xyzz`].
    fn decode(b: &[u8]) -> Result<Affine<Self>, FormatError>;
    /// One point into its bytes on disk.
    fn encode(p: &Affine<Self>, out: &mut [u8]);
}

impl PrepareCurve for snarkrs_field::g1::Config {
    #[inline(always)]
    fn raw(f: &Fq) -> RawFq {
        RawFq::from_fq(f)
    }
    fn invert(f: RawFq) -> Option<RawFq> {
        f.to_fq().inverse().map(|i| RawFq::from_fq(&i))
    }
    fn ifft(fft: &dyn GroupFft, a: &mut [Xyzz<RawFq>]) -> Result<(), AccelError> {
        fft.ifft_g1(a)
    }
    fn ifft_counted(
        fft: &dyn GroupFft,
        a: &mut [Xyzz<RawFq>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        fft.ifft_g1_counted(a, done)
    }
    fn ifft_many(fft: &dyn GroupFft, blocks: &mut [&mut [Xyzz<RawFq>]]) -> Result<(), AccelError> {
        fft.ifft_g1_many(blocks)
    }
    fn read_points(src: &Ptau<Bn254>, id: u32, n: usize) -> Result<Vec<G1Affine>, CeremonyError> {
        src.g1_points(id, 0, n)
    }
    fn write_block(out: &mut BinFileWriter, block: &[G1Affine]) -> Result<(), CeremonyError> {
        out.write_g1_slice::<Bn254>(block)
    }
    const SG: usize = SG1;
    fn decode(b: &[u8]) -> Result<G1Affine, FormatError> {
        binfile::g1::<Bn254>(b)
    }
    fn encode(p: &G1Affine, out: &mut [u8]) {
        crate::write::g1_lem_into::<Bn254>(p, out);
    }
}

impl PrepareCurve for snarkrs_field::g2::Config {
    #[inline(always)]
    fn raw(f: &Fq2) -> RawFq2 {
        RawFq2::from_fq2(f)
    }
    fn invert(f: RawFq2) -> Option<RawFq2> {
        f.to_fq2().inverse().map(|i| RawFq2::from_fq2(&i))
    }
    fn ifft(fft: &dyn GroupFft, a: &mut [Xyzz<RawFq2>]) -> Result<(), AccelError> {
        fft.ifft_g2(a)
    }
    fn ifft_counted(
        fft: &dyn GroupFft,
        a: &mut [Xyzz<RawFq2>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        fft.ifft_g2_counted(a, done)
    }
    fn ifft_many(fft: &dyn GroupFft, blocks: &mut [&mut [Xyzz<RawFq2>]]) -> Result<(), AccelError> {
        fft.ifft_g2_many(blocks)
    }
    fn read_points(src: &Ptau<Bn254>, id: u32, n: usize) -> Result<Vec<G2Affine>, CeremonyError> {
        src.g2_points(id, 0, n)
    }
    fn write_block(out: &mut BinFileWriter, block: &[G2Affine]) -> Result<(), CeremonyError> {
        out.write_g2_slice::<Bn254>(block)
    }
    const SG: usize = SG2;
    fn decode(b: &[u8]) -> Result<G2Affine, FormatError> {
        binfile::g2::<Bn254>(b)
    }
    fn encode(p: &G2Affine, out: &mut [u8]) {
        crate::write::g2_lem_into::<Bn254>(p, out);
    }
}

// ---------------------------------------------------------------------------
// The primitive a GPU kernel replaces
// ---------------------------------------------------------------------------

/// `[k] p`, the butterfly twiddle, and the one operation this whole file exists to run
/// `n log n` times.
///
/// This is `g1m_timesFr` / `g2m_timesFr`, which is `frm_fromMontgomery` followed by
/// `g1m_timesScalar` (`build_bn128.js:60-76`): the scalar leaves Montgomery form and the
/// multiplication is an ordinary variable-base one. Nothing in the transform constrains
/// *how* it is done, only that the answer is `[k] p`, so a Metal or CUDA kernel replaces
/// exactly this function and nothing around it.
///
/// Kept generic over the coordinate field rather than over the curve: G1 and G2 differ
/// only in which field the [`Xyzz`] coordinates live in, and the GPU port wants the same.
/// The CPU path is [`glv::mul`], two interleaved 127-bit wNAF ladders over `p` and its
/// endomorphism image, half the doublings of a plain 254-bit one.
#[inline]
pub fn point_times_fr<F: GlvField>(p: &Xyzz<F>, k: &Fr) -> Xyzz<F> {
    glv::mul(p, k)
}

/// `-p`. Negating `y` alone is correct in XYZZ for the same reason it is in Jacobian, and
/// it leaves the identity (`zz == 0`) alone because its `y` is already zero.
#[inline(always)]
fn negated<F: RawField>(p: &Xyzz<F>) -> Xyzz<F> {
    Xyzz { y: p.y.neg(), ..*p }
}

// ---------------------------------------------------------------------------
// Batch projective to affine
// ---------------------------------------------------------------------------

/// Montgomery's trick over a whole vector: one field inversion per `AFFINE_BATCH`
/// points instead of one per point.
///
/// XYZZ needs both `ZZ^-1` and `ZZZ^-1`, which looks like two inversions a point until
/// you invert their product: `t = ZZ*ZZZ`, and then `ZZ^-1 = ZZZ*t^-1` and
/// `ZZZ^-1 = ZZ*t^-1`. So one accumulator entry a point, the same as Jacobian.
pub fn batch_to_affine<P: PrepareCurve>(points: &[Xyzz<P::RF>]) -> Vec<Affine<P>> {
    let mut out = vec![Affine::<P>::identity(); points.len()];
    out.par_chunks_mut(AFFINE_BATCH)
        .zip(points.par_chunks(AFFINE_BATCH))
        .for_each(|(out, batch)| batch_to_affine_serial::<P>(batch, out));
    out
}

pub(crate) fn batch_to_affine_serial<P: PrepareCurve>(
    points: &[Xyzz<P::RF>],
    out: &mut [Affine<P>],
) {
    // `prefix[i]` is the product of every `t` before `i`, skipping the points at infinity
    // so a zero never enters the accumulator.
    let mut prefix = Vec::with_capacity(points.len());
    let mut acc = P::RF::ONE;
    for p in points {
        prefix.push(acc);
        if !p.is_zero() {
            acc = acc.mul(p.zz.mul(p.zzz));
        }
    }
    // A product of nonzero field elements, or `ONE` when every point was infinity.
    let mut inv = P::invert(acc).expect("product of nonzero field elements is invertible");

    for i in (0..points.len()).rev() {
        let p = &points[i];
        if p.is_zero() {
            out[i] = Affine::<P>::identity();
            continue;
        }
        let t = p.zz.mul(p.zzz);
        let t_inv = inv.mul(prefix[i]);
        inv = inv.mul(t);
        let x = p.x.mul(p.zzz).mul(t_inv);
        let y = p.y.mul(p.zz).mul(t_inv);
        out[i] = Affine::new_unchecked(P::field_back(x), P::field_back(y));
    }
}

// ---------------------------------------------------------------------------
// The transform
// ---------------------------------------------------------------------------

/// `ROOTs[j]`, the primitive `2^j`-th root of unity, for `j = 0..=bits`
/// (`build_fft.js:44-63`). ffjavascript builds the table downward from `nqr^rem`; that
/// value is arkworks' `TWO_ADIC_ROOT_OF_UNITY`, and the downward recurrence is the same
/// squaring, so the tables agree entry for entry (pinned in `tests/prepare.rs`).
fn root_table(bits: u32) -> Vec<Fr> {
    let mut roots = vec![Fr::one(); bits as usize + 1];
    let mut root = Fr::TWO_ADIC_ROOT_OF_UNITY;
    for _ in bits..Fr::TWO_ADICITY {
        root.square_in_place();
    }
    for j in (1..=bits as usize).rev() {
        roots[j] = root;
        root.square_in_place();
    }
    roots
}

fn bit_reverse<T>(a: &mut [T], bits: u32) {
    if bits == 0 {
        return;
    }
    for i in 0..a.len() {
        let r = (i as u32).reverse_bits() >> (u32::BITS - bits);
        if i < r as usize {
            a.swap(i, r as usize);
        }
    }
}

/// One `fftMix` pass at exponent `exp`, with `w` the primitive `2^exp`-th root.
///
/// snarkjs walks `W` forward one multiply at a time, which is serial by construction. The
/// same twiddle sequence is recovered here per task from `w^first`, so a task can start
/// anywhere in the group without replaying the ones before it.
///
/// `scale`, when given, multiplies both outputs of every butterfly: the last pass carries
/// the transform's `1/n` this way (see [`ifft`]). `done` is told the butterflies of each
/// task as it ends.
fn mix_pass<F: GlvField>(
    a: &mut [Xyzz<F>],
    exp: u32,
    w: Fr,
    scale: Option<Fr>,
    done: &(dyn Fn(usize) + Sync),
) {
    let per_group = 1usize << exp;
    let half = per_group >> 1;
    // Batches only where every thread still gets four of at least `min_batch`; a smaller
    // pass keeps the one-point path in tasks of SINGLE_PER_TASK, fine enough that the
    // efficiency cores do not set its pace.
    let fill = a.len() / 2 / (4 * rayon::current_num_threads());
    let batched = fill >= min_batch::<F>();
    let per_task = if batched {
        prev_power_of_two(fill.min(BUTTERFLIES_PER_TASK))
    } else {
        SINGLE_PER_TASK
    };
    #[allow(clippy::type_complexity)]
    let run = |st: &mut glv::BatchState<F>, runs: Vec<(&mut [Xyzz<F>], &mut [Xyzz<F>], usize)>| {
        if batched {
            butterflies(st, runs, w, scale)
        } else {
            for (lo, hi, first) in runs {
                butterflies_each(lo, hi, w, first, scale);
            }
        }
    };
    // Tasks are sized in butterflies, not in groups: the first pass has one butterfly per
    // group and the last has one group, so splitting on either alone leaves a pass serial.
    if half <= per_task {
        let groups_per_task = per_task / half;
        a.par_chunks_mut(per_group * groups_per_task).for_each_init(
            glv::BatchState::default,
            |st, slab| {
                let n = slab.len() / 2;
                run(
                    st,
                    slab.chunks_mut(per_group)
                        .map(|group| {
                            let (lo, hi) = group.split_at_mut(half);
                            (lo, hi, 0)
                        })
                        .collect(),
                );
                done(n);
            },
        );
    } else {
        // The groups in parallel as well as the tasks inside each: a pass with a few large
        // groups, 64 groups of 4096 say, is otherwise a few tasks at a time.
        a.par_chunks_mut(per_group).for_each(|group| {
            let (lo, hi) = group.split_at_mut(half);
            lo.par_chunks_mut(per_task)
                .zip(hi.par_chunks_mut(per_task))
                .enumerate()
                .for_each_init(glv::BatchState::default, |st, (c, (lo, hi))| {
                    let n = lo.len();
                    run(st, vec![(lo, hi, c * per_task)]);
                    done(n);
                });
        });
    }
}

fn prev_power_of_two(x: usize) -> usize {
    1 << (usize::BITS - 1 - x.leading_zeros())
}

/// [`butterflies`] one point at a time in XYZZ, for passes too small to batch.
fn butterflies_each<F: GlvField>(
    lo: &mut [Xyzz<F>],
    hi: &mut [Xyzz<F>],
    w: Fr,
    first: usize,
    scale: Option<Fr>,
) {
    let mut tw = w.pow([first as u64]);
    if let Some(s) = scale {
        tw *= s;
    }
    for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
        let t = if tw.is_one() {
            *v
        } else {
            point_times_fr(v, &tw)
        };
        if let Some(s) = scale {
            *u = point_times_fr(u, &s);
        }
        let mut sum = *u;
        sum.add_assign(&t);
        let mut diff = *u;
        diff.add_assign(&negated(&t));
        *u = sum;
        *v = diff;
        tw *= w;
    }
}

/// `lo[i], hi[i] <- lo[i] + w^(first+i) hi[i], lo[i] - w^(first+i) hi[i]` over every run,
/// both outputs times `s` when `scale` is `Some(s)`.
///
/// The `w^0` case is skipped rather than multiplied. snarkjs does the multiplication, but
/// `[1]P == P`, and at exponent 1 it is every butterfly in the pass. A scaled butterfly
/// is `[s] lo[i] +- [s w^j] hi[i]`: two multiplications for two scaled outputs, where
/// scaling after the pass would cost those two on top of the twiddle.
///
/// Every multiplication of the call goes through one [`glv::mul_batch_xyzz`], whose
/// outputs are affine, so the sum and difference are mixed additions.
#[allow(clippy::type_complexity)]
fn butterflies<F: GlvField>(
    st: &mut glv::BatchState<F>,
    mut runs: Vec<(&mut [Xyzz<F>], &mut [Xyzz<F>], usize)>,
    w: Fr,
    scale: Option<Fr>,
) {
    let mut vs = Vec::new();
    let mut ks = Vec::new();
    let mut twiddled = Vec::new();
    for (_, hi, first) in &runs {
        let mut tw = w.pow([*first as u64]);
        if let Some(s) = scale {
            tw *= s;
        }
        for v in hi.iter() {
            let one = tw.is_one();
            twiddled.push(!one);
            if !one {
                vs.push(*v);
                ks.push(tw);
            }
            tw *= w;
        }
    }
    let mut ts = vec![Xyzz::ZERO; vs.len()];
    glv::mul_batch_xyzz_in(st, &vs, &ks, &mut ts);
    let mut us = Vec::new();
    if let Some(s) = scale {
        let lo: Vec<Xyzz<F>> = runs
            .iter()
            .flat_map(|(lo, _, _)| lo.iter().copied())
            .collect();
        us = vec![Xyzz::ZERO; lo.len()];
        glv::mul_batch_xyzz_in(st, &lo, &vec![s; lo.len()], &mut us);
    }

    let (mut k, mut j) = (0, 0);
    for (lo, hi, _) in runs.iter_mut() {
        for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
            if scale.is_some() {
                *u = us[j];
            }
            let mut sum = *u;
            let mut diff = *u;
            if twiddled[j] {
                // Affine: a mixed addition each.
                let t = &ts[k];
                k += 1;
                if !t.is_zero() {
                    sum.madd(t.x, t.y);
                    diff.madd(t.x, t.y.neg());
                }
            } else {
                sum.add_assign(v);
                diff.add_assign(&negated(v));
            }
            *u = sum;
            *v = diff;
            j += 1;
        }
    }
}

/// The passes at `exp` and `exp + 1` as one radix-4 pass, with `w` the primitive
/// `2^(exp+1)`-th root; `None` if they are too small to batch, for the caller to run one
/// at a time instead.
///
/// With `h = 2^(exp-1)`, `v = w^j` and `i = w^h` (a fourth root of unity), the two passes
/// take `x0..x3 = a[g+j], a[g+j+h], a[g+j+2h], a[g+j+3h]` to
///
/// ```text
///   A = [v^2] x1,   B = [v] x2 + [v^3] x3,   C = [v i] x2 - [v^3 i] x3
///   x0 + A + B,   x0 - A + C,   x0 + A - B,   x0 - A - C
/// ```
///
/// which is three ladders for four points where the two passes take four: `B` and `C`
/// are sums of two products, and two products under one ladder share its doublings
/// ([`glv::mul_sum_batch_xyzz_in`]). On G1, where the doublings are most of a
/// multiplication, that is about a twelfth less work; on G2, whose additions weigh more,
/// a sum of two costs nearly two products and this gains nothing, so G2 keeps radix 2.
///
/// `scale` multiplies all four outputs, `[s] x0` taking a ladder of its own. `done` is told
/// the butterflies of each task as it ends, of one of its two passes.
fn mix_pass4<F: GlvField>(
    a: &mut [Xyzz<F>],
    exp: u32,
    w: Fr,
    scale: Option<Fr>,
    done: &(dyn Fn(usize) + Sync),
) -> Option<()> {
    let h = 1usize << (exp - 1);
    let fill = a.len() / 4 / (4 * rayon::current_num_threads());
    if F::DIMS != 2 || fill < min_batch::<F>() {
        return None;
    }
    let per_task = prev_power_of_two(fill.min(BUTTERFLIES_PER_TASK));
    let i4 = w.pow([h as u64]);
    let run = |st: &mut glv::BatchState<F>, runs: Vec<([&mut [Xyzz<F>]; 4], usize)>| {
        butterflies4(st, runs, w, i4, scale)
    };
    if h <= per_task {
        let groups_per_task = per_task / h;
        a.par_chunks_mut(4 * h * groups_per_task).for_each_init(
            glv::BatchState::default,
            |st, slab| {
                let n = slab.len() / 2;
                run(
                    st,
                    slab.chunks_mut(4 * h)
                        .map(|g| (quarters(g, h), 0))
                        .collect(),
                );
                done(n);
            },
        );
    } else {
        a.par_chunks_mut(4 * h).for_each(|group| {
            let [q0, q1, q2, q3] = quarters(group, h);
            q0.par_chunks_mut(per_task)
                .zip(q1.par_chunks_mut(per_task))
                .zip(q2.par_chunks_mut(per_task))
                .zip(q3.par_chunks_mut(per_task))
                .enumerate()
                .for_each_init(glv::BatchState::default, |st, (c, (((q0, q1), q2), q3))| {
                    let n = 2 * q0.len();
                    run(st, vec![([q0, q1, q2, q3], c * per_task)]);
                    done(n);
                });
        });
    }
    Some(())
}

fn quarters<T>(g: &mut [T], h: usize) -> [&mut [T]; 4] {
    let (q0, rest) = g.split_at_mut(h);
    let (q1, rest) = rest.split_at_mut(h);
    let (q2, q3) = rest.split_at_mut(h);
    [q0, q1, q2, q3]
}

/// [`mix_pass4`]'s butterflies over every run, `([x0, x1, x2, x3], first j)`. Every
/// ladder of the call goes through two batches, the single products and the sums.
fn butterflies4<F: GlvField>(
    st: &mut glv::BatchState<F>,
    mut runs: Vec<([&mut [Xyzz<F>]; 4], usize)>,
    w: Fr,
    i4: Fr,
    scale: Option<Fr>,
) {
    let s = scale.unwrap_or(Fr::one());
    let (mut one_p, mut one_k) = (Vec::new(), Vec::new());
    let (mut two_p, mut two_k) = (Vec::new(), Vec::new());
    for ([x0, x1, x2, x3], first) in &runs {
        let mut v = w.pow([*first as u64]);
        for k in 0..x0.len() {
            if v.is_one() && scale.is_none() {
                // j = 0: A = x1 and B = x2 + x3 need no product, C = [i] (x2 - x3) one.
                let mut d = x2[k];
                d.add_assign(&negated(&x3[k]));
                one_p.push(d);
                one_k.push(i4);
            } else {
                let (v2, v3) = (v * v, v * v * v);
                if scale.is_some() {
                    one_p.push(x0[k]);
                    one_k.push(s);
                }
                one_p.push(x1[k]);
                one_k.push(s * v2);
                two_p.extend([x2[k], x3[k], x2[k], x3[k]]);
                two_k.extend([s * v, s * v3, s * v * i4, -(s * v3 * i4)]);
            }
            v *= w;
        }
    }
    let mut one = vec![Xyzz::ZERO; one_p.len()];
    glv::mul_batch_xyzz_in(st, &one_p, &one_k, &mut one);
    let mut two = vec![Xyzz::ZERO; two_p.len() / 2];
    glv::mul_sum_batch_xyzz_in(st, &two_p, &two_k, 2, &mut two);

    // `p + q` and `p - q`, `q` affine (a mixed addition, the identity skipped) or not.
    let pm = |p: &Xyzz<F>, q: &Xyzz<F>, affine: bool| {
        let (mut plus, mut minus) = (*p, *p);
        if affine {
            if !q.is_zero() {
                plus.madd(q.x, q.y);
                minus.madd(q.x, q.y.neg());
            }
        } else {
            plus.add_assign(q);
            minus.add_assign(&negated(q));
        }
        (plus, minus)
    };
    let (mut o, mut t) = (0, 0);
    for ([x0, x1, x2, x3], first) in runs.iter_mut() {
        let mut v = w.pow([*first as u64]);
        for k in 0..x0.len() {
            let (p, m, b, c, affine_b);
            if v.is_one() && scale.is_none() {
                (p, m) = pm(&x0[k], &x1[k], false);
                let mut sum = x2[k];
                sum.add_assign(&x3[k]);
                (b, c, affine_b) = (sum, one[o], false);
                o += 1;
            } else {
                let base = if scale.is_some() {
                    o += 1;
                    one[o - 1]
                } else {
                    x0[k]
                };
                (p, m) = pm(&base, &one[o], true);
                o += 1;
                (b, c, affine_b) = (two[t], two[t + 1], true);
                t += 2;
            }
            let (z0, z2) = pm(&p, &b, affine_b);
            let (z1, z3) = pm(&m, &c, true);
            x0[k] = z0;
            x1[k] = z1;
            x2[k] = z2;
            x3[k] = z3;
            v *= w;
        }
    }
}

/// In-place inverse FFT over the group. `a.len()` must be a power of two no larger than
/// `2^Fr::TWO_ADICITY`; the caller has already checked both.
///
/// This is the whole of what a [`GroupFft`] backend replaces, which is why it is one
/// function taking one slice: every pass is here and nothing else is. `done` is told the
/// ladders of each task as it ends, [`ifft_ladders`] in all.
pub(crate) fn ifft<F: GlvField>(a: &mut [Xyzz<F>], done: &(dyn Fn(u64) + Sync)) {
    let n = a.len();
    ifft_each(a, n, done)
}

/// [`ifft`] of every block of `n` in `a`, in place, as one set of passes over all of `a`.
/// A pass's groups are at most `n` long and `n` divides every block's start, so no group
/// crosses from one block into the next, and the passes batch over the whole of `a` however
/// short the blocks are: the out-of-core transform's columns are 2^10 or so, and alone each
/// would take a pass's batched ladder down to a few hundred points.
pub(crate) fn ifft_each<F: GlvField>(a: &mut [Xyzz<F>], n: usize, done: &(dyn Fn(u64) + Sync)) {
    if n <= 1 {
        return;
    }
    let bits = n.trailing_zeros();
    a.par_chunks_mut(n).for_each(|b| bit_reverse(b, bits));
    let roots = root_table(bits);
    // `fftFinal` plus the inverse reassembly: scale by `1/n` and reverse everything but
    // element 0. See the module doc for why splitting these apart produces an answer that
    // is off by a rotation and still looks plausible. The scale rides on the last pass,
    // which already multiplies half its inputs, so it costs `n/2` multiplications on top
    // of the transform rather than `n`.
    let size_inv = Fr::from(n as u64)
        .inverse()
        .expect("a power of two is a unit mod r");
    let pass = |exp: u32| move |n: usize| done(pass_ladders(n, exp, bits));
    // Passes in pairs ending at the last, through `mix_pass4` where it takes them; an odd
    // count leaves the first pass, which multiplies nothing, on its own.
    let mut exp = 1;
    if bits % 2 == 1 {
        mix_pass(a, 1, roots[1], (bits == 1).then_some(size_inv), &pass(1));
        exp = 2;
    }
    while exp < bits {
        let scale = (exp + 1 == bits).then_some(size_inv);
        let (first, second) = (pass(exp), pass(exp + 1));
        let both = |n: usize| {
            first(n);
            second(n);
        };
        if mix_pass4(a, exp, roots[exp as usize + 1], scale, &both).is_none() {
            mix_pass(a, exp, roots[exp as usize], None, &first);
            mix_pass(a, exp + 1, roots[exp as usize + 1], scale, &second);
        }
        exp += 2;
    }
    a.par_chunks_mut(n).for_each(|b| b[1..].reverse());
}

/// One block, to the backend or to the CPU.
///
/// The crossover is the backend's own number, not this file's: a block below
/// [`GroupFft::min_block`] is a transform a device loses on, and those blocks are the same
/// short handful whatever the power, so routing them home costs nothing to measure and
/// nothing to get slightly wrong.
fn ifft_block<P: PrepareCurve>(
    fft: &dyn GroupFft,
    a: &mut [Xyzz<P::RF>],
    meter: &Meter<'_>,
) -> Result<(), CeremonyError> {
    if a.len() >= fft.min_block() {
        P::ifft_counted(fft, a, &|n| meter.add(n))?;
    } else {
        ifft(a, &|n| meter.add(n));
    }
    Ok(())
}

/// `prepareLagrangeEvaluation` (`build_fft.js:991-1113`), the elementwise preamble of the
/// two-coset split.
///
/// With `m = a.len()/2`, `S = shift^m` and `c = 1/(1 - S)`, for every `i < m`:
///
/// ```text
///   t0[i], t1[i]  <-  c (t1[i] - S t0[i]),   c s^-i (t0[i] - t1[i])
/// ```
///
/// Feeding it `t0[i] = tau^i`, `t1[i] = tau^(m+i)` and running an inverse FFT over each
/// half leaves the Lagrange basis of the double domain `H` union `shift*H` evaluated at
/// `tau`: the first half over `H`, the second over `shift*H`. That is the identity the
/// unit test below checks, since no `power` this crate will ever see reaches the
/// `bits == TWO_ADICITY + 1` gate that puts this on the real path.
fn lagrange_split<F: GlvField>(a: &mut [Xyzz<F>]) {
    let m = a.len() / 2;
    let (t0, t1) = a.split_at_mut(m);
    lagrange_split_at(t0, t1, 0, m);
}

/// Ladders a block of `n` past [`lagrange_split`] counts for beside its halves' transforms:
/// a third of the ones the split runs, for the total to be [`ifft_ladders`] as any block's.
fn split_ladders(n: usize) -> u64 {
    ifft_ladders(n) - 2 * ifft_ladders(n / 2)
}

/// [`lagrange_split`] over `t0[i] = a[first + i]` and `t1[i] = a[m + first + i]` of a block
/// of `2m`, for a block split a chunk at a time.
fn lagrange_split_at<F: GlvField>(t0: &mut [Xyzz<F>], t1: &mut [Xyzz<F>], first: usize, m: usize) {
    let shift_to_m = shift().pow([m as u64]);
    let s_const = (Fr::one() - shift_to_m)
        .inverse()
        .expect("shift^m is not 1 at m = 2^k for k <= TWO_ADICITY");
    let shift_inv = shift().inverse().expect("shift is nonzero");

    t0.par_chunks_mut(BUTTERFLIES_PER_TASK)
        .zip(t1.par_chunks_mut(BUTTERFLIES_PER_TASK))
        .enumerate()
        .for_each(|(c, (t0, t1))| {
            let mut w = s_const * shift_inv.pow([(first + c * BUTTERFLIES_PER_TASK) as u64]);
            for (x, y) in t0.iter_mut().zip(t1.iter_mut()) {
                let mut u = *y;
                u.add_assign(&negated(&point_times_fr(x, &shift_to_m)));
                let mut d = *x;
                d.add_assign(&negated(y));
                *x = point_times_fr(&u, &s_const);
                *y = point_times_fr(&d, &w);
                w *= shift_inv;
            }
        });
}

/// `G.lagrangeEvaluations` (`engine_fft.js:466-518`) over one block.
fn lagrange_evaluations<P: PrepareCurve>(
    points: &[Affine<P>],
    fft: &dyn GroupFft,
    meter: &Meter<'_>,
) -> Result<Vec<Affine<P>>, CeremonyError> {
    let n = points.len();
    if !n.is_power_of_two() {
        return Err(CeremonyError::BadParams(format!(
            "lagrange evaluations need a power-of-two block, got {n} points"
        )));
    }
    let bits = n.trailing_zeros();
    if bits > Fr::TWO_ADICITY + 1 {
        return Err(CeremonyError::CircuitTooBig(bits));
    }

    let mut a: Vec<Xyzz<P::RF>> = points.par_iter().map(xyzz_from_affine::<P>).collect();
    lagrange_in_place::<P>(fft, &mut a, meter)?;
    Ok(batch_to_affine::<P>(&a))
}

/// [`lagrange_evaluations`] on a block already in [`Xyzz`], in place. The length has been
/// checked.
fn lagrange_in_place<P: PrepareCurve>(
    fft: &dyn GroupFft,
    a: &mut [Xyzz<P::RF>],
    meter: &Meter<'_>,
) -> Result<(), CeremonyError> {
    let n = a.len();
    if n.trailing_zeros() <= Fr::TWO_ADICITY {
        ifft_block::<P>(fft, a, meter)?;
    } else {
        lagrange_split(a);
        meter.add(split_ladders(n));
        let (t0, t1) = a.split_at_mut(n / 2);
        // Serial rather than `rayon::join`, because the two halves would otherwise submit
        // to the same device at once. This branch needs `bits == TWO_ADICITY + 1` and no
        // ptau this crate will ever see reaches it.
        ifft_block::<P>(fft, t0, meter)?;
        ifft_block::<P>(fft, t1, meter)?;
    }
    Ok(())
}

#[inline]
fn xyzz_from_affine<P: PrepareCurve>(p: &Affine<P>) -> Xyzz<P::RF> {
    if p.is_zero() {
        return Xyzz::ZERO;
    }
    let (x, y) = P::raw_xy(p);
    Xyzz {
        x,
        y,
        zz: P::RF::ONE,
        zzz: P::RF::ONE,
    }
}

/// Jacobian into XYZZ: `ZZ = Z^2`, `ZZZ = Z^3` reproduces both `x = X/Z^2 = X/ZZ` and
/// `y = Y/Z^3 = Y/ZZZ` and satisfies the `ZZ^3 == ZZZ^2` invariant, so no coordinate
/// moves. Two multiplications, no inversion.
#[inline]
fn xyzz_from_projective<P: PrepareCurve>(p: &Projective<P>) -> Xyzz<P::RF> {
    if p.z.is_zero() {
        return Xyzz::ZERO;
    }
    let z = P::raw(&p.z);
    let zz = z.sqr();
    Xyzz {
        x: P::raw(&p.x),
        y: P::raw(&p.y),
        zz,
        zzz: zz.mul(z),
    }
}

// ---------------------------------------------------------------------------
// Public transforms
// ---------------------------------------------------------------------------

/// For a transform outside the command, which nobody is told of.
fn unmetered() -> Meter<'static> {
    static NONE: ProgressSink = ProgressSink::none();
    Meter {
        sink: &NONE,
        g2: false,
    }
}

/// The Lagrange evaluations of one block of G1 points: an inverse FFT over the group,
/// including the two-coset split at `bits == Fr::TWO_ADICITY + 1`.
///
/// `points.len()` must be a power of two. Above `2^(TWO_ADICITY + 1)` there is no root of
/// unity to build from, and that is [`CeremonyError::CircuitTooBig`].
pub fn lagrange_evaluations_g1(
    points: &[G1Affine],
    fft: &dyn GroupFft,
) -> Result<Vec<G1Affine>, CeremonyError> {
    lagrange_evaluations::<snarkrs_field::g1::Config>(points, fft, &unmetered())
}

/// [`lagrange_evaluations_g1`] over G2, for section 13.
pub fn lagrange_evaluations_g2(
    points: &[G2Affine],
    fft: &dyn GroupFft,
) -> Result<Vec<G2Affine>, CeremonyError> {
    lagrange_evaluations::<snarkrs_field::g2::Config>(points, fft, &unmetered())
}

/// In-place radix-2 inverse FFT over G1, twiddles applied as scalar multiplications.
///
/// Projective in and out because the butterflies are additions and the caller batches back
/// to affine once, not `2^p` times.
pub fn group_ifft_g1(a: &mut [G1Projective], fft: &dyn GroupFft) -> Result<(), CeremonyError> {
    group_ifft::<snarkrs_field::g1::Config>(a, fft)
}

fn group_ifft<P: PrepareCurve>(
    a: &mut [Projective<P>],
    fft: &dyn GroupFft,
) -> Result<(), CeremonyError> {
    let n = a.len();
    if !n.is_power_of_two() {
        return Err(CeremonyError::BadParams(format!(
            "group ifft needs a power-of-two length, got {n}"
        )));
    }
    if n.trailing_zeros() > Fr::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(n.trailing_zeros()));
    }
    let mut work: Vec<Xyzz<P::RF>> = a.par_iter().map(xyzz_from_projective::<P>).collect();
    ifft_block::<P>(fft, &mut work, &unmetered())?;
    a.par_iter_mut()
        .zip(work.par_iter())
        .for_each(|(out, p)| *out = to_projective::<P>(p));
    Ok(())
}

// ---------------------------------------------------------------------------
// The command
// ---------------------------------------------------------------------------

/// Element count of a prepared section, given `power`: `2^(power+2) - 1` for section 12,
/// which carries the extra `power+1` block, and `2^(power+1) - 1` for 13, 14 and 15.
pub fn prepared_element_count(section: u32, power: u32) -> Option<usize> {
    if !LAGRANGE_SECTIONS.contains(&section) {
        return None;
    }
    ptau::expected_section_elements(section, power).map(|n| n as usize)
}

/// How much RAM `prepare phase2` may hold, and who hears how far it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepareOptions {
    /// A block that would not fit this limit in RAM is transformed through a scratch file
    /// instead ([`crate::spill`]). The bytes are the same either way.
    /// [`Spill::from_env`] by default.
    pub spill: Spill,
    /// Told how far the command is. None by default.
    pub progress: ProgressSink,
}

impl Default for PrepareOptions {
    fn default() -> Self {
        Self {
            spill: Spill::from_env(),
            progress: ProgressSink::default(),
        }
    }
}

impl PrepareOptions {
    /// `spill` and nothing else.
    pub(crate) fn spilling(spill: &Spill) -> Self {
        Self {
            spill: spill.clone(),
            progress: ProgressSink::default(),
        }
    }
}

/// Run the whole command on `C` under `options`: read sections 2 to 5, write 12 to 15, and
/// copy everything else through. The output declares 11 sections.
#[cfg(not(target_family = "wasm"))]
pub fn prepare_phase2<C: CeremonyCurve>(
    ptau_in: &Path,
    ptau_out: &Path,
    fft: &C::GroupFft<'_>,
    options: &PrepareOptions,
) -> Result<(), CeremonyError> {
    prepare_phase2_io::<C>(ptau_in, ptau_out, fft, options)
}

/// [`prepare_phase2`] of files at a path or in memory. An output in memory spills only into
/// a [`Spill::dir`] that is given.
pub fn prepare_phase2_io<'o, C: CeremonyCurve>(
    ptau_in: impl Into<Input>,
    ptau_out: impl Into<Output<'o>>,
    fft: &C::GroupFft<'_>,
    options: &PrepareOptions,
) -> Result<(), CeremonyError> {
    let ptau_in = ptau_in.into();
    (ptau_out.into()).write(|draft| {
        let draft = prepare_phase2_inner::<C>(&ptau_in, draft, fft, options)?;
        Ok(((), draft))
    })
}

fn prepare_phase2_inner<C: CeremonyCurve>(
    ptau_in: &Input,
    ptau_out: Draft,
    fft: &C::GroupFft<'_>,
    options: &PrepareOptions,
) -> Result<Draft, CeremonyError> {
    let src = Ptau::<C>::open_io(ptau_in)?;
    let power = src.header().power;
    // Section 12's last block is `2^(power+1)` points, and `lagrangeEvaluations` refuses
    // anything past `2^(TWO_ADICITY+1)`, so `power == 28` is the ceiling on BN254.
    if power > <C::ScalarField as FftField>::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(power));
    }

    let mut out = BinFileWriter::on(
        ptau_out,
        PTAU_MAGIC,
        PTAU_VERSION,
        crate::phase1::PTAU_PREPARED_SECTIONS,
    )?;
    // The four Lagrange sections are twice the ones they come from, less a point each.
    out.reserve(3 * src.accumulator_bytes())?;

    out.start_section(S_HEADER)?;
    out.write_prime(&C::ID.q_le())?;
    out.write_u32(power)?;
    // `writePTauHeader` is called with no `ceremonyPower` and defaults it to `power`
    // (`powersoftau_utils.js:30`), so preparing a truncated file un-marks it. Copying
    // `src.header().ceremony_power` here would produce a better file and a different one.
    out.write_u32(power)?;
    out.end_section()?;

    options.progress.phase("copying the powers of tau", None);
    for id in ptau::POINT_SECTIONS.iter().chain(&[S_CONTRIBUTIONS]) {
        out.write_section_verbatim(*id, src.section(*id)?)?;
    }

    options
        .progress
        .phase(TRANSFORMING, Some(prepare_work(power)));
    C::prepare_sections_with(
        &src,
        &mut out,
        [
            (S_TAU_G1, S_LAGRANGE_TAU_G1),
            (S_TAU_G2, S_LAGRANGE_TAU_G2),
            (S_ALPHA_TAU_G1, S_LAGRANGE_ALPHA_TAU_G1),
            (S_BETA_TAU_G1, S_LAGRANGE_BETA_TAU_G1),
        ],
        fft,
        options,
    )?;

    out.into_draft()
}

/// The phase of the four Lagrange sections' transforms, whose work is [`prepare_work`].
pub(crate) const TRANSFORMING: &str = "transforming the Lagrange sections";
/// The phase that writes them, where they are held until all are done.
pub(crate) const WRITING: &str = "writing the Lagrange sections";

/// The input of block `p`: the first `2^p` points of the section. The one exception is
/// section 12's `power+1` block, whose section holds `2n - 1` points against the `2n` the
/// block wants, so the last input slot is the point at infinity
/// (`powersoftau_preparephase2.js:78-81`).
fn block_input<P: PrepareCurve>(
    src: &Ptau<Bn254>,
    from: u32,
    p: u32,
    power: u32,
) -> Result<Vec<Affine<P>>, CeremonyError> {
    let n = 1usize << p;
    if p <= power {
        P::read_points(src, from, n)
    } else {
        let mut input = P::read_points(src, from, n - 1)?;
        input.push(Affine::<P>::identity());
        Ok(input)
    }
}

/// [`block_input`] decoded straight into [`Xyzz`] from the mapping, so the block is held once
/// rather than as an affine copy beside the working one.
fn block_work<P: PrepareCurve>(
    src: &Ptau<Bn254>,
    from: u32,
    p: u32,
    power: u32,
) -> Result<Vec<Xyzz<P::RF>>, CeremonyError> {
    let n = 1usize << p;
    let have = if p <= power { n } else { n - 1 };
    let bytes = src.section_elements(from, P::SG, 0, have)?;
    let mut a = vec![Xyzz::ZERO; n];
    decode_into::<P>(bytes, &mut a[..have])?;
    Ok(a)
}

/// Points per decode task of [`decode_into`].
const DECODE_TASK: usize = 1 << 12;

/// `out[i]` from the `i`-th record of `bytes`.
pub(crate) fn decode_into<P: PrepareCurve>(
    bytes: &[u8],
    out: &mut [Xyzz<P::RF>],
) -> Result<(), CeremonyError> {
    out.par_chunks_mut(DECODE_TASK)
        .zip(bytes.par_chunks(DECODE_TASK * P::SG))
        .try_for_each(|(out, bytes)| {
            for (o, b) in out.iter_mut().zip(bytes.chunks_exact(P::SG)) {
                *o = xyzz_from_affine::<P>(&P::decode(b)?);
            }
            Ok(())
        })
}

/// Points per [`write_work`] conversion: the affine copy is this much, not the block.
const WRITE_CHUNK: usize = 1 << 16;

/// A transformed block into the open section, converted to affine a chunk at a time.
fn write_work<P: PrepareCurve>(
    out: &mut BinFileWriter,
    a: &[Xyzz<P::RF>],
) -> Result<(), CeremonyError> {
    for chunk in a.chunks(WRITE_CHUNK) {
        P::write_block(out, &batch_to_affine::<P>(chunk))?;
    }
    Ok(())
}

/// `processSection` for one pair (`powersoftau_preparephase2.js:52-70`).
///
/// One block per power, ascending, and one extra block for section 2. Blocks above
/// [`COSCHEDULE_MAX`] are transformed and written one at a time so the resident set is
/// the largest block rather than the whole section: at power 28 that is 2^29 points of
/// section 12's `4n - 1`. Blocks at or below it are co-submitted, which costs nothing
/// there (they sum to at most twice the cap) and is what lets a device fill itself from
/// passes too small to fill it alone.
///
/// Blocks below the backend's crossover are a different schedule. Each of them would run
/// on the CPU through `ifft_block` anyway, and run in the gaps between device blocks they
/// serialize with a device that sits idle for them: measured at power 15 on an M2 Max,
/// 1.12 s of a 5.87 s wall. They are independent transforms, so a worker thread runs them
/// while the device blocks proceed, and only the writes keep the ascending block order.
pub(crate) fn process_section<P: PrepareCurve>(
    src: &Ptau<Bn254>,
    out: &mut BinFileWriter,
    from: u32,
    to: u32,
    fft: &dyn GroupFft,
    options: &PrepareOptions,
) -> Result<(), CeremonyError> {
    let spill = &options.spill.beside(out.disk_path());
    let meter = &Meter {
        sink: &options.progress,
        g2: P::RF::DIMS == 4,
    };
    let power = src.header().power;
    let top = if from == S_TAU_G1 { power + 1 } else { power };
    // The blocks the gate keeps in RAM, a prefix since the estimate grows with the block;
    // the ones past `last` go through the scratch file.
    let limit = spill.policy.limit();
    let fits = |p: u32| p < 2 || limit.is_none_or(|l| in_ram_bytes::<P>(1 << p) <= l);
    let last = (0..=top).take_while(|&p| fits(p)).last().unwrap_or(0);
    // Without a thread to run them on they go the backend's way, which runs them on the CPU.
    let small = (0..=last)
        .take_while(|&p| threads::AVAILABLE && (1usize << p) < fft.min_block())
        .count() as u32;
    // Backend blocks up to [`COSCHEDULE_MAX`] go to the backend in one call, so a device
    // can co-dispatch their passes instead of running each under-filled block alone. They
    // are resident together, about twice the largest, so that has to fit too. A backend
    // with no crossover is the CPU, whose `ifft_many` runs them one at a time anyway, so
    // it takes them one at a time and holds one.
    let batched = (small..=last)
        .take_while(|&p| fft.min_block() > 1 && (1usize << p) <= COSCHEDULE_MAX && fits(p + 1))
        .count() as u32;
    out.start_section(to)?;
    std::thread::scope(|s| -> Result<(), CeremonyError> {
        let mut cpu = (small > 0).then(|| {
            s.spawn(move || -> Result<Vec<Vec<Affine<P>>>, CeremonyError> {
                (0..small)
                    .map(|p| {
                        lagrange_evaluations::<P>(
                            &block_input::<P>(src, from, p, power)?,
                            fft,
                            meter,
                        )
                    })
                    .collect()
            })
        });
        let mut held: Vec<Vec<Affine<P>>> = Vec::new();

        if batched > 0 {
            let mut works: Vec<Vec<Xyzz<P::RF>>> = (small..small + batched)
                .map(|p| block_work::<P>(src, from, p, power))
                .collect::<Result<_, _>>()?;
            let mut refs: Vec<&mut [Xyzz<P::RF>]> =
                works.iter_mut().map(|w| w.as_mut_slice()).collect();
            P::ifft_many(fft, &mut refs)?;
            works.iter().for_each(|w| meter.block(w.len()));
            for w in &works {
                emit_block::<P>(&mut cpu, &mut held, out, w)?;
            }
        }
        for p in small + batched..=last {
            let mut a = block_work::<P>(src, from, p, power)?;
            lagrange_in_place::<P>(fft, &mut a, meter)?;
            emit_block::<P>(&mut cpu, &mut held, out, &a)?;
        }
        if let Some(h) = cpu.take() {
            for b in h.join().expect("cpu ifft worker panicked")? {
                P::write_block(out, &b)?;
            }
            for b in held.drain(..) {
                P::write_block(out, &b)?;
            }
        }
        Ok(())
    })?;
    for p in last + 1..=top {
        let budget = limit.expect("a block past the gate means a limit");
        spill_block::<P>(src, out, from, p, power, fft, budget, spill.dir(), meter)?;
    }
    out.end_section()
}

/// `prepare phase2`'s four pairs of sections, in the file's order: `(from, to)` of tau in
/// G1, tau in G2, alpha tau and beta tau.
///
/// On the CPU, and on a device without a rate ([`GroupFft::cpu_rate_g1`]), a section
/// after another through [`process_section`]. With a rate the device and the pool are two
/// sides of one queue over every block of the four ([`Queue`]), as BLS12-381's are
/// ([`crate::bls::prepare_sections`]): each starts on the group it is better at by the two
/// rates and neither waits for the other's section to end. The blocks are held until all
/// are done and written in the file's order, so this takes the four sections' points in
/// RAM at once; a file whose sections would not fit `spill`'s limit that way goes a
/// section after another as before.
pub(crate) fn prepare_sections(
    src: &Ptau<Bn254>,
    out: &mut BinFileWriter,
    pairs: [(u32, u32); 4],
    fft: &dyn GroupFft,
    options: &PrepareOptions,
) -> Result<(), CeremonyError> {
    type G1 = snarkrs_field::g1::Config;
    type G2 = snarkrs_field::g2::Config;
    let [tau1, tau2, alpha, beta] = pairs;
    let power = src.header().power;
    let spill = options.spill.beside(out.disk_path());
    if threads::AVAILABLE
        && fft.cpu_rate_g1() != 0
        && fft.cpu_rate_g2() != 0
        && power < Fr::TWO_ADICITY
        && (spill.policy.limit()).is_none_or(|l| held_bytes(power) <= l)
    {
        let g1 = [tau1, alpha, beta].map(|pair| Lane::<G1>::open(src, pair));
        let g2 = [Lane::<G2>::open(src, tau2)];
        together(&g1.each_ref(), &g2.each_ref(), fft, &options.progress)?;
        options.progress.phase(WRITING, None);
        let all: [&dyn Section; 4] = [&g1[0], &g2[0], &g1[1], &g1[2]];
        return all.iter().try_for_each(|s| s.write(out));
    }
    process_section::<G1>(src, out, tau1.0, tau1.1, fft, options)?;
    process_section::<G2>(src, out, tau2.0, tau2.1, fft, options)?;
    process_section::<G1>(src, out, alpha.0, alpha.1, fft, options)?;
    process_section::<G1>(src, out, beta.0, beta.1, fft, options)
}

/// Bytes [`prepare_sections`] holds at `power` with the blocks side by side: every block
/// of the four sections transformed, in affine, and the ones in flight, for which it
/// counts sixteen times the points of tau's top block in G1 (a device's block is its
/// input in [`Xyzz`], the two buffers of its passes and the affine points, and the three
/// sections' next blocks are there beside it) and eight of G2's (the pool's in [`Xyzz`]
/// and affine, and a device's smaller one).
fn held_bytes(power: u32) -> u64 {
    let g1 = size_of::<G1Affine>() as u64;
    let g2 = size_of::<G2Affine>() as u64;
    // The blocks of a section are twice its top one, less a point.
    let done = ((2 * g1) << (power + 1)) + ((2 * g2) << power) + 2 * ((2 * g1) << power);
    done + ((16 * g1) << (power + 1)) + ((8 * g2) << power)
}

/// Threads of the device's side of [`together`] that each keep blocks on the backend, so
/// it has one's passes to run while the other decodes its input or normalises its output.
const DEVICE_TAKERS: usize = 2;

/// The largest block the device's side takes together with every smaller one left in its
/// group, as a power: alone, the passes of such blocks do not fill the device.
const TOGETHER_MAX: usize = 15;

/// One section of [`prepare_sections`] with its blocks side by side, either group's.
trait Section: Sync {
    fn g2(&self) -> bool;
    /// The largest block, `2^top` points.
    fn top(&self) -> usize;
    /// Block `p` transformed on the pool and kept.
    fn run_pool(&self, p: usize, sink: &ProgressSink) -> Result<(), CeremonyError>;
    /// The section, every block in ascending order.
    fn write(&self, out: &mut BinFileWriter) -> Result<(), CeremonyError>;
}

/// A section's blocks and each one's transform once it is done.
struct Lane<'a, P: PrepareCurve> {
    src: &'a Ptau<Bn254>,
    from: u32,
    to: u32,
    done: Vec<std::sync::OnceLock<Vec<Affine<P>>>>,
}

impl<'a, P: PrepareCurve> Lane<'a, P> {
    fn open(src: &'a Ptau<Bn254>, (from, to): (u32, u32)) -> Self {
        let power = src.header().power;
        let top = if from == S_TAU_G1 { power + 1 } else { power };
        Lane {
            src,
            from,
            to,
            done: (0..=top).map(|_| std::sync::OnceLock::new()).collect(),
        }
    }

    fn work(&self, p: usize) -> Result<Vec<Xyzz<P::RF>>, CeremonyError> {
        block_work::<P>(self.src, self.from, p as u32, self.src.header().power)
    }

    fn keep(&self, p: usize, block: Vec<Affine<P>>) {
        assert!(self.done[p].set(block).is_ok(), "a block is taken once");
    }
}

impl<P: PrepareCurve> Section for Lane<'_, P> {
    fn g2(&self) -> bool {
        P::RF::DIMS == 4
    }

    fn top(&self) -> usize {
        self.done.len() - 1
    }

    fn run_pool(&self, p: usize, sink: &ProgressSink) -> Result<(), CeremonyError> {
        let mut a = self.work(p)?;
        let meter = Meter {
            sink,
            g2: self.g2(),
        };
        ifft(&mut a, &|n| meter.add(n));
        self.keep(p, batch_to_affine::<P>(&a));
        Ok(())
    }

    fn write(&self, out: &mut BinFileWriter) -> Result<(), CeremonyError> {
        out.start_section(self.to)?;
        for block in &self.done {
            P::write_block(out, block.get().expect("every block was taken"))?;
        }
        out.end_section()
    }
}

/// Blocks `picks` of one group's `lanes`, as (lane, powers), transformed on `fft` in one
/// call and kept, their inputs decoded and their outputs normalised on `host`'s threads
/// and none of the pool's taken.
fn run_device<P: PrepareCurve>(
    lanes: &[&Lane<'_, P>],
    picks: &[(usize, Range<usize>)],
    fft: &dyn GroupFft,
    host: &rayon::ThreadPool,
    sink: &ProgressSink,
) -> Result<(), CeremonyError> {
    let meter = Meter {
        sink,
        g2: P::RF::DIMS == 4,
    };
    let blocks: Vec<(usize, usize)> = (picks.iter())
        .flat_map(|(i, ps)| ps.clone().map(move |p| (*i, p)))
        .collect();
    host.install(|| {
        let mut works: Vec<Vec<Xyzz<P::RF>>> = (blocks.iter())
            .map(|&(i, p)| lanes[i].work(p))
            .collect::<Result<_, _>>()?;
        let mut refs: Vec<&mut [Xyzz<P::RF>]> =
            works.iter_mut().map(|w| w.as_mut_slice()).collect();
        P::ifft_many(fft, &mut refs)?;
        works.iter().for_each(|w| meter.block(w.len()));
        for (&(i, p), w) in blocks.iter().zip(&works) {
            lanes[i].keep(p, batch_to_affine::<P>(w));
        }
        Ok(())
    })
}

/// The blocks of [`prepare_sections`] from the device's crossover up that nobody has
/// taken: section `i`'s are `2^left[i].start .. 2^left[i].end`.
///
/// A side takes the blocks of its own group first, the pool's being the one where its rate
/// against the device is the higher, and the largest there is: the work of a section is in
/// its top blocks, and the small ones left for the end are what the two sides then share.
/// The device takes the largest block of every section of the group that has one of that
/// size, their passes side by side, and from [`TOGETHER_MAX`] down all that is left of
/// the group. Out of its own, the device takes the largest of the pool's group, and the
/// pool the smallest of the device's only if it would be done with it before the device
/// is with all that is left there by the rates, so that the last blocks are not held by
/// the slower side while the faster one idles.
struct Queue {
    left: Vec<Range<usize>>,
    g2: Vec<bool>,
    /// Whether the pool's own group is G2.
    pool_g2: bool,
    /// The pool's throughput against the device's on G1 and on G2, permille.
    rate: [usize; 2],
}

impl Queue {
    /// The queue and the blocks under the crossover, which are the pool's, as (section,
    /// power).
    fn new(sections: &[&dyn Section], fft: &dyn GroupFft) -> (Self, Vec<(usize, usize)>) {
        let rate = [fft.cpu_rate_g1(), fft.cpu_rate_g2()];
        let min = (fft.min_block().max(1) - 1)
            .checked_ilog2()
            .map_or(0, |b| b as usize + 1);
        let small = (sections.iter().enumerate())
            .flat_map(|(i, s)| (0..min.min(s.top() + 1)).map(move |p| (i, p)))
            .collect();
        let queue = Queue {
            left: (sections.iter())
                .map(|s| min.min(s.top() + 1)..s.top() + 1)
                .collect(),
            g2: sections.iter().map(|s| s.g2()).collect(),
            pool_g2: rate[1] >= rate[0],
            rate,
        };
        (queue, small)
    }

    /// Ladders of a block of `2^p`.
    fn cost(p: usize) -> u128 {
        (p.max(1) as u128) << p
    }

    /// The ladders nobody has taken in the sections of one group.
    fn unclaimed(&self, g2: bool) -> u128 {
        (self.left.iter().zip(&self.g2))
            .filter(|(_, &g)| g == g2)
            .flat_map(|(r, _)| r.clone().map(Self::cost))
            .sum()
    }

    /// The sections of one group with a block left.
    fn open(&self, g2: bool) -> impl Iterator<Item = usize> + '_ {
        (0..self.left.len()).filter(move |&i| self.g2[i] == g2 && !self.left[i].is_empty())
    }

    /// The pool's next block, as (section, power).
    fn pool(&mut self) -> Option<(usize, usize)> {
        // The largest of its own group, the earlier section on a tie.
        let own =
            (self.open(self.pool_g2)).max_by_key(|&i| (self.left[i].end, std::cmp::Reverse(i)));
        if let Some(i) = own {
            self.left[i].end -= 1;
            return Some((i, self.left[i].end));
        }
        let other = !self.pool_g2;
        let i = self.open(other).min_by_key(|&i| self.left[i].start)?;
        let p = self.left[i].start;
        // The pool's time for it against the device's for all of them, in the device's
        // units.
        let mine = Self::cost(p) * 1000 / self.rate[usize::from(other)].max(1) as u128;
        if mine >= self.unclaimed(other) {
            return None;
        }
        self.left[i].start += 1;
        Some((i, p))
    }

    /// The device's next blocks, of one group, as (section, powers).
    fn device(&mut self) -> Option<Vec<(usize, Range<usize>)>> {
        let top = |q: &Self, g2: bool| q.open(g2).map(|i| q.left[i].end).max();
        let (g2, end) = match top(self, !self.pool_g2) {
            Some(end) => (!self.pool_g2, end),
            None => {
                let end = top(self, self.pool_g2)?;
                let pools = self.unclaimed(self.pool_g2) * 1000
                    / self.rate[usize::from(self.pool_g2)].max(1) as u128;
                if Self::cost(end - 1) >= pools {
                    return None;
                }
                (self.pool_g2, end)
            }
        };
        let all = end - 1 <= TOGETHER_MAX;
        let picks: Vec<(usize, Range<usize>)> = (self.open(g2))
            .filter(|&i| all || self.left[i].end == end)
            .map(|i| {
                let start = if all { self.left[i].start } else { end - 1 };
                (i, start..self.left[i].end)
            })
            .collect();
        for (i, ps) in &picks {
            self.left[*i].end = ps.start;
        }
        Some(picks)
    }
}

/// Every block of the G1 sections `g1` and the G2 ones `g2` transformed, the device's and
/// the pool's side by side off one [`Queue`]. A side that finds nothing to take while the
/// other still has blocks in flight leaves: what is left is then the other's.
fn together(
    g1: &[&Lane<'_, snarkrs_field::g1::Config>],
    g2: &[&Lane<'_, snarkrs_field::g2::Config>],
    fft: &dyn GroupFft,
    sink: &ProgressSink,
) -> Result<(), CeremonyError> {
    let sections: Vec<&dyn Section> = (g1.iter().map(|l| *l as &dyn Section))
        .chain(g2.iter().map(|l| *l as &dyn Section))
        .collect();
    let (queue, small) = Queue::new(&sections, fft);
    let queue = std::sync::Mutex::new(queue);
    let failed = std::sync::Mutex::new(None);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let fail = |e: CeremonyError| {
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        failed.lock().expect("no panic").get_or_insert(e);
    };
    let stopped = || stop.load(std::sync::atomic::Ordering::Relaxed);
    // The device's side decodes and normalises its blocks on threads of its own: the
    // pool's are in the pool's transforms, which keep one another in work and look at a
    // job queued from outside last.
    let host = rayon::ThreadPoolBuilder::new()
        .num_threads(2 * DEVICE_TAKERS)
        .thread_name(|i| format!("ceremony-device-{i}"))
        .build()
        .map_err(|e| CeremonyError::Io(std::io::Error::other(e)))?;
    let device = || {
        while !stopped() {
            let got = queue.lock().expect("no panic").device();
            let Some(mut picks) = got else { break };
            let ran = if picks[0].0 < g1.len() {
                run_device(g1, &picks, fft, &host, sink)
            } else {
                picks.iter_mut().for_each(|(i, _)| *i -= g1.len());
                run_device(g2, &picks, fft, &host, sink)
            };
            if let Err(e) = ran {
                fail(e);
            }
        }
    };
    let pool = || {
        while !stopped() {
            let got = queue.lock().expect("no panic").pool();
            let Some((i, p)) = got else { break };
            if let Err(e) = sections[i].run_pool(p, sink) {
                fail(e);
            }
        }
    };
    // The device's side is no thread of the pool: one waiting on the backend would take a
    // pool task meanwhile and keep the device's block until the pool's are all done.
    std::thread::scope(|scope| {
        let devices: Vec<_> = (0..DEVICE_TAKERS).map(|_| scope.spawn(device)).collect();
        // The blocks under the crossover are a task or two a pass, so they go side by
        // side, beside the pool's large ones.
        rayon::join(
            || {
                small.par_iter().for_each(|&(i, p)| {
                    if !stopped() {
                        if let Err(e) = sections[i].run_pool(p, sink) {
                            fail(e);
                        }
                    }
                })
            },
            pool,
        );
        for device in devices {
            if let Err(panic) = device.join() {
                std::panic::resume_unwind(panic);
            }
        }
    });
    if let Some(e) = failed.into_inner().expect("no panic") {
        return Err(e);
    }
    // What a side declined for the other and the other had left by then.
    let rest: Vec<(usize, usize)> = {
        let q = queue.lock().expect("no panic");
        (0..sections.len())
            .flat_map(|i| q.left[i].clone().map(move |p| (i, p)))
            .collect()
    };
    for (i, p) in rest {
        sections[i].run_pool(p, sink)?;
    }
    Ok(())
}

/// Bytes the in-RAM path holds for a block of `points`: the block in [`Xyzz`], and the
/// affine chunk [`write_work`] converts through.
fn in_ram_bytes<P: PrepareCurve>(points: usize) -> u64 {
    let chunk = points.min(WRITE_CHUNK);
    (points * size_of::<Xyzz<P::RF>>() + chunk * (size_of::<Affine<P>>() + P::SG)) as u64
}

/// [`spill::SpillGroup`] for BN254's groups: the sub-transforms on `fft` from its crossover
/// up when it has one, on the CPU side by side otherwise.
struct BnSpill<'a, P> {
    fft: &'a dyn GroupFft,
    meter: &'a Meter<'a>,
    group: std::marker::PhantomData<P>,
}

/// Points per task of [`BnSpill::scale_powers`], also its ladder batch.
const SCALE_TASK: usize = 1024;

impl<P: PrepareCurve> SpillGroup for BnSpill<'_, P> {
    type W = Xyzz<P::RF>;
    type F = Fr;
    const SG: usize = P::SG;

    fn decode(&self, b: &[u8]) -> Result<Self::W, CeremonyError> {
        Ok(xyzz_from_affine::<P>(&P::decode(b)?))
    }

    fn encode(&self, ws: &[Self::W], out: &mut [u8]) {
        let mut affine = vec![Affine::<P>::identity(); ws.len()];
        batch_to_affine_serial::<P>(ws, &mut affine);
        for (p, o) in affine.iter().zip(out.chunks_exact_mut(P::SG)) {
            P::encode(p, o);
        }
    }

    fn meter(&self) -> Meter<'_> {
        *self.meter
    }

    fn ifft_each(
        &self,
        a: &mut [Self::W],
        n: usize,
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), CeremonyError> {
        let min = self.fft.min_block();
        if min > 1 && n >= min {
            let mut refs: Vec<&mut [Self::W]> = a.chunks_mut(n).collect();
            P::ifft_many(self.fft, &mut refs)?;
            done(refs.len() as u64 * ifft_ladders(n));
            return Ok(());
        }
        ifft_each(a, n, done);
        Ok(())
    }

    fn root_inv(&self, n: usize) -> Fr {
        let bits = n.trailing_zeros();
        root_table(bits)[bits as usize]
            .inverse()
            .expect("a root of unity is nonzero")
    }

    fn scale_powers(&self, ws: &mut [Self::W], base: Fr, first: u64) {
        ws.par_chunks_mut(SCALE_TASK).enumerate().for_each_init(
            glv::BatchState::default,
            |st, (c, chunk)| {
                let mut t = base.pow([first + (c * SCALE_TASK) as u64]);
                let ks: Vec<Fr> = (0..chunk.len())
                    .map(|_| {
                        let k = t;
                        t *= base;
                        k
                    })
                    .collect();
                let input = chunk.to_vec();
                glv::mul_batch_xyzz_in(st, &input, &ks, chunk);
            },
        );
    }
}

/// Block `p` through [`spill::ifft`] with `budget` bytes of RAM and its scratch in `dir`,
/// for a block the gate keeps out of RAM. The two-coset block runs its split a chunk at a
/// time into a first scratch file, then each half's transform from there.
#[allow(clippy::too_many_arguments)]
fn spill_block<P: PrepareCurve>(
    src: &Ptau<Bn254>,
    out: &mut BinFileWriter,
    from: u32,
    p: u32,
    power: u32,
    fft: &dyn GroupFft,
    budget: u64,
    dir: &Path,
    meter: &Meter<'_>,
) -> Result<(), CeremonyError> {
    let n = 1usize << p;
    let have = if p <= power { n } else { n - 1 };
    let bytes = src.section_elements(from, P::SG, 0, have)?;
    let g = BnSpill::<P> {
        fft,
        meter,
        group: std::marker::PhantomData,
    };
    let need = in_ram_bytes::<P>(n);
    spill::announce(meter.sink, from, p as usize, need, budget, dir);
    out.write_region((n * P::SG) as u64, |region| {
        spill_into(&g, bytes, n, p > Fr::TWO_ADICITY, region, budget, dir)
    })
}

/// The Lagrange evaluations of the `n` points `bytes` holds (past its end the point at
/// infinity) into `region`, through [`spill::ifft`]. `split` is the two-coset block, whose
/// split runs a chunk at a time into a first scratch file and each half's transform from
/// there.
fn spill_into<P: PrepareCurve>(
    g: &BnSpill<'_, P>,
    bytes: &[u8],
    n: usize,
    split: bool,
    region: &mut Region<'_>,
    budget: u64,
    dir: &Path,
) -> Result<(), CeremonyError> {
    if !split {
        return spill::ifft(g, n, &Source::Mapped(bytes), region, 0, budget, dir);
    }
    let m = n / 2;
    let y = Scratch::create(dir, (5 * m * P::SG) as u64)?;
    split_into::<P>(g, bytes, m, &y, budget)?;
    g.meter.add(split_ladders(n));
    for h in 0..2 {
        let at = (h * m) as u64;
        spill::ifft(g, m, &Source::Scratch(&y, at), region, at, budget, dir)?;
    }
    Ok(())
}

/// [`lagrange_split`] over a block of `2m` from `bytes`, a chunk of each half at a time,
/// into `y`.
fn split_into<P: PrepareCurve>(
    g: &BnSpill<'_, P>,
    bytes: &[u8],
    m: usize,
    y: &Scratch,
    budget: u64,
) -> Result<(), CeremonyError> {
    let src = Source::Mapped(bytes);
    let chunk = (spill::slab_points::<BnSpill<'_, P>>(budget) / 2).clamp(1, m);
    let mut buf = vec![0u8; chunk * P::SG];
    let mut halves = [vec![Xyzz::ZERO; chunk], vec![Xyzz::ZERO; chunk]];
    for i0 in (0..m).step_by(chunk) {
        let c = chunk.min(m - i0);
        for (h, half) in halves.iter_mut().enumerate() {
            src.read(P::SG, h * m + i0, &mut buf[..c * P::SG])?;
            decode_into::<P>(&buf[..c * P::SG], &mut half[..c])?;
        }
        let [t0, t1] = &mut halves;
        lagrange_split_at(&mut t0[..c], &mut t1[..c], i0, m);
        for (h, half) in halves.iter().enumerate() {
            buf[..c * P::SG]
                .par_chunks_mut(AFFINE_BATCH * P::SG)
                .zip(half[..c].par_chunks(AFFINE_BATCH))
                .for_each(|(o, w)| g.encode(w, o));
            y.write_at(((h * m + i0) * P::SG) as u64, &buf[..c * P::SG])?;
        }
    }
    Ok(())
}

/// Write one transformed backend block, or hold it in affine while the sub-crossover
/// worker still owes the blocks that precede it in the file.
///
/// The worker's blocks together are smaller than one backend block, so in practice it
/// finishes during the first backend block or two and `held` never grows to much of the
/// section.
#[allow(clippy::type_complexity)]
fn emit_block<'scope, P: PrepareCurve>(
    cpu: &mut Option<
        std::thread::ScopedJoinHandle<'scope, Result<Vec<Vec<Affine<P>>>, CeremonyError>>,
    >,
    held: &mut Vec<Vec<Affine<P>>>,
    out: &mut BinFileWriter,
    block: &[Xyzz<P::RF>],
) -> Result<(), CeremonyError> {
    if let Some(h) = cpu.take_if(|h| h.is_finished()) {
        for b in h.join().expect("cpu ifft worker panicked")? {
            P::write_block(out, &b)?;
        }
    }
    if cpu.is_none() {
        for b in held.drain(..) {
            P::write_block(out, &b)?;
        }
        write_work::<P>(out, block)
    } else {
        held.push(batch_to_affine::<P>(block));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::{CurveGroup, PrimeGroup};

    /// The Lagrange basis of `H` evaluated at `tau`, the naive way: `L_j(tau)` is the
    /// product over `k != j` of `(tau - h_k) / (h_j - h_k)`. Quadratic, and the point of
    /// it is that it shares no code with the transform.
    fn naive_lagrange(domain: &[Fr], tau: Fr) -> Vec<Fr> {
        (0..domain.len())
            .map(|j| {
                let mut num = Fr::one();
                let mut den = Fr::one();
                for (k, h) in domain.iter().enumerate() {
                    if k != j {
                        num *= tau - h;
                        den *= domain[j] - h;
                    }
                }
                num * den.inverse().unwrap()
            })
            .collect()
    }

    fn powers(tau: Fr, n: usize) -> Vec<G1Affine> {
        let mut acc = Fr::one();
        (0..n)
            .map(|_| {
                let p = (G1Projective::generator() * acc).into_affine();
                acc *= tau;
                p
            })
            .collect()
    }

    /// The plain path: `ifft([tau^i]G)[j]` must be `[L_j(tau)]G` over the `n`-th roots.
    #[test]
    fn ifft_of_the_powers_is_the_lagrange_basis() {
        let tau = Fr::from(123_456_789u64);
        for bits in 0..7u32 {
            let n = 1usize << bits;
            let got = lagrange_evaluations_g1(&powers(tau, n), &crate::CpuGroupFft).unwrap();

            let root = root_table(bits)[bits as usize];
            let mut domain = Vec::with_capacity(n);
            let mut h = Fr::one();
            for _ in 0..n {
                domain.push(h);
                h *= root;
            }
            for (j, l) in naive_lagrange(&domain, tau).into_iter().enumerate() {
                assert_eq!(
                    got[j],
                    (G1Projective::generator() * l).into_affine(),
                    "j={j}"
                );
            }
        }
    }

    /// The two-coset path, which `power <= 28` never reaches on the real command and which
    /// therefore has no snarkjs output to diff against. Run it at `m = 8` instead, where
    /// the double domain `H` union `shift*H` is small enough to interpolate directly.
    #[test]
    fn the_coset_split_is_the_lagrange_basis_of_the_double_domain() {
        let tau = Fr::from(987_654_321u64);
        let bits = 3u32;
        let m = 1usize << bits;

        let mut a: Vec<Xyzz<RawFq>> = powers(tau, 2 * m)
            .iter()
            .map(xyzz_from_affine::<snarkrs_field::g1::Config>)
            .collect();
        lagrange_split(&mut a);
        let (t0, t1) = a.split_at_mut(m);
        ifft(t0, &|_| ());
        ifft(t1, &|_| ());
        let got = batch_to_affine::<snarkrs_field::g1::Config>(&a);

        let root = root_table(bits)[bits as usize];
        let mut domain = Vec::with_capacity(2 * m);
        let mut h = Fr::one();
        for _ in 0..m {
            domain.push(h);
            h *= root;
        }
        for i in 0..m {
            domain.push(domain[i] * shift());
        }
        for (j, l) in naive_lagrange(&domain, tau).into_iter().enumerate() {
            assert_eq!(
                got[j],
                (G1Projective::generator() * l).into_affine(),
                "j={j}"
            );
        }
    }

    /// The two-coset block through the scratch file against [`lagrange_split`] and the two
    /// halves' transforms in RAM, at `m = 2^7` and a budget of a few columns a slab, the
    /// last input the padding's point at infinity.
    #[test]
    fn the_spilled_coset_split_matches_the_in_ram_one() {
        type P = snarkrs_field::g1::Config;
        let tau = Fr::from(424_242u64);
        let n = 1usize << 8;
        let points = powers(tau, n - 1);
        let mut bytes = vec![0u8; (n - 1) * SG1];
        for (p, o) in points.iter().zip(bytes.as_chunks_mut::<SG1>().0) {
            P::encode(p, o);
        }

        let mut a: Vec<Xyzz<RawFq>> = points.iter().map(xyzz_from_affine::<P>).collect();
        a.push(Xyzz::ZERO);
        lagrange_split(&mut a);
        let (t0, t1) = a.split_at_mut(n / 2);
        ifft(t0, &|_| ());
        ifft(t1, &|_| ());
        let want = batch_to_affine::<P>(&a);

        let dir = std::env::temp_dir().join(format!("g16-coset-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("block.bin");
        let mut out = BinFileWriter::create(&path, b"test", 1, 1).unwrap();
        out.start_section(1).unwrap();
        let g = BnSpill::<P> {
            fft: &crate::CpuGroupFft,
            meter: &unmetered(),
            group: std::marker::PhantomData,
        };
        out.write_region((n * SG1) as u64, |r| {
            spill_into(&g, &bytes, n, true, r, 24 * (128 + 64), &dir)
        })
        .unwrap();
        out.end_section().unwrap();
        out.finish().unwrap();
        let file = std::fs::read(&path).unwrap();
        let got: Vec<G1Affine> = file[24..]
            .as_chunks::<SG1>()
            .0
            .iter()
            .map(|b| P::decode(b).unwrap())
            .collect();
        assert_eq!(got, want);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The radix-4 passes against radix 2 alone, at sizes where they batch: on one thread,
    /// so a block of 2^13 or 2^14 is large enough, with an odd and an even pass count, both
    /// task shapes (groups smaller and larger than a task) and the identity among the
    /// inputs.
    #[test]
    fn radix_4_passes_match_radix_2() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            for bits in [13u32, 14] {
                let n = 1usize << bits;
                let g = xyzz_from_projective::<snarkrs_field::g1::Config>(
                    &(G1Projective::generator() * Fr::from(3u64)),
                );
                let mut acc = g;
                let mut a: Vec<Xyzz<RawFq>> = (0..n)
                    .map(|_| {
                        acc.add_assign(&g);
                        acc
                    })
                    .collect();
                a[5] = Xyzz::ZERO;
                let mut want = a.clone();
                let bits_n = want.len().trailing_zeros();
                bit_reverse(&mut want, bits_n);
                let roots = root_table(bits_n);
                let size_inv = Fr::from(n as u64).inverse().unwrap();
                for exp in 1..=bits_n {
                    let scale = (exp == bits_n).then_some(size_inv);
                    mix_pass(&mut want, exp, roots[exp as usize], scale, &|_| ());
                }
                want[1..].reverse();
                assert!(mix_pass4(&mut a.clone(), 2, roots[3], None, &|_| ()).is_some());
                let ladders = std::sync::atomic::AtomicU64::new(0);
                ifft(&mut a, &|n| {
                    ladders.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                });
                assert_eq!(ladders.into_inner(), ifft_ladders(n), "bits={bits}");
                let g1 = batch_to_affine::<snarkrs_field::g1::Config>;
                assert_eq!(g1(&a), g1(&want), "bits={bits}");
            }
        });
    }

    /// A queue over `prepare phase2`'s sections at `power` as [`together`] orders them,
    /// tau, alpha tau and beta tau in G1 and then tau in G2, from a crossover of `2^min`.
    fn queue(power: usize, rate: [usize; 2], min: usize) -> Queue {
        let from = |top: usize| min.min(top + 1)..top + 1;
        Queue {
            left: vec![from(power + 1), from(power), from(power), from(power)],
            g2: vec![false, false, false, true],
            pool_g2: rate[1] >= rate[0],
            rate,
        }
    }

    /// Each side starts on its own group from the largest block, the device with a size
    /// across the sections that have it and from [`TOGETHER_MAX`] down with all that is
    /// left, and whatever the rates and the order the two come in, every block from the
    /// crossover up is handed out once and none is left.
    #[test]
    fn queue_hands_out_every_block_once() {
        let mut q = queue(17, [270, 720], 12);
        assert_eq!(q.pool(), Some((3, 17)));
        assert_eq!(q.device(), Some(vec![(0, 18..19)]));
        assert_eq!(
            q.device(),
            Some(vec![(0, 17..18), (1, 17..18), (2, 17..18)])
        );
        assert_eq!(q.pool(), Some((3, 16)));
        assert_eq!(
            q.device(),
            Some(vec![(0, 16..17), (1, 16..17), (2, 16..17)])
        );
        assert_eq!(
            q.device(),
            Some(vec![(0, 12..16), (1, 12..16), (2, 12..16)])
        );
        assert_eq!(q.device(), Some(vec![(3, 12..16)]));
        assert_eq!((q.device(), q.pool()), (None, None));
        let mut q = queue(17, [1500, 300], 12);
        assert_eq!(q.pool(), Some((0, 18)));
        assert_eq!(q.device(), Some(vec![(3, 17..18)]));

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for rate in [[270, 720], [720, 270], [1, 1], [50, 60], [100_000, 90_000]] {
            for (power, min) in [
                (1, 0),
                (9, 0),
                (10, 12),
                (12, 12),
                (17, 12),
                (17, 3),
                (20, 16),
            ] {
                let mut q = queue(power, rate, min);
                let mut seen = std::collections::HashSet::new();
                let (mut pool, mut device) = (true, true);
                while pool || device {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let got = if pool && (!device || !seed.is_multiple_of(3)) {
                        let got = q.pool();
                        pool = got.is_some();
                        got.map(|(i, p)| vec![(i, p..p + 1)])
                    } else {
                        let got = q.device();
                        device = got.is_some();
                        if let Some(picks) = &got {
                            let g2 = q.g2[picks[0].0];
                            assert!(picks.iter().all(|(i, ps)| q.g2[*i] == g2 && !ps.is_empty()));
                        }
                        got
                    };
                    for (i, ps) in got.into_iter().flatten() {
                        for p in ps {
                            assert!(p >= min, "a block of 2^{p} in the queue");
                            assert!(seen.insert((i, p)), "{:?} twice at {rate:?}", (i, p));
                        }
                    }
                }
                assert!(
                    q.left.iter().all(|r| r.is_empty()),
                    "{:?} left at {rate:?}, power {power}",
                    q.left
                );
                let all: usize = [power + 1, power, power, power]
                    .iter()
                    .map(|top| (top + 1).saturating_sub(min))
                    .sum();
                assert_eq!(seen.len(), all);
            }
        }
    }

    /// Out of its own group, a side takes the other's blocks while it would be done with
    /// one before the other is with all of them, and leaves the last ones to it.
    #[test]
    fn queue_leaves_the_other_side_its_last_blocks() {
        // The pool at 0.27 of the device on G1: with G2 gone it takes G1 from the bottom
        // while a block is under 0.27 of what is left, and not the last ones.
        let mut q = queue(17, [270, 720], 12);
        q.left[3] = 0..0;
        assert_eq!(q.pool(), Some((0, 12)));
        q.left[0] = 18..19;
        q.left[1] = 17..18;
        q.left[2] = 17..18;
        assert_eq!(q.pool(), Some((1, 17)));
        assert_eq!(q.pool(), None);
        assert_eq!(q.device(), Some(vec![(0, 18..19)]));
        assert_eq!(q.device(), Some(vec![(2, 17..18)]));
        assert_eq!(q.device(), None);
        // The device at 1 / 0.72 of the pool on G2: with G1 gone it takes the largest G2
        // block there is, and one at 1 / 2.26 only a block under that share of the rest.
        let mut q = queue(17, [270, 720], 12);
        q.left[..3].fill(0..0);
        assert_eq!(q.device(), Some(vec![(3, 17..18)]));
        let mut q = queue(17, [590, 2260], 12);
        q.left[..3].fill(0..0);
        assert_eq!(q.device(), None);
        q.left[3] = 12..16;
        assert_eq!(q.device(), None);
    }

    /// The gate of the side-by-side schedule grows with the file: four times a power more.
    #[test]
    fn held_bytes_follow_the_power() {
        assert_eq!(held_bytes(19), 4 * held_bytes(17));
        // 2^17: the four sections' 1.6 M points and the blocks in flight, under a GiB.
        assert!((1 << 28..1 << 30).contains(&held_bytes(17)));
    }

    /// `point_times_fr` against arkworks, over the corners a random sweep misses: the
    /// identity, the scalar 1, and a scalar whose top wNAF digit carries.
    #[test]
    fn point_times_fr_matches_ark() {
        let base = G1Projective::generator() * Fr::from(7u64);
        let p = xyzz_from_projective::<snarkrs_field::g1::Config>(&base);
        for k in [
            Fr::one(),
            Fr::from(2u64),
            Fr::from(u64::MAX),
            -Fr::one(),
            Fr::TWO_ADIC_ROOT_OF_UNITY,
        ] {
            let got = to_projective::<snarkrs_field::g1::Config>(&point_times_fr(&p, &k));
            assert_eq!(got.into_affine(), (base * k).into_affine());
            assert!(point_times_fr(&Xyzz::<RawFq>::ZERO, &k).is_zero());
        }
    }
}
