//! The ceremony's engines on plain arkworks, for a curve with no tuned path of its own:
//! today BLS12-381.
//!
//! Each function is the reference definition of its seam, written for clarity over speed:
//! rayon over the points, arkworks' Pippenger, and a radix-2 group FFT with snarkjs' roots.
//! The key scale and the transform multiply by plain double-and-add, as snarkjs does, not
//! by ark's GLV, so they are snarkjs' answer even on a point outside the prime-order
//! subgroup: [`crate::bls`] falls back to them on such a point. Every output is affine,
//! which is canonical, so the faster engines are held against these byte for byte.

use ark_ec::scalar_mul::{sw_double_and_add_affine, sw_double_and_add_projective};
use ark_ec::short_weierstrass::{Affine, Projective, SWCurveConfig};
use ark_ec::{AffineRepr, VariableBaseMSM};
use ark_ff::{FftField, Field, One, PrimeField, Zero};
use rayon::prelude::*;
use snarkrs_field::DomainOf;
use snarkrs_msm::AccelError;

use crate::ptau::{PtauOf, S_TAU_G1};
use crate::setup::{PointTerm, SlotRange, MULTIEXP_MIN_TERMS};
use crate::transcript::CeremonyRng;
use crate::write::BinFileWriter;
use crate::{CeremonyCurve, CeremonyError, Group};

/// The one CPU engine of a plain-arkworks curve, behind all three seams: `KeyScale`,
/// `GroupFft` and `Msm` of [`CeremonyCurve`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ArkCeremony;

impl ArkCeremony {
    /// The name a report prints for it, the same as BN254's CPU engines.
    pub const NAME: &'static str = "cpu";
}

/// Points per rayon task of [`apply_key`]: each task raises `inc` to its offset once and
/// carries the product forward.
const KEY_TASK: usize = 1024;

/// Butterflies below which a pass of [`group_ifft`] stays on one thread per block.
const PAR_BUTTERFLIES: usize = 64;

/// In-place forward NTT, natural order in and out: `a_k <- sum_j a_j w^(jk)`, `w` a
/// primitive `a.len()`-th root. The reference BLS12-381's `ntt_forward` is held to.
#[cfg(test)]
pub(crate) fn ntt<F: FftField>(a: &mut [F], w: F) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    bit_reverse(a);
    let twiddles = powers(w, n / 2);
    let mut half = 1;
    while half < n {
        let stride = n / (2 * half);
        a.par_chunks_mut(2 * half).for_each(|block| {
            let (lo, hi) = block.split_at_mut(half);
            for k in 0..half {
                let t = hi[k] * twiddles[k * stride];
                hi[k] = lo[k] - t;
                lo[k] += t;
            }
        });
        half *= 2;
    }
}

fn powers<F: Field>(w: F, n: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(n);
    let mut x = F::one();
    for _ in 0..n {
        out.push(x);
        x *= w;
    }
    out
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

/// `P_i *= first * inc^i` in place, `batchApplyKey`.
pub fn apply_key<P: SWCurveConfig>(
    points: &mut [Affine<P>],
    first: P::ScalarField,
    inc: P::ScalarField,
) {
    let mut out = vec![Projective::<P>::zero(); points.len()];
    out.par_chunks_mut(KEY_TASK)
        .zip(points.par_chunks(KEY_TASK))
        .enumerate()
        .for_each(|(k, (out, points))| {
            let mut t = first * inc.pow([(k * KEY_TASK) as u64]);
            for (o, p) in out.iter_mut().zip(points) {
                *o = sw_double_and_add_affine(p, t.into_bigint());
                t *= inc;
            }
        });
    points.copy_from_slice(&crate::setup::to_affine(&out));
}

/// `sum_i bases[i] * scalars[i]`, arkworks' Pippenger on one slice per pool thread.
pub fn msm<P: SWCurveConfig>(
    op: &'static str,
    bases: &[Affine<P>],
    scalars: &[P::ScalarField],
) -> Result<Projective<P>, AccelError> {
    if bases.len() != scalars.len() {
        return Err(AccelError::Shape {
            op,
            reason: format!("{} bases but {} scalars", bases.len(), scalars.len()),
        });
    }
    let n = bases.len();
    if n == 0 {
        return Ok(Projective::zero());
    }
    let per = n.div_ceil(rayon::current_num_threads().max(1)).max(1 << 10);
    Ok(bases
        .par_chunks(per)
        .zip(scalars.par_chunks(per))
        .map(|(b, s)| Projective::<P>::msm_unchecked(b, s))
        .reduce(Projective::zero, |a, b| a + b))
}

/// In-place inverse FFT over the group on snarkjs' roots: `a_j <- (1/n) sum_k a_k w^(-jk)`,
/// which is [`crate::prepare`]'s `X[0]/n, X[n-i]/n` written the other way round.
pub(crate) fn group_ifft<C: CeremonyCurve, P: SWCurveConfig<ScalarField = C::ScalarField>>(
    a: &mut [Projective<P>],
) -> Result<(), CeremonyError> {
    let n = a.len();
    if n <= 1 {
        return Ok(());
    }
    let domain =
        DomainOf::<C>::new(n).map_err(|_| CeremonyError::CircuitTooBig(n.trailing_zeros()))?;
    let twiddles = powers(domain.group_gen_inv(), n / 2);
    bit_reverse(a);
    let mut half = 1;
    while half < n {
        let stride = n / (2 * half);
        let butterfly = |k: usize, lo: &mut Projective<P>, hi: &mut Projective<P>| {
            let t = if k == 0 {
                *hi
            } else {
                sw_double_and_add_projective(hi, twiddles[k * stride].into_bigint())
            };
            *hi = *lo - t;
            *lo += t;
        };
        a.par_chunks_mut(2 * half).for_each(|block| {
            let (lo, hi) = block.split_at_mut(half);
            if half >= PAR_BUTTERFLIES {
                lo.par_iter_mut()
                    .zip(hi.par_iter_mut())
                    .enumerate()
                    .for_each(|(k, (l, h))| butterfly(k, l, h));
            } else {
                for (k, (l, h)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                    butterfly(k, l, h);
                }
            }
        });
        half *= 2;
    }
    let size_inv = domain.size_inv();
    a.par_iter_mut()
        .for_each(|p| *p = sw_double_and_add_projective(p, size_inv.into_bigint()));
    Ok(())
}

/// `G.lagrangeEvaluations` over one block: the group iFFT of the block, in affine.
///
/// The two-coset split ffjavascript takes at `bits == TWO_ADICITY + 1` is not needed:
/// BLS12-381's `Fr` has 2-adicity 32, and the largest block a power-28 ceremony prepares is
/// 2^29.
pub fn lagrange_evaluations<C: CeremonyCurve, P: SWCurveConfig<ScalarField = C::ScalarField>>(
    points: &[Affine<P>],
) -> Result<Vec<Affine<P>>, CeremonyError> {
    let n = points.len();
    if !n.is_power_of_two() {
        return Err(CeremonyError::BadParams(format!(
            "lagrange evaluations need a power-of-two block, got {n} points"
        )));
    }
    let bits = n.trailing_zeros();
    if bits > <C::ScalarField as FftField>::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(bits));
    }
    let mut a: Vec<Projective<P>> = points.par_iter().map(|p| (*p).into()).collect();
    group_ifft::<C, P>(&mut a)?;
    Ok(crate::setup::to_affine(&a))
}

/// `processSection` of `prepare phase2` for one pair of sections: one block per power,
/// ascending, and one extra block for section 2, whose last input is the point at infinity.
pub fn prepare_section<C: CeremonyCurve, G: Group<C>>(
    src: &PtauOf<C>,
    out: &mut BinFileWriter,
    from: u32,
    to: u32,
) -> Result<(), CeremonyError> {
    let power = src.header().power;
    let last = if from == S_TAU_G1 { power + 1 } else { power };
    out.start_section(to)?;
    for p in 0..=last {
        let n = 1usize << p;
        let input = if p <= power {
            src.points::<G>(from, 0, n)?
        } else {
            let mut input = src.points::<G>(from, 0, n - 1)?;
            input.push(Affine::identity());
            input
        };
        let block = lagrange_evaluations::<C, G::Config>(&input)?;
        G::write_slice(out, &block)?;
    }
    out.end_section()
}

/// One output point per slot of `groth16 setup`, each the sum of its terms: a coefficient
/// of 1 or -1 an addition, a slot of [`MULTIEXP_MIN_TERMS`] or more one multiexp, and
/// everything else one multiplication a term. An error is the one of the lowest failing
/// slot.
pub fn compose<P, B, S>(
    slots: SlotRange<'_>,
    base: B,
    scalar: S,
) -> Result<Vec<Affine<P>>, CeremonyError>
where
    P: SWCurveConfig,
    B: Fn(&PointTerm) -> Result<Affine<P>, CeremonyError> + Sync,
    S: Fn(&PointTerm) -> Result<P::ScalarField, CeremonyError> + Sync,
{
    let minus_one = -P::ScalarField::one();
    let sums = snarkrs_formats::binfile::collect_records(
        (0..slots.len()).into_par_iter().map(|k| {
            let slot = slots.slot(k);
            let mut points = Vec::with_capacity(slot.len());
            let mut scalars = Vec::with_capacity(slot.len());
            for term in slot {
                points.push(base(term)?);
                scalars.push(scalar(term)?);
            }
            if slot.len() >= MULTIEXP_MIN_TERMS {
                return Ok::<_, CeremonyError>(Projective::<P>::msm_unchecked(&points, &scalars));
            }
            let mut acc = Projective::<P>::zero();
            for (p, s) in points.iter().zip(&scalars) {
                if s.is_one() {
                    acc += p;
                } else if *s == minus_one {
                    acc -= p;
                } else if !s.is_zero() {
                    acc += *p * s;
                }
            }
            Ok(acc)
        }),
        Projective::<P>::zero(),
    )?;
    Ok(crate::setup::to_affine(&sums))
}

/// `sum_i c_i * P_i` into each of `sums`, every `c_i` below 2^13 and drawn the way
/// [`crate::contribute`]'s bucket sweep draws them: two to a word, low half first.
/// Plain additions, no endomorphism, so the sums are the true ones on any point.
pub fn sweep<P: SWCurveConfig>(
    points: &[Affine<P>],
    rng: &mut CeremonyRng,
    sums: &mut [Projective<P>],
) {
    if sums.is_empty() {
        return;
    }
    let n = points.len();
    let mask = (1u32 << crate::contribute::SWEEP_BITS) - 1;
    let mut scalars = vec![0u16; sums.len() * n];
    for pair in scalars.chunks_mut(2) {
        let w = rng.next_u32();
        pair[0] = (w & mask) as u16;
        if let Some(c) = pair.get_mut(1) {
            *c = (w >> 16 & mask) as u16;
        }
    }
    for (k, sum) in sums.iter_mut().enumerate() {
        let part = points
            .par_iter()
            .zip(&scalars[k * n..(k + 1) * n])
            .map(|(p, &c)| p.mul_bigint([c as u64]))
            .reduce(Projective::zero, |a, b| a + b);
        *sum += part;
    }
}

/// `x` reduced to the canonical integer of a prime field, the decimal snarkjs prints.
pub fn dec<F: PrimeField>(x: &F) -> String {
    x.into_bigint().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Projective};
    use snarkrs_field::{CurveGroup, PrimeGroup};

    /// The naive inverse DFT over G1 against the butterflies, on snarkjs' roots.
    #[test]
    fn group_ifft_is_the_inverse_dft() {
        for bits in 0..6u32 {
            let n = 1usize << bits;
            let g = G1Projective::generator();
            let input: Vec<_> = (0..n)
                .map(|i| (g * Fr::from(3 + i as u64)).into_affine())
                .collect();
            let got = lagrange_evaluations::<Bls12_381, _>(&input).unwrap();
            let d = DomainOf::<Bls12_381>::new(n).unwrap();
            for (j, out) in got.iter().enumerate() {
                let mut want = G1Projective::zero();
                for (k, p) in input.iter().enumerate() {
                    want += *p * d.group_gen_inv().pow([(j * k) as u64]);
                }
                want *= d.size_inv();
                assert_eq!(*out, want.into_affine(), "bits={bits} j={j}");
            }
        }
    }

    #[test]
    fn ntt_is_the_dft() {
        let n = 16;
        let d = DomainOf::<Bls12_381>::new(n).unwrap();
        let a: Vec<Fr> = (0..n).map(|i| Fr::from(7 * i as u64 + 1)).collect();
        let mut got = a.clone();
        ntt(&mut got, d.group_gen());
        for (k, g) in got.iter().enumerate() {
            let want: Fr = a
                .iter()
                .enumerate()
                .map(|(j, x)| *x * d.group_gen().pow([(j * k) as u64]))
                .sum();
            assert_eq!(*g, want);
        }
    }
}
