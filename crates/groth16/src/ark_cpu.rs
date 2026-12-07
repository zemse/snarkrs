//! Stages 0-9 on plain arkworks, for any [`Groth16Curve`].
//!
//! The reference CPU path: a CSR gather, a radix-2 NTT over [`DomainOf`] with snarkjs' odd
//! coset, and arkworks' Pippenger for the five MSMs, split over the rayon pool. Nothing in
//! it is tuned. It is how BLS12-381 proves until it has a fast path of its own, and on
//! BN254 it is a second implementation the tuned [`crate::cpu`] backend can be diffed
//! against.

use web_time::Instant;

use crate::{
    Backend, Groth16Curve, HPolyOf, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings,
};
use ark_ec::VariableBaseMSM;
use rayon::prelude::*;
use snarkrs_field::*;
use snarkrs_formats::{HBasis, Matrix, ProvingKeyOf};

/// The plain arkworks backend on curve `C`.
pub struct ArkCpuBackend<C>(core::marker::PhantomData<C>);

impl<C> ArkCpuBackend<C> {
    pub fn new() -> Self {
        Self(core::marker::PhantomData)
    }
}

impl<C> Default for ArkCpuBackend<C> {
    fn default() -> Self {
        Self::new()
    }
}

const NAME: &str = "ark-cpu";

fn bad(reason: String) -> ProveError {
    ProveError::Backend {
        backend: NAME,
        reason,
    }
}

impl<C: Groth16Curve> Backend<C> for ArkCpuBackend<C> {
    fn name(&self) -> &'static str {
        NAME
    }

    fn prepare(&self, pk: ProvingKeyOf<C>) -> Result<Box<dyn PreparedCircuit<C>>, ProveError> {
        Ok(Box::new(ArkCpuCircuit::new(pk)?))
    }
}

/// A key prepared by [`ArkCpuBackend`]: the key itself and its domain.
pub struct ArkCpuCircuit<C: Curve> {
    pk: ProvingKeyOf<C>,
    domain: DomainOf<C>,
    coset_shift: C::ScalarField,
}

impl<C: Groth16Curve> ArkCpuCircuit<C> {
    pub fn new(pk: ProvingKeyOf<C>) -> Result<Self, ProveError> {
        if pk.h_basis != HBasis::SnarkjsOddCoset {
            return Err(bad("only snarkjs keys are proved here".into()));
        }
        let domain = DomainOf::<C>::new(pk.domain_size).map_err(|e| bad(e.to_string()))?;
        if domain.size() != pk.domain_size {
            return Err(bad(format!(
                "domain size {} is not a power of two",
                pk.domain_size
            )));
        }
        let coset_shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;
        pk.coeffs
            .check_structure(domain.size(), pk.n_vars)
            .map_err(|e| bad(e.to_string()))?;
        if pk.n_vars.checked_sub(pk.n_public + 1).is_none() {
            return Err(bad(format!(
                "n_public {} exceeds n_vars {}",
                pk.n_public, pk.n_vars
            )));
        }
        let lengths = [
            ("A", pk.a_query.len(), pk.n_vars),
            ("B1", pk.b_g1_query.len(), pk.n_vars),
            ("B2", pk.b_g2_query.len(), pk.n_vars),
            ("C", pk.l_query.len(), pk.n_vars - pk.n_public - 1),
            ("H", pk.h_query.len(), domain.size()),
        ];
        for (what, got, want) in lengths {
            if got != want {
                return Err(bad(format!(
                    "{what} query has {got} bases, expected {want}"
                )));
            }
        }
        Ok(Self {
            pk,
            domain,
            coset_shift,
        })
    }

    /// Stage 0 for one matrix: `out[c] = sum over CSR row c of value * witness[signal]`.
    pub fn gather(&self, matrix: Matrix, witness: &[C::ScalarField]) -> Vec<C::ScalarField> {
        let m = matrix.index();
        let coeffs = &self.pk.coeffs;
        let rp = &coeffs.row_ptr[m];
        (0..self.domain.size())
            .into_par_iter()
            .map(|c| {
                (rp[c] as usize..rp[c + 1] as usize)
                    .map(|k| coeffs.value(m, k) * witness[coeffs.signal[m][k] as usize])
                    .sum()
            })
            .collect()
    }

    fn check_witness(&self, witness: &[C::ScalarField]) -> Result<(), ProveError> {
        if witness.len() != self.pk.n_vars {
            return Err(ProveError::WitnessLength {
                got: witness.len(),
                want: self.pk.n_vars,
            });
        }
        Ok(())
    }

    /// Evaluations on the domain to evaluations on snarkjs' odd coset: iNTT, scale
    /// coefficient `i` by `shift^i`, NTT.
    fn to_coset(&self, v: &mut [C::ScalarField]) {
        let d = &self.domain;
        ntt(v, d.group_gen_inv());
        let size_inv = d.size_inv();
        let shift = self.coset_shift;
        v.par_chunks_mut(CHUNK).enumerate().for_each(|(i, part)| {
            let mut x = shift.pow([(i * CHUNK) as u64]) * size_inv;
            for c in part {
                *c *= x;
                x *= shift;
            }
        });
        ntt(v, d.group_gen());
    }
}

/// Elements per rayon task in the elementwise passes.
const CHUNK: usize = 1 << 12;

/// In-place radix-2 NTT in natural order: `v[i] <- sum_j v[j] w^(ij)` for `w` of order
/// `v.len()`.
fn ntt<F: FftField>(v: &mut [F], w: F) {
    let n = v.len();
    if n <= 1 {
        return;
    }
    let log = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log);
        if i < j {
            v.swap(i, j);
        }
    }
    let twiddles = powers(w, n / 2);
    let mut half = 1;
    while half < n {
        let stride = n / (2 * half);
        v.par_chunks_mut(2 * half).for_each(|block| {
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

/// `sum_i bases[i] * scalars[i]`, arkworks' Pippenger on one slice per pool thread.
fn msm<G: VariableBaseMSM>(bases: &[G::MulBase], scalars: &[G::ScalarField]) -> G {
    let n = bases.len().min(scalars.len());
    if n == 0 {
        return G::zero();
    }
    let per = n.div_ceil(rayon::current_num_threads().max(1)).max(1 << 10);
    bases[..n]
        .par_chunks(per)
        .zip(scalars[..n].par_chunks(per))
        .map(|(b, s)| G::msm_unchecked(b, s))
        .reduce(G::zero, |a, b| a + b)
}

impl<C: Groth16Curve> PreparedCircuit<C> for ArkCpuCircuit<C> {
    fn backend_name(&self) -> &'static str {
        NAME
    }
    fn n_vars(&self) -> usize {
        self.pk.n_vars
    }
    fn n_public(&self) -> usize {
        self.pk.n_public
    }
    fn domain_size(&self) -> usize {
        self.domain.size()
    }
    fn key(&self) -> &ProvingKeyOf<C> {
        &self.pk
    }

    fn compute_h(
        &self,
        witness: &[C::ScalarField],
        t: &mut StageTimings,
    ) -> Result<HPolyOf<C>, ProveError> {
        self.check_witness(witness)?;
        let start = Instant::now();
        let (mut a, mut b) = rayon::join(
            || self.gather(Matrix::A, witness),
            || self.gather(Matrix::B, witness),
        );
        let mut c: Vec<_> = a.par_iter().zip(&b).map(|(x, y)| *x * y).collect();
        t.gather_us += start.elapsed().as_micros() as u64;

        let start = Instant::now();
        rayon::join(
            || self.to_coset(&mut a),
            || rayon::join(|| self.to_coset(&mut b), || self.to_coset(&mut c)),
        );
        t.ntt_us += start.elapsed().as_micros() as u64;

        let start = Instant::now();
        a.par_iter_mut()
            .zip(&b)
            .zip(&c)
            .for_each(|((x, y), z)| *x = *x * y - z);
        crate::scrub(&mut b);
        crate::scrub(&mut c);
        t.pointwise_us += start.elapsed().as_micros() as u64;
        Ok(HPolyOf::Host(a))
    }

    fn msms(
        &self,
        witness: &[C::ScalarField],
        h: &HPolyOf<C>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<C>, ProveError> {
        self.check_witness(witness)?;
        let h = h
            .to_host()
            .ok_or_else(|| bad("compute_h output came from another backend".into()))?;
        let pk = &self.pk;
        let private = &witness[pk.n_public + 1..];
        let start = Instant::now();
        let ((a_g1, b_g1), ((b_g2, l_g1), h_g1)) = rayon::join(
            || {
                rayon::join(
                    || msm::<C::G1>(&pk.a_query, witness),
                    || msm::<C::G1>(&pk.b_g1_query, witness),
                )
            },
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || msm::<C::G2>(&pk.b_g2_query, witness),
                            || msm::<C::G1>(&pk.l_query, private),
                        )
                    },
                    || msm::<C::G1>(&pk.h_query, h),
                )
            },
        );
        t.msm_us += start.elapsed().as_micros() as u64;
        Ok(MsmOutputsOf {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The NTT against the definition, on both curves' scalar fields.
    #[test]
    fn ntt_matches_the_naive_transform() {
        fn check<C: Curve>() {
            for log in 0..6 {
                let d = DomainOf::<C>::new(1 << log).unwrap();
                let input: Vec<C::ScalarField> = (0..d.size())
                    .map(|i| C::ScalarField::from(i as u64 * 7 + 3))
                    .collect();
                let mut got = input.clone();
                ntt(&mut got, d.group_gen());
                for (i, g) in got.iter().enumerate() {
                    let wi = d.group_gen().pow([i as u64]);
                    let want: C::ScalarField = input
                        .iter()
                        .enumerate()
                        .map(|(j, x)| *x * wi.pow([j as u64]))
                        .sum();
                    assert_eq!(*g, want, "{} 2^{log} index {i}", C::ID);
                }
                let mut back = got;
                ntt(&mut back, d.group_gen_inv());
                back.iter_mut().for_each(|x| *x *= d.size_inv());
                assert_eq!(back, input);
            }
        }
        check::<Bn254>();
        check::<bls12_381::Bls12_381>();
    }
}
