//! The tuned BLS12-381 CPU backend: stages 0-9 on `snarkrs_field::bls12_381`'s raw layer,
//! `snarkrs_ntt::bls12_381`'s coset transform and `snarkrs_msm::bls12_381`'s Pippenger.
//!
//! Fresh for this curve, beside BN254's [`crate::cpu`], which it shares nothing with. Its
//! output is bit for bit [`crate::ark_cpu::ArkCpuBackend`]'s on every BLS12-381 key: same
//! H on snarkjs' odd coset (built from `DomainOf`'s `5^t` roots, not ark's), same five MSM
//! results.
//!
//! The MSMs use the GLV endomorphism, which is only multiplication by `lambda` on the
//! prime-order subgroup: on a key whose bases are outside it the results differ from ark's
//! Pippenger (both are then meaningless). [`check_key`] runs the batched subgroup check on
//! every query section.

use web_time::Instant;

use crate::{Backend, HPolyOf, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};
use rayon::prelude::*;
use snarkrs_field::bls12_381::raw::{fr_slice_as_raw, RawFr};
use snarkrs_field::bls12_381::subgroup::{check_g1, check_g2, SubgroupError};
use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Projective, G2Projective};
use snarkrs_field::DomainOf;
use snarkrs_formats::{HBasis, Matrix, ProvingKeyOf};
use snarkrs_msm::bls12_381::{msm, msm_view, G1Bases, G2Bases};
use snarkrs_ntt::bls12_381::CosetNtt;

const NAME: &str = "bls-cpu";

fn bad(reason: String) -> ProveError {
    ProveError::Backend {
        backend: NAME,
        reason,
    }
}

/// The tuned BLS12-381 CPU backend. Its pool is the global rayon pool.
#[derive(Default)]
pub struct BlsCpuBackend;

impl BlsCpuBackend {
    pub fn new() -> Self {
        Self
    }
}

impl Backend<Bls12_381> for BlsCpuBackend {
    fn name(&self) -> &'static str {
        NAME
    }

    fn prepare(
        &self,
        pk: ProvingKeyOf<Bls12_381>,
    ) -> Result<Box<dyn PreparedCircuit<Bls12_381>>, ProveError> {
        Ok(Box::new(BlsCpuCircuit::new(pk)?))
    }
}

/// Every query section of a BLS12-381 key on its curve and in the prime-order subgroup, by
/// the batched check of `snarkrs_field::bls12_381::subgroup` (`2^-64` soundness), with the
/// zkey section number of the first failure. `rng` must be unpredictable to whoever made
/// the key.
pub fn check_key<R: ark_std::rand::RngCore + ?Sized>(
    pk: &ProvingKeyOf<Bls12_381>,
    rng: &mut R,
) -> Result<(), (u32, SubgroupError)> {
    let g1 = [
        (5, &pk.a_query),
        (6, &pk.b_g1_query),
        (8, &pk.l_query),
        (9, &pk.h_query),
    ];
    for (section, q) in g1 {
        check_g1(q, rng).map_err(|e| (section, e))?;
    }
    check_g2(&pk.b_g2_query, rng).map_err(|e| (7, e))
}

/// A key prepared by [`BlsCpuBackend`]: the coefficients, the coset tables and every query
/// in the MSM's GLV layout. The key's own query vectors are dropped once copied, so
/// [`PreparedCircuit::key`] returns them empty.
pub struct BlsCpuCircuit {
    pk: ProvingKeyOf<Bls12_381>,
    domain: DomainOf<Bls12_381>,
    ntt: CosetNtt,
    a: G1Bases,
    b_g1: G1Bases,
    b_g2: G2Bases,
    /// The H query then the L query, so [`PreparedCircuit::h_and_msms`] can run stages 8
    /// and 9 as one Pippenger over both: one set of bucket reductions instead of two.
    hl: G1Bases,
    /// Where L starts in `hl`.
    h_len: usize,
}

impl BlsCpuCircuit {
    pub fn new(mut pk: ProvingKeyOf<Bls12_381>) -> Result<Self, ProveError> {
        if pk.h_basis != HBasis::SnarkjsOddCoset {
            return Err(bad("only snarkjs keys are proved here".into()));
        }
        let domain = DomainOf::<Bls12_381>::new(pk.domain_size).map_err(|e| bad(e.to_string()))?;
        if domain.size() != pk.domain_size {
            return Err(bad(format!(
                "domain size {} is not a power of two",
                pk.domain_size
            )));
        }
        let shift = domain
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
        let ((ntt, (a, b_g1)), (b_g2, hl)) = rayon::join(
            || {
                rayon::join(
                    || CosetNtt::new(&domain, shift),
                    || {
                        rayon::join(
                            || G1Bases::new(&pk.a_query),
                            || G1Bases::new(&pk.b_g1_query),
                        )
                    },
                )
            },
            || {
                rayon::join(
                    || G2Bases::new(&pk.b_g2_query),
                    || G1Bases::from_parts(&[&pk.h_query, &pk.l_query]),
                )
            },
        );
        let h_len = pk.h_query.len();
        for q in [
            &mut pk.a_query,
            &mut pk.b_g1_query,
            &mut pk.l_query,
            &mut pk.h_query,
        ] {
            *q = Vec::new();
        }
        pk.b_g2_query = Vec::new();
        Ok(Self {
            pk,
            domain,
            ntt,
            a,
            b_g1,
            b_g2,
            hl,
            h_len,
        })
    }

    /// Row `c` of `matrix` times the witness. Witness values 0 and 1, which are most of a
    /// bit-heavy circuit's, skip the multiply; exact either way.
    #[inline(always)]
    fn row(&self, m: usize, w: &[RawFr], values: &[RawFr], c: usize) -> RawFr {
        let coeffs = &self.pk.coeffs;
        let lo = coeffs.row_ptr[m][c] as usize;
        let hi = coeffs.row_ptr[m][c + 1] as usize;
        let signal = &coeffs.signal[m][lo..hi];
        let value_id = &coeffs.value_id[m][lo..hi];
        let mut acc = RawFr::ZERO;
        for (&s, &v) in signal.iter().zip(value_id) {
            let x = w[s as usize];
            if x.is_zero() {
                continue;
            }
            let v = values[v as usize];
            acc = acc.add(if x == RawFr::ONE { v } else { v.mul(x) });
        }
        acc
    }

    /// Stage 0: A and B gathered and `C = A*B`, in one pass over the rows. `a` gets room
    /// for `spare` more elements, where `h_and_msms` puts the private witness behind H.
    fn gather_abc(&self, witness: &[Fr], spare: usize) -> (Vec<Fr>, Vec<Fr>, Vec<Fr>) {
        let n = self.domain.size();
        let w = fr_slice_as_raw(witness);
        let values = fr_slice_as_raw(&self.pk.coeffs.values);
        let mut a = Vec::with_capacity(n + spare);
        a.resize(n, Fr::from(0u64));
        let (mut b, mut c) = (vec![Fr::from(0u64); n], vec![Fr::from(0u64); n]);
        a.par_chunks_mut(1 << 10)
            .zip(b.par_chunks_mut(1 << 10))
            .zip(c.par_chunks_mut(1 << 10))
            .enumerate()
            .for_each(|(k, ((a, b), c))| {
                for (j, ((x, y), z)) in a.iter_mut().zip(b).zip(c).enumerate() {
                    let r = (k << 10) + j;
                    let p = self.row(Matrix::A.index(), w, values, r);
                    let q = self.row(Matrix::B.index(), w, values, r);
                    *x = p.to_fr();
                    *y = q.to_fr();
                    *z = p.mul(q).to_fr();
                }
            });
        (a, b, c)
    }

    /// [`PreparedCircuit::compute_h`], H's buffer with room for `spare` more elements.
    fn compute_h_with(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
        spare: usize,
    ) -> Result<HPolyOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        let start = Instant::now();
        let (mut a, mut b, mut c) = self.gather_abc(witness, spare);
        t.gather_us += start.elapsed().as_micros() as u64;

        let start = Instant::now();
        rayon::join(
            || self.ntt.intt_coset_ntt(&mut a),
            || {
                rayon::join(
                    || self.ntt.intt_coset_ntt(&mut b),
                    || self.ntt.intt_coset_ntt(&mut c),
                )
            },
        );
        t.ntt_us += start.elapsed().as_micros() as u64;

        // Stage 4: `A*B - C` with no division, as snarkjs' joinABC; section 9's bases fold
        // the vanishing polynomial in.
        let start = Instant::now();
        a.par_iter_mut()
            .zip(b.par_iter())
            .zip(c.par_iter())
            .for_each(|((x, y), z)| {
                let (x0, y, z) = (RawFr::from_fr(x), RawFr::from_fr(y), RawFr::from_fr(z));
                *x = x0.mul(y).sub(z).to_fr();
            });
        crate::scrub(&mut b);
        crate::scrub(&mut c);
        t.pointwise_us += start.elapsed().as_micros() as u64;
        Ok(HPolyOf::Host(a))
    }

    fn check_witness(&self, witness: &[Fr]) -> Result<(), ProveError> {
        if witness.len() != self.pk.n_vars {
            return Err(ProveError::WitnessLength {
                got: witness.len(),
                want: self.pk.n_vars,
            });
        }
        Ok(())
    }
}

impl PreparedCircuit<Bls12_381> for BlsCpuCircuit {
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
    fn key(&self) -> &ProvingKeyOf<Bls12_381> {
        &self.pk
    }

    fn compute_h(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<HPolyOf<Bls12_381>, ProveError> {
        self.compute_h_with(witness, t, 0)
    }

    fn msms(
        &self,
        witness: &[Fr],
        h: &HPolyOf<Bls12_381>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        let h = h
            .to_host()
            .ok_or_else(|| bad("compute_h output came from another backend".into()))?;
        if h.len() != self.h_len {
            return Err(bad(format!(
                "h has {} entries, domain size is {}",
                h.len(),
                self.h_len
            )));
        }
        let private = &witness[self.pk.n_public + 1..];
        let (hv, lv) = (
            self.hl.view(0..self.h_len),
            self.hl.view(self.h_len..self.hl.len()),
        );
        let start = Instant::now();
        let ((a_g1, b_g2), ((b_g1, l_g1), h_g1)): (
            (G1Projective, G2Projective),
            ((G1Projective, G1Projective), G1Projective),
        ) = rayon::join(
            || rayon::join(|| msm(&self.a, witness), || msm(&self.b_g2, witness)),
            || {
                rayon::join(
                    || rayon::join(|| msm(&self.b_g1, witness), || msm_view(lv, private)),
                    || msm_view(hv, h),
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

    /// Stages 0-9 with stages 8 and 9 as one MSM over `hl`, the private witness copied in
    /// behind H; `l_g1` carries their sum and `h_g1` is zero, which assembly only adds.
    fn h_and_msms(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        let n_priv = self.hl.len() - self.h_len;
        let mut h = self.compute_h_with(witness, t, n_priv)?;
        let HPolyOf::Host(h) = &mut h else {
            unreachable!("compute_h_with returns H on the host");
        };
        // Into the room `compute_h_with` left, so no reallocation leaves an unscrubbed copy
        // of H behind; the `HPolyOf` scrubs the whole buffer when it drops.
        debug_assert!(h.capacity() >= h.len() + n_priv);
        h.extend_from_slice(&witness[self.pk.n_public + 1..]);
        let start = Instant::now();
        let ((a_g1, b_g2), (b_g1, l_g1)): (
            (G1Projective, G2Projective),
            (G1Projective, G1Projective),
        ) = rayon::join(
            || rayon::join(|| msm(&self.a, witness), || msm(&self.b_g2, witness)),
            || rayon::join(|| msm(&self.b_g1, witness), || msm(&self.hl, h)),
        );
        t.msm_us += start.elapsed().as_micros() as u64;
        Ok(MsmOutputsOf {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1: G1Projective::default(),
        })
    }
}
