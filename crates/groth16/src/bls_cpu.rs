//! The tuned BLS12-381 CPU backend: stages 0-9 on `snarkrs_field::bls12_381`'s raw layer,
//! `snarkrs_ntt::bls12_381`'s coset transform and `snarkrs_msm::bls12_381`'s Pippenger.
//!
//! Fresh for this curve, beside BN254's [`crate::cpu`], which it shares nothing with. Its
//! output is bit for bit [`crate::ark_cpu::ArkCpuBackend`]'s on every BLS12-381 key: same
//! H on snarkjs' odd coset (built from `DomainOf`'s `5^t` roots, not ark's), same five MSM
//! results.
//!
//! A gnark key ([`HBasis::GnarkBitReversed`]) proves from A.w and B.w rows on gnark-crypto's
//! domain ([`DomainOf::gnark`], ark's `7^t` roots, which its queries are Lagrange bases
//! over): H on the odd coset of that domain, then back to its coefficients times `1/t = -1/2`
//! in the bit-reversed order of `pk.G1.Z`, as BN254's CPU backend does on its one domain.
//!
//! The MSMs use the GLV endomorphism, which is only multiplication by `lambda` on the
//! prime-order subgroup: on a key whose bases are outside it the results differ from ark's
//! Pippenger (both are then meaningless). [`check_key`] runs the batched subgroup check on
//! every query section.
//!
//! [`BlsCpuBackend::constant_work`] makes stage 0 and the MSMs follow the key and not the
//! witness, as BN254's `CpuBackend::constant_work`: every nonzero of A and B is multiplied
//! by its witness value, and every MSM runs under `snarkrs_msm::bls12_381::Work::Constant`.

use web_time::Instant;

use crate::cpu::{pick, spare_after, MemPolicy};
use crate::{Backend, HPolyOf, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};
use rayon::prelude::*;
use snarkrs_field::bls12_381::raw::{fr_slice_as_raw, RawFr};
use snarkrs_field::bls12_381::subgroup::{check_g1, check_g2, SubgroupError};
use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Projective, G2Projective};
use snarkrs_field::{DomainOf, Field, Zero};
use snarkrs_formats::{HBasis, Matrix, ProvingKeyOf};
use snarkrs_msm::bls12_381::{msm_view_on, G1Bases, G2Bases, Work};
use snarkrs_ntt::bls12_381::CosetNtt;

const NAME: &str = "bls-cpu";

fn bad(reason: String) -> ProveError {
    ProveError::Backend {
        backend: NAME,
        reason,
    }
}

/// The pool the MSMs plan for, which all run at once: the merged H and L carry about half
/// of the MSM work and A, B1 and B2 the rest, so each is planned for half the pool. On the
/// c7i at 8 threads that is 3-11% off the whole proof from 7k to 301k constraints against
/// planning each for all of it, which splits every window into ranges whose bucket
/// reductions the four MSMs' windows did not need.
fn msm_threads() -> usize {
    rayon::current_num_threads().div_ceil(2)
}

/// The tuned BLS12-381 CPU backend. Its pool is the global rayon pool.
#[derive(Default)]
pub struct BlsCpuBackend {
    constant_work: bool,
}

impl BlsCpuBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Stage 0 and the MSMs with no zero or one shortcut, so proving time does not reveal
    /// how many witness entries are zero or one; see `snarkrs_msm::bls12_381::Work`. Same
    /// proof as [`BlsCpuBackend::new`].
    pub fn constant_work() -> Self {
        Self {
            constant_work: true,
        }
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
        let mut circuit = BlsCpuCircuit::new(pk)?;
        if self.constant_work {
            circuit.work = Work::Constant;
        }
        Ok(Box::new(circuit))
    }
}

/// Which of the queries, H and L together, A, B in G2 and B in G1, keep their GLV images
/// stored, from what each image set takes (`bytes`, zero where the IFMA rows carry them
/// anyway): in that order, each if it fits what the ones before left of the budget. A query
/// without them makes each image as the fill reads it, one field multiplication a slot, so
/// storing them is memory for speed, sized as BN254's shifted bases are: `G16_BLS_GLV_IMAGES`
/// is `0` for none, `1` for all, a limit in MiB, or `auto` (the default) for what `spare`,
/// the memory a precompute may take, allows; all where the platform does not say.
fn glv_images(bytes: [usize; 4], policy: MemPolicy, spare: Option<usize>) -> [bool; 4] {
    let budget = match policy {
        MemPolicy::Off => 0,
        MemPolicy::Auto => spare.unwrap_or(usize::MAX),
        MemPolicy::Limit(b) => b,
    };
    let fit = pick(bytes, budget);
    std::array::from_fn(|i| bytes[i] == 0 || fit[i])
}

/// [`glv_images`] for `pk`: the image bytes of its four queries, and what may be spent once a
/// proof's working set is counted out: stage 0's three vectors, the private witness behind
/// H, the scans' two 20-byte entries a base, the bases' own coordinates (as many bytes as
/// their images) and room for the bucket arrays.
fn key_glv_images(pk: &ProvingKeyOf<Bls12_381>, n: usize) -> [bool; 4] {
    let hl = pk.h_query.len() + pk.l_query.len();
    let bytes = [
        G1Bases::image_bytes(hl),
        G1Bases::image_bytes(pk.a_query.len()),
        G2Bases::image_bytes(pk.b_g2_query.len()),
        G1Bases::image_bytes(pk.b_g1_query.len()),
    ];
    let policy = MemPolicy::from_env("G16_BLS_GLV_IMAGES").unwrap_or(MemPolicy::Auto);
    let spare = (policy == MemPolicy::Auto)
        .then(|| {
            let bases = hl + pk.a_query.len() + pk.b_g2_query.len() + pk.b_g1_query.len();
            let (n, m) = (n as u64, pk.n_vars as u64);
            let images: u64 = bytes.iter().map(|&b| b as u64).sum();
            spare_after(3 * 32 * n + 32 * m + 40 * bases as u64 + images + (256 << 20))
        })
        .flatten();
    glv_images(bytes, policy, spare)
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
    /// [`Work::Constant`] under [`BlsCpuBackend::constant_work`], for stage 0 too.
    work: Work,
}

impl BlsCpuCircuit {
    pub fn new(mut pk: ProvingKeyOf<Bls12_381>) -> Result<Self, ProveError> {
        let gnark = pk.h_basis == HBasis::GnarkBitReversed;
        let domain = if gnark {
            DomainOf::<Bls12_381>::gnark(pk.domain_size)
        } else {
            DomainOf::<Bls12_381>::new(pk.domain_size)
        }
        .map_err(|e| bad(e.to_string()))?;
        if domain.size() != pk.domain_size {
            return Err(bad(format!(
                "domain size {} is not a power of two",
                pk.domain_size
            )));
        }
        let shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;
        // A gnark key carries no matrices; it proves from rows only.
        if !gnark {
            pk.coeffs
                .check_structure(domain.size(), pk.n_vars)
                .map_err(|e| bad(e.to_string()))?;
        }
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
            ("H", pk.h_query.len(), pk.h_basis.bases(domain.size())),
        ];
        for (what, got, want) in lengths {
            if got != want {
                return Err(bad(format!(
                    "{what} query has {got} bases, expected {want}"
                )));
            }
        }
        let [hl_images, a_images, b_g2_images, b_g1_images] = key_glv_images(&pk, domain.size());
        let ((ntt, (a, b_g1)), (b_g2, hl)) = rayon::join(
            || {
                rayon::join(
                    || {
                        if gnark {
                            // `1/t` on the odd coset is `-1/2`, folded into the coefficients.
                            let half = Fr::from(2u64).inverse().expect("2 is a unit mod r");
                            CosetNtt::with_coefficients(&domain, shift, -half)
                        } else {
                            CosetNtt::new(&domain, shift)
                        }
                    },
                    || {
                        rayon::join(
                            || G1Bases::from_parts_with(&[&pk.a_query], a_images),
                            || G1Bases::from_parts_with(&[&pk.b_g1_query], b_g1_images),
                        )
                    },
                )
            },
            || {
                rayon::join(
                    || G2Bases::from_parts_with(&[&pk.b_g2_query], b_g2_images),
                    || G1Bases::from_parts_with(&[&pk.h_query, &pk.l_query], hl_images),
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
            work: Work::Variable,
        })
    }

    /// Row `c` of `matrix` times the witness, with `mul` for the terms that need a
    /// multiply. Witness values 0 and 1, which are most of a bit-heavy circuit's, skip the
    /// multiply; exact either way. Off under constant work, where the skip is the leak.
    #[inline(always)]
    fn row(
        &self,
        m: usize,
        w: &[RawFr],
        values: &[RawFr],
        c: usize,
        mul: &impl Fn(RawFr, RawFr) -> RawFr,
    ) -> RawFr {
        let coeffs = &self.pk.coeffs;
        let lo = coeffs.row_ptr[m][c] as usize;
        let hi = coeffs.row_ptr[m][c + 1] as usize;
        let signal = &coeffs.signal[m][lo..hi];
        let value_id = &coeffs.value_id[m][lo..hi];
        let mut acc = RawFr::ZERO;
        for (&s, &v) in signal.iter().zip(value_id) {
            let x = w[s as usize];
            if self.work == Work::Variable {
                if x.is_zero() {
                    continue;
                }
                if x == RawFr::ONE {
                    acc = acc.add(values[v as usize]);
                    continue;
                }
            }
            acc = acc.add(mul(values[v as usize], x));
        }
        acc
    }

    /// Stage 0: A and B gathered and `C = A*B`, in one pass over the rows. `a` gets room
    /// for `spare` more elements, where `h_and_msms` puts the private witness behind H.
    fn gather_abc(
        &self,
        witness: &[Fr],
        spare: usize,
        mul: impl Fn(RawFr, RawFr) -> RawFr + Sync,
    ) -> (Vec<Fr>, Vec<Fr>, Vec<Fr>) {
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
                    let p = self.row(Matrix::A.index(), w, values, r, &mul);
                    let q = self.row(Matrix::B.index(), w, values, r, &mul);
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
        self.refuse_gnark_key()?;
        let start = Instant::now();
        let (a, b, c) = self.gather_abc(witness, spare, |v, x| v.mul(x));
        t.gather_us += start.elapsed().as_micros() as u64;

        // Stage 4: `A*B - C` with no division, as snarkjs' joinABC; section 9's bases fold
        // the vanishing polynomial in.
        Ok(HPolyOf::Host(self.h_from_abc(a, b, c, t)?))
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

    /// `compute_h`, `msms` and `h_and_msms` are the zkey path: stage 0 gathers from the
    /// key's matrices, and stage 9 takes `H` on the odd coset. A gnark key has neither.
    fn refuse_gnark_key(&self) -> Result<(), ProveError> {
        if self.pk.h_basis == HBasis::GnarkBitReversed {
            return Err(bad(
                "a gnark key carries no constraint matrices; prove it from A.w and B.w with \
                 `h_and_msms_from_rows`"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Stages 1-4 on stage 0's three vectors: `A*B - C` on the odd coset into `a`, which
    /// for a gnark key then becomes H's coefficients over `t`, bit-reversed, the last one
    /// (always zero) dropped. `b` and `c` are scrubbed.
    fn h_from_abc(
        &self,
        mut a: Vec<Fr>,
        mut b: Vec<Fr>,
        mut c: Vec<Fr>,
        t: &mut StageTimings,
    ) -> Result<Vec<Fr>, ProveError> {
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
        if self.pk.h_basis == HBasis::SnarkjsOddCoset {
            return Ok(a);
        }

        let start = Instant::now();
        self.ntt.coset_to_coefficients(&mut a);
        t.ntt_us += start.elapsed().as_micros() as u64;
        // `bitrev(n - 1) = n - 1`. `A*B - C` vanishes on the domain and has degree at most
        // `2n - 2`, so its quotient has degree at most `n - 2`; a nonzero here is the
        // arithmetic above gone wrong.
        let n = a.len();
        if !a[n - 1].is_zero() {
            crate::scrub(&mut a);
            return Err(bad(format!(
                "H has a nonzero coefficient {}, so the quotient by the vanishing polynomial \
                 is not exact",
                n - 1
            )));
        }
        a.truncate(n - 1);
        Ok(a)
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
        self.refuse_gnark_key()?;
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
        let (work, threads) = (self.work, msm_threads());
        let start = Instant::now();
        let ((a_g1, b_g2), ((b_g1, l_g1), h_g1)): (
            (G1Projective, G2Projective),
            ((G1Projective, G1Projective), G1Projective),
        ) = rayon::join(
            || {
                rayon::join(
                    || msm_view_on(self.a.all(), witness, work, threads),
                    || msm_view_on(self.b_g2.all(), witness, work, threads),
                )
            },
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || msm_view_on(self.b_g1.all(), witness, work, threads),
                            || msm_view_on(lv, private, work, threads),
                        )
                    },
                    || msm_view_on(hv, h, work, threads),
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
        self.merged_msms(witness, h, t)
    }

    /// Stages 1-9 from the caller's rows, the only way a gnark key proves; a zkey proves
    /// this way too. The rows are copied into domain-sized buffers, zero padded.
    fn h_and_msms_from_rows(
        &self,
        witness: &[Fr],
        a_rows: &[Fr],
        b_rows: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        let n = self.domain.size();
        if a_rows.len() != b_rows.len() || a_rows.len() > n {
            return Err(bad(format!(
                "A.w has {} rows and B.w has {}; both must be one per constraint, at most the \
                 domain size {n}",
                a_rows.len(),
                b_rows.len()
            )));
        }
        // Stage 0, handed over: C is A*B on the rows, and the padding rows are zero in all
        // three. H's buffer has room for the private witness behind it.
        let start = Instant::now();
        let n_priv = self.hl.len() - self.h_len;
        let pad = |rows: &[Fr], spare: usize| {
            let mut v = Vec::with_capacity(n + spare);
            v.extend_from_slice(rows);
            v.resize(n, Fr::from(0u64));
            v
        };
        let (a, b) = rayon::join(|| pad(a_rows, n_priv), || pad(b_rows, 0));
        let c: Vec<Fr> = a
            .par_iter()
            .zip(b.par_iter())
            .map(|(x, y)| RawFr::from_fr(x).mul(RawFr::from_fr(y)).to_fr())
            .collect();
        t.gather_us += start.elapsed().as_micros() as u64;
        let mut h = HPolyOf::<Bls12_381>::Host(self.h_from_abc(a, b, c, t)?);
        let HPolyOf::Host(h) = &mut h else {
            unreachable!("built on the host one line up");
        };
        self.merged_msms(witness, h, t)
    }
}

impl BlsCpuCircuit {
    /// Stages 5-9 with stages 8 and 9 as one MSM over `hl`: `h` is H's scalars for the H
    /// query, and the private witness goes in behind them.
    fn merged_msms(
        &self,
        witness: &[Fr],
        h: &mut Vec<Fr>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        if h.len() != self.h_len {
            return Err(bad(format!(
                "h has {} entries, the H query {}",
                h.len(),
                self.h_len
            )));
        }
        // Into the room left for it, so no reallocation leaves an unscrubbed copy of H
        // behind; the caller's `HPolyOf` scrubs the whole buffer when it drops.
        let n_priv = self.hl.len() - self.h_len;
        debug_assert!(h.capacity() >= h.len() + n_priv);
        h.extend_from_slice(&witness[self.pk.n_public + 1..]);
        let (work, threads) = (self.work, msm_threads());
        let start = Instant::now();
        let ((a_g1, b_g2), (b_g1, l_g1)): (
            (G1Projective, G2Projective),
            (G1Projective, G1Projective),
        ) = rayon::join(
            || {
                rayon::join(
                    || msm_view_on(self.a.all(), witness, work, threads),
                    || msm_view_on(self.b_g2.all(), witness, work, threads),
                )
            },
            || {
                rayon::join(
                    || msm_view_on(self.b_g1.all(), witness, work, threads),
                    || msm_view_on(self.hl.all(), h, work, threads),
                )
            },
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

#[cfg(test)]
mod tests {
    use super::*;
    use ark_std::UniformRand;
    use snarkrs_field::One;
    use std::sync::atomic::{AtomicUsize, Ordering};

    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    fn tiny_key() -> Option<ProvingKeyOf<Bls12_381>> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts-bls12381/tiny_mul/circuit.zkey");
        if !path.is_file() {
            resources::skip(
                "BLS CPU circuit tests: missing bench/artifacts-bls12381/tiny_mul/circuit.zkey",
            );
            return None;
        }
        Some(snarkrs_formats::bls12_381::ProvingKey::load_unchecked(&path).unwrap())
    }

    /// Under constant work every nonzero of both matrices reaches the multiply, whatever the
    /// witness, and stage 0 is the variable one's. Counts terms, not time.
    #[test]
    fn constant_work_gather_matches_and_multiplies_every_term() {
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let variable = BlsCpuCircuit::new(pk).unwrap();
        let mut constant = BlsCpuCircuit::new(pk2).unwrap();
        constant.work = Work::Constant;
        let n = variable.pk.n_vars;
        let mut rng = ark_std::test_rng();
        let v = Fr::rand(&mut rng);
        let witnesses = [
            vec![Fr::zero(); n],
            vec![Fr::one(); n],
            (0..n).map(|i| Fr::from((i % 2) as u64)).collect(),
            (0..n).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>(),
            vec![v; n],
        ];
        let nnz: usize = Matrix::BOTH
            .iter()
            .map(|m| *variable.pk.coeffs.row_ptr[m.index()].last().unwrap() as usize)
            .sum();
        assert!(nnz > 0);
        for witness in &witnesses {
            let want = variable.gather_abc(witness, 0, |v, x| v.mul(x));
            let terms = AtomicUsize::new(0);
            let got = constant.gather_abc(witness, 0, |v, x| {
                terms.fetch_add(1, Ordering::Relaxed);
                v.mul(x)
            });
            assert_eq!(terms.into_inner(), nnz);
            assert_eq!(got, want);
        }
    }

    /// The images go to the queries in order while they fit, every one under `1` or where
    /// the platform does not say, none under `0`, and a query with nothing to store keeps
    /// its (row-borne) images whatever the budget.
    #[test]
    fn glv_images_follow_the_budget() {
        let bytes = [40, 10, 20, 5];
        let cases = [
            (MemPolicy::Off, None, [false; 4]),
            (MemPolicy::Limit(0), None, [false; 4]),
            (MemPolicy::Limit(40), None, [true, false, false, false]),
            (MemPolicy::Limit(45), None, [true, false, false, true]),
            (MemPolicy::Limit(usize::MAX), None, [true; 4]),
            (MemPolicy::Auto, None, [true; 4]),
            (MemPolicy::Auto, Some(30), [false, true, true, false]),
            (MemPolicy::Auto, Some(0), [false; 4]),
        ];
        for (policy, spare, want) in cases {
            assert_eq!(
                glv_images(bytes, policy, spare),
                want,
                "{policy:?} {spare:?}"
            );
        }
        assert_eq!(glv_images([0; 4], MemPolicy::Off, None), [true; 4]);
        assert_eq!(
            glv_images([0, 10, 0, 10], MemPolicy::Limit(10), None),
            [true, true, true, false]
        );
    }

    /// Bases without their images prove what the stored ones do: the deterministic trace is
    /// equal, under both kinds of work.
    #[test]
    fn bare_bases_trace_equals_stored() {
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let mut bare = BlsCpuCircuit::new(pk).unwrap();
        bare.a = G1Bases::from_parts_with(&[&pk2.a_query], false);
        bare.b_g1 = G1Bases::from_parts_with(&[&pk2.b_g1_query], false);
        bare.b_g2 = G2Bases::from_parts_with(&[&pk2.b_g2_query], false);
        bare.hl = G1Bases::from_parts_with(&[&pk2.h_query, &pk2.l_query], false);
        let mut stored = BlsCpuCircuit::new(pk2).unwrap();
        let n = bare.pk.n_vars;
        let mut rng = ark_std::test_rng();
        let mut w: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
        w[0] = Fr::one();
        for work in [Work::Variable, Work::Constant] {
            (bare.work, stored.work) = (work, work);
            let mut t = StageTimings::default();
            let a = crate::prove::prove_trace(&bare, &w, &mut t).unwrap();
            let b = crate::prove::prove_trace(&stored, &w, &mut t).unwrap();
            assert!(crate::trace::diff(&a, &b).is_empty(), "{work:?}");
        }
    }
}
