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
//!
//! Otherwise the witness MSMs, A, B in both groups and L, run grouped by witness value
//! (`snarkrs_msm::bls12_381::Groups`) when the witness repeats values enough; see
//! [`worth_grouping`].

use web_time::Instant;

use ark_ec::short_weierstrass::Projective;

use crate::cpu::{pick, spare_after, MemPolicy};
use crate::{Backend, HPolyOf, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};
use rayon::prelude::*;
use snarkrs_field::bls12_381::raw::{fr_slice_as_raw, RawFr};
use snarkrs_field::bls12_381::subgroup::{check_g1, check_g2, SubgroupError};
use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Projective, G2Projective};
use snarkrs_field::{DomainOf, Field, Zero};
use snarkrs_formats::{HBasis, Matrix, ProvingKeyOf};
use snarkrs_msm::bls12_381::{
    msm_grouped_on, msm_shifted, msm_view_on, BasesView, G1Bases, G2Bases, Groups, MsmCurve,
    ShiftedG1, Work,
};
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

/// Fewest bases of an H query that gets a shifted table. On an M2 Max the table takes 8 to
/// 9% off a proof at 2^18 and 2^17 bases, nothing at 2^14, and adds 3% at 2^12, where its
/// one bucket set a thread is as many additions as the plain MSM's windows.
const SHIFTED_MIN: usize = 1 << 15;

/// Whether `groups` values over `members` nonzero witness entries make the grouped MSMs
/// the cheaper ones: at most four groups to five members. A plain MSM is about 19 batched
/// additions a member (two GLV halves over nine or ten windows) and a grouped one an
/// addition a member and 19 a group, but its bases are read out of order and L leaves H's
/// windows. On an M2 Max the four are level at nine groups to ten members, alone, from
/// 3,373 members to 140,824, and L beside H is 3% of them.
fn worth_grouping(members: usize, groups: usize) -> bool {
    members > 0 && 5 * (members - groups) >= members
}

/// The tuned BLS12-381 CPU backend. Its pool is the global rayon pool.
#[derive(Default)]
pub struct BlsCpuBackend {
    constant_work: bool,
    shifted: bool,
}

impl BlsCpuBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Precompute per-window shifted copies of the H query at prepare
    /// (`snarkrs_msm::bls12_381::ShiftedBases`), if the memory free at the time allows, as
    /// BN254's `CpuBackend::with_shifted_bases`: H's MSM then runs a fifth faster, a proof
    /// 8 to 9%, and prepare takes 1.9 s instead of 40 ms at 2^18 constraints (M2 Max), for
    /// 360 MiB, so it is for a circuit that proves many times.
    /// `G16_BLS_MSM_SHIFTED` overrides it either way: `0` off, `auto` sized to free memory,
    /// `1` built whatever is free, a number a limit in MiB. Neither builds anything where
    /// the x86 IFMA fill runs, which never reads the table.
    pub fn with_shifted_bases(mut self) -> Self {
        self.shifted = true;
        self
    }

    /// Stage 0 and the MSMs with no zero or one shortcut, so proving time does not reveal
    /// how many witness entries are zero or one; see `snarkrs_msm::bls12_381::Work`. Same
    /// proof as [`BlsCpuBackend::new`].
    pub fn constant_work() -> Self {
        Self {
            constant_work: true,
            ..Self::default()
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
        let fallback = if self.shifted {
            MemPolicy::Auto
        } else {
            MemPolicy::Off
        };
        let policy = MemPolicy::from_env("G16_BLS_MSM_SHIFTED").unwrap_or(fallback);
        circuit.h_shifted = circuit.shifted_h(policy);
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
    /// The H query shifted for every window of a fixed-base MSM, if
    /// [`BlsCpuBackend::with_shifted_bases`] or `G16_BLS_MSM_SHIFTED` asked and it fit. H
    /// then runs alone through it, under either [`Work`], and L as a witness MSM.
    h_shifted: Option<ShiftedG1>,
    /// [`Work::Constant`] under [`BlsCpuBackend::constant_work`], for stage 0 too.
    work: Work,
    /// The grouped witness MSMs forced on or off, `G16_BLS_CPU_GROUP=1|0`; `None` leaves
    /// it to [`worth_grouping`]. Never on under [`Work::Constant`].
    group: Option<bool>,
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
            h_shifted: None,
            work: Work::Variable,
            group: match std::env::var("G16_BLS_CPU_GROUP").as_deref() {
                Ok("0") => Some(false),
                Ok("1") => Some(true),
                _ => None,
            },
        })
    }

    /// The H query's shifted table under `policy`: none for off, on the IFMA fill's rows,
    /// under [`SHIFTED_MIN`] bases, or when it does not fit; under `auto`, what [`spare_after`] leaves once a proof's
    /// working set is counted out (as [`key_glv_images`] counts it, and a bucket set a
    /// thread for the table's MSM), nothing where the platform does not say.
    fn shifted_h(&self, policy: MemPolicy) -> Option<ShiftedG1> {
        if policy == MemPolicy::Off || !self.hl.raw() || self.h_len < SHIFTED_MIN {
            return None;
        }
        let threads = rayon::current_num_threads();
        let c = ShiftedG1::window(self.h_len, threads);
        let budget = match policy {
            MemPolicy::Off => 0,
            MemPolicy::Limit(b) => b,
            MemPolicy::Auto => {
                let (n, m) = (self.domain.size() as u64, self.pk.n_vars as u64);
                let bases = self.hl.len() + self.a.len() + self.b_g1.len() + self.b_g2.len();
                let fills = (threads as u64 * 100) << (c - 1);
                spare_after(3 * 32 * n + 32 * m + 40 * bases as u64 + fills + (256 << 20))
                    .unwrap_or(0)
            }
        };
        (ShiftedG1::bytes(self.h_len, c) <= budget)
            .then(|| ShiftedG1::new(self.hl.view(0..self.h_len), c))
            .flatten()
    }

    /// H's MSM over `bases`, the H query alone or with L's bases behind it: through the
    /// shifted table where there is one, which only ever sees H alone.
    fn h_msm(
        &self,
        bases: BasesView<'_, snarkrs_field::bls12_381::g1::Config>,
        h: &[Fr],
    ) -> G1Projective {
        match &self.h_shifted {
            Some(shifted) => msm_shifted(bases, shifted, h, self.work),
            None => msm_view_on(bases, h, self.work, msm_threads()),
        }
    }

    /// The witness by value, if its MSMs are to run grouped: not under constant work,
    /// where what the grouping does is the witness's, and not on the IFMA fill's rows.
    fn groups(&self, witness: &[Fr]) -> Option<Groups> {
        if self.work == Work::Constant || self.group == Some(false) || !self.a.raw() {
            return None;
        }
        Groups::of(witness, |members, groups| {
            self.group == Some(true) || worth_grouping(members, groups)
        })
    }

    /// One witness MSM over `bases`, whose first base is witness entry `from`'s.
    fn witness_msm<P: MsmCurve>(
        &self,
        bases: BasesView<'_, P>,
        witness: &[Fr],
        groups: Option<&Groups>,
        from: usize,
    ) -> Projective<P> {
        let threads = msm_threads();
        groups
            .and_then(|g| msm_grouped_on(bases, g, from, threads))
            .unwrap_or_else(|| msm_view_on(bases, &witness[from..], self.work, threads))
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
        let (hv, lv) = (
            self.hl.view(0..self.h_len),
            self.hl.view(self.h_len..self.hl.len()),
        );
        let start = Instant::now();
        let groups = self.groups(witness);
        let (groups, n_pub) = (groups.as_ref(), self.pk.n_public + 1);
        let ((a_g1, b_g2), ((b_g1, l_g1), h_g1)): (
            (G1Projective, G2Projective),
            ((G1Projective, G1Projective), G1Projective),
        ) = rayon::join(
            || {
                rayon::join(
                    || self.witness_msm(self.a.all(), witness, groups, 0),
                    || self.witness_msm(self.b_g2.all(), witness, groups, 0),
                )
            },
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || self.witness_msm(self.b_g1.all(), witness, groups, 0),
                            || self.witness_msm(lv, witness, groups, n_pub),
                        )
                    },
                    || self.h_msm(hv, h),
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
    /// behind H; `l_g1` carries their sum and `h_g1` is zero, which assembly only adds. With
    /// the witness grouped, L is an MSM over its groups and H one of its own.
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
    /// query, and the private witness goes in behind them, unless the witness is grouped
    /// or H has a shifted table, which L's bases are not in.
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
        let start = Instant::now();
        let groups = self.groups(witness);
        let (groups, n_pub) = (groups.as_ref(), self.pk.n_public + 1);
        let merged = groups.is_none() && self.h_shifted.is_none();
        if merged {
            // Into the room left for it, so no reallocation leaves an unscrubbed copy of H
            // behind; the caller's `HPolyOf` scrubs the whole buffer when it drops.
            let n_priv = self.hl.len() - self.h_len;
            debug_assert!(h.capacity() >= h.len() + n_priv);
            h.extend_from_slice(&witness[n_pub..]);
        }
        let (hl, lv) = (
            self.hl.view(0..h.len()),
            self.hl.view(self.h_len..self.hl.len()),
        );
        let ((a_g1, b_g2), (b_g1, (hl_g1, l_g1))) = rayon::join(
            || {
                rayon::join(
                    || self.witness_msm(self.a.all(), witness, groups, 0),
                    || self.witness_msm(self.b_g2.all(), witness, groups, 0),
                )
            },
            || {
                rayon::join(
                    || self.witness_msm(self.b_g1.all(), witness, groups, 0),
                    || {
                        rayon::join(
                            || self.h_msm(hl, h),
                            || (!merged).then(|| self.witness_msm(lv, witness, groups, n_pub)),
                        )
                    },
                )
            },
        );
        t.msm_us += start.elapsed().as_micros() as u64;
        // `hl`'s sum is H and L's together where L went in behind H.
        let (l_g1, h_g1) = match l_g1 {
            Some(l) => (l, hl_g1),
            None => (hl_g1, G1Projective::default()),
        };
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

    /// The grouped witness MSMs are the plain ones' points, in `msms` and in the merged
    /// `h_and_msms`, whose H and L only their sum compares; constant work never groups.
    #[test]
    fn grouped_msms_equal_plain() {
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let mut plain = BlsCpuCircuit::new(pk).unwrap();
        let mut grouped = BlsCpuCircuit::new(pk2).unwrap();
        (plain.group, grouped.group) = (Some(false), Some(true));
        let n = plain.pk.n_vars;
        let mut rng = ark_std::test_rng();
        let v = Fr::rand(&mut rng);
        let witnesses = [
            vec![Fr::zero(); n],
            vec![Fr::one(); n],
            (0..n).map(|i| Fr::from((i % 2) as u64)).collect(),
            (0..n).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>(),
            vec![v; n],
        ];
        for mut w in witnesses {
            w[0] = Fr::one();
            assert!(plain.groups(&w).is_none());
            assert!(grouped.groups(&w).is_some());
            let mut t = StageTimings::default();
            let a = crate::prove::prove_trace(&plain, &w, &mut t).unwrap();
            let b = crate::prove::prove_trace(&grouped, &w, &mut t).unwrap();
            assert!(crate::trace::diff(&a, &b).is_empty());
            let a = plain.h_and_msms(&w, &mut t).unwrap();
            let b = grouped.h_and_msms(&w, &mut t).unwrap();
            assert_eq!((a.a_g1, a.b_g1, a.b_g2), (b.a_g1, b.b_g1, b.b_g2));
            assert_eq!(a.l_g1 + a.h_g1, b.l_g1 + b.h_g1);
        }
        grouped.work = Work::Constant;
        assert!(grouped.groups(&[v; 4]).is_none());
        assert!(worth_grouping(100, 80) && !worth_grouping(100, 81));
        assert!(!worth_grouping(0, 0) && !worth_grouping(7, 7));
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

    /// H through its shifted table is the plain MSM's point: the deterministic trace is
    /// equal under both kinds of work, with the witness grouped and not, and so are the
    /// points of `msms` and the sums of `h_and_msms`. Off, a budget of nothing and a query
    /// under [`SHIFTED_MIN`] build no table.
    #[test]
    fn shifted_h_trace_equals_plain() {
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let mut plain = BlsCpuCircuit::new(pk).unwrap();
        let mut shifted = BlsCpuCircuit::new(pk2).unwrap();
        assert!(shifted.shifted_h(MemPolicy::Off).is_none());
        assert!(shifted.shifted_h(MemPolicy::Limit(0)).is_none());
        assert!(shifted.h_len < SHIFTED_MIN);
        assert!(shifted.shifted_h(MemPolicy::Limit(usize::MAX)).is_none());
        shifted.h_shifted = ShiftedG1::new(shifted.hl.view(0..shifted.h_len), 8);
        assert_eq!(shifted.h_shifted.is_some(), shifted.hl.raw());
        let n = plain.pk.n_vars;
        let mut rng = ark_std::test_rng();
        let v = Fr::rand(&mut rng);
        let witnesses = [
            (0..n).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>(),
            (0..n).map(|i| Fr::from((i % 2) as u64)).collect(),
            vec![v; n],
        ];
        for mut w in witnesses {
            w[0] = Fr::one();
            for (work, group) in [
                (Work::Variable, Some(false)),
                (Work::Variable, Some(true)),
                (Work::Constant, None),
            ] {
                (plain.work, shifted.work) = (work, work);
                (plain.group, shifted.group) = (group, group);
                let mut t = StageTimings::default();
                let a = crate::prove::prove_trace(&plain, &w, &mut t).unwrap();
                let b = crate::prove::prove_trace(&shifted, &w, &mut t).unwrap();
                assert!(crate::trace::diff(&a, &b).is_empty(), "{work:?} {group:?}");
                let h = plain.compute_h(&w, &mut t).unwrap();
                let a = plain.msms(&w, &h, &mut t).unwrap();
                let b = shifted.msms(&w, &h, &mut t).unwrap();
                assert_eq!(
                    (a.a_g1, a.b_g1, a.b_g2, a.l_g1, a.h_g1),
                    (b.a_g1, b.b_g1, b.b_g2, b.l_g1, b.h_g1),
                    "{work:?} {group:?}"
                );
                let a = plain.h_and_msms(&w, &mut t).unwrap();
                let b = shifted.h_and_msms(&w, &mut t).unwrap();
                assert_eq!((a.a_g1, a.b_g1, a.b_g2), (b.a_g1, b.b_g1, b.b_g2));
                assert_eq!(a.l_g1 + a.h_g1, b.l_g1 + b.h_g1, "{work:?} {group:?}");
            }
        }
    }
}
