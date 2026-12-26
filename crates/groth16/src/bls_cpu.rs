//! The tuned BLS12-381 CPU backend: [`crate::cpu::CpuCircuit`] on
//! `snarkrs_field::bls12_381`'s raw layer, `snarkrs_ntt::bls12_381`'s coset transform and
//! `snarkrs_msm::bls12_381`'s Pippenger.
//!
//! Its output is bit for bit [`crate::ark_cpu::ArkCpuBackend`]'s on every BLS12-381 key:
//! same H on snarkjs' odd coset (built from `Domain`'s `5^t` roots, not ark's), same five
//! MSM results.
//!
//! A gnark key ([`HBasis::GnarkBitReversed`]) proves from A.w and B.w rows on gnark-crypto's
//! domain ([`Domain::gnark`], ark's `7^t` roots, which its queries are Lagrange bases
//! over): H on the odd coset of that domain, then back to its coefficients times `1/t = -1/2`
//! in the bit-reversed order of `pk.G1.Z`, as BN254's CPU backend does on its one domain.
//!
//! The MSMs use the GLV endomorphism, which is only multiplication by `lambda` on the
//! prime-order subgroup: on a key whose bases are outside it the results differ from ark's
//! Pippenger (both are then meaningless). [`check_key`] runs the batched subgroup check on
//! every query section.
//!
//! On BLS12-381 [`CpuBackend::constant_work`]
//! makes stage 0 and the MSMs follow the key and not the witness, as it does on BN254:
//! every nonzero of A and B is multiplied by its witness value, and every MSM runs under
//! `snarkrs_msm::bls12_381::Work::Constant`.
//!
//! Otherwise the witness MSMs, A, B in both groups and L, run grouped by witness value
//! (`snarkrs_msm::bls12_381::Groups`) when the witness repeats values enough; see
//! `worth_grouping` in [`crate::cpu`].
//!
//! [`HBasis::GnarkBitReversed`]: snarkrs_formats::HBasis::GnarkBitReversed
//! [`check_key`]: crate::bls_cpu::check_key
//! [`CpuBackend::constant_work`]: crate::cpu::CpuBackend::constant_work

use ark_ec::short_weierstrass::Projective;

use crate::cpu::strategy::{CosetTransform, Strategy};
use crate::cpu::{pick, spare_after, CpuCircuit, CpuCurve, MemPolicy};
use crate::{MsmOutputs, ProveError, StageTimings};
use snarkrs_field::bls12_381::raw::RawFr;
use snarkrs_field::bls12_381::subgroup::{check_g1, check_g2, SubgroupError};
use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Projective, G2Projective};
use snarkrs_field::stages::stage;
use snarkrs_field::{Domain, Field};
use snarkrs_formats::{HBasis, ProvingKey};
use snarkrs_msm::bls12_381::{
    msm_grouped_on, msm_shifted, msm_view_on, BasesView, G1Bases, G2Bases, Groups, MsmCurve,
    ShiftedG1, Work,
};
use snarkrs_ntt::bls12_381::CosetNtt;
use web_time::Instant;

#[cfg(not(target_family = "wasm"))]
mod load;

impl CpuCurve for Bls12_381 {}

fn bad(reason: String) -> ProveError {
    ProveError::Backend {
        backend: <Bls12_381 as Strategy>::NAME,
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

/// Which of the queries, H and L together, A, B in G2 and B in G1, may keep their GLV images
/// stored ([`BlsBases::store_images`] says when), from what each image set takes (`bytes`,
/// zero where the IFMA rows carry them anyway): in that order, each if it fits what the ones
/// before left of the budget. A query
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

/// [`glv_images`] for a key of `n_vars` wires on a domain of `n`, with `[hl, a, b_g2, b_g1]`
/// bases: the image bytes of its four queries, and what may be spent once a proof's working
/// set is counted out: stage 0's three vectors, the private witness behind H, the scans' two
/// 20-byte entries a base, unless `held` the bases' own coordinates (twice the bytes of their
/// images) and room for the bucket arrays.
fn key_glv_images(bases: [usize; 4], n_vars: usize, n: usize, held: bool) -> [bool; 4] {
    let [hl, a, b_g2, b_g1] = bases;
    let bytes = [
        G1Bases::image_bytes(hl),
        G1Bases::image_bytes(a),
        G2Bases::image_bytes(b_g2),
        G1Bases::image_bytes(b_g1),
    ];
    let policy = MemPolicy::from_env("G16_BLS_GLV_IMAGES").unwrap_or(MemPolicy::Auto);
    let spare = (policy == MemPolicy::Auto)
        .then(|| {
            let (n, m) = (n as u64, n_vars as u64);
            let entries: u64 = bases.iter().map(|&b| 40 * b as u64).sum();
            let own = if held {
                0
            } else {
                2 * bytes.iter().map(|&b| b as u64).sum::<u64>()
            };
            spare_after(3 * 32 * n + 32 * m + entries + own + (256 << 20))
        })
        .flatten();
    glv_images(bytes, policy, spare)
}

/// Every query section of a BLS12-381 key on its curve and in the prime-order subgroup, by
/// the batched check of `snarkrs_field::bls12_381::subgroup` (`2^-64` soundness), with the
/// zkey section number of the first failure. `rng` must be unpredictable to whoever made
/// the key.
pub fn check_key<R: ark_std::rand::RngCore + ?Sized>(
    pk: &ProvingKey<Bls12_381>,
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

/// BLS12-381's bases: every query in the MSM's GLV layout.
pub(crate) struct BlsBases {
    a: G1Bases,
    b_g1: G1Bases,
    b_g2: G2Bases,
    /// The H query then the L query, so `h_and_msms` can run stages 8 and 9 as one
    /// Pippenger over both: one set of bucket reductions instead of two.
    hl: G1Bases,
    /// The H query shifted for every window of a fixed-base MSM, if
    /// [`CpuBackend::with_shifted_bases`](crate::cpu::CpuBackend::with_shifted_bases) or
    /// `G16_BLS_MSM_SHIFTED` asked and it fit. H then runs alone through it, under either
    /// `Work`, and L as a witness MSM.
    h_shifted: Option<ShiftedG1>,
    /// Which of `hl`, `a`, `b_g2` and `b_g1` may store their GLV images: [`glv_images`].
    images: [bool; 4],
}

impl BlsBases {
    /// Stores the images a witness MSM reads that is not grouped, A's, B's in both groups and
    /// L's, where there is room for them and they are not stored yet. A grouped one reads
    /// none, so a key makes these at its first proof that is not grouped, which may be never,
    /// and at prepare under constant work, which never groups. Every MSM is right without
    /// them: one that finds no image makes it.
    fn store_images(&self) {
        let [hl, a, b_g2, b_g1] = self.images;
        rayon::join(
            || {
                rayon::join(
                    || a.then(|| self.a.store_images(0)),
                    || b_g2.then(|| self.b_g2.store_images(0)),
                )
            },
            || {
                rayon::join(
                    || b_g1.then(|| self.b_g1.store_images(0)),
                    || hl.then(|| self.hl.store_images(1)),
                )
            },
        );
    }
}

impl CosetTransform<Fr> for &CosetNtt {
    #[inline]
    fn intt_coset_ntt(&self, v: &mut [Fr]) {
        CosetNtt::intt_coset_ntt(self, v)
    }
}

impl Strategy for Bls12_381 {
    const NAME: &'static str = "bls-cpu";
    const GROUP_VAR: &'static str = "G16_BLS_CPU_GROUP";
    const SHIFTED_VAR: &'static str = "G16_BLS_MSM_SHIFTED";

    type Raw = RawFr;
    #[inline(always)]
    fn raw(x: &Fr) -> RawFr {
        RawFr::from_fr(x)
    }
    #[inline(always)]
    fn fr(x: RawFr) -> Fr {
        x.to_fr()
    }

    type Ntt = CosetNtt;
    type Plan<'a> = &'a CosetNtt;
    type Bases = BlsBases;
    type Groups = Groups;

    /// Every query's length checked against the key, then the coset tables (with the
    /// coefficient table for a gnark key) and the GLV layouts built at once.
    fn prepare(
        pk: &mut ProvingKey<Bls12_381>,
        domain: &Domain<Bls12_381>,
        shift: Fr,
    ) -> Result<(CosetNtt, BlsBases), ProveError> {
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
        let gnark = pk.h_basis == HBasis::GnarkBitReversed;
        let bases = [
            pk.h_query.len() + pk.l_query.len(),
            pk.a_query.len(),
            pk.b_g2_query.len(),
            pk.b_g1_query.len(),
        ];
        let images = key_glv_images(bases, pk.n_vars, domain.size(), false);
        let q = &*pk;
        let g1 = |of: &str, parts: &[&[_]]| {
            stage(format_args!("bases of {of}"), || {
                G1Bases::from_parts_with(parts, false)
            })
        };
        let ((ntt, (a, b_g1)), (b_g2, hl)) = rayon::join(
            || {
                rayon::join(
                    || {
                        stage("NTT tables", || {
                            if gnark {
                                // `1/t` on the odd coset is `-1/2`, folded into the coefficients.
                                let half = Fr::from(2u64).inverse().expect("2 is a unit mod r");
                                CosetNtt::with_coefficients(domain, shift, -half)
                            } else {
                                CosetNtt::new(domain, shift)
                            }
                        })
                    },
                    || rayon::join(|| g1("A", &[&q.a_query]), || g1("B1", &[&q.b_g1_query])),
                )
            },
            || {
                rayon::join(
                    || {
                        stage("bases of B2", || {
                            G2Bases::from_parts_with(&[&q.b_g2_query], false)
                        })
                    },
                    || {
                        let hl = g1("H and L", &[&q.h_query, &q.l_query]);
                        // H is dense whatever the witness is.
                        if images[0] {
                            hl.store_images(0);
                        }
                        hl
                    },
                )
            },
        );
        stage("drop the queries", || {
            for q in [
                &mut pk.a_query,
                &mut pk.b_g1_query,
                &mut pk.l_query,
                &mut pk.h_query,
            ] {
                *q = Vec::new();
            }
            pk.b_g2_query = Vec::new();
        });
        Ok((
            ntt,
            BlsBases {
                a,
                b_g1,
                b_g2,
                hl,
                h_shifted: None,
                images,
            },
        ))
    }

    fn precompute(c: &mut CpuCircuit<Bls12_381>, policy: MemPolicy) {
        c.bases.h_shifted = c.shifted_h(policy);
        if c.work == Work::Constant {
            c.bases.store_images();
        }
    }

    fn plan(c: &CpuCircuit<Bls12_381>) -> &CosetNtt {
        &c.ntt
    }

    /// The transform's coefficient table carries the `-1/2`.
    fn gnark_coefficients(c: &CpuCircuit<Bls12_381>, h: &mut [Fr]) {
        c.ntt.coset_to_coefficients(h);
    }

    /// Not on the IFMA fill's rows.
    fn groupable(c: &CpuCircuit<Bls12_381>) -> bool {
        c.bases.a.raw()
    }

    fn groups_of(witness: &[Fr], worth: impl Fn(usize, usize) -> bool) -> Option<Groups> {
        Groups::of(witness, worth)
    }

    /// Always: the owned MSMs decide per proof whether L goes in behind H.
    fn merge_room(c: &CpuCircuit<Bls12_381>, _: bool) -> Option<usize> {
        Some(c.bases.hl.len() - c.h_len)
    }

    fn msms(
        c: &CpuCircuit<Bls12_381>,
        witness: &[Fr],
        h: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<Bls12_381>, ProveError> {
        if h.len() != c.h_len {
            return Err(bad(format!(
                "h has {} entries, domain size is {}",
                h.len(),
                c.h_len
            )));
        }
        let b = &c.bases;
        let start = Instant::now();
        let groups = c.groups(witness);
        if groups.is_none() {
            b.store_images();
        }
        let (groups, n_pub) = (groups.as_ref(), c.pk.n_public + 1);
        let (hv, lv) = (b.hl.view(0..c.h_len), b.hl.view(c.h_len..b.hl.len()));
        let ((a_g1, b_g2), ((b_g1, l_g1), h_g1)): (
            (G1Projective, G2Projective),
            ((G1Projective, G1Projective), G1Projective),
        ) = rayon::join(
            || {
                rayon::join(
                    || c.witness_msm(b.a.all(), witness, groups, 0),
                    || c.witness_msm(b.b_g2.all(), witness, groups, 0),
                )
            },
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || c.witness_msm(b.b_g1.all(), witness, groups, 0),
                            || c.witness_msm(lv, witness, groups, n_pub),
                        )
                    },
                    || c.h_msm(hv, h),
                )
            },
        );
        t.msm_us += start.elapsed().as_micros() as u64;
        Ok(MsmOutputs {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1,
        })
    }

    fn msms_owned(
        c: &CpuCircuit<Bls12_381>,
        witness: &[Fr],
        h: &mut Vec<Fr>,
        _: bool,
        _: bool,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<Bls12_381>, ProveError> {
        c.merged_msms(witness, h, t)
    }
}

impl CpuCircuit<Bls12_381> {
    /// The H query's shifted table under `policy`: none for off, on the IFMA fill's rows,
    /// under [`SHIFTED_MIN`] bases, or when it does not fit; under `auto`, what
    /// [`spare_after`] leaves once a proof's working set is counted out (as
    /// [`key_glv_images`] counts it, and a bucket set a thread for the table's MSM),
    /// nothing where the platform does not say.
    fn shifted_h(&self, policy: MemPolicy) -> Option<ShiftedG1> {
        let b = &self.bases;
        if policy == MemPolicy::Off || !b.hl.raw() || self.h_len < SHIFTED_MIN {
            return None;
        }
        let threads = rayon::current_num_threads();
        let c = ShiftedG1::window(self.h_len, threads);
        let budget = match policy {
            MemPolicy::Off => 0,
            MemPolicy::Limit(b) => b,
            MemPolicy::Auto => {
                let (n, m) = (self.domain.size() as u64, self.pk.n_vars as u64);
                let bases = b.hl.len() + b.a.len() + b.b_g1.len() + b.b_g2.len();
                let fills = (threads as u64 * 100) << (c - 1);
                spare_after(3 * 32 * n + 32 * m + 40 * bases as u64 + fills + (256 << 20))
                    .unwrap_or(0)
            }
        };
        (ShiftedG1::bytes(self.h_len, c) <= budget)
            .then(|| ShiftedG1::new(b.hl.view(0..self.h_len), c))
            .flatten()
    }

    /// H's MSM over `bases`, the H query alone or with L's bases behind it: through the
    /// shifted table where there is one, which only ever sees H alone.
    fn h_msm(
        &self,
        bases: BasesView<'_, snarkrs_field::bls12_381::g1::Config>,
        h: &[Fr],
    ) -> G1Projective {
        match &self.bases.h_shifted {
            Some(shifted) => msm_shifted(bases, shifted, h, self.work),
            None => msm_view_on(bases, h, self.work, msm_threads()),
        }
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

    /// Stages 5-9 with stages 8 and 9 as one MSM over `hl`: `h` is H's scalars for the H
    /// query, and the private witness goes in behind them, unless the witness is grouped
    /// or H has a shifted table, which L's bases are not in. `l_g1` then carries their sum
    /// and `h_g1` is zero, which assembly only adds.
    fn merged_msms(
        &self,
        witness: &[Fr],
        h: &mut Vec<Fr>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<Bls12_381>, ProveError> {
        if h.len() != self.h_len {
            return Err(bad(format!(
                "h has {} entries, the H query {}",
                h.len(),
                self.h_len
            )));
        }
        let b = &self.bases;
        let start = Instant::now();
        let groups = self.groups(witness);
        if groups.is_none() {
            b.store_images();
        }
        let (groups, n_pub) = (groups.as_ref(), self.pk.n_public + 1);
        let merged = groups.is_none() && b.h_shifted.is_none();
        if merged {
            // Into the room left for it, so no reallocation leaves an unscrubbed copy of H
            // behind; the caller's `HPoly` scrubs the whole buffer when it drops.
            let n_priv = b.hl.len() - self.h_len;
            debug_assert!(h.capacity() >= h.len() + n_priv);
            h.extend_from_slice(&witness[n_pub..]);
        }
        let (hl, lv) = (b.hl.view(0..h.len()), b.hl.view(self.h_len..b.hl.len()));
        let ((a_g1, b_g2), (b_g1, (hl_g1, l_g1))) = rayon::join(
            || {
                rayon::join(
                    || self.witness_msm(b.a.all(), witness, groups, 0),
                    || self.witness_msm(b.b_g2.all(), witness, groups, 0),
                )
            },
            || {
                rayon::join(
                    || self.witness_msm(b.b_g1.all(), witness, groups, 0),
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
        Ok(MsmOutputs {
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
    use crate::cpu::worth_grouping;
    use crate::PreparedCircuit;
    use ark_std::UniformRand;
    use snarkrs_field::One;
    use snarkrs_field::Zero;
    use snarkrs_formats::Matrix;
    use std::sync::atomic::{AtomicUsize, Ordering};

    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    fn tiny_key() -> Option<ProvingKey<Bls12_381>> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts-bls12381/tiny_mul/circuit.zkey");
        if !path.is_file() {
            resources::skip(
                "BLS CPU circuit tests: missing bench/artifacts-bls12381/tiny_mul/circuit.zkey",
            );
            return None;
        }
        Some(
            snarkrs_formats::ProvingKey::<snarkrs_field::bls12_381::Bls12_381>::load_unchecked(
                &path,
            )
            .unwrap(),
        )
    }

    /// Under constant work every nonzero of both matrices reaches the multiply, whatever the
    /// witness, and stage 0 is the variable one's. Counts terms, not time.
    #[test]
    fn constant_work_gather_matches_and_multiplies_every_term() {
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let variable = CpuCircuit::<Bls12_381>::new(pk).unwrap();
        let mut constant = CpuCircuit::<Bls12_381>::new(pk2).unwrap();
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
            let want = variable.gather_abc(witness, |v, x| v.mul(x), 0);
            let terms = AtomicUsize::new(0);
            let got = constant.gather_abc(
                witness,
                |v, x| {
                    terms.fetch_add(1, Ordering::Relaxed);
                    v.mul(x)
                },
                0,
            );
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
        let mut plain = CpuCircuit::<Bls12_381>::new(pk).unwrap();
        let mut grouped = CpuCircuit::<Bls12_381>::new(pk2).unwrap();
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
            // Never on the IFMA fill's rows.
            assert_eq!(grouped.groups(&w).is_some(), grouped.bases.a.raw());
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
        let mut bare = CpuCircuit::<Bls12_381>::new(pk).unwrap();
        bare.bases.images = [false; 4];
        bare.bases.hl = G1Bases::from_parts_with(&[&pk2.h_query, &pk2.l_query], false);
        let mut stored = CpuCircuit::<Bls12_381>::new(pk2).unwrap();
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

    /// The witness queries' images are made by the first proof that is not grouped and not
    /// before, at prepare under constant work, and a prover that has seen either kind of
    /// witness, in either order, proves both.
    #[test]
    fn images_wait_for_a_witness_that_reads_them() {
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let mut c = CpuCircuit::<Bls12_381>::new(pk).unwrap();
        let mut constant = CpuCircuit::<Bls12_381>::new(pk2).unwrap();
        c.bases.images = [true; 4];
        constant.bases.images = [true; 4];
        if !c.bases.a.raw() {
            return;
        }
        let held = |c: &CpuCircuit<Bls12_381>| {
            let b = &c.bases;
            [b.a.bytes(), b.b_g1.bytes(), b.b_g2.bytes(), b.hl.bytes()]
        };
        let (n, n_l) = (c.pk.n_vars, c.bases.hl.len() - c.h_len);
        let none = held(&c);
        let all = [
            none[0] + G1Bases::image_bytes(n),
            none[1] + G1Bases::image_bytes(n),
            none[2] + G2Bases::image_bytes(n),
            none[3] + G1Bases::image_bytes(n_l),
        ];
        let mut rng = ark_std::test_rng();
        let mut w: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
        w[0] = Fr::one();
        let mut t = StageTimings::default();
        let mut trace =
            |c: &CpuCircuit<Bls12_381>| crate::prove::prove_trace(c, &w, &mut t).unwrap();
        c.group = Some(true);
        let grouped = trace(&c);
        assert_eq!(held(&c), none);
        for group in [false, true, false] {
            c.group = Some(group);
            assert!(crate::trace::diff(&trace(&c), &grouped).is_empty());
            assert_eq!(held(&c), all);
        }
        constant.work = Work::Constant;
        Bls12_381::precompute(&mut constant, MemPolicy::Off);
        assert_eq!(held(&constant), all);
        assert!(crate::trace::diff(&trace(&constant), &grouped).is_empty());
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
        let mut plain = CpuCircuit::<Bls12_381>::new(pk).unwrap();
        let mut shifted = CpuCircuit::<Bls12_381>::new(pk2).unwrap();
        assert!(shifted.shifted_h(MemPolicy::Off).is_none());
        assert!(shifted.shifted_h(MemPolicy::Limit(0)).is_none());
        assert!(shifted.h_len < SHIFTED_MIN);
        assert!(shifted.shifted_h(MemPolicy::Limit(usize::MAX)).is_none());
        shifted.bases.h_shifted = ShiftedG1::new(shifted.bases.hl.view(0..shifted.h_len), 8);
        assert_eq!(shifted.bases.h_shifted.is_some(), shifted.bases.hl.raw());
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
