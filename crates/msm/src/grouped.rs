//! An MSM over scalars that repeat values: each value's bases summed first, then one
//! Pippenger over the distinct values. BN254's twin of `bls12_381::grouped`.
//!
//! `k P + k Q + k R` is `k (P + Q + R)`: a value that `n` scalars share costs `n - 1`
//! batched affine additions and one entry in the windows, where each scalar was an entry
//! of its own, an addition a window. A circuit's witness repeats values (js_16x16_d32's
//! 138,292 nonzero entries hold 23,994). Its ones stay out of the groups: they are an
//! addition each already ([`OnesFold`]), in key order, and most of a bit-heavy witness.
//!
//! [`Groups`] is the grouping of one scalar vector, which every MSM under those scalars
//! shares; [`CpuMsm::msm_g1_grouped`] and [`CpuMsm::msm_g2_grouped`] are one MSM under it.
//! What runs follows the scalar values, as [`Work::Variable`] does, so neither belongs
//! under [`Work::Constant`].

use super::*;
#[cfg(test)]
use crate::groups::{distinct, GROUP_CAP};

/// The scalars of one vector that are not zero or one by value, and its ones: the grouping
/// on BN254.
pub type Groups = crate::groups::GroupsOf<Fr, true>;

/// Where a grouped MSM reads its bases: the key's vector, or a backend's own copy of it
/// in the same Montgomery limbs.
pub trait GroupBases<P: RawCurve>: Sync {
    /// Base `i` as raw limbs, `None` at infinity.
    fn xy(&self, i: usize) -> Option<(P::RF, P::RF)>;
    /// Whether base `i` is not at infinity.
    fn finite(&self, i: usize) -> bool;
}

impl<P: RawCurve> GroupBases<P> for [Affine<P>] {
    #[inline(always)]
    fn xy(&self, i: usize) -> Option<(P::RF, P::RF)> {
        (!self[i].is_zero()).then(|| P::raw_xy(&self[i]))
    }
    #[inline(always)]
    fn finite(&self, i: usize) -> bool {
        !self[i].is_zero()
    }
}

/// Each group's sum of its bases, scalar `i`'s base being `bases[i - from]` and a scalar
/// below `from` having none; the identity where a group has no base or its bases cancel.
/// Batched affine additions, a round a member: the groups of a task are of one length but
/// for the bases at infinity, so a round holds one addition a group.
fn sums<P: RawCurve, B: GroupBases<P> + ?Sized>(
    bases: &B,
    groups: &Groups,
    from: usize,
) -> Wiped<Affine<P>> {
    let mut out: Wiped<Affine<P>> = vec![Affine::identity(); groups.len()].into();
    let mut parts = Vec::new();
    let mut rest = &mut out[..];
    for task in groups.tasks() {
        let (part, r) = rest.split_at_mut(task.len());
        rest = r;
        parts.push((task, part));
    }
    parts.into_par_iter().for_each(|(task, out)| {
        let mut fill = BatchFill::<P>::new(task.len(), BATCH);
        let longest = groups.group(task.start).len();
        for k in 0..longest {
            for g in task.clone() {
                let Some(&m) = groups.group(g).get(k) else {
                    break;
                };
                let Some(i) = (m as usize).checked_sub(from) else {
                    continue;
                };
                if let Some((x, y)) = bases.xy(i) {
                    fill.insert(g - task.start, x, y);
                }
            }
            // A round a member, or a group's next one finds its bucket busy.
            fill.settle();
        }
        if let Some(side) = fill.side.take() {
            fold_side::<P>(&mut fill.xy, &mut fill.occupied, &side);
        }
        for (sum, (p, _)) in out
            .iter_mut()
            .zip(fill.xy.iter().zip(fill.occupied.iter()))
            .filter(|(_, (_, &live))| live)
        {
            *sum = Affine::new_unchecked(P::field_back(p[0]), P::field_back(p[1]));
        }
    });
    out
}

/// The plain sum of the bases whose scalar is one, as [`prescan`] takes it: a chunk of
/// the ones a task.
fn ones_sum<P: FastFill, B: GroupBases<P> + ?Sized>(
    bases: &B,
    groups: &Groups,
    from: usize,
) -> Projective<P> {
    groups
        .ones
        .par_chunks(SCAN_CHUNK)
        .map(|chunk| {
            let mut ones = AnyOnes::<P>::new();
            for i in chunk.iter().filter_map(|&i| (i as usize).checked_sub(from)) {
                if let Some((x, y)) = bases.xy(i) {
                    ones.add(x, y);
                }
            }
            ones.finish()
        })
        .reduce(Projective::zero, |a, b| a + b)
}

/// `sum_i scalars[i] * bases[i - from]` over the scalars `groups` was made of, from scalar
/// `from` on: the same point as [`pippenger`] over `scalars[from..]`.
fn msm_grouped<P: FastFill, B: GroupBases<P> + ?Sized>(
    bases: &B,
    groups: &Groups,
    from: usize,
    threads: usize,
) -> Projective<P>
where
    P::BaseField: Send + Sync,
{
    let (ones, general) = rayon::join(
        || ones_sum(bases, groups, from),
        || {
            let sums = sums(bases, groups, from);
            pippenger(&sums, &groups.values, threads, Work::Variable)
        },
    );
    ones + general
}

impl CpuMsm {
    /// [`MsmBackend::msm_g1`] over the scalars `groups` was made of, from scalar `from`
    /// on, `bases[i - from]` being scalar `i`'s. [`Work::Variable`]'s, whatever
    /// `constant_work` says: the caller builds no [`Groups`] under it.
    pub fn msm_g1_grouped(&self, bases: &[G1Affine], groups: &Groups, from: usize) -> G1Projective {
        msm_grouped(bases, groups, from, self.threads)
    }

    /// [`CpuMsm::msm_g1_grouped`] in G2.
    pub fn msm_g2_grouped(&self, bases: &[G2Affine], groups: &Groups, from: usize) -> G2Projective {
        msm_grouped(bases, groups, from, self.threads)
    }

    /// [`CpuMsm::msm_g1_grouped`] over bases read through `bases`.
    pub fn msm_g1_grouped_over(
        &self,
        bases: &(impl GroupBases<snarkrs_field::g1::Config> + ?Sized),
        groups: &Groups,
        from: usize,
    ) -> G1Projective {
        msm_grouped(bases, groups, from, self.threads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{CurveGroup, PrimeGroup};
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
    use ark_std::UniformRand;

    /// Points with one at infinity, an equal pair and an opposite pair among them, then
    /// the same points again, so a group can hold a point twice.
    fn points<P: SWCurveConfig<ScalarField = Fr>>(n: usize, rng: &mut impl Rng) -> Vec<Affine<P>> {
        let g = Projective::<P>::generator() * Fr::rand(rng);
        let mut acc = g;
        let mut v: Vec<Projective<P>> = (0..n.div_ceil(2))
            .map(|_| {
                acc += g;
                acc.double_in_place();
                acc
            })
            .collect();
        if n > 20 {
            v[3] = Projective::zero();
            v[5] = v[4];
            v[7] = -v[6];
        }
        v.extend_from_within(..n / 2);
        Projective::normalize_batch(&v)
    }

    /// Scalar vectors a witness can be: repeats of a few values with zeros and ones, all
    /// distinct, one value, bits, all ones, all zeros, and a run longer than a task.
    fn witnesses(n: usize, rng: &mut impl Rng) -> Vec<(&'static str, Vec<Fr>)> {
        let pool: Vec<Fr> = (0..n.div_ceil(6)).map(|_| Fr::rand(rng)).collect();
        let v = Fr::rand(rng);
        vec![
            (
                "repeats",
                (0..n)
                    .map(|_| match rng.gen_range(0..10) {
                        0 => Fr::from(0u64),
                        1 => Fr::from(1u64),
                        2 => -Fr::from(1u64),
                        _ => pool[rng.gen_range(0..pool.len())],
                    })
                    .collect(),
            ),
            ("distinct", (0..n).map(|_| Fr::rand(rng)).collect()),
            ("one value", vec![v; n]),
            ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
            ("ones", vec![Fr::from(1u64); n]),
            ("zeros", vec![Fr::from(0u64); n]),
            (
                "a long run",
                (0..n)
                    .map(|i| if i % 5 == 0 { Fr::rand(rng) } else { v })
                    .collect(),
            ),
        ]
    }

    fn groups_ones(s: &[Fr]) -> usize {
        Groups::of(s, |_, _| true).unwrap().ones()
    }

    fn case<P: FastFill<ScalarField = Fr>>(n: usize, seed: u64)
    where
        P::BaseField: Send + Sync,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let b = points::<P>(n, &mut rng);
        for (name, s) in witnesses(n, &mut rng) {
            assert!(Groups::of(&s, |_, _| false).is_none());
            let live = s.iter().filter(|x| !x.is_zero() && !x.is_one()).count();
            assert_eq!(groups_ones(&s), s.iter().filter(|x| x.is_one()).count());
            let groups =
                Groups::of(&s, |members, groups| members == live && groups <= members).unwrap();
            assert_eq!(groups.members(), live);
            assert!((0..groups.len()).all(|g| {
                let m = groups.group(g);
                !m.is_empty()
                    && m.len() <= GROUP_CAP
                    && m.iter().all(|&i| s[i as usize] == groups.values[g])
            }));
            for from in [0, 1, n / 3] {
                let want = pippenger(&b[..n - from], &s[from..], 3, Work::Variable);
                let got = msm_grouped(&b[..n - from], &groups, from, 3);
                assert_eq!(got, want, "{name} n {n} from {from}");
                let based = |m: &&u32| **m as usize >= from && !b[**m as usize - from].is_zero();
                let members =
                    (0..groups.len()).map(|g| groups.group(g).iter().filter(based).count());
                let want = (members.clone().sum(), members.filter(|&m| m > 0).count());
                assert_eq!(
                    groups.live(&b[..n - from], from),
                    want,
                    "{name} n {n} from {from}"
                );
            }
        }
    }

    #[test]
    fn grouped_matches_plain_g1() {
        for (n, seed) in [(1, 1), (2, 2), (40, 3), (1000, 4), (40_000, 5)] {
            case::<snarkrs_field::g1::Config>(n, seed);
        }
    }

    #[test]
    fn grouped_matches_plain_g2() {
        for (n, seed) in [(1, 6), (40, 7), (3000, 8), (20_000, 9)] {
            case::<snarkrs_field::g2::Config>(n, seed);
        }
    }

    /// The count a short vector is asked about first is its distinct values', or one less.
    #[test]
    fn distinct_counts_low_limbs() {
        assert_eq!(distinct(&[]), 0);
        let keys = [7, 0, 7, u64::MAX, 3, 3, 3, 1 << 63, 0];
        let entries: Vec<(u64, u32)> = keys.iter().map(|&k| (k, 0)).collect();
        assert_eq!(distinct(&entries), 4);
        let mut rng = StdRng::seed_from_u64(11);
        for (name, s) in witnesses(1000, &mut rng) {
            let live: Vec<Fr> = s.into_iter().filter(|x| !x.is_zero()).collect();
            let entries: Vec<(u64, u32)> = live.iter().map(|x| (x.0 .0[0], 0)).collect();
            let mut values = live.clone();
            values.sort();
            values.dedup();
            assert_eq!(distinct(&entries), values.len(), "{name}");
        }
    }

    /// Bases whose sum is the identity take their group out of the windows.
    #[test]
    fn a_sum_at_infinity_is_dropped() {
        let mut rng = StdRng::seed_from_u64(10);
        let p = (G1Projective::generator() * Fr::rand(&mut rng)).into_affine();
        let b = [p, -p, p, -p, p];
        let k = Fr::rand(&mut rng);
        let groups = Groups::of(&[k; 5], |_, _| true).unwrap();
        let sums = sums(&b[..4], &groups, 1);
        assert!(sums.len() == 1 && sums[0].is_zero());
        assert_eq!(msm_grouped(&b[..], &groups, 0, 1), p * k);
    }
}
