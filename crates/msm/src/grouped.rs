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

/// Most members a group gets: a value repeated more often is split over several groups, so
/// no sum is a long chain of dependent additions.
const GROUP_CAP: usize = 32;

/// Members a task of [`sums`] takes at least, so its rounds hold 256 groups or more.
const TASK_MEMBERS: usize = 8192;

/// Entries from which the grouping sorts on the pool.
const PAR_SORT: usize = 1 << 14;

/// The scalars of one vector that are not zero or one by value, and its ones.
/// Witness-derived, so every buffer is [`Wiped`].
pub struct Groups {
    /// The scalars' indices, a group's together, the longest groups first.
    members: Wiped<u32>,
    /// Where each group starts in `members`, and one past the last.
    start: Wiped<u32>,
    /// Each group's value.
    values: Wiped<Fr>,
    /// The indices of the scalars that are one, in order.
    ones: Wiped<u32>,
}

impl Groups {
    /// The entries of `scalars` that are not zero or one grouped by value, a group cut
    /// after [`GROUP_CAP`] members, if `worth` says so of how many entries and groups that
    /// is, the ones being the same work grouped or not: `None` leaves
    /// the grouping unbuilt. `worth` must not say yes to more groups of the same entries
    /// than it says no to: it is asked about one group before anything is allocated, which
    /// is where a witness of bits leaves, and about the distinct low limbs before the
    /// sort, which is most of what the grouping costs.
    pub fn of(scalars: &[Fr], worth: impl Fn(usize, usize) -> bool) -> Option<Self> {
        assert!(
            scalars.len() < u32::MAX as usize,
            "too many scalars for 32-bit indices"
        );
        // How many entries of each kind a chunk holds, so every chunk fills a range of
        // its own.
        let counts: Vec<(usize, usize)> = scalars
            .par_chunks(SCAN_CHUNK)
            .map(|chunk| {
                let ones = chunk.iter().filter(|s| s.is_one()).count();
                let zeros = chunk.iter().filter(|s| s.is_zero()).count();
                (chunk.len() - ones - zeros, ones)
            })
            .collect();
        let general: usize = counts.iter().map(|c| c.0).sum();
        if !worth(general, general.min(1)) {
            return None;
        }
        // By the Montgomery limbs, lowest first, which decides nearly every comparison of
        // two different values without reading the scalars; the order inside a group does
        // not matter.
        let mut sorted: Wiped<(u64, u32)> = vec![(0, 0); general].into();
        fill(&mut sorted, scalars, counts.iter().map(|c| c.0), |s, i| {
            (!s.is_zero() && !s.is_one()).then_some((s.0 .0[0], i))
        });
        if !worth(general, distinct(&sorted)) {
            return None;
        }
        let by_value = |x: &(u64, u32), y: &(u64, u32)| {
            x.0.cmp(&y.0)
                .then_with(|| scalars[x.1 as usize].0 .0.cmp(&scalars[y.1 as usize].0 .0))
        };
        if sorted.len() < PAR_SORT {
            sorted.sort_unstable_by(by_value);
        } else {
            sorted.par_sort_unstable_by(by_value);
        }
        // Where each run of one value ends, cut at GROUP_CAP, and how many runs there are
        // of each length.
        let mut ends: Wiped<u32> = Wiped::with_capacity(sorted.len());
        let mut count = [0u32; GROUP_CAP + 1];
        let mut k = 0;
        while k < sorted.len() {
            let v = &scalars[sorted[k].1 as usize];
            let mut e = k + 1;
            while e < sorted.len()
                && e - k < GROUP_CAP
                && sorted[e].0 == sorted[k].0
                && scalars[sorted[e].1 as usize] == *v
            {
                e += 1;
            }
            ends.push(e as u32);
            count[e - k] += 1;
            k = e;
        }
        if !worth(sorted.len(), ends.len()) {
            return None;
        }
        // Longest first, so the groups of a task are of one length and its rounds full:
        // where the groups of each length start, and their members.
        let mut at = [(0u32, 0u32); GROUP_CAP + 1];
        let (mut g, mut m) = (0, 0);
        for len in (1..=GROUP_CAP).rev() {
            at[len] = (g, m);
            g += count[len];
            m += count[len] * len as u32;
        }
        let mut members: Wiped<u32> = vec![0; sorted.len()].into();
        let mut start: Wiped<u32> = vec![m; ends.len() + 1].into();
        let mut values: Wiped<Fr> = vec![Fr::zero(); ends.len()].into();
        let mut k = 0;
        for &e in &ends {
            let run = &sorted[k..e as usize];
            let (g, m) = &mut at[run.len()];
            start[*g as usize] = *m;
            values[*g as usize] = scalars[run[0].1 as usize];
            for (member, s) in members[*m as usize..].iter_mut().zip(run) {
                *member = s.1;
            }
            *g += 1;
            *m += run.len() as u32;
            k = e as usize;
        }
        let mut ones: Wiped<u32> = vec![0; counts.iter().map(|c| c.1).sum()].into();
        fill(&mut ones, scalars, counts.iter().map(|c| c.1), |s, i| {
            s.is_one().then_some(i)
        });
        Some(Groups {
            members,
            start,
            values,
            ones,
        })
    }

    /// How many groups there are.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// How many scalars are in a group: the ones that are not zero or one.
    pub fn members(&self) -> usize {
        self.members.len()
    }

    /// How many scalars are one.
    pub fn ones(&self) -> usize {
        self.ones.len()
    }

    /// What an MSM over `bases` from scalar `from` on has of the grouping: how many
    /// members have a base that is not at infinity, an addition each, and how many groups
    /// hold one, an entry in the windows each.
    pub fn live<P: RawCurve>(
        &self,
        bases: &(impl GroupBases<P> + ?Sized),
        from: usize,
    ) -> (usize, usize) {
        (0..self.len())
            .into_par_iter()
            .with_min_len(1024)
            .map(|g| {
                let members = self
                    .group(g)
                    .iter()
                    .filter_map(|&m| (m as usize).checked_sub(from))
                    .filter(|&i| bases.finite(i))
                    .count();
                (members, usize::from(members > 0))
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }

    /// Group `g`'s members.
    fn group(&self, g: usize) -> &[u32] {
        &self.members[self.start[g] as usize..self.start[g + 1] as usize]
    }

    /// The groups cut into runs of [`TASK_MEMBERS`] members or more.
    fn tasks(&self) -> Vec<core::ops::Range<usize>> {
        let mut out = Vec::new();
        let mut lo = 0;
        for g in 0..self.len() {
            if (self.start[g + 1] - self.start[lo]) as usize >= TASK_MEMBERS {
                out.push(lo..g + 1);
                lo = g + 1;
            }
        }
        if lo < self.len() {
            out.push(lo..self.len());
        }
        out
    }
}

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
        (!self[i].infinity).then(|| P::raw_xy(&self[i]))
    }
    #[inline(always)]
    fn finite(&self, i: usize) -> bool {
        !self[i].infinity
    }
}

/// `out` filled with `entry(s, i)` for every scalar `i` that has one, in order; `counts`
/// is how many of those each [`SCAN_CHUNK`] of `scalars` holds, a task a chunk.
fn fill<T: Send>(
    out: &mut [T],
    scalars: &[Fr],
    counts: impl Iterator<Item = usize>,
    entry: impl Fn(&Fr, u32) -> Option<T> + Sync,
) {
    let mut parts = Vec::new();
    let mut rest = out;
    for n in counts {
        let (part, r) = rest.split_at_mut(n);
        rest = r;
        parts.push(part);
    }
    parts
        .into_par_iter()
        .zip(scalars.par_chunks(SCAN_CHUNK))
        .enumerate()
        .for_each(|(c, (part, chunk))| {
            let entries = chunk
                .iter()
                .enumerate()
                .filter_map(|(i, s)| entry(s, (c * SCAN_CHUNK + i) as u32));
            for (slot, e) in part.iter_mut().zip(entries) {
                *slot = e;
            }
        });
}

/// How many low limbs `entries` hold, less one if zero is among them: no more than the
/// values they are of. A table of twice the entries, open addressing.
fn distinct(entries: &[(u64, u32)]) -> usize {
    let bits = (2 * entries.len())
        .next_power_of_two()
        .trailing_zeros()
        .max(1);
    let mut table: Wiped<u64> = vec![0; 1 << bits].into();
    let mut n = 0;
    for &(key, _) in entries {
        let mut at = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits)) as usize;
        while table[at] != 0 && table[at] != key {
            at = (at + 1) & ((1 << bits) - 1);
        }
        if table[at] == 0 && key != 0 {
            table[at] = key;
            n += 1;
        }
    }
    n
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
                let based = |m: &&u32| **m as usize >= from && !b[**m as usize - from].infinity;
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
        assert!(sums.len() == 1 && sums[0].infinity);
        assert_eq!(msm_grouped(&b[..], &groups, 0, 1), p * k);
    }
}
