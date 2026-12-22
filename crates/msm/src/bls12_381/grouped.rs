//! An MSM over scalars that repeat values: each value's bases summed first, then one
//! Pippenger over the distinct values.
//!
//! `k P + k Q + k R` is `k (P + Q + R)`: a value that `n` scalars share costs `n - 1`
//! batched affine additions and one entry in the windows, where each scalar was an entry
//! of its own. A circuit's witness repeats values (js_16x16_d32's 138,292 nonzero entries
//! hold 23,994), and its ones are one value among them.
//!
//! [`Groups`] is the grouping of one scalar vector, which every MSM under those scalars
//! shares; [`msm_grouped_on`] is one MSM under it. What runs follows the scalar values, as
//! [`Work::Variable`] does, so neither belongs under [`Work::Constant`].

use ark_ec::short_weierstrass::Projective;
use ark_ff::Zero;
use rayon::prelude::*;
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::point::{glv_endo, Xyzz};
use snarkrs_field::bls12_381::raw::BlsField;
use snarkrs_field::bls12_381::Fr;

use super::{msm_scan, prescan, BasesView, MsmCurve, Work, BATCH, RECODE_BITS};
use crate::wipe::Wiped;

/// Most members a group gets: a value repeated more often is split over several groups, so
/// no sum is a long chain of dependent additions.
const GROUP_CAP: usize = 32;

/// Members a task of [`sums`] takes at least, so its rounds hold 256 groups or more.
const TASK_MEMBERS: usize = 8192;

/// Entries from which the grouping sorts on the pool, and below which it counts the
/// distinct values before it sorts.
const PAR_SORT: usize = 1 << 14;

/// The nonzero scalars of one vector by value. Witness-derived, so every buffer is
/// [`Wiped`].
pub struct Groups {
    /// The scalars' indices, a group's together, the longest groups first.
    members: Wiped<u32>,
    /// Where each group starts in `members`, and one past the last.
    start: Wiped<u32>,
    /// Each group's value.
    values: Wiped<Fr>,
}

impl Groups {
    /// The nonzero entries of `scalars` grouped by value, a group cut after [`GROUP_CAP`]
    /// members, if `worth` says so of how many entries and groups that is: `None` leaves
    /// the grouping unbuilt. `worth` must not say yes to more groups of the same entries
    /// than it says no to: a short vector is asked about its distinct values before its
    /// sort, which is most of what the grouping costs there.
    pub fn of(scalars: &[Fr], worth: impl Fn(usize, usize) -> bool) -> Option<Self> {
        assert!(
            scalars.len() < u32::MAX as usize,
            "too many scalars for 32-bit indices"
        );
        // By the Montgomery limbs, lowest first, which decides nearly every comparison of
        // two different values without reading the scalars; the order inside a group does
        // not matter.
        let mut sorted: Wiped<(u64, u32)> = Wiped::with_capacity(scalars.len());
        sorted.extend(
            scalars
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_zero())
                .map(|(i, s)| (s.0 .0[0], i as u32)),
        );
        let by_value = |x: &(u64, u32), y: &(u64, u32)| {
            x.0.cmp(&y.0)
                .then_with(|| scalars[x.1 as usize].0 .0.cmp(&scalars[y.1 as usize].0 .0))
        };
        if sorted.len() < PAR_SORT {
            if !worth(sorted.len(), distinct(&sorted)) {
                return None;
            }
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
        Some(Groups {
            members,
            start,
            values,
        })
    }

    /// How many groups there are.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// How many scalars are in a group: the nonzero ones.
    pub fn members(&self) -> usize {
        self.members.len()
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
/// below `from` having none: both GLV slots of every sum, and which sums are the identity.
/// Batched affine additions, a round a member: the groups of a task are of one length but
/// for the bases at infinity, so a round holds one addition a group.
fn sums<P: MsmCurve>(
    bases: BasesView<'_, P>,
    groups: &Groups,
    from: usize,
) -> (Wiped<[P::F; 2]>, Wiped<bool>) {
    let n = groups.len();
    let mut xy: Wiped<[P::F; 2]> = vec![[P::F::ZERO; 2]; 2 * n].into();
    let mut infinity: Wiped<bool> = vec![true; n].into();
    let mut parts = Vec::new();
    let (mut xy_rest, mut inf_rest) = (&mut xy[..], &mut infinity[..]);
    for task in groups.tasks() {
        let (x, xr) = xy_rest.split_at_mut(2 * task.len());
        let (i, ir) = inf_rest.split_at_mut(task.len());
        (xy_rest, inf_rest) = (xr, ir);
        parts.push((task, x, i));
    }
    parts.into_par_iter().for_each(|(task, xy, infinity)| {
        let mut fill = BucketFill::<P>::new(task.len(), BATCH);
        let longest = groups.group(task.start).len();
        for k in 0..longest {
            for g in task.clone() {
                let Some(&m) = groups.group(g).get(k) else {
                    break;
                };
                let Some(i) = (m as usize).checked_sub(from) else {
                    continue;
                };
                if !bases.infinity[i] {
                    fill.insert(g - task.start, bases.slot(2 * i));
                }
            }
            // A round a member, or a group's next one finds its bucket busy.
            fill.settle();
        }
        for (b, (slots, inf)) in xy
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(infinity)
            .enumerate()
        {
            let p = match fill.bucket(b) {
                (None, None) => continue,
                (Some(p), None) => p,
                (a, Some(side)) => {
                    let mut acc = *side;
                    if let Some([x, y]) = a {
                        acc.madd(x, y);
                    }
                    match affine::<P>(&acc) {
                        Some(p) => p,
                        None => continue,
                    }
                }
            };
            slots[0] = p;
            slots[1] = glv_endo::<P>(p);
            *inf = false;
        }
    });
    (xy, infinity)
}

/// `p` as raw affine coordinates, `None` for the identity.
fn affine<P: MsmCurve>(p: &Xyzz<P::F>) -> Option<[P::F; 2]> {
    if p.is_zero() {
        return None;
    }
    Some([p.x.mul(p.zz.inv_ct()), p.y.mul(p.zzz.inv_ct())])
}

/// `sum_i scalars[i] * bases[i - from]` over the scalars `groups` was made of, from scalar
/// `from` on, planned for `threads` threads as [`super::msm_view_on`]: the same point as
/// that MSM over `scalars[from..]`. `None` where `bases` holds the IFMA fill's rows and
/// not the coordinates the sums are made of.
pub fn msm_grouped_on<P: MsmCurve>(
    bases: BasesView<'_, P>,
    groups: &Groups,
    from: usize,
    threads: usize,
) -> Option<Projective<P>> {
    if !bases.rows.is_empty() {
        return None;
    }
    if groups.is_empty() {
        return Some(Projective::zero());
    }
    let (xy, infinity) = sums(bases, groups, from);
    let view = BasesView {
        xy: &xy,
        bare: false,
        infinity: &infinity,
        rows: &[],
        public: false,
    };
    let scan = prescan(view, &groups.values, Work::Variable);
    Some(msm_scan(
        view,
        &scan,
        RECODE_BITS - 1,
        Work::Variable,
        threads,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::{msm_view_on, Bases};
    use super::*;
    use ark_ec::short_weierstrass::Affine;
    use ark_ec::{AdditiveGroup, CurveGroup, PrimeGroup};
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
    use snarkrs_field::bls12_381::{g1, g2};

    /// Points with one at infinity, an equal pair and an opposite pair among them, then
    /// the same points again, so a group can hold a point twice.
    fn points<P: MsmCurve<ScalarField = Fr>>(n: usize, rng: &mut impl Rng) -> Vec<Affine<P>> {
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

    fn case<P: MsmCurve<ScalarField = Fr>>(n: usize, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let b = points::<P>(n, &mut rng);
        for images in [true, false] {
            let bases = Bases::<P>::build(&[&b], false, images);
            for (name, s) in witnesses(n, &mut rng) {
                assert!(Groups::of(&s, |_, _| false).is_none());
                let groups = Groups::of(&s, |members, groups| {
                    members == s.iter().filter(|x| !x.is_zero()).count() && groups <= members
                })
                .unwrap();
                assert_eq!(groups.members(), s.iter().filter(|x| !x.is_zero()).count());
                assert!((0..groups.len()).all(|g| {
                    let m = groups.group(g);
                    !m.is_empty()
                        && m.len() <= GROUP_CAP
                        && m.iter().all(|&i| s[i as usize] == groups.values[g])
                }));
                for from in [0, 1, n / 3] {
                    let view = bases.view(0..n - from);
                    let want = msm_view_on(view, &s[from..], Work::Variable, 3);
                    let got = msm_grouped_on(view, &groups, from, 3).unwrap();
                    assert_eq!(got, want, "{name} n {n} from {from} images {images}");
                }
            }
        }
    }

    #[test]
    fn grouped_matches_plain_g1() {
        for (n, seed) in [(1, 1), (2, 2), (40, 3), (1000, 4), (40_000, 5)] {
            case::<g1::Config>(n, seed);
        }
    }

    #[test]
    fn grouped_matches_plain_g2() {
        for (n, seed) in [(1, 6), (40, 7), (3000, 8), (20_000, 9)] {
            case::<g2::Config>(n, seed);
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
        let p = (Projective::<g1::Config>::generator() * Fr::rand(&mut rng)).into_affine();
        let b = [p, -p, p, -p, p];
        let bases = Bases::<g1::Config>::build(&[&b], false, true);
        let k = Fr::rand(&mut rng);
        let groups = Groups::of(&[k; 5], |_, _| true).unwrap();
        let (_, infinity) = sums(bases.view(0..4), &groups, 1);
        assert_eq!(&infinity[..], &[true]);
        assert_eq!(msm_grouped_on(bases.all(), &groups, 0, 1).unwrap(), p * k);
    }
}
