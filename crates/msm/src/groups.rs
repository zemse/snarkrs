//! The grouping of one scalar vector by value, which a grouped MSM on either curve runs
//! under: [`crate::grouped`] on BN254, [`crate::bls12_381::grouped`] on BLS12-381.
//!
//! `k P + k Q + k R` is `k (P + Q + R)`, so the entries of a value are summed first and
//! the value is one entry of the windows. With `ONES` the entries that are one stay out of
//! the groups, as BN254's MSM adds them apart ([`crate::OnesFold`]); without it they are
//! one value among the rest, as BLS12-381's MSM wants them.

use ark_ff::{Fp, FpConfig, One, Zero};
use rayon::prelude::*;
use snarkrs_field::wipe::Wiped;

use crate::grouped::GroupBases;
use crate::xyzz::RawCurve;
use crate::SCAN_CHUNK;

/// Most members a group gets: a value repeated more often is split over several groups, so
/// no sum is a long chain of dependent additions.
pub(crate) const GROUP_CAP: usize = 32;

/// Members a task of a grouped MSM's sums takes at least, so its rounds hold 256 groups or more.
pub(crate) const TASK_MEMBERS: usize = 8192;

/// Entries from which the grouping sorts on the pool.
const PAR_SORT: usize = 1 << 14;

/// The nonzero scalars of one vector by value, with `ONES` the ones apart. Witness-derived,
/// so every buffer is [`Wiped`]. `snarkrs_msm::Groups` and `bls12_381::Groups` name it on
/// each curve.
pub struct Groups<F: Copy, const ONES: bool> {
    /// The scalars' indices, a group's together, the longest groups first.
    pub(crate) members: Wiped<u32>,
    /// Where each group starts in `members`, and one past the last.
    pub(crate) start: Wiped<u32>,
    /// Each group's value.
    pub(crate) values: Wiped<F>,
    /// The indices of the scalars that are one, in order; empty without `ONES`.
    pub(crate) ones: Wiped<u32>,
}

/// The counts, never the values or which scalar holds them.
impl<F: Copy, const ONES: bool> core::fmt::Debug for Groups<F, ONES> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Groups")
            .field("groups", &self.values.len())
            .field("members", &self.members.len())
            .field("ones", &self.ones.len())
            .finish_non_exhaustive()
    }
}

impl<C: FpConfig<4>, const ONES: bool> Groups<Fp<C, 4>, ONES> {
    /// The nonzero entries of `scalars` grouped by value, with `ONES` but for the ones, a
    /// group cut after [`GROUP_CAP`] members, if `worth` says so of how many entries and
    /// groups that is, the ones being the same work grouped or not: `None` leaves
    /// the grouping unbuilt. `worth` must not say yes to more groups of the same entries
    /// than it says no to: it is asked about one group before anything is allocated, which
    /// is where a witness of bits leaves, and about the distinct low limbs before the
    /// sort, which is most of what the grouping costs.
    pub fn of(scalars: &[Fp<C, 4>], worth: impl Fn(usize, usize) -> bool) -> Option<Self> {
        assert!(
            scalars.len() < u32::MAX as usize,
            "too many scalars for 32-bit indices"
        );
        // How many entries of each kind a chunk holds, so every chunk fills a range of
        // its own.
        let counts: Vec<(usize, usize)> = scalars
            .par_chunks(SCAN_CHUNK)
            .map(|chunk| {
                let ones = if ONES {
                    chunk.iter().filter(|s| s.is_one()).count()
                } else {
                    0
                };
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
            (!s.is_zero() && !(ONES && s.is_one())).then_some((s.0 .0[0], i))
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
        let mut values: Wiped<Fp<C, 4>> = vec![Fp::zero(); ends.len()].into();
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
        if ONES {
            fill(&mut ones, scalars, counts.iter().map(|c| c.1), |s, i| {
                s.is_one().then_some(i)
            });
        }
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

    /// How many scalars are in a group: the nonzero ones, with `ONES` but for the ones.
    pub fn members(&self) -> usize {
        self.members.len()
    }

    /// How many scalars are one, with `ONES`; zero without.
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
    pub(crate) fn group(&self, g: usize) -> &[u32] {
        &self.members[self.start[g] as usize..self.start[g + 1] as usize]
    }

    /// The groups cut into runs of [`TASK_MEMBERS`] members or more.
    pub(crate) fn tasks(&self) -> Vec<core::ops::Range<usize>> {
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

/// `out` filled with `entry(s, i)` for every scalar `i` that has one, in order; `counts`
/// is how many of those each [`SCAN_CHUNK`] of `scalars` holds, a task a chunk.
fn fill<F: Sync, T: Send>(
    out: &mut [T],
    scalars: &[F],
    counts: impl Iterator<Item = usize>,
    entry: impl Fn(&F, u32) -> Option<T> + Sync,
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
pub(crate) fn distinct(entries: &[(u64, u32)]) -> usize {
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
