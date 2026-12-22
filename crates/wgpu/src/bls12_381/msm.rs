//! Stages 5 to 9 on the device: base sets cut under the storage binding limit, the window
//! planner, the scratch every MSM reuses, and the encoding of one sort group's piece.
//!
//! # The shape of one MSM, and what each piece costs
//!
//! A *piece* is a range of bases that fits in one base buffer. Its scalars go through one
//! counting sort ([`super::gen`]'s `count`, `scan_blocks`, `scan_top`, `scatter`), and
//! every job that shares those scalars (A and B-in-G1 share the witness) runs the point
//! half over the same sorted entries: `seg0`, a few `segp` levels until the buckets are
//! whole, `reduce`, and a few more `segp` levels until each window is one point. The host
//! reads one point per window and runs Horner.
//!
//! # The planner, re-derived for this curve
//!
//! Cost in mixed additions: every nonzero digit is one, and every bucket is two full
//! additions in the reduction (`S += B_k`, `T += S`), each priced at [`ADD_PER_MADD`]
//! mixed ones. So `cost(c) = E(c) (1 + SORT_PER_ENTRY) + 2 ADD_PER_MADD W(c) 2^(c-1)`,
//! where `E(c)` is an upper bound on the nonzero digits the host computes from each
//! scalar's bit length ([`ScalarBits`]): a witness of bits costs one entry a scalar at any
//! window, so its MSMs take a small `c`, and `H`'s full-width scalars a large one. The
//! bound is also what the dispatches and the slot buffers are sized by, which is why it has
//! to be tight. BLS12-381 scalars are 255 bits and the windows are laid over 256, so
//! `W(c) = ceil(256 / c)` and the top window never borrows.
//!
//! # A grouped witness
//!
//! `k P + k Q` is `k (P + Q)`: [`Grouping`] sorts a witness's nonzero entries by value, a
//! *pre-sum* adds each value's bases (a level 0 over the members keyed by group, and its
//! levels), and the piece's sort then runs over the distinct values with the pre-sums as
//! XYZZ bases (`segx`, a full addition an entry). js_16x16_d32's 138,508 nonzero entries
//! are 23,995 values: 2,764,432 entries a witness job at c 13 become 138,508 mixed
//! additions and 524,944 full ones at c 12. The ones are one value among the rest.
//!
//! # Constant work
//!
//! Under [`Work::Constant`] the planner counts every scalar as 255 bits whatever its value
//! ([`ScalarBits::constant`]), so `c`, the entries, the slices and every level follow the
//! key; every scalar has an entry in every window, a zero digit (a zero scalar's every
//! digit) going to its window's dummy bucket ([`Plan::dummy`]) as one mixed addition of
//! its base; every `segp` slot and every bucket in the reduction costs its addition, an
//! empty one's dropped or the identity. What still follows the scalars: the sort's atomics,
//! where each entry lands and so which runs a slice holds and what it stores, and the
//! identity and doubling tails inside each addition.

use std::ops::Range;

use snarkrs_field::bls12_381::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use snarkrs_field::{BigInteger, PrimeField, Zero};
use snarkrs_gpu_layout::as_bytes;
use snarkrs_gpu_layout::bls12_381::emit::Group;
use snarkrs_gpu_layout::bls12_381::{
    PackedFq, PackedFq2, PackedG1Affine, PackedG1Xyzz, PackedG2Affine, PackedG2Xyzz,
};
use snarkrs_groth16::ProveError;
use wgpu::util::DeviceExt as _;
use zeroize::Zeroizing;

use super::gen::{self, bind, entry, SCAN_BLOCK, WG};
use super::pipes::{head, uniform, whole, Module, Params, Steps};
use crate::device::{bad, WgpuBackend};
pub use crate::msm::Work;

/// Bits the signed windows are laid over: BLS12-381's `r < 2^255`, plus one.
pub const RECODE_BITS: u32 = 256;
/// Smallest and largest window the planner considers.
pub const C_MIN: u32 = 4;
pub const C_MAX_G1: u32 = 16;
pub const C_MAX_G2: u32 = 15;
/// A full XYZZ addition in mixed additions, both microcoded through the same VM: 23 `Fq`
/// products against 17 for G1 (`emit`'s table header), so about 1.35.
pub const ADD_PER_MADD: f64 = 1.35;
/// The sort's count and scatter per entry, against one mixed addition.
pub const SORT_PER_ENTRY: f64 = 0.05;

/// The work one MSM submission may hold, in mixed G1 additions by [`Plan::seg_cost`]
/// and [`Plan::tail_cost`], in a browser and natively (`backend::submit_budget`).
/// Chrome's Metal kills a command buffer that holds the GPU from the compositor too long,
/// as macOS does natively, but Dawn reports it as an internal error and the device is
/// lost, so there is no retry to fall back on.
///
/// With a piece cut by its scalars, each part a sort and a reduction of its own,
/// js_16x16_d32 in a visible tab, runs of 15 proofs on a fresh page: unsplit (one 385 ms
/// B-in-G2 submission) died on the first or second proof; at 8 M (145-175 ms) 5 of 8 runs
/// died, in a B-in-G2 submission; at 4 M (up to 90 ms, a level 0 of 50 to 65 ms in it) none
/// of 11 (165 proofs). Cut in time, at 4 M, a submission is 25 to 50 ms (60 under constant
/// work) and a level 0's dispatch a quarter of the budget, about 15 ms: four fresh pages
/// of 15 proofs and three of 12 under constant work lost no device. A level 0 cut by its
/// slices instead, a dispatch as long as the budget let it be (80 ms of one dispatch under
/// constant work), lost it once in 18 constant-work proofs.
pub const SUBMIT_MADDS: f64 = 4.0e6;
/// [`SUBMIT_MADDS`] on iOS, which loses the device to long submissions well before macOS
/// does: with the pieces cut by their scalars, Safari on an iPhone 17 Pro (iOS 26.3) lost
/// it on js_16x16_d32 at 4 M, after three B-in-G2 submissions of 1.4 s each, and proved at
/// 1 M (9.7 s a proof). The Mac paid for the smaller cut (Safari js_8x8_d32 463-475 ms at
/// 4 M, 703-764 at 1 M), so only iOS takes it. Not run again on a phone since the cut is in
/// time: a submission there is at most what it was, a tail alone or level 0 dispatches of a
/// quarter of the budget.
pub const SUBMIT_MADDS_IOS: f64 = 1.0e6;
/// A G2 mixed addition against a G1 one, in Chrome's measured time: 86 to 108 ns against
/// 13.4 to 13.8 on an M2 Max.
pub const G2_PER_G1: f64 = 8.0;
/// A full G2 addition against a mixed G1 one there: 63 to 76 ns.
pub const G2_ADD_PER_G1: f64 = 5.5;
/// One full addition of a chain in mixed G1 additions of a wide dispatch's time: a
/// dispatch whose threads each run `k` additions in a row takes `k` of these however few
/// its threads. Chrome on an M2 Max, a job's levels and reduction (139 chained additions
/// at c 13, 11 dispatches): 12 to 14 ms in G1 and 33 to 38 in G2, where a wide G1 level 0
/// runs a mixed addition in 13.5 ns.
pub const STEP_MADDS_G1: f64 = 6.5e3;
pub const STEP_MADDS_G2: f64 = 2.0e4;

/// Windows of `c` bits over [`RECODE_BITS`].
pub fn windows(c: u32) -> u32 {
    RECODE_BITS.div_ceil(c)
}

/// Bytes of one affine base / one XYZZ point.
pub fn aff_bytes(g: Group) -> u64 {
    match g {
        Group::G1 => 96,
        Group::G2 => 192,
    }
}
pub fn pt_bytes(g: Group) -> u64 {
    2 * aff_bytes(g)
}

/// `var` parsed as a `T`, or `None` when it is unset or does not parse.
fn env_parse<T: std::str::FromStr>(var: &str) -> Option<T> {
    std::env::var(var).ok().and_then(|v| v.parse().ok())
}

/// Target threads for `seg0`: the slice length is the entries over this, at least
/// [`L0_MIN`]. `G16_BLS_SEG_THREADS` overrides.
pub const SEG_THREADS: u32 = 32_768;
pub const L0_MIN: u32 = 8;
/// Slots one `segp` thread folds. `G16_BLS_SEGP_LEN` overrides.
///
/// The upper levels run a few hundred threads, so they cost serial VM latency and not
/// throughput: under the bench lock at load 11 to 23, js_2x2_d16 median 58 to 59 ms at 8
/// against 67 to 75 at 16 and 108 at 64, js_16x16_d32 430 to 438 against 477 to 487. With
/// the witness grouped and a tail a batch of jobs, 4 against 8 (B in G2 on the device, load
/// 3, 4 rounds of 3): js_16x16_d32 267.2 against 280.6, js_8x8_d32 169.7 against 180.6,
/// js_2x2_d16 73.6 against 80.7, js_1x1_d8 51.1 against 57.7; 6 was level with 8, and 3
/// and 5 slower than 8 on js_16x16_d32's grouped piece.
pub const LP: u32 = 4;
/// Target threads for `reduce`. `G16_BLS_RED_THREADS` overrides.
pub const RED_THREADS: u32 = 8_192;

/// Nonzero digits a scalar of `bits` bits has at most, at window `c`.
pub fn digits_bound(bits: u32, c: u32) -> u32 {
    if bits == 0 {
        return 0;
    }
    (bits.div_ceil(c) + u32::from(bits.is_multiple_of(c))).min(windows(c))
}

/// Bit lengths of a job's scalars, for the planner: the first `full` are `H`'s and counted
/// as 255 bits; the rest are `bits[off..]`, the witness's.
#[derive(Clone, Copy)]
pub struct ScalarBits<'a> {
    pub full: usize,
    pub bits: &'a [u8],
    pub off: usize,
}

impl ScalarBits<'static> {
    /// Every scalar counted as 255 bits, H's or not: [`Work::Constant`]'s planner input,
    /// which reads no scalar.
    pub fn constant() -> Self {
        Self {
            full: usize::MAX,
            bits: &[],
            off: 0,
        }
    }
}

impl ScalarBits<'_> {
    /// The bit length of scalar `i`.
    pub fn at(&self, i: usize) -> u32 {
        if i < self.full {
            255
        } else {
            u32::from(self.bits[self.off + i - self.full])
        }
    }

    /// How many scalars in `range` have each bit length.
    pub fn histogram(&self, range: Range<usize>) -> [u64; 256] {
        let mut h = [0u64; 256];
        let split = range.end.min(self.full).max(range.start);
        h[255] += (split - range.start) as u64;
        for i in split..range.end {
            h[self.bits[self.off + i - self.full] as usize] += 1;
        }
        h
    }
}

/// The bit length of every witness entry, in standard form.
pub fn witness_bits(w: &[Fr]) -> Vec<u8> {
    fn one(x: &Fr) -> u8 {
        x.into_bigint().num_bits() as u8
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        w.par_iter().map(one).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        w.iter().map(one).collect()
    }
}

/// A witness's nonzero entries by value: `k P + k Q` is `k (P + Q)`, so a value's bases are
/// summed first (a pre-sum, one mixed addition a member) and the MSM runs over the distinct
/// values, as `snarkrs_msm::bls12_381::Groups` has it on the CPU. Witness-derived, and
/// what runs follows the values, so [`Work::Variable`] only.
pub struct Grouping {
    /// Each member's group, ascending, and its index in the witness.
    pub keys: Zeroizing<Vec<u32>>,
    pub ent: Zeroizing<Vec<u32>>,
    /// The same without the first `skip` wires, indices from `skip`: L's members.
    pub lkeys: Zeroizing<Vec<u32>>,
    pub lent: Zeroizing<Vec<u32>>,
    /// Each group's value in standard form, eight limbs a value.
    pub values: Zeroizing<Vec<u32>>,
    /// Each value's bit length.
    pub bits: Zeroizing<Vec<u8>>,
}

impl Grouping {
    pub fn of(w: &[Fr], skip: usize) -> Self {
        use rayon::prelude::*;
        // By the lowest Montgomery limb alone, so the sort reads no scalar: equal values
        // come out together, and two values that share the limb, if any ever do, are at
        // worst a value's entries in more than one group, each still a group of one value.
        let mut sorted: Zeroizing<Vec<(u64, u32)>> = Zeroizing::new(
            w.iter()
                .enumerate()
                .filter(|(_, x)| !x.is_zero())
                .map(|(i, x)| (x.0 .0[0], i as u32))
                .collect(),
        );
        sorted.par_sort_unstable();
        let n = sorted.len();
        let mut g = Self {
            keys: Zeroizing::new(Vec::with_capacity(n)),
            ent: Zeroizing::new(Vec::with_capacity(n)),
            lkeys: Zeroizing::new(Vec::with_capacity(n)),
            lent: Zeroizing::new(Vec::with_capacity(n)),
            values: Zeroizing::new(Vec::new()),
            bits: Zeroizing::new(Vec::new()),
        };
        let mut last: Option<&Fr> = None;
        for &(_, i) in sorted.iter() {
            let x = &w[i as usize];
            if last != Some(x) {
                let std = x.into_bigint();
                g.values
                    .extend(std.0.iter().flat_map(|l| [*l as u32, (*l >> 32) as u32]));
                g.bits.push(std.num_bits() as u8);
                last = Some(x);
            }
            let key = g.bits.len() as u32 - 1;
            g.keys.push(key);
            g.ent.push(i);
            if i as usize >= skip {
                g.lkeys.push(key);
                g.lent.push(i - skip as u32);
            }
        }
        g
    }

    /// How many distinct values there are.
    pub fn groups(&self) -> usize {
        self.bits.len()
    }

    /// The bit length of every entry of the witness of `n` wires the grouping is of, as
    /// [`witness_bits`] gives it, with one conversion a value.
    pub fn witness_bits(&self, n: usize) -> Vec<u8> {
        let mut bits = vec![0u8; n];
        for (k, e) in self.keys.iter().zip(self.ent.iter()) {
            bits[*e as usize] = self.bits[*k as usize];
        }
        bits
    }

    /// How many values have each bit length.
    pub fn histogram(&self) -> [u64; 256] {
        let mut h = [0u64; 256];
        for b in self.bits.iter() {
            h[*b as usize] += 1;
        }
        h
    }
}

/// Whether the witness MSMs are the cheaper grouped: `members` nonzero entries that are
/// `e_plain` window entries a job as they come and `e_grouped` over the distinct values,
/// with B in G2 on the device or not. Grouped, a job is a mixed addition a member and a
/// full one an entry, and each group pays a pre-sum's levels once, a chain's latency
/// whatever the size: js_2x2_d16's 9,936 entries of 5,966 values (257,207 window entries
/// against 154,780) stay plain, js_8x8_d32's and js_16x16_d32's group.
pub fn grouping_pays(members: u32, e_plain: u32, e_grouped: u32, b2: bool) -> bool {
    // A, B in G1 and L, and B in G2.
    let jobs = 3.0 + if b2 { G2_PER_G1 } else { 0.0 };
    let chain: u32 = Seg::new(members).levels.iter().map(|l| l.l).sum();
    let tails = f64::from(chain) * (STEP_MADDS_G1 + if b2 { STEP_MADDS_G2 } else { 0.0 });
    let grouped = jobs * (f64::from(members) + ADD_PER_MADD * f64::from(e_grouped)) + tails;
    grouped < jobs * f64::from(e_plain)
}

/// One `segp` level: `m` input slots, `l` a slice, `slices` threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub m: u32,
    pub l: u32,
    pub slices: u32,
}

/// Levels folding `m` keyed slots until one slice holds them all.
pub fn levels(mut m: u32, lp: u32) -> Vec<Level> {
    let mut out = Vec::new();
    loop {
        let l = if m <= 2 * lp { m.max(1) } else { lp };
        let slices = m.div_ceil(l).max(1);
        out.push(Level { m, l, slices });
        if slices == 1 {
            return out;
        }
        m = 2 * slices;
    }
}

/// A level 0 over `e` sorted entries and the levels that fold its spill slots: the shape
/// of a pre-sum, and of a [`Plan`]'s first half.
#[derive(Clone, Debug)]
pub struct Seg {
    pub e: u32,
    pub l0: u32,
    pub slices0: u32,
    pub levels: Vec<Level>,
}

impl Seg {
    pub fn new(e: u32) -> Self {
        let t0 = env_parse::<u32>("G16_BLS_SEG_THREADS")
            .unwrap_or(SEG_THREADS)
            .max(1);
        let lp = lp();
        let l0 = e.div_ceil(t0).max(L0_MIN);
        let slices0 = e.div_ceil(l0).max(1);
        let levels = if slices0 > 1 {
            levels(2 * slices0, lp)
        } else {
            Vec::new()
        };
        Self {
            e,
            l0,
            slices0,
            levels,
        }
    }

    /// The level 0's cost in mixed G1 additions: one a member.
    pub fn seg_cost(&self, g: Group) -> f64 {
        per(g) * f64::from(self.e)
    }
}

/// A `g` addition against a G1 one.
fn per(g: Group) -> f64 {
    match g {
        Group::G1 => 1.0,
        Group::G2 => G2_PER_G1,
    }
}

/// What one full addition in a chain costs however few threads run it, in mixed G1
/// additions of a full-width dispatch's time.
fn step(g: Group) -> f64 {
    match g {
        Group::G1 => STEP_MADDS_G1,
        Group::G2 => STEP_MADDS_G2,
    }
}

/// Everything about one piece that is decided on the host.
#[derive(Clone, Debug)]
pub struct Plan {
    pub c: u32,
    pub nw: u32,
    pub nb: u32,
    /// Bound on the entries the sort writes.
    pub e: u32,
    pub l0: u32,
    pub slices0: u32,
    pub bucket_levels: Vec<Level>,
    pub groups: u32,
    pub range: u32,
    pub window_levels: Vec<Level>,
    /// [`Work::Constant`]: one dummy bucket a window after the `nw nb` real ones, keyed
    /// `nw nb + w`, which takes the window's zero digits and which no reduction reads.
    pub dummy: bool,
}

impl Plan {
    /// The planner's cost for one job over the sort, in mixed G1 additions: what
    /// [`Self::choose`] minimises. `xyzz` entries are full additions.
    pub fn cost(&self, g: Group, xyzz: bool) -> f64 {
        let entry = if xyzz { ADD_PER_MADD } else { 1.0 };
        per(g)
            * (f64::from(self.e) * (entry + SORT_PER_ENTRY)
                + 2.0 * ADD_PER_MADD * f64::from(self.nw) * f64::from(self.nb))
    }

    /// A job's level 0 in mixed G1 additions of a submission's time.
    pub fn seg_cost(&self, g: Group, xyzz: bool) -> f64 {
        f64::from(self.e)
            * match (g, xyzz) {
                (Group::G1, false) => 1.0,
                (Group::G1, true) => ADD_PER_MADD,
                (Group::G2, false) => G2_PER_G1,
                (Group::G2, true) => G2_ADD_PER_G1,
            }
    }

    /// The rest of `jobs` jobs that share it, their levels and reduction, which one
    /// submission holds whole: their additions, or the latency of their chains if that is
    /// more, as it is for every plan measured.
    pub fn tail_cost(&self, g: Group, jobs: u32) -> f64 {
        let work = f64::from(jobs)
            * per(g)
            * ADD_PER_MADD
            * (2.0 * f64::from(self.slices0) + 2.0 * f64::from(self.nw) * f64::from(self.nb));
        let levels: u32 = self
            .bucket_levels
            .iter()
            .chain(&self.window_levels)
            .map(|l| l.l)
            .sum();
        let reduce = 2 * self.range + 2 * (32 - self.nb.leading_zeros());
        work.max(f64::from(levels + reduce) * step(g))
    }

    /// Bucket keys, the dummy ones included.
    pub fn keys(&self) -> u32 {
        self.nw * self.nb + if self.dummy { self.nw } else { 0 }
    }
    /// The cheapest window for a piece of `hist`, under `max_c` and the binding limit;
    /// under [`Work::Constant`] `hist` must be [`ScalarBits::constant`]'s, every scalar an
    /// entry in every window.
    pub fn choose_with(
        hist: &[u64; 256],
        g: Group,
        limit: u64,
        work: Work,
    ) -> Result<Self, ProveError> {
        let mut plan = Self::choose(hist, g, limit, false)?;
        if work == Work::Constant {
            let len: u64 = hist.iter().sum();
            if hist[255] != len || u64::from(plan.e) != len * u64::from(plan.nw) {
                return Err(bad(
                    "a constant-work plan counts every scalar in every window",
                ));
            }
            plan.dummy = true;
        }
        Ok(plan)
    }

    /// The cheapest window for a piece of `hist`, under `max_c` and the binding limit, its
    /// entries full additions if `xyzz`.
    pub fn choose(hist: &[u64; 256], g: Group, limit: u64, xyzz: bool) -> Result<Self, ProveError> {
        let entry = if xyzz { ADD_PER_MADD } else { 1.0 };
        let max_c = match g {
            Group::G1 => C_MAX_G1,
            Group::G2 => C_MAX_G2,
        };
        let forced = env_parse::<u32>("G16_BLS_C");
        let mut best: Option<(f64, u32, u64)> = None;
        for c in C_MIN..=max_c {
            if forced.is_some_and(|f| f != c) {
                continue;
            }
            let nw = windows(c);
            let nb = 1u64 << (c - 1);
            let e: u64 = (1..256)
                .map(|b| hist[b] * u64::from(digits_bound(b as u32, c)))
                .sum();
            // `nb + 1`: room for a constant-work plan's dummy bucket.
            if e * 4 > limit || u64::from(nw) * (nb + 1) * pt_bytes(g) > limit || e >= 1 << 31 {
                continue;
            }
            let cost =
                e as f64 * (entry + SORT_PER_ENTRY) + 2.0 * ADD_PER_MADD * (nw as f64) * nb as f64;
            if best.is_none_or(|(b, _, _)| cost < b) {
                best = Some((cost, c, e));
            }
        }
        let (_, c, e) = best.ok_or_else(|| {
            bad(format!(
                "no window fits a piece under the {limit}-byte storage binding limit{}",
                if forced.is_some() {
                    " at G16_BLS_C"
                } else {
                    ""
                }
            ))
        })?;
        Ok(Self::with(c, e as u32))
    }

    /// The plan at window `c` for at most `e` entries.
    pub fn with(c: u32, e: u32) -> Self {
        let nw = windows(c);
        let nb = 1u32 << (c - 1);
        let lp = lp();
        let red = env_parse::<u32>("G16_BLS_RED_THREADS")
            .unwrap_or(RED_THREADS)
            .max(1);
        let Seg {
            l0,
            slices0,
            levels: bucket_levels,
            ..
        } = Seg::new(e);
        let groups = (red / nw).clamp(1, (nb / 4).max(1));
        let range = nb.div_ceil(groups);
        let groups = nb.div_ceil(range);
        let window_levels = levels(nw * groups, lp);
        Self {
            c,
            nw,
            nb,
            e,
            l0,
            slices0,
            bucket_levels,
            groups,
            range,
            window_levels,
            dummy: false,
        }
    }
}

/// One buffer of bases, `len` of them from index `start` of the set.
pub struct BaseChunk {
    pub buf: wgpu::Buffer,
    pub start: usize,
    pub len: usize,
}

/// A query's bases on the device, cut into buffers under the storage binding limit.
pub struct BaseSet {
    pub group: Group,
    pub chunks: Vec<BaseChunk>,
    pub len: usize,
}

impl BaseSet {
    /// Most bases one buffer holds for `g` on `device` (`G16_BLS_CHUNK` lowers it).
    pub fn chunk_cap(device: &WgpuBackend, g: Group) -> usize {
        let l = device.granted_limits();
        let limit = l.max_storage_buffer_binding_size.min(l.max_buffer_size);
        let cap = (limit / aff_bytes(g)) as usize;
        match env_parse::<u32>("G16_BLS_CHUNK") {
            Some(c) if c > 0 => cap.min(c as usize),
            _ => cap,
        }
    }

    fn upload<T, P: snarkrs_gpu_layout::Packed + Default>(
        device: &WgpuBackend,
        label: &str,
        g: Group,
        parts: &[&[T]],
        pack: impl Fn(&[T], &mut [P]),
    ) -> Self {
        let len: usize = parts.iter().map(|p| p.len()).sum();
        let cap = Self::chunk_cap(device, g).max(1);
        let mut chunks = Vec::new();
        let mut start = 0;
        loop {
            let n = cap.min(len - start);
            // An empty set still gets one buffer, so every job has something to bind.
            let mut packed = vec![P::default(); n.max(1)];
            let (mut at, mut skip) = (0, start);
            for p in parts {
                if skip >= p.len() {
                    skip -= p.len();
                    continue;
                }
                let take = (p.len() - skip).min(n - at);
                pack(&p[skip..skip + take], &mut packed[at..at + take]);
                at += take;
                skip = 0;
                if at == n {
                    break;
                }
            }
            let buf = device
                .device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: as_bytes(&packed),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            chunks.push(BaseChunk { buf, start, len: n });
            start += n;
            if start >= len {
                break;
            }
        }
        Self {
            group: g,
            chunks,
            len,
        }
    }

    pub fn g1(device: &WgpuBackend, label: &str, parts: &[&[G1Affine]]) -> Self {
        Self::upload(device, label, Group::G1, parts, PackedG1Affine::pack_into)
    }

    pub fn g2(device: &WgpuBackend, label: &str, parts: &[&[G2Affine]]) -> Self {
        Self::upload(device, label, Group::G2, parts, PackedG2Affine::pack_into)
    }

    pub fn bytes(&self) -> u64 {
        self.len as u64 * aff_bytes(self.group)
    }

    /// `range` cut at this set's chunk edges: `(chunk, local range in the chunk)`.
    pub fn pieces(&self, range: Range<usize>) -> Vec<(usize, Range<usize>)> {
        let mut out = Vec::new();
        for (i, ch) in self.chunks.iter().enumerate() {
            let lo = range.start.max(ch.start);
            let hi = range.end.min(ch.start + ch.len);
            if lo < hi {
                out.push((i, lo - ch.start..hi - ch.start));
            }
        }
        out
    }
}

/// Where a job's scalars are: scalar `g` is `sa[g]` below `n1`, `sb[sb_off + g - n1]` from
/// there, both standard form.
#[derive(Clone, Copy)]
pub struct Scalars<'a> {
    pub sa: &'a wgpu::Buffer,
    pub sb: &'a wgpu::Buffer,
    pub n1: u32,
    pub sb_off: u32,
}

/// A storage buffer that grows to the largest size asked of it.
#[derive(Default)]
pub(crate) struct Grow {
    buf: Option<wgpu::Buffer>,
}

impl Grow {
    pub fn get(&mut self, device: &WgpuBackend, label: &str, bytes: u64) -> &wgpu::Buffer {
        let bytes = bytes.max(256).next_multiple_of(256);
        if self.buf.as_ref().is_none_or(|b| b.size() < bytes) {
            self.buf = Some(device.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        self.buf.as_ref().unwrap()
    }
}

/// Everything one MSM piece writes, reused by every piece of every proof on a circuit.
#[derive(Default)]
pub(crate) struct Scratch {
    cnt: Grow,
    fill: Grow,
    off: Grow,
    blk: Grow,
    tot: Grow,
    keys: Grow,
    ent: Grow,
    /// Spill slots: a level 0's in `[0]`, which nothing after it writes, and the levels'
    /// in `[1]` and `[2]` by turns.
    sk: [Grow; 3],
    sp: [Grow; 3],
    buckets: Grow,
    wsum: [Grow; 4],
    /// A grouped witness: its members' groups and indices (`[1]` L's), the count a pre-sum's
    /// level 0 reads as its total, the groups' values, and the sums of the G1 jobs and of
    /// the G2 one.
    pub gkeys: [Grow; 2],
    pub gent: [Grow; 2],
    pub all: Grow,
    pub gvals: Grow,
    pub gsum: [Grow; 2],
}

/// One job of a piece: its bases and where its window sums go in the readback. `xyzz`
/// bases are XYZZ points, a grouped witness's sums, and every entry a full addition.
pub(crate) struct PieceJob<'a> {
    pub module: &'a Module,
    pub group: Group,
    pub bases: &'a wgpu::Buffer,
    pub coff: u32,
    pub rb_off: u64,
    pub xyzz: bool,
}

/// One pre-sum of a grouped witness: `m` members sorted by group in `keys` and `ent`,
/// their bases `bases[coff + ent]`, and group `k`'s sum into `out[koff + k]`. Consecutive
/// pre-sums of one module share `out`, `out_keys` points in all.
pub(crate) struct Presum<'a> {
    pub module: &'a Module,
    pub group: Group,
    pub bases: wgpu::Buffer,
    pub coff: u32,
    pub keys: wgpu::Buffer,
    pub ent: wgpu::Buffer,
    pub m: u32,
    pub koff: u32,
    pub out: wgpu::Buffer,
    pub out_keys: u32,
}

/// Bytes of a piece job's readback: one point per window.
pub fn readback_bytes(plan: &Plan, g: Group) -> u64 {
    u64::from(plan.nw) * pt_bytes(g)
}

/// Most dispatches one level 0 is cut into, so a piece's uniform slots stay bounded.
const SEG_PARTS: u32 = 48;
/// Dispatches of a level 0 to a submission's budget: a submission ends within a quarter
/// of its budget, and no dispatch holds the GPU longer than that.
const SUBMIT_PARTS: f64 = 4.0;

/// A level 0 of slices of `l0` entries and `cost` in all, as dispatches for submissions of
/// at most `budget`: the entries `[i0, i1)` of every slice each runs, and its share of the
/// cost. Cut in time and not by slices: a slice is a chain, so a dispatch of a few slices
/// takes its chain's latency however few they are (js_16x16_d32's H in Chrome on an M2
/// Max, 32,768 slices of 152 mixed additions: 99 ms as five dispatches of 6,554 slices, 79
/// as one natively), where a few entries of every slice are the whole device's work.
fn seg_parts(l0: u32, cost: f64, budget: Option<f64>) -> Vec<(u32, u32, f64)> {
    let l0 = l0.max(1);
    let parts = match budget {
        Some(b) if b > 0.0 => ((SUBMIT_PARTS * cost / b).ceil() as u32).clamp(1, SEG_PARTS.min(l0)),
        _ => 1,
    };
    (0..parts)
        .map(|i| {
            let at = |i: u32| (u64::from(l0) * u64::from(i) / u64::from(parts)) as u32;
            let (i0, i1) = (at(i), at(i + 1));
            (i0, i1, cost * f64::from(i1 - i0) / f64::from(l0))
        })
        .collect()
}

/// Encodes the sort for scalars `start .. start + len` of `src`, the pre-sums, then every
/// job over the sort, copying each job's window sums into `staging` at its `rb_off`.
///
/// With a `budget` (in [`Plan::seg_cost`]'s units) every level 0 is cut in time into
/// dispatches of a quarter of it at most ([`seg_parts`]), and [`Steps::submissions`] can
/// end a submission between two of them: what a slice has summed when a dispatch ends
/// stays on the device for the next. The caller settles which half of that state each
/// dispatch reads and writes once the submissions are known ([`Steps::settle`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_piece<'m>(
    device: &WgpuBackend,
    int: &'m Module,
    s: &mut Scratch,
    params: &mut Params,
    pbuf: &wgpu::Buffer,
    out: &mut Steps<'m>,
    src: Scalars<'_>,
    start: u32,
    len: u32,
    plan: &Plan,
    presums: &[Presum<'m>],
    jobs: &[PieceJob<'m>],
    budget: Option<f64>,
    limit: u64,
) -> Result<(), ProveError> {
    if jobs.len() > s.wsum.len() {
        return Err(bad(
            "more jobs share a sort than there are window-sum buffers",
        ));
    }
    let k = plan.keys();
    let kb = u64::from(k) * 4;
    let nblk = k.div_ceil(SCAN_BLOCK);
    let e = u64::from(plan.e.max(1));
    let cnt = s.cnt.get(device, "bls cnt", kb).clone();
    let fill = s.fill.get(device, "bls fill", kb).clone();
    let off = s.off.get(device, "bls off", kb).clone();
    let blk = s.blk.get(device, "bls blk", u64::from(nblk) * 4).clone();
    let tot = s.tot.get(device, "bls tot", 4).clone();
    let keys = s.keys.get(device, "bls keys", e * 4).clone();
    let ent = s.ent.get(device, "bls ent", e * 4).clone();
    out.clear(&cnt, kb);
    out.clear(&fill, kb);

    let cw = u32::from(plan.dummy);
    let dig = params.push([len, start, src.n1, src.sb_off, plan.c, plan.nw, plan.nb, cw])?;
    let scan = params.push([k, nblk, 0, 0, 0, 0, 0, 0])?;
    let bg_count = int.bind(
        device,
        entry::COUNT,
        &[
            (bind::D_SA, whole(src.sa)),
            (bind::D_SB, whole(src.sb)),
            (bind::D_CNT, head(&cnt, kb)),
            (bind::D_P, uniform(pbuf, dig)),
        ],
    )?;
    let bg_blocks = int.bind(
        device,
        entry::SCAN_BLOCKS,
        &[
            (bind::S_CNT, head(&cnt, kb)),
            (bind::S_OFF, head(&off, kb)),
            (bind::S_BLK, head(&blk, u64::from(nblk) * 4)),
            (bind::S_P, uniform(pbuf, scan)),
        ],
    )?;
    let bg_top = int.bind(
        device,
        entry::SCAN_TOP,
        &[
            (bind::S_BLK, head(&blk, u64::from(nblk) * 4)),
            (bind::S_TOT, head(&tot, 4)),
            (bind::S_P, uniform(pbuf, scan)),
        ],
    )?;
    let bg_scatter = int.bind(
        device,
        entry::SCATTER,
        &[
            (bind::D_SA, whole(src.sa)),
            (bind::D_SB, whole(src.sb)),
            (bind::X_OFF, head(&off, kb)),
            (bind::X_BLK, head(&blk, u64::from(nblk) * 4)),
            (bind::X_FILL, head(&fill, kb)),
            (bind::X_KEYS, head(&keys, e * 4)),
            (bind::X_ENT, head(&ent, e * 4)),
            (bind::D_P, uniform(pbuf, dig)),
        ],
    )?;
    // The sort stays in the first unit, with the clears it counts on.
    out.tag("sort");
    let sort = SORT_PER_ENTRY * e as f64;
    out.push(
        int.pipeline(entry::COUNT)?,
        bg_count,
        len.div_ceil(WG),
        sort,
    );
    out.push(int.pipeline(entry::SCAN_BLOCKS)?, bg_blocks, nblk, 0.0);
    out.push(int.pipeline(entry::SCAN_TOP)?, bg_top, 1, 0.0);
    out.push(
        int.pipeline(entry::SCATTER)?,
        bg_scatter,
        len.div_ceil(WG),
        0.0,
    );

    // Consecutive jobs of one module are a batch: each runs its own level 0, into one run
    // of slots and of buckets, and one tail folds them all, its chains as long as one
    // job's. A batch whose buckets would not fit one binding is split.
    let lp = lp();
    let pre: Vec<Seg> = presums.iter().map(|p| Seg::new(p.m)).collect();
    let pre_batches = batches(presums.len(), |i| presums[i].module, |_| usize::MAX);
    let job_batches = batches(
        jobs.len(),
        |i| jobs[i].module,
        |i| (limit / (u64::from(k) * pt_bytes(jobs[i].group))).max(1) as usize,
    );
    // The levels a batch of `slices` level 0 slices in all needs.
    let fold = |slices: u32| -> Vec<Level> {
        if slices > 1 {
            levels(2 * slices, lp)
        } else {
            Vec::new()
        }
    };
    let level_cap = |ls: &[Level]| {
        ls.iter()
            .map(|l| (2 * l.slices).max(l.m))
            .max()
            .unwrap_or(1)
    };
    // The slots a level 0 fills, and the most a level holds, with their bytes: the levels'
    // slots also hold a level 0's sums between its dispatches, two a slice.
    let (mut cap0, mut cap, mut bytes0, mut bytes) = (1, 1, 0, 0);
    let mut widen = |slices: u32, later: u32, g: Group| {
        let later = later.max(2 * slices);
        cap0 = cap0.max(2 * slices);
        cap = cap.max(later);
        bytes0 = bytes0.max(u64::from(2 * slices) * pt_bytes(g));
        bytes = bytes.max(u64::from(later) * pt_bytes(g));
    };
    for b in &pre_batches {
        let slices: u32 = pre[b.clone()].iter().map(|p| p.slices0).sum();
        widen(slices, level_cap(&fold(slices)), presums[b.start].group);
    }
    for b in &job_batches {
        let n = b.len() as u32;
        let red = n * plan.nw * plan.groups;
        let later = level_cap(&fold(n * plan.slices0))
            .max(level_cap(&levels(red, lp)))
            .max(red);
        widen(n * plan.slices0, later, jobs[b.start].group);
    }
    let caps = [(cap0, bytes0), (cap, bytes), (cap, bytes)];
    let labels = [
        ("bls slot keys 0", "bls slot points 0"),
        ("bls slot keys 1", "bls slot points 1"),
        ("bls slot keys 2", "bls slot points 2"),
    ];
    let sk: [wgpu::Buffer; 3] = std::array::from_fn(|i| {
        s.sk[i]
            .get(device, labels[i].0, u64::from(caps[i].0) * 4)
            .clone()
    });
    let sp: [wgpu::Buffer; 3] =
        std::array::from_fn(|i| s.sp[i].get(device, labels[i].1, caps[i].1).clone());
    let all = s.all.get(device, "bls all", 4).clone();

    // One `segp` level from slots `i` to slots `o`, complete runs to `dst`.
    #[allow(clippy::too_many_arguments)]
    let level = |params: &mut Params,
                 m: &'m Module,
                 g: Group,
                 (i, o): (usize, usize),
                 lv: &Level,
                 dst: &wgpu::Buffer,
                 dst_bytes: u64|
     -> Result<(wgpu::BindGroup, u32), ProveError> {
        let ptb = pt_bytes(g);
        let p = params.push([lv.l, lv.m, lv.slices, 0, cw, 0, 0, 0])?;
        let bg = m.bind(
            device,
            &gen::point_entry(g, "segp"),
            &[
                (bind::PKEYS, head(&sk[i], u64::from(lv.m) * 4)),
                (bind::PPTS, head(&sp[i], u64::from(lv.m) * ptb)),
                (bind::OUT, head(dst, dst_bytes)),
                (bind::SKEYS, head(&sk[o], u64::from(2 * lv.slices) * 4)),
                (bind::SPTS, head(&sp[o], u64::from(2 * lv.slices) * ptb)),
                (bind::SP, uniform(pbuf, p)),
            ],
        )?;
        Ok((bg, lv.slices.div_ceil(WG)))
    };
    // Level `i` of a chain that starts from slots `from`: it never writes slots 0.
    let hop = |from: usize, i: usize| -> (usize, usize) {
        let o = if from == 1 { 2 - i % 2 } else { 1 + i % 2 };
        (if i == 0 { from } else { 3 - o }, o)
    };

    for b in &pre_batches {
        let first = &presums[b.start];
        let (g, m) = (first.group, first.module);
        let ptb = pt_bytes(g);
        let seg0 = gen::point_entry(g, "seg0");
        let segp = gen::point_entry(g, "segp");
        let out_bytes = u64::from(first.out_keys.max(1)) * ptb;
        let slices: u32 = pre[b.clone()].iter().map(|p| p.slices0).sum();
        out.clear(&first.out, out_bytes);
        out.job();
        out.tag("presum seg0");
        let mut soff = 0;
        for (p, seg) in presums[b.clone()].iter().zip(&pre[b.clone()]) {
            let mb = u64::from(p.m.max(1)) * 4;
            for (i0, i1, cost) in seg_parts(seg.l0, seg.seg_cost(g), budget) {
                let p0 = params.push([seg.l0, p.m, seg.slices0, p.coff, p.koff, i0, i1, soff])?;
                let bg = m.bind(
                    device,
                    &seg0,
                    &[
                        (bind::KEYS, head(&p.keys, mb)),
                        (bind::ENT, head(&p.ent, mb)),
                        (bind::BASES, whole(&p.bases)),
                        (bind::TOT, head(&all, 4)),
                        (bind::OUT, head(&p.out, out_bytes)),
                        (bind::SKEYS, head(&sk[0], u64::from(2 * slices) * 4)),
                        (bind::SPTS, head(&sp[0], u64::from(2 * slices) * ptb)),
                        (bind::STATE, head(&sp[1], u64::from(2 * slices) * ptb)),
                        (bind::SP, uniform(pbuf, p0)),
                    ],
                )?;
                out.unit(false);
                out.push_seg(m.pipeline(&seg0)?, bg, seg.slices0.div_ceil(WG), cost, p0);
            }
            soff += seg.slices0;
        }
        out.tag("presum levels");
        out.unit(true);
        let ls = fold(slices);
        let chain: u32 = ls.iter().map(|l| l.l).sum();
        let mut cost =
            (per(g) * ADD_PER_MADD * 2.0 * f64::from(slices)).max(f64::from(chain) * step(g));
        for (i, lv) in ls.iter().enumerate() {
            let (bg, groups) = level(params, m, g, hop(0, i), lv, &first.out, out_bytes)?;
            out.push(m.pipeline(&segp)?, bg, groups, std::mem::take(&mut cost));
        }
    }

    for (bi, b) in job_batches.iter().enumerate() {
        let first = &jobs[b.start];
        let (g, m) = (first.group, first.module);
        let n = b.len() as u32;
        let ptb = pt_bytes(g);
        let bk_bytes = u64::from(n) * u64::from(k) * ptb;
        let buckets = s.buckets.get(device, "bls buckets", bk_bytes).clone();
        let wbytes = u64::from(n * plan.nw) * ptb;
        let wsum = s.wsum[bi].get(device, "bls window sums", wbytes).clone();
        let segp = gen::point_entry(g, "segp");
        let reduce = gen::point_entry(g, "reduce");
        let slices = n * plan.slices0;

        out.job();
        out.tag("seg0");
        for (ji, job) in jobs[b.clone()].iter().enumerate() {
            let ji = ji as u32;
            let seg0 = gen::point_entry(g, if job.xyzz { "segx" } else { "seg0" });
            for (i0, i1, cost) in seg_parts(plan.l0, plan.seg_cost(g, job.xyzz), budget) {
                let p0 = params.push([
                    plan.l0,
                    plan.e,
                    plan.slices0,
                    job.coff,
                    ji * k,
                    i0,
                    i1,
                    ji * plan.slices0,
                ])?;
                let bases = if job.xyzz { bind::XB } else { bind::BASES };
                let bg = m.bind(
                    device,
                    &seg0,
                    &[
                        (bind::KEYS, head(&keys, e * 4)),
                        (bind::ENT, head(&ent, e * 4)),
                        (bases, whole(job.bases)),
                        (bind::TOT, head(&tot, 4)),
                        (bind::OUT, head(&buckets, bk_bytes)),
                        (bind::SKEYS, head(&sk[0], u64::from(2 * slices) * 4)),
                        (bind::SPTS, head(&sp[0], u64::from(2 * slices) * ptb)),
                        (bind::STATE, head(&sp[1], u64::from(2 * slices) * ptb)),
                        (bind::SP, uniform(pbuf, p0)),
                    ],
                )?;
                out.unit(false);
                out.push_seg(m.pipeline(&seg0)?, bg, plan.slices0.div_ceil(WG), cost, p0);
            }
        }
        // Spill levels into the buckets, then the reduction, then levels into the window
        // sums: one unit, since a level reads what the one before it wrote.
        out.unit(true);
        out.tag("bucket levels");
        let mut cost = plan.tail_cost(g, n);
        for (i, lv) in fold(slices).iter().enumerate() {
            let (bg, groups) = level(params, m, g, hop(0, i), lv, &buckets, bk_bytes)?;
            out.push(m.pipeline(&segp)?, bg, groups, std::mem::take(&mut cost));
        }
        let pr = params.push([plan.nb, plan.groups, plan.range, plan.nw, cw, n, k, 0])?;
        let red_slots = u64::from(n * plan.nw * plan.groups);
        out.tag("reduce");
        out.push(
            m.pipeline(&reduce)?,
            m.bind(
                device,
                &reduce,
                &[
                    (bind::BK, head(&buckets, bk_bytes)),
                    (bind::CNTR, head(&cnt, kb)),
                    (bind::SKEYS, head(&sk[1], red_slots * 4)),
                    (bind::SPTS, head(&sp[1], red_slots * ptb)),
                    (bind::RP, uniform(pbuf, pr)),
                ],
            )?,
            (red_slots as u32).div_ceil(WG),
            cost,
        );
        out.tag("window levels");
        for (i, lv) in levels(red_slots as u32, lp).iter().enumerate() {
            let (bg, groups) = level(params, m, g, hop(1, i), lv, &wsum, wbytes)?;
            out.push(m.pipeline(&segp)?, bg, groups, 0.0);
        }
        // The jobs' window sums are back to back, as their `rb_off` are.
        out.copy(&wsum, first.rb_off, wbytes);
    }
    Ok(())
}

/// `0..n` as runs of consecutive indices of one module, a run at most `most(i)` long.
fn batches<'m>(
    n: usize,
    module: impl Fn(usize) -> &'m Module,
    most: impl Fn(usize) -> usize,
) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for i in 0..n {
        match out.last_mut() {
            Some(r)
                if std::ptr::eq(module(r.start), module(i)) && r.len() < most(r.start).max(1) =>
            {
                r.end = i + 1
            }
            _ => out.push(i..i + 1),
        }
    }
    out
}

/// Slots one `segp` thread folds: [`LP`], or `G16_BLS_SEGP_LEN`.
fn lp() -> u32 {
    env_parse::<u32>("G16_BLS_SEGP_LEN").unwrap_or(LP).max(3)
}

fn fq(w: &[u32]) -> PackedFq {
    let mut v = [0u32; 12];
    v.copy_from_slice(&w[..12]);
    PackedFq { v }
}

fn fq2(w: &[u32]) -> PackedFq2 {
    PackedFq2 {
        c0: fq(&w[..12]),
        c1: fq(&w[12..24]),
    }
}

/// `sum_w 2^(c w) S_w` over the window sums in `bytes`, G1.
pub fn horner_g1(bytes: &[u8], c: u32) -> G1Projective {
    let words: &[u32] = bytemuck::cast_slice(bytes);
    let pts: Vec<G1Projective> = words
        .as_chunks::<48>()
        .0
        .iter()
        .map(|w| {
            PackedG1Xyzz {
                x: fq(&w[0..]),
                y: fq(&w[12..]),
                zz: fq(&w[24..]),
                zzz: fq(&w[36..]),
            }
            .to_projective()
        })
        .collect();
    horner(&pts, c)
}

/// The same for G2.
pub fn horner_g2(bytes: &[u8], c: u32) -> G2Projective {
    let words: &[u32] = bytemuck::cast_slice(bytes);
    let pts: Vec<G2Projective> = words
        .as_chunks::<96>()
        .0
        .iter()
        .map(|w| {
            PackedG2Xyzz {
                x: fq2(&w[0..]),
                y: fq2(&w[24..]),
                zz: fq2(&w[48..]),
                zzz: fq2(&w[72..]),
            }
            .to_projective()
        })
        .collect();
    horner(&pts, c)
}

fn horner<P: snarkrs_field::CurveGroup>(pts: &[P], c: u32) -> P {
    let mut acc = P::zero();
    for p in pts.iter().rev() {
        for _ in 0..c {
            acc.double_in_place();
        }
        acc += p;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouping_pays_on_the_large_circuits_and_not_the_small() {
        // js_16x16_d32 and js_2x2_d16, B in G2 on the device and off it.
        for b2 in [true, false] {
            assert!(grouping_pays(138_508, 2_764_432, 524_944, b2));
            assert!(!grouping_pays(9_936, 257_207, 154_780, b2));
        }
        // Nothing repeats: the pre-sum and the full additions are all cost.
        assert!(!grouping_pays(100_000, 2_000_000, 2_000_000, true));
        assert!(!grouping_pays(0, 0, 0, true));
    }

    #[test]
    fn a_level_0_is_cut_in_time_by_the_budget() {
        let whole = |parts: &[(u32, u32, f64)], l0: u32, cost: f64| {
            assert_eq!(parts[0].0, 0);
            assert_eq!(parts.last().unwrap().1, l0);
            for w in parts.windows(2) {
                assert_eq!(w[0].1, w[1].0);
            }
            assert!(parts.iter().all(|p| p.0 < p.1 && p.1 < 1 << 30));
            let sum: f64 = parts.iter().map(|p| p.2).sum();
            assert!((sum - cost).abs() < 1e-6 * cost.max(1.0));
        };
        // No budget, or a level 0 under a quarter of one: one dispatch.
        assert_eq!(seg_parts(152, 5e6, None), vec![(0, 152, 5e6)]);
        assert_eq!(seg_parts(152, 0.9e6, Some(4e6)), vec![(0, 152, 0.9e6)]);
        // js_16x16_d32's H at the browser's budget: five dispatches of about 30 entries a
        // slice, each a quarter of a budget at most.
        let h = seg_parts(152, 4.98e6, Some(4e6));
        assert_eq!(h.len(), 5);
        whole(&h, 152, 4.98e6);
        assert!(h.iter().all(|p| p.2 <= 1.02e6));
        // Never more dispatches than a slice has entries, nor than SEG_PARTS.
        whole(&seg_parts(8, 1e9, Some(1.0)), 8, 1e9);
        assert_eq!(seg_parts(8, 1e9, Some(1.0)).len(), 8);
        assert_eq!(seg_parts(1000, 1e9, Some(1.0)).len() as u32, SEG_PARTS);
        whole(&seg_parts(1000, 1e9, Some(1.0)), 1000, 1e9);
    }

    #[test]
    fn digit_bound_counts_the_carry_window() {
        // bits = c: one window holds bits [0, c), and its top bit set makes window 1 +1.
        assert_eq!(digits_bound(8, 8), 2);
        assert_eq!(digits_bound(7, 8), 1);
        assert_eq!(digits_bound(1, 8), 1);
        assert_eq!(digits_bound(0, 8), 0);
        assert_eq!(digits_bound(255, 16), 16);
        assert_eq!(digits_bound(255, 15), 18);
        for c in C_MIN..=C_MAX_G1 {
            assert!(windows(c) * c >= 256 && (windows(c) - 1) * c < 256);
        }
    }

    #[test]
    fn levels_end_in_one_slice_and_shrink() {
        for m in [1u32, 2, 31, 32, 33, 1000, 65_536, 1 << 20] {
            let ls = levels(m, 16);
            assert_eq!(ls.last().unwrap().slices, 1, "{m}");
            for w in ls.windows(2) {
                assert!(w[1].m < w[0].m);
                assert_eq!(w[1].m, 2 * w[0].slices);
            }
        }
    }

    #[test]
    fn the_planner_takes_small_windows_for_bits_and_large_for_h() {
        let mut bits = [0u64; 256];
        bits[1] = 140_000;
        let p = Plan::choose(&bits, Group::G1, 128 << 20, false).unwrap();
        assert!(p.c <= 8, "{p:?}");
        let mut full = [0u64; 256];
        full[255] = 1 << 18;
        let p = Plan::choose(&full, Group::G1, 128 << 20, false).unwrap();
        assert!((12..=16).contains(&p.c), "{p:?}");
    }

    /// A constant-work plan reads no scalar: every one an entry in every window, and one
    /// dummy bucket a window behind the real ones.
    #[test]
    fn a_constant_work_plan_follows_the_length_alone() {
        let k = ScalarBits::constant();
        for g in [Group::G1, Group::G2] {
            for len in [1usize, 7, 1000, 1 << 18] {
                let p =
                    Plan::choose_with(&k.histogram(0..len), g, 128 << 20, Work::Constant).unwrap();
                assert!(p.dummy);
                assert_eq!(p.e as usize, len * p.nw as usize, "{p:?}");
                assert_eq!(p.keys(), p.nw * (p.nb + 1));
            }
        }
        let mut bits = [0u64; 256];
        bits[1] = 1000;
        assert!(Plan::choose_with(&bits, Group::G1, 128 << 20, Work::Constant).is_err());
    }
}
