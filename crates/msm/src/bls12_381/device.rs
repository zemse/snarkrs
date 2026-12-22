//! The host half the BLS12-381 GPU provers on Metal and CUDA share: their MSM planner and
//! what it takes from the environment.
//!
//! The two backends' kernels are one design ported kernel for kernel, so a Pippenger's
//! window, slices and reduction lanes come out of one [`Plan`], over a [`DeviceShape`] each
//! backend names its own geometry with. What is not shared stays with the backend: Metal's
//! reduction lanes counted over a plan's G1 accumulations together ([`Plan::over`], tuned
//! on Apple GPUs), its time cuts, and each backend's kernel parameter struct.
//!
//! Both planners used to read their knobs inside `Plan::new`, so a plan's shape could change
//! between two proofs of one process and the planner could not be tested without setting
//! variables. A backend now reads them once, at construction, into an [`MsmTuning`] and
//! plans with that. The names stay each backend's own (`G16_BLS_METAL_*`, `G16_BLS_CUDA_*`),
//! which bench/aws drives.

use core::marker::PhantomData;

use ark_ff::{BigInteger, One, PrimeField, Zero};
use rayon::prelude::*;
use snarkrs_field::bls12_381::Fr;

/// A planner's overrides, each `None` for the measured default. What a value means, and
/// which values a planner accepts, is the planner's: an override it refuses is the same as
/// none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MsmTuning {
    /// The window.
    pub c: Option<u32>,
    /// Entries of one slice of the accumulation, before the planner halves it for width.
    pub slice_len: Option<usize>,
    /// Threads the accumulation is cut to fill.
    pub seg_threads: Option<usize>,
    /// The reduction's lane target.
    pub reduce_threads: Option<usize>,
    /// Entries of every slice one accumulation dispatch runs, where a planner cuts in time.
    pub cut: Option<usize>,
}

/// A device's Pippenger geometry, as the planner weighs it.
pub trait DeviceShape: Copy + PartialEq + Eq {
    /// Widest window.
    const MAX_WINDOW: u32;
    /// A bucket's share of a window's cost, in mixed additions.
    const BUCKET_WEIGHT: u64;
    /// Entries a thread of the accumulation owns, before small plans trade it for threads.
    const SLICE_LEN: usize;
    /// Accumulation threads a plan aims for at least; below it slices shorten.
    const SEG_TARGET_THREADS: usize;
    /// Reduction threads a plan aims for at least; above it a thread takes more buckets.
    const REDUCE_TARGET_THREADS: usize;
    /// Threads of the reduction's group, whose lanes fold by shuffles.
    const LANE: usize;
    /// Metal's [`Plan::over`] geometry, `None` on a device that plans each accumulation
    /// alone.
    const OVER: Option<Over> = None;

    /// The overrides the environment gives now, under this backend's names.
    fn tuning_from_env() -> MsmTuning;
}

/// What [`Plan::over`] counts with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Over {
    /// The reduction lanes a plan's G1 accumulations together aim for.
    pub reduce_lanes: usize,
    /// The shortest a slice is halved down to.
    pub cut_max: usize,
    /// Threads under which an accumulation's slices halve.
    pub wide: usize,
    /// Entries an accumulation dispatch holds before it is cut in time.
    pub split_budget: usize,
}

/// Dummy rows per window under constant work, after every real bucket: where the zero
/// digits go, so every point puts one entry in every window. A power of two (a thread's
/// row is its index masked), several only to spread the atomics; BN254's `DUMMY_ROWS`.
pub const DUMMY_ROWS: usize = 64;
const _: () = assert!(DUMMY_ROWS.is_power_of_two());
/// Spill slots one thread of `bls_msm_fold_*` takes per level, BN254's `FOLD_LEN`: the
/// longer the group the longer each thread's dependent chain, the shorter the more levels.
pub const FOLD_LEN: usize = 8;
/// The most points, and witness entries, a plan's kernels address: a point's scalar words
/// are at `8 * point` and its entry carries `point << 1`, both in `u32`.
pub const MAX_POINTS: usize = 1 << 29;

/// The shape of one Pippenger: its point set, window and dispatch geometry.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Plan<D: DeviceShape> {
    pub c: u32,
    pub n_windows: usize,
    pub n_buckets: usize,
    pub dense: usize,
    pub n_idx: usize,
    pub slice_len: usize,
    pub slices: usize,
    pub reduce_len: usize,
    pub reduce_groups: usize,
    /// [`DUMMY_ROWS`] on a constant-work plan ([`Self::constant`]), 0 otherwise.
    pub dummy_rows: usize,
    /// What the plan was made with, for what a backend plans from it later.
    pub tuning: MsmTuning,
    shape: PhantomData<D>,
}

/// The geometry alone, as the backends' profile lines have always printed a plan.
impl<D: DeviceShape> core::fmt::Debug for Plan<D> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Plan")
            .field("c", &self.c)
            .field("n_windows", &self.n_windows)
            .field("n_buckets", &self.n_buckets)
            .field("dense", &self.dense)
            .field("n_idx", &self.n_idx)
            .field("slice_len", &self.slice_len)
            .field("slices", &self.slices)
            .field("reduce_len", &self.reduce_len)
            .field("reduce_groups", &self.reduce_groups)
            .field("dummy_rows", &self.dummy_rows)
            .finish()
    }
}

impl<D: DeviceShape> Plan<D> {
    /// `n` dense points under constant work: every scalar planned at 255 bits whatever
    /// its value, a zero digit counted, scattered and accumulated into a dummy row, so
    /// the window, the entry count (`n` a window), every buffer and every dispatch follow
    /// `n` alone. The accumulation is `bls_msm_segmented_constant_*`, the merge the fixed
    /// tree of `bls_msm_fold_*` ([`Self::fold_levels`]) and the reduce
    /// `bls_msm_reduce_constant_*`, all on the complete formulas.
    pub fn constant(n: usize) -> Self {
        Self::constant_with(D::tuning_from_env(), n)
    }

    /// [`Self::constant`] with the overrides a backend read when it was built.
    pub fn constant_with(tuning: MsmTuning, n: usize) -> Self {
        Self {
            dummy_rows: DUMMY_ROWS,
            ..Self::with(tuning, n, 0, 255)
        }
    }

    /// `dense + n_idx` points whose scalars are below `2^bits`, with the overrides the
    /// environment gives now ([`DeviceShape::tuning_from_env`]).
    pub fn new(dense: usize, n_idx: usize, bits: u32) -> Self {
        Self::with(D::tuning_from_env(), dense, n_idx, bits)
    }

    /// [`Self::new`] with the overrides a backend read when it was built. The window
    /// minimises `windows * (m + BUCKET_WEIGHT * 2^(c-1))` over `c`, the window count taken
    /// from `bits + 1`, the signed recoding's carry.
    pub fn with(tuning: MsmTuning, dense: usize, n_idx: usize, bits: u32) -> Self {
        let m = dense + n_idx;
        let need = bits as usize + 1;
        let forced = tuning.c.filter(|c| (2..=D::MAX_WINDOW).contains(c));
        let c = forced.unwrap_or_else(|| {
            (2..=D::MAX_WINDOW)
                .min_by_key(|&c| {
                    let w = need.div_ceil(c as usize) as u64;
                    w * (m as u64 + D::BUCKET_WEIGHT * (1u64 << (c - 1)))
                })
                .expect("a non-empty range")
        });
        let n_windows = need.div_ceil(c as usize);
        let n_buckets = 1usize << (c - 1);
        let mut slice_len = tuning.slice_len.filter(|&l| l > 0).unwrap_or(D::SLICE_LEN);
        let seg_target = tuning.seg_threads.unwrap_or(D::SEG_TARGET_THREADS);
        while slice_len > 8 && n_windows * m.div_ceil(slice_len) < seg_target {
            slice_len /= 2;
        }
        let slices = m.div_ceil(slice_len).max(1);
        let reduce_len = reduce_len(n_windows * n_buckets, Self::reduce_target(tuning));
        let reduce_groups = n_buckets.div_ceil(D::LANE * reduce_len);
        Self {
            c,
            n_windows,
            n_buckets,
            dense,
            n_idx,
            slice_len,
            slices,
            reduce_len,
            reduce_groups,
            dummy_rows: 0,
            tuning,
            shape: PhantomData,
        }
    }

    fn reduce_target(tuning: MsmTuning) -> usize {
        tuning.reduce_threads.unwrap_or(D::REDUCE_TARGET_THREADS)
    }

    /// The plan as `accs` accumulations in G1 run it at once, on a device with
    /// [`DeviceShape::OVER`]: slices halve, down to [`Over::cut_max`], while an
    /// accumulation that is cut in time would be under [`Over::wide`] threads, and the
    /// reduction's lanes are counted over all of them ([`Over::reduce_lanes`]). Constant
    /// work keeps its slices and lanes, and so does an accumulation in G2 that shares the
    /// plan ([`Self::reduce_len_alone`]). The plan as it is on any other device.
    pub fn over(mut self, accs: usize) -> Self {
        let Some(o) = D::OVER else {
            return self;
        };
        if self.dummy_rows > 0 {
            return self;
        }
        if self.tuning.reduce_threads.is_none() {
            self.reduce_len = reduce_len(accs * self.n_windows * self.n_buckets, o.reduce_lanes);
            self.reduce_groups = self.n_buckets.div_ceil(D::LANE * self.reduce_len);
        }
        let m = self.n_points();
        while self.slice_len > o.cut_max
            && accs * self.n_windows * self.slices < o.wide
            && accs * self.n_windows * self.slices * self.slice_len > o.split_budget
        {
            self.slice_len /= 2;
            self.slices = m.div_ceil(self.slice_len).max(1);
        }
        self
    }

    /// Buckets a lane of the reduction takes in an accumulation planned alone, which
    /// [`Self::over`] leaves for a G2 accumulation sharing the plan.
    pub fn reduce_len_alone(&self) -> usize {
        reduce_len(
            self.n_windows * self.n_buckets,
            Self::reduce_target(self.tuning),
        )
    }

    pub fn n_points(&self) -> usize {
        self.dense + self.n_idx
    }

    /// Whether the kernels would compute an index past `u32`: window `w` owns the entries
    /// from `w * n_points`, so the last window's run to `n_windows * n_points`, and a dense
    /// point past [`MAX_POINTS`] has its scalar's words past it. The refusal, if any.
    pub fn index_fault(&self) -> Option<String> {
        let np = self.n_points();
        match self.n_windows.checked_mul(np) {
            Some(e) if e <= u32::MAX as usize && np <= MAX_POINTS => None,
            _ => Some(format!(
                "{} windows of {np} points are past what the kernels index in u32",
                self.n_windows
            )),
        }
    }

    /// Real bucket rows.
    pub fn rows(&self) -> usize {
        self.n_windows * self.n_buckets
    }

    /// Bucket rows an accumulation owns: the real ones, then the dummy ones.
    pub fn stride(&self) -> usize {
        self.n_windows * (self.n_buckets + self.dummy_rows)
    }

    /// Spill slots a slice writes: its head run's, and under constant work its last run's
    /// too, since there the fold rather than the accumulation finishes a bucket.
    pub fn spill_per_slice(&self) -> usize {
        if self.dummy_rows > 0 {
            2
        } else {
            1
        }
    }

    /// The constant-work fold's levels, `(slots per window in, groups per window)`, the
    /// last spanning each window in one group; empty on any other plan.
    pub fn fold_levels(&self) -> Vec<(usize, usize)> {
        if self.dummy_rows == 0 {
            return Vec::new();
        }
        let mut levels = Vec::new();
        let mut m = 2 * self.slices;
        loop {
            let groups = m.div_ceil(FOLD_LEN);
            levels.push((m, groups));
            if groups == 1 {
                return levels;
            }
            m = 2 * groups;
        }
    }
}

/// Buckets a lane of a reduction over `rows` bucket rows takes: the least power of two, 64
/// at most, that leaves under twice `target` lanes.
pub fn reduce_len(rows: usize, target: usize) -> usize {
    let mut len = 1;
    while len < 64 && rows / (2 * len) >= target {
        len *= 2;
    }
    len
}

/// What one pass over a witness found: the entries that are neither 0 nor 1 (general) and
/// the ones, by index, which a witness MSM runs over instead of every entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Classes {
    pub general: usize,
    pub ones: usize,
    /// How many of `general` / `ones` are public (index `<= n_public`): the private ones are
    /// the lists' suffixes.
    pub general_public: usize,
    pub ones_public: usize,
    /// The widest scalar among the general ones, all and private.
    pub bits: u32,
    pub bits_private: u32,
}

/// Witness entries a task of [`classify`] packs and classifies.
pub const CLASSIFY_CHUNK: usize = 1 << 12;

/// `witness` packed into `std_out` by `pack_std`, and into `mont_out` by `pack_mont` when
/// there is one, in one parallel pass a [`CLASSIFY_CHUNK`] a task; then each task's general
/// and ones indices handed to `emit` in witness order and zeroed, since which entries are 0
/// or 1 is the witness's. Both outputs must be as long as the witness.
pub fn classify<S: Send, M: Send>(
    witness: &[Fr],
    n_public: usize,
    std_out: &mut [S],
    mont_out: Option<&mut [M]>,
    pack_std: impl Fn(&Fr) -> S + Sync,
    pack_mont: impl Fn(&[Fr], &mut [M]) + Sync,
    mut emit: impl FnMut(&[u32], &[u32]),
) -> Classes {
    assert_eq!(std_out.len(), witness.len(), "packed witness length");
    let chunks = witness.len().div_ceil(CLASSIFY_CHUNK);
    let mont: Vec<Option<&mut [M]>> = match mont_out {
        Some(m) => {
            assert_eq!(m.len(), witness.len(), "packed witness length");
            m.chunks_mut(CLASSIFY_CHUNK).map(Some).collect()
        }
        None => (0..chunks).map(|_| None).collect(),
    };
    // Per chunk: (general, ones, widest, widest private) after packing it.
    let parts: Vec<(Vec<u32>, Vec<u32>, u32, u32)> = witness
        .par_chunks(CLASSIFY_CHUNK)
        .zip(std_out.par_chunks_mut(CLASSIFY_CHUNK))
        .zip(mont.into_par_iter())
        .enumerate()
        .map(|(ci, ((w, s), m))| {
            if let Some(m) = m {
                pack_mont(w, m);
            }
            let (mut g, mut o) = (Vec::new(), Vec::new());
            let (mut bits, mut bits_priv) = (0, 0);
            for (j, (x, d)) in w.iter().zip(s.iter_mut()).enumerate() {
                let i = ci * CLASSIFY_CHUNK + j;
                *d = pack_std(x);
                if x.is_zero() {
                    continue;
                }
                if x.is_one() {
                    o.push(i as u32);
                    continue;
                }
                g.push(i as u32);
                let b = x.into_bigint().num_bits();
                bits = bits.max(b);
                if i > n_public {
                    bits_priv = bits_priv.max(b);
                }
            }
            (g, o, bits, bits_priv)
        })
        .collect();
    let mut c = Classes::default();
    for (mut g, mut o, bits, bits_priv) in parts {
        emit(&g, &o);
        c.general += g.len();
        c.ones += o.len();
        c.general_public += g.iter().filter(|&&i| i as usize <= n_public).count();
        c.ones_public += o.iter().filter(|&&i| i as usize <= n_public).count();
        c.bits = c.bits.max(bits);
        c.bits_private = c.bits_private.max(bits_priv);
        g.fill(0);
        o.fill(0);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every entry lands in exactly the list its value says, in order across tasks, the
    /// public counts and widths follow the indices, and both packings cover the witness.
    #[test]
    fn classify_sorts_every_entry_across_chunks() {
        let n = 3 * CLASSIFY_CHUNK + 17;
        let n_public = CLASSIFY_CHUNK + 5;
        let w: Vec<Fr> = (0..n)
            .map(|i| match i % 5 {
                0 => Fr::from(0u64),
                1 => Fr::from(1u64),
                2 => Fr::from(1u64 << 40),
                _ => Fr::from(i as u64 + 2),
            })
            .collect();
        let mut std = vec![Fr::from(0u64); n];
        let mut mont = vec![Fr::from(0u64); n];
        let (mut gen, mut ones) = (Vec::new(), Vec::new());
        let c = classify(
            &w,
            n_public,
            &mut std,
            Some(&mut mont[..]),
            |x| *x,
            |src, dst| dst.copy_from_slice(src),
            |g, o| {
                gen.extend_from_slice(g);
                ones.extend_from_slice(o);
            },
        );
        assert_eq!(
            (std.as_slice(), mont.as_slice()),
            (w.as_slice(), w.as_slice())
        );
        let want_gen: Vec<u32> = (0..n as u32).filter(|i| i % 5 > 1).collect();
        let want_ones: Vec<u32> = (0..n as u32).filter(|i| i % 5 == 1).collect();
        assert_eq!((&gen, &ones), (&want_gen, &want_ones));
        assert_eq!((c.general, c.ones), (gen.len(), ones.len()));
        let public = |v: &[u32]| v.iter().filter(|&&i| i as usize <= n_public).count();
        assert_eq!(
            (c.general_public, c.ones_public),
            (public(&gen), public(&ones))
        );
        assert_eq!(c.bits, 41);
        let mut none = vec![Fr::from(0u64); n];
        let d = classify::<_, Fr>(&w, n_public, &mut none, None, |x| *x, |_, _| {}, |_, _| {});
        assert_eq!(d, c);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Shape;

    impl DeviceShape for Shape {
        const MAX_WINDOW: u32 = 16;
        const BUCKET_WEIGHT: u64 = 3;
        const SLICE_LEN: usize = 64;
        const SEG_TARGET_THREADS: usize = 8192;
        const REDUCE_TARGET_THREADS: usize = 4096;
        const LANE: usize = 32;

        fn tuning_from_env() -> MsmTuning {
            MsmTuning::default()
        }
    }

    /// A plan prints its geometry alone, in the spelling the backends' profile lines had
    /// before the planner was shared.
    #[test]
    fn a_plan_prints_its_geometry_alone() {
        let p = Plan::<Shape>::with(MsmTuning::default(), 23_994, 0, 255);
        assert_eq!(
            format!("{p:?}"),
            "Plan { c: 11, n_windows: 24, n_buckets: 1024, dense: 23994, n_idx: 0, \
             slice_len: 64, slices: 375, reduce_len: 4, reduce_groups: 8, dummy_rows: 0 }"
        );
    }
}
