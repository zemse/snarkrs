//! Number-theoretic transforms over `Fr`, and the coset machinery for Jordi's trick.
//!
//! The prover needs `6 * NTT_n` per proof: three iNTTs to take the A/B/C evaluations on
//! the domain into coefficient form, three forward NTTs to re-evaluate them on a disjoint
//! coset. The coset shift between them is a pure elementwise map and is exposed
//! separately so a backend can fuse it into an NTT epilogue.
//!
//! `Fr` here is BN254's. BLS12-381's coset transform is [`bls12_381`].

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, RwLock};

use rayon::prelude::*;
use snarkrs_field::raw::RawFr;
use snarkrs_field::{powers, Domain, Field, Fr};

/// BLS12-381's coset transform, on the BLS raw layer in `snarkrs_field::bls12_381`.
pub mod bls12_381;
#[cfg(target_arch = "x86_64")]
mod ifma;

/// The caches of the AVX-512 IFMA butterflies, present only where they run.
#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct Ifma {
    /// Lane-form twiddle tables keyed like [`TwiddleCache`]: `(m, w_m)`.
    tables: RwLock<HashMap<(usize, Fr), Arc<ifma::Table>>>,
    /// The fused block's per-pass tables, keyed by the block's root.
    blocks: RwLock<HashMap<Fr, Arc<ifma::BlockTables>>>,
    /// [`CpuNtt::coset_table`] times 16, the twiddle form, keyed the same way.
    #[allow(clippy::type_complexity)]
    cosets: RwLock<HashMap<(usize, Fr), Arc<Vec<Fr>>>>,
}

/// A cache lookup that builds outside the write lock, the pattern every table here uses:
/// two threads can race on a cold entry, whoever inserts first wins and the loser drops
/// its copy.
fn cached<K: Hash + Eq, T>(
    map: &RwLock<HashMap<K, Arc<T>>>,
    key: K,
    build: impl FnOnce() -> T,
) -> Arc<T> {
    if let Some(hit) = map.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Arc::clone(hit);
    }
    let built = Arc::new(build());
    let mut guard = map.write().unwrap_or_else(|e| e.into_inner());
    Arc::clone(guard.entry(key).or_insert(built))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Direction {
    Forward,
    Inverse,
}

/// Below this length the serial path wins. A transform is `log n` sequential passes and
/// every one pays a full rayon fork/join, so the overhead scales with `log n` while the
/// work only starts to dominate at `n log n`.
///
/// This was first set to 2^13 from a sweep taken while a `snarkjs powersoftau prepare
/// phase2` was using 900% CPU, which inflated the parallel path's apparent cost by up to
/// 6x. Re-measured on a quiet 12-core M2 Max (forward transform, release): the parallel
/// path is 1.44x faster than serial at 2^12, 1.20x at 2^11, and break-even at 2^10. The
/// old constant left a visible discontinuity in the sweep, where 2^13 completed twice the
/// work of 2^12 in less wall time because only one of them took the parallel path.
///
/// Benchmark numbers taken under load are worse than no numbers, because they look like
/// measurements. Public so the probes that sweep across this boundary can label their
/// rows from the constant rather than from a literal that drifts the next time it moves.
pub const PARALLEL_THRESHOLD: usize = 1 << 10;

/// Rayon tasks per pass, as a multiple of the thread count. Slight oversubscription lets
/// work stealing even out threads that lose time to cache misses; going much higher just
/// buys fork/join overhead.
const TASKS_PER_THREAD: usize = 4;

/// Never hand a task fewer butterflies than this. This is what keeps the early passes
/// (where a "block" is two elements) from degenerating into one rayon task per butterfly.
const MIN_BUTTERFLIES_PER_TASK: usize = 64;

/// Elements per fused-pass block: all passes whose butterflies stay inside a block of
/// this size run back to back on it while it sits in cache, so `log2(CACHE_BLOCK)` of a
/// transform's passes cost one trip through memory rather than one each. 2^11 is 64 KB
/// of `Fr`, half a performance core's 128 KB L1d. Swept against 2^10 and 2^12 on the
/// csp artifacts (warm median of 25, ntt_ms at 2^16 / 2^17): 11.58/23.09, 11.87/22.92,
/// 11.78/23.40. All three tie within run-to-run noise, so the middle one stays: it fits
/// L1d with room for the twiddle lines and leaves 32 blocks at 2^16 for a 12-thread pool.
const CACHE_BLOCK: usize = 1 << 11;

/// Twiddle tables are keyed by `(size, root)`, so [`CpuNtt::stride_twiddles`] names a
/// smaller transform's table by the root it samples. Only forward tables are cached: the
/// inverse passes read them mirrored, see [`tw`].
type TwiddleCache = RwLock<HashMap<(usize, Fr), Arc<Vec<Fr>>>>;

/// `[shift^bitrev(p) / n]` as two factors: position `p = h * block + l` takes
/// `lo[l] * hi[h]`, `block = min(n, CACHE_BLOCK)`. Reversing `p`'s bits puts `l`'s on top
/// and `h`'s below, so `lo[l] = (shift^(n / block))^bitrev(l) / n` and
/// `hi[h] = shift^bitrev(h)`. The whole table was `n` entries, 64 MiB at 2^21, resident
/// for the prover's life; these are `block + n / block`, for one more multiply an element.
struct CosetTable {
    lo: Vec<Fr>,
    hi: Vec<Fr>,
}

impl CosetTable {
    fn new(domain: &Domain, shift: Fr) -> Self {
        let n = domain.size();
        let block = n.min(CACHE_BLOCK);
        let mut lo = powers(shift.pow([(n / block) as u64]), block);
        lo.iter_mut().for_each(|x| *x *= domain.size_inv());
        bit_reverse_permute(&mut lo, block.trailing_zeros());
        let mut hi = powers(shift, n / block);
        bit_reverse_permute(&mut hi, (n / block).trailing_zeros());
        CosetTable { lo, hi }
    }

    /// `x *= lo[l] * hi[h]` over block `h`. `hi[h]` is one for every block of a domain no
    /// larger than one, and for block 0 of any.
    #[inline]
    fn scale(&self, block: &mut [Fr], h: usize) {
        let c = self.hi[h];
        if c == Fr::ONE {
            for (x, s) in block.iter_mut().zip(&self.lo) {
                mul_assign(x, s);
            }
            return;
        }
        let c = raw(&c);
        for (x, s) in block.iter_mut().zip(&self.lo) {
            *x = raw(x).mul(raw(s)).mul(c).to_fr();
        }
    }

    /// `x *= lo[l]` over a block, for one whose `hi[h]` [`block_dif_scaled`] has carried.
    #[inline]
    fn scale_lo(&self, block: &mut [Fr]) {
        for (x, s) in block.iter_mut().zip(&self.lo) {
            mul_assign(x, s);
        }
    }
}

/// Multi-threaded CPU NTT, and the only slice-shaped transform in the workspace. The GPU
/// backends do not offer one, because round-tripping every transform across the boundary
/// would defeat the point: each implements `snarkrs_groth16::PreparedCircuit::compute_h`
/// directly and keeps the three vectors device-resident across all six transforms.
pub struct CpuNtt {
    pub threads: usize,
    /// `Domain::twiddles()` rebuilds the whole table on every call, and the prover runs
    /// six transforms per proof over the same table. The cache has to live here:
    /// [`Self::ntt`] receives a `&Domain`, not a prepared table.
    twiddles: TwiddleCache,
    /// Tables for [`Self::coset_scale_bitrev`], keyed by size and shift.
    #[allow(clippy::type_complexity)]
    coset_tables: RwLock<HashMap<(usize, Fr), Arc<CosetTable>>>,
    /// `Some` where the IFMA butterflies run, see `ifma`.
    #[cfg(target_arch = "x86_64")]
    ifma: Option<Ifma>,
}

impl CpuNtt {
    pub fn new() -> Self {
        Self {
            // The global rayon pool is what `par_chunks_mut` actually runs on, so sizing
            // tasks against any other number would be a lie.
            threads: rayon::current_num_threads().max(1),
            twiddles: RwLock::new(HashMap::new()),
            coset_tables: RwLock::new(HashMap::new()),
            #[cfg(target_arch = "x86_64")]
            ifma: ifma::available().then(Ifma::default),
        }
    }

    /// [`Self::new`] on the portable butterflies only, whatever the machine has.
    #[cfg(test)]
    pub(crate) fn scalar() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            ifma: None,
            ..Self::new()
        }
    }

    /// Whether this instance runs the AVX-512 IFMA butterflies.
    pub fn uses_ifma(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.ifma.is_some()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// The lane-form twiddle table of the transform `stride` times smaller than `n`.
    #[cfg(target_arch = "x86_64")]
    fn ifma_table(x: &Ifma, twiddles: &[Fr], n: usize, stride: usize) -> Arc<ifma::Table> {
        cached(&x.tables, (n / stride, twiddles[stride]), || {
            ifma::Table::new(twiddles.iter().step_by(stride).copied())
        })
    }

    #[cfg(target_arch = "x86_64")]
    fn ifma_blocks(x: &Ifma, local: &[Fr]) -> Arc<ifma::BlockTables> {
        cached(&x.blocks, local[1], || {
            ifma::BlockTables::new(local, CACHE_BLOCK)
        })
    }

    /// Every lane-form table a size-`n` transform reads, built now so that concurrent
    /// transforms do not race to build them. Mirrors the pass loops of
    /// [`Self::dit_outer_passes`] and [`Self::dif_outer_passes`].
    #[cfg(target_arch = "x86_64")]
    fn ifma_prepare(&self, x: &Ifma, twiddles: &[Fr], n: usize) {
        if n <= CACHE_BLOCK {
            return;
        }
        Self::ifma_blocks(x, &self.block_twiddles(twiddles, n));
        let mut half = CACHE_BLOCK;
        while half * 4 <= n {
            Self::ifma_table(x, twiddles, n, n / (4 * half));
            half <<= 2;
        }
        if half < n {
            Self::ifma_table(x, twiddles, n, n / (2 * half));
        }
        let floor = CACHE_BLOCK / 2;
        let mut half = n / 2;
        while half > 2 * floor {
            Self::ifma_table(x, twiddles, n, n / (2 * half));
            half >>= 2;
        }
        if half > floor {
            Self::ifma_table(x, twiddles, n, n / (2 * half));
        }
    }

    fn tasks(&self) -> usize {
        self.threads.max(1) * TASKS_PER_THREAD
    }

    /// Cached `[w^0, ..., w^(n/2)]`, one longer than `Domain::twiddles()` so that [`tw`]
    /// can mirror it for the inverse. Returns an `Arc` so the table is neither copied nor
    /// held under the lock while the transform runs.
    fn twiddles(&self, domain: &Domain) -> Arc<Vec<Fr>> {
        let key = (domain.size(), domain.group_gen());

        // A poisoned lock here would mean a panic inside a HashMap lookup, which cannot
        // leave the map torn, so recovering beats poisoning every later proof.
        if let Some(hit) = self
            .twiddles
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Arc::clone(hit);
        }

        let built = Arc::new(powers(domain.group_gen(), domain.size() / 2 + 1));
        // Built outside the write lock, so two threads can race on a cold cache. Whoever
        // inserts first wins and the loser drops its copy; both tables hold equal values.
        let mut guard = self.twiddles.write().unwrap_or_else(|e| e.into_inner());
        Arc::clone(guard.entry(key).or_insert(built))
    }

    /// Pack the fused block's strided reads into a 32 KB table.
    /// The sampled root shares the ordinary CACHE_BLOCK-sized cache entry.
    fn block_twiddles(&self, twiddles: &[Fr], n: usize) -> Arc<Vec<Fr>> {
        self.stride_twiddles(twiddles, n, n / CACHE_BLOCK)
    }

    /// `twiddles[i * stride]` packed, which is the table of the transform `stride` times
    /// smaller, its `w^(n/2)` included, and is cached under its key. A pass reading the
    /// full table at a stride puts every twiddle on a cache line of its own, and at a
    /// power-of-two stride of kilobytes on a few of L1's sets: at 2^21 the two outer passes
    /// next to the fused block, stride 8 KB, took 1.5x the others' time.
    fn stride_twiddles(&self, twiddles: &[Fr], n: usize, stride: usize) -> Arc<Vec<Fr>> {
        let key = (n / stride, twiddles[stride]);
        if let Some(hit) = self
            .twiddles
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Arc::clone(hit);
        }
        let built = Arc::new(twiddles.iter().step_by(stride).copied().collect());
        let mut guard = self.twiddles.write().unwrap_or_else(|e| e.into_inner());
        Arc::clone(guard.entry(key).or_insert(built))
    }

    /// The transform, with the serial/parallel choice left to the caller so tests can
    /// drive both paths over one input.
    fn transform(&self, domain: &Domain, a: &mut [Fr], dir: Direction, parallel: bool) {
        check_domain(domain, a.len());
        let n = a.len();
        // Size 1 has an empty twiddle table and `size_inv == 1`, so both directions are
        // the identity.
        if n <= 1 {
            return;
        }

        let twiddles = self.twiddles(domain);
        bit_reverse_permute(a, domain.log_size());
        match dir {
            Direction::Forward => self.dit_passes::<false>(a, &twiddles, parallel),
            Direction::Inverse => self.dit_passes::<true>(a, &twiddles, parallel),
        }

        if dir == Direction::Inverse {
            // The Domain hands out `1/n` but never applies it; the iNTT owns that.
            let scale = domain.size_inv();
            if parallel {
                let chunk = chunk_len(n, self.tasks());
                a.par_chunks_mut(chunk)
                    .for_each(|part| part.iter_mut().for_each(|x| *x *= scale));
            } else {
                a.iter_mut().for_each(|x| *x *= scale);
            }
        }
    }

    /// Decimation in time: bit-reversed input, natural output, half-size doubling per
    /// pass. `INV` reads the forward table mirrored and so runs the inverse.
    fn dit_passes<const INV: bool>(&self, a: &mut [Fr], twiddles: &[Fr], parallel: bool) {
        let n = a.len();
        let mut half = 1usize;
        if parallel && n > CACHE_BLOCK {
            // Every pass with `2 * half <= CACHE_BLOCK` moves data only within one
            // aligned CACHE_BLOCK-sized block, so all of them run back to back per
            // block: one fork/join and one trip through memory instead of one of each
            // per pass. The twiddle indexing is unchanged because a butterfly's table
            // index depends on its offset within its 2*half block, not on where the
            // block sits in the array.
            let local = self.block_twiddles(twiddles, n);
            #[cfg(target_arch = "x86_64")]
            if let Some(x) = &self.ifma {
                let bt = Self::ifma_blocks(x, &local);
                a.par_chunks_mut(CACHE_BLOCK).for_each(|block| {
                    ifma::with_scratch(CACHE_BLOCK / 8, |s| {
                        // SAFETY: `ifma` is only `Some` where the kernels run, and every
                        // chunk is a whole CACHE_BLOCK because `n` is a larger power of two.
                        unsafe { ifma::block_dit::<INV>(block, s, &bt) }
                    })
                });
                self.dit_outer_passes::<INV>(a, twiddles, CACHE_BLOCK);
                return;
            }
            a.par_chunks_mut(CACHE_BLOCK).for_each(|block| {
                block_dit::<INV>(block, &local);
            });
            self.dit_outer_passes::<INV>(a, twiddles, CACHE_BLOCK);
            return;
        }
        while half < n {
            // Butterfly `j` of a block needs `root^(j * n / 2half)`, and the table holds
            // `root^i` in natural order, so a pass is a strided read into it.
            let stride = n / (2 * half);
            if parallel {
                parallel_pass::<false, INV>(a, half, twiddles, stride, self.tasks());
            } else {
                serial_pass::<false, INV>(a, half, twiddles, stride);
            }
            half <<= 1;
        }
    }

    /// The DIT passes above the fused block, radix-4: consecutive passes at `half` and
    /// `2 * half` run as one trip through the vector, so what the block fusion did for
    /// the small-half passes this does for the large-stride ones, halving their number.
    /// One radix-2 pass mops up when the remaining count is odd.
    fn dit_outer_passes<const INV: bool>(&self, a: &mut [Fr], twiddles: &[Fr], mut half: usize) {
        let n = a.len();
        #[cfg(target_arch = "x86_64")]
        if let Some(x) = &self.ifma {
            while half * 4 <= n {
                let s2 = n / (4 * half);
                let tab = Self::ifma_table(x, twiddles, n, s2);
                v_quad_pass_dit::<INV>(a, half, &tab, twiddles, s2, self.tasks());
                half <<= 2;
            }
            if half < n {
                let stride = n / (2 * half);
                let tab = Self::ifma_table(x, twiddles, n, stride);
                v_parallel_pass::<false, INV>(a, half, &tab, twiddles, stride, self.tasks());
            }
            return;
        }
        while half * 4 <= n {
            let tw = self.stride_twiddles(twiddles, n, n / (4 * half));
            parallel_quad_pass_dit::<INV>(a, half, &tw, self.tasks());
            half <<= 2;
        }
        if half < n {
            parallel_pass::<false, INV>(a, half, twiddles, n / (2 * half), self.tasks());
        }
    }

    /// The mirror for DIF: passes at `half` and `half / 2` pair up, walking down until
    /// only the fused-block passes below `floor` remain.
    fn dif_outer_passes<const INV: bool>(&self, a: &mut [Fr], twiddles: &[Fr], floor: usize) {
        let n = a.len();
        let mut half = n / 2;
        #[cfg(target_arch = "x86_64")]
        if let Some(x) = &self.ifma {
            while half > 2 * floor {
                let s1 = n / (2 * half);
                let tab = Self::ifma_table(x, twiddles, n, s1);
                v_quad_pass_dif::<INV>(a, half, &tab, twiddles, s1, self.tasks());
                half >>= 2;
            }
            if half > floor {
                let stride = n / (2 * half);
                let tab = Self::ifma_table(x, twiddles, n, stride);
                v_parallel_pass::<true, INV>(a, half, &tab, twiddles, stride, self.tasks());
            }
            return;
        }
        while half > 2 * floor {
            let tw = self.stride_twiddles(twiddles, n, n / (2 * half));
            parallel_quad_pass_dif::<INV>(a, half, &tw, self.tasks());
            half >>= 2;
        }
        if half > floor {
            parallel_pass::<true, INV>(a, half, twiddles, n / (2 * half), self.tasks());
        }
    }

    /// Decimation in frequency: natural input, bit-reversed output, half-size halving
    /// per pass. Same twiddle tables, same per-pass indexing, opposite pass order, and
    /// the mirror image of the fusion above: here it is the *final* passes that stay
    /// inside one block.
    fn dif_passes<const INV: bool>(&self, a: &mut [Fr], twiddles: &[Fr], parallel: bool) {
        let n = a.len();
        if parallel && n > CACHE_BLOCK {
            self.dif_outer_passes::<INV>(a, twiddles, CACHE_BLOCK / 2);
            let local = self.block_twiddles(twiddles, n);
            #[cfg(target_arch = "x86_64")]
            if let Some(x) = &self.ifma {
                let bt = Self::ifma_blocks(x, &local);
                a.par_chunks_mut(CACHE_BLOCK).for_each(|block| {
                    // SAFETY: as in `dit_passes`.
                    ifma::with_scratch(CACHE_BLOCK / 8, |s| unsafe {
                        ifma::block_dif::<INV>(block, s, &bt)
                    })
                });
                return;
            }
            a.par_chunks_mut(CACHE_BLOCK).for_each(|block| {
                block_dif::<INV>(block, &local);
            });
            return;
        }
        let mut half = n / 2;
        while half >= 1 {
            let stride = n / (2 * half);
            if parallel {
                parallel_pass::<true, INV>(a, half, twiddles, stride, self.tasks());
            } else {
                serial_pass::<true, INV>(a, half, twiddles, stride);
            }
            half >>= 1;
        }
    }

    /// In-place radix-2 NTT. `a.len()` must equal `domain.size()`.
    pub fn ntt(&self, domain: &Domain, a: &mut [Fr], dir: Direction) {
        self.transform(domain, a, dir, a.len() >= PARALLEL_THRESHOLD);
    }

    /// Inverse transform, natural input to *bit-reversed* output, and deliberately
    /// without the `1/n` scale: [`Self::coset_scale_bitrev`] folds it into its table, so
    /// applying it here as well would scale twice.
    ///
    /// The point of the bit-reversed order is [`Self::ntt_from_bitrev`]: a decimation-
    /// in-frequency inverse feeding a decimation-in-time forward cancels both
    /// permutations, which for the prover's iNTT -> coset shift -> NTT chain removes six
    /// serial passes per proof. Measured before the change, the permutation was 12.5% of
    /// a transform's wall clock at 2^16, and it was the only serial loop inside an
    /// otherwise parallel stage.
    pub fn intt_to_bitrev(&self, domain: &Domain, a: &mut [Fr]) {
        check_domain(domain, a.len());
        if a.len() <= 1 {
            return;
        }
        let twiddles = self.twiddles(domain);
        self.dif_passes::<true>(a, &twiddles, a.len() >= PARALLEL_THRESHOLD);
    }

    /// Forward transform, *bit-reversed* input to natural output. The other half of the
    /// [`Self::intt_to_bitrev`] pairing.
    pub fn ntt_from_bitrev(&self, domain: &Domain, a: &mut [Fr]) {
        check_domain(domain, a.len());
        if a.len() <= 1 {
            return;
        }
        let twiddles = self.twiddles(domain);
        self.dit_passes::<false>(a, &twiddles, a.len() >= PARALLEL_THRESHOLD);
    }

    /// `a[p] *= shift^bitrev(p) / n` for a vector in bit-reversed coefficient order: the
    /// coset shift *and* the iNTT's deferred scale in two multiplies per element. The
    /// power ladder cannot run in bit-reversed order, so the [`CosetTable`] factors are
    /// built in natural order, permuted once, and cached; `shift` is fixed per circuit.
    pub fn coset_scale_bitrev(&self, domain: &Domain, a: &mut [Fr], shift: Fr) {
        check_domain(domain, a.len());
        self.scale_by(&self.coset_table(domain, shift), a);
    }

    /// `a[p] *= table[p]`, the body of [`Self::coset_scale_bitrev`].
    fn scale_by(&self, table: &CosetTable, a: &mut [Fr]) {
        let block = table.lo.len();
        if a.len() < PARALLEL_THRESHOLD {
            for (h, part) in a.chunks_mut(block).enumerate() {
                table.scale(part, h);
            }
            return;
        }
        a.par_chunks_mut(block)
            .enumerate()
            .for_each(|(h, part)| table.scale(part, h));
    }

    /// Builds the domain-sized tables [`Self::intt_coset_ntt`] reads: [`Self::coset_plan`],
    /// dropped. The cache lets concurrent callers race on a cold entry, which costs nothing
    /// in correctness and a lot in memory: the prover runs three pipelines at once, so a
    /// cold proof built every table three times, and on anon-aadhaar (2^21) the two losing
    /// copies of each were 256 MiB that malloc then kept resident. Call it before fanning
    /// out; on a warm cache it is lookups only.
    pub fn prepare_intt_coset_ntt(&self, domain: &Domain, shift: Fr) {
        self.coset_plan(domain, shift);
    }

    /// The tables of stages 1-3 for one domain and shift, looked up or built once, from
    /// the caches here: a [`CosetPlan`] runs [`Self::intt_coset_ntt`] on every vector of
    /// that size with no further lookup, as BLS12-381's [`bls12_381::CosetNtt`] does.
    pub fn coset_plan<'a>(&'a self, domain: &'a Domain, shift: Fr) -> CosetPlan<'a> {
        let n = domain.size();
        let fused = !unfused(n);
        #[cfg(target_arch = "x86_64")]
        if let Some(x) = &self.ifma {
            if fused {
                let ((twiddles, bt), c16) = rayon::join(
                    || {
                        let twiddles = self.twiddles(domain);
                        self.ifma_prepare(x, &twiddles, n);
                        let bt = Self::ifma_blocks(x, &self.block_twiddles(&twiddles, n));
                        (twiddles, bt)
                    },
                    || self.ifma_coset(x, domain, shift),
                );
                return CosetPlan {
                    ntt: self,
                    domain,
                    twiddles,
                    tables: Tables::Ifma { c16, bt },
                };
            }
        }
        let (twiddles, table) =
            rayon::join(|| self.twiddles(domain), || self.coset_table(domain, shift));
        let local = if fused {
            self.block_twiddles(&twiddles, n)
        } else {
            Arc::default()
        };
        CosetPlan {
            ntt: self,
            domain,
            twiddles,
            tables: Tables::Scalar { table, local },
        }
    }

    /// [`Self::coset_table`] times 16, the form the IFMA multiply takes a factor in.
    #[cfg(target_arch = "x86_64")]
    fn ifma_coset(&self, x: &Ifma, domain: &Domain, shift: Fr) -> Arc<Vec<Fr>> {
        cached(&x.cosets, (domain.size(), shift), || {
            self.build_coset(domain, shift, Fr::from(16u64))
        })
    }

    /// Stages 1-3 for one vector: iNTT, coset shift with the deferred `1/n`, forward
    /// NTT, natural order in and out. Equal to the bit to [`Self::intt_to_bitrev`] then
    /// [`Self::coset_scale_bitrev`] then [`Self::ntt_from_bitrev`], and the reason it
    /// exists is what those three would each pay for separately: the final DIF passes,
    /// the table multiply and the initial DIT passes all move data only within one
    /// aligned CACHE_BLOCK, so here the entire middle runs per block in a single
    /// dispatch and the hand-off costs one trip through memory instead of three.
    pub fn intt_coset_ntt(&self, domain: &Domain, a: &mut [Fr], shift: Fr) {
        check_domain(domain, a.len());
        self.coset_plan(domain, shift).intt_coset_ntt(a);
    }

    /// Cached [`CosetTable`] for [`Self::coset_scale_bitrev`], built and raced exactly like
    /// [`Self::twiddles`].
    fn coset_table(&self, domain: &Domain, shift: Fr) -> Arc<CosetTable> {
        cached(&self.coset_tables, (domain.size(), shift), || {
            CosetTable::new(domain, shift)
        })
    }

    /// `[scale * shift^bitrev(p) / n]`, whole: the IFMA kernel's fused block reads one
    /// factor an element.
    #[cfg(target_arch = "x86_64")]
    fn build_coset(&self, domain: &Domain, shift: Fr, scale: Fr) -> Vec<Fr> {
        let n = domain.size();
        let mut table = vec![Fr::ONE; n];
        let chunk = chunk_len(n, self.tasks());
        table
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(c, part)| {
                // The same per-chunk ladder re-entry as `distribute`, seeded with `1/n` so
                // the scale costs nothing extra.
                let mut acc = scale * domain.size_inv() * shift.pow([(c * chunk) as u64]);
                for x in part.iter_mut() {
                    *x = acc;
                    acc *= shift;
                }
            });
        bit_reverse_permute(&mut table, domain.log_size());
        table
    }

    /// In-place `a[i] *= shift^i`.
    pub fn distribute_powers(&self, a: &mut [Fr], shift: Fr) {
        self.distribute(a, shift, a.len() >= PARALLEL_THRESHOLD);
    }

    /// `a[i] *= shift^i`, with the path choice exposed for the same reason as
    /// [`Self::transform`].
    fn distribute(&self, a: &mut [Fr], shift: Fr, parallel: bool) {
        if !parallel {
            let mut acc = Fr::ONE;
            for x in a.iter_mut() {
                *x *= acc;
                acc *= shift;
            }
            return;
        }

        let chunk = chunk_len(a.len(), self.tasks());
        a.par_chunks_mut(chunk).enumerate().for_each(|(c, part)| {
            // The running product is a serial dependency chain, so each chunk re-enters
            // it at its own `shift^(chunk_start)`: one square-and-multiply ladder per
            // chunk instead of one per element, and no chain crossing a chunk boundary.
            let mut acc = shift.pow([(c * chunk) as u64]);
            for x in part.iter_mut() {
                *x *= acc;
                acc *= shift;
            }
        });
    }
}

impl Default for CpuNtt {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether stages 1-3 at size `n` run as three sweeps rather than the fused block path.
fn unfused(n: usize) -> bool {
    n <= CACHE_BLOCK || n < PARALLEL_THRESHOLD
}

/// The tables a [`CosetPlan`] holds: the IFMA kernel's factors and block tables, or the
/// portable path's coset table and block twiddles (empty below the fused size).
enum Tables {
    #[cfg(target_arch = "x86_64")]
    Ifma {
        c16: Arc<Vec<Fr>>,
        bt: Arc<ifma::BlockTables>,
    },
    Scalar {
        table: Arc<CosetTable>,
        local: Arc<Vec<Fr>>,
    },
}

/// Stages 1-3 for one domain and shift, from [`CpuNtt::coset_plan`]: the twiddles and the
/// coset tables in hand, so each vector's [`CosetPlan::intt_coset_ntt`] is the transform
/// alone.
pub struct CosetPlan<'a> {
    ntt: &'a CpuNtt,
    domain: &'a Domain,
    twiddles: Arc<Vec<Fr>>,
    tables: Tables,
}

impl CosetPlan<'_> {
    /// The domain size this plan transforms.
    pub fn size(&self) -> usize {
        self.domain.size()
    }

    /// [`CpuNtt::intt_coset_ntt`] on this plan's domain and shift.
    pub fn intt_coset_ntt(&self, a: &mut [Fr]) {
        let (ntt, domain) = (self.ntt, self.domain);
        check_domain(domain, a.len());
        let n = a.len();
        if unfused(n) {
            // Below the block size the three stages are one cache-resident sweep each
            // anyway, so the composition is the fused path.
            let table = match &self.tables {
                Tables::Scalar { table, .. } => table,
                #[cfg(target_arch = "x86_64")]
                Tables::Ifma { .. } => unreachable!("an IFMA plan below the fused size"),
            };
            let parallel = n >= PARALLEL_THRESHOLD;
            if n > 1 {
                ntt.dif_passes::<true>(a, &self.twiddles, parallel);
            }
            ntt.scale_by(table, a);
            if n > 1 {
                ntt.dit_passes::<false>(a, &self.twiddles, parallel);
            }
            return;
        }
        let twiddles = &self.twiddles;
        match &self.tables {
            #[cfg(target_arch = "x86_64")]
            Tables::Ifma { c16, bt } => {
                ntt.dif_outer_passes::<true>(a, twiddles, CACHE_BLOCK / 2);
                a.par_chunks_mut(CACHE_BLOCK)
                    .zip(c16.par_chunks(CACHE_BLOCK))
                    .for_each(|(block, tab)| {
                        // SAFETY: as in `dit_passes`; the table has one entry per element.
                        ifma::with_scratch(CACHE_BLOCK / 8, |s| unsafe {
                            ifma::block_fused(block, tab, s, bt)
                        })
                    });
                ntt.dit_outer_passes::<false>(a, twiddles, CACHE_BLOCK);
            }
            Tables::Scalar { table, local } => {
                ntt.dif_outer_passes::<true>(a, twiddles, CACHE_BLOCK / 2);
                a.par_chunks_mut(CACHE_BLOCK)
                    .enumerate()
                    .for_each(|(h, block)| {
                        if h == 0 {
                            block_dif::<true>(block, local);
                        } else {
                            block_dif_scaled(block, local, raw(&table.hi[h]));
                        }
                        table.scale_lo(block);
                        block_dit::<false>(block, local);
                    });
                ntt.dit_outer_passes::<false>(a, twiddles, CACHE_BLOCK);
            }
        }
    }
}

/// `Domain::new` guarantees the radix-2 layout; only the input length is the caller's.
fn check_domain(domain: &Domain, len: usize) {
    assert_eq!(
        len,
        domain.size(),
        "ntt input length must equal the domain size"
    );
}

/// Elements per rayon task, floored so a task always carries real work.
fn chunk_len(n: usize, tasks: usize) -> usize {
    n.div_ceil(tasks.max(1))
        .max(MIN_BUTTERFLIES_PER_TASK)
        .min(n.max(1))
}

/// Butterflies per task when a pass has fewer blocks than tasks, so the only parallelism
/// left is inside a block and the strip itself has to be split.
fn strip_chunk(strip: usize, blocks: usize, tasks: usize) -> usize {
    strip
        .div_ceil(tasks.div_ceil(blocks))
        .max(MIN_BUTTERFLIES_PER_TASK)
        .min(strip)
}

/// Moves element `i` to `bit_reverse(i)`, which is what turns the recursive even/odd split
/// of decimation in time into a flat in-place loop.
pub fn bit_reverse_permute(a: &mut [Fr], log_n: u32) {
    let n = a.len();
    // The loop bound comes from the slice and the shift from `log_n`, so a caller that
    // reaches here without `check_domain` having related the two gets a permutation on
    // the wrong width: in bounds, no panic, silently the wrong table.
    debug_assert_eq!(
        n,
        1usize << log_n,
        "bit reversal width must match the slice length"
    );
    if n <= 2 {
        return;
    }
    let shift = usize::BITS - log_n;
    for i in 0..n {
        let j = i.reverse_bits() >> shift;
        // Swap each pair once, otherwise every element lands back where it started.
        if i < j {
            a.swap(i, j);
        }
    }
}

/// One run of butterflies. `j0` is the index of `lo[0]` within its block, which is nonzero
/// only when a block has been split across tasks. `DIF` selects the decimation: `false`
/// multiplies by the twiddle on the way in (time), `true` on the way out (frequency).
/// A const generic so the branch is compiled away rather than sitting in the hot loop.
#[inline]
fn butterflies<const DIF: bool, const INV: bool>(
    lo: &mut [Fr],
    hi: &mut [Fr],
    twiddles: &[Fr],
    stride: usize,
    j0: usize,
) {
    for (k, (x, y)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
        let (a, b) = (raw(x), raw(y));
        let w = tw::<INV>(twiddles, (j0 + k) * stride);
        if DIF {
            *x = a.add(b).to_fr();
            *y = sub::<INV>(a, b).mul(w).to_fr();
        } else {
            let (s, d) = add_sub::<INV>(a, b.mul(w));
            *x = s.to_fr();
            *y = d.to_fr();
        }
    }
}

/// Twiddle `i` of a table `[w^0, ..., w^(n/2)]`, or under `INV` the inverse one negated:
/// for `0 <= i <= n/2`, `w^-i = w^(n-i) = -w^(n/2-i)`, so the inverse transform reads the
/// forward table mirrored and needs none of its own. Every twiddle multiplies a value
/// that is then added to and subtracted from another, or a difference, so the kernels
/// take the sign through [`add_sub`] and [`sub`] by swapping operands, at no cost.
#[inline(always)]
fn tw<const INV: bool>(twiddles: &[Fr], i: usize) -> RawFr {
    raw(&twiddles[if INV { twiddles.len() - 1 - i } else { i }])
}

/// `(a + t, a - t)` for a `t` multiplied by a [`tw`] twiddle.
#[inline(always)]
fn add_sub<const INV: bool>(a: RawFr, t: RawFr) -> (RawFr, RawFr) {
    if INV {
        (a.sub(t), a.add(t))
    } else {
        (a.add(t), a.sub(t))
    }
}

/// `a - b` for a difference about to be multiplied by a [`tw`] twiddle.
#[inline(always)]
fn sub<const INV: bool>(a: RawFr, b: RawFr) -> RawFr {
    if INV {
        b.sub(a)
    } else {
        a.sub(b)
    }
}

/// The butterflies' arithmetic runs on [`RawFr`], whose add and sub reduce with a select
/// rather than ark-ff's compare-and-branch: in a butterfly that branch is a coin flip.
/// Same limbs either side, so the conversion is a copy.
#[inline(always)]
fn raw(x: &Fr) -> RawFr {
    RawFr::from_fr(x)
}

/// `*x *= s` on [`RawFr`]: the same Montgomery product, without ark-ff's final branch.
#[inline(always)]
fn mul_assign(x: &mut Fr, s: &Fr) {
    *x = raw(x).mul(raw(s)).to_fr();
}

/// Two consecutive DIT passes, `half` and `2 * half`, over one run of quads. The quad at
/// `j` is `(x0, x1, x2, x3) = (a[j], a[j+half], a[j+2half], a[j+3half])` within a
/// `4 * half` block; the first pass pairs (x0,x1) and (x2,x3), the second (x0,x2) and
/// (x1,x3). Same four multiplies the two passes would spend, half their loads and
/// stores. `s2` is the second pass's stride `n / (4 * half)`; the first pass's is twice
/// that.
#[inline]
fn quad_dit<const INV: bool>(
    strips: [&mut [Fr]; 4],
    twiddles: &[Fr],
    s2: usize,
    half: usize,
    j0: usize,
) {
    let [x0, x1, x2, x3] = strips;
    for k in 0..x0.len() {
        let j = j0 + k;
        let w1 = tw::<INV>(twiddles, 2 * j * s2);
        let (y0, y1, y2, y3) = (raw(&x0[k]), raw(&x1[k]), raw(&x2[k]), raw(&x3[k]));
        let (a0, a1) = add_sub::<INV>(y0, y1.mul(w1));
        let (a2, a3) = add_sub::<INV>(y2, y3.mul(w1));
        let (s, d) = add_sub::<INV>(a0, a2.mul(tw::<INV>(twiddles, j * s2)));
        x0[k] = s.to_fr();
        x2[k] = d.to_fr();
        let (s, d) = add_sub::<INV>(a1, a3.mul(tw::<INV>(twiddles, (j + half) * s2)));
        x1[k] = s.to_fr();
        x3[k] = d.to_fr();
    }
}

/// The DIF mirror: passes `half` then `half / 2` over quads
/// `(y0, y1, y2, y3) = (a[j], a[j+half/2], a[j+half], a[j+3half/2])` within a
/// `2 * half` block. `s1` is the first pass's stride `n / (2 * half)`; the second's is
/// twice that, and `hh` is `half / 2`.
#[inline]
fn quad_dif<const INV: bool>(
    strips: [&mut [Fr]; 4],
    twiddles: &[Fr],
    s1: usize,
    hh: usize,
    j0: usize,
) {
    let [y0, y1, y2, y3] = strips;
    for k in 0..y0.len() {
        let j = j0 + k;
        let (z0, z1, z2, z3) = (raw(&y0[k]), raw(&y1[k]), raw(&y2[k]), raw(&y3[k]));
        let a0 = z0.add(z2);
        let a2 = sub::<INV>(z0, z2).mul(tw::<INV>(twiddles, j * s1));
        let a1 = z1.add(z3);
        let a3 = sub::<INV>(z1, z3).mul(tw::<INV>(twiddles, (j + hh) * s1));
        let w2 = tw::<INV>(twiddles, 2 * j * s1);
        y0[k] = a0.add(a1).to_fr();
        y1[k] = sub::<INV>(a0, a1).mul(w2).to_fr();
        y2[k] = a2.add(a3).to_fr();
        y3[k] = sub::<INV>(a2, a3).mul(w2).to_fr();
    }
}

/// Every DIT pass inside one CACHE_BLOCK-sized block, `local` its table from
/// [`CpuNtt::block_twiddles`]: the first three as [`dit_head`], the rest radix 2.
fn block_dit<const INV: bool>(block: &mut [Fr], local: &[Fr]) {
    dit_head::<INV>(block, local, CACHE_BLOCK / 8);
    let mut h = 8usize;
    while h < CACHE_BLOCK {
        serial_pass::<false, INV>(block, h, local, CACHE_BLOCK / (2 * h));
        h <<= 1;
    }
}

/// [`block_dit`]'s mirror: the radix-2 DIF passes down to `half = 8`, then [`dif_tail`].
fn block_dif<const INV: bool>(block: &mut [Fr], local: &[Fr]) {
    let mut h = CACHE_BLOCK / 2;
    while h >= 8 {
        serial_pass::<true, INV>(block, h, local, CACHE_BLOCK / (2 * h));
        h >>= 1;
    }
    dif_tail::<INV>(block, local, CACHE_BLOCK / 8);
}

/// The inverse [`block_dif`] with every element times `c`, the block's own coset factor,
/// which rides the multiplies the passes spend anyway. A pass multiplies the upper half of
/// each of its blocks by a twiddle, so the pass at `half = 8` takes its eight twiddles
/// times `c` and leaves the upper run of every sixteen scaled; the lower run's
/// [`dif_tail_run`] takes its three twiddles times `c` and multiplies the five values that
/// meet none. 5 multiplies a sixteen where a pass over the block spends 16.
fn block_dif_scaled(block: &mut [Fr], local: &[Fr], c: RawFr) {
    let mut h = CACHE_BLOCK / 2;
    while h >= 16 {
        serial_pass::<true, true>(block, h, local, CACHE_BLOCK / (2 * h));
        h >>= 1;
    }
    let s8 = CACHE_BLOCK / 8;
    let wide: [RawFr; 8] = std::array::from_fn(|j| tw::<true>(local, j * (s8 / 2)).mul(c));
    let w = [1, 2, 3].map(|j| tw::<true>(local, j * s8));
    let scaled = w.map(|x| x.mul(c));
    for run in block.as_chunks_mut::<16>().0 {
        let (lo, hi) = run.as_mut_slice().split_at_mut(8);
        for ((x, y), w) in lo.iter_mut().zip(hi.iter_mut()).zip(&wide) {
            let (a, b) = (raw(x), raw(y));
            *x = a.add(b).to_fr();
            *y = sub::<true>(a, b).mul(*w).to_fr();
        }
        dif_tail_run::<true>(lo, scaled, w[1], Some(c));
        dif_tail_run::<true>(hi, w, w[1], None);
    }
}

/// The DIT passes at `half` 1, 2 and 4 over every aligned run of eight, as one radix-8
/// kernel. Their twiddles are the eighth roots `w^j = twiddles[j * s8]`, `w^0 = 1`, so of
/// the twelve multiplies the three passes spend on a run, seven are by one and are
/// skipped; the passes' short inner loops, one, two and four butterflies a block, go too.
#[inline]
fn dit_head<const INV: bool>(a: &mut [Fr], twiddles: &[Fr], s8: usize) {
    let (w1, w2, w3) = (
        tw::<INV>(twiddles, s8),
        tw::<INV>(twiddles, 2 * s8),
        tw::<INV>(twiddles, 3 * s8),
    );
    for c in a.as_chunks_mut::<8>().0 {
        let x: [RawFr; 8] = std::array::from_fn(|i| raw(&c[i]));
        let (a0, a1) = (x[0].add(x[1]), x[0].sub(x[1]));
        let (a2, a3) = (x[2].add(x[3]), x[2].sub(x[3]));
        let (a4, a5) = (x[4].add(x[5]), x[4].sub(x[5]));
        let (a6, a7) = (x[6].add(x[7]), x[6].sub(x[7]));
        let (b0, b2) = (a0.add(a2), a0.sub(a2));
        let (b1, b3) = add_sub::<INV>(a1, a3.mul(w2));
        let (b4, b6) = (a4.add(a6), a4.sub(a6));
        let (b5, b7) = add_sub::<INV>(a5, a7.mul(w2));
        c[0] = b0.add(b4).to_fr();
        c[4] = b0.sub(b4).to_fr();
        let (s, d) = add_sub::<INV>(b1, b5.mul(w1));
        c[1] = s.to_fr();
        c[5] = d.to_fr();
        let (s, d) = add_sub::<INV>(b2, b6.mul(w2));
        c[2] = s.to_fr();
        c[6] = d.to_fr();
        let (s, d) = add_sub::<INV>(b3, b7.mul(w3));
        c[3] = s.to_fr();
        c[7] = d.to_fr();
    }
}

/// The DIF passes at `half` 4, 2 and 1, the mirror of [`dit_head`].
#[inline]
fn dif_tail<const INV: bool>(a: &mut [Fr], twiddles: &[Fr], s8: usize) {
    let w = [1, 2, 3].map(|j| tw::<INV>(twiddles, j * s8));
    for c in a.as_chunks_mut::<8>().0 {
        dif_tail_run::<INV>(c, w, w[1], None);
    }
}

/// [`dif_tail`] over one run of eight, `w` the first pass's twiddles and `w2` the second's.
/// With `w` times a factor and the factor as `k`, the run comes out times the factor.
#[inline(always)]
fn dif_tail_run<const INV: bool>(run: &mut [Fr], w: [RawFr; 3], w2: RawFr, k: Option<RawFr>) {
    let c: &mut [Fr; 8] = run.try_into().expect("a run of eight");
    let x: [RawFr; 8] = std::array::from_fn(|i| raw(&c[i]));
    let (mut u0, mut u4) = (x[0].add(x[4]), x[0].sub(x[4]));
    let (mut u1, u5) = (x[1].add(x[5]), sub::<INV>(x[1], x[5]).mul(w[0]));
    let (mut u2, u6) = (x[2].add(x[6]), sub::<INV>(x[2], x[6]).mul(w[1]));
    let (mut u3, u7) = (x[3].add(x[7]), sub::<INV>(x[3], x[7]).mul(w[2]));
    if let Some(k) = k {
        (u0, u1, u2, u3, u4) = (u0.mul(k), u1.mul(k), u2.mul(k), u3.mul(k), u4.mul(k));
    }
    let (v0, v2) = (u0.add(u2), u0.sub(u2));
    let (v1, v3) = (u1.add(u3), sub::<INV>(u1, u3).mul(w2));
    let (v4, v6) = (u4.add(u6), u4.sub(u6));
    let (v5, v7) = (u5.add(u7), sub::<INV>(u5, u7).mul(w2));
    c[0] = v0.add(v1).to_fr();
    c[1] = v0.sub(v1).to_fr();
    c[2] = v2.add(v3).to_fr();
    c[3] = v2.sub(v3).to_fr();
    c[4] = v4.add(v5).to_fr();
    c[5] = v4.sub(v5).to_fr();
    c[6] = v6.add(v7).to_fr();
    c[7] = v6.sub(v7).to_fr();
}

fn serial_pass<const DIF: bool, const INV: bool>(
    a: &mut [Fr],
    half: usize,
    twiddles: &[Fr],
    stride: usize,
) {
    for block in a.chunks_mut(2 * half) {
        let (lo, hi) = block.split_at_mut(half);
        butterflies::<DIF, INV>(lo, hi, twiddles, stride, 0);
    }
}

/// The passes themselves are sequential (pass `k+1` reads what pass `k` wrote), but every
/// butterfly inside a pass is independent, so the parallelism goes here.
fn parallel_pass<const DIF: bool, const INV: bool>(
    a: &mut [Fr],
    half: usize,
    twiddles: &[Fr],
    stride: usize,
    tasks: usize,
) {
    let block_len = 2 * half;
    let blocks = a.len() / block_len;

    if blocks >= tasks {
        // Early passes: many small blocks. Group whole blocks per task so rayon never
        // splits down to a single butterfly.
        let per_task = blocks
            .div_ceil(tasks)
            .max(MIN_BUTTERFLIES_PER_TASK.div_ceil(half));
        a.par_chunks_mut(per_task * block_len)
            .for_each(|group| serial_pass::<DIF, INV>(group, half, twiddles, stride));
    } else {
        // Late passes: few blocks, and the last one covers the whole array.
        let chunk = strip_chunk(half, blocks, tasks);
        a.par_chunks_mut(block_len).for_each(|block| {
            let (lo, hi) = block.split_at_mut(half);
            lo.par_chunks_mut(chunk)
                .zip(hi.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(c, (l, h))| butterflies::<DIF, INV>(l, h, twiddles, stride, c * chunk));
        });
    }
}

/// Splits one `4 * half`-sized quad block into its four strips.
fn quad_strips(block: &mut [Fr], half: usize) -> [&mut [Fr]; 4] {
    let (lo, hi) = block.split_at_mut(2 * half);
    let (x0, x1) = lo.split_at_mut(half);
    let (x2, x3) = hi.split_at_mut(half);
    [x0, x1, x2, x3]
}

/// [`parallel_pass`] for a fused DIT pass pair. Only the outer passes come here, so a
/// block is at least `4 * CACHE_BLOCK` elements and needs no grouping; the split branch
/// mirrors the radix-2 one for the late passes where blocks are fewer than tasks.
/// `twiddles` is packed for the pair ([`CpuNtt::stride_twiddles`]), so its stride is one.
fn parallel_quad_pass_dit<const INV: bool>(
    a: &mut [Fr],
    half: usize,
    twiddles: &[Fr],
    tasks: usize,
) {
    let n = a.len();
    let s2 = 1;
    let block_len = 4 * half;
    let blocks = n / block_len;
    if blocks >= tasks {
        a.par_chunks_mut(block_len).for_each(|block| {
            quad_dit::<INV>(quad_strips(block, half), twiddles, s2, half, 0);
        });
    } else {
        let chunk = strip_chunk(half, blocks, tasks);
        a.par_chunks_mut(block_len).for_each(|block| {
            let [x0, x1, x2, x3] = quad_strips(block, half);
            x0.par_chunks_mut(chunk)
                .zip(x1.par_chunks_mut(chunk))
                .zip(x2.par_chunks_mut(chunk))
                .zip(x3.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(c, (((p0, p1), p2), p3))| {
                    quad_dit::<INV>([p0, p1, p2, p3], twiddles, s2, half, c * chunk)
                });
        });
    }
}

/// The DIF twin: blocks are `2 * half` and the strips are `half / 2` long.
fn parallel_quad_pass_dif<const INV: bool>(
    a: &mut [Fr],
    half: usize,
    twiddles: &[Fr],
    tasks: usize,
) {
    let n = a.len();
    let s1 = 1;
    let hh = half / 2;
    let block_len = 2 * half;
    let blocks = n / block_len;
    if blocks >= tasks {
        a.par_chunks_mut(block_len).for_each(|block| {
            quad_dif::<INV>(quad_strips(block, hh), twiddles, s1, hh, 0);
        });
    } else {
        let chunk = strip_chunk(hh, blocks, tasks);
        a.par_chunks_mut(block_len).for_each(|block| {
            let [y0, y1, y2, y3] = quad_strips(block, hh);
            y0.par_chunks_mut(chunk)
                .zip(y1.par_chunks_mut(chunk))
                .zip(y2.par_chunks_mut(chunk))
                .zip(y3.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(c, (((p0, p1), p2), p3))| {
                    quad_dif::<INV>([p0, p1, p2, p3], twiddles, s1, hh, c * chunk)
                });
        });
    }
}

/// [`butterflies`] through the IFMA kernel, the scalar one finishing any odd tail.
#[cfg(target_arch = "x86_64")]
fn v_butterflies<const DIF: bool, const INV: bool>(
    lo: &mut [Fr],
    hi: &mut [Fr],
    tab: &ifma::Table,
    twiddles: &[Fr],
    stride: usize,
    j0: usize,
) {
    // SAFETY: only reached through `CpuNtt::ifma`, which is `Some` where the kernels run;
    // `j0 + lo.len()` is at most the pass's `half`, the table's `m / 2`.
    let done = unsafe { ifma::butterflies::<DIF, INV>(lo, hi, tab, j0) };
    if done < lo.len() {
        butterflies::<DIF, INV>(
            &mut lo[done..],
            &mut hi[done..],
            twiddles,
            stride,
            j0 + done,
        );
    }
}

/// [`parallel_pass`] on [`v_butterflies`]. Outer passes only, so `half >= 8`.
#[cfg(target_arch = "x86_64")]
fn v_parallel_pass<const DIF: bool, const INV: bool>(
    a: &mut [Fr],
    half: usize,
    tab: &ifma::Table,
    twiddles: &[Fr],
    stride: usize,
    tasks: usize,
) {
    let block_len = 2 * half;
    let blocks = a.len() / block_len;
    if blocks >= tasks {
        a.par_chunks_mut(block_len).for_each(|block| {
            let (lo, hi) = block.split_at_mut(half);
            v_butterflies::<DIF, INV>(lo, hi, tab, twiddles, stride, 0);
        });
    } else {
        let chunk = strip_chunk(half, blocks, tasks);
        a.par_chunks_mut(block_len).for_each(|block| {
            let (lo, hi) = block.split_at_mut(half);
            lo.par_chunks_mut(chunk)
                .zip(hi.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(c, (l, h))| {
                    v_butterflies::<DIF, INV>(l, h, tab, twiddles, stride, c * chunk)
                });
        });
    }
}

/// [`quad_dit`] through the IFMA kernel. `s2` is the pass pair's stride into the full
/// `twiddles`, for the scalar tail.
#[cfg(target_arch = "x86_64")]
fn v_quad_dit<const INV: bool>(
    strips: [&mut [Fr]; 4],
    tab: &ifma::Table,
    twiddles: &[Fr],
    s2: usize,
    half: usize,
    j0: usize,
) {
    let [x0, x1, x2, x3] = strips;
    // SAFETY: as in `v_butterflies`.
    let done =
        unsafe { ifma::quad_dit::<INV>([&mut *x0, &mut *x1, &mut *x2, &mut *x3], tab, half, j0) };
    if done < x0.len() {
        quad_dit::<INV>(
            [
                &mut x0[done..],
                &mut x1[done..],
                &mut x2[done..],
                &mut x3[done..],
            ],
            twiddles,
            s2,
            half,
            j0 + done,
        );
    }
}

/// [`quad_dif`] through the IFMA kernel, the scalar tail as in [`v_quad_dit`].
#[cfg(target_arch = "x86_64")]
fn v_quad_dif<const INV: bool>(
    strips: [&mut [Fr]; 4],
    tab: &ifma::Table,
    twiddles: &[Fr],
    s1: usize,
    hh: usize,
    j0: usize,
) {
    let [y0, y1, y2, y3] = strips;
    // SAFETY: as in `v_butterflies`.
    let done =
        unsafe { ifma::quad_dif::<INV>([&mut *y0, &mut *y1, &mut *y2, &mut *y3], tab, hh, j0) };
    if done < y0.len() {
        quad_dif::<INV>(
            [
                &mut y0[done..],
                &mut y1[done..],
                &mut y2[done..],
                &mut y3[done..],
            ],
            twiddles,
            s1,
            hh,
            j0 + done,
        );
    }
}

/// [`parallel_quad_pass_dit`] on [`v_quad_dit`].
#[cfg(target_arch = "x86_64")]
fn v_quad_pass_dit<const INV: bool>(
    a: &mut [Fr],
    half: usize,
    tab: &ifma::Table,
    twiddles: &[Fr],
    s2: usize,
    tasks: usize,
) {
    let n = a.len();
    let block_len = 4 * half;
    let blocks = n / block_len;
    if blocks >= tasks {
        a.par_chunks_mut(block_len).for_each(|block| {
            v_quad_dit::<INV>(quad_strips(block, half), tab, twiddles, s2, half, 0);
        });
    } else {
        let chunk = strip_chunk(half, blocks, tasks);
        a.par_chunks_mut(block_len).for_each(|block| {
            let [x0, x1, x2, x3] = quad_strips(block, half);
            x0.par_chunks_mut(chunk)
                .zip(x1.par_chunks_mut(chunk))
                .zip(x2.par_chunks_mut(chunk))
                .zip(x3.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(c, (((p0, p1), p2), p3))| {
                    v_quad_dit::<INV>([p0, p1, p2, p3], tab, twiddles, s2, half, c * chunk)
                });
        });
    }
}

/// [`parallel_quad_pass_dif`] on [`v_quad_dif`].
#[cfg(target_arch = "x86_64")]
fn v_quad_pass_dif<const INV: bool>(
    a: &mut [Fr],
    half: usize,
    tab: &ifma::Table,
    twiddles: &[Fr],
    s1: usize,
    tasks: usize,
) {
    let n = a.len();
    let hh = half / 2;
    let block_len = 2 * half;
    let blocks = n / block_len;
    if blocks >= tasks {
        a.par_chunks_mut(block_len).for_each(|block| {
            v_quad_dif::<INV>(quad_strips(block, hh), tab, twiddles, s1, hh, 0);
        });
    } else {
        let chunk = strip_chunk(hh, blocks, tasks);
        a.par_chunks_mut(block_len).for_each(|block| {
            let [y0, y1, y2, y3] = quad_strips(block, hh);
            y0.par_chunks_mut(chunk)
                .zip(y1.par_chunks_mut(chunk))
                .zip(y2.par_chunks_mut(chunk))
                .zip(y3.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(c, (((p0, p1), p2), p3))| {
                    v_quad_dif::<INV>([p0, p1, p2, p3], tab, twiddles, s1, hh, c * chunk)
                });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Neither is re-exported through the names the library half of this file uses:
    // `ZERO` lives on AdditiveGroup and `GENERATOR` on FftField.
    use ark_ff::AdditiveGroup;
    use snarkrs_field::{Bn254, FftField};

    /// Deterministic pseudo-random field elements. A xorshift keeps the tests
    /// reproducible without pulling in an RNG crate just for this.
    fn sample(n: usize, seed: u64) -> Vec<Fr> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                Fr::from(s)
            })
            .collect()
    }

    fn domain(n: usize) -> Domain {
        Domain::<Bn254>::new(n).unwrap()
    }

    /// O(n^2) reference: `X[k] = sum_j x[j] * root^(j*k)`.
    fn naive_dft(x: &[Fr], root: Fr) -> Vec<Fr> {
        let n = x.len();
        (0..n)
            .map(|k| {
                let mut acc = Fr::ZERO;
                for (j, &xj) in x.iter().enumerate() {
                    acc += xj * root.pow([((j * k) % n) as u64]);
                }
                acc
            })
            .collect()
    }

    /// `[root^(j*k)]_k`: the transform of the impulse `e_j`, and the only reference that
    /// is O(n) rather than O(n^2). Built as one running product so it shares no indexing
    /// with the transform under test.
    fn impulse_transform(root: Fr, j: usize, n: usize) -> Vec<Fr> {
        let step = root.pow([j as u64]);
        let mut acc = Fr::ONE;
        (0..n)
            .map(|_| {
                let v = acc;
                acc *= step;
                v
            })
            .collect()
    }

    fn naive_cyclic_convolution(a: &[Fr], b: &[Fr]) -> Vec<Fr> {
        let n = a.len();
        let mut out = vec![Fr::ZERO; n];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                out[(i + j) % n] += ai * bj;
            }
        }
        out
    }

    #[test]
    fn round_trips_for_every_size_up_to_2_12() {
        // The threshold falls inside this range, so `ntt` takes both of its path choices
        // here. Each path is also driven directly, because `ntt` alone would leave the
        // serial one covering nothing but the bottom of the loop.
        const { assert!(2 < PARALLEL_THRESHOLD && PARALLEL_THRESHOLD <= 1usize << 12) };
        let ntt = CpuNtt::new();
        for log in 1..=12u32 {
            let n = 1usize << log;
            let d = domain(n);
            let original = sample(n, 0xC0FFEE + log as u64);
            for parallel in [false, true] {
                let mut a = original.clone();
                ntt.transform(&d, &mut a, Direction::Forward, parallel);
                assert_ne!(a, original, "forward was a no-op at n = {n}, {parallel}");
                ntt.transform(&d, &mut a, Direction::Inverse, parallel);
                assert_eq!(a, original, "round trip failed at n = {n}, {parallel}");
            }
            let mut a = original.clone();
            ntt.ntt(&d, &mut a, Direction::Forward);
            ntt.ntt(&d, &mut a, Direction::Inverse);
            assert_eq!(a, original, "round trip through `ntt` failed at n = {n}");
        }
    }

    #[test]
    fn round_trips_through_the_parallel_path() {
        // 2^13 is the smallest size whose outer passes go through the radix-4 quad pair,
        // and 2^14 adds the radix-2 pass that mops up an odd count after it. The loop
        // above stops one size short of both.
        let ntt = CpuNtt::new();
        for log in [13u32, 14] {
            let n = 1usize << log;
            let d = domain(n);
            let original = sample(n, 0xBEEF + log as u64);
            let mut a = original.clone();
            ntt.ntt(&d, &mut a, Direction::Forward);
            ntt.ntt(&d, &mut a, Direction::Inverse);
            assert_eq!(a, original, "round trip failed at n = {n}");
        }
    }

    #[test]
    fn size_one_domain_is_the_identity() {
        let ntt = CpuNtt::new();
        let d = domain(1);
        let original = sample(1, 7);
        for dir in [Direction::Forward, Direction::Inverse] {
            let mut a = original.clone();
            ntt.ntt(&d, &mut a, dir);
            assert_eq!(a, original, "{dir:?} on a single point should do nothing");
        }
    }

    #[test]
    fn matches_the_naive_dft() {
        let ntt = CpuNtt::new();
        for log in [0u32, 1, 2, 3, 4] {
            let n = 1usize << log;
            let d = domain(n);
            let x = sample(n, 0xABCD + log as u64);

            let mut fwd = x.clone();
            ntt.ntt(&d, &mut fwd, Direction::Forward);
            assert_eq!(fwd, naive_dft(&x, d.group_gen()), "forward, n = {n}");

            // The iNTT is the same sum over the inverse root, scaled by 1/n.
            let mut inv = x.clone();
            ntt.ntt(&d, &mut inv, Direction::Inverse);
            let want: Vec<Fr> = naive_dft(&x, d.group_gen_inv())
                .into_iter()
                .map(|v| v * d.size_inv())
                .collect();
            assert_eq!(inv, want, "inverse, n = {n}");
        }
    }

    #[test]
    fn matches_the_impulse_dft_above_the_fused_block() {
        // `naive_dft` is O(n^2), so `matches_the_naive_dft` stops at n = 16 and no
        // reference written independently of this file reached CACHE_BLOCK, which is
        // where the fused per-block passes and the radix-4 kernels start running at all.
        // The impulse makes the reference O(n), so the sizes the prover actually uses
        // become affordable to predict.
        let ntt = CpuNtt::new();
        for log in [12u32, 13, 14, 15, 16] {
            let n = 1usize << log;
            let d = domain(n);
            // An odd index around n/3, so `j * k` cycles through the whole table and a
            // wrong permutation or a mis-strided twiddle cannot land back on itself.
            let j = (n / 3) | 1;
            let mut x = vec![Fr::ZERO; n];
            x[j] = Fr::ONE;

            let mut fwd = x.clone();
            ntt.ntt(&d, &mut fwd, Direction::Forward);
            assert_eq!(
                fwd,
                impulse_transform(d.group_gen(), j, n),
                "forward, n = {n}"
            );

            let mut inv = x.clone();
            ntt.ntt(&d, &mut inv, Direction::Inverse);
            let want: Vec<Fr> = impulse_transform(d.group_gen_inv(), j, n)
                .into_iter()
                .map(|v| v * d.size_inv())
                .collect();
            assert_eq!(inv, want, "inverse, n = {n}");

            // The DIF kernels are reached only through `intt_to_bitrev`, which defers
            // the 1/n, so its output is the unscaled inverse table permuted.
            let mut bitrev = x;
            ntt.intt_to_bitrev(&d, &mut bitrev);
            let mut want = impulse_transform(d.group_gen_inv(), j, n);
            bit_reverse_permute(&mut want, d.log_size());
            assert_eq!(bitrev, want, "intt_to_bitrev, n = {n}");
        }
    }

    #[test]
    fn pointwise_product_is_cyclic_convolution() {
        let ntt = CpuNtt::new();
        for log in [3u32, 6, 10] {
            let n = 1usize << log;
            let d = domain(n);
            let a = sample(n, 11 + log as u64);
            let b = sample(n, 99 + log as u64);

            let mut fa = a.clone();
            let mut fb = b.clone();
            ntt.ntt(&d, &mut fa, Direction::Forward);
            ntt.ntt(&d, &mut fb, Direction::Forward);
            let mut prod: Vec<Fr> = fa.iter().zip(fb.iter()).map(|(x, y)| *x * y).collect();
            ntt.ntt(&d, &mut prod, Direction::Inverse);

            assert_eq!(prod, naive_cyclic_convolution(&a, &b), "n = {n}");
        }
    }

    #[test]
    fn distribute_powers_matches_a_sequential_loop() {
        let ntt = CpuNtt::new();
        let shift = Fr::from(5u64);
        // Sizes below and above PARALLEL_THRESHOLD, so both paths of the public entry
        // point are covered.
        for n in [1usize, 2, 64, 4096, 16384] {
            let original = sample(n, 0x5EED + n as u64);

            let mut want = original.clone();
            let mut acc = Fr::ONE;
            for x in want.iter_mut() {
                *x *= acc;
                acc *= shift;
            }

            let mut got = original.clone();
            ntt.distribute_powers(&mut got, shift);
            assert_eq!(got, want, "n = {n}");
        }
    }

    #[test]
    fn distribute_powers_agrees_across_paths() {
        let ntt = CpuNtt::new();
        // The real caller shifts by the coset generator, so use that one here.
        let shift = Fr::GENERATOR;
        for n in [64usize, 1024, 4096] {
            let original = sample(n, 0xD15EA5E + n as u64);
            let mut serial = original.clone();
            let mut parallel = original.clone();
            ntt.distribute(&mut serial, shift, false);
            ntt.distribute(&mut parallel, shift, true);
            assert_eq!(serial, parallel, "n = {n}");
        }
    }

    #[test]
    fn serial_and_parallel_transforms_agree() {
        let ntt = CpuNtt::new();
        // Spans both branches of `parallel_pass`: late passes with fewer blocks than
        // tasks, and early passes with far more.
        for log in [4u32, 8, 11, 13] {
            let n = 1usize << log;
            let d = domain(n);
            let x = sample(n, 0xFACE + log as u64);
            for dir in [Direction::Forward, Direction::Inverse] {
                let mut serial = x.clone();
                let mut parallel = x.clone();
                ntt.transform(&d, &mut serial, dir, false);
                ntt.transform(&d, &mut parallel, dir, true);
                assert_eq!(serial, parallel, "{dir:?} disagreed at n = {n}");
            }
        }
    }

    #[test]
    fn bitrev_pipeline_matches_the_natural_order_stages() {
        // The prover's stages 1-3 for one vector, both ways. Field arithmetic is exact,
        // so the two must agree to the bit, not approximately. Sizes straddle
        // PARALLEL_THRESHOLD so both path choices inside each method are covered.
        let ntt = CpuNtt::new();
        for log in 0..=20u32 {
            let n = 1usize << log;
            let d = domain(n);
            // The shift the real caller uses: the 2n-th root whose square is the
            // domain's own generator.
            let shift = domain(2 * n).group_gen();
            let x = sample(n, 0xC05E7 + log as u64);

            let mut want = x.clone();
            // The serial radix-2 path shares neither the fused blocks nor the outer
            // radix-4 kernels. Comparing two fused paths could hide a paired error.
            ntt.transform(&d, &mut want, Direction::Inverse, false);
            ntt.distribute(&mut want, shift, false);
            ntt.transform(&d, &mut want, Direction::Forward, false);

            let mut got = x.clone();
            ntt.intt_to_bitrev(&d, &mut got);
            ntt.coset_scale_bitrev(&d, &mut got, shift);
            ntt.ntt_from_bitrev(&d, &mut got);

            assert_eq!(got, want, "n = {n}");

            let mut fused = x;
            ntt.intt_coset_ntt(&d, &mut fused, shift);
            assert_eq!(fused, want, "fused, n = {n}");
        }
    }

    /// The IFMA butterflies against the portable ones, entry point by entry point, at
    /// sizes that take every outer-pass shape (an odd and an even count of passes above
    /// the block, radix-2 leftovers on both sides), on pools whose task counts split
    /// strips into lengths that are not multiples of eight. A no-op off IFMA machines.
    #[test]
    fn ifma_butterflies_match_the_portable_ones() {
        if !CpuNtt::new().uses_ifma() {
            return;
        }
        for threads in [1usize, 3, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let (fast, slow) = (CpuNtt::new(), CpuNtt::scalar());
                assert!(fast.uses_ifma() && !slow.uses_ifma());
                for log in [12u32, 13, 14, 15, 16, 17] {
                    let n = 1usize << log;
                    let d = domain(n);
                    let shift = domain(2 * n).group_gen();
                    let x = sample(n, 0x1F3A + log as u64);
                    let run = |ntt: &CpuNtt| {
                        let mut out = Vec::new();
                        for dir in [Direction::Forward, Direction::Inverse] {
                            let mut v = x.clone();
                            ntt.ntt(&d, &mut v, dir);
                            out.push(v);
                        }
                        let mut v = x.clone();
                        ntt.intt_to_bitrev(&d, &mut v);
                        out.push(v);
                        let mut v = x.clone();
                        ntt.ntt_from_bitrev(&d, &mut v);
                        out.push(v);
                        let mut v = x.clone();
                        ntt.prepare_intt_coset_ntt(&d, shift);
                        ntt.intt_coset_ntt(&d, &mut v, shift);
                        out.push(v);
                        out
                    };
                    assert_eq!(run(&fast), run(&slow), "n = {n}, threads = {threads}");
                }
            });
        }
    }

    #[test]
    fn the_fused_pipeline_matches_its_three_stages() {
        // Every size to 2^20: both sides of CACHE_BLOCK, so the fall-through composition
        // and the fused middle are both exercised, the fused path at every depth of outer
        // passes, and the block factor [`block_dif_scaled`] carries against the stage
        // that multiplies by it. Edge vectors too, all zero and all `r - 1`.
        let ntt = CpuNtt::new();
        for log in 0..=20u32 {
            let n = 1usize << log;
            let d = domain(n);
            let shift = domain(2 * n).group_gen();
            let inputs = [
                sample(n, 0xF05E + log as u64),
                vec![Fr::ZERO; n],
                vec![-Fr::ONE; n],
            ];
            for (which, x) in inputs.into_iter().enumerate() {
                if log > 12 && which > 0 && log % 4 != 0 {
                    continue;
                }
                let mut want = x.clone();
                ntt.intt_to_bitrev(&d, &mut want);
                ntt.coset_scale_bitrev(&d, &mut want, shift);
                ntt.ntt_from_bitrev(&d, &mut want);

                let mut got = x;
                ntt.intt_coset_ntt(&d, &mut got, shift);
                assert!(got == want, "n = {n}, input {which}");
            }
        }
    }

    #[test]
    fn intt_to_bitrev_is_the_unscaled_intt_permuted() {
        // Pins each half of the pairing on its own, so a failure in the pipeline test
        // above points at one method rather than at their composition.
        let ntt = CpuNtt::new();
        for log in [0u32, 1, 3, 8, 11, 12, 13, 16, 17] {
            let n = 1usize << log;
            let d = domain(n);
            let x = sample(n, 0xB17 + log as u64);

            let mut want = x.clone();
            ntt.ntt(&d, &mut want, Direction::Inverse);
            let n_as_fr = Fr::from(n as u64);
            want.iter_mut().for_each(|v| *v *= n_as_fr);
            bit_reverse_permute(&mut want, d.log_size());

            let mut got = x.clone();
            ntt.intt_to_bitrev(&d, &mut got);
            assert_eq!(got, want, "n = {n}");

            // And feeding it forward restores the scaled input, since the pair is a
            // round trip up to the deferred 1/n.
            ntt.ntt_from_bitrev(&d, &mut got);
            let want_scaled: Vec<Fr> = x.iter().map(|v| *v * n_as_fr).collect();
            assert_eq!(got, want_scaled, "round trip, n = {n}");
        }
    }

    #[test]
    fn twiddle_cache_returns_the_same_table() {
        let ntt = CpuNtt::new();
        let d = domain(256);
        let first = ntt.twiddles(&d);
        let second = ntt.twiddles(&d);
        assert!(
            Arc::ptr_eq(&first, &second),
            "cache missed on a warm domain"
        );
        assert_eq!(first[..d.size() / 2], d.twiddles());
        assert_eq!(first[d.size() / 2], -Fr::ONE);
        // The mirrored read the inverse passes rely on.
        for (i, want) in d.twiddles_inv().into_iter().enumerate() {
            assert_eq!(-tw::<true>(&first, i).to_fr(), want, "index {i}");
        }
    }

    #[test]
    fn block_twiddles_share_the_block_domains_entry() {
        let ntt = CpuNtt::new();
        for _ in 0..2 {
            let block_domain = domain(CACHE_BLOCK);
            let want = ntt.twiddles(&block_domain);
            for n in [CACHE_BLOCK * 2, CACHE_BLOCK * 4, CACHE_BLOCK * 8] {
                let d = domain(n);
                let full = ntt.twiddles(&d);
                let local = ntt.block_twiddles(&full, n);
                assert_eq!(local.len(), CACHE_BLOCK / 2 + 1);
                assert_eq!(*local, *want);
                assert!(Arc::ptr_eq(&local, &want));
                for (i, value) in local.iter().enumerate() {
                    assert_eq!(*value, full[i * (n / CACHE_BLOCK)]);
                }
            }
        }
        let fresh = CpuNtt::new();
        let d = domain(CACHE_BLOCK * 4);
        let full = fresh.twiddles(&d);
        let local = fresh.block_twiddles(&full, d.size());
        let want = fresh.twiddles(&domain(CACHE_BLOCK));
        assert!(Arc::ptr_eq(&local, &want));
        assert_eq!(local[..CACHE_BLOCK / 2], domain(CACHE_BLOCK).twiddles());
    }

    /// The outer passes' packed tables are the full table at the pass's stride, the same
    /// entry as the smaller transform's own table, and stride one is the full table.
    #[test]
    fn stride_twiddles_are_the_smaller_transforms_tables() {
        let ntt = CpuNtt::new();
        let d = domain(1 << 14);
        let full = ntt.twiddles(&d);
        assert!(Arc::ptr_eq(&ntt.stride_twiddles(&full, d.size(), 1), &full));
        for s in [2usize, 4, 64, 256] {
            let packed = ntt.stride_twiddles(&full, d.size(), s);
            let want: Vec<Fr> = full.iter().step_by(s).copied().collect();
            assert_eq!(*packed, want, "stride {s}");
            assert_eq!(packed.len(), d.size() / (2 * s) + 1, "stride {s}");
            assert!(Arc::ptr_eq(&packed, &ntt.twiddles(&domain(d.size() / s))));
        }
    }

    #[test]
    fn concurrent_transforms_share_one_cache() {
        // `PreparedCircuit` is Send + Sync and `prove` may run concurrently, so the cache
        // has to survive several threads hitting a cold domain at once.
        let ntt = CpuNtt::new();
        let d = domain(512);
        let x = sample(d.size(), 0x1234);
        let mut want = x.clone();
        ntt.transform(&d, &mut want, Direction::Forward, false);

        let results: Vec<Vec<Fr>> = (0..8)
            .into_par_iter()
            .map(|_| {
                let mut a = x.clone();
                ntt.ntt(&d, &mut a, Direction::Forward);
                a
            })
            .collect();
        for (i, got) in results.iter().enumerate() {
            assert_eq!(*got, want, "thread {i}");
        }
    }

    #[test]
    fn coset_cache_tracks_the_domain_and_shift() {
        let ntt = CpuNtt::new();
        for n in [1, 2, 4096, 8192, 4096] {
            let d = domain(n);
            for shift in [Fr::ZERO, Fr::ONE, Fr::from(7u64), domain(2 * n).group_gen()] {
                let mut got = vec![Fr::ONE; n];
                ntt.coset_scale_bitrev(&d, &mut got, shift);
                let mut want: Vec<_> = (0..n)
                    .map(|i| d.size_inv() * shift.pow([i as u64]))
                    .collect();
                bit_reverse_permute(&mut want, d.log_size());
                assert_eq!(got, want, "n = {n}, shift = {shift}");
                let t = ntt.coset_table(&d, shift);
                assert_eq!(t.lo.len(), n.min(CACHE_BLOCK), "n = {n}");
                assert_eq!(t.hi.len(), n / t.lo.len(), "n = {n}");
            }
        }
    }

    #[test]
    fn changed_shifts_and_cold_concurrent_cosets_match_serial() {
        let ntt = CpuNtt::new();
        let d = domain(4096);
        for shift in [
            d.group_gen() + Fr::ONE,
            d.group_gen_inv() + Fr::ONE,
            domain(8192).group_gen(),
        ] {
            let x = sample(d.size(), 42);
            let mut want = x.clone();
            ntt.transform(&d, &mut want, Direction::Inverse, false);
            ntt.distribute(&mut want, shift, false);
            ntt.transform(&d, &mut want, Direction::Forward, false);
            (0..8).into_par_iter().for_each(|_| {
                let mut got = x.clone();
                ntt.intt_coset_ntt(&d, &mut got, shift);
                assert_eq!(got, want);
            });
        }
    }

    #[test]
    fn mismatched_lengths_are_rejected_before_mutation() {
        type Entry = fn(&CpuNtt, &Domain, &mut [Fr]);
        let entries: [Entry; 6] = [
            |ntt, d, a| ntt.ntt(d, a, Direction::Forward),
            |ntt, d, a| ntt.ntt(d, a, Direction::Inverse),
            CpuNtt::intt_to_bitrev,
            CpuNtt::ntt_from_bitrev,
            |ntt, d, a| ntt.coset_scale_bitrev(d, a, Fr::ONE),
            |ntt, d, a| ntt.intt_coset_ntt(d, a, Fr::ONE),
        ];
        let ntt = CpuNtt::new();
        // 3072 would leave a partial fused block if it reached the 4096 transform.
        for (size, len) in [(1, 0), (8, 0), (8, 7), (8, 9), (4096, 3072)] {
            let d = domain(size);
            for entry in entries {
                let original = sample(len, 17);
                let mut a = original.clone();
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    entry(&ntt, &d, &mut a);
                }));
                assert!(result.is_err(), "accepted size {size}, len {len}");
                assert_eq!(a, original, "mutated invalid input");
            }
        }
    }

    #[test]
    #[should_panic(expected = "domain size")]
    fn rejects_a_length_mismatch() {
        let ntt = CpuNtt::new();
        let d = domain(8);
        let mut a = sample(4, 1);
        ntt.ntt(&d, &mut a, Direction::Forward);
    }
}
