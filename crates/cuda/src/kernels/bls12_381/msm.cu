// BLS12-381 stages 5 to 9: Pippenger over G1, and over G2 when its prelude is in the unit
// and G16_BLS_MSM_G2 is defined.
//
// Concatenated after the emitted prelude (snarkrs_gpu_layout::bls12_381::emit, CUDA
// dialect), which supplies `BlsFq`, the affine and XYZZ structs and `bls_gN_{zero,add,madd,
// dbl}`, bit-equal to the CPU raw layer. The algorithm is the BLS Metal backend's msm.metal,
// kernel for kernel (a counting sort of signed-digit entries by bucket, a segmented
// accumulation with one fixed-length slice per thread, a merge of the slices' head runs
// with fat rows summed by a block each, a reduction split over warps folded by lane
// shuffles, the ones and the repeated witness values summed apart); see that file for the
// reasoning behind each. What differs is CUDA's spelling: shared memory for threadgroup
// memory, `__shfl_down_sync` for `simd_shuffle_down`, `atomicAdd`.
//
// Point operations go through `bpt_*` wrappers, `__noinline__` unless G16_BLS_PT_INLINE is
// defined: every kernel then calls one out-of-line copy of each formula instead of
// inlining a 12-limb CIOS program at every site, which is what keeps this unit's NVRTC and
// driver JIT times in seconds rather than minutes.

#ifndef G16_BLS_MSM_CU
#define G16_BLS_MSM_CU

#ifdef G16_BLS_PT_INLINE
#define BLS_PT __device__ __forceinline__
#else
#define BLS_PT __device__ __noinline__
#endif

// ---------------------------------------------------------------------------
// Group surface: overloads, so one template serves both groups.
// ---------------------------------------------------------------------------

BLS_PT BlsG1Xyzz bpt_madd(BlsG1Xyzz a, BlsG1Aff b) { return bls_g1_madd(a, b); }
BLS_PT BlsG1Xyzz bpt_add(BlsG1Xyzz a, BlsG1Xyzz b) { return bls_g1_add(a, b); }
BLS_PT BlsG1Xyzz bpt_dbl(BlsG1Xyzz a) { return bls_g1_dbl(a); }
__device__ __forceinline__ void bpt_set_zero(BlsG1Xyzz& a) { a = bls_g1_zero(); }
__device__ __forceinline__ BlsG1Aff bpt_neg_aff(BlsG1Aff a) { a.y = bls_fq_neg(a.y); return a; }
// The accumulation over pre-summed (XYZZ) bases: the "mixed" addition is a full one.
__device__ __forceinline__ BlsG1Xyzz bpt_madd(BlsG1Xyzz a, BlsG1Xyzz b) { return bpt_add(a, b); }
__device__ __forceinline__ BlsG1Xyzz bpt_neg_aff(BlsG1Xyzz a) { return bls_g1_neg(a); }

#ifdef G16_BLS_MSM_G2
BLS_PT BlsG2Xyzz bpt_madd(BlsG2Xyzz a, BlsG2Aff b) { return bls_g2_madd(a, b); }
BLS_PT BlsG2Xyzz bpt_add(BlsG2Xyzz a, BlsG2Xyzz b) { return bls_g2_add(a, b); }
BLS_PT BlsG2Xyzz bpt_dbl(BlsG2Xyzz a) { return bls_g2_dbl(a); }
__device__ __forceinline__ void bpt_set_zero(BlsG2Xyzz& a) { a = bls_g2_zero(); }
__device__ __forceinline__ BlsG2Aff bpt_neg_aff(BlsG2Aff a) { a.y = bls_fq2_neg(a.y); return a; }
__device__ __forceinline__ BlsG2Xyzz bpt_madd(BlsG2Xyzz a, BlsG2Xyzz b) { return bpt_add(a, b); }
__device__ __forceinline__ BlsG2Xyzz bpt_neg_aff(BlsG2Xyzz a) { return bls_g2_neg(a); }
#endif

// A point moved down `d` lanes of the warp, word by word.
template <typename P>
__device__ __forceinline__ P bpt_shuffle_down(P a, unsigned int d) {
    static_assert(sizeof(P) % 4 == 0, "a point is whole words");
    P r;
    const unsigned int* s = (const unsigned int*)&a;
    unsigned int* t = (unsigned int*)&r;
#pragma unroll
    for (unsigned int i = 0u; i < sizeof(P) / 4u; i++) {
        t[i] = __shfl_down_sync(0xffffffffu, s[i], d);
    }
    return r;
}

// ---------------------------------------------------------------------------
// Parameters. Mirrors bls12_381::msm::MsmParams.
// ---------------------------------------------------------------------------

struct BlsMsmParams {
    unsigned int c;             // window width
    unsigned int n_windows;
    unsigned int n_buckets;     // 2^(c-1)
    unsigned int dense;         // points [0, dense) are themselves
    unsigned int n_idx;         // then idx[0 .. n_idx)
    unsigned int n_points;      // dense + n_idx, the entries a window may hold
    unsigned int scalar_off;
    unsigned int base_off;
    unsigned int slice_len;     // entries per thread in the accumulation
    unsigned int slices;        // slices per window
    unsigned int reduce_len;    // buckets per lane in the reduction
    unsigned int reduce_groups; // warps per window in the reduction
    unsigned int seg_first;     // unused here: one launch covers every slice
    unsigned int idx_add;       // added to every idx entry, wrapping
    unsigned int n_acc;         // accumulations over the plan in this launch
    unsigned int base_stride;   // points between one accumulation's bases and the next's
    unsigned int dummy_rows;    // constant work: rows per window, after every real bucket, that
                                // take the zero digits; 0 otherwise
    unsigned int pad0;
    unsigned int pad1;
    unsigned int pad2;
};

static_assert(sizeof(BlsMsmParams) == 80, "BlsMsmParams must match msm::MsmParams");

#define BLS_NO_ROW 0xffffffffu

__device__ __forceinline__ unsigned int bls_min(unsigned int a, unsigned int b) {
    return a < b ? a : b;
}

__device__ __forceinline__ unsigned int bls_gid() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ unsigned int bls_point(const BlsMsmParams& p, const unsigned int* idx,
                                                  unsigned int gid) {
    return gid < p.dense ? gid : idx[gid - p.dense] + p.idx_add;
}

// Where a zero digit of point `gid` in window `w` goes under constant work: one of the
// window's `dummy_rows` rows, which sit after every real bucket of every window and which
// only the counting sort and the accumulation address. Picked by thread, not by value;
// there are several only to spread the atomics (`dummy_rows` is a power of two).
__device__ __forceinline__ unsigned int bls_dummy_row(const BlsMsmParams& p, unsigned int w,
                                                      unsigned int gid) {
    return p.n_windows * p.n_buckets + w * p.dummy_rows + (gid & (p.dummy_rows - 1u));
}

// The row a digit is counted and scattered into, and whether it is: a zero digit is
// skipped, or under constant work (`dummy_rows != 0`) sent to a dummy row, so that every
// point puts exactly one entry in every window.
__device__ __forceinline__ bool bls_digit_row(const BlsMsmParams& p, unsigned int w,
                                              unsigned int gid, unsigned int mag,
                                              unsigned int& row) {
    row = mag != 0u ? w * p.n_buckets + mag - 1u : bls_dummy_row(p, w, gid);
    return mag != 0u || p.dummy_rows != 0u;
}

// `width` bits from `bit_off` of a 256-bit little-endian value, zero past the top.
__device__ __forceinline__ unsigned int bls_read_bits(const unsigned int* v, unsigned int bit_off,
                                                      unsigned int width) {
    unsigned int i = bit_off >> 5;
    if (i >= 8u) {
        return 0u;
    }
    unsigned int sh = bit_off & 31u;
    unsigned long long buf = (unsigned long long)v[i] >> sh;
    if (sh + width > 32u && i + 1u < 8u) {
        buf |= (unsigned long long)v[i + 1u] << (32u - sh);
    }
    return (unsigned int)(buf & ((1ull << width) - 1ull));
}

// Signed digit `w`: the raw window less 2^c when its top bit is set, plus the bit just
// below the window, which is the borrow the window below handed up.
__device__ __forceinline__ void bls_digit(const unsigned int* v, unsigned int w, unsigned int c,
                                          unsigned int& mag, bool& neg) {
    unsigned int off = w * c;
    unsigned int b = bls_read_bits(v, off, c);
    unsigned int carry = off == 0u ? 0u : bls_read_bits(v, off - 1u, 1u);
    if (((b >> (c - 1u)) & 1u) != 0u) {
        mag = (1u << c) - b - carry;
        neg = mag != 0u;
    } else {
        mag = b + carry;
        neg = false;
    }
}

__device__ __forceinline__ void bls_load_scalar(const unsigned int* scalars, unsigned int at,
                                                unsigned int* s) {
#pragma unroll
    for (unsigned int i = 0; i < 8u; i++) {
        s[i] = scalars[at * 8u + i];
    }
}

extern "C" __global__ void bls_msm_zero(unsigned int* buf, unsigned int len) {
    unsigned int gid = bls_gid();
    if (gid < len) {
        buf[gid] = 0u;
    }
}

// Counting sort, 1: entries per (window, bucket).
extern "C" __global__ void bls_msm_count(const unsigned int* scalars, const unsigned int* idx,
                                         unsigned int* counts, BlsMsmParams p) {
    unsigned int gid = bls_gid();
    if (gid >= p.n_points) {
        return;
    }
    unsigned int s[8];
    bls_load_scalar(scalars, p.scalar_off + bls_point(p, idx, gid), s);
    for (unsigned int w = 0; w < p.n_windows; w++) {
        unsigned int mag;
        bool neg;
        bls_digit(s, w, p.c, mag, neg);
        unsigned int row;
        if (bls_digit_row(p, w, gid, mag, row)) {
            atomicAdd(&counts[row], 1u);
        }
    }
}

#define BLS_SCAN_TG 256

// Counting sort, 2: exclusive prefix sum per window, from the window's region start
// `w * n_points`. One block per window; each thread sums a block of counters, one thread
// scans the block totals, each thread replays its block. A window's dummy rows follow its
// real runs, so under constant work the region ends at `(w + 1) * n_points`.
extern "C" __global__ void bls_msm_scan(const unsigned int* counts, unsigned int* cursor,
                                        BlsMsmParams p) {
    __shared__ unsigned int totals[BLS_SCAN_TG];
    __shared__ unsigned int real_end;
    unsigned int w = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tcount = blockDim.x;
    unsigned int block = (p.n_buckets + tcount - 1u) / tcount;
    unsigned int lo = bls_min(tid * block, p.n_buckets);
    unsigned int hi = bls_min(lo + block, p.n_buckets);
    unsigned int sum = 0u;
    for (unsigned int i = lo; i < hi; i++) {
        sum += counts[w * p.n_buckets + i];
    }
    totals[tid] = sum;
    __syncthreads();
    if (tid == 0u) {
        unsigned int running = w * p.n_points;
        for (unsigned int t = 0; t < tcount; t++) {
            unsigned int v = totals[t];
            totals[t] = running;
            running += v;
        }
        real_end = running;
    }
    __syncthreads();
    unsigned int running = totals[tid];
    for (unsigned int i = lo; i < hi; i++) {
        cursor[w * p.n_buckets + i] = running;
        running += counts[w * p.n_buckets + i];
    }
    if (tid == 0u) {
        unsigned int end = real_end;
        for (unsigned int j = 0; j < p.dummy_rows; j++) {
            unsigned int d = p.n_windows * p.n_buckets + w * p.dummy_rows + j;
            cursor[d] = end;
            end += counts[d];
        }
    }
}

// Counting sort, 3: each entry `(row, point << 1 | negative)` into its bucket's run.
// Leaves every cursor at its run's end.
extern "C" __global__ void bls_msm_scatter(const unsigned int* scalars, const unsigned int* idx,
                                           unsigned int* cursor, uint2* entries,
                                           BlsMsmParams p) {
    unsigned int gid = bls_gid();
    if (gid >= p.n_points) {
        return;
    }
    unsigned int s[8];
    unsigned int pt = bls_point(p, idx, gid);
    bls_load_scalar(scalars, p.scalar_off + pt, s);
    for (unsigned int w = 0; w < p.n_windows; w++) {
        unsigned int mag;
        bool neg;
        bls_digit(s, w, p.c, mag, neg);
        unsigned int row;
        if (bls_digit_row(p, w, gid, mag, row)) {
            unsigned int slot = atomicAdd(&cursor[row], 1u);
            uint2 e;
            e.x = row;
            e.y = (pt << 1) | (neg ? 1u : 0u);
            entries[slot] = e;
        }
    }
}

// ---------------------------------------------------------------------------
// The accumulations. One launch serves `n_acc` accumulations over the same entries:
// accumulation `a` reads its bases from `base_off + a * base_stride` and owns bucket rows
// `a * rows ..`, spill slots `a * n_windows * slices ..` and reduction partials
// `a * n_windows * reduce_groups ..`.
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned int bls_rows(const BlsMsmParams& p) {
    return p.n_windows * p.n_buckets;
}

// Bucket rows between one accumulation's and the next's: the real ones, then under
// constant work the dummy ones. The same as `bls_rows` on every other plan.
__device__ __forceinline__ unsigned int bls_stride(const BlsMsmParams& p) {
    return p.n_windows * (p.n_buckets + p.dummy_rows);
}

template <typename P>
__device__ __forceinline__ void bls_msm_clear_impl(P* buckets, const BlsMsmParams& p) {
    unsigned int gid = bls_gid();
    if (gid < p.n_acc * bls_rows(p)) {
        bpt_set_zero(buckets[gid]);
    }
}

// Thread `gid` owns slice k of window w's entries for accumulation a. Runs that start
// inside the slice belong to it and are stored straight to their bucket; the run at the
// slice's head may continue an earlier slice's, so it goes to the slice's spill slot.
template <typename P, typename A>
__device__ __forceinline__ void bls_msm_segmented_impl(const uint2* entries, const A* bases,
                                                       const unsigned int* cursor, P* buckets,
                                                       P* spill_pts, unsigned int* spill_rows,
                                                       const BlsMsmParams& p) {
    unsigned int gid = bls_gid();
    unsigned int per = p.n_windows * p.slices;
    unsigned int a = gid / per;
    if (a >= p.n_acc) {
        return;
    }
    unsigned int local = gid - a * per;
    unsigned int w = local / p.slices;
    unsigned int k = local - w * p.slices;
    const A* b = bases + p.base_off + a * p.base_stride;
    P* bk = buckets + a * bls_rows(p);
    unsigned int region = w * p.n_points;
    unsigned int used = cursor[w * p.n_buckets + p.n_buckets - 1u] - region;
    spill_rows[gid] = BLS_NO_ROW;
    unsigned int lo = k * p.slice_len;
    if (lo >= used) {
        return;
    }
    unsigned int hi = bls_min(lo + p.slice_len, used);
    unsigned int cur = entries[region + lo].x;
    P acc;
    bpt_set_zero(acc);
    bool head = true;
    for (unsigned int i = lo; i < hi; i++) {
        uint2 e = entries[region + i];
        if (e.x != cur) {
            if (head) {
                spill_pts[gid] = acc;
                spill_rows[gid] = cur;
                head = false;
            } else {
                bk[cur] = acc;
            }
            bpt_set_zero(acc);
            cur = e.x;
        }
        A pt = b[e.y >> 1];
        if ((e.y & 1u) != 0u) {
            pt = bpt_neg_aff(pt);
        }
        acc = bpt_madd(acc, pt);
    }
    if (head) {
        spill_pts[gid] = acc;
        spill_rows[gid] = cur;
    } else {
        bk[cur] = acc;
    }
}

// Spill counts above which a bucket's spills are summed by a block rather than by one
// thread: the signed recoding's top window holds only the scalars' top few bits, so at
// H's size a handful of its buckets take every entry and thousands of slices.
#define BLS_FAT_SPILLS 32

// Adds every spill tagged with bucket row `gid` (of accumulation `gid / rows`) into the
// bucket, reading only the slots of the slices the run overlaps. A row with more than
// BLS_FAT_SPILLS of them is listed in `fat` for `bls_msm_merge_fat_*` instead.
template <typename P>
__device__ __forceinline__ void bls_msm_merge_impl(P* buckets, const unsigned int* counts,
                                                   const unsigned int* cursor, const P* spill_pts,
                                                   const unsigned int* spill_rows,
                                                   unsigned int* fat_count, unsigned int* fat,
                                                   const BlsMsmParams& p) {
    unsigned int gid = bls_gid();
    unsigned int rows = bls_rows(p);
    if (gid >= p.n_acc * rows) {
        return;
    }
    unsigned int a = gid / rows;
    unsigned int row = gid - a * rows;
    unsigned int cnt = counts[row];
    if (cnt == 0u) {
        return;
    }
    unsigned int w = row / p.n_buckets;
    unsigned int end = cursor[row] - w * p.n_points;
    unsigned int start = end - cnt;
    unsigned int k0 = start / p.slice_len;
    unsigned int k1 = (end - 1u) / p.slice_len;
    // A run strictly inside one slice, not at its head, was written straight.
    if (k0 == k1 && start % p.slice_len != 0u) {
        return;
    }
    if (k1 - k0 >= BLS_FAT_SPILLS) {
        fat[atomicAdd(fat_count, 1u)] = gid;
        return;
    }
    unsigned int base = (a * p.n_windows + w) * p.slices;
    P acc = buckets[gid];
    for (unsigned int k = k0; k <= k1; k++) {
        if (spill_rows[base + k] == row) {
            acc = bpt_add(acc, spill_pts[base + k]);
        }
    }
    buckets[gid] = acc;
}

#define BLS_REDUCE_TG 64

// One block per listed fat row: its threads stride over the row's slices and the block
// sums them in shared memory. Blocks past the list's length exit at once.
template <typename P>
__device__ __forceinline__ void bls_msm_merge_fat_impl(P* buckets, const unsigned int* counts,
                                                       const unsigned int* cursor,
                                                       const P* spill_pts,
                                                       const unsigned int* spill_rows,
                                                       const unsigned int* fat_count,
                                                       const unsigned int* fat, P* sh,
                                                       const BlsMsmParams& p) {
    unsigned int tg = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tcount = blockDim.x;
    if (tg >= fat_count[0]) {
        return;
    }
    unsigned int rows = bls_rows(p);
    unsigned int gid = fat[tg];
    unsigned int a = gid / rows;
    unsigned int row = gid - a * rows;
    unsigned int w = row / p.n_buckets;
    unsigned int end = cursor[row] - w * p.n_points;
    unsigned int start = end - counts[row];
    unsigned int k0 = start / p.slice_len;
    unsigned int k1 = (end - 1u) / p.slice_len;
    unsigned int base = (a * p.n_windows + w) * p.slices;
    P acc;
    bpt_set_zero(acc);
    for (unsigned int k = k0 + tid; k <= k1; k += tcount) {
        if (spill_rows[base + k] == row) {
            acc = bpt_add(acc, spill_pts[base + k]);
        }
    }
    sh[tid] = acc;
    __syncthreads();
    for (unsigned int step = tcount >> 1; step > 0u; step >>= 1) {
        if (tid < step) {
            sh[tid] = bpt_add(sh[tid], sh[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        buckets[gid] = bpt_add(buckets[gid], sh[0]);
    }
}

// sum_j (j + 1) B[j] over window w's buckets of accumulation a, one partial per warp (the
// launch's blocks are one warp each) covering `32 * reduce_len` buckets.
//
// Lane t owns `reduce_len` buckets from `lo`, runs the usual running sum over them and adds
// `lo` times its bucket total by double and add; the lanes are then summed over shuffles,
// so no shared memory holds points.
template <typename P>
__device__ __forceinline__ void bls_msm_reduce_impl(const P* buckets, P* partials,
                                                    const BlsMsmParams& p) {
    unsigned int tg = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int width = 32u;
    unsigned int groups = (p.n_buckets + width * p.reduce_len - 1u) / (width * p.reduce_len);
    unsigned int per = p.n_windows * groups;
    unsigned int a = tg / per;
    unsigned int local = tg - a * per;
    unsigned int w = local / groups;
    unsigned int g = local - w * groups;
    unsigned int lo = (g * width + lane) * p.reduce_len;
    unsigned int hi = bls_min(lo + p.reduce_len, p.n_buckets);
    P run;
    P acc;
    bpt_set_zero(run);
    bpt_set_zero(acc);
    if (a < p.n_acc && lo < hi) {
        const P* b = buckets + a * bls_rows(p) + w * p.n_buckets;
        for (unsigned int j = hi; j > lo; j--) {
            run = bpt_add(run, b[j - 1u]);
            acc = bpt_add(acc, run);
        }
        // acc holds sum (j - lo + 1) B[j]; the rest of the weight is lo per bucket.
        P m;
        bpt_set_zero(m);
        for (unsigned int bit = 32u - __clz(lo); bit > 0u; bit--) {
            m = bpt_dbl(m);
            if (((lo >> (bit - 1u)) & 1u) != 0u) {
                m = bpt_add(m, run);
            }
        }
        acc = bpt_add(acc, m);
    }
    for (unsigned int step = width >> 1; step > 0u; step >>= 1) {
        P o = bpt_shuffle_down(acc, step);
        if (lane < step) {
            acc = bpt_add(acc, o);
        }
    }
    if (lane == 0u) {
        partials[tg] = acc;
    }
}

// Sum of the bases whose scalar is 1, one partial per block.
template <typename P, typename A>
__device__ __forceinline__ void bls_msm_ones_impl(const unsigned int* ones, const A* bases,
                                                  P* partials, P* sh, uint2 p) {
    unsigned int tg = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tcount = blockDim.x;
    unsigned int groups = gridDim.x;
    P acc;
    bpt_set_zero(acc);
    for (unsigned int i = tg * tcount + tid; i < p.x; i += groups * tcount) {
        acc = bpt_madd(acc, bases[p.y + ones[i]]);
    }
    sh[tid] = acc;
    __syncthreads();
    for (unsigned int step = tcount >> 1; step > 0u; step >>= 1) {
        if (tid < step) {
            sh[tid] = bpt_add(sh[tid], sh[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        partials[tg] = sh[0];
    }
}

// Mirrors bls12_381::msm::PresumSet: one pre-sum's member range and bases.
struct BlsPresumSet {
    unsigned int lo;       // members below lo or at or above hi are left out
    unsigned int hi;
    unsigned int base_off; // a member m's base is bases[base_off + m], wrapping
    unsigned int pad;
};

// Mirrors bls12_381::msm::PresumParams.
struct BlsPresumParams {
    unsigned int groups;
    unsigned int sets;
    unsigned int pad0;
    unsigned int pad1;
    BlsPresumSet set[4];
};

static_assert(sizeof(BlsPresumParams) == 80, "BlsPresumParams must match msm::PresumParams");

// Group g's bases summed, for each set: the witness entries that share one scalar value,
// so the MSM multiplies their sum once instead of each of them. `start` holds `groups + 1`
// offsets into `members`; the host caps a group's length. Thread `gid` is group
// `gid % groups` of set `gid / groups`, written to `out[gid]`.
template <typename P, typename A>
__device__ __forceinline__ void bls_msm_presum_impl(const unsigned int* members,
                                                    const unsigned int* start, const A* bases,
                                                    P* out, const BlsPresumParams& p) {
    unsigned int gid = bls_gid();
    unsigned int si = gid / p.groups;
    if (si >= p.sets) {
        return;
    }
    unsigned int g = gid - si * p.groups;
    BlsPresumSet set = p.set[si];
    P acc;
    bpt_set_zero(acc);
    for (unsigned int k = start[g]; k < start[g + 1u]; k++) {
        unsigned int m = members[k];
        if (m >= set.lo && m < set.hi) {
            acc = bpt_madd(acc, bases[set.base_off + m]);
        }
    }
    out[gid] = acc;
}

// ---------------------------------------------------------------------------
// Constant work (`dummy_rows != 0`), msm.metal's `bls_msm_segmented_constant_impl`,
// `bls_msm_fold_impl` and `bls_msm_reduce_constant_impl` in CUDA. Every point put one entry
// in every window, so a window's region is full and the slice bounds follow `n_points`;
// every decision on an entry or a spill slot is a select, every addition the complete one
// (`emit::complete`), and the accumulation and fold loops have one addition site each. A
// thread's instruction stream, loads, stores and field products then follow the key, not
// the witness; which row an entry names, and so the address each store lands on, is what
// remains (as in the counting sort's atomics). Buckets, spill slots and fold slots hold
// packed projective points (`bls_proj_pack`).
//
// Compiled only into the unit `bls12_381::source_with` assembles for constant work, which
// defines G16_BLS_MSM_CONSTANT and puts the complete formulas in front, as BN254's
// constant kernels sit only in their own unit: the variable unit's text, and so its
// NVRTC and driver JIT, stay as they were.
// ---------------------------------------------------------------------------

#ifdef G16_BLS_MSM_CONSTANT

BLS_PT BlsG1Proj bpt_padd(BlsG1Proj a, BlsG1Proj b) { return bls_g1_proj_add(a, b); }
BLS_PT BlsG1Proj bpt_pdbl(BlsG1Proj a) { return bls_g1_proj_dbl(a); }
BLS_PT BlsG1Xyzz bpt_to_xyzz(BlsG1Proj a) { return bls_g1_proj_to_xyzz(a); }
__device__ __forceinline__ BlsG1Proj bpt_proj_zero(const BlsG1Xyzz*) { return bls_g1_proj_zero(); }
__device__ __forceinline__ BlsG1Proj bpt_select(bool c, BlsG1Proj a, BlsG1Proj b) {
    return bls_g1_proj_select(c, a, b);
}
// An affine base as a projective point: (x : y : 1), y negated on a negative digit, the
// identity when `none` or at infinity. All selects.
__device__ __forceinline__ BlsG1Proj bpt_proj_base(BlsG1Aff b, bool neg, bool none) {
    BlsG1Proj q;
    q.x = b.x;
    BlsFq ny = bls_fq_neg(b.y);
    for (unsigned int i = 0; i < 12u; i++) {
        q.y.v[i] = neg ? ny.v[i] : b.y.v[i];
    }
    q.z = bls_fq_one();
    return bls_g1_proj_select(none || bls_g1_aff_is_inf(b), bls_g1_proj_zero(), q);
}

// A projective point in an XYZZ slot, as a constant-work plan's buckets, spill slots and
// fold slots hold it: X, Y, Z and a zeroed fourth coordinate, so a slot never keeps a
// previous point's residue. No arithmetic; the reduce converts once, to the XYZZ window
// partials the host reads.
__device__ __forceinline__ BlsG1Xyzz bls_proj_pack(BlsG1Proj p) {
    BlsG1Xyzz r;
    r.x = p.x;
    r.y = p.y;
    r.zz = p.z;
    r.zzz = bls_fq_zero();
    return r;
}

__device__ __forceinline__ BlsG1Proj bls_proj_unpack(BlsG1Xyzz p) {
    BlsG1Proj r;
    r.x = p.x;
    r.y = p.y;
    r.z = p.zz;
    return r;
}

#ifdef G16_BLS_MSM_G2
BLS_PT BlsG2Proj bpt_padd(BlsG2Proj a, BlsG2Proj b) { return bls_g2_proj_add(a, b); }
BLS_PT BlsG2Proj bpt_pdbl(BlsG2Proj a) { return bls_g2_proj_dbl(a); }
BLS_PT BlsG2Xyzz bpt_to_xyzz(BlsG2Proj a) { return bls_g2_proj_to_xyzz(a); }
__device__ __forceinline__ BlsG2Proj bpt_proj_zero(const BlsG2Xyzz*) { return bls_g2_proj_zero(); }
__device__ __forceinline__ BlsG2Proj bpt_select(bool c, BlsG2Proj a, BlsG2Proj b) {
    return bls_g2_proj_select(c, a, b);
}
__device__ __forceinline__ BlsG2Proj bpt_proj_base(BlsG2Aff b, bool neg, bool none) {
    BlsG2Proj q;
    q.x = b.x;
    BlsFq2 ny = bls_fq2_neg(b.y);
    for (unsigned int i = 0; i < 12u; i++) {
        q.y.c0.v[i] = neg ? ny.c0.v[i] : b.y.c0.v[i];
        q.y.c1.v[i] = neg ? ny.c1.v[i] : b.y.c1.v[i];
    }
    q.z = bls_fq2_one();
    return bls_g2_proj_select(none || bls_g2_aff_is_inf(b), bls_g2_proj_zero(), q);
}

__device__ __forceinline__ BlsG2Xyzz bls_proj_pack(BlsG2Proj p) {
    BlsG2Xyzz r;
    r.x = p.x;
    r.y = p.y;
    r.zz = p.z;
    r.zzz = bls_fq2_zero();
    return r;
}

__device__ __forceinline__ BlsG2Proj bls_proj_unpack(BlsG2Xyzz p) {
    BlsG2Proj r;
    r.x = p.x;
    r.y = p.y;
    r.z = p.zz;
    return r;
}
#endif

// Every bucket of every accumulation, dummy rows included, to the packed projective
// identity.
template <typename X>
__device__ __forceinline__ void bls_msm_clear_constant_impl(X* buckets, const BlsMsmParams& p) {
    unsigned int gid = bls_gid();
    if (gid < p.n_acc * bls_stride(p)) {
        buckets[gid] = bls_proj_pack(bpt_proj_zero(buckets));
    }
}

// The accumulation. Thread `gid` owns slice k of window w of accumulation a, with spill
// slots `2 gid` (head) and `2 gid + 1` (tail). Every one of `slice_len` iterations runs,
// the short last slice of a window included (a padded one re-reads the slice's last
// entry and adds the identity), and stores the accumulator with its row: to the head
// slot when the first run ends, to its bucket when an interior run ends, otherwise to the
// thread's own tail slot, which the end of the slice overwrites. The added point is the
// base, negated on a negative digit, the identity for a padded iteration or a base at
// infinity, all by select.
template <typename X, typename A>
__device__ __forceinline__ void bls_msm_segmented_constant_impl(const uint2* entries,
                                                                const A* bases, X* buckets,
                                                                X* spill_pts,
                                                                unsigned int* spill_rows,
                                                                const BlsMsmParams& p) {
    unsigned int gid = bls_gid();
    unsigned int per = p.n_windows * p.slices;
    unsigned int a = gid / per;
    if (a >= p.n_acc) {
        return;
    }
    unsigned int local = gid - a * per;
    unsigned int w = local / p.slices;
    unsigned int k = local - w * p.slices;
    const A* b = bases + p.base_off + a * p.base_stride;
    X* bk = buckets + a * bls_stride(p);
    unsigned int head_slot = 2u * gid;
    unsigned int tail_slot = head_slot + 1u;
    unsigned int region = w * p.n_points;
    unsigned int lo = k * p.slice_len;
    if (lo >= p.n_points) {
        spill_rows[head_slot] = BLS_NO_ROW;
        spill_rows[tail_slot] = BLS_NO_ROW;
        return;
    }
    unsigned int hi = bls_min(lo + p.slice_len, p.n_points);

    unsigned int cur = entries[region + lo].x;
    auto zero = bpt_proj_zero(buckets);
    auto acc = zero;
    bool head = true;
    for (unsigned int i = lo; i < lo + p.slice_len; i++) {
        bool live = i < hi;
        uint2 e = entries[region + bls_min(i, hi - 1u)];
        // A padded iteration never starts a run.
        unsigned int row = live ? e.x : cur;
        bool boundary = row != cur;

        // The run that ends here, or the same bytes into this thread's tail slot.
        X out = bls_proj_pack(acc);
        bool to_head = boundary && head;
        bool to_bucket = boundary && !head;
        unsigned int slot = to_head ? head_slot : tail_slot;
        X* dst = to_bucket ? &bk[cur] : &spill_pts[slot];
        *dst = out;
        spill_rows[slot] = cur;
        head = head && !boundary;
        acc = bpt_select(boundary, zero, acc);
        cur = row;

        auto q = bpt_proj_base(b[e.y >> 1], (e.y & 1u) != 0u, !live);
        acc = bpt_padd(acc, q);
    }

    // The last run: the head slot if it is also the first, the tail slot otherwise. The
    // tail's tag is written either way, so the sink stores leave nothing behind.
    X out = bls_proj_pack(acc);
    unsigned int slot = head ? head_slot : tail_slot;
    spill_pts[slot] = out;
    spill_rows[slot] = cur;
    spill_rows[tail_slot] = head ? BLS_NO_ROW : cur;
}

// Mirrors the `[u32; 4]` the host passes each fold level: slots per window in, groups per
// window, slots per group, last level.
struct BlsFoldParams {
    unsigned int m_in;
    unsigned int groups;
    unsigned int len;
    unsigned int last;
};

static_assert(sizeof(BlsFoldParams) == 16, "BlsFoldParams must match the host's four words");

// Constant work's merge: the spill slots folded as the accumulation folds entries. A
// window's slots are in row order, so each thread takes `f.len` consecutive slots, writes
// every run that starts and ends inside them to its bucket, and spills its first and last
// run to two slots of the next level; the host repeats that until one group spans the
// window, and that last level writes its first and last run too. Every thread makes
// exactly `f.len` additions, and the levels and threads follow the key. An empty slot
// (BLS_NO_ROW) adds the identity and never starts a run. Windows are (accumulation,
// window) pairs here.
template <typename X>
__device__ __forceinline__ void bls_msm_fold_impl(const X* in_pts, const unsigned int* in_rows,
                                                  X* out_pts, unsigned int* out_rows,
                                                  X* buckets, const BlsMsmParams& p,
                                                  BlsFoldParams f) {
    unsigned int gid = bls_gid();
    unsigned int m_in = f.m_in;
    unsigned int groups = f.groups;
    unsigned int len = f.len;
    bool last = f.last != 0u;
    unsigned int aw = gid / groups;
    unsigned int g = gid - aw * groups;
    unsigned int a = aw / p.n_windows;
    if (a >= p.n_acc) {
        return;
    }
    X* bk = buckets + a * bls_stride(p);
    unsigned int head_slot = 2u * gid;
    unsigned int tail_slot = head_slot + 1u;

    unsigned int lo = g * len;
    unsigned int hi = bls_min(lo + len, m_in);
    unsigned int cur = BLS_NO_ROW;
    bool head = true;
    auto zero = bpt_proj_zero(buckets);
    auto acc = zero;
    for (unsigned int i = lo; i < lo + len; i++) {
        unsigned int j = aw * m_in + bls_min(i, hi - 1u);
        unsigned int r = (i < hi) ? in_rows[j] : BLS_NO_ROW;
        bool empty = r == BLS_NO_ROW;
        bool boundary = !empty && r != cur;
        bool finished = boundary && cur != BLS_NO_ROW;

        X out = bls_proj_pack(acc);
        bool to_head = finished && head && !last;
        bool to_bucket = finished && !to_head;
        unsigned int slot = to_head ? head_slot : tail_slot;
        X* dst = to_bucket ? &bk[cur] : &out_pts[slot];
        *dst = out;
        out_rows[slot] = cur;
        head = head && !finished;
        acc = bpt_select(boundary, zero, acc);
        cur = boundary ? r : cur;

        auto q = bls_proj_unpack(in_pts[j]);
        q = bpt_select(empty, zero, q);
        acc = bpt_padd(acc, q);
    }

    // The last run, if any slot held one: its bucket on the last level, else the head
    // slot if it is also the first, else the tail slot. Both tags are written, so a group
    // of empty slots hands two empty slots on.
    X out = bls_proj_pack(acc);
    bool has_run = cur != BLS_NO_ROW;
    unsigned int slot = head ? head_slot : tail_slot;
    X* dst = (last && has_run) ? &bk[cur] : &out_pts[slot];
    *dst = out;
    out_rows[slot] = has_run ? cur : BLS_NO_ROW;
    out_rows[tail_slot] = (has_run && !head) ? cur : BLS_NO_ROW;
}

// `bls_msm_reduce_impl` over the packed projective buckets with the complete formulas,
// writing XYZZ partials for the host. Its only branches are on `lo` and the lane, which
// the plan fixes.
template <typename X>
__device__ __forceinline__ void bls_msm_reduce_constant_impl(const X* buckets, X* partials,
                                                             const BlsMsmParams& p) {
    unsigned int tg = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int width = 32u;
    unsigned int groups = (p.n_buckets + width * p.reduce_len - 1u) / (width * p.reduce_len);
    unsigned int per = p.n_windows * groups;
    unsigned int a = tg / per;
    unsigned int local = tg - a * per;
    unsigned int w = local / groups;
    unsigned int g = local - w * groups;
    unsigned int lo = (g * width + lane) * p.reduce_len;
    unsigned int hi = bls_min(lo + p.reduce_len, p.n_buckets);
    auto run = bpt_proj_zero(buckets);
    auto acc = run;
    if (a < p.n_acc && lo < hi) {
        const X* b = buckets + a * bls_stride(p) + w * p.n_buckets;
        for (unsigned int j = hi; j > lo; j--) {
            run = bpt_padd(run, bls_proj_unpack(b[j - 1u]));
            acc = bpt_padd(acc, run);
        }
        auto m = bpt_proj_zero(buckets);
        for (unsigned int bit = 32u - __clz(lo); bit > 0u; bit--) {
            m = bpt_pdbl(m);
            if (((lo >> (bit - 1u)) & 1u) != 0u) {
                m = bpt_padd(m, run);
            }
        }
        acc = bpt_padd(acc, m);
    }
    for (unsigned int step = width >> 1; step > 0u; step >>= 1) {
        auto o = bpt_shuffle_down(acc, step);
        if (lane < step) {
            acc = bpt_padd(acc, o);
        }
    }
    if (lane == 0u) {
        partials[tg] = bpt_to_xyzz(acc);
    }
}

#define BLS_MSM_CONSTANT_GROUP(G, X, A)                                                           \
extern "C" __global__ void bls_msm_clear_constant_##G(X* buckets, BlsMsmParams p) {               \
    bls_msm_clear_constant_impl(buckets, p);                                                      \
}                                                                                                 \
extern "C" __global__ void bls_msm_segmented_constant_##G(const uint2* entries, const A* bases,   \
                                                          X* buckets, X* spill_pts,               \
                                                          unsigned int* spill_rows,               \
                                                          BlsMsmParams p) {                       \
    bls_msm_segmented_constant_impl(entries, bases, buckets, spill_pts, spill_rows, p);           \
}                                                                                                 \
extern "C" __global__ void bls_msm_fold_##G(const X* in_pts, const unsigned int* in_rows,         \
                                            X* out_pts, unsigned int* out_rows, X* buckets,       \
                                            BlsMsmParams p, BlsFoldParams f) {                    \
    bls_msm_fold_impl(in_pts, in_rows, out_pts, out_rows, buckets, p, f);                         \
}                                                                                                 \
extern "C" __global__ void bls_msm_reduce_constant_##G(const X* buckets, X* partials,             \
                                                       BlsMsmParams p) {                          \
    bls_msm_reduce_constant_impl(buckets, partials, p);                                           \
}

BLS_MSM_CONSTANT_GROUP(g1, BlsG1Xyzz, BlsG1Aff)

#ifdef G16_BLS_MSM_G2
BLS_MSM_CONSTANT_GROUP(g2, BlsG2Xyzz, BlsG2Aff)
#endif

#endif // G16_BLS_MSM_CONSTANT

// ---------------------------------------------------------------------------
// The entry points of one group, `G` its suffix.
// ---------------------------------------------------------------------------

#define BLS_MSM_GROUP(G, P, A)                                                                    \
extern "C" __global__ void bls_msm_clear_##G(P* buckets, BlsMsmParams p) {                        \
    bls_msm_clear_impl(buckets, p);                                                               \
}                                                                                                 \
extern "C" __global__ void bls_msm_segmented_##G(const uint2* entries, const A* bases,            \
                                                 const unsigned int* cursor, P* buckets,          \
                                                 P* spill_pts, unsigned int* spill_rows,          \
                                                 BlsMsmParams p) {                                \
    bls_msm_segmented_impl(entries, bases, cursor, buckets, spill_pts, spill_rows, p);            \
}                                                                                                 \
extern "C" __global__ void bls_msm_segmented_x_##G(const uint2* entries, const P* bases,          \
                                                   const unsigned int* cursor, P* buckets,        \
                                                   P* spill_pts, unsigned int* spill_rows,        \
                                                   BlsMsmParams p) {                              \
    bls_msm_segmented_impl(entries, bases, cursor, buckets, spill_pts, spill_rows, p);            \
}                                                                                                 \
extern "C" __global__ void bls_msm_merge_##G(P* buckets, const unsigned int* counts,              \
                                             const unsigned int* cursor, const P* spill_pts,      \
                                             const unsigned int* spill_rows,                      \
                                             unsigned int* fat_count, unsigned int* fat,          \
                                             BlsMsmParams p) {                                    \
    bls_msm_merge_impl(buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat, p);        \
}                                                                                                 \
extern "C" __global__ void bls_msm_merge_fat_##G(P* buckets, const unsigned int* counts,          \
                                                 const unsigned int* cursor, const P* spill_pts,  \
                                                 const unsigned int* spill_rows,                  \
                                                 const unsigned int* fat_count,                   \
                                                 const unsigned int* fat, BlsMsmParams p) {       \
    __shared__ P sh[BLS_REDUCE_TG];                                                               \
    bls_msm_merge_fat_impl(buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat, sh,   \
                           p);                                                                    \
}                                                                                                 \
extern "C" __global__ void bls_msm_reduce_##G(const P* buckets, P* partials, BlsMsmParams p) {    \
    bls_msm_reduce_impl(buckets, partials, p);                                                    \
}                                                                                                 \
extern "C" __global__ void bls_msm_presum_##G(const unsigned int* members,                        \
                                              const unsigned int* start, const A* bases, P* out,  \
                                              BlsPresumParams p) {                                \
    bls_msm_presum_impl(members, start, bases, out, p);                                           \
}                                                                                                 \
extern "C" __global__ void bls_msm_ones_##G(const unsigned int* ones, const A* bases,             \
                                            P* partials, uint2 p) {                               \
    __shared__ P sh[BLS_REDUCE_TG];                                                               \
    bls_msm_ones_impl(ones, bases, partials, sh, p);                                              \
}

BLS_MSM_GROUP(g1, BlsG1Xyzz, BlsG1Aff)

#ifdef G16_BLS_MSM_G2
BLS_MSM_GROUP(g2, BlsG2Xyzz, BlsG2Aff)
#endif

#endif // G16_BLS_MSM_CU
