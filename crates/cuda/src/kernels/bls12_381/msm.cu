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
};

static_assert(sizeof(BlsMsmParams) == 64, "BlsMsmParams must match msm::MsmParams");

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
        if (mag != 0u) {
            atomicAdd(&counts[w * p.n_buckets + mag - 1u], 1u);
        }
    }
}

#define BLS_SCAN_TG 256

// Counting sort, 2: exclusive prefix sum per window, from the window's region start
// `w * n_points`. One block per window; each thread sums a block of counters, one thread
// scans the block totals, each thread replays its block.
extern "C" __global__ void bls_msm_scan(const unsigned int* counts, unsigned int* cursor,
                                        BlsMsmParams p) {
    __shared__ unsigned int totals[BLS_SCAN_TG];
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
    }
    __syncthreads();
    unsigned int running = totals[tid];
    for (unsigned int i = lo; i < hi; i++) {
        cursor[w * p.n_buckets + i] = running;
        running += counts[w * p.n_buckets + i];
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
        if (mag != 0u) {
            unsigned int row = w * p.n_buckets + mag - 1u;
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
