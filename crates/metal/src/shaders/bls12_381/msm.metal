// BLS12-381 stages 5 to 9: Pippenger over G1, and over G2 when its prelude is compiled in
// and G16_BLS_MSM_G2 is defined.
//
// Compiled after the emitted prelude (snarkrs_gpu_layout::bls12_381::emit), which supplies
// `BlsFq`, the affine and XYZZ structs and `bls_gN_{zero,add,madd,dbl}`, bit-equal to the
// CPU raw layer. The algorithm is BN254's msm.metal (a counting sort of (digit, point)
// entries by bucket, a segmented accumulation with one fixed-length slice per thread, a
// merge of the slices' head runs, a per-window bucket reduction; see that file for the
// measurements behind each), re-derived for this curve:
//
//   * Point sets. An MSM runs over points [0, dense) and then idx[0 .. n_idx), so H's
//     dense scalars need no index list and a witness MSM lists only the scalars that are
//     neither 0 nor 1. A listed point is idx[k] + idx_add, its scalar scalars[scalar_off +
//     p] and its base bases[base_off + p], all wrapping u32 sums; the host sorts out the
//     rest (H and L merged into one point space, L's witness offset).
//   * Signed digits over 256 bits: r < 2^255, so a top window whose raw value has bit
//     c-1 clear never borrows, and n_windows * c >= bits + 1 covers the carry.
//   * The ones (scalar 1) never reach a bucket: `bls_msm_ones_*` sums their bases.
//   * The bucket reduction ends on the device with each window's weighted sum split over
//     threadgroups: thread t of a group owns `reduce_len` buckets from `lo`, runs the
//     usual running sum over them and adds `lo` times its bucket total by double and add,
//     and the group sums its threads in threadgroup memory. The host adds a few hundred
//     partials and runs Horner.

#ifndef G16_BLS_MSM_METAL
#define G16_BLS_MSM_METAL

// ---------------------------------------------------------------------------
// Group surface: overloads, so one template serves both groups.
// ---------------------------------------------------------------------------

inline BlsG1Xyzz bpt_madd(BlsG1Xyzz a, BlsG1Aff b) { return bls_g1_madd(a, b); }
inline BlsG1Xyzz bpt_add(BlsG1Xyzz a, BlsG1Xyzz b) { return bls_g1_add(a, b); }
inline BlsG1Xyzz bpt_dbl(BlsG1Xyzz a) { return bls_g1_dbl(a); }
inline void bpt_set_zero(thread BlsG1Xyzz& a) { a = bls_g1_zero(); }
inline void bpt_set_zero(threadgroup BlsG1Xyzz& a) { a = bls_g1_zero(); }
inline void bpt_set_zero(device BlsG1Xyzz& a) { a = bls_g1_zero(); }
inline BlsG1Aff bpt_neg_aff(BlsG1Aff a) { a.y = bls_fq_neg(a.y); return a; }

#ifdef G16_BLS_MSM_G2
inline BlsG2Xyzz bpt_madd(BlsG2Xyzz a, BlsG2Aff b) { return bls_g2_madd(a, b); }
inline BlsG2Xyzz bpt_add(BlsG2Xyzz a, BlsG2Xyzz b) { return bls_g2_add(a, b); }
inline BlsG2Xyzz bpt_dbl(BlsG2Xyzz a) { return bls_g2_dbl(a); }
inline void bpt_set_zero(thread BlsG2Xyzz& a) { a = bls_g2_zero(); }
inline void bpt_set_zero(threadgroup BlsG2Xyzz& a) { a = bls_g2_zero(); }
inline void bpt_set_zero(device BlsG2Xyzz& a) { a = bls_g2_zero(); }
inline BlsG2Aff bpt_neg_aff(BlsG2Aff a) { a.y = bls_fq2_neg(a.y); return a; }
#endif

// ---------------------------------------------------------------------------
// Parameters. Mirrors bls12_381::msm::MsmParams.
// ---------------------------------------------------------------------------

struct BlsMsmParams {
    uint c;             // window width
    uint n_windows;
    uint n_buckets;     // 2^(c-1)
    uint dense;         // points [0, dense) are themselves
    uint n_idx;         // then idx[0 .. n_idx)
    uint n_points;      // dense + n_idx, the entries a window may hold
    uint scalar_off;
    uint base_off;
    uint slice_len;     // entries per thread in the accumulation
    uint slices;        // slices per window
    uint reduce_len;    // buckets per thread in the reduction
    uint reduce_groups; // threadgroups per window in the reduction
    uint seg_first;     // first global slice of this accumulation dispatch
    uint idx_add;       // added to every idx entry, wrapping
    uint pad1;
    uint pad2;
};

static_assert(sizeof(BlsMsmParams) == 64, "BlsMsmParams must match msm::MsmParams");

constant uint BLS_NO_ROW = 0xffffffffu;

inline uint bls_point(constant BlsMsmParams& p, device const uint* idx, uint gid) {
    return gid < p.dense ? gid : idx[gid - p.dense] + p.idx_add;
}

// `width` bits from `bit_off` of a 256-bit little-endian value, zero past the top.
inline uint bls_read_bits(thread const uint* v, uint bit_off, uint width) {
    uint i = bit_off >> 5;
    if (i >= 8u) {
        return 0u;
    }
    uint sh = bit_off & 31u;
    ulong buf = (ulong)v[i] >> sh;
    if (sh + width > 32u && i + 1u < 8u) {
        buf |= (ulong)v[i + 1u] << (32u - sh);
    }
    return (uint)(buf & (((ulong)1 << width) - (ulong)1));
}

// Signed digit `w`: the raw window less 2^c when its top bit is set, plus the bit just
// below the window, which is the borrow the window below handed up.
inline void bls_digit(thread const uint* v, uint w, uint c, thread uint& mag, thread bool& neg) {
    uint off = w * c;
    uint b = bls_read_bits(v, off, c);
    uint carry = off == 0u ? 0u : bls_read_bits(v, off - 1u, 1u);
    if (((b >> (c - 1u)) & 1u) != 0u) {
        mag = (1u << c) - b - carry;
        neg = mag != 0u;
    } else {
        mag = b + carry;
        neg = false;
    }
}

inline void bls_load_scalar(device const uint* scalars, uint at, thread uint* s) {
    for (uint i = 0; i < 8u; i++) {
        s[i] = scalars[at * 8u + i];
    }
}

kernel void bls_msm_zero(device uint* buf [[buffer(0)]],
                         constant uint& len [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < len) {
        buf[gid] = 0u;
    }
}

// Counting sort, 1: entries per (window, bucket).
kernel void bls_msm_count(device const uint* scalars [[buffer(0)]],
                          device const uint* idx [[buffer(1)]],
                          device atomic_uint* counts [[buffer(2)]],
                          constant BlsMsmParams& p [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_points) {
        return;
    }
    uint s[8];
    bls_load_scalar(scalars, p.scalar_off + bls_point(p, idx, gid), s);
    for (uint w = 0; w < p.n_windows; w++) {
        uint mag;
        bool neg;
        bls_digit(s, w, p.c, mag, neg);
        if (mag != 0u) {
            atomic_fetch_add_explicit(&counts[w * p.n_buckets + mag - 1u], 1u,
                                      memory_order_relaxed);
        }
    }
}

#define BLS_SCAN_TG 256

// Counting sort, 2: exclusive prefix sum per window, from the window's region start
// `w * n_points`. One threadgroup per window; each thread sums a block of counters, one
// thread scans the block totals, each thread replays its block.
kernel void bls_msm_scan(device const uint* counts [[buffer(0)]],
                         device uint* cursor [[buffer(1)]],
                         constant BlsMsmParams& p [[buffer(2)]],
                         uint w [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tcount [[threads_per_threadgroup]]) {
    threadgroup uint totals[BLS_SCAN_TG];
    uint block = (p.n_buckets + tcount - 1u) / tcount;
    uint lo = min(tid * block, p.n_buckets);
    uint hi = min(lo + block, p.n_buckets);
    uint sum = 0u;
    for (uint i = lo; i < hi; i++) {
        sum += counts[w * p.n_buckets + i];
    }
    totals[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint running = w * p.n_points;
        for (uint t = 0; t < tcount; t++) {
            uint v = totals[t];
            totals[t] = running;
            running += v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint running = totals[tid];
    for (uint i = lo; i < hi; i++) {
        cursor[w * p.n_buckets + i] = running;
        running += counts[w * p.n_buckets + i];
    }
}

// Counting sort, 3: each entry `(row, point << 1 | negative)` into its bucket's run.
// Leaves every cursor at its run's end.
kernel void bls_msm_scatter(device const uint* scalars [[buffer(0)]],
                            device const uint* idx [[buffer(1)]],
                            device atomic_uint* cursor [[buffer(2)]],
                            device uint2* entries [[buffer(3)]],
                            constant BlsMsmParams& p [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_points) {
        return;
    }
    uint s[8];
    uint pt = bls_point(p, idx, gid);
    bls_load_scalar(scalars, p.scalar_off + pt, s);
    for (uint w = 0; w < p.n_windows; w++) {
        uint mag;
        bool neg;
        bls_digit(s, w, p.c, mag, neg);
        if (mag != 0u) {
            uint row = w * p.n_buckets + mag - 1u;
            uint slot = atomic_fetch_add_explicit(&cursor[row], 1u, memory_order_relaxed);
            entries[slot] = uint2(row, (pt << 1) | (neg ? 1u : 0u));
        }
    }
}

template <typename P>
inline void bls_msm_clear_impl(device P* buckets, constant BlsMsmParams& p, uint gid) {
    if (gid < p.n_windows * p.n_buckets) {
        bpt_set_zero(buckets[gid]);
    }
}

// The accumulation: thread `gid` owns slice k of window w's entries. Runs that start
// inside the slice belong to it and are stored straight to their bucket; the run at the
// slice's head may continue an earlier slice's, so it goes to the slice's spill slot.
template <typename P, typename A>
inline void bls_msm_segmented_impl(device const uint2* entries,
                                   device const A* bases,
                                   device const uint* cursor,
                                   device P* buckets,
                                   device P* spill_pts,
                                   device uint* spill_rows,
                                   constant BlsMsmParams& p,
                                   uint gid) {
    gid += p.seg_first;
    uint w = gid / p.slices;
    uint k = gid - w * p.slices;
    if (w >= p.n_windows) {
        return;
    }
    uint region = w * p.n_points;
    uint used = cursor[w * p.n_buckets + p.n_buckets - 1u] - region;
    spill_rows[gid] = BLS_NO_ROW;
    uint lo = k * p.slice_len;
    if (lo >= used) {
        return;
    }
    uint hi = min(lo + p.slice_len, used);
    uint cur = entries[region + lo].x;
    P acc;
    bpt_set_zero(acc);
    bool head = true;
    for (uint i = lo; i < hi; i++) {
        uint2 e = entries[region + i];
        if (e.x != cur) {
            if (head) {
                spill_pts[gid] = acc;
                spill_rows[gid] = cur;
                head = false;
            } else {
                buckets[cur] = acc;
            }
            bpt_set_zero(acc);
            cur = e.x;
        }
        A b = bases[p.base_off + (e.y >> 1)];
        if ((e.y & 1u) != 0u) {
            b = bpt_neg_aff(b);
        }
        acc = bpt_madd(acc, b);
    }
    if (head) {
        spill_pts[gid] = acc;
        spill_rows[gid] = cur;
    } else {
        buckets[cur] = acc;
    }
}

// Adds every spill tagged with bucket `gid`'s row into the bucket. A run can only have
// spilled into the slots of the slices it overlaps, so those are the only ones read.
template <typename P>
inline void bls_msm_merge_impl(device P* buckets,
                               device const uint* counts,
                               device const uint* cursor,
                               device const P* spill_pts,
                               device const uint* spill_rows,
                               constant BlsMsmParams& p,
                               uint gid) {
    if (gid >= p.n_windows * p.n_buckets) {
        return;
    }
    uint cnt = counts[gid];
    if (cnt == 0u) {
        return;
    }
    uint w = gid / p.n_buckets;
    uint end = cursor[gid] - w * p.n_points;
    uint start = end - cnt;
    uint k0 = start / p.slice_len;
    uint k1 = (end - 1u) / p.slice_len;
    // A run strictly inside one slice, not at its head, was written straight.
    if (k0 == k1 && start % p.slice_len != 0u) {
        return;
    }
    P acc = buckets[gid];
    for (uint k = k0; k <= k1; k++) {
        uint slot = w * p.slices + k;
        if (spill_rows[slot] == gid) {
            acc = bpt_add(acc, spill_pts[slot]);
        }
    }
    buckets[gid] = acc;
}

#define BLS_REDUCE_TG 64

// sum_j (j + 1) B[j] over window w's buckets, one partial per threadgroup.
template <typename P>
inline void bls_msm_reduce_impl(device const P* buckets,
                                device P* partials,
                                threadgroup P* sh,
                                constant BlsMsmParams& p,
                                uint tg,
                                uint tid,
                                uint tcount) {
    uint w = tg / p.reduce_groups;
    uint g = tg - w * p.reduce_groups;
    uint lo = (g * tcount + tid) * p.reduce_len;
    uint hi = min(lo + p.reduce_len, p.n_buckets);
    P run;
    P acc;
    bpt_set_zero(run);
    bpt_set_zero(acc);
    if (w < p.n_windows && lo < hi) {
        device const P* b = buckets + w * p.n_buckets;
        for (uint j = hi; j > lo; j--) {
            run = bpt_add(run, b[j - 1u]);
            acc = bpt_add(acc, run);
        }
        // acc holds sum (j - lo + 1) B[j]; the rest of the weight is lo per bucket.
        P m;
        bpt_set_zero(m);
        for (uint bit = 32u - clz(lo); bit > 0u; bit--) {
            m = bpt_dbl(m);
            if (((lo >> (bit - 1u)) & 1u) != 0u) {
                m = bpt_add(m, run);
            }
        }
        acc = bpt_add(acc, m);
    }
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = tcount >> 1; step > 0u; step >>= 1) {
        if (tid < step) {
            sh[tid] = bpt_add(sh[tid], sh[tid + step]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partials[tg] = sh[0];
    }
}

// Sum of the bases whose scalar is 1, one partial per threadgroup.
template <typename P, typename A>
inline void bls_msm_ones_impl(device const uint* ones,
                              device const A* bases,
                              device P* partials,
                              threadgroup P* sh,
                              constant uint2& p,
                              uint tg,
                              uint tid,
                              uint tcount,
                              uint groups) {
    P acc;
    bpt_set_zero(acc);
    for (uint i = tg * tcount + tid; i < p.x; i += groups * tcount) {
        acc = bpt_madd(acc, bases[p.y + ones[i]]);
    }
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = tcount >> 1; step > 0u; step >>= 1) {
        if (tid < step) {
            sh[tid] = bpt_add(sh[tid], sh[tid + step]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partials[tg] = sh[0];
    }
}

// ---------------------------------------------------------------------------
// G1 kernels.
// ---------------------------------------------------------------------------

kernel void bls_msm_clear_g1(device BlsG1Xyzz* buckets [[buffer(0)]],
                             constant BlsMsmParams& p [[buffer(1)]],
                             uint gid [[thread_position_in_grid]]) {
    bls_msm_clear_impl(buckets, p, gid);
}

kernel void bls_msm_segmented_g1(device const uint2* entries [[buffer(0)]],
                                 device const BlsG1Aff* bases [[buffer(1)]],
                                 device const uint* cursor [[buffer(2)]],
                                 device BlsG1Xyzz* buckets [[buffer(3)]],
                                 device BlsG1Xyzz* spill_pts [[buffer(4)]],
                                 device uint* spill_rows [[buffer(5)]],
                                 constant BlsMsmParams& p [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    bls_msm_segmented_impl(entries, bases, cursor, buckets, spill_pts, spill_rows, p, gid);
}

kernel void bls_msm_merge_g1(device BlsG1Xyzz* buckets [[buffer(0)]],
                             device const uint* counts [[buffer(1)]],
                             device const uint* cursor [[buffer(2)]],
                             device const BlsG1Xyzz* spill_pts [[buffer(3)]],
                             device const uint* spill_rows [[buffer(4)]],
                             constant BlsMsmParams& p [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
    bls_msm_merge_impl(buckets, counts, cursor, spill_pts, spill_rows, p, gid);
}

kernel void bls_msm_reduce_g1(device const BlsG1Xyzz* buckets [[buffer(0)]],
                              device BlsG1Xyzz* partials [[buffer(1)]],
                              constant BlsMsmParams& p [[buffer(2)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint tcount [[threads_per_threadgroup]]) {
    threadgroup BlsG1Xyzz sh[BLS_REDUCE_TG];
    bls_msm_reduce_impl(buckets, partials, sh, p, tg, tid, tcount);
}

kernel void bls_msm_ones_g1(device const uint* ones [[buffer(0)]],
                            device const BlsG1Aff* bases [[buffer(1)]],
                            device BlsG1Xyzz* partials [[buffer(2)]],
                            constant uint2& p [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tcount [[threads_per_threadgroup]],
                            uint groups [[threadgroups_per_grid]]) {
    threadgroup BlsG1Xyzz sh[BLS_REDUCE_TG];
    bls_msm_ones_impl(ones, bases, partials, sh, p, tg, tid, tcount, groups);
}

#ifdef G16_BLS_MSM_G2
// ---------------------------------------------------------------------------
// G2 kernels, compiled when the G2 prelude is (G16_BLS_MSM_G2).
// ---------------------------------------------------------------------------

kernel void bls_msm_clear_g2(device BlsG2Xyzz* buckets [[buffer(0)]],
                             constant BlsMsmParams& p [[buffer(1)]],
                             uint gid [[thread_position_in_grid]]) {
    bls_msm_clear_impl(buckets, p, gid);
}

kernel void bls_msm_segmented_g2(device const uint2* entries [[buffer(0)]],
                                 device const BlsG2Aff* bases [[buffer(1)]],
                                 device const uint* cursor [[buffer(2)]],
                                 device BlsG2Xyzz* buckets [[buffer(3)]],
                                 device BlsG2Xyzz* spill_pts [[buffer(4)]],
                                 device uint* spill_rows [[buffer(5)]],
                                 constant BlsMsmParams& p [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    bls_msm_segmented_impl(entries, bases, cursor, buckets, spill_pts, spill_rows, p, gid);
}

kernel void bls_msm_merge_g2(device BlsG2Xyzz* buckets [[buffer(0)]],
                             device const uint* counts [[buffer(1)]],
                             device const uint* cursor [[buffer(2)]],
                             device const BlsG2Xyzz* spill_pts [[buffer(3)]],
                             device const uint* spill_rows [[buffer(4)]],
                             constant BlsMsmParams& p [[buffer(5)]],
                             uint gid [[thread_position_in_grid]]) {
    bls_msm_merge_impl(buckets, counts, cursor, spill_pts, spill_rows, p, gid);
}

kernel void bls_msm_reduce_g2(device const BlsG2Xyzz* buckets [[buffer(0)]],
                              device BlsG2Xyzz* partials [[buffer(1)]],
                              constant BlsMsmParams& p [[buffer(2)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint tcount [[threads_per_threadgroup]]) {
    threadgroup BlsG2Xyzz sh[BLS_REDUCE_TG];
    bls_msm_reduce_impl(buckets, partials, sh, p, tg, tid, tcount);
}

kernel void bls_msm_ones_g2(device const uint* ones [[buffer(0)]],
                            device const BlsG2Aff* bases [[buffer(1)]],
                            device BlsG2Xyzz* partials [[buffer(2)]],
                            constant uint2& p [[buffer(3)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tcount [[threads_per_threadgroup]],
                            uint groups [[threadgroups_per_grid]]) {
    threadgroup BlsG2Xyzz sh[BLS_REDUCE_TG];
    bls_msm_ones_impl(ones, bases, partials, sh, p, tg, tid, tcount, groups);
}

#endif // G16_BLS_MSM_G2

#endif // G16_BLS_MSM_METAL
