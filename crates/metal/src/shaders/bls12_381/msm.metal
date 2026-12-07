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
//   * Repeated scalars are summed first. A circom witness repeats values (a signal copied
//     through components): js_16x16_d32 has 138,292 general entries and 23,994 distinct
//     values. `bls_msm_presum_*` adds the bases of each value's entries, and the MSM runs
//     over the distinct values with those sums as (XYZZ) bases, a full addition per entry
//     in `bls_msm_segmented_x_*` instead of a mixed one: about 1.4x per entry over a
//     sixth of the entries there.
//   * The bucket reduction ends on the device with each window's weighted sum split over
//     threadgroups (see `bls_msm_reduce_impl`). The host adds a few hundred partials and
//     runs Horner.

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
// The accumulation over pre-summed (XYZZ) bases: the "mixed" addition is a full one.
inline BlsG1Xyzz bpt_madd(BlsG1Xyzz a, BlsG1Xyzz b) { return bls_g1_add(a, b); }
inline BlsG1Xyzz bpt_neg_aff(BlsG1Xyzz a) { return bls_g1_neg(a); }

#ifdef G16_BLS_MSM_G2
inline BlsG2Xyzz bpt_madd(BlsG2Xyzz a, BlsG2Aff b) { return bls_g2_madd(a, b); }
inline BlsG2Xyzz bpt_add(BlsG2Xyzz a, BlsG2Xyzz b) { return bls_g2_add(a, b); }
inline BlsG2Xyzz bpt_dbl(BlsG2Xyzz a) { return bls_g2_dbl(a); }
inline void bpt_set_zero(thread BlsG2Xyzz& a) { a = bls_g2_zero(); }
inline void bpt_set_zero(threadgroup BlsG2Xyzz& a) { a = bls_g2_zero(); }
inline void bpt_set_zero(device BlsG2Xyzz& a) { a = bls_g2_zero(); }
inline BlsG2Aff bpt_neg_aff(BlsG2Aff a) { a.y = bls_fq2_neg(a.y); return a; }
inline BlsG2Xyzz bpt_madd(BlsG2Xyzz a, BlsG2Xyzz b) { return bls_g2_add(a, b); }
inline BlsG2Xyzz bpt_neg_aff(BlsG2Xyzz a) { return bls_g2_neg(a); }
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
    uint n_acc;         // accumulations over the plan in this dispatch
    uint base_stride;   // points between one accumulation's bases and the next's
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

// ---------------------------------------------------------------------------
// The accumulations. One dispatch serves `n_acc` accumulations over the same entries:
// accumulation `a` reads its bases from `base_off + a * base_stride` and owns bucket rows
// `a * rows ..`, spill slots `a * n_windows * slices ..` and reduction partials
// `a * n_windows * reduce_groups ..`. A witness plan's three or four MSMs then go out as
// one wide dispatch each step instead of three narrow ones, which is what a plan of a few
// thousand rows needs to fill the GPU.
// ---------------------------------------------------------------------------

inline uint bls_rows(constant BlsMsmParams& p) {
    return p.n_windows * p.n_buckets;
}

template <typename P>
inline void bls_msm_clear_impl(device P* buckets, constant BlsMsmParams& p, uint gid) {
    if (gid < p.n_acc * bls_rows(p)) {
        bpt_set_zero(buckets[gid]);
    }
}

// Thread `gid` owns slice k of window w's entries for accumulation a. Runs that start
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
    uint per = p.n_windows * p.slices;
    uint a = gid / per;
    if (a >= p.n_acc) {
        return;
    }
    uint local = gid - a * per;
    uint w = local / p.slices;
    uint k = local - w * p.slices;
    device const A* b = bases + p.base_off + a * p.base_stride;
    device P* bk = buckets + a * bls_rows(p);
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

// Spill counts above which a bucket's spills are summed by a threadgroup rather than by
// one thread. A signed recoding's top window holds only the scalars' top few bits, so at
// H's size a handful of its buckets take every one of 2^18 entries: thousands of slices,
// whose spills one thread would add one after another.
#define BLS_FAT_SPILLS 32

// Adds every spill tagged with bucket row `gid` (of accumulation `gid / rows`) into the
// bucket. A run can only have spilled into the slots of the slices it overlaps, so those
// are the only ones read. A row with more than BLS_FAT_SPILLS of them is listed in `fat`
// for `bls_msm_merge_fat_*` instead.
template <typename P>
inline void bls_msm_merge_impl(device P* buckets,
                               device const uint* counts,
                               device const uint* cursor,
                               device const P* spill_pts,
                               device const uint* spill_rows,
                               device atomic_uint* fat_count,
                               device uint* fat,
                               constant BlsMsmParams& p,
                               uint gid) {
    uint rows = bls_rows(p);
    if (gid >= p.n_acc * rows) {
        return;
    }
    uint a = gid / rows;
    uint row = gid - a * rows;
    uint cnt = counts[row];
    if (cnt == 0u) {
        return;
    }
    uint w = row / p.n_buckets;
    uint end = cursor[row] - w * p.n_points;
    uint start = end - cnt;
    uint k0 = start / p.slice_len;
    uint k1 = (end - 1u) / p.slice_len;
    // A run strictly inside one slice, not at its head, was written straight.
    if (k0 == k1 && start % p.slice_len != 0u) {
        return;
    }
    if (k1 - k0 >= BLS_FAT_SPILLS) {
        fat[atomic_fetch_add_explicit(fat_count, 1u, memory_order_relaxed)] = gid;
        return;
    }
    uint base = (a * p.n_windows + w) * p.slices;
    P acc = buckets[gid];
    for (uint k = k0; k <= k1; k++) {
        if (spill_rows[base + k] == row) {
            acc = bpt_add(acc, spill_pts[base + k]);
        }
    }
    buckets[gid] = acc;
}

#define BLS_REDUCE_TG 64

// One threadgroup per listed fat row: its threads stride over the row's slices and the
// group sums them in threadgroup memory. Groups past the list's length exit at once.
template <typename P>
inline void bls_msm_merge_fat_impl(device P* buckets,
                                   device const uint* counts,
                                   device const uint* cursor,
                                   device const P* spill_pts,
                                   device const uint* spill_rows,
                                   device const uint* fat_count,
                                   device const uint* fat,
                                   threadgroup P* sh,
                                   constant BlsMsmParams& p,
                                   uint tg,
                                   uint tid,
                                   uint tcount) {
    if (tg >= fat_count[0]) {
        return;
    }
    uint rows = bls_rows(p);
    uint gid = fat[tg];
    uint a = gid / rows;
    uint row = gid - a * rows;
    uint w = row / p.n_buckets;
    uint end = cursor[row] - w * p.n_points;
    uint start = end - counts[row];
    uint k0 = start / p.slice_len;
    uint k1 = (end - 1u) / p.slice_len;
    uint base = (a * p.n_windows + w) * p.slices;
    P acc;
    bpt_set_zero(acc);
    for (uint k = k0 + tid; k <= k1; k += tcount) {
        if (spill_rows[base + k] == row) {
            acc = bpt_add(acc, spill_pts[base + k]);
        }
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
        buckets[gid] = bpt_add(buckets[gid], sh[0]);
    }
}

// Lane shuffles of the point types, limb by limb.
inline BlsFq bls_fq_shuffle_down(BlsFq a, ushort d) {
    BlsFq r;
    for (uint i = 0; i < 12u; i++) {
        r.v[i] = simd_shuffle_down(a.v[i], d);
    }
    return r;
}

inline BlsG1Xyzz bpt_shuffle_down(BlsG1Xyzz a, ushort d) {
    BlsG1Xyzz r;
    r.x = bls_fq_shuffle_down(a.x, d);
    r.y = bls_fq_shuffle_down(a.y, d);
    r.zz = bls_fq_shuffle_down(a.zz, d);
    r.zzz = bls_fq_shuffle_down(a.zzz, d);
    return r;
}

#ifdef G16_BLS_MSM_G2
inline BlsFq2 bls_fq2_shuffle_down(BlsFq2 a, ushort d) {
    BlsFq2 r;
    r.c0 = bls_fq_shuffle_down(a.c0, d);
    r.c1 = bls_fq_shuffle_down(a.c1, d);
    return r;
}

inline BlsG2Xyzz bpt_shuffle_down(BlsG2Xyzz a, ushort d) {
    BlsG2Xyzz r;
    r.x = bls_fq2_shuffle_down(a.x, d);
    r.y = bls_fq2_shuffle_down(a.y, d);
    r.zz = bls_fq2_shuffle_down(a.zz, d);
    r.zzz = bls_fq2_shuffle_down(a.zzz, d);
    return r;
}
#endif

// sum_j (j + 1) B[j] over window w's buckets of accumulation a, one partial per SIMD
// group (the dispatch's threadgroups are one SIMD group each) covering
// `32 * reduce_len` buckets.
//
// Lane t owns `reduce_len` buckets from `lo`, runs the usual running sum over them and
// adds `lo` times its bucket total by double and add; the lanes are then summed over
// shuffles, so no threadgroup memory holds points (which capped occupancy at one or two
// groups a core). The host picks `reduce_len` so the double and add is a small part of
// a lane's work; a tree that weights neighbours by doublings instead was measured slower,
// since a SIMD group runs every level's doublings whichever lanes need them.
template <typename P>
inline void bls_msm_reduce_impl(device const P* buckets,
                                device P* partials,
                                constant BlsMsmParams& p,
                                uint tg,
                                uint lane,
                                uint width) {
    uint groups = (p.n_buckets + width * p.reduce_len - 1u) / (width * p.reduce_len);
    uint per = p.n_windows * groups;
    uint a = tg / per;
    uint local = tg - a * per;
    uint w = local / groups;
    uint g = local - w * groups;
    uint lo = (g * width + lane) * p.reduce_len;
    uint hi = min(lo + p.reduce_len, p.n_buckets);
    P run;
    P acc;
    bpt_set_zero(run);
    bpt_set_zero(acc);
    if (a < p.n_acc && lo < hi) {
        device const P* b = buckets + a * bls_rows(p) + w * p.n_buckets;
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
    for (uint step = width >> 1; step > 0u; step >>= 1) {
        P o = bpt_shuffle_down(acc, (ushort)step);
        if (lane < step) {
            acc = bpt_add(acc, o);
        }
    }
    if (lane == 0u) {
        partials[tg] = acc;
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

// Mirrors bls12_381::msm::PresumSet: one pre-sum's member range and bases.
struct BlsPresumSet {
    uint lo;       // members below lo or at or above hi are left out
    uint hi;
    uint base_off; // a member m's base is bases[base_off + m], wrapping
    uint pad;
};

// Mirrors bls12_381::msm::PresumParams.
struct BlsPresumParams {
    uint groups;
    uint sets;
    uint pad0;
    uint pad1;
    BlsPresumSet set[4];
};

// Group g's bases summed, for each set: the witness entries that share one scalar value,
// so the MSM multiplies their sum once instead of each of them. `start` holds `groups + 1`
// offsets into `members`; the host caps a group's length, so no thread walks a long
// chain. Thread `gid` is group `gid % groups` of set `gid / groups`, written to `out[gid]`.
template <typename P, typename A>
inline void bls_msm_presum_impl(device const uint* members,
                                device const uint* start,
                                device const A* bases,
                                device P* out,
                                constant BlsPresumParams& p,
                                uint gid) {
    uint si = gid / p.groups;
    if (si >= p.sets) {
        return;
    }
    uint g = gid - si * p.groups;
    BlsPresumSet set = p.set[si];
    P acc;
    bpt_set_zero(acc);
    for (uint k = start[g]; k < start[g + 1u]; k++) {
        uint m = members[k];
        if (m >= set.lo && m < set.hi) {
            acc = bpt_madd(acc, bases[set.base_off + m]);
        }
    }
    out[gid] = acc;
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

kernel void bls_msm_segmented_x_g1(device const uint2* entries [[buffer(0)]],
                                   device const BlsG1Xyzz* bases [[buffer(1)]],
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
                             device atomic_uint* fat_count [[buffer(5)]],
                             device uint* fat [[buffer(6)]],
                             constant BlsMsmParams& p [[buffer(7)]],
                             uint gid [[thread_position_in_grid]]) {
    bls_msm_merge_impl(buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat, p, gid);
}

kernel void bls_msm_merge_fat_g1(device BlsG1Xyzz* buckets [[buffer(0)]],
                                 device const uint* counts [[buffer(1)]],
                                 device const uint* cursor [[buffer(2)]],
                                 device const BlsG1Xyzz* spill_pts [[buffer(3)]],
                                 device const uint* spill_rows [[buffer(4)]],
                                 device const uint* fat_count [[buffer(5)]],
                                 device const uint* fat [[buffer(6)]],
                                 constant BlsMsmParams& p [[buffer(7)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint tcount [[threads_per_threadgroup]]) {
    threadgroup BlsG1Xyzz sh[BLS_REDUCE_TG];
    bls_msm_merge_fat_impl(buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat, sh,
                           p, tg, tid, tcount);
}

kernel void bls_msm_reduce_g1(device const BlsG1Xyzz* buckets [[buffer(0)]],
                              device BlsG1Xyzz* partials [[buffer(1)]],
                              constant BlsMsmParams& p [[buffer(2)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint width [[threads_per_simdgroup]]) {
    bls_msm_reduce_impl(buckets, partials, p, tg, lane, width);
}

kernel void bls_msm_presum_g1(device const uint* members [[buffer(0)]],
                              device const uint* start [[buffer(1)]],
                              device const BlsG1Aff* bases [[buffer(2)]],
                              device BlsG1Xyzz* out [[buffer(3)]],
                              constant BlsPresumParams& p [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    bls_msm_presum_impl(members, start, bases, out, p, gid);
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

kernel void bls_msm_segmented_x_g2(device const uint2* entries [[buffer(0)]],
                                   device const BlsG2Xyzz* bases [[buffer(1)]],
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
                             device atomic_uint* fat_count [[buffer(5)]],
                             device uint* fat [[buffer(6)]],
                             constant BlsMsmParams& p [[buffer(7)]],
                             uint gid [[thread_position_in_grid]]) {
    bls_msm_merge_impl(buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat, p, gid);
}

kernel void bls_msm_merge_fat_g2(device BlsG2Xyzz* buckets [[buffer(0)]],
                                 device const uint* counts [[buffer(1)]],
                                 device const uint* cursor [[buffer(2)]],
                                 device const BlsG2Xyzz* spill_pts [[buffer(3)]],
                                 device const uint* spill_rows [[buffer(4)]],
                                 device const uint* fat_count [[buffer(5)]],
                                 device const uint* fat [[buffer(6)]],
                                 constant BlsMsmParams& p [[buffer(7)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint tcount [[threads_per_threadgroup]]) {
    threadgroup BlsG2Xyzz sh[BLS_REDUCE_TG];
    bls_msm_merge_fat_impl(buckets, counts, cursor, spill_pts, spill_rows, fat_count, fat, sh,
                           p, tg, tid, tcount);
}

kernel void bls_msm_reduce_g2(device const BlsG2Xyzz* buckets [[buffer(0)]],
                              device BlsG2Xyzz* partials [[buffer(1)]],
                              constant BlsMsmParams& p [[buffer(2)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint width [[threads_per_simdgroup]]) {
    bls_msm_reduce_impl(buckets, partials, p, tg, lane, width);
}

kernel void bls_msm_presum_g2(device const uint* members [[buffer(0)]],
                              device const uint* start [[buffer(1)]],
                              device const BlsG2Aff* bases [[buffer(2)]],
                              device BlsG2Xyzz* out [[buffer(3)]],
                              constant BlsPresumParams& p [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    bls_msm_presum_impl(members, start, bases, out, p, gid);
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
