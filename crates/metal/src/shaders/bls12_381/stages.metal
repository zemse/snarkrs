// BLS12-381 stages 0 to 4: the CSR gather, the coset NTTs and H = A*B - C, over BLS Fr.
//
// Compiled after the emitted field prelude (snarkrs_gpu_layout::bls12_381::emit::field),
// which supplies `BlsFr` (8 x u32, Montgomery, R = 2^256) and the `bls_fr_*` routines.
// The shapes are BN254's gather.metal, ntt.metal and pointwise.metal (one thread per CSR
// row; DIF inverse, one product by size_inv * shift^bitrev(p), DIT forward; up to 10
// passes per dispatch in threadgroup memory; stage 4 fused into the last store), written
// again over this curve's field rather than shared: BLS Fr has its own modulus and one
// spare bit to BN254's two, and BN254's kernels stay as they are. The roots and the
// coset shift are snarkjs' (`DomainOf<Bls12_381>`, 5^t, not ark's 7^t); they come in as
// tables, so nothing here knows which.

#ifndef G16_BLS_STAGES_METAL
#define G16_BLS_STAGES_METAL

// One CSR row's dot product with the witness. Witness values 0 and 1, most of a circom
// witness, skip the multiply unless `skip` is off (constant work, where the skip is the
// leak); exact either way.
inline BlsFr bls_row_dot(
    device const uint*  row_ptr,
    device const uint*  signal,
    device const uint*  value_id,
    device const BlsFr* value,
    device const BlsFr* witness,
    uint row,
    bool skip)
{
    BlsFr acc = bls_fr_zero();
    BlsFr one = bls_fr_one();
    uint lo = row_ptr[row];
    uint hi = row_ptr[row + 1u];
    for (uint k = lo; k < hi; k++) {
        BlsFr w = witness[signal[k]];
        if (skip && bls_fr_is_zero(w)) {
            continue;
        }
        BlsFr v = value[value_id[k]];
        if (skip && bls_fr_eq(w, one)) {
            acc = bls_fr_add(acc, v);
        } else {
            acc = bls_fr_add(acc, bls_fr_mul(v, w));
        }
    }
    return acc;
}

// Stage 0: A and B of row `gid`, and C = A*B, which snarkjs never stores.
kernel void bls_gather_abc(
    device const uint*  row_ptr_a  [[buffer(0)]],
    device const uint*  signal_a   [[buffer(1)]],
    device const uint*  value_id_a [[buffer(2)]],
    device const uint*  row_ptr_b  [[buffer(3)]],
    device const uint*  signal_b   [[buffer(4)]],
    device const uint*  value_id_b [[buffer(5)]],
    device const BlsFr* witness    [[buffer(6)]],
    device BlsFr*       out_a      [[buffer(7)]],
    device BlsFr*       out_b      [[buffer(8)]],
    device BlsFr*       out_c      [[buffer(9)]],
    constant uint&      n          [[buffer(10)]],
    device const BlsFr* value      [[buffer(11)]],
    constant uint&      constant_work [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    bool skip = constant_work == 0u;
    BlsFr a = bls_row_dot(row_ptr_a, signal_a, value_id_a, value, witness, gid, skip);
    BlsFr b = bls_row_dot(row_ptr_b, signal_b, value_id_b, value, witness, gid, skip);
    out_a[gid] = a;
    out_b[gid] = b;
    out_c[gid] = bls_fr_mul(a, b);
}

constant uint BLS_SCALE_NONE  = 0u;
constant uint BLS_SCALE_TABLE = 2u;
constant uint BLS_STORE_PLAIN = 0u;
constant uint BLS_STORE_JOIN  = 1u;
// A gnark key's H goes on to its coefficients: the join leaves A*B - C in Montgomery form
// in place of C, and a fourth inverse, stopped after its scale, stores standard form.
constant uint BLS_STORE_JOIN_MONT = 2u;
constant uint BLS_STORE_STD       = 3u;

// Mirrors bls12_381::stages::NttParams.
struct BlsNttParams {
    uint log_n;
    uint s0;
    uint k;
    uint dif;
    uint dit;
    uint scale_mode;
    uint store_mode;
};

static_assert(sizeof(BlsNttParams) == 28, "BlsNttParams must match stages::NttParams");

// Butterfly j of a block at global pass s0 + t reads twiddle (low + (j mod 2^t) 2^s0)
// << (log_n - s0 - t - 1); see ntt.metal for the index algebra.
inline void bls_ntt_batch_dit(threadgroup BlsFr* sh, device const BlsFr* tw,
                              uint log_n, uint s0, uint k, uint low, uint tid, uint tgsz)
{
    uint halves = 1u << (k - 1u);
    for (uint t = 0u; t < k; t++) {
        uint hl = 1u << t;
        uint twshift = log_n - s0 - t - 1u;
        bool unit = (s0 | t) == 0u;
        for (uint bfy = tid; bfy < halves; bfy += tgsz) {
            uint jm = bfy & (hl - 1u);
            uint lo = ((bfy >> t) << (t + 1u)) | jm;
            uint hi = lo + hl;
            BlsFr u = sh[lo];
            BlsFr v = sh[hi];
            if (!unit) {
                v = bls_fr_mul(v, tw[(low + (jm << s0)) << twshift]);
            }
            sh[lo] = bls_fr_add(u, v);
            sh[hi] = bls_fr_sub(u, v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void bls_ntt_batch_dif(threadgroup BlsFr* sh, device const BlsFr* tw,
                              uint log_n, uint s0, uint k, uint low, uint tid, uint tgsz)
{
    uint halves = 1u << (k - 1u);
    for (uint tt = k; tt > 0u; tt--) {
        uint t = tt - 1u;
        uint hl = 1u << t;
        uint twshift = log_n - s0 - t - 1u;
        bool unit = (s0 | t) == 0u;
        for (uint bfy = tid; bfy < halves; bfy += tgsz) {
            uint jm = bfy & (hl - 1u);
            uint lo = ((bfy >> t) << (t + 1u)) | jm;
            uint hi = lo + hl;
            BlsFr u = sh[lo];
            BlsFr v = sh[hi];
            BlsFr d = bls_fr_sub(u, v);
            if (!unit) {
                d = bls_fr_mul(d, tw[(low + (jm << s0)) << twshift]);
            }
            sh[lo] = bls_fr_add(u, v);
            sh[hi] = d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// One batch of passes in place on `a`, slice strided by 2^s0, as g16_ntt_pass. The join
// epilogue writes H = join_a * join_b - this in standard form (the MSM's scalars) to
// h_std, and never writes `a`; JOIN_MONT writes it to `a` in Montgomery form instead, and
// STD writes this batch's result to h_std in standard form.
kernel void bls_ntt_pass(
    device BlsFr*           a      [[buffer(0)]],
    device const BlsFr*     tw_inv [[buffer(1)]],
    device const BlsFr*     tw     [[buffer(2)]],
    device const BlsFr*     ptab   [[buffer(3)]],
    device const BlsFr*     join_a [[buffer(4)]],
    device const BlsFr*     join_b [[buffer(5)]],
    device BlsFr*           h_std  [[buffer(6)]],
    constant BlsNttParams&  p      [[buffer(7)]],
    threadgroup BlsFr*      sh     [[threadgroup(0)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]])
{
    uint blk = 1u << p.k;
    uint low = tg & ((1u << p.s0) - 1u);
    uint high = tg >> p.s0;
    uint base = low + (high << (p.s0 + p.k));

    for (uint m = tid; m < blk; m += tgsz) {
        sh[m] = a[base + (m << p.s0)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.dif != 0u && p.k > 0u) {
        bls_ntt_batch_dif(sh, tw_inv, p.log_n, p.s0, p.k, low, tid, tgsz);
    }
    if (p.scale_mode == BLS_SCALE_TABLE) {
        for (uint m = tid; m < blk; m += tgsz) {
            sh[m] = bls_fr_mul(sh[m], ptab[base + (m << p.s0)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.dit != 0u && p.k > 0u) {
        bls_ntt_batch_dit(sh, tw, p.log_n, p.s0, p.k, low, tid, tgsz);
    }

    for (uint m = tid; m < blk; m += tgsz) {
        uint i = base + (m << p.s0);
        if (p.store_mode == BLS_STORE_JOIN) {
            h_std[i] = bls_fr_from_mont(bls_fr_sub(bls_fr_mul(join_a[i], join_b[i]), sh[m]));
        } else if (p.store_mode == BLS_STORE_JOIN_MONT) {
            a[i] = bls_fr_sub(bls_fr_mul(join_a[i], join_b[i]), sh[m]);
        } else if (p.store_mode == BLS_STORE_STD) {
            h_std[i] = bls_fr_from_mont(sh[m]);
        } else {
            a[i] = sh[m];
        }
        // A linear image of the witness; threadgroup memory is not cleared between
        // dispatches (LeftoverLocals, CVE-2023-4969).
        sh[m] = bls_fr_zero();
    }
}

#endif // G16_BLS_STAGES_METAL
