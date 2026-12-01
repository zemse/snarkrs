// Stages 1-3: the six NTTs, the iNTT normalisation and the coset shift, all in one kernel.
//
// Depends on bn254_fr.metal and pointwise.metal being concatenated ahead of this file.
//
// ============================================================================
// THE ALGORITHM: DIF INVERSE, PERMUTED SCALE, DIT FORWARD
// ============================================================================
//
// The iNTT runs decimation in frequency (Gentleman-Sande): natural order in, passes with
// half = n/2, ..., 2, 1, coefficients out in bit-reversed order. The forward NTT runs
// decimation in time (Cooley-Tukey) from bit-reversed order: passes with half = 1, 2,
// ..., n/2, evaluations out in natural order. Between them, position p holds coefficient
// bitrev(p), so the iNTT's 1/n and the coset shift are one product by a table holding
// size_inv * shift^bitrev(p), built once at prepare time. No pass reads or writes a
// permuted index, and every kernel runs in place.
//
// Butterfly j of a block at either pass reads twiddles[j * n/(2*half)] from a
// natural-order table of the root's powers, the same table snarkrs_ntt::CpuNtt reads.
// Field arithmetic is exact and every product, sum and difference here is reduced into
// [0, r), so the result is the CPU backend's bit for bit; the order of the butterflies
// does not have to match for that.
//
// The pass of half = 1 multiplies by twiddles[0] = 1 and is skipped as a product.
//
// ============================================================================
// BATCHING: WHY TWO DISPATCHES PER TRANSFORM AND NOT log(n)
// ============================================================================
//
// One dispatch per pass means log(n) round trips through device memory. At 2^18 that is
// 18 passes x 16 MB of read+write traffic, and the measured streaming rate for this
// field at that size is 30 GB/s against a bus that does 300, i.e. the kernel is memory
// bound with the ALU idle. So passes are batched: a threadgroup pulls a slice into
// threadgroup memory, runs several passes there with only a barrier between them, and
// writes back once.
//
// Which passes can share a slice is fixed by the index algebra. Pass t (0-based) flips
// bit t of an element index. So the passes in [s0, s0+k) touch only bits [s0, s0+k), and
// a group is any set of indices agreeing on every other bit: fix `low` = bits [0, s0) and
// `high` = bits [s0+k, log n), vary the k middle bits. That is a contiguous run of 2^k
// elements when s0 = 0, and a run strided by 2^s0 otherwise. This is the standard six-step
// decomposition, written as one kernel that takes (s0, k) rather than two kernels.
//
// The slice size is capped by threadgroup memory: 32768 bytes on this device and 32 bytes
// per Fr, so 1024 elements, so k <= 10. The host splits log(n) into ceil(log n / 10)
// batches of near-equal size rather than greedily filling the first: an 18 = 10 + 8 split
// wastes half the second kernel's parallelism and, at other sizes, produces the degenerate
// two-element tail kernel that profiling of bellperson caught at 2^26. 18 = 9 + 9 instead,
// which is 512 elements and 16 KB per group, leaving room for two resident groups per core.
//
// At the 2^18 domain of the largest `js_*` artifact that is three dispatches per domain
// vector (the inverse's s0 = 9 batch, the fused s0 = 0 batch, the forward's s0 = 9 batch),
// nine for the six transforms of a proof. The measured cost of an extra dispatch in an
// already open command buffer is a couple of microseconds against 0.15 ms for a command
// buffer of its own, which is why the dispatches are batched. They go into four command
// buffers, one for the gather and one per domain vector; `compute_h` in `stages.rs`
// gives the reason for that split.
//
// ============================================================================
// WHAT IS *NOT* DONE HERE
// ============================================================================
//
// No twiddle caching in threadgroup memory. The slice is already 16 KB of the 32 KB
// budget and the twiddles a batch touches are 2^(k-1) distinct values, another 16 KB,
// which would leave nothing and halve occupancy. Left on the table deliberately.

#ifndef G16_NTT_METAL
#define G16_NTT_METAL

// Mid-slice scaling, dispatch-uniform.
constant uint G16_SCALE_NONE  = 0u;
constant uint G16_SCALE_TABLE = 2u; // multiply position p by ptab[p], between DIF and DIT

// Store-time epilogue, also dispatch-uniform.
constant uint G16_STORE_PLAIN = 0u;
constant uint G16_STORE_JOIN  = 1u; // stage 4 fused in: write H = A*B - this, not this

// Mirrors snarkrs_metal::stages::NttParams. 28 bytes, all 4-byte, no padding.
struct NttParams {
    uint log_n;      // log2 of the domain size
    uint s0;         // index of the first pass in this batch
    uint k;          // number of passes in this batch; slice is 2^k elements
    uint dif;        // run the batch's inverse passes, top down, first
    uint dit;        // run the batch's forward passes, bottom up, last
    uint scale_mode; // between the two
    uint store_mode;
};

static_assert(sizeof(NttParams) == 28, "NttParams must match stages::NttParams");

// The k passes of one batch, over a slice already resident in threadgroup memory.
//
// `low` is bits [0, s0) of every index in the slice, which is what makes the twiddle
// index depend on more than the local position: at global pass s0 + t the butterfly's
// index within its block is low + (m mod 2^t) * 2^s0, where m is the local index, and the
// twiddle is that times 2^(log_n - s0 - t - 1). For s0 = 0 this collapses to the
// familiar (m mod 2^t) << (log_n - t - 1), and at t = 0 to twiddles[0] = 1.
inline void g16_ntt_batch_dit(threadgroup Fr* sh,
                              device const Fr* tw,
                              uint log_n, uint s0, uint k, uint low,
                              uint tid, uint tgsz)
{
    uint halves = 1u << (k - 1u); // butterflies per pass; k >= 1 whenever this is called
    for (uint t = 0u; t < k; t++) {
        uint hl = 1u << t;
        uint twshift = log_n - s0 - t - 1u;
        bool unit = (s0 | t) == 0u;
        for (uint bfy = tid; bfy < halves; bfy += tgsz) {
            uint jm = bfy & (hl - 1u);
            uint lo = ((bfy >> t) << (t + 1u)) | jm;
            uint hi = lo + hl;
            Fr u = sh[lo];
            Fr v = sh[hi];
            if (!unit) {
                v = fr_mul(v, tw[(low + (jm << s0)) << twshift]);
            }
            sh[lo] = fr_add(u, v);
            sh[hi] = fr_sub(u, v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The same passes inverted in order and in butterfly: t = k-1 down to 0, and
// (u, v) -> (u + v, (u - v) * w).
inline void g16_ntt_batch_dif(threadgroup Fr* sh,
                              device const Fr* tw,
                              uint log_n, uint s0, uint k, uint low,
                              uint tid, uint tgsz)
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
            Fr u = sh[lo];
            Fr v = sh[hi];
            Fr d = fr_sub(u, v);
            if (!unit) {
                d = fr_mul(d, tw[(low + (jm << s0)) << twshift]);
            }
            sh[lo] = fr_add(u, v);
            sh[hi] = d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// One batch, in place on `a`, slice strided by 2^s0: the iNTT's passes of the batch,
// the scale, the forward transform's passes of the batch, each when asked for. Only the
// s0 = 0 batch does all three, since it is the last of the inverse and the first of the
// forward over the same slices; at 2^10 and below that is the whole of both transforms
// in one dispatch.
//
// Threadgroup g owns the slice with low = g mod 2^s0 and high = g >> s0, i.e. base index
// low + high * 2^(s0+k) and elements base + m * 2^s0 for m in [0, 2^k). There are
// 2^(log_n - k) groups and the two halves of g cover exactly the log_n - k bits outside
// the batch, so the groups partition the domain with no overlap and no gap.
kernel void g16_ntt_pass(
    device Fr*           a      [[buffer(0)]],
    device const Fr*     tw_inv [[buffer(1)]],
    device const Fr*     tw     [[buffer(2)]],
    device const Fr*     ptab   [[buffer(3)]], // G16_SCALE_TABLE only
    device const Fr*     join_a [[buffer(4)]], // G16_STORE_JOIN only
    device const Fr*     join_b [[buffer(5)]],
    device Fr*           h_std  [[buffer(6)]],
    constant NttParams&  p      [[buffer(7)]],
    threadgroup Fr*      sh     [[threadgroup(0)]],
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
        g16_ntt_batch_dif(sh, tw_inv, p.log_n, p.s0, p.k, low, tid, tgsz);
    }
    if (p.scale_mode == G16_SCALE_TABLE) {
        for (uint m = tid; m < blk; m += tgsz) {
            sh[m] = fr_mul(sh[m], ptab[base + (m << p.s0)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.dit != 0u && p.k > 0u) {
        g16_ntt_batch_dit(sh, tw, p.log_n, p.s0, p.k, low, tid, tgsz);
    }

    for (uint m = tid; m < blk; m += tgsz) {
        uint i = base + (m << p.s0);
        if (p.store_mode == G16_STORE_JOIN) {
            g16_store_h(h_std, i, fr_sub(fr_mul(join_a[i], join_b[i]), sh[m]));
        } else {
            a[i] = sh[m];
        }
        // The slice is a linear image of the witness, and threadgroup memory is not
        // cleared between dispatches (LeftoverLocals, CVE-2023-4969). This thread is the
        // only reader of slot m after the last barrier, so it can clear it right here.
        sh[m] = fr_zero();
    }
}

#endif // G16_NTT_METAL
