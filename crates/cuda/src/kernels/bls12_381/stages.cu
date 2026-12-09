// BLS12-381 stages 0 to 4: the CSR gather, the coset NTTs and H = A*B - C, over BLS Fr.
//
// Concatenated after the emitted field prelude (snarkrs_gpu_layout::bls12_381::emit::field,
// CUDA dialect), which supplies `BlsFr` (8 x u32, Montgomery, R = 2^256) and the `bls_fr_*`
// routines. The algorithm is the BLS Metal backend's stages.metal, kernel for kernel: one
// thread per CSR row; DIF inverse, one product by size_inv * shift^bitrev(p), DIT forward,
// so no bit reversal anywhere; up to 2^10 elements a block in shared memory; stage 4 fused
// into the last store, in standard form. The roots and the coset shift are snarkjs' (5^t,
// not ark's 7^t on this curve) and arrive as tables, so nothing here knows which.
//
// BN254's ntt.cu is not reused: BLS Fr has its own modulus and one spare bit to BN254's two,
// and the BN254 kernels stay byte for byte as they are.

#ifndef G16_BLS_STAGES_CU
#define G16_BLS_STAGES_CU

// One CSR row's dot product with the witness. Witness values 0 and 1, most of a circom
// witness, skip the multiply unless `skip` is off (constant work, where the skip is the
// leak); exact either way.
__device__ __forceinline__ BlsFr bls_row_dot(
    const unsigned int* row_ptr,
    const unsigned int* signal,
    const unsigned int* value_id,
    const BlsFr* value,
    const BlsFr* witness,
    unsigned int row,
    bool skip)
{
    BlsFr acc = bls_fr_zero();
    BlsFr one = bls_fr_one();
    unsigned int lo = row_ptr[row];
    unsigned int hi = row_ptr[row + 1u];
    for (unsigned int k = lo; k < hi; k++) {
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
extern "C" __global__ void bls_gather_abc(
    const unsigned int* row_ptr_a,
    const unsigned int* signal_a,
    const unsigned int* value_id_a,
    const unsigned int* row_ptr_b,
    const unsigned int* signal_b,
    const unsigned int* value_id_b,
    const BlsFr* witness,
    BlsFr* out_a,
    BlsFr* out_b,
    BlsFr* out_c,
    unsigned int n,
    const BlsFr* value,
    unsigned int constant_work)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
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

// Stage 0 from the caller's rows, for a key with no matrices (gnark's): A.w and B.w of the
// first `rows` constraints copied in from `ra` and `rb`, which no kernel writes, so an
// attempt can run again; C = A*B on them, and zero in all three past them.
extern "C" __global__ void bls_rows_abc(
    const BlsFr* ra,
    const BlsFr* rb,
    BlsFr* out_a,
    BlsFr* out_b,
    BlsFr* out_c,
    unsigned int rows,
    unsigned int n)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) {
        return;
    }
    BlsFr a = bls_fr_zero();
    BlsFr b = a;
    if (gid < rows) {
        a = ra[gid];
        b = rb[gid];
    }
    out_a[gid] = a;
    out_b[gid] = b;
    out_c[gid] = bls_fr_mul(a, b);
}

#define BLS_SCALE_NONE  0u
#define BLS_SCALE_TABLE 2u
#define BLS_STORE_PLAIN 0u
#define BLS_STORE_JOIN  1u
// The join in Montgomery form, for the gnark tail to transform further.
#define BLS_STORE_JOIN_MONT 2u
// The block in place, converted to standard form: the gnark tail's last store.
#define BLS_STORE_STD 3u

// Mirrors bls12_381::stages::NttParams.
struct BlsNttParams {
    unsigned int log_n;
    unsigned int s0;
    unsigned int k;
    unsigned int dif;
    unsigned int dit;
    unsigned int scale_mode;
    unsigned int store_mode;
};

static_assert(sizeof(BlsNttParams) == 28, "BlsNttParams must match stages::NttParams");

// Butterfly j of a block at global pass s0 + t reads twiddle (low + (j mod 2^t) 2^s0)
// << (log_n - s0 - t - 1): the index algebra of BN254's ntt.cu.
__device__ __forceinline__ void bls_ntt_batch_dit(BlsFr* sh, const BlsFr* tw,
                                                  unsigned int log_n, unsigned int s0,
                                                  unsigned int k, unsigned int low,
                                                  unsigned int tid, unsigned int tgsz)
{
    unsigned int halves = 1u << (k - 1u);
    for (unsigned int t = 0u; t < k; t++) {
        unsigned int hl = 1u << t;
        unsigned int twshift = log_n - s0 - t - 1u;
        bool unit = (s0 | t) == 0u;
        for (unsigned int bfy = tid; bfy < halves; bfy += tgsz) {
            unsigned int jm = bfy & (hl - 1u);
            unsigned int lo = ((bfy >> t) << (t + 1u)) | jm;
            unsigned int hi = lo + hl;
            BlsFr u = sh[lo];
            BlsFr v = sh[hi];
            if (!unit) {
                v = bls_fr_mul(v, tw[(low + (jm << s0)) << twshift]);
            }
            sh[lo] = bls_fr_add(u, v);
            sh[hi] = bls_fr_sub(u, v);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void bls_ntt_batch_dif(BlsFr* sh, const BlsFr* tw,
                                                  unsigned int log_n, unsigned int s0,
                                                  unsigned int k, unsigned int low,
                                                  unsigned int tid, unsigned int tgsz)
{
    unsigned int halves = 1u << (k - 1u);
    for (unsigned int tt = k; tt > 0u; tt--) {
        unsigned int t = tt - 1u;
        unsigned int hl = 1u << t;
        unsigned int twshift = log_n - s0 - t - 1u;
        bool unit = (s0 | t) == 0u;
        for (unsigned int bfy = tid; bfy < halves; bfy += tgsz) {
            unsigned int jm = bfy & (hl - 1u);
            unsigned int lo = ((bfy >> t) << (t + 1u)) | jm;
            unsigned int hi = lo + hl;
            BlsFr u = sh[lo];
            BlsFr v = sh[hi];
            BlsFr d = bls_fr_sub(u, v);
            if (!unit) {
                d = bls_fr_mul(d, tw[(low + (jm << s0)) << twshift]);
            }
            sh[lo] = bls_fr_add(u, v);
            sh[hi] = d;
        }
        __syncthreads();
    }
}

// One batch of passes in place on `a`, slice strided by 2^s0. The join epilogue writes
// H = join_a * join_b - this in standard form (the MSM's scalars) to h_std, and never
// writes `a`; JOIN_MONT writes it in Montgomery form, and STD writes the block back to `a`
// in standard form. Dynamic shared memory: 2^k BlsFr.
extern "C" __global__ void bls_ntt_pass(
    BlsFr* a,
    const BlsFr* tw_inv,
    const BlsFr* tw,
    const BlsFr* ptab,
    const BlsFr* join_a,
    const BlsFr* join_b,
    BlsFr* h_std,
    BlsNttParams p)
{
    extern __shared__ unsigned int bls_ntt_words[];
    BlsFr* sh = (BlsFr*)bls_ntt_words;
    unsigned int tg = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int tgsz = blockDim.x;
    unsigned int blk = 1u << p.k;
    unsigned int low = tg & ((1u << p.s0) - 1u);
    unsigned int high = tg >> p.s0;
    unsigned int base = low + (high << (p.s0 + p.k));

    for (unsigned int m = tid; m < blk; m += tgsz) {
        sh[m] = a[base + (m << p.s0)];
    }
    __syncthreads();

    if (p.dif != 0u && p.k > 0u) {
        bls_ntt_batch_dif(sh, tw_inv, p.log_n, p.s0, p.k, low, tid, tgsz);
    }
    if (p.scale_mode == BLS_SCALE_TABLE) {
        for (unsigned int m = tid; m < blk; m += tgsz) {
            sh[m] = bls_fr_mul(sh[m], ptab[base + (m << p.s0)]);
        }
        __syncthreads();
    }
    if (p.dit != 0u && p.k > 0u) {
        bls_ntt_batch_dit(sh, tw, p.log_n, p.s0, p.k, low, tid, tgsz);
    }

    for (unsigned int m = tid; m < blk; m += tgsz) {
        unsigned int i = base + (m << p.s0);
        if (p.store_mode == BLS_STORE_JOIN) {
            h_std[i] = bls_fr_from_mont(bls_fr_sub(bls_fr_mul(join_a[i], join_b[i]), sh[m]));
        } else if (p.store_mode == BLS_STORE_JOIN_MONT) {
            h_std[i] = bls_fr_sub(bls_fr_mul(join_a[i], join_b[i]), sh[m]);
        } else if (p.store_mode == BLS_STORE_STD) {
            a[i] = bls_fr_from_mont(sh[m]);
        } else {
            a[i] = sh[m];
        }
    }
}

#endif // G16_BLS_STAGES_CU
