// BLS12-381 group inverse FFT, the work of `ptau prepare` and `ptau convert`: radix-2
// decimation in time over a block loaded in bit-reversed order, one butterfly a thread,
// one launch a pass, then every point times 1/n. The same ladder makes the ceremony's other
// products, a point and a scalar a thread: the key scale of contribute and beacon, and
// setup's slot sums (`bls_cer_mul_*`).
//
// Concatenated after msm.cu, whose `bpt_*` overloads it calls for both groups. Each
// twiddle product is a 4-bit fixed-window ladder over the whole 255-bit standard-form
// scalar: 252 doublings and 63 additions for every thread of a warp alike, the window's
// multiple read from a 16-entry table in local memory. One out-of-line copy per group with
// its loops kept rolled: inlined into the pass kernels it took the unit's cold compile on
// a T4 from about a minute to over seven.
//
// No GLV, and no scalars folded together: the endomorphism is the scalar, and [a]([b]P) is
// [ab mod r]P, only on the prime-order subgroup, while a ptau's points are whatever its file
// holds. So the twiddles and the 1/n are applied one after the other, in the CPU's literal
// order, and this is its answer on any point.
//
// Pass e (1 to log_n) works on groups of 2^e points with h = 2^(e-1): butterfly j of a
// group takes u = a[g + j], t = [w_e^j] a[g + j + h] to u + t and u - t, where
// w_e^j = w^(j << (log_n - e)) is entry `j << (log_n - e)` of the host's table of w^k,
// k < n/2, w the inverse primitive n-th root. Then
// 1/n is a pass of its own over every point.

#ifndef G16_BLS_FFT_CU
#define G16_BLS_FFT_CU

// Mirrors bls12_381::ceremony::GfftParams.
struct BlsGfftParams {
    unsigned int log_n;
    unsigned int e;
    unsigned int pad0;
    unsigned int pad1;
};

static_assert(sizeof(BlsGfftParams) == 16, "BlsGfftParams must match ceremony::GfftParams");

__device__ __forceinline__ BlsG1Xyzz bfft_neg(BlsG1Xyzz a) { return bls_g1_neg(a); }
__device__ __forceinline__ BlsG1Xyzz bfft_load(BlsG1Aff a) { return bls_g1_from_affine(a); }
#ifdef G16_BLS_MSM_G2
__device__ __forceinline__ BlsG2Xyzz bfft_neg(BlsG2Xyzz a) { return bls_g2_neg(a); }
__device__ __forceinline__ BlsG2Xyzz bfft_load(BlsG2Aff a) { return bls_g2_from_affine(a); }
#endif

// [k] p, `k` eight little-endian words in standard form.
template <typename P>
__device__ __noinline__ P bfft_mul(P p, const unsigned int* k) {
    P table[16];
    bpt_set_zero(table[0]);
    table[1] = p;
    table[2] = bpt_dbl(p);
#pragma unroll 1
    for (unsigned int i = 3u; i < 16u; i++) {
        table[i] = bpt_add(table[i - 1u], p);
    }
    P acc;
    bpt_set_zero(acc);
#pragma unroll 1
    for (int w = 63; w >= 0; w--) {
        if (w != 63) {
            acc = bpt_dbl(acc);
            acc = bpt_dbl(acc);
            acc = bpt_dbl(acc);
            acc = bpt_dbl(acc);
        }
        unsigned int digit = (k[w >> 3] >> ((w & 7) * 4)) & 15u;
        acc = bpt_add(acc, table[digit]);
    }
    return acc;
}

template <typename P, typename A>
__device__ __forceinline__ void bfft_load_block(const A* in, P* out, unsigned int log_n) {
    unsigned int n = 1u << log_n;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) {
        return;
    }
    // `>> 32` is undefined, so a one-point block takes the uniform branch.
    unsigned int src = log_n == 0u ? 0u : (__brev(gid) >> (32u - log_n));
    out[gid] = bfft_load(in[src]);
}

template <typename P>
__device__ __forceinline__ void bfft_pass(P* a, const unsigned int* tw, BlsGfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (1u << (p.log_n - 1u))) {
        return;
    }
    unsigned int h = 1u << (p.e - 1u);
    unsigned int j = gid & (h - 1u);
    unsigned int i0 = ((gid >> (p.e - 1u)) << p.e) | j;
    unsigned int i1 = i0 + h;
    unsigned int k = j << (p.log_n - p.e);
    P u = a[i0];
    P t = a[i1];
    if (k != 0u) {
        t = bfft_mul(t, tw + 8u * k);
    }
    a[i0] = bpt_add(u, t);
    a[i1] = bpt_add(u, bfft_neg(t));
}

// out[i] = [k_i] in[i] for i < n, `k` eight standard-form words a point, in XYZZ.
template <typename P, typename A>
__device__ __forceinline__ void bcer_mul(const A* in, const unsigned int* k, P* out,
                                         unsigned int n) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        out[gid] = bfft_mul(bfft_load(in[gid]), k + 8u * gid);
    }
}

template <typename P>
__device__ __forceinline__ void bfft_scale(P* a, const unsigned int* s, unsigned int n) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) {
        a[gid] = bfft_mul(a[gid], s);
    }
}

// Block `log_n` from `in`, affine in natural order, to `out`, XYZZ in bit-reversed order.
extern "C" __global__ void bls_gfft_load_g1(const BlsG1Aff* in, BlsG1Xyzz* out,
                                            unsigned int log_n) {
    bfft_load_block(in, out, log_n);
}

// One pass in place.
extern "C" __global__ void bls_gfft_pass_g1(BlsG1Xyzz* a, const unsigned int* tw,
                                            BlsGfftParams p) {
    bfft_pass(a, tw, p);
}

// Every one of `n` points times the scalar at `s`, in place.
extern "C" __global__ void bls_gfft_scale_g1(BlsG1Xyzz* a, const unsigned int* s,
                                             unsigned int n) {
    bfft_scale(a, s, n);
}

// Each of `n` affine points times its scalar, into XYZZ `out`.
extern "C" __global__ void bls_cer_mul_g1(const BlsG1Aff* in, const unsigned int* k,
                                          BlsG1Xyzz* out, unsigned int n) {
    bcer_mul(in, k, out, n);
}

#ifdef G16_BLS_MSM_G2
extern "C" __global__ void bls_cer_mul_g2(const BlsG2Aff* in, const unsigned int* k,
                                          BlsG2Xyzz* out, unsigned int n) {
    bcer_mul(in, k, out, n);
}

extern "C" __global__ void bls_gfft_load_g2(const BlsG2Aff* in, BlsG2Xyzz* out,
                                            unsigned int log_n) {
    bfft_load_block(in, out, log_n);
}

extern "C" __global__ void bls_gfft_pass_g2(BlsG2Xyzz* a, const unsigned int* tw,
                                            BlsGfftParams p) {
    bfft_pass(a, tw, p);
}

extern "C" __global__ void bls_gfft_scale_g2(BlsG2Xyzz* a, const unsigned int* s,
                                             unsigned int n) {
    bfft_scale(a, s, n);
}
#endif

#endif // G16_BLS_FFT_CU
