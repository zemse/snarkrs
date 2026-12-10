// BLS12-381 ceremony kernels for a contribution's secret scalars: k_i P_i, a point and its
// scalar a thread, with nothing that follows the scalar. The Metal backend's
// ceremony_secret.metal, kernel for kernel; see it for the reasoning.
//
// A unit of its own (bls12_381::source_secret), compiled the first time a secret key
// reaches the device: the emitted field, then each group's curve and its complete
// projective formulas (emit::complete), then this. `bls_cer_mul_*` (fft.cu), which the
// public key scale keeps, indexes a 16-entry table by the scalar's window and adds with
// formulas that branch on the identity and on equal inputs. Here:
//
// - The scalar arrives split on the host in fixed-length arithmetic
//   (snarkrs_msm::bls12_381::accel::secret::split_words), 8 little-endian words: on G1 the
//   two halves along lambda, four words each, on G2 the four base-z digits, two words each.
// - Each part is made odd (its low bit set, and the part's point taken off again at the
//   end under a mask) and read in radix 16 with every digit odd, -15 ..= 15: digit w is
//   ((part >> 4w) & 31 | 1) - 16, and the top one is always +1. So every thread runs the
//   same four doublings and one addition a part a digit: 128 doublings and 68 additions
//   on G1, 64 and 72 on G2, after the 8 additions of the table.
// - A table entry (P, 3P .. 15P) is read by scanning all eight under masks; its sign, the
//   correction's choice between the point and the identity, likewise. No address, branch
//   or loop count follows a scalar word: every `if` and loop bound below is over the
//   thread's position or a constant.
// - Additions and doublings are the complete formulas, which have no case for the
//   identity, a doubling or a cancellation.
//
// The endomorphisms are the scalar multiples only on the prime-order subgroup, which the
// host checks first. Results leave as (X : Y : Z); the host normalises them.
//
// Point operations are out-of-line, one copy a group, and the loops stay rolled, as in
// fft.cu: the unit's cold compile is NVRTC's and the driver JIT's price per byte.

#ifndef G16_BLS_SECRET_CU
#define G16_BLS_SECRET_CU

#define BLS_SEC_WINDOW 4u
#define BLS_SEC_TABLE 8u

// Mirrors bls12_381::ceremony::SecConsts: G1's GLV beta; psi's cx (of cx u) and cy on G2,
// and psi^2's factor on x (psi^2 (x, y) = (psi2 x, -y)).
struct BlsSecConsts {
    BlsFq beta;
    BlsFq cx;
    BlsFq2 cy;
    BlsFq psi2;
};

static_assert(sizeof(BlsSecConsts) == 240, "BlsSecConsts must match ceremony::SecConsts");

// All ones when a == b, zero otherwise.
__device__ __forceinline__ unsigned int bsec_eq(unsigned int a, unsigned int b)
{
    unsigned int x = a ^ b;
    return ((x | (0u - x)) >> 31u) - 1u;
}

// a where m is all ones, b where it is zero.
__device__ __forceinline__ BlsFq bsec_sel(unsigned int m, BlsFq a, BlsFq b)
{
    BlsFq r;
    for (unsigned int i = 0u; i < 12u; i++) {
        r.v[i] = b.v[i] ^ ((a.v[i] ^ b.v[i]) & m);
    }
    return r;
}

__device__ __forceinline__ BlsFq2 bsec_sel(unsigned int m, BlsFq2 a, BlsFq2 b)
{
    BlsFq2 r;
    r.c0 = bsec_sel(m, a.c0, b.c0);
    r.c1 = bsec_sel(m, a.c1, b.c1);
    return r;
}

template <typename P>
__device__ __forceinline__ P bsec_psel(unsigned int m, P a, P b)
{
    P r;
    r.x = bsec_sel(m, a.x, b.x);
    r.y = bsec_sel(m, a.y, b.y);
    r.z = bsec_sel(m, a.z, b.z);
    return r;
}

__device__ __forceinline__ BlsFq bsec_neg(BlsFq a) { return bls_fq_neg(a); }
__device__ __forceinline__ BlsFq2 bsec_neg(BlsFq2 a) { return bls_fq2_neg(a); }

// ---------------------------------------------------------------------------
// The group surface: one name per operation for both groups.
// ---------------------------------------------------------------------------

__device__ __noinline__ BlsG1Proj bsec_add(BlsG1Proj a, BlsG1Proj b) {
    return bls_g1_proj_add(a, b);
}
__device__ __noinline__ BlsG1Proj bsec_dbl(BlsG1Proj a) { return bls_g1_proj_dbl(a); }
__device__ __forceinline__ BlsG1Proj bsec_zero(BlsG1Proj) { return bls_g1_proj_zero(); }
// Parts a scalar, and digits a part.
__device__ __forceinline__ unsigned int bsec_dims(BlsG1Proj) { return 2u; }
__device__ __forceinline__ unsigned int bsec_digits(BlsG1Proj) { return 33u; }
// Whether part h's point is the negated E_h(P): never on G1.
__device__ __forceinline__ unsigned int bsec_part_neg(BlsG1Proj, unsigned int) { return 0u; }

// The affine point (x : y : 1), the identity (all zero on the wire) as (0 : 1 : 0). Which
// points are the identity is the input's, not the key's.
__device__ __forceinline__ BlsG1Proj bsec_load(BlsG1Aff p)
{
    BlsG1Proj r;
    r.x = p.x;
    r.y = p.y;
    r.z = bls_fq_one();
    unsigned int inf = bls_g1_aff_is_inf(p) ? 0xffffffffu : 0u;
    return bsec_psel(inf, bls_g1_proj_zero(), r);
}

// E_h of a table entry: phi (X : Y : Z) = (beta X : Y : Z) for the second half.
__device__ __forceinline__ BlsG1Proj bsec_endo(BlsG1Proj q, unsigned int h,
                                               const BlsSecConsts* cc)
{
    if (h == 1u) {
        q.x = bls_fq_mul(q.x, cc->beta);
    }
    return q;
}

#ifdef G16_BLS_SEC_G2
__device__ __noinline__ BlsG2Proj bsec_add(BlsG2Proj a, BlsG2Proj b) {
    return bls_g2_proj_add(a, b);
}
__device__ __noinline__ BlsG2Proj bsec_dbl(BlsG2Proj a) { return bls_g2_proj_dbl(a); }
__device__ __forceinline__ BlsG2Proj bsec_zero(BlsG2Proj) { return bls_g2_proj_zero(); }
__device__ __forceinline__ unsigned int bsec_dims(BlsG2Proj) { return 4u; }
__device__ __forceinline__ unsigned int bsec_digits(BlsG2Proj) { return 17u; }
// [z^h] P = (-1)^h psi^h (P), and psi^2 negates y: the two signs of part h.
__device__ __forceinline__ unsigned int bsec_part_neg(BlsG2Proj, unsigned int h) {
    return (h ^ (h >> 1u)) & 1u;
}

__device__ __forceinline__ BlsG2Proj bsec_load(BlsG2Aff p)
{
    BlsG2Proj r;
    r.x = p.x;
    r.y = p.y;
    r.z = bls_fq2_one();
    unsigned int inf = bls_g2_aff_is_inf(p) ? 0xffffffffu : 0u;
    return bsec_psel(inf, bls_g2_proj_zero(), r);
}

// psi^h of a table entry up to the sign of y (bsec_part_neg): psi (X : Y : Z) =
// (conj(X) cx u : conj(Y) cy : conj(Z)) for odd h, and psi^2's factor on X for h of 2
// and 3.
__device__ __forceinline__ BlsG2Proj bsec_endo(BlsG2Proj q, unsigned int h,
                                               const BlsSecConsts* cc)
{
    if ((h & 1u) != 0u) {
        BlsG2Proj r;
        r.x.c0 = bls_fq_mul(q.x.c1, cc->cx);
        r.x.c1 = bls_fq_mul(q.x.c0, cc->cx);
        r.y = bls_fq2_mul(bls_fq2_conj(q.y), cc->cy);
        r.z = bls_fq2_conj(q.z);
        q = r;
    }
    if ((h & 2u) != 0u) {
        q.x.c0 = bls_fq_mul(q.x.c0, cc->psi2);
        q.x.c1 = bls_fq_mul(q.x.c1, cc->psi2);
    }
    return q;
}
#endif

// Five bits from bit `off` of the part at k[base .. base + words), zero past its end.
// `off` is the digit's place, not the scalar's.
__device__ __forceinline__ unsigned int bsec_bits(const unsigned int* k, unsigned int base,
                                                unsigned int words, unsigned int off)
{
    unsigned int word = off >> 5u;
    unsigned int sh = off & 31u;
    unsigned int b = 0u;
    if (word < words) {
        b = k[base + word] >> sh;
        if (sh > 27u && word + 1u < words) {
            b |= k[base + word + 1u] << (32u - sh);
        }
    }
    return b & 31u;
}

// out[i] = k_i P_i over affine points, i < n.
template <typename A, typename P>
__device__ __forceinline__ void bsec_mul(const A* pts, const unsigned int* scalars, P* out,
                                         const BlsSecConsts* cc, unsigned int n)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    P zero = bsec_zero(P());
    unsigned int dims = bsec_dims(zero);
    int top = int(bsec_digits(zero)) - 1;
    unsigned int words = 8u / dims;

    unsigned int k[8];
#pragma unroll 1
    for (unsigned int t = 0u; t < 8u; t++) {
        k[t] = scalars[8u * i + t];
    }
    // An even part is recoded as itself plus one.
    unsigned int even[4];
#pragma unroll 1
    for (unsigned int h = 0u; h < dims; h++) {
        even[h] = (~k[words * h]) & 1u;
        k[words * h] |= 1u;
    }

    // P, 3P .. 15P: the first addition is the doubling the rest step by.
    P base = bsec_load(pts[i]);
    P tab[BLS_SEC_TABLE];
    P two = base;
#pragma unroll 1
    for (unsigned int j = 0u; j < BLS_SEC_TABLE; j++) {
        P a = base;
        P b = base;
        if (j != 0u) {
            a = tab[j - 1u];
            b = two;
        }
        P r = bsec_add(a, b);
        if (j == 0u) {
            two = r;
            tab[0] = base;
        } else {
            tab[j] = r;
        }
    }

    P acc = zero;
    // Digit `top` down to 0, then the corrections as digit -1.
#pragma unroll 1
    for (int w = top; w >= -1; w--) {
        if (w >= 0 && w != top) {
#pragma unroll 1
            for (unsigned int d = 0u; d < BLS_SEC_WINDOW; d++) {
                acc = bsec_dbl(acc);
            }
        }
#pragma unroll 1
        for (unsigned int h = 0u; h < dims; h++) {
            // The correction: minus the part's point where the part was even.
            unsigned int idx = 0u;
            unsigned int neg = 1u;
            unsigned int live = 0u - even[h];
            if (w >= 0) {
                live = 0xffffffffu;
                unsigned int off = (unsigned int)w * BLS_SEC_WINDOW;
                unsigned int v = bsec_bits(k, words * h, words, off) | 1u;
                // v - 16, odd in -15 ..= 15: its sign and its magnitude's table index.
                neg = ((v >> 4u) ^ 1u) & 1u;
                unsigned int m = 0u - neg;
                idx = (((v - 16u) ^ m) - m) >> 1u;
                if (w == top) {
                    idx = 0u;
                    neg = 0u;
                }
            }
            P q = tab[0];
#pragma unroll 1
            for (unsigned int e = 1u; e < BLS_SEC_TABLE; e++) {
                q = bsec_psel(bsec_eq(idx, e), tab[e], q);
            }
            q = bsec_endo(q, h, cc);
            neg ^= bsec_part_neg(zero, h);
            q.y = bsec_sel(0u - neg, bsec_neg(q.y), q.y);
            q = bsec_psel(live, q, zero);
            acc = bsec_add(acc, q);
        }
    }
    out[i] = acc;
}

// Each of `n` affine points times its split scalar, into projective `out`.
extern "C" __global__ void bls_sec_mul_g1(const BlsG1Aff* pts, const unsigned int* scalars,
                                          BlsG1Proj* out, const BlsSecConsts* cc,
                                          unsigned int n) {
    bsec_mul(pts, scalars, out, cc, n);
}

#ifdef G16_BLS_SEC_G2
extern "C" __global__ void bls_sec_mul_g2(const BlsG2Aff* pts, const unsigned int* scalars,
                                          BlsG2Proj* out, const BlsSecConsts* cc,
                                          unsigned int n) {
    bsec_mul(pts, scalars, out, cc, n);
}
#endif

#endif // G16_BLS_SECRET_CU
