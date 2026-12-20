// BLS12-381 ceremony kernels: scalar multiplication of many points by many scalars, and
// the passes of the inverse FFT over G1 and G2.
//
// Compiled after the emitted prelude (snarkrs_gpu_layout::bls12_381::emit), field, G1 and
// G2. Every scalar arrives split on the host as the CPU's batched ladders split it
// (snarkrs_msm::bls12_381::batch::BatchCurve), 8 little-endian words. On G1 that is along
// the GLV eigenvalue lambda = z^2 - 1: k = k1 + k2 lambda, both halves below 2^128, k1's
// four words then k2's. A G1 product is then
//
//   sum_w 2^(4w) (d1_w P + d2_w phi(P)),   phi(X, Y, ZZ, ZZZ) = (beta X, Y, ZZ, ZZZ),
//
// with d1_w, d2_w the signed 4-bit digits of the halves (CPU MSM's recoding: 33 windows
// over 129 bits, digits in [-8, 8]) out of one table of P, 2P .. 8P. phi is multiplication
// by lambda only on the prime-order subgroup, so the host checks every input point there
// first. 132 doublings and at most 66 additions a product, against 255 and 64 for the
// plain 4-bit window. On G2 it is k's four base-z digits, two words each, through psi (see
// the G2 `bcer_windows`): 68 doublings and at most 68 additions.
//
// Few point-operation call sites on purpose (one table addition, one doubling, one
// window addition per kernel body): each inlines a whole formula, and G2's are long.

#ifndef G16_BLS_CEREMONY_METAL
#define G16_BLS_CEREMONY_METAL

constant uint BLS_CER_WINDOW = 4u;
constant uint BLS_CER_WINDOWS = 33u;
constant uint BLS_CER_TABLE = 8u;
constant uint BLS_CER_WINDOWS_G2 = 17u;

// Mirrors bls12_381::ceremony::CerParams.
struct BlsCerParams {
    uint n;         // products (or butterflies) in this dispatch
    uint first;     // index of the first
    uint span;      // a pass's butterflies per group, 2^(exp - 1)
    uint tw_off;    // where a pass's twiddles start in `scalars`
    uint scaled;    // whether a pass multiplies `lo` too, by scalars[tw_off + span]
    uint hi;        // a product's windows in this dispatch, [lo, hi)
    uint lo;
    uint side;      // which product of a pass's butterfly: 0 w_t hi, 1 s lo
};

static_assert(sizeof(BlsCerParams) == 32, "BlsCerParams must match ceremony::CerParams");

// Digit w of the width-4 signed recoding of the 128-bit half at k[0..4]: the raw window,
// less 16 when its top bit is set, plus the bit below the window.
inline int bls_cer_digit(thread const uint* k, uint w)
{
    uint off = w * BLS_CER_WINDOW;
    uint b = 0u;
    if (off < 128u) {
        uint word = off >> 5u;
        uint sh = off & 31u;
        b = (k[word] >> sh) & 15u;
        if (sh > 28u && word + 1u < 4u) {
            b |= (k[word + 1u] << (32u - sh)) & 15u;
        }
    }
    int d = int(b) - int((b >> 3u) << 4u);
    if (off != 0u && off <= 128u) {
        uint o = off - 1u;
        d += int((k[o >> 5u] >> (o & 31u)) & 1u);
    }
    return d;
}

// ---------------------------------------------------------------------------
// The group surface: one name per operation for both groups.
// ---------------------------------------------------------------------------

inline BlsG1Xyzz bcer_add(BlsG1Xyzz a, BlsG1Xyzz b) { return bls_g1_add(a, b); }
inline BlsG1Xyzz bcer_dbl(BlsG1Xyzz a) { return bls_g1_dbl(a); }
inline BlsG1Xyzz bcer_zero(BlsG1Xyzz) { return bls_g1_zero(); }
inline BlsG1Xyzz bcer_neg(BlsG1Xyzz a) { return bls_g1_neg(a); }
inline BlsG1Xyzz bcer_endo(BlsG1Xyzz a, BlsFq beta) { a.x = bls_fq_mul(a.x, beta); return a; }
inline BlsG1Xyzz bcer_from_affine(BlsG1Aff p) { return bls_g1_from_affine(p); }

inline BlsG2Xyzz bcer_add(BlsG2Xyzz a, BlsG2Xyzz b) { return bls_g2_add(a, b); }
inline BlsG2Xyzz bcer_dbl(BlsG2Xyzz a) { return bls_g2_dbl(a); }
inline BlsG2Xyzz bcer_zero(BlsG2Xyzz) { return bls_g2_zero(); }
inline BlsG2Xyzz bcer_neg(BlsG2Xyzz a) { return bls_g2_neg(a); }
inline BlsG2Xyzz bcer_from_affine(BlsG2Aff p) { return bls_g2_from_affine(p); }

// Mirrors bls12_381::ceremony::CerConsts: G1's GLV beta, and psi's constants on G2.
struct BlsCerConsts {
    BlsFq beta;
    BlsFq cx;
    BlsFq2 cy;
};

static_assert(sizeof(BlsCerConsts) == 192, "BlsCerConsts must match ceremony::CerConsts");

inline BlsFq2 bcer_conj(BlsFq2 a) { a.c1 = bls_fq_neg(a.c1); return a; }

// psi on XYZZ: (conj(X) cx u, conj(Y) cy, conj(ZZ), conj(ZZZ)), the CPU's `psi` on the
// affine point X/ZZ, Y/ZZZ, since the Frobenius is a field automorphism.
inline BlsG2Xyzz bcer_psi(BlsG2Xyzz a, constant BlsCerConsts& cc)
{
    BlsG2Xyzz r;
    r.x.c0 = bls_fq_mul(a.x.c1, cc.cx);
    r.x.c1 = bls_fq_mul(a.x.c0, cc.cx);
    r.y = bls_fq2_mul(bcer_conj(a.y), cc.cy);
    r.zz = bcer_conj(a.zz);
    r.zzz = bcer_conj(a.zzz);
    return r;
}

// P, 2P .. 8P, the table a product's windows read.
template <typename X>
inline void bcer_table(X p, thread X* tab)
{
    tab[0] = p;
    for (uint j = 1u; j < BLS_CER_TABLE; j++) {
        tab[j] = bcer_add(tab[j - 1u], p);
    }
}

// Windows [lo, hi) of k P on G1 onto `acc`, from the top one down, k split along lambda as
// above at k[0..8] and `tab` P's table: the whole product from the identity over
// [0, BLS_CER_WINDOWS).
inline BlsG1Xyzz bcer_windows(thread const BlsG1Xyzz* tab, BlsG1Xyzz acc, thread const uint* k,
                              constant BlsCerConsts& cc, uint hi, uint lo)
{
    for (int w = int(hi) - 1; w >= int(lo); w--) {
        for (uint i = 0u; i < BLS_CER_WINDOW; i++) {
            acc = bcer_dbl(acc);
        }
        for (uint h = 0u; h < 2u; h++) {
            int d = bls_cer_digit(k + 4u * h, uint(w));
            if (d == 0) {
                continue;
            }
            BlsG1Xyzz q = tab[uint(abs(d)) - 1u];
            if (h == 1u) {
                q = bcer_endo(q, cc.beta);
            }
            if (d < 0) {
                q = bcer_neg(q);
            }
            acc = bcer_add(acc, q);
        }
    }
    return acc;
}

inline uint bcer_window_count(BlsG1Xyzz) { return BLS_CER_WINDOWS; }

// Windows [lo, hi) of k P on G2 onto `acc`, k as its four base-z digits (the CPU's
// BatchCurve split), two words each at k[0..8]: [z^d] P = (-1)^d psi^d(P), so a product is
// 17 windows over 65 bits of four digits out of one table, psi applied to the entry, 68
// doublings to the plain GLV's 132.
inline BlsG2Xyzz bcer_windows(thread const BlsG2Xyzz* tab, BlsG2Xyzz acc, thread const uint* k,
                              constant BlsCerConsts& cc, uint hi, uint lo)
{
    for (int w = int(hi) - 1; w >= int(lo); w--) {
        for (uint i = 0u; i < BLS_CER_WINDOW; i++) {
            acc = bcer_dbl(acc);
        }
        for (uint h = 0u; h < 4u; h++) {
            uint dk[4] = {k[2u * h], k[2u * h + 1u], 0u, 0u};
            int d = bls_cer_digit(dk, uint(w));
            if (d == 0) {
                continue;
            }
            BlsG2Xyzz q = tab[uint(abs(d)) - 1u];
            for (uint e = 0u; e < h; e++) {
                q = bcer_psi(q, cc);
            }
            if ((d < 0) != ((h & 1u) == 1u)) {
                q = bcer_neg(q);
            }
            acc = bcer_add(acc, q);
        }
    }
    return acc;
}

inline uint bcer_window_count(BlsG2Xyzz) { return BLS_CER_WINDOWS_G2; }

inline void bcer_load_k(device const uint* scalars, uint i, thread uint* k)
{
    for (uint t = 0u; t < 8u; t++) {
        k[t] = scalars[8u * i + t];
    }
}

// Windows [lo, hi) of out[i] = k_i P_i over affine points, i in [first, first + n), from
// the top window down: the whole product in one dispatch, or the product cut in time, a
// dispatch a run of windows, every thread of a piece in each. Between two the sum so far
// is in `out` and thread gid's table in `tabs`, which the top dispatch stores and the rest
// load: a chain of 17 G2 windows is 40 ms however few threads run it, and the device runs
// eight times the threads through an eighth of the windows in less.
template <typename A, typename X>
inline void bcer_mul_affine(device const A* pts, device const uint* scalars, device X* out,
                            device X* tabs, constant BlsCerParams& p,
                            constant BlsCerConsts& cc, uint gid)
{
    if (gid >= p.n) {
        return;
    }
    uint i = p.first + gid;
    uint k[8];
    bcer_load_k(scalars, i, k);
    X tab[BLS_CER_TABLE];
    X acc = bcer_zero(X());
    if (p.hi == bcer_window_count(acc)) {
        bcer_table(bcer_from_affine(pts[i]), tab);
        if (p.lo != 0u) {
            for (uint j = 0u; j < BLS_CER_TABLE; j++) {
                tabs[BLS_CER_TABLE * gid + j] = tab[j];
            }
        }
    } else {
        for (uint j = 0u; j < BLS_CER_TABLE; j++) {
            tab[j] = tabs[BLS_CER_TABLE * gid + j];
        }
        acc = out[i];
    }
    out[i] = bcer_windows(tab, acc, k, cc, p.hi, p.lo);
}

kernel void bls_cer_mul_g1(
    device const BlsG1Aff* pts       [[buffer(0)]],
    device const uint*     scalars   [[buffer(1)]],
    device BlsG1Xyzz*      out       [[buffer(2)]],
    constant BlsCerParams& p         [[buffer(3)]],
    constant BlsCerConsts& cc      [[buffer(4)]],
    device BlsG1Xyzz*      tabs      [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    bcer_mul_affine(pts, scalars, out, tabs, p, cc, gid);
}

kernel void bls_cer_mul_g2(
    device const BlsG2Aff* pts       [[buffer(0)]],
    device const uint*     scalars   [[buffer(1)]],
    device BlsG2Xyzz*      out       [[buffer(2)]],
    constant BlsCerParams& p         [[buffer(3)]],
    constant BlsCerConsts& cc      [[buffer(4)]],
    device BlsG2Xyzz*      tabs      [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    bcer_mul_affine(pts, scalars, out, tabs, p, cc, gid);
}

// One pass of the decimation-in-time inverse FFT from `src` into `dst`: butterfly j of
// the pass, in group g = j / span at offset t = j mod span, is
//
//   lo = src[2 span g + t], hi = src[2 span g + t + span]
//   dst at the same two places <- s lo + w_t hi, s lo - w_t hi
//
// with w_t's split at scalars[tw_off + t] (the pass's root to the t, times s on a scaled
// pass) and, on a scaled pass, s's split at scalars[tw_off + span]. A split of 1 (k1 = 1,
// k2 = 0) multiplies nothing.
//
// A dispatch is windows [lo, hi) of one of the two products, every butterfly of a piece
// in it, as `bcer_mul_affine` cuts a product in time: side 0 is w_t hi and side 1, which a
// scaled pass runs first, s lo. Between two dispatches the sum so far is in `dst` at the
// place of the product's point, which no other butterfly reads or writes, and thread
// gid's table in `tabs`. The dispatch that ends side 1 leaves s lo there; the one that
// ends side 0 writes the butterfly, its lo from `dst` on a scaled pass and from `src`
// otherwise. The top dispatch of a side reads `src` alone, so a pass is re-runnable from
// its start. Each product goes through the one inlined `bcer_table` and `bcer_windows`,
// and both outputs through one addition.
template <typename X>
inline void bcer_pass(device const X* src, device X* dst, device const uint* scalars,
                      device X* tabs, constant BlsCerParams& p, constant BlsCerConsts& cc,
                      uint gid)
{
    if (gid >= p.n) {
        return;
    }
    uint j = p.first + gid;
    uint t = j & (p.span - 1u);
    uint lo_i = ((j - t) << 1u) + t;
    uint hi_i = lo_i + p.span;
    bool second = p.side != 0u;
    uint at = second ? lo_i : hi_i;
    uint k[8];
    bcer_load_k(scalars, p.tw_off + (second ? p.span : t), k);
    bool one = k[0] == 1u;
    for (uint i = 1u; i < 8u; i++) {
        one = one && k[i] == 0u;
    }
    X v;
    if (one) {
        if (p.lo != 0u) {
            return;
        }
        v = src[at];
    } else {
        X tab[BLS_CER_TABLE];
        X acc = bcer_zero(X());
        if (p.hi == bcer_window_count(acc)) {
            bcer_table(src[at], tab);
            if (p.lo != 0u) {
                for (uint i = 0u; i < BLS_CER_TABLE; i++) {
                    tabs[BLS_CER_TABLE * gid + i] = tab[i];
                }
            }
        } else {
            for (uint i = 0u; i < BLS_CER_TABLE; i++) {
                tab[i] = tabs[BLS_CER_TABLE * gid + i];
            }
            acc = dst[at];
        }
        v = bcer_windows(tab, acc, k, cc, p.hi, p.lo);
        if (p.lo != 0u) {
            dst[at] = v;
            return;
        }
    }
    if (second) {
        dst[at] = v;
        return;
    }
    X lo = p.scaled != 0u ? dst[lo_i] : src[lo_i];
    for (uint r = 0u; r < 2u; r++) {
        dst[r == 0u ? lo_i : hi_i] = bcer_add(lo, r == 0u ? v : bcer_neg(v));
    }
}

kernel void bls_cer_pass_g1(
    device const BlsG1Xyzz* src      [[buffer(0)]],
    device const uint*      scalars  [[buffer(1)]],
    device BlsG1Xyzz*       dst      [[buffer(2)]],
    constant BlsCerParams&  p        [[buffer(3)]],
    constant BlsCerConsts& cc     [[buffer(4)]],
    device BlsG1Xyzz*       tabs     [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    bcer_pass(src, dst, scalars, tabs, p, cc, gid);
}

kernel void bls_cer_pass_g2(
    device const BlsG2Xyzz* src      [[buffer(0)]],
    device const uint*      scalars  [[buffer(1)]],
    device BlsG2Xyzz*       dst      [[buffer(2)]],
    constant BlsCerParams&  p        [[buffer(3)]],
    constant BlsCerConsts& cc     [[buffer(4)]],
    device BlsG2Xyzz*       tabs     [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    bcer_pass(src, dst, scalars, tabs, p, cc, gid);
}

#endif // G16_BLS_CEREMONY_METAL
