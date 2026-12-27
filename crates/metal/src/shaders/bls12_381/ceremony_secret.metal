// BLS12-381 ceremony kernels for a contribution's secret scalars: k_i P_i, a point and its
// scalar a thread, with nothing that follows the scalar.
//
// Compiled after the emitted prelude (snarkrs_gpu_layout::bls12_381::emit): field, then
// each group's curve and its complete projective formulas (emit::complete). The CPU's
// constant-time ladder (snarkrs_msm::bls12_381::batch::secret) on a device:
//
// - The scalar arrives split on the host in fixed-length arithmetic
//   (snarkrs_msm::bls12_381::accel::secret::split_words), 8 little-endian words: on G1 the
//   two halves along lambda, four words each, on G2 the four base-z digits, two words each.
// - Each part is made odd (its low bit set, and the part's point taken off again at the
//   end under a mask) and read in radix 16 with every digit odd, -15 ..= 15: digit w is
//   ((part >> 4w) & 31 | 1) - 16, and the top one is always +1. So every thread runs the
//   same four doublings and one addition a part a digit: 128 doublings and 67 additions
//   on G1 (33 digits of two parts, and the two corrections, the first digit a copy), 64 and
//   71 on G2 (17 digits of four parts, and the four corrections), after the 8 additions of
//   the table.
// - A dispatch runs the digits the host names, `from` down to `until`, for all its
//   threads alike, so a ladder may be cut into several dispatches: the one of the top
//   digit leaves its table in `tabs` when it is not the last, and one that does not start
//   at the top digit reads its accumulator back from `out` and its table from there. The
//   table is the point's odd multiples, which no scalar reaches. A thread's time is what
//   bounds a command buffer's (the device runs about 2^13 threads at once, however long
//   each is), so G2's ladder goes in two.
// - A table entry (P, 3P .. 15P) is read by scanning all eight under masks; its sign, the
//   correction's choice between the point and the identity, likewise. No address, branch
//   or loop count follows a scalar word: every `if` and loop bound below is over the
//   thread's position or a constant.
// - Additions and doublings are the complete formulas of Renes, Costello and Batina, which
//   have no case for the identity, a doubling or a cancellation, so no scalar has a ladder
//   the formulas cannot run, and the CPU ladder's redo path has no twin here.
//
// The endomorphisms are the scalar multiples only on the prime-order subgroup, which the
// host checks first. Results leave as (X : Y : Z); the host normalises them.
//
// Few point-operation call sites, as in ceremony.metal: one addition for the table, one
// doubling and one addition for the ladder.

#ifndef G16_BLS_CEREMONY_SECRET_METAL
#define G16_BLS_CEREMONY_SECRET_METAL

constant uint BLS_SEC_WINDOW = 4u;
constant uint BLS_SEC_TABLE = 8u;

// Mirrors bls12_381::ceremony::secret::SecParams.
struct BlsSecParams {
    uint n;         // products in this dispatch
    uint first;     // index of the first
    int from;       // the first digit of this dispatch, the top one or below
    int until;      // the last, -1 the corrections
};

static_assert(sizeof(BlsSecParams) == 16, "BlsSecParams must match secret::SecParams");

// Mirrors bls12_381::ceremony::secret::SecConsts: G1's GLV beta; psi's cx (of cx u) and cy
// on G2, and psi^2's factor on x (psi^2 (x, y) = (psi2 x, -y)).
struct BlsSecConsts {
    BlsFq beta;
    BlsFq cx;
    BlsFq2 cy;
    BlsFq psi2;
};

static_assert(sizeof(BlsSecConsts) == 240, "BlsSecConsts must match secret::SecConsts");

// All ones when a == b, zero otherwise.
inline uint bsec_eq(uint a, uint b)
{
    uint x = a ^ b;
    return ((x | (0u - x)) >> 31u) - 1u;
}

// a where m is all ones, b where it is zero.
inline BlsFq bsec_sel(uint m, BlsFq a, BlsFq b)
{
    BlsFq r;
    for (uint i = 0u; i < 12u; i++) {
        r.v[i] = b.v[i] ^ ((a.v[i] ^ b.v[i]) & m);
    }
    return r;
}

inline BlsFq2 bsec_sel(uint m, BlsFq2 a, BlsFq2 b)
{
    BlsFq2 r;
    r.c0 = bsec_sel(m, a.c0, b.c0);
    r.c1 = bsec_sel(m, a.c1, b.c1);
    return r;
}

template <typename P>
inline P bsec_psel(uint m, P a, P b)
{
    P r;
    r.x = bsec_sel(m, a.x, b.x);
    r.y = bsec_sel(m, a.y, b.y);
    r.z = bsec_sel(m, a.z, b.z);
    return r;
}

inline BlsFq bsec_neg(BlsFq a) { return bls_fq_neg(a); }
inline BlsFq2 bsec_neg(BlsFq2 a) { return bls_fq2_neg(a); }

// ---------------------------------------------------------------------------
// The group surface: one name per operation for both groups.
// ---------------------------------------------------------------------------

inline BlsG1Proj bsec_add(BlsG1Proj a, BlsG1Proj b) { return bls_g1_proj_add(a, b); }
inline BlsG1Proj bsec_dbl(BlsG1Proj a) { return bls_g1_proj_dbl(a); }
inline BlsG1Proj bsec_zero(BlsG1Proj) { return bls_g1_proj_zero(); }
// Parts a scalar, and digits a part.
inline uint bsec_dims(BlsG1Proj) { return 2u; }
inline uint bsec_digits(BlsG1Proj) { return 33u; }
// Whether part h's point is the negated E_h(P): never on G1.
inline uint bsec_part_neg(BlsG1Proj, uint) { return 0u; }

// The affine point (x : y : 1), the identity (all zero on the wire) as (0 : 1 : 0). Which
// points are the identity is the input's, not the key's.
inline BlsG1Proj bsec_load(BlsG1Aff p)
{
    BlsG1Proj r;
    r.x = p.x;
    r.y = p.y;
    r.z = bls_fq_one();
    uint inf = bls_g1_aff_is_inf(p) ? 0xffffffffu : 0u;
    return bsec_psel(inf, bls_g1_proj_zero(), r);
}

// E_h of a table entry: phi (X : Y : Z) = (beta X : Y : Z) for the second half.
inline BlsG1Proj bsec_endo(BlsG1Proj q, uint h, constant BlsSecConsts& cc)
{
    if (h == 1u) {
        q.x = bls_fq_mul(q.x, cc.beta);
    }
    return q;
}

inline BlsG2Proj bsec_add(BlsG2Proj a, BlsG2Proj b) { return bls_g2_proj_add(a, b); }
inline BlsG2Proj bsec_dbl(BlsG2Proj a) { return bls_g2_proj_dbl(a); }
inline BlsG2Proj bsec_zero(BlsG2Proj) { return bls_g2_proj_zero(); }
inline uint bsec_dims(BlsG2Proj) { return 4u; }
inline uint bsec_digits(BlsG2Proj) { return 17u; }
// [z^h] P = (-1)^h psi^h (P), and psi^2 negates y: the two signs of part h.
inline uint bsec_part_neg(BlsG2Proj, uint h) { return (h ^ (h >> 1u)) & 1u; }

inline BlsG2Proj bsec_load(BlsG2Aff p)
{
    BlsG2Proj r;
    r.x = p.x;
    r.y = p.y;
    r.z = bls_fq2_one();
    uint inf = bls_g2_aff_is_inf(p) ? 0xffffffffu : 0u;
    return bsec_psel(inf, bls_g2_proj_zero(), r);
}

// psi^h of a table entry up to the sign of y (bsec_part_neg): psi (X : Y : Z) =
// (conj(X) cx u : conj(Y) cy : conj(Z)) for odd h, and psi^2's factor on X for h of 2
// and 3.
inline BlsG2Proj bsec_endo(BlsG2Proj q, uint h, constant BlsSecConsts& cc)
{
    if ((h & 1u) != 0u) {
        BlsG2Proj r;
        r.x.c0 = bls_fq_mul(q.x.c1, cc.cx);
        r.x.c1 = bls_fq_mul(q.x.c0, cc.cx);
        r.y = bls_fq2_mul(bls_fq2_conj(q.y), cc.cy);
        r.z = bls_fq2_conj(q.z);
        q = r;
    }
    if ((h & 2u) != 0u) {
        q.x.c0 = bls_fq_mul(q.x.c0, cc.psi2);
        q.x.c1 = bls_fq_mul(q.x.c1, cc.psi2);
    }
    return q;
}

// Five bits from bit `off` of the part at k[base .. base + words), zero past its end.
// `off` is the digit's place, not the scalar's.
inline uint bsec_bits(thread const uint* k, uint base, uint words, uint off)
{
    uint word = off >> 5u;
    uint sh = off & 31u;
    uint b = 0u;
    if (word < words) {
        b = k[base + word] >> sh;
        if (sh > 27u && word + 1u < words) {
            b |= k[base + word + 1u] << (32u - sh);
        }
    }
    return b & 31u;
}

// out[i] = k_i P_i over affine points, i in [first, first + n). A ladder in one dispatch
// touches no `tabs`.
template <typename A, typename P>
inline void bsec_mul(device const A* pts, device const uint* scalars, device P* out,
                     device P* tabs, constant BlsSecParams& p, constant BlsSecConsts& cc,
                     uint gid)
{
    if (gid >= p.n) {
        return;
    }
    uint i = p.first + gid;
    P zero = bsec_zero(P());
    uint dims = bsec_dims(zero);
    int top = int(bsec_digits(zero)) - 1;
    uint words = 8u / dims;

    uint k[8];
    for (uint t = 0u; t < 8u; t++) {
        k[t] = scalars[8u * i + t];
    }
    // An even part is recoded as itself plus one.
    uint even[4];
    for (uint h = 0u; h < dims; h++) {
        even[h] = (~k[words * h]) & 1u;
        k[words * h] |= 1u;
    }

    // P, 3P .. 15P: the first addition is the doubling the rest step by. Built by the
    // dispatch of the top digit, which keeps it for the others when there are any.
    P tab[BLS_SEC_TABLE];
    if (p.from == top) {
        P base = bsec_load(pts[i]);
        P two = base;
        for (uint j = 0u; j < BLS_SEC_TABLE; j++) {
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
        if (p.until != -1) {
            for (uint j = 0u; j < BLS_SEC_TABLE; j++) {
                tabs[BLS_SEC_TABLE * i + j] = tab[j];
            }
        }
    } else {
        for (uint j = 0u; j < BLS_SEC_TABLE; j++) {
            tab[j] = tabs[BLS_SEC_TABLE * i + j];
        }
    }

    // The accumulator of the dispatch before this one, unless this one starts the ladder.
    P acc = zero;
    if (p.from != top) {
        acc = out[i];
    }
    // Digit `top` down to 0, then the corrections as digit -1: this dispatch's share.
    for (int w = p.from; w >= p.until; w--) {
        if (w >= 0 && w != top) {
            for (uint d = 0u; d < BLS_SEC_WINDOW; d++) {
                acc = bsec_dbl(acc);
            }
        }
        for (uint h = 0u; h < dims; h++) {
            // The correction: minus the part's point where the part was even.
            uint idx = 0u;
            uint neg = 1u;
            uint live = 0u - even[h];
            if (w >= 0) {
                live = 0xffffffffu;
                uint v = bsec_bits(k, words * h, words, uint(w) * BLS_SEC_WINDOW) | 1u;
                // v - 16, odd in -15 ..= 15: its sign and its magnitude's table index.
                neg = ((v >> 4u) ^ 1u) & 1u;
                uint m = 0u - neg;
                idx = (((v - 16u) ^ m) - m) >> 1u;
                if (w == top) {
                    idx = 0u;
                    neg = 0u;
                }
            }
            P q = tab[0];
            for (uint e = 1u; e < BLS_SEC_TABLE; e++) {
                q = bsec_psel(bsec_eq(idx, e), tab[e], q);
            }
            q = bsec_endo(q, h, cc);
            neg ^= bsec_part_neg(zero, h);
            q.y = bsec_sel(0u - neg, bsec_neg(q.y), q.y);
            q = bsec_psel(live, q, zero);
            // The ladder's first term is the point itself.
            if (w == top && h == 0u) {
                acc = q;
            } else {
                acc = bsec_add(acc, q);
            }
        }
    }
    out[i] = acc;
}

kernel void bls_sec_mul_g1(
    device const BlsG1Aff* pts       [[buffer(0)]],
    device const uint*     scalars   [[buffer(1)]],
    device BlsG1Proj*      out       [[buffer(2)]],
    constant BlsSecParams& p         [[buffer(3)]],
    constant BlsSecConsts& cc        [[buffer(4)]],
    device BlsG1Proj*      tabs      [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    bsec_mul(pts, scalars, out, tabs, p, cc, gid);
}

kernel void bls_sec_mul_g2(
    device const BlsG2Aff* pts       [[buffer(0)]],
    device const uint*     scalars   [[buffer(1)]],
    device BlsG2Proj*      out       [[buffer(2)]],
    constant BlsSecParams& p         [[buffer(3)]],
    constant BlsSecConsts& cc        [[buffer(4)]],
    device BlsG2Proj*      tabs      [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    bsec_mul(pts, scalars, out, tabs, p, cc, gid);
}

#endif // G16_BLS_CEREMONY_SECRET_METAL
