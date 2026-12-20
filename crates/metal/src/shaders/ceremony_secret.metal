// BN254 ceremony kernels for a contribution's secret scalars: k_i P_i, a point and its
// scalar a thread, with nothing that follows the scalar.
//
// Compiled after msm.metal, whose field layer ends every operation on a select and whose
// `Proj<F>` formulas are complete. cer_point_mul and fft_product follow their scalar: they
// skip zero digits, index a table by the digit and add with formulas that branch on the
// identity and on equal inputs, which is why a contribution's key left the device in
// cbe46892. This is the CPU's constant-time ladder (snarkrs_msm::glv::secret) on a device:
//
// - The scalar arrives split on the host in fixed-length arithmetic
//   (snarkrs_msm::glv::secret::device::split_words): on G1 two halves along lambda, four
//   little-endian words each, on G2 four parts along phi and psi, three words each. A
//   part is its magnitude, with its sign in bit 31 of its top word.
// - Each magnitude is made odd (its low bit set, and the part's point taken off again at
//   the end under a mask) and read in radix 16 with every digit odd, -15 ..= 15: digit w
//   is ((part >> 4w) & 31 | 1) - 16, and the top one is always +1. So every thread runs
//   the same four doublings and one addition a part a digit: 128 doublings and 67
//   additions on G1 (33 digits of two parts, and the two corrections, the first digit a
//   copy), 68 and 75 on G2 (18 digits of four parts, and the four corrections), after the
//   8 additions of the table.
// - A dispatch runs the digits the host names, `from` down to `until`, for all its
//   threads alike, so a ladder may be cut into several dispatches: one that does not
//   start at the top digit reads its accumulator back from `out` and builds the table
//   again.
// - A table entry (P, 3P .. 15P) is read by scanning all eight under masks; its sign, the
//   part's sign and the correction's choice between the point and the identity, likewise.
//   No address, branch or loop count follows a scalar word: every `if` and loop bound
//   below is over the thread's position, the part number, the digit's place or a constant.
// - Additions and doublings are msm.metal's complete formulas (Renes, Costello and
//   Batina, a = 0), which have no case for the identity, a doubling or a cancellation, so
//   no scalar has a ladder the formulas cannot run, and the CPU ladder's redo path has no
//   twin here.
//
// The endomorphisms are the scalar multiples only on the prime-order subgroup, which the
// host checks first. Results leave as (X : Y : Z); the host normalises them.
//
// Few point-operation call sites, as in ceremony.metal: one addition for the table, one
// doubling and one addition for the ladder.

#ifndef G16_CEREMONY_SECRET_METAL
#define G16_CEREMONY_SECRET_METAL

constant uint SEC_WINDOW = 4u;
constant uint SEC_TABLE = 8u;

// Mirrors ceremony::secret::SecParams.
struct SecParams {
    uint n;         // products in this dispatch
    uint first;     // index of the first
    int from;       // the first digit of this dispatch, the top one or below
    int until;      // the last, -1 the corrections
};

static_assert(sizeof(SecParams) == 16, "SecParams must match secret::SecParams");

// Mirrors ceremony::secret::SecConsts: phi's factor on x in G1 and in G2, and psi's on
// x and y (psi (x, y) = (conj(x) psi_x, conj(y) psi_y)).
struct SecConsts {
    Fq beta;
    Fq beta2;
    Fq2 psi_x;
    Fq2 psi_y;
};

static_assert(sizeof(SecConsts) == 192, "SecConsts must match secret::SecConsts");

// All ones when a == b, zero otherwise.
inline uint sec_eq(uint a, uint b)
{
    uint x = a ^ b;
    return ((x | (0u - x)) >> 31u) - 1u;
}

// a where m is all ones, b where it is zero.
inline Fq sec_sel(uint m, Fq a, Fq b)
{
    Fq r;
    for (uint i = 0u; i < FQ_LIMBS; i++) {
        r.v[i] = b.v[i] ^ ((a.v[i] ^ b.v[i]) & m);
    }
    return r;
}

inline Fq2 sec_sel(uint m, Fq2 a, Fq2 b)
{
    Fq2 r;
    r.c0 = sec_sel(m, a.c0, b.c0);
    r.c1 = sec_sel(m, a.c1, b.c1);
    return r;
}

template <typename F>
inline Proj<F> sec_psel(uint m, Proj<F> a, Proj<F> b)
{
    Proj<F> r;
    r.x = sec_sel(m, a.x, b.x);
    r.y = sec_sel(m, a.y, b.y);
    r.z = sec_sel(m, a.z, b.z);
    return r;
}

// ---------------------------------------------------------------------------
// The group surface: one name per operation for both groups.
// ---------------------------------------------------------------------------

// Parts a scalar, digits a part and words a part.
inline uint sec_dims(Fq) { return 2u; }
inline uint sec_digits(Fq) { return 33u; }
inline uint sec_words(Fq) { return 4u; }
inline uint sec_dims(Fq2) { return 4u; }
inline uint sec_digits(Fq2) { return 18u; }
inline uint sec_words(Fq2) { return 3u; }

// The affine point (x : y : 1), the identity (all zero on the wire) as (0 : 1 : 0). Which
// points are the identity is the input's, not the key's.
template <typename F>
inline Proj<F> sec_load(Aff<F> p)
{
    Proj<F> r;
    r.x = p.x;
    r.y = p.y;
    f_set_one(r.z);
    uint inf = aff_is_inf(p) ? 0xffffffffu : 0u;
    return sec_psel(inf, proj_zero<F>(), r);
}

// The h-th endomorphism of a table entry: phi (X : Y : Z) = (beta X : Y : Z) for the
// second half.
inline Proj<Fq> sec_endo(Proj<Fq> q, uint h, constant SecConsts& cc)
{
    if (h == 1u) {
        q.x = fq_mul(q.x, cc.beta);
    }
    return q;
}

// The identity, phi, psi and phi psi: psi (X : Y : Z) = (conj(X) psi_x : conj(Y) psi_y :
// conj(Z)) for h of 2 and 3, and phi's factor on X for odd h.
inline Proj<Fq2> sec_endo(Proj<Fq2> q, uint h, constant SecConsts& cc)
{
    if ((h & 2u) != 0u) {
        q.x.c1 = fq_neg(q.x.c1);
        q.y.c1 = fq_neg(q.y.c1);
        q.z.c1 = fq_neg(q.z.c1);
        q.x = fq2_mul(q.x, cc.psi_x);
        q.y = fq2_mul(q.y, cc.psi_y);
    }
    if ((h & 1u) != 0u) {
        q.x.c0 = fq_mul(q.x.c0, cc.beta2);
        q.x.c1 = fq_mul(q.x.c1, cc.beta2);
    }
    return q;
}

// Five bits from bit `off` of the part at k[base .. base + words), zero past its end.
// `off` is the digit's place, not the scalar's.
inline uint sec_bits(thread const uint* k, uint base, uint words, uint off)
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

// out[i] = k_i P_i over affine points, i in [first, first + n).
template <typename F>
inline void sec_mul(device const Aff<F>* pts, device const uint* scalars, device Proj<F>* out,
                    constant SecParams& p, constant SecConsts& cc, uint gid)
{
    if (gid >= p.n) {
        return;
    }
    uint i = p.first + gid;
    Proj<F> zero = proj_zero<F>();
    uint dims = sec_dims(F());
    int top = int(sec_digits(F())) - 1;
    uint words = sec_words(F());

    uint k[12];
    for (uint t = 0u; t < dims * words; t++) {
        k[t] = scalars[dims * words * i + t];
    }
    // A part's sign leaves its top word, and an even magnitude is recoded as itself plus
    // one.
    uint sign[4];
    uint even[4];
    for (uint h = 0u; h < dims; h++) {
        sign[h] = k[words * h + words - 1u] >> 31u;
        k[words * h + words - 1u] &= 0x7fffffffu;
        even[h] = (~k[words * h]) & 1u;
        k[words * h] |= 1u;
    }

    // P, 3P .. 15P: the first addition is the doubling the rest step by.
    Proj<F> base = sec_load(pts[i]);
    Proj<F> tab[SEC_TABLE];
    Proj<F> two = base;
    for (uint j = 0u; j < SEC_TABLE; j++) {
        Proj<F> a = base;
        Proj<F> b = base;
        if (j != 0u) {
            a = tab[j - 1u];
            b = two;
        }
        Proj<F> r = pt_add(a, b);
        if (j == 0u) {
            two = r;
            tab[0] = base;
        } else {
            tab[j] = r;
        }
    }

    // The accumulator of the dispatch before this one, unless this one starts the ladder.
    Proj<F> acc = zero;
    if (p.from != top) {
        acc = out[i];
    }
    // Digit `top` down to 0, then the corrections as digit -1: this dispatch's share.
    for (int w = p.from; w >= p.until; w--) {
        if (w >= 0 && w != top) {
            for (uint d = 0u; d < SEC_WINDOW; d++) {
                acc = pt_dbl(acc);
            }
        }
        for (uint h = 0u; h < dims; h++) {
            // The correction: minus the part's point where the magnitude was even.
            uint idx = 0u;
            uint neg = 1u;
            uint live = 0u - even[h];
            if (w >= 0) {
                live = 0xffffffffu;
                uint v = sec_bits(k, words * h, words, uint(w) * SEC_WINDOW) | 1u;
                // v - 16, odd in -15 ..= 15: its sign and its magnitude's table index.
                neg = ((v >> 4u) ^ 1u) & 1u;
                uint m = 0u - neg;
                idx = (((v - 16u) ^ m) - m) >> 1u;
                if (w == top) {
                    idx = 0u;
                    neg = 0u;
                }
            }
            Proj<F> q = tab[0];
            for (uint e = 1u; e < SEC_TABLE; e++) {
                q = sec_psel(sec_eq(idx, e), tab[e], q);
            }
            q = sec_endo(q, h, cc);
            neg ^= sign[h];
            q.y = sec_sel(0u - neg, f_neg(q.y), q.y);
            q = sec_psel(live, q, zero);
            // The ladder's first term is the point itself.
            if (w == top && h == 0u) {
                acc = q;
            } else {
                acc = pt_add(acc, q);
            }
        }
    }
    out[i] = acc;
}

kernel void cer_sec_mul_g1(
    device const AffG1*  pts       [[buffer(0)]],
    device const uint*   scalars   [[buffer(1)]],
    device ProjG1*       out       [[buffer(2)]],
    constant SecParams&  p         [[buffer(3)]],
    constant SecConsts&  cc        [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    sec_mul(pts, scalars, out, p, cc, gid);
}

kernel void cer_sec_mul_g2(
    device const AffG2*  pts       [[buffer(0)]],
    device const uint*   scalars   [[buffer(1)]],
    device ProjG2*       out       [[buffer(2)]],
    constant SecParams&  p         [[buffer(3)]],
    constant SecConsts&  cc        [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    sec_mul(pts, scalars, out, p, cc, gid);
}

#endif // G16_CEREMONY_SECRET_METAL
