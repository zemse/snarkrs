// Stages 5-9: Pippenger multi-scalar multiplication over BN254 G1 and G2, in CUDA.
//
// Port of crates/metal/src/shaders/msm.metal. Same algorithm, same kernel names (bar
// msm_mont_to_std, which carries this unit's prefix, see below), same semantics, so a
// Metal-versus-CUDA number measures the hardware and the compiler and not two different
// MSMs.
//
// This file is compiled at run time by NVRTC, concatenated AFTER `bn254_fr.cuh` and
// `bn254_curve.cuh`, which supply `Fr`, the two curve fields and the point arithmetic.
// NVRTC has no filesystem, so there is no `#include` anywhere here;
// kernels::unit_msm pastes the three sources together and the `#ifndef` guards
// make that safe.
//
// WHAT THIS FILE DECIDES, AND WHY
//
// 1. BUCKET WRITE CONFLICTS ARE REMOVED BY CONSTRUCTION, NOT BY ATOMICS.
//    There is no 32-byte atomic on any GPU, so the usual `buckets[d] += P` cannot be
//    written directly. Three approaches exist in the literature: sort the (digit, point)
//    pairs, build a sparse-matrix transpose in the cuZK style, or give every thread a
//    private bucket array and merge afterwards. Private buckets are out on arithmetic
//    grounds alone: `threads * 2^(c-1)` accumulators at 128 bytes each is hundreds of
//    megabytes and the merge costs more point additions than the accumulation it
//    parallelises. Sorting the pairs is what zkonduit's Metal MSM does, on the CPU.
//
//    What is implemented here is the third shape, the cuZK one, and it is cheaper than
//    a sort because the keys are already dense small integers: count how many points
//    land in every bucket (32-bit `atomicAdd`, on plain counters, never on a field
//    element), prefix-sum the counts into row offsets, scatter each point index into its
//    bucket's run (again a 32-bit `atomicAdd`, this time on a cursor), and then give one
//    thread exclusive ownership of one bucket. That is a counting sort by bucket index,
//    O(n) rather than O(n log n), and after the scatter every bucket is written by
//    exactly one thread, so the accumulation needs no synchronisation of any kind. Order
//    within a bucket is not preserved, which does not matter because bucket accumulation
//    is commutative.
//
//    If you ever find yourself wanting an atomic on a point here, something upstream has
//    been mis-ported. Every atomic in this file is `atomicAdd` on a `u32`.
//
// 2. IN VARIABLE WORK, SCALARS 0 AND 1 NEVER REACH A BUCKET.
//    Four of the five MSMs take the witness as scalars, and in a bit-heavy circuit over
//    99% of those are 0 or 1. `msm_count` and `msm_scatter` test for both before doing
//    anything else: a zero scalar reads its 8 limbs, fails the test and exits, costing
//    the digit scan and nothing more; a one scalar is routed to `msm_ones_*`, which
//    performs exactly one mixed addition for it.
//
//    Leaving the ones in Pippenger would have been correct but pathological, and this is
//    the specific trap worth naming: the signed recoding sends every scalar equal to 1 to
//    digit +1 of window 0, so bucket (0, 0) would collect *every* one-scalar, and since
//    one thread owns one bucket that single thread would serially accumulate 100k points
//    while the other quarter-million threads sat idle. Special-casing 1 is not a
//    micro-optimisation here, it is what stops the dispatch degenerating to one thread.
//
// 3. POINTS ACCUMULATE IN XYZZ, BASES STAY AFFINE.
//    Extended Jacobian (X, Y, ZZ, ZZZ) with x = X/ZZ, y = Y/ZZZ and ZZ^3 = ZZZ^2. Mixed
//    addition (madd-2008-s) is 7M + 2S against 7M + 4S for Jacobian madd-2007-bl, and
//    the general addition (add-2008-s) is 12M + 2S against 11M + 5S, with roughly a
//    third of the field additions. Bucket accumulation is essentially all mixed
//    additions, so this is the operation that decides the kernel.
//
//    The alternative is affine batch addition, which is what rapidsnark and sppark use
//    on CPU and which is why our own CPU MSM leaves 11-19% on the table. It is not taken
//    here, for the reason given in the MSL twin: a batch inversion is three more
//    dispatches and two more passes over the bucket array per accumulation round. The
//    honest statement is that it is untested here, not that it loses.
//
//    Identity is ZZ == 0. On Metal that comes free, because a freshly allocated MTLBuffer
//    is zero-filled. ON CUDA IT DOES NOT: cudaMalloc hands back whatever was there. Every
//    count array must be run through `zero_u32` before first use, a constant-work bucket
//    array through `msm_clear_g1` / `msm_clear_g2`, and under variable work the merges
//    write every bucket row the accumulation did not (see `msm_merge_impl`). Getting this
//    wrong yields a wrong proof, not a crash, and it will look like a flaky failure. This
//    is the single most likely way to break the port, which is why it is said twice.
//
// 4. THE WINDOW REDUCTION ENDS ON THE HOST.
//    `msm_reduce_*` collapses each window's 2^(c-1) buckets to a single point through a
//    per-thread segment plus a block-level tree, so the host reads back `n_windows`
//    points per MSM and does only the Horner combination. The serial tail stays where
//    serial tails belong.
//
// CONSTANT WORK (opt in): every scalar emits in every window. Zero digits accumulate
// actual bases in dummy rows, discarded only by the mathematical reduction. Ones are
// ordinary digits. Fixed slice and fold geometry depends on n, not classification. The
// accumulation is `msm_segmented_constant_*`, which decides nothing by branching on an
// entry and adds with the complete formulas, so the instruction stream of every thread is
// the key's; the fold is written the same way and the reduce adds with the complete
// formulas. Buckets and spill slots on such a plan hold packed projective points
// (`proj_pack`). This is NOT constant time: the digit pipeline's atomics contend by
// occupancy, the addresses the stores land on are the witness's, and the host combine
// tests for the identity. NVRTC/PTX and arithmetic validation on NVIDIA are required for
// this source port.
//
// NVRTC HOUSE RULES OBSERVED HERE
//   * No `#include`, so no `uint2` and no `<cmath>`. The entry pair is a POD struct
//     declared below, and the two helpers that would otherwise come from a header (`min`,
//     `clz`) are written out, so nothing depends on which declarations NVRTC happens to
//     pre-inject. nvcc supplies both silently, which is exactly why the compile check
//     cannot be trusted to catch their absence.
//   * Every entry point is `extern "C"`. Without it NVRTC mangles the name and
//     `load_function` fails at run time with a name lookup error, not at compile time.
//   * Every conditional reduction stays a ternary. See the prelude for the measurement.
//
// COMPILE TIME IS A REAL COST HERE, MEASURED, AND IT LANDS ON THE FIRST PROOF.
// NVRTC only emits PTX; the driver then runs the same ptxas at cuModuleLoad, so whatever
// ptxas costs is paid inside `prepare`. On the T4 box, `nvcc -arch=sm_75 -cubin -Xptxas -v`
// over this unit takes about 4m50s wall, and it is all in the Fq2 instantiations:
// msm_reduce_g2 85.6 s, msm_merge_g2 24.8 s, msm_ones_g2 16.6 s, against 4.7 ms for
// msm_scan. `-Xptxas -O1` only brings the total to 3m48s, so the optimisation level is
// not the lever. The cause is that every `f_*` and `pt_*` here is `__forceinline__`, so
// `pt_mul_small<Fq2>` inlines pt_dbl and pt_add, which inline six fq_mul each, and
// msm_reduce_g2 becomes one enormous function; ptxas is superlinear in that.
//
// It is left as it is, because the mandate for this file is a faithful port and because
// the two candidate fixes are both benchmarks rather than obvious wins: mark the Fq2
// curve routines `__noinline__` (which would also cut the 255-register, stack-spilling
// G2 kernels, but pays an ABI call with a 256-byte point by value), or cache the compiled
// module on disk so only the first run ever pays. Whoever measures the prepare stage will
// find this at the top of the profile; that is the point of writing the numbers down.
//
// Register footprint at -O3, same run, for whoever sizes the launches: zero_u32 and
// msm_clear_* 6, msm_scan 17, msm_count 28, msm_scatter 30, then the point kernels at
// 122-217 for G1 and pinned at the 255 ceiling with a small stack spill for the G2 ones,
// except `msm_segmented_g2`, which `__launch_bounds__` holds to 168 (see its comment).
// 255 registers means at most 8 resident warps per SM out of 32, so those G2 kernels are
// occupancy-bound by construction and a bigger block size will not help them.

#ifndef G16_MSM_CU
#define G16_MSM_CU

// Renes, Costello and Batina (2016), algorithms 7 and 9, ported from
// metal/src/shaders/msm.metal without changing the complete formulas.
// Local to the MSM unit; shared curve/FFT arithmetic is unchanged.
template <typename F>
struct Proj {
    F x;
    F y;
    F z;
};

typedef Proj<Fq> ProjG1;
typedef Proj<Fq2> ProjG2;

// 3b for each group: 9 on G1 (y^2 = x^3 + 3), and 3 * 3 / (9 + u) on G2, the twist's
// b, in Montgomery form. Cross-checked against arkworks by the CUDA CPU field-oracle tests.
__constant__ u32 FQ2_G2_B3_C0[8] = { 0xb62e0d6au, 0x3baa927cu, 0xd1b664fdu, 0xd71e7c52u, 0xd95d4664u, 0x03873e63u, 0x082ab8f4u, 0x0e75b5b1u };
__constant__ u32 FQ2_G2_B3_C1[8] = { 0x7596fe35u, 0xaab7c666u, 0xbb6a27bau, 0x31d21a78u, 0x680401ffu, 0x85dd7297u, 0xdf39a7e9u, 0x03c52d6au };

// 9a as four additions.
__device__ __forceinline__ Fq f_mul_b3(Fq a) {
    Fq a2 = fq_add(a, a);
    Fq a4 = fq_add(a2, a2);
    Fq a8 = fq_add(a4, a4);
    return fq_add(a8, a);
}

__device__ __forceinline__ Fq2 f_mul_b3(Fq2 a) {
    Fq2 b3;
    for (u32 i = 0; i < FQ_LIMBS; i++) {
        b3.c0.v[i] = FQ2_G2_B3_C0[i];
        b3.c1.v[i] = FQ2_G2_B3_C1[i];
    }
    return fq2_mul(a, b3);
}

__device__ __forceinline__ Fq fq_select(bool take_a, Fq a, Fq b) {
    Fq out;
    for (u32 i = 0; i < FQ_LIMBS; i++) {
        out.v[i] = (take_a ? a.v[i] : b.v[i]);
    }
    return out;
}

__device__ __forceinline__ Fq2 fq2_select(bool take_a, Fq2 a, Fq2 b) {
    Fq2 out;
    out.c0 = fq_select(take_a, a.c0, b.c0);
    out.c1 = fq_select(take_a, a.c1, b.c1);
    return out;
}

__device__ __forceinline__ Fq  f_select(bool take_a, Fq a, Fq b)   { return fq_select(take_a, a, b); }
__device__ __forceinline__ Fq2 f_select(bool take_a, Fq2 a, Fq2 b) { return fq2_select(take_a, a, b); }

template <typename F>
__device__ __forceinline__ Proj<F> proj_zero() {
    Proj<F> r;
    f_set_zero(r.x);
    f_set_one(r.y);
    f_set_zero(r.z);
    return r;
}

// (X/ZZ, Y/ZZZ) = (X ZZZ : Y ZZ : ZZ ZZZ). The XYZZ identity is all zero, which maps
// to (0 : 0 : 0), not a point, so Y becomes 1 for it; the select reads what the
// products just consumed, so nothing stays live.
template <typename F>
__device__ __forceinline__ Proj<F> proj_from_xyzz(Xyzz<F> p) {
    Proj<F> r;
    r.x = f_mul(p.x, p.zzz);
    r.y = f_mul(p.y, p.zz);
    r.z = f_mul(p.zz, p.zzz);
    F one;
    f_set_one(one);
    r.y = f_select(f_is_zero(p.zz), one, r.y);
    return r;
}

// (X/Z, Y/Z) = (X Z, Y Z^2, Z^2, Z^3) in XYZZ. Z = 0 gives all zero, the XYZZ identity.
template <typename F>
__device__ __forceinline__ Xyzz<F> xyzz_from_proj(Proj<F> p) {
    Xyzz<F> r;
    r.zz = f_sqr(p.z);
    r.zzz = f_mul(r.zz, p.z);
    r.x = f_mul(p.x, p.z);
    r.y = f_mul(p.y, r.zz);
    return r;
}

// A projective point in an XYZZ slot, as the constant-work bucket and spill arrays
// hold it: no arithmetic, and the fourth coordinate is written as zero so a slot never
// keeps a previous point's residue.
template <typename F>
__device__ __forceinline__ Xyzz<F> proj_pack(Proj<F> p) {
    Xyzz<F> r;
    r.x = p.x;
    r.y = p.y;
    r.zz = p.z;
    f_set_zero(r.zzz);
    return r;
}

template <typename F>
__device__ __forceinline__ Proj<F> proj_unpack(Xyzz<F> p) {
    Proj<F> r;
    r.x = p.x;
    r.y = p.y;
    r.z = p.zz;
    return r;
}

// Algorithm 7 of the paper, a = 0: 12M + 2 products by 3b + 19 additions.
//   X3 = (X1 Y2 + X2 Y1)(Y1 Y2 - 3b Z1 Z2) - 3b (Y1 Z2 + Y2 Z1)(X1 Z2 + X2 Z1)
//   Y3 = (Y1 Y2 + 3b Z1 Z2)(Y1 Y2 - 3b Z1 Z2) + 9b X1 X2 (X1 Z2 + X2 Z1)
//   Z3 = (Y1 Z2 + Y2 Z1)(Y1 Y2 + 3b Z1 Z2) + 3 X1 X2 (X1 Y2 + X2 Y1)
template <typename F>
__device__ __forceinline__ Proj<F> pt_add(Proj<F> a, Proj<F> b) {
    F t0 = f_mul(a.x, b.x);
    F t1 = f_mul(a.y, b.y);
    F t2 = f_mul(a.z, b.z);
    F t3 = f_mul(f_add(a.x, a.y), f_add(b.x, b.y));
    t3 = f_sub(t3, f_add(t0, t1));                  // X1 Y2 + X2 Y1
    F t4 = f_mul(f_add(a.y, a.z), f_add(b.y, b.z));
    t4 = f_sub(t4, f_add(t1, t2));                  // Y1 Z2 + Y2 Z1
    F t5 = f_mul(f_add(a.x, a.z), f_add(b.x, b.z));
    t5 = f_sub(t5, f_add(t0, t2));                  // X1 Z2 + X2 Z1
    t0 = f_add(f_add(t0, t0), t0);                  // 3 X1 X2
    t2 = f_mul_b3(t2);                              // 3b Z1 Z2
    F z3 = f_add(t1, t2);                           // Y1 Y2 + 3b Z1 Z2
    t1 = f_sub(t1, t2);                             // Y1 Y2 - 3b Z1 Z2
    t5 = f_mul_b3(t5);                              // 3b (X1 Z2 + X2 Z1)
    Proj<F> r;
    r.x = f_sub(f_mul(t3, t1), f_mul(t4, t5));
    r.y = f_add(f_mul(z3, t1), f_mul(t5, t0));
    r.z = f_add(f_mul(t4, z3), f_mul(t0, t3));
    return r;
}

// Algorithm 9, a = 0: 6M + 2S + 1 product by 3b, and the identity maps to itself.
//   X3 = 2 X Y (Y^2 - 9b Z^2)
//   Y3 = (Y^2 - 9b Z^2)(Y^2 + 3b Z^2) + 24b Y^2 Z^2
//   Z3 = 8 Y^3 Z
template <typename F>
__device__ __forceinline__ Proj<F> pt_dbl(Proj<F> p) {
    F t0 = f_sqr(p.y);                              // Y^2
    F z3 = f_add(t0, t0);
    z3 = f_add(z3, z3);
    z3 = f_add(z3, z3);                             // 8 Y^2
    F t1 = f_mul(p.y, p.z);                         // Y Z
    F t2 = f_mul_b3(f_sqr(p.z));                    // 3b Z^2
    F x3 = f_mul(t2, z3);                           // 24b Y^2 Z^2
    F y3 = f_add(t0, t2);                           // Y^2 + 3b Z^2
    z3 = f_mul(t1, z3);                             // 8 Y^3 Z
    t1 = f_add(t2, t2);
    t2 = f_add(t1, t2);                             // 9b Z^2
    t0 = f_sub(t0, t2);                             // Y^2 - 9b Z^2
    y3 = f_add(f_mul(t0, y3), x3);
    t1 = f_mul(p.x, p.y);
    x3 = f_mul(t0, t1);
    Proj<F> r;
    r.x = f_add(x3, x3);
    r.y = y3;
    r.z = z3;
    return r;
}

// `pt_mul_small` on the complete formulas: only `k`, a bucket offset the key fixes,
// shapes the ladder, and an identity `p` rides it to the identity.
template <typename F>
__device__ __forceinline__ Proj<F> pt_mul_small(Proj<F> p, u32 k) {
    Proj<F> acc = proj_zero<F>();
    if (k == 0u) {
        return acc;
    }
    u32 hi = msm_hibit(k);
    for (int i = (int)hi; i >= 0; i--) {
        acc = pt_dbl(acc);
        if ((k >> (u32)i) & 1u) {
            acc = pt_add(acc, p);
        }
    }
    return acc;
}

// The reduce is written once over its point type `P`: `Xyzz<F>` with the shortcuts,
// or `Proj<F>` under constant work, where the buckets hold packed projective points
// and the window sums the host reads are XYZZ.
template <typename P>
struct PtOps;

template <typename F>
struct PtOps<Xyzz<F>> {
    static __device__ __forceinline__ Xyzz<F> zero() { return pt_zero<F>(); }
    static __device__ __forceinline__ Xyzz<F> load(Xyzz<F> p) { return p; }
    static __device__ __forceinline__ Xyzz<F> store(Xyzz<F> p) { return p; }
};

template <typename F>
struct PtOps<Proj<F>> {
    static __device__ __forceinline__ Proj<F> zero() { return proj_zero<F>(); }
    static __device__ __forceinline__ Proj<F> load(Xyzz<F> p) { return proj_unpack(p); }
    static __device__ __forceinline__ Xyzz<F> store(Proj<F> p) { return xyzz_from_proj(p); }
};


// ---------------------------------------------------------------------------
// Kernel parameters. Mirrors `msm::MsmParams` on the host, which must be `#[repr(C)]`
// with these twelve `u32` fields in this order. Passed by value: CUDA kernel arguments live
// in a small parameter space, so there is no constant buffer to bind and no
// `[[buffer(n)]]` index to keep in sync, which removes a whole class of Metal-side
// mistake. The host declares it locally and can therefore implement cudarc's `DeviceRepr`
// for it directly.
// ---------------------------------------------------------------------------

struct MsmParams {
    u32 n;           // scalars in this MSM
    u32 c;           // window width in bits
    u32 n_windows;   // ceil(255 / c)
    u32 n_buckets;   // 2^(c-1)
    u32 cap;         // entries per window, general count or n under constant work
    u32 scalar_off;  // element offset into the scalar buffer
    u32 base_off;    // element offset into the base buffer
    u32 ones_groups; // blocks in msm_ones_*; in the digit kernels, whether ones are dropped
    u32 slice_len;   // entries per thread in the segmented accumulation
    u32 slices;      // ceil(cap / slice_len), threads per window there
    u32 dummy_rows;  // constant work: zero-digit rows per window
    u32 merge_wide_min; // entries at or above which a bucket merges in msm_merge_wide_*; 0 never
    u32 reduce_groups;  // blocks per window in msm_reduce_*
};

static_assert(sizeof(MsmParams) == 52, "MsmParams must be thirteen u32 to match the host struct");

struct FoldParams {
    u32 slots;
    u32 groups;
    u32 len;
    u32 last;
};
static_assert(sizeof(FoldParams) == 16, "FoldParams must be four u32");

__device__ __forceinline__ u32 msm_dummy_row(MsmParams p, u32 w, u32 gid) {
    return p.n_windows * p.n_buckets + w * p.dummy_rows + (gid & (p.dummy_rows - 1u));
}

// The scatter entry, which is MSL's `uint2` in the twin. NVRTC has no `vector_types.h`
// and this file may not include one, so the pair is declared here as a POD struct; the
// host mirrors it as a `#[repr(C)]` pair of `u32`, since only the size and field order
// matter.
//
//   x = row  = w * n_buckets + (|digit| - 1)
//   y = (point index << 1) | (digit is negative)
//
// The row is stored rather than recomputed because the segmented accumulation walks a
// fixed-length slice of the entry array and has to discover where one bucket's run ends,
// which it cannot do from the point index alone.
struct MsmEntry {
    u32 x;
    u32 y;
};

static_assert(sizeof(MsmEntry) == 8, "MsmEntry must be two u32, the twin of MSL uint2");

// ---------------------------------------------------------------------------
// Kernels.
// ---------------------------------------------------------------------------

// One thread per word. This is not an optimisation, it is a correctness requirement on
// CUDA: cudaMalloc does not zero, and the count histogram is accumulated with atomicAdd
// on top of whatever the allocation already held. Metal gets that zeroing free from a
// fresh MTLBuffer; this backend must clear every counter array itself, every time, before
// msm_count.
extern "C" __global__ void zero_u32(u32* buf, u32 len) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < len) {
        buf[gid] = 0u;
    }
}

// Montgomery limbs (layout::PackedFr) to standard limbs (layout::PackedScalar).
// The NTT leaves H in Montgomery form on the device; Pippenger needs the integer.
// Byte-identical twin of g16_mont_to_std in pointwise.cu, and the duplication is forced by
// the unit split: unit_msm does not carry pointwise.cu. A change to fr_from_mont's callers
// is made in both. Each twin carries its unit's prefix (msm_, g16_) so a name says which
// unit it loads from; the Metal and WebGPU twins, with no unit split, keep fr_mont_to_std.
extern "C" __global__ void msm_mont_to_std(const Fr* in, Fr* out, u32 len) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < len) {
        out[gid] = fr_from_mont(in[gid]);
    }
}

// The position thread `gid` of the digit pipeline or the ones scan reads: `gid` itself,
// or under a key's live index (`indexed != 0`) the gid-th position whose base is not the
// point at infinity, which the host fixed from the key at prepare. The scalar is read at
// it and the scatter's entry names it, so the accumulation reads its base unchanged.
__device__ __forceinline__ u32 msm_source(const u32* live, u32 indexed, u32 gid) {
    return indexed != 0u ? live[gid] : gid;
}

// Stage 1 of the counting sort: how many points land in each (window, bucket).
// One thread per scalar. `counts` must have been zeroed first, see zero_u32.
extern "C" __global__ void msm_count(const u32* scalars, u32* counts, MsmParams p, const u32* live, u32 indexed) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) {
        return;
    }
    u32 s[8];
    u32 base = (p.scalar_off + msm_source(live, indexed, gid)) * 8u;
#pragma unroll
    for (u32 i = 0; i < 8u; i++) {
        s[i] = scalars[base + i];
    }
    // Variable work skips zeros and routes ones to msm_ones_*, unless the plan keeps them
    // as digits (ones_groups 0, a dense vector like H). Constant work emits every scalar
    // in every window, including zero digits.
    if (p.dummy_rows == 0u && (sc_is_zero(s) || (p.ones_groups != 0u && sc_is_one(s)))) {
        return;
    }
    for (u32 w = 0; w < p.n_windows; w++) {
        u32 mag;
        bool neg;
        sc_signed_digit(s, w, p.c, mag, neg);
        u32 row;
        if (mag != 0u) {
            row = w * p.n_buckets + (mag - 1u);
        } else if (p.dummy_rows != 0u) {
            row = msm_dummy_row(p, w, gid);
        } else {
            continue;
        }
        // A plain 32-bit atomic on a plain counter. No atomic anywhere in this file
        // touches a field element, and none ever should.
        atomicAdd(&counts[row], 1u);
    }
}

// Stage 2: exclusive prefix sum of the counts inside each window, biased by that window's
// base offset in the entry array. ONE BLOCK PER WINDOW.
//
// SCAN_TG is the shared array size, not the launch size: the host passes up to SCAN_TG
// threads and the kernel reads the real count from blockDim.x, so a smaller block still
// works. Launching more than SCAN_TG threads per block would run off the end of `tmp`.
#define SCAN_TG 256

// It also lists every row with at least `merge_wide_min` entries for msm_merge_wide_*,
// since it reads every count anyway: their number goes after the histogram, at
// counts[rows], zeroed with it, and the rows after that, in no particular order.
extern "C" __global__ void msm_scan(u32* counts, u32* cursor, MsmParams p) {
    __shared__ u32 tmp[SCAN_TG];
    u32 w = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 tcount = blockDim.x;

    u32 running = w * p.cap;
    u32 chunks = (p.n_buckets + tcount - 1u) / tcount;
    for (u32 ch = 0; ch < chunks; ch++) {
        u32 idx = ch * tcount + tid;
        u32 v = (idx < p.n_buckets) ? counts[w * p.n_buckets + idx] : 0u;
        if (p.merge_wide_min != 0u && v >= p.merge_wide_min) {
            u32 rows = p.n_windows * (p.n_buckets + p.dummy_rows);
            counts[rows + 1u + atomicAdd(&counts[rows], 1u)] = w * p.n_buckets + idx;
        }
        tmp[tid] = v;
        __syncthreads();
        // Hillis-Steele inclusive scan. The read is separated from the write by a barrier
        // on both sides, which is what makes the in-place update safe. Every thread of the
        // block reaches every barrier: the trip count depends only on tcount, which is
        // uniform, so there is no divergent __syncthreads here.
        for (u32 d = 1; d < tcount; d <<= 1) {
            u32 x = (tid >= d) ? tmp[tid - d] : 0u;
            __syncthreads();
            tmp[tid] += x;
            __syncthreads();
        }
        if (idx < p.n_buckets) {
            cursor[w * p.n_buckets + idx] = running + tmp[tid] - v;
        }
        u32 total = tmp[tcount - 1u];
        // Not decoration: this is what stops the next chunk's `tmp[tid] = v` landing
        // before a slower lane has read tmp[tcount - 1].
        __syncthreads();
        running += total;
    }
    if (tid == 0u) {
        for (u32 j = 0; j < p.dummy_rows; j++) {
            u32 row = p.n_windows * p.n_buckets + w * p.dummy_rows + j;
            cursor[row] = running;
            running += counts[row];
        }
    }
}

// Stage 3: scatter each point index into its bucket's run. One thread per scalar. The
// cursor is bumped with a relaxed 32-bit atomicAdd, so points land inside their run in an
// arbitrary order, which is fine because bucket accumulation is commutative. After this
// kernel `cursor` holds each run's END, and the run's start is `cursor - counts`.
//
// Windows `[w_lo, w_hi)` only, so the host can issue the windows in serial launches. Every
// store lands on the cache line holding its run's tail, so a launch keeps one line per
// row live, and once that set outgrows the L2 the partial lines are written back and
// refetched under the stores. MEASURED on a Tesla T4 (4 MB L2) by `variable_work_phase_timings`
// at 2^18 dense scalars, the digit pipeline: 1.9 ms at c = 8 through 10 (at most 7,936
// rows), 3.3 at c = 11 (24,576 rows), 4.8 at c = 12, 5.8 at c = 13 (81,920 rows, 10 MB
// of tails). The split is the Metal twin's `SCATTER_SPLIT_ROWS`; see `scatter_rows_for`
// in msm.rs for what this host picks.
extern "C" __global__ void msm_scatter(const u32* scalars, u32* cursor, MsmEntry* entries, MsmParams p, u32 w_lo, u32 w_hi, const u32* live, u32 indexed) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.n) {
        return;
    }
    u32 src = msm_source(live, indexed, gid);
    u32 s[8];
    u32 base = (p.scalar_off + src) * 8u;
#pragma unroll
    for (u32 i = 0; i < 8u; i++) {
        s[i] = scalars[base + i];
    }
    if (p.dummy_rows == 0u && (sc_is_zero(s) || (p.ones_groups != 0u && sc_is_one(s)))) {
        return;
    }
    for (u32 w = w_lo; w < w_hi; w++) {
        u32 mag;
        bool neg;
        sc_signed_digit(s, w, p.c, mag, neg);
        u32 row;
        if (mag != 0u) {
            row = w * p.n_buckets + (mag - 1u);
        } else if (p.dummy_rows != 0u) {
            row = msm_dummy_row(p, w, gid);
        } else {
            continue;
        }
        u32 slot = atomicAdd(&cursor[row], 1u);
        MsmEntry e;
        e.x = row;
        e.y = (src << 1) | (neg ? 1u : 0u);
        entries[slot] = e;
    }
}

// Stage 4, the simple form: one thread owns one bucket, exclusively, so there is nothing
// to synchronise. Correct, and a third of the code of the segmented form below, but the
// dispatch finishes when the fattest bucket does.
//
// MEASURED on the Metal side, and the numbers are why the segmented kernel exists. On
// js_2x2_d32 at c=11 the busiest bucket holds 11,758 entries against a mean of 17.02, a
// 691x imbalance; this kernel takes 200.99 ms for that MSM and the segmented one takes
// 8.00 ms on identical inputs. End to end over all five MSMs at the tuned window widths,
// this kernel gives 455.9 ms on js_16x16_d32 against 126.8 ms segmented.
//
// Kept so the same comparison can be re-run here rather than assumed to carry over from
// Apple silicon. The imbalance is a property of the witness and does carry over; what it
// costs is a property of the machine and does not.
template <typename F>
__device__ __forceinline__ void msm_accumulate_impl(const MsmEntry* entries,
                                                    const Aff<F>* bases,
                                                    const u32* counts,
                                                    const u32* cursor,
                                                    Xyzz<F>* buckets,
                                                    MsmParams p,
                                                    u32 gid) {
    u32 total = p.n_windows * p.n_buckets;
    if (gid >= total) {
        return;
    }
    u32 end = cursor[gid];
    u32 cnt = counts[gid];
    u32 start = end - cnt;
    Xyzz<F> acc = pt_zero<F>();
    for (u32 i = start; i < end; i++) {
        u32 e = entries[i].y;
        Aff<F> b = bases[p.base_off + (e >> 1)];
        if ((e & 1u) != 0u) {
            b.y = f_neg(b.y);
        }
        acc = pt_madd(acc, b);
    }
    // A constant-work plan's reduce reads packed projective buckets. The host never selects
    // this kernel for such a plan (G16_CUDA_MSM_LEGACY_ACC only swaps the variable-work
    // accumulation), but it stays a correct accumulation for one.
    buckets[gid] = (p.dummy_rows != 0u) ? proj_pack(proj_from_xyzz(acc)) : acc;
}

// A templated function cannot itself be `extern "C" __global__`, which is why every entry
// point below is a thin instantiating wrapper. Same pattern as the MSL twin.
extern "C" __global__ void msm_accumulate_g1(const MsmEntry* entries,
                                             const AffG1* bases,
                                             const u32* counts,
                                             const u32* cursor,
                                             PtG1* buckets,
                                             MsmParams p) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_accumulate_impl<Fq>(entries, bases, counts, cursor, buckets, p, gid);
}

extern "C" __global__ void msm_accumulate_g2(const MsmEntry* entries,
                                             const AffG2* bases,
                                             const u32* counts,
                                             const u32* cursor,
                                             PtG2* buckets,
                                             MsmParams p) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_accumulate_impl<Fq2>(entries, bases, counts, cursor, buckets, p, gid);
}

// Stage 4, the load-balanced form. This is the kernel the backend actually uses.
//
// THE PROBLEM IT SOLVES, measured rather than assumed. One thread per bucket makes
// per-thread work proportional to bucket occupancy, and occupancy is not uniform: a
// witness contains repeated values, and every copy of one value lands in the same bucket
// of every window. On js_2x2_d32 the fattest bucket holds 11,758 entries against a mean
// of 17. That single thread runs 11,758 serial mixed additions while the other 24,575
// threads finish in about 17 and then wait, and it costs 201 ms of a 253 ms MSM. On CUDA
// the shape of the problem is if anything worse: a straggler lane holds its whole warp,
// and the warp holds its registers and its slot on the SM until it retires.
//
// THE FIX, which is zkmopro's segmented SMVP adapted to our layout. Slice the entry array
// into fixed-length runs of `slice_len` and give one thread each slice, so per-thread work
// is uniform BY CONSTRUCTION rather than by hoping the digits spread. Within its slice a
// thread finds bucket boundaries by watching `entry.x` change.
//
//   * A run that neither starts at the slice's first entry nor ends at its last is
//     wholly contained here, so no other thread will ever touch that bucket, and it is
//     written straight to `buckets[row]` with no synchronisation.
//   * The first and last runs may continue into the neighbouring slices, so they are
//     written to that slice's two spill slots, tagged with their row. That is at most
//     two spills per thread, and a slice containing a single run spills once.
//
// `msm_merge_*` then adds a bucket's spills to whatever was direct-written. It only has
// to look at the slices its own run overlaps, which it computes from the run's start and
// end, so there is no search. The worst-case merge cost is `count / slice_len` additions
// for the fattest bucket, which turns the 11,758-step serial loop into about 180.
//
// `slice_len` trades the two against each other: accumulation is `slice_len` mixed
// additions per thread and the merge is `max_count / slice_len` full additions, so the
// balance point is near sqrt(max_count). 64 also keeps the thread count high enough to
// fill the machine at our smaller domains, and that half of the argument is stronger here
// than on Metal because there is more machine to fill.

__constant__ u32 MSM_NO_ROW = 0xffffffffu;

// Every bucket has to start at the identity, and on CUDA a fresh cudaMalloc is not zero,
// never mind a pooled buffer still holding the previous proof's points. Only `zz` is
// written: `pt_add`, `pt_madd` and the host conversion all test `zz` alone, and a bucket
// that is direct-written is overwritten in full anyway, so clearing the other three
// coordinates would be pure memory traffic. One thread per bucket row.
//
// A constant-work plan's buckets are packed projective points, whose identity is
// (0 : 1 : 0), so every coordinate is written there.
// THIS KERNEL IS MANDATORY HERE under constant work. A variable-work plan does not run it
// unless `G16_CUDA_MSM_FULL_CLEAR` asks: its merges start every row the accumulation did
// not write from the identity. On Metal it only matters for a reused buffer.
template <typename F>
__device__ __forceinline__ void msm_clear_impl(Xyzz<F>* buckets, MsmParams p, u32 gid) {
    if (gid < p.n_windows * (p.n_buckets + p.dummy_rows)) {
        if (p.dummy_rows != 0u) {
            buckets[gid] = proj_pack(proj_zero<F>());
            return;
        }
        F z;
        f_set_zero(z);
        buckets[gid].zz = z;
    }
}

extern "C" __global__ void msm_clear_g1(PtG1* buckets, MsmParams p) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_clear_impl<Fq>(buckets, p, gid);
}

extern "C" __global__ void msm_clear_g2(PtG2* buckets, MsmParams p) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_clear_impl<Fq2>(buckets, p, gid);
}

// One thread per slice, gid = w * slices + k. Both spill slots are written before any
// early return that can reach them, so the spill arrays need no pre-zeroing of their own;
// the bucket array still does, through msm_clear_*.
template <typename F>
__device__ __forceinline__ void msm_segmented_impl(const MsmEntry* entries,
                                                   const Aff<F>* bases,
                                                   const u32* cursor,
                                                   Xyzz<F>* buckets,
                                                   Xyzz<F>* spill_pts,
                                                   u32* spill_rows,
                                                   MsmParams p,
                                                   u32 gid) {
    u32 w = gid / p.slices;
    u32 k = gid - w * p.slices;
    if (w >= p.n_windows) {
        return;
    }
    u32 base = w * p.cap;
    // The scatter left every cursor at its run's end, so the last bucket's cursor is the
    // end of the whole window region. Slices past it are empty. A constant-work plan
    // accumulates in `msm_segmented_constant_impl` below, never here.
    u32 last = w * p.n_buckets + p.n_buckets - 1u;
    u32 used = cursor[last] - base;

    u32 head_slot = 2u * gid;
    u32 tail_slot = head_slot + 1u;
    spill_rows[head_slot] = MSM_NO_ROW;
    spill_rows[tail_slot] = MSM_NO_ROW;

    u32 lo = k * p.slice_len;
    if (lo >= used) {
        return;
    }
    u32 hi = msm_min(lo + p.slice_len, used);

    u32 cur_row = entries[base + lo].x;
    Xyzz<F> acc = pt_zero<F>();
    bool is_first_run = true;

    for (u32 i = lo; i < hi; i++) {
        MsmEntry e = entries[base + i];
        if (e.x != cur_row) {
            if (is_first_run) {
                spill_rows[head_slot] = cur_row;
                spill_pts[head_slot] = acc;
                is_first_run = false;
            } else {
                // Strictly interior: this thread is the only one that will ever see this
                // bucket, so the write needs no synchronisation and no spill slot.
                buckets[cur_row] = acc;
            }
            acc = pt_zero<F>();
            cur_row = e.x;
        }
        Aff<F> b = bases[p.base_off + (e.y >> 1)];
        if ((e.y & 1u) != 0u) {
            b.y = f_neg(b.y);
        }
        acc = pt_madd(acc, b);
    }

    // The run that ends at the slice boundary always spills, whether or not it actually
    // continues. Spilling one run that did not need to costs the merge one addition;
    // failing to spill one that did would lose it.
    if (is_first_run) {
        spill_rows[head_slot] = cur_row;
        spill_pts[head_slot] = acc;
    } else {
        spill_rows[tail_slot] = cur_row;
        spill_pts[tail_slot] = acc;
    }
}

extern "C" __global__ void msm_segmented_g1(const MsmEntry* entries,
                                            const AffG1* bases,
                                            const u32* cursor,
                                            PtG1* buckets,
                                            PtG1* spill_pts,
                                            u32* spill_rows,
                                            MsmParams p) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_segmented_impl<Fq>(entries, bases, cursor, buckets, spill_pts, spill_rows, p, gid);
}

// The G2 accumulation is `msm_segmented_impl<Fq2>` with half of its accumulator out of the
// registers. As the template instantiates it the kernel holds 255 of them, so an SM takes
// two blocks of it and a third waits its turn. Here y and zzz live in the block's shared
// memory, 16 KB a block, and `__launch_bounds__` holds ptxas to the 168 registers that let
// an SM take three: it spills 66 bytes where the template bounded the same way spills 980.
// SEG_TG is the shared arrays' length and so the block the host launches (`POINT_BLOCK`).
// MEASURED on a T4, microseconds a step of a pass against its blocks an SM, the G2 pass
// of six circuits with every slice length forced in turn, every proof verified:
//
//   blocks an SM    1    2        3         4         5         6
//   the template   50   78-86   142-165   154-169   215-240   229-250
//   this           51   75-92    92-121   146-178   182-207   193-243
//
// Four blocks an SM is not the next step. Bounded to 128 registers the same body spills
// 942 bytes and reads 135 at two blocks and 150 to 170 at four, and js_16x16_d32's proof
// 82.0 ms against 81.5: the card runs this pass at its 70 W cap with the SM clock pulled
// down under it, so warps past the ones the cap feeds buy nothing and the spills cost.
#define SEG_TG 128
#define SEG_SM_BLOCKS 3

// `pt_madd` on an accumulator whose y and zzz sit behind pointers: the same guards, the
// same products in the same order, so the same bits.
__device__ __forceinline__ void pt_madd_split(Fq2& x, Fq2* y, Fq2& zz, Fq2* zzz, AffG2 p) {
    if (aff_is_inf(p)) {
        return;
    }
    if (f_is_zero(zz)) {
        x = p.x;
        *y = p.y;
        f_set_one(zz);
        *zzz = zz;
        return;
    }
    Fq2 u2 = f_mul(p.x, zz);
    Fq2 s2 = f_mul(p.y, *zzz);
    Fq2 pp_ = f_sub(u2, x);
    Fq2 rr = f_sub(s2, *y);
    if (f_is_zero(pp_)) {
        PtG2 r = pt_zero<Fq2>();
        if (f_is_zero(rr)) {
            r = pt_dbl_affine(p);
        }
        x = r.x;
        *y = r.y;
        zz = r.zz;
        *zzz = r.zzz;
        return;
    }
    Fq2 pp = f_sqr(pp_);
    Fq2 ppp = f_mul(pp_, pp);
    Fq2 q = f_mul(x, pp);
    x = f_sub(f_sub(f_sqr(rr), ppp), f_add(q, q));
    *y = f_sub(f_mul(rr, f_sub(q, x)), f_mul(*y, ppp));
    zz = f_mul(zz, pp);
    *zzz = f_mul(*zzz, ppp);
}

extern "C" __global__ void __launch_bounds__(SEG_TG, SEG_SM_BLOCKS)
msm_segmented_g2(const MsmEntry* entries,
                 const AffG2* bases,
                 const u32* cursor,
                 PtG2* buckets,
                 PtG2* spill_pts,
                 u32* spill_rows,
                 MsmParams p) {
    __shared__ Fq2 shared_y[SEG_TG];
    __shared__ Fq2 shared_zzz[SEG_TG];
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 w = gid / p.slices;
    u32 k = gid - w * p.slices;
    if (w >= p.n_windows) {
        return;
    }
    u32 base = w * p.cap;
    u32 last = w * p.n_buckets + p.n_buckets - 1u;
    u32 used = cursor[last] - base;

    u32 head_slot = 2u * gid;
    u32 tail_slot = head_slot + 1u;
    spill_rows[head_slot] = MSM_NO_ROW;
    spill_rows[tail_slot] = MSM_NO_ROW;

    u32 lo = k * p.slice_len;
    if (lo >= used) {
        return;
    }
    u32 hi = msm_min(lo + p.slice_len, used);

    u32 cur_row = entries[base + lo].x;
    PtG2 acc = pt_zero<Fq2>();
    Fq2* y = &shared_y[threadIdx.x];
    Fq2* zzz = &shared_zzz[threadIdx.x];
    *y = acc.y;
    *zzz = acc.zzz;
    bool is_first_run = true;

    for (u32 i = lo; i < hi; i++) {
        MsmEntry e = entries[base + i];
        if (e.x != cur_row) {
            acc.y = *y;
            acc.zzz = *zzz;
            if (is_first_run) {
                spill_rows[head_slot] = cur_row;
                spill_pts[head_slot] = acc;
                is_first_run = false;
            } else {
                buckets[cur_row] = acc;
            }
            acc = pt_zero<Fq2>();
            *y = acc.y;
            *zzz = acc.zzz;
            cur_row = e.x;
        }
        AffG2 b = bases[p.base_off + (e.y >> 1)];
        if ((e.y & 1u) != 0u) {
            b.y = f_neg(b.y);
        }
        pt_madd_split(acc.x, y, acc.zz, zzz, b);
    }

    acc.y = *y;
    acc.zzz = *zzz;
    if (is_first_run) {
        spill_rows[head_slot] = cur_row;
        spill_pts[head_slot] = acc;
    } else {
        spill_rows[tail_slot] = cur_row;
        spill_pts[tail_slot] = acc;
    }
}

// The constant-work accumulation below, the fold and the reduce's constant branch are
// compiled only into the unit `kernels::unit_msm_with` assembles for constant work, which
// defines G16_MSM_CONSTANT_WORK. In the default unit they were 15.5 MB of a 46.7 MB PTX,
// and every process paid for them in `cuModuleLoad` without launching one.
#ifdef G16_MSM_CONSTANT_WORK

// Stage 4 under constant work (`p.dummy_rows != 0`): the same slices, spill slots and
// run bookkeeping as `msm_segmented_impl`, with every data-dependent decision made by a
// select rather than a branch, so a thread's instruction stream, its loads, its stores
// and its field products are the same whatever digits its slice holds. Ported from the
// MSL twin; the one difference is that no CUDA job rides another's plan, so there is no
// `skip` and no `seg_first`.
//
//   * The region is full by construction (every scalar put one entry in every window),
//     so the slice bounds come from `p.n`, not from a cursor the digits filled.
//   * Every iteration runs, `slice_len` of them, the short last slice of a window
//     included: a padded iteration re-reads the slice's last entry and adds the identity.
//   * Every iteration stores the accumulator (packed, see `proj_pack`) with its row: to
//     the head slot when the first run ends, to its bucket when an interior run ends,
//     and to the thread's own tail slot otherwise, which the end of the slice
//     overwrites. The number of stores is `slice_len + 2` per thread; which addresses
//     they hit still follows the digits (see below).
//   * The point added is the base, negated on a negative digit, and added with the
//     complete mixed formula (`pt_add_mixed`): no identity, equality or cancellation
//     shortcut remains. A padded iteration and a base at infinity, which the affine
//     encoding cannot hand the formula, keep the accumulator by select, after the
//     addition has been computed. One point-op call site in the loop, as in the fold.
//
// What this does not hide: which bucket row an entry names, so the address of each
// store and the cache lines the stores touch (a thread's sink store lands on its own
// line again and again; a bucket store on a fresh one). That is the counting sort's
// residual, the same one the digit pipeline's atomics carry, and no accumulation over
// a bucket layout removes it.
//
// Against `pt_madd` (8M + 2S, with the shortcuts) an iteration here is one complete
// mixed addition (11M + 2 products by 3b) and one store regardless of what it adds, and
// the shortcuts' savings are gone on purpose. See `CudaMsm::constant_work` for what it
// was measured to cost on a T4.

template <typename F>
__device__ __forceinline__ Proj<F> proj_select(bool take_a, Proj<F> a, Proj<F> b) {
    Proj<F> r;
    r.x = f_select(take_a, a.x, b.x);
    r.y = f_select(take_a, a.y, b.y);
    r.z = f_select(take_a, a.z, b.z);
    return r;
}

// Algorithm 8 of the paper, a = 0: 11M + 2 products by 3b + 13 additions, Algorithm 7
// with Z2 = 1 folded in. Complete for every projective `a`, the identity included, and
// every affine `b`; the affine encoding has no identity, so a base at infinity is the
// caller's select. CUDA only, which is why it sits here and not with `pt_add` in the
// block the Metal-port test compares; `check_complete` on the host pins it against
// arkworks, the doubling and cancelling cases included.
//   X3 = (X1 Y2 + X2 Y1)(Y1 Y2 - 3b Z1) - 3b (Y1 + Y2 Z1)(X1 + X2 Z1)
//   Y3 = (Y1 Y2 + 3b Z1)(Y1 Y2 - 3b Z1) + 9b X1 X2 (X1 + X2 Z1)
//   Z3 = (Y1 + Y2 Z1)(Y1 Y2 + 3b Z1) + 3 X1 X2 (X1 Y2 + X2 Y1)
template <typename F>
__device__ __forceinline__ Proj<F> pt_add_mixed(Proj<F> a, Aff<F> b) {
    F t0 = f_mul(a.x, b.x);
    F t1 = f_mul(a.y, b.y);
    F t3 = f_mul(f_add(b.x, b.y), f_add(a.x, a.y));
    t3 = f_sub(t3, f_add(t0, t1));                  // X1 Y2 + X2 Y1
    F t4 = f_add(f_mul(b.y, a.z), a.y);             // Y1 + Y2 Z1
    F y3 = f_add(f_mul(b.x, a.z), a.x);             // X1 + X2 Z1
    F x3 = f_add(t0, t0);
    t0 = f_add(x3, t0);                             // 3 X1 X2
    F t2 = f_mul_b3(a.z);                           // 3b Z1
    F z3 = f_add(t1, t2);                           // Y1 Y2 + 3b Z1
    t1 = f_sub(t1, t2);                             // Y1 Y2 - 3b Z1
    y3 = f_mul_b3(y3);                              // 3b (X1 + X2 Z1)
    x3 = f_mul(t4, y3);
    t2 = f_mul(t3, t1);
    x3 = f_sub(t2, x3);
    y3 = f_mul(y3, t0);
    t1 = f_mul(t1, z3);
    y3 = f_add(t1, y3);
    t0 = f_mul(t0, t3);
    z3 = f_mul(z3, t4);
    z3 = f_add(z3, t0);
    Proj<F> r;
    r.x = x3;
    r.y = y3;
    r.z = z3;
    return r;
}

template <typename F>
__device__ __forceinline__ void msm_segmented_constant_impl(const MsmEntry* entries,
                                                            const Aff<F>* bases,
                                                            Xyzz<F>* buckets,
                                                            Xyzz<F>* spill_pts,
                                                            u32* spill_rows,
                                                            MsmParams p,
                                                            u32 gid) {
    u32 w = gid / p.slices;
    u32 k = gid - w * p.slices;
    if (w >= p.n_windows) {
        return;
    }
    u32 head_slot = 2u * gid;
    u32 tail_slot = head_slot + 1u;
    // `cap == n` on a constant-work plan and the region holds exactly `n` entries, so
    // which slices are empty follows the key alone.
    u32 base = w * p.cap;
    u32 lo = k * p.slice_len;
    if (lo >= p.n) {
        spill_rows[head_slot] = MSM_NO_ROW;
        spill_rows[tail_slot] = MSM_NO_ROW;
        return;
    }
    u32 hi = msm_min(lo + p.slice_len, p.n);

    u32 cur_row = entries[base + lo].x;
    Proj<F> acc = proj_zero<F>();
    Proj<F> zero = proj_zero<F>();
    bool is_first_run = true;

    for (u32 i = lo; i < lo + p.slice_len; i++) {
        bool live = i < hi;
        MsmEntry e = entries[base + msm_min(i, hi - 1u)];
        // A padded iteration never starts a run.
        u32 row = live ? e.x : cur_row;
        bool boundary = row != cur_row;

        // The run that ends here, or the same bytes into this thread's tail slot. Point
        // before tag, as in `msm_segmented_impl`.
        Xyzz<F> acc_out = proj_pack(acc);
        bool to_head = boundary && is_first_run;
        bool to_bucket = boundary && !is_first_run;
        u32 slot = to_head ? head_slot : tail_slot;
        Xyzz<F>* pt_dst = to_bucket ? &buckets[cur_row] : &spill_pts[slot];
        *pt_dst = acc_out;
        spill_rows[slot] = cur_row;
        is_first_run = is_first_run && !boundary;
        acc = proj_select(boundary, zero, acc);
        cur_row = row;

        // The base, negated on a negative digit, added to the accumulator. A padded
        // iteration re-reads a base this job owns, and a base at infinity has no affine
        // form the formula could take; both keep the accumulator by select, after the sum
        // has been computed.
        Aff<F> b = bases[p.base_off + (e.y >> 1)];
        bool keep = !live || aff_is_inf(b);
        b.y = f_select((e.y & 1u) != 0u, f_neg(b.y), b.y);
        Proj<F> sum = pt_add_mixed(acc, b);
        acc = proj_select(keep, acc, sum);
    }

    // The last run: the head slot if it is also the first, the tail slot otherwise. The
    // tail slot's tag is written in either case, so the sink stores above leave nothing
    // behind: it names the run or it is empty.
    Xyzz<F> acc_out = proj_pack(acc);
    u32 slot = is_first_run ? head_slot : tail_slot;
    spill_pts[slot] = acc_out;
    spill_rows[slot] = cur_row;
    spill_rows[tail_slot] = is_first_run ? MSM_NO_ROW : cur_row;
}

extern "C" __global__ void msm_segmented_constant_g1(const MsmEntry* entries,
                                                     const AffG1* bases,
                                                     PtG1* buckets,
                                                     PtG1* spill_pts,
                                                     u32* spill_rows,
                                                     MsmParams p) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_segmented_constant_impl<Fq>(entries, bases, buckets, spill_pts, spill_rows, p, gid);
}

extern "C" __global__ void msm_segmented_constant_g2(const MsmEntry* entries,
                                                     const AffG2* bases,
                                                     PtG2* buckets,
                                                     PtG2* spill_pts,
                                                     u32* spill_rows,
                                                     MsmParams p) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_segmented_constant_impl<Fq2>(entries, bases, buckets, spill_pts, spill_rows, p, gid);
}

#endif // G16_MSM_CONSTANT_WORK

// Whether the accumulation wrote bucket `row` itself: its run lies inside one slice and is
// neither that slice's first run, which goes to the head slot, nor its last, which goes
// to the tail slot. Every other row with entries is only in spill slots, and its bucket
// holds whatever the allocation did.
__device__ __forceinline__ bool msm_row_direct(u32 start, u32 end, u32 used, MsmParams p) {
    u32 k = start / p.slice_len;
    u32 lo = k * p.slice_len;
    return (end - 1u) / p.slice_len == k && start != lo && end != msm_min(lo + p.slice_len, used);
}

// Fold each bucket's spilled partials into it. One thread per bucket row, and it looks
// only at the slices its own run overlaps, so there is no search and no atomic. The walk
// is over the two spill slots of each such slice, in order, with one `pt_add` site: a
// site per slot made this kernel twice the PTX for the same additions, and the driver
// pays for PTX at every cold start.
//
// The buckets are not cleared first. An empty row is written the identity here, a row the
// accumulation wrote is left as it is (no spill slot names it), and every other row starts
// from the identity, so this and the wide merge write every row the reduce reads.
template <typename F>
__device__ __forceinline__ void msm_merge_impl(Xyzz<F>* buckets,
                                               const Xyzz<F>* spill_pts,
                                               const u32* spill_rows,
                                               const u32* counts,
                                               const u32* cursor,
                                               MsmParams p,
                                               u32 row) {
    if (row >= p.n_windows * p.n_buckets) {
        return;
    }
    u32 cnt = counts[row];
    if (cnt == 0u) {
        F z;
        f_set_zero(z);
        buckets[row].zz = z;
        return;
    }
    if (p.merge_wide_min != 0u && cnt >= p.merge_wide_min) {
        return;
    }
    u32 w = row / p.n_buckets;
    u32 base = w * p.cap;
    u32 start = cursor[row] - cnt - base;
    u32 end = cursor[row] - base;
    u32 used = cursor[w * p.n_buckets + p.n_buckets - 1u] - base;
    if (msm_row_direct(start, end, used, p)) {
        return;
    }
    u32 k_lo = start / p.slice_len;
    u32 k_hi = (end - 1u) / p.slice_len;

    Xyzz<F> acc = pt_zero<F>();
    u32 last = 2u * (w * p.slices + k_hi) + 1u;
    for (u32 slot = 2u * (w * p.slices + k_lo); slot <= last; slot++) {
        if (spill_rows[slot] == row) {
            acc = pt_add(acc, spill_pts[slot]);
        }
    }
    buckets[row] = acc;
}

extern "C" __global__ void msm_merge_g1(PtG1* buckets,
                                        const PtG1* spill_pts,
                                        const u32* spill_rows,
                                        const u32* counts,
                                        const u32* cursor,
                                        MsmParams p) {
    u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    msm_merge_impl<Fq>(buckets, spill_pts, spill_rows, counts, cursor, p, row);
}

extern "C" __global__ void msm_merge_g2(PtG2* buckets,
                                        const PtG2* spill_pts,
                                        const u32* spill_rows,
                                        const u32* counts,
                                        const u32* cursor,
                                        MsmParams p) {
    u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    msm_merge_impl<Fq2>(buckets, spill_pts, spill_rows, counts, cursor, p, row);
}

// The wide merge, ported from the Metal twin, for buckets whose runs span many slices.
// `msm_merge_*` walks a bucket's whole slice range in one thread, which is fine while a
// run crosses one slice boundary and is the critical path once it crosses dozens. Here
// one BLOCK owns one bucket: the threads stride the slice range in parallel and a tree
// folds their partials, so the fattest bucket costs `ceil(span / MERGE_TG)` additions
// plus a log2(MERGE_TG) tree instead of `span` dependent iterations in a single lane.
//
// On the Metal side only the top window's live buckets are ever this fat, because its
// window widths run to 15 bits, so the twin points the kernel at a row range the host
// picks from the expected span. This port's host picks a width per plan
// (`window_size_for`), and a witness MSM is anything but uniform at any of them: its
// small values crowd the low windows, so one plan holds rows spanning dozens of slices
// beside thousands spanning one, and a block pays the whole tree on either. So the split is by the row's own count: a row at or
// above `merge_wide_min` entries merges here and `msm_merge_*` skips it. `msm_scan` lists
// those rows, and the blocks of this kernel stride that list, so it launches a block per
// possible wide row at most rather than one per row; the host launches it only when some
// row can reach the count. MEASURED on a T4
// (see msm.rs for the numbers and the whole-plan range they refute).
#define MERGE_TG 64

// `pt_add` out of line, for the wide merge only. Inlined at its four call sites it made
// msm_merge_wide_g2 8.96 MB and msm_merge_wide_g1 2.78 MB of PTX, 11.7 of the variable
// unit's 43.0 MB, and `cuModuleLoadData` pays for PTX at every cold start even on a warm
// cache hit (on a T4, 112 ms at 31.2 MB, 167 ms at 43.0). The wide merge runs only on
// rows spanning dozens of slices, so its additions are few.
template <typename F>
__device__ __noinline__ Xyzz<F> msm_wide_add(Xyzz<F> a, Xyzz<F> b) {
    return pt_add(a, b);
}

template <typename F>
__device__ __forceinline__ void msm_merge_wide_impl(Xyzz<F>* buckets,
                                                    const Xyzz<F>* spill_pts,
                                                    const u32* spill_rows,
                                                    const u32* counts,
                                                    const u32* cursor,
                                                    MsmParams p,
                                                    Xyzz<F>* shared,
                                                    u32 row,
                                                    u32 tid,
                                                    u32 tcount) {
    u32 cnt = counts[row];
    u32 w = row / p.n_buckets;
    u32 base = w * p.cap;
    u32 start = cursor[row] - cnt - base;
    u32 end = cursor[row] - base;
    u32 k_lo = start / p.slice_len;
    u32 k_hi = (end - 1u) / p.slice_len;

    Xyzz<F> acc = pt_zero<F>();
    for (u32 k = k_lo + tid; k <= k_hi; k += tcount) {
        u32 slot = 2u * (w * p.slices + k);
        if (spill_rows[slot] == row) {
            acc = msm_wide_add(acc, spill_pts[slot]);
        }
        if (spill_rows[slot + 1u] == row) {
            acc = msm_wide_add(acc, spill_pts[slot + 1u]);
        }
    }
    shared[tid] = acc;

    for (u32 s = 1; s < tcount; s <<= 1) {
        __syncthreads();
        if ((tid & ((s << 1) - 1u)) == 0u && tid + s < tcount) {
            shared[tid] = msm_wide_add(shared[tid], shared[tid + s]);
        }
    }
    __syncthreads();
    // A row this wide spans slices, so the accumulation never wrote its bucket.
    if (tid == 0u) {
        buckets[row] = shared[0];
    }
    // The next row of the block's stride writes `shared` again.
    __syncthreads();
}

// The rows `msm_scan` listed, a block at a time, strided over the grid. The trip count
// depends on the block alone, so every barrier inside is reached by the whole block.
template <typename F>
__device__ __forceinline__ void msm_merge_wide_rows(Xyzz<F>* buckets,
                                                    const Xyzz<F>* spill_pts,
                                                    const u32* spill_rows,
                                                    const u32* counts,
                                                    const u32* cursor,
                                                    MsmParams p,
                                                    Xyzz<F>* shared) {
    u32 rows = p.n_windows * (p.n_buckets + p.dummy_rows);
    u32 listed = counts[rows];
    for (u32 i = blockIdx.x; i < listed; i += gridDim.x) {
        msm_merge_wide_impl<F>(buckets, spill_pts, spill_rows, counts, cursor, p, shared, counts[rows + 1u + i], threadIdx.x, blockDim.x);
    }
}

extern "C" __global__ void msm_merge_wide_g1(PtG1* buckets,
                                             const PtG1* spill_pts,
                                             const u32* spill_rows,
                                             const u32* counts,
                                             const u32* cursor,
                                             MsmParams p) {
    __shared__ PtG1 shared[MERGE_TG];
    msm_merge_wide_rows<Fq>(buckets, spill_pts, spill_rows, counts, cursor, p, shared);
}

extern "C" __global__ void msm_merge_wide_g2(PtG2* buckets,
                                             const PtG2* spill_pts,
                                             const u32* spill_rows,
                                             const u32* counts,
                                             const u32* cursor,
                                             MsmParams p) {
    __shared__ PtG2 shared[MERGE_TG];
    msm_merge_wide_rows<Fq2>(buckets, spill_pts, spill_rows, counts, cursor, p, shared);
}

#ifdef G16_MSM_CONSTANT_WORK

// Fixed spill tree, ported from Metal msm_fold_impl. No occupancy-sized merge. Only
// constant-work plans fold, so the accumulator is projective and the addition complete
// (see `Proj`): an empty slot (MSM_NO_ROW) adds the identity and never starts a run, and
// costs what any point does.
//
// The run bookkeeping is the accumulation's (`msm_segmented_constant_impl`): every
// iteration stores the run (packed, no conversion) with its tag, to the head slot, to
// its bucket, or into this thread's own tail slot as a sink, and the last level sinks
// into the next level's buffers, which the host binds and never reads. Only the
// addresses follow the rows.
template <typename F>
__device__ __forceinline__ void msm_fold_impl(const Xyzz<F>* in_pts,
                                            const u32* in_rows,
                                            Xyzz<F>* out_pts,
                                            u32* out_rows,
                                            Xyzz<F>* buckets,
                                            MsmParams p,
                                            FoldParams f,
                                            u32 gid) {
    u32 m_in = f.slots;
    u32 groups = f.groups;
    u32 len = f.len;
    bool last = f.last != 0u;
    u32 w = gid / groups;
    u32 g = gid - w * groups;
    if (w >= p.n_windows) {
        return;
    }
    u32 head_slot = 2u * gid;
    u32 tail_slot = head_slot + 1u;

    u32 lo = g * len;
    u32 hi = msm_min(lo + len, m_in);
    u32 cur = MSM_NO_ROW;
    bool is_first_run = true;
    Proj<F> acc = proj_zero<F>();
    Proj<F> zero = proj_zero<F>();
    // `len` iterations in every group, the window's short last one included, so a
    // thread's additions do not depend on where it sits either.
    for (u32 i = lo; i < lo + len; i++) {
        u32 j = w * m_in + msm_min(i, hi - 1u);
        u32 r = (i < hi) ? in_rows[j] : MSM_NO_ROW;
        bool empty = r == MSM_NO_ROW;
        bool boundary = !empty && r != cur;
        bool finished = boundary && cur != MSM_NO_ROW;

        Xyzz<F> acc_out = proj_pack(acc);
        bool to_head = finished && is_first_run && !last;
        bool to_bucket = finished && !to_head;
        u32 slot = to_head ? head_slot : tail_slot;
        Xyzz<F>* pt_dst = to_bucket ? &buckets[cur] : &out_pts[slot];
        *pt_dst = acc_out;
        out_rows[slot] = cur;
        is_first_run = is_first_run && !finished;
        acc = proj_select(boundary, zero, acc);
        cur = boundary ? r : cur;

        Proj<F> q = proj_unpack(in_pts[j]);
        q = proj_select(empty, zero, q);
        acc = pt_add(acc, q);
    }

    // The last run, if any slot held one: its bucket on the last level, else the head
    // slot if it is also the first, else the tail slot. Both tags are written, so a
    // group of empty slots hands two empty slots on and the sink stores leave nothing.
    Xyzz<F> acc_out = proj_pack(acc);
    bool has_run = cur != MSM_NO_ROW;
    u32 slot = is_first_run ? head_slot : tail_slot;
    Xyzz<F>* pt_dst = (last && has_run) ? &buckets[cur] : &out_pts[slot];
    *pt_dst = acc_out;
    out_rows[slot] = has_run ? cur : MSM_NO_ROW;
    out_rows[tail_slot] = (has_run && !is_first_run) ? cur : MSM_NO_ROW;
}

extern "C" __global__ void msm_fold_g1(const PtG1* in_pts,
                                        const u32* in_rows,
                                        PtG1* out_pts,
                                        u32* out_rows,
                                        PtG1* buckets,
                                        MsmParams p,
                                        FoldParams f) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_fold_impl<Fq>(in_pts, in_rows, out_pts, out_rows, buckets, p, f, gid);
}

extern "C" __global__ void msm_fold_g2(const PtG2* in_pts,
                                        const u32* in_rows,
                                        PtG2* out_pts,
                                        u32* out_rows,
                                        PtG2* buckets,
                                        MsmParams p,
                                        FoldParams f) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    msm_fold_impl<Fq2>(in_pts, in_rows, out_pts, out_rows, buckets, p, f, gid);
}

#endif // G16_MSM_CONSTANT_WORK

// Stage 5: collapse one window's 2^(c-1) buckets to one point.
//
// The window sum is sum_j (j+1) B_j. Split the buckets into one segment per thread, at
// [lo, hi). Inside a segment the reverse running sum gives
// P = sum_j (j - lo + 1) B_j and Q = sum_j B_j in two additions per bucket, and the
// segment contributes P + lo * Q, with `lo` the window-global bucket index, so the
// identity holds no matter how the segments are carved up.
//
// That freedom is what `reduce_groups` uses, as in the Metal twin. One block per window
// is 32 blocks at c = 8 and 20 at c = 13 on a 40-SM card, and at c = 13 each thread is a
// dependent chain of 128 full additions: latency, not work. Each window is therefore
// split across `reduce_groups` blocks, each owning a contiguous chunk of its buckets and
// writing one partial to `window_sums[w * reduce_groups + g]`; the host adds the
// partials per window before its Horner combination.
//
// `lo * Q` is not a multiply on every thread's chain, which is where this kernel leaves
// the twin's G2 reduce. `pt_mul_small(run, lo)` is `c - 1` doublings and, across a warp
// whose lanes each hold a different `lo`, as many additions, ahead of a six-level tree:
// 25 dependent operations at c = 8, of which the segment is 4. Thread `t` starts at
// `lo = tg_lo + t * seg_len`, so
//
//   sum_t (P_t + lo_t Q_t) = P + seg_len * sum_k 2^k T_k + tg_lo * Q
//
// with P and Q the block's sums and T_k the sum of the Q_t whose `t` has bit k set. The
// tree carries all of them: a node of 2^l threads holds P, Q and T_0..T_(l-1), joining
// two nodes is one addition per value, each on a thread of its own, and the new T_l is
// the right node's Q, a copy. Then one thread per T_k and one for Q double their term
// while threads 0 and 1, in the other warp, add each term as its weight comes up: 17
// operations at c = 8, 20 at c = 10 and 35 at c = 13, against 25, 29 and 47. The launch
// must be a power of two of at least 8 threads, which is `reduce_threads` on the host.
//
// REDUCE_TG is the shared array size and therefore the largest block the host may launch
// at these kernels. 64 rather than 128 is an occupancy choice: at 64 the G2 array is
// 64 * 256 = 16 KB. An sm_75 SM has 64 KB of shared memory, so 16 KB per block leaves
// room for four resident blocks; 128 threads would be 32 KB and halve that. The MSL twin
// picks the same 64 off the same reasoning applied to a 32 KB threadgroup budget, which
// is a coincidence of the numbers rather than a shared derivation.
#define REDUCE_TG 64

template <typename F, typename P>
__device__ __forceinline__ void msm_reduce_impl(const Xyzz<F>* buckets,
                                                Xyzz<F>* window_sums,
                                                MsmParams p,
                                                P* shared,
                                                u32 tg,
                                                u32 tid,
                                                u32 tcount) {
    u32 w = tg / p.reduce_groups;
    u32 g = tg - w * p.reduce_groups;
    u32 chunk = (p.n_buckets + p.reduce_groups - 1u) / p.reduce_groups;
    u32 tg_lo = g * chunk;
    u32 tg_hi = msm_min(tg_lo + chunk, p.n_buckets);
    // A power of two, so the segment scaling is `sh` doublings; a thread it leaves past
    // `tg_hi` holds the identity.
    u32 per = (chunk + tcount - 1u) / tcount;
    u32 sh = (per > 1u) ? msm_hibit(per - 1u) + 1u : 0u;
    u32 seg_len = 1u << sh;
    u32 lo = tg_lo + tid * seg_len;
    u32 hi = msm_min(lo + seg_len, tg_hi);

    // `x` is this thread's P and `z` its Q.
    P x = PtOps<P>::zero();
    P z = PtOps<P>::zero();
    for (u32 j = hi; j > lo; j--) {
        z = pt_add(z, PtOps<P>::load(buckets[w * p.n_buckets + (j - 1u)]));
        x = pt_add(x, z);
    }

    // The tree. Every thread of the block reaches every barrier, and no slot is read and
    // written by two threads between two of them. A pair has three values and two slots,
    // so the first two levels keep a value in `x` and `z` and a slot carries only what
    // crosses threads; from the quads on a node's values sit in its first slots, in the
    // order P, Q, T_0, T_1, ...
    u32 levels = msm_hibit(tcount);
    for (u32 ph = 0u; ph < levels; ph++) {
        u32 m = 2u << ph;
        u32 i = tid & (m - 1u);
        bool add;
        u32 src;
        if (ph == 0u) {
            // An even thread ends with the pair's P in `x`, an odd one with its Q in `x`
            // and its T_0, the Q it came with, in `z`.
            shared[tid] = (i == 1u) ? x : z;
            add = true;
            src = tid ^ 1u;
        } else if (ph == 1u) {
            if (i != 0u) {
                shared[tid] = (i == 1u) ? z : x;
            }
            add = i != 2u;
            src = (i == 3u) ? tid - 2u : (i == 2u) ? tid : tid + 2u;
        } else {
            add = i <= ph + 1u;
            src = (i <= ph + 2u) ? tid - i + (m >> 1) + ((i == ph + 2u) ? 1u : i) : tid;
        }
        if (ph < 2u) {
            __syncthreads();
        }
        P v = shared[src];
        if (add) {
            bool aux = (ph == 0u && i == 1u) || (ph == 1u && i == 3u);
            P own = (ph >= 2u) ? shared[tid] : aux ? z : x;
            v = pt_add(own, v);
        }
        __syncthreads();
        if (ph == 0u) {
            x = v;
        } else if (ph == 1u) {
            if (i != 2u) {
                shared[(i == 3u) ? tid - 1u : tid] = v;
            }
        } else if (i <= ph + 2u) {
            shared[tid] = v;
        }
        if (ph != 0u) {
            __syncthreads();
        }
    }

    // The block's P is in slot 0, its Q in slot 1 and T_k in slot 2 + k. Thread
    // `tcount / 2 + k` doubles T_k up to its weight `seg_len << k` and the one after
    // them doubles Q through the bits of `tg_lo`; thread 0 adds each T_k to P the
    // interval after it lands, thread 1 sums the Q terms, and thread 0 takes that sum
    // last.
    u32 bits = (tg_lo != 0u) ? msm_hibit(tg_lo) + 1u : 0u;
    u32 rounds = (levels + sh > bits) ? levels + sh : bits;
    u32 last = rounds + ((tg_lo != 0u) ? 1u : 0u);
    u32 k = tid - (tcount >> 1);
    P acc = PtOps<P>::zero();
    if (tid == 0u) {
        acc = shared[0];
    } else if (k < levels) {
        acc = shared[2u + k];
    } else if (k == levels) {
        acc = shared[1];
    }
    __syncthreads();
    for (u32 it = 0u; it <= last; it++) {
        bool dbl = false;
        bool add = false;
        u32 get = 0u;
        u32 put = tcount;
        if (k < levels) {
            dbl = it != 0u && it <= k + sh;
            put = (it == k + sh) ? 2u + k : tcount;
        } else if (k == levels) {
            dbl = it != 0u && it < bits;
            put = (it < bits && ((tg_lo >> it) & 1u) != 0u) ? (it & 1u) : tcount;
        } else if (tid == 0u) {
            add = it == rounds + 1u || (it > sh && it - 1u - sh < levels);
            get = (it == rounds + 1u) ? levels + 2u : 1u + it - sh;
        } else if (tid == 1u) {
            add = it != 0u && it <= rounds && ((tg_lo >> (it - 1u)) & 1u) != 0u;
            get = (it - 1u) & 1u;
            put = (it == rounds) ? levels + 2u : tcount;
        }
        if (dbl) {
            acc = pt_dbl(acc);
        }
        if (add) {
            acc = pt_add(acc, shared[get]);
        }
        if (put != tcount) {
            shared[put] = acc;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        window_sums[tg] = PtOps<P>::store(acc);
    }
}

extern "C" __global__ void msm_reduce_g1(const PtG1* buckets, PtG1* window_sums, MsmParams p) {
    __shared__ union {
        PtG1 variable[REDUCE_TG];
        ProjG1 constant[REDUCE_TG];
    } shared;
#ifdef G16_MSM_CONSTANT_WORK
    if (p.dummy_rows != 0u) {
        msm_reduce_impl<Fq, ProjG1>(buckets, window_sums, p, shared.constant, blockIdx.x, threadIdx.x, blockDim.x);
        return;
    }
#endif
    msm_reduce_impl<Fq, PtG1>(buckets, window_sums, p, shared.variable, blockIdx.x, threadIdx.x, blockDim.x);
}

extern "C" __global__ void msm_reduce_g2(const PtG2* buckets, PtG2* window_sums, MsmParams p) {
    __shared__ union {
        PtG2 variable[REDUCE_TG];
        ProjG2 constant[REDUCE_TG];
    } shared;
#ifdef G16_MSM_CONSTANT_WORK
    if (p.dummy_rows != 0u) {
        msm_reduce_impl<Fq2, ProjG2>(buckets, window_sums, p, shared.constant, blockIdx.x, threadIdx.x, blockDim.x);
        return;
    }
#endif
    msm_reduce_impl<Fq2, PtG2>(buckets, window_sums, p, shared.variable, blockIdx.x, threadIdx.x, blockDim.x);
}

// The scalar-of-1 path: sum the bases whose scalar is exactly 1, one mixed addition each.
// Strided so consecutive lanes read consecutive scalars, which on CUDA also means a warp's
// 8-limb reads coalesce into contiguous 1 KB transactions rather than 32 scattered ones.
// Then the same block-level tree as the reduction, so the host adds only `ones_groups`
// points.
//
// In variable work this kernel is required: count and scatter drop every scalar
// equal to 1, so without it those terms are simply missing from the proof.
//
// `indexed == 2` is the gather form, the twin of Metal's msm_ones_idx_*: `live` is the
// job's run of the ascending positions whose scalar the host found to be 1, and `p.n` its
// length, so every iteration is a real addition and no scalar is loaded. A position there
// is the scalar buffer's, so its base is `p.scalar_off` back.
template <typename F>
__device__ __forceinline__ void msm_ones_impl(const u32* scalars,
                                              const Aff<F>* bases,
                                              Xyzz<F>* out,
                                              MsmParams p,
                                              const u32* live,
                                              u32 indexed,
                                              Xyzz<F>* shared,
                                              u32 g,
                                              u32 tid,
                                              u32 tcount) {
    u32 stride = p.ones_groups * tcount;
    Xyzz<F> acc = pt_zero<F>();
    for (u32 gid = g * tcount + tid; gid < p.n; gid += stride) {
        u32 i = msm_source(live, indexed, gid);
        if (indexed == 2u) {
            i -= p.scalar_off;
        } else {
            u32 s[8];
            u32 base = (p.scalar_off + i) * 8u;
#pragma unroll
            for (u32 k = 0; k < 8u; k++) {
                s[k] = scalars[base + k];
            }
            if (!sc_is_one(s)) {
                continue;
            }
        }
        acc = pt_madd(acc, bases[p.base_off + i]);
    }
    shared[tid] = acc;
    for (u32 s = 1; s < tcount; s <<= 1) {
        __syncthreads();
        if ((tid & ((s << 1) - 1u)) == 0u && tid + s < tcount) {
            shared[tid] = pt_add(shared[tid], shared[tid + s]);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        out[g] = shared[0];
    }
}

extern "C" __global__ void msm_ones_g1(const u32* scalars, const AffG1* bases, PtG1* out, MsmParams p, const u32* live, u32 indexed) {
    __shared__ PtG1 shared[REDUCE_TG];
    msm_ones_impl<Fq>(scalars, bases, out, p, live, indexed, shared, blockIdx.x, threadIdx.x, blockDim.x);
}

extern "C" __global__ void msm_ones_g2(const u32* scalars, const AffG2* bases, PtG2* out, MsmParams p, const u32* live, u32 indexed) {
    __shared__ PtG2 shared[REDUCE_TG];
    msm_ones_impl<Fq2>(scalars, bases, out, p, live, indexed, shared, blockIdx.x, threadIdx.x, blockDim.x);
}

#endif // G16_MSM_CU
