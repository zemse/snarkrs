//! [`batch::mul_sums_in`](crate::bls12_381::batch::mul_sums_in) on the IFMA kernels: the
//! sums of a batch eight a vector, both groups.
//!
//! The scalars are recoded as the scalar path recodes them (the same parts, the same
//! width-5 signed NAF, the same tables of eight odd multiples per part), but the sums are
//! not in lockstep by ladder step. Each sum's ladder is written out as a list of
//! operations, a doubling or the addition of a table row, and round `r` runs every sum's
//! `r`-th operation with one inversion shared across the batch, so a round is full
//! whatever the digits are and a batch takes as many inversions as its longest list. The
//! sums are ordered by list length, longest first, so the ones still running are a prefix
//! and a finished sum costs nothing.
//!
//! A lane takes a doubling or an addition through the one slope formula, the numerator
//! and denominator chosen by lane mask: `3x^2 / 2y` or `(qy - y) / (qx - x)`, then `x3 =
//! lambda^2 - x - qx` with `qx = x` on a doubling, and `y3 = lambda (x - x3) - y`. The
//! partial sums stay in lane form for the whole call, one vector a limb for eight sums; a
//! table row is eight limbs a coordinate, canonical, gathered through the 8x8 transpose as
//! the fill gathers its bucket rows.
//!
//! An addition whose two points share an `x` has no slope. Its sum leaves the batch (the
//! lane is masked from then on) and the caller redoes it exactly, as on the scalar path.
//!
//! [`batch::mul_sums_of_in`](crate::bls12_381::batch::mul_sums_of_in) is the same ladder
//! over terms that name their points ([`mul_sums_of`]): a point's table is built once for
//! all of its terms, so the window is as wide as they pay for, a coefficient of 1 or -1
//! is one addition, and the sums run a pass of [`PASS`] at a time.

use ark_ff::{One, Zero};
use snarkrs_field::bls12_381::Fr;
use snarkrs_field::secmem::{Buf, Locked};

use super::*;
use crate::bls12_381::batch::secret::{digits, inv_secret, SecretWork, WIN};
use crate::bls12_381::batch::{wnaf_sparse_w, BatchCurve, Pt, DIGITS, TABLE};

/// What the ladder needs of a lane field beyond [`Lanes`].
pub(crate) trait Lad: Lanes {
    /// `__m512i` per element.
    const VECS: usize;
    /// Whether [`Lanes::quotient`] reads the denominator itself.
    const KEEP_DEN: bool;
    unsafe fn get(p: *const __m512i) -> Self;
    unsafe fn put(&self, p: *mut __m512i);
    unsafe fn zero() -> Self;
    /// The canonical form of a value below `16 p`.
    unsafe fn canon(&self) -> Self;
    /// Element `z0` of eight rows of 64-byte words, lane `l` from `r[l]`.
    unsafe fn from_rows(r: &[[__m512i; 4]; 8], z0: usize) -> Self;
    /// The group's endomorphism on a canonical point, `cx` and `cy` its image of `(1, 1)`.
    /// Below `MUL_B p`.
    unsafe fn endo(x: &Self, y: &Self, cx: &Self, cy: &Self) -> (Self, Self);
    /// Lanes holding zero, for a value whose components lie in `lo p ..= hi p` where they
    /// are multiples of `p`: [`Lanes::is_zero`] over that range alone, every limb compared.
    unsafe fn zero_in(&self, lo: usize, hi: usize) -> __mmask8;
}

/// Lanes holding one of `lo p ..= hi p`; limbs normalised.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn zero_in(x: &V, lo: usize, hi: usize) -> __mmask8 {
    let mut zero = 0;
    for m in &MULT[lo..=hi] {
        let mut eq = 0xff;
        for j in 0..N {
            eq = _mm512_mask_cmpeq_epi64_mask(eq, x[j], _mm512_set1_epi64(m[j] as i64));
        }
        zero |= eq;
    }
    zero
}

impl Lad for V {
    const VECS: usize = N;
    const KEEP_DEN: bool = false;
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn get(p: *const __m512i) -> Self {
        *(p as *const V)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn put(&self, p: *mut __m512i) {
        *(p as *mut V) = *self;
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn zero() -> Self {
        [_mm512_setzero_si512(); N]
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn canon(&self) -> Self {
        reduce(self)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn from_rows(r: &[[__m512i; 4]; 8], z0: usize) -> Self {
        transpose(&core::array::from_fn(|l| r[l][z0]))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn endo(x: &Self, y: &Self, cx: &Self, _cy: &Self) -> (Self, Self) {
        (mul(x, cx), *y)
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn zero_in(&self, lo: usize, hi: usize) -> __mmask8 {
        zero_in(self, lo, hi)
    }
}

impl Lad for V2 {
    const VECS: usize = 2 * N;
    const KEEP_DEN: bool = true;
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn get(p: *const __m512i) -> Self {
        V2(V::get(p), V::get(p.add(N)))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn put(&self, p: *mut __m512i) {
        self.0.put(p);
        self.1.put(p.add(N));
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn zero() -> Self {
        V2(V::zero(), V::zero())
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn canon(&self) -> Self {
        V2(reduce(&self.0), reduce(&self.1))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn from_rows(r: &[[__m512i; 4]; 8], z0: usize) -> Self {
        V2(V::from_rows(r, z0), V::from_rows(r, z0 + 1))
    }
    /// `(conj(x) cx, conj(y) cy)`, as `psi`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn endo(x: &Self, y: &Self, cx: &Self, cy: &Self) -> (Self, Self) {
        let z = V::zero();
        let xc = V2(x.0, sub(&z, &x.1, 2));
        let yc = V2(y.0, sub(&z, &y.1, 2));
        (xc.mul(cx), yc.mul(cy))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn zero_in(&self, lo: usize, hi: usize) -> __mmask8 {
        zero_in(&self.0, lo, hi) & zero_in(&self.1, lo, hi)
    }
}

/// The groups the ladder runs on.
pub(crate) trait LadCurve: IfmaCurve<L: Lad> + BatchCurve {}

impl LadCurve for g1::Config {}
impl LadCurve for g2::Config {}

/// An operation: the top bit negates the row, the rest is [`DBL`] or the row's index in the
/// call's tables, `(table dims + part) entries + entry`.
const DBL: u32 = 0x7fff_ffff;
const NEG_BIT: u32 = 0x8000_0000;

/// Sums a pass of [`mul_sums_of`] runs side by side: a round's one inversion is shared by
/// that many lanes, and their partial sums and what a round keeps of them stay in L2.
const PASS: usize = 1024;

/// The most a call's tables may take before [`mul_sums_of`] narrows its window, in bytes.
const TABLES_MAX: usize = 32 << 20;

/// Groups of eight a round's forward pass prefetches table rows ahead of the one it is on.
const AHEAD: usize = 2;

/// One group of eight lanes in one round.
#[derive(Clone, Copy, Default)]
struct Dec {
    /// The table row of each adding lane, as a u64 offset; a row of the batch otherwise.
    off: [usize; 8],
    add: u8,
    dbl: u8,
    neg: u8,
}

/// The working memory of [`mul_sums`], kept between calls.
#[derive(Default)]
pub struct State {
    ops: Vec<u32>,
    /// Per sum: where its operations start and how many they are.
    start: Vec<u32>,
    len: Vec<u32>,
    /// Per term of [`mul_sums`]: its table.
    tix: Vec<u32>,
    /// One sum's additions: the step above bit 32, the operation below.
    dig: Vec<u64>,
    /// Per table: the entries it needs, and the parts a digit falls in.
    need: Vec<u8>,
    parts: Vec<u8>,
    fail: Vec<bool>,
    /// Sums by operation count, longest first, and per position: the sum's operations and
    /// whether it left the batch.
    order: Vec<u32>,
    cur: Vec<u32>,
    left: Vec<u32>,
    dead: Vec<bool>,
    dec: Vec<Dec>,
    pushed: Vec<u32>,
    /// Tables with an entry, in the order [`tables`] gives them lanes.
    tl: Vec<u32>,
    /// Tables [`tables`] could not build.
    bad: Vec<u32>,
    /// Rows of `2 LIMBS` u64 from element `skew` on, on cache line boundaries.
    tab: Vec<u64>,
    skew: usize,
    /// Per group of terms, x then y: the point, its double and the last odd multiple.
    p1: Vec<__m512i>,
    p2: Vec<__m512i>,
    prev: Vec<__m512i>,
    /// Per group of sums, x then y.
    acc: Vec<__m512i>,
    saved: Vec<__m512i>,
    /// [`mul_secret`]'s own `acc` and `saved`, which follow its scalars.
    sec_acc: Locked<__m512i>,
    sec_saved: Locked<__m512i>,
    /// Per group of [`mul_secret`]: the lanes that left the batch.
    left8: Locked<u8>,
    /// Per sum of the last call: whether the caller owes it.
    pub(crate) gone: Vec<bool>,
}

/// Whether [`mul_sums`] runs here: [`Kernel::Bls12381Ladder`], under [`available`], and
/// `G16_BLS_LADDER_IFMA=0` keeps the scalar ladder, for A/B timing in one binary. Read
/// once a process.
pub(crate) fn on() -> bool {
    snarkrs_field::ifma::on(Kernel::Bls12381Ladder)
}

/// The multiples of `p` the partial sums stay under, per Fq component: `x` below `XB p`
/// and `y` below `YB p` after every operation. `x3` takes two folded differences, `lambda^2
/// - x` under `(XB - 2) p` and that less `qx` under `XB p`, since a doubling subtracts an
/// `x` that is not canonical twice; `y3` is the fill's.
struct Bounds<L>(core::marker::PhantomData<L>);

impl<L: Lad> Bounds<L> {
    const XB: usize = L::SQR_B + 6;
    /// `qx - x` and `x - x3` add this many `p`.
    const XD: usize = Self::XB + 1;
    const YS: usize = L::MUL_B + 1;
    const YB: usize = Self::YS + 1;
    const YC: usize = Self::YB + 1;
    /// `__m512i` a group keeps between a round's two passes.
    const SLOT: usize = (2 + L::KEEP_DEN as usize) * L::VECS + 2 * N;
}

/// Forward half of a group's round: keeps what [`pop`] needs in `slot` and extends the
/// running product of the denominators' norms. Every lane of `den` is nonzero.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn push<L: Lad>(slot: *mut __m512i, chain: &mut V, den: &L, num: &L, qx: &L) {
    let norm = den.norm();
    num.put(slot);
    qx.put(slot.add(L::VECS));
    let mut o = 2 * L::VECS;
    if L::KEEP_DEN {
        den.put(slot.add(o));
        o += L::VECS;
    }
    chain.put(slot.add(o));
    norm.put(slot.add(o + N));
    *chain = mul(chain, &norm);
}

/// Backward half: the group's `(x3, y3)` from the inverse of the product up to and
/// including it, which is left as the inverse of the product before it.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn pop<L: Lad>(slot: *const __m512i, inv: &mut V, x: &L, y: &L) -> (L, L) {
    let num = L::get(slot);
    let qx = L::get(slot.add(L::VECS));
    let mut o = 2 * L::VECS;
    let den = if L::KEEP_DEN {
        o += L::VECS;
        L::get(slot.add(o - L::VECS))
    } else {
        num
    };
    let norm_inv = mul(inv, &V::get(slot.add(o)));
    *inv = mul(inv, &V::get(slot.add(o + N)));
    let lambda = den.quotient(&num, &norm_inv);
    let xb = Bounds::<L>::XB;
    let t = lambda.sqr_wide().sub_fold(x, xb + 1, xb - 3, 1);
    let x3 = t.sub_fold(&qx, xb + 1, xb - 1, 1);
    let y3 = lambda.mul_wide(&x.sub(&x3, Bounds::<L>::XD)).sub_fold(
        y,
        Bounds::<L>::YC,
        Bounds::<L>::YS,
        1,
    );
    (x3, y3)
}

/// `v` with room for `n` elements, its old contents kept: what is read was written first.
fn room<T: Copy>(v: &mut impl Buf<T>, n: usize, x: T) {
    if v.len() < n {
        v.resize(n, x);
    }
}

/// `out[i] = sum_t [k_t] P_t` as [`batch::mul_sums_in`](crate::bls12_381::batch::mul_sums_in)
/// defines it, for every sum but the ones `st.gone` comes back set for, which the caller
/// owes.
/// `false`, and nothing done, when the tables' rows do not fit an operation's 31 bits.
///
/// Callers must have checked [`on`].
pub(crate) fn mul_sums<P: LadCurve>(
    st: &mut State,
    points: &[Pt<P::F>],
    scalars: &[Fr],
    ends: &[usize],
    out: &mut [Pt<P::F>],
) -> bool {
    let m = points.len();
    if m * P::DIMS * TABLE >= DBL as usize {
        return false;
    }
    // A sum over the points of the one before it (the radix-4 pass's B and C) reads that
    // one's rows.
    let mut tix = core::mem::take(&mut st.tix);
    tix.clear();
    let (mut prev, mut from) = (0, 0);
    for &to in ends {
        if to > from && points[from..to] == points[prev..from] {
            tix.extend_from_within(prev..from);
        } else {
            tix.extend(from as u32..to as u32);
        }
        (prev, from) = (from, to);
    }
    let shape = Shape {
        pass: usize::MAX,
        units: false,
    };
    // SAFETY: the caller checked the CPU.
    unsafe { run::<P, TABLE>(st, m, |t| points[t], &tix, scalars, ends, out, shape) };
    st.tix = tix;
    true
}

/// `out[i] = sum_t [k_t] B_t` as
/// [`batch::mul_sums_of_in`](crate::bls12_381::batch::mul_sums_of_in) defines it, term `t`'s
/// point `bases[which[t]]`, for every sum but the ones `st.gone` comes back set for.
/// `false`, and nothing done, when the tables' rows do not fit an operation's 31 bits.
///
/// A base's table is built once whatever number of terms read it, so the window is as
/// wide as the terms a base has pay for: width `w` costs a term `256 / (w + 1)` additions
/// and a base `2^(w - 2)` entries in each part. A coefficient of 1 or -1 is one addition
/// of the base, and the sums run [`PASS`] at a time, longest first.
///
/// Callers must have checked [`on`].
pub(crate) fn mul_sums_of<P: LadCurve>(
    st: &mut State,
    bases: &[[P::F; 2]],
    which: &[u32],
    scalars: &[Fr],
    ends: &[usize],
    out: &mut [Pt<P::F>],
) -> bool {
    let m = bases.len();
    let dims = P::DIMS;
    if m * dims * 64 >= DBL as usize {
        return false;
    }
    // Terms with a ladder, and the bases under them.
    let minus_one = -Fr::from(1u64);
    st.need.clear();
    st.need.resize(m, 0);
    let (mut terms, mut tables) = (0usize, 0usize);
    for (&t, k) in which.iter().zip(scalars) {
        if k.is_zero() || k.is_one() || *k == minus_one {
            continue;
        }
        terms += 1;
        tables += usize::from(st.need[t as usize] == 0);
        st.need[t as usize] = 1;
    }
    // An entry of a part beyond the first is an endomorphism image: a multiplication on
    // G1, `psi` on G2, against an addition's six and seventeen.
    let entry = 100 + (dims - 1) * if dims == 2 { 30 } else { 45 };
    let row = 2 * <P::L as Lanes>::LIMBS * 8;
    let cost = |w: u32| terms * 25_600 / (w as usize + 1) + (tables << (w - 2)) * entry;
    let fits = |w: u32| (m * dims * row) << (w - 2) <= TABLES_MAX;
    let w = (5..=8)
        .filter(|&w| w == 5 || fits(w))
        .min_by_key(|&w| cost(w))
        .unwrap_or(5);
    let shape = Shape {
        pass: PASS,
        units: true,
    };
    let base = |t: usize| Some(bases[t]);
    // SAFETY: the caller checked the CPU.
    unsafe {
        match w {
            5 => run::<P, 8>(st, m, base, which, scalars, ends, out, shape),
            6 => run::<P, 16>(st, m, base, which, scalars, ends, out, shape),
            7 => run::<P, 32>(st, m, base, which, scalars, ends, out, shape),
            _ => run::<P, 64>(st, m, base, which, scalars, ends, out, shape),
        }
    }
    true
}

/// How [`run`] takes a call: the sums a pass holds, and whether a coefficient of -1 is one
/// subtraction of its point rather than a ladder of its own.
#[derive(Clone, Copy)]
struct Shape {
    pass: usize,
    units: bool,
}

/// The table rows of every term `st.need` asks entries of, `get(u)` its point: the odd
/// multiples up to `T` of them, then their images under the endomorphism in the first
/// `parts(u)` parts (the most a group of eight asks). Returns the rows' base. A term
/// whose multiples collide, which no point of the prime-order subgroup does, is taken out
/// of `st.need` and listed in `st.bad`. `invert` is a round's one inversion: the tables
/// hold multiples of the points alone, so a call with public points takes the
/// variable-time one.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn tables<P: LadCurve, const T: usize>(
    st: &mut State,
    m: usize,
    get: impl Fn(usize) -> [P::F; 2],
    parts: impl Fn(usize) -> usize,
    invert: unsafe fn(&V) -> V,
) -> *const u64 {
    let dims = P::DIMS;
    let w = <P::L as Lanes>::LIMBS;
    let row = 2 * w;
    let vecs = <P::L as Lad>::VECS;
    let slot = Bounds::<P::L>::SLOT;
    let (xd, yc) = (Bounds::<P::L>::XD, Bounds::<P::L>::YC);
    let zero_v = _mm512_setzero_si512();
    let one = P::L::one();
    st.bad.clear();
    // The tables: every term's odd multiples, then their images.
    let rows = m * dims * T;
    if st.tab.len() < rows * row + 7 {
        st.tab = vec![0; rows * row + 7];
        // Under 8 for a u64 pointer; `align_offset` may decline, which only costs speed.
        st.skew = st.tab.as_ptr().align_offset(64) & 7;
    }
    let tab = st.tab.as_mut_ptr().add(st.skew);
    // The terms with a table, most entries first, so the ones an entry is built for are a
    // prefix and a term without one takes no lane.
    let mut tl = core::mem::take(&mut st.tl);
    tl.clear();
    tl.extend((0..m as u32).filter(|&u| st.need[u as usize] > 0));
    tl.sort_unstable_by_key(|&u| core::cmp::Reverse(st.need[u as usize]));
    let t = tl.len();
    let tg = t.div_ceil(8);
    room(&mut st.p1, tg * 2 * vecs, zero_v);
    room(&mut st.p2, tg * 2 * vecs, zero_v);
    room(&mut st.prev, tg * 2 * vecs, zero_v);
    room(&mut st.saved, tg * slot, zero_v);
    let (cx, cy) = {
        let c = P::endo([P::F::ONE; 2]);
        (P::L::enter(&[c[0]; 8]), P::L::enter(&[c[1]; 8]))
    };
    // Lanes of group `g` whose term needs more than `e` entries.
    let needs = |need: &[u8], g: usize, e: u8| -> u8 {
        let mut k = 0;
        for (l, &u) in tl[8 * g..(8 * g + 8).min(t)].iter().enumerate() {
            k |= u8::from(need[u as usize] > e) << l;
        }
        k
    };
    // Entry `e` of group `g`'s terms into the rows of every part one of them reads.
    let store = |g: usize, e: usize, x: &P::L, y: &P::L| {
        let len = (t - 8 * g).min(8);
        let (mut x, mut y) = (*x, *y);
        let read = tl[8 * g..8 * g + len]
            .iter()
            .map(|&u| parts(u as usize))
            .max()
            .unwrap_or(0);
        for d in 0..read {
            if d > 0 {
                let (ex, ey) = P::L::endo(&x, &y, &cx, &cy);
                (x, y) = (ex.canon(), ey.canon());
            }
            let off: [usize; 8] = core::array::from_fn(|l| {
                let u = tl[(8 * g + l).min(t - 1)] as usize;
                ((u * dims + d) * T + e) * row
            });
            x.store(tab, &off, 0, len);
            y.store(tab, &off, w, len);
        }
    };
    st.pushed.clear();
    let mut chain = splat(&ONE);
    for g in 0..tg {
        let live = needs(&st.need, g, 0);
        if live == 0 {
            continue;
        }
        let mut xs = [P::F::ZERO; 8];
        let mut ys = [P::F::ZERO; 8];
        for l in 0..8 {
            if live >> l & 1 != 0 {
                [xs[l], ys[l]] = get(tl[8 * g + l] as usize);
            }
        }
        let (x, y) = (P::L::enter(&xs), P::L::enter(&ys));
        x.put(st.p1.as_mut_ptr().add(g * 2 * vecs));
        y.put(st.p1.as_mut_ptr().add(g * 2 * vecs + vecs));
        x.put(st.prev.as_mut_ptr().add(g * 2 * vecs));
        y.put(st.prev.as_mut_ptr().add(g * 2 * vecs + vecs));
        store(g, 0, &x, &y);
        let two = needs(&st.need, g, 1);
        if two == 0 {
            continue;
        }
        let xx = x.sqr();
        let num = xx.add_lazy(&xx).add(&xx);
        let den = P::L::select(two, &y.add(&y), &one);
        let k = st.pushed.len();
        push(
            st.saved.as_mut_ptr().add(k * slot),
            &mut chain,
            &den,
            &num,
            &x,
        );
        st.pushed.push(g as u32);
    }
    if !st.pushed.is_empty() {
        let mut inv = invert(&chain);
        for k in (0..st.pushed.len()).rev() {
            let g = st.pushed[k] as usize;
            let x = P::L::get(st.p1.as_ptr().add(g * 2 * vecs));
            let y = P::L::get(st.p1.as_ptr().add(g * 2 * vecs + vecs));
            let (x2, y2) = pop(st.saved.as_ptr().add(k * slot), &mut inv, &x, &y);
            x2.canon().put(st.p2.as_mut_ptr().add(g * 2 * vecs));
            y2.canon().put(st.p2.as_mut_ptr().add(g * 2 * vecs + vecs));
        }
    }
    for e in 1..T {
        st.pushed.clear();
        let mut chain = splat(&ONE);
        for g in 0..tg {
            let mut live = needs(&st.need, g, e as u8);
            if live == 0 {
                continue;
            }
            let x = P::L::get(st.prev.as_ptr().add(g * 2 * vecs));
            let y = P::L::get(st.prev.as_ptr().add(g * 2 * vecs + vecs));
            let qx = P::L::get(st.p2.as_ptr().add(g * 2 * vecs));
            let qy = P::L::get(st.p2.as_ptr().add(g * 2 * vecs + vecs));
            let dx = qx.sub(&x, xd);
            let same = dx.maybe_zero(2, xd) & live;
            if same != 0 {
                // An odd multiple of a point of odd prime order is never plus or minus
                // its double; belt and braces, as on the scalar path.
                let same = same & dx.is_zero();
                for l in 0..8 {
                    if same >> l & 1 != 0 {
                        st.need[tl[8 * g + l] as usize] = 0;
                        st.bad.push(tl[8 * g + l]);
                    }
                }
                live &= !same;
            }
            let den = P::L::select(live, &dx, &one);
            let k = st.pushed.len();
            push(
                st.saved.as_mut_ptr().add(k * slot),
                &mut chain,
                &den,
                &qy.sub(&y, yc),
                &qx,
            );
            st.pushed.push(g as u32);
        }
        if st.pushed.is_empty() {
            break;
        }
        let mut inv = invert(&chain);
        for k in (0..st.pushed.len()).rev() {
            let g = st.pushed[k] as usize;
            let px = st.prev.as_mut_ptr().add(g * 2 * vecs);
            let py = px.add(vecs);
            let (x3, y3) = pop(
                st.saved.as_ptr().add(k * slot),
                &mut inv,
                &P::L::get(px),
                &P::L::get(py),
            );
            let (x3, y3) = (x3.canon(), y3.canon());
            x3.put(px);
            y3.put(py);
            store(g, e, &x3, &y3);
        }
    }

    st.tl = tl;
    tab
}

/// The sums `ends` cuts the terms into, term `u` the scalar `scalars[u]` times the point
/// of table `which[u]`, which is `base` of it; a table holds `T` odd multiples a part, for
/// the signed NAF of width `log2 T + 2`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn run<P: LadCurve, const T: usize>(
    st: &mut State,
    m: usize,
    base: impl Fn(usize) -> Pt<P::F>,
    which: &[u32],
    scalars: &[Fr],
    ends: &[usize],
    out: &mut [Pt<P::F>],
    shape: Shape,
) {
    let dims = P::DIMS;
    let width = T.trailing_zeros() + 2;
    let w = <P::L as Lanes>::LIMBS;
    let row = 2 * w;
    let vecs = <P::L as Lad>::VECS;
    let slot = Bounds::<P::L>::SLOT;
    let (xd, yb, yc) = (Bounds::<P::L>::XD, Bounds::<P::L>::YB, Bounds::<P::L>::YC);
    let n = out.len();
    let zero_v = _mm512_setzero_si512();
    let one = P::L::one();
    let minus_one = -Fr::from(1u64);

    // The operations of every sum.
    st.ops.clear();
    st.start.clear();
    st.len.clear();
    st.need.clear();
    st.need.resize(m, 0);
    st.parts.clear();
    st.parts.resize(m, 0);
    st.fail.clear();
    st.fail.resize(n, false);
    let mut from = 0;
    for (i, &to) in ends.iter().enumerate() {
        let begin = st.ops.len();
        st.start.push(begin as u32);
        // The sum's additions as they come, each under its step, and the count a step.
        st.dig.clear();
        let mut cnt = [0u32; DIGITS];
        let mut steps = 0;
        for u in from..to {
            let t = which[u] as usize;
            let Some(p) = base(t) else { continue };
            if scalars[u].is_zero() {
                continue;
            }
            if p[1].is_zero() {
                // Not a point of either group: no doubling.
                st.fail[i] = true;
                break;
            }
            let rows = (t * dims * T) as u64;
            if shape.units && scalars[u] == minus_one {
                st.dig.push(rows | NEG_BIT as u64);
                cnt[0] += 1;
                steps = steps.max(1);
                st.need[t] = st.need[t].max(1);
                st.parts[t] = st.parts[t].max(1);
                continue;
            }
            let parts = P::split(&scalars[u]);
            let (mut top, mut read) = (0u8, 0u8);
            for (d, &(part, neg)) in parts.iter().enumerate().take(dims) {
                let rows = rows + (d * T) as u64;
                let dig = &mut st.dig;
                let len = wnaf_sparse_w(part, width, |s, x| {
                    let sign = if (x < 0) != neg { NEG_BIT as u64 } else { 0 };
                    dig.push((s as u64) << 32 | (rows + u64::from(x.unsigned_abs() >> 1)) | sign);
                    cnt[s] += 1;
                    top = top.max(x.unsigned_abs());
                });
                if len > 0 {
                    read = d as u8 + 1;
                }
                steps = steps.max(len);
            }
            st.need[t] = st.need[t].max(top.div_ceil(2));
            st.parts[t] = st.parts[t].max(read);
        }
        if !st.fail[i] && steps > 0 {
            // From the top step down: a doubling before every step but the first, then
            // the step's additions in the order they came.
            st.ops.resize(begin + st.dig.len() + steps - 1, DBL);
            let mut at = begin;
            for c in cnt[..steps].iter_mut().rev() {
                (*c, at) = (at as u32, at + *c as usize + 1);
            }
            for &x in &st.dig {
                let c = &mut cnt[(x >> 32) as usize];
                st.ops[*c as usize] = x as u32;
                *c += 1;
            }
        }
        st.len.push((st.ops.len() - begin) as u32);
        from = to;
    }
    // A read past a list's end, by a lane that is masked, stays in bounds.
    st.ops.push(DBL);

    let parts = core::mem::take(&mut st.parts);
    let tab = tables::<P, T>(
        st,
        m,
        |t| base(t).expect("a term with a digit is finite"),
        |t| parts[t] as usize,
        invert_vartime,
    );
    st.parts = parts;
    if !st.bad.is_empty() {
        let mut from = 0;
        for (i, &to) in ends.iter().enumerate() {
            if which[from..to].iter().any(|t| st.bad.contains(t)) {
                st.fail[i] = true;
            }
            from = to;
        }
    }
    // The sums by length.
    st.order.clear();
    st.order.extend(0..n as u32);
    let (len, fail) = (&st.len, &st.fail);
    st.order.sort_unstable_by_key(|&i| {
        core::cmp::Reverse(if fail[i as usize] { 0 } else { len[i as usize] })
    });
    let running = st
        .order
        .partition_point(|&i| !fail[i as usize] && len[i as usize] > 0);
    st.cur.clear();
    st.left.clear();
    st.dead.clear();
    st.dead.resize(running, false);
    for &i in &st.order[..running] {
        let i = i as usize;
        st.cur.push(st.start[i]);
        st.left.push(st.len[i]);
    }
    let most = running.min(shape.pass).div_ceil(8);
    room(&mut st.saved, most * slot, zero_v);
    room(&mut st.acc, most * 2 * vecs, zero_v);
    room(&mut st.dec, most, Dec::default());
    let acc = st.acc.as_mut_ptr();
    st.gone.clear();
    st.gone.resize(n, false);
    out.fill(None);

    // A pass: the next `shape.pass` sums, which are the longest left.
    let mut lo = 0;
    while lo < running {
        let hi = lo.saturating_add(shape.pass).min(running);
        let cur = &st.cur[lo..hi];
        let left = &st.left[lo..hi];
        let dead = &mut st.dead[lo..hi];
        let mut active = hi - lo;
        let ag = active.div_ceil(8);

        // Round 0: every sum's first operation is an addition into the identity.
        for g in 0..ag {
            let mut off = [0usize; 8];
            let mut neg = 0u8;
            for (l, o) in off.iter_mut().enumerate() {
                let pos = (8 * g + l).min(active - 1);
                let code = st.ops[cur[pos] as usize];
                *o = (code & DBL) as usize * row;
                neg |= u8::from(code & NEG_BIT != 0) << l;
            }
            let x = P::L::load(tab, &off, 0);
            let y = P::L::load(tab, &off, w);
            let y = P::L::select(neg, &P::L::zero().sub(&y, 2), &y);
            x.put(acc.add(g * 2 * vecs));
            y.put(acc.add(g * 2 * vecs + vecs));
        }

        let rounds = left[0] as usize;
        for r in 1..rounds {
            while left[active - 1] as usize <= r {
                active -= 1;
            }
            let ng = active.div_ceil(8);
            for g in 0..ng {
                let mut d = Dec::default();
                for l in 0..8 {
                    let pos = 8 * g + l;
                    if pos >= active || dead[pos] {
                        continue;
                    }
                    let code = st.ops[cur[pos] as usize + r];
                    if code & DBL == DBL {
                        d.dbl |= 1 << l;
                    } else {
                        d.add |= 1 << l;
                        d.neg |= u8::from(code & NEG_BIT != 0) << l;
                        d.off[l] = (code & DBL) as usize * row;
                    }
                }
                st.dec[g] = d;
            }
            let prefetch = |d: &Dec| {
                for l in 0..8 {
                    if d.add >> l & 1 != 0 {
                        let p = tab.add(d.off[l]) as *const i8;
                        for line in (0..8 * row).step_by(64) {
                            _mm_prefetch::<_MM_HINT_T0>(p.add(line));
                        }
                    }
                }
            };
            for d in &st.dec[..AHEAD.min(ng)] {
                prefetch(d);
            }
            let mut chain = splat(&ONE);
            for g in 0..ng {
                if g + AHEAD < ng {
                    prefetch(&st.dec[g + AHEAD]);
                }
                let mut d = st.dec[g];
                let x = P::L::get(acc.add(g * 2 * vecs));
                let y = P::L::get(acc.add(g * 2 * vecs + vecs));
                let (mut den, mut num, mut qx) = (one, one, x);
                let mut out_of = 0u8;
                if d.add != 0 {
                    qx = P::L::load(tab, &d.off, 0);
                    let qy = P::L::load(tab, &d.off, w).neg_where(d.neg);
                    den = qx.sub(&x, xd);
                    num = qy.sub(&y, yc);
                    // `qx - x` is in `(-XB p, p)`, so a zero is one of `2p ..= XD p`.
                    let same = den.maybe_zero(2, xd) & d.add;
                    if same != 0 {
                        out_of = same & den.is_zero();
                    }
                }
                if d.dbl != 0 {
                    let none = y.maybe_zero(0, yb - 1) & d.dbl;
                    if none != 0 {
                        out_of |= none & y.is_zero();
                    }
                    let xx = x.sqr();
                    num = P::L::select(d.dbl, &xx.add_lazy(&xx).add(&xx), &num);
                    den = P::L::select(d.dbl, &y.add(&y), &den);
                    qx = P::L::select(d.dbl, &x, &qx);
                }
                if out_of != 0 {
                    for l in 0..8 {
                        if out_of >> l & 1 != 0 {
                            dead[8 * g + l] = true;
                        }
                    }
                    d.add &= !out_of;
                    d.dbl &= !out_of;
                    st.dec[g] = d;
                }
                let live = d.add | d.dbl;
                if live != 0xff {
                    den = P::L::select(live, &den, &one);
                }
                push(
                    st.saved.as_mut_ptr().add(g * slot),
                    &mut chain,
                    &den,
                    &num,
                    &qx,
                );
            }
            let mut inv = invert_vartime(&chain);
            for g in (0..ng).rev() {
                let d = &st.dec[g];
                let live = d.add | d.dbl;
                let ax = acc.add(g * 2 * vecs);
                let ay = ax.add(vecs);
                let (x, y) = (P::L::get(ax), P::L::get(ay));
                let (x3, y3) = pop(st.saved.as_ptr().add(g * slot), &mut inv, &x, &y);
                if live == 0xff {
                    x3.put(ax);
                    y3.put(ay);
                } else {
                    P::L::select(live, &x3, &x).put(ax);
                    P::L::select(live, &y3, &y).put(ay);
                }
            }
        }

        for g in 0..ag {
            let x = P::L::get(acc.add(g * 2 * vecs)).leave();
            let y = P::L::get(acc.add(g * 2 * vecs + vecs)).leave();
            for l in 0..(hi - lo - 8 * g).min(8) {
                let i = st.order[lo + 8 * g + l] as usize;
                if dead[8 * g + l] {
                    st.gone[i] = true;
                } else {
                    out[i] = Some([x[l], y[l]]);
                }
            }
        }
        lo = hi;
    }
    for (g, &f) in st.gone.iter_mut().zip(&st.fail) {
        *g |= f;
    }
}

// ---------------------------------------------------------------------------
// Secret scalars
// ---------------------------------------------------------------------------

/// [`invert`] with nothing that follows the values: the lanes joined on the raw field
/// layer and the one inversion the constant-time safegcd.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn invert_fixed(x: &V) -> V {
    let cols = store_lanes(&reduce(x));
    let f: [RawFq; 8] = core::array::from_fn(|l| RawFq::from_fq(&lane_fq(&cols, l)));
    let mut prefix = [RawFq::ONE; 8];
    let mut acc = RawFq::ONE;
    for l in 0..8 {
        prefix[l] = acc;
        acc = acc.mul(f[l]);
    }
    // As `invert`: `v^-1 2^-32` to `v^-1 2^32`.
    let mut inv = inv_secret(acc).mul(RawFq::from_fq(&Fq::from(1u128 << 64)));
    let mut out = [[0u64; 8]; N];
    for l in (0..8).rev() {
        put_lane(&mut out, l, &inv.mul(prefix[l]).to_fq());
        inv = inv.mul(f[l]);
    }
    load_lanes(&out)
}

/// The ladders of [`batch::secret`](crate::bls12_381::batch::secret) eight a vector:
/// `res[j] = [k_j] pts[j]` for the scalars `dig` and `even` recode, every point finite
/// with a nonzero `y`, and `flag[j]` set where the caller owes ladder `j`. The same
/// rounds, operations and memory walk for every scalar: each table entry comes out of a
/// masked scan of its part's eight rows, signs and the last correction are lane masks,
/// and the inversion is [`invert_fixed`].
///
/// Callers must have checked [`on`].
pub(crate) fn mul_secret<P: LadCurve>(
    st: &mut State,
    pts: &[[P::F; 2]],
    dig: &[u8],
    even: &[u8],
    res: &mut [[P::F; 2]],
    flag: &mut [u8],
) -> SecretWork {
    // SAFETY: the caller checked the CPU.
    unsafe { run_secret::<P>(st, pts, dig, even, res, flag) }
}

#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn run_secret<P: LadCurve>(
    st: &mut State,
    pts: &[[P::F; 2]],
    dig: &[u8],
    even: &[u8],
    res: &mut [[P::F; 2]],
    flag: &mut [u8],
) -> SecretWork {
    let (dims, nd) = (P::DIMS, digits::<P>());
    let w = <P::L as Lanes>::LIMBS;
    let row = 2 * w;
    let vecs = <P::L as Lad>::VECS;
    let slot = Bounds::<P::L>::SLOT;
    let (xd, yb, yc) = (Bounds::<P::L>::XD, Bounds::<P::L>::YB, Bounds::<P::L>::YC);
    let n = pts.len();
    let zero_v = _mm512_setzero_si512();
    let one = P::L::one();
    let mut work = SecretWork {
        ladders: n as u64,
        rounds: TABLE as u64,
        ..SecretWork::default()
    };

    // The tables hold multiples of the points alone.
    st.need.clear();
    st.need.resize(n, TABLE as u8);
    let tab = tables::<P, TABLE>(st, n, |u| pts[u], |_| dims, invert);
    for &u in &st.bad {
        flag[u as usize] = 1;
    }
    let ng = n.div_ceil(8);
    room(&mut st.sec_acc, ng * 2 * vecs, zero_v);
    room(&mut st.sec_saved, ng * slot, zero_v);
    st.left8.clear();
    st.left8.resize(ng, 0);
    let acc = st.sec_acc.as_mut_ptr();
    let saved = st.sec_saved.as_mut_ptr();
    let left = st.left8.as_mut_ptr();
    // The ladder in lane `l` of group `g`; the lanes past the last repeat it.
    let lane = |g: usize, l: usize| (8 * g + l).min(n - 1);

    // Digit `i` of part `d` for group `g`: every lane's entry out of all eight of its
    // part's rows, and the lanes to negate.
    let scan = |g: usize, d: usize, i: usize| -> (P::L, P::L, __mmask8) {
        let mut rows = [[zero_v; 4]; 8];
        let mut neg = 0u8;
        for (l, r) in rows.iter_mut().enumerate() {
            let j = lane(g, l);
            let x = dig[(j * dims + d) * nd + i];
            neg |= (x >> 7) << l;
            let idx = u32::from(x & 127);
            let at = tab.add((j * dims + d) * TABLE * row);
            for e in 0..TABLE {
                // All ones where `e` is the entry.
                let k = ((idx ^ e as u32).wrapping_sub(1) >> 8) as __mmask8;
                for (z, rz) in r.iter_mut().enumerate().take(row / 8) {
                    let v = _mm512_loadu_si512(at.add(e * row + 8 * z) as *const _);
                    *rz = _mm512_mask_blend_epi64(k, *rz, v);
                }
            }
        }
        (
            P::L::from_rows(&rows, 0),
            P::L::from_rows(&rows, w / 8),
            neg,
        )
    };

    for g in 0..ng {
        let (x, y, neg) = scan(g, 0, nd - 1);
        let y = P::L::select(neg, &P::L::zero().sub(&y, 2), &y);
        x.put(acc.add(g * 2 * vecs));
        y.put(acc.add(g * 2 * vecs + vecs));
    }
    work.lookups += n as u64;

    // The backward half of a round over every group, the new point kept in `keep(g)`.
    let finish = |chain: &V, keep: &dyn Fn(usize) -> __mmask8| {
        let mut inv = invert_fixed(chain);
        for g in (0..ng).rev() {
            let ax = acc.add(g * 2 * vecs);
            let ay = ax.add(vecs);
            let (x, y) = (P::L::get(ax), P::L::get(ay));
            let (x3, y3) = pop(saved.add(g * slot), &mut inv, &x, &y);
            let k = keep(g);
            P::L::select(k, &x3, &x).put(ax);
            P::L::select(k, &y3, &y).put(ay);
        }
    };
    // One addition round: `(qx, qy)` of each group from `entry`, negated in its mask.
    let add_round = |entry: &dyn Fn(usize) -> (P::L, P::L, __mmask8),
                     keep: &dyn Fn(usize) -> __mmask8| {
        let mut chain = splat(&ONE);
        for g in 0..ng {
            let x = P::L::get(acc.add(g * 2 * vecs));
            let y = P::L::get(acc.add(g * 2 * vecs + vecs));
            let (qx, qy, neg) = entry(g);
            let den = qx.sub(&x, xd);
            let num = qy.neg_where(neg).sub(&y, yc);
            // Set for a partial scalar that equals a table index modulo `r` only. Tested
            // in full every round and kept as a mask: the lane leaves the batch through
            // the group's byte and carries on with a harmless denominator.
            let k = keep(g);
            let same = den.zero_in(2, xd);
            *left.add(g) |= same & k;
            let den = P::L::select(same, &one, &den);
            push(saved.add(g * slot), &mut chain, &den, &num, &qx);
        }
        finish(&chain, keep);
    };
    let all = |_: usize| 0xffu8;

    for i in (0..nd).rev() {
        if i + 1 < nd {
            for _ in 0..WIN {
                let mut chain = splat(&ONE);
                for g in 0..ng {
                    let x = P::L::get(acc.add(g * 2 * vecs));
                    let y = P::L::get(acc.add(g * 2 * vecs + vecs));
                    // Only a ladder already flagged can have left the curve; a mask
                    // all the same, as in an addition.
                    let none = y.zero_in(0, yb - 1);
                    *left.add(g) |= none;
                    let den = P::L::select(none, &one, &y.add(&y));
                    let xx = x.sqr();
                    let num = xx.add_lazy(&xx).add(&xx);
                    push(saved.add(g * slot), &mut chain, &den, &num, &x);
                }
                finish(&chain, &all);
                work.rounds += 1;
                work.doublings += n as u64;
            }
        }
        for d in (i + 1 == nd) as usize..dims {
            add_round(&|g| scan(g, d, i), &all);
            work.rounds += 1;
            work.additions += n as u64;
            work.lookups += n as u64;
        }
    }
    // An even part was recoded as itself plus one: take its point off again.
    for d in 0..dims {
        let entry = |g: usize| {
            let off: [usize; 8] = core::array::from_fn(|l| (lane(g, l) * dims + d) * TABLE * row);
            let neg = if P::PART_NEG[d] { 0 } else { 0xff };
            (P::L::load(tab, &off, 0), P::L::load(tab, &off, w), neg)
        };
        let keep = |g: usize| {
            let mut k = 0u8;
            for l in 0..8 {
                k |= (even[lane(g, l)] >> d & 1) << l;
            }
            k
        };
        add_round(&entry, &keep);
        work.rounds += 1;
        work.additions += n as u64;
    }

    for g in 0..ng {
        let x = P::L::get(acc.add(g * 2 * vecs)).leave();
        let y = P::L::get(acc.add(g * 2 * vecs + vecs)).leave();
        for l in 0..(n - 8 * g).min(8) {
            res[8 * g + l] = [x[l], y[l]];
            flag[8 * g + l] |= st.left8[g] >> l & 1;
        }
    }
    // The partial sums and what a round kept are as secret as the digits.
    st.sec_acc[..ng * 2 * vecs].fill(zero_v);
    st.sec_saved[..ng * slot].fill(zero_v);
    work
}
