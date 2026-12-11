//! The ladders of [`super`] on AVX-512 IFMA, eight a vector.
//!
//! Same recoding, same rounds, same operations a round as the scalar ladders, and the
//! same exits: only the arithmetic moves, to the radix-2^52 lanes of [`crate::ifma`], as
//! `bls12_381::ifma::ladder::run_secret` does for BLS12-381. Every output is affine and
//! canonical, so the bytes are the scalar path's.
//!
//! Layout. Group `g` holds ladders `8g..8g + 8`, one vector a limb of each coordinate,
//! and so do its tables: entry `e` of part `d` is the eight ladders' entries side by
//! side. A lookup is then eight loads a limb, blended under the mask of the lanes whose
//! digit is `e`, with no gather and nothing indexed by a digit. The lanes past the last
//! ladder repeat it.
//!
//! What follows a scalar is data in vectors and mask registers: the entry blends, the
//! signs, the last correction, and the test for an addition that meets its own `x`, whose
//! mask goes into the group's flag byte and swaps the denominator for one without a
//! branch. The round's inversion is [`ifma::invert_secret`] on the product of the
//! denominators' norms. The tables are multiples of the points alone and take the
//! variable-time inversion.

use core::any::TypeId;
use core::arch::x86_64::*;
use std::sync::OnceLock;

use snarkrs_field::raw::{RawFq, RawFq2};

use super::{digits, SecretState, SecretWork, TABLE, WIN};
use crate::glv::batch::lanes::Blk;
use crate::glv::GlvField;
use crate::ifma::{self, Lanes, V, V2};

/// Chains a round's inversion interleaves, as the variable ladder's.
const CHAINS: usize = 4;
/// u64 a norm: one `Fq` in lanes.
const NW: usize = 40;

/// What the round's inversion needs of a lane field: the norm to `Fq`, and back.
pub(crate) trait Sec: Blk {
    /// `self conj(self)`, `self` itself on `Fq`.
    unsafe fn norm(&self) -> V;
    /// `1 / self` from `1 / norm(self)`.
    unsafe fn inv_from_norm(&self, n: &V) -> Self;
}

impl Sec for V {
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn norm(&self) -> V {
        *self
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn inv_from_norm(&self, n: &V) -> V {
        *n
    }
}

impl Sec for V2 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn norm(&self) -> V {
        ifma::add(&self.0.sqr(), &self.1.sqr())
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn inv_from_norm(&self, n: &V) -> V2 {
        V2(ifma::mul(&self.0, n), ifma::mul(&self.1, n).neg())
    }
}

/// Whether [`run`] can take the ladders of `F` on this machine.
pub(super) fn supported<F: GlvField>() -> bool {
    let t = TypeId::of::<F>();
    (t == TypeId::of::<RawFq>() || t == TypeId::of::<RawFq2>()) && ifma::available()
}

/// Whether it does: [`supported`], and `G16_GLV_SECRET_IFMA=0` keeps the scalar ladders,
/// for A/B timing in one binary. Read once a process.
pub(super) fn available<F: GlvField>() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    supported::<F>()
        && *ON.get_or_init(|| std::env::var_os("G16_GLV_SECRET_IFMA").is_none_or(|v| v != "0"))
}

/// The ladders of `st.pts` here, into `st.acc` and `st.flag` as [`super::ladders`] leaves
/// them; the caller has checked [`available`].
pub(super) fn run<F: GlvField>(
    st: &mut SecretState<F>,
    dig: &[u8],
    even: &[u8],
    neg: &[u8],
) -> SecretWork {
    if TypeId::of::<F>() == TypeId::of::<RawFq>() {
        // SAFETY: `F` is `RawFq`, so these are the same types.
        let st = unsafe { &mut *(st as *mut SecretState<F> as *mut SecretState<RawFq>) };
        // SAFETY: `available` checked the target features.
        unsafe { ladders::<V>(st, dig, even, neg) }
    } else if TypeId::of::<F>() == TypeId::of::<RawFq2>() {
        // SAFETY: as above.
        let st = unsafe { &mut *(st as *mut SecretState<F> as *mut SecretState<RawFq2>) };
        // SAFETY: as above.
        unsafe { ladders::<V2>(st, dig, even, neg) }
    } else {
        unreachable!("run without available");
    }
}

/// The working memory of the lane ladders, kept in [`SecretState`] between calls.
#[derive(Default)]
pub(super) struct LaneState {
    /// Per group, part and entry: `x` then `y`.
    tab: Vec<u64>,
    /// Per group: `x` then `y` of the partial sums, of `2P` while the tables are built,
    /// and of the entries a round adds.
    acc: Vec<u64>,
    two: Vec<u64>,
    q: Vec<u64>,
    /// Per group of a round: its denominator, the denominator's norm and the running
    /// product before it.
    den: Vec<u64>,
    nrm: Vec<u64>,
    pre: Vec<u64>,
    /// Per group: the lanes that left the batch.
    flag: Vec<u8>,
}

/// `v` with room for `n` elements, its old contents kept: what is read was written first.
fn room<T: Copy>(v: &mut Vec<T>, n: usize, x: T) {
    if v.len() < n {
        v.resize(n, x);
    }
}

/// A call's sizes and the memory of [`LaneState`], which holds every index below: what
/// the rounds share. Nothing in it follows a scalar but what the pointers lead to.
struct Call<L> {
    /// Ladders, groups of eight of them, parts a scalar, digits a part.
    n: usize,
    ng: usize,
    dims: usize,
    nd: usize,
    tab: *mut u64,
    acc: *mut u64,
    two: *mut u64,
    q: *mut u64,
    den: *mut u64,
    nrm: *mut u64,
    pre: *mut u64,
    flag: *mut u8,
    /// The recoding of [`super::recode`], `n` ladders of it.
    dig: *const u8,
    even: *const u8,
    neg: *const u8,
    one: L,
}

impl<L: Sec> Call<L> {
    /// u64 an element: eight lanes a limb.
    const W: usize = L::LIMBS * 8;

    /// The ladder in lane `l` of group `g`; the lanes past the last repeat it.
    #[inline(always)]
    fn lane(&self, g: usize, l: usize) -> usize {
        (8 * g + l).min(self.n - 1)
    }

    /// Entry `e` of part `d` of group `g`: `x`, and `y` at [`Self::W`] past it.
    #[inline(always)]
    unsafe fn at(&self, g: usize, d: usize, e: usize) -> *mut u64 {
        self.tab
            .add(((g * self.dims + d) * TABLE + e) * 2 * Self::W)
    }

    /// The partial sum of group `g`: `x`, and `y` at [`Self::W`] past it.
    #[inline(always)]
    unsafe fn sum(&self, g: usize) -> *mut u64 {
        self.acc.add(g * 2 * Self::W)
    }

    /// Bit `d` of `bits[j]` for the eight ladders of group `g`, as a lane mask.
    #[inline(always)]
    unsafe fn bits(&self, bits: *const u8, g: usize, d: usize) -> __mmask8 {
        let mut k = 0u8;
        for l in 0..8 {
            k |= (*bits.add(self.lane(g, l)) >> d & 1) << l;
        }
        k
    }
}

/// One round over the groups: `fwd(g)` is group `g`'s denominator, every lane nonzero,
/// and `back(g, 1 / den)` runs for every group, last first, from one inversion of the
/// lane products of the denominators' norms: [`ifma::invert_secret`] where `SECRET`, the
/// variable-time one for public values.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn round<L: Sec, const SECRET: bool>(
    c: &Call<L>,
    mut fwd: impl FnMut(usize) -> L,
    mut back: impl FnMut(usize, L),
) {
    let w = Call::<L>::W;
    let mut acc = [V::one(); CHAINS];
    for g in 0..c.ng {
        let k = g % CHAINS;
        let d = fwd(g);
        let n = d.norm();
        d.store(c.den.add(g * w));
        n.store(c.nrm.add(g * NW));
        acc[k].store(c.pre.add(g * NW));
        acc[k] = ifma::mul(&acc[k], &n);
    }
    // inv[k] = 1 / acc[k], from the inverse of the product of all four.
    let p01 = ifma::mul(&acc[0], &acc[1]);
    let p23 = ifma::mul(&acc[2], &acc[3]);
    let t = ifma::mul(&p01, &p23);
    let t = if SECRET {
        ifma::invert_secret(&t)
    } else {
        t.invert()
    };
    let i01 = ifma::mul(&t, &p23);
    let i23 = ifma::mul(&t, &p01);
    let mut inv = [
        ifma::mul(&i01, &acc[1]),
        ifma::mul(&i01, &acc[0]),
        ifma::mul(&i23, &acc[3]),
        ifma::mul(&i23, &acc[2]),
    ];
    for g in (0..c.ng).rev() {
        let k = g % CHAINS;
        let ik = ifma::mul(&inv[k], &V::load(c.pre.add(g * NW)));
        inv[k] = ifma::mul(&inv[k], &V::load(c.nrm.add(g * NW)));
        back(g, L::load(c.den.add(g * w)).inv_from_norm(&ik));
    }
}

/// `2 (x, y)` from `1 / 2y`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn dbl_with<L: Blk>(x: &L, y: &L, inv: &L) -> (L, L) {
    let xx = x.sqr();
    let l = xx.add(&xx).add(&xx).mul(inv);
    let x3 = l.sqr().sub(&x.add(x));
    let y3 = l.mul(&x.sub(&x3)).sub(y);
    (x3, y3)
}

/// `(x, y) + (qx, qy)` from `1 / (qx - x)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn add_with<L: Blk>(x: &L, y: &L, qx: &L, qy: &L, inv: &L) -> (L, L) {
    let l = qy.sub(y).mul(inv);
    let x3 = l.sqr().sub(x).sub(qx);
    let y3 = l.mul(&x.sub(&x3)).sub(y);
    (x3, y3)
}

/// The tables of `pts`, from the points alone, so in variable time: the odd multiples
/// `P, 3P, .. 15P` of every ladder, then their images under the endomorphisms for the
/// other parts. A ladder whose multiples collide, which no point of the prime-order
/// subgroup does, is flagged. No point has a `y` of zero: the caller took those out.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn tables<L: Sec>(c: &Call<L>, pts: &[[L::Raw; 2]])
where
    L::Raw: GlvField,
{
    use snarkrs_field::raw::RawField;
    let w = Call::<L>::W;
    // `endo_j(j, x, y) = (conj^c(x) kx_j, conj^c(y) ky_j)`, conjugated from `psi` on.
    let one_raw = <L::Raw as RawField>::ONE;
    let mut kx = [c.one; 4];
    let mut ky = [c.one; 4];
    for j in 1..c.dims {
        let (x, y) = <L::Raw as GlvField>::endo_j(j, one_raw, one_raw);
        kx[j] = L::enter(&[x; 8]);
        ky[j] = L::enter(&[y; 8]);
    }
    // Entry `e` of every part of group `g`, from part 0's.
    let store = |g: usize, e: usize, x: &L, y: &L| {
        x.store(c.at(g, 0, e));
        y.store(c.at(g, 0, e).add(w));
        for d in 1..c.dims {
            let (xd, yd) = if d >= 2 {
                (x.conj().mul(&kx[d]), y.conj().mul(&ky[d]))
            } else {
                (x.mul(&kx[d]), *y)
            };
            xd.store(c.at(g, d, e));
            yd.store(c.at(g, d, e).add(w));
        }
    };
    for g in 0..c.ng {
        let x = L::enter(&core::array::from_fn(|l| pts[c.lane(g, l)][0]));
        let y = L::enter(&core::array::from_fn(|l| pts[c.lane(g, l)][1]));
        x.store(c.sum(g));
        y.store(c.sum(g).add(w));
        store(g, 0, &x, &y);
    }
    round::<L, false>(
        c,
        |g| {
            let y = L::load(c.sum(g).add(w));
            y.add(&y)
        },
        |g, inv| {
            let (x2, y2) = dbl_with(&L::load(c.sum(g)), &L::load(c.sum(g).add(w)), &inv);
            x2.store(c.two.add(g * 2 * w));
            y2.store(c.two.add(g * 2 * w + w));
        },
    );
    for e in 1..TABLE {
        round::<L, false>(
            c,
            |g| {
                let d = L::load(c.two.add(g * 2 * w)).sub(&L::load(c.sum(g)));
                // An odd multiple of a point of odd prime order is never plus or minus
                // its double; belt and braces, on public data.
                let z = d.is_zero();
                *c.flag.add(g) |= z;
                L::select(z, &c.one, &d)
            },
            |g, inv| {
                let (x3, y3) = add_with(
                    &L::load(c.sum(g)),
                    &L::load(c.sum(g).add(w)),
                    &L::load(c.two.add(g * 2 * w)),
                    &L::load(c.two.add(g * 2 * w + w)),
                    &inv,
                );
                x3.store(c.sum(g));
                y3.store(c.sum(g).add(w));
                store(g, e, &x3, &y3);
            },
        );
    }
}

/// Digit `i` of part `d` for group `g`: every lane's entry out of all eight of its
/// part's, with its sign.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn scan<L: Sec>(c: &Call<L>, g: usize, d: usize, i: usize) -> (L, L) {
    let w = Call::<L>::W;
    let mut x = [0u64; 8];
    for (l, x) in x.iter_mut().enumerate() {
        *x = u64::from(*c.dig.add((c.lane(g, l) * c.dims + d) * c.nd + i));
    }
    let x = _mm512_loadu_si512(x.as_ptr() as *const _);
    let negate = _mm512_test_epi64_mask(x, _mm512_set1_epi64(0x80));
    let idx = _mm512_and_si512(x, _mm512_set1_epi64(0x7f));
    let mut rx = L::load(c.at(g, d, 0));
    let mut ry = L::load(c.at(g, d, 0).add(w));
    for e in 1..TABLE {
        let k = _mm512_cmpeq_epi64_mask(idx, _mm512_set1_epi64(e as i64));
        rx = L::select(k, &L::load(c.at(g, d, e)), &rx);
        ry = L::select(k, &L::load(c.at(g, d, e).add(w)), &ry);
    }
    (rx, L::select(negate, &ry.neg(), &ry))
}

/// One doubling round: every partial sum doubled.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn dbl_round<L: Sec>(c: &Call<L>) {
    let w = Call::<L>::W;
    round::<L, true>(
        c,
        |g| {
            // No point of either group has a `y` of zero; a ladder that left the curve
            // after a flagged addition might.
            let y = L::load(c.sum(g).add(w));
            let d = y.add(&y);
            let z = d.is_zero();
            *c.flag.add(g) |= z;
            L::select(z, &c.one, &d)
        },
        |g, inv| {
            let (x3, y3) = dbl_with(&L::load(c.sum(g)), &L::load(c.sum(g).add(w)), &inv);
            x3.store(c.sum(g));
            y3.store(c.sum(g).add(w));
        },
    );
}

/// One addition round: `entry(g)` added to the partial sums of group `g`, and the sum
/// kept in the lanes of `keep(g)`.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn add_round<L: Sec>(
    c: &Call<L>,
    entry: impl Fn(usize) -> (L, L),
    keep: impl Fn(usize) -> __mmask8,
) {
    let w = Call::<L>::W;
    round::<L, true>(
        c,
        |g| {
            let (qx, qy) = entry(g);
            qx.store(c.q.add(g * 2 * w));
            qy.store(c.q.add(g * 2 * w + w));
            let d = qx.sub(&L::load(c.sum(g)));
            // A shared `x` has no slope: the lane leaves the batch, and carries on with a
            // harmless denominator.
            let z = d.is_zero();
            *c.flag.add(g) |= z & keep(g);
            L::select(z, &c.one, &d)
        },
        |g, inv| {
            let (x, y) = (L::load(c.sum(g)), L::load(c.sum(g).add(w)));
            let (x3, y3) = add_with(
                &x,
                &y,
                &L::load(c.q.add(g * 2 * w)),
                &L::load(c.q.add(g * 2 * w + w)),
                &inv,
            );
            let k = keep(g);
            L::select(k, &x3, &x).store(c.sum(g));
            L::select(k, &y3, &y).store(c.sum(g).add(w));
        },
    );
}

/// The ladders over the tables of [`tables`], into the partial sums: every loop here is
/// counted by the call's sizes, and everything a digit decides is a blend. Returns the
/// rounds, doublings, additions and lookups it ran.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ladder<L: Sec>(c: &Call<L>) -> SecretWork {
    let w = Call::<L>::W;
    let n = c.n as u64;
    let mut work = SecretWork::default();
    for g in 0..c.ng {
        let (x, y) = scan(c, g, 0, c.nd - 1);
        x.store(c.sum(g));
        y.store(c.sum(g).add(w));
    }
    work.lookups += n;
    for i in (0..c.nd).rev() {
        if i + 1 < c.nd {
            for _ in 0..WIN {
                dbl_round(c);
                work.rounds += 1;
                work.doublings += n;
            }
        }
        for d in (i + 1 == c.nd) as usize..c.dims {
            add_round(c, |g| scan(c, g, d, i), |_| 0xff);
            work.rounds += 1;
            work.additions += n;
            work.lookups += n;
        }
    }
    // An even magnitude was recoded as itself plus one: take the part's point off again,
    // which for a negative part is adding it.
    for d in 0..c.dims {
        add_round(
            c,
            |g| {
                let y = L::load(c.at(g, d, 0).add(w));
                let minus = !c.bits(c.neg, g, d);
                (L::load(c.at(g, d, 0)), L::select(minus, &y.neg(), &y))
            },
            |g| c.bits(c.even, g, d),
        );
        work.rounds += 1;
        work.additions += n;
    }
    work
}

/// The ladders of `st.pts`, as [`super::ladders`]. One symbol a group in a build: never
/// inlined into [`run`], which has no target features.
#[target_feature(enable = "avx512f,avx512ifma")]
unsafe fn ladders<L: Sec>(
    st: &mut SecretState<L::Raw>,
    dig: &[u8],
    even: &[u8],
    neg: &[u8],
) -> SecretWork
where
    L::Raw: GlvField,
{
    use snarkrs_field::raw::RawField;
    let (dims, nd) = (<L::Raw as GlvField>::DIMS, digits::<L::Raw>());
    let w = Call::<L>::W;
    let n = st.pts.len();
    let ng = n.div_ceil(8);
    assert!(dig.len() >= n * dims * nd && even.len() >= n && neg.len() >= n);
    let mut ls = core::mem::take(&mut st.lanes);
    room(&mut ls.tab, ng * dims * TABLE * 2 * w, 0);
    room(&mut ls.acc, ng * 2 * w, 0);
    room(&mut ls.two, ng * 2 * w, 0);
    room(&mut ls.q, ng * 2 * w, 0);
    room(&mut ls.den, ng * w, 0);
    room(&mut ls.nrm, ng * NW, 0);
    room(&mut ls.pre, ng * NW, 0);
    ls.flag.clear();
    ls.flag.resize(ng, 0);
    let c = Call::<L> {
        n,
        ng,
        dims,
        nd,
        tab: ls.tab.as_mut_ptr(),
        acc: ls.acc.as_mut_ptr(),
        two: ls.two.as_mut_ptr(),
        q: ls.q.as_mut_ptr(),
        den: ls.den.as_mut_ptr(),
        nrm: ls.nrm.as_mut_ptr(),
        pre: ls.pre.as_mut_ptr(),
        flag: ls.flag.as_mut_ptr(),
        dig: dig.as_ptr(),
        even: even.as_ptr(),
        neg: neg.as_ptr(),
        one: L::one(),
    };
    tables(&c, &st.pts);
    let mut work = ladder(&c);
    work.ladders = n as u64;
    work.rounds += TABLE as u64;

    st.acc.clear();
    st.acc.resize(n, [<L::Raw as RawField>::ZERO; 2]);
    for g in 0..ng {
        let x = L::load(c.sum(g)).leave();
        let y = L::load(c.sum(g).add(w)).leave();
        for l in 0..(n - 8 * g).min(8) {
            st.acc[8 * g + l] = [x[l], y[l]];
            st.flag[8 * g + l] |= ls.flag[g] >> l & 1;
        }
    }
    // The partial sums, the entries read and the denominators are as secret as the
    // digits.
    ls.acc[..ng * 2 * w].fill(0);
    ls.q[..ng * 2 * w].fill(0);
    ls.den[..ng * w].fill(0);
    ls.nrm[..ng * NW].fill(0);
    ls.pre[..ng * NW].fill(0);
    st.lanes = ls;
    work
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_field::Fq;

    /// The constant-time lane inversion against the variable one, and zero for a zero.
    #[test]
    fn invert_secret_is_invert() {
        if !ifma::available() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(45);
        // SAFETY: the CPU was checked.
        unsafe {
            for _ in 0..500 {
                let xs: [RawFq; 8] = core::array::from_fn(|_| RawFq::from_fq(&Fq::rand(&mut rng)));
                let x = V::enter(&xs);
                let got = ifma::invert_secret(&x).leave();
                assert_eq!(got, x.invert().leave());
                for (g, x) in got.iter().zip(&xs) {
                    assert_eq!(g.mul(*x), RawFq::ONE);
                }
            }
            let mut xs = [RawFq::ONE; 8];
            xs[3] = RawFq::ZERO;
            assert_eq!(
                ifma::invert_secret(&V::enter(&xs)).leave(),
                [RawFq::ZERO; 8]
            );
        }
    }
}
