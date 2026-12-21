//! `[k_i] P_i` on BN254 for secret scalars: the batch of [`super::mul_batch_in`] with
//! nothing that follows a scalar. A ceremony contribution multiplies every point by a
//! power of its toxic waste, and the batched ladder recodes its scalars as a sparse NAF,
//! so which ladders add in a round, which table row they read and how many rounds a batch
//! takes all follow the digits, and its shared inversion is variable time. This is
//! `bls12_381::batch::secret` on BN254's split.
//!
//! Here every ladder of a batch does the same operations in the same rounds whatever its
//! scalar:
//!
//! - The scalar's standard form comes from one Montgomery product on the raw limbs and is
//!   split by Babai rounding in fixed-length arithmetic ([`GlvField::split_limbs`]): two
//!   signed halves on G1, four signed parts along `phi` and `psi` on G2.
//! - Each part's magnitude is taken under a mask and made odd (one is added to an even
//!   magnitude and the part's point taken off again at the end under a mask), then recoded
//!   in radix 16 with every digit odd, `-15 ..= 15`, so a part of `b` bits is `b / 4 + 1`
//!   digits, none zero: four doublings and one addition per part a digit, for every
//!   ladder. The part's sign rides on its digits' signs.
//! - A table entry is read by scanning all eight entries of its part under masks, and its
//!   sign applied under a mask.
//! - The round's shared inversion is the constant-time safegcd of
//!   [`RawFq::inv_secret`](snarkrs_field::raw::RawFq::inv_secret).
//!
//! What is left: an addition whose two points share an `x` cannot be done by the slope
//! formula. Its ladder is flagged, carries on with a harmless denominator and is redone at
//! the end by plain double-and-add, which is not constant time. That needs the partial
//! scalar to equal plus or minus a table index modulo `r`: scalar zero, and a handful of
//! small values, none of which a random key's powers reach except with negligible
//! probability. A point at infinity or a `y` of zero is input data, not a secret, and is
//! taken out up front. The table of odd multiples depends on the points alone and is built
//! with the variable-time inversion.
//!
//! Every finite point must be on the curve and, on G2, in the order-`r` subgroup: `psi`
//! and `phi` are the scalar multiples only there. The callers check.
//!
//! On x86_64 with AVX-512 IFMA the ladders run eight a vector on the radix-2^52 lanes
//! ([`lanes`]): the same recoding, rounds and exits, a table entry blended out of its
//! part's eight under lane masks, and the round's inversion still the one safegcd. The
//! results are affine and canonical on both, so the bytes are the same.
//!
//! The field layer is the raw one (`mulx` and `cmov` assembly on x86_64, `csel` assembly
//! on aarch64, masked blends in the portable fallback), which does not branch on a value.
//! The Rust here is written without secret-dependent branches or indices, which the
//! language does not promise to keep; the tests at the bottom pin the operation and round
//! counts across scalars.
//!
//! The entry points hold [`Dit`] on aarch64. Apple's M1 and M2 have no switch for their
//! data memory-dependent prefetcher, so there it still sees the ladders' values; x86's
//! DOITM is the kernel's to set and is not touched.

use ark_ec::short_weierstrass::Affine;
use ark_ec::CurveGroup;
use ark_ff::PrimeField;
use snarkrs_field::raw::{RawField, RawFr, FR_MOD};
use snarkrs_field::Fr;

use super::batch::invert_pairs_by;
use super::GlvField;
use crate::xyzz::RawCurve;

pub mod device;
#[cfg(target_arch = "x86_64")]
mod lanes;

/// Bits a digit: radix 16, odd digits, the eight odd multiples of [`TABLE`].
const WIN: u32 = 4;
/// Odd multiples a part: `1, 3, .. 15`.
const TABLE: usize = 8;

/// What a secret-path call did. A function of the batch's size and of which points are
/// finite, never of a scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecretWork {
    /// Ladders that ran: finite points.
    pub ladders: u64,
    /// Shared inversions, one a round.
    pub rounds: u64,
    pub doublings: u64,
    pub additions: u64,
    /// Table entries read, each by a scan of its part's eight.
    pub lookups: u64,
    /// Ladders redone by double-and-add; zero unless a scalar is one of the values the
    /// module doc names.
    pub redone: u64,
}

/// PSTATE.DIT set on this thread for as long as the guard lives, on an aarch64 core that
/// has FEAT_DIT, and put back as it was when it drops; nothing elsewhere. With it set, the
/// data-processing instructions the field layer runs on take a time independent of their
/// operands, and on Apple's M3 and later the data memory-dependent prefetcher stays off.
/// The secret entry points of this module and of `bls12_381::batch::secret` take one.
/// x86_64 has no equivalent a process can set: DOITM is a bit of an MSR, the kernel's.
pub struct Dit {
    #[cfg(target_arch = "aarch64")]
    prev: Option<bool>,
    /// PSTATE is the thread's: the guard must drop where it was made.
    _thread: core::marker::PhantomData<*const ()>,
}

impl Dit {
    #[inline]
    pub fn on() -> Self {
        #[cfg(target_arch = "aarch64")]
        let prev = std::arch::is_aarch64_feature_detected!("dit").then(|| {
            // SAFETY: the core has FEAT_DIT, just checked, and the bit changes timing alone.
            unsafe {
                let prev = dit::get();
                dit::set(true);
                prev
            }
        });
        Dit {
            #[cfg(target_arch = "aarch64")]
            prev,
            _thread: core::marker::PhantomData,
        }
    }

    /// Whether PSTATE.DIT is set on this thread; `false` where there is none.
    pub fn is_set() -> bool {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dit") {
            // SAFETY: as in `on`.
            return unsafe { dit::get() };
        }
        false
    }
}

impl Drop for Dit {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        if let Some(prev) = self.prev {
            // SAFETY: as in `on`; `prev` is only `Some` on a core with FEAT_DIT.
            unsafe { dit::set(prev) }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod dit {
    use core::arch::asm;

    /// No `nomem`: the asm is then a compiler barrier, so loads and stores of the ladder are
    /// not moved out of the window.
    #[target_feature(enable = "dit")]
    pub(super) unsafe fn get() -> bool {
        let v: u64;
        asm!("mrs {}, DIT", out(reg) v, options(nostack, preserves_flags));
        v >> 24 & 1 == 1
    }

    #[target_feature(enable = "dit")]
    pub(super) unsafe fn set(on: bool) {
        if on {
            asm!("msr DIT, #1", options(nostack, preserves_flags));
        } else {
            asm!("msr DIT, #0", options(nostack, preserves_flags));
        }
    }
}

/// Digits of a part on `F`.
pub fn digits<F: GlvField>() -> usize {
    (F::PART_BITS / WIN) as usize + 1
}

/// All ones for `true`.
#[inline(always)]
fn mask(b: bool) -> u64 {
    (b as u64).wrapping_neg()
}

/// `a` where `m` is all ones, `b` where it is zero, word by word.
#[inline(always)]
fn select<T: Copy>(m: u64, a: &T, b: &T) -> T {
    const {
        assert!(size_of::<T>().is_multiple_of(8) && align_of::<T>() == 8);
    }
    let mut r = *b;
    // Through `black_box`: a mask the compiler can see is all ones or zero makes the blend
    // a select, and a run of selects over a table a branch on the digit that picks them.
    let m = core::hint::black_box(m);
    // SAFETY: `T` is `Copy`, made of whole u64 words with no padding (limb arrays and
    // structs of them), so every word is initialised and any word pattern taken from two
    // valid values word-wise is read back only as one of the two.
    unsafe {
        let n = size_of::<T>() / 8;
        let (pa, pr) = (a as *const T as *const u64, &mut r as *mut T as *mut u64);
        for i in 0..n {
            let (x, y) = (pa.add(i).read(), pr.add(i).read());
            pr.add(i).write(y ^ ((x ^ y) & m));
        }
    }
    r
}

/// All ones when every word of `x` is zero: a field element's test for zero without the
/// early exit a comparison may take.
#[inline(always)]
fn zero_mask<T: Copy>(x: &T) -> u64 {
    const {
        assert!(size_of::<T>().is_multiple_of(8) && align_of::<T>() == 8);
    }
    let mut or = 0u64;
    // SAFETY: as in `select`, `T` is whole initialised u64 words.
    unsafe {
        let p = x as *const T as *const u64;
        for i in 0..size_of::<T>() / 8 {
            or |= p.add(i).read();
        }
    }
    ((or | or.wrapping_neg()) >> 63).wrapping_sub(1)
}

/// The digits of every ladder: `dig[(j dims + d) digits + i]` is digit `i` of part `d` of
/// scalar `j` as its table index, bit 7 set for a negated entry. Bit `d` of `even[j]` says
/// the part's magnitude was even and recoded as itself plus one, and bit `d` of `neg[j]`
/// that the part is negative.
fn recode<F: GlvField>(scalars: &[Fr], dig: &mut Vec<u8>, even: &mut Vec<u8>, neg: &mut Vec<u8>) {
    let (dims, nd) = (F::DIMS, digits::<F>());
    dig.clear();
    dig.resize(scalars.len() * dims * nd, 0);
    even.clear();
    even.resize(scalars.len(), 0);
    neg.clear();
    neg.resize(scalars.len(), 0);
    for (j, k) in scalars.iter().enumerate() {
        // Out of Montgomery form on the raw limbs: ark's own conversion ends on a branch.
        let limbs = RawFr::from_fr(k).mul(RawFr([1, 0, 0, 0])).0;
        let parts = F::split_limbs(&limbs);
        for d in 0..dims {
            // The sign as a word, and the magnitude under it.
            let s = (parts[d] >> 127) as u128;
            let mag = (parts[d] as u128 ^ s).wrapping_sub(s);
            let sign = s as u8 & 1;
            neg[j] |= sign << d;
            let e = (!mag as u8) & 1;
            even[j] |= e << d;
            let mut k = mag + u128::from(e);
            let out = &mut dig[(j * dims + d) * nd..][..nd];
            for o in out[..nd - 1].iter_mut() {
                // An odd digit in -15 ..= 15 with `k - digit` a multiple of 32.
                let x = (k & 31) as i32 - 16;
                k = (k >> 5) << 1 | 1;
                let s = x >> 31;
                let abs = ((x ^ s) - s) as u8;
                *o = (abs >> 1) | ((s as u8 & 1) ^ sign) << 7;
            }
            // What is left is 1: the magnitude is below `2^(PART_BITS - 1)`.
            debug_assert_eq!(k, 1);
            out[nd - 1] = sign << 7;
        }
    }
}

/// The working memory of the secret ladder, kept between calls.
pub struct SecretState<F: GlvField> {
    tab: Vec<[F; 2]>,
    two: Vec<[F; 2]>,
    acc: Vec<[F; 2]>,
    q: Vec<[F; 2]>,
    den: Vec<F>,
    norm: Vec<F::Norm>,
    pre: Vec<F::Norm>,
    dig: Vec<u8>,
    even: Vec<u8>,
    neg: Vec<u8>,
    flag: Vec<u8>,
    live: Vec<usize>,
    pts: Vec<[F; 2]>,
    ks: Vec<Fr>,
    #[cfg(target_arch = "x86_64")]
    lanes: lanes::LaneState,
}

impl<F: GlvField> Default for SecretState<F> {
    fn default() -> Self {
        SecretState {
            tab: Vec::new(),
            two: Vec::new(),
            acc: Vec::new(),
            q: Vec::new(),
            den: Vec::new(),
            norm: Vec::new(),
            pre: Vec::new(),
            dig: Vec::new(),
            even: Vec::new(),
            neg: Vec::new(),
            flag: Vec::new(),
            live: Vec::new(),
            pts: Vec::new(),
            ks: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            lanes: Default::default(),
        }
    }
}

/// `p * k` by plain double-and-add, for a ladder that left its batch.
fn exact<P>(p: &Affine<P>, k: &Fr) -> Affine<P>
where
    P: ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
{
    ark_ec::scalar_mul::sw_double_and_add_affine(p, k.into_bigint()).into_affine()
}

/// `out[i] = [k_i] P_i` with the scalars secret: see the module. Every finite `P_i` must
/// be on the curve and in the order-`r` subgroup.
pub fn mul_batch_secret_in<P>(
    st: &mut SecretState<P::RF>,
    points: &[Affine<P>],
    scalars: &[Fr],
    out: &mut [Affine<P>],
) -> SecretWork
where
    P: RawCurve + ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
    P::RF: GlvField,
{
    let _dit = Dit::on();
    #[cfg(target_arch = "x86_64")]
    let laned = lanes::available::<P::RF>();
    #[cfg(not(target_arch = "x86_64"))]
    let laned = false;
    mul_batch_secret_on(st, points, scalars, out, laned)
}

/// [`mul_batch_secret_in`] on the lane ladders where `laned`, which the machine must
/// then have, and on the scalar ones otherwise.
fn mul_batch_secret_on<P>(
    st: &mut SecretState<P::RF>,
    points: &[Affine<P>],
    scalars: &[Fr],
    out: &mut [Affine<P>],
    laned: bool,
) -> SecretWork
where
    P: RawCurve + ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
    P::RF: GlvField,
{
    assert_eq!(points.len(), scalars.len(), "one scalar per point");
    assert_eq!(points.len(), out.len(), "one output per point");
    // Which points are finite is the input's, not the key's.
    st.live.clear();
    st.pts.clear();
    st.ks.clear();
    // Room for every scalar up front: a push that grows the buffer frees the old one with
    // the scalars before it still in it.
    st.ks.reserve_exact(points.len());
    for (i, p) in points.iter().enumerate() {
        out[i] = Affine::identity();
        if p.infinity {
            continue;
        }
        let (x, y) = P::raw_xy(p);
        if y.is_zero() {
            // Not a point of either group: no doubling. Exact, and public.
            out[i] = exact(p, &scalars[i]);
            continue;
        }
        st.live.push(i);
        st.pts.push([x, y]);
        st.ks.push(scalars[i]);
    }
    let n = st.live.len();
    if n == 0 {
        return SecretWork::default();
    }
    let (mut dig, mut even, mut neg) = (
        core::mem::take(&mut st.dig),
        core::mem::take(&mut st.even),
        core::mem::take(&mut st.neg),
    );
    recode::<P::RF>(&st.ks, &mut dig, &mut even, &mut neg);
    st.flag.clear();
    st.flag.resize(n, 0);
    #[cfg(target_arch = "x86_64")]
    let mut work = if laned {
        lanes::run(st, &dig, &even, &neg)
    } else {
        ladders::<P::RF>(st, &dig, &even, &neg)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let mut work = {
        debug_assert!(!laned);
        ladders::<P::RF>(st, &dig, &even, &neg)
    };
    for (j, &i) in st.live.iter().enumerate() {
        if st.flag[j] != 0 {
            work.redone += 1;
            out[i] = exact(&points[i], &scalars[i]);
        } else {
            let [x, y] = st.acc[j];
            out[i] = Affine::new_unchecked(P::field_back(x), P::field_back(y));
        }
    }
    // The digits and the results' working copies are the key's.
    dig.fill(0);
    even.fill(0);
    neg.fill(0);
    st.ks.fill(Fr::from(0u64));
    st.acc.fill([P::RF::ZERO; 2]);
    st.dig = dig;
    st.even = even;
    st.neg = neg;
    work
}

/// `P_i *= k_i` in place with the scalars secret, through [`mul_batch_secret_in`].
pub fn scale_secret_in<P>(
    st: &mut SecretState<P::RF>,
    points: &mut [Affine<P>],
    scalars: &[Fr],
) -> SecretWork
where
    P: RawCurve + ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
    P::RF: GlvField,
{
    let input = points.to_vec();
    mul_batch_secret_in(st, &input, scalars, points)
}

/// `a b` by one Montgomery product on the raw limbs, whose reduction is a masked
/// subtraction (`cmov` or `csel` in the assembly kernels, a blend in the portable one).
/// ark's own product ends on a compare and branch against the modulus. No [`Dit`] of its
/// own: setting it costs more than the product, so a caller outside a guard takes one.
#[inline]
pub fn fr_mul(a: &Fr, b: &Fr) -> Fr {
    RawFr::from_fr(a).mul(RawFr::from_fr(b)).to_fr()
}

/// `base^exp` by [`fr_mul`], for a secret base. The exponent is public: which products
/// run follows its bits and nothing else.
pub fn fr_pow(base: &Fr, exp: &[u64]) -> Fr {
    let _dit = Dit::on();
    let mut r = RawFr::from_fr(&<Fr as ark_ff::Field>::ONE);
    let b = RawFr::from_fr(base);
    for i in (0..exp.len() * 64).rev() {
        r = r.mul(r);
        if exp[i / 64] >> (i % 64) & 1 == 1 {
            r = r.mul(b);
        }
    }
    r.to_fr()
}

/// `1 / x` for a secret nonzero `x`, as `x^(r - 2)` by [`fr_pow`]: the same products for
/// every `x`, where ark's inverse is a binary GCD whose steps follow the value. Zero
/// comes back as zero.
pub fn fr_inv(x: &Fr) -> Fr {
    let mut e = FR_MOD;
    e[0] -= 2;
    fr_pow(x, &e)
}

/// Points per task of [`scale_secret`], which is also the batch its ladders share an
/// inversion across.
const SECRET_TASK: usize = 1024;
/// [`SECRET_TASK`] on the IFMA lanes, where a batch's tables are read whole every
/// addition round: 1,024 ladders' are 1.3 MB on G1 and 5.2 MB on G2, against the 2 MB of
/// L2 a core's two threads share.
#[cfg(target_arch = "x86_64")]
const LANE_TASK: usize = 512;

/// `P_i *= first * inc^i` in place for secret `first` and `inc`, every point in the
/// prime-order subgroup: [`scale_secret_in`] over the pool, the scalars by [`fr_mul`].
pub fn scale_secret<P>(points: &mut [Affine<P>], first: Fr, inc: Fr)
where
    P: RawCurve + ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
    P::RF: GlvField,
{
    use rayon::prelude::*;
    #[cfg(target_arch = "x86_64")]
    let task = if lanes::available::<P::RF>() {
        LANE_TASK
    } else {
        SECRET_TASK
    };
    #[cfg(not(target_arch = "x86_64"))]
    let task = SECRET_TASK;
    points.par_chunks_mut(task).enumerate().for_each_init(
        SecretState::default,
        |st, (k, chunk)| {
            let _dit = Dit::on();
            let mut t = fr_mul(&first, &fr_pow(&inc, &[(k * task) as u64]));
            let mut scalars: Vec<Fr> = (0..chunk.len())
                .map(|_| {
                    let s = t;
                    t = fr_mul(&t, &inc);
                    s
                })
                .collect();
            scale_secret_in(st, chunk, &scalars);
            scalars.fill(Fr::from(0u64));
        },
    );
}

/// Entry `x & 127` of the eight at `tab`, negated when bit 7 of `x` is set.
#[inline(always)]
fn lookup<F: GlvField>(tab: &[[F; 2]], x: u8) -> [F; 2] {
    let idx = u64::from(x & 127);
    let mut r = tab[0];
    for (e, t) in tab.iter().enumerate().skip(1) {
        r = select(mask(idx == e as u64), t, &r);
    }
    let neg = r[1].neg();
    r[1] = select(mask(x >> 7 != 0), &neg, &r[1]);
    r
}

#[inline(always)]
fn dbl_with<F: RawField>(p: [F; 2], inv: F) -> [F; 2] {
    let xx = p[0].sqr();
    let l = xx.double().add(xx).mul(inv);
    let x3 = l.sqr().sub(p[0].double());
    [x3, l.mul(p[0].sub(x3)).sub(p[1])]
}

#[inline(always)]
fn add_with<F: RawField>(p: [F; 2], q: [F; 2], inv: F) -> [F; 2] {
    let l = q[1].sub(p[1]).mul(inv);
    let x3 = l.sqr().sub(p[0]).sub(q[0]);
    [x3, l.mul(p[0].sub(x3)).sub(p[1])]
}

/// `f(k, 1 / den[k], ..)` for every `k`, two at a time, from one inversion in `Fq` done by
/// `inv` over the norms of `den`.
#[inline(always)]
fn invert_pairs<F: GlvField>(
    den: &[F],
    norm: &mut Vec<F::Norm>,
    pre: &mut Vec<F::Norm>,
    inv: impl Fn(F::Norm) -> F::Norm,
    mut f: impl FnMut(usize, F, Option<(usize, F)>),
) {
    let nd = F::norms(den, norm);
    invert_pairs_by(nd, pre, inv, |k, i, other| {
        f(
            k,
            den[k].inv_from_norm(i),
            other.map(|(k2, i2)| (k2, den[k2].inv_from_norm(i2))),
        )
    });
}

/// The ladders of `st.pts`, into `st.acc` and `st.flag`.
fn ladders<F: GlvField>(
    st: &mut SecretState<F>,
    dig: &[u8],
    even: &[u8],
    neg: &[u8],
) -> SecretWork {
    let (dims, nd) = (F::DIMS, digits::<F>());
    let n = st.pts.len();
    let one = F::ONE;
    let mut work = SecretWork {
        ladders: n as u64,
        ..SecretWork::default()
    };
    let at = |j: usize, d: usize| (j * dims + d) * TABLE;

    // The tables, from the points alone: variable time is fine here.
    let vartime = |x: F::Norm| x.inv();
    if st.tab.len() < n * dims * TABLE {
        st.tab.resize(n * dims * TABLE, [F::ZERO; 2]);
    }
    st.den.clear();
    st.den.extend(st.pts.iter().map(|p| p[1].double()));
    st.two.clear();
    st.two.resize(n, [F::ZERO; 2]);
    let (pts, two) = (&st.pts, &mut st.two);
    invert_pairs(
        &st.den,
        &mut st.norm,
        &mut st.pre,
        vartime,
        |j, inv, other| {
            two[j] = dbl_with(pts[j], inv);
            if let Some((j2, inv2)) = other {
                two[j2] = dbl_with(pts[j2], inv2);
            }
        },
    );
    for (j, p) in st.pts.iter().enumerate() {
        st.tab[at(j, 0)] = *p;
    }
    for e in 1..TABLE {
        st.den.clear();
        for j in 0..n {
            let d = st.two[j][0].sub(st.tab[at(j, 0) + e - 1][0]);
            // An odd multiple of a point of odd prime order is never plus or minus its
            // double; belt and braces, on public data.
            let z = d.is_zero();
            st.flag[j] |= z as u8;
            st.den.push(if z { one } else { d });
        }
        let (tab, two) = (&mut st.tab, &st.two);
        invert_pairs(
            &st.den,
            &mut st.norm,
            &mut st.pre,
            vartime,
            |j, inv, other| {
                tab[at(j, 0) + e] = add_with(tab[at(j, 0) + e - 1], two[j], inv);
                if let Some((j2, inv2)) = other {
                    tab[at(j2, 0) + e] = add_with(tab[at(j2, 0) + e - 1], two[j2], inv2);
                }
            },
        );
    }
    for j in 0..n {
        // An odd part's table is `phi` of the one before it, as in the variable ladder.
        for d in 1..dims {
            let (src, k) = if d % 2 == 1 { (d - 1, 1) } else { (0, d) };
            for e in 0..TABLE {
                let [x, y] = st.tab[at(j, src) + e];
                let (x, y) = F::endo_j(k, x, y);
                st.tab[at(j, d) + e] = [x, y];
            }
        }
    }
    work.rounds += TABLE as u64;

    // One addition round: `acc[j] += q[j]`, kept where `keep[j]` is all ones.
    let add_round = |st: &mut SecretState<F>, keep: &dyn Fn(usize) -> u64| {
        st.den.clear();
        for j in 0..n {
            let d = st.q[j][0].sub(st.acc[j][0]);
            let z = zero_mask(&d);
            st.flag[j] |= (z & keep(j)) as u8 & 1;
            st.den.push(select(z, &one, &d));
        }
        let (acc, q) = (&mut st.acc, &st.q);
        let mut step = |j: usize, inv: F| {
            let r = add_with(acc[j], q[j], inv);
            acc[j] = select(keep(j), &r, &acc[j]);
        };
        invert_pairs(
            &st.den,
            &mut st.norm,
            &mut st.pre,
            F::Norm::inv_secret,
            |j, inv, other| {
                step(j, inv);
                if let Some((j2, inv2)) = other {
                    step(j2, inv2);
                }
            },
        );
    };
    let always = |_: usize| u64::MAX;

    st.acc.clear();
    st.acc.reserve_exact(n);
    st.q.clear();
    st.q.resize(n, [F::ZERO; 2]);
    for j in 0..n {
        let x = dig[(j * dims) * nd + nd - 1];
        st.acc.push(lookup(&st.tab[at(j, 0)..][..TABLE], x));
    }
    work.lookups += n as u64;
    for i in (0..nd).rev() {
        if i + 1 < nd {
            for _ in 0..WIN {
                st.den.clear();
                for j in 0..n {
                    // No point of either group has a `y` of zero; a ladder that left the
                    // curve after a flagged addition might.
                    let d = st.acc[j][1].double();
                    let z = zero_mask(&d);
                    st.flag[j] |= z as u8 & 1;
                    st.den.push(select(z, &one, &d));
                }
                let acc = &mut st.acc;
                invert_pairs(
                    &st.den,
                    &mut st.norm,
                    &mut st.pre,
                    F::Norm::inv_secret,
                    |j, inv, other| {
                        acc[j] = dbl_with(acc[j], inv);
                        if let Some((j2, inv2)) = other {
                            acc[j2] = dbl_with(acc[j2], inv2);
                        }
                    },
                );
                work.rounds += 1;
                work.doublings += n as u64;
            }
        }
        for d in (i + 1 == nd) as usize..dims {
            for j in 0..n {
                let x = dig[(j * dims + d) * nd + i];
                st.q[j] = lookup(&st.tab[at(j, d)..][..TABLE], x);
            }
            add_round(st, &always);
            work.rounds += 1;
            work.additions += n as u64;
            work.lookups += n as u64;
        }
    }
    // An even magnitude was recoded as itself plus one: take the part's point off again,
    // which for a negative part is adding it.
    for d in 0..dims {
        for (j, &signs) in neg.iter().enumerate() {
            let [x, y] = st.tab[at(j, d)];
            let minus = y.neg();
            st.q[j] = [x, select(mask(signs >> d & 1 != 0), &y, &minus)];
        }
        add_round(st, &|j| mask(even[j] >> d & 1 != 0));
        work.rounds += 1;
        work.additions += n as u64;
    }
    // The entries read and the denominators are as secret as the digits.
    st.q.fill([F::ZERO; 2]);
    st.den.fill(F::ZERO);
    st.norm.fill(F::Norm::ZERO);
    st.pre.fill(F::Norm::ZERO);
    work
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glv::{LAMBDA, MU};
    use ark_ec::short_weierstrass::Projective;
    use ark_ec::PrimeGroup;
    use ark_ff::{Field, One, UniformRand, Zero};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_field::raw::RawFq;
    use snarkrs_field::{g1, g2};

    #[test]
    fn zero_mask_and_select() {
        let (a, b) = (RawFq::ONE, RawFq::ZERO);
        assert_eq!(zero_mask(&b), u64::MAX);
        assert_eq!(zero_mask(&a), 0);
        assert_eq!(zero_mask(&RawFq([0, 0, 0, 1 << 63])), 0);
        assert_eq!(select(u64::MAX, &a, &b), a);
        assert_eq!(select(0, &a, &b), b);
    }

    /// Scalar families as unlike each other as they come: zero-heavy, one-heavy, random,
    /// every digit the largest, and the values around the split's edges.
    fn families(n: usize, rng: &mut StdRng) -> Vec<(&'static str, Vec<Fr>)> {
        let (l, m) = (LAMBDA, MU);
        let small: Vec<Fr> = (0..n).map(|i| Fr::from(1u64 << (i % 7))).collect();
        let ones: Vec<Fr> = (0..n)
            .map(|i| -Fr::from(1u64) - Fr::from(i as u64))
            .collect();
        let random: Vec<Fr> = (0..n).map(|_| Fr::rand(rng)).collect();
        // Every nibble of both halves 15, and of all four parts.
        let top = Fr::from(u128::MAX >> 4) * (Fr::one() + l)
            + Fr::from(u64::MAX >> 2) * (Fr::one() + l) * (Fr::one() + m);
        let dense: Vec<Fr> = (0..n).map(|i| top - Fr::from(16 * i as u64)).collect();
        let edges: Vec<Fr> = (0..n)
            .map(|i| match i % 10 {
                0 => l,
                1 => l * l,
                2 => l + Fr::one(),
                3 => m,
                4 => m * l,
                5 => m - Fr::one(),
                6 => Fr::from(2u64),
                7 => -l,
                8 => Fr::from(2u64).inverse().unwrap(),
                _ => Fr::from(u64::MAX),
            })
            .collect();
        vec![
            ("small", small),
            ("near r", ones),
            ("random", random),
            ("dense", dense),
            ("edges", edges),
        ]
    }

    /// The ladders a test of `F` runs: the scalar ones, and the IFMA lanes where the CPU
    /// has them.
    #[cfg_attr(
        not(target_arch = "x86_64"),
        allow(clippy::extra_unused_type_parameters)
    )]
    fn paths<F: GlvField>() -> Vec<bool> {
        #[cfg(target_arch = "x86_64")]
        if lanes::supported::<F>() {
            return vec![false, true];
        }
        vec![false]
    }

    fn scale_on<P>(
        st: &mut SecretState<P::RF>,
        points: &mut [Affine<P>],
        scalars: &[Fr],
        laned: bool,
    ) -> SecretWork
    where
        P: RawCurve + ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
        P::RF: GlvField,
    {
        let input = points.to_vec();
        mul_batch_secret_on(st, &input, scalars, points, laned)
    }

    fn case<P>(n: usize, seed: u64)
    where
        P: RawCurve + ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
        P::RF: GlvField,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let g = Projective::<P>::generator() * Fr::rand(&mut rng);
        let pts: Vec<Affine<P>> = (0..n)
            .map(|i| (g * Fr::from(i as u64 + 2)).into_affine())
            .collect();
        let mut st = SecretState::default();
        let mut works = Vec::new();
        for (name, ks) in families(n, &mut rng) {
            for laned in paths::<P::RF>() {
                let mut got = pts.clone();
                let work = scale_on(&mut st, &mut got, &ks, laned);
                for (i, ((g, p), k)) in got.iter().zip(&pts).zip(&ks).enumerate() {
                    assert_eq!(*g, exact(p, k), "{name} n {n} i {i} lanes {laned}");
                }
                // The small and edge values may meet their own table.
                if matches!(name, "random" | "dense" | "near r") {
                    assert_eq!(work.redone, 0, "{name} n {n} lanes {laned}");
                }
                works.push((name, laned, SecretWork { redone: 0, ..work }));
            }
        }
        // The same rounds, doublings, additions and lookups whatever the scalars, on the
        // lanes as on the scalar ladders.
        for (name, laned, w) in &works {
            assert_eq!(
                *w, works[0].2,
                "{name} lanes {laned} against {} n {n}",
                works[0].0
            );
        }
        let (dims, nd) = (P::RF::DIMS as u64, digits::<P::RF>() as u64);
        let w = works[0].2;
        let n = n as u64;
        assert_eq!(w.ladders, n);
        assert_eq!(w.doublings, n * (nd - 1) * WIN as u64);
        assert_eq!(w.additions, n * (nd * dims - 1 + dims));
        assert_eq!(w.lookups, n * nd * dims);
        assert_eq!(
            w.rounds,
            TABLE as u64 + (nd - 1) * WIN as u64 + nd * dims - 1 + dims
        );
    }

    /// The guard sets DIT where the core has it and puts back what it found, whether that
    /// was clear or set, nested or not, and the secret entry points leave it as they found it.
    #[test]
    fn dit_is_set_inside_and_restored_after() {
        let has = {
            #[cfg(target_arch = "aarch64")]
            {
                std::arch::is_aarch64_feature_detected!("dit")
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                false
            }
        };
        let before = Dit::is_set();
        {
            let _outer = Dit::on();
            assert_eq!(Dit::is_set(), has);
            {
                let _inner = Dit::on();
                assert_eq!(Dit::is_set(), has);
            }
            assert_eq!(Dit::is_set(), has, "an inner guard keeps the outer's");
        }
        assert_eq!(Dit::is_set(), before);
        if has {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: the core has FEAT_DIT.
            unsafe {
                dit::set(true);
                drop(Dit::on());
                assert!(Dit::is_set(), "a guard over a set DIT leaves it set");
                dit::set(false);
                drop(Dit::on());
                assert!(!Dit::is_set(), "a guard over a clear DIT leaves it clear");
                dit::set(before);
            }
        }
        let g = Projective::<g1::Config>::generator().into_affine();
        let mut got = vec![g; 3];
        scale_secret_in(&mut SecretState::default(), &mut got, &[Fr::from(5u64); 3]);
        assert_eq!(got[0], (g * Fr::from(5u64)).into_affine());
        assert_eq!(Dit::is_set(), before);
        assert_eq!(fr_inv(&Fr::from(2u64)) * Fr::from(2u64), Fr::one());
        assert_eq!(Dit::is_set(), before);
    }

    /// The scalars' and the partial sums' buffers are sized before the first goes in, so
    /// no push moves them and frees a buffer of the key's values unscrubbed: a buffer grown
    /// by pushes would be at 8 for 5, not 5. The scalars are zero afterwards.
    #[test]
    fn secret_buffers_never_grow_under_a_key() {
        let g = Projective::<g1::Config>::generator();
        let pts: Vec<Affine<g1::Config>> = (1..=5u64)
            .map(|i| (g * Fr::from(i)).into_affine())
            .collect();
        let ks: Vec<Fr> = (0..5u64).map(|i| Fr::from(1_000_003 + i)).collect();
        let mut st = SecretState::default();
        let mut got = pts.clone();
        scale_on(&mut st, &mut got, &ks, false);
        assert_eq!((st.ks.capacity(), st.acc.capacity()), (5, 5));
        assert!(st.ks.iter().all(|k| k.is_zero()));
        assert!(st.acc.iter().all(|a| *a == [RawFq::ZERO; 2]));
        for (i, (g, p)) in got.iter().zip(&pts).enumerate() {
            assert_eq!(*g, exact(p, &ks[i]));
        }
    }

    #[test]
    fn constant_work_g1() {
        for n in [1, 2, 7, 8, 9, 64, 300] {
            case::<g1::Config>(n, 41);
        }
        // 203 rounds a batch, as BLS12-381's G1.
        assert_eq!(digits::<RawFq>(), 33);
    }

    #[test]
    fn constant_work_g2() {
        for n in [1, 3, 8, 17, 100] {
            case::<g2::Config>(n, 42);
        }
        assert_eq!(digits::<snarkrs_field::raw::RawFq2>(), 18);
    }

    /// Zero, identities and the scalars whose ladder meets its own table: exact results,
    /// by the redo path where the slope formula has no answer.
    #[test]
    fn special_scalars_and_points() {
        fn run<P>()
        where
            P: RawCurve + ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>,
            P::RF: GlvField,
        {
            let g = Projective::<P>::generator();
            let mut pts: Vec<Affine<P>> = (0..60)
                .map(|i| (g * Fr::from(i as u64 + 3)).into_affine())
                .collect();
            pts[5] = Affine::identity();
            let (l, m) = (LAMBDA, MU);
            let ks: Vec<Fr> = (0..60)
                .map(|i| match i % 12 {
                    0 => Fr::zero(),
                    1 => Fr::one(),
                    2 => -Fr::one(),
                    3 => l,
                    4 => -l,
                    5 => l + Fr::one(),
                    6 => -l - Fr::one(),
                    7 => m,
                    8 => -m * l,
                    9 => m + l + Fr::one(),
                    10 => Fr::from(15u64),
                    _ => Fr::from(i as u64),
                })
                .collect();
            let mut st = SecretState::default();
            for laned in paths::<P::RF>() {
                let mut got = pts.clone();
                let work = scale_on(&mut st, &mut got, &ks, laned);
                // Zero, one, minus one, the eigenvalues and 15 meet their table.
                assert!(work.redone >= 5, "lanes {laned}");
                for (i, ((g, p), k)) in got.iter().zip(&pts).zip(&ks).enumerate() {
                    assert_eq!(*g, exact(p, k), "i {i} lanes {laned}");
                }
            }
        }
        run::<g1::Config>();
        run::<g2::Config>();
    }

    /// The raw scalar products against ark's, and the pooled scale against the batch.
    #[test]
    fn scalars_match_ark() {
        let mut rng = StdRng::seed_from_u64(44);
        for i in 0..200u64 {
            let (a, b) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
            assert_eq!(fr_mul(&a, &b), a * b);
            assert_eq!(fr_pow(&a, &[i * 977]), a.pow([i * 977]));
            assert_eq!(fr_inv(&a), a.inverse().unwrap());
        }
        assert_eq!(fr_inv(&Fr::zero()), Fr::zero());
        assert_eq!(fr_pow(&Fr::rand(&mut rng), &[0]), Fr::one());
        let (first, inc) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
        let g = Projective::<g1::Config>::generator();
        let pts: Vec<_> = (0..2500u64)
            .map(|i| (g * Fr::from(i + 1)).into_affine())
            .collect();
        let mut got = pts.clone();
        scale_secret(&mut got, first, inc);
        for i in [0usize, 1, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2499] {
            assert_eq!(
                got[i],
                exact(&pts[i], &(first * inc.pow([i as u64]))),
                "{i}"
            );
        }
    }

    /// The parts recompose, agree with the variable split, and fit the digits.
    #[test]
    fn splits_recompose_and_fit() {
        fn fr(x: i128) -> Fr {
            if x < 0 {
                -Fr::from(x.unsigned_abs())
            } else {
                Fr::from(x as u128)
            }
        }
        let mut rng = StdRng::seed_from_u64(43);
        let (l, m) = (LAMBDA, MU);
        let mut ks = vec![
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            l,
            l - Fr::one(),
            l * l,
            m,
            m * l,
            -m,
            Fr::from(2u64).inverse().unwrap(),
        ];
        ks.extend((0..20_000).map(|_| Fr::rand(&mut rng)));
        for k in ks {
            let limbs = k.into_bigint().0;
            assert_eq!(RawFr::from_fr(&k).mul(RawFr([1, 0, 0, 0])).0, limbs);
            let p = RawFq::split_limbs(&limbs);
            assert_eq!(p, RawFq::split(&k));
            assert_eq!(fr(p[0]) + fr(p[1]) * l, k);
            let p4 = <snarkrs_field::raw::RawFq2 as GlvField>::split_limbs(&limbs);
            assert_eq!(p4, <snarkrs_field::raw::RawFq2 as GlvField>::split(&k));
            assert_eq!(
                fr(p4[0]) + fr(p4[1]) * l + fr(p4[2]) * m + fr(p4[3]) * l * m,
                k
            );
            // An odd magnitude below 2^(4 (digits - 1) + 1) leaves 1 after the recoding.
            for x in &p[..2] {
                assert!(x.unsigned_abs() + 1 < 1 << (RawFq::PART_BITS - 1));
            }
            for x in p4 {
                assert!(x.unsigned_abs() + 1 < 1 << (snarkrs_field::raw::RawFq2::PART_BITS - 1));
            }
        }
    }
}
