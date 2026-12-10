//! Constant-time inversion in BLS12-381's Fq: Bernstein and Yang's safegcd ("Fast
//! constant-time gcd computation and modular inversion", 2019) in the shape of
//! libsecp256k1's `modinv64`, on signed 62-bit limbs.
//!
//! A divstep maps `(delta, f, g)`, `f` odd, to `(1 - delta, g, (g - f) / 2)` when
//! `delta > 0` and `g` is odd and to `(1 + delta, f, (g + (g mod 2) f) / 2)` otherwise.
//! From `(1, p, x)` the paper's theorem 11.2 has `g = 0` after `floor((49 d + 57) / 17)`
//! divsteps when `f^2 + 4 g^2 <= 5 * 2^(2d)`: 1101 for `d = 381`, so [`BATCHES`] batches of
//! 62 settle every input, and then `f` is `gcd(p, x)` up to sign. A batch reads only the low
//! 62 bits of `f` and `g` and yields a 2x2 matrix, which is then applied to the full `f` and
//! `g` and, modulo `p`, to the pair `(d, e)` that keeps `d x = f` and `e x = g`.
//!
//! Every nonzero input runs the same instructions on the same addresses: the divsteps and
//! the last correction choose by masks, the loop counts are constants, and nothing is
//! indexed by a value. That is a property of the compiled code, not of the source, so it
//! was read off the x86_64 and aarch64 assembly: the only branches are the zero test, the
//! two loop counters and, on x86_64, the multiply's CPU probe.

use core::hint::black_box;

use super::{mont_mul6, FQ_MOD, FQ_N0};

/// Limbs of 62 bits per value: 434 bits for values in `(-2p, p)`.
const LIMBS: usize = 7;
const M62: u64 = u64::MAX >> 2;
/// Batches of 62 divsteps, 1116 in all against the 1101 needed.
const BATCHES: usize = 18;

/// A signed value, `sum v[i] 2^(62 i)`: the limbs below the top one in `[0, 2^62)`, the
/// top one carrying the sign.
type S62 = [i64; LIMBS];

const fn to_62(x: &[u64; 6]) -> S62 {
    let mut l = [0i64; LIMBS];
    let mut j = 0;
    while j < LIMBS {
        let (w, s) = (62 * j / 64, 62 * j % 64);
        let mut v = x[w] >> s;
        if s > 2 && w + 1 < 6 {
            v |= x[w + 1] << (64 - s);
        }
        l[j] = (v & M62) as i64;
        j += 1;
    }
    l
}

/// Inverse of [`to_62`] for a value in `[0, 2^384)`.
const fn from_62(l: &S62) -> [u64; 6] {
    let mut x = [0u64; 6];
    let mut j = 0;
    while j < LIMBS {
        let (w, s) = (62 * j / 64, 62 * j % 64);
        x[w] |= (l[j] as u64) << s;
        if s > 2 && w + 1 < 6 {
            x[w + 1] |= l[j] as u64 >> (64 - s);
        }
        j += 1;
    }
    x
}

const P62: S62 = to_62(&FQ_MOD);

/// `p^-1 mod 2^62`, from `-p^-1 mod 2^64`.
const P_INV62: u64 = FQ_N0.wrapping_neg() & M62;

/// `2^1152 mod p`: a Montgomery multiply by it takes a plain `a^-1` to `a^-1 R^2`, the
/// Montgomery form of the inverse of the element `a` stands for.
const R3: [u64; 6] = {
    let mut x = [1u64, 0, 0, 0, 0, 0];
    let mut i = 0;
    while i < 3 * 384 {
        // x < p < 2^381, so the doubling cannot carry out of limb 5.
        let mut y = [0u64; 6];
        let mut j = 0;
        while j < 6 {
            y[j] = x[j] << 1 | if j > 0 { x[j - 1] >> 63 } else { 0 };
            j += 1;
        }
        let mut d = [0u64; 6];
        let mut borrow = 0;
        j = 0;
        while j < 6 {
            let (t, b1) = y[j].overflowing_sub(FQ_MOD[j]);
            let (t, b2) = t.overflowing_sub(borrow);
            d[j] = t;
            borrow = (b1 | b2) as u64;
            j += 1;
        }
        x = if borrow == 0 { d } else { y };
        i += 1;
    }
    x
};

/// 62 divsteps on the low limbs of `f` and `g`, `eta = -delta`. Returns the new `eta` and
/// `[u, v, q, r]` with `2^62 (f', g') = (u f + v g, q f + r g)`; `|u| + |v|` and
/// `|q| + |r|` are at most `2^62`.
#[inline(always)]
fn divsteps_62(mut eta: i64, mut f: u64, mut g: u64) -> (i64, [i64; 4]) {
    let (mut u, mut v, mut q, mut r) = (1u64, 0u64, 0u64, 1u64);
    for _ in 0..62 {
        // All ones where delta > 0, and where g is odd.
        let c1 = (eta >> 63) as u64;
        let c2 = (g & 1).wrapping_neg();
        // g += +-f where g is odd, f negated where delta > 0; the matrix row follows.
        g = g.wrapping_add((f ^ c1).wrapping_sub(c1) & c2);
        q = q.wrapping_add((u ^ c1).wrapping_sub(c1) & c2);
        r = r.wrapping_add((v ^ c1).wrapping_sub(c1) & c2);
        // Where both hold, delta = 1 - delta and f takes the old g, which is g + f now.
        let c1 = c1 & c2;
        eta = (eta ^ c1 as i64) - (c1 as i64 + 1);
        f = f.wrapping_add(g & c1);
        u = u.wrapping_add(q & c1);
        v = v.wrapping_add(r & c1);
        g >>= 1;
        u <<= 1;
        v <<= 1;
    }
    (eta, [u as i64, v as i64, q as i64, r as i64])
}

/// `(f, g) = (u f + v g, q f + r g) / 2^62`, exact by the matrix's construction.
#[inline(always)]
fn update_fg(f: &mut S62, g: &mut S62, t: &[i64; 4]) {
    let [u, v, q, r] = t.map(|x| x as i128);
    let mut cf = u * f[0] as i128 + v * g[0] as i128;
    let mut cg = q * f[0] as i128 + r * g[0] as i128;
    debug_assert!(cf as u64 & M62 == 0 && cg as u64 & M62 == 0);
    cf >>= 62;
    cg >>= 62;
    for i in 1..LIMBS {
        cf += u * f[i] as i128 + v * g[i] as i128;
        cg += q * f[i] as i128 + r * g[i] as i128;
        f[i - 1] = (cf as u64 & M62) as i64;
        g[i - 1] = (cg as u64 & M62) as i64;
        cf >>= 62;
        cg >>= 62;
    }
    f[LIMBS - 1] = cf as i64;
    g[LIMBS - 1] = cg as i64;
}

/// `(d, e) = (u d + v e, q d + r e) / 2^62 mod p`, both kept in `(-2p, p)`: a multiple of
/// `p` is added that clears the low 62 bits, after `p` itself where `d` or `e` came in
/// negative.
#[inline(always)]
fn update_de(d: &mut S62, e: &mut S62, t: &[i64; 4]) {
    let [u, v, q, r] = *t;
    let (sd, se) = (d[LIMBS - 1] >> 63, e[LIMBS - 1] >> 63);
    let mut md = (u & sd) + (v & se);
    let mut me = (q & sd) + (r & se);
    let [u, v, q, r] = t.map(|x| x as i128);
    let mut cd = u * d[0] as i128 + v * e[0] as i128;
    let mut ce = q * d[0] as i128 + r * e[0] as i128;
    md -= (P_INV62.wrapping_mul(cd as u64).wrapping_add(md as u64) & M62) as i64;
    me -= (P_INV62.wrapping_mul(ce as u64).wrapping_add(me as u64) & M62) as i64;
    let (md, me) = (md as i128, me as i128);
    cd += P62[0] as i128 * md;
    ce += P62[0] as i128 * me;
    debug_assert!(cd as u64 & M62 == 0 && ce as u64 & M62 == 0);
    cd >>= 62;
    ce >>= 62;
    for i in 1..LIMBS {
        cd += u * d[i] as i128 + v * e[i] as i128 + P62[i] as i128 * md;
        ce += q * d[i] as i128 + r * e[i] as i128 + P62[i] as i128 * me;
        d[i - 1] = (cd as u64 & M62) as i64;
        e[i - 1] = (ce as u64 & M62) as i64;
        cd >>= 62;
        ce >>= 62;
    }
    d[LIMBS - 1] = cd as i64;
    e[LIMBS - 1] = ce as i64;
}

/// Carries the limbs below the top one back into `[0, 2^62)`.
#[inline(always)]
fn carry(x: &mut S62) {
    for i in 0..LIMBS - 1 {
        x[i + 1] += x[i] >> 62;
        x[i] &= M62 as i64;
    }
}

/// `x` from `(-2p, p)`, negated where `sign` is negative, into `[0, p)`.
#[inline(always)]
fn normalize(x: &mut S62, sign: i64) {
    // Into (-p, p), then the negation, then into [0, p). The masks go through `black_box`:
    // left alone the compiler turns each into a branch on the sign around the additions.
    let add = black_box(x[LIMBS - 1] >> 63);
    let neg = black_box(sign >> 63);
    for i in 0..LIMBS {
        x[i] = ((x[i] + (P62[i] & add)) ^ neg) - neg;
    }
    carry(x);
    let add = black_box(x[LIMBS - 1] >> 63);
    for i in 0..LIMBS {
        x[i] += P62[i] & add;
    }
    carry(x);
}

/// The inverse of a nonzero element in Montgomery form, in Montgomery form; zero for zero.
pub(super) fn fq_inv(a: &[u64; 6]) -> [u64; 6] {
    let (mut f, mut g) = (P62, to_62(a));
    let (mut d, mut e) = ([0i64; LIMBS], [0i64; LIMBS]);
    e[0] = 1;
    let mut eta = -1i64;
    for _ in 0..BATCHES {
        let (next, t) = divsteps_62(eta, f[0] as u64, g[0] as u64);
        eta = next;
        update_de(&mut d, &mut e, &t);
        update_fg(&mut f, &mut g, &t);
    }
    debug_assert!(g == [0; LIMBS]);
    // f is 1 or -1 here (p for a zero input, with d zero), and d a = f.
    normalize(&mut d, f[LIMBS - 1]);
    mont_mul6(from_62(&d), &R3, &FQ_MOD, FQ_N0)
}

#[cfg(test)]
mod tests {
    use super::super::RawFq;
    use super::*;
    use crate::bls12_381::Fq;
    use ark_ff::{BigInt, BigInteger, Field, One, PrimeField, UniformRand};
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn constants() {
        assert_eq!(from_62(&P62), FQ_MOD);
        assert_eq!(FQ_MOD[0].wrapping_mul(P_INV62) & M62, 1);
        // R3 as a Montgomery form stands for R^2.
        let r = Fq::from(2u64).pow([384]);
        assert_eq!(RawFq(R3).to_fq(), r * r);
        // Theorem 11.2 with d = 381.
        assert!(62 * BATCHES >= (49 * 381 + 57) / 17);
    }

    #[test]
    fn limbs_round_trip() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..1000 {
            let x: [u64; 6] = rng.gen();
            assert_eq!(from_62(&to_62(&x)), x);
        }
    }

    /// Plain integers that are hard for a gcd or sit on a limb boundary, as elements.
    fn edges() -> Vec<Fq> {
        let p = Fq::MODULUS;
        let mut v: Vec<BigInt<6>> = Vec::new();
        for k in 1..=64u64 {
            v.push(BigInt::from(k));
            let mut x = p;
            x.sub_with_borrow(&BigInt::from(k));
            v.push(x);
        }
        for bit in 0..381 {
            let mut x = BigInt::<6>::zero();
            x.0[bit / 64] = 1 << (bit % 64);
            if x >= p {
                continue;
            }
            v.push(x);
            // 2^bit - 1 and 2^bit + 1
            let mut y = x;
            y.sub_with_borrow(&BigInt::from(1u64));
            v.push(y);
            let mut y = x;
            y.add_with_carry(&BigInt::from(1u64));
            v.push(y);
            // p - 2^bit
            let mut y = p;
            y.sub_with_borrow(&x);
            v.push(y);
        }
        // (p - 1) / 2, (p + 1) / 2, and the limb patterns
        let mut half = p;
        half.div2();
        v.push(half);
        let mut y = half;
        y.add_with_carry(&BigInt::from(1u64));
        v.push(y);
        for pat in [0x5555555555555555u64, 0xaaaaaaaaaaaaaaaa, u64::MAX, 1 << 63] {
            for keep in 1..=6 {
                let mut x = BigInt::<6>::zero();
                for l in 0..keep {
                    x.0[l] = pat;
                }
                while x >= p {
                    x.div2();
                }
                v.push(x);
            }
        }
        v.into_iter()
            .filter(|x| !x.is_zero())
            .map(|x| Fq::from_bigint(x).unwrap())
            .collect()
    }

    #[test]
    fn matches_ark() {
        let mut rng = StdRng::seed_from_u64(2);
        let mut xs = edges();
        // The same integers as Montgomery limbs, which is what the divsteps see.
        let raw: Vec<Fq> = xs
            .iter()
            .map(|x| Fq::new_unchecked(x.into_bigint()))
            .collect();
        xs.extend(raw);
        xs.push(Fq::one());
        xs.push(-Fq::one());
        xs.extend((0..20_000).map(|_| Fq::rand(&mut rng)));
        for x in xs {
            let got = RawFq(fq_inv(&RawFq::from_fq(&x).0)).to_fq();
            assert_eq!(got, x.inverse().unwrap(), "{x}");
            assert!(got.into_bigint() < Fq::MODULUS);
        }
        assert_eq!(fq_inv(&[0; 6]), [0; 6]);
    }

    /// The divsteps a batch counts are the definition's, and the matrix is theirs.
    #[test]
    fn divsteps_follow_the_definition() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..2000 {
            let f0 = rng.gen::<u64>() | 1;
            let g0 = rng.gen::<u64>() >> rng.gen_range(0..64);
            let delta0 = rng.gen_range(-40..40i64);
            let (mut delta, mut f, mut g) = (delta0, f0 as i128, g0 as i128);
            for _ in 0..62 {
                if delta > 0 && g & 1 == 1 {
                    (delta, f, g) = (1 - delta, g, (g - f) >> 1);
                } else {
                    (delta, f, g) = (1 + delta, f, (g + (g & 1) * f) >> 1);
                }
            }
            let (eta, [u, v, q, r]) = divsteps_62(-delta0, f0, g0);
            assert_eq!(eta, -delta);
            let m = |a: i64, b: i64| a as i128 * f0 as i128 + b as i128 * g0 as i128;
            assert_eq!(m(u, v), f << 62);
            assert_eq!(m(q, r), g << 62);
        }
    }
}
