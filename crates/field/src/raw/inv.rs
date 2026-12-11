//! Variable-time modular inversion by Bernstein-Yang divsteps, 62 at a time, after
//! libsecp256k1's `modinv64_var` (MIT): the signed-62 representation, the transition
//! matrix found on the bottom 64 bits, and the matrix applied to the full-width `d, e`
//! (with the multiple of the modulus that keeps them integral) and `f, g`.
//!
//! ark-ff's binary extended Euclid takes about 6.0 us for a BN254 Fq element on one core of
//! a 2.1 GHz Sapphire Rapids VM; this takes 2.0. The batch-affine fills spend one inversion
//! a round, so this is a real share of a round at the narrow windows. Variable time, as the
//! Euclid it replaces: the running time depends on the value inverted.
//!
//! [`inv_mod_secret`] is the constant-time one, for a value that follows a secret: the
//! shape of libsecp256k1's `modinv64`, one divstep at a time by masks and a fixed count of
//! them. From `(1, m, x)` the paper's theorem 11.2 has `g = 0` after
//! `floor((49 d + 57) / 17)` divsteps when `f^2 + 4 g^2 <= 5 * 2^(2d)`: 741 for `d = 256`,
//! so [`BATCHES`] batches of 62 settle every input below any modulus [`ModInfo`] takes.
//! Every input runs the same instructions on the same addresses: the divsteps and the last
//! correction choose by masks, the loop counts are constants, and nothing is indexed by a
//! value. That is a property of the compiled code, not of the source, so it was read off
//! the x86_64 and aarch64 assembly: the only branches are the loop counters.

use core::hint::black_box;

/// Five limbs, `sum v[i] 2^(62 i)`, the bottom four in `[0, 2^62)` when normalised.
#[derive(Clone, Copy)]
struct Signed62([i64; 5]);

const M62: u64 = u64::MAX >> 2;

/// What one modulus needs: itself in signed-62 form and its inverse mod 2^62.
pub(crate) struct ModInfo {
    modulus: Signed62,
    modulus_inv62: u64,
}

impl ModInfo {
    /// `m` odd, below 2^256; `neg_inv` is `-m^-1 mod 2^64`, the Montgomery constant.
    pub(crate) const fn new(m: &[u64; 4], neg_inv: u64) -> Self {
        ModInfo {
            modulus: to_62(m),
            modulus_inv62: neg_inv.wrapping_neg() & M62,
        }
    }
}

const fn to_62(a: &[u64; 4]) -> Signed62 {
    Signed62([
        (a[0] & M62) as i64,
        ((a[0] >> 62 | a[1] << 2) & M62) as i64,
        ((a[1] >> 60 | a[2] << 4) & M62) as i64,
        ((a[2] >> 58 | a[3] << 6) & M62) as i64,
        (a[3] >> 56) as i64,
    ])
}

fn from_62(v: &Signed62) -> [u64; 4] {
    let v = v.0.map(|x| x as u64);
    [
        v[0] | v[1] << 62,
        v[1] >> 2 | v[2] << 60,
        v[2] >> 4 | v[3] << 58,
        v[3] >> 6 | v[4] << 56,
    ]
}

/// The 2x2 matrix of 62 divsteps, scaled by 2^62.
struct Trans {
    u: i64,
    v: i64,
    q: i64,
    r: i64,
}

/// 62 divsteps on the bottom bits of `f` and `g`, several at a time where `g` is even or a
/// small multiple of `f` cancels its low bits. `eta` is minus the paper's delta.
fn divsteps_62_var(mut eta: i64, f0: u64, g0: u64) -> (i64, Trans) {
    let (mut u, mut v, mut q, mut r) = (1u64, 0u64, 0u64, 1u64);
    let (mut f, mut g) = (f0, g0);
    let mut i: u32 = 62;
    loop {
        // A sentinel bit stops the count at `i`.
        let zeros = (g | (u64::MAX << i)).trailing_zeros();
        g >>= zeros;
        u <<= zeros;
        v <<= zeros;
        eta -= zeros as i64;
        i -= zeros;
        if i == 0 {
            break;
        }
        let w = if eta < 0 {
            eta = -eta;
            let t = f;
            f = g;
            g = t.wrapping_neg();
            let t = u;
            u = q;
            q = t.wrapping_neg();
            let t = v;
            v = r;
            r = t.wrapping_neg();
            // Cancel up to six bits of g, no more than i and no more than eta + 1.
            let limit = (eta as u32 + 1).min(i);
            let m = (u64::MAX >> (64 - limit)) & 63;
            f.wrapping_mul(g)
                .wrapping_mul(f.wrapping_mul(f).wrapping_sub(2))
                & m
        } else {
            // Up to four bits here, eta tending to be small on this side.
            let limit = (eta as u32 + 1).min(i);
            let m = (u64::MAX >> (64 - limit)) & 15;
            let w0 = f.wrapping_add(((f.wrapping_add(1)) & 4) << 1);
            w0.wrapping_neg().wrapping_mul(g) & m
        };
        g = g.wrapping_add(f.wrapping_mul(w));
        q = q.wrapping_add(u.wrapping_mul(w));
        r = r.wrapping_add(v.wrapping_mul(w));
    }
    (
        eta,
        Trans {
            u: u as i64,
            v: v as i64,
            q: q as i64,
            r: r as i64,
        },
    )
}

/// `[d, e] = (t [d, e] + m [md, me]) / 2^62`, with `md, me` chosen to make the division
/// exact and to keep `d, e` in `(-2m, m)`.
fn update_de_62(d: &mut Signed62, e: &mut Signed62, t: &Trans, mi: &ModInfo) {
    let [d0, d1, d2, d3, d4] = d.0;
    let [e0, e1, e2, e3, e4] = e.0;
    let (u, v, q, r) = (t.u as i128, t.v as i128, t.q as i128, t.r as i128);
    let m = mi.modulus.0;
    let sd = d4 >> 63;
    let se = e4 >> 63;
    let mut md = (t.u & sd).wrapping_add(t.v & se);
    let mut me = (t.q & sd).wrapping_add(t.r & se);
    let mut cd = u * d0 as i128 + v * e0 as i128;
    let mut ce = q * d0 as i128 + r * e0 as i128;
    md = md.wrapping_sub(
        (mi.modulus_inv62
            .wrapping_mul(cd as u64)
            .wrapping_add(md as u64)
            & M62) as i64,
    );
    me = me.wrapping_sub(
        (mi.modulus_inv62
            .wrapping_mul(ce as u64)
            .wrapping_add(me as u64)
            & M62) as i64,
    );
    cd += m[0] as i128 * md as i128;
    ce += m[0] as i128 * me as i128;
    debug_assert!(cd as u64 & M62 == 0 && ce as u64 & M62 == 0);
    cd >>= 62;
    ce >>= 62;
    let limbs = [(d1, e1), (d2, e2), (d3, e3), (d4, e4)];
    for (k, &(dk, ek)) in limbs.iter().enumerate() {
        cd += u * dk as i128 + v * ek as i128 + m[k + 1] as i128 * md as i128;
        ce += q * dk as i128 + r * ek as i128 + m[k + 1] as i128 * me as i128;
        if k < 3 {
            d.0[k] = (cd as i64) & M62 as i64;
            e.0[k] = (ce as i64) & M62 as i64;
            cd >>= 62;
            ce >>= 62;
        }
    }
    d.0[3] = (cd as i64) & M62 as i64;
    e.0[3] = (ce as i64) & M62 as i64;
    cd >>= 62;
    ce >>= 62;
    d.0[4] = cd as i64;
    e.0[4] = ce as i64;
}

/// `[f, g] = t [f, g] / 2^62` over the bottom `len` limbs.
fn update_fg_62_var(len: usize, f: &mut [i64; 5], g: &mut [i64; 5], t: &Trans) {
    let (u, v, q, r) = (t.u as i128, t.v as i128, t.q as i128, t.r as i128);
    let mut cf = u * f[0] as i128 + v * g[0] as i128;
    let mut cg = q * f[0] as i128 + r * g[0] as i128;
    debug_assert!(cf as u64 & M62 == 0 && cg as u64 & M62 == 0);
    cf >>= 62;
    cg >>= 62;
    for i in 1..len {
        let (fi, gi) = (f[i] as i128, g[i] as i128);
        cf += u * fi + v * gi;
        cg += q * fi + r * gi;
        f[i - 1] = (cf as i64) & M62 as i64;
        g[i - 1] = (cg as i64) & M62 as i64;
        cf >>= 62;
        cg >>= 62;
    }
    f[len - 1] = cf as i64;
    g[len - 1] = cg as i64;
}

/// `r` in `(-2m, m)`, negated when `sign` is negative, into `[0, m)`.
fn normalize_62(r: &mut Signed62, sign: i64, mi: &ModInfo) {
    let m = mi.modulus.0;
    let mut x = r.0;
    let add = x[4] >> 63;
    for i in 0..5 {
        x[i] += m[i] & add;
    }
    let neg = sign >> 63;
    for v in x.iter_mut() {
        *v = (*v ^ neg) - neg;
    }
    let carry = |x: &mut [i64; 5]| {
        for i in 0..4 {
            x[i + 1] += x[i] >> 62;
            x[i] &= M62 as i64;
        }
    };
    carry(&mut x);
    let add = x[4] >> 63;
    for i in 0..5 {
        x[i] += m[i] & add;
    }
    carry(&mut x);
    r.0 = x;
}

/// `x^-1 mod m`, canonical, for `x` in `[1, m)`; 0 for 0.
pub(crate) fn inv_mod(x: &[u64; 4], mi: &ModInfo) -> [u64; 4] {
    let mut d = Signed62([0; 5]);
    let mut e = Signed62([1, 0, 0, 0, 0]);
    let mut f = mi.modulus.0;
    let mut g = to_62(x).0;
    let mut len = 5;
    let mut eta = -1i64;
    loop {
        let (eta2, t) = divsteps_62_var(eta, f[0] as u64, g[0] as u64);
        eta = eta2;
        update_de_62(&mut d, &mut e, &t, mi);
        update_fg_62_var(len, &mut f, &mut g, &t);
        if g[0] == 0 && g[1..len].iter().all(|&l| l == 0) {
            break;
        }
        let (fnl, gnl) = (f[len - 1], g[len - 1]);
        let cond = ((len as i64 - 2) >> 63) | (fnl ^ (fnl >> 63)) | (gnl ^ (gnl >> 63));
        if cond == 0 {
            f[len - 2] |= ((fnl as u64) << 62) as i64;
            g[len - 2] |= ((gnl as u64) << 62) as i64;
            len -= 1;
        }
    }
    normalize_62(&mut d, f[len - 1], mi);
    from_62(&d)
}

/// Batches of 62 divsteps of [`inv_mod_secret`], 744 in all against the 741 needed.
const BATCHES: usize = 12;
const _: () = assert!(62 * BATCHES >= (49 * 256 + 57) / 17);

/// 62 divsteps on the bottom bits of `f` and `g`, one at a time and by masks: the same
/// instructions for every value. `eta` is minus the paper's delta.
#[inline(always)]
fn divsteps_62(mut eta: i64, mut f: u64, mut g: u64) -> (i64, Trans) {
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
    (
        eta,
        Trans {
            u: u as i64,
            v: v as i64,
            q: q as i64,
            r: r as i64,
        },
    )
}

/// [`normalize_62`] with its masks through `black_box`: left alone the compiler turns each
/// into a branch on the sign around the additions.
#[inline(always)]
fn normalize_62_secret(r: &mut Signed62, sign: i64, mi: &ModInfo) {
    let m = mi.modulus.0;
    let mut x = r.0;
    let add = black_box(x[4] >> 63);
    let neg = black_box(sign >> 63);
    for i in 0..5 {
        x[i] = ((x[i] + (m[i] & add)) ^ neg) - neg;
    }
    let carry = |x: &mut [i64; 5]| {
        for i in 0..4 {
            x[i + 1] += x[i] >> 62;
            x[i] &= M62 as i64;
        }
    };
    carry(&mut x);
    let add = black_box(x[4] >> 63);
    for i in 0..5 {
        x[i] += m[i] & add;
    }
    carry(&mut x);
    r.0 = x;
}

/// [`inv_mod`] in constant time: `x^-1 mod m`, canonical, for `x` in `[0, m)`; 0 for 0.
/// Never inlined, so a build has the one copy to read.
#[inline(never)]
pub(crate) fn inv_mod_secret(x: &[u64; 4], mi: &ModInfo) -> [u64; 4] {
    let mut d = Signed62([0; 5]);
    let mut e = Signed62([1, 0, 0, 0, 0]);
    let mut f = mi.modulus.0;
    let mut g = to_62(x).0;
    let mut eta = -1i64;
    for _ in 0..BATCHES {
        let (next, t) = divsteps_62(eta, f[0] as u64, g[0] as u64);
        eta = next;
        update_de_62(&mut d, &mut e, &t, mi);
        update_fg_62_var(5, &mut f, &mut g, &t);
    }
    debug_assert!(g == [0; 5]);
    // f is 1 or -1 here (m or -m for a zero input, with d zero), and d x = f.
    normalize_62_secret(&mut d, f[4], mi);
    from_62(&d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::{FQ_MOD, FQ_N0};
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};

    const MI: ModInfo = ModInfo::new(&FQ_MOD, FQ_N0);

    fn below(a: &[u64; 4], b: &[u64; 4]) -> bool {
        (0..4).rev().map(|i| a[i].cmp(&b[i])).find(|o| o.is_ne()) == Some(core::cmp::Ordering::Less)
    }

    fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let mut r = [0u64; 4];
        let mut borrow = false;
        for i in 0..4 {
            let (t, b1) = a[i].overflowing_sub(b[i]);
            let (t, b2) = t.overflowing_sub(borrow as u64);
            r[i] = t;
            borrow = b1 | b2;
        }
        r
    }

    /// Integers that are hard for a gcd or sit on a limb boundary, all in `[1, q)`.
    fn edges() -> Vec<[u64; 4]> {
        let q = FQ_MOD;
        let mut v = Vec::new();
        for k in 1..=64u64 {
            v.push([k, 0, 0, 0]);
            v.push(sub(&q, &[k, 0, 0, 0]));
        }
        for bit in 0..254 {
            let mut x = [0u64; 4];
            x[bit / 64] = 1 << (bit % 64);
            if !below(&x, &q) {
                continue;
            }
            v.push(x);
            // 2^bit - 1, 2^bit + 1 and q - 2^bit
            v.push(sub(&x, &[1, 0, 0, 0]));
            let mut y = x;
            y[0] |= 1;
            v.push(y);
            v.push(sub(&q, &x));
        }
        // (q - 1) / 2, (q + 1) / 2, and the limb patterns
        let mut half = q;
        for i in 0..4 {
            half[i] = q[i] >> 1 | if i < 3 { q[i + 1] << 63 } else { 0 };
        }
        v.push(half);
        v.push(sub(&q, &half));
        for pat in [0x5555555555555555u64, 0xaaaaaaaaaaaaaaaa, u64::MAX, 1 << 63] {
            for keep in 1..=4 {
                let mut x = [0u64; 4];
                x[..keep].fill(pat);
                while !below(&x, &q) {
                    for i in 0..4 {
                        x[i] = x[i] >> 1 | if i < 3 { x[i + 1] << 63 } else { 0 };
                    }
                }
                v.push(x);
            }
        }
        v.retain(|x| *x != [0; 4]);
        v
    }

    #[test]
    fn secret_matches_var() {
        let mut rng = StdRng::seed_from_u64(2);
        let mut xs = edges();
        for _ in 0..20_000 {
            let mut x: [u64; 4] = rng.gen();
            x[3] >>= 2;
            if below(&x, &FQ_MOD) {
                xs.push(x);
            }
        }
        for x in xs {
            let got = inv_mod_secret(&x, &MI);
            assert_eq!(got, inv_mod(&x, &MI), "{x:?}");
            assert!(below(&got, &FQ_MOD));
        }
        assert_eq!(inv_mod_secret(&[0; 4], &MI), [0; 4]);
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
            let (eta, t) = divsteps_62(-delta0, f0, g0);
            assert_eq!(eta, -delta);
            let m = |a: i64, b: i64| a as i128 * f0 as i128 + b as i128 * g0 as i128;
            assert_eq!(m(t.u, t.v), f << 62);
            assert_eq!(m(t.q, t.r), g << 62);
        }
    }
}
