//! `snarkrs_field::bls12_381::raw` against `ark-ff`, element by element.
//!
//! Wrong Montgomery arithmetic fails quietly in the top limb, so every operation is checked
//! against arkworks over limb patterns at the carry, borrow and reduction boundaries, which
//! a random sweep essentially never generates, plus a random sweep, for `Fq`, `Fq2` and
//! `Fr`. The aarch64 and x86_64 assembly is also checked against the portable code it
//! replaces, and the dedicated square against the multiply.

use ark_ff::{AdditiveGroup, BigInt, Field, UniformRand, Zero};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_field::bls12_381::raw::{portable, RawFq, RawFq2, RawFr, FQ_MOD, FR_MOD};
use snarkrs_field::bls12_381::{Fq, Fq2, Fr};
use snarkrs_field::mont::MontField;

/// Limb patterns at the boundaries of the carry and borrow chains, every one below `m`.
fn limb_edges<const N: usize>(m: [u64; N]) -> Vec<[u64; N]> {
    let x = u64::MAX;
    let top = N - 1;
    let mut half = [0u64; N];
    for i in 0..N {
        half[i] = m[i] >> 1 | if i + 1 < N { m[i + 1] << 63 } else { 0 };
    }
    let mut out = vec![[0u64; N]];
    let mut one = [0u64; N];
    one[0] = 1;
    out.push(one);
    for k in 1..4 {
        let mut v = m;
        v[0] -= k;
        out.push(v);
    }
    let mut v = [x; N];
    v[top] = m[top] - 1;
    out.push(v);
    let mut v = [0u64; N];
    v[top] = m[top];
    out.push(v);
    out.push(half);
    let mut v = half;
    v[0] += 1;
    out.push(v);
    for i in 0..top {
        let mut v = [0u64; N];
        v[i] = x;
        out.push(v);
    }
    let mut v = [x; N];
    v[top] = 0;
    out.push(v);
    let mut v = [0u64; N];
    v[top] = m[top] >> 1;
    out.push(v);
    let mut v = [x; N];
    v[top] = m[top] >> 1;
    out.push(v);
    // Single bits either side of every limb boundary, and runs of ones up to each limb:
    // the square's doubling chain carries across exactly these.
    for i in 0..N {
        for bit in [0, 1, 62, 63] {
            let mut v = [0u64; N];
            v[i] = 1 << bit;
            if i < top || v[i] < m[top] {
                out.push(v);
            }
        }
        let mut v = [0u64; N];
        v[..i].fill(x);
        v[i] = 1;
        if i < top {
            out.push(v);
        }
    }
    out
}

fn edge_fq() -> Vec<Fq> {
    let one = Fq::from(1u64);
    let mut v = vec![
        Fq::from(0u64),
        one,
        Fq::from(2u64),
        -one,
        -one - one,
        Fq::from(1u64 << 63),
    ];
    v.extend(
        limb_edges(FQ_MOD)
            .into_iter()
            .map(|l| Fq::new_unchecked(BigInt::new(l))),
    );
    v
}

fn edge_fr() -> Vec<Fr> {
    let one = Fr::from(1u64);
    let mut v = vec![
        Fr::from(0u64),
        one,
        Fr::from(2u64),
        -one,
        -one - one,
        Fr::from(1u64 << 63),
    ];
    v.extend(
        limb_edges(FR_MOD)
            .into_iter()
            .map(|l| Fr::new_unchecked(BigInt::new(l))),
    );
    v
}

const RANDOM: usize = 20_000;

#[test]
fn fq_matches_ark() {
    let mut rng = StdRng::seed_from_u64(381);
    let mut v = edge_fq();
    let edges = v.len();
    v.extend((0..RANDOM).map(|_| Fq::rand(&mut rng)));
    let check = |a: Fq, b: Fq| {
        let (x, y) = (RawFq::from_fq(&a), RawFq::from_fq(&b));
        assert_eq!(x.add(y).to_fq(), a + b, "add {a} {b}");
        assert_eq!(x.sub(y).to_fq(), a - b, "sub {a} {b}");
        assert_eq!(x.mul(y).to_fq(), a * b, "mul {a} {b}");
        assert_eq!(x.neg().to_fq(), -a, "neg {a}");
        assert_eq!(x.sqr().to_fq(), a.square(), "sqr {a}");
        assert_eq!(x.sqr(), x.mul(x), "sqr against mul {a}");
        assert_eq!(x.double().to_fq(), a.double(), "double {a}");
        assert_eq!(portable::fq_mul(x, y), x.mul(y), "portable mul {a} {b}");
        assert_eq!(portable::fq_add(x, y), x.add(y), "portable add {a} {b}");
        assert_eq!(portable::fq_sub(x, y), x.sub(y), "portable sub {a} {b}");
    };
    for i in 0..edges {
        for j in 0..edges {
            check(v[i], v[j]);
        }
    }
    for w in v.windows(2) {
        check(w[0], w[1]);
    }
    for a in &v[..edges + 100] {
        let inv = RawFq::from_fq(a).inv_vartime().map(|x| x.to_fq());
        assert_eq!(inv, a.inverse(), "inv_vartime {a}");
        let inv = RawFq::from_fq(a).inv_ct().to_fq();
        assert_eq!(inv, a.inverse().unwrap_or_default(), "inv_ct {a}");
    }
    // Chains, each result the next operand: outputs of the assembly, not ark's, as inputs.
    for a in &v[..edges + 100] {
        let (mut x, mut y) = (RawFq::from_fq(a), *a);
        let (mut p, mut q) = (x, y);
        for _ in 0..200 {
            x = x.sqr();
            y.square_in_place();
            p = p.mul(x).add(p).sub(x);
            q = q * y + q - y;
        }
        assert_eq!(x.to_fq(), y, "sqr chain {a}");
        assert_eq!(p.to_fq(), q, "mul chain {a}");
    }
}

#[test]
fn fq2_matches_ark() {
    let mut rng = StdRng::seed_from_u64(382);
    let e = edge_fq();
    let mut v: Vec<Fq2> = e
        .iter()
        .flat_map(|a| e.iter().step_by(3).map(move |b| Fq2::new(*a, *b)))
        .collect();
    v.extend((0..RANDOM / 4).map(|_| Fq2::rand(&mut rng)));
    for w in v.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (x, y) = (RawFq2::from_fq2(&a), RawFq2::from_fq2(&b));
        assert_eq!(x.add(y).to_fq2(), a + b, "add {a} {b}");
        assert_eq!(x.sub(y).to_fq2(), a - b, "sub {a} {b}");
        assert_eq!(x.mul(y).to_fq2(), a * b, "mul {a} {b}");
        assert_eq!(x.neg().to_fq2(), -a, "neg {a}");
        assert_eq!(x.sqr().to_fq2(), a.square(), "sqr {a}");
        assert_eq!(
            x.inv_vartime().map(|z| z.to_fq2()),
            a.inverse(),
            "inv_vartime {a}"
        );
        let inv = x.inv_ct().to_fq2();
        assert_eq!(inv, a.inverse().unwrap_or_default(), "inv_ct {a}");
        let n = MontField::norm(x);
        if !a.is_zero() {
            let ni = n.inv_ct();
            assert_eq!(x.inv_from_norm(ni).to_fq2(), a.inverse().unwrap());
        }
    }
}

/// aarch64's `Fr` multiply takes a row's quotient word and the carry out of its low word
/// without multiplying: every edge of that word, in each of the four rows.
#[test]
fn fr_mul_quotient_words_match_portable() {
    let mut rng = StdRng::seed_from_u64(256);
    // (2^32 + 1)^-1 mod 2^64, the low word whose quotient word is all ones.
    let inv = (0..6).fold(1u64, |x, _| {
        x.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul((1 << 32) + 1)))
    });
    assert_eq!(inv.wrapping_mul((1 << 32) + 1), 1);
    let mut lows = vec![0, 1, 2, u64::MAX, u64::MAX - 1, inv, inv.wrapping_neg()];
    for bit in [31, 32, 33, 63] {
        lows.extend([1 << bit, (1 << bit) - 1, (1u64 << bit).wrapping_neg()]);
    }
    for &low in &lows {
        for row in 0..4 {
            // `b` is one word, so row `row` starts from `a` times it alone and the rows after
            // it from what the reduction left.
            for word in [1, 3, u64::MAX] {
                let mut b = [0u64; 4];
                b[row] = word;
                if row == 3 {
                    b[row] = word.min(FR_MOD[3] - 1);
                }
                let mut a = RawFr::from_fr(&Fr::rand(&mut rng));
                // With random words over the low one, then alone.
                for _ in 0..2 {
                    a.0[0] = low;
                    let (x, y) = (a, RawFr(b));
                    assert_eq!(x.mul(y), portable::fr_mul(x, y), "{low:#x} row {row}");
                    assert_eq!(y.mul(x), portable::fr_mul(y, x), "{low:#x} row {row}");
                    assert_eq!(
                        x.mul(y).to_fr(),
                        x.to_fr() * y.to_fr(),
                        "{low:#x} row {row}"
                    );
                    a.0[1..].fill(0);
                }
            }
        }
    }
}

#[test]
fn fr_matches_ark() {
    let mut rng = StdRng::seed_from_u64(255);
    let mut v = edge_fr();
    let edges = v.len();
    v.extend((0..RANDOM).map(|_| Fr::rand(&mut rng)));
    let check = |a: Fr, b: Fr| {
        let (x, y) = (RawFr::from_fr(&a), RawFr::from_fr(&b));
        assert_eq!(x.add(y).to_fr(), a + b, "add {a} {b}");
        assert_eq!(x.sub(y).to_fr(), a - b, "sub {a} {b}");
        assert_eq!(x.mul(y).to_fr(), a * b, "mul {a} {b}");
        assert_eq!(x.neg().to_fr(), -a, "neg {a}");
        assert_eq!(x.sqr().to_fr(), a.square(), "sqr {a}");
        assert_eq!(portable::fr_mul(x, y), x.mul(y), "portable mul {a} {b}");
        assert_eq!(portable::fr_add(x, y), x.add(y), "portable add {a} {b}");
        assert_eq!(portable::fr_sub(x, y), x.sub(y), "portable sub {a} {b}");
    };
    for i in 0..edges {
        for j in 0..edges {
            check(v[i], v[j]);
        }
    }
    for w in v.windows(2) {
        check(w[0], w[1]);
    }
}
