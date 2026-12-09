//! The BLS12-381 IFMA fill against the scalar `BucketFill`, window by window and MSM by
//! MSM, bit for bit, and its field layer against ark. Every test but the constants returns
//! early on a CPU without AVX-512 IFMA, so they only prove anything where `available()`
//! holds; the box runs print which.

use super::*;
use crate::bls12_381::{msm_with, Bases, MsmCurve, RECODE_BITS};
use ark_ec::short_weierstrass::{Affine, Projective};
use ark_ec::{CurveGroup, PrimeGroup, VariableBaseMSM};
use ark_ff::{AdditiveGroup, PrimeField, UniformRand, Zero};
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::Fr;

fn skip() -> bool {
    if available() {
        return false;
    }
    eprintln!("no AVX-512 IFMA on this CPU, skipped");
    true
}

fn fq_vals(rng: &mut StdRng, n: usize) -> Vec<Fq> {
    let mut vals: Vec<Fq> = vec![
        Fq::ZERO,
        Fq::ONE,
        -Fq::ONE,
        Fq::from(2u64),
        -Fq::from(2u64),
        Fq::from(u64::MAX),
        -Fq::from(u64::MAX),
        Fq::from(1u128 << 64).pow([5]),
    ];
    vals.extend((vals.len()..n).map(|_| Fq::rand(rng)));
    vals
}

fn lanes(xs: &[Fq; 8]) -> V {
    unsafe { V::enter(&xs.map(|x| RawFq::from_fq(&x))) }
}

fn unlanes(v: &V) -> [Fq; 8] {
    unsafe { v.leave() }.map(|x| x.to_fq())
}

fn lanes2(xs: &[Fq2; 8]) -> V2 {
    unsafe { V2::enter(&xs.map(|x| RawFq2::from_fq2(&x))) }
}

fn unlanes2(v: &V2) -> [Fq2; 8] {
    unsafe { v.leave() }.map(|x| x.to_fq2())
}

#[test]
fn constants_match_ark() {
    let two = Fq::from(2u64);
    for (e, got) in [(416u64, ONE), (448, INTO), (384, OUT_OF)] {
        // `2^e mod p` as an integer is the canonical form of the element 2^e.
        assert_eq!(from_52(got), two.pow([e]).into_bigint().0, "2^{e}");
    }
    assert_eq!(from_52(P), FQ_MOD);
    assert_eq!(to_52(from_52(P2)), P2);
    assert_eq!(P[0].wrapping_mul(K0) & MASK, MASK, "k0 is -p^-1 mod 2^52");
    // The lazy bound the product relies on: 4p below 2^416.
    assert!(FQ_MOD[5] < 1 << 62);
}

#[test]
fn field_ops_match_ark() {
    if skip() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(1);
    let vals = fq_vals(&mut rng, 4096);
    let chunks = vals.as_chunks::<8>().0;
    for (&a, &b) in chunks.iter().zip(chunks.iter().rev()) {
        let (va, vb) = (lanes(&a), lanes(&b));
        let want = |f: fn(Fq, Fq) -> Fq| -> [Fq; 8] { core::array::from_fn(|l| f(a[l], b[l])) };
        unsafe {
            assert_eq!(unlanes(&mul(&va, &vb)), want(|x, y| x * y));
            assert_eq!(unlanes(&sqr(&va)), want(|x, _| x * x));
            assert_eq!(unlanes(&add(&va, &vb)), want(|x, y| x + y));
            assert_eq!(unlanes(&sub(&va, &vb)), want(|x, y| x - y));
            assert_eq!(unlanes(&sub(&va, &va)), [Fq::ZERO; 8]);
            let z = is_zero(&va);
            for (l, x) in a.iter().enumerate() {
                assert_eq!(z >> l & 1 != 0, x.is_zero());
            }
            // A lazy-range input: va + va is in [0, 2p) but rarely canonical.
            let dbl = add(&va, &va);
            assert_eq!(is_zero(&sub(&dbl, &dbl)), 0xff);
            assert_eq!(unlanes(&sqr(&dbl)), want(|x, _| (x + x) * (x + x)));
            assert_eq!(unlanes(&mul(&dbl, &dbl)), unlanes(&sqr(&dbl)));
            // The raw layer the scalar fill runs on, limb for limb after `leave`.
            let ra = va.leave();
            let rb = vb.leave();
            let prod = mul(&va, &vb).leave();
            for l in 0..8 {
                assert_eq!(prod[l], ra[l].mul(rb[l]));
            }
            if a.iter().all(|x| !x.is_zero()) {
                assert_eq!(unlanes(&va.invert()), a.map(|x| x.inverse().unwrap()));
            }
        }
    }
}

/// A 2000-step chain of lazy values, products, sums and differences fed back into each
/// other, against the same chain in ark.
#[test]
fn lazy_chains_stay_exact() {
    if skip() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(2);
    let mut a: [Fq; 8] = core::array::from_fn(|_| Fq::rand(&mut rng));
    let mut b: [Fq; 8] = core::array::from_fn(|_| Fq::rand(&mut rng));
    let (mut va, mut vb) = (lanes(&a), lanes(&b));
    for step in 0..2000 {
        unsafe {
            let (na, nb) = match step % 4 {
                0 => (mul(&va, &vb), add(&va, &vb)),
                1 => (sub(&va, &vb), sqr(&vb)),
                2 => (add(&va, &va), sub(&vb, &va)),
                _ => (sqr(&add(&va, &vb)), mul(&sub(&va, &vb), &vb)),
            };
            for l in 0..8 {
                let (x, y) = (a[l], b[l]);
                (a[l], b[l]) = match step % 4 {
                    0 => (x * y, x + y),
                    1 => (x - y, y * y),
                    2 => (x + x, y - x),
                    _ => ((x + y) * (x + y), (x - y) * y),
                };
            }
            (va, vb) = (na, nb);
        }
        assert_eq!(unlanes(&va), a, "step {step}");
        assert_eq!(unlanes(&vb), b, "step {step}");
    }
}

#[test]
fn fq2_ops_match_ark() {
    if skip() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(3);
    let base = fq_vals(&mut rng, 2048);
    let vals: Vec<Fq2> = base
        .chunks(2)
        .enumerate()
        .map(|(i, c)| match i % 5 {
            // a zero component, which a G2 coordinate can have
            0 => Fq2::new(c[0], Fq::ZERO),
            1 => Fq2::new(Fq::ZERO, c[1]),
            _ => Fq2::new(c[0], c[1]),
        })
        .collect();
    let chunks = vals.as_chunks::<8>().0;
    for (&a, &b) in chunks.iter().zip(chunks.iter().rev()) {
        let (va, vb) = (lanes2(&a), lanes2(&b));
        let want = |f: fn(Fq2, Fq2) -> Fq2| -> [Fq2; 8] { core::array::from_fn(|l| f(a[l], b[l])) };
        unsafe {
            assert_eq!(unlanes2(&va.mul(&vb)), want(|x, y| x * y));
            assert_eq!(unlanes2(&va.sqr()), want(|x, _| x * x));
            assert_eq!(unlanes2(&va.add(&vb)), want(|x, y| x + y));
            assert_eq!(unlanes2(&va.sub(&vb)), want(|x, y| x - y));
            let z = va.is_zero();
            for (l, x) in a.iter().enumerate() {
                assert_eq!(z >> l & 1 != 0, x.is_zero());
            }
            if a.iter().all(|x| !x.is_zero()) {
                assert_eq!(unlanes2(&va.invert()), a.map(|x| x.inverse().unwrap()));
            }
        }
    }
}

fn rand_points<P: BlsCurve>(n: usize, rng: &mut StdRng) -> Vec<Affine<P>>
where
    P::ScalarField: UniformRand,
{
    let g = Projective::<P>::generator() * P::ScalarField::rand(rng);
    let mut acc = g;
    let v: Vec<Projective<P>> = (0..n)
        .map(|_| {
            acc += g;
            acc.double_in_place();
            acc
        })
        .collect();
    Projective::normalize_batch(&v)
}

fn same<F: BlsField>(a: &Xyzz<F>, b: &Xyzz<F>) -> bool {
    a.x == b.x && a.y == b.y && a.zz == b.zz && a.zzz == b.zzz
}

/// One fill driven both ways with the same `(bucket, slot, negated)` stream, its window sum
/// over groups of `group` buckets compared limb for limb.
fn fill_case<P: IfmaCurve + MsmCurve>(
    xy: &[[P::F; 2]],
    n: usize,
    batch: usize,
    group: usize,
    entries: &[(usize, u32, bool)],
) {
    let rows = pack::<P>(xy).unwrap();
    let mut fast = Fill::<P>::new(xy, &rows, n, batch);
    let mut slow = BucketFill::<P>::new(n, batch);
    for &(b, k, neg) in entries {
        fast.insert(b, if neg { k | NEG } else { k });
        let [x, y] = xy[k as usize];
        slow.insert(b, [x, if neg { y.neg() } else { y }]);
    }
    let (f, s) = (fast.running_sum(group), slow.running_sum_grouped(group));
    assert!(
        same(&f, &s),
        "n {n} batch {batch} group {group} entries {}",
        entries.len()
    );
}

fn fill_cases<P: IfmaCurve + MsmCurve>(seed: u64)
where
    P::ScalarField: UniformRand,
{
    let mut rng = StdRng::seed_from_u64(seed);
    let pts = rand_points::<P>(300, &mut rng);
    let xy: Vec<[P::F; 2]> = pts.iter().map(P::raw_xy).collect();
    let k = xy.len() as u32;
    for (n, batch) in [(8, 4), (64, 32), (512, 256), (4096, 1024)] {
        // uniform buckets and slots, either sign
        let uniform: Vec<_> = (0..20 * n)
            .map(|_| (rng.gen_range(0..n), rng.gen_range(0..k), rng.gen::<bool>()))
            .collect();
        fill_case::<P>(&xy, n, batch, 1, &uniform);
        fill_case::<P>(&xy, n, batch, 4, &uniform);
        // one hot bucket: retries and the side buckets
        let hot: Vec<_> = (0..3 * batch + 7)
            .map(|i| {
                if i % 3 == 0 {
                    (rng.gen_range(0..n), rng.gen_range(0..k), false)
                } else {
                    (n / 2, rng.gen_range(0..k), rng.gen::<bool>())
                }
            })
            .collect();
        fill_case::<P>(&xy, n, batch, 1, &hot);
        // equal and opposite points into one bucket: doublings and cancellations, in
        // rounds with ordinary additions beside them
        let mut corners = Vec::new();
        for i in 0..4 * n as u32 {
            let b = (i as usize * 7) % n;
            let s = i % k;
            corners.push((b, s, false));
            corners.push((b, s, i % 2 == 0));
            corners.push((rng.gen_range(0..n), rng.gen_range(0..k), false));
        }
        fill_case::<P>(&xy, n, batch, 2, &corners);
    }
}

#[test]
fn fill_matches_bucket_fill_g1() {
    if skip() {
        return;
    }
    fill_cases::<g1::Config>(4);
}

#[test]
fn fill_matches_bucket_fill_g2() {
    if skip() {
        return;
    }
    fill_cases::<g2::Config>(5);
}

/// Edge scalars: zero, one, minus one, small, around the GLV eigenvalue and `2^128`, around
/// `r`, single bits, and random ones.
fn edge_scalars(n: usize, rng: &mut StdRng) -> Vec<Fr> {
    let lambda = Fr::from(snarkrs_field::bls12_381::point::GLV_LAMBDA);
    let fixed = [
        Fr::from(0u64),
        Fr::from(1u64),
        -Fr::from(1u64),
        Fr::from(2u64),
        lambda,
        lambda - Fr::from(1u64),
        lambda + Fr::from(1u64),
        -lambda,
        Fr::from(1u128 << 127),
        Fr::from(u128::MAX),
        Fr::from(u128::MAX) + Fr::from(1u64),
        Fr::from(u64::MAX),
        -Fr::from(2u64),
    ];
    (0..n)
        .map(|i| match i % 4 {
            0 => fixed[i / 4 % fixed.len()],
            1 => Fr::from(2u64).pow([(i % 255) as u64]),
            _ => Fr::rand(rng),
        })
        .collect()
}

/// Both `Work`s on packed and unpacked bases, equal coordinate for coordinate and to ark.
fn msm_case<P: MsmCurve<ScalarField = Fr>>(n: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut pts = rand_points::<P>(n, &mut rng);
    if n > 10 {
        pts[3] = Affine::identity();
        pts[5] = pts[4];
        pts[7] = -pts[6];
    }
    let fast = Bases::new(&pts);
    assert!(!fast.rows.is_empty());
    let slow = Bases::scalar_only(&pts);
    let v = Fr::rand(&mut rng);
    let patterns: [(&str, Vec<Fr>); 6] = [
        ("random", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
        ("edge", edge_scalars(n, &mut rng)),
        ("zeros", vec![Fr::from(0u64); n]),
        ("ones", vec![Fr::from(1u64); n]),
        ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
        ("one value", vec![v; n]),
    ];
    for (name, s) in &patterns {
        let want = Projective::<P>::msm_unchecked(&pts, s);
        for work in [Work::Variable, Work::Constant] {
            let f = msm_with(&fast, s, work);
            let g = msm_with(&slow, s, work);
            assert_eq!(f, want, "{name} {work:?} n {n}");
            assert!(
                f.x == g.x && f.y == g.y && f.z == g.z,
                "{name} {work:?} n {n}: not the scalar fill's bits"
            );
        }
    }
}

#[test]
fn msm_matches_scalar_fill_and_ark_g1() {
    if skip() {
        return;
    }
    for (i, n) in [1, 2, 7, 17, 100, 1000, 5000, 1 << 15]
        .into_iter()
        .enumerate()
    {
        msm_case::<g1::Config>(n, 10 + i as u64);
    }
}

#[test]
fn msm_matches_scalar_fill_and_ark_g2() {
    if skip() {
        return;
    }
    for (i, n) in [1, 5, 100, 3000].into_iter().enumerate() {
        msm_case::<g2::Config>(n, 20 + i as u64);
    }
}

/// Every window width the MSM can pick, on one view of a larger set of bases.
#[test]
fn every_window_width_matches() {
    if skip() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(30);
    let pts = rand_points::<g1::Config>(3000, &mut rng);
    let fast = Bases::new(&pts);
    let slow = Bases::scalar_only(&pts);
    let s: Vec<Fr> = (0..2000).map(|_| Fr::rand(&mut rng)).collect();
    let (fv, sv) = (fast.view(500..2500), slow.view(500..2500));
    let scan = super::super::prescan(fv, &s, Work::Variable);
    for c in 4..=super::super::MAX_WINDOW {
        let n_buckets = 1usize << (c - 1);
        let batch = super::super::BATCH.min(n_buckets / 2);
        for w in 0..RECODE_BITS.div_ceil(c as usize) {
            let range = 0..scan.idx.len();
            let f = <g1::Config as MsmCurve>::fast_window(
                fv,
                &scan.idx,
                &scan.val,
                w,
                c,
                Work::Variable,
                batch,
            )
            .unwrap();
            let g = super::super::window_range(sv, &scan, range, w, c, Work::Variable);
            assert!(same(&f, &g), "c {c} w {w}");
        }
    }
}
