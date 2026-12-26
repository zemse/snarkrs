//! The BLS12-381 IFMA fill against the scalar `BucketFill`, window by window and MSM by
//! MSM, point for point, and its field layer against ark. Every test but the constants returns
//! early on a CPU without AVX-512 IFMA, so they only prove anything where `available()`
//! holds; the box runs print which.

use super::*;
use crate::bls12_381::{msm_view_with, Bases, MsmCurve, RECODE_BITS};
use ark_ec::short_weierstrass::{Affine, Projective};
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup, VariableBaseMSM};
use ark_ff::{AdditiveGroup, PrimeField, UniformRand, Zero};
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::{Fq2, Fr};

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
    assert_eq!(from_52(P2), twice(FQ_MOD));
    assert_eq!(P[0].wrapping_mul(K0) & MASK, MASK, "k0 is -p^-1 mod 2^52");
    // The lazy bound the product relies on: (2^17 p)^2 / 2^416 below p.
    assert!(FQ_MOD[5] < 1 << 61);
    // Every multiple is `c p`, and its two lent forms carry back to it.
    let carried = |l: &[u64; N]| {
        let mut out = [0u64; N];
        let mut carry = 0;
        for j in 0..N {
            let t = l[j] + carry;
            out[j] = if j < N - 1 { t & MASK } else { t };
            carry = t >> 52;
        }
        out
    };
    for c in 1..=MULTIPLES {
        let scaled = P.map(|l| l * c as u64);
        assert!(MULT[c].iter().all(|&l| l <= MASK));
        assert_eq!(carried(&scaled), MULT[c]);
        for (t, lent) in LENT.iter().enumerate() {
            assert_eq!(carried(&lent[c]), MULT[c]);
            // every low limb covers `t + 1` normalised limbs
            assert!(lent[c][..N - 1].iter().all(|&l| l >= (t as u64 + 1) * MASK));
        }
    }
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
            assert_eq!(unlanes(&sub(&va, &vb, 2)), want(|x, y| x - y));
            assert_eq!(is_zero(&sub(&va, &va, 2)), 0xff);
            let z = is_zero(&va);
            for (l, x) in a.iter().enumerate() {
                assert_eq!(z >> l & 1 != 0, x.is_zero());
            }
            // Lazy operands: va + vb and 2p - va uncarried, 3 va + 2 vb below 5p.
            let sum = add_lazy(&va, &vb);
            let big = add(&add(&sum, &sum), &va);
            assert_eq!(unlanes(&add(&sum, &va)), want(|x, y| x + y + x));
            assert_eq!(unlanes(&sub(&sum, &vb, 2)), a);
            assert_eq!(unlanes(&sub(&neg_where(0x5a, &va), &vb, 2)), {
                let mut w = want(|x, y| x - y);
                for l in [1, 3, 4, 6] {
                    w[l] = -a[l] - b[l];
                }
                w
            });
            assert_eq!(unlanes(&sub(&va, &big, 6)), want(|x, y| -(x + x + y + y)));
            assert_eq!(unlanes(&reduce(&big)), want(|x, y| x + x + x + y + y));
            assert_eq!(unlanes(&sqr(&big)), unlanes(&mul(&big, &big)));
            assert_eq!(is_zero(&sub(&big, &big, 6)), 0xff);
            assert_eq!(maybe_zero(&sub(&big, &big, 6), 6, 6), 0xff);
            assert_eq!(
                maybe_zero(&sub(&va, &vb, 2), 1, 2) & !is_zero(&sub(&va, &vb, 2)),
                0
            );
            // Wide products as the left side of a sum, a difference and a fold.
            let (wm, ws) = (mul_wide(&va, &vb), sqr_wide(&vb));
            assert_eq!(unlanes(&add(&wm, &ws)), want(|x, y| x * y + y * y));
            assert_eq!(
                unlanes(&sub(&wm, &big, 6)),
                want(|x, y| x * y - (x + x + x + y + y))
            );
            assert_eq!(
                unlanes(&sub_fold(&ws, &add_lazy(&sum, &va), &LENT[2][4], 2)),
                want(|x, y| y * y - (x + x + y))
            );
            assert_eq!(
                unlanes(&carry(&diff(&wm, &add_lazy(&ws, &ws), &LENT_WIDE[5]))),
                want(|x, y| x * y - (y * y + y * y))
            );
            // A fold leaves the value alone mod p and brings it under its bound.
            for (s, wide) in [
                (1, false),
                (3, false),
                (4, true),
                (8, true),
                (11, true),
                (12, false),
            ] {
                let k = &LENT[wide as usize][9];
                let o = if wide { sum } else { vb };
                let folded = sub_fold(&big, &o, k, s);
                let w: [Fq; 8] = core::array::from_fn(|l| {
                    let (x, y) = (a[l], b[l]);
                    x + x + x + y + y - if wide { x + y } else { y }
                });
                assert_eq!(unlanes(&folded), w);
                let bound = (s + 1).max(5 + 9 - s);
                assert_eq!(
                    store_lanes(&cond_sub(&folded, &MULT[bound])),
                    store_lanes(&folded),
                    "fold {s}"
                );
            }
            // The raw layer the scalar fill runs on, limb for limb after `leave`.
            let ra = va.leave();
            let rb = vb.leave();
            let prod = mul(&va, &vb).leave();
            for l in 0..8 {
                assert_eq!(prod[l], ra[l].mul(rb[l]));
            }
            if a.iter().all(|x| !x.is_zero()) {
                assert_eq!(unlanes(&invert(&va)), a.map(|x| x.inverse().unwrap()));
                assert_eq!(
                    unlanes(&invert(&big)),
                    want(|x, y| (x + x + x + y + y).inverse().unwrap())
                );
                assert_eq!(
                    unlanes(&va.quotient(&vb, &invert(&va.norm()))),
                    want(|x, y| y / x)
                );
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
            // In multiples of p, (va, vb) is below (2, 2) into step 0, then (2, 4), (7, 2)
            // and (14, 10).
            let (na, nb) = match step % 4 {
                0 => (mul(&va, &vb), add(&va, &vb)),
                1 => (sub(&va, &vb, 5), sqr(&vb)),
                2 => (add(&va, &va), sub(&vb, &va, 8)),
                _ => (sqr(&add(&va, &vb)), mul(&sub(&va, &vb, 11), &vb)),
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
            assert_eq!(unlanes2(&va.sub(&vb, 2)), want(|x, y| x - y));
            // Lazy inputs up to the bounds a round reaches: 15p into a square.
            let wide = va.mul(&vb).add(&va.mul(&vb)).add(&va);
            assert_eq!(
                unlanes2(&wide.sqr()),
                want(|x, y| (x * y + x * y + x) * (x * y + x * y + x))
            );
            assert_eq!(
                unlanes2(&wide.mul(&wide.sub(&va.mul(&vb), 8))),
                want(|x, y| (x * y + x * y + x) * (x * y + x))
            );
            let prod = va.mul(&vb);
            assert_eq!(prod.sub(&prod, 8).is_zero(), 0xff);
            assert_eq!(prod.sub(&prod, 8).maybe_zero(8, 8), 0xff);
            let z = va.is_zero();
            for (l, x) in a.iter().enumerate() {
                assert_eq!(z >> l & 1 != 0, x.is_zero());
            }
            if a.iter().all(|x| !x.is_zero()) {
                assert_eq!(
                    unlanes2(&va.quotient(&vb, &invert(&va.norm()))),
                    want(|x, y| y / x)
                );
                // A denominator as wide as a round's: twice a bucket's y.
                let den = wide.add(&prod);
                assert_eq!(
                    unlanes2(&den.quotient(&wide, &invert(&den.norm()))),
                    want(|x, y| (x * y + x * y + x) / (x * y + x * y + x + x * y))
                );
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

/// The same point: the lane running sum comes out in another XYZZ form.
fn same<F: MontField<Norm = RawFq>>(a: &Xyzz<F>, b: &Xyzz<F>) -> bool {
    if a.is_zero() || b.is_zero() {
        return a.is_zero() && b.is_zero();
    }
    a.x.mul(b.zz) == b.x.mul(a.zz) && a.y.mul(b.zzz) == b.y.mul(a.zzz)
}

/// One fill driven both ways with the same `(bucket, slot, negated)` stream, its window sum
/// over groups of `group` buckets compared as points.
fn fill_case<P: IfmaCurve + MsmCurve>(
    xy: &[[P::F; 2]],
    n: usize,
    batch: usize,
    group: usize,
    entries: &[(usize, u32, bool)],
) {
    let (rows, skew) = pack::<P>(xy).unwrap();
    let rows = &rows[skew..][..xy.len() * 2 * P::L::LIMBS];
    let mut fast = Fill::<P>::new(rows, n, batch);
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
        // one hot bucket: retries and the spare rows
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
        // two buckets take everything, from four points and their negatives: the spare
        // rows hold equal and opposite points, so adding them up doubles and cancels
        let spare: Vec<_> = (0..4 * batch + 3)
            .map(|i| (i % 2 * (n - 1), (i / 2 % 4) as u32, i / 8 % 3 == 0))
            .collect();
        fill_case::<P>(&xy, n, batch, 1, &spare);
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

/// Both `Work`s on packed and unpacked bases, equal to each other and to ark.
fn msm_case<P: MsmCurve<ScalarField = Fr>>(n: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut pts = rand_points::<P>(n, &mut rng);
    if n > 10 {
        pts[3] = Affine::identity();
        pts[5] = pts[4];
        pts[7] = -pts[6];
    }
    let fast = Bases::new(&pts);
    assert!(!fast.rows.is_empty() && fast.xy.is_empty());
    let slow = Bases::scalar_only(&pts);
    assert!(slow.rows.is_empty() && slow.xy.len() == n);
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
            let f = msm_view_with(fast.all(), s, work);
            let g = msm_view_with(slow.all(), s, work);
            assert_eq!(f, want, "{name} {work:?} n {n}");
            assert_eq!(f, g, "{name} {work:?} n {n}: not the scalar fill's point");
        }
    }
}

/// The rows [`pack_parts`] makes of the points, part after part, are the rows the raw
/// coordinates and their GLV images convert to, and the flags are the scalar layout's.
fn rows_case<P: MsmCurve + IfmaCurve>(n: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut pts = rand_points::<P>(n, &mut rng);
    pts[n / 2] = Affine::identity();
    let slow = Bases::scalar_only(&pts);
    let slots: Vec<[P::F; 2]> = (0..2 * n).map(|s| slow.all().slot(s)).collect();
    let (want, skew) = pack::<P>(&slots).unwrap();
    let fast = Bases::from_parts(&[&pts[..n / 3], &pts[n / 3..]]);
    let len = 2 * n * fast.row;
    assert_eq!(fast.row, 2 * P::L::LIMBS);
    assert_eq!(fast.rows[fast.skew..][..len], want[skew..][..len], "n {n}");
    assert_eq!(fast.infinity, slow.infinity, "n {n}");
}

#[test]
fn rows_from_points_are_the_coordinates_rows() {
    if skip() {
        return;
    }
    for (i, n) in [1, 3, 4, 5, 9, 100, 2047, 2048, 2049, 9000]
        .into_iter()
        .enumerate()
    {
        rows_case::<g1::Config>(n, 40 + i as u64);
    }
    for (i, n) in [1, 5, 300, 2500].into_iter().enumerate() {
        rows_case::<g2::Config>(n, 60 + i as u64);
    }
}

#[test]
fn msm_matches_scalar_fill_and_ark_g1() {
    if skip() {
        return;
    }
    for (i, n) in [1, 2, 4, 7, 8, 16, 17, 64, 100, 256, 1000, 5000, 1 << 15]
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
    for (i, n) in [1, 2, 4, 5, 8, 16, 100, 3000, 1 << 12]
        .into_iter()
        .enumerate()
    {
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
        for w in 0..RECODE_BITS.div_ceil(c as usize) {
            let copies = super::super::window_copies(w, c, RECODE_BITS - 1);
            let f = <g1::Config as MsmCurve>::fast_window(
                fv,
                &scan.idx,
                &scan.val,
                w,
                c,
                copies,
                Work::Variable,
            )
            .unwrap();
            let n_buckets = 1usize << (c - 1);
            let mut fill = BucketFill::new(n_buckets, n_buckets / 2);
            let range = 0..scan.idx.len();
            let work = Work::Variable;
            super::super::window_fill(&mut fill, sv, &scan, range, w, c, copies, work);
            let g = fill.running_sum_grouped(copies);
            assert!(same(&f, &g), "c {c} w {w}");
        }
    }
}

/// A point of `P`'s curve of order prime to `r`: one outside the subgroup, times `r`.
fn cofactor_point<P: BlsCurve<ScalarField = Fr>>() -> Affine<P> {
    use ark_ec::AffineRepr;
    use ark_ff::Field;
    let mut x = P::BaseField::ONE;
    loop {
        if let Some(p) = Affine::<P>::get_point_from_x_unchecked(x, false) {
            let t = p.mul_bigint(Fr::MODULUS).into_affine();
            if !t.is_zero() {
                return t;
            }
        }
        x += P::BaseField::ONE;
    }
}

/// Points with the corners the fill and the fold have cases for: infinity, a point
/// twice, a point and its negative, and from `n / 2` on one point over and over.
fn check_points<P: BlsCurve<ScalarField = Fr>>(n: usize, rng: &mut StdRng) -> Vec<Affine<P>> {
    let mut pts = rand_points::<P>(n, rng);
    if n > 10 {
        pts[3] = Affine::identity();
        pts[5] = pts[4];
        pts[7] = -pts[6];
        for i in n / 2..n {
            pts[i] = if i % 3 == 0 { -pts[0] } else { pts[0] };
        }
    }
    pts
}

/// One window on the IFMA fill against ark: sum `j` is over the points whose bucket
/// value has bit `j`.
fn bit_planes_case<P: IfmaCurve + BlsCurve<ScalarField = Fr>>(n: usize, c: u32, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let pts = check_points::<P>(n, &mut rng);
    let row = 2 * P::L::LIMBS;
    let mut rows = vec![0u64; n * row];
    assert_eq!(
        unsafe { subgroup::convert_points::<P>(&pts, &mut rows) },
        None
    );
    for from in [0, n / 3] {
        let bits: Vec<u16> = (from..n)
            .map(|_| rng.gen_range(0..1u32 << c) as u16)
            .collect();
        let got = subgroup::window_bit_sums::<P>(&rows, &pts[from..], from, &bits, c);
        assert_eq!(got.len(), c as usize);
        for (j, g) in got.iter().enumerate() {
            let want: Projective<P> = pts[from..]
                .iter()
                .zip(&bits)
                .filter(|(_, &v)| v >> j & 1 != 0)
                .map(|(p, _)| *p)
                .sum();
            assert_eq!(P::projective(g), want, "n {n} c {c} from {from} bit {j}");
        }
    }
}

#[test]
fn subgroup_bit_planes_match_ark() {
    if skip() {
        return;
    }
    for (i, (n, c)) in [
        (1, 1),
        (2, 1),
        (9, 2),
        (40, 3),
        (200, 6),
        (2000, 7),
        (3000, 8),
        (20_000, 10),
        (20_000, 13),
    ]
    .into_iter()
    .enumerate()
    {
        bit_planes_case::<g1::Config>(n, c, 40 + i as u64);
        bit_planes_case::<g2::Config>(n.min(4000), c, 60 + i as u64);
    }
}

/// The check on the IFMA fill accepts what is in the subgroup and names the first point
/// that is not, whichever block it is in.
fn subgroup_check_case<P: IfmaCurve + BlsCurve<ScalarField = Fr>>(n: usize, seed: u64) {
    use snarkrs_field::bls12_381::subgroup::SubgroupError;
    let mut rng = StdRng::seed_from_u64(seed);
    let good = check_points::<P>(n, &mut rng);
    let t = cofactor_point::<P>();
    assert!(t.is_on_curve() && !t.is_in_correct_subgroup_assuming_on_curve());
    for block in [n.max(1), 1000, 37] {
        assert_eq!(subgroup::check_blocks(&good, block), Ok(()), "n {n}");
        if n == 0 {
            continue;
        }
        for at in [0, n / 2, n - 1] {
            // The cofactor point alone, and added to a point of the subgroup.
            for alone in [true, false] {
                let mut bad = good.clone();
                bad[at] = if alone {
                    t
                } else {
                    (bad[at] + t).into_affine()
                };
                if bad[at].is_zero() {
                    continue;
                }
                assert_eq!(
                    subgroup::check_blocks(&bad, block),
                    Err(SubgroupError::NotInSubgroup(at)),
                    "n {n} block {block} at {at}"
                );
            }
            // Off the curve.
            let mut bad = good.clone();
            let p = rand_points::<P>(1, &mut rng)[0];
            bad[at] = Affine::new_unchecked(p.x, p.y + p.y);
            assert_eq!(
                subgroup::check_blocks(&bad, block),
                Err(SubgroupError::NotOnCurve(at)),
                "n {n} block {block} at {at}"
            );
        }
        // Two components that cancel in the plain sum.
        if n >= 4 {
            let mut bad = good.clone();
            bad[n - 1] = (rand_points::<P>(1, &mut rng)[0] + t).into_affine();
            bad[1] = (rand_points::<P>(1, &mut rng)[0] - t).into_affine();
            assert_eq!(
                subgroup::check_blocks(&bad, block),
                Err(SubgroupError::NotInSubgroup(1)),
                "n {n} block {block}"
            );
        }
    }
}

#[test]
fn subgroup_check_g1() {
    if skip() {
        return;
    }
    for (i, n) in [0, 1, 2, 7, 8, 9, 64, 100, 1000, 5000, 1 << 16]
        .into_iter()
        .enumerate()
    {
        subgroup_check_case::<g1::Config>(n, 80 + i as u64);
    }
}

#[test]
fn subgroup_check_g2() {
    if skip() {
        return;
    }
    for (i, n) in [0, 1, 2, 8, 9, 100, 3000, 1 << 13].into_iter().enumerate() {
        subgroup_check_case::<g2::Config>(n, 100 + i as u64);
    }
}

/// Every plan covers the security bits within the two words of coins a point has, keeps
/// its buckets under the cap and, where the block is long enough, makes the tasks a
/// multiple of the threads.
#[test]
fn subgroup_shapes() {
    use snarkrs_field::bls12_381::subgroup::SECURITY_BITS;
    for row in [16usize, 32] {
        for n in [1usize, 10, 1000, 1 << 16, 1 << 18, 1 << 19] {
            for threads in [1usize, 8, 12, 64] {
                let (c, chunks) = subgroup::shape(n, threads, row);
                let windows = SECURITY_BITS.div_ceil(c as usize);
                assert!((6..=16).contains(&c) && chunks >= 1);
                assert!(windows * c as usize >= SECURITY_BITS && windows * c as usize <= 128);
                assert!((8 * row) << c <= 8 << 20);
                if n >= threads << c {
                    assert_eq!(windows * chunks % threads, 0, "n {n} threads {threads}");
                }
            }
        }
    }
    assert_eq!(subgroup::shape(1 << 19, 8, 16), (16, 2));
    assert_eq!(subgroup::shape(1 << 18, 8, 32), (11, 4));
}
