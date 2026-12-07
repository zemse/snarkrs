//! `snarkrs_field::bls12_381::{point, fill, subgroup}` against `ark_ec`.
//!
//! The XYZZ formulas, the batched affine bucket fill and the endomorphisms are checked
//! point for point, the doubling and cancellation corners included. The batched subgroup
//! check is checked against ark's single-point test on lists that mix subgroup points,
//! points at infinity, points with only a cofactor-torsion part, and points whose torsion
//! parts cancel in pairs, which is what defeats a random linear combination.

use ark_ec::short_weierstrass::{Affine, Projective, SWCurveConfig};
use ark_ec::CurveConfig;
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::AdditiveGroup;
use ark_ff::{Field, PrimeField, UniformRand, Zero};
const _: u32 = <Fr as PrimeField>::MODULUS_BIT_SIZE;
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::point::{glv_endo, psi, BlsCurve, Xyzz, GLV_LAMBDA};
use snarkrs_field::bls12_381::subgroup::{check_g1, check_g2, SubgroupError};
use snarkrs_field::bls12_381::{
    g1, g2, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
};

fn rand_subgroup<P: SWCurveConfig>(n: usize, rng: &mut impl Rng) -> Vec<Affine<P>>
where
    P::ScalarField: UniformRand,
{
    let g = Projective::<P>::generator();
    let mut out: Vec<Affine<P>> = (0..n)
        .map(|_| (g * P::ScalarField::rand(rng)).into_affine())
        .collect();
    // equal and opposite points, for the corners
    if n >= 4 {
        out[1] = out[0];
        out[3] = -out[2];
    }
    out
}

/// A point on the curve by rejection from random x, which is almost never in the subgroup.
fn rand_on_curve_g1(rng: &mut impl Rng) -> G1Affine {
    loop {
        let x = Fq::rand(rng);
        if let Some(p) = G1Affine::get_point_from_x_unchecked(x, rng.gen()) {
            return p;
        }
    }
}

fn rand_on_curve_g2(rng: &mut impl Rng) -> G2Affine {
    loop {
        let x = Fq2::rand(rng);
        if let Some(p) = G2Affine::get_point_from_x_unchecked(x, rng.gen()) {
            return p;
        }
    }
}

/// `[k] p` for a big-endian-free u64 limb scalar, ark's double and add.
fn mul_limbs<P: SWCurveConfig>(p: &Affine<P>, k: &[u64]) -> Projective<P> {
    p.mul_bigint(k)
}

fn r_limbs() -> Vec<u64> {
    Fr::MODULUS.0.to_vec()
}

/// `[r] q`, a point with no subgroup part: its order divides the cofactor.
fn torsion_g1(rng: &mut impl Rng) -> G1Affine {
    loop {
        let t = mul_limbs(&rand_on_curve_g1(rng), &r_limbs()).into_affine();
        if !t.is_zero() {
            return t;
        }
    }
}

/// An order-3 point of G1's cofactor group: `[h / 3] [r] q`.
fn order3_g1(rng: &mut impl Rng) -> G1Affine {
    // h / 3 for the G1 cofactor h = 0x396c8c005555e1568c00aaab0000aaab
    const H3: [u64; 2] = [0x2eaae38e55558e39, 0x13242eaac71ca072];
    loop {
        let t = mul_limbs(&torsion_g1(rng), &H3).into_affine();
        if !t.is_zero() {
            assert!(mul_limbs(&t, &[3]).is_zero());
            return t;
        }
    }
}

fn xyzz_case<P: BlsCurve>(pts: &[Affine<P>]) {
    // madd and add_assign against ark over a chain that hits equal and opposite points
    let mut acc = Xyzz::<P::F>::ZERO;
    let mut want = Projective::<P>::zero();
    for p in pts {
        let [x, y] = P::raw_xy(p);
        acc.madd(x, y);
        want += p;
        assert_eq!(P::projective(&acc), want);
    }
    let mut acc2 = Xyzz::<P::F>::ZERO;
    let mut want2 = Projective::<P>::zero();
    for p in pts {
        let q = P::from_projective(&(Projective::<P>::from(*p) * P::ScalarField::from(3u64)));
        acc2.add_assign(&q);
        want2 += Projective::<P>::from(*p) * P::ScalarField::from(3u64);
        assert_eq!(P::projective(&acc2), want2);
        // self plus self and self minus self
        let mut d = acc2;
        d.add_assign(&acc2);
        assert_eq!(P::projective(&d), want2.double());
        let mut z = acc2;
        z.add_assign(&acc2.neg());
        assert!(P::projective(&z).is_zero());
    }
    assert_eq!(P::projective(&acc.dbl()), want.double());
}

#[test]
fn xyzz_matches_ark() {
    let mut rng = StdRng::seed_from_u64(1);
    xyzz_case(&rand_subgroup::<g1::Config>(64, &mut rng));
    xyzz_case(&rand_subgroup::<g2::Config>(32, &mut rng));
}

fn fill_case<P: BlsCurve>(pts: &[Affine<P>], n_buckets: usize, batch: usize, rng: &mut impl Rng) {
    let mut fill = BucketFill::<P>::new(n_buckets, batch);
    let mut want = vec![Projective::<P>::zero(); n_buckets];
    for p in pts {
        // skewed toward a few hot buckets, so conflicts and side buckets happen
        let b = if rng.gen_bool(0.3) {
            0
        } else {
            rng.gen_range(0..n_buckets)
        };
        fill.insert(b, P::raw_xy(p));
        want[b] += p;
    }
    let mut running = Projective::<P>::zero();
    let mut total = Projective::<P>::zero();
    for w in want.iter().rev() {
        running += w;
        total += running;
    }
    let got = fill.running_sum();
    for (b, w) in want.iter().enumerate() {
        let mut acc = Xyzz::ZERO;
        fill.add_bucket_to(b, &mut acc);
        assert_eq!(P::projective(&acc), *w, "bucket {b}");
    }
    assert_eq!(P::projective(&got), total);
}

#[test]
fn bucket_fill_matches_ark() {
    let mut rng = StdRng::seed_from_u64(2);
    let g1s = rand_subgroup::<g1::Config>(3000, &mut rng);
    // repeated points: the same base many times into one bucket
    let mut rep = vec![g1s[5]; 200];
    rep.extend(std::iter::repeat_n(-g1s[5], 150));
    rep.extend(&g1s[..500]);
    for (n, batch) in [(64, 16), (512, 128), (4096, 1024), (3, 1)] {
        fill_case(&g1s, n, batch, &mut rng);
        fill_case(&rep, n, batch, &mut rng);
    }
    let g2s = rand_subgroup::<g2::Config>(800, &mut rng);
    for (n, batch) in [(64, 16), (512, 128)] {
        fill_case(&g2s, n, batch, &mut rng);
    }
}

#[test]
fn endomorphisms_have_the_documented_eigenvalues() {
    let mut rng = StdRng::seed_from_u64(3);
    let lambda = Fr::from(GLV_LAMBDA);
    // lambda^2 + lambda + 1 = 0 mod r
    assert!((lambda.square() + lambda + Fr::from(1u64)).is_zero());
    for p in rand_subgroup::<g1::Config>(8, &mut rng) {
        if p.is_zero() {
            continue;
        }
        let e = glv_endo::<g1::Config>(g1::Config::raw_xy(&p));
        assert_eq!(g1::Config::affine(Some(e)), (p * lambda).into_affine());
    }
    for p in rand_subgroup::<g2::Config>(8, &mut rng) {
        if p.is_zero() {
            continue;
        }
        let e = glv_endo::<g2::Config>(g2::Config::raw_xy(&p));
        assert_eq!(g2::Config::affine(Some(e)), (p * lambda).into_affine());
        // psi is multiplication by x = -0xd201000000010000
        let x = -Fr::from(0xd201000000010000u64);
        let s = psi(g2::Config::raw_xy(&p));
        assert_eq!(g2::Config::affine(Some(s)), (p * x).into_affine());
    }
    // the cofactors are odd, so no finite point doubles to zero; both are coprime to r
    // (checked offline: h1 < r, h2 mod r != 0), which the subgroup test relies on
    for h in [
        <g1::Config as CurveConfig>::COFACTOR,
        <g2::Config as CurveConfig>::COFACTOR,
    ] {
        assert_eq!(h[0] & 1, 1);
    }
}

fn first_bad_g1(pts: &[G1Affine]) -> Result<(), SubgroupError> {
    for (i, p) in pts.iter().enumerate() {
        if !p.is_on_curve() {
            return Err(SubgroupError::NotOnCurve(i));
        }
    }
    match pts
        .iter()
        .position(|p| !p.is_in_correct_subgroup_assuming_on_curve())
    {
        Some(i) => Err(SubgroupError::NotInSubgroup(i)),
        None => Ok(()),
    }
}

#[test]
fn subgroup_check_g1_matches_ark() {
    let mut rng = StdRng::seed_from_u64(4);
    let good = rand_subgroup::<g1::Config>(20_000, &mut rng);
    let t3 = order3_g1(&mut rng);
    let cases: Vec<(&str, Vec<G1Affine>)> = vec![
        ("empty", vec![]),
        ("good", good.clone()),
        ("infinity", vec![G1Affine::identity(); 100]),
        ("good and infinity", {
            let mut v = good.clone();
            for i in (0..v.len()).step_by(3) {
                v[i] = G1Affine::identity();
            }
            v
        }),
        ("one random on curve", {
            let mut v = good.clone();
            v[12_345] = rand_on_curve_g1(&mut rng);
            v
        }),
        ("one pure torsion", {
            let mut v = good.clone();
            v[7] = torsion_g1(&mut rng);
            v
        }),
        ("one order-3 component", {
            let mut v = good.clone();
            v[19_999] = (v[19_999] + t3).into_affine();
            v
        }),
        ("order-3 components that cancel in pairs", {
            let mut v = good.clone();
            v[100] = (v[100] + t3).into_affine();
            v[200] = (v[200] - t3).into_affine();
            v[300] = (v[300] + t3).into_affine();
            v
        }),
        ("bare order-3 point", vec![t3]),
        ("off curve", {
            let mut v = good.clone();
            v[42] = G1Affine::new_unchecked(v[42].x, v[42].y + Fq::from(1u64));
            v
        }),
    ];
    for (name, pts) in cases {
        let want = first_bad_g1(&pts);
        for _ in 0..3 {
            let got = check_g1(&pts, &mut rng);
            assert_eq!(got, want, "{name}");
        }
        eprintln!("g1 {name}: {want:?}");
    }
}

#[test]
fn subgroup_check_g2_matches_ark() {
    let mut rng = StdRng::seed_from_u64(5);
    let good = rand_subgroup::<g2::Config>(3000, &mut rng);
    let bad = rand_on_curve_g2(&mut rng);
    assert!(!bad.is_in_correct_subgroup_assuming_on_curve());
    let torsion = mul_limbs(&bad, &r_limbs()).into_affine();
    let cases: Vec<(&str, Vec<G2Affine>)> = vec![
        ("good", good.clone()),
        ("one random on curve", {
            let mut v = good.clone();
            v[1234] = bad;
            v
        }),
        ("torsion that cancels in a pair", {
            let mut v = good.clone();
            v[10] = (v[10] + torsion).into_affine();
            v[20] = (v[20] - torsion).into_affine();
            v
        }),
    ];
    for (name, pts) in cases {
        let want = match pts
            .iter()
            .position(|p| !p.is_in_correct_subgroup_assuming_on_curve())
        {
            Some(i) => Err(SubgroupError::NotInSubgroup(i)),
            None => Ok(()),
        };
        assert_eq!(check_g2(&pts, &mut rng), want, "{name}");
    }
    let _ = (G1Projective::generator(), G2Projective::generator());
}

/// The batched check against ark's per-point check on 2^17 G1 points, both parallel.
/// `cargo test --release -p snarkrs-field --test bls12_381_point -- --ignored --nocapture`
#[test]
#[ignore]
fn subgroup_check_timing() {
    use rayon::prelude::*;
    let mut rng = StdRng::seed_from_u64(6);
    let g = G1Projective::generator();
    let base = (g * Fr::rand(&mut rng)).into_affine();
    let n = 1 << 17;
    let pts: Vec<G1Affine> = (0..n as u64)
        .into_par_iter()
        .map(|i| (base * Fr::from(i + 1)).into_affine())
        .collect();
    let t = std::time::Instant::now();
    assert!(pts
        .par_iter()
        .all(|p| p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve()));
    let ark = t.elapsed();
    let t = std::time::Instant::now();
    check_g1(&pts, &mut rng).unwrap();
    let ours = t.elapsed();
    eprintln!(
        "g1 {n} points: ark per point {ark:?} ({:.2} us/pt), batched {ours:?} ({:.3} us/pt)",
        ark.as_secs_f64() * 1e6 / n as f64,
        ours.as_secs_f64() * 1e6 / n as f64
    );
    let n2 = 1 << 14;
    let g2 = G2Projective::generator();
    let b2 = (g2 * Fr::rand(&mut rng)).into_affine();
    let pts2: Vec<G2Affine> = (0..n2 as u64)
        .into_par_iter()
        .map(|i| (b2 * Fr::from(i + 1)).into_affine())
        .collect();
    let t = std::time::Instant::now();
    assert!(pts2
        .par_iter()
        .all(|p| p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve()));
    let ark = t.elapsed();
    let t = std::time::Instant::now();
    check_g2(&pts2, &mut rng).unwrap();
    let ours = t.elapsed();
    eprintln!(
        "g2 {n2} points: ark per point {ark:?} ({:.2} us/pt), batched {ours:?} ({:.3} us/pt)",
        ark.as_secs_f64() * 1e6 / n2 as f64,
        ours.as_secs_f64() * 1e6 / n2 as f64
    );
}
