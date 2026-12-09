//! The BLS12-381 MSM against arkworks' Pippenger split over the pool the way
//! `ArkCpuBackend` runs it, interleaved, on random bases and dense random scalars.
//! Prints per size the median, p25 and min of each, in ms.
//!
//! `cargo run --release -p snarkrs-msm --example bls12_381_msm -- [LOG_N...]`
//! (default 16 18), `REPS` rounds (default 7), `G2=1` for G2.

use std::time::Instant;

use ark_ec::short_weierstrass::{Affine, Projective};
use ark_ec::{CurveGroup, PrimeGroup, VariableBaseMSM};
use ark_ff::{UniformRand, Zero};
use ark_std::rand::{rngs::StdRng, SeedableRng};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::BlsCurve;
use snarkrs_field::bls12_381::{g1, g2, Fr};
use snarkrs_msm::bls12_381::{msm, Bases, MsmCurve};

fn ark<P: BlsCurve<ScalarField = Fr>>(bases: &[Affine<P>], scalars: &[Fr]) -> Projective<P> {
    let n = bases.len();
    let per = n.div_ceil(rayon::current_num_threads().max(1)).max(1 << 10);
    bases
        .par_chunks(per)
        .zip(scalars.par_chunks(per))
        .map(|(b, s)| Projective::<P>::msm_unchecked(b, s))
        .reduce(Projective::zero, |a, b| a + b)
}

fn stats(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[v.len() / 4], v[0])
}

fn run<P: MsmCurve<ScalarField = Fr>>(log: u32, reps: usize) {
    let n = 1usize << log;
    let mut rng = StdRng::seed_from_u64(log as u64);
    let g = Projective::<P>::generator();
    let seeds: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    let pts: Vec<Projective<P>> = seeds.par_iter().map(|s| g * s).collect();
    let bases = Projective::normalize_batch(&pts);
    let scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    let t = Instant::now();
    let prepared = Bases::new(&bases);
    let prep = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!(msm(&prepared, &scalars), ark(&bases, &scalars));
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for r in 0..reps {
        let one = |which: bool| {
            let t = Instant::now();
            if which {
                let _ = std::hint::black_box(msm(&prepared, &scalars));
            } else {
                let _ = std::hint::black_box(ark(&bases, &scalars));
            }
            t.elapsed().as_secs_f64() * 1e3
        };
        if r % 2 == 0 {
            a.push(one(false));
            b.push(one(true));
        } else {
            b.push(one(true));
            a.push(one(false));
        }
    }
    let (am, ap, an) = stats(a);
    let (bm, bp, bn) = stats(b);
    println!(
        "2^{log}: ark {am:.1} (p25 {ap:.1}, min {an:.1}) ms, bls {bm:.1} (p25 {bp:.1}, min {bn:.1}) ms, {:.2}x; bases prep {prep:.1} ms",
        am / bm
    );
}

fn main() {
    let reps = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let g2 = std::env::var("G2").is_ok_and(|v| v == "1");
    let logs: Vec<u32> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let logs = if logs.is_empty() { vec![16, 18] } else { logs };
    for log in logs {
        if g2 {
            run::<g2::Config>(log, reps);
        } else {
            run::<g1::Config>(log, reps);
        }
    }
}
