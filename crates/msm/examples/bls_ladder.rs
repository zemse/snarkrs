//! Times `batch::mul_sums_in`, the batched affine ladder of the BLS12-381 ceremony
//! commands, on its own: batches of single ladders (key scale, the radix-2 passes) and of
//! the radix-4 pass's three sums a butterfly (one, two and two terms), one thread and the
//! whole pool, and `batch::mul_batch_secret_in`, the constant-time ladders of a
//! contribution, the same way.
//!
//! `bls_ladder [BATCH] [REPS] [g1|r4|g2|s1|s2]`, 1024 and 7 by default and all five; prints wall us a sum, one batch on
//! one thread and a batch a thread over the pool. `G16_BLS_LADDER_IFMA=0` times the scalar
//! ladder on a CPU that has the IFMA one.

use std::time::Instant;

use ark_ec::short_weierstrass::Projective;
use ark_ec::{CurveGroup, PrimeGroup};
use ark_ff::UniformRand;
use ark_std::rand::{rngs::StdRng, SeedableRng};
use rayon::prelude::*;
use snarkrs_field::bls12_381::{g1, g2, Fr};
use snarkrs_msm::bls12_381::batch::{self, BatchCurve, BatchState, Pt};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn run<P: BatchCurve>(name: &str, batch: usize, reps: usize, radix4: bool, secret: bool) {
    let mut rng = StdRng::seed_from_u64(5);
    let g = Projective::<P>::generator() * Fr::rand(&mut rng);
    // Three sums a butterfly: A of one term, B and C of two, as `[v^2] x1`, `[v] x2 + [v^3]
    // x3` and `[v i] x2 - [v^3 i] x3`.
    let terms = if radix4 { batch / 3 * 5 } else { batch };
    let proj: Vec<Projective<P>> = (0..terms).map(|i| g * Fr::from(i as u64 + 2)).collect();
    let mut pts: Vec<Pt<P::F>> = Projective::<P>::normalize_batch(&proj)
        .iter()
        .map(|p| Some(P::raw_xy(p)))
        .collect();
    if radix4 {
        // B and C are over the same two points.
        for b in pts.as_chunks_mut::<5>().0 {
            (b[3], b[4]) = (b[1], b[2]);
        }
    }
    let ks: Vec<Fr> = (0..terms).map(|_| Fr::rand(&mut rng)).collect();
    let mut ends = Vec::new();
    let mut e = 0;
    while e < terms {
        e += if radix4 && ends.len() % 3 != 0 { 2 } else { 1 };
        ends.push(e);
    }
    let sums = ends.len();
    let threads = rayon::current_num_threads();
    let run = |st: &mut BatchState<P::F>| {
        let mut out = vec![None; sums];
        if secret {
            batch::mul_batch_secret_in::<P>(st, &pts, &ks, &mut out);
        } else {
            batch::mul_sums_in::<P>(st, &pts, &ks, &ends, &mut out);
        }
        out
    };
    let one = |st: &mut BatchState<P::F>| {
        std::hint::black_box(run(st));
    };
    let mut st = BatchState::default();
    // The warm-up's sums against ark's: term `t` is over `proj[t]`, B's and C's two over A's
    // neighbours.
    let out = run(&mut st);
    let mut start = 0;
    for (j, &end) in ends.iter().enumerate() {
        if j % (sums / 16).max(1) == 0 || j + 1 == sums {
            let want: Projective<P> = (start..end)
                .map(|t| proj[if radix4 && t % 5 >= 3 { t - 2 } else { t }] * ks[t])
                .sum();
            assert!(
                out[j] == Some(P::raw_xy(&want.into_affine())),
                "{name}: sum {j} differs from ark's"
            );
        }
        start = end;
    }
    let single = median(
        (0..reps)
            .map(|_| {
                let t = Instant::now();
                one(&mut st);
                t.elapsed().as_secs_f64()
            })
            .collect(),
    );
    let rounds = 4;
    let all = median(
        (0..reps + 1)
            .map(|_| {
                let t = Instant::now();
                (0..threads * rounds)
                    .into_par_iter()
                    .for_each_init(BatchState::default, |st, _| one(st));
                t.elapsed().as_secs_f64()
            })
            .skip(1)
            .collect(),
    );
    println!(
        "{name:<28} {sums:>5} sums {terms:>5} terms: 1 thread {:>7.2} us a sum, {threads} threads {:>6.2} us a sum wall",
        single * 1e6 / sums as f64,
        all * 1e6 / (sums * threads * rounds) as f64,
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let batch: usize = args.next().map_or(1024, |a| a.parse().expect("BATCH"));
    let reps: usize = args.next().map_or(7, |a| a.parse().expect("REPS"));
    let which = args.next();
    let on = |w: &str| which.as_deref().is_none_or(|x| x == w);
    if on("g1") {
        run::<g1::Config>("G1 single ladders", batch, reps, false, false);
    }
    if on("r4") {
        run::<g1::Config>(
            "G1 radix-4 sums (1, 2, 2)",
            batch * 3 / 2,
            reps,
            true,
            false,
        );
    }
    if on("g2") {
        run::<g2::Config>("G2 single ladders", batch, reps, false, false);
    }
    if on("s1") {
        run::<g1::Config>("G1 secret ladders", batch, reps, false, true);
    }
    if on("s2") {
        run::<g2::Config>("G2 secret ladders", batch, reps, false, true);
    }
}
