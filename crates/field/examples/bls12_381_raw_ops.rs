//! `bls12_381::raw` add, sub, mul and sqr next to arkworks' own, single thread, in two regimes:
//! `lat`, one dependent chain `x = op(x, v[i % 1024])` (`x = sqr(x)` for sqr), and `tput`,
//! eight interleaved chains.
//! Prints `field op mode ns_per_op`, the median of `REPS` (default 11).
//!
//! `cargo run --release -p snarkrs-field --example bls12_381_raw_ops`

use std::hint::black_box;
use std::time::Instant;

use ark_ff::UniformRand;
use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2, RawFr};
use snarkrs_field::bls12_381::{Fq, Fq2, Fr};

const TABLE: usize = 1024;
const CHAIN: usize = 1 << 20;

trait Ops: Copy {
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn sqr(self) -> Self;
}

macro_rules! raw_ops {
    ($t:ty) => {
        impl Ops for $t {
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                <$t>::add(self, o)
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                <$t>::sub(self, o)
            }
            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                <$t>::mul(self, o)
            }
            #[inline(always)]
            fn sqr(self) -> Self {
                <$t>::sqr(self)
            }
        }
    };
}
raw_ops!(RawFq);
raw_ops!(RawFr);
raw_ops!(RawFq2);

macro_rules! ark_ops {
    ($t:ty) => {
        impl Ops for $t {
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                self + o
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                self - o
            }
            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                self * o
            }
            #[inline(always)]
            fn sqr(self) -> Self {
                ark_ff::Field::square(&self)
            }
        }
    };
}
ark_ops!(Fq);
ark_ops!(Fr);
ark_ops!(Fq2);

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time<T: Ops>(name: &str, v: &[T], reps: usize) {
    type Op<T> = fn(T, T) -> T;
    let ops: [(&str, Op<T>); 4] = [
        ("add", T::add),
        ("sub", T::sub),
        ("mul", T::mul),
        ("sqr", |x, _| x.sqr()),
    ];
    for (op, f) in ops {
        let lat = median(
            (0..reps)
                .map(|_| {
                    let mut x = v[0];
                    let t = Instant::now();
                    for i in 0..CHAIN {
                        x = f(x, v[i % TABLE]);
                    }
                    black_box(x);
                    t.elapsed().as_secs_f64() * 1e9 / CHAIN as f64
                })
                .collect(),
        );
        let tput = median(
            (0..reps)
                .map(|_| {
                    let mut x: [T; 8] = core::array::from_fn(|k| v[k]);
                    let t = Instant::now();
                    for i in 0..CHAIN / 8 {
                        for (k, xk) in x.iter_mut().enumerate() {
                            *xk = f(*xk, v[(i + k) % TABLE]);
                        }
                    }
                    black_box(x);
                    t.elapsed().as_secs_f64() * 1e9 / CHAIN as f64
                })
                .collect(),
        );
        println!("{name} {op} lat {lat:.2}");
        println!("{name} {op} tput {tput:.2}");
    }
}

fn main() {
    let reps = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let mut rng = StdRng::seed_from_u64(1);
    let fq: Vec<Fq> = (0..TABLE).map(|_| Fq::rand(&mut rng)).collect();
    let fr: Vec<Fr> = (0..TABLE).map(|_| Fr::rand(&mut rng)).collect();
    let fq2: Vec<Fq2> = (0..TABLE).map(|_| Fq2::rand(&mut rng)).collect();
    time(
        "RawFq",
        &fq.iter().map(RawFq::from_fq).collect::<Vec<_>>(),
        reps,
    );
    time("ArkFq", &fq, reps);
    time(
        "RawFr",
        &fr.iter().map(RawFr::from_fr).collect::<Vec<_>>(),
        reps,
    );
    time("ArkFr", &fr, reps);
    time(
        "RawFq2",
        &fq2.iter().map(RawFq2::from_fq2).collect::<Vec<_>>(),
        reps,
    );
    time("ArkFq2", &fq2, reps);
}
