//! BLS12-381's `CosetNtt::intt_coset_ntt` on its own: one transform, and three at once as
//! the prover's stage 1 runs them, the transform `new` picks (IFMA where the CPU has it)
//! against the scalar one and BN254's `CpuNtt` on the same domain size, interleaved.
//! The two BLS outputs are compared before anything is timed.
//!
//! `cargo run --release -p snarkrs-ntt --example bls_coset_ntt -- [LOG_N ...]` (default
//! 18 19)
//!
//! Prints the median of `ROUNDS` (default 11) runs in ms, and `SETUP=1` the table build.

use std::time::Instant;

use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{Bn254, Domain};
use snarkrs_ntt::bls12_381::CosetNtt;
use snarkrs_ntt::CpuNtt;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn ms(s: Instant) -> f64 {
    s.elapsed().as_secs_f64() * 1e3
}

fn three<T: Clone + Send>(v: &[T], f: impl Fn(&mut [T]) + Sync) -> f64 {
    let (mut x, mut y, mut z) = (v.to_vec(), v.to_vec(), v.to_vec());
    let s = Instant::now();
    rayon::join(|| f(&mut x), || rayon::join(|| f(&mut y), || f(&mut z)));
    ms(s)
}

fn one<T: Clone>(v: &[T], f: impl Fn(&mut [T])) -> f64 {
    let mut x = v.to_vec();
    let s = Instant::now();
    f(&mut x);
    ms(s)
}

fn run(log: u32, rounds: usize) {
    let n = 1usize << log;
    let domain = Domain::<Bls12_381>::new(n).unwrap();
    let shift = domain.proving_coset_shift().unwrap();
    let s = Instant::now();
    let fast = CosetNtt::new(&domain, shift);
    let setup = ms(s);
    let slow = CosetNtt::scalar(&domain, shift, None);
    let input: Vec<Fr> = (0..n as u64)
        .map(|i| Fr::from(i * 7 + 3) * Fr::from(i ^ 0x9e3779b97f4a7c15))
        .collect();
    let (mut a, mut b) = (input.clone(), input.clone());
    fast.intt_coset_ntt(&mut a);
    slow.intt_coset_ntt(&mut b);
    assert!(a == b, "the two transforms disagree at 2^{log}");

    let bn_domain = Domain::<Bn254>::new(n).unwrap();
    let bn_shift = bn_domain.proving_coset_shift().unwrap();
    let bn = CpuNtt::new();
    bn.prepare_intt_coset_ntt(&bn_domain, bn_shift);
    let bn_in: Vec<snarkrs_field::Fr> = (0..n as u64)
        .map(|i| snarkrs_field::Fr::from(i * 7 + 3))
        .collect();

    let names = [
        "bls x1",
        "bls x3",
        "bls scalar x1",
        "bls scalar x3",
        "bn254 x1",
        "bn254 x3",
    ];
    let mut t = vec![Vec::new(); names.len()];
    for r in 0..=rounds {
        for i in 0..names.len() {
            let j = (r + i) % names.len();
            let e = match j {
                0 => one(&input, |v| fast.intt_coset_ntt(v)),
                1 => three(&input, |v| fast.intt_coset_ntt(v)),
                2 => one(&input, |v| slow.intt_coset_ntt(v)),
                3 => three(&input, |v| slow.intt_coset_ntt(v)),
                4 => one(&bn_in, |v| bn.intt_coset_ntt(&bn_domain, v, bn_shift)),
                _ => three(&bn_in, |v| bn.intt_coset_ntt(&bn_domain, v, bn_shift)),
            };
            if r > 0 {
                t[j].push(e);
            }
        }
    }
    println!(
        "intt_coset_ntt 2^{log}, {rounds} rounds, threads {}, bls IFMA {}, bn254 IFMA {}",
        rayon::current_num_threads(),
        fast.uses_ifma(),
        bn.uses_ifma()
    );
    if std::env::var_os("SETUP").is_some() {
        println!("  {:<14} {setup:8.2} ms", "bls setup");
    }
    for (name, v) in names.iter().zip(t.iter_mut()) {
        println!("  {name:<14} {:8.2} ms", median(v));
    }
}

fn main() {
    let rounds = std::env::var("ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let logs: Vec<u32> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("LOG_N"))
        .collect();
    for log in if logs.is_empty() { vec![18, 19] } else { logs } {
        run(log, rounds);
    }
}
