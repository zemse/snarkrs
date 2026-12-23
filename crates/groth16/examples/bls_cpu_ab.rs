//! Warm proofs of BLS12-381 artifacts on `ArkCpuBackend` and `CpuBackend<Bls12_381>`, and of the
//! BN254 artifact of the same name on the tuned BN254 `CpuBackend`, interleaved: `ROUNDS`
//! rounds (default 6), each proving `REPS` times (default 3) per backend in a rotating
//! order. Per backend: the median of the round medians, p25 of all proofs, and the min,
//! in ms, plus the stage split of the last BLS proof.
//!
//! `cargo run --release -p snarkrs-groth16 --example bls_cpu_ab -- [NAME...]`
//! (default js_2x2_d16 js_8x8_d32 js_16x16_d32). `ARK=0` skips the arkworks backend, `BN=0`
//! the BN254 one, and `CW=1` adds `CpuBackend::<Bls12_381>::constant_work` as `bls-cpu-cw`.

use snarkrs_field::Bn254;
use std::path::Path;
use std::time::Instant;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_groth16::ark_cpu::ArkCpuBackend;
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{prove, Backend, PreparedCircuit, StageTimings};

enum Circuit {
    Bls(
        Box<dyn PreparedCircuit<Bls12_381>>,
        Vec<snarkrs_field::bls12_381::Fr>,
    ),
    Bn(Box<dyn PreparedCircuit>, Vec<snarkrs_field::Fr>),
}

impl Circuit {
    fn prove(&self, rng: &mut StdRng, t: &mut StageTimings) -> f64 {
        let start = Instant::now();
        match self {
            Circuit::Bls(c, w) => {
                prove::prove_unchecked(c.as_ref(), w, rng, t).unwrap();
            }
            Circuit::Bn(c, w) => {
                prove::prove_unchecked(c.as_ref(), w, rng, t).unwrap();
            }
        }
        start.elapsed().as_secs_f64() * 1e3
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let rounds: usize = std::env::var("ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let with_ark = std::env::var("ARK").map_or(true, |v| v != "0");
    let with_bn = std::env::var("BN").map_or(true, |v| v != "0");
    let with_cw = std::env::var("CW").is_ok_and(|v| v == "1");
    let names: Vec<String> = std::env::args().skip(1).collect();
    let names = if names.is_empty() {
        vec![
            "js_2x2_d16".into(),
            "js_8x8_d32".into(),
            "js_16x16_d32".into(),
        ]
    } else {
        names
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench");
    for name in names {
        let dir = root.join("artifacts-bls12381").join(&name);
        let pk = || {
            snarkrs_formats::ProvingKey::<snarkrs_field::bls12_381::Bls12_381>::load_unchecked(
                &dir.join("circuit.zkey"),
            )
            .unwrap()
        };
        let w = snarkrs_formats::wtns::Witness::<snarkrs_field::bls12_381::Bls12_381>::load(
            &dir.join("circuit.wtns"),
        )
        .unwrap()
        .to_vec();
        let start = Instant::now();
        let bls = CpuBackend::<Bls12_381>::new().prepare(pk()).unwrap();
        let prep = start.elapsed().as_secs_f64() * 1e3;
        let mut backends: Vec<(&str, Circuit)> = vec![("bls-cpu", Circuit::Bls(bls, w.clone()))];
        if with_cw {
            let cw = CpuBackend::<Bls12_381>::constant_work()
                .prepare(pk())
                .unwrap();
            backends.push(("bls-cpu-cw", Circuit::Bls(cw, w.clone())));
        }
        if with_ark {
            let ark = ArkCpuBackend::<Bls12_381>::new().prepare(pk()).unwrap();
            backends.push(("ark-cpu", Circuit::Bls(ark, w.clone())));
        }
        let bn = root.join("artifacts").join(&name);
        if with_bn && bn.join("circuit.zkey").is_file() {
            let pk = snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load_unchecked(
                &bn.join("circuit.zkey"),
            )
            .unwrap();
            let w = snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(
                &bn.join("circuit.wtns"),
            )
            .unwrap()
            .to_vec();
            backends.push((
                "bn254-cpu",
                Circuit::Bn(CpuBackend::<Bn254>::new().prepare(pk).unwrap(), w),
            ));
        }
        let mut rng = StdRng::seed_from_u64(1);
        let mut t = StageTimings::default();
        // one warm-up each
        for (_, c) in &backends {
            c.prove(&mut rng, &mut t);
        }
        let k = backends.len();
        let mut round_medians = vec![Vec::new(); k];
        let mut all = vec![Vec::new(); k];
        let mut last = StageTimings::default();
        for r in 0..rounds {
            for j in 0..k {
                let b = (r + j) % k;
                let mut times = Vec::new();
                for _ in 0..reps {
                    let mut t = StageTimings::default();
                    times.push(backends[b].1.prove(&mut rng, &mut t));
                    if b == 0 {
                        last = t;
                    }
                }
                all[b].extend_from_slice(&times);
                round_medians[b].push(median(&mut times));
            }
        }
        println!("{name} (bls-cpu prepare {prep:.0} ms, {rounds} rounds x {reps}):");
        let mut mom = vec![0.0; k];
        for b in 0..k {
            mom[b] = median(&mut round_medians[b]);
            let v = &mut all[b];
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "  {:<10} mom {:8.1}  p25 {:8.1}  min {:8.1}",
                backends[b].0,
                mom[b],
                v[v.len() / 4],
                v[0]
            );
        }
        for b in 1..k {
            println!("  {} / bls-cpu = {:.2}", backends[b].0, mom[b] / mom[0]);
        }
        println!(
            "  bls-cpu last split: gather {} ntt {} pointwise {} msm {} assemble {} us",
            last.gather_us, last.ntt_us, last.pointwise_us, last.msm_us, last.assemble_us
        );
    }
}
