//! Warm proofs of BLS12-381 artifacts on `BlsCudaBackend` and `CpuBackend<Bls12_381>`, and of the
//! BN254 artifact of the same name on BN254's `CudaBackend`, interleaved: `ROUNDS` rounds
//! (default 6), each proving `REPS` times (default 3) per backend in a rotating order. Per
//! backend: the median of the round medians, p25 of all proofs, and the min, in ms.
//!
//! `cargo run --release -p snarkrs-cuda --features cuda --example bls_cuda_ab -- [NAME...]`
//! (default js_2x2_d16 js_8x8_d32 js_16x16_d32). `CPU=0` skips the BLS CPU backend, `BN=0`
//! BN254 CUDA, `CW=1` adds `BlsCudaBackend::constant_work` as `bls-cuda-cw`, and
//! `WITNESS=zeros|ones|bits|value|dense` proves the BLS backends on that witness pattern
//! instead of the artifact's (wire 0 kept at one; BN254 keeps its own). The BLS artifacts are
//! read from `G16_BLS_ARTIFACTS` and the BN254 ones from `G16_ARTIFACTS` (defaults: the
//! checkout's `bench/`). Fixed blinders: timing only, the proofs are not checked.

use std::path::Path;
use std::time::Instant;

use ark_std::UniformRand;
use snarkrs_cuda::bls12_381::BlsCudaBackend;
use snarkrs_cuda::CudaBackend;
use snarkrs_field::bls12_381::Bls12_381;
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
    fn prove(&self, t: &mut StageTimings) -> f64 {
        let start = Instant::now();
        match self {
            Circuit::Bls(c, w) => {
                let (r, s) = (7u64.into(), 11u64.into());
                prove::prove_with_blinders(c.as_ref(), w, r, s, t).unwrap();
            }
            Circuit::Bn(c, w) => {
                let (r, s) = (7u64.into(), 11u64.into());
                prove::prove_with_blinders(c.as_ref(), w, r, s, t).unwrap();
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
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (rounds, reps) = (env("ROUNDS", 6), env("REPS", 3));
    let with_cpu = std::env::var("CPU").map_or(true, |v| v != "0");
    let with_bn = std::env::var("BN").map_or(true, |v| v != "0");
    let with_cw = std::env::var("CW").is_ok_and(|v| v == "1");
    let pattern = std::env::var("WITNESS").ok().filter(|v| !v.is_empty());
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
    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench");
    let dir_of = |var: &str, sub: &str| {
        std::env::var_os(var).map_or_else(|| bench.join(sub), std::path::PathBuf::from)
    };
    let (bls_root, bn_root) = (
        dir_of("G16_BLS_ARTIFACTS", "artifacts-bls12381"),
        dir_of("G16_ARTIFACTS", "artifacts"),
    );
    let cuda = BlsCudaBackend::new().unwrap();
    let cw = with_cw.then(|| BlsCudaBackend::constant_work().unwrap());
    let bn_cuda = with_bn.then(|| CudaBackend::new().unwrap());
    for name in names {
        let dir = bls_root.join(&name);
        let pk = || {
            snarkrs_formats::ProvingKey::<snarkrs_field::bls12_381::Bls12_381>::load_unchecked(
                &dir.join("circuit.zkey"),
            )
            .unwrap()
        };
        let mut w = snarkrs_formats::wtns::Witness::<snarkrs_field::bls12_381::Bls12_381>::load(
            &dir.join("circuit.wtns"),
        )
        .unwrap()
        .to_vec();
        if let Some(p) = &pattern {
            use snarkrs_field::bls12_381::Fr;
            let mut rng = ark_std::test_rng();
            let v = Fr::rand(&mut rng);
            for (i, x) in w.iter_mut().enumerate().skip(1) {
                *x = match p.as_str() {
                    "zeros" => Fr::from(0u64),
                    "ones" => Fr::from(1u64),
                    "bits" => Fr::from((i % 2) as u64),
                    "value" => v,
                    "dense" => Fr::rand(&mut rng),
                    other => panic!("WITNESS={other}: expected zeros, ones, bits, value or dense"),
                };
            }
        }
        let start = Instant::now();
        let gpu = cuda.prepare(pk()).unwrap();
        let prep = start.elapsed().as_secs_f64() * 1e3;
        let mut backends: Vec<(&str, Circuit)> = vec![("bls-cuda", Circuit::Bls(gpu, w.clone()))];
        if let Some(cw) = &cw {
            let c = cw.prepare(pk()).unwrap();
            backends.push(("bls-cuda-cw", Circuit::Bls(c, w.clone())));
        }
        if with_cpu {
            let cpu = CpuBackend::<Bls12_381>::new().prepare(pk()).unwrap();
            backends.push(("bls-cpu", Circuit::Bls(cpu, w.clone())));
        }
        let bn = bn_root.join(&name);
        if let Some(m) = bn_cuda
            .as_ref()
            .filter(|_| bn.join("circuit.zkey").is_file() && pattern.is_none())
        {
            let pk = snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load_unchecked(
                &bn.join("circuit.zkey"),
            )
            .unwrap();
            let w = snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(
                &bn.join("circuit.wtns"),
            )
            .unwrap()
            .to_vec();
            backends.push(("bn254-cuda", Circuit::Bn(m.prepare(pk).unwrap(), w)));
        }
        let mut t = StageTimings::default();
        for (_, c) in &backends {
            c.prove(&mut t);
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
                    times.push(backends[b].1.prove(&mut t));
                    if b == 0 {
                        last = t;
                    }
                }
                all[b].extend_from_slice(&times);
                round_medians[b].push(median(&mut times));
            }
        }
        let on = pattern.as_deref().unwrap_or("its witness");
        println!("{name} on {on} (bls-cuda prepare {prep:.0} ms, {rounds} rounds x {reps}):");
        let mut mom = vec![0.0; k];
        for b in 0..k {
            mom[b] = median(&mut round_medians[b]);
            let v = &mut all[b];
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "  {:<12} mom {:8.1}  p25 {:8.1}  min {:8.1}",
                backends[b].0,
                mom[b],
                v[v.len() / 4],
                v[0]
            );
        }
        for b in 1..k {
            println!("  {} / bls-cuda = {:.2}", backends[b].0, mom[b] / mom[0]);
        }
        println!(
            "  bls-cuda last split: host {} gpu+g2 {} assemble {} us",
            last.gather_us, last.msm_us, last.assemble_us
        );
    }
}
