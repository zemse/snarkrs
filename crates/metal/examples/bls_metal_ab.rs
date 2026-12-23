//! Warm proofs of BLS12-381 artifacts on `BlsMetalBackend` and `CpuBackend<Bls12_381>`, and of the
//! BN254 artifact of the same name on BN254's `MetalBackend`, interleaved: `ROUNDS` rounds
//! (default 6), each proving `REPS` times (default 3) per backend in a rotating order. Per
//! backend: the median of the round medians, p25 of all proofs, and the min, in ms.
//!
//! `cargo run --release -p snarkrs-metal --example bls_metal_ab -- [NAME...]`
//! (default js_2x2_d16 js_8x8_d32 js_16x16_d32). `CPU=0` skips the BLS CPU backend, `BN=0`
//! BN254 Metal, and `CW=1` adds both curves' Metal `constant_work` as `bls-metal-cw` and
//! `bn254-metal-cw`. Fixed blinders: timing only, the proofs are not checked.

#[cfg(target_os = "macos")]
mod ab {
    use std::path::Path;
    use std::time::Instant;

    use snarkrs_field::bls12_381::Bls12_381;
    use snarkrs_groth16::cpu::CpuBackend;
    use snarkrs_groth16::{prove, Backend, PreparedCircuit, StageTimings};
    use snarkrs_metal::bls12_381::BlsMetalBackend;
    use snarkrs_metal::MetalBackend;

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

    pub fn main() {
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
        let metal = BlsMetalBackend::new().unwrap();
        let bn_metal = with_bn.then(|| MetalBackend::new().unwrap());
        let metal_cw = with_cw.then(|| BlsMetalBackend::constant_work().unwrap());
        let bn_metal_cw = (with_bn && with_cw).then(|| MetalBackend::constant_work().unwrap());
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
            let gpu = metal.prepare(pk()).unwrap();
            let prep = start.elapsed().as_secs_f64() * 1e3;
            let mut backends: Vec<(&str, Circuit)> =
                vec![("bls-metal", Circuit::Bls(gpu, w.clone()))];
            if let Some(m) = &metal_cw {
                let cw = m.prepare(pk()).unwrap();
                backends.push(("bls-metal-cw", Circuit::Bls(cw, w.clone())));
            }
            if with_cpu {
                let cpu = CpuBackend::<Bls12_381>::new().prepare(pk()).unwrap();
                backends.push(("bls-cpu", Circuit::Bls(cpu, w.clone())));
            }
            let bn = root.join("artifacts").join(&name);
            if let Some(m) = bn_metal
                .as_ref()
                .filter(|_| bn.join("circuit.zkey").is_file())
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
                if let Some(m) = &bn_metal_cw {
                    let pk = snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load_unchecked(
                        &bn.join("circuit.zkey"),
                    )
                    .unwrap();
                    backends.push((
                        "bn254-metal-cw",
                        Circuit::Bn(m.prepare(pk).unwrap(), w.clone()),
                    ));
                }
                backends.push(("bn254-metal", Circuit::Bn(m.prepare(pk).unwrap(), w)));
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
            println!("{name} (bls-metal prepare {prep:.0} ms, {rounds} rounds x {reps}):");
            let mut mom = vec![0.0; k];
            for b in 0..k {
                mom[b] = median(&mut round_medians[b]);
                let v = &mut all[b];
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!(
                    "  {:<14} mom {:8.1}  p25 {:8.1}  min {:8.1}",
                    backends[b].0,
                    mom[b],
                    v[v.len() / 4],
                    v[0]
                );
            }
            for b in 1..k {
                println!("  {} / bls-metal = {:.2}", backends[b].0, mom[b] / mom[0]);
            }
            println!(
                "  bls-metal last split: host {} gpu+g2 {} assemble {} us",
                last.gather_us, last.msm_us, last.assemble_us
            );
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    ab::main();
    #[cfg(not(target_os = "macos"))]
    panic!("the Metal backends are only built on macOS");
}
