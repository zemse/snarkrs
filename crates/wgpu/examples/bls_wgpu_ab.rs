//! Interleaved warm A/B: the BLS12-381 wgpu prover against `CpuBackend<Bls12_381>` on one BLS
//! artifact, and BN254's wgpu prover on the BN254 artifact of the same name, for the
//! BLS/BN254 ratio.
//!
//! `cargo run --release -p snarkrs-wgpu --example bls_wgpu_ab -- js_16x16_d32`
//! Env: `ROUNDS` (default 6), `REPS` per round (3), `CPU=0` / `BN=0` to skip a row, `CW=1`
//! for the wgpu prover under constant work.
//! Prints per row the median of means, p25 and min of the warm `h_and_msms` + assembly.

use snarkrs_field::bls12_381::Bls12_381;
use std::path::Path;
use std::time::Instant;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{prove, Backend, StageTimings};
use snarkrs_wgpu::bls12_381::BlsWgpuProver;

fn env(name: &str, d: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn stats(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    let p = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    format!(
        "median {:.1}  p25 {:.1}  min {:.1} ms",
        p(0.5),
        p(0.25),
        v[0]
    )
}

fn main() {
    let name = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "js_16x16_d32".into());
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench");
    let bls = root.join("artifacts-bls12381").join(&name);
    let bn = root.join("artifacts").join(&name);
    let (rounds, reps) = (env("ROUNDS", 6), env("REPS", 3));

    let load_bls = || {
        (
            snarkrs_formats::ProvingKey::<snarkrs_field::bls12_381::Bls12_381>::load_unchecked(
                &bls.join("circuit.zkey"),
            )
            .unwrap(),
            snarkrs_formats::wtns::Witness::<snarkrs_field::bls12_381::Bls12_381>::load(
                &bls.join("circuit.wtns"),
            )
            .unwrap()
            .0,
        )
    };
    let (pk, w) = load_bls();
    let t = Instant::now();
    let gpu = match env("CW", 0) {
        1 => BlsWgpuProver::constant_work(),
        _ => BlsWgpuProver::new(),
    }
    .unwrap();
    let wg = gpu.prepare(pk).unwrap();
    eprintln!(
        "bls-wgpu prepared in {:.0} ms (B in G2 on the {})",
        t.elapsed().as_secs_f64() * 1e3,
        if gpu.g2_on_device() { "device" } else { "CPU" }
    );
    let cpu = (env("CPU", 1) == 1).then(|| {
        CpuBackend::<Bls12_381>::new()
            .prepare(load_bls().0)
            .unwrap()
    });
    let bn254 = (env("BN", 1) == 1 && bn.join("circuit.zkey").is_file()).then(|| {
        let pk = snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load_unchecked(
            &bn.join("circuit.zkey"),
        )
        .unwrap();
        let w =
            snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&bn.join("circuit.wtns"))
                .unwrap()
                .0;
        let p = snarkrs_wgpu::WgpuProver::new().unwrap();
        (p.prepare(pk).unwrap(), w)
    });

    let mut rng = StdRng::seed_from_u64(1);
    let mut rows: [Vec<f64>; 3] = Default::default();
    let mut split = (0u64, 0u64, 0u32);
    for round in 0..rounds {
        for which in 0..3 {
            let which = (which + round) % 3;
            for _ in 0..reps {
                let mut t = StageTimings::default();
                let s = Instant::now();
                match which {
                    0 => {
                        prove::prove_unchecked(wg.as_ref(), &w, &mut rng, &mut t).unwrap();
                        split.0 += t.ntt_us;
                        split.1 += t.msm_us;
                        split.2 += 1;
                    }
                    1 => match &cpu {
                        Some(c) => drop(prove::prove_unchecked(c.as_ref(), &w, &mut rng, &mut t)),
                        None => continue,
                    },
                    _ => match &bn254 {
                        Some((c, w)) => {
                            drop(prove::prove_unchecked(c.as_ref(), w, &mut rng, &mut t))
                        }
                        None => continue,
                    },
                }
                if round > 0 {
                    rows[which].push(s.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
    }
    println!("{name}: rounds {rounds} x reps {reps}, first round dropped");
    for (label, v) in ["bls-wgpu", "bls-cpu", "bn254-wgpu"].iter().zip(rows) {
        if !v.is_empty() {
            println!("  {label:11} {}", stats(v));
        }
    }
    println!(
        "  bls-wgpu mean stages 0-4 {:.1} ms, 5-9 {:.1} ms",
        split.0 as f64 / split.2 as f64 / 1e3,
        split.1 as f64 / split.2 as f64 / 1e3
    );
}
