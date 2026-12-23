//! Throwaway probe: what would overlapping stages 0-4 with the witness MSMs buy?
//!
//! Of the five MSMs only stage 9 reads `H`; stages 5-8 read the witness, which exists
//! before `compute_h` starts. This measures three schedules on the CPU backend:
//!
//!   A  sequential, the shape `prove` has today: compute_h, then all five MSMs.
//!   B  join(compute_h, witness MSMs), then the H MSM alone.
//!   C  join(compute_h then H MSM, witness MSMs): the H MSM starts the moment H
//!      exists, and the witness MSMs fill whatever the pool has idle. This is the
//!      schedule a restructure would buy, so its delta against A is the ceiling.
//!
//! Outcome on the CPU backend at 2^17 (median): A 264.18 ms, B 268.21 ms, C 269.57 ms, so
//! overlap buys nothing there and `Backend::h_and_msms` defaults to the sequential shape.
//!
//! Rounds interleave A/B/C so thermal drift hits all three alike. Outputs are compared
//! across schedules each round: a probe that raced its way to a different proof would
//! be measuring a bug.
//!
//! `cargo run --release -p snarkrs-groth16 --example cpu_overlap_probe -- bench/artifacts/csp/sha256_128 ...`

use std::path::Path;
use std::time::Instant;

use snarkrs_field::{Bn254, Fr, G1Affine, G1Projective};
use snarkrs_formats::{wtns::Witness, ProvingKey};
use snarkrs_groth16::{cpu::CpuBackend, Backend, MsmOutputs, StageTimings};
use snarkrs_msm::{CpuMsm, MsmBackend};

const ROUNDS: usize = 9;

fn witness_msms(
    msm: &CpuMsm,
    pk: &snarkrs_formats::ProvingKey,
    l_query: &[G1Affine],
    witness: &[Fr],
) -> MsmOutputs<Bn254> {
    let l_scalars = &witness[pk.n_public + 1..];
    // Same nesting as the prover's, minus the H job.
    let ((a_g1, b_g2), (b_g1, l_g1)) = rayon::join(
        || {
            rayon::join(
                || msm.msm_g1(&pk.a_query, witness),
                || msm.msm_g2(&pk.b_g2_query, witness),
            )
        },
        || {
            rayon::join(
                || msm.msm_g1(&pk.b_g1_query, witness),
                || msm.msm_g1(l_query, l_scalars),
            )
        },
    );
    MsmOutputs {
        a_g1,
        b_g2,
        b_g1,
        l_g1,
        h_g1: G1Projective::default(),
    }
}

fn stats(label: &str, ms: &mut [f64]) {
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = ms[ms.len() / 2];
    println!(
        "  {label}: min {:.2} ms  median {median:.2} ms  max {:.2} ms",
        ms[0],
        ms[ms.len() - 1]
    );
}

fn run(dir: &Path) {
    let pk = ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap();
    let witness = Witness::<Bn254>::load(&dir.join("circuit.wtns")).unwrap().0;
    // The prepared circuit keeps these two in one buffer and its key without them.
    let (l_query, h_query) = (pk.l_query.clone(), pk.h_query.clone());
    let circuit = CpuBackend::<Bn254>::new().prepare(pk).unwrap();
    let pk = circuit.key();
    let msm = CpuMsm::new();
    println!(
        "{} (domain 2^{})",
        dir.file_name().unwrap().to_string_lossy(),
        pk.domain_size.trailing_zeros()
    );

    // Warm up: touch every page of the key once.
    let mut t = StageTimings::default();
    let h = circuit.compute_h(&witness, &mut t).unwrap();
    let _ = circuit.msms(&witness, &h, &mut t).unwrap();

    let mut ta = Vec::new();
    let mut tb = Vec::new();
    let mut tc = Vec::new();
    for _ in 0..ROUNDS {
        // A: today's schedule.
        let mut t = StageTimings::default();
        let start = Instant::now();
        let h = circuit.compute_h(&witness, &mut t).unwrap();
        let ma = circuit.msms(&witness, &h, &mut t).unwrap();
        ta.push(start.elapsed().as_secs_f64() * 1e3);

        // B: witness MSMs beside compute_h, H MSM after both.
        let start = Instant::now();
        let (h, mut mb) = rayon::join(
            || {
                let mut t = StageTimings::default();
                circuit.compute_h(&witness, &mut t).unwrap()
            },
            || witness_msms(&msm, pk, &l_query, &witness),
        );
        mb.h_g1 = msm.msm_g1(&h_query, h.to_host().unwrap());
        tb.push(start.elapsed().as_secs_f64() * 1e3);

        // C: the H MSM chained straight onto compute_h, witness MSMs alongside.
        let start = Instant::now();
        let (h_g1, mut mc) = rayon::join(
            || {
                let mut t = StageTimings::default();
                let h = circuit.compute_h(&witness, &mut t).unwrap();
                msm.msm_g1(&h_query, h.to_host().unwrap())
            },
            || witness_msms(&msm, pk, &l_query, &witness),
        );
        mc.h_g1 = h_g1;
        tc.push(start.elapsed().as_secs_f64() * 1e3);

        assert_eq!(ma, mb, "B");
        assert_eq!(ma, mc, "C");
    }
    stats("A sequential      ", &mut ta);
    stats("B join, then H    ", &mut tb);
    stats("C H chained on 0-4", &mut tc);
}

fn main() {
    let dirs: Vec<String> = std::env::args().skip(1).collect();
    assert!(!dirs.is_empty(), "pass artifact directories");
    for d in &dirs {
        run(Path::new(d));
    }
}
