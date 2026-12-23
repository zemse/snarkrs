//! Which witnesses the Metal prover should group: a proof with B in G2 on the pool and
//! the other four MSMs on the GPU, one with that B in G2 grouped by witness value, and
//! one with the pool running A and B grouped and the GPU L and H, which is what
//! `backend::worth_grouping` and `backend::pool_pays` decide between.
//!
//! Each circuit is loaded three times, `G16_METAL_GROUP=0`, `=1` and `=2`, and proves its
//! own witness
//! and then synthetic ones of `SHARES` percent distinct values, all nonzero (default
//! 100,95,90,85,80,75,60), in `ROUNDS` interleaved rounds (default 9) of `REPS` proofs
//! (default 5): the median of the rounds' medians, ms. A synthetic witness does not
//! satisfy the circuit, and no proof here is verified: the stages do the same work.
//!
//! `cargo run --release -p snarkrs-metal --example group_shape -- bench/artifacts/js_8x8_d32 ...`

#[cfg(target_os = "macos")]
mod probe {
    use std::path::Path;
    use std::time::Instant;

    use snarkrs_field::{AffineRepr, Bn254, Field, Fr, One, Zero};
    use snarkrs_formats::wtns::Witness;
    use snarkrs_groth16::{PreparedCircuit, StageTimings};
    use snarkrs_metal::{MetalBackend, MetalCircuit};
    use snarkrs_msm::Groups;

    /// `n` nonzero scalars of which `share` percent are distinct values, the rest copies
    /// of those, as `snarkrs-groth16`'s `msm_shape` makes them.
    fn synthetic(n: usize, share: usize) -> Vec<Fr> {
        let k = Fr::from(0x9e37_79b9_7f4a_7c15u64).inverse().unwrap();
        let distinct = (n * share / 100).max(1);
        let mut x = k;
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            x = x * k + Fr::one();
            w.push(if i < distinct {
                x
            } else {
                w[(x.0 .0[0] % distinct as u64) as usize]
            });
        }
        w
    }

    fn env(var: &str, default: &str) -> String {
        std::env::var(var).unwrap_or_else(|_| default.to_string())
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    fn load(backend: &MetalBackend, dir: &Path, group: &str) -> MetalCircuit {
        // SAFETY: one thread, before any proof.
        unsafe { std::env::set_var("G16_METAL_GROUP", group) };
        backend.load(&dir.join("circuit.zkey")).unwrap()
    }

    fn times(circuits: &[MetalCircuit; 3], w: &[Fr], rounds: usize, reps: usize) -> [f64; 3] {
        let mut ms = [Vec::new(), Vec::new(), Vec::new()];
        for round in 0..=rounds {
            for k in [round % 3, (round + 1) % 3, (round + 2) % 3] {
                let proofs = (0..reps)
                    .map(|_| {
                        let start = Instant::now();
                        let mut t = StageTimings::default();
                        std::hint::black_box(circuits[k].h_and_msms(w, &mut t).unwrap());
                        start.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                // The first round warms all three.
                if round > 0 {
                    ms[k].push(median(proofs));
                }
            }
        }
        ms.map(median)
    }

    pub fn run() {
        let shares: Vec<usize> = env("SHARES", "100,95,90,85,80,75,60")
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect();
        let rounds: usize = env("ROUNDS", "9").parse().unwrap();
        let reps: usize = env("REPS", "5").parse().unwrap();
        let dirs: Vec<_> = std::env::args_os().skip(1).collect();
        assert!(!dirs.is_empty(), "pass one or more circuit directories");
        let backend = MetalBackend::new().unwrap();
        for dir in dirs {
            let dir = Path::new(&dir);
            let circuits = ["0", "1", "2"].map(|group| load(&backend, dir, group));
            let witness = Witness::<Bn254>::load(&dir.join("circuit.wtns")).unwrap().0;
            let pk = snarkrs_formats::ProvingKey::<snarkrs_field::Bn254>::load(
                &dir.join("circuit.zkey"),
            )
            .unwrap();
            println!(
                "{} (domain 2^{}, {} wires)",
                dir.file_name().unwrap().to_string_lossy(),
                circuits[0].domain_size().trailing_zeros(),
                witness.len()
            );
            let line = |label: String, w: &[Fr]| {
                let g = Groups::of(w, |_, _| true).unwrap();
                let live = w.iter().filter(|x| !x.is_zero() && !x.is_one()).count();
                let finite = |q: &[snarkrs_field::G1Affine]| {
                    w.iter()
                        .zip(q)
                        .filter(|(x, p)| !x.is_zero() && !x.is_one() && !p.is_zero())
                        .count()
                };
                let (a, b) = (g.live(&pk.a_query[..], 0), g.live(&pk.b_g1_query[..], 0));
                // `backend::pool_pays`' additions a domain entry.
                let adds = (a.0 + 20 * a.1 + 3 * (b.0 + 20 * b.1)) as f64
                    / circuits[0].domain_size() as f64;
                let [plain, g2, all] = times(&circuits, w, rounds, reps);
                println!(
                    "  {label}: {live} entries in {} groups, {} ones; A {} of {} in {}, B {} of \
                     {} in {}, {adds:.1} a domain entry   plain {plain:.2} ms, B in G2 grouped \
                     {g2:.2} ms, A and B grouped {all:.2} ms",
                    g.len(),
                    g.ones(),
                    a.0,
                    finite(&pk.a_query),
                    a.1,
                    b.0,
                    finite(&pk.b_g1_query),
                    b.1,
                );
            };
            line("its witness".to_string(), &witness);
            for &share in &shares {
                line(
                    format!("{share:>3}% distinct"),
                    &synthetic(witness.len(), share),
                );
            }
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    probe::run();
    #[cfg(not(target_os = "macos"))]
    panic!("this probe needs a Metal device");
}
