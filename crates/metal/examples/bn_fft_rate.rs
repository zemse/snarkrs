//! BN254's group FFT kernels timed a block at a time: `BLOCKS` transforms of `2^LOG`
//! points of group `G` side by side, under each `BUDGET` of ladders a command buffer.
//!
//! `cargo run --release -p snarkrs-metal --example bn_fft_rate -- G LOG [BLOCKS] [BUDGET ...]`
//!
//! A line a budget: the best wall of three calls and microseconds a ladder. Under
//! `G16_METAL_CB_TIMES=1` each buffer's GPU time is printed too.

#[cfg(target_os = "macos")]
mod imp {
    use std::time::Instant;

    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use rayon::prelude::*;
    use snarkrs_field::raw::{RawFq, RawFq2};
    use snarkrs_field::{
        AffineRepr, CurveGroup, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
    };
    use snarkrs_metal::fft::FftKernels;
    use snarkrs_msm::xyzz::Xyzz;

    pub fn main() {
        let arg = |i: usize| {
            std::env::args()
                .nth(i)
                .and_then(|a| a.parse::<usize>().ok())
        };
        let g = arg(1).unwrap_or(1);
        let log = arg(2).unwrap_or(16);
        let blocks = arg(3).unwrap_or(1);
        let budgets: Vec<usize> = std::env::args()
            .skip(4)
            .filter_map(|a| a.parse().ok())
            .collect();
        let n = 1usize << log;
        let mut rng = StdRng::seed_from_u64(7);
        // The powers of a tau, as a section's points are, so no butterfly meets the
        // identity.
        let tau = Fr::rand(&mut rng);
        let mut t = Fr::from(1u64);
        let powers: Vec<Fr> = (0..n)
            .map(|_| {
                let p = t;
                t *= tau;
                p
            })
            .collect();
        let g1: Vec<G1Affine> = G1Projective::normalize_batch(
            &powers
                .par_iter()
                .map(|k| G1Affine::generator() * k)
                .collect::<Vec<_>>(),
        );
        let g2: Vec<G2Affine> = if g == 1 {
            vec![G2Affine::generator(); n]
        } else {
            G2Projective::normalize_batch(
                &powers
                    .par_iter()
                    .map(|k| G2Affine::generator() * k)
                    .collect::<Vec<_>>(),
            )
        };
        let p1: Vec<Xyzz<RawFq>> = g1
            .iter()
            .map(|p| Xyzz {
                x: RawFq::from_fq(&p.x),
                y: RawFq::from_fq(&p.y),
                zz: RawFq::ONE,
                zzz: RawFq::ONE,
            })
            .collect();
        let p2: Vec<Xyzz<RawFq2>> = g2
            .iter()
            .map(|p| Xyzz {
                x: RawFq2::from_fq2(&p.x),
                y: RawFq2::from_fq2(&p.y),
                zz: RawFq2::ONE,
                zzz: RawFq2::ONE,
            })
            .collect();
        // A block of `2^log` is `log - 1` passes of `n/2` ladders less the `j == 0`
        // ones, and a fused one of `n`.
        let ladders = blocks * (n * (log + 1) / 2 - (n - 2));
        let budgets = if budgets.is_empty() {
            vec![usize::MAX]
        } else {
            budgets
        };
        for budget in budgets {
            let mut k = FftKernels::new().expect("kernels");
            if budget != usize::MAX {
                k = k.with_budget(budget);
            }
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut a1: Vec<Vec<Xyzz<RawFq>>> = (0..blocks).map(|_| p1.clone()).collect();
                let mut a2: Vec<Vec<Xyzz<RawFq2>>> = (0..blocks).map(|_| p2.clone()).collect();
                let t = Instant::now();
                if g == 1 {
                    let mut refs: Vec<&mut [Xyzz<RawFq>]> =
                        a1.iter_mut().map(|a| a.as_mut_slice()).collect();
                    k.ifft_g1_many(&mut refs).expect("g1");
                } else {
                    let mut refs: Vec<&mut [Xyzz<RawFq2>]> =
                        a2.iter_mut().map(|a| a.as_mut_slice()).collect();
                    k.ifft_g2_many(&mut refs).expect("g2");
                }
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!(
                "g{g} {blocks} x 2^{log} budget {budget}: {:.1} ms, {:.3} us a ladder",
                best * 1e3,
                best * 1e6 / ladders as f64
            );
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    imp::main();
}
