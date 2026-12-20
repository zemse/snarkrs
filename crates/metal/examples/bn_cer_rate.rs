//! BN254's ladder kernels timed at the shapes `groth16 setup`'s compose has, `n` products
//! a command buffer, scalars of the whole field or of `BITS` bits: the ceremony's
//! (`cer_point_mul_g1` and `_g2`, `cer`) and the group FFT's GLV one a product
//! (`fft_product`, `glv`), which is what compose runs.
//!
//! `cargo run --release -p snarkrs-metal --example bn_cer_rate -- [BITS]`
//!
//! A line a group and size: the best wall of five calls and microseconds a product. Under
//! `G16_METAL_CB_TIMES=1` each buffer's GPU time is printed too; `G16_METAL_CER_C_G1` and
//! `_G2` pick the first's window, `G16_METAL_FFT_C_G1` and `_G2` the second's.

#[cfg(target_os = "macos")]
mod imp {
    use std::time::Instant;

    use ark_ff::{PrimeField, UniformRand};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_field::raw::{RawFq, RawFq2};
    use snarkrs_field::{AffineRepr, CurveGroup, Fr, G1Affine, G2Affine};
    use snarkrs_metal::ceremony::CeremonyKernels;
    use snarkrs_metal::fft::ProductKernels;
    use snarkrs_msm::xyzz::Xyzz;

    fn scalar(rng: &mut StdRng, bits: u32) -> Fr {
        let k = Fr::rand(rng);
        if bits >= 254 {
            return k;
        }
        let mut b = k.into_bigint();
        b >>= 256 - bits;
        Fr::from_bigint(b).expect("under the modulus")
    }

    pub fn main() {
        let bits: u32 = std::env::args()
            .nth(1)
            .and_then(|a| a.parse().ok())
            .unwrap_or(254);
        let mut rng = StdRng::seed_from_u64(7);
        let max = 1usize << 17;
        let seeds: Vec<Fr> = (0..256).map(|_| Fr::rand(&mut rng)).collect();
        let g1: Vec<G1Affine> = seeds
            .iter()
            .map(|k| (G1Affine::generator() * k).into_affine())
            .collect();
        let g2: Vec<G2Affine> = seeds
            .iter()
            .map(|k| (G2Affine::generator() * k).into_affine())
            .collect();
        let p1: Vec<Xyzz<RawFq>> = (0..max)
            .map(|i| Xyzz {
                x: RawFq::from_fq(&g1[i % 256].x),
                y: RawFq::from_fq(&g1[i % 256].y),
                zz: RawFq::ONE,
                zzz: RawFq::ONE,
            })
            .collect();
        let p2: Vec<Xyzz<RawFq2>> = (0..max)
            .map(|i| Xyzz {
                x: RawFq2::from_fq2(&g2[i % 256].x),
                y: RawFq2::from_fq2(&g2[i % 256].y),
                zz: RawFq2::ONE,
                zzz: RawFq2::ONE,
            })
            .collect();
        let ks: Vec<Fr> = (0..max).map(|_| scalar(&mut rng, bits)).collect();
        let k = CeremonyKernels::new().expect("kernels");
        let t = Instant::now();
        let glv = ProductKernels::new().expect("product kernels");
        println!(
            "product kernels in {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        println!(
            "scalars of {bits} bits, windows {} and {}",
            k.window_g1(),
            k.window_g2()
        );
        for log in [10, 12, 13, 14, 15, 16, 17] {
            let n = 1usize << log;
            for (g, kernel) in [(0, "cer"), (1, "cer"), (0, "glv"), (1, "glv")] {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t = Instant::now();
                    match (g, kernel) {
                        (0, "cer") => drop(k.point_mul_g1(&p1[..n], &ks[..n]).expect("g1")),
                        (_, "cer") => drop(k.point_mul_g2(&p2[..n], &ks[..n]).expect("g2")),
                        (0, _) => drop(glv.products_g1(&p1[..n], &ks[..n]).expect("g1")),
                        _ => drop(glv.products_g2(&p2[..n], &ks[..n]).expect("g2")),
                    }
                    best = best.min(t.elapsed().as_secs_f64());
                }
                println!(
                    "{kernel} g{} 2^{log}: {:.2} ms, {:.3} us a product",
                    g + 1,
                    best * 1e3,
                    best * 1e6 / n as f64
                );
            }
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    imp::main();
}
