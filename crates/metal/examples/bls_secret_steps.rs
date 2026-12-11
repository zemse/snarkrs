//! Wall clock of a BLS12-381 contribution on the CPU's key scale or Metal's, in process,
//! with the entropy pinned as `snarkrs-ceremony`'s `bls_ceremony_steps` pins it, so the two
//! backends (and that example) write the same file from the same input.
//!
//! `cargo run --release -p snarkrs-metal --example bls_secret_steps -- STEP IN OUT BACKEND`
//!
//! Steps: `contribute` (a `.ptau`) and `zkey-contribute`; BACKEND is `cpu` or `metal`.
//! Prints `STEP BACKEND seconds`, the seconds inside the key scale's secret calls and their
//! count; `G16_BLS_METAL_PROFILE=1` adds Metal's stages a call on stderr.

#[cfg(target_os = "macos")]
mod imp {
    use std::error::Error;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    use snarkrs_ceremony::bls::BlsCeremony;
    use snarkrs_ceremony::transcript::rng_from_entropy_with;
    use snarkrs_ceremony::{contribute, phase1, ContributionParams};
    use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Affine, G2Affine};
    use snarkrs_metal::bls12_381::ceremony::BlsMetalCeremony;
    use snarkrs_msm::bls12_381::BlsKeyScale;
    use snarkrs_msm::AccelError;

    type C = Bls12_381;

    /// A key scale with its secret calls timed.
    struct Timed<'a> {
        inner: &'a dyn BlsKeyScale,
        ns: AtomicU64,
        calls: AtomicU64,
    }

    impl Timed<'_> {
        fn time<R>(&self, f: impl FnOnce() -> R) -> R {
            let t = Instant::now();
            let r = f();
            self.ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            self.calls.fetch_add(1, Ordering::Relaxed);
            r
        }
    }

    impl BlsKeyScale for Timed<'_> {
        fn name(&self) -> &'static str {
            self.inner.name()
        }
        fn min_points(&self) -> usize {
            self.inner.min_points()
        }
        fn apply_key_g1(&self, p: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
            self.inner.apply_key_g1(p, first, inc)
        }
        fn apply_key_g2(&self, p: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
            self.inner.apply_key_g2(p, first, inc)
        }
        fn apply_secret_key_g1(
            &self,
            p: &mut [G1Affine],
            first: Fr,
            inc: Fr,
        ) -> Result<(), AccelError> {
            self.time(|| self.inner.apply_secret_key_g1(p, first, inc))
        }
        fn apply_secret_key_g2(
            &self,
            p: &mut [G2Affine],
            first: Fr,
            inc: Fr,
        ) -> Result<(), AccelError> {
            self.time(|| self.inner.apply_secret_key_g2(p, first, inc))
        }
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let [step, input, output, backend] = args.as_slice() else {
            return Err("usage: bls_secret_steps STEP IN OUT cpu|metal".into());
        };
        let (input, output) = (Path::new(input), Path::new(output));
        let metal;
        let inner: &dyn BlsKeyScale = match backend.as_str() {
            "cpu" => &BlsCeremony,
            "metal" => {
                metal = BlsMetalCeremony::new()?;
                &metal
            }
            _ => return Err(format!("unknown backend {backend}").into()),
        };
        let key = Timed {
            inner,
            ns: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        };
        let os_bytes: [u8; 64] = std::array::from_fn(|i| i as u8);
        let t = Instant::now();
        match step.as_str() {
            "contribute" => {
                let params = ContributionParams {
                    name: Some("bench".into()),
                    ..Default::default()
                };
                phase1::contribute_with_of::<C>(
                    input,
                    output,
                    params,
                    rng_from_entropy_with(&os_bytes, "bench entropy"),
                    &key,
                )?;
            }
            "zkey-contribute" => {
                contribute::contribute_with_of::<C>(
                    input,
                    output,
                    Some("bench"),
                    rng_from_entropy_with(&os_bytes, "bench zkey entropy"),
                    &key,
                )?;
            }
            _ => return Err(format!("unknown step {step}").into()),
        }
        println!(
            "{step} {backend} {:.3} key scale {:.3} in {} calls",
            t.elapsed().as_secs_f64(),
            key.ns.load(Ordering::Relaxed) as f64 / 1e9,
            key.calls.load(Ordering::Relaxed)
        );
        Ok(())
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    if let Err(e) = imp::main() {
        eprintln!("{e}");
        std::process::exit(1);
    }
    #[cfg(not(target_os = "macos"))]
    panic!("this example needs a Metal device");
}
