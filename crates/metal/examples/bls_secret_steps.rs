//! Wall clock of a BLS12-381 contribution on the CPU's key scale or Metal's, in process,
//! with the entropy pinned as `snarkrs-ceremony`'s `bls_ceremony_steps` pins it, so the two
//! backends (and that example) write the same file from the same input.
//!
//! `cargo run --release -p snarkrs-metal --example bls_secret_steps -- STEP IN OUT BACKEND`
//!
//! Steps: `contribute` (a `.ptau`) and `zkey-contribute`; BACKEND is `cpu`, `metal` or `none`.
//! Prints `STEP BACKEND seconds`, the seconds inside the key scale's secret calls and their
//! count; `G16_BLS_METAL_PROFILE=1` adds Metal's stages a call on stderr, where a
//! `contribute` also says what it locked of what its engine said it would. A fifth argument
//! `calls` prints each secret call on stderr: its group and points, when it began and how
//! long it took, and the gap since the call before it ended, all in ms, which is what the
//! command did between two key scales with nothing on the engine. BACKEND `none` leaves
//! every point as it is: the file it writes is no contribution and verifies as none, and
//! its time is the command's without its ladders, the reads, checks, encodings, writes
//! and hashes with the whole pool to themselves.

#[cfg(target_os = "macos")]
mod imp {
    use std::error::Error;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::time::Instant;

    use snarkrs_ceremony::bls::BlsCeremony;
    use snarkrs_ceremony::memory::MemoryReport;
    use snarkrs_ceremony::progress::{Progress, ProgressSink};
    use snarkrs_ceremony::transcript::rng_from_entropy_with;
    use snarkrs_ceremony::{contribute, phase1, ContributeOptions, KeySource};
    use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Affine, G2Affine};
    use snarkrs_metal::bls12_381::ceremony::BlsMetalCeremony;
    use snarkrs_msm::{AccelError, KeyScale};

    type C = Bls12_381;

    /// The key scale that multiplies nothing.
    struct Nothing;

    impl KeyScale<C> for Nothing {
        fn name(&self) -> &'static str {
            "none"
        }
        fn apply_key_g1(&self, _: &mut [G1Affine], _: Fr, _: Fr) -> Result<(), AccelError> {
            Ok(())
        }
        fn apply_key_g2(&self, _: &mut [G2Affine], _: Fr, _: Fr) -> Result<(), AccelError> {
            Ok(())
        }
        fn apply_secret_key_g1(&self, _: &mut [G1Affine], _: Fr, _: Fr) -> Result<(), AccelError> {
            Ok(())
        }
        fn apply_secret_key_g2(&self, _: &mut [G2Affine], _: Fr, _: Fr) -> Result<(), AccelError> {
            Ok(())
        }
    }

    /// Prints what a contribution locked.
    struct Memory;

    impl Progress for Memory {
        fn phase(&self, _: &str, _: Option<u64>) {}
        fn advance(&self, _: u64) {}
        fn memory(&self, r: &MemoryReport) {
            if std::env::var_os("G16_BLS_METAL_PROFILE").is_none() {
                return;
            }
            eprintln!(
                "[memory] {} bytes locked at most of {} needed{}",
                r.locked,
                r.needed,
                r.failure
                    .as_ref()
                    .map_or(String::new(), |f| format!(": {f}"))
            );
        }
    }

    /// A key scale with its secret calls timed.
    struct Timed<'a> {
        inner: &'a dyn KeyScale<C>,
        ns: AtomicU64,
        calls: AtomicU64,
        /// The run's start, and each secret call: G2 or not, points, begin and end in
        /// seconds.
        t0: Instant,
        log: Mutex<Vec<(bool, usize, f64, f64)>>,
    }

    impl Timed<'_> {
        fn time<R>(&self, g2: bool, n: usize, f: impl FnOnce() -> R) -> R {
            let t = Instant::now();
            let r = f();
            let took = t.elapsed();
            self.ns.fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
            self.calls.fetch_add(1, Ordering::Relaxed);
            let end = self.t0.elapsed().as_secs_f64();
            (self.log.lock().expect("no panic")).push((g2, n, end - took.as_secs_f64(), end));
            r
        }
    }

    impl KeyScale<C> for Timed<'_> {
        fn name(&self) -> &'static str {
            self.inner.name()
        }
        fn min_points(&self) -> usize {
            self.inner.min_points()
        }
        fn secret_megabytes(&self) -> usize {
            self.inner.secret_megabytes()
        }
        fn secret_bytes(&self) -> usize {
            self.inner.secret_bytes()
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
            self.time(false, p.len(), || {
                self.inner.apply_secret_key_g1(p, first, inc)
            })
        }
        fn apply_secret_key_g2(
            &self,
            p: &mut [G2Affine],
            first: Fr,
            inc: Fr,
        ) -> Result<(), AccelError> {
            self.time(true, p.len(), || {
                self.inner.apply_secret_key_g2(p, first, inc)
            })
        }
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let (args, calls) = match args.as_slice() {
            [rest @ .., last] if last == "calls" => (rest, true),
            all => (all, false),
        };
        let [step, input, output, backend] = args else {
            return Err("usage: bls_secret_steps STEP IN OUT cpu|metal|none [calls]".into());
        };
        let (input, output) = (Path::new(input), Path::new(output));
        let metal;
        let inner: &dyn KeyScale<C> = match backend.as_str() {
            "cpu" => &BlsCeremony,
            "none" => &Nothing,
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
            t0: Instant::now(),
            log: Mutex::new(Vec::new()),
        };
        let os_bytes: [u8; 64] = std::array::from_fn(|i| i as u8);
        let t = Instant::now();
        match step.as_str() {
            "contribute" => {
                let progress = ProgressSink::shared(std::sync::Arc::new(Memory));
                phase1::contribute_with::<C>(
                    input,
                    output,
                    Some("bench"),
                    KeySource::Rng(rng_from_entropy_with(&os_bytes, "bench entropy")),
                    &key,
                    &ContributeOptions::default().with_progress(progress),
                )?;
            }
            "zkey-contribute" => {
                contribute::contribute::<C>(
                    input,
                    output,
                    Some("bench"),
                    KeySource::Rng(rng_from_entropy_with(&os_bytes, "bench zkey entropy")),
                    &key,
                )?;
            }
            _ => return Err(format!("unknown step {step}").into()),
        }
        if calls {
            let mut last = 0.0;
            for (g2, n, begin, end) in key.log.lock().expect("no panic").iter() {
                eprintln!(
                    "[call] {} {n} points at {:.1} ms for {:.1} ms, {:.1} ms after the last",
                    if *g2 { "G2" } else { "G1" },
                    begin * 1e3,
                    (end - begin) * 1e3,
                    (begin - last) * 1e3
                );
                last = *end;
            }
            eprintln!(
                "[call] the command ended {:.1} ms after the last",
                (key.t0.elapsed().as_secs_f64() - last) * 1e3
            );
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
