//! BLS12-381's phase-2 ceremony commands on Metal, the part `--backend metal` moves: what
//! `groth16 setup`'s compose, `zkey contribute`'s secret key scale and `zkey beacon`'s public
//! one send the device as counts, and those segments timed beside the CPU engine's, the
//! device's from its command buffers' GPU times. The rest of each command is the CPU's
//! either way (`snarkrs-ceremony`'s `bls_ceremony_trace phase2-counts` and `phase2`).
//!
//! `cargo run --release -p snarkrs-metal --example bls_cer_phase2 -- counts R1CS PTAU`
//!
//! `cargo run --release -p snarkrs-metal --example bls_cer_phase2 -- segments R1CS PTAU ZKEY [REPS]`
//!
//! `counts` runs setup's five composes through the engine and prints what each call was
//! given and how the engine cuts it (its CPU share, its products, its command buffers),
//! then the same for the key scales of ZKEY-sized sections 8 and 9. No timings.
//!
//! `segments` times each segment `REPS` times (default 5) in a child process, the CPU
//! engine's run and Metal's back to back in every repeat, Metal's result held to the CPU's
//! point for point. The child runs under `G16_METAL_CB_TIMES=1` and
//! `G16_BLS_METAL_PROFILE=1`; a segment's GPU time is the sum of its command buffers'
//! `GPUEndTime - GPUStartTime`, which one queue runs one after another. ZKEY is setup's
//! own output (delta 1): its sections 8 and 9 are what a first contribution scales.

#[cfg(target_os = "macos")]
mod imp {
    use std::error::Error;
    use std::path::Path;
    use std::sync::Mutex;
    use std::time::Instant;

    use ark_ec::short_weierstrass::Affine;
    use ark_ff::{BigInteger, One, PrimeField, UniformRand};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_ceremony::bls::BlsCeremony;
    use snarkrs_ceremony::ptau::PtauOf;
    use snarkrs_ceremony::r1cs::R1csOf;
    use snarkrs_ceremony::setup::{
        compose_points_g1, compose_points_g2, process_constraints, LagrangeBlocks, S_C, S_H,
        ZKEY_MAGIC,
    };
    use snarkrs_field::bls12_381::{
        g1, Bls12_381, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
    };
    use snarkrs_formats::binfile::{self, BinFile};
    use snarkrs_metal::bls12_381::ceremony::BlsMetalCeremony;
    use snarkrs_msm::bls12_381::{BlsKeyScale, BlsMsmBackend};
    use snarkrs_msm::AccelError;

    type C = Bls12_381;

    /// `ceremony.rs`' and `ceremony/secret.rs`' own constants, which are private there:
    /// products a command buffer (a G2 one counts two), the CPU's first permille of a
    /// batch of slot sums and of a public key scale, a piece of either in buffers of whole
    /// products and the windows of a G1 and a G2 product and of a G2 dispatch, and the
    /// secret key scale's threads a buffer, buffers a piece and first CPU permille.
    const BUDGET: usize = 1 << 13;
    const SUMS_SHARE: [usize; 2] = [500, 700];
    const SCALE_SHARE_G1: usize = 330;
    const PIECE_BUDGETS: usize = 8;
    const WINDOWS: [usize; 2] = [33, 17];
    const CUT_WINDOWS: [usize; 2] = [33, 9];
    const SECRET_THREADS: usize = 1 << 13;
    const SECRET_PIECE_BUFFERS: usize = 4;
    const SECRET_SHARE_G1: usize = 320;
    /// `contribute.rs`' points a pass over a rescaled section.
    const CHUNK_POINTS: usize = 1 << 18;

    fn env(var: &str, default: usize) -> usize {
        std::env::var(var)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    /// The CPU's permille of a public call when the group's variable fixes it.
    fn fixed(g: usize) -> Option<usize> {
        std::env::var(["G16_BLS_METAL_CPU_SHARE_G1", "G16_BLS_METAL_CPU_SHARE_G2"][g])
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|s| s.min(1000))
    }

    /// What one group's calls were given.
    #[derive(Default, Clone)]
    struct Calls {
        /// A `mul_sums` call: terms, sums, the terms of the sums a fixed CPU share takes.
        sums: Vec<(usize, usize, Option<usize>)>,
        /// A multiexp: bases, the widest scalar's bits.
        msms: Vec<(usize, u32)>,
    }

    /// The engine with its calls recorded.
    struct Counted<'a> {
        inner: &'a BlsMetalCeremony,
        calls: [Mutex<Calls>; 2],
    }

    impl Counted<'_> {
        fn sum(&self, g: usize, terms: usize, ends: &[usize]) {
            // `BlsMetalCeremony::mul_sums`' cut under a fixed share: the sums ending before
            // the CPU's.
            let at = fixed(g).map(|share| {
                let want = terms * share / 1000;
                let cut = ends.partition_point(|&e| e <= want);
                if cut == 0 {
                    0
                } else {
                    ends[cut - 1]
                }
            });
            self.calls[g]
                .lock()
                .unwrap()
                .sums
                .push((terms, ends.len(), at));
        }
        fn msm(&self, g: usize, scalars: &[Fr]) {
            let bits = scalars
                .iter()
                .map(|k| k.into_bigint().num_bits())
                .max()
                .unwrap_or(0);
            self.calls[g]
                .lock()
                .unwrap()
                .msms
                .push((scalars.len(), bits));
        }
        fn take(&self, g: usize) -> Calls {
            std::mem::take(&mut self.calls[g].lock().unwrap())
        }
    }

    impl BlsMsmBackend for Counted<'_> {
        fn name(&self) -> &'static str {
            BlsMsmBackend::name(self.inner)
        }
        fn min_points(&self) -> usize {
            BlsMsmBackend::min_points(self.inner)
        }
        fn msm_g1(&self, b: &[G1Affine], k: &[Fr]) -> Result<G1Projective, AccelError> {
            self.msm(0, k);
            self.inner.msm_g1(b, k)
        }
        fn msm_g2(&self, b: &[G2Affine], k: &[Fr]) -> Result<G2Projective, AccelError> {
            self.msm(1, k);
            self.inner.msm_g2(b, k)
        }
        fn mul_sums_g1(
            &self,
            p: &[G1Affine],
            k: &[Fr],
            ends: &[usize],
        ) -> Result<Vec<G1Affine>, AccelError> {
            self.sum(0, p.len(), ends);
            self.inner.mul_sums_g1(p, k, ends)
        }
        fn mul_sums_g2(
            &self,
            p: &[G2Affine],
            k: &[Fr],
            ends: &[usize],
        ) -> Result<Vec<G2Affine>, AccelError> {
            self.sum(1, p.len(), ends);
            self.inner.mul_sums_g2(p, k, ends)
        }
        fn batch_terms(&self) -> usize {
            self.inner.batch_terms()
        }
    }

    /// Command buffers of `n` products of group `g` in the widest pieces, each cut in time
    /// as `ceremony.rs`' `cuts` cuts it: every thread in each buffer, for as many of the
    /// product's windows as keep the buffer at `per` products of work.
    fn buffers(g: usize, n: usize, per: usize) -> usize {
        let cut = |n: usize| {
            let most = (WINDOWS[g] * per / n.max(1)).clamp(1, CUT_WINDOWS[g]);
            WINDOWS[g].div_ceil(most)
        };
        let wide = per * PIECE_BUDGETS;
        n / wide * cut(wide) + n.div_ceil(wide).saturating_sub(n / wide) * cut(n % wide)
    }

    fn print_calls(label: &str, slots: usize, g: usize, c: &Calls) {
        let per = (env("G16_BLS_CER_BUDGET", BUDGET) / (g + 1)).max(1);
        let wide = per * PIECE_BUDGETS;
        let (aff, xyzz) = ([96usize, 192][g], [192usize, 384][g]);
        let terms: usize = c.sums.iter().map(|s| s.0).sum();
        let sums: usize = c.sums.iter().map(|s| s.1).sum();
        let all: usize = c.sums.iter().map(|s| buffers(g, s.0, per)).sum();
        print!(
            "  {label}: {slots} slots; {} mul_sums calls of {terms} terms in {sums} sums: ",
            c.sums.len()
        );
        if fixed(g).is_some() {
            let cpu: usize = c.sums.iter().filter_map(|s| s.2).sum();
            let dev = terms - cpu;
            // The device's share goes out a piece a submission, a command buffer `per` products.
            let (mut subs, mut bufs) = (0, 0);
            for &(t, _, at) in &c.sums {
                let left = t - at.unwrap_or(0);
                subs += left.div_ceil(wide);
                bufs += buffers(g, left, per);
            }
            println!(
                "cpu share {cpu} terms (ladder runs of 64 to 1024 terms on the pool), device {dev} products in {subs} submissions of at most {wide} and {bufs} command buffers were every piece but a call's last that wide (one dispatch and one seal each, every thread of the piece for a run of the product's {} windows, {per} products of work); up {} B of points and {} B of split scalars, down {} B of XYZZ; host after: {dev} XYZZ adds into the device's sums, one inversion a 1024 of them",
                WINDOWS[g],
                dev * aff,
                dev * 32,
                dev * xyzz,
            );
        } else {
            println!(
                "the CPU's ladders take runs of 64 to 1024 terms from the front of a call while the device takes pieces of at most {wide} products from the back, a piece of more than {per} cut in time (every thread in each command buffer, for a run of the product's {} windows, at most {} a buffer), until they meet: the split follows the two sides' clocks ({} permille to the CPU before either has finished anything), so it is measured, not counted (`segments`); all on the device in the widest pieces it would be {all} buffers, up {} B a term (affine and split), down {xyzz} B of XYZZ, the device's products added into its sums on the host, one inversion a 1024 of them",
                WINDOWS[g],
                CUT_WINDOWS[g],
                SUMS_SHARE[g],
                aff + 32,
            );
        }
        for &(n, bits) in &c.msms {
            println!("    multiexp on the device's Pippenger: {n} bases, scalars to {bits} bits, one submission");
        }
    }

    fn counts(r1cs_path: &Path, ptau_path: &Path) -> Result<(), Box<dyn Error>> {
        let ptau = PtauOf::<C>::open(ptau_path)?;
        let r1cs = R1csOf::<C>::open(r1cs_path)?;
        let h = r1cs.header();
        let domain = h.domain_size();
        let n_vars = h.n_vars as usize;
        let l_points = n_vars - h.n_public() - 1;
        let acc = process_constraints::<C>(&r1cs, domain)?;
        let bases = LagrangeBlocks::<C>::read(&ptau, domain)?;
        let metal = BlsMetalCeremony::new()?;
        let rec = Counted {
            inner: &metal,
            calls: Default::default(),
        };
        println!(
            "# phase 2 on metal, the device's part: {} ({n_vars} vars, {} constraints, domain 2^{})",
            r1cs_path.display(),
            h.n_constraints,
            domain.trailing_zeros()
        );
        println!(
            "\n## groth16 setup (and zkey verify r1cs, which composes the same sections on the same engine)"
        );
        println!(
            "  a product is a thread: G1 a table of 7 XYZZ adds, 132 doublings and at most 66 adds (33 windows of 4 bits over two 128-bit halves); G2 7, 68 and at most 68 (17 windows over four base-z digits)"
        );
        println!(
            "  terms of coefficient 1 or -1 are XYZZ mixed adds on the host's pool, the tasks of a batch side by side; a multiexp under {} bases and a call under {} terms stay on the CPU",
            BlsMsmBackend::min_points(&metal),
            BlsMsmBackend::min_points(&metal)
        );
        for (label, slots) in [
            ("3 IC (G1)", acc.ic()),
            ("8 C (G1)", acc.c()),
            ("5 A (G1)", acc.a.all()),
            ("6 B1 (G1)", acc.b.all()),
        ] {
            let out = compose_points_g1::<C>(slots, &bases, &r1cs, &rec)?;
            print_calls(label, out.len(), 0, &rec.take(0));
        }
        let out = compose_points_g2::<C>(acc.b.all(), &bases, &r1cs, &rec)?;
        print_calls("7 B2 (G2)", out.len(), 1, &rec.take(1));

        println!(
            "\n## zkey beacon: sections 8 ({l_points} G1) and 9 ({domain} G1) times one public scalar, a call a 2^18 chunk"
        );
        let per = env("G16_BLS_CER_BUDGET", BUDGET);
        let (mut calls, mut points, mut all) = (0, 0, 0);
        let (mut cpu, mut bufs) = (0, 0);
        for n in [l_points, domain] {
            for at in (0..n).step_by(CHUNK_POINTS) {
                let len = CHUNK_POINTS.min(n - at);
                calls += 1;
                points += len;
                all += buffers(0, len, per);
                if let Some(share) = fixed(0) {
                    let c = len * share / 1000;
                    cpu += c;
                    bufs += buffers(0, len - c, per);
                }
            }
        }
        if fixed(0).is_some() {
            let dev = points - cpu;
            println!(
                "  {calls} calls: cpu share {cpu} points (batches of 64 to 1024 on the pool), device {dev} products in {bufs} command buffers of {per} products of work in the widest pieces; {} B of powers made on the host, up {} B, down {} B, one inversion a 1024 points after",
                points * 32,
                dev * (96 + 32),
                dev * 192
            );
        } else {
            println!(
                "  {calls} calls of {points} points, split as a batch of slot sums is, a sum a point ({SCALE_SHARE_G1} permille to the CPU before either side has finished anything): measured, not counted (`segments`); all on the device in the widest pieces it would be {all} command buffers of {per} products of work; {} B of powers made on the host, up {} B a point, down 192 B",
                points * 32,
                96 + 32
            );
        }
        println!(
            "\n## zkey contribute: the same sections times the secret 1/delta, constant time on both sides"
        );
        let threads = env("G16_BLS_CER_SECRET_THREADS", SECRET_THREADS);
        println!(
            "  a product is a thread: a table of 8 complete adds, 128 doublings and 67 complete adds, every table read a masked scan of 8 rows, in one dispatch; a command buffer is {threads} threads, a piece {} buffers ({} points), two host threads keep a piece each on the device",
            SECRET_PIECE_BUFFERS,
            SECRET_PIECE_BUFFERS * threads
        );
        println!(
            "  the CPU's constant-time ladders take batches of 64 to 256 from the front of a call while the device takes pieces from the back, until they meet: the split follows the two sides' clocks ({SECRET_SHARE_G1} permille to the CPU before either has finished anything), so it is measured, not counted (`segments`)"
        );
        for (id, n) in [(8, l_points), (9, domain)] {
            let calls = n.div_ceil(CHUNK_POINTS);
            println!(
                "  section {id}: {n} points in {calls} calls; all on the device it would be {} buffers; up {} B a point (affine and split), down 288 B (X : Y : Z), each readback checked reduced and on the curve and three of its points against the CPU's ladder",
                n.div_ceil(threads),
                96 + 32
            );
        }
        Ok(())
    }

    fn zkey_g1(body: &[u8]) -> Vec<Affine<g1::Config>> {
        binfile::decode_records(body, 96, Affine::identity(), |_, b| binfile::g1_of::<C>(b))
            .expect("G1 section")
    }

    /// Times `cpu` and `metal` back to back `reps` times, a marker each side of every run
    /// for the parent to cut the device's lines by, and holds the two results equal.
    fn pair<T: PartialEq>(
        name: &str,
        reps: usize,
        mut cpu: impl FnMut() -> T,
        mut metal: impl FnMut() -> T,
    ) {
        for _ in 0..reps {
            let t = Instant::now();
            let want = cpu();
            eprintln!("[seg] {name} cpu {:.3}", t.elapsed().as_secs_f64() * 1e3);
            eprintln!("[seg] {name} begin");
            let t = Instant::now();
            let got = metal();
            eprintln!("[seg] {name} metal {:.3}", t.elapsed().as_secs_f64() * 1e3);
            assert!(got == want, "{name}: metal and cpu differ");
        }
    }

    fn child(
        r1cs_path: &Path,
        ptau_path: &Path,
        zkey: &Path,
        reps: usize,
    ) -> Result<(), Box<dyn Error>> {
        let ptau = PtauOf::<C>::open(ptau_path)?;
        let r1cs = R1csOf::<C>::open(r1cs_path)?;
        let domain = r1cs.header().domain_size();
        let acc = process_constraints::<C>(&r1cs, domain)?;
        let bases = LagrangeBlocks::<C>::read(&ptau, domain)?;
        let metal = BlsMetalCeremony::new()?;
        let cpu: &dyn BlsMsmBackend = &BlsCeremony;
        let dev: &dyn BlsMsmBackend = &metal;

        // Compile the three libraries and page the buffers in before anything is timed.
        let mut rng = StdRng::seed_from_u64(11);
        let (k, k2) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
        let zk = BinFile::open(zkey, ZKEY_MAGIC, 2)?;
        let sections: Vec<(u32, Vec<Vec<G1Affine>>)> = [S_C, S_H]
            .into_iter()
            .map(|id| {
                let body = zk.unique_section(id).expect("section");
                (id, body.chunks(CHUNK_POINTS * 96).map(zkey_g1).collect())
            })
            .collect();
        {
            let mut p = sections[1].1[0][..4096.min(domain)].to_vec();
            metal.apply_key_g1(&mut p, k, Fr::one())?;
            metal.apply_secret_key_g1(&mut p, k2, Fr::one())?;
            compose_points_g1::<C>(acc.ic(), &bases, &r1cs, dev)?;
            compose_points_g2::<C>(acc.b.all(), &bases, &r1cs, dev)?;
        }
        eprintln!("[seg] warm end");

        for (label, slots) in [
            ("IC compose", acc.ic()),
            ("C compose", acc.c()),
            ("A compose", acc.a.all()),
            ("B1 compose", acc.b.all()),
        ] {
            pair(
                label,
                reps,
                || compose_points_g1::<C>(slots, &bases, &r1cs, cpu).unwrap(),
                || compose_points_g1::<C>(slots, &bases, &r1cs, dev).unwrap(),
            );
        }
        pair(
            "B2 compose",
            reps,
            || compose_points_g2::<C>(acc.b.all(), &bases, &r1cs, cpu).unwrap(),
            || compose_points_g2::<C>(acc.b.all(), &bases, &r1cs, dev).unwrap(),
        );
        for (id, chunks) in &sections {
            let run = |key: &dyn BlsKeyScale, secret: bool| -> Vec<Vec<G1Affine>> {
                chunks
                    .iter()
                    .map(|c| {
                        let mut p = c.clone();
                        if secret {
                            key.apply_secret_key_g1(&mut p, k, Fr::one()).unwrap();
                        } else {
                            key.apply_key_g1(&mut p, k, Fr::one()).unwrap();
                        }
                        p
                    })
                    .collect()
            };
            pair(
                &format!("public key scale, section {id}"),
                reps,
                || run(&BlsCeremony, false),
                || run(&metal, false),
            );
            pair(
                &format!("secret key scale, section {id}"),
                reps,
                || run(&BlsCeremony, true),
                || run(&metal, true),
            );
        }
        Ok(())
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if v.is_empty() {
            f64::NAN
        } else {
            v[v.len() / 2]
        }
    }

    /// The number after `key` in `line`, up to the next space.
    fn after(line: &str, key: &str) -> Option<f64> {
        let rest = &line[line.find(key)? + key.len()..];
        rest.split_whitespace()
            .next()?
            .trim_end_matches([',', ')', ';'])
            .parse()
            .ok()
    }

    /// One Metal run of a segment, from the child's lines between its markers.
    #[derive(Default, Clone)]
    struct Run {
        wall: f64,
        gpu: f64,
        buffers: f64,
        /// The longest buffer's GPU time.
        longest: f64,
        /// Terms or points the engine's CPU share took.
        cpu_share: f64,
        /// When the CPU's share and the device's last buffer were done, ms into a call,
        /// summed over the calls.
        cpu_end: f64,
        dev_end: f64,
    }

    fn segments(args: &[String]) -> Result<(), Box<dyn Error>> {
        let reps = args.get(4).map_or("5", String::as_str);
        let out = std::process::Command::new(std::env::current_exe()?)
            .args(["child", &args[1], &args[2], &args[3], reps])
            .env("G16_METAL_CB_TIMES", "1")
            .env("G16_BLS_METAL_PROFILE", "1")
            .output()?;
        let text = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            return Err(format!("child failed:\n{text}").into());
        }
        let mut order: Vec<String> = Vec::new();
        let mut cpu: std::collections::HashMap<String, Vec<f64>> = Default::default();
        let mut runs: std::collections::HashMap<String, Vec<Run>> = Default::default();
        let mut open: Option<Run> = None;
        let mut retries = 0;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("[seg] ") {
                if let Some((name, ms)) = rest.rsplit_once(" cpu ") {
                    if !order.iter().any(|o| o == name) {
                        order.push(name.to_string());
                    }
                    cpu.entry(name.to_string()).or_default().push(ms.parse()?);
                } else if rest.ends_with(" begin") {
                    open = Some(Run::default());
                } else if let Some((name, ms)) = rest.rsplit_once(" metal ") {
                    let mut r = open.take().ok_or("an end with no begin")?;
                    r.wall = ms.parse()?;
                    runs.entry(name.to_string()).or_default().push(r);
                }
                continue;
            }
            if line.starts_with("metal: attempt") {
                retries += 1;
            }
            let Some(r) = open.as_mut() else { continue };
            if line.starts_with("[cb] ") {
                let gpu = after(line, "gpu ").ok_or("a [cb] line with no gpu time")?;
                r.gpu += gpu;
                r.buffers += 1.0;
                r.longest = r.longest.max(gpu);
            } else if line.contains("on the cpu)") {
                r.cpu_share += after(line, "sums, ").unwrap_or(0.0);
                r.cpu_end += after(line, "last batch at ").unwrap_or(0.0);
                r.dev_end += after(line, "last buffer at ").unwrap_or(0.0);
            } else if line.contains("secret key scale of") {
                r.cpu_share += after(line, "bytes, ").unwrap_or(0.0);
                r.cpu_end += after(line, "last batch at ").unwrap_or(0.0);
                r.dev_end += after(line, "last buffer at ").unwrap_or(0.0);
            }
        }
        println!(
            "# phase 2 on metal, segments: {} , {reps} repeats, cpu and metal back to back, every metal result equal to the cpu's; {retries} retried submissions",
            args[1]
        );
        println!(
            "{:<32} {:>10} {:>10} {:>10} {:>10} {:>8} {:>9} {:>10} {:>12} {:>12}",
            "segment, ms (median; min)",
            "cpu",
            "cpu min",
            "metal",
            "metal min",
            "gpu sum",
            "buffers",
            "longest",
            "cpu share",
            "cpu/dev end"
        );
        for name in &order {
            let mut c = cpu.remove(name).unwrap_or_default();
            let rs = runs.remove(name).unwrap_or_default();
            let col =
                |f: fn(&Run) -> f64| -> f64 { median(&mut rs.iter().map(f).collect::<Vec<_>>()) };
            let mut walls: Vec<f64> = rs.iter().map(|r| r.wall).collect();
            let m = median(&mut walls);
            let c_med = median(&mut c);
            println!(
                "{name:<32} {c_med:>10.1} {:>10.1} {m:>10.1} {:>10.1} {:>8.1} {:>9.0} {:>10.2} {:>12.0} {:>5.0}/{:<6.0}",
                c.first().copied().unwrap_or(f64::NAN),
                walls.first().copied().unwrap_or(f64::NAN),
                col(|r| r.gpu),
                col(|r| r.buffers),
                col(|r| r.longest),
                col(|r| r.cpu_share),
                col(|r| r.cpu_end),
                col(|r| r.dev_end),
            );
        }
        Ok(())
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let usage = "usage: bls_cer_phase2 counts R1CS PTAU | segments R1CS PTAU ZKEY [REPS]";
        match args.first().map(String::as_str) {
            Some("counts") if args.len() == 3 => counts(Path::new(&args[1]), Path::new(&args[2])),
            Some("segments") if args.len() >= 4 => segments(&args),
            Some("child") if args.len() == 5 => child(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                args[4].parse()?,
            ),
            _ => Err(usage.into()),
        }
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
