//! `BlsMetalBackend`'s prove on one BLS12-381 artifact as an abstract trace, and its
//! segments timed from the command buffers' own GPU times. Measurement only.
//!
//! `counts` prints per segment the operation counts, bytes moved and dispatches, no
//! timings: the host's witness pack and grouping, the gather, the three coset transforms,
//! and per MSM plan the entries of each window (a replay of `bls_digit` in msm.metal), the
//! mixed and full additions of the pre-sum, the accumulation and the reduction, the ones
//! sums, the CPU's share of B in G2 and the host's combine. It copies the backend's
//! classification, `GROUP_CAP`, the grouped-or-plain rule and `split_passes`, and plans
//! with the backend's own [`Plan::new`], so re-check the copies when those change. The
//! plans are for the starting B-in-G2 share, none of it on the GPU.
//!
//! `segments` proves in child processes of this example, `ROUNDS` rounds (default 6) of
//! three in rotating order, each `REPS` proofs (default 5) after three warm-ups, every
//! proof verified against vkey.json: `profile` under `G16_BLS_METAL_PROFILE=1` and
//! `G16_METAL_CB_TIMES=1`, where every kernel family has command buffers of its own;
//! `shipped` under `G16_METAL_CB_TIMES=1` alone, the buffers as a proof cuts them; and
//! `plain` with neither. A command buffer's time is its `GPUEndTime - GPUStartTime`. Per
//! segment: the median over the proofs of its buffers' summed GPU time, the min, and how
//! many buffers it took; then what the host waited on and the proof itself.
//!
//! `cargo run --release -p snarkrs-metal --example bls_metal_trace -- DIR [counts|segments|both]`
//! where DIR holds circuit.zkey, circuit.wtns and vkey.json.

#[cfg(target_os = "macos")]
mod trace {
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::process::Command;
    use std::time::Instant;

    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_field::bls12_381::{Bls12_381, Fr};
    use snarkrs_field::AffineRepr;
    use snarkrs_field::{BigInteger, One, PrimeField, Zero};
    use snarkrs_formats::{wtns::Witness, Matrix, ProvingKey, VerifyingKey};
    use snarkrs_groth16::cpu::CpuBackend;
    use snarkrs_groth16::{prove, verify, Backend, PreparedCircuit, StageTimings};
    use snarkrs_metal::bls12_381::msm::Plan;
    use snarkrs_metal::bls12_381::BlsMetalBackend;

    // Copies of the backend's private constants.
    const GROUP_CAP: usize = 32;
    const MAX_FUSED_PASSES: u32 = 10;
    const SIMD: usize = 32;
    const FAT_SPILLS: usize = 32;
    /// Bytes of a G1 affine base, a G1 XYZZ point and a G2 affine base on the device.
    const G1_AFF: usize = 96;
    const G1_XYZZ: usize = 192;
    const G2_AFF: usize = 192;

    fn env(k: &str, d: usize) -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    fn mib(bytes: usize) -> f64 {
        bytes as f64 / (1 << 20) as f64
    }

    /// `bls_digit`'s magnitude of window `w` of `v`, a 256-bit little-endian value.
    fn digit(v: &[u64; 4], w: usize, c: u32) -> u32 {
        let bits = |off: usize, width: u32| -> u32 {
            if off >= 256 {
                return 0;
            }
            let (i, sh) = (off / 64, off % 64);
            let mut x = v[i] >> sh;
            if sh + width as usize > 64 && i + 1 < 4 {
                x |= v[i + 1] << (64 - sh);
            }
            (x & ((1u64 << width) - 1)) as u32
        };
        let off = w * c as usize;
        let b = bits(off, c);
        let carry = if off == 0 { 0 } else { bits(off - 1, 1) };
        if (b >> (c - 1)) & 1 != 0 {
            (1 << c) - b - carry
        } else {
            b + carry
        }
    }

    /// One plan's device work: `n_acc` accumulations of `group` (`xyzz` when the bases are
    /// pre-summed) over `scalars`.
    fn plan_counts(name: &str, plan: &Plan, scalars: &[Fr], accs: &[(&str, usize, bool)]) {
        let (c, w) = (plan.c, plan.n_windows);
        let mut per_window = vec![0u64; w];
        let mut used = vec![0u64; w];
        let mut seen = vec![false; w * plan.n_buckets];
        for s in scalars {
            let v = s.into_bigint().0;
            for (k, n) in per_window.iter_mut().enumerate() {
                let d = digit(&v, k, c);
                if d != 0 {
                    *n += 1;
                    let row = k * plan.n_buckets + d as usize - 1;
                    if !seen[row] {
                        seen[row] = true;
                        used[k] += 1;
                    }
                }
            }
        }
        let entries: u64 = per_window.iter().sum();
        let np = plan.n_points();
        let rows = w * plan.n_buckets;
        println!(
            "  {name}: points {np}, c {c}, windows {w}, buckets {} a window, slices {} of {} \
             entries, reduce {} buckets a lane in {} groups a window",
            plan.n_buckets, plan.slices, plan.slice_len, plan.reduce_len, plan.reduce_groups
        );
        println!(
            "    digits (zero, count, scan, scatter; 4 dispatches): {} threads x {w} windows \
             twice, entries {entries} ({:.2} a point), by window {:?}; buckets used by window \
             {:?}; reads 2 x {:.1} MiB of scalars, writes {:.1} MiB of entries, {:.1} MiB of \
             counts and cursors",
            np,
            entries as f64 / np.max(1) as f64,
            per_window,
            used,
            mib(np * 32),
            mib(entries as usize * 8),
            mib(2 * rows * 4)
        );
        for &(what, n, xyzz) in accs {
            let g2 = what.contains("G2");
            let point = if g2 { 2 * G1_XYZZ } else { G1_XYZZ };
            let base = match (g2, xyzz) {
                (false, false) => G1_AFF,
                (true, false) => G2_AFF,
                _ => point,
            };
            // A lane: two additions a bucket, the double and add of its first bucket's
            // index (the lane's last, at most), then the SIMD group's fold, 5 levels.
            let lanes = (w * plan.reduce_groups * SIMD) as u64;
            let lane_bits = (plan.n_buckets as f64).log2().ceil() as u64;
            println!(
                "    {what}: {n} accumulation(s). clear {} rows ({:.1} MiB). accumulate {} \
                 threads, {} {} additions, base reads {:.1} MiB ({base} B each, by entry \
                 order), stores to at most {} rows and {} spill slots. merge {} threads, at \
                 most {} spill additions, fat rows by threadgroup ({} groups of 64). reduce \
                 {} threadgroups of {SIMD}: {} bucket additions, at most {} doublings and {} \
                 additions of lane offsets, {} fold additions; reads {:.1} MiB",
                n * rows,
                mib(n * rows * point),
                n * w * plan.slices,
                n as u64 * entries,
                if xyzz { "full XYZZ" } else { "mixed" },
                mib(n * entries as usize * base),
                n * rows,
                n * w * plan.slices,
                n * rows,
                n * w * plan.slices,
                n * w * plan.slices / FAT_SPILLS + 1,
                n * w * plan.reduce_groups,
                2 * (n * rows) as u64,
                n as u64 * lanes * lane_bits,
                n as u64 * lanes * (lane_bits / 2 + 1),
                n as u64 * lanes * 5,
                mib(n * rows * point)
            );
            println!(
                "      host combine: {} partials read ({:.0} KiB), {} additions, {} doublings",
                n * w * plan.reduce_groups,
                (n * w * plan.reduce_groups * point) as f64 / 1024.0,
                n * w * plan.reduce_groups,
                n * (w - 1) * c as usize
            );
        }
    }

    fn counts(pk: &ProvingKey<Bls12_381>, w: &[Fr], h: &[Fr]) {
        let (nv, n_pub, n) = (pk.n_vars, pk.n_public, pk.domain_size);
        let log = n.trailing_zeros();
        println!("trace: n_vars {nv}, n_public {n_pub}, domain 2^{log} = {n}");

        // The host's pack: what `pack_witness` classifies.
        let (mut zero, mut ones, mut ones_pub) = (0usize, 0usize, 0usize);
        let mut general: Vec<usize> = Vec::new();
        let (mut bits, mut bits_priv) = (0u32, 0u32);
        for (i, x) in w.iter().enumerate() {
            if x.is_zero() {
                zero += 1;
            } else if x.is_one() {
                ones += 1;
                ones_pub += usize::from(i <= n_pub);
            } else {
                general.push(i);
                let b = x.into_bigint().num_bits();
                bits = bits.max(b);
                if i > n_pub {
                    bits_priv = bits_priv.max(b);
                }
            }
        }
        let general_pub = general.iter().filter(|&&i| i <= n_pub).count();
        println!(
            "segment 0  host pack (par chunks of 4096): witness zero {zero}, one {ones}, \
             general {} (widest {bits} bits); writes {:.1} MiB Montgomery + {:.1} MiB standard \
             form + two index lists of {:.1} MiB into shared buffers",
            general.len(),
            mib(nv * 32),
            mib(nv * 32),
            mib(nv * 4)
        );

        // `group_witness`: runs of one value, cut at GROUP_CAP.
        let mut sorted: Vec<([u64; 4], Fr)> = general
            .iter()
            .map(|&i| (w[i].into_bigint().0, w[i]))
            .collect();
        sorted.sort_unstable_by_key(|x| x.0);
        let (mut groups, mut distinct, mut k) = (0usize, 0usize, 0usize);
        let mut values: Vec<Fr> = Vec::new();
        while k < sorted.len() {
            let mut e = k + 1;
            while e < sorted.len() && sorted[e].0 == sorted[k].0 {
                e += 1;
            }
            distinct += 1;
            let cut = (e - k).div_ceil(GROUP_CAP);
            groups += cut;
            values.extend(std::iter::repeat_n(sorted[k].1, cut));
            k = e;
        }
        let windows13 = (bits as usize + 1).div_ceil(13);
        let grouped = 3 * windows13 * groups + 2 * general.len() < 2 * windows13 * general.len();
        println!(
            "segment 1  host grouping (parallel sort of {} indices by value, one pass): \
             distinct values {distinct}, groups {groups} (cap {GROUP_CAP} members), {}; writes \
             {:.1} MiB of members, starts and values",
            general.len(),
            if grouped {
                "grouped plan taken"
            } else {
                "plain plans taken"
            },
            mib(general.len() * 4 + groups * 4 + groups * 32)
        );

        println!("segment 2  gather A, B rows and C = A*B on the device (1 command buffer, 1 dispatch of {n} threads)");
        let mut total = 0usize;
        for m in Matrix::BOTH {
            let i = m.index();
            let nnz = *pk.coeffs.row_ptr[i].last().unwrap() as usize;
            let skipped = pk.coeffs.signal[i]
                .iter()
                .filter(|&&s| w[s as usize].is_zero() || w[s as usize].is_one())
                .count();
            total += nnz - skipped;
            println!(
                "  {m:?}: nnz {nnz}, witness 0 or 1 (no multiply) {skipped}, Fr mul+add {}; \
                 random witness reads {nnz} x 32 B from {:.1} MiB",
                nnz - skipped,
                mib(nv * 32)
            );
        }
        println!(
            "  Fr muls {total} (+ {n} for C), writes 3 x {n} x 32 B = {:.0} MiB",
            mib(3 * n * 32)
        );

        let batches = log.div_ceil(MAX_FUSED_PASSES).max(1);
        let (base, rem) = (log / batches, log % batches);
        let sizes: Vec<u32> = (0..batches).map(|i| base + u32::from(i < rem)).collect();
        let passes = 2 * batches as usize - 1;
        println!(
            "segment 3  3 coset transforms, a command buffer each, {passes} dispatches a vector \
             (pass batches {sizes:?}: inverse down to the first, which fuses the coset scale \
             and turns, forward up; H = A*B - C fused into the last store): butterflies {} a \
             vector, Fr muls {} (1 a butterfly + n coset), {passes} sweeps over {:.0} MiB in \
             threadgroup blocks of at most {:.0} KiB; the last also reads A and B and writes \
             {:.0} MiB of H in standard form",
            n as u64 * u64::from(log),
            n as u64 * u64::from(log) + n as u64,
            mib(n * 32),
            (32usize << sizes[0]) as f64 / 1024.0,
            mib(n * 32)
        );

        println!("segment 4  witness MSMs on the device (A, B in G1, L; B in G2 is the CPU's at the starting share)");
        let inf_b2 = general
            .iter()
            .filter(|&&i| pk.b_g2_query[i].is_zero())
            .count();
        if general.is_empty() {
            println!("  no general entries");
        } else if grouped {
            let presum = 3 * general.len() - general_pub;
            println!(
                "  pre-sum (1 dispatch of {} threads, one a group and set): {presum} mixed \
                 additions over chains of at most {GROUP_CAP}, base reads {:.1} MiB at member \
                 order (random in a {:.1} MiB query), writes {:.1} MiB of sums",
                3 * groups,
                mib(presum * G1_AFF),
                mib(nv * G1_AFF),
                mib(3 * groups * G1_XYZZ)
            );
            println!(
                "  the pre-sums to affine on the host while the device is in H: {} points read                  back, an inversion a 1,024, {:.1} MiB of affine sums written",
                3 * groups,
                mib(3 * groups * G1_AFF)
            );
            let plan = Plan::new(groups, 0, bits).over(3);
            plan_counts(
                "witness plan over the groups",
                &plan,
                &values,
                &[("A, B1, L in G1", 3, false)],
            );
        } else {
            let scalars: Vec<Fr> = general.iter().map(|&i| w[i]).collect();
            let plan = Plan::new(0, general.len(), bits).over(2);
            plan_counts(
                "A and B1 plan",
                &plan,
                &scalars,
                &[("A, B1 in G1", 2, false)],
            );
            let plan = Plan::new(0, general.len() - general_pub, bits_priv).over(1);
            plan_counts(
                "L plan",
                &plan,
                &scalars[general_pub..],
                &[("L in G1", 1, false)],
            );
        }
        println!(
            "  ones sums (3 dispatches): {} mixed additions for A, {} for B1, {} for L, base \
             reads {:.2} MiB",
            ones,
            ones,
            ones - ones_pub,
            mib((3 * ones - ones_pub) * G1_AFF)
        );

        println!("segment 5  H MSM on the device");
        let plan = Plan::new(h.len(), 0, 255).over(1);
        plan_counts("H plan, dense", &plan, h, &[("H in G1", 1, false)]);

        println!(
            "segment 6  B in G2 on the CPU, beside the submission: {} mixed G2 additions into \
             {groups} group sums (par over groups, {} of the {} general bases at infinity), \
             one batch normalisation of {groups}, then `snarkrs_msm::bls12_381`'s GLV \
             Pippenger over {groups} scalars of {bits} bits, and {ones} mixed additions for \
             the ones; base reads {:.1} MiB",
            general.len() - inf_b2,
            inf_b2,
            general.len(),
            mib((general.len() - inf_b2) * G2_AFF)
        );
        println!("segment 7  assemble on the host: a few scalar muls and additions, constant in n");
    }

    /// What one child printed for one proof.
    #[derive(Default, Clone)]
    struct Proof {
        ms: f64,
        stage: [f64; 3],
        gpu_side: f64,
        cpu_g2: f64,
        /// Segment name to (GPU ms, command buffers), in submission order.
        seg: Vec<(String, f64, usize)>,
        share: u32,
    }

    /// The child's stderr of one mode, cut into its timed proofs.
    fn parse(err: &str) -> Vec<Proof> {
        let mut out = Vec::new();
        // The proof being read and its command buffers as (plan, label, GPU ms).
        type Open = (Proof, Vec<(usize, String, f64)>);
        let mut cur: Option<Open> = None;
        let (mut plan, mut reduced) = (0usize, false);
        let num = |s: &str, key: &str| -> f64 {
            let at = s.find(key).unwrap_or_else(|| panic!("no {key} in {s}")) + key.len();
            s[at..]
                .split_whitespace()
                .next()
                .and_then(|x| x.trim_end_matches(',').parse().ok())
                .unwrap_or_else(|| panic!("no number after {key} in {s}"))
        };
        for line in err.lines() {
            if line.starts_with("[proof-begin]") {
                cur = Some((Proof::default(), Vec::new()));
                (plan, reduced) = (0, false);
            } else if line.starts_with("[proof-end]") {
                let Some((mut p, cbs)) = cur.take() else {
                    continue;
                };
                p.ms = num(line, "ms ");
                p.stage = [
                    num(line, "gather "),
                    num(line, "msm "),
                    num(line, "assemble "),
                ];
                p.share = num(line, "share ") as u32;
                // The last plan encoded is H's, or the first when the witness's pre-sums
                // go to the host on the way to their plan (`G16_BLS_METAL_PRESUM`).
                let last = cbs.iter().map(|c| c.0).max().unwrap_or(0);
                let affine = std::env::var("G16_BLS_METAL_PRESUM").as_deref() != Ok("xyzz");
                let presum = cbs.iter().any(|c| c.1.starts_with("witness pre-sum"));
                let h = if affine && presum { 1 } else { last };
                for (pl, label, gpu) in cbs {
                    let name = if pl == 0 {
                        label
                    } else if pl == h {
                        format!("H {label}")
                    } else if last > 2 {
                        format!("witness {pl} {label}")
                    } else {
                        format!("witness {label}")
                    };
                    match p.seg.iter_mut().find(|s| s.0 == name) {
                        Some(s) => {
                            s.1 += gpu;
                            s.2 += 1;
                        }
                        None => p.seg.push((name, gpu, 1)),
                    }
                }
                out.push(p);
            } else if let Some((p, cbs)) = cur.as_mut() {
                if let Some(rest) = line.strip_prefix("[cb] ") {
                    let Some((label, t)) = rest.split_once(": wall ") else {
                        continue;
                    };
                    let gpu = num(t, "gpu ");
                    let short = label.trim_start_matches("bls ").trim_start_matches("msm ");
                    // A plan's second set is the GPU's share of B in G2, as the second
                    // pre-sum and the fourth ones sum are.
                    let g2 = |name: &str, second: bool| {
                        if second {
                            format!("{name} G2")
                        } else {
                            name.to_string()
                        }
                    };
                    let count = |name: &str| cbs.iter().filter(|c| c.1 == name).count();
                    let key = match short {
                        "digits" => {
                            plan += 1;
                            reduced = false;
                            (plan, short.to_string())
                        }
                        "accumulate" | "merge" | "fold" => (plan, g2(short, reduced)),
                        "reduce" => {
                            let key = (plan, g2(short, reduced));
                            reduced = true;
                            key
                        }
                        // Encoded before the plan they feed, or after every witness plan.
                        "presum" => (0, g2("witness pre-sum", count("witness pre-sum") == 1)),
                        "ones" => (0, g2("ones sums", count("ones sums") == 3)),
                        other => (0, other.to_string()),
                    };
                    cbs.push((key.0, key.1, gpu));
                } else if line.starts_with("[bls-metal] gpu side") {
                    p.gpu_side = num(line, "gpu side ");
                    p.cpu_g2 = num(line, "cpu B-in-G2 ");
                }
            }
        }
        out
    }

    fn child(dir: &Path) {
        let pk = ProvingKey::<Bls12_381>::load_unchecked(&dir.join("circuit.zkey")).unwrap();
        let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;
        let vk = VerifyingKey::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
        let circuit = BlsMetalBackend::new().unwrap().prepare_circuit(pk).unwrap();
        let public = w[1..=circuit.n_public()].to_vec();
        let mut rng = StdRng::seed_from_u64(7);
        let reps = env("REPS", 5);
        for i in 0..3 + reps {
            let mut t = StageTimings::default();
            if i >= 3 {
                eprintln!("[proof-begin]");
            }
            let s = Instant::now();
            let proof = prove::prove_unchecked(&circuit, &w, &mut rng, &mut t).unwrap();
            let ms = s.elapsed().as_secs_f64() * 1e3;
            verify::verify(&vk, &public, &proof).expect("proof does not verify");
            if i >= 3 {
                eprintln!(
                    "[proof-end] ms {ms:.3} gather {:.3} msm {:.3} assemble {:.3} share {} verified",
                    t.gather_us as f64 / 1e3,
                    t.msm_us as f64 / 1e3,
                    t.assemble_us as f64 / 1e3,
                    circuit.g2_share()
                );
            }
        }
    }

    fn segments(dir: &Path) {
        let (rounds, reps) = (env("ROUNDS", 6), env("REPS", 5));
        let modes = ["profile", "shipped", "plain"];
        let mut proofs: Vec<Vec<Proof>> = vec![Vec::new(); 3];
        let mut round_medians: Vec<Vec<f64>> = vec![Vec::new(); 3];
        let exe = std::env::current_exe().unwrap();
        for r in 0..rounds {
            for j in 0..3 {
                let m = (r + j) % 3;
                let mut cmd = Command::new(&exe);
                cmd.arg(dir).arg("child");
                cmd.env_remove("G16_BLS_METAL_PROFILE")
                    .env_remove("G16_METAL_CB_TIMES");
                if m < 2 {
                    cmd.env("G16_METAL_CB_TIMES", "1");
                }
                if m == 0 {
                    cmd.env("G16_BLS_METAL_PROFILE", "1");
                }
                let out = cmd.output().expect("the child ran");
                let err = String::from_utf8_lossy(&out.stderr);
                assert!(out.status.success(), "child failed:\n{err}");
                let got = parse(&err);
                assert_eq!(got.len(), reps, "{} proofs of {reps} in:\n{err}", got.len());
                let mut ms: Vec<f64> = got.iter().map(|p| p.ms).collect();
                round_medians[m].push(median(&mut ms));
                proofs[m].extend(got);
            }
        }
        println!(
            "segments: {rounds} rounds x {reps} proofs a mode after 3 warm-ups, every proof verified; ms"
        );
        for (m, name) in modes.iter().enumerate() {
            let ps = &proofs[m];
            let mut all: Vec<f64> = ps.iter().map(|p| p.ms).collect();
            all.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let col = |f: &dyn Fn(&Proof) -> f64| median(&mut ps.iter().map(f).collect::<Vec<_>>());
            println!(
                "{name:<8} prove: median of round medians {:.1}, p25 {:.1}, min {:.1} | host \
                 pack {:.2}, stages and MSMs {:.1}, assemble {:.2} | B-in-G2 share on the GPU \
                 {} permille",
                median(&mut round_medians[m]),
                all[all.len() / 4],
                all[0],
                col(&|p| p.stage[0]),
                col(&|p| p.stage[1]),
                col(&|p| p.stage[2]),
                ps.last().map_or(0, |p| p.share)
            );
            if m == 2 {
                continue;
            }
            // Segments in the first proof's order; every proof has the same ones unless
            // the steering moved a share of B-in-G2 over.
            let mut order: Vec<String> = Vec::new();
            let mut by: BTreeMap<String, (Vec<f64>, usize)> = BTreeMap::new();
            for p in ps {
                for (name, gpu, n) in &p.seg {
                    if !order.contains(name) {
                        order.push(name.clone());
                    }
                    let e = by.entry(name.clone()).or_default();
                    e.0.push(*gpu);
                    e.1 = e.1.max(*n);
                }
            }
            let mut sum = 0.0;
            for name in &order {
                let (v, n) = by.get_mut(name).unwrap();
                let med = median(v);
                // A segment only some proofs have is the steered share of B in G2.
                if 2 * v.len() > ps.len() {
                    sum += med;
                }
                println!(
                    "  {name:<28} GPU {med:8.2}  min {:8.2}  ({n} command buffers, in {} of {} proofs)",
                    v[0],
                    v.len(),
                    ps.len()
                );
            }
            let total = col(&|p| p.seg.iter().map(|s| s.1).sum());
            let buffers = col(&|p| p.seg.iter().map(|s| s.2 as f64).sum());
            println!(
                "  sum of the medians of the segments most proofs have {sum:.2}; a proof's \
                 buffers summed, median {total:.2} over {buffers:.0} buffers"
            );
            if m == 0 {
                println!(
                    "  the submission from its first encode to the last readback (host) {:.2}; \
                     CPU B-in-G2 beside it {:.2}; stages and MSMs less the longer of the two \
                     (grouping, plans and scratch before, scrub after) {:.2}",
                    col(&|p| p.gpu_side),
                    col(&|p| p.cpu_g2),
                    col(&|p| p.stage[1] - p.gpu_side.max(p.cpu_g2))
                );
            }
        }
    }

    pub fn main() {
        let mut args = std::env::args().skip(1);
        let dir = std::path::PathBuf::from(args.next().expect(
            "usage: bls_metal_trace DIR [counts|segments|both], DIR holding circuit.zkey, \
             circuit.wtns and vkey.json",
        ));
        let mode = args.next().unwrap_or_else(|| "both".into());
        if mode == "child" {
            return child(&dir);
        }
        if mode == "counts" || mode == "both" {
            let pk = || ProvingKey::<Bls12_381>::load_unchecked(&dir.join("circuit.zkey")).unwrap();
            let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns"))
                .unwrap()
                .0;
            // H from the CPU backend: the scalars the device's H plan sorts.
            let circuit = CpuBackend::<Bls12_381>::new().prepare(pk()).unwrap();
            let mut t = StageTimings::default();
            let h = circuit
                .compute_h(&w, &mut t)
                .unwrap()
                .to_host()
                .unwrap()
                .to_vec();
            drop(circuit);
            let key = pk();
            counts(&key, &w, &h[..key.h_query.len()]);
        }
        if mode == "segments" || mode == "both" {
            segments(&dir);
        }
    }
}

fn main() {
    #[cfg(target_os = "macos")]
    trace::main();
    #[cfg(not(target_os = "macos"))]
    panic!("the Metal backends are only built on macOS");
}
