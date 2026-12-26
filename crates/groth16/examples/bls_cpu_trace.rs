//! `CpuBackend<Bls12_381>`'s prove on one BLS12-381 artifact as an abstract trace, and each of its
//! segments timed on its own. Measurement only; the prover is untouched.
//!
//! `counts` prints per segment the operation counts and bytes moved, no timings: stage 0's
//! terms (witness 0 and 1 skip the multiply), the three coset transforms, the pointwise
//! H, and per MSM the GLV entries, window `c`, ranges, and a replay of the batched fill's
//! scheduling (first touches, affine additions, shared inversions, retries, side madds or,
//! on the IFMA fill, entries sent to spare rows, running-sum additions, which on the scalar
//! fill are batched affine ones in segments). The replay copies
//! `snarkrs_msm::bls12_381`'s `window_size`, `ranges`, `signed_digit`, `window_copies` and
//! `BucketFill`'s busy/retry rules, with the IFMA fill's spare rows where the CPU runs
//! that one, so re-check it against those when they change. A window of the scalar fill is
//! replayed as one thread's, which is its additions however many threads share it. Operation
//! counts are a property of the key and witness only, and are the ungrouped MSMs'
//! (`G16_BLS_CPU_GROUP=0`).
//!
//! `segments` times, in `ROUNDS` interleaved rounds (default 11) in rotating order: the
//! whole proof (stage split from `StageTimings`, every proof verified against vkey.json outside the timed
//! region), one coset transform alone, and each MSM alone over the whole pool, planned for
//! half of it as the proof plans its joined four (A, B in G1, B in G2, the merged H+L, and
//! H and L apart), then the witness by value (`Groups::of`) and A, B in both groups and L
//! grouped under it, as the proof runs them when the witness repeats values, and H through
//! its shifted table (`sft H`, `CpuBackend::<Bls12_381>::with_shifted_bases`' MSM; the table's size
//! and build time are printed, 0 where the IFMA fill runs). Prints medians
//! in ms. `PROOF_OUT=dir`
//! writes the first proof and public signals as snarkjs JSON for an outside check.
//!
//! `ntt LOG` instead of DIR times one BLS12-381 coset transform against BN254's on a
//! `2^LOG` domain (default 19), alone and three at once.
//!
//! `cargo run --release -p snarkrs-groth16 --example bls_cpu_trace -- DIR [counts|segments|both]`
//! where DIR holds circuit.zkey and circuit.wtns, or `-- ntt [LOG]`.

use std::path::Path;
use std::time::Instant;

use ark_std::rand::{rngs::StdRng, SeedableRng};
use rayon::prelude::*;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{AffineRepr, Bn254, Domain, One, PrimeField, Zero};
use snarkrs_formats::{wtns::Witness, Matrix, ProvingKey, VerifyingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{json, prove, verify, Backend, StageTimings};
use snarkrs_msm::bls12_381::{
    glv, msm_grouped_on, msm_shifted, msm_view_on, G1Bases, G2Bases, Groups, ShiftedG1, Work,
};
use snarkrs_ntt::bls12_381::CosetNtt;

// Copies of snarkrs_msm::bls12_381's private constants.
const RECODE_BITS: usize = 129;
const MAX_WINDOW: u32 = 16;
const BATCH: usize = 1024;
const CHUNK_BUCKET_RATIO: usize = 8;
const BUCKET_WEIGHT: u128 = 2;
/// `snarkrs_field::bls12_381::fill`'s.
const REDUCE_XYZZ: usize = 128;
/// `snarkrs_ntt::bls12_381`'s fused block, on the scalar passes and on AVX-512 IFMA, and
/// the wide passes the IFMA transform fuses into one sweep at most (its `GROUP_MAX`).
const NTT_BLOCK: usize = 1 << 14;
const NTT_BLOCK_IFMA: usize = 1 << 12;
const NTT_GROUP_IFMA: u64 = 6;

fn signed_digit(v: u128, w: usize, c: u32) -> i32 {
    let off = w * c as usize;
    let b = if off >= 128 {
        0
    } else {
        ((v >> off) & ((1u128 << c) - 1)) as i32
    };
    let d = b - ((b >> (c - 1)) << c);
    let carry = if off == 0 || off > 128 {
        0
    } else {
        ((v >> (off - 1)) & 1) as i32
    };
    d + carry
}

fn window_copies(w: usize, c: u32) -> usize {
    let off = w * c as usize;
    1 << (c as usize - 1).saturating_sub(128usize.saturating_sub(off))
}

/// One on the scalar fill, whose windows are shared out in pieces and reduced once.
fn ranges(m: usize, c: u32, windows: usize, threads: usize) -> usize {
    if !ifma_fill() {
        return 1;
    }
    (2 * threads.max(1))
        .div_ceil(windows)
        .clamp(1, (m / (CHUNK_BUCKET_RATIO << (c - 1))).max(1))
}

/// Under `Work::Variable`, as the trace's MSMs run.
fn window_size(m: usize, threads: usize) -> u32 {
    let mut best = (4, u128::MAX);
    for c in 4..=MAX_WINDOW {
        let windows = RECODE_BITS.div_ceil(c as usize);
        let r = ranges(m, c, windows, threads);
        let buckets = BUCKET_WEIGHT * (1u128 << (c - 1)) * r as u128;
        let top = RECODE_BITS - (windows - 1) * c as usize;
        let cost = windows as u128 * (m as u128 + buckets) - ((m as u128) >> top);
        if cost < best.1 {
            best = (c, cost);
        }
    }
    best.0
}

/// Whether the CPU has AVX-512 IFMA, which the transform and the MSM fill then run on.
fn ifma_cpu() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512ifma");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Whether the MSMs take the IFMA fill, as `snarkrs_msm::bls12_381` decides it.
fn ifma_fill() -> bool {
    ifma_cpu() && std::env::var_os("G16_BLS_MSM_IFMA").is_none_or(|v| v != "0")
}

/// What one window over one range does in `BucketFill`, by its scheduling rules only.
#[derive(Default, Clone, Copy)]
struct Fill {
    /// Nonzero digits, each one insert.
    inserts: u64,
    /// Inserts that found the bucket empty: a copy, no arithmetic.
    first: u64,
    /// Batched affine additions (pending entries flushed).
    adds: u64,
    /// Flushes, one shared inversion each.
    rounds: u64,
    /// Inserts that found their bucket busy and waited a round.
    retries: u64,
    /// Retries that found it busy again past the half round allowed to wait another: an
    /// XYZZ madd into a side bucket.
    side_madds: u64,
    /// The same retries on the IFMA fill: sent to a spare affine row of the bucket, a
    /// first touch or one more batched addition, both counted above.
    spilled: u64,
    /// Spare rows made, each one more batched addition at the end.
    spare_rows: u64,
    /// Running sum: an XYZZ madd per occupied bucket ...
    sum_madds: u64,
    /// ... and an XYZZ addition per bucket, plus one per side bucket.
    sum_adds: u64,
    /// The scalar fill's running sum past 128 buckets, segmented: a batched affine addition
    /// per occupied bucket and one per group at most, the side buckets folded in first;
    /// `sum_madds` and `sum_adds` then count the segments' totals and their own sum.
    sum_affine: u64,
    /// Its steps, one shared inversion each.
    sum_rounds: u64,
}

impl Fill {
    fn add(&mut self, o: &Fill) {
        self.inserts += o.inserts;
        self.first += o.first;
        self.adds += o.adds;
        self.rounds += o.rounds;
        self.retries += o.retries;
        self.side_madds += o.side_madds;
        self.spilled += o.spilled;
        self.spare_rows += o.spare_rows;
        self.sum_madds += o.sum_madds;
        self.sum_adds += o.sum_adds;
        self.sum_affine += o.sum_affine;
        self.sum_rounds += o.sum_rounds;
    }

    /// `segmented_running_sum` over `n` buckets, `occupied` of them occupied, by its shape
    /// only: every segment's running sum is taken as occupied.
    fn running_sum(&mut self, n: usize, occupied: usize, group: usize) {
        if n <= REDUCE_XYZZ {
            self.sum_madds += occupied as u64;
            self.sum_adds += n.div_ceil(group) as u64;
            return;
        }
        let seg = 1usize << (n.next_power_of_two().trailing_zeros() / 2).saturating_sub(1);
        let k = n.div_ceil(seg);
        self.sum_affine += (occupied + n.div_ceil(group)) as u64;
        self.sum_rounds += seg as u64 + 1;
        self.sum_madds += k as u64;
        self.running_sum(k - 1, k - 1, (group / seg).max(1));
    }
}

fn replay(
    digits: impl Iterator<Item = usize>,
    n: usize,
    batch: usize,
    copies: usize,
    ifma: bool,
) -> Fill {
    let batch = batch.clamp(1, n.max(2) / 2);
    let mut f = Fill::default();
    // The buckets, then the spare rows as they are made.
    let mut occupied = vec![false; n];
    let mut busy = vec![false; n];
    let mut side = vec![false; n];
    // Per bucket, its spare rows.
    let mut spare: Vec<Vec<usize>> = vec![Vec::new(); if ifma { n } else { 0 }];
    let mut pending: Vec<usize> = Vec::with_capacity(batch * 2);
    let mut retry: Vec<usize> = Vec::new();
    let flush = |pending: &mut Vec<usize>, busy: &mut Vec<bool>, f: &mut Fill| {
        if pending.is_empty() {
            return;
        }
        f.rounds += 1;
        f.adds += pending.len() as u64;
        for &b in pending.iter() {
            busy[b] = false;
        }
        pending.clear();
    };
    let reschedule = |retry: &mut Vec<usize>,
                      keep: usize,
                      pending: &mut Vec<usize>,
                      occupied: &mut Vec<bool>,
                      busy: &mut Vec<bool>,
                      side: &mut Vec<bool>,
                      spare: &mut Vec<Vec<usize>>,
                      f: &mut Fill| {
        let mut kept = 0;
        retry.retain(|&b| {
            if !occupied[b] {
                occupied[b] = true;
            } else if !busy[b] {
                busy[b] = true;
                pending.push(b);
            } else if kept < keep {
                kept += 1;
                return true;
            } else if ifma {
                f.spilled += 1;
                // The newest row first, as `Fill::spill` walks them.
                match spare[b].iter().rev().find(|&&e| !busy[e]) {
                    Some(&e) => {
                        busy[e] = true;
                        pending.push(e);
                    }
                    None => {
                        spare[b].push(occupied.len());
                        occupied.push(true);
                        busy.push(false);
                        f.spare_rows += 1;
                    }
                }
            } else {
                side[b] = true;
                f.side_madds += 1;
            }
            false
        });
    };
    for b in digits {
        f.inserts += 1;
        if !occupied[b] {
            occupied[b] = true;
            f.first += 1;
            continue;
        }
        if busy[b] {
            f.retries += 1;
            retry.push(b);
            if retry.len() >= batch {
                flush(&mut pending, &mut busy, &mut f);
                reschedule(
                    &mut retry,
                    batch / 2,
                    &mut pending,
                    &mut occupied,
                    &mut busy,
                    &mut side,
                    &mut spare,
                    &mut f,
                );
            }
            continue;
        }
        busy[b] = true;
        pending.push(b);
        if pending.len() >= batch {
            flush(&mut pending, &mut busy, &mut f);
            reschedule(
                &mut retry,
                batch / 2,
                &mut pending,
                &mut occupied,
                &mut busy,
                &mut side,
                &mut spare,
                &mut f,
            );
        }
    }
    for keep in [batch / 2, 0] {
        flush(&mut pending, &mut busy, &mut f);
        reschedule(
            &mut retry,
            keep,
            &mut pending,
            &mut occupied,
            &mut busy,
            &mut side,
            &mut spare,
            &mut f,
        );
    }
    flush(&mut pending, &mut busy, &mut f);
    // `Fill::fold`: a spare row is one addition, a bucket's rows pair up round after round.
    f.adds += f.spare_rows;
    let longest = spare.iter().map(|s| s.len()).max().unwrap_or(0);
    f.rounds += (usize::BITS - longest.leading_zeros()) as u64;
    let live = occupied[..n].iter().filter(|&&o| o).count();
    let sides = side.iter().filter(|&&s| s).count() as u64;
    if ifma {
        f.sum_madds = live as u64;
        f.sum_adds = (n / copies) as u64 + sides;
    } else {
        f.sum_affine = sides;
        f.running_sum(n, live, copies);
    }
    f
}

/// One MSM's trace: the prescan, the plan, and the replayed fill summed over its tasks.
fn msm_counts(name: &str, g2: bool, infinity: &[bool], scalars: &[Fr], threads: usize) {
    let (mut zero, mut one, mut inf) = (0usize, 0usize, 0usize);
    let mut val: Vec<u128> = Vec::with_capacity(2 * scalars.len());
    for (s, &i) in scalars.iter().zip(infinity) {
        if i {
            inf += 1;
            continue;
        }
        if s.is_zero() {
            zero += 1;
            continue;
        }
        if s.is_one() {
            one += 1;
        }
        let (k1, k2) = glv::split(&s.into_bigint().0);
        if k1 != 0 {
            val.push(k1);
        }
        if k2 != 0 {
            val.push(k2);
        }
    }
    let nonzero = scalars.len() - zero - inf;
    let m = val.len();
    if m == 0 {
        println!("  {name}: no entries");
        return;
    }
    let c = window_size(m, threads);
    let windows = RECODE_BITS.div_ceil(c as usize);
    let r = ranges(m, c, windows, threads);
    let per = m.div_ceil(r);
    let nb = 1usize << (c - 1);
    let batch = BATCH.min(nb / 2);
    let tasks: Vec<(usize, usize)> = (0..windows)
        .flat_map(|w| (0..r).map(move |k| (w, k)))
        .collect();
    let fills: Vec<Fill> = tasks
        .par_iter()
        .map(|&(w, k)| {
            let lo = k * per;
            let hi = ((k + 1) * per).min(m);
            let copies = window_copies(w, c);
            let digits = val[lo..hi].iter().enumerate().filter_map(move |(i, &v)| {
                let d = signed_digit(v, w, c);
                (d != 0).then(|| (d.unsigned_abs() as usize - 1) * copies + (i & (copies - 1)))
            });
            replay(digits, nb, batch, copies, ifma_fill())
        })
        .collect();
    let mut t = Fill::default();
    let mut by_window = vec![Fill::default(); windows];
    for (f, &(w, _)) in fills.iter().zip(&tasks) {
        t.add(f);
        by_window[w].add(f);
    }
    // Field-op model, per F = Fq on G1 and Fq2 on G2, in Fq multiplies (S = M):
    // a batched affine add is 2M + 1S in F plus its share of the shared inversion, three Fq
    // multiplies on the norms (G2 also two norms, 2 Fq each, and inv_from_norm, 2 Fq).
    // XYZZ madd 8M + 2S, add 12M + 2S, dbl 6M + 4S (EFD xyzz), in F.
    let fqm = |f2: u64| if g2 { f2 } else { 1 };
    let (fm, fs) = (fqm(3), fqm(2)); // Fq multiplies per F mul and per F square
    let affine_add = 2 * fm + fs + 3 + if g2 { 4 + 2 } else { 0 };
    let madd = 8 * fm + 2 * fs;
    let xadd = 12 * fm + 2 * fs;
    let xdbl = 6 * fm + 4 * fs;
    let horner_dbl = (windows as u64 - 1) * c as u64;
    let combine_adds = (windows * r) as u64 + windows as u64;
    let fq_mults = (t.adds + t.sum_affine) * affine_add
        + (t.side_madds + t.sum_madds) * madd
        + (t.sum_adds + combine_adds) * xadd
        + horner_dbl * xdbl;
    // A bucket and a base slot: x and y, on the IFMA fill 8 radix-2^52 limbs of 8 B per Fq,
    // on the scalar one 6 limbs of 8 B.
    let fq = if ifma_fill() { 64 } else { 48 };
    let (row, layout) = (
        if g2 { 4 * fq } else { 2 * fq },
        if ifma_fill() {
            "IFMA rows"
        } else {
            "affine x, y"
        },
    );
    println!(
        "  {name}: bases {} (infinity {inf}), scalars zero {zero} one {one} other {}; \
         GLV entries {m} ({:.2} per nonzero scalar)",
        scalars.len(),
        nonzero - one,
        m as f64 / nonzero.max(1) as f64
    );
    println!(
        "    plan: c {c}, windows {windows}, ranges {r}, tasks {}, buckets/task {nb}, batch {batch}, \
         bucket table/task {} KiB ({layout})",
        windows * r,
        nb * row / 1024
    );
    println!(
        "    fill: inserts {} (first {} = {:.1}%), affine adds {}, inversion rounds {} \
         ({:.0} adds/round), retries {}, side madds {}, sent to spare rows {} ({} rows)",
        t.inserts,
        t.first,
        100.0 * t.first as f64 / t.inserts as f64,
        t.adds,
        t.rounds,
        t.adds as f64 / t.rounds.max(1) as f64,
        t.retries,
        t.side_madds,
        t.spilled,
        t.spare_rows
    );
    println!(
        "    running sum: affine adds {} in {} steps, madds {}, xyzz adds {}; combine adds {combine_adds}, Horner dbls {horner_dbl}",
        t.sum_affine, t.sum_rounds, t.sum_madds, t.sum_adds
    );
    let bw = |g: fn(&Fill) -> u64| {
        by_window
            .iter()
            .map(|f| {
                (100.0 * g(f) as f64 / f.inserts.max(1) as f64)
                    .round()
                    .to_string()
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!(
        "    by window, low to high, % of inserts: retries [{}], side madds or spare rows [{}]; top window holds {} bits",
        bw(|f| f.retries),
        bw(|f| f.side_madds + f.spilled),
        RECODE_BITS - (windows - 1) * c as usize
    );
    let scan_bytes = m as u64 * 20;
    println!(
        "    model Fq-mul equivalents: {:.1} M (fill {:.1} M, running sum {:.1} M); \
         GLV splits {nonzero}; bytes: base rows gathered {:.0} MiB ({} B/insert), \
         scan read {:.0} MiB ({} windows x {:.1} MiB)",
        fq_mults as f64 / 1e6,
        (t.adds * affine_add + t.side_madds * madd) as f64 / 1e6,
        (t.sum_affine * affine_add + t.sum_madds * madd + t.sum_adds * xadd) as f64 / 1e6,
        (t.inserts * row as u64) as f64 / (1 << 20) as f64,
        row,
        (scan_bytes * windows as u64) as f64 / (1 << 20) as f64,
        windows,
        scan_bytes as f64 / (1 << 20) as f64
    );
}

fn counts(pk: &ProvingKey<Bls12_381>, w: &[Fr], h: &[Fr]) {
    let threads = rayon::current_num_threads();
    let n = pk.domain_size;
    let log = n.trailing_zeros() as u64;
    println!(
        "trace: n_vars {}, n_public {}, domain 2^{log} = {n}, threads {threads}",
        pk.n_vars, pk.n_public
    );
    let (wz, wo) = (
        w.iter().filter(|x| x.is_zero()).count(),
        w.iter().filter(|x| x.is_one()).count(),
    );
    println!(
        "witness: zero {wz} ({:.1}%), one {wo} ({:.1}%), other {}",
        100.0 * wz as f64 / w.len() as f64,
        100.0 * wo as f64 / w.len() as f64,
        w.len() - wz - wo
    );
    println!("segment 0  gather A, B rows and C = A*B (par chunks of 1024 rows)");
    let mut total_mul = 0u64;
    for m in Matrix::BOTH {
        let i = m.index();
        let nnz = *pk.coeffs.row_ptr[i].last().unwrap() as usize;
        let (mut z, mut o) = (0, 0);
        for &s in &pk.coeffs.signal[i] {
            let x = &w[s as usize];
            if x.is_zero() {
                z += 1;
            } else if x.is_one() {
                o += 1;
            }
        }
        let muls = nnz - z - o;
        total_mul += muls as u64;
        println!(
            "  {:?}: nnz {nnz}, terms skipped (w=0) {z}, add only (w=1) {o}, Fr mul+add {muls}; \
             reads signal+value_id {} MiB, random witness reads {nnz} x 32 B",
            m,
            (nnz * 8) >> 20
        );
    }
    println!(
        "  Fr muls {} (+ {n} for C), writes 3 x {n} x 32 B = {} MiB",
        total_mul,
        (3 * n * 32) >> 20
    );
    // The transform's own choice: IFMA where the CPU has it.
    let ifma = ifma_cpu();
    let block = if ifma { NTT_BLOCK_IFMA } else { NTT_BLOCK };
    let wide = log.saturating_sub(block.trailing_zeros() as u64);
    // A scalar wide pass is a sweep of its own; the IFMA ones go several to a sweep.
    let sweeps = if ifma {
        wide.div_ceil(NTT_GROUP_IFMA)
    } else {
        wide
    };
    println!(
        "segment 1  3 x intt_coset_ntt in parallel (rayon::join), each n/2 log n inverse + n coset + n/2 log n forward butterflies"
    );
    // The scalar transform's coset table is two factors, one more multiply an element; the
    // IFMA one keeps the whole table.
    let coset = if ifma { 1 } else { 2 };
    println!(
        "  per vector ({}): butterflies {}, Fr muls {} (1 a butterfly + {coset} n coset), {} wide passes each way \
         in {} sweeps over {} MiB + 1 fused sweep in {}-element blocks, {} sweeps in all; traffic ~{} MiB per vector",
        if ifma { "AVX-512 IFMA" } else { "scalar" },
        n as u64 * log,
        n as u64 * log + coset * n as u64,
        wide,
        sweeps,
        (n * 32) >> 20,
        block,
        2 * sweeps + 1,
        ((2 * sweeps + 1) * 2 * n as u64 * 32) >> 20
    );
    println!(
        "  total Fr muls {}",
        3 * (n as u64 * log + coset * n as u64)
    );
    println!(
        "segment 2  pointwise H = A*B - C: {n} Fr muls, {} MiB read, {} MiB written",
        (3 * n * 32) >> 20,
        (n * 32) >> 20
    );
    // CpuBackend<Bls12_381>'s msm_threads: the joined MSMs plan for half the pool.
    let threads = threads.div_ceil(2);
    println!(
        "segment 3  four MSMs concurrently (rayon::join), each planned for half the pool \
         ({threads} threads):"
    );
    let inf = |q: &[snarkrs_field::bls12_381::G1Affine]| {
        q.iter().map(|p| p.is_zero()).collect::<Vec<_>>()
    };
    let private = &w[pk.n_public + 1..];
    msm_counts("A in G1", false, &inf(&pk.a_query), w, threads);
    msm_counts("B in G1", false, &inf(&pk.b_g1_query), w, threads);
    let inf2: Vec<bool> = pk.b_g2_query.iter().map(|p| p.is_zero()).collect();
    msm_counts("B in G2", true, &inf2, w, threads);
    let mut hl_inf = inf(&pk.h_query);
    hl_inf.extend(inf(&pk.l_query));
    let hl: Vec<Fr> = h.iter().chain(private).copied().collect();
    msm_counts(
        "H+L in G1 (merged, as proved)",
        false,
        &hl_inf,
        &hl,
        threads,
    );
    msm_counts("  H alone", false, &inf(&pk.h_query), h, threads);
    msm_counts("  L alone", false, &inf(&pk.l_query), private, threads);
    println!("segment 4  assemble: a few scalar muls and additions, constant in n");
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn segments(dir: &Path, pk: ProvingKey<Bls12_381>, pk2: ProvingKey<Bls12_381>, w: &[Fr]) {
    let rounds: usize = std::env::var("ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let start = Instant::now();
    let circuit = CpuBackend::<Bls12_381>::new().prepare(pk).unwrap();
    let prep = ms(start);
    let n = circuit.domain_size();
    let n_pub = circuit.n_public();
    let public = w[1..=n_pub].to_vec();
    let vk = VerifyingKey::<Bls12_381>::from_json(&dir.join("vkey.json")).unwrap();
    let mut t = StageTimings::default();
    let h = circuit
        .compute_h(w, &mut t)
        .unwrap()
        .to_host()
        .unwrap()
        .to_vec();

    let a = G1Bases::new(&pk2.a_query);
    let b1 = G1Bases::new(&pk2.b_g1_query);
    let b2 = G2Bases::new(&pk2.b_g2_query);
    let hl = G1Bases::from_parts(&[&pk2.h_query, &pk2.l_query]);
    let h_len = pk2.h_query.len();
    let private = &w[n_pub + 1..];
    let hl_scalars: Vec<Fr> = h.iter().chain(private).copied().collect();
    let domain = Domain::<Bls12_381>::new(n).unwrap();
    let ntt = CosetNtt::new(&domain, domain.proving_coset_shift().unwrap());
    let ntt_input: Vec<Fr> = (0..n as u64).map(|i| Fr::from(i * 7 + 3)).collect();
    drop(pk2);

    // CpuBackend<Bls12_381>'s msm_threads: an MSM alone is planned as the proof plans it.
    let planned = rayon::current_num_threads().div_ceil(2);
    let mut rng = StdRng::seed_from_u64(7);
    let names = [
        "prove", "ntt x1", "ntt x3", "msm A", "msm B1", "msm B2", "msm HL", "msm H", "msm L",
        "group", "grp A", "grp B1", "grp B2", "grp L", "sft H",
    ];
    let start = Instant::now();
    let c = ShiftedG1::window(h_len, rayon::current_num_threads());
    let shifted = ShiftedG1::new(hl.view(0..h_len), c);
    let shift = ms(start);
    let groups = Groups::of(w, |_, _| true).unwrap();
    let k = names.len();
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut stage: Vec<[f64; 5]> = Vec::new();
    let mut verified = 0usize;
    let run = |j: usize,
               rng: &mut StdRng,
               stage: &mut Vec<[f64; 5]>,
               verified: &mut usize|
     -> f64 {
        match j {
            0 => {
                let mut t = StageTimings::default();
                let s = Instant::now();
                let proof = prove::prove_unchecked(circuit.as_ref(), w, rng, &mut t).unwrap();
                let e = ms(s);
                verify::verify(&vk, &public, &proof).expect("proof does not verify");
                *verified += 1;
                if *verified == 1 {
                    if let Ok(out) = std::env::var("PROOF_OUT") {
                        let out = Path::new(&out);
                        std::fs::create_dir_all(out).unwrap();
                        std::fs::write(out.join("proof.json"), json::proof_to_string(&proof))
                            .unwrap();
                        std::fs::write(out.join("public.json"), json::public_to_string(&public))
                            .unwrap();
                    }
                }
                stage.push([
                    t.gather_us as f64 / 1e3,
                    t.ntt_us as f64 / 1e3,
                    t.pointwise_us as f64 / 1e3,
                    t.msm_us as f64 / 1e3,
                    t.assemble_us as f64 / 1e3,
                ]);
                e
            }
            1 => {
                let mut v = ntt_input.clone();
                let s = Instant::now();
                ntt.intt_coset_ntt(&mut v);
                ms(s)
            }
            2 => {
                let (mut x, mut y, mut z) =
                    (ntt_input.clone(), ntt_input.clone(), ntt_input.clone());
                let s = Instant::now();
                rayon::join(
                    || ntt.intt_coset_ntt(&mut x),
                    || rayon::join(|| ntt.intt_coset_ntt(&mut y), || ntt.intt_coset_ntt(&mut z)),
                );
                ms(s)
            }
            3 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_view_on(a.all(), w, Work::Variable, planned));
                ms(s)
            }
            4 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_view_on(b1.all(), w, Work::Variable, planned));
                ms(s)
            }
            5 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_view_on(b2.all(), w, Work::Variable, planned));
                ms(s)
            }
            6 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_view_on(
                    hl.all(),
                    &hl_scalars,
                    Work::Variable,
                    planned,
                ));
                ms(s)
            }
            7 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_view_on(
                    hl.view(0..h_len),
                    &h,
                    Work::Variable,
                    planned,
                ));
                ms(s)
            }
            8 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_view_on(
                    hl.view(h_len..hl.len()),
                    private,
                    Work::Variable,
                    planned,
                ));
                ms(s)
            }
            9 => {
                let s = Instant::now();
                let g = std::hint::black_box(Groups::of(w, |_, _| true).unwrap());
                let e = ms(s);
                drop(g);
                e
            }
            10 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_grouped_on(a.all(), &groups, 0, planned));
                ms(s)
            }
            11 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_grouped_on(b1.all(), &groups, 0, planned));
                ms(s)
            }
            12 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_grouped_on(b2.all(), &groups, 0, planned));
                ms(s)
            }
            13 => {
                let s = Instant::now();
                let _ = std::hint::black_box(msm_grouped_on(
                    hl.view(h_len..hl.len()),
                    &groups,
                    n_pub + 1,
                    planned,
                ));
                ms(s)
            }
            _ => {
                let Some(shifted) = &shifted else {
                    return 0.0;
                };
                let s = Instant::now();
                let _ = std::hint::black_box(msm_shifted(
                    hl.view(0..h_len),
                    shifted,
                    &h,
                    Work::Variable,
                ));
                ms(s)
            }
        }
    };
    // warm-up
    for j in 0..k {
        run(j, &mut rng, &mut stage, &mut verified);
    }
    stage.clear();
    for r in 0..rounds {
        for i in 0..k {
            let j = (r + i) % k;
            let e = run(j, &mut rng, &mut stage, &mut verified);
            times[j].push(e);
        }
    }
    println!(
        "{} (n {n}, prepare {prep:.0} ms, {rounds} rounds, threads {}, proofs verified {verified}, \
         {} nonzero witness entries in {} groups):",
        dir.display(),
        rayon::current_num_threads(),
        groups.members(),
        groups.len()
    );
    for j in 0..k {
        let v = &mut times[j];
        let med = median(v);
        println!(
            "  {:<8} median {:9.2} ms  min {:9.2}  max {:9.2}",
            names[j],
            med,
            v[0],
            v[v.len() - 1]
        );
    }
    if let Some(shifted) = &shifted {
        println!(
            "  H's shifted table: c {c}, {} MiB, built in {shift:.0} ms",
            shifted.bytes_held() >> 20
        );
    }
    let cols = ["gather", "ntt", "pointwise", "msm", "assemble"];
    let split: Vec<String> = (0..5)
        .map(|c| {
            let mut v: Vec<f64> = stage.iter().map(|s| s[c]).collect();
            format!("{} {:.2}", cols[c], median(&mut v))
        })
        .collect();
    println!("  prove stage medians (ms): {}", split.join("  "));
}

/// One BLS12-381 `intt_coset_ntt` against BN254's (`CpuNtt`, IFMA where the CPU has it) on
/// the same domain size, alone and three at once as stage 1 runs them, interleaved.
fn ntt_vs_bn254(log: u32) {
    let rounds: usize = std::env::var("ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(11);
    let n = 1usize << log;
    let bls_domain = Domain::<Bls12_381>::new(n).unwrap();
    let bls = CosetNtt::new(&bls_domain, bls_domain.proving_coset_shift().unwrap());
    let bls_in: Vec<Fr> = (0..n as u64).map(|i| Fr::from(i * 7 + 3)).collect();
    let bn_domain = Domain::<Bn254>::new(n).unwrap();
    let bn_shift = bn_domain.proving_coset_shift().unwrap();
    let bn = snarkrs_ntt::CpuNtt::new();
    bn.prepare_intt_coset_ntt(&bn_domain, bn_shift);
    let bn_in: Vec<snarkrs_field::Fr> = (0..n as u64)
        .map(|i| snarkrs_field::Fr::from(i * 7 + 3))
        .collect();
    let mut t = vec![Vec::new(); 4];
    for r in 0..=rounds {
        for i in 0..4 {
            let j = (r + i) % 4;
            let e = match j {
                0 => {
                    let mut v = bls_in.clone();
                    let s = Instant::now();
                    bls.intt_coset_ntt(&mut v);
                    ms(s)
                }
                1 => {
                    let (mut x, mut y, mut z) = (bls_in.clone(), bls_in.clone(), bls_in.clone());
                    let s = Instant::now();
                    rayon::join(
                        || bls.intt_coset_ntt(&mut x),
                        || {
                            rayon::join(
                                || bls.intt_coset_ntt(&mut y),
                                || bls.intt_coset_ntt(&mut z),
                            )
                        },
                    );
                    ms(s)
                }
                2 => {
                    let mut v = bn_in.clone();
                    let s = Instant::now();
                    bn.intt_coset_ntt(&bn_domain, &mut v, bn_shift);
                    ms(s)
                }
                _ => {
                    let (mut x, mut y, mut z) = (bn_in.clone(), bn_in.clone(), bn_in.clone());
                    let s = Instant::now();
                    rayon::join(
                        || bn.intt_coset_ntt(&bn_domain, &mut x, bn_shift),
                        || {
                            rayon::join(
                                || bn.intt_coset_ntt(&bn_domain, &mut y, bn_shift),
                                || bn.intt_coset_ntt(&bn_domain, &mut z, bn_shift),
                            )
                        },
                    );
                    ms(s)
                }
            };
            if r > 0 {
                t[j].push(e);
            }
        }
    }
    let names = ["bls12-381 x1", "bls12-381 x3", "bn254 x1", "bn254 x3"];
    println!(
        "intt_coset_ntt 2^{log}, {rounds} rounds, threads {}, bn254 IFMA {}:",
        rayon::current_num_threads(),
        bn.uses_ifma()
    );
    for (j, v) in t.iter_mut().enumerate() {
        println!("  {:<13} median {:8.2} ms", names[j], median(v));
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let first = args.next().expect("artifact directory, or `ntt LOG`");
    if first == "ntt" {
        ntt_vs_bn254(args.next().map_or(19, |v| v.parse().unwrap()));
        return;
    }
    let dir = std::path::PathBuf::from(first);
    let mode = args.next().unwrap_or_else(|| "both".into());
    let pk = || ProvingKey::<Bls12_381>::load_unchecked(&dir.join("circuit.zkey")).unwrap();
    let w = Witness::<Bls12_381>::load(&dir.join("circuit.wtns"))
        .unwrap()
        .0;
    if mode == "counts" || mode == "both" {
        let key = pk();
        let circuit = CpuBackend::<Bls12_381>::new().prepare(pk()).unwrap();
        let mut t = StageTimings::default();
        let h = circuit
            .compute_h(&w, &mut t)
            .unwrap()
            .to_host()
            .unwrap()
            .to_vec();
        drop(circuit);
        counts(&key, &w, &h);
    }
    if mode == "segments" || mode == "both" {
        segments(&dir, pk(), pk(), &w);
    }
}
