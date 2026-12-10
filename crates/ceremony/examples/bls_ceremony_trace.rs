//! BLS12-381's ceremony commands on the CPU as op counts per segment, and the segments
//! timed alone: the trace and the measurements of the intrinsic workflow.
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_trace -- counts POWER [R1CS]`
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_trace -- segments POWER DIR [R1CS] [REPS]`
//!
//! `counts` needs no file but the r1cs. The batched ladders ([`batch::mul_sums_in`]) are
//! replayed on the scalars each command gives them: the group FFT's twiddles exactly, the
//! key scaling on a random `tau`, `alpha` and `beta` (the scalars of a real contribution
//! are just as random), `zkey contribute` on one random `1/delta`, and setup on the r1cs'
//! own coefficients. A ladder count is affine doublings (`dbl`) and additions (`add`, the
//! first one into a sum a copy and not counted), the odd-multiple tables (`tdbl`, `tadd`),
//! endomorphism images (`endo`) and batched inversions (`inv`, one a round that has a
//! nonzero denominator). The MSMs and subgroup checks print their plans as the code makes
//! them for an 8-thread pool.
//!
//! `segments` times each segment alone over the pool, a median of `REPS` (default 5), on
//! the files a `cer.sh` round leaves in DIR: `pot_b.ptau` (one contribution and a beacon),
//! `pot_final.ptau` (prepared) and `c0.zkey`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use ark_ec::short_weierstrass::Affine;
use ark_ff::{Field, One, UniformRand, Zero};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use snarkrs_ceremony::bls::{self, BlsCeremony};
use snarkrs_ceremony::ptau::PtauOf;
use snarkrs_ceremony::r1cs::R1csOf;
use snarkrs_ceremony::setup::{process_constraints, SlotRange, S_C, S_H, ZKEY_MAGIC};
use snarkrs_ceremony::transcript::Transcript;
use snarkrs_ceremony::{phase1, Group, G1, G2};
use snarkrs_field::bls12_381::raw::{BlsField, RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr};
use snarkrs_field::DomainOf;
use snarkrs_formats::binfile::{self, BinFile};
use snarkrs_msm::bls12_381::batch::BatchCurve;
use snarkrs_msm::bls12_381::{BlsGroupFft, BlsKeyScale};

type C = Bls12_381;

/// The pool every plan below is made for, the c7i.2xlarge's.
const THREADS: usize = 8;

// ---------------------------------------------------------------------------
// Ladder replay
// ---------------------------------------------------------------------------

/// What one or more [`batch::mul_sums_in`] calls cost.
#[derive(Default, Clone, Copy, Debug)]
struct Ladder {
    calls: u64,
    terms: u64,
    sums: u64,
    steps: u64,
    tdbl: u64,
    tadd: u64,
    endo: u64,
    dbl: u64,
    add: u64,
    inv: u64,
}

impl std::ops::AddAssign for Ladder {
    fn add_assign(&mut self, o: Self) {
        self.calls += o.calls;
        self.terms += o.terms;
        self.sums += o.sums;
        self.steps += o.steps;
        self.tdbl += o.tdbl;
        self.tadd += o.tadd;
        self.endo += o.endo;
        self.dbl += o.dbl;
        self.add += o.add;
        self.inv += o.inv;
    }
}

impl std::ops::Mul<u64> for Ladder {
    type Output = Ladder;
    fn mul(self, m: u64) -> Ladder {
        Ladder {
            calls: self.calls * m,
            terms: self.terms * m,
            sums: self.sums * m,
            steps: self.steps * m,
            tdbl: self.tdbl * m,
            tadd: self.tadd * m,
            endo: self.endo * m,
            dbl: self.dbl * m,
            add: self.add * m,
            inv: self.inv * m,
        }
    }
}

impl std::iter::Sum for Ladder {
    fn sum<I: Iterator<Item = Ladder>>(it: I) -> Ladder {
        let mut t = Ladder::default();
        for l in it {
            t += l;
        }
        t
    }
}

impl Ladder {
    /// Fq multiplications under the model in the module doc of the results note: on G1 an
    /// affine dbl `2M + 2S` and add `2M + S`, each plus `3M` of its round's inversion; on G2
    /// the same in Fq2 (mul 3, sqr 2 Fq muls) plus `5M + 2S` of inversion share; an
    /// endomorphism image 1 (G1) or 4 (G2) Fq muls. Inversions are not in it.
    fn fq_mul(&self, g2: bool) -> u64 {
        let (dbl, add, endo) = if g2 {
            (10 + 7, 8 + 7, 4)
        } else {
            (4 + 3, 3 + 3, 1)
        };
        (self.dbl + self.tdbl) * dbl + (self.add + self.tadd) * add + self.endo * endo
    }

    fn print(&self, label: &str, g2: bool) {
        println!(
            "  {label:<36} calls {:>8} sums {:>10} terms {:>10} dbl {:>12} add {:>11} tdbl {:>9} tadd {:>10} endo {:>10} inv {:>9}  ~{:.1} M Fq-mul",
            self.calls,
            self.sums,
            self.terms,
            self.dbl,
            self.add,
            self.tdbl,
            self.tadd,
            self.endo,
            self.inv,
            self.fq_mul(g2) as f64 / 1e6
        );
    }
}

/// Positions past the top digit of a 128-bit part, as `batch` sizes them.
const DIGITS: usize = 130;
/// Odd multiples a part's table holds.
const TABLE: usize = 8;

/// `batch::wnaf_sparse`: the width-5 signed NAF's nonzero digits as `(position, digit)`.
fn wnaf(mut k: u128, mut f: impl FnMut(usize, i8)) -> usize {
    let (mut pos, mut len) = (0usize, 0);
    while k != 0 {
        let z = k.trailing_zeros();
        k >>= z;
        pos += z as usize;
        let m = (k & 31) as i8;
        let d = if m >= 16 { m - 32 } else { m };
        f(pos, d);
        len = pos + 1;
        k = if d >= 0 {
            k - d as u128
        } else {
            k + (-d) as u128
        };
        k >>= 1;
        pos += 1;
    }
    len
}

/// One `mul_sums_in` call over finite points: the sums end at `ends`, as there.
fn ladder<P: BatchCurve>(scalars: &[Fr], ends: &[usize]) -> Ladder {
    let n = ends.len();
    let m = scalars.len();
    let dims = P::DIMS;
    let mut owner = vec![0usize; m];
    let mut from = 0;
    for (i, &e) in ends.iter().enumerate() {
        owner[from..e].fill(i);
        from = e;
    }
    let mut cnt = vec![0u8; n * DIGITS];
    let mut need = vec![0usize; m];
    let mut steps = 0;
    let mut l = Ladder {
        calls: 1,
        sums: n as u64,
        ..Default::default()
    };
    for (u, k) in scalars.iter().enumerate() {
        let parts = P::split(k);
        let (mut len_max, mut top) = (0, 0u8);
        for &(part, _) in parts.iter().take(dims) {
            let o = owner[u] * DIGITS;
            let len = wnaf(part, |s, x| {
                cnt[o + s] += 1;
                top = top.max(x.unsigned_abs());
            });
            len_max = len_max.max(len);
        }
        if len_max > 0 {
            need[u] = top as usize / 2 + 1;
            l.terms += 1;
            steps = steps.max(len_max);
        }
    }
    // The tables: 2P, then one batched addition an entry, then the endomorphism images.
    let t = need.iter().filter(|&&e| e > 1).count() as u64;
    l.tdbl += t;
    l.inv += (t > 0) as u64;
    for e in 1..TABLE {
        let c = need.iter().filter(|&&x| x > e).count() as u64;
        if c == 0 {
            break;
        }
        l.tadd += c;
        l.inv += 1;
    }
    l.endo += need.iter().map(|&e| ((dims - 1) * e) as u64).sum::<u64>();
    l.steps = steps as u64;
    // The ladder: a doubling round of every sum already started, then as many addition
    // rounds as the step's busiest sum has digits; a sum's first digit is a copy.
    let mut started = vec![false; n];
    for s in (0..steps).rev() {
        let live = started.iter().filter(|&&b| b).count() as u64;
        l.dbl += live;
        l.inv += (live > 0) as u64;
        let (mut most, mut real0) = (0u8, false);
        for i in 0..n {
            let c = cnt[i * DIGITS + s];
            if c == 0 {
                continue;
            }
            if started[i] {
                l.add += c as u64;
                real0 = true;
            } else {
                l.add += c as u64 - 1;
                started[i] = true;
            }
            most = most.max(c);
        }
        l.inv += real0 as u64 + most.saturating_sub(1) as u64;
    }
    l
}

/// `bls::scale` over `n` points: tasks of 1024, `first * inc^i`.
fn key_scale<P: BatchCurve>(n: usize, first: Fr, inc: Fr) -> Ladder {
    (0..n.div_ceil(1024))
        .into_par_iter()
        .map(|k| {
            let len = 1024.min(n - k * 1024);
            let mut t = first * inc.pow([(k * 1024) as u64]);
            let ks: Vec<Fr> = (0..len)
                .map(|_| {
                    let s = t;
                    t *= inc;
                    s
                })
                .collect();
            let ends: Vec<usize> = (1..=len).collect();
            ladder::<P>(&ks, &ends)
        })
        .sum()
}

/// [`key_scale`] with one scalar for every point, as `zkey contribute` has it.
fn const_scale<P: BatchCurve>(n: usize, k: Fr, chunk: usize) -> Ladder {
    let mut total = Ladder::default();
    for start in (0..n).step_by(chunk) {
        let len = chunk.min(n - start);
        let full = (len / 1024) as u64;
        let ks = vec![k; 1024];
        let ends: Vec<usize> = (1..=1024).collect();
        total += ladder::<P>(&ks, &ends) * full;
        let tail = len % 1024;
        if tail > 0 {
            let ends: Vec<usize> = (1..=tail).collect();
            total += ladder::<P>(&ks[..tail], &ends);
        }
    }
    total
}

fn prev_power_of_two(x: usize) -> usize {
    1 << (usize::BITS - 1 - x.leading_zeros())
}

/// One group iFFT of `2^p` points as `bls::ifft` cuts it: the ladders, the `+-` pairs of
/// the shared-denominator butterflies and their inversion rounds, and the pass count.
#[derive(Default, Clone, Copy)]
struct Fft {
    ladder: Ladder,
    pairs: u64,
    pair_inv: u64,
    passes: u64,
    tasks: u64,
}

impl std::ops::AddAssign for Fft {
    fn add_assign(&mut self, o: Self) {
        self.ladder += o.ladder;
        self.pairs += o.pairs;
        self.pair_inv += o.pair_inv;
        self.passes += o.passes;
        self.tasks += o.tasks;
    }
}

fn fft<P: BatchCurve>(p: u32) -> Fft {
    let mut f = Fft::default();
    if p == 0 {
        return f;
    }
    let n = 1usize << p;
    let bits = p as usize;
    let domain = DomainOf::<C>::new(n).expect("a block of at most 2^32");
    let mut roots = vec![Fr::one(); bits + 1];
    roots[bits] = domain.group_gen_inv();
    for e in (1..bits).rev() {
        roots[e] = roots[e + 1].square();
    }
    let size_inv = domain.size_inv();
    if P::DIMS != 2 {
        for (e, w) in roots.iter().enumerate().skip(1) {
            f += radix2::<P>(n, e, *w, (e == bits).then_some(size_inv));
        }
        return f;
    }
    let mut e = 1;
    if bits % 2 == 1 {
        f += radix2::<P>(n, 1, roots[1], (bits == 1).then_some(size_inv));
        e = 2;
    }
    while e < bits {
        f += radix4::<P>(n, e, roots[e + 1], (e + 1 == bits).then_some(size_inv));
        e += 2;
    }
    f
}

/// `mix_pass`: tasks that are the same up to which points they hold are replayed once.
fn radix2<P: BatchCurve>(n: usize, exp: usize, w: Fr, scale: Option<Fr>) -> Fft {
    let per_group = 1usize << exp;
    let half = per_group >> 1;
    let fill = n / 2 / (4 * THREADS);
    let per_task = prev_power_of_two(fill.clamp(64, 1024));
    let task = |runs: &[(usize, usize)]| -> (Ladder, u64) {
        let mut ks = Vec::new();
        let mut los = 0;
        for &(len, first) in runs {
            let mut tw = w.pow([first as u64]);
            if let Some(s) = scale {
                tw *= s;
            }
            for _ in 0..len {
                if !tw.is_one() {
                    ks.push(tw);
                }
                tw *= w;
            }
            los += len;
        }
        if let Some(s) = scale {
            ks.extend(std::iter::repeat_n(s, los));
        }
        let ends: Vec<usize> = (1..=ks.len()).collect();
        (ladder::<P>(&ks, &ends), los as u64)
    };
    let mut f = Fft {
        passes: 1,
        ..Default::default()
    };
    if half <= per_task {
        let gpt = per_task / half;
        let slabs = n.div_ceil(per_group * gpt);
        let groups = (n / per_group).min(gpt);
        let runs = vec![(half, 0); groups];
        let (l, pairs) = task(&runs);
        f.ladder += l * slabs as u64;
        f.pairs += pairs * slabs as u64;
        f.pair_inv += slabs as u64;
        f.tasks += slabs as u64;
    } else {
        let groups = (n / per_group) as u64;
        let chunks = half / per_task;
        let l: Ladder = (0..chunks)
            .into_par_iter()
            .map(|c| task(&[(per_task, c * per_task)]).0)
            .sum();
        f.ladder += l * groups;
        f.pairs += (half as u64) * groups;
        f.pair_inv += chunks as u64 * groups;
        f.tasks += chunks as u64 * groups;
    }
    f
}

/// `mix_pass4`, the two passes at `exp` and `exp + 1` as one.
fn radix4<P: BatchCurve>(n: usize, exp: usize, w: Fr, scale: Option<Fr>) -> Fft {
    let h = 1usize << (exp - 1);
    let fill = n / 4 / (4 * THREADS);
    let per_task = prev_power_of_two(fill.clamp(64, 512));
    let i4 = w.pow([h as u64]);
    let s = scale.unwrap_or(Fr::one());
    let task = |runs: &[(usize, usize)]| -> (Ladder, u64) {
        let mut ks = Vec::new();
        let mut ends = Vec::new();
        let mut m = 0;
        for &(len, first) in runs {
            let mut v = w.pow([first as u64]);
            for _ in 0..len {
                let (v2, v3) = (v * v, v * v * v);
                if scale.is_some() {
                    ks.push(s);
                    ends.push(ks.len());
                }
                ks.push(s * v2);
                ends.push(ks.len());
                ks.extend([s * v, s * v3]);
                ends.push(ks.len());
                ks.extend([s * v * i4, -(s * v3 * i4)]);
                ends.push(ks.len());
                v *= w;
            }
            m += len;
        }
        (ladder::<P>(&ks, &ends), 3 * m as u64)
    };
    let mut f = Fft {
        passes: 2,
        ..Default::default()
    };
    if h <= per_task {
        let gpt = per_task / h;
        let slabs = n.div_ceil(4 * h * gpt);
        let groups = (n / (4 * h)).min(gpt);
        let runs = vec![(h, 0); groups];
        let (l, pairs) = task(&runs);
        f.ladder += l * slabs as u64;
        f.pairs += pairs * slabs as u64;
        f.pair_inv += 2 * slabs as u64;
        f.tasks += slabs as u64;
    } else {
        let groups = (n / (4 * h)) as u64;
        let chunks = h / per_task;
        let l: Ladder = (0..chunks)
            .into_par_iter()
            .map(|c| task(&[(per_task, c * per_task)]).0)
            .sum();
        f.ladder += l * groups;
        f.pairs += 3 * (h as u64) * groups;
        f.pair_inv += 2 * chunks as u64 * groups;
        f.tasks += chunks as u64 * groups;
    }
    f
}

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

/// `subgroup::shape` and what the check then does over `n` finite points.
fn subgroup_plan(n: usize) -> String {
    let mut best = (8u32, 1usize, u128::MAX);
    for c in 6..=16u32 {
        let windows = 64usize.div_ceil(c as usize);
        let chunks = (2 * THREADS)
            .div_ceil(windows)
            .clamp(1, n.div_ceil(1 << c).max(1));
        let cost = windows as u128 * (n as u128 + chunks as u128 * 2 * (2u128 << c));
        if cost < best.2 {
            best = (c, chunks, cost);
        }
    }
    let (c, chunks, _) = best;
    let windows = 64usize.div_ceil(c as usize);
    let inserts = (n as f64 * windows as f64 * (1.0 - 0.5f64.powi(c as i32))) as u64;
    format!(
        "on-curve {n}, c {c} windows {windows} chunks {chunks} bucket inserts ~{inserts} (affine, batched), fold {} XYZZ adds, {} single-point subgroup tests",
        windows * chunks * (2 << c),
        windows * c as usize
    )
}

/// `msm_view_on`'s plan for `m` GLV entries whose scalars have `bits` bits.
fn msm_plan(n: usize, bits: usize) -> String {
    // A scalar below lambda keeps only its first half.
    let m = if bits <= 127 { n } else { 2 * n };
    let ranges = |c: u32, windows: usize| -> usize {
        (2 * THREADS)
            .div_ceil(windows)
            .clamp(1, (m / (8 << (c - 1))).max(1))
    };
    let mut best = (4u32, u128::MAX);
    for c in 4..=16u32 {
        let windows = 129usize.div_ceil(c as usize);
        let cost =
            windows as u128 * (m as u128 + 4 * (1u128 << (c - 1)) * ranges(c, windows) as u128);
        if cost < best.1 {
            best = (c, cost);
        }
    }
    let c = best.0;
    let windows = 129usize.div_ceil(c as usize);
    let live = (bits.min(128) + 1).div_ceil(c as usize).min(windows);
    format!(
        "{n} bases, {m} entries, c {c}, {windows} windows ({live} with a nonzero digit), {} ranges, {} buckets a window-range",
        ranges(c, windows),
        1usize << (c - 1)
    )
}

// ---------------------------------------------------------------------------
// counts
// ---------------------------------------------------------------------------

fn counts(power: u32, r1cs: Option<&Path>) {
    let n = 1usize << power;
    let (sg1, sg2, scg1, scg2) = (96u64, 192u64, 48u64, 96u64);
    let g1_points = (2 * n - 1 + 2 * n) as u64;
    let g2_points = n as u64 + 1;
    let point_bytes = g1_points * sg1 + g2_points * sg2;
    let mut rng = ChaCha20Rng::seed_from_u64(power as u64);

    println!("# BLS12-381 ceremony trace, power {power} (n = 2^{power}), {THREADS} threads");
    println!(
        "points: G1 {g1_points} (tauG1 2n-1, alpha n, beta n), G2 {g2_points} (tauG2 n, betaG2 1)"
    );

    println!("\n## powersoftau new");
    println!("  write {point_bytes} B of the repeated generators (+ header), no point arithmetic");
    println!(
        "  first challenge: BLAKE2b-512 (blake2 crate) over {} B, serial, one thread",
        64 + point_bytes
    );

    println!("\n## powersoftau contribute / beacon (same work; beacon adds 2^exp SHA-256)");
    let tau = Fr::rand(&mut rng);
    let alpha = Fr::rand(&mut rng);
    let beta = Fr::rand(&mut rng);
    let calls = |pts: usize, group: usize| pts.div_ceil(group);
    let g1_group = 16 * ((1 << 20) / 96);
    let g2_group = 16 * ((1 << 20) / 192);
    println!(
        "  read + decode (Fq range check, no on-curve) {point_bytes} B; groups of {g1_group} G1 / {g2_group} G2 per KeyScale call: {} calls",
        calls(2 * n - 1, g1_group) + 2 * calls(n, g1_group) + calls(n, g2_group) + 1
    );
    for (label, pts, group) in [
        ("tauG1 subgroup check per call", 2 * n - 1, g1_group),
        ("tauG2 subgroup check per call", n, g2_group),
        ("alpha/beta G1 subgroup check per call", n, g1_group),
    ] {
        println!("  {label}: {}", subgroup_plan(group.min(pts)));
    }
    let mut g1l = key_scale::<g1::Config>(2 * n - 1, Fr::one(), tau);
    g1l += key_scale::<g1::Config>(n, alpha, tau);
    g1l += key_scale::<g1::Config>(n, beta, tau);
    let mut g2l = key_scale::<g2::Config>(n, Fr::one(), tau);
    g2l += key_scale::<g2::Config>(1, beta, tau);
    g1l.print("key scale G1 (4n-1 ladders)", false);
    g2l.print("key scale G2 (n+1 ladders)", true);
    println!(
        "  encode: {g1_points} G1 + {g2_points} G2 to LEM (copy) and compressed (x out of Montgomery, sign of y): {} from_montgomery",
        2 * g1_points + 4 * g2_points
    );
    println!(
        "  write {point_bytes} B; response hash: Transcript (own BLAKE2b) over {} B compressed, serial, in line",
        g1_points * scg1 + g2_points * scg2
    );
    println!(
        "  next challenge: read back {point_bytes} B, decode, uncompressed encode ({} from_montgomery), Transcript over {point_bytes} B, serial, in line",
        2 * g1_points + 4 * g2_points
    );

    println!("\n## powersoftau verify (unprepared part)");
    println!(
        "  first challenge (thread beside the rest): BLAKE2b over {} B",
        64 + point_bytes
    );
    for (label, pts) in [
        ("tauG1", 2 * n - 1),
        ("tauG2", n),
        ("alpha", n),
        ("beta", n),
    ] {
        let chunks = pts.div_ceil(1 << 16);
        println!(
            "  {label}: {chunks} chunks of 2^16: decode, uncompressed encode + Transcript, 2 MSMs of 32-bit scalars each: {}",
            msm_plan((1 << 16).min(pts) - 1, 32)
        );
    }
    println!("  plus 2^16-point GLV layout (Bases::new, one endomorphism a base) per MSM call; ~13 pairings (same_ratio)");

    println!(
        "\n## powersoftau verify (prepared part, verify_lagrange), per section: blocks 2^0..2^top"
    );
    for (label, top, g2) in [
        ("tauG1", power + 1, false),
        ("tauG2", power, true),
        ("alpha", power, false),
        ("beta", power, false),
    ] {
        let pts: u64 = (0..=top).map(|p| 1u64 << p).sum();
        println!(
            "  {label} ({}): {pts} raw bases in 32-bit MSMs, {pts} Fr NTT points ({} NTTs, largest 2^{top}), {pts} Lagrange bases subgroup-checked and in full-scalar MSMs; top block: raw {} | lagrange {} | check {}",
            if g2 { "G2" } else { "G1" },
            top + 1,
            msm_plan(1 << top.min(20), 32),
            msm_plan(1 << top.min(20), 255),
            subgroup_plan(1 << top)
        );
    }

    println!("\n## powersoftau prepare phase2 (group iFFT per block, all blocks of a section side by side)");
    let mut tot1 = Fft::default();
    let mut tot2 = Fft::default();
    for (label, top, is_g2, copies) in [
        ("tauG1 (12)", power + 1, false, 1u64),
        ("tauG2 (13)", power, true, 1),
        ("alpha, beta (14, 15), each", power, false, 2),
    ] {
        let mut sec = Fft::default();
        let mut topf = Fft::default();
        for p in 0..=top {
            let f = if is_g2 {
                fft::<g2::Config>(p)
            } else {
                fft::<g1::Config>(p)
            };
            if p == top {
                topf = f;
            }
            sec += f;
        }
        let have = if top > power {
            (1u64 << top) - 1
        } else {
            1 << top
        };
        println!(
            "  {label}: subgroup check of {have} points in chunks of 2^20 ({}), decode {} points, write {} points",
            subgroup_plan((have as usize).min(1 << 20)),
            (2u64 << top) - 1,
            (2u64 << top) - 1
        );
        sec.ladder.print(&format!("{label} ladders"), is_g2);
        println!(
            "  {label:<36} +- pairs {} (pair inv rounds {}), passes {}, tasks {}; top block 2^{top}: ladder {:.1} M Fq-mul, pairs {}, passes {}",
            sec.pairs,
            sec.pair_inv,
            sec.passes,
            sec.tasks,
            topf.ladder.fq_mul(is_g2) as f64 / 1e6,
            topf.pairs,
            topf.passes
        );
        for _ in 0..copies {
            if is_g2 {
                tot2 += sec;
            } else {
                tot1 += sec;
            }
        }
    }
    tot1.ladder.print("prepare G1 total ladders", false);
    tot2.ladder.print("prepare G2 total ladders", true);
    println!(
        "  +- pairs G1 {} G2 {} (each 4M + 2S in the group's field + inversion share)",
        tot1.pairs, tot2.pairs
    );
    println!(
        "  bytes: read {point_bytes} B + copy it verbatim, write {} B of Lagrange sections",
        ((2u64 << (power + 1)) - 1) * sg1
            + 2 * ((2u64 << power) - 1) * sg1
            + ((2u64 << power) - 1) * sg2
    );

    println!("\n## powersoftau truncate (all powers 1..{power}-1): copy only");
    let tb: u64 = (1..power)
        .map(|p| {
            let m = 1u64 << p;
            (2 * m - 1 + 2 * m) * sg1
                + (m + 1) * sg2
                + ((4 * m - 1) + 2 * (2 * m - 1)) * sg1
                + (2 * m - 1) * sg2
        })
        .sum();
    println!("  write ~{tb} B (+ headers and section 7)");

    if let Some(path) = r1cs {
        setup_counts(path);
    }
}

fn setup_counts(path: &Path) {
    let r1cs = R1csOf::<C>::open(path).expect("r1cs");
    let h = r1cs.header();
    let domain = h.domain_size();
    let acc = process_constraints::<C>(&r1cs, domain).expect("constraints");
    let n_vars = h.n_vars as u64;
    println!(
        "\n## groth16 setup {}: n_vars {} n_constraints {} n_public {} domain 2^{}",
        path.display(),
        h.n_vars,
        h.n_constraints,
        h.n_public(),
        domain.trailing_zeros()
    );
    println!(
        "  Lagrange blocks: Fq range check of {} coordinates, subgroup check of 3 x {domain} G1 + {domain} G2 ({} / {})",
        (3 * domain * 2 + domain * 4),
        subgroup_plan(domain),
        subgroup_plan(domain)
    );
    println!(
        "  H: decode {domain} odd elements of the 2^{} tauG1 Lagrange block, write {} B; H hash: {domain} G1 decodes x2, {domain} mixed subtractions, normalisation, uncompressed encode, csHash over {} B",
        domain.trailing_zeros() + 1,
        domain as u64 * 96,
        domain as u64 * 96
    );
    let mut cs_bytes = domain as u64 * 96;
    for (label, slots, is_g2) in [
        ("IC (3, G1)", acc.ic(), false),
        ("C (8, G1)", acc.c(), false),
        ("A (5, G1)", acc.a.all(), false),
        ("B1 (6, G1)", acc.b.all(), false),
        ("B2 (7, G2)", acc.b.all(), true),
    ] {
        let (l, unit, big, big_terms, terms, slots_n) = compose_cost(&r1cs, slots, is_g2);
        println!(
            "  {label}: {slots_n} slots, {terms} terms: {unit} +-1 terms (one XYZZ madd each), {big} slots / {big_terms} terms to the MSM"
        );
        l.print(&format!("{label} ladders"), is_g2);
        cs_bytes += slots_n as u64 * if is_g2 { 192 } else { 96 };
    }
    println!("  csHash: BLAKE2b (Transcript, own thread) over ~{cs_bytes} B (n_vars {n_vars})");

    let l_points = h.n_vars as usize - h.n_public() - 1;
    let k = Fr::rand(&mut ChaCha20Rng::seed_from_u64(9));
    println!(
        "\n## zkey contribute / beacon: sections 8 ({l_points} G1) and 9 ({domain} G1) times one 1/delta, chunks of 2^18: decode, subgroup check per chunk ({}), write {} B",
        subgroup_plan(domain.min(1 << 18)),
        (l_points + domain) as u64 * 96
    );
    let mut z = const_scale::<g1::Config>(l_points, k, 1 << 18);
    z += const_scale::<g1::Config>(domain, k, 1 << 18);
    z.print("key scale (constant scalar)", false);
    println!(
        "\n## zkey verify r1cs: the setup above with no H section, sections 3-7 compared (exact) or one MSM per section over the Lagrange bases (random), then the L check ({l_points} G1 MSM, random scalars: {}) and the H check ({domain} ptau differences, {})",
        msm_plan(l_points, 255),
        msm_plan(domain, 255)
    );
}

/// What `bls::compose` asks of one section: its ladders as the tasks batch them, the
/// `+-1` terms, and the slots big enough for an MSM.
fn compose_cost(
    r1cs: &R1csOf<C>,
    slots: SlotRange<'_>,
    g2: bool,
) -> (Ladder, u64, u64, u64, u64, usize) {
    let coef = |t: &snarkrs_ceremony::setup::PointTerm| match t.coef_ptr() {
        Some(p) => r1cs.coef(p).expect("coef"),
        None => Fr::one(),
    };
    let minus_one = -Fr::one();
    let (mut unit, mut big, mut big_terms, mut terms) = (0u64, 0u64, 0u64, 0u64);
    let mut tasks: Vec<(Vec<Fr>, Vec<usize>)> = vec![(Vec::new(), Vec::new())];
    let mut in_task = 0;
    for slot in slots.iter() {
        terms += slot.len() as u64;
        if slot.len() >= 256 {
            big += 1;
            big_terms += slot.len() as u64;
        } else {
            in_task += slot.len();
            let (ks, ends) = tasks.last_mut().unwrap();
            let start = ks.len();
            for t in slot {
                let k = coef(t);
                if k.is_zero() {
                    continue;
                }
                if k.is_one() || k == minus_one {
                    unit += 1;
                } else {
                    ks.push(k);
                }
            }
            let mut end = start;
            while end < ks.len() {
                end = (end + 16).min(ks.len());
                ends.push(end);
            }
        }
        if in_task >= 4096 {
            tasks.push((Vec::new(), Vec::new()));
            in_task = 0;
        }
    }
    let l: Ladder = tasks
        .par_iter()
        .filter(|(ks, _)| !ks.is_empty())
        .map(|(ks, ends)| {
            if g2 {
                ladder::<g2::Config>(ks, ends)
            } else {
                ladder::<g1::Config>(ks, ends)
            }
        })
        .sum();
    (l, unit, big, big_terms, terms, slots.len())
}

// ---------------------------------------------------------------------------
// segments
// ---------------------------------------------------------------------------

/// Median wall time in ms of `reps` runs of `f`, after one warm-up.
fn time(reps: usize, f: impl FnMut()) -> f64 {
    time_warm(reps, true, f)
}

/// [`time`], the warm-up only when `warm`: the group FFT's large blocks run for minutes.
fn time_warm(reps: usize, warm: bool, mut f: impl FnMut()) -> f64 {
    if warm {
        f();
    }
    let mut t: Vec<f64> = (0..reps)
        .map(|_| {
            let at = Instant::now();
            f();
            at.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    t[reps / 2]
}

fn row(label: &str, ms: f64) {
    println!("  {label:<58} {ms:>10.1} ms");
}

/// A section of `pot` read and decoded the way `process_section` groups it.
fn decode_groups<G: Group<C>>(
    pot: &PtauOf<C>,
    id: u32,
    n: usize,
    group: usize,
) -> Vec<Vec<Affine<G::Config>>> {
    (0..n)
        .step_by(group)
        .map(|s| pot.points::<G>(id, s, group.min(n - s)).expect("points"))
        .collect()
}

fn segments(power: u32, dir: &Path, r1cs: Option<&Path>, reps: usize) {
    let n = 1usize << power;
    let pot = PtauOf::<C>::open(&dir.join("pot_b.ptau")).expect("pot_b.ptau");
    let fin = PtauOf::<C>::open(&dir.join("pot_final.ptau")).expect("pot_final.ptau");
    let mut rng = ChaCha20Rng::seed_from_u64(7);
    let tau = Fr::rand(&mut rng);
    println!(
        "# segments, power {power}, {} threads, median of {reps}",
        rayon::current_num_threads()
    );

    println!("\n## field inversion, one thread, a dependent chain");
    let k = 1 << 12;
    let mut x = RawFq::ONE.add(RawFq::ONE);
    let inv = time(reps, || {
        for _ in 0..k {
            x = BlsField::inv(x.add(RawFq::ONE));
        }
        std::hint::black_box(x);
    });
    let mut y = RawFq2::ONE.add(RawFq2::ONE);
    let inv2 = time(reps, || {
        for _ in 0..k {
            y = BlsField::inv(y.add(RawFq2::ONE));
        }
        std::hint::black_box(y);
    });
    println!(
        "  Fq {:.0} ns, Fq2 {:.0} ns an inversion",
        inv * 1e6 / k as f64,
        inv2 * 1e6 / k as f64
    );

    println!("\n## new");
    row(
        "first challenge hash (blake2 crate, 1 thread)",
        time(reps, || {
            std::hint::black_box(phase1::first_challenge_hash_of::<C>(power));
        }),
    );

    println!("\n## contribute, by section (groups of 16 response chunks)");
    let g1_group = 16 * ((1 << 20) / 96);
    let g2_group = 16 * ((1 << 20) / 192);
    let secs: [(u32, usize, bool); 4] = [
        (2, 2 * n - 1, false),
        (3, n, true),
        (4, n, false),
        (5, n, false),
    ];
    let (mut dec, mut chk, mut sc, mut enc, mut rh, mut back, mut nh, mut wr) =
        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let tmp = dir.join("segments.tmp");
    for &(id, len, is_g2) in &secs {
        macro_rules! sec {
            ($G:ty, $sg:expr, $scg:expr, $group:expr, $apply:ident) => {{
                let d = time(reps, || {
                    std::hint::black_box(decode_groups::<$G>(&pot, id, len, $group));
                });
                let pts = decode_groups::<$G>(&pot, id, len, $group);
                let c = time(reps, || {
                    for g in &pts {
                        assert!(bls::first_outside(g).is_none());
                    }
                });
                let s = time(reps, || {
                    let mut t = Fr::one();
                    for g in &pts {
                        let mut g = g.clone();
                        BlsCeremony.$apply(&mut g, t, tau).expect("cpu");
                        t *= tau.pow([g.len() as u64]);
                        std::hint::black_box(&g);
                    }
                });
                let mut lem = vec![0u8; len * $sg];
                let mut comp = vec![0u8; len * $scg];
                let all: Vec<_> = pts.concat();
                let e = time(reps, || {
                    all.par_iter()
                        .zip(lem.par_chunks_exact_mut($sg))
                        .zip(comp.par_chunks_exact_mut($scg))
                        .for_each(|((p, l), c)| {
                            <$G as Group<C>>::encode_lem(p, l);
                            <$G as Group<C>>::encode_compressed(p, c);
                        });
                });
                let chunk = (1 << 20) / $sg;
                let h = time(reps, || {
                    let mut t = Transcript::new();
                    for c in comp.chunks(chunk * $scg) {
                        t.update(c);
                    }
                    std::hint::black_box(t.finalize());
                });
                let mut u = vec![0u8; len * $sg];
                let b = time(reps, || {
                    lem.par_chunks_exact($sg)
                        .zip(u.par_chunks_exact_mut($sg))
                        .for_each(|(src, dst)| {
                            let p = <$G as Group<C>>::decode_lem(src).expect("decode");
                            <$G as Group<C>>::encode_uncompressed(&p, dst);
                        });
                });
                let x = time(reps, || {
                    let mut t = Transcript::new();
                    for c in u.chunks((1 << 24) / $sg * $sg) {
                        t.update(c);
                    }
                    std::hint::black_box(t.finalize());
                });
                let w = time(reps, || {
                    std::fs::write(&tmp, &lem).expect("write");
                });
                let name = if is_g2 { "G2" } else { "G1" };
                println!(
                    "  section {id} ({len} {name}): decode {d:.1}, subgroup {c:.1}, key scale {s:.1}, encode {e:.1}, response hash {h:.1}, read-back convert {b:.1}, next hash {x:.1}, write {w:.1} ms"
                );
                dec += d;
                chk += c;
                sc += s;
                enc += e;
                rh += h;
                back += b;
                nh += x;
                wr += w;
            }};
        }
        if is_g2 {
            sec!(G2, 192, 96, g2_group, apply_key_g2);
        } else {
            sec!(G1, 96, 48, g1_group, apply_key_g1);
        }
    }
    let _ = std::fs::remove_file(&tmp);
    row("decode (all sections)", dec);
    row("subgroup check", chk);
    row("key scale", sc);
    row("encode LEM + compressed", enc);
    row("response hash (serial)", rh);
    row("read-back decode + uncompressed encode", back);
    row("next-challenge hash (serial)", nh);
    row("write (page cache)", wr);
    row("sum", dec + chk + sc + enc + rh + back + nh + wr);

    println!("\n## verify, unprepared part (chunks of 2^16)");
    let (mut vd, mut ve, mut vh, mut vm) = (0f64, 0f64, 0f64, 0f64);
    for &(id, len, is_g2) in &secs {
        macro_rules! vsec {
            ($G:ty, $sg:expr) => {{
                let d = time(reps, || {
                    for s in (0..len).step_by(1 << 16) {
                        std::hint::black_box(pot.points::<$G>(id, s, (1 << 16).min(len - s)).unwrap());
                    }
                });
                let chunks: Vec<_> = (0..len)
                    .step_by(1 << 16)
                    .map(|s| pot.points::<$G>(id, s, (1 << 16).min(len - s)).unwrap())
                    .collect();
                let mut u = vec![0u8; (1 << 16) * $sg];
                let mut us = Vec::new();
                let e = time(reps, || {
                    us.clear();
                    for b in &chunks {
                        let out = &mut u[..b.len() * $sg];
                        b.par_iter()
                            .zip(out.par_chunks_exact_mut($sg))
                            .for_each(|(p, dst)| <$G as Group<C>>::encode_uncompressed(p, dst));
                        us.push(out.to_vec());
                    }
                });
                let h = time(reps, || {
                    let mut t = Transcript::new();
                    for x in &us {
                        t.update(x);
                    }
                    std::hint::black_box(t.finalize());
                });
                let mut r = ChaCha20Rng::seed_from_u64(1);
                let scalars: Vec<Fr> = (0..1 << 16).map(|_| Fr::from(rand_chacha::rand_core::RngCore::next_u32(&mut r))).collect();
                let m = time(reps, || {
                    for b in &chunks {
                        if b.len() > 1 {
                            let k = &scalars[..b.len() - 1];
                            let _ = std::hint::black_box(bls::msm("msm", &BlsCeremony, &b[..b.len() - 1], k).unwrap());
                            let _ = std::hint::black_box(bls::msm("msm", &BlsCeremony, &b[1..], k).unwrap());
                        }
                    }
                });
                println!(
                    "  section {id} ({len}): decode {d:.1}, uncompressed encode {e:.1}, hash {h:.1}, 2 x 32-bit MSM {m:.1} ms"
                );
                vd += d;
                ve += e;
                vh += h;
                vm += m;
            }};
        }
        if is_g2 {
            vsec!(G2, 192);
        } else {
            vsec!(G1, 96);
        }
    }
    row("decode", vd);
    row("uncompressed encode", ve);
    row("next-challenge hash (serial)", vh);
    row("32-bit MSMs", vm);
    row(
        "sum (first challenge hash runs beside it)",
        vd + ve + vh + vm,
    );

    println!("\n## verify, prepared part (verify_lagrange)");
    for (raw_id, lag_id, top, is_g2) in [
        (2u32, 12u32, power + 1, false),
        (3, 13, power, true),
        (4, 14, power, false),
        (5, 15, power, false),
    ] {
        let (mut rm, mut nt, mut ck, mut lm, mut dd) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for p in 0..=top {
            let m = 1usize << p;
            let padded = raw_id == 2 && p == power + 1;
            let mut r = ChaCha20Rng::seed_from_u64(p as u64);
            let mut scalars: Vec<Fr> = (0..m)
                .map(|i| {
                    if padded && i == m - 1 {
                        Fr::zero()
                    } else {
                        Fr::from(rand_chacha::rand_core::RngCore::next_u32(&mut r))
                    }
                })
                .collect();
            let raw_len = if padded { m - 1 } else { m };
            macro_rules! blk {
                ($G:ty) => {{
                    dd += time(reps, || {
                        std::hint::black_box(fin.points::<$G>(raw_id, 0, raw_len).unwrap());
                        std::hint::black_box(fin.points::<$G>(lag_id, m - 1, m).unwrap());
                    });
                    let raw = fin.points::<$G>(raw_id, 0, raw_len).unwrap();
                    let lag = fin.points::<$G>(lag_id, m - 1, m).unwrap();
                    rm += time(reps, || {
                        let _ = std::hint::black_box(
                            bls::msm("msm", &BlsCeremony, &raw, &scalars[..raw_len]).unwrap(),
                        );
                    });
                    let domain = DomainOf::<C>::new(m).unwrap();
                    let mut t = scalars.clone();
                    nt += time(reps, || {
                        t.copy_from_slice(&scalars);
                        snarkrs_ceremony::ark::ntt(&mut t, domain.group_gen());
                    });
                    scalars.copy_from_slice(&t);
                    ck += time(reps, || assert!(bls::first_outside(&lag).is_none()));
                    lm += time(reps, || {
                        let _ = std::hint::black_box(snarkrs_msm::bls12_381::msm_affine(
                            &lag, &scalars,
                        ));
                    });
                }};
            }
            if is_g2 {
                blk!(G2);
            } else {
                blk!(G1);
            }
        }
        println!(
            "  section {lag_id} (blocks 2^0..2^{top}): decode {dd:.1}, raw 32-bit MSMs {rm:.1}, NTT {nt:.1}, subgroup check {ck:.1}, Lagrange full MSMs {lm:.1}, sum {:.1} ms",
            dd + rm + nt + ck + lm
        );
    }

    println!("\n## prepare, by section");
    // Past power 17 the blocks run for minutes: one cold run of each, no warm-up.
    let prep_reps = if power < 18 { reps.min(3) } else { 1 };
    for (id, top, is_g2) in [
        (2u32, power + 1, false),
        (3, power, true),
        (4, power, false),
        (5, power, false),
    ] {
        // Section 5 is section 4's work again; past power 17 it is left out.
        if id == 5 && power >= 18 {
            continue;
        }
        let have = if top > power {
            (1usize << top) - 1
        } else {
            1 << top
        };
        macro_rules! psec {
            ($G:ty, $lag:ident) => {{
                let pts = pot.points::<$G>(id, 0, have).unwrap();
                let ck = time(reps, || {
                    for c in pts.chunks(1 << 20) {
                        assert!(bls::first_outside(c).is_none());
                    }
                });
                let blocks: Vec<Vec<_>> = (0..=top)
                    .map(|p| {
                        let mut b = pts[..(1usize << p).min(have)].to_vec();
                        b.resize(1 << p, Affine::identity());
                        b
                    })
                    .collect();
                // Past power 17 only the top two blocks alone; the rest are 1/4 of the section.
                let from = if power < 18 { 0 } else { top as usize - 1 };
                let mut each = Vec::new();
                for b in &blocks[from..] {
                    each.push(time_warm(prep_reps, power < 18, || {
                        std::hint::black_box(BlsCeremony.$lag(b).unwrap());
                    }));
                }
                let together = time_warm(prep_reps, power < 18, || {
                    let out: Vec<_> = blocks.par_iter().map(|b| BlsCeremony.$lag(b).unwrap()).collect();
                    std::hint::black_box(out);
                });
                let top_out = BlsCeremony.$lag(&blocks[top as usize]).unwrap();
                let mut lem = vec![0u8; top_out.len() * <$G as Group<C>>::SG];
                let enc = time(reps, || {
                    top_out
                        .par_iter()
                        .zip(lem.par_chunks_exact_mut(<$G as Group<C>>::SG))
                        .for_each(|(p, l)| <$G as Group<C>>::encode_lem(p, l));
                });
                let sum: f64 = each.iter().sum();
                println!(
                    "  section {id} ({}, blocks 2^0..2^{top}): subgroup check {ck:.1}; transform alone, 2^{} down: {}; sum of those {sum:.1}; all blocks side by side {together:.1}; top block LEM encode {enc:.1} ms",
                    if is_g2 { "G2" } else { "G1" },
                    top,
                    each.iter().rev().take(6).map(|t| format!("{t:.1}")).collect::<Vec<_>>().join(", ")
                );
            }};
        }
        if is_g2 {
            psec!(G2, lagrange_g2);
        } else {
            psec!(G1, lagrange_g1);
        }
    }

    println!("\n## zkey contribute, sections 8 and 9 (chunks of 2^18)");
    let zk = BinFile::open(&dir.join("c0.zkey"), ZKEY_MAGIC, 2).expect("c0.zkey");
    let inv = Fr::rand(&mut rng);
    for id in [S_C, S_H] {
        let body = zk.unique_section(id).unwrap();
        let d = time(reps, || {
            for c in body.chunks((1 << 18) * 96) {
                std::hint::black_box(
                    binfile::decode_records(c, 96, Affine::identity(), |_, b| {
                        binfile::g1_of::<C>(b)
                    })
                    .unwrap(),
                );
            }
        });
        let pts: Vec<Vec<Affine<g1::Config>>> = body
            .chunks((1 << 18) * 96)
            .map(|c| {
                binfile::decode_records(c, 96, Affine::identity(), |_, b| binfile::g1_of::<C>(b))
                    .unwrap()
            })
            .collect();
        let c = time(reps, || {
            for p in &pts {
                assert!(bls::first_outside(p).is_none());
            }
        });
        let s = time(reps, || {
            for p in &pts {
                let mut p = p.clone();
                BlsCeremony.apply_key_g1(&mut p, inv, Fr::one()).unwrap();
                std::hint::black_box(p);
            }
        });
        println!(
            "  section {id} ({} points): decode {d:.1}, subgroup check {c:.1}, key scale {s:.1} ms",
            body.len() / 96
        );
    }

    if let Some(path) = r1cs {
        println!("\n## setup inputs (r1cs walk)");
        let r = R1csOf::<C>::open(path).expect("r1cs");
        let domain = r.header().domain_size();
        row(
            "process_constraints (both walks)",
            time(reps, || {
                std::hint::black_box(process_constraints::<C>(&r, domain).unwrap());
            }),
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let power: u32 = args.get(1).expect("POWER").parse().expect("POWER");
    match args.first().map(String::as_str) {
        Some("counts") => counts(power, args.get(2).map(Path::new)),
        Some("segments") => {
            let dir = PathBuf::from(args.get(2).expect("DIR"));
            let r1cs = args.get(3).filter(|a| !a.is_empty()).map(PathBuf::from);
            let reps = args.get(4).map_or(5, |r| r.parse().expect("REPS"));
            segments(power, &dir, r1cs.as_deref(), reps)
        }
        _ => panic!(
            "usage: bls_ceremony_trace counts POWER [R1CS] | segments POWER DIR [R1CS] [REPS]"
        ),
    }
}
