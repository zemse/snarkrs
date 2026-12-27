//! BLS12-381's ceremony commands on the CPU as op counts per segment, and the segments
//! timed alone: the trace and the measurements of the intrinsic workflow.
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_trace -- counts POWER [R1CS]`
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_trace -- segments POWER DIR [R1CS] [REPS]`
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_trace -- phase2-counts POWER R1CS`
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_trace -- phase2 POWER DIR R1CS [REPS]`
//!
//! `cargo run --release -p snarkrs-ceremony --example bls_ceremony_trace -- synth CONSTRAINTS OUT`
//!
//! `counts` needs no file but the r1cs. The batched ladders ([`batch::mul_sums_in`]) are
//! replayed on the scalars each command gives them: the group FFT's twiddles exactly, the
//! key scaling on a random `tau`, `alpha` and `beta` (the scalars of a real contribution
//! are just as random), `zkey contribute` on one random `1/delta`, and setup on the r1cs'
//! own coefficients. A ladder count is affine doublings (`dbl`) and additions (`add`, the
//! first one into a sum a copy and not counted), the odd-multiple tables (`tdbl`, `tadd`),
//! endomorphism images (`endo`) and batched inversions (`inv`, one a round that has a
//! nonzero denominator). Beside them, what the IFMA ladder (`ifma::ladder`) makes of the
//! same digits: its rounds (one inversion each), slope steps of eight lanes and how full
//! they are, and its table rounds. The MSMs and subgroup checks print their plans as the
//! code makes them for the pool the trace runs on.
//!
//! `phase2-counts` is the phase-2 part alone, in command order: setup's sections, `zkey
//! contribute`'s constant-time ladders (`batch::scale_secret_in`, whose work is a function
//! of the batch size, so one run on the generator gives it), `zkey beacon`'s public ones,
//! and `zkey verify`'s MSMs and subgroup checks.
//!
//! `segments` times each segment alone over the pool, a median of `REPS` (default 5), on
//! the files a `cer.sh` round leaves in DIR: `pot_b.ptau` (one contribution and a beacon),
//! `pot_final.ptau` (prepared) and `c0.zkey`. `phase2` does the same for the phase-2
//! commands on the files `p2.sh` leaves: `pot_final.ptau`, `c0.zkey` and `cb.zkey`, and
//! holds what it times to something else: the composed sections to `c0.zkey`'s, the secret
//! key scale to the public one, every multiexp to arkworks'.
//!
//! `synth` writes an r1cs with general coefficients, which the js_* circuits lack.
//!
//! `subgroup POWER DIR [REPS]` times the batched subgroup check alone, on prefixes of the
//! tauG1 and tauG2 Lagrange blocks of DIR's `pot_final.ptau` up to 2^POWER points.
//!
//! `intrinsics POWER [REPS]` times what phase 2 leans on beside the curve code: BLAKE2b
//! through `Transcript` (csHash) and through the `blake2` crate over 2^POWER x 96 B, and
//! ark's Fr batch inversion over 2^POWER elements, one thread and a 1024 a task on the pool.
//!
//! `sides PTAU THREADS [REPS]` times what a contribution does beside its key scale, a job
//! of 16 response chunks of each group at a time on a pool of THREADS (the command's own
//! is 4): decode, subgroup check, the two encodings, the response hash and the write, and
//! what its second pass does, the conversion and the next challenge's hash. PTAU is any
//! unprepared BLS12-381 file of power 15 or more.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ark_ec::short_weierstrass::Affine;
use ark_ec::AffineRepr;
use ark_ff::{BigInteger, Field, One, PrimeField, UniformRand, Zero};
use ark_std::rand::rngs::StdRng;
use ark_std::rand::SeedableRng;
use rayon::prelude::*;
use snarkrs_ceremony::bls::{self, BlsCeremony};
use snarkrs_ceremony::ptau::Ptau;
use snarkrs_ceremony::r1cs::R1cs;
use snarkrs_ceremony::setup::{
    g1_differences, process_constraints, SlotRange, S_C, S_H, ZKEY_MAGIC,
};
use snarkrs_ceremony::transcript::Transcript;
use snarkrs_ceremony::{phase1, CeremonyCurve, Group, G1, G2};
use snarkrs_field::bls12_381::point::GLV_LAMBDA;
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr};
use snarkrs_field::mont::MontField;
use snarkrs_field::Domain;
use snarkrs_formats::binfile::{self, BinFile};
use snarkrs_msm::bls12_381::batch::{self, BatchCurve, BatchState, SecretWork};
use snarkrs_msm::bls12_381::BlsGroupFft;
use snarkrs_msm::KeyScale;

type C = Bls12_381;

/// The pool every plan below is made for: this machine's, as the code reads it
/// (`RAYON_NUM_THREADS=8` gives the c7i.2xlarge's plans anywhere).
fn threads() -> usize {
    rayon::current_num_threads()
}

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
    /// The IFMA ladder's rounds past round 0, one inversion each.
    rounds: u64,
    /// Its slope steps, eight lanes each, and the lanes of them that hold a sum.
    vops: u64,
    lanes: u64,
    /// Its table rounds (one inversion each), slope steps and endomorphism steps.
    trounds: u64,
    tvops: u64,
    tendo: u64,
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
        self.rounds += o.rounds;
        self.vops += o.vops;
        self.lanes += o.lanes;
        self.trounds += o.trounds;
        self.tvops += o.tvops;
        self.tendo += o.tendo;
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
            rounds: self.rounds * m,
            vops: self.vops * m,
            lanes: self.lanes * m,
            trounds: self.trounds * m,
            tvops: self.tvops * m,
            tendo: self.tendo * m,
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
        println!(
            "  {:<36} IFMA: rounds {:>9} slope steps {:>11} lanes {:>12} ({:.1}% full) | tables: rounds {:>8} slope steps {:>9} endo steps {:>9}",
            "",
            self.rounds,
            self.vops,
            self.lanes,
            100.0 * self.lanes as f64 / (8 * self.vops).max(1) as f64,
            self.trounds,
            self.tvops,
            self.tendo
        );
    }
}

/// Positions past the top digit of a 128-bit part, as `batch` sizes them.
const DIGITS: usize = 130;
/// Odd multiples a part's table holds.
const TABLE: usize = 8;

/// `batch::wnaf_sparse`: the width-5 signed NAF's nonzero digits as `(position, digit)`.
fn wnaf(k: u128, f: impl FnMut(usize, i8)) -> usize {
    wnaf_w(k, 5, f)
}

/// `batch::wnaf_sparse_w`: the same at width `w`.
fn wnaf_w(mut k: u128, w: u32, mut f: impl FnMut(usize, i8)) -> usize {
    let (mut pos, mut len) = (0usize, 0);
    while k != 0 {
        let z = k.trailing_zeros();
        k >>= z;
        pos += z as usize;
        let m = (k & ((1 << w) - 1)) as i16;
        let d = (if m >= 1 << (w - 1) { m - (1 << w) } else { m }) as i8;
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
    ifma(&mut l, &cnt, &need, n, dims);
    l
}

/// What `ifma::ladder::run` makes of the same digits: sum `i`'s operation list is a
/// doubling for every step below its top one and an addition for every nonzero digit,
/// round `r` runs every list's `r`-th operation (round 0 a load, every later one a slope
/// step of eight lanes and one shared inversion), and the sums still running are a
/// prefix. The tables: a doubling round over the terms that need two entries or more,
/// then one addition round per further entry, and the endomorphism images of each entry
/// (`dims - 1` steps a group of eight).
fn ifma(l: &mut Ladder, cnt: &[u8], need: &[usize], n: usize, dims: usize) {
    let mut lens: Vec<u64> = (0..n)
        .map(|i| {
            let c = &cnt[i * DIGITS..(i + 1) * DIGITS];
            match c.iter().rposition(|&x| x > 0) {
                Some(top) => top as u64 + c.iter().map(|&x| x as u64).sum::<u64>(),
                None => 0,
            }
        })
        .collect();
    lens.sort_unstable_by(|a, b| b.cmp(a));
    let rounds = lens.first().copied().unwrap_or(0);
    let mut active = n;
    for r in 1..rounds {
        while lens[active - 1] <= r {
            active -= 1;
        }
        l.vops += active.div_ceil(8) as u64;
        l.lanes += active as u64;
    }
    l.rounds += rounds.saturating_sub(1);
    let over = |e: usize| need.iter().filter(|&&x| x > e).count();
    for e in 0..TABLE {
        let c = over(e);
        if c == 0 {
            break;
        }
        l.tendo += ((dims - 1) * c.div_ceil(8)) as u64;
        // Entry 0 is the point itself; the doubling round makes 2P for entry 1 onwards.
        if e == 1 {
            l.trounds += 1;
            l.tvops += c.div_ceil(8) as u64;
        }
        if e >= 1 {
            l.trounds += 1;
            l.tvops += c.div_ceil(8) as u64;
        }
    }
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
    /// G2's radix-4 butterflies: a `psi^3` each, on `P - Q`.
    turns: u64,
    passes: u64,
    tasks: u64,
}

impl std::ops::AddAssign for Fft {
    fn add_assign(&mut self, o: Self) {
        self.ladder += o.ladder;
        self.pairs += o.pairs;
        self.pair_inv += o.pair_inv;
        self.turns += o.turns;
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
    let domain = Domain::<C>::new(n).expect("a block of at most 2^32");
    let mut roots = vec![Fr::one(); bits + 1];
    roots[bits] = domain.group_gen_inv();
    for e in (1..bits).rev() {
        roots[e] = roots[e + 1].square();
    }
    let size_inv = domain.size_inv();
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
    let fill = n / 2 / (4 * threads());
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

/// `mix_pass4`, the two passes at `exp` and `exp + 1` as one: `butterflies4` on G1 (three
/// ladders a butterfly, `B` and `C` two terms each over the same two points, three `+-`
/// pairs), `butterflies4_psi` on G2 (three single ladders `A`, `P` and `Q`, four `+-`
/// pairs and one `psi^3`).
fn radix4<P: BatchCurve>(n: usize, exp: usize, w: Fr, scale: Option<Fr>) -> Fft {
    let psi = P::DIMS == 4;
    let h = 1usize << (exp - 1);
    let fill = n / 4 / (4 * threads());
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
                if psi {
                    ks.push(s * v);
                    ends.push(ks.len());
                    ks.push(s * v3);
                    ends.push(ks.len());
                } else {
                    ks.extend([s * v, s * v3]);
                    ends.push(ks.len());
                    ks.extend([s * v * i4, -(s * v3 * i4)]);
                    ends.push(ks.len());
                }
                v *= w;
            }
            m += len;
        }
        (ladder::<P>(&ks, &ends), m as u64)
    };
    // `+-` pairs a butterfly.
    let pm = if psi { 4 } else { 3 };
    let mut f = Fft {
        passes: 2,
        ..Default::default()
    };
    if h <= per_task {
        let gpt = per_task / h;
        let slabs = n.div_ceil(4 * h * gpt);
        let groups = (n / (4 * h)).min(gpt);
        let runs = vec![(h, 0); groups];
        let (l, m) = task(&runs);
        f.ladder += l * slabs as u64;
        f.pairs += pm * m * slabs as u64;
        f.pair_inv += 2 * slabs as u64;
        f.turns += u64::from(psi) * m * slabs as u64;
        f.tasks += slabs as u64;
    } else {
        let groups = (n / (4 * h)) as u64;
        let chunks = h / per_task;
        let l: Ladder = (0..chunks)
            .into_par_iter()
            .map(|c| task(&[(per_task, c * per_task)]).0)
            .sum();
        f.ladder += l * groups;
        f.pairs += pm * (h as u64) * groups;
        f.pair_inv += 2 * chunks as u64 * groups;
        f.turns += u64::from(psi) * (h as u64) * groups;
        f.tasks += chunks as u64 * groups;
    }
    f
}

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

/// The scalar check's `subgroup::shape` and what the check then does over `n` finite
/// points. The IFMA check picks its own window and chunks (`ifma::subgroup::shape`), a
/// plan per group that this does not print.
fn subgroup_plan(n: usize) -> String {
    let mut best = (8u32, 1usize, u128::MAX);
    for c in 6..=16u32 {
        let windows = 64usize.div_ceil(c as usize);
        let chunks = (2 * threads())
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

/// `msm_affine`'s plan for `n` bases whose scalars have `bits` bits: `msm_below_lambda`'s
/// under 128, a base an entry and the windows over `bits + 1` bits, `msm_view_on`'s from
/// there.
fn msm_plan(n: usize, bits: usize) -> String {
    // A uniform 128-bit scalar is above lambda with probability `1 - lambda / 2^128`,
    // 0.327, and one such sends the call to the GLV plan.
    let (m, recode) = match bits {
        0..=127 => (n, bits + 1),
        128 => (
            n + (n as f64 * (1.0 - GLV_LAMBDA as f64 / 2f64.powi(128))).round() as usize,
            129,
        ),
        _ => (2 * n, 129),
    };
    let ranges = |c: u32, windows: usize| -> usize {
        (2 * threads())
            .div_ceil(windows)
            .clamp(1, (m / (8 << (c - 1))).max(1))
    };
    let mut best = (4u32, u128::MAX);
    for c in 4..=16u32 {
        let windows = recode.div_ceil(c as usize);
        let buckets = 2 * (1u128 << (c - 1)) * ranges(c, windows) as u128;
        let top = recode - (windows - 1) * c as usize;
        let cost = windows as u128 * (m as u128 + buckets) - ((m as u128) >> top);
        if cost < best.1 {
            best = (c, cost);
        }
    }
    let c = best.0;
    let windows = recode.div_ceil(c as usize);
    format!(
        "{n} bases, {m} entries, c {c}, {windows} windows, {} ranges, {} buckets a window-range",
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
    let mut rng = StdRng::seed_from_u64(power as u64);

    println!(
        "# BLS12-381 ceremony trace, power {power} (n = 2^{power}), {} threads",
        threads()
    );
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
        "  +- pairs G1 {} G2 {} (each 4M + 2S in the group's field + inversion share); G2 psi^3 of P - Q {} (3 psi each)",
        tot1.pairs, tot2.pairs, tot2.turns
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

/// What [`batch::scale_secret_in`] does for one batch of `len` finite points: a function
/// of `len` alone, so one run on the generator gives it.
fn secret_batch<P: BatchCurve>(len: usize) -> SecretWork {
    let mut pts = vec![Affine::<P>::generator(); len];
    let mut r = StdRng::seed_from_u64(len as u64);
    let ks: Vec<Fr> = (0..len).map(|_| Fr::rand(&mut r)).collect();
    batch::scale_secret_in(&mut BatchState::default(), &mut pts, &ks)
}

/// `scale_secret` over `n` points taken `chunk` at a time, as `zkey contribute` calls it:
/// batches of 1024 within each chunk.
fn secret_scale<P: BatchCurve>(n: usize, chunk: usize) -> SecretWork {
    let mut t = SecretWork::default();
    let mut add = |w: SecretWork, k: u64| {
        t.ladders += w.ladders * k;
        t.rounds += w.rounds * k;
        t.doublings += w.doublings * k;
        t.additions += w.additions * k;
        t.lookups += w.lookups * k;
        t.redone += w.redone * k;
    };
    let full = secret_batch::<P>(1024);
    for start in (0..n).step_by(chunk) {
        let len = chunk.min(n - start);
        add(full, (len / 1024) as u64);
        if !len.is_multiple_of(1024) {
            add(secret_batch::<P>(len % 1024), 1);
        }
    }
    t
}

fn print_secret(label: &str, w: &SecretWork, batches: usize) {
    println!(
        "  {label:<36} batches {batches:>6} ladders {:>9} rounds {:>9} dbl {:>11} add {:>10} lookups (scan of 8) {:>10} redone {}",
        w.ladders, w.rounds, w.doublings, w.additions, w.lookups, w.redone
    );
}

fn setup_counts(path: &Path) {
    let r1cs = R1cs::<C>::open(path).expect("r1cs");
    let h = r1cs.header();
    let domain = h.domain_size();
    let acc = process_constraints::<C>(&r1cs, domain).expect("constraints");
    let n_vars = h.n_vars as usize;
    let n_public = h.n_public();
    let l_points = n_vars - n_public - 1;
    // Setup checks every row of the four Lagrange blocks against the subgroup.
    let rows = domain;
    let p = domain.trailing_zeros();
    println!(
        "\n## groth16 setup {}: n_vars {n_vars} n_constraints {} n_public {n_public} domain 2^{p}",
        path.display(),
        h.n_constraints,
    );
    println!("  segments in order; `|` is side by side (rayon::join), csHash on its own thread throughout");
    println!(
        "  1 open: r1cs and ptau mapped, header points (alpha, beta from sections 4, 5, betaG2), header hash of 6 points"
    );
    println!(
        "  2 r1cs walks (count, fill: {} constraints, coefficient section {} B) | Lagrange read: Fq range check of {} coordinates (4 blocks, {} B), subgroup check of all {rows} rows of each: 3 x {rows} G1 ({}) and {rows} G2 ({})",
        h.n_constraints,
        4 + acc_coefs(&r1cs) * 44,
        3 * domain * 2 + domain * 4,
        domain * (3 * 96 + 192),
        subgroup_plan(rows.min(1 << 21)),
        subgroup_plan(rows.min(1 << 21))
    );
    let mut sections = Vec::new();
    for (label, slots, is_g2) in [
        ("3 IC (G1)", acc.ic(), false),
        ("8 C (G1)", acc.c(), false),
        ("5 A (G1)", acc.a.all(), false),
        ("6 B1 (G1)", acc.b.all(), false),
        ("7 B2 (G2)", acc.b.all(), true),
    ] {
        sections.push((label, compose_cost(&r1cs, slots, is_g2), is_g2));
    }
    let print_section = |label: &str, c: &Compose, is_g2: bool| {
        println!(
            "  {label}: {} slots, {} terms: {} +-1 terms (one XYZZ madd each), {} ladder terms in {} sums over {} tasks, {} slots / {} terms to the MSM",
            c.slots, c.terms, c.unit, c.ladder.terms, c.ladder.sums, c.ladder.calls, c.big.len(), c.big.iter().map(|b| b.0).sum::<usize>()
        );
        for &(terms, bits) in &c.big {
            println!("    MSM slot: {}", msm_plan(terms, bits));
        }
        if c.ladder.calls > 0 {
            c.ladder.print(&format!("{label} ladders"), is_g2);
            c.coefs.print();
        }
        if c.named.sums + c.named.copies > 0 {
            c.named.print(&format!("{label} ladders"));
        }
        println!(
            "    out: {} points normalised (batched inversion), LEM encode {} B, csHash {} B (uncompressed)",
            c.slots,
            c.slots * if is_g2 { 192 } else { 96 },
            c.slots * if is_g2 { 192 } else { 96 }
        );
    };
    print_section(sections[0].0, &sections[0].1, false);
    println!(
        "  4 H: {domain} odd elements of the 2^{} tauG1 Lagrange block decoded, written ({} B)",
        p + 1,
        domain * 96
    );
    println!(
        "  5 H hash: {} chunks of {} points: 2 x decode from section 2, {} affine differences, an inversion a task of 1024, uncompressed encode, csHash {} B",
        domain.div_ceil(1 << 14).max(1),
        (domain - 1).min(1 << 14),
        domain,
        domain * 96
    );
    for (label, c, is_g2) in &sections[1..] {
        print_section(label, c, *is_g2);
    }
    let cs_bytes: usize = sections
        .iter()
        .map(|(_, c, g2)| c.slots * if *g2 { 192 } else { 96 })
        .sum::<usize>()
        + domain * 96;
    println!("  csHash total ~{cs_bytes} B (Transcript, one thread)");
    println!(
        "  zkey written: ~{} B (sections 3 to 9, through the staged file)",
        sections
            .iter()
            .map(|(_, c, g2)| c.slots * if *g2 { 192 } else { 96 })
            .sum::<usize>()
            + domain * 96
            + acc_coefs(&r1cs) * 44
    );
    let ladders: Ladder = sections.iter().filter(|s| !s.2).map(|s| s.1.ladder).sum();
    ladders.print("setup G1 ladders, all sections", false);
    sections[4].1.ladder.print("setup G2 ladders (B2)", true);

    let k = Fr::rand(&mut StdRng::seed_from_u64(9));
    let chunk = 1 << 18;
    let batches = |n: usize| -> usize {
        (0..n)
            .step_by(chunk)
            .map(|s| chunk.min(n - s).div_ceil(1024))
            .sum()
    };
    println!(
        "\n## zkey contribute: sections 3 to 7 copied, 8 ({l_points} G1) and 9 ({domain} G1) times one secret 1/delta, chunks of 2^18, the write of chunk i beside the scale of chunk i+1"
    );
    println!(
        "  per chunk: decode (Fq range check), subgroup check ({}), constant-time key scale, LEM encode and write; {} B in, {} B out",
        subgroup_plan(domain.min(chunk)),
        (l_points + domain) * 96,
        (l_points + domain) * 96
    );
    println!(
        "  header: delta_g1, delta_g2 times delta (ark), the contribution's key (3 G1 + 1 G2 products, hash to G2), 1/delta"
    );
    let mut sw = secret_scale::<g1::Config>(l_points, chunk);
    let h9 = secret_scale::<g1::Config>(domain, chunk);
    sw.ladders += h9.ladders;
    sw.rounds += h9.rounds;
    sw.doublings += h9.doublings;
    sw.additions += h9.additions;
    sw.lookups += h9.lookups;
    print_secret(
        "secret key scale (8 and 9)",
        &sw,
        batches(l_points) + batches(domain),
    );
    println!(
        "\n## zkey beacon: as zkey contribute with the public scalar (variable-time batched ladders, mul_sums_in), one call a 1024-point task"
    );
    let mut z = const_scale::<g1::Config>(l_points, k, chunk);
    z += const_scale::<g1::Config>(domain, k, chunk);
    z.print("public key scale (8 and 9)", false);

    println!(
        "\n## zkey verify r1cs: setup again into a comparing sink (no H section, no write), then the L and H checks"
    );
    println!("  1-3 as setup: open, r1cs walks (coefficient bytes compared) | Lagrange read with its subgroup checks; IC composed and compared (LEM encode)");
    println!("  5 H hash as setup");
    println!(
        "  C composed as setup, then per 2^18 chunk the L check: decode the final key's chunk, subgroup check of it ({}), 2 MSMs of 32-bit scalars (init and final, which check nothing: every scalar below lambda); whole: {} | {}",
        subgroup_plan(l_points.min(chunk)),
        msm_plan(l_points.min(chunk), 32),
        msm_plan(l_points, 32)
    );
    println!("  exact: A, B1, B2 composed as setup and compared (LEM encode); csHash over them");
    println!(
        "  random: lagrange_scalars (an r1cs walk, A and B rows) beside the reduction of the final key's A, B1 ({n_vars} G1 each) and B2 ({n_vars} G2): decode, on-curve, subgroup check ({}), MSM of 128-bit scalars ({}) with no second check, uncompressed encode, csHash",
        subgroup_plan(n_vars.min(1 << 20)),
        msm_plan(n_vars.min(1 << 20), 128)
    );
    println!(
        "  random: then 3 MSMs over the {domain} Lagrange bases with full-width scalars (A and B1 over tauG1, B2 over tauG2): {}, with no second check of the bases the Lagrange read checked",
        msm_plan(domain, 255)
    );
    println!(
        "  L pairing check (2 pairings); H check: {domain} random scalars below lambda, decode 2 x {} G1 of section 2, {} affine differences, on-curve, MSM with no subgroup check ({}); coset shift ({domain} Fr mul) and Fr NTT 2^{p} (ntt::bls12_381::coset_ntt); decode {domain} H points, subgroup check, MSM full width ({}); 2 pairings",
        domain - 1,
        domain - 1,
        msm_plan(domain - 1, 127),
        msm_plan(domain, 255)
    );
    println!(
        "  subgroup checks, each point once a command: exact {} G1 + {rows} G2 points, random {} G1 + {} G2 (the Lagrange read's 3 x {rows} G1 + {rows} G2, the final key's L and its D H points; random adds the final key's A, B1 and B2 in reduce, n_vars each; the H check's ptau differences and combine's Lagrange bases are not checked again)",
        3 * rows + domain + l_points,
        3 * rows + domain + l_points + 2 * n_vars,
        rows + n_vars
    );
}

fn acc_coefs(r1cs: &R1cs<C>) -> usize {
    let domain = r1cs.header().domain_size();
    let acc = process_constraints::<C>(r1cs, domain).expect("constraints");
    acc.a.all().iter().map(|s| s.len()).sum::<usize>()
        + acc.b.all().iter().map(|s| s.len()).sum::<usize>()
}

/// What `bls::compose` makes of one section.
struct Compose {
    ladder: Ladder,
    unit: u64,
    /// Slots of 256 terms or more: terms and the widest coefficient's bits.
    big: Vec<(usize, usize)>,
    terms: u64,
    slots: usize,
    coefs: Coefs,
    named: Named,
}

/// How a section's ladder terms (coefficient not 0, 1 or -1, slot under 256 terms) repeat.
#[derive(Default)]
struct Coefs {
    terms: u64,
    /// Terms left once the terms of a slot with one coefficient are one term on the sum of
    /// their bases, and once `k` and `-k` count as one coefficient too.
    merged: u64,
    merged_pm: u64,
    /// Slots with a ladder term, before and after the second merge.
    slots: u64,
    /// The largest number of terms a slot has under one coefficient (up to sign).
    widest: u64,
    /// Distinct coefficients in the section, and up to sign.
    distinct: u64,
    distinct_pm: u64,
    /// Distinct bases (block and element) among the ladder terms: within a task of 4,096
    /// terms summed over the tasks, and in the section.
    bases_task: u64,
    bases: u64,
    /// Terms by the bits of `min(k, r - k)`: up to 16, 32, 64, 128, 192, and more.
    bits: [u64; 6],
}

impl Coefs {
    fn print(&self) {
        let t = self.terms.max(1) as f64;
        println!(
            "    coefficients: {} ladder terms in {} slots; one term a coefficient a slot {} ({:.1}%), up to sign {} ({:.1}%), most terms under one {}; distinct in the section {} ({} up to sign)",
            self.terms,
            self.slots,
            self.merged,
            100.0 * self.merged as f64 / t,
            self.merged_pm,
            100.0 * self.merged_pm as f64 / t,
            self.widest,
            self.distinct,
            self.distinct_pm
        );
        println!(
            "    bases: {} distinct in the section ({:.2} terms a base), {} summed over the tasks ({:.2} terms a base a task); bits of min(k, r - k): <=16 {} <=32 {} <=64 {} <=128 {} <=192 {} more {}",
            self.bases,
            t / self.bases.max(1) as f64,
            self.bases_task,
            t / self.bases_task.max(1) as f64,
            self.bits[0],
            self.bits[1],
            self.bits[2],
            self.bits[3],
            self.bits[4],
            self.bits[5]
        );
    }
}

/// What `bls::compose_named` makes of one section, the path `groth16 setup` takes where
/// the CPU has AVX-512 IFMA (`batch::mul_sums_of_in`).
#[derive(Default, Clone, Copy)]
struct Named {
    tasks: u64,
    /// Slots that are one unit term (a copy), the sums left, and the sums a slot too long
    /// for its task was cut into.
    copies: u64,
    sums: u64,
    cut: u64,
    /// Terms with a ladder once a slot's terms of one coefficient are one term, the groups
    /// that made (each a sum of unit terms, once a task), and the unit terms.
    general: u64,
    groups: u64,
    unit: u64,
    /// Bases with a table of odd multiples, and the calls by window width, 5 to 8.
    tables: u64,
    width: [u64; 4],
    rounds: u64,
    vops: u64,
    lanes: u64,
    trounds: u64,
    tvops: u64,
    tendo: u64,
}

impl std::iter::Sum for Named {
    fn sum<I: Iterator<Item = Named>>(it: I) -> Named {
        let mut t = Named::default();
        for n in it {
            t.tasks += n.tasks;
            t.copies += n.copies;
            t.sums += n.sums;
            t.cut += n.cut;
            t.general += n.general;
            t.groups += n.groups;
            t.unit += n.unit;
            t.tables += n.tables;
            for (a, b) in t.width.iter_mut().zip(n.width) {
                *a += b;
            }
            t.rounds += n.rounds;
            t.vops += n.vops;
            t.lanes += n.lanes;
            t.trounds += n.trounds;
            t.tvops += n.tvops;
            t.tendo += n.tendo;
        }
        t
    }
}

impl Named {
    fn print(&self, label: &str) {
        println!(
            "  {label:<36} IFMA, named bases: tasks {} sums {} (+{} of cut slots, {} slots a copy) general terms {} in {} tables ({:.2} a table), {} merged groups, unit terms {}, calls at width 5..8 {:?}",
            self.tasks,
            self.sums,
            self.cut,
            self.copies,
            self.general,
            self.tables,
            self.general as f64 / self.tables.max(1) as f64,
            self.groups,
            self.unit,
            self.width
        );
        println!(
            "  {:<36} IFMA, named bases: rounds {:>9} slope steps {:>11} lanes {:>12} ({:.1}% full, {:.0} a round) | tables: rounds {:>8} slope steps {:>9} endo steps {:>9}",
            "",
            self.rounds,
            self.vops,
            self.lanes,
            100.0 * self.lanes as f64 / (8 * self.vops).max(1) as f64,
            self.lanes as f64 / self.rounds.max(1) as f64,
            self.trounds,
            self.tvops,
            self.tendo
        );
    }
}

/// One `batch::mul_sums_of_in` call as `ifma::ladder::mul_sums_of` runs it: `which` and
/// `ks` the terms, `ends` the sums, `m` bases.
fn named_call<P: BatchCurve>(n: &mut Named, m: usize, which: &[u32], ks: &[Fr], ends: &[usize]) {
    let dims = P::DIMS;
    let minus_one = -Fr::one();
    let unit = |k: &Fr| k.is_one() || *k == minus_one;
    let mut has = vec![false; m];
    let (mut terms, mut tables) = (0usize, 0usize);
    for (&t, k) in which.iter().zip(ks) {
        if !k.is_zero() && !unit(k) {
            terms += 1;
            tables += usize::from(!has[t as usize]);
            has[t as usize] = true;
        }
    }
    let entry = 100 + (dims - 1) * if dims == 2 { 30 } else { 45 };
    let row = if dims == 2 { 128 } else { 256 };
    let cost = |w: u32| terms * 25_600 / (w as usize + 1) + (tables << (w - 2)) * entry;
    let fits = |w: u32| (m * dims * row) << (w - 2) <= 32 << 20;
    let w = (5..=8)
        .filter(|&w| w == 5 || fits(w))
        .min_by_key(|&w| cost(w))
        .unwrap_or(5);
    n.width[w as usize - 5] += 1;
    n.tables += tables as u64;
    // Per base: the entries it needs and the parts a digit falls in.
    let mut need = vec![0usize; m];
    let mut parts = vec![0usize; m];
    let mut lens = Vec::with_capacity(ends.len());
    let mut from = 0;
    for &to in ends {
        let (mut digits, mut steps) = (0u64, 0usize);
        for u in from..to {
            let t = which[u] as usize;
            if ks[u].is_zero() {
                continue;
            }
            if ks[u] == minus_one {
                digits += 1;
                steps = steps.max(1);
                need[t] = need[t].max(1);
                parts[t] = parts[t].max(1);
                continue;
            }
            for (d, &(part, _)) in P::split(&ks[u]).iter().enumerate().take(dims) {
                let mut top = 0u8;
                let len = wnaf_w(part, w, |_, x| {
                    digits += 1;
                    top = top.max(x.unsigned_abs());
                });
                steps = steps.max(len);
                need[t] = need[t].max(top as usize / 2 + 1);
                if len > 0 {
                    parts[t] = parts[t].max(d + 1);
                }
            }
        }
        if steps > 0 {
            lens.push(digits + steps as u64 - 1);
        }
        from = to;
    }
    lens.sort_unstable_by(|a, b| b.cmp(a));
    for pass in lens.chunks(1024) {
        let mut active = pass.len();
        for r in 1..pass[0] {
            while pass[active - 1] <= r {
                active -= 1;
            }
            n.vops += active.div_ceil(8) as u64;
            n.lanes += active as u64;
        }
        n.rounds += pass[0] - 1;
    }
    // The tables: groups of eight bases, most entries first; a group's rows go to every
    // part one of its bases reads.
    let mut order: Vec<usize> = (0..m).filter(|&t| need[t] > 0).collect();
    order.sort_by_key(|&t| std::cmp::Reverse(need[t]));
    for e in 0..1usize << (w - 2) {
        let groups = order.chunks(8).filter(|g| g.iter().any(|&t| need[t] > e));
        let (mut count, mut endo) = (0u64, 0u64);
        for g in groups {
            count += 1;
            endo += g.iter().map(|&t| parts[t]).max().unwrap_or(1).max(1) as u64 - 1;
        }
        if count == 0 {
            break;
        }
        n.tendo += endo;
        // Entry 0 is the point itself; the doubling round makes 2P for entry 1 onwards.
        let rounds = match e {
            0 => 0,
            1 => 2,
            _ => 1,
        };
        n.trounds += rounds;
        n.tvops += rounds * count;
    }
}

/// `bls::compose_named` over one section: tasks of 1,024 slots or 16,384 G1 terms (4,096
/// G2), a slot one sum unless it is one unit term or long enough in its task to be cut.
fn named_cost(r1cs: &R1cs<C>, slots: SlotRange<'_>, g2: bool) -> Named {
    let coef = |t: &snarkrs_ceremony::setup::PointTerm| match t.coef_ptr() {
        Some(p) => r1cs.coef(p).expect("coef"),
        None => Fr::one(),
    };
    let minus_one = -Fr::one();
    let task_terms = if g2 { 4096 } else { 16384 };
    let mut tasks = Vec::new();
    let (mut from, mut terms) = (0, 0);
    for (i, slot) in slots.iter().enumerate() {
        if slot.len() < 256 {
            terms += slot.len();
        }
        if i + 1 - from >= 1024 || terms >= task_terms || i + 1 == slots.len() {
            tasks.push(from..i + 1);
            (from, terms) = (i + 1, 0);
        }
    }
    tasks
        .into_par_iter()
        .map(|range| {
            let mut n = Named {
                tasks: 1,
                ..Default::default()
            };
            let ops = |k: &Fr| if k.is_one() || *k == minus_one { 1 } else { 40 };
            let mut ids = HashMap::new();
            let mut groups: HashMap<Vec<u32>, u32> = HashMap::new();
            let (mut group_which, mut group_ends) = (Vec::new(), Vec::new());
            let (mut which, mut ks, mut ends) = (Vec::<u32>::new(), Vec::new(), Vec::new());
            for slot in slots.sub(range).iter() {
                if slot.len() >= 256 {
                    continue;
                }
                let start = which.len();
                for t in slot {
                    let k = coef(t);
                    let next = ids.len() as u32;
                    let id = *ids.entry((t.tag() as u8, t.index())).or_insert(next);
                    if !k.is_zero() {
                        which.push(id);
                        ks.push(k);
                    }
                }
                if which.len() == start + 1 && ops(&ks[start]) == 1 {
                    n.copies += 1;
                    which.truncate(start);
                    ks.truncate(start);
                }
                // The terms of one coefficient, up to sign, are one term on a group.
                let mut by: HashMap<_, Vec<usize>> = HashMap::new();
                for (u, k) in ks.iter().enumerate().skip(start) {
                    if ops(k) != 1 {
                        let key = k.into_bigint().min((-*k).into_bigint());
                        by.entry(key).or_default().push(u);
                    }
                }
                for members in by.into_values().filter(|v| v.len() > 1) {
                    let mut key: Vec<u32> = members
                        .iter()
                        .map(|&u| which[u] | u32::from(ks[u] != ks[members[0]]) << 31)
                        .collect();
                    key.sort_unstable_by_key(|t| t & !(1 << 31));
                    if key[0] >> 31 != 0 {
                        key.iter_mut().for_each(|t| *t ^= 1 << 31);
                    }
                    let next = groups.len() as u32;
                    let id = *groups.entry(key.clone()).or_insert_with(|| {
                        group_which.extend(key.iter().map(|t| t & !(1 << 31)));
                        group_ends.push(group_which.len());
                        next
                    });
                    which[members[0]] = 1 << 31 | id;
                    for &u in &members[1..] {
                        ks[u] = Fr::zero();
                    }
                }
                let mut to = start;
                for u in start..which.len() {
                    if !ks[u].is_zero() {
                        (which[to], ks[to]) = (which[u], ks[u]);
                        to += 1;
                    }
                }
                which.truncate(to);
                ks.truncate(to);
                ends.push(which.len());
            }
            let bases = ids.len();
            n.groups = groups.len() as u64;
            if !group_ends.is_empty() {
                let units = vec![Fr::one(); group_which.len()];
                if g2 {
                    named_call::<g2::Config>(&mut n, bases, &group_which, &units, &group_ends);
                } else {
                    named_call::<g1::Config>(&mut n, bases, &group_which, &units, &group_ends);
                }
            }
            for t in which.iter_mut().filter(|t| **t >> 31 != 0) {
                *t = bases as u32 + (*t & !(1 << 31));
            }
            n.general = ks.iter().filter(|k| ops(k) != 1).count() as u64;
            n.unit = ks.len() as u64 - n.general;
            let weigh = |r: std::ops::Range<usize>| ks[r].iter().map(ops).sum::<usize>();
            let mut weights: Vec<usize> = (0..ends.len())
                .map(|k| weigh(if k == 0 { 0 } else { ends[k - 1] }..ends[k]))
                .collect();
            // `bls::longest_sum`: a round costs 48 G1 lane operations (20 of G2's), a cut
            // the second sum's doublings.
            let (round, cut) = if g2 { (20, 63) } else { (48, 127) };
            weights.sort_unstable_by(|a, b| b.cmp(a));
            let top = &weights[..weights.len().min(256)];
            let cost = |at: usize| {
                let most = top[at].max(1);
                round * most
                    + cut
                        * top[..at]
                            .iter()
                            .map(|w| w.saturating_sub(1) / most)
                            .sum::<usize>()
            };
            let most = (0..top.len())
                .min_by_key(|&at| cost(at))
                .map_or(usize::MAX, |at| top[at].max(1));
            let (mut sum_ends, mut joined, mut join_ends) = (Vec::new(), 0usize, Vec::new());
            let mut start = 0;
            for &end in &ends {
                let (first, mut weight) = (sum_ends.len(), 0);
                for (u, k) in ks.iter().enumerate().take(end).skip(start) {
                    weight += ops(k);
                    if weight >= most && u + 1 < end {
                        sum_ends.push(u + 1);
                        weight = 0;
                    }
                }
                if end > start {
                    sum_ends.push(end);
                }
                if sum_ends.len() - first > 1 {
                    joined += sum_ends.len() - first;
                    join_ends.push(joined);
                }
                start = end;
            }
            n.sums = sum_ends.len() as u64 - joined as u64 + join_ends.len() as u64;
            n.cut = joined as u64;
            let m = bases + groups.len();
            if g2 {
                named_call::<g2::Config>(&mut n, m, &which, &ks, &sum_ends);
            } else {
                named_call::<g1::Config>(&mut n, m, &which, &ks, &sum_ends);
            }
            if joined > 0 {
                let which: Vec<u32> = (0..joined as u32).collect();
                let units = vec![Fr::one(); joined];
                if g2 {
                    named_call::<g2::Config>(&mut n, joined, &which, &units, &join_ends);
                } else {
                    named_call::<g1::Config>(&mut n, joined, &which, &units, &join_ends);
                }
            }
            n
        })
        .sum()
}

/// What `bls::compose` asks of one section off that path (`compose_tasks`): its ladders
/// as the tasks batch them, the `+-1` terms, and the slots big enough for an MSM.
fn compose_cost(r1cs: &R1cs<C>, slots: SlotRange<'_>, g2: bool) -> Compose {
    let coef = |t: &snarkrs_ceremony::setup::PointTerm| match t.coef_ptr() {
        Some(p) => r1cs.coef(p).expect("coef"),
        None => Fr::one(),
    };
    let minus_one = -Fr::one();
    let (mut unit, mut terms) = (0u64, 0u64);
    let mut big = Vec::new();
    let mut tasks: Vec<(Vec<Fr>, Vec<usize>)> = vec![(Vec::new(), Vec::new())];
    let mut in_task = 0;
    let mut coefs = Coefs::default();
    let base_of = |t: &snarkrs_ceremony::setup::PointTerm| (t.tag() as u8, t.index());
    let up_to_sign = |k: Fr| k.into_bigint().min((-k).into_bigint());
    let (mut all, mut all_pm) = (HashSet::new(), HashSet::new());
    let (mut bases, mut bases_task) = (HashSet::new(), HashSet::new());
    for slot in slots.iter() {
        terms += slot.len() as u64;
        if slot.len() < 256 {
            let (mut by, mut by_pm) = (HashMap::new(), HashMap::new());
            for t in slot {
                let k = coef(t);
                if k.is_zero() || k.is_one() || k == minus_one {
                    continue;
                }
                let pm = up_to_sign(k);
                *by.entry(k).or_insert(0u64) += 1;
                *by_pm.entry(pm).or_insert(0u64) += 1;
                all.insert(k);
                all_pm.insert(pm);
                bases.insert(base_of(t));
                bases_task.insert(base_of(t));
                let bits = pm.num_bits();
                coefs.bits[[16, 32, 64, 128, 192]
                    .iter()
                    .position(|&b| bits <= b)
                    .unwrap_or(5)] += 1;
            }
            coefs.terms += by.values().sum::<u64>();
            coefs.merged += by.len() as u64;
            coefs.merged_pm += by_pm.len() as u64;
            coefs.slots += !by.is_empty() as u64;
            coefs.widest = coefs.widest.max(by_pm.values().copied().max().unwrap_or(0));
        }
        if slot.len() >= 256 {
            let bits = slot
                .iter()
                .map(|t| coef(t).into_bigint().num_bits() as usize)
                .max()
                .unwrap_or(0);
            big.push((slot.len(), bits));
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
            coefs.bases_task += bases_task.len() as u64;
            bases_task.clear();
        }
    }
    coefs.bases_task += bases_task.len() as u64;
    coefs.bases = bases.len() as u64;
    coefs.distinct = all.len() as u64;
    coefs.distinct_pm = all_pm.len() as u64;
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
    Compose {
        ladder: l,
        unit,
        big,
        terms,
        slots: slots.len(),
        coefs,
        named: named_cost(r1cs, slots, g2),
    }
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
    pot: &Ptau<C>,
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
    let pot = Ptau::<C>::open(&dir.join("pot_b.ptau")).expect("pot_b.ptau");
    let fin = Ptau::<C>::open(&dir.join("pot_final.ptau")).expect("pot_final.ptau");
    let mut rng = StdRng::seed_from_u64(7);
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
            x = MontField::inv_ct(x.add(RawFq::ONE));
        }
        std::hint::black_box(x);
    });
    let mut y = RawFq2::ONE.add(RawFq2::ONE);
    let inv2 = time(reps, || {
        for _ in 0..k {
            y = MontField::inv_ct(y.add(RawFq2::ONE));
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
            std::hint::black_box(phase1::compute_first_challenge_hash::<C>(power));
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
                let mut r = StdRng::seed_from_u64(1);
                let scalars: Vec<Fr> = (0..1 << 16).map(|_| Fr::from(ark_std::rand::RngCore::next_u32(&mut r))).collect();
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
            let mut r = StdRng::seed_from_u64(p as u64);
            let mut scalars: Vec<Fr> = (0..m)
                .map(|i| {
                    if padded && i == m - 1 {
                        Fr::zero()
                    } else {
                        Fr::from(ark_std::rand::RngCore::next_u32(&mut r))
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
                    let domain = Domain::<C>::new(m).unwrap();
                    let mut t = scalars.clone();
                    nt += time(reps, || {
                        t.copy_from_slice(&scalars);
                        C::ntt_forward(&(), &domain, &mut t);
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
                    binfile::decode_records(c, 96, Affine::identity(), |_, b| binfile::g1::<C>(b))
                        .unwrap(),
                );
            }
        });
        let pts: Vec<Vec<Affine<g1::Config>>> = body
            .chunks((1 << 18) * 96)
            .map(|c| {
                binfile::decode_records(c, 96, Affine::identity(), |_, b| binfile::g1::<C>(b))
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
        let r = R1cs::<C>::open(path).expect("r1cs");
        let domain = r.header().domain_size();
        row(
            "process_constraints (both walks)",
            time(reps, || {
                std::hint::black_box(process_constraints::<C>(&r, domain).unwrap());
            }),
        );
    }
}

// ---------------------------------------------------------------------------
// phase2
// ---------------------------------------------------------------------------

fn zkey_g1(body: &[u8]) -> Vec<Affine<g1::Config>> {
    binfile::decode_records(body, 96, Affine::identity(), |_, b| binfile::g1::<C>(b)).unwrap()
}

fn zkey_g2(body: &[u8]) -> Vec<Affine<g2::Config>> {
    binfile::decode_records(body, 192, Affine::identity(), |_, b| binfile::g2::<C>(b)).unwrap()
}

/// Panics unless `got` is arkworks' sum over the same bases and scalars.
fn held<P: ark_ec::short_weierstrass::SWCurveConfig<ScalarField = Fr>>(
    what: &str,
    bases: &[Affine<P>],
    scalars: &[Fr],
    got: ark_ec::short_weierstrass::Projective<P>,
) {
    let want = snarkrs_ceremony::ark::msm("held", bases, scalars).unwrap();
    assert!(got == want, "{what}: not arkworks' sum");
}

fn uniform128(n: usize, seed: u64) -> Vec<Fr> {
    let mut r = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            use ark_std::rand::RngCore;
            Fr::from(u128::from(r.next_u64()) << 64 | u128::from(r.next_u64()))
        })
        .collect()
}

/// `n` scalars uniform below the GLV eigenvalue, as the H check draws its coefficients.
fn below_lambda(n: usize, seed: u64) -> Vec<Fr> {
    use ark_std::rand::RngCore;
    use snarkrs_field::bls12_381::point::GLV_LAMBDA;
    let mut r = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| loop {
            let v = u128::from(r.next_u64()) << 64 | u128::from(r.next_u64());
            if v < GLV_LAMBDA {
                break Fr::from(v);
            }
        })
        .collect()
}

/// The phase-2 commands' segments, each alone over the pool, a median of `reps` after a
/// warm-up, on the files `p2.sh` leaves in DIR: `pot_final.ptau`, `c0.zkey` (setup's) and
/// `cb.zkey` (after a contribution and a beacon).
fn phase2(power: u32, dir: &Path, r1cs_path: &Path, reps: usize) {
    use snarkrs_ceremony::setup::{
        compose_points_g1, compose_points_g2, hash_h_points, hash_h_points_into, write_hs,
        LagrangeBlocks,
    };
    let ptau_path = dir.join("pot_final.ptau");
    let fin = Ptau::<C>::open(&ptau_path).expect("pot_final.ptau");
    let r1cs = R1cs::<C>::open(r1cs_path).expect("r1cs");
    let h = r1cs.header();
    let domain = h.domain_size();
    let n_vars = h.n_vars as usize;
    let l_points = n_vars - h.n_public() - 1;
    let msm: &dyn snarkrs_msm::bls12_381::BlsMsmBackend = &BlsCeremony;
    println!(
        "# phase 2 segments, power {power}, {} ({n_vars} vars, {} constraints, domain 2^{}), {} threads, median of {reps}",
        r1cs_path.display(),
        h.n_constraints,
        domain.trailing_zeros(),
        rayon::current_num_threads()
    );

    println!("\n## groth16 setup");
    row(
        "open r1cs and ptau",
        time(reps, || {
            std::hint::black_box((
                R1cs::<C>::open(r1cs_path).unwrap(),
                Ptau::<C>::open(&ptau_path).unwrap(),
            ));
        }),
    );
    row(
        "r1cs walks (process_constraints)",
        time(reps, || {
            std::hint::black_box(process_constraints::<C>(&r1cs, domain).unwrap());
        }),
    );
    let acc = process_constraints::<C>(&r1cs, domain).unwrap();
    let lag_read = time(reps, || {
        std::hint::black_box(LagrangeBlocks::<C>::read(&fin, domain).unwrap());
    });
    row(
        "Lagrange read (range check + subgroup checks of the 4 blocks)",
        lag_read,
    );
    let at = domain - 1;
    let dec = time(reps, || {
        std::hint::black_box(fin.points::<G1>(12, at, domain).unwrap());
        std::hint::black_box(fin.points::<G1>(14, at, domain).unwrap());
        std::hint::black_box(fin.points::<G1>(15, at, domain).unwrap());
        std::hint::black_box(fin.points::<G2>(13, at, domain).unwrap());
    });
    let tg1 = fin.points::<G1>(12, at, domain).unwrap();
    let tg2 = fin.points::<G2>(13, at, domain).unwrap();
    let sg_g1 = time(reps, || assert!(bls::first_outside(&tg1).is_none()));
    let sg_g2 = time(reps, || assert!(bls::first_outside(&tg2).is_none()));
    row("  for scale: decode of the 4 blocks", dec);
    row("  for scale: subgroup check, one whole G1 block", sg_g1);
    row("  for scale: subgroup check, the whole G2 block", sg_g2);
    let bases = LagrangeBlocks::<C>::read(&fin, domain).unwrap();
    let mut outs1 = Vec::new();
    let mut compose_total = 0.0;
    for (label, slots) in [
        ("IC compose", acc.ic()),
        ("C compose", acc.c()),
        ("A compose", acc.a.all()),
        ("B1 compose", acc.b.all()),
    ] {
        let t = time(reps, || {
            std::hint::black_box(compose_points_g1::<C>(slots, &bases, &r1cs, msm).unwrap());
        });
        compose_total += t;
        row(label, t);
        outs1.push(compose_points_g1::<C>(slots, &bases, &r1cs, msm).unwrap());
    }
    let t = time(reps, || {
        std::hint::black_box(compose_points_g2::<C>(acc.b.all(), &bases, &r1cs, msm).unwrap());
    });
    compose_total += t;
    row("B2 compose (G2)", t);
    let b2 = compose_points_g2::<C>(acc.b.all(), &bases, &r1cs, msm).unwrap();
    // The composed sections against the key `groth16 setup` wrote from them (delta is 1).
    let made = BinFile::open(&dir.join("c0.zkey"), ZKEY_MAGIC, 2).expect("c0.zkey");
    for (id, out) in [3, S_C, 5, 6].into_iter().zip(&outs1) {
        assert!(
            zkey_g1(made.unique_section(id).unwrap()) == *out,
            "section {id} is not c0.zkey's"
        );
    }
    assert!(
        zkey_g2(made.unique_section(7).unwrap()) == b2,
        "section 7 is not c0.zkey's"
    );
    row(
        "H points (odd elements of the 2D block, decoded)",
        time(reps, || {
            std::hint::black_box(write_hs::<C>(&fin, domain).unwrap());
        }),
    );
    row(
        "H hash (differences, encode, csHash thread joined)",
        time(reps, || {
            let mut t = Transcript::new();
            hash_h_points::<C>(&fin, domain, &mut t).unwrap();
            std::hint::black_box(t.finalize());
        }),
    );
    row(
        "  of which: the bytes alone (what setup waits for)",
        time(reps, || {
            hash_h_points_into::<C>(&fin, domain, |b| {
                std::hint::black_box(b);
            })
            .unwrap();
        }),
    );
    let g1_bytes: usize = outs1.iter().map(|o| o.len() * 96).sum();
    let mut u1 = vec![0u8; g1_bytes];
    let mut u2 = vec![0u8; b2.len() * 192];
    let enc = time(reps, || {
        let mut off = 0;
        for o in &outs1 {
            u1[off..off + o.len() * 96]
                .par_chunks_exact_mut(96)
                .zip(o.par_iter())
                .for_each(|(d, p)| <G1 as Group<C>>::encode_uncompressed(p, d));
            off += o.len() * 96;
        }
        u2.par_chunks_exact_mut(192)
            .zip(b2.par_iter())
            .for_each(|(d, p)| <G2 as Group<C>>::encode_uncompressed(p, d));
    });
    row("csHash input: uncompressed encode of sections 3, 5-8", enc);
    row(
        "csHash over sections 3, 5-8 (serial)",
        time(reps, || {
            let mut t = Transcript::new();
            for c in u1.chunks(1 << 20).chain(u2.chunks(1 << 20)) {
                t.update(c);
            }
            std::hint::black_box(t.finalize());
        }),
    );
    let lem = time(reps, || {
        let mut off = 0;
        for o in &outs1 {
            u1[off..off + o.len() * 96]
                .par_chunks_exact_mut(96)
                .zip(o.par_iter())
                .for_each(|(d, p)| <G1 as Group<C>>::encode_lem(p, d));
            off += o.len() * 96;
        }
        u2.par_chunks_exact_mut(192)
            .zip(b2.par_iter())
            .for_each(|(d, p)| <G2 as Group<C>>::encode_lem(p, d));
    });
    row("LEM encode of sections 3, 5-8 (write, or compare)", lem);
    let c0 = std::fs::read(dir.join("c0.zkey")).expect("c0.zkey");
    let tmp = dir.join("phase2.tmp");
    row(
        &format!("write {} B to the page cache (upper bound)", c0.len()),
        time(reps, || std::fs::write(&tmp, &c0).unwrap()),
    );
    let _ = std::fs::remove_file(&tmp);
    row("compose total", compose_total);

    println!("\n## zkey contribute and zkey beacon, sections 8 and 9 of c0.zkey (chunks of 2^18)");
    let zk = BinFile::open(&dir.join("c0.zkey"), ZKEY_MAGIC, 2).expect("c0.zkey");
    let k = Fr::rand(&mut StdRng::seed_from_u64(11));
    let (mut d_all, mut c_all, mut sec_all, mut pub_all, mut e_all) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for id in [S_C, S_H] {
        let body = zk.unique_section(id).unwrap();
        let d = time(reps, || {
            for c in body.chunks((1 << 18) * 96) {
                std::hint::black_box(zkey_g1(c));
            }
        });
        let pts: Vec<_> = body.chunks((1 << 18) * 96).map(zkey_g1).collect();
        let c = time(reps, || {
            for p in &pts {
                assert!(bls::first_outside(p).is_none());
            }
        });
        let sec = time(reps, || {
            for p in &pts {
                let mut p = p.clone();
                BlsCeremony
                    .apply_secret_key_g1(&mut p, k, Fr::one())
                    .unwrap();
                std::hint::black_box(p);
            }
        });
        let pb = time(reps, || {
            for p in &pts {
                let mut p = p.clone();
                BlsCeremony.apply_key_g1(&mut p, k, Fr::one()).unwrap();
                std::hint::black_box(p);
            }
        });
        // The two ladders against each other.
        for p in &pts {
            let (mut a, mut b) = (p.clone(), p.clone());
            BlsCeremony
                .apply_secret_key_g1(&mut a, k, Fr::one())
                .unwrap();
            BlsCeremony.apply_key_g1(&mut b, k, Fr::one()).unwrap();
            assert!(
                a == b,
                "section {id}: the secret and public key scales differ"
            );
        }
        let mut out = vec![0u8; body.len()];
        let all: Vec<_> = pts.concat();
        let e = time(reps, || {
            out.par_chunks_exact_mut(96)
                .zip(all.par_iter())
                .for_each(|(d, p)| <G1 as Group<C>>::encode_lem(p, d));
        });
        println!(
            "  section {id} ({} points): decode {d:.1}, subgroup check {c:.1}, secret key scale {sec:.1} ({:.2} us a point), public key scale {pb:.1} ({:.2} us a point), LEM encode {e:.1} ms",
            all.len(),
            sec * 1e3 / all.len() as f64,
            pb * 1e3 / all.len() as f64
        );
        d_all += d;
        c_all += c;
        sec_all += sec;
        pub_all += pb;
        e_all += e;
    }
    row("decode", d_all);
    row("subgroup check", c_all);
    row("secret key scale (zkey contribute)", sec_all);
    row("public key scale (zkey beacon)", pub_all);
    row("LEM encode", e_all);

    println!("\n## zkey verify r1cs, beyond setup's segments (on cb.zkey)");
    let fz = BinFile::open(&dir.join("cb.zkey"), ZKEY_MAGIC, 2).expect("cb.zkey");
    // The L check: setup's C against the final key's, a 2^18 chunk at a time.
    let c_init = &outs1[1];
    let c_fin = zkey_g1(fz.unique_section(S_C).unwrap());
    assert_eq!(c_init.len(), l_points);
    let mut r = StdRng::seed_from_u64(3);
    let l_k: Vec<Fr> = (0..l_points)
        .map(|_| Fr::from(ark_std::rand::RngCore::next_u32(&mut r)))
        .collect();
    row(
        "L check: decode the final key's section 8",
        time(reps, || {
            std::hint::black_box(zkey_g1(fz.unique_section(S_C).unwrap()));
        }),
    );
    row(
        "L check: subgroup check of section 8",
        time(reps, || {
            for b in c_fin.chunks(1 << 18) {
                assert!(bls::first_outside(b).is_none());
            }
        }),
    );
    row(
        "L check: 2 MSMs of 32-bit scalars a 2^18 chunk",
        time(reps, || {
            for ((a, b), k) in c_init
                .chunks(1 << 18)
                .zip(c_fin.chunks(1 << 18))
                .zip(l_k.chunks(1 << 18))
            {
                let _ = std::hint::black_box(bls::msm("l", msm, a, k).unwrap());
                let _ = std::hint::black_box(bls::msm("l", msm, b, k).unwrap());
            }
        }),
    );
    for ((a, b), k) in c_init
        .chunks(1 << 18)
        .zip(c_fin.chunks(1 << 18))
        .zip(l_k.chunks(1 << 18))
    {
        held("L check, init", a, k, bls::msm("l", msm, a, k).unwrap());
        held("L check, final", b, k, bls::msm("l", msm, b, k).unwrap());
    }
    // The H check.
    let n = domain - 1;
    row(
        "H check: decode 2 x (D-1) of section 2",
        time(reps, || {
            std::hint::black_box(fin.points::<G1>(2, domain, n).unwrap());
            std::hint::black_box(fin.points::<G1>(2, 0, n).unwrap());
        }),
    );
    let hi = fin.points::<G1>(2, domain, n).unwrap();
    let lo = fin.points::<G1>(2, 0, n).unwrap();
    let diff_t = time(reps, || {
        std::hint::black_box(g1_differences::<C>(&hi, &lo));
    });
    row("H check: differences (affine, batched)", diff_t);
    let diff = g1_differences::<C>(&hi, &lo);
    let coeffs = below_lambda(domain, 5);
    row(
        "H check: on-curve pass over the differences",
        time(reps, || assert!(diff.par_iter().all(|p| p.is_on_curve()))),
    );
    row(
        "H check: MSM of scalars below lambda over the differences",
        time(reps, || {
            let _ = std::hint::black_box(bls::msm("h", msm, &diff, &coeffs[..n]).unwrap());
        }),
    );
    held(
        "H check, differences",
        &diff,
        &coeffs[..n],
        bls::msm("h", msm, &diff, &coeffs[..n]).unwrap(),
    );
    let dom = Domain::<C>::new(domain).unwrap();
    let double = Domain::<C>::new(2 * domain).unwrap();
    let shift =
        |coeffs: &[Fr]| C::coset_ntt(&dom, -Fr::from(2u64), double.group_gen(), coeffs.to_vec());
    row(
        "H check: coset shift and Fr NTT (C::coset_ntt)",
        time(reps, || {
            std::hint::black_box(shift(&coeffs));
        }),
    );
    let shifted = shift(&coeffs);
    let hb = fz.unique_section(S_H).unwrap();
    row(
        "H check: decode the final key's section 9",
        time(reps, || {
            std::hint::black_box(zkey_g1(hb));
        }),
    );
    let hp = zkey_g1(hb);
    row(
        "H check: subgroup check of section 9",
        time(reps, || assert!(bls::first_outside(&hp).is_none())),
    );
    row(
        "H check: MSM of full-width scalars over section 9",
        time(reps, || {
            let _ = std::hint::black_box(snarkrs_msm::bls12_381::msm_affine(&hp, &shifted));
        }),
    );
    held(
        "H check, section 9",
        &hp,
        &shifted,
        snarkrs_msm::bls12_381::msm_affine(&hp, &shifted),
    );

    println!("\n## zkey verify r1cs --check=random, its own segments (on cb.zkey)");
    let full: Vec<Fr> = {
        let mut r = StdRng::seed_from_u64(6);
        (0..domain).map(|_| Fr::rand(&mut r)).collect()
    };
    row(
        "combine: 2 MSMs over the tauG1 Lagrange block, full-width scalars",
        time(reps, || {
            let _ = std::hint::black_box(snarkrs_msm::bls12_381::msm_affine(&tg1, &full));
            let _ = std::hint::black_box(snarkrs_msm::bls12_381::msm_affine(&tg1, &full));
        }),
    );
    row(
        "combine: MSM over the tauG2 Lagrange block",
        time(reps, || {
            let _ = std::hint::black_box(snarkrs_msm::bls12_381::msm_affine(&tg2, &full));
        }),
    );
    held(
        "combine, tauG1",
        &tg1,
        &full,
        snarkrs_msm::bls12_381::msm_affine(&tg1, &full),
    );
    held(
        "combine, tauG2",
        &tg2,
        &full,
        snarkrs_msm::bls12_381::msm_affine(&tg2, &full),
    );
    let r128 = uniform128(n_vars, 8);
    for (id, label) in [(5u32, "A"), (6, "B1")] {
        let body = fz.unique_section(id).unwrap();
        let dc = time(reps, || {
            let p = zkey_g1(body);
            assert!(p.par_iter().all(|q| q.is_on_curve()));
            std::hint::black_box(p);
        });
        let p = zkey_g1(body);
        let sg = time(reps, || assert!(bls::first_outside(&p).is_none()));
        let m = time(reps, || {
            let _ = std::hint::black_box(snarkrs_msm::bls12_381::msm_affine(&p, &r128));
        });
        held(
            "reduce",
            &p,
            &r128,
            snarkrs_msm::bls12_381::msm_affine(&p, &r128),
        );
        let mut u = vec![0u8; p.len() * 96];
        let e = time(reps, || {
            u.par_chunks_exact_mut(96)
                .zip(p.par_iter())
                .for_each(|(d, q)| <G1 as Group<C>>::encode_uncompressed(q, d));
        });
        println!(
            "  reduce {label} ({} G1): decode + on-curve {dc:.1}, subgroup check {sg:.1}, MSM 128-bit {m:.1}, uncompressed encode {e:.1} ms",
            p.len()
        );
    }
    let body = fz.unique_section(7).unwrap();
    let dc = time(reps, || {
        let p = zkey_g2(body);
        assert!(p.par_iter().all(|q| q.is_on_curve()));
        std::hint::black_box(p);
    });
    let p = zkey_g2(body);
    let sg = time(reps, || assert!(bls::first_outside(&p).is_none()));
    let m = time(reps, || {
        let _ = std::hint::black_box(snarkrs_msm::bls12_381::msm_affine(&p, &r128));
    });
    held(
        "reduce B2",
        &p,
        &r128,
        snarkrs_msm::bls12_381::msm_affine(&p, &r128),
    );
    let mut u = vec![0u8; p.len() * 192];
    let e = time(reps, || {
        u.par_chunks_exact_mut(192)
            .zip(p.par_iter())
            .for_each(|(d, q)| <G2 as Group<C>>::encode_uncompressed(q, d));
    });
    println!(
        "  reduce B2 ({} G2): decode + on-curve {dc:.1}, subgroup check {sg:.1}, MSM 128-bit {m:.1}, uncompressed encode {e:.1} ms",
        p.len()
    );
}

// ---------------------------------------------------------------------------
// synth
// ---------------------------------------------------------------------------

/// A BLS12-381 `.r1cs` of `m` constraints with general coefficients, shaped like a
/// Poseidon chain as circom writes it: constraint `j` defines wire `5 + j` as `C`, with
/// `A` a combination of three earlier wires (from the last 64) plus a constant on ONE and
/// `B` a combination of three more, every coefficient uniform in Fr. The js_* circuits
/// have only `+-1` coefficients in A, B1 and B2, which makes those sections additions;
/// this one gives them a ladder a term. One public output, one public input, three
/// private inputs.
fn synth(m: usize, out: &Path) {
    use snarkrs_ceremony::write::BinFileWriter;
    let (pub_out, pub_in, prv_in) = (1u32, 1u32, 3u32);
    let first = 1 + (pub_out + pub_in + prv_in) as usize;
    let wires = first + m;
    let mut rng = StdRng::seed_from_u64(m as u64);
    let mut w = BinFileWriter::create(out, b"r1cs", 1, 3).expect("create");
    w.start_section(1).unwrap();
    w.write_u32(32).unwrap();
    for limb in Fr::MODULUS.as_ref() {
        w.write_u64(*limb).unwrap();
    }
    for v in [wires as u32, pub_out, pub_in, prv_in] {
        w.write_u32(v).unwrap();
    }
    w.write_u64(wires as u64).unwrap();
    w.write_u32(m as u32).unwrap();
    w.end_section().unwrap();
    w.start_section(2).unwrap();
    let mut pick = |def: usize, n: usize| -> Vec<u32> {
        let lo = def.saturating_sub(64).max(1);
        let mut v: Vec<u32> = Vec::with_capacity(n);
        while v.len() < n.min(def - lo) {
            let x = lo as u32 + (ark_std::rand::RngCore::next_u32(&mut rng) % (def - lo) as u32);
            if !v.contains(&x) {
                v.push(x);
            }
        }
        v.sort_unstable();
        v
    };
    let mut lcs = Vec::with_capacity(m);
    for j in 0..m {
        let def = first + j;
        let a = pick(def, 3);
        let b = pick(def, 3);
        lcs.push((a, b));
    }
    for (j, (a, b)) in lcs.into_iter().enumerate() {
        let mut terms = vec![0u32];
        terms.extend(a);
        w.write_u32(terms.len() as u32).unwrap();
        for t in terms {
            w.write_u32(t).unwrap();
            w.write_fr_plain::<C>(&Fr::rand(&mut rng)).unwrap();
        }
        w.write_u32(b.len() as u32).unwrap();
        for t in b {
            w.write_u32(t).unwrap();
            w.write_fr_plain::<C>(&Fr::rand(&mut rng)).unwrap();
        }
        w.write_u32(1).unwrap();
        w.write_u32((first + j) as u32).unwrap();
        w.write_fr_plain::<C>(&Fr::one()).unwrap();
    }
    w.end_section().unwrap();
    w.start_section(3).unwrap();
    for label in 0..wires as u64 {
        w.write_u64(label).unwrap();
    }
    w.end_section().unwrap();
    w.finish().unwrap();
    println!("wrote {}: {m} constraints, {wires} wires", out.display());
}

/// The batched subgroup check alone, G1 and G2, on the first `n` points of the Lagrange
/// blocks at 2^`power`, ns a point beside the time.
fn subgroup(power: u32, dir: &Path, reps: usize) {
    let fin = Ptau::<C>::open(&dir.join("pot_final.ptau")).expect("pot_final.ptau");
    let domain = 1usize << power;
    let tg1 = fin.points::<G1>(12, domain - 1, domain).unwrap();
    let tg2 = fin.points::<G2>(13, domain - 1, domain).unwrap();
    println!(
        "# subgroup check, {} threads, median of {reps}",
        rayon::current_num_threads()
    );
    let mut n = 1usize << 10;
    while n <= domain {
        let g1 = time(reps, || assert!(bls::first_outside(&tg1[..n]).is_none()));
        let g2 = time(reps, || assert!(bls::first_outside(&tg2[..n]).is_none()));
        println!(
            "  2^{:<2} G1 {g1:>8.2} ms {:>6.1} ns a point   G2 {g2:>8.2} ms {:>6.1} ns a point",
            n.trailing_zeros(),
            g1 * 1e6 / n as f64,
            g2 * 1e6 / n as f64
        );
        n *= 2;
    }
}

/// BLAKE2b and Fr batch inversion on their own, for the phase-2 floors.
fn intrinsics(power: u32, reps: usize) {
    let n = 1usize << power;
    let mut rng = StdRng::seed_from_u64(power as u64);
    println!(
        "# phase-2 intrinsics, 2^{power}, {} threads, median of {reps}",
        rayon::current_num_threads()
    );
    let mut bytes = vec![0u8; n * 96];
    ark_std::rand::RngCore::fill_bytes(&mut rng, &mut bytes);
    let gbs = |ms: f64| bytes.len() as f64 / ms / 1e6;
    let t = time(reps, || {
        let mut t = Transcript::new();
        for c in bytes.chunks(1 << 20) {
            t.update(c);
        }
        std::hint::black_box(t.finalize());
    });
    println!(
        "  BLAKE2b-512, Transcript, 1 MiB updates, {} B, one thread: {t:.1} ms, {:.2} GB/s",
        bytes.len(),
        gbs(t)
    );
    let t = time(reps, || {
        std::hint::black_box(snarkrs_ceremony::transcript::blake2b512(&bytes));
    });
    println!(
        "  BLAKE2b-512, blake2 crate, one call, one thread: {t:.1} ms, {:.2} GB/s",
        gbs(t)
    );
    let src: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    let mut v = src.clone();
    let one = time(reps, || {
        v.copy_from_slice(&src);
        ark_ff::batch_inversion(&mut v);
    });
    let tasks = time(reps, || {
        v.copy_from_slice(&src);
        v.chunks_mut(1024).for_each(ark_ff::batch_inversion);
    });
    let pool = time(reps, || {
        v.copy_from_slice(&src);
        v.par_chunks_mut(1024).for_each(ark_ff::batch_inversion);
    });
    let copy = time(reps, || {
        v.copy_from_slice(&src);
        std::hint::black_box(&v);
    });
    let ns = |ms: f64| (ms - copy) * 1e6 / n as f64;
    println!(
        "  Fr batch inversion (ark_ff::batch_inversion), {n} elements, ns an element: one batch on one thread {:.1}, batches of 1024 on one thread {:.1}, batches of 1024 on the pool {:.2} wall (the copy in, {copy:.2} ms, taken off each)",
        ns(one),
        ns(tasks),
        ns(pool)
    );
    let x = src[0];
    let single = time(reps, || {
        let mut y = x;
        for _ in 0..1000 {
            y = (y + Fr::one()).inverse().expect("nonzero");
        }
        std::hint::black_box(y);
    });
    println!("  Fr inversion (ark-ff), one: {:.0} ns", single * 1e3);
}

/// One job of each group as `process_sections` takes it, stage by stage on `threads`.
fn sides(pot: &Path, threads: usize, reps: usize) {
    let pot = Ptau::<C>::open(pot).expect("PTAU");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    let tmp = std::env::temp_dir().join(format!("bls-sides-{}.tmp", std::process::id()));
    println!("# beside the key scale, a job of 16 response chunks, {threads} threads, median of {reps}, ms");
    macro_rules! job {
        ($G:ty, $id:expr, $sg:expr, $scg:expr, $name:expr) => {{
            let n = 16 * ((1 << 20) / $sg);
            let d = pool.install(|| {
                time(reps, || {
                    std::hint::black_box(pot.points::<$G>($id, 0, n).expect("points"));
                })
            });
            let pts = pot.points::<$G>($id, 0, n).expect("points");
            let c = pool.install(|| time(reps, || assert!(bls::first_outside(&pts).is_none())));
            let mut lem = vec![0u8; n * $sg];
            let mut comp = vec![0u8; n * $scg];
            let e = pool.install(|| {
                time(reps, || {
                    pts.par_iter()
                        .zip(lem.par_chunks_exact_mut($sg))
                        .zip(comp.par_chunks_exact_mut($scg))
                        .for_each(|((p, l), c)| {
                            <$G as Group<C>>::encode_lem(p, l);
                            <$G as Group<C>>::encode_compressed(p, c);
                        });
                })
            });
            let chunk = (1 << 20) / $sg;
            let h = time(reps, || {
                let mut t = Transcript::new();
                for c in comp.chunks(chunk * $scg) {
                    t.update(c);
                }
                std::hint::black_box(t.finalize());
            });
            let w = time(reps, || std::fs::write(&tmp, &lem).expect("write"));
            let mut u = vec![0u8; n * $sg];
            let b = pool.install(|| {
                time(reps, || {
                    lem.par_chunks_exact($sg)
                        .zip(u.par_chunks_exact_mut($sg))
                        .for_each(|(src, dst)| {
                            let p = <$G as Group<C>>::decode_lem(src).expect("decode");
                            <$G as Group<C>>::encode_uncompressed(&p, dst);
                        });
                })
            });
            let x = time(reps, || {
                let mut t = Transcript::new();
                t.update(&u);
                std::hint::black_box(t.finalize());
            });
            let mb = (n * $sg) as f64 / 1e6;
            println!(
                "  {} job of {n} points, {mb:.1} MB: decode {d:.1}, subgroup check {c:.1}, encode {e:.1}, \
                 response hash {h:.1} ({:.0} MB/s), write {w:.1}; second pass: convert {b:.1}, next \
                 hash {x:.1} ({:.0} MB/s)",
                $name,
                (n * $scg) as f64 / 1e3 / h,
                mb * 1e3 / x
            );
        }};
    }
    job!(G1, 2, 96, 48, "G1");
    job!(G2, 3, 192, 96, "G2");
    let _ = std::fs::remove_file(&tmp);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("sides") {
        let threads = args.get(2).expect("THREADS").parse().expect("THREADS");
        let reps = args.get(3).map_or(5, |r| r.parse().expect("REPS"));
        return sides(Path::new(args.get(1).expect("PTAU")), threads, reps);
    }
    let power: u32 = args.get(1).expect("POWER").parse().expect("POWER");
    match args.first().map(String::as_str) {
        Some("counts") => counts(power, args.get(2).map(Path::new)),
        Some("phase2-counts") => setup_counts(Path::new(args.get(2).expect("R1CS"))),
        Some("synth") => synth(power as usize, Path::new(args.get(2).expect("OUT"))),
        Some("phase2") => {
            let dir = PathBuf::from(args.get(2).expect("DIR"));
            let r1cs = PathBuf::from(args.get(3).expect("R1CS"));
            let reps = args.get(4).map_or(5, |r| r.parse().expect("REPS"));
            phase2(power, &dir, &r1cs, reps)
        }
        Some("subgroup") => {
            let dir = PathBuf::from(args.get(2).expect("DIR"));
            let reps = args.get(3).map_or(5, |r| r.parse().expect("REPS"));
            subgroup(power, &dir, reps)
        }
        Some("intrinsics") => intrinsics(power, args.get(2).map_or(5, |r| r.parse().expect("REPS"))),
        Some("segments") => {
            let dir = PathBuf::from(args.get(2).expect("DIR"));
            let r1cs = args.get(3).filter(|a| !a.is_empty()).map(PathBuf::from);
            let reps = args.get(4).map_or(5, |r| r.parse().expect("REPS"));
            segments(power, &dir, r1cs.as_deref(), reps)
        }
        _ => panic!(
            "usage: bls_ceremony_trace counts POWER [R1CS] | phase2-counts POWER R1CS | segments POWER DIR [R1CS] [REPS] | phase2 POWER DIR R1CS [REPS] | synth CONSTRAINTS OUT | subgroup POWER DIR [REPS] | intrinsics POWER [REPS] | sides PTAU THREADS [REPS]"
        ),
    }
}
