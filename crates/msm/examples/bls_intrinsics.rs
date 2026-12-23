//! The machine's BLS12-381 primitives, not a proving benchmark: what the floors of
//! `CpuBackend<Bls12_381>`'s segments are computed from. Prints one line per measurement, in ns
//! per operation (lower is better) or GB/s, single thread and over the whole rayon pool.
//!
//! - Fq, Fq2 and Fr on the raw layer and on ark-ff: multiply latency (one dependent chain),
//!   then mul, sqr, add and sub throughput (eight interleaved chains), and the pool's mul
//!   with every thread timing itself, which tells a performance core from an efficiency one.
//! - Fq inversion (`inv`), the raw layer's and ark-ff's, and (`binv`) the fill's shared
//!   inversion per element, [`batch_invert`] and its variable-time twin over `Fq` and `Fq2`
//!   at the fill's batch of 1024.
//! - Fq on AVX-512 IFMA, eight lanes a vector, where the CPU has it: mul, sqr, add and sub
//!   copied from `snarkrs_msm::bls12_381::ifma`, timed over four interleaved chains, and
//!   (`ports`) how many `vpmadd52` and other zmm instructions the core starts a cycle.
//! - G1 and G2 XYZZ madd and add, four independent accumulators.
//! - The scalar batched-affine fill (`BucketFill`) per insert, at the bucket counts the
//!   MSMs use, then its running sum per bucket.
//! - The whole MSM per bucket insert on random bases and dense scalars (IFMA unless
//!   `G16_BLS_MSM_IFMA=0`, which is read once a process).
//! - Sequential read and copy bandwidth and random row gathers (128 B, an IFMA G1 base,
//!   on x86_64; 96 B, a scalar G1 slot, elsewhere) at working-set sizes from L1 to DRAM.
//!   Up to 32 MiB every pool thread sweeps a table of its own of that size (a task's
//!   buckets, a transform's block); above, one table is shared.
//! - rayon fork/join: an empty `join`, and a `par_iter` of `2 x threads` empty tasks.
//!
//! `cargo run --release -p snarkrs-msm --example bls_intrinsics -- [field|inv|binv|ports|point|fill|msm|mem|pool]...`
//! (default all). `REPS` (default 7) repeats each measurement and prints the median, or
//! under `BEST=1` the best. The
//! pool is rayon's, so `RAYON_NUM_THREADS=8` is the M2 Max's performance cores alone and
//! `taskpolicy -b` with 4 threads its efficiency cores.

use std::hint::black_box;
use std::time::Instant;

use ark_ec::{CurveGroup, PrimeGroup};
use ark_ff::{Field, UniformRand};
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::point::{batch_invert, batch_invert_vartime, BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2, RawFr};
use snarkrs_field::bls12_381::{g1, g2, Fq, Fq2, Fr};
use snarkrs_field::mont::MontField;
use snarkrs_msm::bls12_381::{msm, Bases, MsmCurve};

fn reps() -> usize {
    std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7)
}

/// The median of `v`, or under `BEST` its lowest.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if best() {
        v[0]
    } else {
        v[v.len() / 2]
    }
}

/// Whether `BEST` is set: every measurement then prints the best of its repeats, which on
/// a machine other work shares is the nearest to what the hardware does.
fn best() -> bool {
    std::env::var_os("BEST").is_some()
}

/// Median over `reps()` of `f()`, which returns a time per op; the lowest under `BEST`.
fn med(mut f: impl FnMut() -> f64) -> f64 {
    median((0..reps()).map(|_| f()).collect())
}

/// [`med`] for a rate: the highest under `BEST`.
fn med_rate(mut f: impl FnMut() -> f64) -> f64 {
    -med(|| -f())
}

/// `f(thread)` on every pool thread at once, returning ns per op of the aggregate: the
/// wall time over `ops` total operations.
fn all_threads(ops_per_thread: usize, f: impl Fn(usize) + Sync) -> f64 {
    let t = rayon::current_num_threads();
    let s = Instant::now();
    rayon::broadcast(|ctx| f(ctx.index()));
    s.elapsed().as_nanos() as f64 / (ops_per_thread * t) as f64
}

/// `f(thread)` on every pool thread at once, each timing itself: the fastest and the
/// slowest thread's ns per op and the sum of their rates in M op/s, the repeat with the
/// highest sum. On cores of two kinds the wall time of [`all_threads`] is the slow kind's,
/// which a stolen task would not wait for; the sum is what the pool can do.
fn per_thread(ops_per_thread: usize, f: impl Fn(usize) + Sync) -> (f64, f64, f64) {
    let one = || {
        let ns: Vec<f64> = rayon::broadcast(|ctx| {
            let s = Instant::now();
            f(ctx.index());
            s.elapsed().as_nanos() as f64 / ops_per_thread as f64
        });
        let fast = ns.iter().copied().fold(f64::MAX, f64::min);
        let slow = ns.iter().copied().fold(0.0, f64::max);
        (fast, slow, ns.iter().map(|x| 1e3 / x).sum::<f64>())
    };
    (0..reps())
        .map(|_| one())
        .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
        .expect("at least one repeat")
}

const CHAIN: usize = 1 << 18;

/// The four operations the probes time, on the raw layer and on ark-ff alike.
trait Ops: Copy + Send + Sync {
    fn mul(self, o: Self) -> Self;
    fn sqr(self) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
}

macro_rules! raw_ops {
    ($t:ty) => {
        impl Ops for $t {
            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                <$t>::mul(self, o)
            }
            #[inline(always)]
            fn sqr(self) -> Self {
                <$t>::sqr(self)
            }
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                <$t>::add(self, o)
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                <$t>::sub(self, o)
            }
        }
    };
}
raw_ops!(RawFq);
raw_ops!(RawFq2);
raw_ops!(RawFr);

macro_rules! ark_ops {
    ($t:ty) => {
        impl Ops for $t {
            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                self * o
            }
            #[inline(always)]
            fn sqr(self) -> Self {
                ark_ff::Field::square(&self)
            }
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                self + o
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                self - o
            }
        }
    };
}
ark_ops!(Fq);
ark_ops!(Fq2);
ark_ops!(Fr);

#[derive(Clone, Copy)]
enum Op {
    Mul,
    Sqr,
    Add,
    Sub,
}

#[inline(always)]
fn apply<T: Ops>(op: Op, x: T, v: T) -> T {
    match op {
        Op::Mul => x.mul(v),
        Op::Sqr => x.sqr(),
        Op::Add => x.add(v),
        Op::Sub => x.sub(v),
    }
}

/// Eight interleaved chains of `op`, `CHAIN` operations in all.
#[inline(never)]
fn chains<T: Ops>(table: &[T], op: Op, seed: usize) {
    let mut x: [T; 8] = core::array::from_fn(|k| table[(k + seed) & 63]);
    macro_rules! go {
        ($op:expr) => {
            for i in 0..CHAIN / 8 {
                let v = table[i & 63];
                for xk in x.iter_mut() {
                    *xk = apply($op, *xk, v);
                }
            }
        };
    }
    match op {
        Op::Mul => go!(Op::Mul),
        Op::Sqr => go!(Op::Sqr),
        Op::Add => go!(Op::Add),
        Op::Sub => go!(Op::Sub),
    }
    black_box(x);
}

/// mul latency, then 1T throughput of mul, sqr, add and sub, then all-thread mul, sqr and
/// add.
fn field_probe<T: Ops>(name: &str, table: Vec<T>) {
    let lat = || {
        let mut x = table[0];
        let s = Instant::now();
        for i in 0..CHAIN {
            x = x.mul(table[i & 63]);
        }
        black_box(x);
        s.elapsed().as_nanos() as f64 / CHAIN as f64
    };
    let tput = |op: Op| {
        med(|| {
            let s = Instant::now();
            chains(&table, op, 0);
            s.elapsed().as_nanos() as f64 / CHAIN as f64
        })
    };
    let all = |op: Op| med(|| all_threads(CHAIN, |t| chains(&table, op, t)));
    let all_mul = all(Op::Mul);
    println!(
        "{:<14} mul lat {:7.2} ns | 1T tput mul {:7.2}  sqr {:7.2}  add {:6.2}  sub {:6.2} ns | all-thread mul {:7.3}  sqr {:7.3}  add {:6.3} ns/op ({:.0} M mul/s)",
        name,
        med(lat),
        tput(Op::Mul),
        tput(Op::Sqr),
        tput(Op::Add),
        tput(Op::Sub),
        all_mul,
        all(Op::Sqr),
        all(Op::Add),
        1e3 / all_mul
    );
    let (fast, slow, sum) = per_thread(CHAIN, |t| chains(&table, Op::Mul, t));
    println!(
        "{:<14} mul, every thread timing itself: fastest {fast:7.2} ns, slowest {slow:7.2} ns, rates summed {sum:.0} M mul/s",
        ""
    );
}

fn field() {
    let mut r = StdRng::seed_from_u64(1);
    let fq: Vec<Fq> = (0..64).map(|_| Fq::rand(&mut r)).collect();
    let fq2: Vec<Fq2> = (0..64).map(|_| Fq2::rand(&mut r)).collect();
    let fr: Vec<Fr> = (0..64).map(|_| Fr::rand(&mut r)).collect();
    field_probe("Fq raw", fq.iter().map(RawFq::from_fq).collect());
    field_probe("Fq ark-ff", fq.clone());
    field_probe("Fq2 raw", fq2.iter().map(RawFq2::from_fq2).collect());
    field_probe("Fq2 ark-ff", fq2.clone());
    field_probe("Fr raw", fr.iter().map(RawFr::from_fr).collect());
    field_probe("Fr ark-ff", fr.clone());
    #[cfg(target_arch = "x86_64")]
    ifma::probe();
}

/// Fq inversion, one dependent chain: the raw layer's constant-time one against ark-ff's
/// binary one, single thread and with every pool thread running its own chain.
fn inv() {
    const N: usize = 1 << 12;
    let mut r = StdRng::seed_from_u64(1);
    let x = Fq::rand(&mut r);
    let raw = |t: usize| {
        let mut y = RawFq::from_fq(&(x + Fq::from(t as u64)));
        for _ in 0..N {
            y = y.inv_ct().add(RawFq::ONE);
        }
        black_box(y);
    };
    let ark = |t: usize| {
        let mut y = x + Fq::from(t as u64);
        for _ in 0..N {
            y = y.inverse().unwrap() + Fq::from(1u64);
        }
        black_box(y);
    };
    let one = |f: &dyn Fn(usize)| {
        med(|| {
            let s = Instant::now();
            f(0);
            s.elapsed().as_nanos() as f64 / N as f64
        })
    };
    let threads = rayon::current_num_threads() as f64;
    println!(
        "Fq inversion   raw 1T {:7.0} ns, all-thread {:7.0} ns a thread | ark-ff 1T {:7.0} ns, all-thread {:7.0} ns a thread",
        one(&raw),
        med(|| all_threads(N, raw)) * threads,
        one(&ark),
        med(|| all_threads(N, ark)) * threads,
    );
}

/// The shared inversion per element at the fill's batch: `N` nonzero elements inverted in
/// place, single thread and on every pool thread at once.
fn binv_probe<F: MontField<Norm = RawFq>>(name: &str, src: Vec<F>) {
    const ROUNDS: usize = 64;
    let run = |f: fn(&mut [F], &mut Vec<RawFq>)| {
        let one = |t: usize| {
            let mut v = src.clone();
            v.rotate_left(t % src.len());
            let mut scratch = Vec::new();
            for _ in 0..ROUNDS {
                f(&mut v, &mut scratch);
            }
            black_box(v);
        };
        let n = ROUNDS * src.len();
        (
            med(|| {
                let s = Instant::now();
                one(0);
                s.elapsed().as_nanos() as f64 / n as f64
            }),
            med(|| all_threads(n, one)),
        )
    };
    let (c1, ca) = run(batch_invert::<F>);
    let (v1, va) = run(batch_invert_vartime::<F>);
    println!(
        "{name} batch inversion of {}: 1T {c1:6.1} ns/element, all-thread {ca:6.2} | vartime 1T {v1:6.1}, all-thread {va:6.2}",
        src.len()
    );
}

fn binv() {
    let mut r = StdRng::seed_from_u64(4);
    let fq: Vec<RawFq> = (0..1024)
        .map(|_| RawFq::from_fq(&Fq::rand(&mut r)))
        .collect();
    let fq2: Vec<RawFq2> = (0..1024)
        .map(|_| RawFq2::from_fq2(&Fq2::rand(&mut r)))
        .collect();
    binv_probe("Fq ", fq);
    binv_probe("Fq2", fq2);
}

fn ports() {
    #[cfg(target_arch = "x86_64")]
    ifma::ports();
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
mod ifma {
    //! `snarkrs_msm::bls12_381::ifma`'s field kernels, copied: radix 2^52, eight limbs,
    //! Montgomery with R = 2^416, one Fq a 64-bit lane, sums and differences carried but
    //! not reduced.
    use super::*;
    use core::arch::x86_64::*;
    use snarkrs_field::bls12_381::raw::{FQ_MOD, FQ_N0};

    const N: usize = 8;
    const MASK: u64 = (1 << 52) - 1;
    type V = [__m512i; N];

    const fn to_52(x: [u64; 6]) -> [u64; N] {
        let mut l = [0u64; N];
        let mut j = 0;
        while j < N {
            let (w, s) = (52 * j / 64, 52 * j % 64);
            let mut v = x[w] >> s;
            if s > 12 && w + 1 < 6 {
                v |= x[w + 1] << (64 - s);
            }
            l[j] = v & MASK;
            j += 1;
        }
        l
    }
    const P: [u64; N] = to_52(FQ_MOD);
    const K0: u64 = FQ_N0 & MASK;
    /// `3p` with 2^52 lent to every limb below the top one, as the library's `LENT52[3]`.
    const LENT_3P: [u64; N] = {
        let mut m = [0u64; N];
        let mut carry = 0;
        let mut j = 0;
        while j < N {
            let t = 3 * P[j] + carry;
            m[j] = t & MASK;
            carry = t >> 52;
            j += 1;
        }
        m[0] += 1 << 52;
        j = 1;
        while j < N - 1 {
            m[j] += (1 << 52) - 1;
            j += 1;
        }
        m[N - 1] -= 1;
        m
    };

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn splat(c: &[u64; N]) -> V {
        let mut v = [_mm512_setzero_si512(); N];
        for j in 0..N {
            v[j] = _mm512_set1_epi64(c[j] as i64);
        }
        v
    }

    /// Row `i` of the product `a b` into columns `i..=i + 8`.
    #[inline(always)]
    unsafe fn product_row(t: &mut [__m512i; 2 * N], a: &V, b: &V, i: usize) {
        for j in 0..N {
            t[i + j] = _mm512_madd52lo_epu64(t[i + j], a[j], b[i]);
        }
        for j in 0..N {
            t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], a[j], b[i]);
        }
    }

    /// Montgomery row `i`: adds `m p 2^(52 i)` with `m` clearing column `i`, into columns
    /// `i + 1..=i + 8`. The column's low 52 bits cancel against `m p[0]`, so its carry is
    /// `(t + 2^52 - 1) >> 52`, which does not wait for `m`; `round` says the caller has not
    /// already put that `2^52 - 1` into the column.
    #[inline(always)]
    unsafe fn reduce_row(t: &mut [__m512i; 2 * N], i: usize, round: bool) {
        let p = splat(&P);
        let k0 = _mm512_set1_epi64(K0 as i64);
        let (m, c) = if round {
            let mask = _mm512_set1_epi64(MASK as i64);
            (
                _mm512_madd52lo_epu64(_mm512_setzero_si512(), t[i], k0),
                _mm512_srli_epi64::<52>(_mm512_add_epi64(t[i], mask)),
            )
        } else {
            // (t + 2^52 - 1) k0 = t k0 - k0 mod 2^52, and later products read 52 bits of m.
            (
                _mm512_madd52lo_epu64(k0, t[i], k0),
                _mm512_srli_epi64::<52>(t[i]),
            )
        };
        let c = _mm512_madd52lo_epu64(c, m, p[1]);
        t[i + 1] = _mm512_madd52hi_epu64(t[i + 1], m, p[0]);
        t[i + 1] = _mm512_add_epi64(t[i + 1], c);
        for j in 2..N {
            t[i + j] = _mm512_madd52lo_epu64(t[i + j], m, p[j]);
        }
        for j in 1..N {
            t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], m, p[j]);
        }
    }

    /// The high half of a reduced double-width product, limbs normalised.
    #[inline(always)]
    unsafe fn carry_high(t: &[__m512i; 2 * N]) -> V {
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut r = [_mm512_setzero_si512(); N];
        r.copy_from_slice(&t[N..]);
        for j in 0..N - 1 {
            r[j + 1] = _mm512_add_epi64(r[j + 1], _mm512_srli_epi64::<52>(r[j]));
            r[j] = _mm512_and_si512(r[j], mask);
        }
        r
    }

    /// Montgomery product `a b / 2^416`: limbs normalised in and out, the output below `2p`
    /// for inputs below `2^17 p` (it is under `p + a b / 2^416`, and `p < 2^381`). The rows are
    /// written out one by one so the sixteen columns stay in registers, each product row a row
    /// ahead of the reduction it feeds. A column takes at most 32 terms below 2^52, the
    /// rounding constant and a carry, so none overflows.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn mul(a: &V, b: &V) -> V {
        let mut t = [_mm512_setzero_si512(); 2 * N];
        for c in &mut t[..N] {
            *c = _mm512_set1_epi64(MASK as i64);
        }
        // SAFETY: the target features are this function's.
        unsafe {
            product_row(&mut t, a, b, 0);
            macro_rules! rows {
                ($($i:literal)*) => { $(
                    if $i + 1 < N {
                        product_row(&mut t, a, b, $i + 1);
                    }
                    reduce_row(&mut t, $i, false);
                )* };
            }
            rows!(0 1 2 3 4 5 6 7);
            carry_high(&t)
        }
    }

    /// `a^2 / 2^416`, the same value [`mul`] gives for `mul(a, a)` and under the same bounds,
    /// from 36 limb products instead of 64: the 28 cross products are taken once and doubled.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn sqr(a: &V) -> V {
        let mut t = [_mm512_setzero_si512(); 2 * N];
        for i in 0..N {
            for j in i + 1..N {
                t[i + j] = _mm512_madd52lo_epu64(t[i + j], a[i], a[j]);
            }
            for j in i + 1..N {
                t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], a[i], a[j]);
            }
        }
        for c in &mut t[1..2 * N - 1] {
            *c = _mm512_add_epi64(*c, *c);
        }
        for i in 0..N {
            t[2 * i] = _mm512_madd52lo_epu64(t[2 * i], a[i], a[i]);
            t[2 * i + 1] = _mm512_madd52hi_epu64(t[2 * i + 1], a[i], a[i]);
        }
        // SAFETY: the target features are this function's.
        unsafe {
            macro_rules! rows {
                ($($i:literal)*) => { $( reduce_row(&mut t, $i, true); )* };
            }
            rows!(0 1 2 3 4 5 6 7);
            carry_high(&t)
        }
    }

    /// Normalises the limbs of a non-negative value below 2^416 whose limbs may be anything
    /// in `(-2^62, 2^62)`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn carry(x: &V) -> V {
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut r = *x;
        for j in 0..N - 1 {
            r[j + 1] = _mm512_add_epi64(r[j + 1], _mm512_srai_epi64::<52>(r[j]));
            r[j] = _mm512_and_si512(r[j], mask);
        }
        r
    }

    /// `a + b` limb by limb, not carried: an operand for [`add`], [`sub`] and [`sub_fold`].
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn add_lazy(a: &V, b: &V) -> V {
        let mut s = *a;
        for j in 0..N {
            s[j] = _mm512_add_epi64(a[j], b[j]);
        }
        s
    }

    /// `a + b`, normalised and not reduced.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn add(a: &V, b: &V) -> V {
        carry(&add_lazy(a, b))
    }

    /// `a + 3p - b`, normalised: the library's `sub(a, b, 3)`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn sub(a: &V, b: &V) -> V {
        let mut d = *a;
        for j in 0..N {
            d[j] = _mm512_sub_epi64(
                _mm512_add_epi64(a[j], _mm512_set1_epi64(LENT_3P[j] as i64)),
                b[j],
            );
        }
        carry(&d)
    }

    #[derive(Clone, Copy)]
    enum Op {
        Mul,
        Sqr,
        Add,
        Sub,
    }

    /// `CHAINS` interleaved vector chains of `iters` operations each. The sums and
    /// differences grow by a few `p` a step, far from 2^416 over a run.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn run<const CHAINS: usize>(op: Op, iters: usize, seed: u64) -> V {
        let mut x: [V; CHAINS] = core::array::from_fn(|k| {
            let mut v = [_mm512_setzero_si512(); N];
            for j in 0..N {
                v[j] = _mm512_set1_epi64((((seed + k as u64 + 1) * (j as u64 + 3)) & MASK) as i64);
            }
            v[N - 1] = _mm512_srli_epi64::<36>(v[N - 1]);
            v
        });
        let b = x[0];
        for _ in 0..iters {
            for xk in x.iter_mut() {
                *xk = match op {
                    Op::Mul => mul(xk, &b),
                    Op::Sqr => sqr(xk),
                    Op::Add => add(xk, &b),
                    Op::Sub => sub(xk, &b),
                };
            }
        }
        let mut acc = x[0];
        for xk in &x[1..] {
            for j in 0..N {
                acc[j] = _mm512_xor_si512(acc[j], xk[j]);
            }
        }
        acc
    }

    pub fn probe() {
        if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512ifma")) {
            println!("Fq IFMA        not available on this CPU");
            return;
        }
        let iters = CHAIN / 8;
        // SAFETY: the features were detected above.
        let lat = |op: Op| {
            med(|| {
                let s = Instant::now();
                black_box(unsafe { run::<1>(op, iters, 1) });
                s.elapsed().as_nanos() as f64 / (iters * 8) as f64
            })
        };
        let tput = |op: Op| {
            med(|| {
                let s = Instant::now();
                black_box(unsafe { run::<4>(op, iters, 1) });
                s.elapsed().as_nanos() as f64 / (iters * 4 * 8) as f64
            })
        };
        let all = |op: Op| {
            med(|| {
                all_threads(iters * 4 * 8, |t| {
                    black_box(unsafe { run::<4>(op, iters, t as u64) });
                })
            })
        };
        println!(
            "{:<14} lat mul {:6.2}  sqr {:6.2} ns | 1T tput mul {:6.2}  sqr {:6.2}  add {:5.2}  sub {:5.2} ns | all-thread mul {:6.3}  sqr {:6.3} ns/op   [per lane; latency is one 8-lane chain]",
            "Fq IFMA x8",
            lat(Op::Mul),
            lat(Op::Sqr),
            tput(Op::Mul),
            tput(Op::Sqr),
            tput(Op::Add),
            tput(Op::Sub),
            all(Op::Mul),
            all(Op::Sqr),
        );
    }

    /// How many of a zmm instruction the core starts a cycle: the time per instruction of
    /// 1, 4 and 8 independent register chains of it, in cycles, the cycle taken from the
    /// single chain and the instruction's known latency (4 for `vpmadd52`, 1 for the
    /// others) so that the AVX-512 frequency licence cancels out. 0.5 at 8 chains is two
    /// ports, 1.0 is one.
    pub fn ports() {
        use core::arch::asm;
        if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512ifma")) {
            println!("ports          no AVX-512 IFMA on this CPU");
            return;
        }
        const IT: u64 = 50_000_000;
        macro_rules! timed {
            ($k:literal; $($ins:literal),*) => {{
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let s = Instant::now();
                    // SAFETY: register-only instructions the CPU was checked for; every
                    // register written is declared.
                    unsafe {
                        asm!(
                            "vpternlogq zmm16, zmm16, zmm16, 0xff",
                            "vpsrlq zmm16, zmm16, 13",
                            "vmovdqa64 zmm17, zmm16",
                            "vmovdqa64 zmm0, zmm16", "vmovdqa64 zmm1, zmm16",
                            "vmovdqa64 zmm2, zmm16", "vmovdqa64 zmm3, zmm16",
                            "vmovdqa64 zmm4, zmm16", "vmovdqa64 zmm5, zmm16",
                            "vmovdqa64 zmm6, zmm16", "vmovdqa64 zmm7, zmm16",
                            "2:", $($ins,)* "dec {c}", "jnz 2b",
                            c = inout(reg) IT => _,
                            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                            out("zmm16") _, out("zmm17") _,
                            options(nomem, nostack),
                        );
                    }
                    best = best.min(s.elapsed().as_nanos() as f64 / IT as f64 / $k as f64);
                }
                best
            }};
        }
        let report = |name: &str, latency: f64, k1: f64, k4: f64, k8: f64| {
            let cycle = k1 / latency;
            println!(
                "ports {name:<16} cycles an instruction: 4 chains {:5.2}, 8 chains {:5.2}   [one chain {k1:.3} ns = {latency} cycles, {:.2} GHz]",
                k4 / cycle,
                k8 / cycle,
                1.0 / cycle
            );
        };
        {
            let k1 = timed!(1; "vpmadd52luq zmm0, zmm0, zmm17");
            let k4 = timed!(4;
                "vpmadd52luq zmm0, zmm0, zmm17", "vpmadd52luq zmm1, zmm1, zmm17", "vpmadd52luq zmm2, zmm2, zmm17", "vpmadd52luq zmm3, zmm3, zmm17");
            let k8 = timed!(8;
                "vpmadd52luq zmm0, zmm0, zmm17", "vpmadd52luq zmm1, zmm1, zmm17", "vpmadd52luq zmm2, zmm2, zmm17", "vpmadd52luq zmm3, zmm3, zmm17", "vpmadd52luq zmm4, zmm4, zmm17", "vpmadd52luq zmm5, zmm5, zmm17", "vpmadd52luq zmm6, zmm6, zmm17", "vpmadd52luq zmm7, zmm7, zmm17");
            report("vpmadd52luq zmm", 4.0, k1, k4, k8);
        }
        {
            let k1 = timed!(1; "vpmadd52huq zmm0, zmm0, zmm17");
            let k4 = timed!(4;
                "vpmadd52huq zmm0, zmm0, zmm17", "vpmadd52huq zmm1, zmm1, zmm17", "vpmadd52huq zmm2, zmm2, zmm17", "vpmadd52huq zmm3, zmm3, zmm17");
            let k8 = timed!(8;
                "vpmadd52huq zmm0, zmm0, zmm17", "vpmadd52huq zmm1, zmm1, zmm17", "vpmadd52huq zmm2, zmm2, zmm17", "vpmadd52huq zmm3, zmm3, zmm17", "vpmadd52huq zmm4, zmm4, zmm17", "vpmadd52huq zmm5, zmm5, zmm17", "vpmadd52huq zmm6, zmm6, zmm17", "vpmadd52huq zmm7, zmm7, zmm17");
            report("vpmadd52huq zmm", 4.0, k1, k4, k8);
        }
        {
            let k1 = timed!(1; "vpaddq zmm0, zmm0, zmm17");
            let k4 = timed!(4;
                "vpaddq zmm0, zmm0, zmm17", "vpaddq zmm1, zmm1, zmm17", "vpaddq zmm2, zmm2, zmm17", "vpaddq zmm3, zmm3, zmm17");
            let k8 = timed!(8;
                "vpaddq zmm0, zmm0, zmm17", "vpaddq zmm1, zmm1, zmm17", "vpaddq zmm2, zmm2, zmm17", "vpaddq zmm3, zmm3, zmm17", "vpaddq zmm4, zmm4, zmm17", "vpaddq zmm5, zmm5, zmm17", "vpaddq zmm6, zmm6, zmm17", "vpaddq zmm7, zmm7, zmm17");
            report("vpaddq zmm", 1.0, k1, k4, k8);
        }
        {
            let k1 = timed!(1; "vpsrlq zmm0, zmm0, 1");
            let k4 = timed!(4;
                "vpsrlq zmm0, zmm0, 1", "vpsrlq zmm1, zmm1, 1", "vpsrlq zmm2, zmm2, 1", "vpsrlq zmm3, zmm3, 1");
            let k8 = timed!(8;
                "vpsrlq zmm0, zmm0, 1", "vpsrlq zmm1, zmm1, 1", "vpsrlq zmm2, zmm2, 1", "vpsrlq zmm3, zmm3, 1", "vpsrlq zmm4, zmm4, 1", "vpsrlq zmm5, zmm5, 1", "vpsrlq zmm6, zmm6, 1", "vpsrlq zmm7, zmm7, 1");
            report("vpsrlq zmm, 1", 1.0, k1, k4, k8);
        }
        {
            let k1 = timed!(1; "vpunpcklqdq zmm0, zmm0, zmm17");
            let k4 = timed!(4;
                "vpunpcklqdq zmm0, zmm0, zmm17", "vpunpcklqdq zmm1, zmm1, zmm17", "vpunpcklqdq zmm2, zmm2, zmm17", "vpunpcklqdq zmm3, zmm3, zmm17");
            let k8 = timed!(8;
                "vpunpcklqdq zmm0, zmm0, zmm17", "vpunpcklqdq zmm1, zmm1, zmm17", "vpunpcklqdq zmm2, zmm2, zmm17", "vpunpcklqdq zmm3, zmm3, zmm17", "vpunpcklqdq zmm4, zmm4, zmm17", "vpunpcklqdq zmm5, zmm5, zmm17", "vpunpcklqdq zmm6, zmm6, zmm17", "vpunpcklqdq zmm7, zmm7, zmm17");
            report("vpunpcklqdq zmm", 1.0, k1, k4, k8);
        }
    }
}

fn point_probe<P: BlsCurve>(name: &str, gen: Vec<[P::F; 2]>) {
    let n = gen.len();
    let madd_one = |seed: usize, iters: usize| {
        let mut acc = [Xyzz::<P::F>::ZERO; 4];
        for (k, a) in acc.iter_mut().enumerate() {
            let [x, y] = gen[(seed + k) % n];
            *a = Xyzz::from_affine(x, y);
        }
        for i in 0..iters {
            for (k, a) in acc.iter_mut().enumerate() {
                let [x, y] = gen[(i * 4 + k + 1 + seed) % n];
                a.madd(x, y);
            }
        }
        black_box(acc);
    };
    let iters = 1 << 14;
    let madd = || {
        let s = Instant::now();
        madd_one(0, iters);
        s.elapsed().as_nanos() as f64 / (4 * iters) as f64
    };
    let madd_all = || all_threads(4 * iters, |t| madd_one(t, iters));
    let others: Vec<Xyzz<P::F>> = gen
        .iter()
        .map(|&[x, y]| Xyzz::from_affine(x, y).dbl())
        .collect();
    let add_one = |seed: usize, iters: usize| {
        let mut acc = [Xyzz::<P::F>::ZERO; 4];
        for (k, a) in acc.iter_mut().enumerate() {
            let [x, y] = gen[(seed + k) % n];
            *a = Xyzz::from_affine(x, y);
        }
        for i in 0..iters {
            for (k, a) in acc.iter_mut().enumerate() {
                a.add_assign(&others[(i * 4 + k + 7 + seed) % n]);
            }
        }
        black_box(acc);
    };
    let add = || {
        let s = Instant::now();
        add_one(0, iters);
        s.elapsed().as_nanos() as f64 / (4 * iters) as f64
    };
    let add_all = || all_threads(4 * iters, |t| add_one(t, iters));
    let dbl = || {
        let mut acc = others[0];
        let s = Instant::now();
        for _ in 0..iters {
            acc = acc.dbl();
        }
        black_box(acc);
        s.elapsed().as_nanos() as f64 / iters as f64
    };
    println!(
        "{name} xyzz  madd 1T {:7.1} ns  all-thread {:7.2} ns/op | add 1T {:7.1} ns  all-thread {:7.2} ns/op | dbl latency {:7.1} ns",
        med(madd),
        med(madd_all),
        med(add),
        med(add_all),
        med(dbl)
    );
    let (fast, slow, sum) = per_thread(4 * iters, |t| madd_one(t, iters));
    println!(
        "{name} xyzz  madd, every thread timing itself: fastest {fast:7.1} ns, slowest {slow:7.1} ns, rates summed {sum:.1} M madd/s"
    );
}

fn affine_points<P: BlsCurve>(n: usize, rng: &mut StdRng) -> Vec<[P::F; 2]>
where
    P::ScalarField: UniformRand,
{
    use ark_ec::short_weierstrass::Projective;
    let g = Projective::<P>::generator() * P::ScalarField::rand(rng);
    let mut acc = g;
    let v: Vec<Projective<P>> = (0..n)
        .map(|_| {
            acc += g;
            acc
        })
        .collect();
    Projective::normalize_batch(&v)
        .iter()
        .map(P::raw_xy)
        .collect()
}

fn point() {
    let mut rng = StdRng::seed_from_u64(2);
    point_probe::<g1::Config>("G1", affine_points::<g1::Config>(4096, &mut rng));
    point_probe::<g2::Config>("G2", affine_points::<g2::Config>(4096, &mut rng));
}

/// The scalar fill alone, `inserts` random digits into `buckets` buckets per task.
fn fill_probe<P: BlsCurve>(name: &str, pts: &[[P::F; 2]], buckets: usize, inserts: usize) {
    let batch = 1024.min(buckets / 2);
    let mut rng = StdRng::seed_from_u64(buckets as u64);
    let digits: Vec<(usize, usize)> = (0..inserts)
        .map(|_| (rng.gen_range(0..buckets), rng.gen_range(0..pts.len())))
        .collect();
    let one = |off: usize| -> (f64, f64) {
        let mut f = BucketFill::<P>::new(buckets, batch);
        let s = Instant::now();
        for &(b, k) in &digits {
            f.insert(b, pts[(k + off) % pts.len()]);
        }
        f.settle();
        let fill = s.elapsed().as_nanos() as f64;
        let s = Instant::now();
        black_box(f.running_sum());
        (
            fill / inserts as f64,
            s.elapsed().as_nanos() as f64 / buckets as f64,
        )
    };
    let r = reps();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..r {
        let (x, y) = one(0);
        a.push(x);
        b.push(y);
    }
    let all = med(|| {
        all_threads(inserts, |t| {
            black_box(one(t));
        })
    });
    println!(
        "{name} scalar fill  buckets {buckets:6} batch {batch:4}: insert 1T {:7.1} ns, all-thread {:6.2} ns/insert (incl. running sum) | running sum 1T {:7.1} ns/bucket",
        median(a),
        all,
        median(b)
    );
}

fn fill() {
    let mut rng = StdRng::seed_from_u64(3);
    let p1 = affine_points::<g1::Config>(1 << 16, &mut rng);
    for c in [12, 15, 16] {
        let nb = 1usize << (c - 1);
        fill_probe::<g1::Config>("G1", &p1, nb, 16 * nb);
    }
    let p2 = affine_points::<g2::Config>(1 << 14, &mut rng);
    for c in [12, 15] {
        let nb = 1usize << (c - 1);
        fill_probe::<g2::Config>("G2", &p2, nb, 16 * nb);
    }
}

/// The library MSM on random bases and dense random scalars: ns per bucket insert, with
/// inserts counted as two GLV halves per scalar times the windows (digits are nonzero with
/// probability 1 - 2^-c, ignored).
fn msm_probe<P: MsmCurve<ScalarField = Fr>>(name: &str, log_n: u32)
where
    P::ScalarField: UniformRand,
{
    use ark_ec::short_weierstrass::{Affine, Projective};
    let n = 1usize << log_n;
    let mut rng = StdRng::seed_from_u64(log_n as u64);
    let g = Projective::<P>::generator() * Fr::rand(&mut rng);
    let pts: Vec<Projective<P>> = (0..n)
        .into_par_iter()
        .map(|i| g * Fr::from(i as u64 + 1))
        .collect();
    let aff: Vec<Affine<P>> = Projective::normalize_batch(&pts);
    let bases = Bases::new(&aff);
    let scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
    let _ = black_box(msm(&bases, &scalars));
    let t = med(|| {
        let s = Instant::now();
        let _ = black_box(msm(&bases, &scalars));
        s.elapsed().as_nanos() as f64 / 1e6
    });
    println!(
        "{name} msm 2^{log_n} dense ({}): {t:8.2} ms",
        if std::env::var("G16_BLS_MSM_IFMA").is_ok_and(|v| v == "0") {
            "scalar fill"
        } else {
            "IFMA where available"
        }
    );
}

fn msm_all() {
    msm_probe::<g1::Config>("G1", 16);
    msm_probe::<g1::Config>("G1", 18);
    msm_probe::<g1::Config>("G1", 20);
    msm_probe::<g2::Config>("G2", 16);
    msm_probe::<g2::Config>("G2", 18);
}

/// u64s in a gathered row: an IFMA G1 base on x86_64, a scalar G1 slot elsewhere.
const ROW: usize = if cfg!(target_arch = "x86_64") { 16 } else { 12 };

fn mem() {
    let threads = rayon::current_num_threads();
    for kib in [
        64usize,
        1 << 10,
        4 << 10,
        8 << 10,
        32 << 10,
        128 << 10,
        512 << 10,
        2048 << 10,
    ] {
        let len = kib << 7;
        let bytes = (kib << 10) as f64;
        // Every thread a table of its own while that fits a cache, one shared above.
        let private = kib <= 32 << 10;
        let tables: Vec<Vec<u64>> = (0..if private { threads } else { 1 })
            .map(|_| (0..len as u64).collect())
            .collect();
        let v = &tables[0];
        // At least 64 MiB of traffic a measurement.
        let passes = ((64usize << 10) / kib).max(1);
        let sum = |v: &[u64]| v.iter().fold(0u64, |a, &x| a.wrapping_add(x));
        black_box(sum(v));
        let read1 = med_rate(|| {
            let s = Instant::now();
            for _ in 0..passes {
                black_box(sum(black_box(v)));
            }
            passes as f64 * bytes / s.elapsed().as_nanos() as f64
        });
        let read_all = med_rate(|| {
            let s = Instant::now();
            if private {
                rayon::broadcast(|c| {
                    for _ in 0..passes {
                        black_box(sum(black_box(&tables[c.index()])));
                    }
                });
                (threads * passes) as f64 * bytes / s.elapsed().as_nanos() as f64
            } else {
                black_box(
                    v.par_chunks(len.div_ceil(threads))
                        .map(sum)
                        .reduce(|| 0, u64::wrapping_add),
                );
                bytes / s.elapsed().as_nanos() as f64
            }
        });
        // Copy: bytes copied a second, so the traffic is twice that.
        let mut dst: Vec<Vec<u64>> = tables.iter().map(|t| vec![0u64; t.len()]).collect();
        let copy1 = med_rate(|| {
            let d = &mut dst[0];
            let s = Instant::now();
            for _ in 0..passes {
                d.copy_from_slice(black_box(v));
                black_box(&mut *d);
            }
            passes as f64 * bytes / s.elapsed().as_nanos() as f64
        });
        let copy_all = med_rate(|| {
            let s = Instant::now();
            if private {
                dst.par_iter_mut().zip(&tables).for_each(|(d, t)| {
                    for _ in 0..passes {
                        d.copy_from_slice(black_box(t));
                        black_box(&mut *d);
                    }
                });
                (threads * passes) as f64 * bytes / s.elapsed().as_nanos() as f64
            } else {
                let chunk = len.div_ceil(threads);
                dst[0]
                    .par_chunks_mut(chunk)
                    .zip(v.par_chunks(chunk))
                    .for_each(|(d, t)| d.copy_from_slice(t));
                bytes / s.elapsed().as_nanos() as f64
            }
        });
        drop(dst);
        // Random rows gathered from a table this size.
        let rows = len / ROW;
        let idx: Vec<u32> = {
            let mut rng = StdRng::seed_from_u64(kib as u64);
            (0..1 << 20)
                .map(|_| rng.gen_range(0..rows as u32))
                .collect()
        };
        let gather = |v: &[u64], idx: &[u32]| {
            let mut a = 0u64;
            for &i in idx {
                let r = &v[i as usize * ROW..i as usize * ROW + ROW];
                a = a.wrapping_add(r[0] ^ r[ROW - 1] ^ r[ROW / 2]);
            }
            a
        };
        let g1 = med(|| {
            let s = Instant::now();
            black_box(gather(v, &idx));
            s.elapsed().as_nanos() as f64 / idx.len() as f64
        });
        let ga = med(|| {
            let s = Instant::now();
            if private {
                rayon::broadcast(|c| black_box(gather(&tables[c.index()], &idx)));
                s.elapsed().as_nanos() as f64 / (threads * idx.len()) as f64
            } else {
                black_box(
                    idx.par_chunks(idx.len().div_ceil(threads))
                        .map(|i| gather(v, i))
                        .reduce(|| 0, u64::wrapping_add),
                );
                s.elapsed().as_nanos() as f64 / idx.len() as f64
            }
        });
        let size = if kib < 1024 {
            format!("{kib} KiB")
        } else {
            format!("{} MiB", kib >> 10)
        };
        println!(
            "mem {size:>8} ({})  seq read 1T {read1:6.1} GB/s  all {read_all:6.1} | copy 1T {copy1:6.1} GB/s  all {copy_all:6.1} | random {} B row 1T {g1:6.2} ns  all-thread {ga:6.3} ns/row ({:.1} GB/s)",
            if private { "a thread" } else { "shared  " },
            ROW * 8,
            (ROW * 8) as f64 / ga
        );
    }
}

/// Fork/join costs, `(join, par_iter of 2t empty tasks, broadcast)` in ns per call.
fn pool_costs() -> (f64, f64, f64) {
    let t = rayon::current_num_threads();
    let join = med(|| {
        let iters = 10_000;
        let s = Instant::now();
        for _ in 0..iters {
            rayon::join(|| black_box(1), || black_box(2));
        }
        s.elapsed().as_nanos() as f64 / iters as f64
    });
    let par = med(|| {
        let iters = 2_000;
        let s = Instant::now();
        for _ in 0..iters {
            (0..2 * t).into_par_iter().for_each(|i| {
                black_box(i);
            });
        }
        s.elapsed().as_nanos() as f64 / iters as f64
    });
    let bcast = med(|| {
        let iters = 2_000;
        let s = Instant::now();
        for _ in 0..iters {
            rayon::broadcast(|c| black_box(c.index()));
        }
        s.elapsed().as_nanos() as f64 / iters as f64
    });
    (join, par, bcast)
}

/// From the main thread, which injects each call into the pool and waits as a prove's
/// top-level calls do, then from a pool thread, as every nested call does.
fn pool() {
    let t = rayon::current_num_threads();
    let (j, p, b) = pool_costs();
    println!(
        "rayon ({t} threads) from outside: empty join {j:.0} ns, par_iter of {} empty tasks {p:.0} ns, broadcast {b:.0} ns",
        2 * t
    );
    let inner = rayon::ThreadPoolBuilder::new()
        .num_threads(t)
        .build()
        .unwrap();
    let (j, p, b) = inner.install(pool_costs);
    println!(
        "rayon ({t} threads) from inside:  empty join {j:.0} ns, par_iter of {} empty tasks {p:.0} ns, broadcast {b:.0} ns",
        2 * t
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want = |s: &str| args.is_empty() || args.iter().any(|a| a == s);
    println!(
        "threads {}, reps {} ({}), ifma env {:?}",
        rayon::current_num_threads(),
        reps(),
        if best() { "best" } else { "median" },
        std::env::var("G16_BLS_MSM_IFMA").ok()
    );
    if want("field") {
        field();
    }
    if want("inv") {
        inv();
    }
    if want("binv") {
        binv();
    }
    if want("ports") {
        ports();
    }
    if want("point") {
        point();
    }
    if want("fill") {
        fill();
    }
    if want("msm") {
        msm_all();
    }
    if want("mem") {
        mem();
    }
    if want("pool") {
        pool();
    }
}
