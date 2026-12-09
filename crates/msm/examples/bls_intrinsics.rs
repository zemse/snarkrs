//! The machine's BLS12-381 primitives, not a proving benchmark: what the floors of
//! `BlsCpuBackend`'s segments are computed from. Prints one line per measurement, in ns
//! per operation (lower is better) or GB/s, single thread and over the whole rayon pool.
//!
//! - Fq, Fq2 and Fr on the raw layer and on ark-ff: multiply latency (one dependent chain),
//!   then mul, sqr, add and sub throughput (eight interleaved chains).
//! - Fq on AVX-512 IFMA, eight lanes a vector, where the CPU has it: mul, sqr, add and sub
//!   copied from `snarkrs_msm::bls12_381::ifma`, timed over four interleaved chains.
//! - G1 and G2 XYZZ madd and add, four independent accumulators.
//! - The scalar batched-affine fill (`BucketFill`) per insert, at the bucket counts the
//!   MSMs use, then its running sum per bucket.
//! - The whole MSM per bucket insert on random bases and dense scalars (IFMA unless
//!   `G16_BLS_MSM_IFMA=0`, which is read once a process).
//! - Sequential read bandwidth and random 128 B row gathers at working-set sizes from
//!   L2 to DRAM.
//! - rayon fork/join: an empty `join`, and a `par_iter` of `2 x threads` empty tasks.
//!
//! `cargo run --release -p snarkrs-msm --example bls_intrinsics -- [field|point|fill|msm|mem|pool]...`
//! (default all). `REPS` (default 7) repeats each measurement and prints the median.

use std::hint::black_box;
use std::time::Instant;

use ark_ec::{CurveGroup, PrimeGroup};
use ark_ff::UniformRand;
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::point::{BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2, RawFr};
use snarkrs_field::bls12_381::{g1, g2, Fq, Fq2, Fr};
use snarkrs_msm::bls12_381::{msm, Bases, MsmCurve};

fn reps() -> usize {
    std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median over `reps()` of `f()`, which returns ns per op.
fn med(f: impl Fn() -> f64) -> f64 {
    median((0..reps()).map(|_| f()).collect())
}

/// `f(thread)` on every pool thread at once, returning ns per op of the aggregate: the
/// wall time over `ops` total operations.
fn all_threads(ops_per_thread: usize, f: impl Fn(usize) + Sync) -> f64 {
    let t = rayon::current_num_threads();
    let s = Instant::now();
    rayon::broadcast(|ctx| f(ctx.index()));
    s.elapsed().as_nanos() as f64 / (ops_per_thread * t) as f64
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

/// mul latency, then 1T throughput of mul, sqr, add and sub, then all-thread mul.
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
    let all = med(|| all_threads(CHAIN, |t| chains(&table, Op::Mul, t)));
    println!(
        "{:<14} mul lat {:7.2} ns | 1T tput mul {:7.2}  sqr {:7.2}  add {:6.2}  sub {:6.2} ns | all-thread mul {:7.3} ns/op ({:.0} M/s)",
        name,
        med(lat),
        tput(Op::Mul),
        tput(Op::Sqr),
        tput(Op::Add),
        tput(Op::Sub),
        all,
        1e3 / all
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

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
mod ifma {
    //! `snarkrs_msm::bls12_381::ifma`'s field kernels, copied: radix 2^52, eight limbs,
    //! Montgomery with R = 2^416, values lazy in `[0, 2p)`, one Fq a 64-bit lane.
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
    const fn twice(x: [u64; 6]) -> [u64; 6] {
        [
            x[0] << 1,
            x[1] << 1 | x[0] >> 63,
            x[2] << 1 | x[1] >> 63,
            x[3] << 1 | x[2] >> 63,
            x[4] << 1 | x[3] >> 63,
            x[5] << 1 | x[4] >> 63,
        ]
    }
    const P: [u64; N] = to_52(FQ_MOD);
    const P2: [u64; N] = to_52(twice(FQ_MOD));
    const K0: u64 = FQ_N0 & MASK;

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn splat(c: &[u64; N]) -> V {
        let mut v = [_mm512_setzero_si512(); N];
        for j in 0..N {
            v[j] = _mm512_set1_epi64(c[j] as i64);
        }
        v
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn select(m: __mmask8, if_set: &V, otherwise: &V) -> V {
        let mut r = *otherwise;
        for j in 0..N {
            r[j] = _mm512_mask_blend_epi64(m, otherwise[j], if_set[j]);
        }
        r
    }

    /// Montgomery product `a b / 2^416`. Inputs and output in `[0, 2p)`, limbs normalised.
    /// A column takes at most four terms below 2^52 a row plus the carry, so none overflows
    /// in eight rows.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn mul(a: &V, b: &V) -> V {
        let z = _mm512_setzero_si512();
        let mask = _mm512_set1_epi64(MASK as i64);
        let k0 = _mm512_set1_epi64(K0 as i64);
        let p = splat(&P);
        let mut t = [z; N + 1];
        for &bi in b {
            for j in 0..N {
                t[j] = _mm512_madd52lo_epu64(t[j], a[j], bi);
            }
            for j in 0..N {
                t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], a[j], bi);
            }
            let m = _mm512_madd52lo_epu64(z, t[0], k0);
            for j in 0..N {
                t[j] = _mm512_madd52lo_epu64(t[j], m, p[j]);
            }
            for j in 0..N {
                t[j + 1] = _mm512_madd52hi_epu64(t[j + 1], m, p[j]);
            }
            t[1] = _mm512_add_epi64(t[1], _mm512_srli_epi64::<52>(t[0]));
            for j in 0..N {
                t[j] = t[j + 1];
            }
            t[N] = z;
        }
        let mut r = [z; N];
        r.copy_from_slice(&t[..N]);
        for j in 0..N - 1 {
            r[j + 1] = _mm512_add_epi64(r[j + 1], _mm512_srli_epi64::<52>(r[j]));
            r[j] = _mm512_and_si512(r[j], mask);
        }
        r
    }

    /// `a^2 / 2^416`, the same value [`mul`] gives for `mul(a, a)` and under the same input
    /// bounds, from 36 limb products instead of 64: the 28 cross products are taken once and
    /// doubled. The product is summed in sixteen columns first and reduced after, row by row
    /// as in [`mul`]. No column overflows: each holds at most eight cross terms below 2^52,
    /// doubled, two square terms and two reduction terms a row before its carry is taken.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn sqr(a: &V) -> V {
        let z = _mm512_setzero_si512();
        let mask = _mm512_set1_epi64(MASK as i64);
        let k0 = _mm512_set1_epi64(K0 as i64);
        let p = splat(&P);
        let mut t = [z; 2 * N];
        for i in 0..N {
            for j in i + 1..N {
                t[i + j] = _mm512_madd52lo_epu64(t[i + j], a[i], a[j]);
                t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], a[i], a[j]);
            }
        }
        for c in t.iter_mut() {
            *c = _mm512_add_epi64(*c, *c);
        }
        for i in 0..N {
            t[2 * i] = _mm512_madd52lo_epu64(t[2 * i], a[i], a[i]);
            t[2 * i + 1] = _mm512_madd52hi_epu64(t[2 * i + 1], a[i], a[i]);
        }
        for i in 0..N {
            let m = _mm512_madd52lo_epu64(z, t[i], k0);
            for j in 0..N {
                t[i + j] = _mm512_madd52lo_epu64(t[i + j], m, p[j]);
            }
            for j in 0..N {
                t[i + j + 1] = _mm512_madd52hi_epu64(t[i + j + 1], m, p[j]);
            }
            t[i + 1] = _mm512_add_epi64(t[i + 1], _mm512_srli_epi64::<52>(t[i]));
        }
        let mut r = [z; N];
        r.copy_from_slice(&t[N..]);
        for j in 0..N - 1 {
            r[j + 1] = _mm512_add_epi64(r[j + 1], _mm512_srli_epi64::<52>(r[j]));
            r[j] = _mm512_and_si512(r[j], mask);
        }
        r
    }

    /// `x - m` where that does not borrow, else `x`. Normalised limbs in and out.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn cond_sub(x: &V, m: &[u64; N]) -> V {
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut d = *x;
        let mut borrow = _mm512_setzero_si512();
        for j in 0..N {
            let t = _mm512_sub_epi64(
                _mm512_sub_epi64(x[j], _mm512_set1_epi64(m[j] as i64)),
                borrow,
            );
            borrow = _mm512_srli_epi64::<63>(t);
            d[j] = _mm512_and_si512(t, mask);
        }
        let keep = _mm512_test_epi64_mask(borrow, borrow);
        select(keep, x, &d)
    }

    /// `a + b`, inputs and output in `[0, 2p)`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn add(a: &V, b: &V) -> V {
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut s = [_mm512_setzero_si512(); N];
        let mut carry = _mm512_setzero_si512();
        for j in 0..N {
            let t = _mm512_add_epi64(_mm512_add_epi64(a[j], b[j]), carry);
            carry = _mm512_srli_epi64::<52>(t);
            s[j] = if j < N - 1 {
                _mm512_and_si512(t, mask)
            } else {
                t
            };
        }
        cond_sub(&s, &P2)
    }

    /// `a - b` as `a + 2p - b`, inputs and output in `[0, 2p)`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn sub(a: &V, b: &V) -> V {
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut s = [_mm512_setzero_si512(); N];
        let mut carry = _mm512_setzero_si512();
        for j in 0..N {
            let t = _mm512_add_epi64(
                _mm512_sub_epi64(
                    _mm512_add_epi64(a[j], _mm512_set1_epi64(P2[j] as i64)),
                    b[j],
                ),
                carry,
            );
            // Arithmetic shift: a limb may go negative before the carry settles it.
            carry = _mm512_srai_epi64::<52>(t);
            s[j] = if j < N - 1 {
                _mm512_and_si512(t, mask)
            } else {
                t
            };
        }
        cond_sub(&s, &P2)
    }

    #[derive(Clone, Copy)]
    enum Op {
        Mul,
        Sqr,
        Add,
        Sub,
    }

    /// `CHAINS` interleaved vector chains of `iters` operations each.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn run<const CHAINS: usize>(op: Op, iters: usize, seed: u64) -> V {
        let mut x: [V; CHAINS] = core::array::from_fn(|k| {
            let mut v = [_mm512_setzero_si512(); N];
            for j in 0..N {
                v[j] = _mm512_set1_epi64((((seed + k as u64 + 1) * (j as u64 + 3)) & MASK) as i64);
            }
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
        let lat = || {
            let s = Instant::now();
            black_box(unsafe { run::<1>(Op::Mul, iters, 1) });
            s.elapsed().as_nanos() as f64 / (iters * 8) as f64
        };
        let tput = |op: Op| {
            med(|| {
                let s = Instant::now();
                black_box(unsafe { run::<4>(op, iters, 1) });
                s.elapsed().as_nanos() as f64 / (iters * 4 * 8) as f64
            })
        };
        let all = med(|| {
            all_threads(iters * 4 * 8, |t| {
                black_box(unsafe { run::<4>(Op::Mul, iters, t as u64) });
            })
        });
        println!(
            "{:<14} mul lat {:7.2} ns | 1T tput mul {:7.2}  sqr {:7.2}  add {:6.2}  sub {:6.2} ns | all-thread mul {:7.3} ns/op ({:.0} M/s)   [per lane; latency is one 8-lane chain]",
            "Fq IFMA x8",
            med(lat),
            tput(Op::Mul),
            tput(Op::Sqr),
            tput(Op::Add),
            tput(Op::Sub),
            all,
            1e3 / all
        );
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

fn mem() {
    // Sequential read: sum the u64s.
    for mib in [1usize, 4, 32, 128, 512, 2048] {
        let len = mib << 17;
        let v: Vec<u64> = (0..len as u64).collect();
        let one = |v: &[u64]| v.iter().fold(0u64, |a, &x| a.wrapping_add(x));
        black_box(one(&v));
        let t1 = med(|| {
            let s = Instant::now();
            black_box(one(&v));
            (mib << 20) as f64 / s.elapsed().as_nanos() as f64
        });
        let ta = med(|| {
            let s = Instant::now();
            black_box(
                v.par_chunks(1 << 16)
                    .map(one)
                    .reduce(|| 0, u64::wrapping_add),
            );
            (mib << 20) as f64 / s.elapsed().as_nanos() as f64
        });
        // Random 128 B rows (an IFMA G1 base) gathered from a table this size.
        let rows = (mib << 20) / 128;
        let idx: Vec<u32> = {
            let mut rng = StdRng::seed_from_u64(mib as u64);
            (0..1 << 20)
                .map(|_| rng.gen_range(0..rows as u32))
                .collect()
        };
        let gather = |idx: &[u32]| {
            let mut a = 0u64;
            for &i in idx {
                let r = &v[i as usize * 16..i as usize * 16 + 16];
                a = a.wrapping_add(r[0] ^ r[15] ^ r[8]);
            }
            a
        };
        let g1 = med(|| {
            let s = Instant::now();
            black_box(gather(&idx));
            s.elapsed().as_nanos() as f64 / idx.len() as f64
        });
        let ga = med(|| {
            let s = Instant::now();
            black_box(
                idx.par_chunks(1 << 14)
                    .map(gather)
                    .reduce(|| 0, u64::wrapping_add),
            );
            s.elapsed().as_nanos() as f64 / idx.len() as f64
        });
        println!(
            "mem {mib:5} MiB  seq read 1T {t1:6.1} GB/s  all {ta:6.1} GB/s | random 128 B row 1T {g1:6.2} ns  all-thread {ga:6.3} ns/row ({:.1} GB/s)",
            128.0 / ga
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
        "threads {}, reps {}, ifma env {:?}",
        rayon::current_num_threads(),
        reps(),
        std::env::var("G16_BLS_MSM_IFMA").ok()
    );
    if want("field") {
        field();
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
