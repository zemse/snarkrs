//! The raw operations `speed` times on every core at once, and what it needs of a curve
//! that [`CliCurve`] and [`CliCeremony`] do not say. The arithmetic is the raw-limb layer
//! the CPU engines run on; where a CPU has AVX-512 IFMA the engines run vector versions of
//! it, which show in the kernels' rates and not here.

use std::hint::black_box;
use std::time::{Duration, Instant};

use anyhow::Result;
use ark_ec::pairing::Pairing;
use snarkrs_ceremony::{bls, prepare, CeremonyError};
use snarkrs_field::bls12_381::{self as bls_field, Bls12_381};
use snarkrs_field::raw::{RawFq, RawFq2, RawFr};
use snarkrs_field::{g1, g2, Bn254};
use snarkrs_msm::bls12_381::batch;
use snarkrs_msm::xyzz::{RawCurve, Xyzz};
use snarkrs_msm::{glv, AccelError};

use super::synth::Points;
use crate::bench::process_cpu_ms;
use crate::curve::{CliCeremony, CliCurve};

/// A single operation, in the table's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    FrMul,
    FqMul,
    G1Add,
    G2Add,
    G1Mul,
    G2Mul,
    Pairing,
}

impl Op {
    pub const ALL: [Op; 7] = [
        Op::FrMul,
        Op::FqMul,
        Op::G1Add,
        Op::G2Add,
        Op::G1Mul,
        Op::G2Mul,
        Op::Pairing,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Op::FrMul => "Fr mul",
            Op::FqMul => "Fq mul",
            Op::G1Add => "G1 mixed add",
            Op::G2Add => "G2 mixed add",
            Op::G1Mul => "G1 scalar mul",
            Op::G2Mul => "G2 scalar mul",
            Op::Pairing => "pairing",
        }
    }
}

/// Steps of a chain between two looks at the clock, and chains side by side, so a core's
/// multiplier has independent work to overlap as the engines give it.
const ROUNDS: usize = 512;
const CHAINS: usize = 8;

/// Points of a batched ladder, which shares its inversions across them.
const BATCH: usize = 512;

/// `op` on [`CHAINS`] values, [`ROUNDS`] times each, and how many operations that is.
#[inline]
fn chains<T: Copy>(seeds: impl Fn(usize) -> T, op: impl Fn(T) -> T) -> u64 {
    let mut x: [T; CHAINS] = black_box(std::array::from_fn(seeds));
    for _ in 0..ROUNDS {
        for v in &mut x {
            *v = op(*v);
        }
    }
    black_box(x);
    (ROUNDS * CHAINS) as u64
}

/// The most operations a second the whole rayon pool does, over five slices of `seconds`,
/// and the share of the cores the pool had meanwhile ([`share`]). Each thread times itself,
/// so the slower cores of a machine with two kinds do not hold the count of the faster ones.
pub fn all_cores(seconds: f64, step: impl Fn() -> u64 + Sync) -> (f64, f64) {
    const SLICES: u32 = 5;
    let slice = Duration::from_secs_f64(seconds) / SLICES;
    let rate = || -> f64 {
        let threads = rayon::broadcast(|_| {
            let (start, mut ops) = (Instant::now(), 0);
            while ops == 0 || start.elapsed() < slice {
                ops += step();
            }
            ops as f64 / start.elapsed().as_secs_f64()
        });
        threads.iter().sum()
    };
    (0..SLICES)
        .map(|_| {
            let mut best = 0.0;
            let share = share(|| best = rate());
            (best, share)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("five slices")
}

/// The CPU time this process took over `busy`, which keeps every thread of the pool at
/// work, as a share of all of it: 1 on an idle machine, less by what others run. 1 where
/// the system does not say.
pub fn share(busy: impl FnOnce()) -> f64 {
    let (start, cpu) = (Instant::now(), process_cpu_ms());
    busy();
    let cpu = (process_cpu_ms() - cpu) / 1e3;
    let all = start.elapsed().as_secs_f64() * rayon::current_num_threads() as f64;
    match cpu / all {
        share if share.is_finite() => share.clamp(0.05, 1.0),
        _ => 1.0,
    }
}

/// [`share`] of a few milliseconds of nothing.
pub fn idle_share() -> f64 {
    const SPIN: Duration = Duration::from_millis(8);
    share(|| {
        rayon::broadcast(|_| {
            let start = Instant::now();
            while start.elapsed() < SPIN {
                std::hint::spin_loop();
            }
        });
    })
}

/// A curve `speed` measures.
pub trait SpeedCurve: CliCurve + CliCeremony {
    /// A few hundred to a few thousand of `op` on this thread, and how many.
    fn step(op: Op, points: &Points<Self>, scalars: &[Self::ScalarField]) -> u64;

    /// Waits for the kernels `msm` compiles on the side, which setup would start without.
    fn ready(msm: &Self::Msm<'static>);

    /// `[k_i] P_i` in G1 and in G2 on the device behind `msm`: `None` where it has no such
    /// kernel of its own and setup's products are the CPU's.
    #[allow(clippy::type_complexity)]
    fn products_g1<'a>(
        msm: &'a Self::Msm<'static>,
        points: &'a [Self::G1Affine],
        scalars: &'a [Self::ScalarField],
    ) -> Option<Box<dyn Fn() -> Result<(), AccelError> + 'a>>;
    #[allow(clippy::type_complexity)]
    fn products_g2<'a>(
        msm: &'a Self::Msm<'static>,
        points: &'a [Self::G2Affine],
        scalars: &'a [Self::ScalarField],
    ) -> Option<Box<dyn Fn() -> Result<(), AccelError> + 'a>>;

    /// [`CliCeremony::group_fft`]'s transform of one G2 block, beside
    /// `CeremonyCurve::lagrange_evaluations_g1`.
    fn lagrange_g2(
        points: &[Self::G2Affine],
        fft: &Self::GroupFft<'static>,
    ) -> Result<Vec<Self::G2Affine>, CeremonyError>;

    /// The smallest block `fft` takes, as a power, and whether `prepare phase2` runs the
    /// CPU beside it.
    fn fft_shape(fft: &Self::GroupFft<'static>) -> (u32, bool);
}

/// The power of the smallest block of at least `points`, past every size for `usize::MAX`.
fn block_power(points: usize) -> u32 {
    points.checked_next_power_of_two().map_or(64, usize::ilog2)
}

fn xyzz<P: RawCurve>(p: &ark_ec::short_weierstrass::Affine<P>) -> Xyzz<P::RF> {
    let (x, y) = P::raw_xy(p);
    let mut out = Xyzz::ZERO;
    out.madd(x, y);
    out
}

impl SpeedCurve for Bn254 {
    fn step(op: Op, p: &Points<Self>, k: &[snarkrs_field::Fr]) -> u64 {
        match op {
            Op::FrMul => {
                let b = RawFr::from_fr(&k[CHAINS]);
                chains(|i| RawFr::from_fr(&k[i]), |x| x.mul(b))
            }
            Op::FqMul => {
                let b = RawFq::from_fq(&p.g1[CHAINS].x);
                chains(|i| RawFq::from_fq(&p.g1[i].x), |x| x.mul(b))
            }
            Op::G1Add => {
                let (x, y) = <g1::Config as RawCurve>::raw_xy(&p.g1[CHAINS]);
                let add = |mut a: Xyzz<RawFq>| {
                    a.madd(x, y);
                    a
                };
                chains(|i| xyzz(&p.g1[i]), add)
            }
            Op::G2Add => {
                let (x, y) = <g2::Config as RawCurve>::raw_xy(&p.g2[CHAINS]);
                let add = |mut a: Xyzz<RawFq2>| {
                    a.madd(x, y);
                    a
                };
                chains(|i| xyzz(&p.g2[i]), add)
            }
            Op::G1Mul => {
                let mut out = p.g1[..BATCH].to_vec();
                glv::mul_batch(&p.g1[..BATCH], &k[..BATCH], &mut out);
                black_box(out).len() as u64
            }
            Op::G2Mul => {
                let mut out = p.g2[..BATCH].to_vec();
                glv::mul_batch(&p.g2[..BATCH], &k[..BATCH], &mut out);
                black_box(out).len() as u64
            }
            Op::Pairing => {
                let _ = black_box(Bn254::pairing(p.g1[0], p.g2[0]));
                1
            }
        }
    }

    /// Only Metal compiles any; it starts on the first ask, takes milliseconds from the
    /// system's shader cache and a few seconds without.
    fn ready(msm: &Self::Msm<'static>) {
        const LIMIT: Duration = Duration::from_secs(30);
        let start = Instant::now();
        while msm.name() == "metal" && msm.products().is_none() && start.elapsed() < LIMIT {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn products_g1<'a>(
        msm: &'a Self::Msm<'static>,
        points: &'a [snarkrs_field::G1Affine],
        scalars: &'a [snarkrs_field::Fr],
    ) -> Option<Box<dyn Fn() -> Result<(), AccelError> + 'a>> {
        let products = msm.products()?;
        let points: Vec<_> = points.iter().map(xyzz).collect();
        Some(Box::new(move || {
            products.products_g1(&points, scalars).map(drop)
        }))
    }

    fn products_g2<'a>(
        msm: &'a Self::Msm<'static>,
        points: &'a [snarkrs_field::G2Affine],
        scalars: &'a [snarkrs_field::Fr],
    ) -> Option<Box<dyn Fn() -> Result<(), AccelError> + 'a>> {
        let products = msm.products()?;
        let points: Vec<_> = points.iter().map(xyzz).collect();
        Some(Box::new(move || {
            products.products_g2(&points, scalars).map(drop)
        }))
    }

    fn lagrange_g2(
        points: &[snarkrs_field::G2Affine],
        fft: &Self::GroupFft<'static>,
    ) -> Result<Vec<snarkrs_field::G2Affine>, CeremonyError> {
        prepare::lagrange_evaluations_g2(points, fft)
    }

    fn fft_shape(fft: &Self::GroupFft<'static>) -> (u32, bool) {
        let beside = fft.cpu_rate_g1() != 0 && fft.cpu_rate_g2() != 0;
        (block_power(fft.min_block()), beside)
    }
}

impl SpeedCurve for Bls12_381 {
    fn step(op: Op, p: &Points<Self>, k: &[bls_field::Fr]) -> u64 {
        use bls_field::point::{BlsCurve, Xyzz};
        use bls_field::raw::{RawFq, RawFq2, RawFr};
        use bls_field::{g1, g2};
        match op {
            Op::FrMul => {
                let b = RawFr::from_fr(&k[CHAINS]);
                chains(|i| RawFr::from_fr(&k[i]), |x| x.mul(b))
            }
            Op::FqMul => {
                let b = g1::Config::raw_xy(&p.g1[CHAINS])[0];
                chains(|i| g1::Config::raw_xy(&p.g1[i])[0], |x: RawFq| x.mul(b))
            }
            Op::G1Add => {
                let [x, y] = g1::Config::raw_xy(&p.g1[CHAINS]);
                let seed = |i: usize| {
                    let [x, y] = g1::Config::raw_xy(&p.g1[i]);
                    Xyzz::<RawFq>::from_affine(x, y)
                };
                chains(seed, |mut a| {
                    a.madd(x, y);
                    a
                })
            }
            Op::G2Add => {
                let [x, y] = g2::Config::raw_xy(&p.g2[CHAINS]);
                let seed = |i: usize| {
                    let [x, y] = g2::Config::raw_xy(&p.g2[i]);
                    Xyzz::<RawFq2>::from_affine(x, y)
                };
                chains(seed, |mut a| {
                    a.madd(x, y);
                    a
                })
            }
            Op::G1Mul => {
                let mut out = p.g1[..BATCH].to_vec();
                batch::scale_in(&mut batch::BatchState::default(), &mut out, &k[..BATCH]);
                black_box(out).len() as u64
            }
            Op::G2Mul => {
                let mut out = p.g2[..BATCH].to_vec();
                batch::scale_in(&mut batch::BatchState::default(), &mut out, &k[..BATCH]);
                black_box(out).len() as u64
            }
            Op::Pairing => {
                let _ = black_box(Bls12_381::pairing(p.g1[0], p.g2[0]));
                1
            }
        }
    }

    fn ready(_: &Self::Msm<'static>) {}

    fn products_g1<'a>(
        msm: &'a Self::Msm<'static>,
        points: &'a [bls_field::G1Affine],
        scalars: &'a [bls_field::Fr],
    ) -> Option<Box<dyn Fn() -> Result<(), AccelError> + 'a>> {
        let ends: Vec<usize> = (1..=points.len()).collect();
        Some(Box::new(move || {
            msm.mul_sums_g1(points, scalars, &ends).map(drop)
        }))
    }

    fn products_g2<'a>(
        msm: &'a Self::Msm<'static>,
        points: &'a [bls_field::G2Affine],
        scalars: &'a [bls_field::Fr],
    ) -> Option<Box<dyn Fn() -> Result<(), AccelError> + 'a>> {
        let ends: Vec<usize> = (1..=points.len()).collect();
        Some(Box::new(move || {
            msm.mul_sums_g2(points, scalars, &ends).map(drop)
        }))
    }

    fn lagrange_g2(
        points: &[bls_field::G2Affine],
        fft: &Self::GroupFft<'static>,
    ) -> Result<Vec<bls_field::G2Affine>, CeremonyError> {
        bls::lagrange_evaluations_with(fft, points)
    }

    fn fft_shape(fft: &Self::GroupFft<'static>) -> (u32, bool) {
        let beside = fft.cpu_rate_g1() != 0 && fft.cpu_rate_g2() != 0;
        (block_power(fft.min_block()), beside)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_power_covers_its_points() {
        for (points, power) in [(1, 0), (2, 1), (1000, 10), (1024, 10), (1025, 11)] {
            assert_eq!(block_power(points), power, "{points}");
        }
        assert_eq!(block_power(usize::MAX), 64);
    }

    #[test]
    fn a_rate_counts_every_thread() {
        let step = || {
            std::thread::sleep(Duration::from_millis(1));
            1
        };
        let (rate, share) = all_cores(0.01, step);
        let threads = rayon::current_num_threads() as f64;
        assert!(rate > 0.0 && rate <= 1000.0 * threads, "{rate}");
        assert!(share <= 1.0, "{share}");
    }
}
