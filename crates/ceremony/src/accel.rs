//! The CPU side of [`GroupFft`] and [`KeyScale`], and the reference every other
//! implementation of them is compared against.
//!
//! Both are the code the commands used to call directly, moved behind the trait: the
//! ceremony's whole claim is that its output is byte-identical to snarkjs 0.8.1, so the CPU
//! path a `--backend cpu` run takes has to produce the same points it did before there was
//! a flag. Every output is affine, which is canonical, so how a point is computed is free.

use ark_ec::short_weierstrass::Affine;
use rayon::prelude::*;
use snarkrs_field::raw::{RawFq, RawFq2};
use snarkrs_field::{Field, Fr, G1Affine, G2Affine};
use snarkrs_msm::glv;
use snarkrs_msm::xyzz::Xyzz;
use snarkrs_msm::{AccelError, GroupFft, KeyScale};

use crate::prepare::PrepareCurve;

/// Points per rayon task inside one applied-key chunk, which is also the batch
/// [`glv::mul_batch`] shares its inversions across.
///
/// The scalar sequence `first * inc^i` is a serial recurrence, so each task recovers its
/// own head with a single `inc^(k*SUBCHUNK)` exponentiation and then carries the product
/// forward locally. Per-point exponentiation would also parallelise but costs a 254-bit
/// `Fr` power per point next to one point multiplication, which is a few percent of the
/// work for nothing. The batch wants to be large: an addition step involves the sixth of
/// it whose digit is nonzero, and one inversion is spread over those. Phase 1 calls with
/// sixteen response chunks (262144 G1 or 131072 G2 points), zkey contribute with 65536.
const KEY_SUBCHUNK: usize = 2048;

/// Points per rayon task in [`apply_fixed_g1`]. Each ladder step there is one scalar
/// inversion for the task, next to a handful of vector products per eight points, so the
/// task wants to be large, but its odd-multiple tables (three vectors of eight entries per
/// eight points, 4 MB at 8192) want to stay near L2. 4096 measured a few percent faster
/// than 8192 or 2048, and leaves `zkey contribute`'s 2^18-point chunk 64 tasks to spread.
const FIXED_SUBCHUNK: usize = 4096;

/// The group FFT on the CPU: `crate::prepare::ifft` behind the trait.
pub struct CpuGroupFft;

impl GroupFft for CpuGroupFft {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn ifft_g1(&self, a: &mut [Xyzz<RawFq>]) -> Result<(), AccelError> {
        self.ifft_g1_counted(a, &|_| ())
    }

    fn ifft_g2(&self, a: &mut [Xyzz<RawFq2>]) -> Result<(), AccelError> {
        self.ifft_g2_counted(a, &|_| ())
    }

    fn ifft_g1_counted(
        &self,
        a: &mut [Xyzz<RawFq>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        crate::prepare::ifft(a, done);
        Ok(())
    }

    fn ifft_g2_counted(
        &self,
        a: &mut [Xyzz<RawFq2>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        crate::prepare::ifft(a, done);
        Ok(())
    }
}

/// `batchApplyKey` on the CPU, for both phases.
pub struct CpuKeyScale;

impl KeyScale for CpuKeyScale {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn apply_key_g1(&self, points: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        if inc == Fr::ONE {
            apply_fixed_g1(points, first);
        } else {
            apply_key(points, first, inc);
        }
        Ok(())
    }

    fn apply_key_g2(&self, points: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        apply_key(points, first, inc);
        Ok(())
    }
}

/// `P_i *= k` over one chunk, in place: [`apply_key`] with `inc = 1`, which is all of
/// `zkey contribute` and `zkey beacon`. One scalar means one ladder for every point, so
/// [`glv::mul_fixed_g1`] runs it eight points a vector where it can; a chunk it declines
/// goes through [`glv::mul_batch_in`] exactly as [`apply_key`] would take it.
fn apply_fixed_g1(points: &mut [G1Affine], k: Fr) {
    points
        .par_chunks_mut(FIXED_SUBCHUNK)
        .for_each_init(glv::BatchState::default, |st, chunk| {
            if glv::mul_fixed_g1(chunk, &k) {
                return;
            }
            let scalars = vec![k; chunk.len()];
            let input = chunk.to_vec();
            glv::mul_batch_in(st, &input, &scalars, chunk);
        });
}

/// `P_i *= first * inc^i` over one chunk, in place.
///
/// One `Fr` exponentiation per task and then a running product, so the recurrence
/// parallelises without changing which scalar any point gets. The products are
/// [`glv::mul_batch`]: GLV on raw limbs, every point of the task in lockstep in affine
/// coordinates with one shared inversion a step, where arkworks' affine multiply is plain
/// double-and-add over all 254 bits. Affine is canonical, so the bytes are the same.
fn apply_key<P: PrepareCurve>(points: &mut [Affine<P>], first: Fr, inc: Fr) {
    points
        .par_chunks_mut(KEY_SUBCHUNK)
        .enumerate()
        .for_each_init(glv::BatchState::default, |st, (k, chunk)| {
            let mut t = first * inc.pow([(k * KEY_SUBCHUNK) as u64]);
            let scalars: Vec<Fr> = (0..chunk.len())
                .map(|_| {
                    let s = t;
                    t *= inc;
                    s
                })
                .collect();
            let input = chunk.to_vec();
            glv::mul_batch_in(st, &input, &scalars, chunk);
        });
}
