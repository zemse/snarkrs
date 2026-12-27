//! The two ceremony primitives that are not a multiexp, beside [`crate::MsmBackend`].
//!
//! `setup` is the only ceremony command an MSM accelerates. The other two expensive ones
//! are shaped differently and each needs its own seam:
//!
//! * `ptau prepare` is an inverse FFT **over the group**, where every butterfly twiddle is
//!   a full 254-bit point scalar multiplication. Measured at power 16, `point_times_fr` is
//!   99.2% of the command and the transform's `log(n)` passes are strictly sequential, so
//!   the unit a device wants is one whole block, not one butterfly. [`GroupFft`] is cut at
//!   `ifft`, which owns every pass and none of the delicate work: the two-coset split, the
//!   batch inversion back to affine and the file layout stay on the host.
//! * `ptau contribute`, `ptau beacon`, `zkey contribute` and `zkey beacon` are all one
//!   loop, `P_i *= first * inc^i`. Measured on a 2^20 zkey it is 97% of the command and
//!   over 99% of that one loop. [`KeyScale`] is that loop, N points in and N points out.
//!
//! Both live here rather than in `snarkrs-ceremony` so that a backend crate can implement them
//! without depending on the ceremony's file readers, and both take host slices rather than
//! device handles: on unified memory that is a `copy_from_slice`, and on a discrete card
//! the transfer is a rounding error against `n log n` point multiplications.
//!
//! Neither trait is fallible in the sense the CPU is. A failure here is a lost device or a
//! kernel that would not build, never a numeric one, so the error carries which backend and
//! which primitive rather than anything about the input.

use ark_ec::short_weierstrass::{Affine, SWCurveConfig};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::raw::{RawFq, RawFq2};
use snarkrs_field::{Bn254, Curve, Fr};

use crate::xyzz::Xyzz;

/// What an accelerated ceremony primitive can fail with.
///
/// Deliberately not `CeremonyError`: that type is about file formats and lives a crate
/// away, and a backend has nothing to say about either.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AccelError {
    /// The backend exists on this machine but has no kernel for this primitive yet. The
    /// command has to stop rather than fall back, for the reason `make_backend` gives:
    /// silently running the other backend is worse than no answer.
    #[error("backend `{backend}` is unavailable for this ceremony command: {reason}")]
    Unimplemented {
        backend: &'static str,
        reason: &'static str,
    },
    /// The device rejected the work, lost it, or handed back something unreadable.
    #[error("backend `{backend}` failed during {op}: {reason}")]
    Device {
        backend: &'static str,
        op: &'static str,
        reason: String,
    },
    /// The caller passed a length or a group this backend cannot take. A bug in the
    /// caller, not in the device.
    #[error("{op}: {reason}")]
    Shape { op: &'static str, reason: String },
}

impl AccelError {
    /// Shorthand for the `Device` arm, which is what every backend raises when a queue
    /// call comes back with an error string.
    pub fn device(backend: &'static str, op: &'static str, reason: impl Into<String>) -> Self {
        Self::Device {
            backend,
            op,
            reason: reason.into(),
        }
    }
}

/// The inverse FFT over a curve group, in place, over the XYZZ form the transform runs in.
///
/// `a.len()` is a power of two and the caller has already bit-reversed nothing: the whole
/// transform is the implementation's, including the `1/n` scaling pass and the reversal of
/// `a[1..]` that the inverse reassembly folds in. See `snarkrs_ceremony::prepare` for what that
/// tail is and why reading half of it produces an answer that is one rotation from correct.
///
/// Points arriving as [`Xyzz::ZERO`] are a live path, not a defensive one: the `power+1`
/// block of ptau section 12 is padded with the point at infinity.
pub trait GroupFft: Send + Sync {
    fn name(&self) -> &'static str;

    /// The smallest block worth sending to this backend. Blocks shorter than this go to
    /// the CPU transform instead.
    ///
    /// Default 1, meaning "everything", which is what the CPU implementation wants. A
    /// device wants a real number here: nearly all of a section's work sits in its top two
    /// blocks, and the ones under any sane crossover are the same short handful at every
    /// power, so a crossover that is roughly right costs nothing and a missing one ships a
    /// path that loses to the CPU on most of the blocks in the section.
    fn min_block(&self) -> usize {
        1
    }

    /// The CPU's throughput on a G1 block against this backend's, permille. With one for
    /// each group `prepare phase2` runs the pool beside the device off one queue of the
    /// four sections' blocks, each side on the group it is better at. 0, the default,
    /// is a section after another, the device on every block from [`Self::min_block`].
    fn cpu_rate_g1(&self) -> usize {
        0
    }
    /// [`Self::cpu_rate_g1`] on G2.
    fn cpu_rate_g2(&self) -> usize {
        0
    }

    fn ifft_g1(&self, a: &mut [Xyzz<RawFq>]) -> Result<(), AccelError>;
    fn ifft_g2(&self, a: &mut [Xyzz<RawFq2>]) -> Result<(), AccelError>;

    /// [`Self::ifft_g1`] over several independent blocks in one call.
    ///
    /// The blocks are separate transforms and the implementation may run them in any
    /// order, or together. The default runs them one at a time, which is all the CPU
    /// wants; a device overrides it to co-schedule their passes, because a small block's
    /// passes cannot fill it alone and a ptau section is mostly blocks like that.
    fn ifft_g1_many(&self, blocks: &mut [&mut [Xyzz<RawFq>]]) -> Result<(), AccelError> {
        for a in blocks.iter_mut() {
            self.ifft_g1(a)?;
        }
        Ok(())
    }

    fn ifft_g2_many(&self, blocks: &mut [&mut [Xyzz<RawFq2>]]) -> Result<(), AccelError> {
        for a in blocks.iter_mut() {
            self.ifft_g2(a)?;
        }
        Ok(())
    }

    /// [`Self::ifft_g1`], with `done` told the ladders behind it as they are run, from any
    /// thread: [`ifft_ladders`] of the block in all. The default tells it once, at the
    /// end; the CPU overrides it, whose largest block is minutes on its own.
    fn ifft_g1_counted(
        &self,
        a: &mut [Xyzz<RawFq>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        self.ifft_g1(a)?;
        done(ifft_ladders(a.len()));
        Ok(())
    }
    /// [`Self::ifft_g1_counted`] on G2.
    fn ifft_g2_counted(
        &self,
        a: &mut [Xyzz<RawFq2>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        self.ifft_g2(a)?;
        done(ifft_ladders(a.len()));
        Ok(())
    }
}

/// Ladders `butterflies` of pass `exp` (from 1) come to, in an inverse FFT of `2^bits`
/// points: none in the first pass, whose twiddles are all one, one for two in the second,
/// one each after that, and two each in the last, which scales by `1/n` as well. What a
/// share of the transform's time is counted in; radix 4 runs three of its four.
pub fn pass_ladders(butterflies: usize, exp: u32, bits: u32) -> u64 {
    let halves = if exp == bits { 4 } else { (exp - 1).min(2) };
    butterflies as u64 * halves as u64 / 2
}

/// [`pass_ladders`] of a whole inverse FFT of `n` points, a power of two.
pub fn ifft_ladders(n: usize) -> u64 {
    let bits = n.trailing_zeros();
    (1..=bits).map(|e| pass_ladders(n / 2, e, bits)).sum()
}

/// A device's ladders for `groth16 setup`'s compose, which runs them beside the pool's:
/// `out[i] = [scalars[i]] points[i]`, as curve points in any representative, since the
/// caller's sums end affine. Points arriving as [`Xyzz::ZERO`] and zero scalars give
/// [`Xyzz::ZERO`].
///
/// A call is one submission the caller waits on, from a thread that is not the pool's, and
/// several threads call at once so the device has one's products while another's are
/// packed and summed.
pub trait Products: Sync {
    /// Products a call should bring in each group: what a submission runs in tens of
    /// milliseconds. A longer call is cut into that many at a time.
    fn piece_g1(&self) -> usize;
    fn piece_g2(&self) -> usize;

    /// Nanoseconds a full-width product in each group, the device alone: where the
    /// caller's split starts, before it has timed a piece.
    fn nanos_g1(&self) -> usize;
    fn nanos_g2(&self) -> usize;

    fn products_g1(
        &self,
        points: &[Xyzz<RawFq>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq>>, AccelError>;
    fn products_g2(
        &self,
        points: &[Xyzz<RawFq2>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq2>>, AccelError>;
}

/// A [`GroupFft`] that checks the block length before any backend sees it.
///
/// The trait states that `a.len()` is a power of two and nothing enforces it: a device
/// kernel given another length would read past the twiddle table or return a transform of
/// the wrong size. This wrapper is the one place that turns the precondition into
/// [`AccelError::Shape`], for every backend.
pub struct CheckedGroupFft<F: ?Sized>(pub Box<F>);

fn check_block(op: &'static str, len: usize) -> Result<(), AccelError> {
    if len.is_power_of_two() {
        Ok(())
    } else {
        Err(AccelError::Shape {
            op,
            reason: format!("block length {len} is not a power of two"),
        })
    }
}

impl GroupFft for CheckedGroupFft<dyn GroupFft> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn min_block(&self) -> usize {
        self.0.min_block()
    }

    fn cpu_rate_g1(&self) -> usize {
        self.0.cpu_rate_g1()
    }

    fn cpu_rate_g2(&self) -> usize {
        self.0.cpu_rate_g2()
    }

    fn ifft_g1(&self, a: &mut [Xyzz<RawFq>]) -> Result<(), AccelError> {
        check_block("group ifft over G1", a.len())?;
        self.0.ifft_g1(a)
    }

    fn ifft_g2(&self, a: &mut [Xyzz<RawFq2>]) -> Result<(), AccelError> {
        check_block("group ifft over G2", a.len())?;
        self.0.ifft_g2(a)
    }

    fn ifft_g1_many(&self, blocks: &mut [&mut [Xyzz<RawFq>]]) -> Result<(), AccelError> {
        for b in blocks.iter() {
            check_block("group ifft over G1", b.len())?;
        }
        self.0.ifft_g1_many(blocks)
    }

    fn ifft_g2_many(&self, blocks: &mut [&mut [Xyzz<RawFq2>]]) -> Result<(), AccelError> {
        for b in blocks.iter() {
            check_block("group ifft over G2", b.len())?;
        }
        self.0.ifft_g2_many(blocks)
    }

    fn ifft_g1_counted(
        &self,
        a: &mut [Xyzz<RawFq>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        check_block("group ifft over G1", a.len())?;
        self.0.ifft_g1_counted(a, done)
    }

    fn ifft_g2_counted(
        &self,
        a: &mut [Xyzz<RawFq2>],
        done: &(dyn Fn(u64) + Sync),
    ) -> Result<(), AccelError> {
        check_block("group ifft over G2", a.len())?;
        self.0.ifft_g2_counted(a, done)
    }
}

/// A curve the ceremony seams take: what [`KeyScale`]'s defaults need of it beyond
/// [`Curve`], the CPU's constant-time ladders and the shortest call worth an engine.
pub trait SeamCurve: Curve {
    /// [`KeyScale::min_points`]' default: 0 on BN254, whose engines take every call they
    /// are given, and `usize::MAX` on BLS12-381, where the ceremony keeps everything on its
    /// CPU path unless the engine opts in.
    const KEY_MIN_POINTS: usize;

    /// `P_i *= first * inc^i` in place for secret `first` and `inc`, every point in the
    /// prime-order subgroup: [`crate::glv::secret::scale_secret`] on BN254 and
    /// [`crate::bls12_381::accel::scale_secret`] on BLS12-381.
    fn scale_secret_g1(
        points: &mut [Self::G1Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    );
    /// [`Self::scale_secret_g1`] on G2.
    fn scale_secret_g2(
        points: &mut [Self::G2Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    );
}

impl SeamCurve for Bn254 {
    const KEY_MIN_POINTS: usize = 0;

    fn scale_secret_g1(points: &mut [snarkrs_field::G1Affine], first: Fr, inc: Fr) {
        crate::glv::secret::scale_secret(points, first, inc)
    }
    fn scale_secret_g2(points: &mut [snarkrs_field::G2Affine], first: Fr, inc: Fr) {
        crate::glv::secret::scale_secret(points, first, inc)
    }
}

impl SeamCurve for Bls12_381 {
    const KEY_MIN_POINTS: usize = usize::MAX;

    fn scale_secret_g1(
        points: &mut [snarkrs_field::bls12_381::G1Affine],
        first: snarkrs_field::bls12_381::Fr,
        inc: snarkrs_field::bls12_381::Fr,
    ) {
        crate::bls12_381::accel::scale_secret(points, first, inc)
    }
    fn scale_secret_g2(
        points: &mut [snarkrs_field::bls12_381::G2Affine],
        first: snarkrs_field::bls12_381::Fr,
        inc: snarkrs_field::bls12_381::Fr,
    ) {
        crate::bls12_381::accel::scale_secret(points, first, inc)
    }
}

/// `batchApplyKey` (`build_curve_jacobian_a0.js:1289-1310`): replace `P_i` by
/// `P_i * (first * inc^i)` in place, on either curve; `dyn KeyScale` is BN254's.
///
/// `inc == 1` is the constant-scalar case both zkey commands use, and it is not a separate
/// entry point because it is not a separate kernel: `Fr::one().pow(k)` is exactly one, so
/// the geometric walk degenerates on its own.
///
/// The multiplier is the scalar's mathematical value, not its Montgomery residue:
/// `g1m_timesFr` de-Montgomeries before multiplying (`build_bn128.js:54-72`).
///
/// Output is affine, which is the whole reason this is one call and not N: a per-point
/// `into_affine` is a modular inversion each, and at 2^20 points that inversion is the
/// command. Montgomery's trick needs exactly one inversion per batch, so a backend with no
/// device-side inverse can legitimately take the single accumulated product back to the
/// host for it.
pub trait KeyScale<C: SeamCurve = Bn254>: Send + Sync {
    fn name(&self) -> &'static str;

    /// The fewest points a call should bring; the ceremony keeps shorter ones on its CPU
    /// path. [`SeamCurve::KEY_MIN_POINTS`] unless the engine says otherwise.
    fn min_points(&self) -> usize {
        C::KEY_MIN_POINTS
    }

    /// Megabytes of a file's points a phase 1 contribution should bring a secret call. It
    /// reads, scales and writes that much at a time and holds it three times over, so 16
    /// unless a call has a cost of its own to spread, as a device's has.
    fn secret_megabytes(&self) -> usize {
        16
    }

    fn apply_key_g1(
        &self,
        points: &mut [C::G1Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError>;
    fn apply_key_g2(
        &self,
        points: &mut [C::G2Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError>;

    /// [`Self::apply_key_g1`] when `first` and `inc` are a contribution's private scalars:
    /// every point in the prime-order subgroup. The CPU's constant-time ladders
    /// ([`SeamCurve::scale_secret_g1`]) whatever the engine, unless it overrides this with
    /// a path that makes the same promise.
    fn apply_secret_key_g1(
        &self,
        points: &mut [C::G1Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        C::scale_secret_g1(points, first, inc);
        Ok(())
    }

    /// [`Self::apply_secret_key_g1`] on G2.
    fn apply_secret_key_g2(
        &self,
        points: &mut [C::G2Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        C::scale_secret_g2(points, first, inc);
        Ok(())
    }

    /// Bytes [`Self::apply_secret_key_g1`] and its G2 twin keep in locked memory
    /// ([`snarkrs_field::secmem`]) at one time, past the CPU ladders' own scratch.
    fn secret_bytes(&self) -> usize {
        0
    }
}

/// G1, as a parameter of the code [`SeamGroup`] makes generic over the two groups.
pub struct G1;
/// G2, likewise.
pub struct G2;

/// One group of `C`'s call into [`KeyScale`], so code generic over the group reaches the
/// method of its own: `_g1` for [`G1`], `_g2` for [`G2`], on either curve.
pub trait SeamGroup<C: SeamCurve>: Send + Sync + 'static {
    type Config: SWCurveConfig<ScalarField = C::ScalarField>;

    /// [`KeyScale::apply_key_g1`] or `_g2`.
    fn apply_key_on(
        key: &dyn KeyScale<C>,
        points: &mut [Affine<Self::Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError>;
    /// [`KeyScale::apply_secret_key_g1`] or `_g2`.
    fn apply_secret_key_on(
        key: &dyn KeyScale<C>,
        points: &mut [Affine<Self::Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError>;
}

impl<C: SeamCurve> SeamGroup<C> for G1 {
    type Config = C::G1Config;

    #[inline]
    fn apply_key_on(
        key: &dyn KeyScale<C>,
        points: &mut [Affine<C::G1Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        key.apply_key_g1(points, first, inc)
    }
    #[inline]
    fn apply_secret_key_on(
        key: &dyn KeyScale<C>,
        points: &mut [Affine<C::G1Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        key.apply_secret_key_g1(points, first, inc)
    }
}

impl<C: SeamCurve> SeamGroup<C> for G2 {
    type Config = C::G2Config;

    #[inline]
    fn apply_key_on(
        key: &dyn KeyScale<C>,
        points: &mut [Affine<C::G2Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        key.apply_key_g2(points, first, inc)
    }
    #[inline]
    fn apply_secret_key_on(
        key: &dyn KeyScale<C>,
        points: &mut [Affine<C::G2Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        key.apply_secret_key_g2(points, first, inc)
    }
}
