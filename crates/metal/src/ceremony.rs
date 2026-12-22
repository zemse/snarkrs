//! The Metal side of the three ceremony seams: [`snarkrs_msm::MsmBackend`],
//! [`snarkrs_msm::GroupFft`] and [`snarkrs_msm::KeyScale`].
//!
//! Separate from [`crate::backend`], which implements `snarkrs_groth16::Backend`, the whole
//! prover. A ceremony command wants one primitive at a time and holds no proving key, so
//! it selects one of these instead. All three take host slices: the ceremony's inputs are
//! mmap'd sections of a multi-gigabyte file that no `prepare` step ever made resident, and
//! on unified memory the upload is a `copy_from_slice` anyway.
//!
//! Nothing here may be shared into `snarkrs-wgpu`. A point scalar multiplication inlines the
//! point operations three or more times over a 256-byte `Xyzz<Fq2>`, which is exactly the
//! shape WebKit 323560 (filed by this project) miscompiles on iOS.

use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use objc2::rc::autoreleasepool;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder};
use rayon::prelude::*;
use snarkrs_field::raw::{RawField, RawFq, RawFq2};
use snarkrs_field::{
    AffineRepr, CurveGroup, Field, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
    Zero,
};
use snarkrs_groth16::ProveError;
use snarkrs_msm::glv::{self, GlvField};
use snarkrs_msm::xyzz::Xyzz;
use snarkrs_msm::{AccelError, GroupFft, KeyScale, MsmBackend, Products};

use crate::check::{self, CurveField, Reduced};
use crate::enc::{dispatch_1d, read_back, set_params};
use crate::fft::{FftKernels, ProductKernels};
use crate::kernels::{CEREMONY_MSL, FR_MSL, MSM_MSL, SEAL_MSL};
use crate::layout::{
    Packed, PackedFq, PackedFq2, PackedFr, PackedG1Affine, PackedG2Affine, PackedScalar,
};
use crate::msm::{MetalMsm, PackedXyzzG1, PackedXyzzG2};
use crate::mtl::{self, Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device};

pub mod secret;
mod shared;
pub use secret::SecretDispatch;

/// The name every error and every `name()` on this side reports, and the spelling
/// `--backend metal` uses.
const BACKEND: &str = "metal";

/// [`MetalMsm`] behind the ceremony's MSM trait.
///
/// A wrapper rather than an `impl` on `MetalMsm` itself, because `MetalMsm`'s own
/// `msm_g1` takes device handles and the trait's takes host slices. Two methods of the
/// same name and different argument types on one type resolve silently in favour of the
/// inherent one, and a reader cannot see which was called.
///
/// Every call uploads its own bases. That is right for `setup`, whose slots are gathered
/// per output point and never repeat a base vector, and it is the reason the slot loop
/// wants `MetalMsm::msm_batch` rather than this trait once a kernel is worth its dispatch:
/// 97,648 slots at 0.149 ms of commit-and-wait each is 14.5 s of round trip on a 45.6 s
/// command.
pub struct MetalMsmBackend {
    msm: MetalMsm,
    products: Arc<OnceLock<Option<ProductKernels>>>,
    /// The thread the first [`MsmBackend::products`] compiles them on.
    compile: Mutex<Option<JoinHandle<()>>>,
}

/// A compile still running is waited for: Metal caches a finished one, and a command
/// shorter than a machine's first compile would otherwise start it again every run and
/// never have the kernels.
impl Drop for MetalMsmBackend {
    fn drop(&mut self) {
        let compile = self.compile.get_mut().unwrap_or_else(|p| p.into_inner());
        if let Some(thread) = compile.take() {
            let _ = thread.join();
        }
    }
}

impl MetalMsmBackend {
    /// Compiles the MSM library. Expensive (about 60 ms of runtime MSL compilation plus
    /// pipeline construction), so it belongs once at the top of a command.
    pub fn new() -> Result<Self, ProveError> {
        Ok(Self::from_msm(MetalMsm::new()?))
    }

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        Ok(Self::from_msm(MetalMsm::with_device(device)?))
    }

    fn from_msm(msm: MetalMsm) -> Self {
        Self {
            msm,
            products: Arc::default(),
            compile: Mutex::default(),
        }
    }

    pub fn msm(&self) -> &MetalMsm {
        &self.msm
    }
}

/// Ceremony callers use the fallible methods. The legacy methods still panic on device
/// failure rather than return a silently wrong point. Neither path guarantees that an
/// output file has not already been created or truncated by the caller.
impl MsmBackend for MetalMsmBackend {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> G1Projective {
        self.try_msm_g1(bases, scalars)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    fn msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> G2Projective {
        self.try_msm_g2(bases, scalars)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    fn try_msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> Result<G1Projective, AccelError> {
        if bases.len() != scalars.len() {
            return Err(AccelError::Shape {
                op: "msm_g1",
                reason: format!("{} bases but {} scalars", bases.len(), scalars.len()),
            });
        }
        let bases = self
            .msm
            .upload_g1_bases(bases)
            .map_err(|e| AccelError::device(BACKEND, "msm_g1 upload bases", e.to_string()))?;
        let scalars = self
            .msm
            .upload_scalars(scalars)
            .map_err(|e| AccelError::device(BACKEND, "msm_g1 upload scalars", e.to_string()))?;
        self.msm
            .msm_g1(&bases, &scalars)
            .map_err(|e| AccelError::device(BACKEND, "msm_g1", e.to_string()))
    }

    fn try_msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> Result<G2Projective, AccelError> {
        if bases.len() != scalars.len() {
            return Err(AccelError::Shape {
                op: "msm_g2",
                reason: format!("{} bases but {} scalars", bases.len(), scalars.len()),
            });
        }
        let bases = self
            .msm
            .upload_g2_bases(bases)
            .map_err(|e| AccelError::device(BACKEND, "msm_g2 upload bases", e.to_string()))?;
        let scalars = self
            .msm
            .upload_scalars(scalars)
            .map_err(|e| AccelError::device(BACKEND, "msm_g2 upload scalars", e.to_string()))?;
        self.msm
            .msm_g2(&bases, &scalars)
            .map_err(|e| AccelError::device(BACKEND, "msm_g2", e.to_string()))
    }

    /// The first call starts the kernels' compile on a thread of its own and has nothing
    /// yet, as every call has until that is done: milliseconds from the shader cache and
    /// seconds on a binary's first run, which setup's pool does not wait for. A compile
    /// that fails leaves the ladders to the pool for good.
    fn products(&self) -> Option<&dyn Products> {
        if std::env::var_os("G16_METAL_PRODUCTS").is_some_and(|v| v == "0") {
            return None;
        }
        let mut compile = self.compile.lock().unwrap_or_else(|p| p.into_inner());
        if compile.is_none() {
            let slot = Arc::clone(&self.products);
            *compile = Some(std::thread::spawn(move || {
                slot.get_or_init(|| {
                    ProductKernels::new()
                        .inspect_err(|e| eprintln!("metal: no product kernels, {e}"))
                        .ok()
                });
            }));
        }
        drop(compile);
        let k: &dyn Products = self.products.get()?.as_ref()?;
        Some(k)
    }
}

/// Nanoseconds a full-width product of [`ProductKernels`] on the M2 Max, a command buffer
/// of [`Products::piece_g1`] or `_g2` and nothing else on the device.
const PRODUCT_NANOS_G1: usize = 700;
const PRODUCT_NANOS_G2: usize = 2560;

impl Products for ProductKernels {
    fn piece_g1(&self) -> usize {
        ProductKernels::piece_g1(self)
    }

    fn piece_g2(&self) -> usize {
        ProductKernels::piece_g2(self)
    }

    fn nanos_g1(&self) -> usize {
        PRODUCT_NANOS_G1
    }

    fn nanos_g2(&self) -> usize {
        PRODUCT_NANOS_G2
    }

    fn products_g1(
        &self,
        points: &[Xyzz<RawFq>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq>>, AccelError> {
        ProductKernels::products_g1(self, points, scalars)
            .map_err(|e| AccelError::device(BACKEND, "products_g1", e.to_string()))
    }

    fn products_g2(
        &self,
        points: &[Xyzz<RawFq2>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq2>>, AccelError> {
        ProductKernels::products_g2(self, points, scalars)
            .map_err(|e| AccelError::device(BACKEND, "products_g2", e.to_string()))
    }
}

/// The group inverse FFT behind `ptau prepare`, the slowest command in the project.
///
/// A wrapper over [`FftKernels`], which owns the kernels, the twiddle tables and the
/// budgeted, retried submission. What the trait adds on top is the error mapping and
/// the crossover: `min_block` is the backend's own number, so `prepare::ifft_block`
/// (prepare.rs) carries no backend-shaped branch and the threshold can move without
/// touching the ceremony crate.
pub struct MetalGroupFft {
    fft: FftKernels,
    /// [`GroupFft::cpu_rate_g1`] and `_g2`.
    cpu_rate: [usize; 2],
}

/// The pool's group FFT against this one's on the M2 Max, permille, G1 and G2: a ladder
/// of a power-17 prepare 2.2 us on the pool and 0.59 here, and 3.1 against 2.2.
const FFT_CPU_RATE: [usize; 2] = [270, 720];

impl MetalGroupFft {
    /// Compiles the FFT library. Expensive (runtime MSL compilation plus 16 pipelines),
    /// so it belongs once at the top of a command, the same as [`MetalMsmBackend::new`].
    pub fn new() -> Result<Self, ProveError> {
        Ok(Self::from_kernels(FftKernels::new()?))
    }

    /// Fallible, where the seam that stubbed this type had it infallible: the pipelines
    /// are built here now, and a pipeline that will not build has to be reported.
    /// [`MetalMsmBackend::with_device`] already had this signature for the same reason.
    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        Ok(Self::from_kernels(FftKernels::with_device(device)?))
    }

    fn from_kernels(fft: FftKernels) -> Self {
        Self {
            fft,
            cpu_rate: [
                env_usize("G16_METAL_FFT_CPU_RATE_G1", FFT_CPU_RATE[0]),
                env_usize("G16_METAL_FFT_CPU_RATE_G2", FFT_CPU_RATE[1]),
            ],
        }
    }

    pub fn device(&self) -> &Device {
        self.fft.device()
    }

    /// The kernel layer, for a measurement that wants to set a window or a block size
    /// without going through `ptau prepare`.
    pub fn kernels(&self) -> &FftKernels {
        &self.fft
    }

    /// [`FftKernels::with_min_block`], so a test can put a file the shipped crossover
    /// would route home onto the device instead.
    pub fn with_min_block(mut self, n: usize) -> Self {
        self.fft = self.fft.with_min_block(n);
        self
    }

    /// [`FftKernels::with_budget`], so a test can make a cheap file cross a
    /// command-buffer boundary that only a power-20 block would reach otherwise.
    pub fn with_budget(mut self, threads: usize) -> Self {
        self.fft = self.fft.with_budget(threads);
        self
    }

    /// [`FftKernels::with_runs`], so a test can cut the passes of a cheap file in time as
    /// only a block of 2^17 points would be otherwise.
    pub fn with_runs(mut self, runs: usize) -> Self {
        self.fft = self.fft.with_runs(runs);
        self
    }

    /// The pool's rates against the device's, for a sweep. 0 for either is no pool
    /// beside the device: `ptau prepare` then runs a section after another with every
    /// submission on its caller's thread, which a test that faults one needs.
    pub fn with_cpu_rate(mut self, g1: usize, g2: usize) -> Self {
        self.cpu_rate = [g1, g2];
        self
    }
}

impl GroupFft for MetalGroupFft {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn min_block(&self) -> usize {
        self.fft.min_block()
    }

    fn cpu_rate_g1(&self) -> usize {
        self.cpu_rate[0]
    }

    fn cpu_rate_g2(&self) -> usize {
        self.cpu_rate[1]
    }

    fn ifft_g1(&self, a: &mut [Xyzz<RawFq>]) -> Result<(), AccelError> {
        self.fft
            .ifft_g1(a)
            .map_err(|e| AccelError::device(BACKEND, "group ifft over G1", e.to_string()))
    }

    fn ifft_g2(&self, a: &mut [Xyzz<RawFq2>]) -> Result<(), AccelError> {
        self.fft
            .ifft_g2(a)
            .map_err(|e| AccelError::device(BACKEND, "group ifft over G2", e.to_string()))
    }

    fn ifft_g1_many(&self, blocks: &mut [&mut [Xyzz<RawFq>]]) -> Result<(), AccelError> {
        self.fft
            .ifft_g1_many(blocks)
            .map_err(|e| AccelError::device(BACKEND, "group ifft over G1", e.to_string()))
    }

    fn ifft_g2_many(&self, blocks: &mut [&mut [Xyzz<RawFq2>]]) -> Result<(), AccelError> {
        self.fft
            .ifft_g2_many(blocks)
            .map_err(|e| AccelError::device(BACKEND, "group ifft over G2", e.to_string()))
    }
}

/// `batchApplyKey` behind the four contribute and beacon commands.
///
/// Holds one [`CeremonyKernels`] for its whole life. Compiling the library is ~60 ms and
/// the four commands call this trait once per file chunk: `zkey contribute` at 2^20 hands
/// over 1,664,401 points in 26 calls, and `ptau contribute` hands over one
/// `response_chunk` at a time, so a per-call compile would cost more than the arithmetic.
pub struct MetalKeyScale {
    kernels: CeremonyKernels,
    min_points: usize,
    /// Whether a public call goes whole to the device, where the shipped engine shares
    /// it with the pool's ladders ([`shared`]).
    whole: bool,
    /// The threads a piece of a shared call does its host work on.
    host: OnceLock<rayon::ThreadPool>,
    /// The crossover of a secret call, and the CPU's permille of one when it is fixed
    /// ([`secret`]).
    secret_min_points: usize,
    secret_cpu_share: Option<usize>,
}

/// Below this many points in one call the CPU wins and the device is not asked.
///
/// Measured on an M2 Max over the whole call, host pack and unpack included, against
/// `CpuKeyScale` on the same vector (`crates/ceremony/tests/contribute_metal.rs`,
/// `crossover_sweep`), milliseconds:
///
/// ```text
///     n      G1 cpu   G1 gpu    G2 cpu   G2 gpu
///    64       2.09     5.83      5.94    25.60
///   128       6.83     7.09     19.20    27.88
///   256      16.64     6.78     45.55    28.74
///   512      36.27     6.79    101.17    28.68
/// ```
///
/// Both groups cross between 128 and 256, so one number serves both. Note the CPU side is
/// single-threaded below `KEY_SUBCHUNK` (1024) points, which is not a flaw in the
/// comparison: a short call is exactly what a section's last partial chunk is, and the
/// CPU really does run it on one thread.
///
/// The device's cost is nearly flat to 4096 points, so anything from 128 to 1024 costs at
/// most a few milliseconds a call; 256 is the crossover rather than a tuned optimum. It
/// is a live path either way: a power-8 `.ptau` has 511 points in its largest section.
const KEY_MIN_POINTS: usize = 256;

impl MetalKeyScale {
    pub fn new() -> Result<Self, ProveError> {
        Ok(Self::from_kernels(CeremonyKernels::new()?))
    }

    /// Returns a `Result` where the stub it replaced returned `Self`: this now compiles
    /// the MSL library, which is the call that can fail.
    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        Ok(Self::from_kernels(CeremonyKernels::with_device(device)?))
    }

    fn from_kernels(kernels: CeremonyKernels) -> Self {
        Self {
            kernels,
            min_points: env_usize("G16_METAL_KEY_MIN", KEY_MIN_POINTS),
            whole: env_usize("G16_METAL_KEY_WHOLE", 0) != 0,
            host: OnceLock::new(),
            secret_min_points: env_usize("G16_METAL_SECRET_MIN", secret::MIN_POINTS),
            secret_cpu_share: None,
        }
    }

    pub fn device(&self) -> &Device {
        self.kernels.device()
    }

    pub fn kernels(&self) -> &CeremonyKernels {
        &self.kernels
    }

    /// The crossover this instance uses. See `KEY_MIN_POINTS`.
    pub fn min_points(&self) -> usize {
        self.min_points
    }

    /// The crossover, for a sweep and for the tests that need every call on the device
    /// however short it is. Zero and one both mean "everything". A call from the
    /// crossover up then goes whole to the device, as `G16_METAL_KEY_WHOLE=1` sends it,
    /// and none of it to the pool.
    pub fn with_min_points(mut self, n: usize) -> Self {
        self.min_points = n;
        self.whole = true;
        self
    }

    /// A secret call of `min_points` or more goes to the device's constant-time ladders
    /// but for `cpu_permille` of its points, whatever the two sides' rates: for the tests
    /// that need a short call on the device and the same dispatch every run.
    pub fn with_secret(mut self, min_points: usize, cpu_permille: usize) -> Self {
        self.secret_min_points = min_points;
        self.secret_cpu_share = Some(cpu_permille.min(1000));
        self
    }

    /// Points per command buffer, forwarded to [`CeremonyKernels::with_chunk`]. Only the
    /// tests move it.
    pub fn with_chunk(mut self, chunk: usize) -> Self {
        self.kernels = self.kernels.with_chunk(chunk);
        self
    }
}

impl KeyScale for MetalKeyScale {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn apply_key_g1(&self, points: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        if points.len() < self.min_points {
            apply_key_on_host(points, first, inc);
            return Ok(());
        }
        let ran = if self.whole {
            self.kernels.apply_key_g1(points, first, inc)
        } else {
            self.apply_key_beside::<CerG1>(points, first, inc)
                .map(|_| ())
        };
        ran.map_err(|e| AccelError::device(BACKEND, "batch apply key over G1", e.to_string()))
    }

    fn apply_key_g2(&self, points: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        if points.len() < self.min_points {
            apply_key_on_host(points, first, inc);
            return Ok(());
        }
        let ran = if self.whole {
            self.kernels.apply_key_g2(points, first, inc)
        } else {
            self.apply_key_beside::<CerG2>(points, first, inc)
                .map(|_| ())
        };
        ran.map_err(|e| AccelError::device(BACKEND, "batch apply key over G2", e.to_string()))
    }

    /// The device's constant-time ladders beside the CPU's ([`secret`]).
    fn apply_secret_key_g1(
        &self,
        points: &mut [G1Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        self.apply_secret_key(points, first, inc)
            .map(|_| ())
            .map_err(|e| AccelError::device(BACKEND, "secret key scale over G1", e.to_string()))
    }

    fn apply_secret_key_g2(
        &self,
        points: &mut [G2Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), AccelError> {
        self.apply_secret_key(points, first, inc)
            .map(|_| ())
            .map_err(|e| AccelError::device(BACKEND, "secret key scale over G2", e.to_string()))
    }
}

/// `P_i *= first * inc^i` on this thread, for a call under [`KEY_MIN_POINTS`].
///
/// The same arithmetic as `snarkrs_ceremony::CpuKeyScale` without the rayon split, written out
/// here because snarkrs-ceremony is not a dependency of this crate and the accel traits live
/// in snarkrs-msm precisely so that it need not be. Duplicating it cannot cost byte identity:
/// the output is affine and affine is canonical, so a correct implementation has no room
/// to differ. One inversion for the batch, as there.
fn apply_key_on_host<C: AffineRepr<ScalarField = Fr>>(points: &mut [C], first: Fr, inc: Fr) {
    let mut t = first;
    let scaled: Vec<C::Group> = points
        .iter()
        .map(|p| {
            let q = *p * t;
            t *= inc;
            q
        })
        .collect();
    points.copy_from_slice(&C::Group::normalize_batch(&scaled));
}

// ---------------------------------------------------------------------------
// The kernel layer
//
// `shaders/ceremony.metal` and this half are one unit and must be changed together, the
// same contract `layout.rs` states for the wire structs. What lives here is the shape of
// the submission and the one field inversion Montgomery's trick needs, which the shaders
// deliberately do not have.
// ---------------------------------------------------------------------------

/// Window widths compiled into `shaders/ceremony.metal`.
///
/// The pipeline names are built from this list (`cer_point_mul_g1_c4` and so on), so a
/// width added here without a matching `CER_LADDER_KERNELS` line fails at construction,
/// where the message names the missing kernel, rather than at dispatch.
pub(crate) const CER_WINDOWS: [u32; 4] = [2, 3, 4, 5];

/// Ladder window for G1. Swept, not derived, and the sweep has a caveat: see
/// [`WINDOW_G2`].
const WINDOW_G1: u32 = 4;

/// Ladder window for G2, and the same width G1 takes.
///
/// The multiply count says wider is always better, because the doublings do not shrink
/// and the additions do. What the count cannot see is that the table is indexed by a
/// digit, so it cannot live in registers at all: `Xyzz<Fq>` is 128 bytes and `Xyzz<Fq2>`
/// is 256, and `2^(c-1)` multiples is 1 KB per thread at c=4 on G1 and at c=3 on G2.
///
/// The sweep behind both is `tests::window_sweep`, 2^16 isolated multiplications on this
/// M2 Max, and its milliseconds are not quotable. Its scalars come from `tests::Lcg`,
/// which stops around 2^107, and `pt_mul` pays nothing for a window above a scalar's
/// highest set bit, so every rate it printed is optimistic by roughly the ratio of 254
/// bits to 107. The bias is not flat in `c` either: the table is `2^(c-1)` point
/// operations whatever the scalar is, so a short scalar amortises it over fewer windows
/// and the sweep leans narrow.
///
/// The result that survives the lean is the one the lean was against. G2 does NOT want a
/// narrower window than G1, which is what the register-pressure argument predicted: 8
/// entries of 256 bytes is 2 KB a thread and it still beat c=3. The spill is real, the
/// ladder is simply not latency bound on it, because the doublings between two table
/// reads are enough work to cover the load. What does not survive is the choice of 4 over
/// 5: `fft::FFT_WINDOW_G1`, swept through a whole `ptau prepare` whose twiddles are
/// full-width, lands on 5 for both groups. These two constants have never been swept on a
/// scalar that reaches the top of the field.
const WINDOW_G2: u32 = 4;

/// Points one thread owns in each of the two batch-to-affine passes.
///
/// Both passes are serial within a segment, so this trades thread count against the host
/// scan: `n / SEG_LEN` threads and `n / SEG_LEN` host multiplications. At 32 a 2^18-point
/// chunk is 8,192 threads, which fills this machine, and 8,192 host `Fq` multiplies, which
/// is under a millisecond against the ladder dispatch that produced the points.
const SEG_LEN: usize = 32;

/// Points per command buffer.
///
/// Bounds the scratch, which is the binding constraint rather than the dispatch cost: a
/// chunk holds the input, the XYZZ intermediate, the per-point prefix and the affine
/// output at once, so on G2 it is 2^18 * (128 + 256 + 64 + 128) = 151 MB. Two command
/// buffers per chunk at 0.149 ms each is 1.2 ms on a 2^20 section, which is not a cost
/// worth trading memory for.
const DEFAULT_CHUNK: usize = 1 << 18;

pub(crate) fn cer_err(reason: impl Into<String>) -> ProveError {
    ProveError::Backend {
        backend: BACKEND,
        reason: reason.into(),
    }
}

/// Mirrors `struct CerParams` in `shaders/ceremony.metal`. Passed by `setBytes`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CerParams {
    n: u32,
    seg_len: u32,
    segments: u32,
    index_off: u32,
    has_inc: u32,
    first: PackedFr,
    inc: PackedFr,
}

const _: () = {
    assert!(core::mem::size_of::<CerParams>() == 84);
    assert!(core::mem::align_of::<CerParams>() == 4);
};

/// The pipelines for one group. `point_mul` and `apply_key` are parallel to
/// [`CER_WINDOWS`].
struct GroupPipelines {
    point_mul: Vec<ComputePipelineState>,
    apply_key: Vec<ComputePipelineState>,
    affine_prefix: ComputePipelineState,
    affine_finish: ComputePipelineState,
}

/// Position of `c` in [`CER_WINDOWS`]. [`env_window`] has already filtered to a compiled
/// width and the tests pick theirs out of `CER_WINDOWS`, so the fallback is unreachable;
/// it is there to keep the function total.
pub(crate) fn window_index(c: u32) -> usize {
    CER_WINDOWS
        .iter()
        .position(|w| *w == c)
        .unwrap_or(CER_WINDOWS.len() - 1)
}

/// What the two ladder kernels and the two batch-to-affine kernels need to know about a
/// group, so the submission code is written once.
trait CerGroup {
    type Raw: CurveField;
    type Field: Field;
    type PackedField: Packed + Default + Reduced + Sync;
    type PackedPoint: Packed + Default + Reduced + Sync;
    type PackedAffine: Packed + Default + Reduced + PartialEq + Sync;
    type Affine: AffineRepr<ScalarField = Fr>;

    /// Names this group in an error, in the spelling [`AccelError`] uses.
    const OP: &'static str;

    fn pack_point(p: &Xyzz<Self::Raw>) -> Self::PackedPoint;
    fn unpack_point(p: &Self::PackedPoint) -> Xyzz<Self::Raw>;
    fn pack_affine(p: &Self::Affine) -> Self::PackedAffine;
    fn unpack_affine(p: &Self::PackedAffine) -> Self::Affine;
    fn field(p: &Self::PackedField) -> Self::Field;
    fn pack_field(f: &Self::Field) -> Self::PackedField;
    /// The raw form of a field element read back, for the host's recompute of it. Only
    /// after [`Reduced::reduced`] said it is one.
    fn raw_field(f: &Self::PackedField) -> Self::Raw;
    /// The raw coordinates of an affine point read back, `(0, 0)` for the identity. Same
    /// condition.
    fn raw_affine(p: &Self::PackedAffine) -> (Self::Raw, Self::Raw);
    /// The packed affine point at raw coordinates, `(0, 0)` for the identity.
    fn affine_from_raw(x: Self::Raw, y: Self::Raw) -> Self::PackedAffine;
    fn pipelines(k: &CeremonyKernels) -> &GroupPipelines;
    fn window(k: &CeremonyKernels) -> u32;
}

struct CerG1;
struct CerG2;

impl CerGroup for CerG1 {
    type Raw = RawFq;
    type Field = Fq;
    type PackedField = PackedFq;
    type PackedPoint = PackedXyzzG1;
    type PackedAffine = PackedG1Affine;
    type Affine = G1Affine;

    const OP: &'static str = "G1";

    fn pack_point(p: &Xyzz<RawFq>) -> PackedXyzzG1 {
        PackedXyzzG1 {
            x: PackedFq::from_fq(&p.x.to_fq()),
            y: PackedFq::from_fq(&p.y.to_fq()),
            zz: PackedFq::from_fq(&p.zz.to_fq()),
            zzz: PackedFq::from_fq(&p.zzz.to_fq()),
        }
    }

    fn unpack_point(p: &PackedXyzzG1) -> Xyzz<RawFq> {
        Xyzz {
            x: RawFq::from_fq(&p.x.to_fq()),
            y: RawFq::from_fq(&p.y.to_fq()),
            zz: RawFq::from_fq(&p.zz.to_fq()),
            zzz: RawFq::from_fq(&p.zzz.to_fq()),
        }
    }

    fn pack_affine(p: &G1Affine) -> PackedG1Affine {
        PackedG1Affine::from_affine(p)
    }

    fn unpack_affine(p: &PackedG1Affine) -> G1Affine {
        p.to_affine()
    }

    fn field(p: &PackedFq) -> Fq {
        p.to_fq()
    }

    fn pack_field(f: &Fq) -> PackedFq {
        PackedFq::from_fq(f)
    }

    fn raw_field(f: &PackedFq) -> RawFq {
        RawFq::from_fq(&f.to_fq())
    }

    fn raw_affine(p: &PackedG1Affine) -> (RawFq, RawFq) {
        (RawFq::from_fq(&p.x.to_fq()), RawFq::from_fq(&p.y.to_fq()))
    }

    fn affine_from_raw(x: RawFq, y: RawFq) -> PackedG1Affine {
        PackedG1Affine {
            x: PackedFq::from_fq(&x.to_fq()),
            y: PackedFq::from_fq(&y.to_fq()),
        }
    }

    fn pipelines(k: &CeremonyKernels) -> &GroupPipelines {
        &k.g1
    }

    fn window(k: &CeremonyKernels) -> u32 {
        k.window_g1
    }
}

impl CerGroup for CerG2 {
    type Raw = RawFq2;
    type Field = Fq2;
    type PackedField = PackedFq2;
    type PackedPoint = PackedXyzzG2;
    type PackedAffine = PackedG2Affine;
    type Affine = G2Affine;

    const OP: &'static str = "G2";

    fn pack_point(p: &Xyzz<RawFq2>) -> PackedXyzzG2 {
        PackedXyzzG2 {
            x: PackedFq2::from_fq2(&p.x.to_fq2()),
            y: PackedFq2::from_fq2(&p.y.to_fq2()),
            zz: PackedFq2::from_fq2(&p.zz.to_fq2()),
            zzz: PackedFq2::from_fq2(&p.zzz.to_fq2()),
        }
    }

    fn unpack_point(p: &PackedXyzzG2) -> Xyzz<RawFq2> {
        Xyzz {
            x: RawFq2::from_fq2(&p.x.to_fq2()),
            y: RawFq2::from_fq2(&p.y.to_fq2()),
            zz: RawFq2::from_fq2(&p.zz.to_fq2()),
            zzz: RawFq2::from_fq2(&p.zzz.to_fq2()),
        }
    }

    fn pack_affine(p: &G2Affine) -> PackedG2Affine {
        PackedG2Affine::from_affine(p)
    }

    fn unpack_affine(p: &PackedG2Affine) -> G2Affine {
        p.to_affine()
    }

    fn field(p: &PackedFq2) -> Fq2 {
        p.to_fq2()
    }

    fn pack_field(f: &Fq2) -> PackedFq2 {
        PackedFq2::from_fq2(f)
    }

    fn raw_field(f: &PackedFq2) -> RawFq2 {
        RawFq2::from_fq2(&f.to_fq2())
    }

    fn raw_affine(p: &PackedG2Affine) -> (RawFq2, RawFq2) {
        (
            RawFq2::from_fq2(&p.x.to_fq2()),
            RawFq2::from_fq2(&p.y.to_fq2()),
        )
    }

    fn affine_from_raw(x: RawFq2, y: RawFq2) -> PackedG2Affine {
        PackedG2Affine {
            x: PackedFq2::from_fq2(&x.to_fq2()),
            y: PackedFq2::from_fq2(&y.to_fq2()),
        }
    }

    fn pipelines(k: &CeremonyKernels) -> &GroupPipelines {
        &k.g2
    }

    fn window(k: &CeremonyKernels) -> u32 {
        k.window_g2
    }
}

/// The three kernels behind the ceremony seams: a general point scalar multiplication,
/// batch projective-to-affine, and the batch apply-key.
///
/// Compiling the library is the expensive call and it belongs once at the top of a
/// command, exactly as [`crate::msm::MetalMsm::new`] does. Nothing here holds per-command
/// state, so one instance serves a whole run.
///
/// Every readback is checked before its submission counts as done ([`crate::check`]):
/// the points against the curve, the segment products and the affine points against the
/// inputs they came from, and one point a chunk against the host's own answer. A store
/// the GPU reported and did not make is re-run the way a killed buffer is, and the
/// caller never sees it.
pub struct CeremonyKernels {
    device: Device,
    queue: crate::cb::Queue,
    seal: crate::cb::Seal,
    g1: GroupPipelines,
    g2: GroupPipelines,
    window_g1: u32,
    window_g2: u32,
    chunk: usize,
    /// The secret key scale's library, built the first time a contribution's key reaches
    /// the device.
    secret: OnceLock<Result<secret::SecretKernels, String>>,
}

impl CeremonyKernels {
    pub fn new() -> Result<Self, ProveError> {
        let device = mtl::system_default()
            .ok_or_else(|| cer_err("no Metal device; this machine cannot run the metal backend"))?;
        Self::with_device(device)
    }

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        // One translation unit, in dependency order: the `Fr` prelude, then the point
        // arithmetic, then this file, which adds no curve math of its own. Each has its
        // own header guard, so the concatenation is the include.
        let source = format!("{FR_MSL}\n{MSM_MSL}\n{CEREMONY_MSL}\n{SEAL_MSL}\n");
        let library = mtl::library(&device, &source)
            .map_err(|e| cer_err(format!("MSL compilation failed: {e}")))?;

        let pso = |name: &str| -> Result<ComputePipelineState, ProveError> {
            let f = mtl::function(&library, name)
                .map_err(|e| cer_err(format!("kernel {name} not found: {e}")))?;
            mtl::pipeline(&device, &f).map_err(|e| cer_err(format!("pipeline {name}: {e}")))
        };

        let group = |g: &str| -> Result<GroupPipelines, ProveError> {
            let mut point_mul = Vec::with_capacity(CER_WINDOWS.len());
            let mut apply_key = Vec::with_capacity(CER_WINDOWS.len());
            for c in CER_WINDOWS {
                point_mul.push(pso(&format!("cer_point_mul_{g}_c{c}"))?);
                apply_key.push(pso(&format!("cer_apply_key_{g}_c{c}"))?);
            }
            Ok(GroupPipelines {
                point_mul,
                apply_key,
                affine_prefix: pso(&format!("cer_affine_prefix_{g}"))?,
                affine_finish: pso(&format!("cer_affine_finish_{g}"))?,
            })
        };

        let g1 = group("g1")?;
        let g2 = group("g2")?;
        let queue = crate::cb::Queue::new(&device);
        let seal = crate::cb::Seal::new(&device, &library)?;
        Ok(Self {
            device,
            queue,
            seal,
            g1,
            g2,
            window_g1: env_window("G16_METAL_CER_C_G1", WINDOW_G1),
            window_g2: env_window("G16_METAL_CER_C_G2", WINDOW_G2),
            chunk: DEFAULT_CHUNK,
            secret: OnceLock::new(),
        })
    }

    /// Points per command buffer. Only the tests move this: they need a chunk small
    /// enough that a cheap vector still crosses it, because the chunk boundary is where a
    /// wrong `index_off` or a segment seed off by one shows up.
    pub fn with_chunk(mut self, chunk: usize) -> Self {
        self.chunk = chunk.max(1);
        self
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The ladder window this instance uses for G1. See `WINDOW_G1` for the measurement.
    pub fn window_g1(&self) -> u32 {
        self.window_g1
    }

    pub fn window_g2(&self) -> u32 {
        self.window_g2
    }

    /// `out[i] = [scalars[i]] points[i]`, the primitive `point_times_fr` (prepare.rs)
    /// is on the CPU.
    ///
    /// The result agrees with the CPU as a curve point, not limb for limb: XYZZ is
    /// projective and the two ladders reach the same point through different
    /// representatives. Every ceremony path out of here ends in
    /// [`Self::batch_to_affine_g1`], and affine is canonical.
    pub fn point_mul_g1(
        &self,
        points: &[Xyzz<RawFq>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq>>, ProveError> {
        self.point_mul::<CerG1>(points, scalars)
    }

    pub fn point_mul_g2(
        &self,
        points: &[Xyzz<RawFq2>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<RawFq2>>, ProveError> {
        self.point_mul::<CerG2>(points, scalars)
    }

    /// Montgomery's trick over the whole vector, one inversion per chunk and that one on
    /// the host. The CPU twin is `batch_to_affine` (prepare.rs).
    pub fn batch_to_affine_g1(&self, points: &[Xyzz<RawFq>]) -> Result<Vec<G1Affine>, ProveError> {
        self.batch_to_affine::<CerG1>(points)
    }

    pub fn batch_to_affine_g2(&self, points: &[Xyzz<RawFq2>]) -> Result<Vec<G2Affine>, ProveError> {
        self.batch_to_affine::<CerG2>(points)
    }

    /// `points[i] = [first * inc^i] points[i]`, in place and affine out.
    ///
    /// `inc == Fr::ONE` is the constant-scalar case both zkey commands use and it is not a
    /// separate kernel, only a flag that skips the per-thread exponentiation.
    /// On error, completed host chunks remain scaled. Retries replay only the current
    /// device chunk from its unchanged upload, never the partially updated host slice.
    pub fn apply_key_g1(
        &self,
        points: &mut [G1Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), ProveError> {
        self.apply_key::<CerG1>(points, first, inc)
    }

    pub fn apply_key_g2(
        &self,
        points: &mut [G2Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), ProveError> {
        self.apply_key::<CerG2>(points, first, inc)
    }

    // -- the shared submission code --

    fn buffer<T: Packed>(&self, items: &[T]) -> Result<Buffer, ProveError> {
        crate::enc::buffer(&self.device, items)
    }

    fn scratch<T>(&self, len: usize) -> Result<Buffer, ProveError> {
        let bytes = crate::alloc::bytes(&[len.max(1), core::mem::size_of::<T>()])?;
        crate::alloc::shared(&self.device, bytes)
    }

    fn point_mul<G: CerGroup>(
        &self,
        points: &[Xyzz<G::Raw>],
        scalars: &[Fr],
    ) -> Result<Vec<Xyzz<G::Raw>>, ProveError> {
        if points.len() != scalars.len() {
            return Err(cer_err(format!(
                "point_mul over {}: {} points against {} scalars",
                G::OP,
                points.len(),
                scalars.len()
            )));
        }
        let pipelines = G::pipelines(self);
        let pso = &pipelines.point_mul[window_index(G::window(self))];
        let b = G::Raw::b();
        let mut out = Vec::with_capacity(points.len());

        for (ci, (pts, scs)) in points
            .chunks(self.chunk)
            .zip(scalars.chunks(self.chunk))
            .enumerate()
        {
            // One pool per chunk. Command buffers and encoders are autoreleased and a
            // Rust binary drains nothing on its own; see the longer note in
            // `stages::HResident::compute_h`. A `ptau prepare` submits one of these per
            // chunk of a multi-gigabyte section, so the leak is not a rounding error.
            autoreleasepool(|_| -> Result<(), ProveError> {
                let n = pts.len();
                let packed: Vec<G::PackedPoint> = pts.iter().map(G::pack_point).collect();
                let in_buf = self.buffer(&packed)?;
                let sc_buf = self.buffer(&PackedScalar::pack_slice(scs))?;
                let out_buf = self.scratch::<G::PackedPoint>(n)?;
                let p = CerParams {
                    n: n as u32,
                    ..Default::default()
                };
                // One multiplication of the chunk on the host, to hold the readback to.
                let at = check::spot(n, ci as u64);
                let want = glv::mul(&pts[at], &scs[at]);

                crate::cb::with_retry(&self.queue, |queue| {
                    let cb = crate::cb::command_buffer(queue);
                    let enc = mtl::encoder(&cb);
                    enc.setComputePipelineState(pso);
                    mtl::set_buffer(&enc, 0, &in_buf, 0);
                    mtl::set_buffer(&enc, 1, &sc_buf, 0);
                    mtl::set_buffer(&enc, 2, &out_buf, 0);
                    set_params(&enc, 3, &p);
                    dispatch_1d(&enc, pso, n, 64);
                    let token = self.seal.encode(&enc);
                    enc.endEncoding();
                    cb.commit();
                    self.seal.wait(&cb, token, POINT_MUL)?;
                    crate::cb::stored(&out_buf);
                    let size = core::mem::size_of::<G::PackedPoint>();
                    crate::cb::stored_zero(&out_buf, (at + 1) % n * size, size);
                    // SAFETY: the command buffer completed, and `n` points of this type
                    // is exactly what the kernel wrote.
                    let got: &[G::PackedPoint] = unsafe { read_back(&out_buf, n) };
                    points_on_curve::<G>(got, b, POINT_MUL)?;
                    none_lost::<G>(got, |i| pts[i].is_zero() || scs[i].is_zero(), POINT_MUL)?;
                    if !check::same_point(&G::unpack_point(&got[at]), &want) {
                        return Err(check::wrong(
                            POINT_MUL,
                            format!("point {at} is not the host ladder's"),
                        ));
                    }
                    Ok(())
                })?;

                // SAFETY: as above, and the readback passed its checks.
                let got: &[G::PackedPoint] = unsafe { read_back(&out_buf, n) };
                out.extend(got.iter().map(G::unpack_point));
                Ok(())
            })?;
        }
        Ok(out)
    }

    fn batch_to_affine<G: CerGroup>(
        &self,
        points: &[Xyzz<G::Raw>],
    ) -> Result<Vec<G::Affine>, ProveError> {
        let mut out = Vec::with_capacity(points.len());
        for (ci, pts) in points.chunks(self.chunk).enumerate() {
            // As in `point_mul`: the pool has to wrap both of `affine_from_device`'s
            // submissions, so it sits outside the call rather than inside it.
            autoreleasepool(|_| -> Result<(), ProveError> {
                let n = pts.len();
                let packed: Vec<G::PackedPoint> = pts.iter().map(G::pack_point).collect();
                let in_buf = self.buffer(&packed)?;
                let aff = self.scratch::<G::PackedAffine>(n)?;
                // One point normalised on the host, to hold the finish pass to.
                let at = check::spot(n, ci as u64);
                let want = host_affine::<G>(&pts[at]);
                self.affine_from_device::<G>(&in_buf, &aff, n, None, (at, want))?;
                // SAFETY: as above, and `PackedAffine` is `Packed`, so every bit pattern
                // is a valid value.
                let got: &[G::PackedAffine] = unsafe { read_back(&aff, n) };
                out.extend(got.iter().map(G::unpack_affine));
                Ok(())
            })?;
        }
        Ok(out)
    }

    fn apply_key<G: CerGroup>(
        &self,
        points: &mut [G::Affine],
        first: Fr,
        inc: Fr,
    ) -> Result<(), ProveError> {
        let pipelines = G::pipelines(self);
        let pso = &pipelines.apply_key[window_index(G::window(self))];
        let chunk = self.chunk;

        for (ci, block) in points.chunks_mut(chunk).enumerate() {
            // As in `point_mul`, and outside `affine_from_device` for the same reason.
            autoreleasepool(|_| -> Result<(), ProveError> {
                let n = block.len();
                let packed: Vec<G::PackedAffine> = block.iter().map(G::pack_affine).collect();
                let in_buf = self.buffer(&packed)?;
                let xyzz = self.scratch::<G::PackedPoint>(n)?;
                let aff = self.scratch::<G::PackedAffine>(n)?;
                let p = CerParams {
                    n: n as u32,
                    index_off: (ci * chunk) as u32,
                    has_inc: u32::from(inc != Fr::ONE),
                    first: PackedFr::from_fr(&first),
                    inc: PackedFr::from_fr(&inc),
                    ..Default::default()
                };
                // One point scaled on the host, to hold the finish pass to. Affine is
                // canonical, so the comparison is word for word.
                let at = check::spot(n, ci as u64);
                let k = if inc == Fr::ONE {
                    first
                } else {
                    first * inc.pow([(ci * chunk + at) as u64])
                };
                let want = G::pack_affine(&(block[at] * k).into_affine());
                // `first * inc^j` is zero for every `j` or, with `inc` zero, past `j = 0`.
                let input: &[G::Affine] = block;
                let vanishes = |i: usize| {
                    input[i].is_zero() || first.is_zero() || (inc.is_zero() && ci * chunk + i > 0)
                };

                // The ladder and the first batch-to-affine pass go into one command
                // buffer: dispatches inside a serial compute encoder are ordered and
                // coherent, so the prefix pass reads what the ladder wrote with no
                // barrier and no second submission.
                let ladder = |enc: &ComputeCommandEncoderRef| {
                    enc.setComputePipelineState(pso);
                    mtl::set_buffer(enc, 0, &in_buf, 0);
                    mtl::set_buffer(enc, 1, &xyzz, 0);
                    set_params(enc, 2, &p);
                    dispatch_1d(enc, pso, n, 64);
                };
                self.affine_from_device::<G>(
                    &xyzz,
                    &aff,
                    n,
                    Some((&ladder, &vanishes)),
                    (at, want),
                )?;

                // SAFETY: the command buffer completed and `n` affine points is what the
                // finish pass wrote.
                let got: &[G::PackedAffine] = unsafe { read_back(&aff, n) };
                for (dst, src) in block.iter_mut().zip(got) {
                    *dst = G::unpack_affine(src);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The two batch-to-affine passes over a device-resident XYZZ buffer, with the one
    /// host inversion between them.
    ///
    /// `pre`'s ladder is encoded into the first command buffer ahead of the prefix pass,
    /// so a caller that produced `pts` on the device pays one submission instead of two;
    /// its predicate names the points the ladder may leave as the identity.
    ///
    /// Each pass's readback is checked before its submission is allowed to succeed, so
    /// a wrong store is re-run where it happened (see [`crate::check`]): the prefix
    /// pass's segment products are recomputed from the points, and, when `pre` ran a
    /// ladder into `pts`, its points are held to the curve and refused as the identity
    /// where the predicate says they cannot be first, since nothing after this readback
    /// can tell a wrong ladder output from a right one. The finish pass's
    /// points are held to the inputs they normalise, and the one at `spot.0` to `spot.1`,
    /// the caller's own answer for it.
    fn affine_from_device<G: CerGroup>(
        &self,
        pts: &Buffer,
        out: &Buffer,
        n: usize,
        pre: Option<Ladder>,
        spot: (usize, G::PackedAffine),
    ) -> Result<(), ProveError> {
        if n == 0 {
            return Ok(());
        }
        let pipelines = G::pipelines(self);
        let segments = n.div_ceil(SEG_LEN);
        let prefix = self.scratch::<G::PackedField>(n)?;
        let segprod = self.scratch::<G::PackedField>(segments)?;
        let p = CerParams {
            n: n as u32,
            seg_len: SEG_LEN as u32,
            segments: segments as u32,
            ..Default::default()
        };
        let b = G::Raw::b();

        crate::cb::with_retry(&self.queue, |queue| {
            let cb = crate::cb::command_buffer(queue);
            let enc = mtl::encoder(&cb);
            if let Some((pre, _)) = pre {
                pre(&enc);
            }
            enc.setComputePipelineState(&pipelines.affine_prefix);
            mtl::set_buffer(&enc, 0, pts, 0);
            mtl::set_buffer(&enc, 1, &prefix, 0);
            mtl::set_buffer(&enc, 2, &segprod, 0);
            set_params(&enc, 3, &p);
            dispatch_1d(&enc, &pipelines.affine_prefix, segments, 64);
            let token = self.seal.encode(&enc);
            enc.endEncoding();
            cb.commit();
            self.seal.wait(&cb, token, PREFIX_PASS)?;
            crate::cb::stored(&segprod);
            if pre.is_some() {
                let size = core::mem::size_of::<G::PackedPoint>();
                crate::cb::stored_zero(pts, (spot.0 + 1) % n * size, size);
            }
            // SAFETY: the command buffer completed; `pts` holds `n` points, written by
            // `pre` or uploaded by the caller, and the prefix pass wrote one field
            // element per segment.
            let points: &[G::PackedPoint] = unsafe { read_back(pts, n) };
            let got: &[G::PackedField] = unsafe { read_back(&segprod, segments) };
            if let Some((_, vanishes)) = pre {
                points_on_curve::<G>(points, b, PREFIX_PASS)?;
                none_lost::<G>(points, vanishes, PREFIX_PASS)?;
            }
            segment_products::<G>(points, got, PREFIX_PASS)
        })?;

        // SAFETY: as above, and the readback passed its checks.
        let got: &[G::PackedField] = unsafe { read_back(&segprod, segments) };
        let seeds = self.buffer(&build_seeds::<G>(got)?)?;

        crate::cb::with_retry(&self.queue, |queue| {
            let cb = crate::cb::command_buffer(queue);
            let enc = mtl::encoder(&cb);
            enc.setComputePipelineState(&pipelines.affine_finish);
            mtl::set_buffer(&enc, 0, pts, 0);
            mtl::set_buffer(&enc, 1, &prefix, 0);
            mtl::set_buffer(&enc, 2, &seeds, 0);
            mtl::set_buffer(&enc, 3, out, 0);
            set_params(&enc, 4, &p);
            dispatch_1d(&enc, &pipelines.affine_finish, segments, 64);
            let token = self.seal.encode(&enc);
            enc.endEncoding();
            cb.commit();
            self.seal.wait(&cb, token, FINISH_PASS)?;
            crate::cb::stored(out);
            // SAFETY: the command buffer completed, `pts` is as the prefix pass read
            // it, and the finish pass wrote `n` affine points.
            let points: &[G::PackedPoint] = unsafe { read_back(pts, n) };
            let got: &[G::PackedAffine] = unsafe { read_back(out, n) };
            affine_of::<G>(points, got, FINISH_PASS)?;
            if got[spot.0] != spot.1 {
                return Err(check::wrong(
                    FINISH_PASS,
                    format!("point {} is not the host's", spot.0),
                ));
            }
            Ok(())
        })?;
        Ok(())
    }
}

/// A ladder encoded ahead of a prefix pass, and which of the points it writes may be the
/// identity.
type Ladder<'a> = (
    &'a dyn Fn(&ComputeCommandEncoderRef),
    &'a (dyn Fn(usize) -> bool + Sync),
);

const POINT_MUL: &str = "ceremony point scalar multiplication";
const PREFIX_PASS: &str = "ceremony batch-to-affine, prefix pass";
const FINISH_PASS: &str = "ceremony batch-to-affine, finish pass";

/// Every point of a readback is a field element per coordinate and a point of the curve.
///
/// On the pool: six multiplications a point, against a ladder of hundreds, is still a
/// few percent of a chunk's wall time if it runs on one thread beside an idle device.
fn points_on_curve<G: CerGroup>(
    got: &[G::PackedPoint],
    b: G::Raw,
    context: &str,
) -> Result<(), ProveError> {
    let bad = got
        .par_iter()
        .position_any(|p| !p.reduced() || !check::xyzz_on_curve(&G::unpack_point(p), b));
    match bad {
        Some(i) => Err(check::wrong(
            context,
            format!("point {i} is not on the curve"),
        )),
        None => Ok(()),
    }
}

/// No point of a readback of products is the identity but where `vanishes` says its
/// input point is or its scalar is zero: an unwritten store in zeroed scratch is on the
/// curve, and only this sees it where the spot check does not land.
fn none_lost<G: CerGroup>(
    got: &[G::PackedPoint],
    vanishes: impl Fn(usize) -> bool + Sync,
    context: &str,
) -> Result<(), ProveError> {
    let bad = got
        .par_iter()
        .enumerate()
        .position_any(|(i, p)| G::unpack_point(p).is_zero() && !vanishes(i));
    match bad {
        Some(i) => Err(check::wrong(
            context,
            format!("point {i} is the identity, of a point and a nonzero scalar"),
        )),
        None => Ok(()),
    }
}

/// Every segment product of the prefix pass, recomputed from the points it was taken
/// over. A field product is canonical, so the words agree exactly or the readback is
/// wrong. Two multiplications a point.
fn segment_products<G: CerGroup>(
    points: &[G::PackedPoint],
    got: &[G::PackedField],
    context: &str,
) -> Result<(), ProveError> {
    let bad = got.par_iter().enumerate().find_any(|(g, s)| {
        if !s.reduced() {
            return true;
        }
        let seg = &points[g * SEG_LEN..((g + 1) * SEG_LEN).min(points.len())];
        let mut acc = G::Raw::ONE;
        for p in seg {
            let p = G::unpack_point(p);
            if !p.is_zero() {
                acc = acc.mul(p.zz.mul(p.zzz));
            }
        }
        G::raw_field(s) != acc
    });
    match bad {
        Some((g, _)) => Err(check::wrong(
            context,
            format!("segment {g}'s product is not the product of its points"),
        )),
        None => Ok(()),
    }
}

/// Every affine point of the finish pass against the XYZZ point it normalises, exactly:
/// `x ZZ == X` and `y ZZZ == Y`, or `(0, 0)` for the identity. Two multiplications a
/// point and no inversion, and it holds whatever the seeds were, so a wrong seed is
/// refused here as well as at the prefix pass.
fn affine_of<G: CerGroup>(
    points: &[G::PackedPoint],
    got: &[G::PackedAffine],
    context: &str,
) -> Result<(), ProveError> {
    let bad = got.par_iter().zip(points).position_any(|(a, p)| {
        if !a.reduced() {
            return true;
        }
        let p = G::unpack_point(p);
        let (x, y) = G::raw_affine(a);
        if p.is_zero() {
            return !(x.is_zero() && y.is_zero());
        }
        x.mul(p.zz) != p.x || y.mul(p.zzz) != p.y
    });
    match bad {
        Some(i) => Err(check::wrong(
            context,
            format!("point {i} is not the affine form of its input"),
        )),
        None => Ok(()),
    }
}

/// `(X/ZZ, Y/ZZZ)` packed, `(0, 0)` for the identity: the finish pass's answer for one
/// point, from two host inversions. A point with `ZZ != 0` and `ZZZ == 0` has no affine
/// form; `build_seeds` refuses its chunk before the finish pass runs.
fn host_affine<G: CerGroup>(p: &Xyzz<G::Raw>) -> G::PackedAffine {
    if p.is_zero() || p.zzz.is_zero() {
        return G::affine_from_raw(G::Raw::ZERO, G::Raw::ZERO);
    }
    G::affine_from_raw(p.x.mul(p.zz.inv_vartime()), p.y.mul(p.zzz.inv_vartime()))
}

/// The inverse of each segment's own accumulator, from ONE inversion.
///
/// Montgomery's trick again, one level up. `cer_affine_prefix_*` writes a SEGMENT-LOCAL
/// running product, so the value its backward pass must start from is that segment's own
/// product inverted, not the inverse of everything before it: seeding with the global
/// prefix leaves every segment after the first wrong by the product of the ones ahead of
/// it, which is the shape of bug this comment exists to stop coming back.
///
/// So the host runs the same prefix, one inversion, suffix walk that
/// `batch_to_affine_serial` (prepare.rs) runs over points, over `segments` values
/// instead. That is why no shader in this crate needs an `f_inv`.
fn build_seeds<G: CerGroup>(segprod: &[G::PackedField]) -> Result<Vec<G::PackedField>, ProveError> {
    let mut prefix = Vec::with_capacity(segprod.len());
    let mut acc = G::Field::ONE;
    for s in segprod {
        prefix.push(acc);
        acc *= G::field(s);
    }
    // Every factor is a product of nonzero `ZZ*ZZZ`, or ONE for a segment that was all
    // points at infinity, so this cannot fail on well-formed input. It can fail on an
    // XYZZ point with `ZZ != 0` and `ZZZ == 0`, which is off the curve; refusing beats
    // writing an affine point that is silently zero.
    let mut inv = acc.inverse().ok_or_else(|| {
        cer_err(format!(
            "batch-to-affine over {}: the product of the segment accumulators is zero, \
             so an input point had ZZ != 0 with ZZ*ZZZ == 0",
            G::OP
        ))
    })?;
    let mut seeds = vec![G::PackedField::default(); segprod.len()];
    for j in (0..segprod.len()).rev() {
        seeds[j] = G::pack_field(&(inv * prefix[j]));
        inv *= G::field(&segprod[j]);
    }
    Ok(seeds)
}

/// `G16_METAL_CER_C_G1` / `_G2` override the measured window, for a sweep. An
/// unparseable or uncompiled value falls back to the default rather than failing, because
/// the only caller is a measurement and a typo that silently picked a different width
/// would be reported as a result.
pub(crate) fn env_window(var: &str, default: u32) -> u32 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|c| CER_WINDOWS.contains(c))
        .unwrap_or(default)
}

/// `G16_METAL_KEY_MIN` overrides the apply-key crossover, for the same sweep and on the
/// same terms as [`env_window`].
fn env_usize(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    use super::*;
    use snarkrs_ceremony::prepare::{batch_to_affine, point_times_fr};
    use snarkrs_ceremony::CpuKeyScale;

    #[test]
    fn fallible_msm_rejects_shape_before_upload() {
        let backend = MetalMsmBackend::new().expect("Metal device required for adapter test");
        let g1 = [G1Affine::generator(); 2];
        let g2 = [G2Affine::generator(); 2];
        let scalars = [Fr::from(3u64); 2];
        for (bases_len, scalars_len) in [(0, 1), (1, 0), (1, 2), (2, 1)] {
            assert!(matches!(
                backend.try_msm_g1(&g1[..bases_len], &scalars[..scalars_len]),
                Err(AccelError::Shape { op: "msm_g1", .. })
            ));
            assert!(matches!(
                backend.try_msm_g2(&g2[..bases_len], &scalars[..scalars_len]),
                Err(AccelError::Shape { op: "msm_g2", .. })
            ));
        }
        assert_eq!(
            backend.try_msm_g1(&[], &[]).unwrap(),
            G1Projective::default()
        );
        assert_eq!(
            backend.try_msm_g2(&[], &[]).unwrap(),
            G2Projective::default()
        );
        assert_eq!(
            backend.try_msm_g1(&g1, &scalars).unwrap(),
            g1[0] * Fr::from(6u64)
        );
        assert_eq!(
            backend.try_msm_g2(&g2, &scalars).unwrap(),
            g2[0] * Fr::from(6u64)
        );
    }

    /// Bits the recoding covers. A local copy because `msm::RECODE_BITS` is private to
    /// that module.
    const RECODE_BITS: usize = 255;
    const _: () = assert!(RECODE_BITS == snarkrs_msm::RECODE_BITS);

    /// The ladder decomposes a scalar with `sc_signed_digit` from `msm.metal`, whose digit
    /// count comes from this constant. If the shader's copy drifts below the CPU's the top
    /// window is dropped, which is invisible for every scalar under `2^((nw-1)*c)` and
    /// wrong for every scalar above it, so a random test with small scalars passes.
    #[test]
    fn msl_declares_the_same_recode_bits() {
        let line = format!("#define CER_RECODE_BITS {RECODE_BITS}");
        assert!(
            CEREMONY_MSL.contains(&line),
            "shaders/ceremony.metal does not contain the line:\n{line}"
        );
    }

    /// Every width in [`CER_WINDOWS`] has a kernel pair, and the two defaults are among
    /// them. Construction would catch a missing kernel, but only on a machine with a
    /// device; this runs anywhere.
    #[test]
    fn every_compiled_window_has_a_kernel_pair() {
        for c in CER_WINDOWS {
            for g in ["g1", "g2"] {
                assert!(
                    CEREMONY_MSL.contains(&format!("CER_LADDER_KERNELS({g}_c{c},")),
                    "shaders/ceremony.metal has no CER_LADDER_KERNELS line for {g} c={c}, \
                     so cer_point_mul_{g}_c{c} does not exist and the pipeline will not build"
                );
            }
        }
        assert!(CER_WINDOWS.contains(&WINDOW_G1));
        assert!(CER_WINDOWS.contains(&WINDOW_G2));
    }

    /// Deterministic `Fr`, so a failure is reproducible without a seed to record. Three
    /// draws combined as `a*b + c`, which reaches past the bottom 64 bits `Fr::from(u64)`
    /// alone would give and nowhere near the top of the field: `word` yields 53 bits, so
    /// the value is under 2^107.
    ///
    /// That is enough for the correctness tests, whose extremes come from
    /// `corner_scalars`, and it disqualifies these scalars for a timing one. `pt_mul` pays
    /// nothing for a window above the highest set bit, so more than half the ladder is
    /// skipped and any rate measured on them is optimistic by roughly 254/107.
    struct Lcg(u64);

    impl Lcg {
        fn word(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn fr(&mut self) -> Fr {
            let a = Fr::from(self.word());
            let b = Fr::from(self.word());
            let c = Fr::from(self.word());
            a * b + c
        }
    }

    /// An XYZZ representative of `[k] G` with a deliberately non-trivial `ZZ`.
    ///
    /// `ZZ = u^2`, `ZZZ = u^3` keeps the invariant `ZZ^3 = ZZZ^2`, so the kernels see the
    /// same spread of representatives the group FFT hands them rather than a vector that
    /// is entirely `ZZ == 1`. A ladder that reads `zz` where it means `zzz` is exact on
    /// the latter and wrong on the former.
    fn scaled_g1(k: Fr, u: u64) -> Xyzz<RawFq> {
        let p = (G1Affine::generator() * k).into_affine();
        let u = RawFq::from_fq(&Fq::from(u | 1));
        let zz = u.sqr();
        let zzz = zz.mul(u);
        Xyzz {
            x: RawFq::from_fq(&p.x).mul(zz),
            y: RawFq::from_fq(&p.y).mul(zzz),
            zz,
            zzz,
        }
    }

    fn scaled_g2(k: Fr, u: u64) -> Xyzz<RawFq2> {
        let p = (G2Affine::generator() * k).into_affine();
        let u = RawFq2 {
            c0: RawFq::from_fq(&Fq::from(u | 1)),
            c1: RawFq::ONE,
        };
        let zz = u.sqr();
        let zzz = zz.mul(u);
        Xyzz {
            x: RawFq2::from_fq2(&p.x).mul(zz),
            y: RawFq2::from_fq2(&p.y).mul(zzz),
            zz,
            zzz,
        }
    }

    /// The scalars every kernel test runs, corners first.
    ///
    /// 0 and 1 are not decoration: the recoding sends 1 to digit +1 of window 0 and 0 to
    /// no digit at all, and `r - 1` is the only scalar that reaches the top window's
    /// highest digit. `2` and `4` land on the even table entries, which are built by a
    /// doubling rather than an addition.
    fn corner_scalars(rng: &mut Lcg, extra: usize) -> Vec<Fr> {
        let mut v = vec![
            Fr::from(0u64),
            Fr::ONE,
            Fr::from(2u64),
            Fr::from(3u64),
            Fr::from(4u64),
            Fr::from(0u64) - Fr::ONE,
            Fr::from(0u64) - Fr::from(2u64),
        ];
        for _ in 0..extra {
            v.push(rng.fr());
        }
        v
    }

    fn kernels() -> Option<CeremonyKernels> {
        // No device on a headless builder is a skip, not a failure, the same way the
        // artifact-gated tests in `msm.rs` skip.
        if mtl::system_default().is_none() {
            resources::skip("ceremony kernels: no Metal device");
            return None;
        }
        Some(CeremonyKernels::new().expect("ceremony kernels"))
    }

    #[allow(clippy::type_complexity)]
    fn check_sealed_ceremony<G: CerGroup>(
        points: &[Xyzz<G::Raw>],
        scalars: &[Fr],
        normalize: fn(&[Xyzz<G::Raw>]) -> Vec<G::Affine>,
        want_mul: &[G::Affine],
    ) where
        G::Affine: AffineRepr<ScalarField = Fr>,
    {
        use crate::cb::inject::check_replay;
        let k = CeremonyKernels::new()
            .expect("native Metal replay test requires a device")
            .with_chunk(65);
        check_replay(
            &k.queue,
            || k.point_mul::<G>(points, scalars).map(|p| normalize(&p)),
            &want_mul.to_vec(),
        );
        let bases = normalize(points);
        check_replay(&k.queue, || k.batch_to_affine::<G>(points), &bases);
        let first = Fr::from(13u64);
        let inc = Fr::from(17u64);
        let mut scalar = first;
        let want: Vec<_> = bases
            .iter()
            .map(|p| {
                let out = (*p * scalar).into_affine();
                scalar *= inc;
                out
            })
            .collect();
        check_replay(
            &k.queue,
            || {
                let mut got = bases.clone();
                let result = k.apply_key::<G>(&mut got, first, inc);
                if result.is_err() {
                    // Exhaustion is in the final chunk; no replay may scale the first twice.
                    assert_eq!(&got[..k.chunk], &want[..k.chunk]);
                    assert_eq!(&got[k.chunk..], &bases[k.chunk..]);
                }
                result.map(|_| got)
            },
            &want,
        );
    }

    #[test]
    fn sealed_replay_g1_multiplication_affine_and_key() {
        let mut rng = Lcg(0x5eed_0101);
        let scalars = corner_scalars(&mut rng, 63);
        let pts: Vec<_> = (0..scalars.len())
            .map(|i| {
                if i % 9 == 0 {
                    Xyzz::ZERO
                } else {
                    scaled_g1(rng.fr(), rng.word())
                }
            })
            .collect();
        let multiplied: Vec<_> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        let normalize = batch_to_affine::<snarkrs_field::g1::Config>;
        check_sealed_ceremony::<CerG1>(&pts, &scalars, normalize, &normalize(&multiplied));
    }

    #[test]
    fn sealed_replay_g2_multiplication_affine_and_key() {
        let mut rng = Lcg(0x5eed_0102);
        let scalars = corner_scalars(&mut rng, 63);
        let pts: Vec<_> = (0..scalars.len())
            .map(|i| {
                if i % 9 == 0 {
                    Xyzz::ZERO
                } else {
                    scaled_g2(rng.fr(), rng.word())
                }
            })
            .collect();
        let multiplied: Vec<_> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        let normalize = batch_to_affine::<snarkrs_field::g2::Config>;
        check_sealed_ceremony::<CerG2>(&pts, &scalars, normalize, &normalize(&multiplied));
    }

    /// Each submission retries from its original inputs, including the ladder before
    /// the prefix pass. An ignored queue is replaced before the successful attempt.
    #[test]
    fn ceremony_submissions_recover_from_refusals() {
        use crate::cb::inject::{self, Fault};
        let Some(k) = kernels() else { return };
        let pts = vec![Xyzz::ZERO, scaled_g1(Fr::from(7u64), 3)];
        let scalars = vec![Fr::from(0u64), Fr::from(11u64)];
        let want: Vec<_> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        let want = batch_to_affine::<snarkrs_field::g1::Config>(&want);
        for fault in [Fault::Status, Fault::Ignored] {
            let queue = k.queue.get();
            inject::arm_with(Some((0, fault)), false);
            let got = k.point_mul_g1(&pts, &scalars).unwrap();
            assert!(inject::fired());
            assert_eq!(inject::calls(), 2);
            assert_eq!(batch_to_affine::<snarkrs_field::g1::Config>(&got), want);
            assert_eq!(
                !std::ptr::eq(&*queue, &*k.queue.get()),
                fault == Fault::Ignored
            );
            inject::arm(None);

            for at in 0..2 {
                let queue = k.queue.get();
                inject::arm_with(Some((at, fault)), false);
                let got = k.batch_to_affine_g1(&pts).unwrap();
                assert!(inject::fired());
                assert_eq!(inject::calls(), 3);
                assert_eq!(got, batch_to_affine::<snarkrs_field::g1::Config>(&pts));
                assert_eq!(
                    !std::ptr::eq(&*queue, &*k.queue.get()),
                    fault == Fault::Ignored
                );
                inject::arm(None);

                let mut got = vec![G1Affine::identity(), G1Affine::generator()];
                let first = Fr::from(13u64);
                let inc = Fr::from(17u64);
                let want = vec![
                    G1Affine::identity(),
                    (G1Affine::generator() * (first * inc)).into_affine(),
                ];
                inject::arm_with(Some((at, fault)), false);
                k.apply_key_g1(&mut got, first, inc).unwrap();
                assert!(inject::fired());
                assert_eq!(inject::calls(), 3);
                assert_eq!(got, want);
                inject::arm(None);
            }
        }

        inject::arm_with(Some((0, Fault::Ignored)), true);
        assert!(matches!(
            k.point_mul_g1(&pts, &scalars),
            Err(ProveError::Device { .. })
        ));
        assert_eq!(inject::calls(), crate::cb::RETRIES);
        inject::arm(None);
        assert!(k.point_mul_g1(&pts, &scalars).is_ok());
    }

    /// A wrong store with status and token in place is refused by the readback's checks
    /// and the submission re-run: the ladder's points are held to the curve and one of
    /// them to the host ladder, the prefix pass's segment products are recomputed, and
    /// the finish pass's points are held to their inputs. The answer is the CPU's with
    /// one more wait than a clean run; a store wrong on every attempt fails the call
    /// with the caller's slice as it was.
    #[test]
    fn a_wrong_store_is_retried_by_the_ceremony_kernels() {
        use crate::cb::inject::{self, Fault};
        let Some(k) = kernels() else { return };
        let pts = vec![scaled_g1(Fr::from(7u64), 3), scaled_g1(Fr::from(9u64), 5)];
        let scalars = vec![Fr::from(11u64), Fr::from(13u64)];
        let normalize = batch_to_affine::<snarkrs_field::g1::Config>;
        let want: Vec<_> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();

        inject::arm_with(Some((0, Fault::WrongStore)), false);
        let got = normalize(&k.point_mul_g1(&pts, &scalars).unwrap());
        assert!(inject::fired());
        assert_eq!(inject::calls(), 2);
        assert_eq!(got, normalize(&want));

        let first = Fr::from(13u64);
        let inc = Fr::from(17u64);
        let bases = normalize(&pts);
        let scaled = vec![
            (bases[0] * first).into_affine(),
            (bases[1] * (first * inc)).into_affine(),
        ];
        // The prefix pass's segment product, then the finish pass's points.
        for at in 0..2 {
            inject::arm_with(Some((at, Fault::WrongStore)), false);
            let got = k.batch_to_affine_g1(&pts).unwrap();
            assert!(inject::fired());
            assert_eq!(inject::calls(), 3, "wait {at}");
            assert_eq!(got, bases, "wait {at}");

            let mut got = bases.clone();
            inject::arm_with(Some((at, Fault::WrongStore)), false);
            k.apply_key_g1(&mut got, first, inc).unwrap();
            assert!(inject::fired());
            assert_eq!(inject::calls(), 3, "wait {at}");
            assert_eq!(got, scaled, "wait {at}");
        }

        // A ladder's product left as zeroed scratch, beside the one the host recomputes,
        // is the identity on the curve: refused all the same.
        inject::arm_with(Some((0, Fault::ZeroStore)), false);
        let got = normalize(&k.point_mul_g1(&pts, &scalars).unwrap());
        assert!(inject::fired());
        assert_eq!(inject::calls(), 2);
        assert_eq!(got, normalize(&want));
        let mut got = bases.clone();
        inject::arm_with(Some((0, Fault::ZeroStore)), false);
        k.apply_key_g1(&mut got, first, inc).unwrap();
        assert!(inject::fired());
        assert_eq!(inject::calls(), 3);
        assert_eq!(got, scaled);
        // The identity stays the answer where the point is the identity or the scalar
        // zero.
        let zero_in = vec![Xyzz::ZERO, pts[1]];
        let got = k.point_mul_g1(&zero_in, &scalars).unwrap();
        assert!(got[0].is_zero());
        let got = k.point_mul_g1(&pts, &[Fr::from(0u64), scalars[1]]).unwrap();
        assert!(got[0].is_zero());
        let mut got = bases.clone();
        k.apply_key_g1(&mut got, first, Fr::from(0u64)).unwrap();
        assert_eq!(got, vec![scaled[0], G1Affine::identity()]);

        inject::arm_with(Some((0, Fault::WrongStore)), true);
        assert!(matches!(
            k.point_mul_g1(&pts, &scalars),
            Err(ProveError::Device { .. })
        ));
        assert_eq!(inject::calls(), crate::cb::RETRIES);
        inject::arm_with(Some((1, Fault::WrongStore)), true);
        let mut got = bases.clone();
        assert!(matches!(
            k.apply_key_g1(&mut got, first, inc),
            Err(ProveError::Device { .. })
        ));
        assert_eq!(inject::calls(), 1 + crate::cb::RETRIES);
        assert_eq!(got, bases);
        inject::arm(None);
    }

    #[test]
    fn point_mul_g1_matches_the_cpu_ladder() {
        let Some(k) = kernels() else { return };
        // Small enough that the whole vector is one chunk, so this test is about the
        // ladder alone; `point_mul_crosses_the_chunk_boundary` covers the other half.
        let mut rng = Lcg(0x5eed_0001);
        let scalars = corner_scalars(&mut rng, 200);
        let mut pts: Vec<Xyzz<RawFq>> = Vec::with_capacity(scalars.len());
        for (i, _) in scalars.iter().enumerate() {
            // Every third point is the identity, which is a live input: ptau section 12's
            // `power+1` block is padded with it.
            pts.push(if i % 3 == 0 {
                Xyzz::ZERO
            } else {
                scaled_g1(rng.fr(), rng.word())
            });
        }

        let want: Vec<Xyzz<RawFq>> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        let got = k.point_mul_g1(&pts, &scalars).expect("point_mul_g1");

        // Affine is where the two representations have to agree, and it is the form every
        // ceremony path exits through, so this is the comparison the byte-identity claim
        // actually rests on.
        assert_eq!(
            batch_to_affine::<snarkrs_field::g1::Config>(&got),
            batch_to_affine::<snarkrs_field::g1::Config>(&want)
        );
    }

    #[test]
    fn point_mul_g2_matches_the_cpu_ladder() {
        let Some(k) = kernels() else { return };
        let mut rng = Lcg(0x5eed_0002);
        let scalars = corner_scalars(&mut rng, 120);
        let mut pts: Vec<Xyzz<RawFq2>> = Vec::with_capacity(scalars.len());
        for (i, _) in scalars.iter().enumerate() {
            pts.push(if i % 3 == 0 {
                Xyzz::ZERO
            } else {
                scaled_g2(rng.fr(), rng.word())
            });
        }

        let want: Vec<Xyzz<RawFq2>> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        let got = k.point_mul_g2(&pts, &scalars).expect("point_mul_g2");

        assert_eq!(
            batch_to_affine::<snarkrs_field::g2::Config>(&got),
            batch_to_affine::<snarkrs_field::g2::Config>(&want)
        );
    }

    /// Every compiled width answers the same, which is what makes the sweep in
    /// [`window_sweep`] a timing question rather than a correctness one.
    #[test]
    fn every_window_gives_the_same_points() {
        let Some(base) = kernels() else { return };
        let mut rng = Lcg(0x5eed_0003);
        let scalars = corner_scalars(&mut rng, 60);
        let pts: Vec<Xyzz<RawFq>> = scalars
            .iter()
            .enumerate()
            .map(|(i, _)| {
                if i % 5 == 0 {
                    Xyzz::ZERO
                } else {
                    scaled_g1(rng.fr(), rng.word())
                }
            })
            .collect();
        let want: Vec<Xyzz<RawFq>> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        let want = batch_to_affine::<snarkrs_field::g1::Config>(&want);

        for c in CER_WINDOWS {
            let mut k = base_clone(&base);
            k.window_g1 = c;
            k.window_g2 = c;
            let got = k.point_mul_g1(&pts, &scalars).expect("point_mul_g1");
            assert_eq!(
                batch_to_affine::<snarkrs_field::g1::Config>(&got),
                want,
                "G1 ladder disagrees with the CPU at window width {c}"
            );
        }
    }

    /// A second handle on the same device, so a test can vary the window without
    /// recompiling the library for every width.
    fn base_clone(k: &CeremonyKernels) -> CeremonyKernels {
        CeremonyKernels::with_device(k.device().clone()).expect("ceremony kernels")
    }

    #[test]
    fn batch_to_affine_matches_the_cpu() {
        let Some(k) = kernels() else { return };
        let mut rng = Lcg(0x5eed_0004);
        // 1000 points against a 97-point chunk and a 32-point segment: the tail is ragged
        // at both levels, which is where a seed built from the wrong suffix product or a
        // segment that runs past `n` shows up.
        let k = k.with_chunk(97);
        let mut g1: Vec<Xyzz<RawFq>> = Vec::new();
        let mut g2: Vec<Xyzz<RawFq2>> = Vec::new();
        for i in 0..1000 {
            // Runs of identities, including one long enough to fill a whole segment, so a
            // segment whose accumulator never leaves ONE is exercised.
            let inf = (32..80).contains(&i) || i % 7 == 0;
            g1.push(if inf {
                Xyzz::ZERO
            } else {
                scaled_g1(rng.fr(), rng.word())
            });
            g2.push(if inf {
                Xyzz::ZERO
            } else {
                scaled_g2(rng.fr(), rng.word())
            });
        }

        assert_eq!(
            k.batch_to_affine_g1(&g1).expect("batch_to_affine_g1"),
            batch_to_affine::<snarkrs_field::g1::Config>(&g1)
        );
        assert_eq!(
            k.batch_to_affine_g2(&g2).expect("batch_to_affine_g2"),
            batch_to_affine::<snarkrs_field::g2::Config>(&g2)
        );
    }

    /// `inc == 1`, the constant-scalar case both zkey commands use, and the geometric one
    /// phase 1 uses, over a vector that crosses the chunk boundary several times.
    ///
    /// The chunk boundary is the whole point: the geometric key is `first * inc^i` in the
    /// index of the WHOLE array, and a chunk that recomputes from its own local index
    /// gives the right answer for chunk 0 and the wrong one for every chunk after it.
    #[test]
    fn apply_key_matches_the_cpu() {
        let Some(k) = kernels() else { return };
        let k = k.with_chunk(97);
        let mut rng = Lcg(0x5eed_0005);
        let first = rng.fr();
        let inc = rng.fr();

        let mut g1: Vec<G1Affine> = Vec::new();
        let mut g2: Vec<G2Affine> = Vec::new();
        for i in 0..500 {
            if i % 11 == 0 {
                g1.push(G1Affine::identity());
                g2.push(G2Affine::identity());
            } else {
                g1.push((G1Affine::generator() * rng.fr()).into_affine());
                g2.push((G2Affine::generator() * rng.fr()).into_affine());
            }
        }

        for (first, inc, what) in [
            (first, inc, "geometric"),
            (first, Fr::ONE, "constant"),
            (Fr::ONE, Fr::ONE, "identity key"),
            (Fr::from(0u64), inc, "zero key"),
            (Fr::from(0u64) - Fr::ONE, inc, "maximal first"),
        ] {
            let mut want1 = g1.clone();
            let mut got1 = g1.clone();
            CpuKeyScale
                .apply_key_g1(&mut want1, first, inc)
                .expect("cpu apply_key_g1");
            k.apply_key_g1(&mut got1, first, inc).expect("apply_key_g1");
            assert_eq!(got1, want1, "G1 apply_key disagrees, {what}");

            let mut want2 = g2.clone();
            let mut got2 = g2.clone();
            CpuKeyScale
                .apply_key_g2(&mut want2, first, inc)
                .expect("cpu apply_key_g2");
            k.apply_key_g2(&mut got2, first, inc).expect("apply_key_g2");
            assert_eq!(got2, want2, "G2 apply_key disagrees, {what}");
        }
    }

    /// The host fallback against the implementation it was hand-copied from.
    ///
    /// [`apply_key_on_host`] takes every call under [`KEY_MIN_POINTS`], which is a live
    /// path: a power-8 `.ptau` has 511 points in its largest section. The end-to-end
    /// version of this comparison is `the_identity_survives_both_of_the_metal_paths` in
    /// `crates/ceremony/tests/contribute_metal.rs`, which forces the fallback with
    /// `with_min_points(usize::MAX)`. That one needs a device and the `metal` feature;
    /// this one needs neither, so an edit to the arithmetic fails in the crate that owns
    /// it rather than only in the crate that calls it.
    #[test]
    fn apply_key_on_host_matches_the_cpu() {
        let mut rng = Lcg(0x5eed_0007);
        let first = rng.fr();
        let inc = rng.fr();

        // Under the crossover, which is the whole point, with identities planted because
        // ptau section 12's Lagrange padding carries them.
        let mut g1: Vec<G1Affine> = Vec::new();
        let mut g2: Vec<G2Affine> = Vec::new();
        for i in 0..100 {
            if i % 11 == 0 {
                g1.push(G1Affine::identity());
                g2.push(G2Affine::identity());
            } else {
                g1.push((G1Affine::generator() * rng.fr()).into_affine());
                g2.push((G2Affine::generator() * rng.fr()).into_affine());
            }
        }
        assert!(g1.len() < KEY_MIN_POINTS);

        for (first, inc, what) in [
            (first, inc, "geometric"),
            (first, Fr::ONE, "constant"),
            (Fr::ONE, Fr::ONE, "identity key"),
            (Fr::from(0u64), inc, "zero key"),
            (Fr::from(0u64) - Fr::ONE, inc, "maximal first"),
        ] {
            let mut want1 = g1.clone();
            let mut got1 = g1.clone();
            CpuKeyScale
                .apply_key_g1(&mut want1, first, inc)
                .expect("cpu apply_key_g1");
            apply_key_on_host(&mut got1, first, inc);
            assert_eq!(got1, want1, "G1 host apply_key disagrees, {what}");

            let mut want2 = g2.clone();
            let mut got2 = g2.clone();
            CpuKeyScale
                .apply_key_g2(&mut want2, first, inc)
                .expect("cpu apply_key_g2");
            apply_key_on_host(&mut got2, first, inc);
            assert_eq!(got2, want2, "G2 host apply_key disagrees, {what}");
        }
    }

    /// The ladder over a vector long enough to cross the chunk boundary, with the corner
    /// scalars deliberately placed in the second and third chunks rather than the first.
    #[test]
    fn point_mul_crosses_the_chunk_boundary() {
        let Some(k) = kernels() else { return };
        let k = k.with_chunk(97);
        let mut rng = Lcg(0x5eed_0006);
        let corners = corner_scalars(&mut rng, 0);
        let mut scalars: Vec<Fr> = (0..400).map(|_| rng.fr()).collect();
        for (i, s) in corners.iter().enumerate() {
            scalars[150 + i] = *s;
            scalars[250 + i] = *s;
        }
        let pts: Vec<Xyzz<RawFq>> = (0..scalars.len())
            .map(|i| {
                if i % 13 == 0 {
                    Xyzz::ZERO
                } else {
                    scaled_g1(rng.fr(), rng.word())
                }
            })
            .collect();

        let want: Vec<Xyzz<RawFq>> = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        let got = k.point_mul_g1(&pts, &scalars).expect("point_mul_g1");
        assert_eq!(
            batch_to_affine::<snarkrs_field::g1::Config>(&got),
            batch_to_affine::<snarkrs_field::g1::Config>(&want)
        );
    }

    /// The empty and single-point vectors, which is where a `div_ceil` on zero or a
    /// segment seed for no segments would panic rather than answer.
    #[test]
    fn degenerate_lengths() {
        let Some(k) = kernels() else { return };
        assert!(k
            .point_mul_g1(&[], &[])
            .expect("empty point_mul")
            .is_empty());
        assert!(k
            .batch_to_affine_g1(&[])
            .expect("empty to_affine")
            .is_empty());
        let mut none: Vec<G1Affine> = Vec::new();
        k.apply_key_g1(&mut none, Fr::ONE, Fr::ONE)
            .expect("empty apply_key");

        let one = vec![Xyzz::<RawFq>::ZERO];
        assert_eq!(
            k.batch_to_affine_g1(&one).expect("one to_affine"),
            batch_to_affine::<snarkrs_field::g1::Config>(&one)
        );
    }

    /// The window sweep behind [`WINDOW_G1`] and [`WINDOW_G2`]. Not a correctness test:
    /// run it with `--ignored --nocapture` and read the numbers.
    #[test]
    #[ignore = "a measurement, not an assertion"]
    fn window_sweep() {
        let Some(base) = kernels() else { return };
        let mut rng = Lcg(0xbeef);
        const N: usize = 1 << 16;
        let scalars: Vec<Fr> = (0..N).map(|_| rng.fr()).collect();
        let g1: Vec<Xyzz<RawFq>> = (0..N).map(|_| scaled_g1(rng.fr(), rng.word())).collect();
        let g2: Vec<Xyzz<RawFq2>> = (0..N).map(|_| scaled_g2(rng.fr(), rng.word())).collect();

        // Fq multiplies per ladder call, from the shader's own operation counts: a G1
        // doubling is 9 and a general addition 14, and an Fq2 multiply is 3 Fq ones
        // (Karatsuba) with a square 2, so the G2 stanzas cost 24 and 40.
        let muls = |c: u32, dbl: u64, add: u64| -> u64 {
            let nw = (RECODE_BITS as u64).div_ceil(c as u64);
            let tbl = 1u64 << (c - 1);
            nw * c as u64 * dbl + nw * add + (tbl / 2) * dbl + (tbl / 2).saturating_sub(1) * add
        };

        for c in CER_WINDOWS {
            let mut k = base_clone(&base);
            k.window_g1 = c;
            k.window_g2 = c;
            let t = std::time::Instant::now();
            k.point_mul_g1(&g1, &scalars).expect("g1");
            let e1 = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            k.point_mul_g2(&g2, &scalars).expect("g2");
            let e2 = t.elapsed().as_secs_f64();
            let r1 = muls(c, 9, 14) * N as u64;
            let r2 = muls(c, 24, 40) * N as u64;
            println!(
                "c={c}  G1 {:7.1} ms  {:5.2} G mul/s   |   G2 {:7.1} ms  {:5.2} G mul/s",
                e1 * 1e3,
                r1 as f64 / e1 / 1e9,
                e2 * 1e3,
                r2 as f64 / e2 / 1e9,
            );
        }

        // The same vectors through the CPU ladder, single threaded, for the ratio. The
        // twelve-thread figure the brief quotes is this over 12, which is generous to the
        // CPU: `point_times_fr` is called from a rayon loop that also walks the twiddles.
        let t = std::time::Instant::now();
        let _: Vec<Xyzz<RawFq>> = g1
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        println!("cpu G1 serial {:7.1} ms", t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let _: Vec<Xyzz<RawFq2>> = g2
            .iter()
            .zip(&scalars)
            .map(|(p, s)| point_times_fr(p, s))
            .collect();
        println!("cpu G2 serial {:7.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
}
