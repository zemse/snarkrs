//! `Backend<Bls12_381>` and `PreparedCircuit<Bls12_381>` on CUDA.
//!
//! # A proof
//!
//! The host packs the witness twice (Montgomery for the gather, standard form for the
//! MSMs), sorts its entries into 0, 1 and the rest, and groups the rest by value: a circom
//! witness repeats values (js_16x16_d32: 138,292 general entries, 23,994 distinct), so each
//! MSM's bases are pre-summed per value on the device and one Pippenger runs over the
//! distinct values for A, B-in-G1 and L at once. A witness that repeats too little for
//! that to pay takes the plain plans instead. All of it crosses PCIe once, then one attempt
//! launches, back to back on one stream: stages 0 to 4, the witness MSMs, the H MSM and the
//! ones sums. B in G2 runs meanwhile on the CPU pool (grouped the same way, then
//! `snarkrs_msm::bls12_381`'s GLV Pippenger), and a share of it moves to the GPU when the
//! CPU is the one waited on (see `steer`): on a 4-vCPU T4 box the CPU is the slower side, so
//! the share climbs. The host then downloads a few hundred window partials, checks every one
//! (reduced coordinates, on the curve), adds them and runs Horner.
//!
//! A gnark key proves only through [`PreparedCircuit::h_and_msms_from_rows`]: the caller's
//! A.w and B.w rows cross instead of a gather, on gnark-crypto's domain, and H leaves the
//! stages as its bit-reversed coefficients over `t` (see [`super::stages`]), `n - 1` of
//! them against `pk.G1.Z`. A zkey proves from rows too, H staying on the odd coset.
//!
//! [`PreparedCircuit::compute_h`] and [`PreparedCircuit::msms`] are the same kernels in two
//! calls, so a trace's `msm_h_g1` and `msm_l_g1` are each their own MSM as the CPU
//! backend's are; `h_and_msms` gives the same five points.
//!
//! # Faults
//!
//! A driver error maps through [`crate::context::drv`]: a device fault is a
//! [`ProveError::Device`], which `snarkrs groth16 prove --fallback` proves again on the CPU.
//! A readback that fails its checks is a device fault too, and the attempt is re-run once
//! from the uploaded inputs, which no kernel writes, before it is reported.
//!
//! # Concurrency
//!
//! Every proof allocates its device scratch from the stream-ordered pool and frees it when
//! done; the stream orders one proof's launches against another's. Nothing a proof writes
//! is shared.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use cudarc::driver::{CudaModule, CudaSlice, CudaStream};
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::{BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::RawFq2;
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr, G1Projective, G2Affine, G2Projective};
use snarkrs_field::{BigInteger, CurveGroup, One, PrimeField, Zero};
use snarkrs_formats::ProvingKeyOf;
use snarkrs_gpu_layout::bls12_381::{PackedFr, PackedScalar};
use snarkrs_groth16::g2_split::{permille_from_env, G2Share};
use snarkrs_groth16::{Backend, HPolyOf, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};
use snarkrs_msm::bls12_381::{msm_affine, msm_view, msm_view_with, G2Bases, Work};

use super::ceremony::secret::SecretFns;
use super::ceremony::FftFns;
use super::msm::{
    alloc, alloc_zeros, combine, combine_ones, launch_ones, launch_plan, launch_presum,
    ones_groups, projective, projective_g2, read_partials, read_points, upload_g1, upload_g2,
    AccSet, Bases, Group, Groups, MsmFns, MsmTuning, Plan, PlanScratch, Points,
};
use super::stages::{upload, wipe, StageFns, StagesResident};
use super::{bad, dptr, drv, NAME};
use crate::as_words;
use crate::context::{Cuda, PoolTrim};

/// Attempts a proof gets when a readback fails its checks.
const ATTEMPTS: usize = 2;

/// Context, stream and every kernel, compiled once per process.
pub(crate) struct Gpu {
    cuda: Cuda,
    _module: Arc<CudaModule>,
    stages: StageFns,
    msm: MsmFns,
    fft: FftFns,
    /// The secret key scale's unit, compiled the first time a contribution's key reaches
    /// the device.
    secret: OnceLock<Result<SecretFns, String>>,
    compile_us: u64,
    /// The planner's overrides, read when the backend is built.
    tuning: MsmTuning,
    /// `G16_BLS_CUDA_GROUP`, read when the backend is built.
    group: Option<String>,
}

impl Gpu {
    /// The MSM planner's overrides, read when the backend was built.
    pub(crate) fn tuning(&self) -> MsmTuning {
        self.tuning
    }

    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        self.cuda.stream()
    }

    pub(crate) fn msm_fns(&self) -> &MsmFns {
        &self.msm
    }

    pub(crate) fn fft_fns(&self) -> &FftFns {
        &self.fft
    }

    /// Whether the unit has G2's kernels.
    pub(crate) fn has_g2(&self) -> bool {
        self.msm.has_g2()
    }

    /// The secret key scale's kernels, compiled once; an error from a failed compile,
    /// every time.
    pub(crate) fn secret_fns(&self) -> Result<&SecretFns, ProveError> {
        self.secret
            .get_or_init(|| {
                let g2 = self.has_g2();
                let src = super::source_secret(&super::options(), g2);
                let module = self
                    .cuda
                    .compile("bls12_381_secret", &src)
                    .map_err(|e| e.to_string())?;
                SecretFns::new(module, g2).map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| bad(e.clone()))
    }
}

/// The BLS12-381 CUDA backend. Construction compiles the kernels (the emitted prelude plus
/// this module's CUDA, through the PTX cache), so build it once and prepare every key on
/// it.
pub struct BlsCudaBackend {
    gpu: Arc<Gpu>,
    work: Work,
}

impl BlsCudaBackend {
    /// Device 0, or the ordinal in `G16_CUDA_DEVICE`, or an error on a machine without a
    /// usable NVIDIA device: never a quiet fall back to the CPU.
    pub fn new() -> Result<Self, ProveError> {
        Self::with_ordinal(crate::backend::env_ordinal()?)
    }

    /// [`Self::new`] with stage 0 and the MSMs following the key and not the witness, so
    /// proving time, buffer sizes and launch geometry do not reveal how many witness
    /// entries are zero or one; `BlsMetalBackend::constant_work` on CUDA. Same proof as
    /// [`Self::new`].
    ///
    /// The gather multiplies every term. The witness is neither classified nor grouped by
    /// value: A and B-in-G1 run over every witness entry, L over every private one and H
    /// over its query, each a dense [`Plan::constant`] at 255 bits, where a zero digit is
    /// counted, scattered and accumulated into a dummy row. The accumulation
    /// (`bls_msm_segmented_constant_*`), the merge (the fixed tree of `bls_msm_fold_*`)
    /// and the reduce decide by select and add with the complete formulas
    /// (`emit::complete`), so every thread's instruction stream, loads, stores and field
    /// products are the key's. Those kernels are a unit of their own
    /// ([`super::source_with`]), compiled here and never by [`Self::new`]. B-in-G2's CPU
    /// share is `snarkrs_msm::bls12_381`'s `Work::Constant` Pippenger, and the share is not
    /// steered: it stays where `G16_BLS_CUDA_G2_SHARE` or [`BlsCudaCircuit::pin_g2_share`]
    /// put it (all on the GPU by default), so no proof's timing moves the next one's split.
    ///
    /// What stays witness dependent: which bucket a digit lands in, so the counting sort's
    /// atomics contend by occupancy and the accumulation's and fold's stores land on
    /// witness-chosen addresses, as on BN254; and on the host, the identity tests inside
    /// the combine's few hundred curve additions and the GLV split's final correction in
    /// the CPU's G2 share.
    pub fn constant_work() -> Result<Self, ProveError> {
        Self::open(crate::backend::env_ordinal()?, Work::Constant)
    }

    pub fn with_ordinal(ordinal: usize) -> Result<Self, ProveError> {
        Self::open(ordinal, Work::Variable)
    }

    fn open(ordinal: usize, work: Work) -> Result<Self, ProveError> {
        let constant = work == Work::Constant;
        let cuda =
            Cuda::new(ordinal).map_err(|e| bad(format!("no usable CUDA device {ordinal}: {e}")))?;
        let o = super::options();
        // `G16_BLS_CUDA_G2=cpu` leaves G2 out of the unit, and stage 6 wholly on the CPU.
        let g2 = std::env::var("G16_BLS_CUDA_G2").map_or(true, |v| v != "cpu");
        let t = Instant::now();
        let src = super::source_with(&o, g2, super::inline_points(), constant);
        let module = cuda
            .compile("bls12_381", &src)
            .map_err(|e| match ProveError::from(e) {
                ProveError::Backend { reason, .. } => bad(reason),
                other => other,
            })?;
        let compile_us = t.elapsed().as_micros() as u64;
        if std::env::var_os("G16_CUDA_PREPARE").is_some() {
            let (major, minor) = cuda.compute_capability();
            eprintln!(
                "bls-cuda backend: {} (sm_{major}{minor}, {} SMs), {}, compile {:.1} ms",
                cuda.device_name(),
                cuda.sm_count(),
                o.tag(),
                compile_us as f64 / 1e3
            );
        }
        let gpu = Gpu {
            stages: StageFns::new(&module)?,
            msm: MsmFns::new(&module, g2, constant)?,
            fft: FftFns::new(&module, g2)?,
            secret: OnceLock::new(),
            _module: module,
            cuda,
            compile_us,
            tuning: super::msm::tuning_from_env(),
            group: std::env::var("G16_BLS_CUDA_GROUP").ok(),
        };
        Ok(Self {
            gpu: Arc::new(gpu),
            work,
        })
    }

    /// The context, stream and kernels, for the ceremony seams on the same unit.
    pub(crate) fn gpu(&self) -> Arc<Gpu> {
        self.gpu.clone()
    }

    /// NVRTC plus the driver JIT, or the cache hits, in microseconds.
    pub fn compile_us(&self) -> u64 {
        self.gpu.compile_us
    }

    pub fn device_name(&self) -> &str {
        self.gpu.cuda.device_name()
    }

    /// [`Backend::prepare`], unboxed.
    pub fn prepare_circuit(
        &self,
        pk: ProvingKeyOf<Bls12_381>,
    ) -> Result<BlsCudaCircuit, ProveError> {
        BlsCudaCircuit::new(self.gpu.clone(), pk, self.work)
    }
}

impl Backend<Bls12_381> for BlsCudaBackend {
    fn name(&self) -> &'static str {
        NAME
    }

    fn prepare(
        &self,
        pk: ProvingKeyOf<Bls12_381>,
    ) -> Result<Box<dyn PreparedCircuit<Bls12_381>>, ProveError> {
        Ok(Box::new(self.prepare_circuit(pk)?))
    }
}

/// A key resident on the device: both CSR matrices, the transform tables and the G1 bases
/// (A, B-in-G1, H then L in one buffer); B-in-G2 on the host in the CPU MSM's GLV layout
/// and, when the unit has G2, on the device too. The key's query vectors and coefficients
/// are dropped once uploaded, so [`PreparedCircuit::key`] returns them empty.
pub struct BlsCudaCircuit {
    pk: ProvingKeyOf<Bls12_381>,
    gpu: Arc<Gpu>,
    stages: StagesResident,
    /// Every G1 base: A, B-in-G1, H, then L, so one launch can reach any of them.
    g1: CudaSlice<u32>,
    b_g2: G2Bases,
    /// The same bases as ark affines, for the CPU's grouped share.
    b_g2_host: Vec<G2Affine>,
    /// The same bases on the device, when the unit has G2.
    b_g2_gpu: Option<CudaSlice<u32>>,
    /// Permille of stage 6's bases, from the top, the GPU takes; see [`Self::steer`].
    /// Pinned by `G16_BLS_CUDA_G2_SHARE` or [`Self::pin_g2_share`].
    g2_share: G2Share,
    /// [`Self::pin_grouping`]: 0 the cost model (or `G16_BLS_CUDA_GROUP`), 1 plain, 2
    /// grouped.
    grouping: AtomicU8,
    /// [`Work::Constant`] under [`BlsCudaBackend::constant_work`], for stage 0 too.
    work: Work,
    /// Last, so the pool gives the key's memory back after its buffers are freed.
    _trim: PoolTrim,
}

/// The GPU's starting share of stage 6, permille: `G16_BLS_CUDA_G2_SHARE`, else
/// [`G2_SHARE`] when the unit has G2.
fn initial_g2_share(gpu: bool) -> u32 {
    if !gpu {
        return 0;
    }
    permille_from_env("G16_BLS_CUDA_G2_SHARE").unwrap_or(G2_SHARE)
}

/// The GPU's starting share of stage 6, permille: all of it. On a T4 (g4dn.xlarge, four
/// vCPUs) the GPU's B-in-G2 adds little to its side (js_16x16_d32 133 ms with all of G2
/// against 115 to 125 for the rest), while the CPU pool takes 300 ms and more for a quarter
/// of it; the steering moves the share down from here only where the CPU keeps up.
const G2_SHARE: u32 = 1000;

/// What one pass over the witness found.
#[derive(Clone, Copy, Debug, Default)]
struct Classes {
    general: usize,
    ones: usize,
    /// How many of `general` / `ones` are public (index `<= n_public`): the private ones are
    /// the lists' suffixes.
    general_public: usize,
    ones_public: usize,
    /// The widest scalar among the general ones, all and private.
    bits: u32,
    bits_private: u32,
}

/// The witness on the host and on the device, as one proof uses it.
struct WitnessIn {
    c: Classes,
    /// Witness indices whose value is neither 0 nor 1, then those whose value is 1.
    general: Vec<u32>,
    ones: Vec<u32>,
    /// Montgomery form, the gather's input; `None` for `msms`, which gathers nothing.
    mont: Option<CudaSlice<u32>>,
    std_dev: CudaSlice<u32>,
    general_dev: CudaSlice<u32>,
    ones_dev: CudaSlice<u32>,
    grouping: Option<Grouping>,
}

impl WitnessIn {
    /// Zeroes the witness on the device, in every form a proof uploaded it, and its
    /// classes and grouped values on the host, `outs` beside them: the device memory goes
    /// back to a pool that hands it out again unzeroed. Best effort, as on the error path
    /// of a proof whose stream has failed nothing more can be queued on it.
    fn scrub(&mut self, s: &Arc<CudaStream>, outs: &mut [&mut CudaSlice<u32>]) {
        let mut bufs: Vec<&mut CudaSlice<u32>> =
            vec![&mut self.std_dev, &mut self.general_dev, &mut self.ones_dev];
        bufs.extend(self.mont.as_mut());
        if let Some(g) = self.grouping.as_mut() {
            g.members.fill(0);
            g.values.fill(PackedScalar::default());
            bufs.extend([&mut g.members_dev, &mut g.values_dev]);
        }
        wipe(s, bufs.into_iter().chain(outs.iter_mut().map(|b| &mut **b)));
        self.general.fill(0);
        self.ones.fill(0);
    }
}

/// The general entries grouped by value: `members[start[g] .. start[g + 1]]` share the
/// scalar `values[g]`.
struct Grouping {
    groups: usize,
    members: Vec<u32>,
    start: Vec<u32>,
    values: Vec<PackedScalar>,
    members_dev: CudaSlice<u32>,
    start_dev: CudaSlice<u32>,
    values_dev: CudaSlice<u32>,
}

impl BlsCudaCircuit {
    fn new(gpu: Arc<Gpu>, mut pk: ProvingKeyOf<Bls12_381>, work: Work) -> Result<Self, ProveError> {
        let n_priv = pk.n_vars.checked_sub(pk.n_public + 1).ok_or_else(|| {
            bad(format!(
                "n_public {} exceeds n_vars {}",
                pk.n_public, pk.n_vars
            ))
        })?;
        for (what, got, want) in [
            ("A", pk.a_query.len(), pk.n_vars),
            ("B1", pk.b_g1_query.len(), pk.n_vars),
            ("B2", pk.b_g2_query.len(), pk.n_vars),
            ("C", pk.l_query.len(), n_priv),
            ("H", pk.h_query.len(), pk.h_basis.bases(pk.domain_size)),
        ] {
            if got != want {
                return Err(bad(format!(
                    "{what} query has {got} bases, expected {want}"
                )));
            }
        }
        if pk.n_vars > super::msm::MAX_POINTS || pk.domain_size + n_priv >= 1 << 31 {
            return Err(bad(
                "more than 2^29 witness entries or 2^31 points do not fit the kernels' u32 indices",
            ));
        }
        let stream = gpu.stream().clone();
        let stages = StagesResident::new(&stream, &pk)?;
        let g1 = upload_g1(
            &stream,
            &[&pk.a_query, &pk.b_g1_query, &pk.h_query, &pk.l_query],
        )?;
        let b_g2 = G2Bases::new(&pk.b_g2_query);
        let b_g2_gpu = gpu
            .msm
            .has_g2()
            .then(|| upload_g2(&stream, &pk.b_g2_query))
            .transpose()?;
        for q in [
            &mut pk.a_query,
            &mut pk.b_g1_query,
            &mut pk.l_query,
            &mut pk.h_query,
        ] {
            *q = Vec::new();
        }
        let b_g2_host = std::mem::take(&mut pk.b_g2_query);
        pk.coeffs = snarkrs_formats::CoefficientsOf {
            row_ptr: Default::default(),
            signal: Default::default(),
            value_id: Default::default(),
            values: Vec::new(),
        };
        Ok(Self {
            pk,
            stages,
            g1,
            b_g2,
            b_g2_host,
            g2_share: G2Share::new(
                initial_g2_share(b_g2_gpu.is_some()).into(),
                std::env::var_os("G16_BLS_CUDA_G2_SHARE").is_some(),
            ),
            grouping: AtomicU8::new(0),
            work,
            b_g2_gpu,
            _trim: PoolTrim(stream),
            gpu,
        })
    }

    fn constant(&self) -> bool {
        self.work == Work::Constant
    }

    /// The GPU's share of stage 6, permille of the B query from the top: `Some` pins it
    /// (0 is all CPU, 1000 all GPU), `None` lets the proofs steer it again. Ignored when the
    /// unit has no G2.
    pub fn pin_g2_share(&self, permille: Option<u32>) {
        self.g2_share.pin(permille.map(|p| p.min(1000).into()));
    }

    /// Whether the witness MSMs group repeated values: `Some` forces it either way, `None`
    /// leaves it to the cost model (and `G16_BLS_CUDA_GROUP`).
    pub fn pin_grouping(&self, grouped: Option<bool>) {
        let v = match grouped {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        self.grouping.store(v, Ordering::Relaxed);
    }

    /// The GPU's current share of stage 6, permille.
    pub fn g2_share(&self) -> u32 {
        self.g2_share.get() as u32
    }

    fn n(&self) -> usize {
        self.stages.domain_size()
    }

    /// Bases of the H query: the domain, or one fewer on a gnark key.
    fn h_len(&self) -> usize {
        self.pk.h_basis.bases(self.n())
    }

    fn stream(&self) -> &Arc<CudaStream> {
        self.gpu.stream()
    }

    /// The witness packed, classified and grouped on the host, and uploaded: Montgomery
    /// too when `mont`. Under constant work only packed: nothing is classified or grouped,
    /// and the classes are empty.
    fn witness_in(&self, witness: &[Fr], mont: bool) -> Result<WitnessIn, ProveError> {
        let n_pub = self.pk.n_public;
        const CHUNK: usize = 1 << 12;
        let mut std_host = vec![PackedScalar::default(); witness.len()];
        let mut mont_host = if mont {
            vec![PackedFr::default(); witness.len()]
        } else {
            Vec::new()
        };
        if self.constant() {
            std_host
                .par_chunks_mut(CHUNK)
                .zip(witness.par_chunks(CHUNK))
                .for_each(|(d, w)| PackedScalar::pack_into(w, d));
            if mont {
                mont_host
                    .par_chunks_mut(CHUNK)
                    .zip(witness.par_chunks(CHUNK))
                    .for_each(|(d, w)| PackedFr::pack_into(w, d));
            }
            let classes = (Classes::default(), Vec::new(), Vec::new(), Ok(None));
            return self.upload_witness(classes, &mut std_host, &mut mont_host, mont);
        }
        // Per chunk: (general, ones, widest, widest private) after packing it.
        let parts: Vec<(Vec<u32>, Vec<u32>, u32, u32)> = witness
            .par_chunks(CHUNK)
            .zip(std_host.par_chunks_mut(CHUNK))
            .enumerate()
            .map(|(ci, (w, s))| {
                let (mut g, mut o) = (Vec::new(), Vec::new());
                let (mut bits, mut bits_priv) = (0, 0);
                for (j, (x, d)) in w.iter().zip(s.iter_mut()).enumerate() {
                    let i = ci * CHUNK + j;
                    *d = PackedScalar::from_fr(x);
                    if x.is_zero() {
                        continue;
                    }
                    if x.is_one() {
                        o.push(i as u32);
                        continue;
                    }
                    g.push(i as u32);
                    let b = x.into_bigint().num_bits();
                    bits = bits.max(b);
                    if i > n_pub {
                        bits_priv = bits_priv.max(b);
                    }
                }
                (g, o, bits, bits_priv)
            })
            .collect();
        if mont {
            mont_host
                .par_chunks_mut(CHUNK)
                .zip(witness.par_chunks(CHUNK))
                .for_each(|(d, s)| PackedFr::pack_into(s, d));
        }
        let mut c = Classes::default();
        let (mut general, mut ones) = (Vec::new(), Vec::new());
        for (mut g, mut o, bits, bits_priv) in parts {
            c.general_public += g.iter().filter(|&&i| i as usize <= n_pub).count();
            c.ones_public += o.iter().filter(|&&i| i as usize <= n_pub).count();
            general.extend_from_slice(&g);
            ones.extend_from_slice(&o);
            g.fill(0);
            o.fill(0);
            c.bits = c.bits.max(bits);
            c.bits_private = c.bits_private.max(bits_priv);
        }
        c.general = general.len();
        c.ones = ones.len();
        let grouping = self.grouping(&c, &general, &std_host);
        self.upload_witness(
            (c, general, ones, grouping),
            &mut std_host,
            &mut mont_host,
            mont,
        )
    }

    /// The tail of [`Self::witness_in`]: its classes and grouping and the packed witness
    /// onto the device. The packed witness is zeroed here, success or not; what the device
    /// has is scrubbed with the proof, or here when an upload or the grouping fails, with
    /// the index lists and the grouped values.
    fn upload_witness(
        &self,
        (c, mut general, mut ones, grouping): (
            Classes,
            Vec<u32>,
            Vec<u32>,
            Result<Option<Grouping>, ProveError>,
        ),
        std_host: &mut [PackedScalar],
        mont_host: &mut [PackedFr],
        mont: bool,
    ) -> Result<WitnessIn, ProveError> {
        let s = self.stream();
        let (mut kept, mut mont_dev, mut std_dev) = (None, None, None);
        let (mut general_dev, mut ones_dev) = (None, None);
        let up = (|| -> Result<(), ProveError> {
            kept = grouping?;
            if mont {
                mont_dev = Some(upload(s, as_words(mont_host))?);
            }
            std_dev = Some(upload(s, as_words(std_host))?);
            general_dev = Some(upload(s, &general)?);
            ones_dev = Some(upload(s, &ones)?);
            Ok(())
        })();
        std_host.fill(PackedScalar::default());
        mont_host.fill(PackedFr::default());
        match (up, std_dev, general_dev, ones_dev) {
            (Ok(()), Some(std_dev), Some(general_dev), Some(ones_dev)) => Ok(WitnessIn {
                mont: mont_dev,
                std_dev,
                general_dev,
                ones_dev,
                c,
                general,
                ones,
                grouping: kept,
            }),
            (up, mut std_dev, mut general_dev, mut ones_dev) => {
                let mut bufs: Vec<&mut CudaSlice<u32>> = mont_dev.iter_mut().collect();
                bufs.extend(std_dev.as_mut());
                bufs.extend(general_dev.as_mut());
                bufs.extend(ones_dev.as_mut());
                if let Some(g) = kept.as_mut() {
                    g.members.fill(0);
                    g.values.fill(PackedScalar::default());
                    bufs.extend([&mut g.members_dev, &mut g.values_dev]);
                }
                wipe(s, bufs);
                general.fill(0);
                ones.fill(0);
                Err(up
                    .err()
                    .unwrap_or_else(|| bad("witness upload lost a buffer")))
            }
        }
    }

    /// The general entries grouped by value, a group cut after [`GROUP_CAP`] members, when
    /// the witness repeats enough values that summing each value's bases first is cheaper
    /// (`G16_BLS_CUDA_GROUP=0|1` forces either).
    fn grouping(
        &self,
        c: &Classes,
        general: &[u32],
        ws: &[PackedScalar],
    ) -> Result<Option<Grouping>, ProveError> {
        let forced = match self.grouping.load(Ordering::Relaxed) {
            1 => Some("0".to_string()),
            2 => Some("1".to_string()),
            _ => self.gpu.group.clone(),
        };
        if c.general == 0 || forced.as_deref() == Some("0") {
            return Ok(None);
        }
        let mut sorted = general.to_vec();
        // By value, most significant limb first; the order inside a group does not matter.
        sorted.par_sort_unstable_by(|&x, &y| {
            ws[x as usize]
                .v
                .iter()
                .rev()
                .cmp(ws[y as usize].v.iter().rev())
        });
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let mut k = 0;
        while k < sorted.len() {
            let v = &ws[sorted[k] as usize].v;
            let mut e = k + 1;
            while e < sorted.len() && e - k < GROUP_CAP && ws[sorted[e] as usize].v == *v {
                e += 1;
            }
            runs.push((k as u32, e as u32));
            k = e;
        }
        // A plain witness plan costs `windows * m` mixed additions an accumulation; a
        // grouped one `windows * groups * 1.5` plus the `m` of the pre-sum.
        let groups = runs.len();
        let windows = (c.bits as usize + 1).div_ceil(13);
        let pays = 3 * windows * groups + 2 * c.general < 2 * windows * c.general;
        if !(pays || forced.as_deref() == Some("1")) {
            sorted.fill(0);
            return Ok(None);
        }
        // Longest first, so a warp's threads walk chains of one length.
        runs.sort_by_key(|&(a, b)| std::cmp::Reverse(b - a));
        let mut members = Vec::with_capacity(c.general);
        let mut start = Vec::with_capacity(groups + 1);
        let mut values = Vec::with_capacity(groups);
        for &(a, b) in &runs {
            start.push(members.len() as u32);
            values.push(ws[sorted[a as usize] as usize]);
            members.extend_from_slice(&sorted[a as usize..b as usize]);
        }
        start.push(members.len() as u32);
        sorted.fill(0);
        let s = self.stream();
        let (mut members_dev, mut start_dev) = (None, None);
        let up = (|| {
            members_dev = Some(upload(s, &members)?);
            start_dev = Some(upload(s, &start)?);
            upload(s, as_words(&values))
        })();
        match (up, members_dev, start_dev) {
            (Ok(values_dev), Some(members_dev), Some(start_dev)) => Ok(Some(Grouping {
                groups,
                members_dev,
                start_dev,
                values_dev,
                members,
                start,
                values,
            })),
            (up, mut members_dev, _) => {
                wipe(s, members_dev.as_mut());
                members.fill(0);
                values.fill(PackedScalar::default());
                Err(up
                    .err()
                    .unwrap_or_else(|| bad("grouping upload lost a buffer")))
            }
        }
    }

    /// Plans the witness MSMs of one proof: A, B-in-G1, L and the GPU's share of B-in-G2
    /// (entries at or above the split).
    fn witness_job(&self, w: &WitnessIn) -> Result<WitnessJob, ProveError> {
        let nv = self.pk.n_vars;
        let c = &w.c;
        let gpu_g2 = self.b_g2_gpu.is_some();
        let share = if gpu_g2 {
            self.g2_share.get() as usize
        } else {
            0
        };
        let split = nv - nv * share / 1000;
        let gen_g2 = w.general.partition_point(|&i| (i as usize) < split);
        let ones_g2 = w.ones.partition_point(|&i| (i as usize) < split);
        let s = self.stream();
        let mode = match &w.grouping {
            _ if self.constant() => {
                let n_priv = nv - self.pk.n_public - 1;
                let take = |n: usize, set: (Group, usize)| -> Result<_, ProveError> {
                    if n == 0 {
                        return Ok(None);
                    }
                    let p = Plan::constant_with(self.gpu.tuning, n);
                    Ok(Some((p, PlanScratch::new(s, &p, &[set])?)))
                };
                Mode::Constant {
                    ab: take(nv, (Group::G1, 2))?,
                    l: take(n_priv, (Group::G1, 1))?,
                    g2: match gpu_g2 {
                        true => take(nv - split, (Group::G2, 1))?,
                        false => None,
                    },
                }
            }
            _ if c.general == 0 => Mode::None,
            Some(g) => {
                let plan = Plan::with(self.gpu.tuning, g.groups, 0, c.bits);
                let mut sets = vec![(Group::G1, 3)];
                if gpu_g2 && gen_g2 < c.general {
                    sets.push((Group::G2, 1));
                }
                let ps = PlanScratch::new(s, &plan, &sets)?;
                let agg = alloc(s, 3 * g.groups * Group::G1.xyzz() / 4)?;
                let agg_g2 = (sets.len() == 2)
                    .then(|| alloc(s, g.groups * Group::G2.xyzz() / 4))
                    .transpose()?;
                Mode::Grouped {
                    plan,
                    ps,
                    agg,
                    agg_g2,
                }
            }
            None => {
                let take = |n: usize, bits: u32, set: (Group, usize)| -> Result<_, ProveError> {
                    if n == 0 {
                        return Ok(None);
                    }
                    let p = Plan::with(self.gpu.tuning, 0, n, bits);
                    Ok(Some((p, PlanScratch::new(s, &p, &[set])?)))
                };
                Mode::Plain {
                    ab: take(c.general, c.bits, (Group::G1, 2))?,
                    l: take(c.general - c.general_public, c.bits_private, (Group::G1, 1))?,
                    g2: match gpu_g2 {
                        true => take(c.general - gen_g2, c.bits, (Group::G2, 1))?,
                        false => None,
                    },
                }
            }
        };
        if std::env::var_os("G16_BLS_CUDA_PROFILE").is_some() {
            eprintln!(
                "[bls-cuda] witness {c:?} split {split}: {}",
                mode.describe()
            );
        }
        let og = |n: usize| alloc(s, ones_groups(n) * Group::G1.xyzz() / 4);
        Ok(WitnessJob {
            split,
            gen_g2,
            ones_g2,
            mode,
            ones_partials: [og(nv)?, og(nv)?, og(nv)?],
            ones_g2_partials: alloc(s, ones_groups(nv) * Group::G2.xyzz() / 4)?,
        })
    }

    /// Offsets of A, B-in-G1, H, and L (less its witness offset) in the G1 buffer.
    fn g1_offsets(&self) -> [u32; 4] {
        let (nv, n) = (self.pk.n_vars as u32, self.h_len() as u32);
        let n_pub = self.pk.n_public as u32;
        [0, nv, 2 * nv, (2 * nv + n).wrapping_sub(n_pub + 1)]
    }

    /// Launches the witness MSMs and their ones sums.
    fn launch_witness(&self, w: &WitnessIn, job: &WitnessJob) -> Result<(), ProveError> {
        let g = &self.gpu;
        let s = self.stream();
        let d = |b: &CudaSlice<u32>| dptr(s, b);
        let c = &w.c;
        let n_pub = self.pk.n_public as u32;
        let nv = self.pk.n_vars as u32;
        let [off_a, off_b1, _, off_l] = self.g1_offsets();
        let g1 = d(&self.g1);
        let b2 = self
            .b_g2_gpu
            .as_ref()
            .map(|buf| Bases::affine(d(buf), 0, Group::G2));
        let one = |bases| AccSet {
            bases,
            n: 1,
            stride: 0,
        };
        let (general, ones) = (d(&w.general_dev), d(&w.ones_dev));
        let words = |base: u64, k: usize| base + 4 * k as u64;
        match &job.mode {
            Mode::None => {}
            Mode::Constant { ab, l: lp, g2 } => {
                // Dense: point p is witness entry `off + p`, its base the query's.
                let points = |off: usize| Points {
                    scalars: d(&w.std_dev),
                    scalar_off: off as u32,
                    // A dense plan reads no index; any valid address will do.
                    idx: general,
                    idx_add: 0,
                };
                if let Some((plan, ps)) = ab {
                    let set = AccSet {
                        bases: Bases::affine(g1, off_a, Group::G1),
                        n: 2,
                        stride: off_b1 - off_a,
                    };
                    launch_plan(&g.msm, s, plan, points(0), &[set], ps)?;
                }
                if let Some((plan, ps)) = lp {
                    let first = n_pub + 1;
                    let set = one(Bases::affine(g1, off_l.wrapping_add(first), Group::G1));
                    launch_plan(&g.msm, s, plan, points(first as usize), &[set], ps)?;
                }
                if let (Some((plan, ps)), Some(b2)) = (g2, b2) {
                    let set = one(Bases::affine(b2.buf, job.split as u32, Group::G2));
                    launch_plan(&g.msm, s, plan, points(job.split), &[set], ps)?;
                }
            }
            Mode::Plain { ab, l: lp, g2 } => {
                let points = |k: usize| Points {
                    scalars: d(&w.std_dev),
                    scalar_off: 0,
                    idx: words(general, k),
                    idx_add: 0,
                };
                if let Some((plan, ps)) = ab {
                    let set = AccSet {
                        bases: Bases::affine(g1, off_a, Group::G1),
                        n: 2,
                        stride: off_b1 - off_a,
                    };
                    launch_plan(&g.msm, s, plan, points(0), &[set], ps)?;
                }
                if let Some((plan, ps)) = lp {
                    let set = one(Bases::affine(g1, off_l, Group::G1));
                    launch_plan(&g.msm, s, plan, points(c.general_public), &[set], ps)?;
                }
                if let (Some((plan, ps)), Some(b2)) = (g2, b2) {
                    launch_plan(&g.msm, s, plan, points(job.gen_g2), &[one(b2)], ps)?;
                }
            }
            Mode::Grouped {
                plan,
                ps,
                agg,
                agg_g2,
            } => {
                let gr = w.grouping.as_ref().expect("a grouped plan has a grouping");
                let groups = Groups {
                    members: d(&gr.members_dev),
                    start: d(&gr.start_dev),
                    groups: gr.groups,
                };
                let sets = [(0, nv, off_a), (0, nv, off_b1), (n_pub + 1, nv, off_l)];
                launch_presum(&g.msm, s, groups, &sets, Group::G1, g1, d(agg))?;
                let x = |buf, group| Bases {
                    buf,
                    off: 0,
                    group,
                    xyzz: true,
                };
                let mut acc = vec![AccSet {
                    bases: x(d(agg), Group::G1),
                    n: 3,
                    stride: gr.groups as u32,
                }];
                if let (Some(out), Some(b2)) = (agg_g2, b2) {
                    let set = [(job.split as u32, nv, 0)];
                    launch_presum(&g.msm, s, groups, &set, Group::G2, b2.buf, d(out))?;
                    acc.push(one(x(d(out), Group::G2)));
                }
                let points = Points {
                    scalars: d(&gr.values_dev),
                    scalar_off: 0,
                    idx: general,
                    idx_add: 0,
                };
                launch_plan(&g.msm, s, plan, points, &acc, ps)?;
            }
        }
        let (n, n_l) = (c.ones, c.ones - c.ones_public);
        let gb = |off| Bases::affine(g1, off, Group::G1);
        let op = &job.ones_partials;
        launch_ones(&g.msm, s, Group::G1, ones, n, gb(off_a), d(&op[0]))?;
        launch_ones(&g.msm, s, Group::G1, ones, n, gb(off_b1), d(&op[1]))?;
        let l1 = words(ones, c.ones_public);
        launch_ones(&g.msm, s, Group::G1, l1, n_l, gb(off_l), d(&op[2]))?;
        if let Some(b2) = b2 {
            let n = c.ones - job.ones_g2;
            let from = words(ones, job.ones_g2);
            launch_ones(&g.msm, s, Group::G2, from, n, b2, d(&job.ones_g2_partials))?;
        }
        Ok(())
    }

    /// A, B-in-G1, L and the GPU's share of B-in-G2, once the launches have run.
    fn witness_results(
        &self,
        w: &WitnessIn,
        job: &WitnessJob,
    ) -> Result<(G1Projective, G1Projective, G1Projective, G2Projective), ProveError> {
        let s = self.stream();
        let c = &w.c;
        let ones_g1 = |buf: &CudaSlice<u32>, n: usize| -> Result<Xyzz<_>, ProveError> {
            if n == 0 {
                return Ok(Xyzz::ZERO);
            }
            let pts = read_points::<g1::Config>(s, buf, ones_groups(n), "ones partials")?;
            Ok(combine_ones::<g1::Config>(&pts))
        };
        let op = &job.ones_partials;
        let mut a = ones_g1(&op[0], c.ones)?;
        let mut b = ones_g1(&op[1], c.ones)?;
        let mut l = ones_g1(&op[2], c.ones - c.ones_public)?;
        let n2 = c.ones - job.ones_g2;
        let mut b2 = match (&self.b_g2_gpu, n2) {
            (Some(_), n) if n > 0 => {
                let pts = read_points::<g2::Config>(
                    s,
                    &job.ones_g2_partials,
                    ones_groups(n),
                    "G2 ones partials",
                )?;
                combine_ones::<g2::Config>(&pts)
            }
            _ => Xyzz::ZERO,
        };
        match &job.mode {
            Mode::None => {}
            Mode::Plain { ab, l: lp, g2 } | Mode::Constant { ab, l: lp, g2 } => {
                if let Some((plan, ps)) = ab {
                    let pts = read_partials::<g1::Config>(s, plan, ps, 0)?;
                    a.add_assign(&combine::<g1::Config>(plan, &pts, 0));
                    b.add_assign(&combine::<g1::Config>(plan, &pts, 1));
                }
                if let Some((plan, ps)) = lp {
                    let pts = read_partials::<g1::Config>(s, plan, ps, 0)?;
                    l.add_assign(&combine::<g1::Config>(plan, &pts, 0));
                }
                if let Some((plan, ps)) = g2 {
                    let pts = read_partials::<g2::Config>(s, plan, ps, 0)?;
                    b2.add_assign(&combine::<g2::Config>(plan, &pts, 0));
                }
            }
            Mode::Grouped {
                plan, ps, agg_g2, ..
            } => {
                let pts = read_partials::<g1::Config>(s, plan, ps, 0)?;
                a.add_assign(&combine::<g1::Config>(plan, &pts, 0));
                b.add_assign(&combine::<g1::Config>(plan, &pts, 1));
                l.add_assign(&combine::<g1::Config>(plan, &pts, 2));
                if agg_g2.is_some() {
                    let pts = read_partials::<g2::Config>(s, plan, ps, 1)?;
                    b2.add_assign(&combine::<g2::Config>(plan, &pts, 0));
                }
            }
        }
        Ok((
            projective(&a),
            projective(&b),
            projective(&l),
            projective_g2(&b2),
        ))
    }

    /// The H plan, dense over the H query, and its scratch.
    fn h_plan(&self) -> Result<(Plan, PlanScratch), ProveError> {
        let plan = match self.work {
            Work::Constant => Plan::constant_with(self.gpu.tuning, self.h_len()),
            Work::Variable => Plan::with(self.gpu.tuning, self.h_len(), 0, 255),
        };
        if std::env::var_os("G16_BLS_CUDA_PROFILE").is_some() {
            eprintln!("[bls-cuda] h {plan:?}");
        }
        let ps = PlanScratch::new(self.stream(), &plan, &[(Group::G1, 1)])?;
        Ok((plan, ps))
    }

    fn launch_h(
        &self,
        h_std: &CudaSlice<u32>,
        (plan, ps): &(Plan, PlanScratch),
    ) -> Result<(), ProveError> {
        let s = self.stream();
        let points = Points {
            scalars: dptr(s, h_std),
            scalar_off: 0,
            // A dense plan reads no index; any valid address will do.
            idx: dptr(s, h_std),
            idx_add: 0,
        };
        let set = AccSet {
            bases: Bases::affine(dptr(s, &self.g1), self.g1_offsets()[2], Group::G1),
            n: 1,
            stride: 0,
        };
        launch_plan(&self.gpu.msm, s, plan, points, &[set], ps)
    }

    /// Stages 5 to 9 after `ahead` (the stages, or nothing), with the CPU's share of
    /// B-in-G2 beside them: `(A, B1, L, H, B2)`. The GPU side is re-run once when a
    /// readback fails its checks.
    fn run_msms(
        &self,
        witness: &[Fr],
        w: &WitnessIn,
        h_std: &CudaSlice<u32>,
        ahead: &dyn Fn() -> Result<(), ProveError>,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        let job = self.witness_job(w)?;
        let h = self.h_plan()?;
        let r = self.beside_g2(witness, w, &job, || {
            with_retry(|| {
                ahead()?;
                self.launch_witness(w, &job)?;
                self.launch_h(h_std, &h)?;
                let (a, b1, l, b2) = self.witness_results(w, &job)?;
                if self.stages.rows_only() {
                    self.check_last_coefficient(h_std)?;
                }
                let hp = read_partials::<g1::Config>(self.stream(), &h.0, &h.1, 0)?;
                let hg = projective(&combine::<g1::Config>(&h.0, &hp, 0));
                Ok((a, b1, l, hg, b2))
            })
        });
        let ((a_g1, b_g1, l_g1, h_g1, b2_gpu), b2_cpu) = r?;
        Ok(MsmOutputsOf {
            a_g1,
            b_g2: b2_cpu + b2_gpu,
            b_g1,
            l_g1,
            h_g1,
        })
    }

    /// A gnark key's H coefficient `n - 1`, which no base takes, is zero. `bitrev(n - 1) =
    /// n - 1`, and `A*B - C` vanishes on the domain with degree at most `2n - 2`, so its
    /// quotient by `t` has degree at most `n - 2` for any rows, C being A*B on them: a
    /// nonzero here is the arithmetic gone wrong, so it is a device fault and retried.
    fn check_last_coefficient(&self, h_std: &CudaSlice<u32>) -> Result<(), ProveError> {
        let n = self.n();
        let s = self.stream();
        let last = s
            .clone_dtoh(&h_std.slice((n - 1) * 8..n * 8))
            .map_err(|e| drv("download H coefficient n - 1", e))?;
        s.synchronize()
            .map_err(|e| drv("synchronize H coefficient n - 1", e))?;
        if last.iter().any(|&w| w != 0) {
            return Err(ProveError::Device {
                backend: NAME,
                reason: format!(
                    "H has a nonzero coefficient {}, so the quotient by the vanishing \
                     polynomial is not exact",
                    n - 1
                ),
            });
        }
        Ok(())
    }

    /// Moves the CPU's share of stage 6 towards where the two sides finish together. The
    /// GPU's side barely depends on its share (a T4 adds about 10 ms for all of G2 to the
    /// 120 of the rest), so the step is on the CPU's share alone: scaled by the square root of
    /// the time ratio, at most halved or doubled and at most 50 permille a proof, with a
    /// 10 permille probe when the CPU has none. Metal's additive step (300 permille times the
    /// relative gap) swung a g4dn's four vCPUs between nothing and 300 ms of G2. A pinned
    /// share stays put, and so does any share under constant work.
    fn steer(&self, gpu: f64, cpu: f64) {
        if self.b_g2_gpu.is_none() || !self.g2_share.steers(self.work) {
            return;
        }
        let next = g2_step(self.g2_share.get() as u32, gpu, cpu);
        self.g2_share.set(next.into());
    }

    /// The CPU's share of stage 6 (entries below the split), and `gpu` on this thread
    /// meanwhile, which must include the GPU's share; then the split is steered.
    fn beside_g2<T>(
        &self,
        witness: &[Fr],
        w: &WitnessIn,
        job: &WitnessJob,
        gpu: impl FnOnce() -> Result<T, ProveError>,
    ) -> Result<(T, G2Projective), ProveError> {
        let split = job.split;
        let start = Instant::now();
        let (r, g2, gpu_t, cpu_t) = std::thread::scope(|sc| {
            let g2 = sc.spawn(|| {
                let p = match (&job.mode, &w.grouping, split) {
                    (_, _, 0) => G2Projective::zero(),
                    (Mode::Constant { .. }, _, _) => {
                        msm_view_with(self.b_g2.view(0..split), &witness[..split], Work::Constant)
                    }
                    (Mode::Grouped { .. }, Some(g), _) => self.cpu_g2_grouped(w, g, job),
                    _ => msm_view(self.b_g2.view(0..split), &witness[..split]),
                };
                (p, start.elapsed())
            });
            let r = gpu();
            let gpu_t = start.elapsed();
            let (g2, g2_t) = g2.join().map_err(|_| bad("the B-in-G2 MSM panicked"))?;
            // `G16_BLS_CUDA_PROFILE=1`: which of the two the proof waited on.
            if std::env::var_os("G16_BLS_CUDA_PROFILE").is_some() {
                eprintln!(
                    "[bls-cuda] gpu side {:.2} ms, cpu B-in-G2 {:.2} ms over {split} of {} bases",
                    gpu_t.as_secs_f64() * 1e3,
                    g2_t.as_secs_f64() * 1e3,
                    witness.len()
                );
            }
            Ok::<_, ProveError>((r, g2, gpu_t.as_secs_f64(), g2_t.as_secs_f64()))
        })?;
        let r = r?;
        self.steer(gpu_t, cpu_t);
        Ok((r, g2))
    }

    /// The CPU's share of B-in-G2 over the grouped witness: each value's bases below the
    /// split summed (raw XYZZ mixed additions), the sums normalised in one batch, one GLV
    /// Pippenger over the distinct values, and the ones below the split added.
    fn cpu_g2_grouped(&self, w: &WitnessIn, g: &Grouping, job: &WitnessJob) -> G2Projective {
        let split = job.split as u32;
        let bases = &self.b_g2_host;
        let sum = |ms: &[u32]| {
            let mut acc = Xyzz::<RawFq2>::ZERO;
            for &m in ms.iter().filter(|&&m| m < split) {
                let p = &bases[m as usize];
                if !p.infinity {
                    let [x, y] = g2::Config::raw_xy(p);
                    acc.madd(x, y);
                }
            }
            g2::Config::projective(&acc)
        };
        // Only the groups with a member below the split: the rest sum to the identity, and
        // carrying them into the Pippenger made a small CPU share cost as much as a large one
        // (9,577 of js_16x16_d32's 140,824 bases took 187 ms on a g4dn.xlarge).
        let (sums, scalars): (Vec<G2Projective>, Vec<Fr>) = (0..g.groups)
            .into_par_iter()
            .filter_map(|k| {
                let ms = &g.members[g.start[k] as usize..g.start[k + 1] as usize];
                ms.iter().any(|&m| m < split).then(|| {
                    let v = g.values[k].to_fr().expect("a canonical witness value");
                    (sum(ms), v)
                })
            })
            .unzip();
        let affine = G2Projective::normalize_batch(&sums);
        msm_affine(&affine, &scalars) + sum(&w.ones[..job.ones_g2])
    }

    /// Stages 0 to 4 into fresh `(vectors, h_std)`.
    fn alloc_stage_out(&self) -> Result<(CudaSlice<u32>, CudaSlice<u32>), ProveError> {
        let n = self.n();
        Ok((
            alloc(self.stream(), 3 * n * 8)?,
            alloc(self.stream(), n * 8)?,
        ))
    }
}

/// `f`, run again while it fails with a device error, up to [`ATTEMPTS`] in all. A driver
/// fault that poisons the context fails the second attempt at its first call; a readback
/// that failed its checks gets a clean re-run.
fn with_retry<T>(mut f: impl FnMut() -> Result<T, ProveError>) -> Result<T, ProveError> {
    let mut last = None;
    for _ in 0..ATTEMPTS {
        match f() {
            Err(e @ ProveError::Device { .. }) => last = Some(e),
            other => return other,
        }
    }
    Err(last.expect("at least one attempt"))
}

/// The witness MSMs of one proof, planned; see [`BlsCudaCircuit::witness_job`].
struct WitnessJob {
    /// B-in-G2 entries below it go to the CPU.
    split: usize,
    /// Where the GPU's share of B-in-G2 starts in the general and the ones list.
    gen_g2: usize,
    ones_g2: usize,
    mode: Mode,
    /// The three ones sums' partials: A, B-in-G1, L.
    ones_partials: [CudaSlice<u32>; 3],
    /// The G2 ones sum's partials.
    ones_g2_partials: CudaSlice<u32>,
}

#[allow(clippy::large_enum_variant)]
enum Mode {
    /// No general entry: the ones sums are all there is.
    None,
    /// Constant work: A and B1 over one dense plan of every witness entry, L over the
    /// private ones, the GPU's B2 share over its own; no ones sums.
    Constant {
        ab: Option<(Plan, PlanScratch)>,
        l: Option<(Plan, PlanScratch)>,
        g2: Option<(Plan, PlanScratch)>,
    },
    /// A and B1 over one plan of the general entries, L over its private suffix, the GPU's
    /// B2 share over its own suffix.
    Plain {
        ab: Option<(Plan, PlanScratch)>,
        l: Option<(Plan, PlanScratch)>,
        g2: Option<(Plan, PlanScratch)>,
    },
    /// One plan over the distinct values, with each MSM's bases pre-summed per value:
    /// accumulations A, B1, L and (when the GPU has a share) B2.
    Grouped {
        plan: Plan,
        ps: PlanScratch,
        /// The pre-sums for A, B1 and L, `groups` each, back to back.
        agg: CudaSlice<u32>,
        agg_g2: Option<CudaSlice<u32>>,
    },
}

impl Mode {
    fn describe(&self) -> String {
        match self {
            Mode::None => "no general entries".into(),
            Mode::Constant { ab, l, g2 } => format!(
                "constant ab {:?} l {:?} g2 {:?}",
                ab.as_ref().map(|p| p.0),
                l.as_ref().map(|p| p.0),
                g2.as_ref().map(|p| p.0)
            ),
            Mode::Plain { ab, l, g2 } => format!(
                "plain ab {:?} l {:?} g2 {:?}",
                ab.as_ref().map(|p| p.0),
                l.as_ref().map(|p| p.0),
                g2.as_ref().map(|p| p.0)
            ),
            Mode::Grouped { plan, .. } => format!("grouped {plan:?}"),
        }
    }
}

/// [`BlsCudaCircuit::steer`]'s law over the GPU's share `s`, permille: the CPU's `1000 - s`
/// scaled by the square root of the time ratio, at most halved or doubled and at most
/// [`STEP`] a proof, or [`PROBE`] when it is under one.
fn g2_step(s: u32, gpu: f64, cpu: f64) -> u32 {
    let c = 1000.0 - s as f64;
    let next = if c < 1.0 {
        PROBE
    } else {
        (c * (gpu / cpu.max(1e-9)).sqrt().clamp(0.5, 2.0)).clamp(c - STEP, c + STEP)
    };
    let next = next.clamp(0.0, 1000.0);
    (1000.0 - next).round() as u32
}

/// The CPU's share of stage 6 the steering tries when it has none, permille.
const PROBE: f64 = 10.0;
/// The most the steering moves the CPU's share of stage 6 in one proof, permille.
const STEP: f64 = 50.0;

/// Most members a group gets: a value repeated more often is split over several groups,
/// so no pre-sum thread walks a long chain.
const GROUP_CAP: usize = 32;

/// What [`HPolyOf::Device`] carries out of [`PreparedCircuit::compute_h`]: H in standard
/// form on the device.
pub struct HHandle {
    h_std: CudaSlice<u32>,
    stream: Arc<CudaStream>,
    len: usize,
}

impl HHandle {
    /// H copied down, `None` if any word is not a canonical residue or the copy failed.
    pub fn to_host(&self) -> Option<Vec<Fr>> {
        let words = self
            .stream
            .clone_dtoh(&self.h_std.slice(..self.len * 8))
            .ok()?;
        self.stream.synchronize().ok()?;
        let s: Vec<PackedScalar> = crate::from_words(&words)?;
        s.iter().map(PackedScalar::to_fr).collect()
    }
}

impl Drop for HHandle {
    /// H is the witness's image; the memory goes back to a pool that hands it out again
    /// unzeroed. Best effort, as in [`WitnessIn::scrub`].
    fn drop(&mut self) {
        let _ = self.stream.memset_zeros(&mut self.h_std);
        let _ = self.stream.synchronize();
    }
}

impl PreparedCircuit<Bls12_381> for BlsCudaCircuit {
    fn backend_name(&self) -> &'static str {
        NAME
    }
    fn n_vars(&self) -> usize {
        self.pk.n_vars
    }
    fn n_public(&self) -> usize {
        self.pk.n_public
    }
    fn domain_size(&self) -> usize {
        self.n()
    }
    fn key(&self) -> &ProvingKeyOf<Bls12_381> {
        &self.pk
    }

    fn compute_h(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<HPolyOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;
        let start = Instant::now();
        let mut packed = PackedFr::pack_slice(witness);
        let wit = upload(self.stream(), as_words(&packed));
        packed.fill(PackedFr::default());
        let mut wit = wit?;
        t.gather_us += start.elapsed().as_micros() as u64;
        let start = Instant::now();
        let s = self.stream();
        let (mut vectors, h_std) = match self.alloc_stage_out() {
            Ok(v) => v,
            Err(e) => {
                let _ = s.memset_zeros(&mut wit).and_then(|()| s.synchronize());
                return Err(e);
            }
        };
        let ran = self
            .stages
            .launch(&self.gpu.stages, s, &wit, &vectors, &h_std, self.constant())
            .and_then(|()| {
                s.synchronize()
                    .map_err(|e| drv("synchronize stages 0 to 4", e))
            });
        // The witness and its three domain images; H goes with its handle.
        let _ = s
            .memset_zeros(&mut wit)
            .and_then(|()| s.memset_zeros(&mut vectors))
            .and_then(|()| s.synchronize());
        if let Err(e) = ran {
            let mut h_std = h_std;
            let _ = s.memset_zeros(&mut h_std).and_then(|()| s.synchronize());
            return Err(e);
        }
        t.ntt_us += start.elapsed().as_micros() as u64;
        let n = self.n();
        Ok(HPolyOf::Device {
            tag: NAME,
            len: n,
            data: Arc::new(HHandle {
                h_std,
                stream: self.stream().clone(),
                len: n,
            }),
        })
    }

    fn msms(
        &self,
        witness: &[Fr],
        h: &HPolyOf<Bls12_381>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;
        let n = self.n();
        if h.len() != n {
            return Err(bad(format!(
                "h has {} entries, domain size is {n}",
                h.len()
            )));
        }
        let handle = h.require_handle::<HHandle>(NAME)?;
        let start = Instant::now();
        // A host H is uploaded into a buffer of its own.
        let own = match handle {
            Some(_) => None,
            None => {
                let host = h.to_host().expect("a host vector");
                Some(upload(
                    self.stream(),
                    as_words(&PackedScalar::pack_slice(host)),
                )?)
            }
        };
        let h_std = handle
            .map(|h| &h.h_std)
            .or(own.as_ref())
            .expect("one of the two");
        let mut w = self.witness_in(witness, false)?;
        let r = self.run_msms(witness, &w, h_std, &|| Ok(()));
        let mut own = own;
        w.scrub(self.stream(), &mut own.iter_mut().collect::<Vec<_>>());
        t.msm_us += start.elapsed().as_micros() as u64;
        r
    }

    /// Stages 0 to 9 in one attempt: the stages' launches, then the MSMs' behind them on
    /// the same stream, with no wait between.
    fn h_and_msms(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;
        let start = Instant::now();
        let mut w = self.witness_in(witness, true)?;
        t.gather_us += start.elapsed().as_micros() as u64;
        let start = Instant::now();
        let (mut vectors, mut h_std) = match self.alloc_stage_out() {
            Ok(v) => v,
            Err(e) => {
                w.scrub(self.stream(), &mut []);
                return Err(e);
            }
        };
        let wit = w.mont.as_ref().expect("packed in Montgomery form");
        let r = self.run_msms(witness, &w, &h_std, &|| {
            self.stages.launch(
                &self.gpu.stages,
                self.stream(),
                wit,
                &vectors,
                &h_std,
                self.constant(),
            )
        });
        w.scrub(self.stream(), &mut [&mut vectors, &mut h_std]);
        t.msm_us += start.elapsed().as_micros() as u64;
        r
    }

    /// Stages 1 to 9 from the caller's rows, the only way a gnark key proves; a zkey proves
    /// this way too. The rows cross PCIe in Montgomery form beside the witness, and
    /// `bls_rows_abc` pads them to the domain on the device, so an attempt re-runs from them.
    fn h_and_msms_from_rows(
        &self,
        witness: &[Fr],
        a_rows: &[Fr],
        b_rows: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        let n = self.n();
        if a_rows.len() != b_rows.len() || a_rows.len() > n {
            return Err(bad(format!(
                "A.w has {} rows and B.w has {}; both must be one per constraint, at most the \
                 domain size {n}",
                a_rows.len(),
                b_rows.len()
            )));
        }
        let start = Instant::now();
        let s = self.stream();
        let (ra, rb) = rayon::join(
            || PackedFr::pack_slice(a_rows),
            || PackedFr::pack_slice(b_rows),
        );
        let (ra, rb) = (upload(s, as_words(&ra))?, upload(s, as_words(&rb))?);
        let mut w = self.witness_in(witness, false)?;
        t.gather_us += start.elapsed().as_micros() as u64;
        let start = Instant::now();
        let (mut vectors, mut h_std) = match self.alloc_stage_out() {
            Ok(v) => v,
            Err(e) => {
                w.scrub(self.stream(), &mut []);
                return Err(e);
            }
        };
        let rows = (&ra, &rb, a_rows.len());
        let r = self.run_msms(witness, &w, &h_std, &|| {
            self.stages
                .launch_rows(&self.gpu.stages, self.stream(), rows, &vectors, &h_std)
        });
        w.scrub(self.stream(), &mut [&mut vectors, &mut h_std]);
        t.msm_us += start.elapsed().as_micros() as u64;
        r
    }

    fn h_to_host(&self, h: &HPolyOf<Bls12_381>) -> Option<Vec<Fr>> {
        match h {
            HPolyOf::Host(v) => Some(v.clone()),
            HPolyOf::Device { .. } => h.device_handle::<HHandle>(NAME)?.to_host(),
        }
    }
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn f<T: Send + Sync>() {}
    f::<BlsCudaCircuit>();
    f::<HHandle>();
    let _ = alloc_zeros;
}

#[cfg(test)]
mod g2_steering {
    use super::*;

    /// The permilles a sequence of proofs steered to from all on the GPU, `(gpu, cpu)`
    /// seconds each, recorded from `steer`'s law before it became [`g2_step`] over the
    /// shared `G2Share`: bit for bit, the probe included.
    #[test]
    fn the_g2_law_replays_its_recorded_sequence() {
        let obs = [
            (0.09, 0.058),
            (0.08, 0.06),
            (0.05, 0.11),
            (0.05, 0.12),
            (0.2, 0.03),
            (0.07, 0.07),
            (0.01, 0.3),
            (0.3, 0.01),
            (0.06, 0.061),
            (0.0, 0.0),
            (0.12, 0.05),
            (0.04, 0.09),
        ];
        let recorded = [990, 988, 992, 995, 990, 990, 995, 990, 990, 995, 992, 995];
        let mut s = 1000;
        let shares: Vec<u32> = obs
            .iter()
            .map(|&(gpu, cpu)| {
                s = g2_step(s, gpu, cpu);
                s
            })
            .collect();
        assert_eq!(shares, recorded);
    }
}
