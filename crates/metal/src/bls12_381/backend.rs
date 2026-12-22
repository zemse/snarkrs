//! `Backend<Bls12_381>` and `PreparedCircuit<Bls12_381>` on Metal.
//!
//! # A proof
//!
//! The host packs the witness twice into shared memory (Montgomery for the gather, standard
//! form for the MSMs), sorts its entries into 0, 1 and the rest, and groups the rest by
//! value: a circom witness repeats values (js_16x16_d32: 138,292 general entries, 23,994
//! distinct), so each MSM's bases are pre-summed per value on the device and one Pippenger
//! runs over the distinct values for A, B-in-G1 and L at once. A witness that repeats too
//! little for that to pay takes the plain plans instead. Then one attempt submits, back to
//! back on one queue: stages 0 to 4 (four command buffers), the witness MSMs, the H MSM
//! and the ones sums, the accumulations cut into command buffers of about 10 ms. A proof
//! with at most `ONES_HOST` ones sums them on the host instead, while the device runs. A
//! grouped witness's pre-sums go ahead of H and its plan behind: the host waits on them
//! alone, makes them affine while the device is in H (`msm::normalize_g1`), and the plan's
//! accumulation over them is mixed additions. B in G2 runs meanwhile on the CPU (grouped
//! the same way, then `snarkrs_msm::bls12_381`'s GLV Pippenger), where it is the shorter
//! side on the circuits measured; a share of it goes to the GPU only when one is pinned
//! there or the steering is asked for (see `steer`). A BLS G2 mixed addition is ~2.2x
//! BN254's on this GPU, and G2's 384-byte XYZZ state is the shape that faults the M1 on
//! macOS 13 (`G16_BLS_METAL_G2=cpu` leaves G2 out of the library there). The host then
//! adds a few hundred window partials and runs Horner.
//!
//! [`PreparedCircuit::compute_h`] and [`PreparedCircuit::msms`] are the same kernels in two
//! submissions, so a trace's `msm_h_g1` and `msm_l_g1` are each their own MSM as the CPU
//! backend's are; `h_and_msms` gives the same five points.
//!
//! # Concurrency
//!
//! Per-proof scratch comes from a pool behind a mutex and goes back when the proof (or the
//! [`HPolyOf::Device`] handle carrying it) is dropped; command buffers and encoders live
//! inside one call. Every attempt is re-runnable from the host-written buffers, which no
//! kernel writes, so [`crate::cb::with_retry`] re-runs a killed submission whole.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use objc2::rc::autoreleasepool;
use objc2_metal::MTLBuffer;
use rayon::prelude::*;
use snarkrs_field::bls12_381::point::{BlsCurve, Xyzz};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr, G1Projective, G2Affine, G2Projective};
use snarkrs_field::{BigInteger, CurveGroup, One, PrimeField, Zero};
use snarkrs_formats::ProvingKeyOf;
use snarkrs_gpu_layout::bls12_381::{PackedFr, PackedG1Affine, PackedScalar, FR_MODULUS};
use snarkrs_groth16::g2_split::{permille_from_env, G2Share};
use snarkrs_groth16::{Backend, HPolyOf, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};
use snarkrs_msm::bls12_381::{msm_affine, msm_view, msm_view_with, G2Bases, Work};

use super::msm::{
    combine, combine_ones, encode_ones, encode_plan, encode_presum, normalize_g1, ones_groups,
    projective, projective_g2, upload_g1, upload_g2, AccSet, Bases, Group, Groups, MsmPipes,
    MsmTuning, Plan, PlanScratch, Points, Pool, Submit, Words,
};
use super::stages::{fr_buffer, StagePipes, StagesResident};
use super::{bad, NAME};
use crate::cb::{Queue, Seal};
use crate::mtl::{self, Buffer, Device};

/// Device, queue, seal and every pipeline, compiled once per process.
pub(crate) struct Gpu {
    device: Device,
    queue: Queue,
    seal: Seal,
    stages: StagePipes,
    msm: MsmPipes,
    pool: Pool,
    /// The planner's overrides, read when the backend is built.
    tuning: MsmTuning,
    /// `G16_BLS_METAL_GROUP`, read when the backend is built: `0` never groups the witness,
    /// `1` always does, anything else lets [`BlsMetalCircuit`] weigh it.
    group: Option<String>,
    /// `G16_BLS_METAL_PRESUM=xyzz`, read when the backend is built.
    presum_xyzz: bool,
}

/// The BLS12-381 Metal backend. Construction compiles the kernels (the emitted prelude
/// plus this module's MSL), so build it once and prepare every key on it.
pub struct BlsMetalBackend {
    gpu: Arc<Gpu>,
    work: Work,
}

impl BlsMetalBackend {
    /// The system default device, or an error on a machine without Metal: never a quiet
    /// fall back to the CPU.
    pub fn new() -> Result<Self, ProveError> {
        let device = mtl::system_default().ok_or_else(|| {
            bad("no Metal device on this machine, so the metal backend cannot run")
        })?;
        Self::with_device(device)
    }

    /// [`Self::new`] with stage 0 and the MSMs following the key and not the witness, so
    /// proving time, buffer sizes and dispatch geometry do not reveal how many witness
    /// entries are zero or one; BN254's `MetalBackend::constant_work` on this curve. Same
    /// proof as [`Self::new`].
    ///
    /// The gather multiplies every term. The witness is neither classified nor grouped by
    /// value: A and B-in-G1 run over every witness entry, L over every private one and H
    /// over its query, each a dense [`Plan::constant`] at 255 bits, where a zero digit is
    /// counted, scattered and accumulated into a dummy row. The accumulation
    /// (`bls_msm_segmented_constant_*`), the merge (the fixed tree of `bls_msm_fold_*`)
    /// and the reduce decide by select and add with the complete formulas
    /// (`emit::complete`), so every thread's instruction stream, loads, stores and field
    /// products are the key's. B-in-G2's CPU share is `snarkrs_msm::bls12_381`'s
    /// `Work::Constant` Pippenger, and the share is not steered: it stays where
    /// `G16_BLS_METAL_G2_SHARE` or [`BlsMetalCircuit::pin_g2_share`] put it (none on the GPU
    /// by default), so no proof's timing moves the next one's split.
    ///
    /// What stays witness dependent: which bucket a digit lands in, so the counting sort's
    /// atomics contend by occupancy and the accumulation's and fold's stores land on
    /// witness-chosen addresses, as on BN254; and on the host, the identity tests inside
    /// the combine's few hundred curve additions and the GLV split's final correction in
    /// the CPU's G2 share.
    pub fn constant_work() -> Result<Self, ProveError> {
        let mut backend = Self::new()?;
        backend.work = Work::Constant;
        Ok(backend)
    }

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        let o = snarkrs_gpu_layout::bls12_381::emit::Options::from_env(
            snarkrs_gpu_layout::bls12_381::emit::Dialect::Msl,
        );
        // `G16_BLS_METAL_G2=cpu` leaves G2 out of the library, and stage 6 wholly on the CPU:
        // the stopgap for a GPU whose driver faults on G2 point code (the M1 on macOS 13).
        let g2 = std::env::var("G16_BLS_METAL_G2").map_or(true, |v| v != "cpu");
        let library = mtl::library(&device, &super::source(&o, g2))
            .map_err(|e| bad(format!("MSL compile failed:\n{e}")))?;
        let gpu = Gpu {
            queue: Queue::new(&device),
            seal: Seal::new(&device, &library)?,
            stages: StagePipes::new(&device, &library)?,
            msm: MsmPipes::new(&device, &library, g2)?,
            pool: Pool::new(device.clone()),
            tuning: super::msm::tuning_from_env(),
            group: std::env::var("G16_BLS_METAL_GROUP").ok(),
            presum_xyzz: std::env::var("G16_BLS_METAL_PRESUM").as_deref() == Ok("xyzz"),
            device,
        };
        Ok(Self {
            gpu: Arc::new(gpu),
            work: Work::Variable,
        })
    }
}

impl Backend<Bls12_381> for BlsMetalBackend {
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

impl BlsMetalBackend {
    /// [`Backend::prepare`], unboxed.
    pub fn prepare_circuit(
        &self,
        pk: ProvingKeyOf<Bls12_381>,
    ) -> Result<BlsMetalCircuit, ProveError> {
        BlsMetalCircuit::new(self.gpu.clone(), pk, self.work)
    }
}

/// A key resident on the device: both CSR matrices, the transform tables and the G1
/// bases (A, B-in-G1, and H then L in one buffer); B-in-G2 stays on the host in the CPU
/// MSM's GLV layout. The key's query vectors and coefficients are dropped once uploaded,
/// so [`PreparedCircuit::key`] returns them empty.
pub struct BlsMetalCircuit {
    pk: ProvingKeyOf<Bls12_381>,
    gpu: Arc<Gpu>,
    stages: StagesResident,
    /// Every G1 base: A, B-in-G1, H, then L, so one dispatch can reach any of them.
    g1: Buffer,
    b_g2: G2Bases,
    /// The same bases as ark affines, for the CPU's grouped share.
    b_g2_host: Vec<G2Affine>,
    /// The same bases on the device, when the library has G2.
    b_g2_gpu: Option<Buffer>,
    /// Permille of stage 6's bases, from the top, the GPU takes; see [`Self::steer`].
    /// Pinned until [`Self::pin_g2_share`] asks for the steering.
    g2_share: G2Share,
    pool: Arc<Mutex<Vec<ProofScratch>>>,
    /// [`Work::Constant`] under [`BlsMetalBackend::constant_work`], for stage 0 too.
    work: Work,
}

/// Per-proof buffers the stages and the plans' inputs live in.
struct ProofScratch {
    /// The witness in Montgomery form, the gather's input.
    wit_mont: Buffer,
    /// The witness in standard form, the witness MSMs' scalars.
    wit_std: Buffer,
    /// A, B and C over the domain.
    vectors: Buffer,
    /// H in standard form, the H plan's scalars.
    h_std: Buffer,
    /// Witness indices whose value is neither 0 nor 1, ascending.
    general: Buffer,
    /// Witness indices whose value is 1, ascending.
    ones: Buffer,
    /// The three ones sums' partials: A, B-in-G1, L.
    ones_partials: [Buffer; 3],
    /// The G2 ones sum's partials.
    ones_g2: Buffer,
    /// The general entries grouped by value: `members[start[g] .. start[g + 1]]` share the
    /// scalar `values[g]`.
    members: Buffer,
    start: Buffer,
    values: Buffer,
}

impl ProofScratch {
    /// Every buffer that held the witness or anything derived from it, zeroed.
    fn scrub(&self) {
        crate::alloc::scrub_on_device(&[
            &self.wit_mont,
            &self.wit_std,
            &self.vectors,
            &self.h_std,
            &self.general,
            &self.ones,
            &self.members,
            &self.values,
        ]);
    }
}

/// The GPU's starting share of stage 6, permille: `G16_BLS_METAL_G2_SHARE`, else
/// [`G2_SHARE`] when the library has G2.
fn initial_g2_share(gpu: bool) -> u32 {
    if !gpu {
        return 0;
    }
    permille_from_env("G16_BLS_METAL_G2_SHARE").unwrap_or(G2_SHARE)
}

/// The GPU's share of stage 6, permille: none, and pinned. On js_16x16_d32 (M2 Max) the
/// CPU's grouped B-in-G2 takes 58 ms against the GPU side's 90, and a share of any size
/// costs the GPU a G2 plan whole, 0.8 of everything else it runs (its side 53 to 98 ms on
/// js_8x8_d32, 89 to 160 on js_16x16_d32). With 9 and then 12 busy threads beside it, where
/// the CPU side is the one waited on, a steered share took 191 ms a proof against 161 pinned
/// and 166 against 184 on the first, 166 against 167 and 236 against 176 on the second.
const G2_SHARE: u32 = 0;

/// [`BlsMetalCircuit::steer`]'s law: the GPU's share `s`, permille, moved by 300 permille
/// times the two sides' relative gap.
fn g2_step(s: u32, gpu: f64, cpu: f64) -> u32 {
    let s = s as f64;
    let next = (s + 300.0 * (cpu - gpu) / (cpu + gpu).max(1e-9)).clamp(0.0, 1000.0);
    next.round() as u32
}

/// Most scratch sets the pool keeps.
const MAX_POOLED: usize = 4;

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

impl BlsMetalCircuit {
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
        let stages = StagesResident::new(&gpu.device, &gpu.stages, &pk)?;
        let (g1, b_g2) = rayon::join(
            || {
                upload_g1(
                    &gpu.device,
                    &[&pk.a_query, &pk.b_g1_query, &pk.h_query, &pk.l_query],
                )
            },
            || G2Bases::new(&pk.b_g2_query),
        );
        let g1 = g1?;
        let b_g2_gpu = gpu
            .msm
            .has_g2()
            .then(|| upload_g2(&gpu.device, &pk.b_g2_query))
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
            gpu,
            stages,
            g1,
            b_g2,
            b_g2_host,
            g2_share: G2Share::new(initial_g2_share(b_g2_gpu.is_some()).into(), true),
            b_g2_gpu,
            pool: Arc::new(Mutex::new(Vec::new())),
            work,
        })
    }

    fn constant(&self) -> bool {
        self.work == Work::Constant
    }

    /// The GPU's share of stage 6, permille of the B query from the top: `Some` pins it
    /// (0 is all CPU, 1000 all GPU), `None` lets the proofs steer it from where it is.
    /// Ignored when the library has no G2.
    pub fn pin_g2_share(&self, permille: Option<u32>) {
        self.g2_share.pin(permille.map(|p| p.min(1000).into()));
    }

    /// The GPU's current share of stage 6, permille.
    pub fn g2_share(&self) -> u32 {
        self.g2_share.get() as u32
    }

    fn n(&self) -> usize {
        self.stages.domain_size()
    }

    /// Bases in the H query: the domain, or one fewer for a gnark key.
    fn h_len(&self) -> usize {
        self.pk.h_basis.bases(self.n())
    }

    fn take_scratch(&self) -> Result<ProofScratch, ProveError> {
        if let Some(s) = self.pool.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok(s);
        }
        let dev = &self.gpu.device;
        let (n, nv) = (self.n(), self.pk.n_vars);
        let u32s = |k: usize| {
            crate::alloc::bytes(&[k.max(1), 4]).and_then(|b| crate::alloc::shared(dev, b))
        };
        let xyzz = core::mem::size_of::<snarkrs_gpu_layout::bls12_381::PackedG1Xyzz>();
        let partials = || crate::alloc::shared(dev, ones_groups(nv) * xyzz);
        Ok(ProofScratch {
            wit_mont: fr_buffer(dev, nv)?,
            wit_std: fr_buffer(dev, nv)?,
            vectors: fr_buffer(dev, 3 * n)?,
            h_std: fr_buffer(dev, n)?,
            general: u32s(nv)?,
            ones: u32s(nv)?,
            ones_partials: [partials()?, partials()?, partials()?],
            ones_g2: crate::alloc::shared(dev, 2 * ones_groups(nv) * xyzz)?,
            members: u32s(nv)?,
            start: u32s(nv + 1)?,
            values: fr_buffer(dev, nv)?,
        })
    }

    /// The witness into `sc`: Montgomery when `mont`, standard form, and the two index
    /// lists. Under constant work no list: nothing is classified, and the classes are
    /// empty.
    fn pack_witness(&self, sc: &ProofScratch, witness: &[Fr], mont: bool) -> Classes {
        let nv = witness.len();
        let n_pub = self.pk.n_public;
        // SAFETY: every buffer below was sized for `n_vars` elements of
        // its type in shared storage, and the scratch is this proof's alone: no command
        // buffer holds it until this proof commits one.
        let (wm, ws, gen, ones) = unsafe {
            (
                core::slice::from_raw_parts_mut(
                    sc.wit_mont.contents().as_ptr() as *mut PackedFr,
                    nv,
                ),
                core::slice::from_raw_parts_mut(
                    sc.wit_std.contents().as_ptr() as *mut PackedScalar,
                    nv,
                ),
                core::slice::from_raw_parts_mut(sc.general.contents().as_ptr() as *mut u32, nv),
                core::slice::from_raw_parts_mut(sc.ones.contents().as_ptr() as *mut u32, nv),
            )
        };
        const CHUNK: usize = 1 << 12;
        if self.constant() {
            ws.par_chunks_mut(CHUNK)
                .zip(wm.par_chunks_mut(CHUNK))
                .zip(witness.par_chunks(CHUNK))
                .for_each(|((s, m), w)| {
                    if mont {
                        PackedFr::pack_into(w, m);
                    }
                    PackedScalar::pack_into(w, s);
                });
            return Classes::default();
        }
        // Per chunk: (general, ones, widest) after packing it.
        let parts: Vec<(Vec<u32>, Vec<u32>, u32, u32)> = witness
            .par_chunks(CHUNK)
            .zip(ws.par_chunks_mut(CHUNK))
            .zip(wm.par_chunks_mut(CHUNK))
            .enumerate()
            .map(|(ci, ((w, s), m))| {
                if mont {
                    PackedFr::pack_into(w, m);
                }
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
        let mut c = Classes::default();
        for (g, o, bits, bits_priv) in parts {
            gen[c.general..c.general + g.len()].copy_from_slice(&g);
            ones[c.ones..c.ones + o.len()].copy_from_slice(&o);
            c.general += g.len();
            c.ones += o.len();
            c.general_public += g.iter().filter(|&&i| i as usize <= n_pub).count();
            c.ones_public += o.iter().filter(|&&i| i as usize <= n_pub).count();
            c.bits = c.bits.max(bits);
            c.bits_private = c.bits_private.max(bits_priv);
        }
        c
    }

    /// Groups the general entries by value into `sc.members`, `sc.start` and `sc.values`,
    /// a group cut after [`GROUP_CAP`] members, and returns how many groups there are.
    fn group_witness(&self, sc: &ProofScratch, c: &Classes) -> usize {
        let nv = self.pk.n_vars;
        // SAFETY: this proof's own scratch, sized for `n_vars` (and one more start), written
        // by its pack and not yet held by any command buffer.
        let (gen, ws, members, start, values) = unsafe {
            (
                core::slice::from_raw_parts(
                    sc.general.contents().as_ptr() as *const u32,
                    c.general,
                ),
                core::slice::from_raw_parts(
                    sc.wit_std.contents().as_ptr() as *const PackedScalar,
                    nv,
                ),
                core::slice::from_raw_parts_mut(sc.members.contents().as_ptr() as *mut u32, nv),
                core::slice::from_raw_parts_mut(sc.start.contents().as_ptr() as *mut u32, nv + 1),
                core::slice::from_raw_parts_mut(
                    sc.values.contents().as_ptr() as *mut PackedScalar,
                    nv,
                ),
            )
        };
        let mut sorted = gen.to_vec();
        // By value, most significant limb first; the order inside a group does not matter.
        sorted.par_sort_unstable_by(|&x, &y| {
            ws[x as usize]
                .v
                .iter()
                .rev()
                .cmp(ws[y as usize].v.iter().rev())
        });
        // Runs of one value, cut at GROUP_CAP.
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
        // Longest first, so a SIMD group's threads walk chains of one length.
        runs.sort_by_key(|&(a, b)| std::cmp::Reverse(b - a));
        let mut at = 0;
        for (g, &(a, b)) in runs.iter().enumerate() {
            let (a, b) = (a as usize, b as usize);
            start[g] = at as u32;
            values[g] = ws[sorted[a] as usize];
            members[at..at + b - a].copy_from_slice(&sorted[a..b]);
            at += b - a;
        }
        start[runs.len()] = at as u32;
        runs.len()
    }

    /// Plans the witness MSMs of one proof: A, B-in-G1, L and the GPU's share of B-in-G2
    /// (entries at or above the split). Grouped when the witness repeats enough values
    /// that summing each value's bases first is cheaper (`G16_BLS_METAL_GROUP=0|1` forces
    /// either).
    fn witness_job(&self, sc: &ProofScratch, c: &Classes) -> Result<WitnessJob, ProveError> {
        let nv = self.pk.n_vars;
        let gpu_g2 = self.b_g2_gpu.is_some();
        let share = if gpu_g2 {
            self.g2_share.get() as usize
        } else {
            0
        };
        let split = nv - nv * share / 1000;
        // SAFETY: written by this proof's pack, and nothing writes them.
        let (gen, ones) = unsafe {
            (
                core::slice::from_raw_parts(
                    sc.general.contents().as_ptr() as *const u32,
                    c.general,
                ),
                core::slice::from_raw_parts(sc.ones.contents().as_ptr() as *const u32, c.ones),
            )
        };
        let gen_g2 = gen.partition_point(|&i| (i as usize) < split);
        let ones_g2 = ones.partition_point(|&i| (i as usize) < split);
        let pool = &self.gpu.pool;
        let forced = &self.gpu.group;
        let tuning = self.gpu.tuning;
        let mode = if self.constant() {
            let n_priv = nv - self.pk.n_public - 1;
            let take = |n: usize, set: (Group, usize)| -> Result<_, ProveError> {
                if n == 0 {
                    return Ok(None);
                }
                let p = Plan::constant_with(tuning, n);
                Ok(Some((p, PlanScratch::take(pool, &p, &[set])?)))
            };
            Mode::Constant {
                ab: take(nv, (Group::G1, 2))?,
                l: take(n_priv, (Group::G1, 1))?,
                g2: match gpu_g2 {
                    true => take(nv - split, (Group::G2, 1))?,
                    false => None,
                },
            }
        } else if c.general == 0 {
            Mode::None
        } else {
            let groups = match forced.as_deref() {
                Some("0") => None,
                _ => Some(self.group_witness(sc, c)),
            };
            // A plain witness plan costs `windows * m` mixed additions an accumulation;
            // a grouped one `windows * groups * 1.5` plus the `m` of the pre-sum.
            let windows = (c.bits as usize + 1).div_ceil(13);
            let grouped = groups.filter(|&g| {
                forced.as_deref() == Some("1")
                    || 3 * windows * g + 2 * c.general < 2 * windows * c.general
            });
            match grouped {
                Some(groups) => {
                    let plan = Plan::with(tuning, groups, 0, c.bits).over(3);
                    let mut sets = vec![(Group::G1, 3)];
                    if gpu_g2 && gen_g2 < c.general {
                        sets.push((Group::G2, 1));
                    }
                    let ps = PlanScratch::take(pool, &plan, &sets)?;
                    let agg = pool.take(3 * groups * Group::G1.xyzz())?;
                    // `G16_BLS_METAL_PRESUM=xyzz` leaves the pre-sums as the device wrote
                    // them, and the accumulation over them full additions ahead of H.
                    let aff = (!self.gpu.presum_xyzz)
                        .then(|| pool.take(3 * groups * core::mem::size_of::<PackedG1Affine>()))
                        .transpose()?;
                    let agg_g2 = (sets.len() == 2)
                        .then(|| pool.take(groups * Group::G2.xyzz()))
                        .transpose()?;
                    Mode::Grouped {
                        plan,
                        ps,
                        groups,
                        agg,
                        aff,
                        agg_g2,
                    }
                }
                None => {
                    let take =
                        |n: usize, bits: u32, set: (Group, usize)| -> Result<_, ProveError> {
                            if n == 0 {
                                return Ok(None);
                            }
                            let p = match set.0 {
                                Group::G1 => Plan::with(tuning, 0, n, bits).over(set.1),
                                Group::G2 => Plan::with(tuning, 0, n, bits),
                            };
                            Ok(Some((p, PlanScratch::take(pool, &p, &[set])?)))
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
            }
        };
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            eprintln!(
                "[bls-metal] witness {c:?} split {split}: {}",
                mode.describe()
            );
        }
        Ok(WitnessJob {
            c: *c,
            split,
            gen_g2,
            ones_g2,
            mode,
        })
    }

    /// Offsets of A, B-in-G1, H, and L (less its witness offset) in the G1 buffer.
    fn g1_offsets(&self) -> [u32; 4] {
        let (nv, n) = (self.pk.n_vars as u32, self.h_len() as u32);
        let n_pub = self.pk.n_public as u32;
        [0, nv, 2 * nv, (2 * nv + n).wrapping_sub(n_pub + 1)]
    }

    /// Encodes the grouped witness's pre-sums: each value's bases summed for A, B-in-G1 and
    /// L, and for the GPU's share of B-in-G2. Nothing on any other plan.
    fn encode_presums(&self, sub: &mut Submit<'_>, sc: &ProofScratch, job: &WitnessJob) {
        let Mode::Grouped {
            groups,
            agg,
            agg_g2,
            ..
        } = &job.mode
        else {
            return;
        };
        let g = &self.gpu;
        let n_pub = self.pk.n_public as u32;
        let nv = self.pk.n_vars as u32;
        let [off_a, off_b1, _, off_l] = self.g1_offsets();
        let gr = Groups {
            members: &sc.members,
            start: &sc.start,
            groups: *groups,
            entries: job.c.general,
        };
        let sets = [(0, nv, off_a), (0, nv, off_b1), (n_pub + 1, nv, off_l)];
        encode_presum(&g.msm, sub, gr, &sets, Group::G1, &self.g1, agg);
        if let (Some(out), Some(b2)) = (agg_g2, &self.b_g2_gpu) {
            let set = [(job.split as u32, nv, 0)];
            encode_presum(&g.msm, sub, gr, &set, Group::G2, b2, out);
        }
    }

    /// Encodes the witness MSMs; the grouped ones read the pre-sums of
    /// [`Self::encode_presums`], A's, B-in-G1's and L's as the host normalised them.
    fn encode_witness(&self, sub: &mut Submit<'_>, sc: &ProofScratch, job: &WitnessJob) {
        let g = &self.gpu;
        let c = &job.c;
        let [off_a, off_b1, _, off_l] = self.g1_offsets();
        let g1 = |off| Bases::affine(&self.g1, off, Group::G1);
        let b2 = self
            .b_g2_gpu
            .as_ref()
            .map(|buf| Bases::affine(buf, 0, Group::G2));
        let words = |buf, k: usize| Words { buf, off: 4 * k };
        let one = |bases| AccSet {
            bases,
            n: 1,
            stride: 0,
        };
        match &job.mode {
            Mode::None => {}
            Mode::Constant { ab, l: lp, g2 } => {
                // Dense: point p is witness entry `off + p`, its base the query's.
                let points = |off: usize| Points {
                    scalars: &sc.wit_std,
                    scalar_off: off as u32,
                    idx: words(&sc.general, 0),
                    idx_add: 0,
                };
                if let Some((plan, ps)) = ab {
                    let set = AccSet {
                        bases: g1(off_a),
                        n: 2,
                        stride: off_b1 - off_a,
                    };
                    encode_plan(&g.msm, sub, plan, points(0), &[set], ps);
                }
                if let Some((plan, ps)) = lp {
                    let first = self.pk.n_public + 1;
                    let bases = g1(off_l.wrapping_add(first as u32));
                    encode_plan(&g.msm, sub, plan, points(first), &[one(bases)], ps);
                }
                if let (Some((plan, ps)), Some(b2)) = (g2, b2) {
                    let bases = Bases::affine(b2.buf, job.split as u32, Group::G2);
                    encode_plan(&g.msm, sub, plan, points(job.split), &[one(bases)], ps);
                }
            }
            Mode::Plain { ab, l: lp, g2 } => {
                let points = |k: usize| Points {
                    scalars: &sc.wit_std,
                    scalar_off: 0,
                    idx: words(&sc.general, k),
                    idx_add: 0,
                };
                if let Some((plan, ps)) = ab {
                    let set = AccSet {
                        bases: g1(off_a),
                        n: 2,
                        stride: off_b1 - off_a,
                    };
                    encode_plan(&g.msm, sub, plan, points(0), &[set], ps);
                }
                if let Some((plan, ps)) = lp {
                    let pts = points(c.general_public);
                    encode_plan(&g.msm, sub, plan, pts, &[one(g1(off_l))], ps);
                }
                if let (Some((plan, ps)), Some(b2)) = (g2, b2) {
                    encode_plan(&g.msm, sub, plan, points(job.gen_g2), &[one(b2)], ps);
                }
            }
            Mode::Grouped {
                plan,
                ps,
                groups,
                agg,
                aff,
                agg_g2,
            } => {
                let x = |buf, group| Bases {
                    buf,
                    off: 0,
                    group,
                    xyzz: true,
                };
                let mut acc = vec![AccSet {
                    bases: match aff {
                        Some(aff) => Bases::affine(aff, 0, Group::G1),
                        None => x(agg, Group::G1),
                    },
                    n: 3,
                    stride: *groups as u32,
                }];
                if let Some(out) = agg_g2 {
                    acc.push(one(x(out, Group::G2)));
                }
                let points = Points {
                    scalars: &sc.values,
                    scalar_off: 0,
                    idx: words(&sc.general, 0),
                    idx_add: 0,
                };
                encode_plan(&g.msm, sub, plan, points, &acc, ps);
            }
        }
    }

    /// Encodes the witness's ones sums.
    fn encode_ones(&self, sub: &mut Submit<'_>, sc: &ProofScratch, job: &WitnessJob) {
        let g = &self.gpu;
        let c = &job.c;
        let [off_a, off_b1, _, off_l] = self.g1_offsets();
        let g1 = |off| Bases::affine(&self.g1, off, Group::G1);
        let words = |buf, k: usize| Words { buf, off: 4 * k };
        let ones = |k| words(&sc.ones, k);
        let (n, n_l) = (c.ones, c.ones - c.ones_public);
        if !host_ones(c) {
            encode_ones(
                &g.msm,
                Group::G1,
                sub,
                ones(0),
                n,
                g1(off_a),
                &sc.ones_partials[0],
            );
            encode_ones(
                &g.msm,
                Group::G1,
                sub,
                ones(0),
                n,
                g1(off_b1),
                &sc.ones_partials[1],
            );
            let l1 = ones(c.ones_public);
            encode_ones(
                &g.msm,
                Group::G1,
                sub,
                l1,
                n_l,
                g1(off_l),
                &sc.ones_partials[2],
            );
        }
        if let Some(b2) = &self.b_g2_gpu {
            let n = c.ones - job.ones_g2;
            encode_ones(
                &g.msm,
                Group::G2,
                sub,
                ones(job.ones_g2),
                n,
                Bases::affine(b2, 0, Group::G2),
                &sc.ones_g2,
            );
        }
    }

    /// The ones sums of A, B-in-G1 and L on this thread, from the bases the device holds:
    /// what [`host_ones`] takes from the device's three dispatches.
    fn ones_on_host(&self, sc: &ProofScratch, c: &Classes) -> [Xyzz<RawFq>; 3] {
        let [off_a, off_b1, _, off_l] = self.g1_offsets();
        // SAFETY: the key's bases, packed when the circuit was prepared and written by
        // nothing since, and the ones this proof's pack listed.
        let (bases, ones) = unsafe {
            (
                core::slice::from_raw_parts(
                    self.g1.contents().as_ptr() as *const PackedG1Affine,
                    self.g1.length() / core::mem::size_of::<PackedG1Affine>(),
                ),
                core::slice::from_raw_parts(sc.ones.contents().as_ptr() as *const u32, c.ones),
            )
        };
        let sum = |ones: &[u32], off: u32| {
            let mut acc = Xyzz::<RawFq>::ZERO;
            for &i in ones {
                let p = &bases[off.wrapping_add(i) as usize];
                if !p.is_infinity() {
                    acc.madd(p.x.to_raw(), p.y.to_raw());
                }
            }
            acc
        };
        [
            sum(ones, off_a),
            sum(ones, off_b1),
            sum(&ones[c.ones_public..], off_l),
        ]
    }

    /// A, B-in-G1, L and the GPU's share of B-in-G2, once the submission has completed;
    /// `ones` are the host's ones sums when it made them.
    /// A partial that fails the readback checks is a device fault (see `read_points`).
    fn witness_results(
        &self,
        sc: &ProofScratch,
        job: &WitnessJob,
        ones: Option<[Xyzz<RawFq>; 3]>,
    ) -> Result<(G1Projective, G1Projective, G1Projective, G2Projective), ProveError> {
        let c = &job.c;
        let [mut a, mut b, mut l] = match ones {
            Some(sums) => sums,
            None => [
                combine_ones::<g1::Config>(&sc.ones_partials[0], c.ones)?,
                combine_ones::<g1::Config>(&sc.ones_partials[1], c.ones)?,
                combine_ones::<g1::Config>(&sc.ones_partials[2], c.ones - c.ones_public)?,
            ],
        };
        let mut b2 = match self.b_g2_gpu {
            Some(_) => combine_ones::<g2::Config>(&sc.ones_g2, c.ones - job.ones_g2)?,
            None => snarkrs_field::bls12_381::point::Xyzz::ZERO,
        };
        match &job.mode {
            Mode::None => {}
            Mode::Plain { ab, l: lp, g2 } | Mode::Constant { ab, l: lp, g2 } => {
                if let Some((plan, ps)) = ab {
                    a.add_assign(&combine::<g1::Config>(plan, ps, 0, 0)?);
                    b.add_assign(&combine::<g1::Config>(plan, ps, 0, 1)?);
                }
                if let Some((plan, ps)) = lp {
                    l.add_assign(&combine::<g1::Config>(plan, ps, 0, 0)?);
                }
                if let Some((plan, ps)) = g2 {
                    b2.add_assign(&combine::<g2::Config>(plan, ps, 0, 0)?);
                }
            }
            Mode::Grouped {
                plan, ps, agg_g2, ..
            } => {
                a.add_assign(&combine::<g1::Config>(plan, ps, 0, 0)?);
                b.add_assign(&combine::<g1::Config>(plan, ps, 0, 1)?);
                l.add_assign(&combine::<g1::Config>(plan, ps, 0, 2)?);
                if agg_g2.is_some() {
                    b2.add_assign(&combine::<g2::Config>(plan, ps, 1, 0)?);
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

    /// Whether every word of H the stages wrote is a canonical residue. The stages' store
    /// ends in a conditional subtraction, so a word outside the field is one the GPU did
    /// not write, under a completion token that says it ran (BUG-28), and the attempt is
    /// re-run as a killed one is. A wrong word inside the field passes, and only the
    /// proof's verification sees it.
    fn h_in_field(&self, sc: &ProofScratch) -> Result<(), ProveError> {
        let n = self.n();
        match crate::stages::off_field(&sc.h_std, n, &FR_MODULUS) {
            None => Ok(()),
            Some((count, first)) => Err(ProveError::Device {
                backend: NAME,
                reason: format!(
                    "stages 2-4: {count} of {n} H words are outside the field, the first at \
                     index {first}: the GPU reported the buffer complete but its writes are \
                     not there"
                ),
            }),
        }
    }

    fn give_job(&self, job: WitnessJob) {
        let pool = &self.gpu.pool;
        match job.mode {
            Mode::None => {}
            Mode::Plain { ab, l, g2 } | Mode::Constant { ab, l, g2 } => {
                for (_, ps) in [ab, l, g2].into_iter().flatten() {
                    ps.give(pool);
                }
            }
            Mode::Grouped {
                ps,
                agg,
                aff,
                agg_g2,
                ..
            } => {
                ps.give(pool);
                pool.give(std::iter::once(agg).chain(aff).chain(agg_g2));
            }
        }
    }

    /// The H plan, dense over the H query.
    fn h_plan(&self) -> Result<(Plan, PlanScratch), ProveError> {
        let plan = match self.work {
            Work::Constant => Plan::constant_with(self.gpu.tuning, self.h_len()),
            Work::Variable => Plan::with(self.gpu.tuning, self.h_len(), 0, 255).over(1),
        };
        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
            eprintln!("[bls-metal] h {plan:?}");
        }
        Ok((
            plan,
            PlanScratch::take(&self.gpu.pool, &plan, &[(Group::G1, 1)])?,
        ))
    }

    fn encode_h(&self, sub: &mut Submit<'_>, sc: &ProofScratch, (plan, ps): &(Plan, PlanScratch)) {
        let points = Points {
            scalars: &sc.h_std,
            scalar_off: 0,
            idx: Words {
                buf: &sc.general,
                off: 0,
            },
            idx_add: 0,
        };
        let set = AccSet {
            bases: Bases::affine(&self.g1, self.g1_offsets()[2], Group::G1),
            n: 1,
            stride: 0,
        };
        encode_plan(&self.gpu.msm, sub, plan, points, &[set], ps);
    }

    /// Stages 5 to 9 behind `ahead` (the stages, or nothing), in one attempt, with the CPU's
    /// share of B-in-G2 beside it: `(A, B1, L, H, B2)`. The readbacks are checked inside
    /// the attempt, so a failed check re-runs it: the partials always, and H when `ahead`
    /// writes it (`h_written`).
    fn run_msms(
        &self,
        sc: &ProofScratch,
        witness: &[Fr],
        c: &Classes,
        h_written: bool,
        ahead: &dyn Fn(&mut Submit<'_>),
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        let job = self.witness_job(sc, c)?;
        let h = match self.h_plan() {
            Ok(h) => h,
            Err(e) => {
                self.give_job(job);
                return Err(e);
            }
        };
        let g = &self.gpu;
        let r = self.beside_g2(witness, sc, &job, || {
            autoreleasepool(|_| {
                crate::cb::with_retry(&g.queue, |queue| {
                    let mut sub = Submit::new(queue, &g.seal);
                    ahead(&mut sub);
                    if let Mode::Grouped {
                        groups,
                        agg,
                        aff: Some(aff),
                        ..
                    } = &job.mode
                    {
                        // The pre-sums go first and H behind them, so the host has them
                        // affine while the device is in H, and the witness's accumulation
                        // after it is mixed additions.
                        self.encode_presums(&mut sub, sc, &job);
                        let presums = sub.mark();
                        self.encode_ones(&mut sub, sc, &job);
                        self.encode_h(&mut sub, sc, &h);
                        sub.wait_committed(presums)?;
                        let start = Instant::now();
                        normalize_g1(agg, aff, 3 * groups)?;
                        if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
                            eprintln!(
                                "[bls-metal] {} pre-sums affine in {:.2} ms",
                                3 * groups,
                                start.elapsed().as_secs_f64() * 1e3
                            );
                        }
                        self.encode_witness(&mut sub, sc, &job);
                    } else {
                        self.encode_presums(&mut sub, sc, &job);
                        self.encode_witness(&mut sub, sc, &job);
                        self.encode_ones(&mut sub, sc, &job);
                        self.encode_h(&mut sub, sc, &h);
                    }
                    // A few ones are summed here while the device runs what is committed.
                    let ones = host_ones(c).then(|| {
                        sub.mark();
                        self.ones_on_host(sc, c)
                    });
                    sub.finish()?;
                    if h_written {
                        self.h_in_field(sc)?;
                    }
                    let (a, b1, l, b2) = self.witness_results(sc, &job, ones)?;
                    let hg = projective(&combine::<g1::Config>(&h.0, &h.1, 0, 0)?);
                    Ok((a, b1, l, hg, b2))
                })
            })
        });
        self.give_job(job);
        h.1.give(&g.pool);
        let ((a_g1, b_g1, l_g1, h_g1, b2_gpu), b2_cpu) = r?;
        Ok(MsmOutputsOf {
            a_g1,
            b_g2: b2_cpu + b2_gpu,
            b_g1,
            l_g1,
            h_g1,
        })
    }

    /// Moves the GPU's share of stage 6 towards where the two sides finish together. The
    /// GPU's side is the whole of its work, so the step is a fraction of the gap and not a
    /// solve; a pinned share stays put, and so does any share under constant work.
    fn steer(&self, gpu: f64, cpu: f64) {
        if self.b_g2_gpu.is_none() || !self.g2_share.steers(self.work) {
            return;
        }
        let next = g2_step(self.g2_share.get() as u32, gpu, cpu);
        self.g2_share.set(next.into());
    }

    /// The CPU's share of stage 6 (entries below `split`), and `gpu` on this thread
    /// meanwhile, which must include the GPU's share; then the split is steered.
    fn beside_g2<T>(
        &self,
        witness: &[Fr],
        sc: &ProofScratch,
        job: &WitnessJob,
        gpu: impl FnOnce() -> Result<T, ProveError>,
    ) -> Result<(T, G2Projective), ProveError> {
        let split = job.split;
        let start = Instant::now();
        let (r, g2, gpu_t, cpu_t) = std::thread::scope(|s| {
            let g2 = s.spawn(|| {
                let p = match (&job.mode, split) {
                    (_, 0) => G2Projective::zero(),
                    (Mode::Constant { .. }, _) => {
                        msm_view_with(self.b_g2.view(0..split), &witness[..split], Work::Constant)
                    }
                    (Mode::Grouped { groups, .. }, _) => self.cpu_g2_grouped(sc, job, *groups),
                    _ => msm_view(self.b_g2.view(0..split), &witness[..split]),
                };
                (p, start.elapsed())
            });
            let r = gpu();
            let gpu_t = start.elapsed();
            let (g2, g2_t) = g2.join().map_err(|_| bad("the B-in-G2 MSM panicked"))?;
            // `G16_BLS_METAL_PROFILE=1`: which of the two the proof waited on.
            if std::env::var_os("G16_BLS_METAL_PROFILE").is_some() {
                eprintln!(
                    "[bls-metal] gpu side {:.2} ms, cpu B-in-G2 {:.2} ms over {split} of {} bases",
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
    fn cpu_g2_grouped(&self, sc: &ProofScratch, job: &WitnessJob, groups: usize) -> G2Projective {
        let split = job.split as u32;
        let bases = &self.b_g2_host;
        // SAFETY: the grouping and the lists were written by this proof's host code before
        // any submission, and no kernel writes them.
        let (members, start, values, ones) = unsafe {
            (
                core::slice::from_raw_parts(
                    sc.members.contents().as_ptr() as *const u32,
                    job.c.general,
                ),
                core::slice::from_raw_parts(sc.start.contents().as_ptr() as *const u32, groups + 1),
                core::slice::from_raw_parts(
                    sc.values.contents().as_ptr() as *const PackedScalar,
                    groups,
                ),
                core::slice::from_raw_parts(sc.ones.contents().as_ptr() as *const u32, job.ones_g2),
            )
        };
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
        let sums: Vec<G2Projective> = (0..groups)
            .into_par_iter()
            .map(|g| sum(&members[start[g] as usize..start[g + 1] as usize]))
            .collect();
        let affine = G2Projective::normalize_batch(&sums);
        let scalars: Vec<Fr> = values
            .iter()
            .map(|v| v.to_fr().expect("a canonical witness value"))
            .collect();
        msm_affine(&affine, &scalars) + sum(ones)
    }

    /// A, B and C into `sc.vectors` in Montgomery form, each zero padded to the domain.
    fn write_rows(&self, sc: &ProofScratch, rows: [&[Fr]; 3]) {
        let n = self.n();
        // SAFETY: `3n` elements of room in this proof's scratch, which no command buffer
        // holds: a previous attempt has been waited on before the next one encodes.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(sc.vectors.contents().as_ptr() as *mut PackedFr, 3 * n)
        };
        for (v, rows) in dst.chunks_mut(n).zip(rows) {
            let (head, tail) = v.split_at_mut(rows.len());
            head.par_chunks_mut(1 << 12)
                .zip(rows.par_chunks(1 << 12))
                .for_each(|(d, s)| PackedFr::pack_into(s, d));
            tail.fill(PackedFr::default());
        }
    }

    fn give(&self, sc: ProofScratch) {
        sc.scrub();
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < MAX_POOLED {
            pool.push(sc);
        }
    }
}

/// The witness MSMs of one proof, planned; see [`BlsMetalCircuit::witness_job`].
struct WitnessJob {
    c: Classes,
    /// B-in-G2 entries below it go to the CPU.
    split: usize,
    /// Where the GPU's share of B-in-G2 starts in the general and the ones list.
    gen_g2: usize,
    ones_g2: usize,
    mode: Mode,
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
        groups: usize,
        /// The pre-sums for A, B1 and L, `groups` each, back to back.
        agg: Buffer,
        /// The same as affine points, the host's normalisation of `agg`; `None` when the
        /// accumulation reads `agg` itself.
        aff: Option<Buffer>,
        agg_g2: Option<Buffer>,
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
            Mode::Grouped { plan, groups, .. } => format!("grouped {groups} groups {plan:?}"),
        }
    }
}

/// Most ones a proof sums on the host. On the device a ones sum is a dispatch of chains
/// and folds, 0.6 ms each of the three however few the ones (1.77 ms at 2^18 for 216 of
/// them, 1.50 at 2^17 for 105); on the host it is a mixed addition a one on the thread
/// that would otherwise wait on the device, 0.3 us each.
const ONES_HOST: usize = 4096;

#[cfg(test)]
thread_local! {
    /// A test's way to keep the ones sums on the device whatever their count.
    pub(crate) static DEVICE_ONES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the host sums the ones of A, B-in-G1 and L, and the device none of them.
fn host_ones(c: &Classes) -> bool {
    #[cfg(test)]
    if DEVICE_ONES.get() {
        return false;
    }
    c.ones <= ONES_HOST
}

/// Most members a group gets: a value repeated more often is split over several groups,
/// so no pre-sum thread walks a long chain.
const GROUP_CAP: usize = 32;

/// What [`HPolyOf::Device`] carries out of [`PreparedCircuit::compute_h`]: the proof's
/// scratch, H in standard form in `h_std`. Back to the pool on drop.
pub struct HHandle {
    scratch: Option<ProofScratch>,
    pool: Arc<Mutex<Vec<ProofScratch>>>,
    len: usize,
}

impl HHandle {
    fn sc(&self) -> &ProofScratch {
        self.scratch.as_ref().expect("handle used after drop")
    }

    /// H copied down, `None` if any word is not a canonical residue.
    pub fn to_host(&self) -> Option<Vec<Fr>> {
        // SAFETY: `len` scalars in shared storage, written by a completed submission.
        let s = unsafe {
            core::slice::from_raw_parts(
                self.sc().h_std.contents().as_ptr() as *const PackedScalar,
                self.len,
            )
        };
        s.iter().map(PackedScalar::to_fr).collect()
    }
}

impl Drop for HHandle {
    fn drop(&mut self) {
        if let Some(sc) = self.scratch.take() {
            sc.scrub();
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED {
                pool.push(sc);
            }
        }
    }
}

impl PreparedCircuit<Bls12_381> for BlsMetalCircuit {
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
        let sc = self.take_scratch()?;
        self.pack_witness(&sc, witness, true);
        t.gather_us += start.elapsed().as_micros() as u64;
        let start = Instant::now();
        let g = &self.gpu;
        let r = autoreleasepool(|_| {
            crate::cb::with_retry(&g.queue, |queue| {
                let mut sub = Submit::new(queue, &g.seal);
                self.stages.encode(
                    &g.stages,
                    &mut sub,
                    &sc.wit_mont,
                    &sc.vectors,
                    (&sc.h_std, 0),
                    self.constant(),
                );
                sub.finish()?;
                self.h_in_field(&sc)
            })
        });
        t.ntt_us += start.elapsed().as_micros() as u64;
        if let Err(e) = r {
            self.give(sc);
            return Err(e);
        }
        let n = self.n();
        Ok(HPolyOf::Device {
            tag: NAME,
            len: n,
            data: Arc::new(HHandle {
                scratch: Some(sc),
                pool: self.pool.clone(),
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
        // A host H gets a scratch of its own, uploaded.
        let own = match handle {
            Some(_) => None,
            None => {
                let sc = self.take_scratch()?;
                let host = h.to_host().expect("a host vector");
                // SAFETY: `n` scalars of room, this proof's own scratch.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        sc.h_std.contents().as_ptr() as *mut PackedScalar,
                        n,
                    )
                };
                PackedScalar::pack_into(host, dst);
                Some(sc)
            }
        };
        let sc = handle
            .map(HHandle::sc)
            .or(own.as_ref())
            .expect("one of the two");
        let start = Instant::now();
        let c = self.pack_witness(sc, witness, false);
        let r = self.run_msms(sc, witness, &c, false, &|_| {});
        if let Some(sc) = own {
            self.give(sc);
        }
        t.msm_us += start.elapsed().as_micros() as u64;
        r
    }

    /// Stages 0 to 9 in one attempt: the stages' command buffers, then the MSMs' behind
    /// them on the same queue, with no wait between.
    fn h_and_msms(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;
        let start = Instant::now();
        let sc = self.take_scratch()?;
        let c = self.pack_witness(&sc, witness, true);
        t.gather_us += start.elapsed().as_micros() as u64;
        let start = Instant::now();
        let g = &self.gpu;
        let r = self.run_msms(&sc, witness, &c, true, &|sub| {
            self.stages.encode(
                &g.stages,
                sub,
                &sc.wit_mont,
                &sc.vectors,
                (&sc.h_std, 0),
                self.constant(),
            )
        });
        t.msm_us += start.elapsed().as_micros() as u64;
        self.give(sc);
        r
    }

    /// Stages 1 to 9 from the caller's rows, the only way a gnark key proves; a zkey
    /// proves this way too. The rows go into the domain vectors zero padded, C = A*B beside
    /// them, written again by every attempt since the transforms run in place; then one
    /// attempt as [`Self::h_and_msms`] without the gather.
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
        let mut c_rows = vec![Fr::zero(); a_rows.len()];
        c_rows
            .par_iter_mut()
            .zip(a_rows.par_iter().zip(b_rows))
            .for_each(|(c, (a, b))| *c = *a * b);
        let sc = self.take_scratch()?;
        let c = self.pack_witness(&sc, witness, false);
        t.gather_us += start.elapsed().as_micros() as u64;
        let start = Instant::now();
        let g = &self.gpu;
        let r = self.run_msms(&sc, witness, &c, true, &|sub| {
            self.write_rows(&sc, [a_rows, b_rows, &c_rows]);
            self.stages
                .encode_transforms(&g.stages, sub, &sc.vectors, (&sc.h_std, 0))
        });
        snarkrs_groth16::scrub(&mut c_rows);
        t.msm_us += start.elapsed().as_micros() as u64;
        // `bitrev(n - 1) = n - 1`: H's coefficient `n - 1`, which the H query leaves out, is
        // zero unless the arithmetic went wrong, as `bls-cpu` checks.
        let r = r.and_then(|out| {
            // SAFETY: `n` scalars written by the completed submission.
            let last =
                unsafe { &*(sc.h_std.contents().as_ptr() as *const PackedScalar).add(n - 1) };
            if self.stages.gnark() && last.v.iter().any(|&w| w != 0) {
                return Err(bad(format!(
                    "H has a nonzero coefficient {}, so the quotient by the vanishing \
                     polynomial is not exact",
                    n - 1
                )));
            }
            Ok(out)
        });
        self.give(sc);
        r
    }

    fn h_to_host(&self, h: &HPolyOf<Bls12_381>) -> Option<Vec<Fr>> {
        match h {
            HPolyOf::Host(v) => Some(v.clone()),
            HPolyOf::Device { .. } => h.device_handle::<HHandle>(NAME)?.to_host(),
        }
    }
}

#[cfg(test)]
mod g2_steering {
    use super::*;

    /// The permilles a sequence of proofs steered to, `(gpu, cpu)` seconds each, recorded
    /// from `steer`'s law before it became [`g2_step`] over the shared `G2Share`: bit for
    /// bit.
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
        let recorded = [0, 0, 113, 237, 15, 15, 296, 15, 17, 17, 0, 115];
        let mut s = 0;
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
