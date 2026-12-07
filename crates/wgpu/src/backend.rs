//! The WebGPU implementation of `snarkrs_groth16::Backend`: the file that turns nine stages of
//! kernels into a proof.
//!
//! Everything here is wiring. Stages 0 to 4 are [`crate::stages`], stages 5 to 9 are
//! [`crate::batch`], and what happens in this file is the split between witness-independent
//! work, which must all be hoisted into `WgpuProver::prepare`, and per-proof work, which
//! must touch nothing shared and mutable.
//!
//! # One circuit, two ways of waiting for it
//!
//! `snarkrs_groth16::PreparedCircuit` is a synchronous trait and every wgpu readback is
//! fundamentally asynchronous, so something has to block. On native, `pollster::block_on`
//! blocks a thread while `device.poll` drives the queue, which is exactly what the readback
//! is documented to need. In a browser there is no thread to block: `poll` is a no-op, the
//! only thing that fires a `mapAsync` callback is a yield to the event loop, and
//! `pollster::block_on` compiles for wasm32 and then hangs the tab.
//!
//! So the *async* half of this file compiles on both targets and the blocking half does not.
//! [`WgpuCircuit::compute_h_async`] and [`WgpuCircuit::msms_async`] are the real
//! implementations; the `PreparedCircuit` impl is four `pollster::block_on` calls over them
//! and is `cfg`-gated off wasm32, and `crate::wasm` awaits the same two functions from the
//! browser's dedicated Web Worker. U13 did it this way after starting to copy the file: the
//! only thing that differs between a native proof and a browser proof is who waits, and
//! duplicating 200 lines of job wiring to express that is how the two backends drift.
//!
//! # What `prepare` hoists, and what it cannot
//!
//! The trait's own words: "Witness-independent work: sort section 4 into CSR, build twiddles,
//! and for a GPU backend upload every base vector and keep it resident."  All of that happens
//! in [`WgpuCircuit::new`]. At `js_16x16_d32` it is about 26 MB of CSR, 24 MB of twiddle and
//! coset tables and 62 MB of base vectors.
//!
//! One thing that cannot be hoisted to the *backend* the way `snarkrs-metal` hoists it: the NTT
//! pipelines. WGSL has no runtime-sized `var<workgroup>`, so the tile size is a compile-time
//! constant and the six transforms are compiled for one specific `log_n`. `HStages` therefore
//! lives on the circuit and two keys of different domain sizes compile it twice.
//! [`crate::batch::MsmBatch`] does not have that problem, so the three MSM modules and their
//! fifteen pipelines are built once per process and shared through an `Arc`.
//!
//! # There is no CPU fallback, and no size gate
//!
//! Every stage runs on the device and every one is checked against the CPU backend element by
//! element, so `WgpuCircuit::backend_name` can honestly say "wgpu" for the whole proof. The
//! one split is planned, not a fallback: natively, on an adapter that is not a discrete GPU,
//! B in G2 runs on the CPU beside the device (`cpu_g2_pool`), as `snarkrs-metal` runs its
//! own, and `G16_WGPU_CPU_G2=0` keeps it on the device. There is deliberately no "small
//! circuits go to the CPU" gate either, for the reason
//! `snarkrs-metal` gives: a gate that quietly ran the other backend would make
//! `snarkrs groth16 prove --backend wgpu` report a number that belongs to somebody else.
//! The crossover is a measurement to publish, and `tests/proof.rs` publishes it.

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Mutex,
};
// Not `std::time`: `Instant::now()` panics at run time on wasm32-unknown-unknown, and every
// timing below is taken on the browser's path too. web-time is a plain re-export of
// `std::time` on native, so no number on this machine changes.
use web_time::Instant;

use snarkrs_field::{AffineRepr, Fr, One, Zero};
use snarkrs_formats::{Coefficients, ProvingKey};
use snarkrs_groth16::{malloc::release, HPoly, MsmOutputs, ProveError, StageTimings};

use crate::batch::{G1Bases, G2Bases, Group, Job, Live, MontConvert, MsmBatch, Source};
use crate::device::{bad, WgpuBackend};
use crate::msm::Work;
use crate::readback::Seal;
use crate::stages::{HStages, WgpuHandle};
#[cfg(not(target_arch = "wasm32"))]
use snarkrs_msm::{CpuMsm, MsmBackend};

#[cfg(not(target_arch = "wasm32"))]
use crate::readback::is_aborted;

// `Backend` and `PreparedCircuit` are the synchronous traits, `Stage4` is only reachable
// through the synchronous `compute_h_with`, and `LimitsProfile::from_env` reads an
// environment a browser does not have. All four are native only, and importing them
// unconditionally is an unused-import warning on wasm32 rather than an error, which is
// exactly the kind of warning that gets ignored until it hides a real one.
#[cfg(not(target_arch = "wasm32"))]
use crate::device::LimitsProfile;
#[cfg(not(target_arch = "wasm32"))]
use crate::stages::Stage4;
#[cfg(not(target_arch = "wasm32"))]
use snarkrs_groth16::{Backend, PreparedCircuit};

/// Where the time in `WgpuProver::prepare` went, in microseconds.
///
/// Kept per circuit rather than printed, so a caller can report it without re-running the
/// preparation to time it. `G16_WGPU_PREPARE=1` prints it as well.
#[derive(Clone, Copy, Debug, Default)]
pub struct CircuitCost {
    /// [`HStages::new`]: three shader modules, the CSR, both twiddle tables and the coset
    /// powers.
    pub stages_us: u64,
    /// The five base vectors repacked from ark's 72 and 136 byte affines and uploaded.
    pub bases_us: u64,
    pub total_us: u64,
}

/// One device, one queue, and the three MSM shader modules, built once per process.
///
/// Cloning is not offered: what makes this expensive is the pipeline compiles hanging off it,
/// and `Self::prepare` hands them to every circuit through an `Arc` rather than duplicating
/// anything.
pub struct WgpuProver {
    device: Arc<WgpuBackend>,
    msm: Arc<MsmBatch>,
    work: Work,
    /// The pool B in G2 runs on beside the device, or `None` to run it on the device. See
    /// `cpu_g2_pool`.
    #[cfg(not(target_arch = "wasm32"))]
    cpu_g2: Option<Arc<rayon::ThreadPool>>,
    /// The share of B in G2 every circuit of this prover gives the device, pinned; see
    /// [`Self::pin_g2_share`].
    #[cfg(not(target_arch = "wasm32"))]
    g2_pin: Arc<G2Pin>,
}

impl WgpuProver {
    /// Opens an adapter and a device at the profile named by `G16_WGPU_LIMITS`, which
    /// defaults to the **browser floor** and not this adapter's own limits.
    ///
    /// That default is the point of the crate and it costs throughput: `Raised` on this M2
    /// Max is 4 GiB of storage binding against 128 MiB and 32 KiB of workgroup storage
    /// against 16 KiB. A kernel that only fits the raised profile is a kernel that fails in a
    /// stock browser, and native `cargo test` will not notice, so the number this backend
    /// reports by default is the one a browser could reproduce.
    ///
    /// Fails rather than falling back to anything. A benchmark that quietly measures a
    /// different backend is worse than no number at all.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, ProveError> {
        Self::with_profile(LimitsProfile::from_env()?)
    }

    /// [`Self::new`] with MSMs whose cost follows the key and not the witness, so proving
    /// time, buffer sizes and dispatch geometry do not reveal how many witness entries are
    /// zero or one; see [`Work::Constant`].
    ///
    /// What stays witness dependent, on the device: which bucket a digit lands in. That is
    /// the digit pipeline's atomics, which contend by occupancy, and the addresses the
    /// accumulation's and the fold's stores land on. Every other decision in the
    /// accumulation (`msm_segmented_constant_*`), the fold (`msm_fold_*`) and the reduce
    /// (`msm_reduce_constant_*`) is a select on the entry rather than a branch, every
    /// addition is a complete one (`gen::points::proj_ops`), and every thread stores once
    /// per entry, so the instruction stream, the loads, the stores and the field products
    /// of every thread are the key's. The one branch left picks the buffer a store goes
    /// to, because WGSL has no select over pointers into two buffers; both arms store the
    /// same bytes. `tests/constant_work.rs::constant_work_phase_flatness` at 2^18 (c = 13,
    /// 20 windows, 2048 slices a window, 12 interleaved reps after 2 warm, load 2.75 at the
    /// start), medians across zeros, ones, bits, dense, one dense value everywhere and
    /// small: the accumulation 42.87 to 43.16 ms in G1 and 165.3 to 166.0 in G2, the fold
    /// 5.92 to 6.15 and 23.3 to 24.3, the reduce 19.02 to 19.04 and 24.9 to 25.8; the
    /// digit pipeline 0.74 (zeros, small) to 1.96 (one value) in G1, which is the atomics.
    /// On the host: the identity tests inside the combine's few dozen curve additions, as
    /// on the CPU backend. Stages 0 to 4 were fixed-shape already: the gather multiplies
    /// every term and the field prelude reduces with `select`.
    ///
    /// Priced warm on the M2 Max at the floor profile, interleaved rounds against the
    /// variable path and against the constant-work kernels before the select-only
    /// accumulation (load 2.7 to 3.2 at the start of each round): keccak256, 10 reps x 4
    /// rounds, 493 to 506 ms (MSM stage 473 to 482) against 96 variable (5.2x) and 519 to
    /// 521 before; anon-aadhaar, 4 reps x 3 rounds, 2253 to 2286 against 781 to 792
    /// variable (2.9x) and 2262 to 2325 before. The variable path itself is unchanged
    /// (keccak256 96 to 97 ms either way, anon-aadhaar 781 to 798). js_16x16_d32 and
    /// rsa2048 were last priced with the shortcut accumulation, at +55% and 3.5x. Steeper
    /// than Metal's 4.2x because the constant-work kernels are all curve arithmetic, where
    /// WGSL is behind MSL, and the bit-heavy circuits' G2 job goes from a few hundred
    /// scalars to the size of H's.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn constant_work() -> Result<Self, ProveError> {
        let mut prover = Self::new()?;
        prover.work = Work::Constant;
        Ok(prover)
    }

    /// Native only: opening a device is async and blocking a browser's only thread on it
    /// hangs the tab. The browser opens the device with `.await` in `crate::wasm`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_profile(profile: LimitsProfile) -> Result<Self, ProveError> {
        let device = pollster::block_on(WgpuBackend::with_profile(profile))?;
        Self::with_device(Arc::new(device))
    }

    /// Same, on a device the caller already opened. `tests/proof.rs` uses it to share one
    /// adapter across every artifact in a binary, which is 5 fewer device creations.
    pub fn with_device(device: Arc<WgpuBackend>) -> Result<Self, ProveError> {
        Self::with_device_and_work(device, Work::Variable)
    }

    /// Same, with the work mode chosen. The three MSM modules carry both modes, so a
    /// constant-work prover and a variable one on the same device compile nothing twice.
    pub fn with_device_and_work(device: Arc<WgpuBackend>, work: Work) -> Result<Self, ProveError> {
        let start = Instant::now();
        let msm = MsmBatch::new(&device)?;
        let cost = msm.cost();
        if std::env::var_os("G16_WGPU_PREPARE").is_some() {
            eprintln!(
                "wgpu backend: {} MSM modules, {} pipelines, {} us of naga and {} us of \
                 pipeline creation, {} us wall",
                cost.modules,
                cost.pipelines,
                cost.module_us,
                cost.pipeline_us,
                start.elapsed().as_micros(),
            );
        }
        Ok(Self {
            #[cfg(not(target_arch = "wasm32"))]
            cpu_g2: cpu_g2_pool(&device)?,
            #[cfg(not(target_arch = "wasm32"))]
            g2_pin: Arc::new(G2Pin::from_env()?),
            device,
            msm: Arc::new(msm),
            work,
        })
    }

    pub fn device(&self) -> &Arc<WgpuBackend> {
        &self.device
    }

    pub fn work(&self) -> Work {
        self.work
    }

    /// Whether [`PreparedCircuit::h_and_msms`] runs B in G2 on the CPU beside the device,
    /// which leaves the MSM batch of a proof one G2 job short.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn b_g2_on_cpu(&self) -> bool {
        self.cpu_g2.is_some()
    }

    /// Holds the part of B in G2 the device takes beside the CPU at `share` of the query,
    /// 0 to 1, in every circuit of this prover, until called with `None`, which hands it
    /// back to the steering (`G2Split`). `G16_WGPU_G2_SHARE`, in thousandths, pins it from
    /// the start. Without the CPU pool ([`Self::b_g2_on_cpu`]) the device has all of it
    /// whatever this says.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn pin_g2_share(&self, share: Option<f64>) {
        self.g2_pin.set(share);
    }

    /// The shared MSM pipelines, for a report. `tests/proof.rs` reads
    /// [`MsmBatch::last_readback_bytes`] through it, which is the only way to hold this
    /// backend's per-proof readback to [`crate::points::SUB_MSM_READBACK_G1`] and
    /// [`crate::points::SUB_MSM_READBACK_G2`] from outside.
    pub fn msm(&self) -> &MsmBatch {
        &self.msm
    }
}

/// Native only, because `prepare` hands back a `Box<dyn PreparedCircuit>` and that trait is
/// synchronous. The browser builds a [`WgpuCircuit`] directly; see `crate::wasm`.
#[cfg(not(target_arch = "wasm32"))]
impl Backend for WgpuProver {
    fn name(&self) -> &'static str {
        "wgpu"
    }

    fn prepare(&self, pk: ProvingKey) -> Result<Box<dyn PreparedCircuit>, ProveError> {
        let _gpu = self.device.exclusive();
        let mut circuit = WgpuCircuit::with_work(
            Arc::clone(&self.device),
            Arc::clone(&self.msm),
            pk,
            self.work,
        )?;
        circuit.cpu_g2 = self.cpu_g2.clone().map(|pool| G2Split {
            pool,
            pin: Arc::clone(&self.g2_pin),
            share: AtomicUsize::new(0),
            aim: Mutex::new(G2Aim::default()),
            tail_live: Mutex::new(None),
        });
        // The key lands in a sealed submission of its own, and one the GPU cut short is
        // uploaded again: see `WgpuCircuit::key_landed`.
        let mut first = true;
        retry_aborted("the key upload", &mut StageTimings::default(), |_| {
            if !first {
                circuit.reupload()?;
            }
            first = false;
            pollster::block_on(circuit.key_landed())
        })?;
        circuit.release_host_key();
        Ok(Box::new(circuit))
    }
}

/// A key whose witness-independent data is device resident: the CSR, both twiddle tables, the
/// coset powers and all five base vectors.
///
/// # Concurrency
///
/// Nothing here is mutated by a proof. The per-proof scratch is pooled behind two mutexes,
/// one owned by [`HStages`] and one by [`MsmBatch`], so two concurrent proofs cannot be
/// handed the same buffer. What they *would* share is the device's single uncaptured-error
/// slot and the device-wide `onSubmittedWorkDone` fence, so both `compute_h` and `msms` hold
/// [`WgpuBackend::exclusive`] for their whole GPU section. Concurrent proofs against one
/// circuit are therefore correct and serialised rather than parallel, which is what that
/// method's doc comment argues is the only honest option on one queue.
pub struct WgpuCircuit {
    pk: ProvingKey,
    device: Arc<WgpuBackend>,
    msm: Arc<MsmBatch>,
    stages: HStages,
    a_bases: G1Bases,
    b_g1_bases: G1Bases,
    b_g2_bases: G2Bases,
    l_bases: G1Bases,
    h_bases: G1Bases,
    /// The positions of the A query, and of the B query in either group, that are not at
    /// infinity, when [`live_index`] found enough that are to sort A and B apart.
    a_live: Option<Live>,
    b_live: Option<Live>,
    /// Per position, 1 if A's live index holds it and 2 if B's does, a query without an
    /// index holding every position. Empty when neither has one.
    live_in: Vec<u8>,
    cost: CircuitCost,
    /// What [`PreparedCircuit::msms`] proves under; the browser chooses per call instead.
    work: Work,
    /// Set by [`Self::release_host_key`].
    host_released: bool,
    /// Where [`PreparedCircuit::h_and_msms`] runs B in G2 beside the device, and how it
    /// splits it; see `cpu_g2_pool` and `G2Split`. The host keeps `pk.b_g2_query` when it
    /// is set.
    #[cfg(not(target_arch = "wasm32"))]
    cpu_g2: Option<G2Split>,
}

impl WgpuCircuit {
    /// Uploads everything witness independent. `pub` because `crate::wasm` builds a circuit
    /// without going through `Backend::prepare`, whose return type is a boxed
    /// `PreparedCircuit` and therefore native only.
    pub fn new(
        device: Arc<WgpuBackend>,
        msm: Arc<MsmBatch>,
        pk: ProvingKey,
    ) -> Result<Self, ProveError> {
        Self::with_work(device, msm, pk, Work::Variable)
    }

    /// Same, with the work mode `PreparedCircuit::msms` proves under.
    pub fn with_work(
        device: Arc<WgpuBackend>,
        msm: Arc<MsmBatch>,
        pk: ProvingKey,
        work: Work,
    ) -> Result<Self, ProveError> {
        // Shape checks first. `crate::batch` would reject an out-of-range job later, but by
        // then the message names buffer offsets rather than the section of the zkey that is
        // the wrong length, and the mismatch is a property of the key and not of the proof.
        let n_vars = pk.n_vars;
        for (name, got) in [
            ("a_query", pk.a_query.len()),
            ("b_g1_query", pk.b_g1_query.len()),
            ("b_g2_query", pk.b_g2_query.len()),
        ] {
            if got != n_vars {
                return Err(bad(format!("{name} has {got} bases, n_vars is {n_vars}")));
            }
        }
        // A gnark key's H query is not snarkjs' odd-coset basis, and this backend's stage 9
        // only computes that one.
        if pk.h_basis != snarkrs_formats::HBasis::SnarkjsOddCoset {
            return Err(bad(format!(
                "the key's H basis is {:?}, which only the CPU backend proves",
                pk.h_basis
            )));
        }
        if pk.h_query.len() != pk.domain_size {
            return Err(bad(format!(
                "h_query has {} bases, domain size is {}",
                pk.h_query.len(),
                pk.domain_size
            )));
        }
        let want_l = n_vars
            .checked_sub(pk.n_public + 1)
            .ok_or_else(|| bad(format!("n_public {} exceeds n_vars {n_vars}", pk.n_public)))?;
        if pk.l_query.len() != want_l {
            return Err(bad(format!(
                "l_query has {} bases, the private witness is {want_l} long",
                pk.l_query.len()
            )));
        }

        let (stages, bases, live, cost) = Self::upload(&device, &pk)?;
        Ok(Self {
            pk,
            device,
            msm,
            stages,
            a_bases: bases.0,
            b_g1_bases: bases.1,
            b_g2_bases: bases.2,
            l_bases: bases.3,
            h_bases: bases.4,
            live_in: live_in(n_vars, &live),
            a_live: live.0,
            b_live: live.1,
            cost,
            work,
            host_released: false,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_g2: None,
        })
    }

    /// The device-resident half of a circuit: stages 0 to 4's modules and tables, then the
    /// five base vectors and the live indices of A and B. The uploads are queued here and
    /// land with the next submission; [`Self::key_landed`] is that submission.
    #[allow(clippy::type_complexity)]
    fn upload(
        device: &WgpuBackend,
        pk: &ProvingKey,
    ) -> Result<
        (
            HStages,
            (G1Bases, G1Bases, G2Bases, G1Bases, G1Bases),
            (Option<Live>, Option<Live>),
            CircuitCost,
        ),
        ProveError,
    > {
        let t_all = Instant::now();
        // Stages 0 to 4, including the three shader modules. This also validates the key the
        // way the CPU backend does (power-of-two domain, CSR row count, every signal index
        // below n_vars), so a bad key is an error here rather than an out-of-range GPU read
        // later.
        let t0 = Instant::now();
        let stages = HStages::new(device, pk)?;
        let stages_us = t0.elapsed().as_micros() as u64;

        let t1 = Instant::now();
        let a_bases = G1Bases::upload(device, &pk.a_query)?;
        let b_g1_bases = G1Bases::upload(device, &pk.b_g1_query)?;
        let b_g2_bases = G2Bases::upload(device, &pk.b_g2_query)?;
        let l_bases = G1Bases::upload(device, &pk.l_query)?;
        let h_bases = G1Bases::upload(device, &pk.h_query)?;
        let a_live = live_index(device, pk.n_vars, |i| !pk.a_query[i].is_zero())?;
        let b_live = live_index(device, pk.n_vars, |i| {
            !(pk.b_g1_query[i].is_zero() && pk.b_g2_query[i].is_zero())
        })?;
        let bases_us = t1.elapsed().as_micros() as u64;

        let cost = CircuitCost {
            stages_us,
            bases_us,
            total_us: t_all.elapsed().as_micros() as u64,
        };
        if std::env::var_os("G16_WGPU_PREPARE").is_some() {
            eprintln!(
                "wgpu prepare: stages {} us, bases {} us ({} MB), total {} us (domain {}, \
                 n_vars {})",
                cost.stages_us,
                cost.bases_us,
                (a_bases.bytes()
                    + b_g1_bases.bytes()
                    + b_g2_bases.bytes()
                    + l_bases.bytes()
                    + h_bases.bytes())
                    / 1_000_000,
                cost.total_us,
                pk.domain_size,
                pk.n_vars,
            );
        }
        Ok((
            stages,
            (a_bases, b_g1_bases, b_g2_bases, l_bases, h_bases),
            (a_live, b_live),
            cost,
        ))
    }

    /// Submits the key's queued uploads under a [`Seal`] and refuses a submission the GPU
    /// cut short, as `ProveError::Device` with [`crate::readback::is_aborted`] true.
    ///
    /// # Why the key needs a submission of its own
    ///
    /// `queue.write_buffer` only queues a copy, and wgpu flushes every queued copy at the
    /// head of the next submission. Without this, the next submission is the first proof's
    /// stages 0 to 4, so that submission carries 112 MB of key (`railgun-13x01`) in front
    /// of its pass, and a kill anywhere in it leaves the token missing and the retry
    /// re-uploading the witness and the parameters and nothing else: the key stays as the
    /// cut copy left it, every later token is present, and the proof is wrong. In about
    /// 900 `snarkrs groth16 prove` calls under load, each a fresh process, all 3 whose
    /// first submission was refused proved wrong (BUG-33), while 30 stage 0-4 refusals in
    /// one process with the key long resident retried exactly; `tests/abort_probe.rs` over
    /// 1,200 fresh circuits under the same load had 14 first submissions refused, and the 4
    /// that then proved wrong had `H` zero at every entry and all five MSMs wrong, which is
    /// a gather over a CSR and MSMs over bases the cut copy never delivered. The epoch's
    /// copy is the last one queued, so a blit encoder cut anywhere before it leaves the
    /// token missing and this refuses it; `WgpuProver::prepare` then uploads the key
    /// again.
    pub async fn key_landed(&self) -> Result<(), ProveError> {
        let seal = Seal::new(&self.device, "g16 key upload")?;
        let mut enc =
            self.device
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("g16 key upload"),
                });
        let sealed = seal.close(&self.device, &mut enc);
        self.device.submit([enc.finish()]);
        self.device.wait_for_submitted_work().await?;
        if let Some(e) = self.device.take_error() {
            return Err(self
                .device
                .fault(format!("device error uploading the key: {e}")));
        }
        seal.verify(sealed).await
    }

    /// Queues the key's uploads again, into fresh buffers, after [`Self::key_landed`]
    /// refused them.
    pub fn reupload(&mut self) -> Result<(), ProveError> {
        if self.host_released {
            return Err(bad("the key's host copy was released after it landed"));
        }
        let (stages, bases, live, cost) = Self::upload(&self.device, &self.pk)?;
        self.stages = stages;
        self.a_bases = bases.0;
        self.b_g1_bases = bases.1;
        self.b_g2_bases = bases.2;
        self.l_bases = bases.3;
        self.h_bases = bases.4;
        self.live_in = live_in(self.pk.n_vars, &live);
        self.a_live = live.0;
        self.b_live = live.1;
        self.cost = cost;
        Ok(())
    }

    /// Releases the host coefficients and the five queries, which every later read takes
    /// from the device. Call it once [`Self::key_landed`] has accepted the upload: after
    /// it, [`Self::reupload`] refuses. Released rather than dropped, for the reason
    /// [`snarkrs_groth16::malloc::release`] gives.
    pub fn release_host_key(&mut self) {
        let pk = &mut self.pk;
        let Coefficients {
            row_ptr,
            signal,
            value_id,
            values,
        } = std::mem::replace(
            &mut pk.coeffs,
            Coefficients {
                row_ptr: Default::default(),
                signal: Default::default(),
                value_id: Default::default(),
                values: Vec::new(),
            },
        );
        row_ptr
            .into_iter()
            .chain(signal)
            .chain(value_id)
            .for_each(release);
        release(values);
        release(std::mem::take(&mut pk.a_query));
        release(std::mem::take(&mut pk.b_g1_query));
        #[cfg(not(target_arch = "wasm32"))]
        let keep_b_g2 = self.cpu_g2.is_some();
        #[cfg(target_arch = "wasm32")]
        let keep_b_g2 = false;
        if !keep_b_g2 {
            release(std::mem::take(&mut pk.b_g2_query));
        }
        release(std::mem::take(&mut pk.l_query));
        release(std::mem::take(&mut pk.h_query));
        self.host_released = true;
    }

    /// What `WgpuProver::prepare` cost for this key.
    pub fn prepare_cost(&self) -> CircuitCost {
        self.cost
    }

    /// Device bytes this key holds resident: the five base vectors and the live indices.
    pub fn base_bytes(&self) -> u64 {
        self.a_bases.bytes()
            + self.b_g1_bases.bytes()
            + self.b_g2_bases.bytes()
            + self.l_bases.bytes()
            + self.h_bases.bytes()
            + self.a_live.as_ref().map_or(0, Live::bytes)
            + self.b_live.as_ref().map_or(0, Live::bytes)
    }

    pub fn stages(&self) -> &HStages {
        &self.stages
    }

    /// The retained key data, with the same contract as
    /// [`snarkrs_groth16::PreparedCircuit::key`]. Inherent because that trait is native only
    /// and stage 11 in the browser needs it.
    ///
    /// The bulk coefficients and queries are empty after [`Self::release_host_key`], which
    /// `WgpuProver::prepare` calls once the key has landed.
    pub fn key(&self) -> &ProvingKey {
        &self.pk
    }

    pub fn n_vars(&self) -> usize {
        self.pk.n_vars
    }

    pub fn n_public(&self) -> usize {
        self.pk.n_public
    }

    pub fn domain_size(&self) -> usize {
        self.pk.domain_size
    }

    pub fn msm(&self) -> &MsmBatch {
        &self.msm
    }

    pub fn work(&self) -> Work {
        self.work
    }

    /// Stages 0 to 4 with stage 4's implementation chosen, for the test that runs both.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_h_with(
        &self,
        witness: &[Fr],
        mode: Stage4,
        t: &mut StageTimings,
    ) -> Result<HPoly, ProveError> {
        let _gpu = self.device.exclusive();
        pollster::block_on(self.stages.compute_h_with(&self.device, witness, mode, t))
    }

    /// Stages 0 to 4, awaited. The real implementation behind `PreparedCircuit::compute_h`.
    ///
    /// **Takes no lock, and the caller must.** [`crate::device::WgpuBackend::exclusive`] is
    /// what makes two concurrent proofs on one device produce right answers, and its own doc
    /// comment requires it to be held at the synchronous boundary rather than inside an
    /// `async fn`, so that no `MutexGuard` is live across an `.await` and these futures stay
    /// `Send`. The `PreparedCircuit` impl below takes it; the browser worker in
    /// `crate::wasm` runs one proof at a time by protocol and refuses a second instead.
    pub async fn compute_h_async(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<HPoly, ProveError> {
        self.stages.compute_h(&self.device, witness, t).await
    }

    fn check_witness(&self, witness: &[Fr]) -> Result<(), ProveError> {
        if witness.len() != self.pk.n_vars {
            return Err(ProveError::WitnessLength {
                got: witness.len(),
                want: self.pk.n_vars,
            });
        }
        Ok(())
    }
}

/// Scalars that are neither 0 nor 1, and scalars that are 1, over the positions each of the
/// three witness sorts holds.
///
/// One pass rather than two, and it is the only host work `msms` does on the witness: the
/// limbs are already on the device from stage 0. `crate::msm::DigitPlan` sizes both the
/// window width and `cap` from the first count, and `cap` bounds a storage write that WebGPU
/// drops in silence when it goes out of range, so **an undercount loses entries with no
/// error anywhere**. Counting rather than estimating is not optional. At 140,824 variables
/// this is about 0.2 ms. The ones are what says whether a sort keeps them; see
/// [`crate::batch::Source::Device`].
///
/// `a` and `b` count among the positions A's live index holds and among those B's does,
/// which is what a sort over either sizes itself from: `live_in[i]` is 1 for a position in
/// A's, 2 for one in B's, and both are the whole witness's count where it is empty.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    general: u32,
    ones: u32,
}

struct WitnessCounts {
    a: Counts,
    b: Counts,
    private: Counts,
}

fn witness_counts(witness: &[Fr], private_from: usize, live_in: &[u8]) -> WitnessCounts {
    let (mut a, mut b, mut private) = (Counts::default(), Counts::default(), Counts::default());
    for (i, x) in witness.iter().enumerate() {
        if x.is_zero() {
            continue;
        }
        let one = u32::from(x.is_one());
        let live = live_in.get(i).copied().unwrap_or(3);
        for (c, here) in [
            (&mut a, live & 1 != 0),
            (&mut b, live & 2 != 0),
            (&mut private, i >= private_from),
        ] {
            if here {
                c.ones += one;
                c.general += 1 - one;
            }
        }
    }
    WitnessCounts { a, b, private }
}

/// Which part of B in G2 [`WgpuCircuit::msms_on_device`] runs.
enum G2Job {
    /// All of it, in the witness sort with A and B in G1.
    Whole,
    /// The query from `from` on, as a group of its own over `live`, B's live index from
    /// `from` on and counted from it, when B has one; none of it when `from` is `n_vars`.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Tail { from: u32, live: Option<Arc<Live>> },
}

/// One base in this many at infinity is where a query gets a [`Live`] index, and A and B a
/// counting sort each.
///
/// Low, because the second sort costs nothing that shows and the positions at infinity can
/// hold most of the general scalars: 3.0% of `rsa2048`'s A query and 2.6% of its B query
/// are at infinity, under 85% and 79% of the witness's 5,254 general scalars, and the two
/// indices take its proof from 159.9 ms to 140.0 in native wgpu. An index is 4 bytes a
/// live position on the device and again on the host.
const LIVE_ONE_IN: usize = 64;

/// The index of the `n` positions `live_at` holds for, or `None` when fewer than one in
/// [`LIVE_ONE_IN`] of them is at infinity.
fn live_index(
    device: &WgpuBackend,
    n: usize,
    live_at: impl Fn(usize) -> bool,
) -> Result<Option<Live>, ProveError> {
    let dead = (0..n).filter(|&i| !live_at(i)).count();
    if dead * LIVE_ONE_IN < n.max(1) {
        return Ok(None);
    }
    let pos = (0..n).filter(|&i| live_at(i)).map(|i| i as u32).collect();
    Live::upload(device, pos).map(Some)
}

/// [`WgpuCircuit`]'s `live_in`, from the two indices.
fn live_in(n: usize, live: &(Option<Live>, Option<Live>)) -> Vec<u8> {
    if live.0.is_none() && live.1.is_none() {
        return Vec::new();
    }
    let mut out = vec![0u8; n];
    for (bit, live) in [(1u8, &live.0), (2u8, &live.1)] {
        match live {
            Some(live) => {
                for &i in live.positions() {
                    out[i as usize] |= bit;
                }
            }
            None => out.iter_mut().for_each(|x| *x |= bit),
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
impl PreparedCircuit for WgpuCircuit {
    /// Always [`crate::stages::TAG`] ("wgpu"), and that is a claim about what ran: no stage
    /// in this backend has a CPU fallback, so the name cannot be describing a proof the CPU
    /// did. B in G2 beside the device (`cpu_g2_pool`) is part of the schedule, not a
    /// fallback.
    fn backend_name(&self) -> &'static str {
        crate::stages::TAG
    }
    fn n_vars(&self) -> usize {
        self.pk.n_vars
    }
    fn n_public(&self) -> usize {
        self.pk.n_public
    }
    fn domain_size(&self) -> usize {
        self.pk.domain_size
    }
    fn key(&self) -> &ProvingKey {
        &self.pk
    }

    fn compute_h(&self, witness: &[Fr], t: &mut StageTimings) -> Result<HPoly, ProveError> {
        let _gpu = self.device.exclusive();
        retry_aborted("stages 0 to 4", t, |t| {
            pollster::block_on(self.compute_h_async(witness, t))
        })
    }

    fn msms(
        &self,
        witness: &[Fr],
        h: &HPoly,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        // The guard first, then the clock, and the order is the whole point. The reason is
        // the long comment in `msms_async`, which is where the clock starts.
        // No `retry_aborted` here: the batch retries each of its own submissions, which is
        // shorter than the stage (`crate::batch`).
        let _gpu = self.device.exclusive();
        pollster::block_on(self.msms_async(witness, h, t))
    }

    fn h_to_host(&self, h: &HPoly) -> Option<Vec<Fr>> {
        let _gpu = self.device.exclusive();
        pollster::block_on(self.h_to_host_async(h))
    }

    /// Stages 0 to 9 with B in G2 on `cpu_g2_pool`'s threads while the device runs
    /// everything else, from the start of stage 0: B in G2 reads only the witness. The
    /// other four MSMs and `H` are the device's as in [`Self::msms`]. Without the pool,
    /// the default sequence.
    ///
    /// The device also takes the end of the B query when the CPU was the later of the two
    /// in the proofs before (`G2Split`), as its own G2 job after the other four, and the
    /// two parts are added.
    ///
    /// `msm_us` is the device's MSM section plus however long it then waited for the
    /// threads. Both parts are exact, so the proof is the same bit for bit whatever the
    /// split (`cpu_and_wgpu_proofs_are_bit_identical_at_pinned_blinders`,
    /// `a_share_of_b_in_g2_on_the_device_gives_the_same_proof`).
    fn h_and_msms(&self, witness: &[Fr], t: &mut StageTimings) -> Result<MsmOutputs, ProveError> {
        let Some(split) = &self.cpu_g2 else {
            let h = self.compute_h(witness, t)?;
            return self.msms(witness, &h, t);
        };
        self.check_witness(witness)?;
        let bases = &self.pk.b_g2_query;
        if bases.len() != witness.len() {
            return Err(bad(format!(
                "the host B-G2 query holds {} bases for {} witness entries",
                bases.len(),
                witness.len()
            )));
        }
        let share = split.share(witness.len(), self.work);
        let from = witness.len() - share;
        let tail = G2Job::Tail {
            from: from as u32,
            live: split.tail_live(&self.device, self.b_live.as_ref(), from)?,
        };
        std::thread::scope(|s| {
            let cpu = s.spawn(|| {
                let start = Instant::now();
                let sum = split.pool.install(|| match self.work {
                    Work::Constant => {
                        CpuMsm::constant_work().msm_g2(&bases[..from], &witness[..from])
                    }
                    Work::Variable => CpuMsm::new().msm_g2(&bases[..from], &witness[..from]),
                });
                (sum, start, Instant::now())
            });
            let gpu = self.compute_h(witness, t).and_then(|h| {
                let _gpu = self.device.exclusive();
                pollster::block_on(self.msms_on_device(witness, &h, self.work, tail, t))
            });
            let wait = Instant::now();
            let (sum, start, done) = cpu.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            let mut out = gpu?;
            t.msm_us += wait.elapsed().as_micros() as u64;
            if self.work == Work::Variable {
                split.steer(witness.len(), start, done, wait);
            }
            out.b_g2 += sum;
            Ok(out)
        })
    }
}

/// [`WgpuProver::pin_g2_share`]'s value: a share of the query as `f64` bits, or
/// [`G2Pin::NONE`].
#[cfg(not(target_arch = "wasm32"))]
struct G2Pin(AtomicU64);

#[cfg(not(target_arch = "wasm32"))]
impl G2Pin {
    const NONE: u64 = u64::MAX;

    fn from_env() -> Result<Self, ProveError> {
        let pin = Self(AtomicU64::new(Self::NONE));
        if let Ok(v) = std::env::var("G16_WGPU_G2_SHARE") {
            let permille = v
                .parse::<u16>()
                .ok()
                .filter(|p| *p <= 1000)
                .ok_or_else(|| {
                    bad(format!(
                    "G16_WGPU_G2_SHARE is {v:?}; it takes thousandths of the B query, 0 to 1000"
                ))
                })?;
            pin.set(Some(f64::from(permille) / 1000.0));
        }
        Ok(pin)
    }

    fn set(&self, share: Option<f64>) {
        let bits = share.map_or(Self::NONE, |s| s.clamp(0.0, 1.0).to_bits());
        self.0.store(bits, Ordering::Relaxed);
    }

    fn get(&self) -> Option<f64> {
        let bits = self.0.load(Ordering::Relaxed);
        (bits != Self::NONE).then(|| f64::from_bits(bits))
    }
}

/// How one circuit splits B in G2 between the CPU pool and the device: the pool takes the
/// query up to the share the device has this proof, and the device the rest, as its own
/// G2 job behind the other four (`G2Job::Tail`).
///
/// On a quiet M2 Max the pool is done well before the device and the share stays at none,
/// so the proof is what it was before the split existed. Under another process's CPU load
/// the pool was the long pole: js_16x16_d32's device waited 78 to 114 ms for it. So, as
/// `snarkrs-metal`'s `G2Tail` does, each proof moves the share towards the one where the
/// two finish together ([`G2Aim::after`]). The whole B query is on the device already, so
/// unlike Metal's the share may reach all of it, and the step is larger
/// ([`G2_STEER_CLAMP`]) to get there in a few proofs. Variable work only: the share follows
/// the clock and so the witness, which constant work must not show.
#[cfg(not(target_arch = "wasm32"))]
struct G2Split {
    pool: Arc<rayon::ThreadPool>,
    pin: Arc<G2Pin>,
    /// How many bases at the end of the query the next proof gives the device.
    share: AtomicUsize,
    aim: Mutex<G2Aim>,
    /// The device job's live index for the share it was built at, as `(from, index)`.
    tail_live: Mutex<Option<(usize, Arc<Live>)>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl G2Split {
    /// The bases at the end of the `n` the device takes this proof.
    fn share(&self, n: usize, work: Work) -> usize {
        if work == Work::Constant {
            return 0;
        }
        match self.pin.get() {
            Some(share) => ((share * n as f64).round() as usize).min(n),
            None => self.share.load(Ordering::Relaxed).min(n),
        }
    }

    /// The live index of B's positions from `from` on, counted from `from`, when the
    /// circuit has one: the device job sorts only bases not at infinity, as the whole B
    /// query's does. Built once per share and kept.
    fn tail_live(
        &self,
        device: &WgpuBackend,
        b_live: Option<&Live>,
        from: usize,
    ) -> Result<Option<Arc<Live>>, ProveError> {
        let Some(b_live) = b_live else {
            return Ok(None);
        };
        let mut kept = self.tail_live.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, live)) = kept.as_ref() {
            if *at == from {
                return Ok(Some(Arc::clone(live)));
            }
        }
        let pos = b_live.positions();
        let first = pos.partition_point(|&p| (p as usize) < from);
        let tail = pos[first..].iter().map(|&p| p - from as u32).collect();
        let live = Arc::new(Live::upload(device, tail)?);
        *kept = Some((from, Arc::clone(&live)));
        Ok(Some(live))
    }

    /// Moves the share towards the one where the pool and the device finish together,
    /// from one proof: the pool had its part of the `n` from `start` to `done`, and the
    /// device's last result was in hand at `gpu_done`. A pinned share does not move.
    fn steer(&self, n: usize, start: Instant, done: Instant, gpu_done: Instant) {
        if self.pin.get().is_some() {
            return;
        }
        let cpu = done.duration_since(start).as_secs_f64();
        if cpu <= 0.0 {
            return;
        }
        let late = if done >= gpu_done {
            done.duration_since(gpu_done).as_secs_f64()
        } else {
            -gpu_done.duration_since(done).as_secs_f64()
        };
        let mut aim = self.aim.lock().unwrap_or_else(|e| e.into_inner());
        *aim = aim.after(n, late / cpu);
        let grid = (n / G2_SHARE_GRID).max(1);
        let share = ((aim.at / grid as f64).round() as usize * grid).min(n);
        if std::env::var_os("G16_WGPU_G2_TRACE").is_some() {
            eprintln!(
                "[g2] pool {:.2} ms, done {:+.2} ms after the device: share {share} of {n}",
                cpu * 1e3,
                late * 1e3,
            );
        }
        self.share.store(share, Ordering::Relaxed);
    }
}

/// Where [`G2Split::steer`] is: the share it aims at, in bases and before the grid, and
/// how late the pool was in the proof before, as [`Self::after`] takes it.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct G2Aim {
    at: f64,
    late: f64,
}

#[cfg(not(target_arch = "wasm32"))]
impl G2Aim {
    /// The aim after one more proof over a query of `n`: `late` is how long after the
    /// device's last result the pool finished, over how long the pool ran. It moves only
    /// when this proof and the one before agree on which of the two finished last, by
    /// [`G2_STEER_GAIN`] of the query per unit of `late` and by no more than
    /// [`G2_STEER_CLAMP`] of it, so one proof another process held up moves it no further
    /// than an ordinary late one. `snarkrs-metal`'s `G2Aim::after` gives the reasons. A
    /// proof within [`G2_STEER_DEAD`] of even counts as even.
    fn after(self, n: usize, late: f64) -> Self {
        let late = if late.abs() < G2_STEER_DEAD {
            0.0
        } else {
            late
        };
        let at = if late * self.late > 0.0 {
            let step = late.clamp(-G2_STEER_CLAMP, G2_STEER_CLAMP);
            (self.at + G2_STEER_GAIN * n as f64 * step).clamp(0.0, n as f64)
        } else {
            self.at
        };
        Self { at, late }
    }
}

/// Steps of [`G2Split`]'s share across the query.
#[cfg(not(target_arch = "wasm32"))]
const G2_SHARE_GRID: usize = 64;
/// How much of the query one proof moves the aim by, per unit of [`G2Aim::after`]'s `late`.
#[cfg(not(target_arch = "wasm32"))]
const G2_STEER_GAIN: f64 = 0.2;
/// The `late` under which a proof counts as even. A share the device takes costs it a sort
/// and a G2 point stage of their own, and under light load (12 spinning threads) a steering
/// without it settled at 6 to 9% of js_16x16_d32's query with the pool still 10 to 50 ms
/// late, and the proof slower than at none.
#[cfg(not(target_arch = "wasm32"))]
const G2_STEER_DEAD: f64 = 0.1;
/// The most `late` one proof is taken at, either way: 5% of the query a proof at most.
#[cfg(not(target_arch = "wasm32"))]
const G2_STEER_CLAMP: f64 = 0.25;

/// The pool [`PreparedCircuit::h_and_msms`] runs B in G2 on, or `None` to keep it on the
/// device. `G16_WGPU_CPU_G2=1` or `0` forces it; otherwise it is on for every adapter that
/// is not a discrete GPU, with one thread fewer than the machine has so the thread driving
/// the device keeps a core.
///
/// B in G2 is the costliest job per entry on the device (30 against 7 ns, `crate::batch`)
/// and WGSL multiplies at 44% of what MSL does on the same M2 Max, so the CPU is about as
/// fast at it as this backend's device and takes it off the device's critical path, as
/// `snarkrs-metal` does with its own B in G2. A discrete GPU is the case OPT-20 priced the
/// other way (a T4 about ten times the CPU), so it keeps the job. Native only: the browser
/// has one thread.
#[cfg(not(target_arch = "wasm32"))]
fn cpu_g2_pool(device: &WgpuBackend) -> Result<Option<Arc<rayon::ThreadPool>>, ProveError> {
    let on = match std::env::var("G16_WGPU_CPU_G2").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        Ok(v) => {
            return Err(bad(format!(
                "G16_WGPU_CPU_G2 is {v:?}; it takes 1 (B in G2 on the CPU) or 0 (on the device)"
            )))
        }
        Err(_) => device.adapter_info().device_type != wgpu::DeviceType::DiscreteGpu,
    };
    if !on {
        return Ok(None);
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .saturating_sub(1)
        .max(1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("wgpu-b-g2-{i}"))
        .build()
        .map(|p| Some(Arc::new(p)))
        .map_err(|e| bad(format!("the B-G2 thread pool did not start: {e}")))
}

/// Attempts at stages 0 to 4 when the GPU abandoned their submission, counting the first.
/// The same count and backoff as `snarkrs-metal`'s ceremony FFT and as `crate::batch` gives
/// each of the MSM submissions.
#[cfg(not(target_arch = "wasm32"))]
const ATTEMPTS: u32 = 4;

/// Runs `f`, and runs it again after a backoff when the GPU abandoned its submission.
///
/// An abandoned submission (`crate::readback::Seal`) is a scheduling event and not an
/// arithmetic one: macOS took the GPU back for the compositor. Stages 0 to 4 re-encode from
/// the witness upload, so a retry reads nothing half-written. `t` is restored between
/// attempts so a stage timing is the attempt that produced the answer. Native only, which
/// is why it sits on the synchronous `PreparedCircuit` impl and not on the `async fn`s the
/// browser awaits: there is no thread to sleep there, and the error reaches the page as it
/// is. Stages 5 to 9 are not wrapped in it: their pass was the one the kill landed on 75
/// times in 76, so `crate::batch` cuts it into short submissions and retries each on its
/// own, and a whole-stage retry on top would only multiply the attempts.
#[cfg(not(target_arch = "wasm32"))]
fn retry_aborted<T>(
    what: &str,
    t: &mut StageTimings,
    mut f: impl FnMut(&mut StageTimings) -> Result<T, ProveError>,
) -> Result<T, ProveError> {
    let before = *t;
    let mut attempt = 1;
    loop {
        match f(t) {
            Err(e) if is_aborted(&e) && attempt < ATTEMPTS => {
                let wait = std::time::Duration::from_millis(200 << attempt);
                eprintln!(
                    "wgpu: {what}: {e}; attempt {attempt} of {ATTEMPTS}, retrying in {} ms",
                    wait.as_millis()
                );
                *t = before;
                std::thread::sleep(wait);
                attempt += 1;
            }
            r => return r,
        }
    }
}

impl WgpuCircuit {
    /// Stages 5 to 9, awaited, under the circuit's own [`Work`]. The real implementation;
    /// the `PreparedCircuit::msms` above is `pollster::block_on` over this.
    pub async fn msms_async(
        &self,
        witness: &[Fr],
        h: &HPoly,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        self.msms_async_with(witness, h, self.work, t).await
    }

    /// Same, with the work mode chosen per call, which is how the browser worker asks for
    /// it: one circuit serves both modes there.
    ///
    /// Takes no lock, for the reason in [`Self::compute_h_async`]. The clock below still
    /// starts after the caller's guard is acquired, which is the ordering the long comment
    /// inside argues for.
    pub async fn msms_async_with(
        &self,
        witness: &[Fr],
        h: &HPoly,
        work: Work,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        self.msms_on_device(witness, h, work, G2Job::Whole, t).await
    }

    /// [`Self::msms_async_with`], with B in G2 over the whole query or the part `g2`
    /// names: the rest of the point is the caller's to add.
    async fn msms_on_device(
        &self,
        witness: &[Fr],
        h: &HPoly,
        work: Work,
        g2: G2Job,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        self.check_witness(witness)?;
        if h.len() != self.pk.domain_size {
            return Err(bad(format!(
                "h has {} entries, the domain size is {}",
                h.len(),
                self.pk.domain_size
            )));
        }
        // The guard first, then the clock, and the order is the whole point.
        //
        // `compute_h` starts its clock inside `HStages::compute_h_with`, which is after the
        // guard, so it reports this proof's own work. With the clock started first here,
        // `msms` reported this proof's work **plus** however long it waited behind another
        // proof: at `js_16x16_d32` that is 900 ms of somebody else's MSM landing in a number
        // this repo publishes as `msm_us`, and the two halves of one proof were measuring
        // different things. `WgpuBackend::exclusive` exists partly so that a stage timing
        // never contains another proof's GPU time, and taking the timestamp outside it gave
        // exactly that back. The wait is real and it is a cost of the guard, but it is not
        // MSM time and this field is what `bench/results/history.csv` records.
        //
        // Pinned by `tests/proof.rs::the_msm_stage_timing_is_not_charged_for_another_proofs
        // _gpu_section`, which holds the guard for 500 ms and requires the reported number
        // not to grow by it. Single-threaded proving, which is every benchmark in this repo,
        // is unaffected: the guard is uncontended and the two orderings differ by the lock
        // acquisition.
        //
        // The guard itself is the caller's, one stack frame up, so that it is not held across
        // an `.await`. Acquiring it there and starting the clock here keeps the ordering.
        let start = Instant::now();

        let private_from = self.pk.n_public + 1;
        // Under constant work nothing on the host looks at a scalar's value either: the
        // plans take `n`, and `None` is what says so.
        let (g_a, g_b, g_private) = match work {
            Work::Variable => {
                let n = witness_counts(witness, private_from, &self.live_in);
                (Some(n.a), Some(n.b), Some(n.private))
            }
            Work::Constant => (None, None, None),
        };
        let n_vars = self.pk.n_vars as u32;
        let l_len = self.l_bases.len() as u32;
        let domain = self.pk.domain_size as u32;

        // Four G1 jobs and one G2, in stage order, so the results come back as
        // [A, B-G2, B-G1, L, H] and `MsmOutputs` is filled positionally; with B-G2 over a
        // tail of the query they come back as [A, B-G1, L, H, B-G2], the tail last in a
        // group of its own because it covers other positions.
        let b_g2 = matches!(g2, G2Job::Whole);
        let mut witness_jobs = vec![Job::G1 {
            bases: &self.a_bases,
            base_off: 0,
        }];
        if b_g2 {
            witness_jobs.push(Job::G2 {
                bases: &self.b_g2_bases,
                base_off: 0,
            });
        }
        witness_jobs.push(Job::G1 {
            bases: &self.b_g1_bases,
            base_off: 0,
        });
        let l_jobs = [Job::G1 {
            bases: &self.l_bases,
            base_off: 0,
        }];
        let h_jobs = [Job::G1 {
            bases: &self.h_bases,
            base_off: 0,
        }];
        // The tail of B in G2, from `from` on, over its own live index when B has one. An
        // empty one, or an empty tail, is no job at all.
        let tail = match &g2 {
            G2Job::Tail { from, live } if *from < n_vars => match live {
                Some(l) if l.is_empty() => None,
                _ => Some((*from, live.as_deref())),
            },
            _ => None,
        };
        let tail_jobs = tail.map(|(from, _)| {
            [Job::G2 {
                bases: &self.b_g2_bases,
                base_off: from,
            }]
        });
        // Its general and ones among the positions it sorts, as `witness_counts` counts the
        // others.
        let tail_counts = match (tail, work) {
            (Some((from, live)), Work::Variable) => {
                let mut c = Counts::default();
                let at = |i: usize| &witness[from as usize + i];
                let mut add = |x: &Fr| {
                    if !x.is_zero() {
                        let one = u32::from(x.is_one());
                        c.ones += one;
                        c.general += 1 - one;
                    }
                };
                match live {
                    Some(l) => l.positions().iter().for_each(|&p| add(at(p as usize))),
                    None => (0..(n_vars - from) as usize).for_each(|i| add(at(i))),
                }
                Some(c)
            }
            _ => None,
        };
        // The sorts over the witness, as (jobs, general scalars and ones, live index). One
        // for all three jobs when neither query has an index; otherwise A's and B's apart,
        // each over its own live positions, because the two queries are at infinity in
        // different places. `g_a` and `g_b` are both the whole witness's count in the
        // first case.
        let (a_live, b_live) = (self.a_live.as_ref(), self.b_live.as_ref());
        let witness_sorts: Vec<(&[Job<'_>], Option<Counts>, Option<&Live>)> =
            if a_live.is_none() && b_live.is_none() {
                vec![(&witness_jobs, g_a, None)]
            } else {
                vec![
                    (&witness_jobs[..1], g_a, a_live),
                    (&witness_jobs[1..], g_b, b_live),
                ]
            };

        // The normal path: `H` is the buffer stage 4 wrote and the witness is the one stage 0
        // uploaded, so nothing crosses the host boundary and stage 9's scalars never exist in
        // host memory at all. `HPoly::require_handle` refuses a handle from another backend,
        // so a Metal handle reaching here is an error rather than a reinterpreted pointer.
        let handle = h.require_handle::<WgpuHandle>(crate::stages::TAG)?;
        let host_h = h.to_host();
        let (mont, mut groups) = match handle {
            Some(handle) => {
                if handle.len() != self.pk.domain_size {
                    return Err(bad(format!(
                        "device h holds {} entries, the domain size is {}",
                        handle.len(),
                        self.pk.domain_size
                    )));
                }
                self.msm
                    .observe_h(handle.len(), handle.gpu_us(), handle.fresh());
                let w = handle.witness_std();
                (
                    Some(MontConvert {
                        src: handle.witness_mont(),
                        dst: w,
                        n: n_vars,
                    }),
                    witness_sorts
                        .iter()
                        .map(|&(jobs, counts, live)| Group {
                            scalars: Source::Device {
                                buf: w,
                                general: counts.map(|c| c.general),
                                ones: counts.map(|c| c.ones),
                            },
                            scalar_off: 0,
                            n: n_vars,
                            jobs,
                            work,
                            live,
                        })
                        .chain([
                            Group {
                                scalars: Source::Device {
                                    buf: w,
                                    general: g_private.map(|c| c.general),
                                    ones: g_private.map(|c| c.ones),
                                },
                                // Section 8 covers the private wires only: witness[0] is the
                                // constant 1 and witness[1..=n_public] are the public inputs,
                                // which the verifier folds in through IC instead.
                                scalar_off: private_from as u32,
                                n: l_len,
                                jobs: &l_jobs,
                                work,
                                live: None,
                            },
                            Group {
                                scalars: Source::Device {
                                    buf: handle.h_std(),
                                    // Nobody on the host has seen these values, so the only safe
                                    // answer is "all of them are general". Overestimating costs a
                                    // wider window and a larger entry array; underestimating
                                    // loses entries in silence. See `crate::batch::Source`.
                                    general: None,
                                    ones: None,
                                },
                                scalar_off: 0,
                                n: domain,
                                jobs: &h_jobs,
                                work,
                                live: None,
                            },
                        ])
                        .collect::<Vec<_>>(),
                )
            }
            None => {
                // A `compute_h` from another backend. Not the proving path, and the only
                // thing it is really for is letting a test hold stages 5 to 9 to the CPU's
                // stages 0 to 4 without the device's own H in the way.
                let host_h = host_h.expect("require_handle returns None only for a host vector");
                (
                    None,
                    witness_sorts
                        .iter()
                        .map(|&(jobs, _, live)| Group {
                            scalars: Source::Host(witness),
                            scalar_off: 0,
                            n: n_vars,
                            jobs,
                            work,
                            live,
                        })
                        .chain([
                            Group {
                                scalars: Source::Host(witness),
                                scalar_off: private_from as u32,
                                n: l_len,
                                jobs: &l_jobs,
                                work,
                                live: None,
                            },
                            Group {
                                scalars: Source::Host(host_h),
                                scalar_off: 0,
                                n: domain,
                                jobs: &h_jobs,
                                work,
                                live: None,
                            },
                        ])
                        .collect::<Vec<_>>(),
                )
            }
        };

        if let (Some((from, live)), Some(jobs)) = (tail, tail_jobs.as_ref()) {
            groups.push(Group {
                scalars: match handle {
                    Some(handle) => Source::Device {
                        buf: handle.witness_std(),
                        general: tail_counts.map(|c| c.general),
                        ones: tail_counts.map(|c| c.ones),
                    },
                    None => Source::Host(witness),
                },
                scalar_off: from,
                n: n_vars - from,
                jobs,
                work,
                live,
            });
        }

        let out = self.msm.run(&self.device, mont, &groups).await?;
        let jobs = 4 + usize::from(b_g2) + usize::from(tail_jobs.is_some());
        if out.len() != jobs {
            return Err(bad(format!(
                "the MSM batch returned {} results for {jobs} jobs",
                out.len()
            )));
        }
        let g2 = usize::from(b_g2);
        let outputs = MsmOutputs {
            a_g1: out[0].g1()?,
            b_g2: if b_g2 {
                out[1].g2()?
            } else if tail_jobs.is_some() {
                out[4].g2()?
            } else {
                snarkrs_field::G2Projective::zero()
            },
            b_g1: out[1 + g2].g1()?,
            l_g1: out[2 + g2].g1()?,
            h_g1: out[3 + g2].g1()?,
        };
        // One batched submission for all five, so `msm_split` stays `None`.
        t.msm_us += start.elapsed().as_micros() as u64;
        Ok(outputs)
    }

    /// `H` copied down from the device, awaited. **Debugging only**: see
    /// [`snarkrs_groth16::PreparedCircuit::h_to_host`], whose native impl is `block_on` over this,
    /// and which the browser cannot use because every readback here is asynchronous.
    ///
    /// `None` only for another backend's device handle, rather than a guess at how to read
    /// somebody else's pointer. A host `HPoly` is copied straight out: [`Self::msms_async`]
    /// accepts one, so it reaches here whenever stages 0 to 4 ran elsewhere.
    pub async fn h_to_host_async(&self, h: &HPoly) -> Option<Vec<Fr>> {
        match h.require_handle::<WgpuHandle>(crate::stages::TAG) {
            Ok(Some(handle)) => handle.to_host(&self.device).await.ok(),
            Ok(None) => h.to_host().map(<[Fr]>::to_vec),
            Err(_) => None,
        }
    }

    /// Stages 5 to 9, one MSM at a time, for bisecting a device loss. Not a proving path.
    ///
    /// `msms_async` submits all five jobs in three groups, so when the device dies there is
    /// nothing to say which of them killed it. This runs exactly one and reports how long it
    /// took. It builds its own group rather than filtering that function's, so the proving
    /// path keeps no branch it does not need and cannot be broken by a change made for a
    /// bisection.
    ///
    /// Device-resident `H` only, because the browser is the only caller and the whole point
    /// is to reproduce what the browser does. The result is discarded: a single MSM is not a
    /// proof and this returns no proof, only whether the GPU survived it.
    pub async fn msm_probe_async(
        &self,
        witness: &[Fr],
        h: &HPoly,
        which: &str,
    ) -> Result<u64, ProveError> {
        self.check_witness(witness)?;
        let handle = h
            .require_handle::<WgpuHandle>(crate::stages::TAG)?
            .ok_or_else(|| bad("msm_probe needs an H that is still on the device"))?;

        let private_from = self.pk.n_public + 1;
        let counts = witness_counts(witness, private_from, &self.live_in);
        let (live, g_live) = match which {
            "a-g1" => (self.a_live.as_ref(), counts.a),
            _ => (self.b_live.as_ref(), counts.b),
        };
        let g_private = counts.private;
        let n_vars = self.pk.n_vars as u32;
        let w = handle.witness_std();
        let mont = Some(MontConvert {
            src: handle.witness_mont(),
            dst: w,
            n: n_vars,
        });

        let jobs = [match which {
            "a-g1" => Job::G1 {
                bases: &self.a_bases,
                base_off: 0,
            },
            "b-g2" => Job::G2 {
                bases: &self.b_g2_bases,
                base_off: 0,
            },
            "b-g1" => Job::G1 {
                bases: &self.b_g1_bases,
                base_off: 0,
            },
            "l-g1" => Job::G1 {
                bases: &self.l_bases,
                base_off: 0,
            },
            "h-g1" => Job::G1 {
                bases: &self.h_bases,
                base_off: 0,
            },
            _ => {
                return Err(bad(format!(
                    "unknown msm probe {which:?}; expected one of a-g1, b-g2, b-g1, l-g1, h-g1"
                )))
            }
        }];

        // Each job reads a different range of a different scalar source, and getting that
        // wrong would measure a different circuit rather than a smaller one.
        let work = self.work;
        let group = match which {
            "l-g1" => Group {
                scalars: Source::Device {
                    buf: w,
                    general: Some(g_private.general),
                    ones: Some(g_private.ones),
                },
                scalar_off: private_from as u32,
                n: self.l_bases.len() as u32,
                jobs: &jobs,
                work,
                live: None,
            },
            "h-g1" => Group {
                scalars: Source::Device {
                    buf: handle.h_std(),
                    general: None,
                    ones: None,
                },
                scalar_off: 0,
                n: self.pk.domain_size as u32,
                jobs: &jobs,
                work,
                live: None,
            },
            _ => Group {
                scalars: Source::Device {
                    buf: w,
                    general: Some(g_live.general),
                    ones: Some(g_live.ones),
                },
                scalar_off: 0,
                n: n_vars,
                jobs: &jobs,
                work,
                live,
            },
        };

        let start = Instant::now();
        let out = self.msm.run(&self.device, mont, &[group]).await?;
        if out.len() != 1 {
            return Err(bad(format!(
                "the MSM batch returned {} results for 1 job",
                out.len()
            )));
        }
        Ok(start.elapsed().as_micros() as u64)
    }
}

/// `Backend` and `PreparedCircuit` both require `Send + Sync`, and the whole reason `prepare`
/// is a separate call is that one resident key is proved against from many threads. If a
/// `!Sync` field ever lands on either struct this stops compiling here rather than at the
/// `Box<dyn PreparedCircuit>` coercion, where the error names the trait object instead of the
/// field.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<WgpuProver>();
    assert_send_sync::<WgpuCircuit>();
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use snarkrs_formats::Matrix;

    /// The steering moves towards whichever of the two finished last, by a bounded step,
    /// and stays inside the query.
    #[test]
    fn the_g2_share_is_steered_towards_the_later_finisher() {
        let n = 1000;
        let aim = |at: f64, late: f64| G2Aim { at, late };
        let step = G2_STEER_GAIN * 1000.0 * 0.15;
        assert_eq!(aim(0.0, 0.15).after(n, 0.15).at, step);
        assert_eq!(aim(50.0, -0.15).after(n, -0.15).at, 50.0 - step);
        // The first proof, and one that disagrees with the proof before, move nothing and
        // are remembered.
        assert_eq!(G2Aim::default().after(n, 0.15), aim(0.0, 0.15));
        assert_eq!(aim(50.0, -0.15).after(n, 0.15), aim(50.0, 0.15));
        assert_eq!(aim(50.0, 0.15).after(n, -0.15), aim(50.0, -0.15));
        // A proof within the dead zone is even, and the next one cannot agree with it.
        assert_eq!(aim(50.0, 0.15).after(n, 0.05), aim(50.0, 0.0));
        assert_eq!(aim(50.0, 0.0).after(n, 0.15), aim(50.0, 0.15));
        // One proof that another process held up moves it no further than this.
        let most = G2_STEER_GAIN * 1000.0 * G2_STEER_CLAMP;
        assert_eq!(aim(0.0, 0.15).after(n, 5.0).at, most);
        assert_eq!(aim(100.0, -0.15).after(n, -5.0).at, 100.0 - most);
        assert_eq!(aim(1.0, -0.15).after(n, -0.15).at, 0.0);
        assert_eq!(aim(999.0, 0.15).after(n, 0.15).at, 1000.0);
    }

    #[test]
    #[ignore = "requires a native GPU and bench/artifacts/tiny_mul/circuit.zkey"]
    fn key_retention_releases_only_wgpu_bulk_storage() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/tiny_mul/circuit.zkey");
        let expected = ProvingKey::load(&path).expect("tiny_mul key");
        assert!(!expected.a_query.is_empty());
        assert!(!expected.vk.ic.is_empty());
        let prover = WgpuProver::new().expect("WebGPU device");
        let b_g2_on_cpu = prover.b_g2_on_cpu();
        let circuit = prover.prepare(ProvingKey::load(&path).unwrap()).unwrap();
        let key = circuit.key();
        let dimensions = (expected.n_vars, expected.n_public, expected.domain_size);
        assert_eq!((key.n_vars, key.n_public, key.domain_size), dimensions);
        assert_eq!(
            (circuit.n_vars(), circuit.n_public(), circuit.domain_size()),
            dimensions
        );
        assert_eq!(
            (
                key.alpha_g1,
                key.beta_g1,
                key.beta_g2,
                key.delta_g1,
                key.delta_g2
            ),
            (
                expected.alpha_g1,
                expected.beta_g1,
                expected.beta_g2,
                expected.delta_g1,
                expected.delta_g2
            )
        );
        assert_eq!(
            (
                key.vk.alpha_g1,
                key.vk.beta_g2,
                key.vk.gamma_g2,
                key.vk.delta_g2,
                &key.vk.ic
            ),
            (
                expected.vk.alpha_g1,
                expected.vk.beta_g2,
                expected.vk.gamma_g2,
                expected.vk.delta_g2,
                &expected.vk.ic
            )
        );
        assert_eq!(
            [
                key.a_query.len(),
                key.b_g1_query.len(),
                key.l_query.len(),
                key.h_query.len()
            ],
            [0; 4]
        );
        assert_eq!(
            [
                key.a_query.capacity(),
                key.b_g1_query.capacity(),
                key.l_query.capacity(),
                key.h_query.capacity()
            ],
            [0; 4]
        );
        // B in G2 stays on the host exactly when the CPU runs it, which is every
        // non-discrete adapter unless `G16_WGPU_CPU_G2` says otherwise.
        if b_g2_on_cpu {
            assert_eq!(key.b_g2_query, expected.b_g2_query);
        } else {
            assert_eq!(key.b_g2_query.capacity(), 0);
        }
        for m in Matrix::BOTH.map(Matrix::index) {
            assert_eq!(
                [
                    key.coeffs.row_ptr[m].len(),
                    key.coeffs.signal[m].len(),
                    key.coeffs.value_id[m].len()
                ],
                [0; 3]
            );
            assert_eq!(
                [
                    key.coeffs.row_ptr[m].capacity(),
                    key.coeffs.signal[m].capacity(),
                    key.coeffs.value_id[m].capacity()
                ],
                [0; 3]
            );
        }
        assert_eq!(key.coeffs.values.capacity(), 0);
    }

    #[test]
    #[ignore = "requires a native GPU and bench/artifacts/tiny_mul/circuit.zkey"]
    fn reupload_refuses_once_the_host_key_is_released() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/tiny_mul/circuit.zkey");
        let prover = WgpuProver::new().expect("WebGPU device");
        let mut circuit = WgpuCircuit::new(
            Arc::clone(&prover.device),
            Arc::clone(&prover.msm),
            ProvingKey::load(&path).expect("tiny_mul key"),
        )
        .unwrap();
        pollster::block_on(circuit.key_landed()).unwrap();
        circuit.reupload().expect("the host copy is still held");
        pollster::block_on(circuit.key_landed()).unwrap();
        circuit.release_host_key();
        let e = circuit.reupload().unwrap_err();
        assert!(e.to_string().contains("released"), "{e}");
    }
}
