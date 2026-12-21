//! Metal implementation of `snarkrs_groth16::Backend`.
//!
//! This module is only wiring. Stages 0 to 4 live in [`crate::stages`] and stages 5 to 9
//! in [`crate::msm`]; what happens here is the split between witness-independent work
//! (which must all be hoisted into [`MetalBackend::prepare`]) and per-proof work (which
//! must touch nothing shared and mutable).
//!
//! # What `prepare` costs, and where it goes
//!
//! On unified memory there is no PCIe hop, so "upload" here means one pack straight into
//! a `StorageModeShared` buffer, at whatever rate a cold page walk allows. The cost that
//! actually dominates is not the copy, it is the two runtime MSL compiles: the field
//! prelude plus the stage kernels, and the field prelude again plus the MSM kernels.
//! Both are paid once per process in [`MetalBackend::new`], never per key and never per
//! proof. Set `G16_METAL_PREPARE=1` to have the breakdown printed to stderr rather than
//! guessed at.
//!
//! # Why there is no CPU fallback path
//!
//! Both kernel sets are complete and both are checked against the CPU backend element by
//! element, so no stage falls back and [`MetalCircuit::backend_name`] can honestly say
//! "metal" for the whole proof. There is deliberately no size gate either: the GPU does
//! lose to the CPU on the smallest circuits, and on larger ones when every proof pays a
//! process's start (PERFORMANCE.md has both), but a gate that quietly ran the CPU
//! would mean `snarkrs groth16 prove --backend metal` reported a number that belongs to the
//! other backend, which is the exact failure this crate is meant to avoid. The crossover is
//! a measurement to report, not a thing to hide.
//!
//! The one stage the CPU does take is stage 6, B in G2, and not as a fallback: it runs
//! on the rayon pool at the same time as the GPU runs the other four, because the pool
//! is otherwise idle for the whole proof and G2 is the MSM this GPU is worst at. The
//! GPU still runs every other stage, so the proof's time is still the GPU's. See
//! [`g2_on_cpu`]. Where the pool is then what the proof waits on, the GPU takes the end
//! of stage 6 back, see [`G2Tail`].
//!
//! A witness that repeats values changes the split, at 2^17 and up and never under
//! constant work: the pool runs stage 6 grouped by witness value, each value's bases
//! summed and one MSM over the distinct values, and where that leaves it time it takes
//! stages 5 and 7, A and B in G1, the same way and the GPU keeps the transforms, L and
//! H. See [`worth_grouping`] and [`pool_pays`].

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use snarkrs_field::{Fr, G1Projective, G2Affine, G2Projective};
use snarkrs_formats::{Coefficients, ProvingKey, ZkeyError};
use snarkrs_groth16::{Backend, HPoly, MsmOutputs, PreparedCircuit, ProveError, StageTimings};
use snarkrs_msm::{CpuMsm, Groups, MsmBackend};

use crate::load::DeviceSink;
use crate::msm::{G1Bases, G2Bases, Job, JobG1, JobG2, MetalMsm, ScalarBuf, Work};
use crate::mtl::{self, Device};
use crate::stages::{HHandle, HResident, HStages};

fn bad(reason: impl Into<String>) -> ProveError {
    ProveError::Backend {
        backend: "metal",
        reason: reason.into(),
    }
}

/// Where the time in [`MetalBackend::prepare`] went, in microseconds.
///
/// Kept per circuit rather than printed, so a caller can report it without re-running
/// the preparation to time it.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrepareCost {
    /// [`HStages::prepare`]: both CSR matrices repacked, both twiddle tables, the coset
    /// power table.
    pub stages_us: u64,
    /// The five base vectors repacked from ark's 72/136-byte affines and uploaded.
    pub bases_us: u64,
    pub total_us: u64,
}

/// Device, command queues and every compiled pipeline state, built once per process.
///
/// Cloning a `MetalBackend` is not offered: the compiles are the expensive part and
/// [`Self::prepare`] hands the already-compiled state to the circuit through an `Arc`.
pub struct MetalBackend {
    stages: Arc<HStages>,
    msm: Arc<MetalMsm>,
    work: Work,
}

impl MetalBackend {
    /// Picks the system default device and compiles every kernel from source.
    ///
    /// Fails on a machine with no Metal device rather than silently falling back to CPU:
    /// a benchmark that quietly measures the wrong backend is worse than an error.
    pub fn new() -> Result<Self, ProveError> {
        let device = mtl::system_default().ok_or_else(|| {
            bad("no Metal device on this machine, so the metal backend cannot run")
        })?;
        Self::with_device(device)
    }

    /// [`Self::new`] with MSMs whose cost follows the key and not the witness, so proving
    /// time, buffer sizes and dispatch geometry do not reveal how many witness entries
    /// are zero or one; see [`Work::Constant`].
    ///
    /// What stays witness dependent, on the device: which bucket a digit lands in. That
    /// is the digit pipeline's atomics, which contend by occupancy (at 2^18 the count,
    /// scan and scatter read 0.56 ms on a witness of zeros, 0.68 on bits, 0.84 dense and
    /// 1.9 when every scalar is one dense value, so every entry of a window hits one
    /// row), and the addresses the accumulation's and the fold's stores land on. Every
    /// other decision in the accumulation (`msm_segmented_constant_*`), the fold
    /// (`msm_fold_*`) and the reduce is a select on the entry rather than a branch, and
    /// every addition is a complete one (`Proj` in msm.metal), so the instruction
    /// stream, the loads, the stores and the field products of every thread are the
    /// key's: see `constant_work_phase_flatness` in msm_gpu_probes.rs for the per-phase
    /// medians across zeros, ones, bits, dense, one-value and small witnesses. On the
    /// host: the identity tests inside the combine's few hundred curve additions, as on
    /// the CPU backend. Stages 0 to 4 were already fixed-shape; their one value test,
    /// the gather's skip of the multiply for a 0 or 1 witness value, is off (keccak256's
    /// gather 0.45 ms to 0.71, what a dense witness costs; js_16x16_d32 unchanged at
    /// 1.56).
    ///
    /// Priced warm on the M2 Max, interleaved rounds against the variable path and
    /// against the constant-work kernels before the select-only accumulation (load 2.9
    /// to 3.3 at the start of each batch): keccak256, 10 reps x 4 rounds, 118 ms (round
    /// medians 115-120) against 28 variable (4.2x) and 108 (105-109) before, the MSM
    /// stage 99 against 18 and 86; anon-aadhaar, 4 reps x 3 rounds, 474-545 against
    /// 172-190 variable and 430-482 before, the MSM stage 398-447 against 106-117 and
    /// 340-385. The variable path itself is unchanged (keccak256 28.1 and 28.0 ms).
    /// js_16x16_d32 and rsa2048 were last priced with the shortcut accumulation, at
    /// +26% and 3.7x. The bit-heavy circuits pay more than on the CPU because the
    /// variable witness plans there were a few hundred scalars over a few windows, and
    /// each is now an MSM the size of H's, one of them in G2.
    pub fn constant_work() -> Result<Self, ProveError> {
        let mut backend = Self::new()?;
        backend.work = Work::Constant;
        Ok(backend)
    }

    /// Same, on a caller-supplied device.
    ///
    /// The two kernel modules share this one `MTLDevice`, so every buffer either of them
    /// allocates is usable by the other. That is what lets stage 9 read the buffer stage
    /// 4 wrote instead of round-tripping H through the host.
    ///
    /// They do not yet share one `MTLLibrary`: [`HStages::with_device`] and
    /// [`MetalMsm::with_device`] each compile their own, so the field prelude is
    /// compiled twice. Merging them needs an MSM entry point that accepts a prebuilt
    /// library, which `crate::msm` does not expose.
    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        let stages = HStages::with_device(device.clone())?;
        let msm = MetalMsm::with_device(device)?;
        Ok(Self {
            stages: Arc::new(stages),
            msm: Arc::new(msm),
            work: Work::Variable,
        })
    }

    pub fn device(&self) -> &Device {
        self.stages.device()
    }

    /// [`ProvingKey::load`] and [`Backend::prepare`] as one pass: the G1 query sections and
    /// both CSR matrices are decoded and validated straight into their shared buffers, so
    /// none of them is ever an arkworks vector. Every check `load` makes still runs, the
    /// per-point curve checks and the `gamma_g2 != delta_g2` refusal included, and the
    /// circuit is the one `prepare` would build from the same file.
    ///
    /// On keccak_2048 (1.5M constraints, a 1.1 GB key) the two calls took 219 and 113 ms;
    /// what this skips is the vectors' writes to fresh pages and the serial repack of
    /// each into its buffer.
    pub fn load(&self, path: &Path) -> Result<MetalCircuit, LoadError> {
        self.load_with(path, false)
    }

    /// [`Self::load`] through [`ProvingKey::load_allowing_unblinded`]. Benchmark only, for
    /// the reason given there.
    pub fn load_allowing_unblinded(&self, path: &Path) -> Result<MetalCircuit, LoadError> {
        self.load_with(path, true)
    }

    fn load_with(&self, path: &Path, allow_unblinded: bool) -> Result<MetalCircuit, LoadError> {
        let mut sink = DeviceSink::new(self.device());
        let loaded = if allow_unblinded {
            ProvingKey::load_allowing_unblinded_into(path, &mut sink)
        } else {
            ProvingKey::load_into(path, &mut sink)
        };
        let pk = match loaded {
            Ok(pk) => pk,
            Err(e) => {
                return Err(sink
                    .failed
                    .take()
                    .map_or(LoadError::Key(e), LoadError::Prove))
            }
        };
        Ok(MetalCircuit::from_sink(
            self.stages.clone(),
            self.msm.clone(),
            pk,
            sink,
            self.work,
        )?)
    }
}

/// Why [`MetalBackend::load`] failed: the file is not a key it accepts, or the device
/// could not take it.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error(transparent)]
    Key(#[from] ZkeyError),
    #[error(transparent)]
    Prove(#[from] ProveError),
}

impl Backend for MetalBackend {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn prepare(&self, pk: ProvingKey) -> Result<Box<dyn PreparedCircuit>, ProveError> {
        Ok(Box::new(MetalCircuit::new(
            self.stages.clone(),
            self.msm.clone(),
            pk,
            self.work,
        )?))
    }
}

/// A key whose witness-independent data is device resident: both CSR matrices, both
/// twiddle tables, the coset power table and all five base vectors.
///
/// # Concurrency
///
/// Nothing here is mutated by a proof but the share of stage 6 the next one gives the
/// GPU ([`G2Tail`]), which is an atomic. Per-proof scratch is **pooled behind a mutex**,
/// in two separate pools that each kernel module owns: `crate::stages`' pool hands out
/// the witness, A, B, C and H, and takes them back
/// when the [`HHandle`] inside the [`HPoly`] is dropped; `crate::msm`'s pool hands out
/// the counting-sort and bucket scratch and takes it back after `waitUntilCompleted`.
/// Neither pool is reachable from this struct, so two concurrent `prove` calls against
/// one `MetalCircuit` cannot be handed the same buffer. Command buffers and encoders,
/// the two Metal objects that are not thread safe, are created and destroyed inside a
/// single call and never stored.
///
/// # What stays on the host
///
/// The dimensions, all five header points used for blinding/assembly, and the full
/// verifying key (including `vk.ic`). The five query sections and all coefficient vectors
/// are emptied as each one is uploaded. [`PreparedCircuit::key`] permits releasing this
/// bulk storage; its result is not a complete key for preparing another backend.
///
/// They go through [`snarkrs_groth16::malloc::release`] rather than a plain drop, because macOS
/// malloc keeps freed large blocks resident in its large cache, and on js_384x384_d32
/// that held 2.4 GB of the 9.1 GB peak.
pub struct MetalCircuit {
    pk: ProvingKey,
    stages: Arc<HStages>,
    msm: Arc<MetalMsm>,
    resident: HResident,
    a_bases: G1Bases,
    b_g1_bases: G1Bases,
    b_g2: BG2,
    l_bases: G1Bases,
    h_bases: G1Bases,
    cost: PrepareCost,
    work: Work,
    /// What the pool takes of a witness forced, `G16_METAL_GROUP=0|1|2` for
    /// [`Pool::Plain`], [`Pool::G2`] and [`Pool::All`]; `None` leaves it to
    /// [`worth_grouping`] and [`pool_pays`]. Plain under constant work whatever this says.
    group: Option<Pool>,
}

impl MetalCircuit {
    fn new(
        stages: Arc<HStages>,
        msm: Arc<MetalMsm>,
        mut pk: ProvingKey,
        work: Work,
    ) -> Result<Self, ProveError> {
        // Shape checks first. `crate::msm` would reject an out-of-range job later, but by
        // then the message names buffer offsets rather than the section of the zkey that
        // is the wrong length, and the mismatch is a property of the key, not the proof.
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
                "l_query has {} bases, private witness is {want_l} long",
                pk.l_query.len()
            )));
        }

        let t_all = Instant::now();
        // Stages 0 to 4. This also re-runs the CPU backend's key validation (power-of-two
        // domain, CSR row count, every signal index below n_vars), so a bad key becomes
        // an error here instead of an out-of-bounds GPU read later.
        let t0 = Instant::now();
        let resident = stages.prepare(&pk)?;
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
            .for_each(snarkrs_groth16::malloc::release);
        snarkrs_groth16::malloc::release(values);
        let stages_us = t0.elapsed().as_micros() as u64;

        // Stages 5 to 9. Repacking, not casting: `ark_ec::G1Affine` is 72 bytes on this
        // arkworks and `G2Affine` is 136, neither is `repr(C)`, and both carry an
        // infinity flag that the packed layout encodes as all-zero coordinates instead.
        // Each host vector is taken and released as soon as it is uploaded.
        let t1 = Instant::now();
        let g1 = |v: Vec<_>| {
            let bases = msm.upload_g1_bases(&v);
            snarkrs_groth16::malloc::release(v);
            bases
        };
        let a_bases = g1(std::mem::take(&mut pk.a_query))?;
        let b_g1_bases = g1(std::mem::take(&mut pk.b_g1_query))?;
        let b_g2 = BG2::new(
            &msm,
            std::mem::take(&mut pk.b_g2_query),
            pk.domain_size,
            work,
        )?;
        let l_bases = g1(std::mem::take(&mut pk.l_query))?;
        let h_bases = g1(std::mem::take(&mut pk.h_query))?;
        let bases_us = t1.elapsed().as_micros() as u64;

        Ok(Self::finish(
            pk,
            stages,
            msm,
            resident,
            [a_bases, b_g1_bases, l_bases, h_bases],
            b_g2,
            (stages_us, bases_us, t_all),
            work,
        ))
    }

    /// [`Self::new`] for a key [`MetalBackend::load`] decoded into `sink`: the G1 bases and
    /// both CSR matrices are already in their buffers, so what is left is the twiddle and
    /// coset tables, the G2 bases, and the same shape checks.
    fn from_sink(
        stages: Arc<HStages>,
        msm: Arc<MetalMsm>,
        mut pk: ProvingKey,
        sink: DeviceSink<'_>,
        work: Work,
    ) -> Result<Self, ProveError> {
        let n_vars = pk.n_vars;
        let [Some(a), Some(b1), Some(l), Some(h)] = sink.g1 else {
            return Err(bad(
                "the loader did not hand every G1 query section to the sink",
            ));
        };
        let csr = sink
            .csr
            .ok_or_else(|| bad("the loader did not hand section 4 to the sink"))?;
        let want_l = n_vars
            .checked_sub(pk.n_public + 1)
            .ok_or_else(|| bad(format!("n_public {} exceeds n_vars {n_vars}", pk.n_public)))?;
        for (name, got, want) in [
            ("a_query", a.len(), n_vars),
            ("b_g1_query", b1.len(), n_vars),
            ("b_g2_query", pk.b_g2_query.len(), n_vars),
            ("l_query", l.len(), want_l),
            ("h_query", h.len(), pk.domain_size),
        ] {
            if got != want {
                return Err(bad(format!("{name} has {got} bases, want {want}")));
            }
        }

        let t_all = Instant::now();
        let resident = stages.prepare_csr(pk.domain_size, n_vars, csr)?;
        let stages_us = t_all.elapsed().as_micros() as u64;
        let t1 = Instant::now();
        let b_g2 = BG2::new(
            &msm,
            std::mem::take(&mut pk.b_g2_query),
            pk.domain_size,
            work,
        )?;
        let bases_us = t1.elapsed().as_micros() as u64;
        Ok(Self::finish(
            pk,
            stages,
            msm,
            resident,
            [a, b1, l, h],
            b_g2,
            (stages_us, bases_us, t_all),
            work,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        pk: ProvingKey,
        stages: Arc<HStages>,
        msm: Arc<MetalMsm>,
        resident: HResident,
        [a_bases, b_g1_bases, l_bases, h_bases]: [G1Bases; 4],
        b_g2: BG2,
        (stages_us, bases_us, t_all): (u64, u64, Instant),
        work: Work,
    ) -> Self {
        let cost = PrepareCost {
            stages_us,
            bases_us,
            total_us: t_all.elapsed().as_micros() as u64,
        };
        if std::env::var_os("G16_METAL_PREPARE").is_some() {
            eprintln!(
                "metal prepare: stages {} us, bases {} us, total {} us (domain {}, n_vars {})",
                cost.stages_us, cost.bases_us, cost.total_us, pk.domain_size, pk.n_vars,
            );
        }

        Self {
            pk,
            stages,
            msm,
            resident,
            a_bases,
            b_g1_bases,
            b_g2,
            l_bases,
            h_bases,
            cost,
            work,
            group: match std::env::var("G16_METAL_GROUP").as_deref() {
                Ok("0") => Some(Pool::Plain),
                Ok("1") => Some(Pool::G2),
                Ok("2") => Some(Pool::All),
                _ => None,
            },
        }
    }

    /// What [`MetalBackend::prepare`] cost for this key.
    pub fn prepare_cost(&self) -> PrepareCost {
        self.cost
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

    /// Stages 5-8: the four MSM jobs whose scalars are the witness. One upload of the
    /// witness serves all four. Passing the same `ScalarBuf`, over the same range or a
    /// short suffix of it, is what makes all four share a single counting sort inside
    /// `msm_batch`; a second upload would silently cost more digit pipelines as well as
    /// the copy.
    /// `split` is what the pool left of them, see [`Split`]: L alone where it took A
    /// and B.
    fn witness_jobs<'a>(&'a self, w: &'a ScalarBuf, split: Split) -> Vec<Job<'a>> {
        let g2_share = split.g2_share;
        let mut jobs = Vec::new();
        if split.pool != Pool::All {
            jobs.push(Job::G1(JobG1 {
                bases: &self.a_bases,
                base_off: 0,
                scalars: w,
                scalar_off: 0,
                n: self.pk.n_vars,
            }));
        }
        match &self.b_g2 {
            BG2::Gpu(bases) => jobs.push(Job::G2(JobG2 {
                bases,
                base_off: 0,
                scalars: w,
                scalar_off: 0,
                n: self.pk.n_vars,
                plan_off: None,
            })),
            BG2::Cpu {
                tail: Some(tail), ..
            } if g2_share > 0 => jobs.push(Job::G2(JobG2 {
                bases: &tail.bases,
                base_off: tail.bases.len() - g2_share,
                scalars: w,
                scalar_off: self.pk.n_vars - g2_share,
                n: g2_share,
                // The whole tail's, whatever the share: see `JobG2::plan_off`.
                plan_off: Some(self.pk.n_vars - tail.bases.len()),
            })),
            BG2::Cpu { .. } => {}
        }
        if split.pool != Pool::All {
            jobs.push(Job::G1(JobG1 {
                bases: &self.b_g1_bases,
                base_off: 0,
                scalars: w,
                scalar_off: 0,
                n: self.pk.n_vars,
            }));
        }
        jobs.push(Job::G1(JobG1 {
            bases: &self.l_bases,
            base_off: 0,
            scalars: w,
            // Section 8 covers the private wires only: witness[0] is the constant 1
            // and witness[1..=n_public] are the public inputs, which the verifier
            // folds in through IC instead.
            scalar_off: self.pk.n_public + 1,
            n: self.l_bases.len(),
        }));
        jobs
    }

    /// The witness by value, if the pool is to run its MSMs grouped (see
    /// [`worth_grouping`]): where the batch is split, and not under constant work, where
    /// what the grouping does is the witness's.
    fn groups(&self, witness: &[Fr]) -> Option<Groups> {
        if self.work == Work::Constant {
            return None;
        }
        match self.group {
            Some(Pool::Plain) => None,
            Some(_) => Groups::of(witness, |_, _| true),
            None if overlap_pays(self.pk.domain_size) => Groups::of(witness, worth_grouping),
            None => None,
        }
    }

    /// What the pool takes of a witness grouped as `groups`: A and B in G1 beside B in
    /// G2, whose bases are `b_g2`, if [`pool_pays`] says so of their additions.
    fn pool_takes(&self, groups: &Groups, b_g2: &[G2Affine]) -> Pool {
        if let Some(pool) = self.group {
            return pool;
        }
        let ((a, b_g1), b_g2) = rayon::join(
            || {
                rayon::join(
                    || groups.live(&self.a_bases, 0),
                    || groups.live(&self.b_g1_bases, 0),
                )
            },
            || groups.live(b_g2, 0),
        );
        if pool_pays(self.pk.domain_size, [a, b_g1, b_g2]) {
            Pool::All
        } else {
            Pool::G2
        }
    }

    /// The witness on the device for [`Self::witness_jobs`], and what `said` says the
    /// pool left of them, waited for behind the upload; all of them without a pool.
    fn upload_witness(
        &self,
        witness: &[Fr],
        said: Option<Said>,
    ) -> Result<(ScalarBuf, Split), ProveError> {
        let w = self.msm.upload_scalars_with(witness, self.work)?;
        // A pool that hung up panicked, and its join says so.
        let split = said.and_then(|said| said.recv().ok()).unwrap_or_default();
        Ok((w, split))
    }

    /// Stage 6 on the CPU pool, started from `s` so it runs while the GPU has the other
    /// four; `None` when B in G2 is one of the [`Self::witness_jobs`]. With a
    /// [`G2Tail`] the pool takes the query up to the share the GPU has this proof. A
    /// witness that groups (see [`Self::groups`]) has all of B in G2 here, grouped, and
    /// A and B in G1 too where [`Self::pool_takes`] them, read from the device's copy
    /// of their bases. Which it is the pool says on the channel, as soon as it knows.
    fn b_g2_on_cpu<'s>(
        &'s self,
        s: &'s std::thread::Scope<'s, '_>,
        witness: &'s [Fr],
    ) -> Option<(CpuG2<'s>, Said)> {
        let BG2::Cpu { bases, pool, tail } = &self.b_g2 else {
            return None;
        };
        let (said, split) = std::sync::mpsc::sync_channel(1);
        let thread = s.spawn(move || {
            let start = Instant::now();
            let (b_g2, g1) = pool.install(|| {
                let groups = self.groups(witness);
                let split = match (&groups, tail) {
                    (Some(groups), _) => Split {
                        g2_share: 0,
                        pool: self.pool_takes(groups, bases),
                    },
                    (None, tail) => Split {
                        g2_share: tail.as_ref().map_or(0, G2Tail::share),
                        pool: Pool::Plain,
                    },
                };
                // The receiver is gone only if the proof has already failed.
                let _ = said.send(split);
                let Some(groups) = &groups else {
                    let n = bases.len() - split.g2_share;
                    let cpu = match self.work {
                        Work::Constant => CpuMsm::constant_work(),
                        Work::Variable => CpuMsm::new(),
                    };
                    return (cpu.msm_g2(&bases[..n], &witness[..n]), None);
                };
                let cpu = CpuMsm::new();
                if split.pool != Pool::All {
                    return (cpu.msm_g2_grouped(bases, groups, 0), None);
                }
                let (b_g2, g1) = rayon::join(
                    || cpu.msm_g2_grouped(bases, groups, 0),
                    || {
                        rayon::join(
                            || cpu.msm_g1_grouped_over(&self.a_bases, groups, 0),
                            || cpu.msm_g1_grouped_over(&self.b_g1_bases, groups, 0),
                        )
                    },
                );
                (b_g2, Some(g1))
            });
            PoolSums {
                b_g2,
                g1,
                start,
                done: Instant::now(),
            }
        });
        Some((CpuG2 { thread }, split))
    }

    /// A, B in G2, B in G1 and L, from the [`Self::witness_jobs`] results in job order
    /// and the pool's: stage 6's when it ran there, the two summed when they shared it,
    /// and A and B in G1 when it took them. Called with every GPU result of
    /// the proof in hand, which is what the next proof's share is steered by.
    fn witness_results(
        &self,
        out: Vec<crate::msm::MsmResult>,
        cpu_b_g2: Option<CpuG2<'_>>,
        split: Split,
    ) -> Result<(G1Projective, G2Projective, G1Projective, G1Projective), ProveError> {
        let gpu_done = Instant::now();
        let on_gpu = cpu_b_g2.is_none() || split.g2_share > 0;
        let want = if split.pool == Pool::All { 1 } else { 3 } + usize::from(on_gpu);
        if out.len() != want {
            return Err(bad(format!(
                "msm_batch returned {} witness results, want {want}",
                out.len()
            )));
        }
        let pool = cpu_b_g2.map(|cpu| {
            cpu.thread
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e))
        });
        let mut out = out.into_iter();
        let mut next = || out.next().expect("length checked above");
        let (a_g1, mut b_g2, b_g1) = match pool.as_ref().and_then(|pool| pool.g1) {
            Some((a_g1, b_g1)) => (a_g1, G2Projective::default(), b_g1),
            None => {
                let a_g1 = next().g1()?;
                let b_g2 = if on_gpu {
                    next().g2()?
                } else {
                    G2Projective::default()
                };
                (a_g1, b_g2, next().g1()?)
            }
        };
        let l_g1 = next().g1()?;
        if let Some(pool) = pool {
            b_g2 += pool.b_g2;
            // With the command buffers' own times, see `cb::wait_ok`.
            if split.pool != Pool::Plain && std::env::var_os("G16_METAL_CB_TIMES").is_some() {
                eprintln!(
                    "[g2] pool {:.2} ms with {:?} grouped, done {:+.2} ms after the GPU",
                    pool.done.duration_since(pool.start).as_secs_f64() * 1e3,
                    split.pool,
                    late(pool.done, gpu_done) * 1e3,
                );
            }
            if let (
                BG2::Cpu {
                    tail: Some(tail), ..
                },
                Pool::Plain,
            ) = (&self.b_g2, split.pool)
            {
                tail.steer(self.pk.n_vars, pool.start, pool.done, gpu_done);
            }
        }
        Ok((a_g1, b_g2, b_g1, l_g1))
    }

    /// Stages 5-9 as one batch. `ahead` is the witness upload and stage 6's thread from
    /// a caller that started both before `h` existed; without it both start here.
    fn msms_with(
        &self,
        witness: &[Fr],
        h: &HPoly,
        t: &mut StageTimings,
        ahead: Option<WitnessAhead<'_>>,
    ) -> Result<MsmOutputs, ProveError> {
        self.check_witness(witness)?;
        if h.len() != self.pk.domain_size {
            return Err(bad(format!(
                "h has {} entries, domain size is {}",
                h.len(),
                self.pk.domain_size
            )));
        }

        let start = Instant::now();

        let (a_g1, b_g2, b_g1, l_g1, h_g1) = std::thread::scope(|s| {
            let (w, split, cpu_b_g2) = match ahead {
                Some(ahead) => ahead,
                None => {
                    let (cpu_b_g2, said) = self.b_g2_on_cpu(s, witness).unzip();
                    let (w, split) = self.upload_witness(witness, said)?;
                    (w, split, cpu_b_g2)
                }
            };
            let h_scalars = self.h_scalars(h)?;

            // One command buffer for all of them. Order matches the stage numbering,
            // and `msm_batch` returns results in job order.
            let mut jobs = self.witness_jobs(&w, split);
            jobs.push(self.h_job(&h_scalars));
            let mut out = self.msm.msm_batch(&jobs)?;
            let h_g1 = out
                .pop()
                .ok_or_else(|| bad("msm_batch returned no results"))?
                .g1()?;
            let (a_g1, b_g2, b_g1, l_g1) = self.witness_results(out, cpu_b_g2, split)?;
            Ok::<_, ProveError>((a_g1, b_g2, b_g1, l_g1, h_g1))
        })?;
        // One command buffer for the GPU's share, so `msm_split` stays `None`.
        t.msm_us += start.elapsed().as_micros() as u64;

        Ok(MsmOutputs {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1,
        })
    }

    /// Stages 0-9 with the five-job batch committed behind the transforms, on their
    /// queue, before they are waited on. The GPU sequence is [`Self::msms_with`]'s after
    /// `compute_h`, without the host round trip between the two: js_2x2_d32's batch
    /// started 1.2 ms after stage 4 ended, and here it starts as stage 4 ends.
    ///
    /// The price is the retry: a fault in either half re-runs both, from the gather.
    /// Variable work only. A constant-work batch goes out in pieces with a wait on each
    /// (see `Submission`), which is the queue depth this would add to.
    fn msms_behind_h<'s>(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
        w: std::thread::ScopedJoinHandle<'s, Result<(ScalarBuf, Split), ProveError>>,
        cpu_b_g2: Option<CpuG2<'s>>,
    ) -> Result<MsmOutputs, ProveError> {
        let start = Instant::now();
        let h_us = t.gather_us + t.ntt_us;

        let mut upload = Some(w);
        let w = std::cell::OnceCell::new();
        let mut out = self.batch_behind_h(witness, t, &mut || {
            // Joined here and not before, so the transforms are not held for it.
            if let Some(upload) = upload.take() {
                let buf = upload
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                let _ = w.set(buf);
            }
            let (w, split) = w.get().ok_or_else(|| bad("the witness upload failed"))?;
            Ok(self.witness_jobs(w, *split))
        })?;
        let h_g1 = out
            .pop()
            .ok_or_else(|| bad("msm_batch returned no results"))?
            .g1()?;
        let split = w.get().map_or(Split::default(), |w| w.1);
        let (a_g1, b_g2, b_g1, l_g1) = self.witness_results(out, cpu_b_g2, split)?;
        // As in `h_and_msms`' split: `msm_us` is what the MSMs add beyond `compute_h`.
        let h_us = t.gather_us + t.ntt_us - h_us;
        t.msm_us += (start.elapsed().as_micros() as u64).saturating_sub(h_us);

        Ok(MsmOutputs {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1,
        })
    }

    /// Stages 0 to 4 with one batch committed behind them, on their queue, before they
    /// are waited on: `ahead`'s jobs and then stage 9's. Results in job order. `ahead`
    /// runs on every attempt, and its error is the proof's, not retried.
    fn batch_behind_h<'a>(
        &'a self,
        witness: &[Fr],
        t: &mut StageTimings,
        ahead: &mut dyn FnMut() -> Result<Vec<Job<'a>>, ProveError>,
    ) -> Result<Vec<crate::msm::MsmResult>, ProveError> {
        let mut out = None;
        // A refusal that is not the device's is not `with_retry`'s to repeat.
        let mut refused = None;
        self.resident.compute_h_ahead_of(
            &self.stages,
            witness,
            self.work,
            t,
            &mut |queue, h, wait_h| {
                let jobs = match ahead() {
                    Ok(jobs) => jobs,
                    Err(e) => {
                        refused.get_or_insert(e);
                        return Ok(());
                    }
                };
                let batch = (|| {
                    let h_scalars = self.h_scalars(h)?;
                    let mut jobs = jobs;
                    jobs.push(self.h_job(&h_scalars));
                    self.msm.msm_batch_behind(&jobs, queue, wait_h)
                })();
                match batch {
                    Ok(results) => out = Some(results),
                    Err(e) if e.is_device_fault() => return Err(e),
                    Err(e) => refused = Some(e),
                }
                Ok(())
            },
        )?;
        if let Some(e) = refused {
            return Err(e);
        }
        out.ok_or_else(|| bad("the batch behind compute_h did not run"))
    }

    /// Stage 9's scalars. The normal path is the device buffer stage 4 wrote, which
    /// never touches the host. `HPoly::require_handle` refuses a handle from some other
    /// backend and returns `None` for a host vector, so a CPU `compute_h` can still be
    /// finished on the GPU rather than rejected.
    ///
    /// The returned `ScalarBuf` reads the buffer `h` owns, so `h` (and with it the
    /// scratch behind the handle) must outlive the `msm_batch` that consumes it; that
    /// is the lifetime `scalars_from_device_std` requires.
    fn h_scalars(&self, h: &HPoly) -> Result<ScalarBuf, ProveError> {
        match h.require_handle::<HHandle>(crate::stages::TAG)? {
            Some(handle) => {
                if handle.len() != self.pk.domain_size {
                    return Err(bad(format!(
                        "device h holds {} entries, domain size is {}",
                        handle.len(),
                        self.pk.domain_size
                    )));
                }
                // Stage 4 wrote H in standard form, which the MSM reads directly.
                // Converting a Montgomery copy through `scalars_from_device_mont` was
                // the old path here, and it cost one extra command buffer plus a
                // full-domain Montgomery reduction that the pointwise kernel had
                // already performed.
                //
                // The plan's digit entries go into the domain vectors stage 4 is done
                // with, rather than a buffer of their own from the MSM pool.
                Ok(self
                    .msm
                    .scalars_from_device_std_with(handle.h_std(), handle.len(), self.work)
                    .with_lent(handle.lend_entries()))
            }
            None => {
                let HPoly::Host(host) = h else {
                    unreachable!("require_handle returns None only for a host vector")
                };
                self.msm.upload_scalars_with(host, self.work)
            }
        }
    }

    /// Stage 9's MSM job over `h_scalars`.
    fn h_job<'a>(&'a self, h_scalars: &'a ScalarBuf) -> Job<'a> {
        Job::G1(JobG1 {
            bases: &self.h_bases,
            base_off: 0,
            scalars: h_scalars,
            scalar_off: 0,
            n: self.pk.domain_size,
        })
    }
}

/// The witness upload, what the pool left the GPU and stage 6's thread, when
/// [`MetalCircuit::h_and_msms`] started them before `compute_h`.
type WitnessAhead<'s> = (ScalarBuf, Split, Option<CpuG2<'s>>);

/// Stage 6's thread on the CPU pool.
struct CpuG2<'s> {
    thread: std::thread::ScopedJoinHandle<'s, PoolSums>,
}

/// Where that thread says how the proof's witness MSMs are split, once it has looked
/// at the witness.
type Said = std::sync::mpsc::Receiver<Split>;

/// What the pool summed: B in G2 up to the GPU's share, and A and B in G1 where it took
/// them, with when it started and finished.
struct PoolSums {
    b_g2: G2Projective,
    g1: Option<(G1Projective, G1Projective)>,
    start: Instant,
    done: Instant,
}

/// How one proof's witness MSMs are split between the pool and the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Split {
    /// How much of the end of the B query the GPU takes, see [`G2Tail`]; none of a
    /// grouped witness's.
    g2_share: usize,
    pool: Pool,
}

/// What the pool runs of a proof's witness MSMs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Pool {
    /// B in G2 as [`CpuMsm`] takes any scalars, and the GPU A, B in G1 and L.
    #[default]
    Plain,
    /// B in G2 grouped by witness value (`CpuMsm::msm_g2_grouped`).
    G2,
    /// A and B in G1 grouped as well, and the GPU's witness batch is L.
    All,
}

/// How long after the GPU's last result the pool finished, in seconds; negative before.
fn late(done: Instant, gpu_done: Instant) -> f64 {
    if done >= gpu_done {
        done.duration_since(gpu_done).as_secs_f64()
    } else {
        -gpu_done.duration_since(done).as_secs_f64()
    }
}

/// Whether `groups` values over `members` witness entries that are not zero or one make
/// the pool's grouped B in G2 the cheaper one: at most four groups to five members, the
/// CPU prover's rule (`snarkrs_groth16::cpu`). What else the pool then takes is
/// [`pool_pays`]'s to say. The proof pays for the grouping before its GPU has a witness
/// job (3.3 ms at 138,292 entries), and still gains on synthetic witnesses of 80%
/// distinct values and less (`examples/group_shape.rs`).
fn worth_grouping(members: usize, groups: usize) -> bool {
    members > 0 && 5 * (members - groups) >= members
}

/// Additions a group costs the pool's Pippenger beside the one each member costs its
/// sum: one a window.
const GROUP_WINDOWS: usize = 20;
/// G1 additions a G2 one is taken at on the pool.
const G2_ADDS: usize = 2;
/// The pool's additions a domain entry up to which it takes A and B in G1.
const POOL_ADDS_PER_DOMAIN: usize = 9;

/// Whether the pool takes A and B in G1 beside B in G2, all three grouped, and leaves
/// the GPU L and H: `live` is how many members and groups have a base in each query
/// (`Groups::live`), A's, then B's in G1 and in G2.
///
/// The GPU sheds two of its three witness jobs, and the proof then waits on the pool
/// if that is too much for it: an addition a member and [`GROUP_WINDOWS`] a group, a G2
/// one [`G2_ADDS`] of G1's. On an M2 Max, synthetic witnesses by their additions a
/// domain entry, ms with the pool taking the three and with B in G2 alone
/// (`examples/group_shape.rs`): js_8x8_d32 31.4 and 32.5 at 10.1, 34.6 and 30.4 at
/// 12.0; js_16x16_d32 54.0 and 52.5 at 10.0, 63.6 and 52.7 at 12.0; railgun-13x01 43.9
/// and 51.2 at 8.0, 51.2 and 51.2 at 9.1, 52.1 and 51.4 at 9.9. Their own witnesses are
/// at 8.7, 7.0 and 5.4.
fn pool_pays(domain_size: usize, live: [(usize, usize); 3]) -> bool {
    let adds = |(members, groups): (usize, usize)| members + GROUP_WINDOWS * groups;
    let [a, b_g1, b_g2] = live.map(adds);
    a + b_g1 + G2_ADDS * b_g2 <= POOL_ADDS_PER_DOMAIN * domain_size
}

/// The smallest domain where [`MetalCircuit::h_and_msms`] splits the five-job batch to
/// overlap the witness MSMs with the transforms. See [`overlap_pays`].
const OVERLAP_MIN_DOMAIN: usize = 1 << 17;

/// Whether the two-queue overlap in [`MetalCircuit::h_and_msms`] pays at this size.
///
/// The split has no ordering control: the witness batch and the compute_h buffers sit on
/// different queues, and whether the device hides one inside the other or serialises
/// them is its arbitration, not ours. Both outcomes are real, and which one a session
/// gets is machine state that can flip between rounds and then stick. At 2^16 the same
/// binary measured csp minima of 12.0 to 12.3 ms for two interleaved rounds and then
/// 13.0 to 16.6 for the next six, against an unsplit base flat at 12.5 to 12.7; a
/// full-ladder sweep an hour later, forced both ways, read 10.6 against 12.0 in every
/// round, and an independent session reproduced the losing mode at 15.1 to 16.9 against
/// a settled 12.3. A schedule that wins 1.4 ms in one arbitration state and loses 3 in
/// the other is priced above its best case, so below the crossover the sequential path
/// stands. At 2^17 and up the witness work is large enough that even the lost race
/// nets, and no observed round in any session has lost there: the ladder sweep's minima
/// read -1.0 ms at 2^17 (js_8x8_d32), -1.1 (sha256_256), -1.9 (keccak256), -3.1
/// (rsa2048) and -6.9 (anon-aadhaar, 2^21), with the eight-round interleaved csp
/// campaign and the independent session agreeing on the sign. Sweep it again with
/// `G16_METAL_OVERLAP=0` or `=1`, which forces the path regardless of size.
fn overlap_pays(domain_size: usize) -> bool {
    match std::env::var("G16_METAL_OVERLAP")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
    {
        Some(0) => false,
        Some(_) => true,
        None => domain_size >= OVERLAP_MIN_DOMAIN,
    }
}

/// Where stage 6, B in G2, runs for one key.
enum BG2 {
    Gpu(G2Bases),
    /// The key's host bases, for [`CpuMsm`] on a pool of its own, and the end of them
    /// on the device where the two share the stage.
    Cpu {
        bases: Vec<G2Affine>,
        pool: rayon::ThreadPool,
        tail: Option<G2Tail>,
    },
}

/// The end of the B query on the device as well as on the host, so that the GPU can
/// take a share of stage 6 off the pool.
///
/// Where the batch is split (see [`overlap_pays`]) a dense witness leaves the proof
/// waiting on the pool with the GPU done: js_16x16_d32's pool finished at 68.0 ms and
/// the GPU's last buffer at 60.3. A G2 job over the last tenth of the query cost the
/// GPU 6.4 ms and took 5.4 off the pool, and over the last fifth 10.9 and 9.4, so the
/// two meet near a tenth. That is the witness's number and the machine's, not the
/// key's: railgun-13x01's pool is done 14 ms before its GPU, and the same tenth pinned
/// there read 60.5 ms against 54.3, and 33.4 against 32.1 on rsa2048. So no share is
/// built in. Every proof starts the pool on what the last ones left it, and
/// [`Self::steer`] moves the split by how far apart the two finished. keccak256,
/// rsa2048 and railgun-13x01, where the GPU finishes last, stay at none (every one of
/// 100 proofs each at load 4 to 8) and prove as they did.
///
/// The price is memory, and it sets the tail's size. An eighth of the query is held
/// twice, 128 bytes a base, and a proof with a share has the G2 job's scratch beside
/// the other four's, sized by the tail whatever the share (see `JobG2::plan_off`):
/// peak footprint over 30 warm proofs 322 to 327 MB to 336 to 340 on js_16x16_d32 and
/// 189 to 196 to 202 to 203 on js_8x8_d32. A quarter of the query, with scratch that
/// followed the share, read 356 to 368 and 216, and 5.55 GB against 4.67 on
/// js_384x384_d32. There the pool is later still and the share wants over a fifth of
/// the query, but a twentieth already cost 141 to 148 MB for 2 to 6% of the proof, so
/// from [`G2_TAIL_MAX_DOMAIN`] up there is no tail. Variable work only, since the
/// share follows the witness.
/// `G16_METAL_G2_SHARE` pins it, in thousandths of the query, for re-measuring.
struct G2Tail {
    bases: G2Bases,
    /// How many of them the next proof gives the GPU.
    share: AtomicUsize,
    /// The share [`Self::steer`] is at, before rounding; `None` when
    /// `G16_METAL_G2_SHARE` pins the share.
    aim: Option<Mutex<G2Aim>>,
}

impl G2Tail {
    fn new(msm: &MetalMsm, v: &[G2Affine]) -> Result<Option<Self>, ProveError> {
        let pinned = std::env::var("G16_METAL_G2_SHARE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|permille| v.len() * permille.min(1000) / 1000);
        let len = pinned.unwrap_or(v.len() / G2_TAIL_DIV);
        if len == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            bases: msm.upload_g2_bases(&v[v.len() - len..])?,
            share: AtomicUsize::new(pinned.unwrap_or(0)),
            aim: pinned.is_none().then(|| Mutex::new(G2Aim::default())),
        }))
    }

    fn share(&self) -> usize {
        self.share.load(Ordering::Relaxed)
    }

    /// Moves the share towards the one where the pool and the GPU finish together,
    /// from one proof: the pool had its part of the `n_vars` from `start` to `done`,
    /// and the GPU's last result was in hand at `gpu_done`.
    ///
    /// One proof says little. On a shared machine the two finished 8 ms apart either
    /// way at an unchanged share, and a share set from each proof alone, or from the
    /// median of four, swung between 2% and 15% of js_16x16_d32's query. So a proof
    /// moves the aim by [`G2_STEER_GAIN`] of its lateness and by no more than
    /// [`G2_STEER_CLAMP`] of it, and only when the proof before agrees with it (see
    /// [`G2Aim::after`]).
    fn steer(&self, n_vars: usize, start: Instant, done: Instant, gpu_done: Instant) {
        let Some(aim) = &self.aim else {
            return;
        };
        let cpu = done.duration_since(start).as_secs_f64();
        if cpu <= 0.0 {
            return;
        }
        let late = late(done, gpu_done);
        let mut aim = aim.lock().unwrap_or_else(|e| e.into_inner());
        *aim = aim.after(self.bases.len(), n_vars, late / cpu);
        let grid = (self.bases.len() / G2_SHARE_GRID).max(1);
        let share = (aim.at / grid as f64).round() as usize * grid;
        let share = share.min(self.bases.len());
        // With the command buffers' own times, see `cb::wait_ok`: the share this proof
        // ran at is the previous line's.
        if std::env::var_os("G16_METAL_CB_TIMES").is_some() {
            eprintln!(
                "[g2] pool {:.2} ms, done {:+.2} ms after the GPU: share {share} of {n_vars}",
                cpu * 1e3,
                late * 1e3,
            );
        }
        self.share.store(share, Ordering::Relaxed);
    }
}

/// Where [`G2Tail::steer`] is: the share it aims at, in bases and before the grid,
/// and how late the pool was in the proof before, as [`Self::after`] takes it.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct G2Aim {
    at: f64,
    late: f64,
}

impl G2Aim {
    /// The aim after one more proof, for a tail of `len` of the `n_vars`: `late` is how
    /// long after the GPU's last result the pool finished, over how long the pool ran.
    ///
    /// It moves only when this proof and the one before agree on which of the two
    /// finished last. One proof that another process held up says the pool was late
    /// on a circuit whose GPU finishes 14 ms after it: railgun-13x01, 80 proofs at
    /// load 7 to 12, left a share of none three times without this, each time for one
    /// proof. The clamp is near what a proof at the wrong share reads (5 ms of 65 on
    /// js_16x16_d32), so that a proof the GPU lost 20 ms on moves the aim no further
    /// than an ordinary one: at 0.15 the share fell twice as fast as it rose.
    fn after(self, len: usize, n_vars: usize, late: f64) -> Self {
        let at = if late * self.late > 0.0 {
            let step = late.clamp(-G2_STEER_CLAMP, G2_STEER_CLAMP);
            (self.at + G2_STEER_GAIN * n_vars as f64 * step).clamp(0.0, len as f64)
        } else {
            self.at
        };
        Self { at, late }
    }
}

/// The part of the B query a [`G2Tail`] holds, and so the most the GPU can take.
const G2_TAIL_DIV: usize = 8;
/// The domain from which a key gets no [`G2Tail`].
const G2_TAIL_MAX_DOMAIN: usize = 1 << 20;
/// Steps of the share across a [`G2Tail`].
const G2_SHARE_GRID: usize = 32;
/// How much of the query one proof moves the aim by, per unit of [`G2Aim::after`]'s `late`.
const G2_STEER_GAIN: f64 = 0.2;
/// The most `late` one proof is taken at, either way.
const G2_STEER_CLAMP: f64 = 0.08;

impl BG2 {
    /// Where stage 6 runs for this key, see [`g2_on_cpu`], with the bases put there.
    fn new(
        msm: &MetalMsm,
        v: Vec<G2Affine>,
        domain_size: usize,
        work: Work,
    ) -> Result<Self, ProveError> {
        if g2_on_cpu(&v, domain_size, work) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(g2_pool_threads(domain_size))
                .thread_name(|i| format!("metal-g2-{i}"))
                .build()
                .map_err(|e| bad(format!("stage 6 thread pool: {e}")))?;
            let tail = if work == Work::Variable
                && overlap_pays(domain_size)
                && domain_size < G2_TAIL_MAX_DOMAIN
            {
                G2Tail::new(msm, &v)?
            } else {
                None
            };
            Ok(BG2::Cpu {
                bases: v,
                pool,
                tail,
            })
        } else {
            let bases = msm.upload_g2_bases(&v);
            snarkrs_groth16::malloc::release(v);
            Ok(BG2::Gpu(bases?))
        }
    }
}

/// Threads in stage 6's pool: every core where the batch is split (see
/// [`overlap_pays`]), one fewer below that.
///
/// Below the split the proof thread is the critical path from the first submission to
/// the last readback, and a pool on every core competes with it once stage 6 starts
/// before `compute_h`: on twelve threads js_2x2_d32's host work between the transforms
/// and the MSM batch took 4 to 6 ms instead of 1.3, and the proof read 14.3 to 15.3 ms
/// against 14.1 to 14.3 with stage 6 started late. On eleven it reads 12.6. Stage 6
/// does not notice the missing thread there (11.7 ms on either), and at 2^17 and up,
/// where it is the critical path, the pool keeps every core.
fn g2_pool_threads(domain_size: usize) -> usize {
    let n = rayon::current_num_threads();
    if overlap_pays(domain_size) {
        n
    } else {
        n.saturating_sub(1).max(1)
    }
}

/// Whether stage 6 runs on the CPU, on a pool of its own, while the GPU runs stages 5, 7,
/// 8 and 9.
///
/// The G2 MSM is the one this GPU is worst at (three Fq products per Fq2 product and a
/// 256-byte reduce entry), and the CPU pool is otherwise idle for the whole proof. The
/// pool is its own rather than the global one because stages 0 to 4 and the MSM's
/// scalar classify and combine run on the global pool, and behind a busy G2 MSM they
/// waited: rsa2048 constant-work's ntt went from 19 ms to 132.
///
/// Variable work moves it everywhere. Warm on the M2 Max, interleaved medians against the
/// GPU-only batch: js_16x16_d32 90.8 ms to 67.6, anon-aadhaar 186.1 to 175.3,
/// js_384x384_d32 1436 to 1125, railgun-13x01 90.2 to 52.4, js_8x8_d32 54.9 to 39.0,
/// js_2x2_d16 14.8 to 8.9, rsa2048 35.1 to 31.6, sha256 even. keccak256 is the one that
/// does not gain: 27.3 to 27.9 at the median, 26.8 to 26.1 at the minimum. Its B query is
/// half infinity and its witness mostly bits, so the GPU's G2 job was nearly free, and
/// what is left is the pool's contention with stages 0 to 4 (ntt 9.1 to 9.8 ms).
///
/// Constant work makes the CPU pay for every finite base, so the decision is the key's
/// finite G2 bases against the domain, both fixed by the key and not the witness. It won
/// at 0.23 of the domain (anon-aadhaar, 636 ms to 416), 0.35 (js_16x16_d32, 115 to 88),
/// 0.47 (keccak256, 154 to 111), 0.55 (js_1x1_d8, 18.7 to 11.6) and 0.57 (tornado, 40.9
/// to 33.7), and lost at 0.71 (rsa2048, 129 to 164), so the line sits at 5/8.
///
/// `G16_METAL_G2_CPU=0` or `=1` forces it either way, for re-measuring.
fn g2_on_cpu(bases: &[G2Affine], domain_size: usize, work: Work) -> bool {
    match std::env::var("G16_METAL_G2_CPU")
        .ok()
        .and_then(|v| v.parse::<u8>().ok())
    {
        Some(0) => false,
        Some(_) => true,
        None => match work {
            Work::Variable => true,
            Work::Constant => {
                let finite = bases.iter().filter(|p| !p.infinity).count();
                finite * 8 <= domain_size * 5
            }
        },
    }
}

impl PreparedCircuit for MetalCircuit {
    /// Always [`crate::stages::TAG`] ("metal"), and that is a claim about what ran: no stage
    /// in this backend has a CPU fallback, so the name cannot be describing a proof the CPU
    /// did. Stage 6 on the pool is concurrent with the GPU's four, not instead of them.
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
        self.resident
            .compute_h_with(&self.stages, witness, self.work, t)
    }

    fn msms(
        &self,
        witness: &[Fr],
        h: &HPoly,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        self.msms_with(witness, h, t, None)
    }

    /// Without this the trait default reports "no H" for every device handle, so
    /// `snarkrs trace` on this backend would print the H rows empty. Debugging seam only:
    /// it costs a full-domain readback, which is the round trip [`HPoly`] exists to avoid.
    fn h_to_host(&self, h: &HPoly) -> Option<Vec<Fr>> {
        match h.require_handle::<HHandle>(crate::stages::TAG) {
            Ok(Some(handle)) => handle.to_host(),
            Ok(None) => h.to_host().map(<[Fr]>::to_vec),
            Err(_) => None,
        }
    }

    /// Stages 0-9, with stages 5-8 started before `H` exists.
    ///
    /// Only stage 9 reads the buffer stage 4 writes; the other four MSMs read the
    /// witness, which is in hand before `compute_h` starts. [`HStages`] and [`MetalMsm`]
    /// own separate command queues, so the witness batch is committed from a second
    /// thread while the compute_h command buffers run, and the device interleaves the
    /// two. The H MSM then goes out as its own batch once `compute_h` has returned.
    ///
    /// When the GPU has a share of stage 6 (see [`G2Tail`]) the H MSM goes out behind
    /// the transforms instead, on their queue and before they are waited on, as
    /// [`Self::msms_behind_h`]'s batch does. The pool holds every core by then, and
    /// what the host does between stage 4 and the batch waited for one: on js_8x8_d32
    /// the witness batch ended at 20.9 ms, H's started at 28.5, and the GPU was idle
    /// between them. Without a share the first order stands. Behind the transforms the
    /// device ran the witness batch last, and railgun-13x01, which waits on the GPU
    /// and not the pool, read 53.1 ms against 52.7 with that batch's combine at its
    /// end in place of H's.
    ///
    /// Splitting the five-job batch is not free, and worse, its price is not fixed: the
    /// witness jobs lose their seat in the concurrent encoder beside H's accumulation,
    /// a second submission is paid, and the device arbitrates the two queues however it
    /// likes. See [`overlap_pays`] for the measured consequences and for why the split
    /// only happens at [`OVERLAP_MIN_DOMAIN`] and above. Below it the GPU runs the trait's
    /// own sequence, one five-job batch after `compute_h`, and only the host moves: the
    /// witness upload and stage 6 on the CPU pool start before `compute_h` instead of
    /// after it, since neither reads `h`. The CPU backend keeps the sequential default
    /// everywhere: there the same overlap measured even, since work stealing already
    /// absorbs the witness MSMs either way.
    fn h_and_msms(&self, witness: &[Fr], t: &mut StageTimings) -> Result<MsmOutputs, ProveError> {
        self.check_witness(witness)?;
        if !overlap_pays(self.pk.domain_size) {
            return std::thread::scope(|s| {
                let (cpu_b_g2, said) = self.b_g2_on_cpu(s, witness).unzip();
                let w = s.spawn(move || self.upload_witness(witness, said));
                if self.work == Work::Constant {
                    let h = self.compute_h(witness, t)?;
                    let (w, split) = w.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                    return self.msms_with(witness, &h, t, Some((w, split, cpu_b_g2)));
                }
                self.msms_behind_h(witness, t, w, cpu_b_g2)
            });
        }
        let start = Instant::now();

        let mut compute_h_us = 0u64;
        let (h_out, wit_out) = std::thread::scope(|s| {
            let (cpu_b_g2, said) = self.b_g2_on_cpu(s, witness).unzip();
            // What the last proofs left the tail, which is this one's unless the pool
            // groups its witness.
            let shared =
                matches!(&self.b_g2, BG2::Cpu { tail: Some(tail), .. } if tail.share() > 0);
            #[cfg(any(test, feature = "fault-inject"))]
            let handoff = crate::cb::inject::handoff();
            let wit = s.spawn(move || {
                #[cfg(any(test, feature = "fault-inject"))]
                let _adopted = crate::cb::inject::Handoff::adopt(handoff);
                let (w, split) = self.upload_witness(witness, said)?;
                let out = self.msm.msm_batch(&self.witness_jobs(&w, split))?;
                Ok((out, split))
            });
            let h_out = (|| {
                if self.work == Work::Variable && shared {
                    // Stage 9 goes out behind the transforms, as in `msms_behind_h`.
                    let h_us = t.gather_us + t.ntt_us;
                    let out = self.batch_behind_h(witness, t, &mut || Ok(Vec::new()))?;
                    compute_h_us = t.gather_us + t.ntt_us - h_us;
                    return Ok(out);
                }
                let t0 = Instant::now();
                let h = self.compute_h(witness, t)?;
                compute_h_us = t0.elapsed().as_micros() as u64;
                let h_scalars = self.h_scalars(&h)?;
                // `h` stays alive across the batch: the scratch behind its handle owns
                // the buffer `h_scalars` reads.
                self.msm.msm_batch(&[self.h_job(&h_scalars)])
            })();
            let wit_out = wit
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e))
                .and_then(|(out, split)| self.witness_results(out, cpu_b_g2, split));
            (h_out, wit_out)
        });
        let (a_g1, b_g2, b_g1, l_g1) = wit_out?;
        let h_out = h_out?;
        if h_out.len() != 1 {
            return Err(bad(format!("msm_batch returned {} h results", h_out.len())));
        }
        let h_g1 = h_out[0].g1()?;
        // The witness batch overlaps stages 0-4 here, so the MSMs no longer have a wall
        // window of their own. `msm_us` takes what they add beyond `compute_h`, which
        // keeps the stage fields summing to the proof instead of double-counting the
        // overlap. `compute_h` filled `gather_us` and `ntt_us` itself, above.
        t.msm_us += (start.elapsed().as_micros() as u64).saturating_sub(compute_h_us);

        Ok(MsmOutputs {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1,
        })
    }
}

/// `Backend` and `PreparedCircuit` both require `Send + Sync`, and the whole reason
/// `prepare` is a separate call is that one resident key is proved against from many
/// threads. If a `!Sync` field ever lands on either struct this stops compiling here
/// rather than at the `Box<dyn PreparedCircuit>` coercion, where the error names the
/// trait object instead of the field.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MetalBackend>();
    assert_send_sync::<MetalCircuit>();
};

#[cfg(test)]
mod tests {
    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    use super::*;
    use snarkrs_formats::{wtns::Witness, Matrix, VerifyingKey};
    use snarkrs_groth16::prove::prove_with_blinders;
    use snarkrs_groth16::verify::verify;
    use std::path::{Path, PathBuf};

    #[test]
    #[ignore = "requires a Metal device and bench/artifacts/tiny_mul/circuit.zkey"]
    fn key_retention_releases_only_metal_bulk_storage() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/tiny_mul/circuit.zkey");
        let expected = ProvingKey::load(&path).expect("tiny_mul key");
        assert!(!expected.a_query.is_empty());
        assert!(!expected.vk.ic.is_empty());
        let circuit = MetalBackend::new()
            .expect("Metal device")
            .prepare(ProvingKey::load(&path).unwrap())
            .unwrap();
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
                key.b_g2_query.len(),
                key.l_query.len(),
                key.h_query.len()
            ],
            [0; 5]
        );
        assert_eq!(
            [
                key.a_query.capacity(),
                key.b_g1_query.capacity(),
                key.b_g2_query.capacity(),
                key.l_query.capacity(),
                key.h_query.capacity()
            ],
            [0; 5]
        );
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

    fn artifacts() -> Vec<(String, PathBuf)> {
        let Ok(root) = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts")
            .canonicalize()
        else {
            return Vec::new();
        };
        let Ok(entries) = std::fs::read_dir(&root) else {
            return Vec::new();
        };
        let mut out: Vec<(String, PathBuf)> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|d| {
                ["circuit.zkey", "circuit.wtns", "vkey.json"]
                    .iter()
                    .all(|f| d.join(f).is_file())
            })
            .map(|d| (d.file_name().unwrap().to_string_lossy().into_owned(), d))
            .collect();
        out.sort();
        out
    }

    /// An empty artifact directory reports a skip on stderr rather than passing
    /// silently, so a missing fixture cannot be mistaken for a green backend.
    fn for_each(test: &str, f: impl Fn(&str, &Path)) {
        let found = artifacts();
        if found.is_empty() {
            resources::skip(format_args!("{test}: no artifacts under bench/artifacts"));
            return;
        }
        for (name, dir) in &found {
            eprintln!("{test}: {name}");
            f(name, dir);
        }
    }

    /// The public signals are the witness prefix, which is what snarkjs publishes. Taken
    /// from the witness rather than parsed out of `public.json` so this crate needs no
    /// JSON dependency to test the whole pipeline.
    fn load(dir: &Path) -> (Box<dyn PreparedCircuit>, Vec<Fr>, VerifyingKey) {
        load_on(dir, MetalBackend::new().unwrap())
    }

    fn load_on(
        dir: &Path,
        backend: MetalBackend,
    ) -> (Box<dyn PreparedCircuit>, Vec<Fr>, VerifyingKey) {
        let pk = ProvingKey::load(&dir.join("circuit.zkey")).unwrap();
        let witness = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
        let vk = VerifyingKey::from_json(&dir.join("vkey.json")).unwrap();
        let circuit = backend.prepare(pk).unwrap();
        (circuit, witness, vk)
    }

    /// The test this backend exists to pass: every stage on the GPU, our own verifier as
    /// the oracle. Blinders are fixed rather than random so a failure is reproducible;
    /// the randomised path is exercised through the CLI.
    #[test]
    fn a_metal_proof_verifies_on_every_artifact() {
        for_each("a_metal_proof_verifies_on_every_artifact", |name, dir| {
            let (circuit, witness, vk) = load(dir);
            assert_eq!(circuit.backend_name(), "metal", "{name}");
            let public = witness[1..=circuit.n_public()].to_vec();
            let mut t = StageTimings::default();
            let proof = prove_with_blinders(
                circuit.as_ref(),
                &witness,
                Fr::from(31337u64),
                Fr::from(4242u64),
                &mut t,
            )
            .unwrap();
            verify(&vk, &public, &proof).unwrap_or_else(|e| panic!("{name}: {e}"));
            // A backend that reported nothing would make `bench` print a free prover.
            assert!(t.msm_us > 0, "{name}: msms reported no time");
        });
    }

    /// The constant-work backend proves every artifact, and at pinned blinders its proof
    /// is the variable one bit for bit: the two paths compute the same five points by
    /// different routes, so any drift between them is a wrong MSM, not a different proof.
    #[test]
    fn a_constant_work_metal_proof_is_the_variable_one() {
        for_each(
            "a_constant_work_metal_proof_is_the_variable_one",
            |name, dir| {
                let (constant, witness, vk) = load_on(dir, MetalBackend::constant_work().unwrap());
                let (variable, _, _) = load(dir);
                let public = witness[1..=constant.n_public()].to_vec();
                let mut t = StageTimings::default();
                let (r, s) = (Fr::from(31337u64), Fr::from(4242u64));
                let proof = prove_with_blinders(constant.as_ref(), &witness, r, s, &mut t).unwrap();
                verify(&vk, &public, &proof).unwrap_or_else(|e| panic!("{name}: {e}"));
                let want = prove_with_blinders(variable.as_ref(), &witness, r, s, &mut t).unwrap();
                assert_eq!(proof.a, want.a, "{name}");
                assert_eq!(proof.b, want.b, "{name}");
                assert_eq!(proof.c, want.c, "{name}");
            },
        );
    }

    /// `snarkrs_groth16::trace` is the only caller and it takes the trait default unless a
    /// backend overrides it; the default cannot see through a device handle, so without
    /// the override every Metal trace recorded "no H".
    #[test]
    fn h_to_host_reads_the_device_handle_back() {
        for_each("h_to_host_reads_the_device_handle_back", |name, dir| {
            let (circuit, witness, _) = load(dir);
            let mut t = StageTimings::default();
            let h = circuit.compute_h(&witness, &mut t).unwrap();
            assert!(
                h.to_host().is_none(),
                "{name}: H did not stay on the device"
            );
            let host = circuit
                .h_to_host(&h)
                .unwrap_or_else(|| panic!("{name}: no H"));
            assert_eq!(host.len(), circuit.domain_size(), "{name}");
            let cpu = snarkrs_groth16::cpu::CpuBackend::new()
                .prepare(ProvingKey::load(&dir.join("circuit.zkey")).unwrap())
                .unwrap();
            let want = cpu.compute_h(&witness, &mut t).unwrap();
            assert_eq!(host.as_slice(), want.to_host().expect("cpu h"), "{name}");
        });
    }

    /// The domain vectors go to one MSM at a time. Two MSMs over the same H at once would
    /// scatter their digit entries into one buffer, so the second has to get `None` and
    /// take its entries from the pool.
    #[test]
    fn h_lends_its_domain_vectors_to_one_msm_at_a_time() {
        for_each(
            "h_lends_its_domain_vectors_to_one_msm_at_a_time",
            |name, dir| {
                let (circuit, witness, _) = load(dir);
                let mut t = StageTimings::default();
                let h = circuit.compute_h(&witness, &mut t).unwrap();
                let handle = h.device_handle::<HHandle>(crate::stages::TAG).unwrap();
                let first = handle.lend_entries();
                assert!(first.is_some(), "{name}: nothing lent");
                assert!(handle.lend_entries().is_none(), "{name}: lent twice");
                drop(first);
                assert!(handle.lend_entries().is_some(), "{name}: never given back");
            },
        );
    }

    /// Stage 6 is the same point whatever share of the query the GPU took: none of it,
    /// one base, all but one, all of it. The tail here is the whole query, pinned, on
    /// every artifact, so the three submission shapes all carry the job: the split
    /// batches, the batch behind the transforms and the trait's own `msms`.
    #[test]
    fn a_g2_share_gives_the_same_point() {
        let backend = MetalBackend::new().unwrap();
        for_each("a_g2_share_gives_the_same_point", |name, dir| {
            let pk = ProvingKey::load(&dir.join("circuit.zkey")).unwrap();
            let witness = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
            let mut circuit = MetalCircuit::new(
                backend.stages.clone(),
                backend.msm.clone(),
                pk,
                Work::Variable,
            )
            .unwrap();
            // A grouped witness leaves the GPU no share.
            circuit.group = Some(Pool::Plain);
            let BG2::Cpu { bases, tail, .. } = &mut circuit.b_g2 else {
                panic!("{name}: stage 6 is not on the pool");
            };
            let n = bases.len();
            let want = CpuMsm::new().msm_g2(bases, &witness);
            *tail = Some(G2Tail {
                bases: backend.msm.upload_g2_bases(bases).unwrap(),
                share: AtomicUsize::new(0),
                aim: None,
            });
            let mut shares = vec![0, 1, 2, n / 7, n / 2, n - 1, n];
            shares.retain(|&share| share <= n);
            shares.dedup();
            for share in shares {
                let BG2::Cpu {
                    tail: Some(tail), ..
                } = &circuit.b_g2
                else {
                    unreachable!("set above");
                };
                tail.share.store(share, Ordering::Relaxed);
                let mut t = StageTimings::default();
                let out = circuit.h_and_msms(&witness, &mut t).unwrap();
                assert_eq!(out.b_g2, want, "{name}: share {share} of {n}, h_and_msms");
                let h = circuit.compute_h(&witness, &mut t).unwrap();
                let out = circuit.msms(&witness, &h, &mut t).unwrap();
                assert_eq!(out.b_g2, want, "{name}: share {share} of {n}, msms");
            }
        });
    }

    /// A witness the pool groups gives the five points of one it does not, in
    /// `h_and_msms` and in `msms`, whatever the pool takes of it; constant work never
    /// groups.
    #[test]
    fn a_grouped_witness_gives_the_same_points() {
        let backend = MetalBackend::new().unwrap();
        for_each("a_grouped_witness_gives_the_same_points", |name, dir| {
            let pk = ProvingKey::load(&dir.join("circuit.zkey")).unwrap();
            let witness = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
            let mut circuit = MetalCircuit::new(
                backend.stages.clone(),
                backend.msm.clone(),
                pk,
                Work::Variable,
            )
            .unwrap();
            let points = |out: &MsmOutputs| (out.a_g1, out.b_g2, out.b_g1, out.l_g1, out.h_g1);
            circuit.group = Some(Pool::Plain);
            assert!(circuit.groups(&witness).is_none(), "{name}");
            let mut t = StageTimings::default();
            let want = points(&circuit.h_and_msms(&witness, &mut t).unwrap());
            for pool in [Pool::G2, Pool::All] {
                circuit.group = Some(pool);
                let groups = circuit.groups(&witness).expect("forced");
                let BG2::Cpu { bases, .. } = &circuit.b_g2 else {
                    panic!("{name}: stage 6 is not on the pool");
                };
                assert_eq!(circuit.pool_takes(&groups, bases), pool, "{name}");
                let out = circuit.h_and_msms(&witness, &mut t).unwrap();
                assert_eq!(points(&out), want, "{name}: {pool:?}, h_and_msms");
                let h = circuit.compute_h(&witness, &mut t).unwrap();
                let out = circuit.msms(&witness, &h, &mut t).unwrap();
                assert_eq!(points(&out), want, "{name}: {pool:?}, msms");
            }
            circuit.work = Work::Constant;
            assert!(circuit.groups(&witness).is_none(), "{name}");
        });
    }

    /// The rules: the CPU prover's for the grouping, and the pool's additions against the
    /// domain for what it takes. js_8x8_d32's witness passes both and keccak256's, of
    /// bits, neither; below the split nothing groups.
    #[test]
    fn the_pool_takes_a_witness_by_the_rules() {
        assert!(worth_grouping(100, 80) && !worth_grouping(100, 81));
        assert!(!worth_grouping(0, 0) && !worth_grouping(7, 7));
        let domain = 1 << 10;
        let live = |members, groups| [(members, groups), (0, 0), (0, 0)];
        assert!(pool_pays(domain, live(9 * domain, 0)));
        assert!(!pool_pays(domain, live(9 * domain + 1, 0)));
        assert!(pool_pays(domain, [(0, 0); 3]));
        // A group is twenty additions and one in G2 two.
        assert!(pool_pays(domain, live(domain, 8 * domain / 20)));
        assert!(!pool_pays(domain, live(domain, 8 * domain / 20 + 1)));
        assert!(pool_pays(domain, [(0, 0), (domain, 0), (4 * domain, 0)]));
        assert!(!pool_pays(
            domain,
            [(0, 0), (domain, 0), (4 * domain + 1, 0)]
        ));

        let found = artifacts();
        let backend = MetalBackend::new().unwrap();
        let takes = |name: &str| {
            let (_, dir) = found.iter().find(|(n, _)| n == name)?;
            let witness = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
            let circuit = backend.load(&dir.join("circuit.zkey")).unwrap();
            assert_eq!(circuit.group, None, "G16_METAL_GROUP is set");
            let BG2::Cpu { bases, .. } = &circuit.b_g2 else {
                panic!("{name}: stage 6 is not on the pool");
            };
            let groups = circuit.groups(&witness);
            Some(groups.map(|groups| circuit.pool_takes(&groups, bases)))
        };
        for (name, want) in [
            ("js_8x8_d32", Some(Pool::All)),
            ("keccak256", None),
            ("js_2x2_d16", None),
        ] {
            match takes(name) {
                Some(got) => assert_eq!(got, want, "{name}"),
                None => resources::skip(format_args!(
                    "the_pool_takes_a_witness_by_the_rules: missing {name}"
                )),
            }
        }
    }

    /// The steering moves towards whichever of the two finished last, by a bounded
    /// step, and stays inside the tail.
    #[test]
    fn the_g2_share_is_steered_towards_the_later_finisher() {
        let (len, n) = (250, 1000);
        let aim = |at: f64, late: f64| G2Aim { at, late };
        let step = G2_STEER_GAIN * 50.0;
        assert_eq!(aim(0.0, 0.05).after(len, n, 0.05).at, step);
        assert_eq!(aim(50.0, -0.05).after(len, n, -0.05).at, 50.0 - step);
        // The first proof, and one that disagrees with the proof before, move nothing
        // and are remembered.
        assert_eq!(G2Aim::default().after(len, n, 0.05), aim(0.0, 0.05));
        assert_eq!(aim(50.0, -0.05).after(len, n, 0.05), aim(50.0, 0.05));
        assert_eq!(aim(50.0, 0.05).after(len, n, -0.05), aim(50.0, -0.05));
        // One proof that another process held up moves it no further than this.
        let most = G2_STEER_GAIN * 1000.0 * G2_STEER_CLAMP;
        assert_eq!(aim(0.0, 0.05).after(len, n, 5.0).at, most);
        assert_eq!(aim(100.0, -0.05).after(len, n, -5.0).at, 100.0 - most);
        assert_eq!(aim(1.0, -0.05).after(len, n, -0.05).at, 0.0);
        assert_eq!(aim(249.0, 0.05).after(len, n, 0.05).at, 250.0);
    }

    /// Zero blinders remove the masking, so the H evaluations are the only thing between
    /// the MSMs and the pairing check. This is the case that fails loudly if stage 4's
    /// buffer, the Montgomery convention or the coset were wrong.
    #[test]
    fn zero_blinders_still_verify() {
        for_each("zero_blinders_still_verify", |name, dir| {
            let (circuit, witness, vk) = load(dir);
            let public = witness[1..=circuit.n_public()].to_vec();
            let mut t = StageTimings::default();
            let proof = prove_with_blinders(
                circuit.as_ref(),
                &witness,
                Fr::from(0u64),
                Fr::from(0u64),
                &mut t,
            )
            .unwrap();
            verify(&vk, &public, &proof).unwrap_or_else(|e| panic!("{name}: {e}"));
        });
    }

    /// `PreparedCircuit` promises one instance is safe to prove with from several
    /// threads, and that promise is the whole reason the per-proof scratch in both kernel
    /// modules is pooled behind a mutex rather than stored on the circuit. A circuit that
    /// handed two in-flight proofs the same H buffer would not crash: it would produce a
    /// proof that simply fails to verify, which is why the check is a verification and
    /// not just a join.
    ///
    /// Four proofs sharing the device is also what gets a command buffer killed for
    /// `ImpactingInteractivity`, which failed this test in 10 of 20 runs before the
    /// proving path retried it. A failure names the artifact, the proof and the error.
    fn prove_concurrently(test: &str, backend: fn() -> Result<MetalBackend, ProveError>) {
        for_each(test, |name, dir| {
            let (circuit, witness, vk) = load_on(dir, backend().unwrap());
            let public = witness[1..=circuit.n_public()].to_vec();
            let circuit = circuit.as_ref();
            let (witness, vk, public) = (&witness, &vk, &public);

            std::thread::scope(|scope| {
                let threads: Vec<_> = (1..=4u64)
                    .map(|i| {
                        let thread = std::thread::Builder::new().name(format!("{name} proof {i}"));
                        thread
                            .spawn_scoped(scope, move || {
                                let mut t = StageTimings::default();
                                let proof = prove_with_blinders(
                                    circuit,
                                    witness,
                                    Fr::from(i * 7),
                                    Fr::from(i * 11),
                                    &mut t,
                                )
                                .unwrap_or_else(|e| panic!("{name}: proof {i}: {e}"));
                                verify(vk, public, &proof)
                                    .unwrap_or_else(|e| panic!("{name}: proof {i} verifies: {e}"));
                            })
                            .unwrap()
                    })
                    .collect();
                for t in threads {
                    t.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                }
            });
        });
    }

    #[test]
    fn one_metal_circuit_proves_concurrently() {
        prove_concurrently("one_metal_circuit_proves_concurrently", MetalBackend::new);
    }

    #[test]
    fn one_constant_work_circuit_proves_concurrently() {
        prove_concurrently(
            "one_constant_work_circuit_proves_concurrently",
            MetalBackend::constant_work,
        );
    }

    /// Every submission of a proof failed in turn, once, after the GPU had finished it,
    /// and the retry must give the unfaulted proof bit for bit. A retry that re-ran an
    /// in-place transform on its own output, or read counters a previous attempt had
    /// already advanced, gives a different proof here rather than one in a hundred runs
    /// on a busy machine. From `OVERLAP_MIN_DOMAIN` up the witness batch is submitted
    /// from a thread of its own, and each of its submissions is failed in turn through
    /// the handoff. Up to 2^17, which is js_8x8_d32 on that path; with the bound lifted
    /// and `G16_METAL_OVERLAP=0` both work modes passed on every artifact, anon-aadhaar
    /// included, in 467 s.
    fn a_retried_submission_is_exact(
        test: &str,
        backend: fn() -> Result<MetalBackend, ProveError>,
    ) {
        use crate::cb::inject;
        for_each(test, |name, dir| {
            let (circuit, witness, _) = load_on(dir, backend().unwrap());
            if circuit.domain_size() > 1 << 17 {
                return;
            }
            let (r, s) = (Fr::from(31337u64), Fr::from(4242u64));
            let mut t = StageTimings::default();
            let overlap = overlap_pays(circuit.domain_size());
            inject::quick_retries(true);
            inject::arm(None);
            if overlap {
                inject::arm_handoff(None, false);
            }
            let want = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).unwrap();
            let submissions = inject::calls();
            let (handed, _) = inject::handed();
            assert!(submissions > 0, "{name}: no submission was waited on");
            assert_eq!(
                overlap,
                handed > 0,
                "{name}: witness batch submissions {handed}"
            );
            // A status fault and a stale token at every wait in turn: the second is the
            // buffer that says `Completed` without having run, and it must take the
            // same retry as the first.
            for fault in [inject::Fault::Status, inject::Fault::Stale] {
                for at in 0..submissions {
                    inject::arm_with(Some((at, fault)), false);
                    let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t)
                        .unwrap_or_else(|e| panic!("{name}: {fault:?} at wait {at}: {e}"));
                    assert!(
                        inject::fired(),
                        "{name}: wait {at} never failed ({fault:?})"
                    );
                    assert_eq!(got.a, want.a, "{name}: {fault:?} at wait {at}");
                    assert_eq!(got.b, want.b, "{name}: {fault:?} at wait {at}");
                    assert_eq!(got.c, want.c, "{name}: {fault:?} at wait {at}");
                }
                for at in 0..handed {
                    inject::arm(None);
                    inject::arm_handoff(Some((at, fault)), false);
                    let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t)
                        .unwrap_or_else(|e| panic!("{name}: {fault:?} at witness wait {at}: {e}"));
                    let (calls, fired) = inject::handed();
                    assert!(fired, "{name}: witness wait {at} never failed ({fault:?})");
                    assert!(
                        calls > handed,
                        "{name}: {fault:?} at witness wait {at} was not retried"
                    );
                    assert_eq!(got.a, want.a, "{name}: {fault:?} at witness wait {at}");
                    assert_eq!(got.b, want.b, "{name}: {fault:?} at witness wait {at}");
                    assert_eq!(got.c, want.c, "{name}: {fault:?} at witness wait {at}");
                }
            }
            eprintln!("{test}: {name}: {submissions} waits, {handed} on the witness thread");
            inject::arm(None);
            inject::quick_retries(false);
        });
    }

    #[test]
    fn a_retried_submission_gives_the_same_proof() {
        a_retried_submission_is_exact(
            "a_retried_submission_gives_the_same_proof",
            MetalBackend::new,
        );
    }

    #[test]
    fn a_retried_constant_work_submission_gives_the_same_proof() {
        a_retried_submission_is_exact(
            "a_retried_constant_work_submission_gives_the_same_proof",
            MetalBackend::constant_work,
        );
    }

    /// Every dispatch of a proof cut short in turn: the attempt runs whole up to it, half
    /// of it, and nothing after it in its command buffer (or in the attempt), so the
    /// retry runs over a gather that wrote half of A, B and C, an NTT batch stopped
    /// partway through its in-place passes, counters half incremented, a merge half
    /// folded into its buckets. The retried proof must still be the unfaulted one bit
    /// for bit, which holds only if every retried unit starts from inputs no dispatch in
    /// it writes. The fault injector before this one failed a buffer after it had run to
    /// its end, which never tests that. Up to 2^17, the witness thread's dispatches cut
    /// through the handoff, as the wait test above.
    fn a_submission_cut_short_is_retried_exactly(
        test: &str,
        backend: fn() -> Result<MetalBackend, ProveError>,
    ) {
        use crate::cb::inject;
        for_each(test, |name, dir| {
            let (circuit, witness, _) = load_on(dir, backend().unwrap());
            if circuit.domain_size() > 1 << 17 {
                return;
            }
            let (r, s) = (Fr::from(31337u64), Fr::from(4242u64));
            let mut t = StageTimings::default();
            let overlap = overlap_pays(circuit.domain_size());
            inject::quick_retries(true);
            inject::arm(None);
            if overlap {
                inject::arm_handoff(None, false);
            }
            let want = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).unwrap();
            let dispatches = inject::dispatches();
            let handed = inject::handed_dispatches();
            assert!(dispatches > 0, "{name}: no dispatch was encoded");
            assert_eq!(
                overlap,
                handed > 0,
                "{name}: witness batch dispatches {handed}"
            );
            for rest in [inject::Rest::Buffer, inject::Rest::Attempt] {
                for at in 0..dispatches {
                    inject::arm_cut(at, rest);
                    let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t)
                        .unwrap_or_else(|e| panic!("{name}: cut at dispatch {at} ({rest:?}): {e}"));
                    assert!(
                        inject::fired(),
                        "{name}: dispatch {at} was never encoded ({rest:?})"
                    );
                    assert_eq!(got.a, want.a, "{name}: cut at dispatch {at} ({rest:?})");
                    assert_eq!(got.b, want.b, "{name}: cut at dispatch {at} ({rest:?})");
                    assert_eq!(got.c, want.c, "{name}: cut at dispatch {at} ({rest:?})");
                }
                for at in 0..handed {
                    inject::arm(None);
                    inject::arm_handoff_cut(at, rest);
                    let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t)
                        .unwrap_or_else(|e| {
                            panic!("{name}: cut at witness dispatch {at} ({rest:?}): {e}")
                        });
                    let (_, fired) = inject::handed();
                    assert!(
                        fired,
                        "{name}: witness dispatch {at} was never encoded ({rest:?})"
                    );
                    let at = format!("cut at witness dispatch {at} ({rest:?})");
                    assert_eq!(got.a, want.a, "{name}: {at}");
                    assert_eq!(got.b, want.b, "{name}: {at}");
                    assert_eq!(got.c, want.c, "{name}: {at}");
                }
            }
            eprintln!(
                "{test}: {name}: {dispatches} dispatches and {handed} on the witness thread, \
                 each cut twice, retried exactly"
            );
            inject::arm(None);
            inject::quick_retries(false);
        });
    }

    #[test]
    fn a_submission_cut_short_gives_the_same_proof() {
        a_submission_cut_short_is_retried_exactly(
            "a_submission_cut_short_gives_the_same_proof",
            MetalBackend::new,
        );
    }

    #[test]
    fn a_constant_work_submission_cut_short_gives_the_same_proof() {
        a_submission_cut_short_is_retried_exactly(
            "a_constant_work_submission_cut_short_gives_the_same_proof",
            MetalBackend::constant_work,
        );
    }

    /// Every attempt's token is stale from the chosen wait on, so no retry can pass,
    /// and the proof must be refused as a device fault rather than returned: the seal
    /// is a check, not a hint. One wait per stage group (the gather, the MSM batch)
    /// rather than every one, since each case costs `RETRIES` proofs with backoff.
    fn a_stale_token_is_refused(test: &str, backend: fn() -> Result<MetalBackend, ProveError>) {
        use crate::cb::inject;
        for_each(test, |name, dir| {
            let (circuit, witness, _) = load_on(dir, backend().unwrap());
            if circuit.domain_size() > 1 << 12 {
                return;
            }
            let (r, s) = (Fr::from(31337u64), Fr::from(4242u64));
            let mut t = StageTimings::default();
            inject::arm(None);
            prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).unwrap();
            let submissions = inject::calls();
            for at in [0, submissions - 1] {
                inject::arm_with(Some((at, inject::Fault::Stale)), true);
                let err = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t)
                    .err()
                    .unwrap_or_else(|| panic!("{name}: a stale token from wait {at} proved"));
                assert!(err.is_device_fault(), "{name}: wait {at}: {err}");
                assert!(
                    err.to_string().contains("completion token"),
                    "{name}: wait {at}: {err}"
                );
            }
            inject::arm(None);
        });
    }

    #[test]
    fn a_stale_token_is_refused_once_the_retries_are_spent() {
        a_stale_token_is_refused(
            "a_stale_token_is_refused_once_the_retries_are_spent",
            MetalBackend::new,
        );
    }

    #[test]
    fn a_stale_constant_work_token_is_refused_once_the_retries_are_spent() {
        a_stale_token_is_refused(
            "a_stale_constant_work_token_is_refused_once_the_retries_are_spent",
            MetalBackend::constant_work,
        );
    }

    /// One store of each submission in turn is wrong with status and token in place,
    /// the fault no completion check sees (BUG-28). The backend returns one of two
    /// things and never a third: the unfaulted proof, when the wrong word was a window
    /// sum and the on-curve check sent the batch round again, or a proof that does not
    /// verify, when it was a word of H, which stays in the field and reaches the proof.
    /// `prove` wraps this in `verify` and refuses the second at the exit; a caller of
    /// `prove_unchecked` is handed it. From `OVERLAP_MIN_DOMAIN` up the witness batch
    /// goes out from a thread of its own, and each of its submissions is faulted too,
    /// through the handoff; it holds no H, so every one of those is retried. Up to 2^17,
    /// which is js_8x8_d32 on that path and sha256 below it; 2^18 passed as well.
    fn a_wrong_store_is_retried_or_reaches_the_proof(
        test: &str,
        backend: fn() -> Result<MetalBackend, ProveError>,
    ) {
        use crate::cb::inject;
        for_each(test, |name, dir| {
            let (circuit, witness, vk) = load_on(dir, backend().unwrap());
            if circuit.domain_size() > 1 << 17 {
                return;
            }
            let public = witness[1..=circuit.n_public()].to_vec();
            let (r, s) = (Fr::from(31337u64), Fr::from(4242u64));
            let mut t = StageTimings::default();
            let overlap = overlap_pays(circuit.domain_size());
            inject::quick_retries(true);
            inject::arm(None);
            if overlap {
                inject::arm_handoff(None, false);
            }
            let want = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).unwrap();
            let submissions = inject::calls();
            let (handed, _) = inject::handed();
            assert_eq!(
                overlap,
                handed > 0,
                "{name}: witness batch submissions {handed}"
            );
            let (mut retried, mut escaped) = (0, 0);
            for at in 0..submissions {
                inject::arm_with(Some((at, inject::Fault::WrongStore)), false);
                let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t)
                    .unwrap_or_else(|e| panic!("{name}: WrongStore after wait {at}: {e}"));
                assert!(inject::fired(), "{name}: no readback after wait {at}");
                if (got.a, got.b, got.c) == (want.a, want.b, want.c) {
                    retried += 1;
                    assert!(
                        inject::calls() > submissions,
                        "{name}: wait {at}: the unfaulted proof with no retry"
                    );
                } else {
                    escaped += 1;
                    assert!(
                        verify(&vk, &public, &got).is_err(),
                        "{name}: wait {at}: a proof from a wrong store verifies"
                    );
                }
            }
            for at in 0..handed {
                inject::arm(None);
                inject::arm_handoff(Some((at, inject::Fault::WrongStore)), false);
                let got = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t)
                    .unwrap_or_else(|e| panic!("{name}: WrongStore after witness wait {at}: {e}"));
                let (calls, fired) = inject::handed();
                assert!(fired, "{name}: no readback after witness wait {at}");
                assert!(
                    calls > handed,
                    "{name}: witness wait {at}: the wrong store was not retried"
                );
                assert_eq!(got.a, want.a, "{name}: witness wait {at}");
                assert_eq!(got.b, want.b, "{name}: witness wait {at}");
                assert_eq!(got.c, want.c, "{name}: witness wait {at}");
                retried += 1;
            }
            eprintln!(
                "{test}: {name}: {retried} retried ({handed} on the witness thread), \
                 {escaped} reached the proof"
            );
            assert!(retried > 0, "{name}: no wrong window sum was caught");
            assert!(escaped > 0, "{name}: no wrong H word reached the proof");
            inject::arm(None);
        });
    }

    #[test]
    fn a_wrong_store_is_retried_or_fails_the_proof() {
        a_wrong_store_is_retried_or_reaches_the_proof(
            "a_wrong_store_is_retried_or_fails_the_proof",
            MetalBackend::new,
        );
    }

    #[test]
    fn a_constant_work_wrong_store_is_retried_or_fails_the_proof() {
        a_wrong_store_is_retried_or_reaches_the_proof(
            "a_constant_work_wrong_store_is_retried_or_fails_the_proof",
            MetalBackend::constant_work,
        );
    }

    #[test]
    fn a_short_witness_is_rejected_before_any_dispatch() {
        for_each("a_short_witness_is_rejected", |name, dir| {
            let (circuit, witness, _) = load(dir);
            let mut t = StageTimings::default();
            let short = &witness[..witness.len() - 1];
            assert!(
                matches!(
                    circuit.compute_h(short, &mut t),
                    Err(ProveError::WitnessLength { .. })
                ),
                "{name}: compute_h accepted a short witness"
            );
            let h = circuit.compute_h(&witness, &mut t).unwrap();
            assert!(
                matches!(
                    circuit.msms(short, &h, &mut t),
                    Err(ProveError::WitnessLength { .. })
                ),
                "{name}: msms accepted a short witness"
            );
            // And the circuit still works afterwards, so the rejection did not leave a
            // buffer checked out of the pool.
            circuit.msms(&witness, &h, &mut t).unwrap();
        });
    }

    /// What `prepare` actually costs and where it goes, printed rather than asserted:
    /// the numbers are hardware, and a threshold here would be a flaky test.
    ///
    /// Run with
    /// `cargo test -p snarkrs-metal --release --lib measure_prepare -- --ignored --nocapture`.
    ///
    /// The two `MetalBackend::new` calls are the point of the first half. The first one
    /// pays the runtime MSL compile; the second compiles the identical source again in
    /// the same process, and the gap between them is the OS shader cache, not our code.
    /// That is why a benchmark that constructs the backend per proof can look almost
    /// free after the first rep and still be measuring the Metal compiler on rep one.
    #[test]
    #[ignore = "measurement, not a check"]
    fn measure_prepare() {
        let t = Instant::now();
        let backend = MetalBackend::new().unwrap();
        println!("MetalBackend::new  first  {:>8.2} ms", ms(t));
        let t = Instant::now();
        let _second = MetalBackend::new().unwrap();
        println!("MetalBackend::new  second {:>8.2} ms", ms(t));

        println!(
            "{:<16} {:>10} {:>10} {:>10} {:>10}",
            "artifact", "zkey ms", "stages ms", "bases ms", "prepare ms"
        );
        for (name, dir) in artifacts() {
            let t = Instant::now();
            let pk = ProvingKey::load(&dir.join("circuit.zkey")).unwrap();
            let zkey_ms = ms(t);
            let t = Instant::now();
            let circuit = MetalCircuit::new(
                backend.stages.clone(),
                backend.msm.clone(),
                pk,
                Work::Variable,
            )
            .unwrap();
            let total = ms(t);
            let c = circuit.prepare_cost();
            println!(
                "{name:<16} {zkey_ms:>10.2} {:>10.2} {:>10.2} {total:>10.2}",
                c.stages_us as f64 / 1000.0,
                c.bases_us as f64 / 1000.0,
            );
        }
    }

    fn ms(t: Instant) -> f64 {
        t.elapsed().as_secs_f64() * 1000.0
    }

    /// A device handle carrying someone else's tag must not be dereferenced as an
    /// `HHandle`. Since there is no host copy behind it either, the only correct answer
    /// is an error.
    #[test]
    fn an_h_from_another_backend_is_refused() {
        for_each("an_h_from_another_backend_is_refused", |name, dir| {
            let (circuit, witness, _) = load(dir);
            let mut t = StageTimings::default();
            let foreign = HPoly::Device {
                tag: "cuda",
                len: circuit.domain_size(),
                data: std::sync::Arc::new(0u32),
            };
            assert!(
                matches!(
                    circuit.msms(&witness, &foreign, &mut t),
                    Err(ProveError::Backend { .. })
                ),
                "{name}: msms accepted a foreign device handle"
            );
            // A host vector of the wrong length is a different error and must not be
            // conflated with it.
            assert!(matches!(
                circuit.msms(&witness, &HPoly::Host(vec![Fr::from(1u64); 3]), &mut t),
                Err(ProveError::Backend { .. })
            ));
        });
    }
}
