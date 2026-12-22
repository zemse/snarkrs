//! [`BlsWgpuProver`] and [`BlsWgpuCircuit`]: `Backend<Bls12_381>` and
//! `PreparedCircuit<Bls12_381>` over [`super::h`] and [`super::msm`].
//!
//! The async halves ([`BlsWgpuCircuit::compute_h_async`], [`BlsWgpuCircuit::msms_async`])
//! compile on both targets; the blocking trait impls are native only, as for BN254.
//!
//! # Submissions
//!
//! Stages 0 to 4 are one submission, sealed. Stages 5 to 9 are one submission per piece of
//! a sort group (A and B-in-G1 share the witness's sort; H and L, or the merged H+L, have
//! their own; B-in-G2 its own when it runs on the device), each sealed and read back on
//! its own, so a submission macOS cuts short under load is the only thing run again.
//! Every submission is idempotent: it clears or fully rewrites everything it reads that an
//! earlier attempt could have left half written. A piece over `msm::SUBMIT_MADDS` is cut
//! into several submissions, since Chrome loses the device on a kill rather than letting
//! it be retried, and natively an uncut level 0 is one dispatch of tens of milliseconds
//! that macOS kills beside another GPU client (`submit_budget`): the piece keeps its one
//! sort and its one plan, a level 0 runs as dispatches of a few entries of every slice,
//! and a submission ends between two of them or before a job's levels and reduction
//! (`pipes::Steps::submissions`), the sorted entries, the slices' sums, the slots and the
//! buckets staying on the device from one to the next.
//!
//! # The witness grouped by value
//!
//! Under variable work, when the planner's costs say so (`BlsWgpuCircuit::group_witness`),
//! the witness MSMs do not run over the witness: its nonzero entries are grouped by value
//! on the host (`msm::Grouping`), a pre-sum per query adds each value's bases on the
//! device (one mixed addition a member, the same level 0 and levels keyed by group), and
//! A, B in G1, L and the device's B in G2 are one piece over the distinct values' sort,
//! their bases the pre-sums' XYZZ points (`segx`). H then runs alone. The points that come
//! back are the same sums, so a proof is bit for bit what the plain path gives.
//!
//! # B in G2
//!
//! Natively, on an adapter that is not a discrete GPU, B in G2 runs on the CPU beside the
//! device through `snarkrs_msm::bls12_381`'s GLV Pippenger, as BN254's wgpu backend does
//! with its own (`G16_WGPU_CPU_G2=1` or `0` forces it). In a browser, and on a discrete
//! GPU, the device runs it with the same kernels instantiated for G2.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use web_time::Instant;

use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Projective, G2Projective};
use snarkrs_field::{DomainOf, PrimeField, Zero};
use snarkrs_formats::{HBasis, ProvingKeyOf};
use snarkrs_gpu_layout::bls12_381::emit::{Group, Options};
use snarkrs_gpu_layout::bls12_381::PackedFr;
#[cfg(not(target_arch = "wasm32"))]
use snarkrs_groth16::g2_split::G2Share;
use snarkrs_groth16::{HPolyOf, MsmOutputsOf, ProveError, StageTimings};

use super::gen;
use super::h::{encode_to_std, fr_buffer, witness_bytes, HTables};
use super::msm::{
    encode_piece, grouping_pays, horner_g1, horner_g2, pt_bytes, readback_bytes, witness_bits,
    BaseSet, Grouping, Grow, PieceJob, Plan, Presum, ScalarBits, Scalars, Scratch, Work,
};
use super::pipes::{self, Module, Params, Steps};
use crate::device::{bad, WgpuBackend};
use crate::readback::{is_aborted, Readback};

/// The backend's name, and the tag on the `H` it leaves on the device.
pub const NAME: &str = "bls-wgpu";

/// Uniform slots per submission.
const PARAM_SLOTS: u64 = 1024;
/// Attempts at a submission the GPU cut short, counting the first.
const ATTEMPTS: u32 = 8;
/// The readback one piece submission uses: up to three jobs of up to 64 windows of G2.
const PIECE_READBACK: u64 = 3 * 64 * 384;

/// The BLS12-381 WebGPU prover: one device, the point modules, and the integer modules
/// by NTT block size.
pub struct BlsWgpuProver {
    device: Arc<WgpuBackend>,
    opts: Options,
    g1: Arc<Module>,
    g2: Mutex<Option<Arc<Module>>>,
    ints: Mutex<HashMap<u32, Arc<Module>>>,
    g2_on_device: bool,
    #[cfg(not(target_arch = "wasm32"))]
    cpu_g2: Option<Arc<rayon::ThreadPool>>,
    work: Work,
}

impl BlsWgpuProver {
    /// A prover on a device at `G16_WGPU_LIMITS`'s profile.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, ProveError> {
        let profile = crate::device::LimitsProfile::from_env()?;
        let device = pollster::block_on(WgpuBackend::with_profile(profile))?;
        Self::with_device(Arc::new(device))
    }

    /// [`Self::new`] with MSMs and a stage 0 whose work follows the key and not the
    /// witness; see [`Work::Constant`] and `super::msm`'s notes on it.
    ///
    /// Stage 0 multiplies every term of both matrices by its witness value, with no zero or
    /// one shortcut. Every MSM plans from the key alone (every scalar counted as 255 bits),
    /// gives every scalar an entry in every window, a zero digit going to a dummy bucket as
    /// one mixed addition, and adds every spill slot and every bucket of the reduction,
    /// empty ones included. B in G2 runs on the device whatever the adapter: on the CPU
    /// pool (`G16_WGPU_CPU_G2=1`) it is `snarkrs_msm`'s `Work::Constant`, whose batched
    /// fill's conflict rounds follow the scalars, and the device's share of it is pinned
    /// (`G16_BLS_G2_SHARE`, none by default) rather than steered by the clock, which
    /// follows the witness.
    ///
    /// What still follows the witness: the sort's atomics and where each entry lands, so
    /// which bucket runs a `seg0` or `segp` slice holds and which of its stores spill; and
    /// the identity and doubling tails inside each XYZZ addition, which are the CPU's
    /// branches, so an empty bucket's identity in the reduction is the cheap tail. Not
    /// constant time. `h_and_msms` on the M2 Max at load 54 to 61, 8 interleaved rounds,
    /// medians across the real, zeros, ones, bits, one-value and dense witnesses:
    /// js_8x8_d32 298 to 379 ms (variable 190 to 429), js_16x16_d32 520 to 631 (variable
    /// 226 to 641); the zero-heavy witnesses are the fast end. With B in G2 on the CPU pool
    /// js_16x16_d32 ran 580 to 837 at load 52 to 73, the zero-heavy ones the slow end.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn constant_work() -> Result<Self, ProveError> {
        let profile = crate::device::LimitsProfile::from_env()?;
        let device = pollster::block_on(WgpuBackend::with_profile(profile))?;
        Self::with_device_and_work(Arc::new(device), Work::Constant)
    }

    /// Whether this prover runs [`Work::Constant`].
    pub fn work(&self) -> Work {
        self.work
    }

    /// A prover on `device`. Natively, B in G2 goes to the CPU on a non-discrete adapter
    /// unless `G16_WGPU_CPU_G2` says otherwise.
    pub fn with_device(device: Arc<WgpuBackend>) -> Result<Self, ProveError> {
        Self::with_device_and_work(device, Work::Variable)
    }

    /// Same, with the work mode chosen. Under [`Work::Constant`] B in G2 stays on the
    /// device unless `G16_WGPU_CPU_G2=1`.
    pub fn with_device_and_work(device: Arc<WgpuBackend>, work: Work) -> Result<Self, ProveError> {
        let opts = gen::options();
        let g1 = Arc::new(pipes::point_module(&device, &opts, Group::G1)?);
        #[cfg(not(target_arch = "wasm32"))]
        let cpu_g2 = cpu_g2_pool(&device, work)?;
        #[cfg(not(target_arch = "wasm32"))]
        let g2_on_device = cpu_g2.is_none();
        #[cfg(target_arch = "wasm32")]
        let g2_on_device = true;
        Ok(Self {
            device,
            opts,
            g1,
            g2: Mutex::new(None),
            ints: Mutex::new(HashMap::new()),
            g2_on_device,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_g2,
            work,
        })
    }

    pub fn device(&self) -> &Arc<WgpuBackend> {
        &self.device
    }

    /// Whether B in G2 runs on the device.
    pub fn g2_on_device(&self) -> bool {
        self.g2_on_device
    }

    fn int(&self, local_log: u32) -> Result<Arc<Module>, ProveError> {
        let mut ints = self.ints.lock().unwrap();
        if let Some(m) = ints.get(&local_log) {
            return Ok(m.clone());
        }
        let m = Arc::new(pipes::int_module(&self.device, &self.opts, local_log)?);
        ints.insert(local_log, m.clone());
        Ok(m)
    }

    fn g2(&self) -> Result<Arc<Module>, ProveError> {
        let mut g2 = self.g2.lock().unwrap();
        if let Some(m) = &*g2 {
            return Ok(m.clone());
        }
        let m = Arc::new(pipes::point_module(&self.device, &self.opts, Group::G2)?);
        *g2 = Some(m.clone());
        Ok(m)
    }

    /// Uploads `pk` and builds what it needs. The key's query vectors and coefficients are
    /// dropped once on the device (and, for B in G2 on the CPU, in its GLV layout).
    pub fn prepare_circuit(
        &self,
        mut pk: ProvingKeyOf<Bls12_381>,
    ) -> Result<BlsWgpuCircuit, ProveError> {
        let start = Instant::now();
        let gnark = pk.h_basis == HBasis::GnarkBitReversed;
        let domain = if gnark {
            DomainOf::<Bls12_381>::gnark(pk.domain_size)
        } else {
            DomainOf::<Bls12_381>::new(pk.domain_size)
        }
        .map_err(|e| bad(e.to_string()))?;
        if domain.size() != pk.domain_size {
            return Err(bad(format!(
                "domain size {} is not a power of two",
                pk.domain_size
            )));
        }
        let shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;
        if !gnark {
            pk.coeffs
                .check_structure(domain.size(), pk.n_vars)
                .map_err(|e| bad(e.to_string()))?;
        }
        let n_priv = pk
            .n_vars
            .checked_sub(pk.n_public + 1)
            .ok_or_else(|| bad("n_public exceeds n_vars"))?;
        let n = domain.size();
        let h_len = pk.h_basis.bases(n);
        for (what, got, want) in [
            ("A", pk.a_query.len(), pk.n_vars),
            ("B1", pk.b_g1_query.len(), pk.n_vars),
            ("B2", pk.b_g2_query.len(), pk.n_vars),
            ("C", pk.l_query.len(), n_priv),
            ("H", pk.h_query.len(), h_len),
        ] {
            if got != want {
                return Err(bad(format!(
                    "{what} query has {got} bases, expected {want}"
                )));
            }
        }
        if n + pk.n_vars >= 1 << 31 {
            return Err(bad("circuit too large for 31-bit scalar indices"));
        }
        let dev = &self.device;
        let int = self.int(super::h::local_log(n))?;
        // With B in G2 on the CPU, the device still holds the G2 bases and takes a steered
        // tail of the MSM, unless `G16_BLS_G2_SHARE=0` pins it all to the CPU.
        let g2 = if self.g2_on_device || g2_pin() != Some(0.0) {
            Some(self.g2()?)
        } else {
            None
        };
        let tables = HTables::new(dev, &domain, shift, &pk.coeffs, gnark, self.work)?;
        let a = BaseSet::g1(dev, "bls A bases", &[&pk.a_query]);
        let b1 = BaseSet::g1(dev, "bls B1 bases", &[&pk.b_g1_query]);
        let hl = BaseSet::g1(dev, "bls H+L bases", &[&pk.h_query, &pk.l_query]);
        let b2 = match g2 {
            Some(_) => Some(BaseSet::g2(dev, "bls B2 bases", &[&pk.b_g2_query])),
            None => None,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let cpu_g2 = match &self.cpu_g2 {
            Some(pool) => {
                let bases = pool.install(|| snarkrs_msm::bls12_381::G2Bases::new(&pk.b_g2_query));
                Some((pool.clone(), bases))
            }
            None => None,
        };
        let state = State {
            scratch: Scratch::default(),
            wm: fr_buffer(dev, "bls witness (Montgomery)", pk.n_vars),
            ws: fr_buffer(dev, "bls witness (standard)", pk.n_vars),
            abc: [
                fr_buffer(dev, "bls A.w", n),
                fr_buffer(dev, "bls B.w", n),
                fr_buffer(dev, "bls C.w", n),
            ],
            params: dev.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("bls params"),
                size: PARAM_SLOTS * pipes::SLOT,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            seal: Readback::new(dev, "bls stage 0-4 seal", 256)?,
            rb: Readback::new(dev, "bls msm readback", PIECE_READBACK)?,
        };
        for q in [
            &mut pk.a_query,
            &mut pk.b_g1_query,
            &mut pk.l_query,
            &mut pk.h_query,
        ] {
            *q = Vec::new();
        }
        pk.b_g2_query = Vec::new();
        pk.coeffs = snarkrs_formats::CoefficientsOf {
            row_ptr: [Vec::new(), Vec::new()],
            signal: [Vec::new(), Vec::new()],
            value_id: [Vec::new(), Vec::new()],
            values: Vec::new(),
        };
        Ok(BlsWgpuCircuit {
            device: self.device.clone(),
            int,
            g1: self.g1.clone(),
            g2,
            pk,
            n,
            h_len,
            n_priv,
            tables,
            a,
            b1,
            hl,
            b2,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_g2,
            state: Mutex::new(state),
            prepare_us: start.elapsed().as_micros() as u64,
            work: self.work,
            #[cfg(not(target_arch = "wasm32"))]
            g2_share: G2Share::new(
                g2_pin()
                    .unwrap_or(match self.work {
                        Work::Variable => G2_SHARE_START,
                        Work::Constant => 0.0,
                    })
                    .to_bits(),
                false,
            ),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl snarkrs_groth16::Backend<Bls12_381> for BlsWgpuProver {
    fn name(&self) -> &'static str {
        NAME
    }

    fn prepare(
        &self,
        pk: ProvingKeyOf<Bls12_381>,
    ) -> Result<Box<dyn snarkrs_groth16::PreparedCircuit<Bls12_381>>, ProveError> {
        Ok(Box::new(self.prepare_circuit(pk)?))
    }
}

/// The pool B in G2 runs on natively, or `None` to keep it on the device: forced by
/// `G16_WGPU_CPU_G2=1` / `0`, otherwise on for every adapter that is not a discrete GPU
/// under variable work, one thread fewer than the machine has.
#[cfg(not(target_arch = "wasm32"))]
fn cpu_g2_pool(
    device: &WgpuBackend,
    work: Work,
) -> Result<Option<Arc<rayon::ThreadPool>>, ProveError> {
    let on = match std::env::var("G16_WGPU_CPU_G2").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        Ok(v) => {
            return Err(bad(format!(
                "G16_WGPU_CPU_G2 is {v:?}; it takes 1 (B in G2 on the CPU) or 0 (on the device)"
            )))
        }
        Err(_) => {
            work == Work::Variable
                && device.adapter_info().device_type != wgpu::DeviceType::DiscreteGpu
        }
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
        .thread_name(|i| format!("bls-wgpu-b-g2-{i}"))
        .build()
        .map(|p| Some(Arc::new(p)))
        .map_err(|e| bad(format!("the B-G2 thread pool did not start: {e}")))
}

/// Per-circuit device scratch, behind one lock.
struct State {
    scratch: Scratch,
    wm: wgpu::Buffer,
    ws: wgpu::Buffer,
    abc: [wgpu::Buffer; 3],
    params: wgpu::Buffer,
    seal: Readback,
    rb: Readback,
}

/// `H` on the device, standard form: what [`BlsWgpuCircuit::compute_h_async`] returns.
pub struct BlsHandle {
    buf: wgpu::Buffer,
}

/// A BLS12-381 key on the device.
pub struct BlsWgpuCircuit {
    device: Arc<WgpuBackend>,
    int: Arc<Module>,
    g1: Arc<Module>,
    g2: Option<Arc<Module>>,
    pk: ProvingKeyOf<Bls12_381>,
    n: usize,
    /// Bases in the H query: the domain, or one fewer for a gnark key.
    h_len: usize,
    n_priv: usize,
    tables: HTables,
    a: BaseSet,
    b1: BaseSet,
    hl: BaseSet,
    b2: Option<BaseSet>,
    #[cfg(not(target_arch = "wasm32"))]
    cpu_g2: Option<(Arc<rayon::ThreadPool>, snarkrs_msm::bls12_381::G2Bases)>,
    state: Mutex<State>,
    prepare_us: u64,
    work: Work,
    /// Share of B in G2 the device takes (its tail) when the CPU pool runs the rest, as
    /// `f64` bits; steered after each proof towards both finishing together.
    #[cfg(not(target_arch = "wasm32"))]
    g2_share: G2Share,
}

/// Where the steered share starts: B in G2 on this M2 Max's device is about 0.6 of the
/// CPU pool's time, and the device has about four fifths of a proof of its own first.
#[cfg(not(target_arch = "wasm32"))]
const G2_SHARE_START: f64 = 0.15;
/// Least nonzero share: below it the device's fixed cost of a G2 sort outweighs the work.
#[cfg(not(target_arch = "wasm32"))]
const G2_SHARE_MIN: f64 = 0.05;
/// Most of B in G2 the device is ever given.
#[cfg(not(target_arch = "wasm32"))]
const G2_SHARE_MAX: f64 = 0.6;

/// `G16_BLS_G2_SHARE` in thousandths, pinning the share.
fn g2_pin() -> Option<f64> {
    std::env::var("G16_BLS_G2_SHARE")
        .ok()
        .and_then(|v| v.parse::<u16>().ok())
        .map(|p| f64::from(p.min(1000)) / 1000.0)
}

/// Which MSM a job feeds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Out {
    A,
    B1,
    B2,
    H,
    L,
}

/// One job of a [`Piece`].
struct Job<'a> {
    out: Out,
    module: &'a Module,
    group: Group,
    bases: wgpu::Buffer,
    coff: u32,
    xyzz: bool,
}

/// One sort and the jobs over it: a range of a query's bases under the witness or `H`, or
/// the grouped witness's distinct values under every witness query.
struct Piece<'a> {
    /// Scalar `g` is `sa[g]` below `n1` and `sb[sb_off + g - n1]` from there.
    sa: wgpu::Buffer,
    sb: wgpu::Buffer,
    n1: u32,
    sb_off: u32,
    start: u32,
    len: u32,
    /// Whether the scalars it reads include the witness's standard form.
    reads_witness: bool,
    plan: Plan,
    presums: Vec<Presum<'a>>,
    jobs: Vec<Job<'a>>,
}

/// Jobs over one scalar range that share one sort.
struct SortGroup<'a> {
    jobs: Vec<(Out, &'a BaseSet, &'a Module)>,
    range: std::ops::Range<usize>,
    group: Group,
    n1: u32,
    sb_off: u32,
    bits: ScalarBits<'a>,
}

impl BlsWgpuCircuit {
    pub fn n_vars(&self) -> usize {
        self.pk.n_vars
    }

    /// The key, its query vectors and coefficients dropped: what assembly and verification
    /// read.
    pub fn pk(&self) -> &ProvingKeyOf<Bls12_381> {
        &self.pk
    }

    /// Microseconds `prepare` took.
    pub fn prepare_us(&self) -> u64 {
        self.prepare_us
    }

    /// Bytes of bases and tables this circuit holds on the device.
    pub fn device_bytes(&self) -> u64 {
        self.tables.bytes()
            + self.a.bytes()
            + self.b1.bytes()
            + self.hl.bytes()
            + self.b2.as_ref().map_or(0, BaseSet::bytes)
    }

    /// Whether the device holds the B-in-G2 bases: all of B in G2 in a browser, a steered
    /// tail of it natively beside the CPU pool.
    pub fn g2_on_device(&self) -> bool {
        self.b2.is_some()
    }

    /// The work mode of the prover that prepared this circuit.
    pub fn work(&self) -> Work {
        self.work
    }

    /// `PreparedCircuit::check_witness`, which this circuit does not implement on wasm32.
    fn check_witness(&self, w: &[Fr]) -> Result<(), ProveError> {
        snarkrs_groth16::check_witness_len(w.len(), self.pk.n_vars)
    }

    /// `PreparedCircuit::refuse_gnark_key`, which this circuit does not implement on wasm32.
    fn refuse_gnark_key(&self) -> Result<(), ProveError> {
        snarkrs_groth16::refuse_gnark_key(NAME, self.pk.h_basis)
    }

    /// Stages 0 to 4: `H` on the coset, left on the device.
    // The state lock is held across the awaits on purpose: the scratch it guards is in use
    // until the readback resolves. Native callers hold `WgpuBackend::exclusive` and block
    // on this future; a browser worker runs one proof at a time.
    #[allow(clippy::await_holding_lock)]
    pub async fn compute_h_async(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<HPolyOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;
        let dev = &*self.device;
        let h = fr_buffer(dev, "bls H (standard)", self.n);
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let start = Instant::now();
        dev.queue().write_buffer(
            &st.wm,
            0,
            snarkrs_gpu_layout::as_bytes(&witness_bytes(witness)),
        );
        let mut attempt = 1;
        loop {
            let mut params = Params::new(PARAM_SLOTS);
            let mut enc = dev.device().create_command_encoder(&Default::default());
            let mut steps = Steps::new();
            self.tables.encode(
                dev,
                &self.int,
                &mut params,
                &st.params,
                &mut steps,
                &st.wm,
                [&st.abc[0], &st.abc[1], &st.abc[2]],
                &h,
            )?;
            steps.copy(&h, 0, 4);
            params.write(dev, &st.params);
            if profile_steps() {
                let (e, each) = steps.record_each(dev, &st.seal).await?;
                enc = e;
                profile_line(format!("bls-wgpu   steps {}", steps_line(&each)));
            } else {
                steps.record_all(dev, &mut enc, &st.seal)?;
            }
            match st.seal.submit_and_read(dev, enc, 4).await {
                Err(e) if is_aborted(&e) && attempt < ATTEMPTS => {
                    backoff("stages 0 to 4", &e, attempt);
                    attempt += 1;
                }
                r => {
                    r?;
                    break;
                }
            }
        }
        t.ntt_us += start.elapsed().as_micros() as u64;
        if profile() {
            profile_line(format!(
                "bls-wgpu stages 0-4 n {}: {:.2} ms",
                self.n,
                start.elapsed().as_secs_f64() * 1e3
            ));
        }
        Ok(HPolyOf::Device {
            tag: NAME,
            len: self.n,
            data: Arc::new(BlsHandle { buf: h }),
        })
    }

    /// Stages 1 to 4 from the caller's rows, the only way a gnark key proves; a zkey proves
    /// this way too. A, B and C = A*B go into the domain vectors zero padded, written again
    /// by every attempt since the transforms run in place. A gnark key's `H` comes back as
    /// its bit-reversed coefficients, the zkey's on the coset; both standard form.
    // The state lock is held across the awaits on purpose, as in `compute_h_async`.
    #[allow(clippy::await_holding_lock)]
    pub async fn compute_h_from_rows_async(
        &self,
        a_rows: &[Fr],
        b_rows: &[Fr],
        t: &mut StageTimings,
    ) -> Result<HPolyOf<Bls12_381>, ProveError> {
        let n = self.n;
        if a_rows.len() != b_rows.len() || a_rows.len() > n {
            return Err(bad(format!(
                "A.w has {} rows and B.w has {}; both must be one per constraint, at most the \
                 domain size {n}",
                a_rows.len(),
                b_rows.len()
            )));
        }
        let dev = &*self.device;
        let start = Instant::now();
        let c_rows: Vec<Fr> = a_rows.iter().zip(b_rows).map(|(a, b)| *a * b).collect();
        let packed: Vec<Vec<PackedFr>> = [a_rows, b_rows, &c_rows]
            .iter()
            .map(|rows| {
                let mut v = witness_bytes(rows);
                v.resize(n, PackedFr::default());
                v
            })
            .collect();
        let mut c_rows = c_rows;
        snarkrs_groth16::scrub(&mut c_rows);
        t.gather_us += start.elapsed().as_micros() as u64;
        let h = fr_buffer(dev, "bls H (standard)", n);
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let start = Instant::now();
        let gnark = self.tables.gnark();
        let mut attempt = 1;
        let last = loop {
            for (buf, v) in st.abc.iter().zip(&packed) {
                dev.queue()
                    .write_buffer(buf, 0, snarkrs_gpu_layout::as_bytes(v));
            }
            let mut params = Params::new(PARAM_SLOTS);
            let mut enc = dev.device().create_command_encoder(&Default::default());
            let mut steps = Steps::new();
            self.tables.encode_transforms(
                dev,
                &self.int,
                &mut params,
                &st.params,
                &mut steps,
                [&st.abc[0], &st.abc[1], &st.abc[2]],
                &h,
            )?;
            // `bitrev(n - 1) = n - 1`: a gnark key's coefficient `n - 1`, which the H query
            // leaves out, is zero unless the arithmetic went wrong, as `bls-cpu` checks.
            steps.copy_at(&h, (n as u64 - 1) * 32, 0, 32);
            steps.record_all(dev, &mut enc, &st.seal)?;
            params.write(dev, &st.params);
            match st.seal.submit_and_read(dev, enc, 32).await {
                Err(e) if is_aborted(&e) && attempt < ATTEMPTS => {
                    backoff("stages 1 to 4", &e, attempt);
                    attempt += 1;
                }
                r => break r,
            }
        };
        drop(packed);
        let last = last?;
        if gnark && last.iter().any(|&b| b != 0) {
            return Err(bad(format!(
                "H has a nonzero coefficient {}, so the quotient by the vanishing polynomial \
                 is not exact",
                n - 1
            )));
        }
        t.ntt_us += start.elapsed().as_micros() as u64;
        if profile() {
            profile_line(format!(
                "bls-wgpu stages 1-4 from rows n {n}: {:.2} ms",
                start.elapsed().as_secs_f64() * 1e3
            ));
        }
        Ok(HPolyOf::Device {
            tag: NAME,
            len: n,
            data: Arc::new(BlsHandle { buf: h }),
        })
    }

    /// Stages 5 to 9 over `h` from [`Self::compute_h_async`]. With `merged`, H and L are
    /// one MSM and their sum comes back as `l_g1` with `h_g1` zero; B in G2 runs on the
    /// device only if the circuit has it there, and is zero here otherwise.
    // The state lock is held across the awaits on purpose: the scratch it guards is in use
    // until the readback resolves. Native callers hold `WgpuBackend::exclusive` and block
    // on this future; a browser worker runs one proof at a time.
    #[allow(clippy::await_holding_lock)]
    pub async fn msms_async(
        &self,
        witness: &[Fr],
        h: &HPolyOf<Bls12_381>,
        merged: bool,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.refuse_gnark_key()?;
        let mut b2_us = 0;
        self.msms_from(witness, h, merged, 0, &mut b2_us, t).await
    }

    /// [`Self::msms_async`] with the device's B in G2 over `b2_from..`; the device's time
    /// on it goes to `b2_us`.
    #[allow(clippy::await_holding_lock)]
    async fn msms_from(
        &self,
        witness: &[Fr],
        h: &HPolyOf<Bls12_381>,
        merged: bool,
        b2_from: usize,
        b2_us: &mut u64,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        let dev = &*self.device;
        // A host `H` (from another backend's compute_h) is uploaded in standard form.
        let owned;
        let hbuf = match h.require_handle::<BlsHandle>(NAME)? {
            Some(handle) => &handle.buf,
            None => {
                let host = h
                    .to_host()
                    .ok_or_else(|| bad("H is neither on the host nor ours"))?;
                owned = fr_buffer(dev, "bls H (uploaded)", host.len());
                let packed = snarkrs_gpu_layout::bls12_381::PackedScalar::pack_slice(host);
                dev.queue()
                    .write_buffer(&owned, 0, snarkrs_gpu_layout::as_bytes(&packed));
                &owned
            }
        };
        if h.len() != self.n {
            return Err(bad(format!(
                "H has {} entries, the domain is {}",
                h.len(),
                self.n
            )));
        }
        let start = Instant::now();
        let limits = dev.granted_limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        // Under constant work nothing on the host reads a scalar: the plans take lengths.
        // A witness that may run grouped is grouped first, and its bit lengths are its
        // values'.
        let (mut grouping, bits) = match self.work {
            Work::Variable if self.groupable() => {
                let g = Grouping::of(witness, self.pk.n_public + 1);
                let bits = g.witness_bits(witness.len());
                (Some(g), bits)
            }
            Work::Variable => (None, witness_bits(witness)),
            Work::Constant => (None, Vec::new()),
        };
        let npub = self.pk.n_public;
        let hn = self.h_len;
        let (wbits, hlbits) = match self.work {
            Work::Variable => (
                ScalarBits {
                    full: 0,
                    bits: &bits,
                    off: 0,
                },
                ScalarBits {
                    full: hn,
                    bits: &bits,
                    off: npub + 1,
                },
            ),
            Work::Constant => (ScalarBits::constant(), ScalarBits::constant()),
        };
        let b2_dev = match (&self.b2, &self.g2) {
            (Some(b2), Some(g2)) if b2_from < self.pk.n_vars => Some((b2, &**g2)),
            _ => None,
        };
        if let Some(g) = &grouping {
            if !self.grouping_pays(g, &bits, b2_dev.is_some() && b2_from == 0, limit)? {
                grouping = None;
            }
        }
        if profile() {
            profile_line(format!(
                "bls-wgpu witness bits and grouping ({}): {:.2} ms",
                match &grouping {
                    Some(g) => format!("{} values of {} entries", g.groups(), g.keys.len()),
                    None => "plain".to_string(),
                },
                start.elapsed().as_secs_f64() * 1e3
            ));
        }
        let plain = |jobs, range, group, n1, sb_off, bits| SortGroup {
            jobs,
            range,
            group,
            n1,
            sb_off,
            bits,
        };
        let hl = |out, range| {
            plain(
                vec![(out, &self.hl, &*self.g1)],
                range,
                Group::G1,
                hn as u32,
                (npub + 1) as u32,
                hlbits,
            )
        };
        let mut groups = Vec::new();
        if grouping.is_none() {
            groups.push(plain(
                vec![(Out::A, &self.a, &*self.g1), (Out::B1, &self.b1, &*self.g1)],
                0..self.pk.n_vars,
                Group::G1,
                0,
                0,
                wbits,
            ));
        }
        match (merged, grouping.is_some()) {
            (true, false) => groups.push(hl(Out::L, 0..hn + self.n_priv)),
            (false, false) => {
                groups.push(hl(Out::H, 0..hn));
                groups.push(hl(Out::L, hn..hn + self.n_priv));
            }
            // A grouped L leaves H's windows.
            (_, true) => groups.push(hl(Out::H, 0..hn)),
        }
        // The device's B in G2 is grouped with the rest when it is all of it.
        if let (Some((b2, g2)), false) = (b2_dev, grouping.is_some() && b2_from == 0) {
            groups.push(plain(
                vec![(Out::B2, b2, g2)],
                b2_from..self.pk.n_vars,
                Group::G2,
                0,
                0,
                wbits,
            ));
        }

        let mut out = MsmOutputsOf::<Bls12_381> {
            a_g1: G1Projective::zero(),
            b_g2: G2Projective::zero(),
            b_g1: G1Projective::zero(),
            l_g1: G1Projective::zero(),
            h_g1: G1Projective::zero(),
        };
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let st = &mut *guard;

        // Every piece: its scalars, its plan, and the jobs over its sort.
        let mut pieces: Vec<Piece<'_>> = Vec::new();
        if let Some(g) = &grouping {
            pieces.push(self.grouped_piece(st, g, b2_dev.filter(|_| b2_from == 0), limit)?);
        }
        for grp in &groups {
            let set0 = grp.jobs[0].1;
            for (ci, local) in set0.pieces(grp.range.clone()) {
                let chunk_start = set0.chunks[ci].start;
                let gstart = chunk_start + local.start;
                let hist = grp.bits.histogram(gstart..gstart + local.len());
                let plan = Plan::choose_with(&hist, grp.group, limit, self.work)?;
                let mut jobs = Vec::new();
                for (o, set, module) in &grp.jobs {
                    let ch = &set.chunks[ci];
                    if ch.start != chunk_start || ch.len != set0.chunks[ci].len {
                        return Err(bad("jobs of one sort group are chunked differently"));
                    }
                    jobs.push(Job {
                        out: *o,
                        module,
                        group: grp.group,
                        bases: ch.buf.clone(),
                        coff: local.start as u32,
                        xyzz: false,
                    });
                }
                pieces.push(Piece {
                    sa: hbuf.clone(),
                    sb: st.ws.clone(),
                    n1: grp.n1,
                    sb_off: grp.sb_off,
                    start: gstart as u32,
                    len: local.len() as u32,
                    // Only a piece that reaches past H's scalars reads the witness.
                    reads_witness: gstart + local.len() > grp.n1 as usize,
                    plan,
                    presums: Vec::new(),
                    jobs,
                });
            }
        }

        let budget = submit_budget();
        let mut need_std = true;
        let mut horner = web_time::Duration::ZERO;
        if pieces.iter().any(|p| p.reads_witness) {
            dev.queue().write_buffer(
                &st.wm,
                0,
                snarkrs_gpu_layout::as_bytes(&witness_bytes(witness)),
            );
        }
        for piece in &pieces {
            let plan = &piece.plan;
            let piece_start = Instant::now();
            let mut rb_off = Vec::new();
            let mut total = 0;
            for j in &piece.jobs {
                rb_off.push(total);
                total += readback_bytes(plan, j.group);
            }
            let jobs: Vec<PieceJob<'_>> = piece
                .jobs
                .iter()
                .zip(&rb_off)
                .map(|(j, &rb_off)| PieceJob {
                    module: j.module,
                    group: j.group,
                    bases: &j.bases,
                    coff: j.coff,
                    rb_off,
                    xyzz: j.xyzz,
                })
                .collect();
            let mut params = Params::new(PARAM_SLOTS);
            let mut steps = Steps::new();
            if need_std && piece.reads_witness {
                encode_to_std(
                    dev,
                    &self.int,
                    &mut params,
                    &st.params,
                    &mut steps,
                    &st.wm,
                    &st.ws,
                    self.pk.n_vars as u32,
                )?;
                need_std = false;
            }
            encode_piece(
                dev,
                &self.int,
                &mut st.scratch,
                &mut params,
                &st.params,
                &mut steps,
                Scalars {
                    sa: &piece.sa,
                    sb: &piece.sb,
                    n1: piece.n1,
                    sb_off: piece.sb_off,
                },
                piece.start,
                piece.len,
                plan,
                &piece.presums,
                &jobs,
                budget,
                limit,
            )?;
            let subs = if profile_steps() {
                steps.each()
            } else {
                steps.submissions(budget)
            };
            steps.settle(&subs, &mut params);
            params.write(dev, &st.params);
            let mut times = Vec::new();
            let bytes = if profile_steps() {
                let (enc, each) = steps.record_each(dev, &st.rb).await?;
                profile_line(format!("bls-wgpu   steps {}", steps_line(&each)));
                st.rb.submit_and_read(dev, enc, total).await?
            } else {
                let mut bytes = Vec::new();
                for (k, sub) in subs.iter().enumerate() {
                    // Every submission is read back, the last one for the window sums:
                    // the seal's token is what says a submission ran to its end.
                    let read = if k + 1 == subs.len() { total } else { 4 };
                    let sub_start = Instant::now();
                    let mut attempt = 1;
                    bytes = loop {
                        let mut enc = dev.device().create_command_encoder(&Default::default());
                        steps.record(dev, &mut enc, &st.rb, sub.clone())?;
                        match st.rb.submit_and_read(dev, enc, read).await {
                            Err(e) if is_aborted(&e) && attempt < ATTEMPTS => {
                                backoff("an MSM submission", &e, attempt);
                                attempt += 1;
                            }
                            r => break r?,
                        }
                    };
                    times.push((steps.cost(sub.clone()), sub_start.elapsed()));
                }
                bytes
            };
            if piece.jobs.iter().any(|j| j.out == Out::B2) {
                *b2_us += piece_start.elapsed().as_micros() as u64;
            }
            if profile() {
                profile_line(format!(
                    "bls-wgpu msm {:?}{} len {} c {} e {} l0 {} slices {} levels {}+{} groups {}: {:.2} ms{}",
                    piece.jobs.iter().map(|j| j.out).collect::<Vec<_>>(),
                    match piece.presums.first() {
                        Some(p) => format!(" grouped, {} members", p.m),
                        None => String::new(),
                    },
                    piece.len,
                    plan.c,
                    plan.e,
                    plan.l0,
                    plan.slices0,
                    plan.bucket_levels.len(),
                    plan.window_levels.len(),
                    plan.groups,
                    piece_start.elapsed().as_secs_f64() * 1e3,
                    if times.len() > 1 {
                        format!(
                            " in {} submissions ({})",
                            times.len(),
                            times
                                .iter()
                                .map(|(c, t)| format!(
                                    "{:.1} ms for {:.2} M",
                                    t.as_secs_f64() * 1e3,
                                    c / 1e6
                                ))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    } else {
                        String::new()
                    }
                ));
            }
            let decode = Instant::now();
            for (j, &off) in piece.jobs.iter().zip(&rb_off) {
                let b = &bytes[off as usize..(off + readback_bytes(plan, j.group)) as usize];
                match j.out {
                    Out::A => out.a_g1 += horner_g1(b, plan.c),
                    Out::B1 => out.b_g1 += horner_g1(b, plan.c),
                    Out::H => out.h_g1 += horner_g1(b, plan.c),
                    Out::L => out.l_g1 += horner_g1(b, plan.c),
                    Out::B2 => out.b_g2 += horner_g2(b, plan.c),
                }
            }
            horner += decode.elapsed();
        }
        if profile() {
            profile_line(format!(
                "bls-wgpu host Horner: {:.2} ms",
                horner.as_secs_f64() * 1e3
            ));
        }
        // H and a grouped L ran apart; `merged` still returns their sum as one.
        if merged && grouping.is_some() {
            out.l_g1 += std::mem::replace(&mut out.h_g1, G1Projective::zero());
        }
        t.msm_us += start.elapsed().as_micros() as u64;
        Ok(out)
    }

    /// Whether a witness may run grouped: under variable work (`G16_BLS_WGPU_GROUP=0`
    /// says no natively), when every query the grouping reads is one buffer.
    fn groupable(&self) -> bool {
        self.work == Work::Variable
            && group_knob() != Some(false)
            && self.a.chunks.len() == 1
            && self.b1.chunks.len() == 1
            && self.b2.as_ref().is_none_or(|b| b.chunks.len() == 1)
            && self.hl.pieces(self.h_len..self.h_len + self.n_priv).len() <= 1
    }

    /// Whether this proof's witness MSMs run over `g`: when its sums fit a binding and
    /// [`grouping_pays`] (`G16_BLS_WGPU_GROUP=1` forces it natively). `bits`: the witness's
    /// bit lengths; `b2`: B in G2 is one of the MSMs.
    fn grouping_pays(
        &self,
        g: &Grouping,
        bits: &[u8],
        b2: bool,
        limit: u64,
    ) -> Result<bool, ProveError> {
        // The three G1 pre-sums share a buffer.
        if g.groups() == 0 || 3 * g.groups() as u64 * pt_bytes(Group::G2) > limit {
            return Ok(false);
        }
        if group_knob() == Some(true) {
            return Ok(true);
        }
        let whole = ScalarBits {
            full: 0,
            bits,
            off: 0,
        };
        let plain = Plan::choose(&whole.histogram(0..bits.len()), Group::G1, limit, false)?;
        let grouped = Plan::choose(&g.histogram(), Group::G1, limit, true)?;
        Ok(grouping_pays(g.keys.len() as u32, plain.e, grouped.e, b2))
    }

    /// The grouped witness's piece: the grouping on the device, a pre-sum a job, and A, B
    /// in G1, L and (with `b2`) B in G2 over the distinct values' sort.
    fn grouped_piece<'a>(
        &'a self,
        st: &mut State,
        g: &Grouping,
        b2: Option<(&'a BaseSet, &'a Module)>,
        limit: u64,
    ) -> Result<Piece<'a>, ProveError> {
        let dev = &*self.device;
        let groups = g.groups() as u32;
        let s = &mut st.scratch;
        let up = |grow: &mut Grow, label: &str, data: &[u32]| {
            let buf = grow.get(dev, label, data.len() as u64 * 4).clone();
            dev.queue()
                .write_buffer(&buf, 0, bytemuck::cast_slice(data));
            buf
        };
        let [k0, k1] = &mut s.gkeys;
        let [e0, e1] = &mut s.gent;
        let keys = [
            up(k0, "bls group keys", &g.keys),
            up(k1, "bls group keys (L)", &g.lkeys),
        ];
        let ent = [
            up(e0, "bls group members", &g.ent),
            up(e1, "bls group members (L)", &g.lent),
        ];
        let vals = up(&mut s.gvals, "bls group values", &g.values);
        up(&mut s.all, "bls all", &[u32::MAX]);
        let hn = self.h_len;
        let l_at = self
            .hl
            .pieces(hn..hn + self.n_priv)
            .first()
            .map_or((0, 0), |(ci, local)| (*ci, local.start as u32));
        // (output, module, bases, offset of member 0, which member list)
        let mut of: Vec<(Out, &'a Module, &wgpu::Buffer, u32, usize)> = vec![
            (Out::A, &*self.g1, &self.a.chunks[0].buf, 0, 0),
            (Out::B1, &*self.g1, &self.b1.chunks[0].buf, 0, 0),
            (Out::L, &*self.g1, &self.hl.chunks[l_at.0].buf, l_at.1, 1),
        ];
        if let Some((set, module)) = b2 {
            of.push((Out::B2, module, &set.chunks[0].buf, 0, 0));
        }
        let widest = if b2.is_some() { Group::G2 } else { Group::G1 };
        let plan = Plan::choose(&g.histogram(), widest, limit, true)?;
        // The G1 jobs' sums back to back in one buffer, B in G2's in another.
        let [s1, s2] = &mut s.gsum;
        let sums = [
            s1.get(dev, "bls group sums", 3 * u64::from(groups) * 192)
                .clone(),
            s2.get(dev, "bls group sums (G2)", u64::from(groups) * 384)
                .clone(),
        ];
        let mut presums = Vec::new();
        let mut jobs = Vec::new();
        for (i, (out, module, bases, coff, list)) in of.into_iter().enumerate() {
            let (group, sums, koff, out_keys) = match out {
                Out::B2 => (Group::G2, &sums[1], 0, groups),
                _ => (Group::G1, &sums[0], i as u32 * groups, 3 * groups),
            };
            presums.push(Presum {
                module,
                group,
                bases: bases.clone(),
                coff,
                keys: keys[list].clone(),
                ent: ent[list].clone(),
                m: [g.keys.len(), g.lkeys.len()][list] as u32,
                koff,
                out: sums.clone(),
                out_keys,
            });
            jobs.push(Job {
                out,
                module,
                group,
                bases: sums.clone(),
                coff: koff,
                xyzz: true,
            });
        }
        Ok(Piece {
            sa: vals.clone(),
            sb: vals,
            n1: groups,
            sb_off: 0,
            start: 0,
            len: groups,
            reads_witness: false,
            plan,
            presums,
            jobs,
        })
    }

    /// `H` copied down, for traces.
    pub async fn h_to_host_async(&self, h: &HPolyOf<Bls12_381>) -> Option<Vec<Fr>> {
        let handle: &BlsHandle = h.device_handle(NAME)?;
        let dev = &*self.device;
        let bytes = self.n as u64 * 32;
        let rb = Readback::new(dev, "bls H readback", bytes).ok()?;
        let mut enc = dev.device().create_command_encoder(&Default::default());
        rb.copy_from(&mut enc, &handle.buf, 0, bytes).ok()?;
        let data = rb.submit_and_read(dev, enc, bytes).await.ok()?;
        let words: &[u32] = bytemuck::cast_slice(&data);
        words
            .as_chunks::<8>()
            .0
            .iter()
            .map(|w| {
                let mut l = [0u64; 4];
                for (i, x) in l.iter_mut().enumerate() {
                    *x = u64::from(w[2 * i]) | (u64::from(w[2 * i + 1]) << 32);
                }
                Fr::from_bigint(ark_ff::BigInt(l))
            })
            .collect()
    }
}

/// The work one MSM submission may hold, in [`Plan::seg_cost`]'s units: a piece over it
/// is several ([`Steps::submissions`]). [`super::msm::SUBMIT_MADDS`] in a browser
/// ([`super::msm::SUBMIT_MADDS_IOS`] on iOS), where a killed submission loses the device,
/// and natively, where the seal catches a kill and the submission runs again;
/// `G16_BLS_SUBMIT` (millions, 0 for one submission a piece) sets another natively.
///
/// Natively uncut, a 2^18 piece's level 0 is one dispatch of 62 to 69 ms on an M2 Max
/// (rsa2048's L, js_16x16_d32's H). Beside Chrome proving the same circuits, 40 warm
/// proofs of each of five real BLS12-381 circuits ran 14, 0 and 0 submissions again in
/// three runs uncut, and none in three at 4 M; a kill comes in bursts, so a calm run says
/// little. Warm, alone, the cut costs nothing measurable: js_16x16_d32 165.2 ms uncut
/// against 160.8 at 4 M, keccak256 110.4 against 107.4, rsa2048 113.4 against 114.3
/// (medians of 15).
#[cfg(not(target_arch = "wasm32"))]
fn submit_budget() -> Option<f64> {
    match std::env::var("G16_BLS_SUBMIT")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        Some(m) => (m > 0.0).then_some(m * 1e6),
        None => Some(super::msm::SUBMIT_MADDS),
    }
}

#[cfg(target_arch = "wasm32")]
fn submit_budget() -> Option<f64> {
    let b = browser_profile::SUBMIT.with(|b| b.get());
    (b > 0.0).then_some(b)
}

/// `G16_BLS_WGPU_GROUP=1` / `0`: the witness MSMs grouped by value, or not, whatever the
/// planner's costs say. Not read in a browser.
fn group_knob() -> Option<bool> {
    match std::env::var("G16_BLS_WGPU_GROUP").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    }
}

/// `G16_BLS_PROFILE=1`: one line per submission on stderr.
#[cfg(not(target_arch = "wasm32"))]
fn profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("G16_BLS_PROFILE").is_ok_and(|v| v == "1" || v == "2"))
}

#[cfg(not(target_arch = "wasm32"))]
fn profile_line(line: String) {
    eprintln!("{line}");
}

/// [`Steps::record_each`]'s times as a line: each kind's count and wall milliseconds.
fn steps_line(each: &[(&'static str, u32, f64)]) -> String {
    each.iter()
        .map(|(t, n, ms)| format!("{t} x{n} {ms:.2}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// `G16_BLS_PROFILE=2`: every dispatch of an MSM submission is submitted and waited for on
/// its own, and a line gives the wall time of each run of dispatches of one kind. The
/// proof is the same; its time is not, each dispatch paying a submission.
#[cfg(not(target_arch = "wasm32"))]
fn profile_steps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("G16_BLS_PROFILE").is_ok_and(|v| v == "2"))
}

#[cfg(target_arch = "wasm32")]
fn profile_steps() -> bool {
    browser_profile::STEPS.with(|o| o.get())
}

/// The browser's `G16_BLS_PROFILE` and `G16_BLS_SUBMIT`, which has no environment:
/// `bls_set_profile` turns the first on and `bls_take_profile` drains its lines;
/// `bls_set_submit` sets the second.
#[cfg(target_arch = "wasm32")]
pub(crate) mod browser_profile {
    use std::cell::{Cell, RefCell};

    thread_local! {
        pub(crate) static ON: Cell<bool> = const { Cell::new(false) };
        /// [`profile_steps`], which `bls_set_profile_steps` turns on.
        pub(crate) static STEPS: Cell<bool> = const { Cell::new(false) };
        pub(crate) static LINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        /// [`submit_budget`], which `bls_set_submit` moves; 0 is no cut.
        pub(crate) static SUBMIT: Cell<f64> = const { Cell::new(crate::bls12_381::msm::SUBMIT_MADDS) };
    }
}

#[cfg(target_arch = "wasm32")]
fn profile() -> bool {
    browser_profile::ON.with(|o| o.get())
}

#[cfg(target_arch = "wasm32")]
fn profile_line(line: String) {
    browser_profile::LINES.with(|l| l.borrow_mut().push(line));
}

#[cfg(not(target_arch = "wasm32"))]
fn backoff(what: &str, e: &ProveError, attempt: u32) {
    let wait = std::time::Duration::from_millis(200 << attempt);
    eprintln!(
        "bls-wgpu: {what}: {e}; attempt {attempt} of {ATTEMPTS}, retrying in {} ms",
        wait.as_millis()
    );
    std::thread::sleep(wait);
}

#[cfg(target_arch = "wasm32")]
fn backoff(_what: &str, _e: &ProveError, _attempt: u32) {}

/// Where [`BlsWgpuCircuit::prove_blocking`] takes `H` from.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
enum HFrom<'a> {
    /// The caller's, from `compute_h`; H and L stay two MSMs.
    Given(&'a HPolyOf<Bls12_381>),
    /// Stages 0 to 4 on the witness first, H and L merged.
    Witness,
    /// Stages 1 to 4 on the caller's A.w and B.w first, H and L merged.
    Rows(&'a [Fr], &'a [Fr]),
}

#[cfg(not(target_arch = "wasm32"))]
impl BlsWgpuCircuit {
    /// `H` from `from`, then stages 5 to 9 over it.
    async fn h_then_msms(
        &self,
        witness: &[Fr],
        from: HFrom<'_>,
        b2_from: usize,
        b2_us: &mut u64,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        let h = match from {
            HFrom::Given(h) => {
                self.refuse_gnark_key()?;
                return self.msms_from(witness, h, false, b2_from, b2_us, t).await;
            }
            HFrom::Witness => self.compute_h_async(witness, t).await?,
            HFrom::Rows(a, b) => self.compute_h_from_rows_async(a, b, t).await?,
        };
        self.msms_from(witness, &h, true, b2_from, b2_us, t).await
    }

    /// Stages 5 to 9 after `H` from `from`, with B in G2 split between the CPU pool (its
    /// head) and the device (its tail, the steered share) when the circuit has a pool, all
    /// on the device otherwise. Both parts are exact, so the proof is the same bit for bit
    /// whatever the split.
    fn prove_blocking(
        &self,
        witness: &[Fr],
        h_from: HFrom<'_>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        let nv = self.pk.n_vars;
        let Some((pool, bases)) = &self.cpu_g2 else {
            let _gpu = self.device.exclusive();
            let mut b2_us = 0;
            return pollster::block_on(self.h_then_msms(witness, h_from, 0, &mut b2_us, t));
        };
        let share = if self.b2.is_some() {
            f64::from_bits(self.g2_share.get())
        } else {
            0.0
        };
        let from = nv - ((nv as f64 * share) as usize).min(nv);
        let begin = Instant::now();
        std::thread::scope(|s| {
            let cpu = s.spawn(|| {
                let work = match self.work {
                    Work::Variable => snarkrs_msm::bls12_381::Work::Variable,
                    Work::Constant => snarkrs_msm::bls12_381::Work::Constant,
                };
                let sum = pool.install(|| {
                    snarkrs_msm::bls12_381::msm_view_with(
                        bases.view(0..from),
                        &witness[..from],
                        work,
                    )
                });
                (sum, begin.elapsed())
            });
            let mut b2_us = 0;
            let gpu = {
                let _gpu = self.device.exclusive();
                pollster::block_on(self.h_then_msms(witness, h_from, from, &mut b2_us, t))
            };
            let gpu_t = begin.elapsed();
            let wait = Instant::now();
            let (b2, cpu_t) = cpu.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            let mut out = gpu?;
            t.msm_us += wait.elapsed().as_micros() as u64;
            out.b_g2 += b2;
            // The clock follows the witness, which constant work must not show.
            if self.b2.is_some() && g2_pin().is_none() && self.g2_share.steers(self.work) {
                self.steer(
                    share,
                    cpu_t.as_secs_f64(),
                    gpu_t.as_secs_f64(),
                    b2_us as f64 / 1e6,
                );
            }
            Ok(out)
        })
    }

    /// Moves the share towards the split where the CPU's head and the device's whole
    /// section end together: CPU time scales with `1 - share`, the device's B-G2 time with
    /// `share`, and the rest of the device's time is fixed.
    fn steer(&self, share: f64, cpu: f64, gpu: f64, gpu_b2: f64) {
        let next = g2_step(share, cpu, gpu, gpu_b2);
        if profile() {
            profile_line(format!(
                "bls-wgpu B-G2 share {share:.3}: cpu {:.1} ms, device {:.1} ms (B-G2 {:.1}) -> {next:.3}",
                cpu * 1e3,
                gpu * 1e3,
                gpu_b2 * 1e3
            ));
        }
        self.g2_share.set(next.to_bits());
    }
}

/// [`BlsWgpuCircuit::steer`]'s law: the share halfway to the one the two sides' rates say
/// ends them together, none when that is under [`G2_SHARE_MIN`].
#[cfg(not(target_arch = "wasm32"))]
fn g2_step(share: f64, cpu: f64, gpu: f64, gpu_b2: f64) -> f64 {
    let rc = cpu / (1.0 - share).max(1e-3);
    let rg = if share > 0.01 && gpu_b2 > 0.0 {
        gpu_b2 / share
    } else {
        0.6 * rc
    };
    let fixed = (gpu - gpu_b2).max(0.0);
    let target = ((rc - fixed) / (rc + rg)).clamp(0.0, G2_SHARE_MAX);
    // A sort and its levels cost the device about 30 ms whatever the share, so a share
    // too small to repay that is none.
    match 0.5 * share + 0.5 * target {
        x if x < G2_SHARE_MIN => 0.0,
        x => x,
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl snarkrs_groth16::PreparedCircuit<Bls12_381> for BlsWgpuCircuit {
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
        self.n
    }
    fn key(&self) -> &ProvingKeyOf<Bls12_381> {
        &self.pk
    }

    fn compute_h(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<HPolyOf<Bls12_381>, ProveError> {
        let _gpu = self.device.exclusive();
        pollster::block_on(self.compute_h_async(witness, t))
    }

    fn msms(
        &self,
        witness: &[Fr],
        h: &HPolyOf<Bls12_381>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.prove_blocking(witness, HFrom::Given(h), t)
    }

    /// Stages 0 to 9 with H and L as one MSM, and the CPU's part of B in G2 from the start
    /// of stage 0: it reads only the witness.
    fn h_and_msms(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.prove_blocking(witness, HFrom::Witness, t)
    }

    /// Stages 1 to 9 from the caller's rows, the only way a gnark key proves; a zkey proves
    /// this way too. H and L are one MSM.
    fn h_and_msms_from_rows(
        &self,
        witness: &[Fr],
        a_rows: &[Fr],
        b_rows: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.prove_blocking(witness, HFrom::Rows(a_rows, b_rows), t)
    }

    fn h_to_host(&self, h: &HPolyOf<Bls12_381>) -> Option<Vec<Fr>> {
        let _gpu = self.device.exclusive();
        pollster::block_on(self.h_to_host_async(h))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod g2_steering {
    use super::*;

    /// The shares a sequence of proofs steered to from [`G2_SHARE_START`], `(cpu, gpu,
    /// gpu_b2)` seconds each, recorded as `f64` bits from `steer`'s law before it became
    /// [`g2_step`] over the shared `G2Share`: bit for bit.
    #[test]
    fn the_g2_law_replays_its_recorded_sequence() {
        let obs = [
            (0.2, 0.15, 0.02),
            (0.18, 0.16, 0.03),
            (0.3, 0.1, 0.0),
            (0.1, 0.3, 0.05),
            (0.12, 0.2, 0.04),
            (0.25, 0.25, 0.05),
            (0.4, 0.1, 0.01),
            (0.05, 0.5, 0.1),
        ];
        let recorded: [u64; 8] = [
            0x3fcbe17f748fcbb6,
            0x3fcf5c48c54fc6c0,
            0x3fd6ce8b50f0195f,
            0x3fc6ce8b50f0195f,
            0x3fb6ce8b50f0195f,
            0x3fb6ce8b50f0195e,
            0x3fd60d049d51365f,
            0x3fc60d049d51365f,
        ];
        let mut share = G2_SHARE_START;
        let shares: Vec<u64> = obs
            .iter()
            .map(|&(cpu, gpu, gpu_b2)| {
                share = g2_step(share, cpu, gpu, gpu_b2);
                share.to_bits()
            })
            .collect();
        assert_eq!(shares, recorded);
    }
}
