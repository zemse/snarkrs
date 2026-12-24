//! Stages 0 to 4 on the GPU: the CSR gather, the six NTTs, the coset shift and
//! `H = A*B - C`, with the three domain vectors resident in device memory throughout.
//!
//! # What this module is for
//!
//! [`snarkrs_groth16::PreparedCircuit::compute_h`] is a stage *group*, not a primitive, and the
//! reason is here. A trait with an `ntt()` method would force the three vectors back
//! through host memory between every one of the six transforms, so a GPU backend built
//! against it would measure the bus. Instead everything below runs inside a single
//! command buffer with a single wait, and the result never leaves the device: the value
//! handed back is [`snarkrs_groth16::HPoly::Device`] carrying an [`HHandle`], and stage 9's MSM
//! reads the buffer stage 4 wrote.
//!
//! # Dispatch budget, which is what actually decides whether this is worth doing
//!
//! Measured on this M2 Max during scouting: a command buffer costs 0.15 to 0.19 ms to
//! commit and wait for, and that floor does not shrink with the work. An extra dispatch
//! encoded into an already-open command buffer costs 2 to 3 microseconds, fifty to a
//! hundred times less. 128 trivial dispatches took 0.29 ms batched into one command
//! buffer against 14.6 ms as 128 separate commit/wait pairs.
//!
//! So stages 0 to 4 are encoded as few command buffers as the display will tolerate:
//! four, one for the gather and one per domain vector, committed back to back and waited
//! on once. See the note in [`HResident::compute_h`] for why it is four and not one. At
//! the 2^18 domain of the largest `js_*` artifact that is thirteen dispatches: one
//! gather, then two per transform for six transforms, with stage 4 fused into the last
//! one. The reference Metal implementations do the opposite (zkonduit commits and blocks
//! four times per MSM, zkmopro uses one command buffer per dispatch) and at our domain
//! sizes that alone would decide the result before any arithmetic ran.
//!
//! # Where the host still does work per proof
//!
//! Packing the witness. `ark_ff::Fp` is not `repr(C)` and `ark_ec::G1Affine` is 72 bytes
//! rather than 64, so nothing can be byte-cast; see `crate::layout`. The witness is the
//! one per-proof vector that has to be repacked, and it is repacked straight into the
//! `MTLBuffer` contents pointer, so on unified memory that write *is* the upload and
//! there is no second copy. Everything else the kernels read (the CSR rows, both twiddle
//! tables, the coset power table) is witness independent and is packed once in
//! [`HStages::prepare`].
//!
//! [`HHandle`]: crate::stages::HHandle
//! [`HResident::compute_h`]: crate::stages::HResident::compute_h
//! [`HStages::prepare`]: crate::stages::HStages::prepare

use std::cell::Cell;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use objc2::rc::autoreleasepool;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice,
};
use snarkrs_field::{Bn254, Domain, Fr};
use snarkrs_formats::{Coefficients, Matrix, ProvingKey};
use snarkrs_groth16::{HPoly, ProveError, StageTimings};

use crate::enc::set_params;
use crate::kernels::{FR_MSL, GATHER_MSL, NTT_MSL, POINTWISE_MSL, SEAL_MSL};
use crate::layout::{PackedFr, PackedScalar, FR_MODULUS};
use crate::msm::Work;
use crate::mtl::{
    self, Buffer, ComputeCommandEncoderRef, ComputePipelineState, Device, DeviceRef, Library,
};

/// The tag on [`snarkrs_groth16::HPoly::Device`] values produced here. A handle carrying any
/// other tag came from a different backend and must not be dereferenced as an [`HHandle`].
pub const TAG: &str = "metal";

/// Threadgroup size preference, clamped down by each pipeline's own reported maximum.
///
/// Never a hardcoded 1024. The device advertises 1024 threads per threadgroup, but a
/// kernel carrying a CIOS Montgomery multiply reports less because of register pressure:
/// 896 was measured for a bare multiply kernel on this machine and 512 for a kernel doing
/// point arithmetic. Metal rejects a threadgroup larger than the pipeline's limit, so the
/// preference is always `min`ed against `maxTotalThreadsPerThreadgroup`.
const PREFERRED_THREADS: usize = 256;

/// A, B and C: the three witness-evaluation vectors that go round the transform pipeline
/// together. Named rather than written as a bare 3 because it is also the number of
/// command buffers `compute_h` splits the transforms across, and the two must agree.
const N_DOMAIN_VECTORS: usize = 3;

/// Hard cap on passes fused into one dispatch, independent of the memory budget.
///
/// 2^10 elements at 32 bytes is exactly the 32768-byte threadgroup allocation this device
/// permits, so no device can support more than this for BN254 `Fr` and the constant is a
/// statement about the field, not about the hardware. The actual cap is recomputed from
/// `maxThreadgroupMemoryLength` in [`HStages::new_with_library`]; this only bounds it.
const MAX_FUSED_PASSES: u32 = 10;

fn bad(reason: impl Into<String>) -> ProveError {
    ProveError::Backend {
        backend: "metal",
        reason: reason.into(),
    }
}

// ---------------------------------------------------------------------------
// The kernel argument block
// ---------------------------------------------------------------------------

/// Mirrors `struct NttParams` in `shaders/ntt.metal`. 28 bytes, no padding on either
/// side. The MSL carries a `static_assert` on its size and this carries a `const`
/// assertion, so the two cannot drift into a silently misread argument block.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NttParams {
    log_n: u32,
    s0: u32,
    k: u32,
    dif: u32,
    dit: u32,
    scale_mode: u32,
    store_mode: u32,
}

const _: () = assert!(core::mem::size_of::<NttParams>() == 28);

const SCALE_NONE: u32 = 0;
const SCALE_TABLE: u32 = 2;
const STORE_PLAIN: u32 = 0;
const STORE_JOIN: u32 = 1;

// ---------------------------------------------------------------------------
// Compiled kernels
// ---------------------------------------------------------------------------

/// Device, queue and the four compiled pipeline states for stages 0 to 4.
///
/// Built once and shared. Compiling this MSL through `newLibraryWithSource` was measured
/// at about 54 ms for the field prelude alone, which is a tenth of the CPU backend's
/// whole 596 ms proof for the largest `js_*` artifact, so it must never sit inside a timed
/// region or a per-proof path.
pub struct HStages {
    device: Device,
    queue: crate::cb::Queue,
    gather: ComputePipelineState,
    ntt: ComputePipelineState,
    h_join: ComputePipelineState,
    /// The completion token every command buffer here ends with.
    seal: crate::cb::Seal,
    /// Largest number of NTT passes one dispatch can fuse, derived from the device's
    /// threadgroup memory limit rather than hardcoded.
    max_fused: u32,
}

impl HStages {
    /// The MSL for stages 0 to 4, in dependency order. `pointwise.metal` must precede
    /// `ntt.metal`: the fused NTT epilogue calls `g16_store_h`, which is defined there.
    pub(crate) fn source() -> String {
        format!("{FR_MSL}\n{GATHER_MSL}\n{POINTWISE_MSL}\n{NTT_MSL}\n{SEAL_MSL}\n")
    }

    /// Picks the system default device and compiles the MSL for stages 0 to 4.
    pub fn new() -> Result<Self, ProveError> {
        let device = mtl::system_default().ok_or_else(|| bad("no Metal device"))?;
        Self::with_device(device)
    }

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        let library = mtl::library(&device, &Self::source())
            // The compiler diagnostic names the offending line of MSL and is the only
            // thing that does, so it is propagated verbatim rather than summarised.
            .map_err(|e| bad(format!("MSL compile failed:\n{e}")))?;
        let queue = crate::cb::Queue::new(&device);
        Self::new_with_library(device, queue, library)
    }

    /// Builds from an already-compiled library, for a backend that compiles the whole
    /// prover (stages 0 to 4 plus the MSM kernels) as a single translation unit.
    pub(crate) fn new_with_library(
        device: Device,
        queue: crate::cb::Queue,
        library: Library,
    ) -> Result<Self, ProveError> {
        let pso = |name: &str| -> Result<ComputePipelineState, ProveError> {
            let f = mtl::function(&library, name)
                .map_err(|e| bad(format!("kernel {name} missing: {e}")))?;
            mtl::pipeline(&device, &f).map_err(|e| bad(format!("pipeline {name}: {e}")))
        };
        let gather = pso("g16_gather_abc")?;
        let ntt = pso("g16_ntt_pass")?;
        let h_join = pso("g16_h_join")?;
        let seal = crate::cb::Seal::new(&device, &library)?;

        // Elements of 32 bytes that fit in threadgroup memory, as a power of two. On this
        // M2 Max maxThreadgroupMemoryLength is 32768, so 1024 elements and 10 passes.
        // Querying costs nothing and hardcoding 32768, as lambdaworks does, is a device
        // property written down as a constant.
        let budget = device.maxThreadgroupMemoryLength();
        let elems = budget / core::mem::size_of::<PackedFr>();
        if elems < 2 {
            return Err(bad(format!(
                "threadgroup memory {budget} bytes holds fewer than two Fr"
            )));
        }
        let max_fused = (usize::BITS - 1 - elems.leading_zeros() as u32).min(MAX_FUSED_PASSES);

        Ok(Self {
            device,
            queue,
            gather,
            ntt,
            h_join,
            seal,
            max_fused,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Passes fused into one dispatch. 10 on this device.
    pub fn max_fused_passes(&self) -> u32 {
        self.max_fused
    }

    /// Witness-independent upload: the two CSR matrices, both twiddle tables and the
    /// coset power table, packed once and left resident.
    pub fn prepare(&self, pk: &ProvingKey) -> Result<HResident, ProveError> {
        HResident::new(self, pk)
    }

    /// [`Self::prepare`] for CSR matrices a loader already wrote into device memory, see
    /// [`Csr`]. The matrices are checked as `prepare` checks a key's.
    pub(crate) fn prepare_csr(
        &self,
        domain_size: usize,
        n_vars: usize,
        csr: [Csr; 2],
    ) -> Result<HResident, ProveError> {
        HResident::from_csr(self, domain_size, n_vars, csr)
    }

    /// `data` packed into Montgomery form straight into a shared buffer, with no host
    /// `Vec` of packed values in between.
    fn buf(&self, data: &[Fr]) -> Result<Buffer, ProveError> {
        // A zero-length MTLBuffer is not a valid allocation, and an empty CSR matrix or a
        // size-1 domain's empty twiddle table both reach here. One padding element keeps
        // the binding legal; no kernel reads it, because every loop that could is bounded
        // by a row pointer or a domain size that is zero.
        let buf = self.empty(data.len())?;
        // SAFETY: the buffer was just allocated with room for `data.len()` packed values
        // and nothing has been encoded against it, so no dispatch can be reading it.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut PackedFr, data.len())
        };
        PackedFr::pack_into(data, dst);
        Ok(buf)
    }

    /// [`Self::buf`] for one matrix of interned values: `values[ids[k]]` at slot `k`. `ids`
    /// must be in range, which [`Coefficients::check_structure`] checks.
    fn buf_u32(&self, data: &[u32]) -> Result<Buffer, ProveError> {
        crate::enc::buffer(&self.device, data)
    }

    fn empty(&self, elems: usize) -> Result<Buffer, ProveError> {
        let bytes = crate::alloc::bytes(&[elems.max(1), core::mem::size_of::<PackedFr>()])?;
        crate::alloc::shared(&self.device, bytes)
    }

    /// Threadgroup width for a pipeline: the preference, clamped by what the pipeline
    /// will actually accept and by how much work there is.
    fn threads(&self, pso: &ComputePipelineState, work: usize) -> usize {
        pso.maxTotalThreadsPerThreadgroup()
            .min(PREFERRED_THREADS)
            .min(work.max(1))
            .max(1)
    }
}

// ---------------------------------------------------------------------------
// Resident, witness-independent state
// ---------------------------------------------------------------------------

/// One batch of NTT passes: `k` consecutive passes starting at pass `s0`.
#[derive(Clone, Copy, Debug)]
struct Batch {
    s0: u32,
    k: u32,
}

/// Splits `log_n` passes into as few batches as the threadgroup budget allows, sized as
/// evenly as possible.
///
/// Evenly, not greedily. A greedy fill at 2^18 with a cap of 10 gives 10 + 8, where the
/// second dispatch has only 2^8 threadgroups doing 2^17 butterflies; an even 9 + 9 gives
/// both dispatches 2^9 groups. The pathological version of the greedy split is what
/// profiling of bellperson caught at 2^26, where the leftover kernel launched 16 million
/// threadgroups of two threads each.
/// `size_inv * shift^bitrev(p)` for every position `p` of the domain, the one product
/// between the inverse and the forward transform.
fn coset_scale_table(domain: &Domain, shift: Fr) -> Vec<Fr> {
    use rayon::prelude::*;
    let n = domain.size();
    let size_inv = domain.size_inv();
    let pows = snarkrs_field::powers(shift, n);
    let bits = domain.log_size();
    let out = (0..n)
        .into_par_iter()
        .map(|p| {
            let j = if bits == 0 {
                0
            } else {
                (p as u32).reverse_bits() >> (32 - bits)
            };
            pows[j as usize] * size_inv
        })
        .collect();
    snarkrs_groth16::malloc::release(pows);
    out
}

fn split_passes(log_n: u32, max_fused: u32) -> Vec<Batch> {
    if log_n == 0 {
        // A one-point domain has no butterflies at all, but the batch still runs so the
        // scale and the store epilogue happen.
        return vec![Batch { s0: 0, k: 0 }];
    }
    let batches = log_n.div_ceil(max_fused.max(1));
    let base = log_n / batches;
    let rem = log_n % batches;
    let mut out = Vec::with_capacity(batches as usize);
    let mut s0 = 0;
    for i in 0..batches {
        let k = base + u32::from(i < rem);
        out.push(Batch { s0, k });
        s0 += k;
    }
    out
}

/// Per-proof scratch: the three domain vectors, the packed witness, and H.
///
/// A, B and C share `vectors`, one domain apart, so that once `compute_h` has returned
/// the whole buffer can be lent to stage 9's MSM for its digit entries: nothing reads the
/// three vectors after that. Every transform runs in place, so there is no temporary. It
/// is sized for whichever of the two needs more.
///
/// Pooled rather than allocated per proof. A freshly allocated shared buffer is faulted
/// in on first touch, measured at 15.2 GB/s against 54.8 GB/s once warm, so a cold
/// allocation of the 48 MB this needs at 2^18 would cost about 3 ms of page faults on
/// every proof. Pooling also keeps `compute_h` safe to call concurrently on one circuit,
/// which the `PreparedCircuit` contract requires: each in-flight proof holds its own set.
struct Scratch {
    witness: Buffer,
    vectors: Buffer,
    /// Bytes between consecutive vectors in `vectors`.
    stride: usize,
    h_std: Buffer,
}

/// A domain vector: its buffer and the byte offset it starts at.
type Slot<'a> = (&'a Buffer, usize);

impl Scratch {
    fn a(&self) -> Slot<'_> {
        (&self.vectors, 0)
    }
    fn b(&self) -> Slot<'_> {
        (&self.vectors, self.stride)
    }
    fn c(&self) -> Slot<'_> {
        (&self.vectors, 2 * self.stride)
    }
}

fn bind(enc: &ComputeCommandEncoderRef, index: usize, (buf, off): Slot<'_>) {
    mtl::set_buffer(enc, index, buf, off);
}

/// How many of the `n` words of `h_std` lie outside `[0, r)`, and the index of the first,
/// or `None` when every one is a canonical residue.
///
/// Stage 4's store is `fr_from_mont`, which ends in a conditional subtraction whatever
/// its input, so no dispatch of this module can leave a word outside the field. One that
/// is there was not written by the transforms: the buffer's completion token says the
/// GPU ran the buffer to its end, this says whether what it wrote is what the host
/// reads. Priced in the commit that added it.
fn h_off_field(buf: &Buffer, n: usize) -> Option<(usize, usize)> {
    off_field(buf, n, &FR_MODULUS)
}

/// [`h_off_field`] against any 8-limb `modulus`, so BLS12-381's H takes the same scan.
pub(crate) fn off_field(buf: &Buffer, n: usize, modulus: &[u32; 8]) -> Option<(usize, usize)> {
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 16;
    // SAFETY: the buffer holds `n` `PackedScalar` in shared storage and every command
    // buffer that wrote it has completed.
    let words =
        unsafe { core::slice::from_raw_parts(buf.contents().as_ptr() as *const PackedScalar, n) };
    words
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(ci, chunk)| {
            let mut count = 0;
            let mut first = None;
            for (i, w) in chunk.iter().enumerate() {
                if !canonical(&w.v, modulus) {
                    count += 1;
                    first.get_or_insert(ci * CHUNK + i);
                }
            }
            first.map(|first| (count, first))
        })
        .reduce(
            || None,
            |a, b| match (a, b) {
                (Some((ca, fa)), Some((cb, fb))) => Some((ca + cb, fa.min(fb))),
                (a, None) => a,
                (None, b) => b,
            },
        )
}

/// Whether the little-endian limbs `v` are below `modulus`.
fn canonical(v: &[u32; 8], modulus: &[u32; 8]) -> bool {
    for i in (0..8).rev() {
        if v[i] != modulus[i] {
            return v[i] < modulus[i];
        }
    }
    false
}

fn off_field_error(context: &str, count: usize, n: usize, first: usize) -> ProveError {
    ProveError::device(
        "metal",
        snarkrs_groth16::FaultKind::BadReadback,
        format!(
            "{context}: {count} of {n} H words are outside the field, the first at index \
             {first}: the GPU reported the buffer complete but its writes are not there"
        ),
    )
}

type Pool = Arc<Mutex<Vec<Scratch>>>;

/// Scratch sets [`HHandle`] keeps for reuse. More proofs than this in flight still work;
/// the extra sets are freed rather than kept.
const MAX_POOLED_SCRATCH: usize = 4;

/// Everything uploaded once per key.
pub struct HResident {
    domain: Domain,
    n_vars: usize,
    batches: Vec<Batch>,

    row_ptr: [Buffer; 2],
    signal: [Buffer; 2],
    /// `u32` per nonzero, its value's index in `values`.
    value_id: [Buffer; 2],
    /// The distinct values of both matrices, [`PackedFr`].
    values: Buffer,
    tw_fwd: Buffer,
    tw_inv: Buffer,
    coset_pows: Buffer,

    pool: Pool,
}

/// One CSR matrix resident in shared memory, with its shape. `row_ptr` holds
/// `rows + 1` `u32`s, `signal` holds `nnz` of them and `value` holds `nnz` [`PackedFr`].
/// An empty vector still has a buffer of one element.
pub(crate) struct Csr {
    pub(crate) row_ptr: Buffer,
    pub(crate) signal: Buffer,
    pub(crate) value: Buffer,
    pub(crate) rows: usize,
    pub(crate) nnz: usize,
}

impl Csr {
    /// Room for a matrix of this shape, zeroed by the driver.
    pub(crate) fn zeroed(device: &DeviceRef, rows: usize, nnz: usize) -> Result<Self, ProveError> {
        let u32s = |n: usize| {
            crate::alloc::bytes(&[n.max(1), 4]).and_then(|b| crate::alloc::shared(device, b))
        };
        let rows_plus_one = rows
            .checked_add(1)
            .ok_or_else(|| bad(format!("domain size {rows} overflows the CSR row count")))?;
        Ok(Self {
            row_ptr: u32s(rows_plus_one)?,
            signal: u32s(nnz)?,
            value: crate::alloc::shared(
                device,
                crate::alloc::bytes(&[nnz.max(1), core::mem::size_of::<PackedFr>()])?,
            )?,
            rows,
            nnz,
        })
    }

    /// The three vectors, writable from the host.
    ///
    /// # Safety
    ///
    /// No command buffer may hold any of the three buffers while the slices live, which a
    /// fresh [`Self::zeroed`] satisfies.
    pub(crate) unsafe fn host_mut(&mut self) -> (&mut [u32], &mut [u32], &mut [PackedFr]) {
        (
            core::slice::from_raw_parts_mut(
                self.row_ptr.contents().cast::<u32>().as_ptr(),
                self.rows + 1,
            ),
            core::slice::from_raw_parts_mut(
                self.signal.contents().cast::<u32>().as_ptr(),
                self.nnz,
            ),
            core::slice::from_raw_parts_mut(
                self.value.contents().cast::<PackedFr>().as_ptr(),
                self.nnz,
            ),
        )
    }
}

/// One table of the distinct values of both matrices and, per matrix, each nonzero's
/// index in it. Chunks intern on the pool and are merged in order, so the table is in
/// first-seen order, as `Coefficients::from_values` builds it.
fn intern(value: [&[PackedFr]; 2]) -> ([Vec<u32>; 2], Vec<PackedFr>) {
    use rayon::prelude::*;
    use std::collections::HashMap;
    const CHUNK: usize = 1 << 16;
    let mut table: Vec<PackedFr> = Vec::new();
    let mut index: HashMap<[u32; 8], u32> = HashMap::new();
    let ids = value.map(|v| {
        let chunks: Vec<(Vec<PackedFr>, Vec<u32>)> = v
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut local: HashMap<[u32; 8], u32> = HashMap::new();
                let mut seen = Vec::new();
                let ids = chunk
                    .iter()
                    .map(|x| {
                        *local.entry(x.v).or_insert_with(|| {
                            seen.push(*x);
                            (seen.len() - 1) as u32
                        })
                    })
                    .collect();
                (seen, ids)
            })
            .collect();
        let mut out = Vec::with_capacity(v.len());
        for (seen, local_ids) in chunks {
            let global: Vec<u32> = seen
                .iter()
                .map(|x| {
                    *index.entry(x.v).or_insert_with(|| {
                        table.push(*x);
                        (table.len() - 1) as u32
                    })
                })
                .collect();
            out.extend(local_ids.iter().map(|&l| global[l as usize]));
        }
        out
    });
    (ids, table)
}

fn domain_of(domain_size: usize) -> Result<Domain, ProveError> {
    let domain = Domain::<Bn254>::new(domain_size).map_err(|e| bad(e.to_string()))?;
    if domain.size() != domain_size {
        return Err(bad(format!(
            "domain size {domain_size} is not a power of two"
        )));
    }
    Ok(domain)
}

impl HResident {
    fn new(st: &HStages, pk: &ProvingKey) -> Result<Self, ProveError> {
        let domain = domain_of(pk.domain_size)?;
        pk.coeffs
            .check_structure(domain.size(), pk.n_vars)
            .map_err(|e| bad(e.to_string()))?;
        let row_ptr = [
            st.buf_u32(&pk.coeffs.row_ptr[0])?,
            st.buf_u32(&pk.coeffs.row_ptr[1])?,
        ];
        let signal = [
            st.buf_u32(&pk.coeffs.signal[0])?,
            st.buf_u32(&pk.coeffs.signal[1])?,
        ];
        let c = &pk.coeffs;
        let value_id = [st.buf_u32(&c.value_id[0])?, st.buf_u32(&c.value_id[1])?];
        let values = st.buf(&c.values)?;
        Self::with_csr(st, domain, pk.n_vars, row_ptr, signal, value_id, values)
    }

    fn from_csr(
        st: &HStages,
        domain_size: usize,
        n_vars: usize,
        csr: [Csr; 2],
    ) -> Result<Self, ProveError> {
        let domain = domain_of(domain_size)?;
        for (matrix, c) in Matrix::BOTH.into_iter().zip(&csr) {
            if c.rows != domain.size() {
                return Err(bad(format!(
                    "matrix {} has {} rows, domain size is {}",
                    matrix.name(),
                    c.rows,
                    domain.size()
                )));
            }
            // SAFETY: each buffer holds what `Csr` says it does, and no command buffer has
            // been encoded against any of them yet.
            let (rp, sig) = unsafe {
                (
                    core::slice::from_raw_parts(
                        c.row_ptr.contents().cast::<u32>().as_ptr(),
                        c.rows + 1,
                    ),
                    core::slice::from_raw_parts(c.signal.contents().cast::<u32>().as_ptr(), c.nnz),
                )
            };
            Coefficients::<Fr>::check_matrix(matrix, rp, sig, c.nnz, domain.size(), n_vars)
                .map_err(|e| bad(e.to_string()))?;
        }
        // The loader wrote a value per nonzero; only the distinct ones stay resident.
        // SAFETY: as above, for `value`.
        let (ids, table) = unsafe {
            intern(std::array::from_fn(|m| {
                core::slice::from_raw_parts(
                    csr[m].value.contents().cast::<PackedFr>().as_ptr(),
                    csr[m].nnz,
                )
            }))
        };
        let [ia, ib] = ids;
        let value_id = [st.buf_u32(&ia)?, st.buf_u32(&ib)?];
        let values = crate::enc::buffer(&st.device, &table)?;
        let [a, b] = csr;
        Self::with_csr(
            st,
            domain,
            n_vars,
            [a.row_ptr, b.row_ptr],
            [a.signal, b.signal],
            value_id,
            values,
        )
    }

    fn with_csr(
        st: &HStages,
        domain: Domain,
        n_vars: usize,
        row_ptr: [Buffer; 2],
        signal: [Buffer; 2],
        value_id: [Buffer; 2],
        values: Buffer,
    ) -> Result<Self, ProveError> {
        // See `Domain::proving_coset_shift` for why this shift and not another.
        let coset_shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;

        // size_inv * shift^bitrev(p) at position p, see `ntt.metal`: the iNTT's 1/n and
        // the coset shift in one product, at the bit-reversed position the inverse leaves
        // coefficient j in. Not the twiddles: the twiddles are powers of the domain's own
        // root of unity and this is a primitive 2n-th root, so it is a table of its own.
        let pows = coset_scale_table(&domain, coset_shift);
        // Host tables, released once packed so they do not sit in malloc's large cache.
        let table = |data: Vec<Fr>| {
            let buf = st.buf(&data);
            snarkrs_groth16::malloc::release(data);
            buf
        };
        let tw_fwd = table(domain.twiddles())?;
        let tw_inv = table(domain.twiddles_inv())?;
        let coset_pows = table(pows)?;

        Ok(Self {
            n_vars,
            batches: split_passes(domain.log_size(), st.max_fused),
            row_ptr,
            signal,
            value_id,
            values,
            tw_fwd,
            tw_inv,
            coset_pows,
            domain,
            pool: Arc::new(Mutex::new(Vec::new())),
        })
    }

    pub fn domain_size(&self) -> usize {
        self.domain.size()
    }

    /// Dispatches encoded for one call to [`Self::compute_h`], for reporting.
    pub fn dispatch_count(&self) -> usize {
        1 + N_DOMAIN_VECTORS * (2 * self.batches.len() - 1)
    }

    /// The `(s0, k)` pass split, for reporting.
    pub fn pass_batches(&self) -> Vec<(u32, u32)> {
        self.batches.iter().map(|b| (b.s0, b.k)).collect()
    }

    fn take_scratch(&self, st: &HStages) -> Result<Scratch, ProveError> {
        if let Some(s) = self.pool.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok(s);
        }
        let n = self.domain.size();
        let stride = crate::alloc::bytes(&[n, core::mem::size_of::<PackedFr>()])?;
        let bytes = crate::alloc::bytes(&[N_DOMAIN_VECTORS, stride])?
            .max(crate::msm::dense_entries_bytes(n)?);
        Ok(Scratch {
            witness: st.empty(self.n_vars)?,
            vectors: crate::alloc::shared(&st.device, bytes)?,
            stride,
            h_std: st.empty(n)?,
        })
    }

    /// Stages 0 to 4. Returns `H` on the coset, length `domain_size`, still on the device.
    ///
    /// # Timing attribution
    ///
    /// In the default single-command-buffer path there is exactly one GPU measurement to
    /// make, because there is exactly one submission: `gather_us` carries the host-side
    /// witness pack, `ntt_us` carries the whole GPU wall time for stages 0 to 4, and
    /// `pointwise_us` is zero. Splitting it further would mean inventing a number.
    /// Setting `G16_METAL_PROFILE=1` instead waits on each stage group separately, so each
    /// field gets a real measurement, at the cost of two extra 0.15 ms round trips and of
    /// disabling the stage 4 fusion. That is exactly why it is opt in.
    pub fn compute_h(
        &self,
        st: &HStages,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<HPoly<Bn254>, ProveError> {
        self.compute_h_with(st, witness, Work::Variable, t)
    }

    /// [`Self::compute_h`] with the work mode chosen. [`Work::Constant`] stops the gather
    /// skipping the multiply for a 0 or 1 witness value; nothing else in stages 0 to 4
    /// looks at a value, and the result is the same either way.
    pub fn compute_h_with(
        &self,
        st: &HStages,
        witness: &[Fr],
        work: Work,
        t: &mut StageTimings,
    ) -> Result<HPoly<Bn254>, ProveError> {
        self.compute_h_ahead_of(st, witness, work, t, &mut |_, _, wait| wait())
    }

    /// [`Self::compute_h_with`], with `behind` called on every attempt once stages 0 to 4
    /// are committed and before they are waited on.
    ///
    /// `behind` gets the queue they went out on, `H` and the wait. What it commits on
    /// that queue runs behind stage 4 with no host round trip between the two, and may
    /// read `H`. It must call the wait before it reads anything back, must have waited
    /// on everything it committed when it returns, and must be re-runnable: the attempt
    /// that [`crate::cb::with_retry`] repeats is the transforms and `behind` together,
    /// from the gather.
    pub(crate) fn compute_h_ahead_of(
        &self,
        st: &HStages,
        witness: &[Fr],
        work: Work,
        t: &mut StageTimings,
        behind: &mut Behind<'_>,
    ) -> Result<HPoly<Bn254>, ProveError> {
        if witness.len() != self.n_vars {
            return Err(ProveError::WitnessLength {
                got: witness.len(),
                want: self.n_vars,
            });
        }
        let n = self.domain.size();
        let sc = self.take_scratch(st)?;

        // The pack writes straight into the buffer's contents pointer. On unified memory
        // that write is the upload; there is no staging copy and no blit.
        let start = Instant::now();
        // SAFETY: `sc.witness` was allocated with exactly `n_vars * size_of::<PackedFr>()`
        // bytes in shared storage, no GPU work is in flight against this scratch (it was
        // just taken from the pool, and a pooled scratch is only returned once the
        // command buffer that used it has completed), and `PackedFr` has no invalid bit
        // patterns.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(
                sc.witness.contents().as_ptr() as *mut PackedFr,
                self.n_vars,
            )
        };
        PackedFr::pack_into(witness, dst);
        let pack_us = start.elapsed().as_micros() as u64;

        // `H` exists before the transforms have run so `behind` can encode against it.
        let mut handle = Arc::new(HHandle {
            scratch: Some(sc),
            pool: Arc::clone(&self.pool),
            len: n,
            lent: Arc::new(AtomicBool::new(false)),
        });
        let h = HPoly::Device {
            tag: TAG,
            len: n,
            data: handle.clone(),
        };
        let sc = handle.sc();

        let profile = std::env::var_os("G16_METAL_PROFILE").is_some();
        // One autorelease pool per proof, around every submission below.
        //
        // `commandBuffer` and `computeCommandEncoder` both return `+0` autoreleased
        // objects; objc2 retains its own reference, and the autoreleased one stays in the
        // innermost pool. A Rust binary has no ambient pool and no run loop, so with none
        // here the objc runtime installs a page nothing ever drains and every submission
        // leaks its command buffer and its encoder for the life of the process;
        // `OBJC_DEBUG_MISSING_POOLS=YES` names both classes.
        let done = autoreleasepool(|_| -> Result<(), ProveError> {
            if profile {
                self.run_profiled(st, sc, n, work, t, pack_us)?;
                return behind(&st.queue.get(), &h, &mut || Ok(()));
            }
            t.gather_us += pack_us;
            let start = Instant::now();
            let ntt_us = Cell::new(0);

            // One command buffer per stage group, not one for all of them.
            //
            // An Apple GPU can be preempted between command buffers but not between
            // dispatches inside a single encoder. Gather plus all six transforms in one
            // buffer is 10 to 15 ms of back-to-back work at 2^18, which is longer than a
            // 120 Hz frame, so macOS aborts it with
            // kIOGPUCommandBufferCallbackErrorImpactingInteractivity rather than let it
            // hold the display. That is not hypothetical: it killed roughly one proof in
            // three on the larger circuits, and because `wait_ok` refuses to read the
            // output of a faulted buffer it surfaced as a failed proof rather than a
            // wrong one.
            //
            // Splitting per domain vector gives the compositor four places to get in.
            // Nothing is serialised on the CPU to buy that: all four are committed back
            // to back and only then waited on, and a queue runs its buffers in submission
            // order, so the cost is four submissions instead of one and not four round
            // trips. The stage 4 fusion survives because it rides out on the last store
            // of vector 2, which is inside that vector's own buffer.
            //
            // A kill is retried whole, from the gather: the transforms run in place, so a
            // vector whose buffer died half way is no longer an input anything can be
            // re-run from, while the gather rewrites A, B and C from the witness buffer,
            // which nothing on the device writes.
            //
            // Each buffer ends with its completion token, and the wait checks it: after
            // a GPU hang and recovery the driver reported buffers as `Completed` with no
            // error although neither of their encoders had run (3 of 300 in the seal
            // probe), which the status alone would have read as a finished proof.
            crate::cb::with_retry(&st.queue, |queue| {
                let mut cbs = Vec::with_capacity(1 + N_DOMAIN_VECTORS);

                let cb = crate::cb::command_buffer(queue);
                let enc = mtl::encoder(&cb);
                mtl::set_label(&enc, "stages 0-1 (gather)");
                self.encode_gather(st, &enc, sc, n, work);
                let token = st.seal.encode(&enc);
                enc.endEncoding();
                cb.commit();
                cbs.push(("stages 0-1 (gather)", cb, token));

                for vi in 0..N_DOMAIN_VECTORS {
                    let cb = crate::cb::command_buffer(queue);
                    let enc = mtl::encoder(&cb);
                    mtl::set_label(&enc, "stages 2-4 (transforms)");
                    self.encode_transforms_vector(st, &enc, sc, n, vi, true);
                    if vi + 1 == N_DOMAIN_VECTORS {
                        // Stage 4's store. `behind` may have the device read it before
                        // the waits below, so this stands where `cb::stored` would.
                        st.seal
                            .stored_ahead(&enc, &sc.h_std, (1 + N_DOMAIN_VECTORS) as u32);
                    }
                    let token = st.seal.encode(&enc);
                    enc.endEncoding();
                    cb.commit();
                    cbs.push(("stages 2-4 (transforms)", cb, token));
                }

                // Every buffer is waited on before any failure is returned, so no
                // dispatch of this attempt is still writing the scratch when the next
                // one is encoded. The error kept is the first in submission order, which
                // is the first that happened.
                let waited = Cell::new(false);
                let mut wait = || {
                    waited.set(true);
                    let mut first = Ok(());
                    for (context, cb, token) in &cbs {
                        let r = st.seal.wait(cb, *token, context);
                        if first.is_ok() {
                            first = r;
                        }
                    }
                    first?;
                    // Every buffer ran to its end. Whether H is there is a separate
                    // question (BUG-28: words outside the field under a GPU recovery,
                    // with every token present), and a wrong answer to it is retried
                    // like a kill.
                    let r = match h_off_field(&sc.h_std, n) {
                        Some((count, at)) => {
                            Err(off_field_error("stages 2-4 (transforms)", count, n, at))
                        }
                        None => Ok(()),
                    };
                    ntt_us.set(start.elapsed().as_micros() as u64);
                    r
                };
                let r = behind(queue, &h, &mut wait);
                if !waited.get() {
                    wait()?;
                }
                r
            })?;
            t.ntt_us += ntt_us.get();
            Ok(())
        });
        if let Err(e) = done {
            // What a failed proof left in the scratch is dropped, not pooled.
            drop(h);
            if let Some(handle) = Arc::get_mut(&mut handle) {
                drop(handle.scratch.take());
            }
            return Err(e);
        }
        Ok(h)
    }

    /// A wait per stage group, so the three get honest separate numbers. Costs two extra
    /// round trips and gives up the stage 4 fusion, hence opt in.
    ///
    /// Five command buffers, not three: the transforms are split per domain vector here
    /// exactly as they are on the fast path, because the preemption fault that split is
    /// for does not care which path encoded the work.
    fn run_profiled(
        &self,
        st: &HStages,
        sc: &Scratch,
        n: usize,
        work: Work,
        t: &mut StageTimings,
        pack_us: u64,
    ) -> Result<(), ProveError> {
        let queue = st.queue.get();
        let start = Instant::now();
        let cb = crate::cb::command_buffer(&queue);
        let enc = mtl::encoder(&cb);
        mtl::set_label(&enc, "stage 0-1 gather (profiled)");
        self.encode_gather(st, &enc, sc, n, work);
        let token = st.seal.encode(&enc);
        enc.endEncoding();
        cb.commit();
        st.seal.wait(&cb, token, "stage 0-1 gather (profiled)")?;
        t.gather_us += pack_us + start.elapsed().as_micros() as u64;

        // Split per domain vector here too, and for the reason `compute_h` gives: all six
        // transforms in one encoder is the preemption fault, and a diagnostic path that
        // dies on the domains worth profiling diagnoses nothing. `ntt_us` is the wall time
        // around the whole group, the same number the fast path reports.
        let start = Instant::now();
        let mut cbs = Vec::with_capacity(N_DOMAIN_VECTORS);
        for vi in 0..N_DOMAIN_VECTORS {
            let cb = crate::cb::command_buffer(&queue);
            let enc = mtl::encoder(&cb);
            mtl::set_label(&enc, "stages 2-3 transforms (profiled)");
            self.encode_transforms_vector(st, &enc, sc, n, vi, false);
            let token = st.seal.encode(&enc);
            enc.endEncoding();
            cb.commit();
            cbs.push((cb, token));
        }
        for (cb, token) in cbs {
            st.seal
                .wait(&cb, token, "stages 2-3 transforms (profiled)")?;
        }
        t.ntt_us += start.elapsed().as_micros() as u64;

        let start = Instant::now();
        let cb = crate::cb::command_buffer(&queue);
        let enc = mtl::encoder(&cb);
        mtl::set_label(&enc, "stage 4 h_join (profiled)");
        enc.setComputePipelineState(&st.h_join);
        bind(&enc, 0, sc.a());
        bind(&enc, 1, sc.b());
        bind(&enc, 2, sc.c());
        mtl::set_buffer(&enc, 3, &sc.h_std, 0);
        let nn = n as u32;
        set_params(&enc, 4, &nn);
        let tg = st.threads(&st.h_join, n);
        crate::cb::dispatch_threads(&enc, mtl::size(n), mtl::size(tg));
        let token = st.seal.encode(&enc);
        enc.endEncoding();
        cb.commit();
        st.seal.wait(&cb, token, "stage 4 h_join (profiled)")?;
        if let Some((count, at)) = h_off_field(&sc.h_std, n) {
            return Err(off_field_error("stage 4 h_join (profiled)", count, n, at));
        }
        t.pointwise_us += start.elapsed().as_micros() as u64;
        Ok(())
    }

    fn encode_gather(
        &self,
        st: &HStages,
        enc: &ComputeCommandEncoderRef,
        sc: &Scratch,
        n: usize,
        work: Work,
    ) {
        enc.setComputePipelineState(&st.gather);
        mtl::set_buffer(enc, 0, &self.row_ptr[0], 0);
        mtl::set_buffer(enc, 1, &self.signal[0], 0);
        mtl::set_buffer(enc, 2, &self.value_id[0], 0);
        mtl::set_buffer(enc, 3, &self.row_ptr[1], 0);
        mtl::set_buffer(enc, 4, &self.signal[1], 0);
        mtl::set_buffer(enc, 5, &self.value_id[1], 0);
        mtl::set_buffer(enc, 6, &sc.witness, 0);
        bind(enc, 7, sc.a());
        bind(enc, 8, sc.b());
        bind(enc, 9, sc.c());
        let nn = n as u32;
        set_params(enc, 10, &nn);
        let constant = u32::from(work == Work::Constant);
        set_params(enc, 11, &constant);
        mtl::set_buffer(enc, 12, &self.values, 0);
        let tg = st.threads(&st.gather, n);
        crate::cb::dispatch_threads(enc, mtl::size(n), mtl::size(tg));
    }

    /// The iNTT, the coset shift and the forward NTT for one of the three domain vectors,
    /// one vector per command buffer. See the comment in `compute_h` for why that matters.
    ///
    /// `fuse_h` folds stage 4 into the store epilogue of the last batch of C's forward
    /// transform, which is legal because A and B are already fully transformed by then and
    /// their coset evaluations are exactly what `H = A*B - C` needs. It saves a whole write
    /// of C and a whole read of A, B and C.
    fn encode_transforms_vector(
        &self,
        st: &HStages,
        enc: &ComputeCommandEncoderRef,
        sc: &Scratch,
        n: usize,
        vi: usize,
        fuse_h: bool,
    ) {
        let log_n = self.domain.log_size();
        let last = self.batches.len() - 1;
        let v = [sc.a(), sc.b(), sc.c()][vi];
        let pass = |b: &Batch, dif: bool, dit: bool, join: bool| {
            let p = NttParams {
                log_n,
                s0: b.s0,
                k: b.k,
                dif: u32::from(dif),
                dit: u32::from(dit),
                scale_mode: if dif && dit { SCALE_TABLE } else { SCALE_NONE },
                store_mode: if join { STORE_JOIN } else { STORE_PLAIN },
            };
            self.encode_pass(st, enc, &p, v, sc, n);
        };
        // Stage 1, the iNTT, top batch first, down to the s0 = 0 batch. That batch also
        // takes stage 2's scale and the first batch of stage 3, the forward transform,
        // whose remaining batches follow. Stage 4 rides out on the last store of the
        // last vector.
        for b in self.batches[1..].iter().rev() {
            pass(b, true, false, false);
        }
        pass(&self.batches[0], true, true, fuse_h && vi == 2 && last == 0);
        for (bi, b) in self.batches.iter().enumerate().skip(1) {
            pass(b, false, true, fuse_h && vi == 2 && bi == last);
        }
    }

    fn encode_pass(
        &self,
        st: &HStages,
        enc: &ComputeCommandEncoderRef,
        p: &NttParams,
        a: Slot<'_>,
        sc: &Scratch,
        n: usize,
    ) {
        enc.setComputePipelineState(&st.ntt);
        bind(enc, 0, a);
        mtl::set_buffer(enc, 1, &self.tw_inv, 0);
        mtl::set_buffer(enc, 2, &self.tw_fwd, 0);
        // Every declared argument is bound even when the dispatch-uniform mode means the
        // kernel never reads it: Metal's validation layer objects to a null binding for a
        // declared buffer, whether or not the shader touches it on this path.
        mtl::set_buffer(enc, 3, &self.coset_pows, 0);
        bind(enc, 4, sc.a());
        bind(enc, 5, sc.b());
        mtl::set_buffer(enc, 6, &sc.h_std, 0);
        set_params(enc, 7, p);
        self.dispatch_batch(st, enc, &st.ntt, p, n);
    }

    fn dispatch_batch(
        &self,
        st: &HStages,
        enc: &ComputeCommandEncoderRef,
        pso: &ComputePipelineState,
        p: &NttParams,
        n: usize,
    ) {
        let blk = 1usize << p.k;
        let groups = (n / blk).max(1);
        // The slice, and nothing else. Held to the device's own reported limit rather
        // than to a constant.
        // SAFETY: index 0 is the kernel's one threadgroup argument, and `blk` elements fit
        // in the device's threadgroup memory by `max_fused`.
        unsafe {
            enc.setThreadgroupMemoryLength_atIndex(blk * core::mem::size_of::<PackedFr>(), 0)
        };
        // One thread per butterfly of a pass. A thread per element left half of them idle
        // through every pass: 2^21 splits 7 + 7 + 7, and its transforms read 19.0 ms a
        // vector at the 25th percentile on 128 threads against 16.5 on 64.
        let tg = st.threads(pso, (blk / 2).max(1));
        crate::cb::dispatch_thread_groups(enc, mtl::size(groups), mtl::size(tg));
    }
}

// ---------------------------------------------------------------------------
// The device-resident result
// ---------------------------------------------------------------------------

/// What [`HResident::compute_h_ahead_of`] calls behind the committed transforms: the
/// queue they are on, `H`, and the wait on them.
pub(crate) type Behind<'a> = dyn FnMut(
        &crate::mtl::CommandQueueRef,
        &HPoly<Bn254>,
        &mut dyn FnMut() -> Result<(), ProveError>,
    ) -> Result<(), ProveError>
    + 'a;

/// What [`snarkrs_groth16::HPoly::Device`] carries out of stage 4, under the tag [`TAG`].
///
/// Recover it with `h.device_handle::<HHandle>(snarkrs_metal::stages::TAG)`. It owns the
/// whole scratch set for the proof, which is what makes the buffers safe to read until
/// the caller drops the `HPoly`: the scratch goes back into the pool at that point and
/// not before, so a second concurrent proof cannot be handed buffers stage 9 is still
/// reading.
pub struct HHandle {
    scratch: Option<Scratch>,
    pool: Pool,
    len: usize,
    /// Set while a [`crate::msm::Lent`] over the domain vectors is alive.
    lent: Arc<AtomicBool>,
}

impl HHandle {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn sc(&self) -> &Scratch {
        // Only `drop` clears the option, and it cannot run while a `&self` borrow lives.
        self.scratch.as_ref().expect("handle used after drop")
    }

    /// H in **standard form**, the integer in `[0, r)`. This is what stage 9's Pippenger
    /// MSM must read: a window digit of a Montgomery representative is a digit of
    /// `a*R mod r`, which is a different number.
    pub fn h_std(&self) -> &Buffer {
        &self.sc().h_std
    }

    /// The domain vectors, lent to the MSM over `h_std` for its digit entries. `None`
    /// while an earlier loan is still out.
    ///
    /// The handle must outlive the batch the loan goes into, which it already has to for
    /// `h_std`. A retried batch re-encodes from its zeroing dispatches and rewrites every
    /// entry, and a retried `compute_h` either happens before this can be called or
    /// re-runs the batch behind it from the gather, so no retry reads what the other
    /// wrote.
    pub(crate) fn lend_entries(&self) -> Option<crate::msm::Lent> {
        crate::msm::Lent::claim(&self.sc().vectors, &self.lent)
    }

    /// Copies H down to the host, validated: `None` if any value is not a canonical
    /// residue, which would mean the reduction in `fr_from_mont` is wrong; a silent
    /// modular reduction here would hide exactly that bug. Tests and cross-checks want
    /// this; the proving path must not, because forcing the copy is exactly the round
    /// trip that [`snarkrs_groth16::HPoly`] exists to avoid.
    pub fn to_host(&self) -> Option<Vec<Fr>> {
        // SAFETY: the buffer holds exactly `len` `PackedScalar` in shared storage and the
        // command buffer that wrote it was waited on before `compute_h` returned.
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
        if let Some(s) = self.scratch.take() {
            // The witness, its three domain images (and H's digit entries, if they were
            // lent) and H. The handle is only dropped once the MSMs that
            // read `h` have completed.
            crate::alloc::scrub_on_device(&[&s.witness, &s.vectors, &s.h_std]);
            // One scratch set per proof in flight is all the pool is for. Uncapped, a burst
            // of concurrent proofs left that many full sets (six domain vectors' worth
            // each) resident for the life of the circuit.
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < MAX_POOLED_SCRATCH {
                pool.push(s);
            }
        }
    }
}

/// Everything a `PreparedCircuit` carries from this module has to be `Send + Sync`, and
/// all four of these are, by derivation rather than by assertion: objc2-metal declares
/// MTLDevice, MTLCommandQueue, MTLLibrary and MTLComputePipelineState `Send + Sync`,
/// [`mtl::Buffer`] does the same for MTLBuffer, and all five are documented
/// thread-safe. The two Metal types
/// that are *not*, `MTLCommandBuffer` and `MTLComputeCommandEncoder`, are created inside
/// `compute_h` on the calling thread and never stored.
///
/// Checked here rather than asserted with a hand-written `unsafe impl`, which these four
/// used to carry. An `unsafe impl` overrides the auto-trait analysis instead of relying
/// on it, so a `Cell` or an `Rc` added to any of them later would have compiled, and the
/// guard in `backend.rs` that exists to catch exactly that would have passed anyway.
/// Same mechanism and same reasoning as `msm::thread_safety`.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HStages>();
    assert_send_sync::<Scratch>();
    assert_send_sync::<HResident>();
    assert_send_sync::<HHandle>();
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
    use snarkrs_field::Field;

    /// The coset table is built in chunks, each from its own `shift^start`. It must be
    /// the running product exactly, including a short last chunk and a single entry.
    #[test]
    fn the_chunked_coset_table_is_the_serial_chain() {
        for log_n in [0u32, 14, 18] {
            let shift = Domain::<Bn254>::new(1 << log_n)
                .unwrap()
                .proving_coset_shift()
                .unwrap();
            for n in [
                1,
                2,
                (1 << 12) + 1,
                (1 << 14) + 3,
                3 * (1 << 14) + 5,
                1 << 18,
            ] {
                let mut serial = Vec::with_capacity(n);
                let mut acc = Fr::ONE;
                for _ in 0..n {
                    serial.push(acc);
                    acc *= shift;
                }
                assert_eq!(
                    snarkrs_field::powers(shift, n),
                    serial,
                    "2^{log_n} shift, n = {n}"
                );
            }
        }
    }

    /// The split must cover every pass exactly once, in order, with no batch wider than
    /// the threadgroup budget. Everything downstream indexes twiddles off `s0`, so an
    /// overlap or a gap here is a wrong transform, not a slow one.
    #[test]
    fn pass_batches_partition_the_transform() {
        for max_fused in 1..=10u32 {
            for log_n in 0..=24u32 {
                let bs = split_passes(log_n, max_fused);
                assert!(!bs.is_empty());
                let mut at = 0;
                for b in &bs {
                    assert_eq!(b.s0, at, "log_n {log_n} max {max_fused}: gap or overlap");
                    assert!(
                        b.k <= max_fused,
                        "log_n {log_n}: batch wider than the budget"
                    );
                    at += b.k;
                }
                assert_eq!(at, log_n, "log_n {log_n}: passes lost");
                // As few batches as the budget allows.
                assert_eq!(bs.len() as u32, log_n.div_ceil(max_fused).max(1));
                // And as even as possible: no two batches differ by more than one pass.
                let lo = bs.iter().map(|b| b.k).min().unwrap();
                let hi = bs.iter().map(|b| b.k).max().unwrap();
                assert!(hi - lo <= 1, "log_n {log_n}: uneven split {bs:?}");
            }
        }
    }

    fn tiny_key() -> Option<ProvingKey> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/tiny_mul/circuit.zkey");
        if !path.is_file() {
            resources::skip(format_args!("no tiny_mul artifact at {}", path.display()));
            return None;
        }
        Some(ProvingKey::<Bn254>::load(&path).unwrap())
    }

    /// Scratch shares the dead NTT vectors with H's entries, and only four idle sets
    /// may stay resident. Check actual buffer lengths and reuse without dispatching.
    #[test]
    fn h_scratch_bytes_and_pool_lifetimes_are_bounded() {
        let Some(pk) = tiny_key() else { return };
        let st = HStages::new().expect("Metal device");
        for n in [256, 4096] {
            let mut res = st.prepare(&pk).unwrap();
            // Only the scratch allocator is exercised; no kernel reads these resized
            // descriptors or the tiny key's unchanged coefficient tables.
            res.domain = Domain::<Bn254>::new(n).unwrap();
            res.n_vars = n / 2;
            let scalar_bytes = core::mem::size_of::<PackedFr>();
            let vector_bytes = (N_DOMAIN_VECTORS * n * scalar_bytes)
                .max(crate::msm::dense_entries_bytes(n).unwrap());
            let set_bytes = (res.n_vars + n) * scalar_bytes + vector_bytes;
            let mut handles = Vec::new();
            let mut addresses = std::collections::HashSet::new();
            let mut live_bytes = 0;
            for _ in 0..5 {
                let sc = res.take_scratch(&st).unwrap();
                assert_eq!(sc.witness.length(), res.n_vars * scalar_bytes);
                assert_eq!(sc.vectors.length(), vector_bytes);
                assert_eq!(sc.stride, n * scalar_bytes);
                assert_eq!(sc.h_std.length(), n * scalar_bytes);
                for b in [&sc.witness, &sc.vectors, &sc.h_std] {
                    assert!(addresses.insert(b.contents().as_ptr() as usize));
                    live_bytes += b.length();
                    // SAFETY: this set is exclusively owned, shared, and has no GPU
                    // submission in flight. Every byte belongs to its buffer.
                    unsafe {
                        core::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0xa5, b.length());
                    }
                }
                handles.push(HHandle {
                    scratch: Some(sc),
                    pool: Arc::clone(&res.pool),
                    len: n,
                    lent: Arc::new(AtomicBool::new(false)),
                });
            }
            assert_eq!(live_bytes, 5 * set_bytes);
            assert!(res.pool.lock().unwrap().is_empty());
            for h in handles {
                let loan = h.lend_entries().expect("first loan");
                assert!(h.lend_entries().is_none());
                drop(loan);
                drop(h.lend_entries().expect("returned loan"));
                let buffers = [
                    h.sc().witness.clone(),
                    h.sc().vectors.clone(),
                    h.sc().h_std.clone(),
                ];
                drop(h);
                for b in buffers {
                    // SAFETY: the handle has scrubbed and returned this set, no other
                    // caller takes from the pool, and this clone keeps the buffer alive.
                    let bytes = unsafe {
                        core::slice::from_raw_parts(b.contents().as_ptr() as *const u8, b.length())
                    };
                    assert!(bytes.iter().all(|&v| v == 0));
                }
            }
            let pool = res.pool.lock().unwrap();
            assert_eq!(pool.len(), 4);
            let retained_bytes: usize = pool
                .iter()
                .map(|s| s.witness.length() + s.vectors.length() + s.h_std.length())
                .sum();
            assert_eq!(retained_bytes, 4 * set_bytes);
            drop(pool);
            let reused = res.take_scratch(&st).unwrap();
            for b in [&reused.witness, &reused.vectors, &reused.h_std] {
                assert!(addresses.contains(&(b.contents().as_ptr() as usize)));
            }
            assert_eq!(res.pool.lock().unwrap().len(), 3);
            eprintln!("domain {n}: set {set_bytes} B, five live {live_bytes} B, idle pool {retained_bytes} B");
        }
    }

    /// `gather.metal` reads a decreasing pair as an empty range, so without this check the
    /// key would have produced a silently zeroed row. Mirrors `snarkrs_groth16::cpu`'s test.
    #[test]
    fn prepare_rejects_a_non_monotone_row_ptr() {
        let Some(mut pk) = tiny_key() else { return };
        let rp = &mut pk.coeffs.row_ptr[0];
        // Lift the start of a nonempty row above its end, which leaves the last entry
        // alone so this fails the monotonicity check and not the nonzero-count one.
        let c = (1..rp.len())
            .find(|&c| rp[c] > rp[c - 1])
            .expect("matrix A has no nonzeros");
        rp[c - 1] = rp[c] + 1;
        let st = HStages::new().expect("Metal device");
        let Err(err) = st.prepare(&pk) else {
            panic!("accepted a non-monotone row_ptr");
        };
        assert!(err.to_string().contains("not monotone"), "{err}");
    }

    /// Past the end of the signal array `gather.metal` reads whatever follows the buffer.
    #[test]
    fn prepare_rejects_a_row_ptr_past_the_signal_total() {
        let Some(mut pk) = tiny_key() else { return };
        let rp = &mut pk.coeffs.row_ptr[0];
        *rp.last_mut().expect("row_ptr is nonempty") += 1;
        let st = HStages::new().expect("Metal device");
        let Err(err) = st.prepare(&pk) else {
            panic!("accepted a row_ptr past the signal total");
        };
        assert!(err.to_string().contains("row_ptr ends at"), "{err}");
    }

    /// The production gather binding on ragged rows, including empty rows and repeated
    /// signals, against a CPU dot product. A test-only multiply-site probe counts terms;
    /// it checks the work shape, not the compiler's instructions or elapsed time.
    #[test]
    fn constant_work_gather_matches_cpu_and_visits_every_term() {
        use ark_ec::AdditiveGroup;
        let st = HStages::new().expect("Metal device");
        let source = HStages::source();
        let multiply = "fr_mul(v, w)";
        assert_eq!(source.matches(multiply).count(), 1);
        let probe_source = source.replace(multiply, "fr_one()");
        let library = mtl::library(&st.device, &probe_source).expect("multiply-site probe MSL");
        let probe = HStages::new_with_library(
            st.device.clone(),
            crate::cb::Queue::new(&st.device),
            library,
        )
        .expect("multiply-site probe pipelines");
        let n = 8;
        let rows = [
            vec![0, 0, 1, 5, 5, 7, 8, 8, 11],
            vec![0, 2, 2, 3, 7, 7, 8, 10, 11],
        ];
        let signals = [
            vec![0, 1, 2, 1, 3, 4, 5, 6, 7, 0, 2],
            vec![7, 0, 1, 2, 3, 2, 4, 5, 6, 7, 0],
        ];
        let values: [Vec<Fr>; 2] = std::array::from_fn(|m| {
            (0..11)
                .map(|i| match i % 4 {
                    0 => Fr::ZERO,
                    1 => Fr::ONE,
                    2 => -Fr::ONE,
                    _ => -Fr::from((i + m + 2) as u64),
                })
                .collect()
        });
        let domain = Domain::<Bn254>::new(n).unwrap();
        let res = HResident {
            n_vars: n,
            batches: split_passes(domain.log_size(), st.max_fused),
            row_ptr: std::array::from_fn(|m| st.buf_u32(&rows[m]).unwrap()),
            signal: std::array::from_fn(|m| st.buf_u32(&signals[m]).unwrap()),
            value_id: std::array::from_fn(|m| {
                st.buf_u32(&(0..11).map(|k| (11 * m + k) as u32).collect::<Vec<_>>())
                    .unwrap()
            }),
            values: st.buf(&values.concat()).unwrap(),
            tw_fwd: st.buf(&domain.twiddles()).unwrap(),
            tw_inv: st.buf(&domain.twiddles_inv()).unwrap(),
            coset_pows: st.buf(&vec![Fr::ONE; n]).unwrap(),
            domain,
            pool: Arc::new(Mutex::new(Vec::new())),
        };
        let sc = res.take_scratch(&st).unwrap();
        let cases = [
            ("zeros", vec![Fr::ZERO; n]),
            ("ones", vec![Fr::ONE; n]),
            (
                "mixed",
                (0..n)
                    .map(|i| match i % 3 {
                        0 => Fr::ZERO,
                        1 => Fr::ONE,
                        _ => -Fr::from(i as u64 + 2),
                    })
                    .collect(),
            ),
            ("dense", (0..n).map(|i| -Fr::from(i as u64 + 2)).collect()),
        ];
        for (label, witness) in cases {
            // SAFETY: scratch owns n packed witness elements and has no submission in flight.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(sc.witness.contents().as_ptr() as *mut PackedFr, n)
            };
            PackedFr::pack_into(&witness, dst);
            for work in [Work::Variable, Work::Constant] {
                for (driver, counting) in [(&st, false), (&probe, true)] {
                    let queue = driver.queue.get();
                    let cb = crate::cb::command_buffer(&queue);
                    let enc = mtl::encoder(&cb);
                    res.encode_gather(driver, &enc, &sc, n, work);
                    let token = driver.seal.encode(&enc);
                    enc.endEncoding();
                    cb.commit();
                    driver.seal.wait(&cb, token, "gather oracle").unwrap();
                    let expected: [Vec<Fr>; 2] = std::array::from_fn(|m| {
                        (0..n)
                            .map(|r| {
                                (rows[m][r]..rows[m][r + 1])
                                    .map(|k| {
                                        let k = k as usize;
                                        let w = witness[signals[m][k] as usize];
                                        if !counting {
                                            values[m][k] * w
                                        } else if work == Work::Constant {
                                            Fr::ONE
                                        } else if w == Fr::ZERO {
                                            Fr::ZERO
                                        } else if w == Fr::ONE {
                                            values[m][k]
                                        } else {
                                            Fr::ONE
                                        }
                                    })
                                    .sum()
                            })
                            .collect()
                    });
                    for (slot, want) in [
                        (sc.a(), expected[0].clone()),
                        (sc.b(), expected[1].clone()),
                        (
                            sc.c(),
                            expected[0]
                                .iter()
                                .zip(&expected[1])
                                .map(|(a, b)| *a * b)
                                .collect(),
                        ),
                    ] {
                        // SAFETY: each slot holds n PackedFr and the sealed submission completed.
                        let got = unsafe {
                            core::slice::from_raw_parts(
                                (slot.0.contents().as_ptr() as *const u8).add(slot.1)
                                    as *const PackedFr,
                                n,
                            )
                        };
                        assert_eq!(
                            PackedFr::unpack_slice(got),
                            want,
                            "{label} {work:?} probe={counting}"
                        );
                    }
                }
            }
        }
    }

    /// The gather alone, on one key, over witnesses of zeros, the circuit's own and dense
    /// random values, in both work modes: under `Work::Variable` the time follows how many
    /// witness values are 0 or 1, under `Work::Constant` it should not. `G16_PROBE_CIRCUIT`
    /// names the artifact, keccak256 by default.
    #[test]
    #[ignore = "GPU measurement; run explicitly on the measurement machine"]
    fn gather_time_by_witness() {
        use snarkrs_field::PrimeField;
        let name = std::env::var("G16_PROBE_CIRCUIT").unwrap_or_else(|_| "keccak256".into());
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts")
            .join(&name);
        let pk = ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap();
        let own =
            snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&dir.join("circuit.wtns"))
                .unwrap()
                .0;
        let st = HStages::new().expect("Metal device");
        let res = st.prepare(&pk).unwrap();
        let n = res.domain.size();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let dense: Vec<Fr> = (0..own.len())
            .map(|_| {
                let mut bytes = [0u8; 32];
                for b in &mut bytes {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *b = seed as u8;
                }
                Fr::from_le_bytes_mod_order(&bytes)
            })
            .collect();
        let zeros = vec![Fr::from(0u64); own.len()];
        let sc = res.take_scratch(&st).unwrap();
        for work in [Work::Variable, Work::Constant] {
            for (label, w) in [("zeros", &zeros), ("own", &own), ("dense", &dense)] {
                // SAFETY: as in `compute_h`; nothing is in flight against this scratch.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        sc.witness.contents().as_ptr() as *mut PackedFr,
                        res.n_vars,
                    )
                };
                PackedFr::pack_into(w, dst);
                let mut samples = Vec::new();
                let queue = st.queue.get();
                for rep in 0..25 {
                    let t = Instant::now();
                    let cb = crate::cb::command_buffer(&queue);
                    let enc = mtl::encoder(&cb);
                    res.encode_gather(&st, &enc, &sc, n, work);
                    let token = st.seal.encode(&enc);
                    enc.endEncoding();
                    cb.commit();
                    st.seal.wait(&cb, token, "gather probe").unwrap();
                    if rep >= 5 {
                        samples.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
                samples.sort_by(f64::total_cmp);
                println!(
                    "gather {name} {work:?} {label:<5} median {:.3} ms min {:.3}",
                    samples[samples.len() / 2],
                    samples[0]
                );
            }
        }
    }

    /// The check refuses a word at the modulus and above and passes one below it, and
    /// counts and locates them.
    #[test]
    fn off_field_words_are_counted_and_located() {
        let st = HStages::new().expect("Metal device");
        let n = 3 * (1 << 16) + 5;
        let buf = st.empty(n).unwrap();
        assert_eq!(h_off_field(&buf, n), None, "zeros are canonical");
        // SAFETY: shared storage, `n` words, nothing in flight.
        let words = unsafe {
            core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut PackedScalar, n)
        };
        let mut below = FR_MODULUS;
        below[0] -= 1;
        words[7] = PackedScalar { v: below };
        assert_eq!(h_off_field(&buf, n), None, "r - 1 is canonical");
        words[1 << 16] = PackedScalar { v: FR_MODULUS };
        assert_eq!(h_off_field(&buf, n), Some((1, 1 << 16)), "r is not");
        words[n - 1] = PackedScalar { v: [u32::MAX; 8] };
        words[3] = PackedScalar {
            v: [0, 0, 0, 0, 0, 0, 0, 0x4000_0000],
        };
        assert_eq!(h_off_field(&buf, n), Some((3, 3)));
    }

    /// What the check adds to a proof, printed: a scan of H at the domain sizes the
    /// artifacts use. Run with
    /// `cargo test -p snarkrs-metal --release off_field_check_costs -- --ignored --nocapture`.
    #[test]
    #[ignore = "measurement, not a check"]
    fn off_field_check_costs_this_much() {
        let st = HStages::new().expect("Metal device");
        for log_n in [14u32, 18, 21, 22] {
            let n = 1usize << log_n;
            let buf = st.empty(n).unwrap();
            // SAFETY: as above.
            let words = unsafe {
                core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut PackedScalar, n)
            };
            for (i, w) in words.iter_mut().enumerate() {
                *w = PackedScalar::from_fr(&Fr::from(i as u64 + 1));
            }
            let mut samples = Vec::new();
            for _ in 0..20 {
                let t = Instant::now();
                assert_eq!(h_off_field(&buf, n), None);
                samples.push(t.elapsed().as_secs_f64() * 1e3);
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "h_off_field 2^{log_n}: median {:.3} ms, min {:.3} ms",
                samples[samples.len() / 2],
                samples[0]
            );
        }
    }

    /// The shapes the artifacts actually use, spelled out so a change to the splitting
    /// rule shows up as a diff in the dispatch count rather than only in a timing.
    #[test]
    fn the_artifact_domains_split_as_documented() {
        assert_eq!(split_passes(3, 10).len(), 1); // tiny_mul, domain 8
        assert_eq!(
            split_passes(12, 10).iter().map(|b| b.k).collect::<Vec<_>>(),
            vec![6, 6] // js_1x1_d8, domain 4096
        );
        assert_eq!(
            split_passes(18, 10).iter().map(|b| b.k).collect::<Vec<_>>(),
            vec![9, 9] // js_16x16_d32, domain 2^18
        );
        assert_eq!(
            split_passes(22, 10).iter().map(|b| b.k).collect::<Vec<_>>(),
            vec![8, 7, 7]
        );
    }
}
