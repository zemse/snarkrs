//! Stages 0 to 4 over BLS12-381 Fr: the CSR gather, the three coset transforms and H.
//!
//! The submission shape is BN254's `crate::stages` (one command buffer for the gather and
//! one per domain vector, so macOS can preempt between them, every one sealed), over the
//! kernels in `shaders/bls12_381/stages.metal`. The tables are `DomainOf<Bls12_381>`'s:
//! snarkjs' `5^t` roots and its coset shift, which differ from ark's on this curve, so a
//! transform built from `Fr::TWO_ADIC_ROOT_OF_UNITY` would pair evaluations with the wrong
//! bases. H leaves in standard form, written by the last store straight into the buffer
//! the H MSM reads its scalars from.
//!
//! A gnark key has no matrices and its own domain ([`DomainOf::gnark`], ark's `7^t`): the
//! caller writes A, B and C, and the transforms run on that domain's tables; the join
//! leaves `A*B - C` on the odd coset in place of C, and a fourth command buffer takes it to
//! `-1/2` times its coefficients (`1/t` on that coset), bit-reversed as the inverse leaves
//! them, which is the order of gnark's `G1.Z`. It is `bls-cpu`'s `coset_to_coefficients`.

use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice};
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{DomainOf, Field};
use snarkrs_formats::{HBasis, ProvingKeyOf};
use snarkrs_gpu_layout::bls12_381::PackedFr;
use snarkrs_groth16::ProveError;

use super::bad;
use super::msm::Submit;
use crate::enc::set_params;
use crate::mtl::{
    self, Buffer, ComputeCommandEncoderRef, ComputePipelineState, DeviceRef, Library,
};

/// Passes one dispatch may run in threadgroup memory: 2^10 Fr is 32 KiB.
const MAX_FUSED_PASSES: u32 = 10;
/// Threadgroup width the gather and the transforms prefer.
const PREFERRED_THREADS: usize = 256;

/// Mirrors `BlsNttParams` in stages.metal.
#[repr(C)]
#[derive(Clone, Copy)]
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
const STORE_JOIN_MONT: u32 = 2;
const STORE_STD: u32 = 3;

/// The two stage pipelines, from the backend's one library.
pub(crate) struct StagePipes {
    gather: ComputePipelineState,
    ntt: ComputePipelineState,
    max_fused: u32,
}

impl StagePipes {
    pub(crate) fn new(device: &DeviceRef, library: &Library) -> Result<Self, ProveError> {
        let pso = |name: &str| -> Result<ComputePipelineState, ProveError> {
            let f = mtl::function(library, name).map_err(|e| bad(format!("{name}: {e}")))?;
            mtl::pipeline(device, &f).map_err(|e| bad(format!("pipeline {name}: {e}")))
        };
        let elems = device.maxThreadgroupMemoryLength() / core::mem::size_of::<PackedFr>();
        if elems < 2 {
            return Err(bad("threadgroup memory holds fewer than two Fr"));
        }
        let max_fused = (usize::BITS - 1 - elems.leading_zeros()).min(MAX_FUSED_PASSES);
        Ok(Self {
            gather: pso("bls_gather_abc")?,
            ntt: pso("bls_ntt_pass")?,
            max_fused,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Batch {
    s0: u32,
    k: u32,
}

/// `log_n` passes in as few batches as `max_fused` allows, sized evenly (18 = 9 + 9, not
/// 10 + 8), as BN254's `split_passes`.
fn split_passes(log_n: u32, max_fused: u32) -> Vec<Batch> {
    if log_n == 0 {
        return vec![Batch { s0: 0, k: 0 }];
    }
    let batches = log_n.div_ceil(max_fused.max(1));
    let (base, rem) = (log_n / batches, log_n % batches);
    let mut s0 = 0;
    (0..batches)
        .map(|i| {
            let k = base + u32::from(i < rem);
            let b = Batch { s0, k };
            s0 += k;
            b
        })
        .collect()
}

/// A buffer of `items` 32-byte elements, at least one so the binding is legal.
pub(crate) fn fr_buffer(device: &DeviceRef, items: usize) -> Result<Buffer, ProveError> {
    crate::alloc::shared(device, crate::alloc::bytes(&[items.max(1), 32])?)
}

/// `data` packed in Montgomery form into a fresh shared buffer.
fn mont_buffer(device: &DeviceRef, data: &[Fr]) -> Result<Buffer, ProveError> {
    let buf = fr_buffer(device, data.len())?;
    // SAFETY: room for `data.len()` packed values, and nothing is encoded against it yet.
    let dst = unsafe {
        core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut PackedFr, data.len())
    };
    PackedFr::pack_into(data, dst);
    Ok(buf)
}

/// Everything stages 0 to 4 keep per key: both CSR matrices, the value table and the three
/// tables of the transforms, and a gnark key's table back to coefficients.
pub struct StagesResident {
    domain: DomainOf<Bls12_381>,
    n_vars: usize,
    batches: Vec<Batch>,
    row_ptr: [Buffer; 2],
    signal: [Buffer; 2],
    value_id: [Buffer; 2],
    values: Buffer,
    tw_fwd: Buffer,
    tw_inv: Buffer,
    coset: Buffer,
    /// A gnark key's `-1/2 * shift^-bitrev(p) / n` at each position `p`; `None` for a zkey.
    back: Option<Buffer>,
}

impl StagesResident {
    /// Checks the key's coefficients as the CPU backend does and uploads them. A gnark
    /// key has none, and the tables are its domain's.
    pub(crate) fn new(
        device: &DeviceRef,
        pipes: &StagePipes,
        pk: &ProvingKeyOf<Bls12_381>,
    ) -> Result<Self, ProveError> {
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
        if !gnark {
            pk.coeffs
                .check_structure(domain.size(), pk.n_vars)
                .map_err(|e| bad(e.to_string()))?;
        }
        let shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;
        let back = if gnark {
            let half = Fr::from(2u64).inverse().expect("2 is a unit mod r");
            let shift_inv = shift.inverse().expect("a coset shift is nonzero");
            let table = bitrev_scaled(&domain, shift_inv, -half * domain.size_inv());
            Some(mont_buffer(device, &table)?)
        } else {
            None
        };
        let c = &pk.coeffs;
        let u32s = |v: &[u32]| crate::enc::buffer(device, v);
        Ok(Self {
            n_vars: pk.n_vars,
            batches: split_passes(domain.log_size(), pipes.max_fused),
            row_ptr: [u32s(&c.row_ptr[0])?, u32s(&c.row_ptr[1])?],
            signal: [u32s(&c.signal[0])?, u32s(&c.signal[1])?],
            value_id: [u32s(&c.value_id[0])?, u32s(&c.value_id[1])?],
            values: mont_buffer(device, &c.values)?,
            tw_fwd: mont_buffer(device, &domain.twiddles())?,
            tw_inv: mont_buffer(device, &domain.twiddles_inv())?,
            coset: mont_buffer(device, &bitrev_scaled(&domain, shift, domain.size_inv()))?,
            back,
            domain,
        })
    }

    /// Whether this is a gnark key's: no matrices, and H leaves as coefficients.
    pub fn gnark(&self) -> bool {
        self.back.is_some()
    }

    pub fn domain_size(&self) -> usize {
        self.domain.size()
    }

    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// Encodes stages 0 to 4 into `sub`: the gather from `witness` (Montgomery, `n_vars`)
    /// into the three domain vectors of `vectors`, then [`Self::encode_transforms`]. Under
    /// `constant_work` the gather multiplies every term, a 0 or 1 witness value included.
    ///
    /// Re-runnable: nothing here writes `witness`, and the gather rewrites every vector.
    pub(crate) fn encode(
        &self,
        pipes: &StagePipes,
        sub: &mut Submit<'_>,
        witness: &Buffer,
        vectors: &Buffer,
        h: (&Buffer, usize),
        constant_work: bool,
    ) {
        let n = self.domain.size();
        let stride = n * 32;
        let enc = sub.enc("bls stages 0-1 (gather)");
        enc.setComputePipelineState(&pipes.gather);
        mtl::set_buffer(&enc, 0, &self.row_ptr[0], 0);
        mtl::set_buffer(&enc, 1, &self.signal[0], 0);
        mtl::set_buffer(&enc, 2, &self.value_id[0], 0);
        mtl::set_buffer(&enc, 3, &self.row_ptr[1], 0);
        mtl::set_buffer(&enc, 4, &self.signal[1], 0);
        mtl::set_buffer(&enc, 5, &self.value_id[1], 0);
        mtl::set_buffer(&enc, 6, witness, 0);
        mtl::set_buffer(&enc, 7, vectors, 0);
        mtl::set_buffer(&enc, 8, vectors, stride);
        mtl::set_buffer(&enc, 9, vectors, 2 * stride);
        set_params(&enc, 10, &(n as u32));
        mtl::set_buffer(&enc, 11, &self.values, 0);
        set_params(&enc, 12, &u32::from(constant_work));
        let tg = threads(&pipes.gather, n);
        crate::cb::dispatch_threads(&enc, mtl::size(n), mtl::size(tg));
        sub.cut();
        self.encode_transforms(pipes, sub, vectors, h);
    }

    /// Stages 2 to 4 on the A, B and C `vectors` hold (Montgomery, domain-sized each):
    /// one command buffer per vector, the last one storing `H` in standard form at `h`
    /// (buffer, byte offset). A gnark key's join stores `A*B - C` in place of C instead,
    /// and a fourth command buffer takes it to coefficients and stores those at `h`.
    ///
    /// Re-runnable only from A, B and C as the caller wrote them when the key is gnark's,
    /// whose join overwrites C.
    pub(crate) fn encode_transforms(
        &self,
        pipes: &StagePipes,
        sub: &mut Submit<'_>,
        vectors: &Buffer,
        h: (&Buffer, usize),
    ) {
        let n = self.domain.size();
        let stride = n * 32;
        let log_n = self.domain.log_size();
        let last = self.batches.len() - 1;
        let join = if self.gnark() {
            STORE_JOIN_MONT
        } else {
            STORE_JOIN
        };
        for vi in 0..3 {
            let enc = sub.enc("bls stages 2-4 (transforms)");
            let pass = |b: &Batch, dif: bool, dit: bool, store: bool| {
                let p = NttParams {
                    log_n,
                    s0: b.s0,
                    k: b.k,
                    dif: u32::from(dif),
                    dit: u32::from(dit),
                    scale_mode: if dif && dit { SCALE_TABLE } else { SCALE_NONE },
                    store_mode: if store { join } else { STORE_PLAIN },
                };
                let at = vi * stride;
                self.encode_pass(pipes, &enc, &p, (vectors, at), stride, &self.coset, h, n);
            };
            for b in self.batches[1..].iter().rev() {
                pass(b, true, false, false);
            }
            pass(&self.batches[0], true, true, vi == 2 && last == 0);
            for (bi, b) in self.batches.iter().enumerate().skip(1) {
                pass(b, false, true, vi == 2 && bi == last);
            }
            sub.cut();
        }
        if let Some(back) = &self.back {
            let enc = sub.enc("bls stage 4 (gnark coefficients)");
            for (bi, b) in self.batches.iter().enumerate().rev() {
                let p = NttParams {
                    log_n,
                    s0: b.s0,
                    k: b.k,
                    dif: 1,
                    dit: 0,
                    scale_mode: if bi == 0 { SCALE_TABLE } else { SCALE_NONE },
                    store_mode: if bi == 0 { STORE_STD } else { STORE_PLAIN },
                };
                self.encode_pass(pipes, &enc, &p, (vectors, 2 * stride), stride, back, h, n);
            }
            sub.cut();
        }
    }

    /// One batch of passes over the vector at `at` (buffer, byte offset), `ptab` the scale
    /// table; the join reads A and B from the first two vectors of the same buffer.
    #[allow(clippy::too_many_arguments)]
    fn encode_pass(
        &self,
        pipes: &StagePipes,
        enc: &ComputeCommandEncoderRef,
        p: &NttParams,
        (vectors, off): (&Buffer, usize),
        stride: usize,
        ptab: &Buffer,
        h: (&Buffer, usize),
        n: usize,
    ) {
        enc.setComputePipelineState(&pipes.ntt);
        mtl::set_buffer(enc, 0, vectors, off);
        mtl::set_buffer(enc, 1, &self.tw_inv, 0);
        mtl::set_buffer(enc, 2, &self.tw_fwd, 0);
        mtl::set_buffer(enc, 3, ptab, 0);
        mtl::set_buffer(enc, 4, vectors, 0);
        mtl::set_buffer(enc, 5, vectors, stride);
        mtl::set_buffer(enc, 6, h.0, h.1);
        set_params(enc, 7, p);
        let blk = 1usize << p.k;
        let groups = (n / blk).max(1);
        // SAFETY: index 0 is the kernel's one threadgroup argument, and `blk` elements fit
        // in the device's threadgroup memory by `max_fused`.
        unsafe { enc.setThreadgroupMemoryLength_atIndex(blk * 32, 0) };
        let tg = threads(&pipes.ntt, (blk / 2).max(1));
        crate::cb::dispatch_thread_groups(enc, mtl::size(groups), mtl::size(tg));
    }
}

fn threads(pso: &ComputePipelineState, work: usize) -> usize {
    use objc2_metal::MTLComputePipelineState;
    pso.maxTotalThreadsPerThreadgroup()
        .min(PREFERRED_THREADS)
        .min(work.max(1))
        .max(1)
}

/// `scale * base^bitrev(p)` for every position `p`: with `base` the coset shift and `scale`
/// `1/n`, the inverse's `1/n` and the coset shift in one product, at the bit-reversed
/// position the DIF inverse leaves coefficient `bitrev(p)` in.
fn bitrev_scaled(domain: &DomainOf<Bls12_381>, base: Fr, scale: Fr) -> Vec<Fr> {
    use rayon::prelude::*;
    let n = domain.size();
    let pows = snarkrs_field::powers(base, n);
    let bits = domain.log_size();
    (0..n)
        .into_par_iter()
        .map(|p| {
            let j = if bits == 0 {
                0
            } else {
                (p as u32).reverse_bits() >> (32 - bits)
            };
            pows[j as usize] * scale
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_split_evenly() {
        let ks = |log_n| {
            split_passes(log_n, 10)
                .iter()
                .map(|b| b.k)
                .collect::<Vec<_>>()
        };
        assert_eq!(ks(18), vec![9, 9]);
        assert_eq!(ks(21), vec![7, 7, 7]);
        assert_eq!(ks(10), vec![10]);
        assert_eq!(ks(0), vec![0]);
    }
}
