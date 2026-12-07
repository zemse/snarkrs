//! Stages 0 to 4 over BLS12-381 Fr: the CSR gather, the three coset transforms and H.
//!
//! The launch shape is the BLS Metal backend's (one gather, then per domain vector a DIF
//! inverse, the coset scale and a DIT forward, batched up to 2^10 elements a block in
//! shared memory), over the kernels in `kernels/bls12_381/stages.cu`. The tables are
//! `DomainOf<Bls12_381>`'s: snarkjs' `5^t` roots and its coset shift, which differ from
//! ark's on this curve, so a transform built from `Fr::TWO_ADIC_ROOT_OF_UNITY` would pair
//! evaluations with the wrong bases. H leaves in standard form, written by the last store
//! straight into the buffer the H MSM reads its scalars from.

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
};
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::DomainOf;
use snarkrs_formats::ProvingKeyOf;
use snarkrs_gpu_layout::bls12_381::PackedFr;
use snarkrs_groth16::ProveError;

use super::{bad, dptr, drv};
use crate::as_words;

/// Passes one block runs in shared memory: 2^10 Fr is 32 KiB, under the 48 KiB every
/// architecture from Volta up gives a block without an opt in.
const MAX_FUSED_PASSES: u32 = 10;
/// Threads per block of the gather and the transforms.
const THREADS: u32 = 256;

/// Mirrors `BlsNttParams` in stages.cu.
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
// SAFETY: `repr(C)`, plain `u32`s with no padding, the layout stages.cu asserts.
unsafe impl DeviceRepr for NttParams {}

const SCALE_NONE: u32 = 0;
const SCALE_TABLE: u32 = 2;
const STORE_PLAIN: u32 = 0;
const STORE_JOIN: u32 = 1;

/// The two stage kernels, from the backend's one module.
pub(crate) struct StageFns {
    gather: CudaFunction,
    ntt: CudaFunction,
}

impl StageFns {
    pub(crate) fn new(module: &Arc<CudaModule>) -> Result<Self, ProveError> {
        let f = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| drv(&format!("load {name}"), e))
        };
        Ok(Self {
            gather: f("bls_gather_abc")?,
            ntt: f("bls_ntt_pass")?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Batch {
    s0: u32,
    k: u32,
}

/// `log_n` passes in as few batches as `max_fused` allows, sized evenly (18 = 9 + 9, not
/// 10 + 8).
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

/// `data` packed in Montgomery form onto the device, one word at least.
pub(crate) fn upload_mont(
    stream: &Arc<CudaStream>,
    data: &[Fr],
) -> Result<CudaSlice<u32>, ProveError> {
    let packed = PackedFr::pack_slice(data);
    upload(stream, as_words(&packed))
}

/// `words` onto the device, one word at least (a zero-length allocation is refused), and
/// waited on, so the caller may drop its source.
pub(crate) fn upload(
    stream: &Arc<CudaStream>,
    words: &[u32],
) -> Result<CudaSlice<u32>, ProveError> {
    let src: &[u32] = if words.is_empty() { &[0] } else { words };
    let buf = stream
        .clone_htod(src)
        .map_err(|e| drv("upload to device", e))?;
    stream
        .synchronize()
        .map_err(|e| drv("synchronize upload", e))?;
    Ok(buf)
}

/// Everything stages 0 to 4 keep per key: both CSR matrices, the value table and the three
/// tables of the transforms.
pub struct StagesResident {
    domain: DomainOf<Bls12_381>,
    n_vars: usize,
    batches: Vec<Batch>,
    row_ptr: [CudaSlice<u32>; 2],
    signal: [CudaSlice<u32>; 2],
    value_id: [CudaSlice<u32>; 2],
    values: CudaSlice<u32>,
    tw_fwd: CudaSlice<u32>,
    tw_inv: CudaSlice<u32>,
    coset: CudaSlice<u32>,
}

impl StagesResident {
    /// Checks the key's coefficients as the CPU backend does and uploads them.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        pk: &ProvingKeyOf<Bls12_381>,
    ) -> Result<Self, ProveError> {
        let domain = DomainOf::<Bls12_381>::new(pk.domain_size).map_err(|e| bad(e.to_string()))?;
        if domain.size() != pk.domain_size {
            return Err(bad(format!(
                "domain size {} is not a power of two",
                pk.domain_size
            )));
        }
        pk.coeffs
            .check_structure(domain.size(), pk.n_vars)
            .map_err(|e| bad(e.to_string()))?;
        let shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;
        let c = &pk.coeffs;
        let u = |v: &[u32]| upload(stream, v);
        Ok(Self {
            n_vars: pk.n_vars,
            batches: split_passes(domain.log_size(), MAX_FUSED_PASSES),
            row_ptr: [u(&c.row_ptr[0])?, u(&c.row_ptr[1])?],
            signal: [u(&c.signal[0])?, u(&c.signal[1])?],
            value_id: [u(&c.value_id[0])?, u(&c.value_id[1])?],
            values: upload_mont(stream, &c.values)?,
            tw_fwd: upload_mont(stream, &domain.twiddles())?,
            tw_inv: upload_mont(stream, &domain.twiddles_inv())?,
            coset: upload_mont(stream, &coset_scale_table(&domain, shift))?,
            domain,
        })
    }

    pub fn domain_size(&self) -> usize {
        self.domain.size()
    }

    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// Launches stages 0 to 4 on `stream`: the gather from `witness` (Montgomery, `n_vars`)
    /// into the three domain vectors of `vectors`, then each vector's transforms, the last
    /// one storing `H` in standard form into `h_std`.
    ///
    /// Re-runnable: nothing here writes `witness`, and the gather rewrites every vector.
    pub(crate) fn launch(
        &self,
        fns: &StageFns,
        stream: &Arc<CudaStream>,
        witness: &CudaSlice<u32>,
        vectors: &CudaSlice<u32>,
        h_std: &CudaSlice<u32>,
    ) -> Result<(), ProveError> {
        let n = self.domain.size();
        let n32 = n as u32;
        let p = |b: &CudaSlice<u32>| dptr(stream, b);
        let vec = |i: usize| p(vectors) + (i * n * 32) as u64;
        let (va, vb, vc) = (vec(0), vec(1), vec(2));
        let cfg = LaunchConfig {
            grid_dim: (n32.div_ceil(THREADS).max(1), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let args = [
            p(&self.row_ptr[0]),
            p(&self.signal[0]),
            p(&self.value_id[0]),
            p(&self.row_ptr[1]),
            p(&self.signal[1]),
            p(&self.value_id[1]),
            p(witness),
            va,
            vb,
            vc,
        ];
        let values = p(&self.values);
        let mut lb = stream.launch_builder(&fns.gather);
        for a in &args {
            lb.arg(a);
        }
        lb.arg(&n32).arg(&values);
        // SAFETY: the twelve parameters match `bls_gather_abc` in order and type (device
        // pointers as `u64`); every vector holds `n` Fr, both CSR matrices were checked
        // against `n` and `n_vars` at prepare, and the kernel guards its tail block.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bls_gather_abc", e))?;

        let log_n = self.domain.log_size();
        let last = self.batches.len() - 1;
        let tables = [p(&self.tw_inv), p(&self.tw_fwd), p(&self.coset)];
        let h = p(h_std);
        for (vi, target) in [va, vb, vc].into_iter().enumerate() {
            let pass = |b: &Batch, dif: bool, dit: bool, join: bool| {
                let prm = NttParams {
                    log_n,
                    s0: b.s0,
                    k: b.k,
                    dif: u32::from(dif),
                    dit: u32::from(dit),
                    scale_mode: if dif && dit { SCALE_TABLE } else { SCALE_NONE },
                    store_mode: if join { STORE_JOIN } else { STORE_PLAIN },
                };
                let blk = 1u32 << prm.k;
                let cfg = LaunchConfig {
                    grid_dim: ((n32 / blk).max(1), 1, 1),
                    block_dim: ((blk / 2).clamp(1, THREADS), 1, 1),
                    shared_mem_bytes: blk * 32,
                };
                let mut lb = stream.launch_builder(&fns.ntt);
                lb.arg(&target)
                    .arg(&tables[0])
                    .arg(&tables[1])
                    .arg(&tables[2])
                    .arg(&va)
                    .arg(&vb)
                    .arg(&h)
                    .arg(&prm);
                // SAFETY: the eight parameters match `bls_ntt_pass` in order and type, `prm`
                // is the 28-byte block it expects, the shared memory is exactly the 2^k Fr
                // it indexes, and every buffer it dereferences holds `n` Fr. It writes
                // `target` in place and `h_std` only on the join.
                unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bls_ntt_pass", e))
            };
            for b in self.batches[1..].iter().rev() {
                pass(b, true, false, false)?;
            }
            pass(&self.batches[0], true, true, vi == 2 && last == 0)?;
            for (bi, b) in self.batches.iter().enumerate().skip(1) {
                pass(b, false, true, vi == 2 && bi == last)?;
            }
        }
        Ok(())
    }
}

/// `size_inv * shift^bitrev(p)` for every position `p`: the inverse's `1/n` and the coset
/// shift in one product, at the bit-reversed position the DIF inverse leaves coefficient
/// `bitrev(p)` in.
fn coset_scale_table(domain: &DomainOf<Bls12_381>, shift: Fr) -> Vec<Fr> {
    use rayon::prelude::*;
    let n = domain.size();
    let size_inv = domain.size_inv();
    let pows = snarkrs_field::powers(shift, n);
    let bits = domain.log_size();
    (0..n)
        .into_par_iter()
        .map(|p| {
            let j = if bits == 0 {
                0
            } else {
                (p as u32).reverse_bits() >> (32 - bits)
            };
            pows[j as usize] * size_inv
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
