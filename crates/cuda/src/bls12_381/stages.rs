//! Stages 0 to 4 over BLS12-381 Fr: the CSR gather, the three coset transforms and H.
//!
//! A gnark key (`HBasis::GnarkBitReversed`) has no matrices: stage 0 is the caller's A.w
//! and B.w rows (`bls_rows_abc`), the domain is gnark-crypto's (`DomainOf::gnark`, ark's
//! `7^t` roots) and H goes on from its odd coset to its coefficients times `1/t = -1/2`,
//! bit-reversed, the order `pk.G1.Z` is laid out in: the DIF inverse alone, whose output is
//! bit-reversed already, with `-1/2 * shift^-bitrev(p) / n` as its scale table. That is
//! `bls-cpu`'s `CosetNtt::coset_to_coefficients`.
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
use snarkrs_formats::{HBasis, ProvingKeyOf};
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
const STORE_JOIN_MONT: u32 = 2;
const STORE_STD: u32 = 3;

/// The two stage kernels, from the backend's one module.
pub(crate) struct StageFns {
    gather: CudaFunction,
    rows: CudaFunction,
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
            rows: f("bls_rows_abc")?,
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
    let mut packed = PackedFr::pack_slice(data);
    let up = upload(stream, as_words(&packed));
    packed.fill(PackedFr::default());
    up
}

/// `words` onto the device, one word at least (a zero-length allocation is refused), and
/// waited on, so the caller may drop its source. A copy that cannot be waited on is
/// zeroed before it is freed, best effort, since the free hands it to a pool unzeroed.
pub(crate) fn upload(
    stream: &Arc<CudaStream>,
    words: &[u32],
) -> Result<CudaSlice<u32>, ProveError> {
    let src: &[u32] = if words.is_empty() { &[0] } else { words };
    let mut buf = stream
        .clone_htod(src)
        .map_err(|e| drv("upload to device", e))?;
    if let Err(e) = stream.synchronize() {
        wipe(stream, [&mut buf]);
        return Err(drv("synchronize upload", e));
    }
    Ok(buf)
}

/// Zeroes `bufs` on `stream` and waits, best effort: on a stream that has failed nothing
/// more runs, and a buffer freed after this is freed in the stream's order.
pub(crate) fn wipe<'a>(
    stream: &Arc<CudaStream>,
    bufs: impl IntoIterator<Item = &'a mut CudaSlice<u32>>,
) {
    for b in bufs {
        let _ = stream.memset_zeros(b);
    }
    let _ = stream.synchronize();
}

/// Everything stages 0 to 4 keep per key: both CSR matrices, the value table and the three
/// tables of the transforms; for a gnark key no matrices and a fourth table, the one that
/// takes H to its coefficients.
pub struct StagesResident {
    domain: DomainOf<Bls12_381>,
    n_vars: usize,
    /// A gnark key's: H leaves as `-1/2` times its bit-reversed coefficients.
    gnark: bool,
    batches: Vec<Batch>,
    row_ptr: [CudaSlice<u32>; 2],
    signal: [CudaSlice<u32>; 2],
    value_id: [CudaSlice<u32>; 2],
    values: CudaSlice<u32>,
    tw_fwd: CudaSlice<u32>,
    tw_inv: CudaSlice<u32>,
    coset: CudaSlice<u32>,
    /// `-1/2 * shift^-bitrev(p) / n` at position `p`, a gnark key's only.
    back: Option<CudaSlice<u32>>,
}

impl StagesResident {
    /// Checks the key's coefficients as the CPU backend does and uploads them. A gnark key
    /// has none, and its domain is gnark-crypto's.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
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
        let c = &pk.coeffs;
        let u = |v: &[u32]| upload(stream, v);
        let back = gnark
            .then(|| upload_mont(stream, &coefficients_table(&domain, shift)))
            .transpose()?;
        Ok(Self {
            n_vars: pk.n_vars,
            gnark,
            back,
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

    /// Whether the key is gnark's: no matrices, so stage 0 is the caller's rows.
    pub fn rows_only(&self) -> bool {
        self.gnark
    }

    /// Launches stages 0 to 4 on `stream`: the gather from `witness` (Montgomery, `n_vars`)
    /// into the three domain vectors of `vectors`, then each vector's transforms, the last
    /// one storing `H` in standard form into `h_std`. Under `constant_work` the gather
    /// multiplies every term, a 0 or 1 witness value included.
    ///
    /// Re-runnable: nothing here writes `witness`, and the gather rewrites every vector.
    pub(crate) fn launch(
        &self,
        fns: &StageFns,
        stream: &Arc<CudaStream>,
        witness: &CudaSlice<u32>,
        vectors: &CudaSlice<u32>,
        h_std: &CudaSlice<u32>,
        constant_work: bool,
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
        let cw = u32::from(constant_work);
        lb.arg(&n32).arg(&values).arg(&cw);
        // SAFETY: the thirteen parameters match `bls_gather_abc` in order and type (device
        // pointers as `u64`); every vector holds `n` Fr, both CSR matrices were checked
        // against `n` and `n_vars` at prepare, and the kernel guards its tail block.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bls_gather_abc", e))?;
        self.launch_transforms(fns, stream, vectors, h_std)
    }

    /// Launches stages 0 to 4 with stage 0 from the caller: `rows` A.w and B.w values in
    /// `ra` and `rb` (Montgomery), the rest of the domain zero. H leaves in standard form in
    /// `h_std`: on the odd coset for a zkey, as [`Self::launch`] leaves it, and for a gnark
    /// key as `-1/2` times its coefficients, bit-reversed, the last of which is zero when
    /// the arithmetic is right.
    ///
    /// Re-runnable: nothing here writes `ra` or `rb`.
    pub(crate) fn launch_rows(
        &self,
        fns: &StageFns,
        stream: &Arc<CudaStream>,
        (ra, rb, rows): (&CudaSlice<u32>, &CudaSlice<u32>, usize),
        vectors: &CudaSlice<u32>,
        h_std: &CudaSlice<u32>,
    ) -> Result<(), ProveError> {
        let n = self.domain.size();
        let (n32, rows32) = (n as u32, rows as u32);
        let p = |b: &CudaSlice<u32>| dptr(stream, b);
        let vec = |i: usize| p(vectors) + (i * n * 32) as u64;
        let cfg = LaunchConfig {
            grid_dim: (n32.div_ceil(THREADS).max(1), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let args = [p(ra), p(rb), vec(0), vec(1), vec(2)];
        let mut lb = stream.launch_builder(&fns.rows);
        for a in &args {
            lb.arg(a);
        }
        lb.arg(&rows32).arg(&n32);
        // SAFETY: the seven parameters match `bls_rows_abc` in order and type (device
        // pointers as `u64`); `ra` and `rb` hold `rows <= n` Fr (checked by the caller),
        // every vector `n`, and the kernel guards its tail block.
        unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bls_rows_abc", e))?;
        self.launch_transforms(fns, stream, vectors, h_std)
    }

    /// The three vectors of `vectors` through their transforms, the last one joining them
    /// into H in `h_std`; for a gnark key H then goes on to its coefficients.
    fn launch_transforms(
        &self,
        fns: &StageFns,
        stream: &Arc<CudaStream>,
        vectors: &CudaSlice<u32>,
        h_std: &CudaSlice<u32>,
    ) -> Result<(), ProveError> {
        let n = self.domain.size();
        let n32 = n as u32;
        let p = |b: &CudaSlice<u32>| dptr(stream, b);
        let vec = |i: usize| p(vectors) + (i * n * 32) as u64;
        let (va, vb, h) = (vec(0), vec(1), p(h_std));
        let (tw_inv, tw_fwd, coset) = (p(&self.tw_inv), p(&self.tw_fwd), p(&self.coset));
        let back = self.back.as_ref().map_or(coset, p);
        for step in schedule(&self.batches, self.gnark) {
            let target = match step.target {
                Target::Vector(i) => vec(i),
                Target::H => h,
            };
            let ptab = if step.back { back } else { coset };
            let prm = step.params(self.domain.log_size());
            let blk = 1u32 << prm.k;
            let cfg = LaunchConfig {
                grid_dim: ((n32 / blk).max(1), 1, 1),
                block_dim: ((blk / 2).clamp(1, THREADS), 1, 1),
                shared_mem_bytes: blk * 32,
            };
            let mut lb = stream.launch_builder(&fns.ntt);
            lb.arg(&target)
                .arg(&tw_inv)
                .arg(&tw_fwd)
                .arg(&ptab)
                .arg(&va)
                .arg(&vb)
                .arg(&h)
                .arg(&prm);
            // SAFETY: the eight parameters match `bls_ntt_pass` in order and type, `prm` is
            // the 28-byte block it expects, the shared memory is exactly the 2^k Fr it
            // indexes, and every buffer it dereferences holds `n` Fr. It writes `target` in
            // place and `h_std` only on a join.
            unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bls_ntt_pass", e))?;
        }
        Ok(())
    }
}

/// What one `bls_ntt_pass` launch works on in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    /// A, B or C of the stage vectors.
    Vector(usize),
    /// H's own buffer, after the join: a gnark key's tail.
    H,
}

/// One `bls_ntt_pass` launch of the transforms.
#[derive(Clone, Copy, Debug)]
struct Step {
    target: Target,
    batch: Batch,
    dif: bool,
    dit: bool,
    /// Scales by the coefficients table rather than the coset one.
    back: bool,
    store: u32,
}

impl Step {
    fn params(&self, log_n: u32) -> NttParams {
        let scale = self.dif && (self.dit || self.store == STORE_STD);
        NttParams {
            log_n,
            s0: self.batch.s0,
            k: self.batch.k,
            dif: u32::from(self.dif),
            dit: u32::from(self.dit),
            scale_mode: if scale { SCALE_TABLE } else { SCALE_NONE },
            store_mode: self.store,
        }
    }
}

/// Stages 1 to 4 as launches: per vector a DIF inverse, the coset scale and a DIT forward,
/// the last store of C joining the three into H. For a gnark key H then goes through the
/// DIF inverse once more, in Montgomery form, scaled by the coefficients table and stored
/// in standard form: bit-reversed coefficients, as DIF leaves them.
fn schedule(batches: &[Batch], gnark: bool) -> Vec<Step> {
    let last = batches.len() - 1;
    let join = if gnark { STORE_JOIN_MONT } else { STORE_JOIN };
    let step = |target, batch: &Batch, dif, dit, back, store| Step {
        target,
        batch: *batch,
        dif,
        dit,
        back,
        store,
    };
    let mut out = Vec::new();
    for vi in 0..3 {
        let t = Target::Vector(vi);
        let store = |is_last: bool| match vi == 2 && is_last {
            true => join,
            false => STORE_PLAIN,
        };
        for b in batches[1..].iter().rev() {
            out.push(step(t, b, true, false, false, STORE_PLAIN));
        }
        out.push(step(t, &batches[0], true, true, false, store(last == 0)));
        for (bi, b) in batches.iter().enumerate().skip(1) {
            out.push(step(t, b, false, true, false, store(bi == last)));
        }
    }
    if gnark {
        for b in batches[1..].iter().rev() {
            out.push(step(Target::H, b, true, false, true, STORE_PLAIN));
        }
        out.push(step(Target::H, &batches[0], true, false, true, STORE_STD));
    }
    out
}

/// `-1/2 * size_inv * shift^-bitrev(p)` for every position `p`: what takes the DIF inverse
/// of H on the odd coset to `1/t` times H's coefficients, `t = x^n - 1` being `-2` there.
fn coefficients_table(domain: &DomainOf<Bls12_381>, shift: Fr) -> Vec<Fr> {
    use snarkrs_field::Field;
    let two = Fr::from(2u64);
    let half = two.inverse().expect("2 is a unit mod r");
    let shift_inv = shift.inverse().expect("a coset shift is nonzero");
    let mut t = coset_scale_table(domain, shift_inv);
    let f = -half;
    t.iter_mut().for_each(|x| *x *= f);
    t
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

    /// `bls_ntt_pass` on the host: its index algebra over `Fr`, block by block, with the
    /// store modes as values (Montgomery or standard form is the same field element).
    #[allow(clippy::too_many_arguments)]
    fn model_pass(
        a: &mut [Fr],
        tw_inv: &[Fr],
        tw: &[Fr],
        ptab: &[Fr],
        ja: &[Fr],
        jb: &[Fr],
        h: &mut [Fr],
        p: NttParams,
    ) {
        let n = a.len();
        let blk = 1usize << p.k;
        let halves = blk / 2;
        for tg in 0..n / blk {
            let low = tg & ((1 << p.s0) - 1);
            let high = tg >> p.s0;
            let base = low + (high << (p.s0 + p.k));
            let mut sh: Vec<Fr> = (0..blk).map(|m| a[base + (m << p.s0)]).collect();
            let idx = |t: u32, jm: usize| (low + (jm << p.s0)) << (p.log_n - p.s0 - t - 1);
            if p.dif != 0 && p.k > 0 {
                for t in (0..p.k).rev() {
                    let hl = 1usize << t;
                    for bfy in 0..halves {
                        let jm = bfy & (hl - 1);
                        let lo = ((bfy >> t) << (t + 1)) | jm;
                        let (u, v) = (sh[lo], sh[lo + hl]);
                        let mut d = u - v;
                        if (p.s0 | t) != 0 {
                            d *= tw_inv[idx(t, jm)];
                        }
                        sh[lo] = u + v;
                        sh[lo + hl] = d;
                    }
                }
            }
            if p.scale_mode == SCALE_TABLE {
                for (m, x) in sh.iter_mut().enumerate() {
                    *x *= ptab[base + (m << p.s0)];
                }
            }
            if p.dit != 0 && p.k > 0 {
                for t in 0..p.k {
                    let hl = 1usize << t;
                    for bfy in 0..halves {
                        let jm = bfy & (hl - 1);
                        let lo = ((bfy >> t) << (t + 1)) | jm;
                        let (u, mut v) = (sh[lo], sh[lo + hl]);
                        if (p.s0 | t) != 0 {
                            v *= tw[idx(t, jm)];
                        }
                        sh[lo] = u + v;
                        sh[lo + hl] = u - v;
                    }
                }
            }
            for (m, x) in sh.into_iter().enumerate() {
                let i = base + (m << p.s0);
                match p.store_mode {
                    STORE_JOIN | STORE_JOIN_MONT => h[i] = ja[i] * jb[i] - x,
                    _ => a[i] = x,
                }
            }
        }
    }

    /// [`schedule`] run through [`model_pass`] gives what `bls-cpu` computes from the same
    /// rows: H on the odd coset for a zkey's domain, and for a gnark key's the bit-reversed
    /// coefficients over `t`, the last zero, at every size up to 2^12 and with the fused
    /// batch capped low enough that the wide passes run as several launches.
    #[test]
    fn the_schedule_is_the_cpu_transform() {
        use snarkrs_field::Field;
        use snarkrs_ntt::bls12_381::CosetNtt;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            Fr::from(seed)
        };
        for gnark in [false, true] {
            for log_n in 0..=12u32 {
                for max_fused in [10, 3] {
                    let n = 1usize << log_n;
                    let domain = if gnark {
                        DomainOf::<Bls12_381>::gnark(n)
                    } else {
                        DomainOf::<Bls12_381>::new(n)
                    }
                    .unwrap();
                    let shift = domain.proving_coset_shift().unwrap();
                    let rows = n - n / 3;
                    let mut v: Vec<Vec<Fr>> = (0..2)
                        .map(|_| {
                            let mut r: Vec<Fr> = (0..rows).map(|_| next()).collect();
                            r.resize(n, Fr::from(0u64));
                            r
                        })
                        .collect();
                    v.push(v[0].iter().zip(&v[1]).map(|(x, y)| *x * y).collect());

                    let mut want = v.clone();
                    let ntt = CosetNtt::new(&domain, shift);
                    want.iter_mut().for_each(|x| ntt.intt_coset_ntt(x));
                    let mut want: Vec<Fr> = (0..n)
                        .map(|i| want[0][i] * want[1][i] - want[2][i])
                        .collect();
                    if gnark {
                        let half = Fr::from(2u64).inverse().unwrap();
                        CosetNtt::with_coefficients(&domain, shift, -half)
                            .coset_to_coefficients(&mut want);
                        assert_eq!(want[n - 1], Fr::from(0u64), "n = {n}");
                    }

                    let (tw, tw_inv) = (domain.twiddles(), domain.twiddles_inv());
                    let coset = coset_scale_table(&domain, shift);
                    let back = coefficients_table(&domain, shift);
                    let mut h = vec![Fr::from(0u64); n];
                    let batches = split_passes(log_n, max_fused);
                    for st in schedule(&batches, gnark) {
                        let prm = st.params(log_n);
                        let ptab = if st.back { &back } else { &coset };
                        let (ja, jb) = (v[0].clone(), v[1].clone());
                        match st.target {
                            Target::Vector(i) => {
                                model_pass(&mut v[i], &tw_inv, &tw, ptab, &ja, &jb, &mut h, prm)
                            }
                            Target::H => {
                                let mut t = h.clone();
                                model_pass(&mut t, &tw_inv, &tw, ptab, &ja, &jb, &mut h, prm);
                                h = t;
                            }
                        }
                    }
                    assert_eq!(h, want, "gnark {gnark}, n = {n}, fused {max_fused}");
                }
            }
        }
    }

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
