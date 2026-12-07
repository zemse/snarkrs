//! `Backend<Bls12_381>` and `PreparedCircuit<Bls12_381>` on Metal.
//!
//! # A proof
//!
//! The host packs the witness twice into shared memory (Montgomery for the gather, standard
//! form for the MSMs) and sorts its entries into those that are 0, 1 or anything else, in
//! one pass. Then one attempt submits, back to back on one queue: stages 0 to 4 (four
//! command buffers), the A and B-in-G1 plan (one counting sort, two accumulations), the
//! merged H and L plan, and the three ones sums, the accumulations cut into command
//! buffers of about 10 ms. B in G2 runs meanwhile on the CPU (`snarkrs_msm::bls12_381`, GLV
//! Pippenger), where it costs less than the GPU's G2 would: a BLS G2 mixed addition is
//! ~2.2x BN254's on this GPU, and G2's 384-byte XYZZ state is the shape that faults the M1
//! on macOS 13. The host then adds a few hundred window partials and runs Horner.
//!
//! [`PreparedCircuit::compute_h`] and [`PreparedCircuit::msms`] are the same kernels in two
//! submissions, with H and L as separate plans, so a trace's `msm_h_g1` and `msm_l_g1` are
//! each their own MSM as the CPU backend's are.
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
use snarkrs_field::bls12_381::{Bls12_381, Fr, G1Projective, G2Projective};
use snarkrs_field::{BigInteger, One, PrimeField, Zero};
use snarkrs_formats::{HBasis, ProvingKeyOf};
use snarkrs_gpu_layout::bls12_381::{PackedFr, PackedScalar};
use snarkrs_groth16::{Backend, HPolyOf, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};
use snarkrs_msm::bls12_381::{msm as cpu_msm, G2Bases};

use super::msm::{
    combine, combine_ones, encode_ones, encode_plan, ones_groups, projective, upload_g1, Bases,
    MsmPipes, Plan, PlanScratch, Points, Pool, Submit, Words,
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
}

/// The BLS12-381 Metal backend. Construction compiles the kernels (the emitted prelude
/// plus this module's MSL), so build it once and prepare every key on it.
pub struct BlsMetalBackend {
    gpu: Arc<Gpu>,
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

    pub fn with_device(device: Device) -> Result<Self, ProveError> {
        let o = snarkrs_gpu_layout::bls12_381::emit::Options::from_env(
            snarkrs_gpu_layout::bls12_381::emit::Dialect::Msl,
        );
        let library = mtl::library(&device, &super::source(&o))
            .map_err(|e| bad(format!("MSL compile failed:\n{e}")))?;
        let gpu = Gpu {
            queue: Queue::new(&device),
            seal: Seal::new(&device, &library)?,
            stages: StagePipes::new(&device, &library)?,
            msm: MsmPipes::new(&device, &library)?,
            pool: Pool::new(device.clone()),
            device,
        };
        Ok(Self { gpu: Arc::new(gpu) })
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
        Ok(Box::new(BlsMetalCircuit::new(self.gpu.clone(), pk)?))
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
    a: Buffer,
    b_g1: Buffer,
    /// H's bases then L's.
    hl: Buffer,
    b_g2: G2Bases,
    pool: Arc<Mutex<Vec<ProofScratch>>>,
}

/// Per-proof buffers the stages and the plans' inputs live in.
struct ProofScratch {
    /// The witness in Montgomery form, the gather's input.
    wit_mont: Buffer,
    /// The witness in standard form, the witness MSMs' scalars.
    wit_std: Buffer,
    /// A, B and C over the domain.
    vectors: Buffer,
    /// H in standard form, then the private witness: the merged H and L plan's scalars.
    hl_scalars: Buffer,
    /// Witness indices whose value is neither 0 nor 1, ascending.
    general: Buffer,
    /// Witness indices whose value is 1, ascending.
    ones: Buffer,
    /// The three ones sums' partials: A, B-in-G1, L.
    ones_partials: [Buffer; 3],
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
    fn new(gpu: Arc<Gpu>, mut pk: ProvingKeyOf<Bls12_381>) -> Result<Self, ProveError> {
        if pk.h_basis != HBasis::SnarkjsOddCoset {
            return Err(bad("only snarkjs keys are proved here"));
        }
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
            ("H", pk.h_query.len(), pk.domain_size),
        ] {
            if got != want {
                return Err(bad(format!(
                    "{what} query has {got} bases, expected {want}"
                )));
            }
        }
        if pk.n_vars >= 1 << 31 || pk.domain_size + n_priv >= 1 << 31 {
            return Err(bad("more than 2^31 points do not fit the entry encoding"));
        }
        let stages = StagesResident::new(&gpu.device, &gpu.stages, &pk)?;
        let (gpu_side, b_g2) = rayon::join(
            || -> Result<_, ProveError> {
                Ok((
                    upload_g1(&gpu.device, &[&pk.a_query])?,
                    upload_g1(&gpu.device, &[&pk.b_g1_query])?,
                    upload_g1(&gpu.device, &[&pk.h_query, &pk.l_query])?,
                ))
            },
            || G2Bases::new(&pk.b_g2_query),
        );
        let (a, b_g1, hl) = gpu_side?;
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
            row_ptr: Default::default(),
            signal: Default::default(),
            value_id: Default::default(),
            values: Vec::new(),
        };
        Ok(Self {
            pk,
            gpu,
            stages,
            a,
            b_g1,
            hl,
            b_g2,
            pool: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn n(&self) -> usize {
        self.stages.domain_size()
    }

    fn n_priv(&self) -> usize {
        self.pk.n_vars - self.pk.n_public - 1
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
            hl_scalars: fr_buffer(dev, n + self.n_priv())?,
            general: u32s(nv)?,
            ones: u32s(nv)?,
            ones_partials: [partials()?, partials()?, partials()?],
        })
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

    /// The witness into `sc`: Montgomery when `mont`, standard form, the two index lists,
    /// and the private part behind H in `hl_scalars` when `tail`.
    fn pack_witness(&self, sc: &ProofScratch, witness: &[Fr], mont: bool, tail: bool) -> Classes {
        let nv = witness.len();
        let n_pub = self.pk.n_public;
        // SAFETY: every buffer below was sized for `n_vars` (or `n + n_priv`) elements of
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
        if tail {
            let n = self.n();
            // SAFETY: as above; `hl_scalars` holds `n + n_priv` scalars and the stages
            // write only its first `n`.
            let t = unsafe {
                core::slice::from_raw_parts_mut(
                    (sc.hl_scalars.contents().as_ptr() as *mut PackedScalar).add(n),
                    nv - n_pub - 1,
                )
            };
            t.copy_from_slice(&ws[n_pub + 1..]);
        }
        c
    }

    /// The witness plan (A and B-in-G1) and, when the private witness has any general
    /// scalar, L's own plan.
    fn witness_plans(&self, c: &Classes) -> (Option<Plan>, Option<Plan>) {
        let w = (c.general > 0).then(|| Plan::new(0, c.general, c.bits));
        let l = (c.general > c.general_public)
            .then(|| Plan::new(0, c.general - c.general_public, c.bits_private));
        (w, l)
    }

    /// B in G2 on the CPU, and `gpu` on this thread meanwhile.
    fn beside_g2<T>(
        &self,
        witness: &[Fr],
        gpu: impl FnOnce() -> Result<T, ProveError>,
    ) -> Result<(T, G2Projective), ProveError> {
        std::thread::scope(|s| {
            let g2 = s.spawn(|| cpu_msm(&self.b_g2, witness));
            let r = gpu();
            let g2 = g2.join().map_err(|_| bad("the B-in-G2 MSM panicked"))?;
            Ok((r?, g2))
        })
    }

    /// The witness plan's two accumulations and the A and B1 ones sums.
    fn encode_witness(
        &self,
        sub: &mut Submit<'_>,
        sc: &ProofScratch,
        c: &Classes,
        plan: Option<(&Plan, &PlanScratch)>,
    ) {
        let g = &self.gpu;
        if let Some((plan, ps)) = plan {
            let points = Points {
                scalars: &sc.wit_std,
                scalar_off: 0,
                idx: Words {
                    buf: &sc.general,
                    off: 0,
                },
                idx_add: 0,
            };
            let bases = [
                Bases {
                    buf: &self.a,
                    off: 0,
                },
                Bases {
                    buf: &self.b_g1,
                    off: 0,
                },
            ];
            encode_plan(&g.msm, sub, plan, points, &bases, ps);
        }
        let ones = Words {
            buf: &sc.ones,
            off: 0,
        };
        encode_ones(
            &g.msm,
            sub,
            ones,
            c.ones,
            Bases {
                buf: &self.a,
                off: 0,
            },
            &sc.ones_partials[0],
        );
        encode_ones(
            &g.msm,
            sub,
            ones,
            c.ones,
            Bases {
                buf: &self.b_g1,
                off: 0,
            },
            &sc.ones_partials[1],
        );
    }

    /// L's ones sum, its private ones at their place in the HL buffer.
    fn encode_l_ones(&self, sub: &mut Submit<'_>, sc: &ProofScratch, c: &Classes) {
        let off = (self.n() as u32).wrapping_sub(self.pk.n_public as u32 + 1);
        encode_ones(
            &self.gpu.msm,
            sub,
            Words {
                buf: &sc.ones,
                off: 4 * c.ones_public,
            },
            c.ones - c.ones_public,
            Bases { buf: &self.hl, off },
            &sc.ones_partials[2],
        );
    }

    /// `A` and `B1` from the witness plan and its ones sums.
    fn witness_results(
        &self,
        sc: &ProofScratch,
        c: &Classes,
        plan: Option<(&Plan, &PlanScratch)>,
    ) -> (G1Projective, G1Projective) {
        let mut a = combine_ones(&sc.ones_partials[0], c.ones);
        let mut b = combine_ones(&sc.ones_partials[1], c.ones);
        if let Some((plan, ps)) = plan {
            a.add_assign(&combine(plan, ps, 0));
            b.add_assign(&combine(plan, ps, 1));
        }
        (projective(&a), projective(&b))
    }

    fn give(&self, sc: ProofScratch) {
        for b in [
            &sc.wit_mont,
            &sc.wit_std,
            &sc.vectors,
            &sc.hl_scalars,
            &sc.general,
            &sc.ones,
        ] {
            crate::alloc::scrub(b);
        }
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < MAX_POOLED {
            pool.push(sc);
        }
    }

    fn take_plan(
        &self,
        plan: Option<Plan>,
        accumulations: usize,
    ) -> Result<Option<(Plan, PlanScratch)>, ProveError> {
        plan.map(|p| Ok((p, PlanScratch::take(&self.gpu.pool, &p, accumulations)?)))
            .transpose()
    }

    fn give_plan(&self, p: Option<(Plan, PlanScratch)>) {
        if let Some((_, ps)) = p {
            ps.give(&self.gpu.pool);
        }
    }
}

/// What [`HPolyOf::Device`] carries out of [`PreparedCircuit::compute_h`]: the proof's
/// scratch, H in standard form at the head of `hl_scalars`. Back to the pool on drop.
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
                self.sc().hl_scalars.contents().as_ptr() as *const PackedScalar,
                self.len,
            )
        };
        s.iter().map(PackedScalar::to_fr).collect()
    }
}

impl Drop for HHandle {
    fn drop(&mut self) {
        if let Some(sc) = self.scratch.take() {
            for b in [
                &sc.wit_mont,
                &sc.wit_std,
                &sc.vectors,
                &sc.hl_scalars,
                &sc.general,
                &sc.ones,
            ] {
                crate::alloc::scrub(b);
            }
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
        let start = Instant::now();
        let sc = self.take_scratch()?;
        self.pack_witness(&sc, witness, true, false);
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
                    (&sc.hl_scalars, 0),
                );
                sub.finish()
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
                        sc.hl_scalars.contents().as_ptr() as *mut PackedScalar,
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
        let r = (|| {
            let c = self.pack_witness(sc, witness, false, false);
            let (wp, lp) = self.witness_plans(&c);
            let wp = self.take_plan(wp, 2)?;
            let lp = self.take_plan(lp, 1)?;
            let hp = self.take_plan(Some(Plan::new(n, 0, 255)), 1)?;
            let g = &self.gpu;
            let r = self.beside_g2(witness, || {
                autoreleasepool(|_| {
                    crate::cb::with_retry(&g.queue, |queue| {
                        let mut sub = Submit::new(queue, &g.seal);
                        self.encode_witness(&mut sub, sc, &c, wp.as_ref().map(|(p, s)| (p, s)));
                        let (hplan, hs) = hp.as_ref().expect("always planned");
                        let hpoints = Points {
                            scalars: &sc.hl_scalars,
                            scalar_off: 0,
                            idx: Words {
                                buf: &sc.general,
                                off: 0,
                            },
                            idx_add: 0,
                        };
                        encode_plan(
                            &g.msm,
                            &mut sub,
                            hplan,
                            hpoints,
                            &[Bases {
                                buf: &self.hl,
                                off: 0,
                            }],
                            hs,
                        );
                        if let Some((lplan, ls)) = &lp {
                            let lpoints = Points {
                                scalars: &sc.wit_std,
                                scalar_off: 0,
                                idx: Words {
                                    buf: &sc.general,
                                    off: 4 * c.general_public,
                                },
                                idx_add: 0,
                            };
                            let off = (n as u32).wrapping_sub(self.pk.n_public as u32 + 1);
                            encode_plan(
                                &g.msm,
                                &mut sub,
                                lplan,
                                lpoints,
                                &[Bases { buf: &self.hl, off }],
                                ls,
                            );
                        }
                        self.encode_l_ones(&mut sub, sc, &c);
                        sub.finish()
                    })
                })?;
                let (a_g1, b_g1) = self.witness_results(sc, &c, wp.as_ref().map(|(p, s)| (p, s)));
                let (hplan, hs) = hp.as_ref().expect("always planned");
                let h_g1 = projective(&combine(hplan, hs, 0));
                let mut l = combine_ones(&sc.ones_partials[2], c.ones - c.ones_public);
                if let Some((lplan, ls)) = &lp {
                    l.add_assign(&combine(lplan, ls, 0));
                }
                Ok((a_g1, b_g1, projective(&l), h_g1))
            });
            self.give_plan(wp);
            self.give_plan(lp);
            self.give_plan(hp);
            r
        })();
        if let Some(sc) = own {
            self.give(sc);
        }
        let ((a_g1, b_g1, l_g1, h_g1), b_g2) = r?;
        t.msm_us += start.elapsed().as_micros() as u64;
        Ok(MsmOutputsOf {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1,
        })
    }

    /// Stages 0 to 9 in one attempt, H and L as one MSM: `l_g1` carries their sum and
    /// `h_g1` is zero, which assembly only adds.
    fn h_and_msms(
        &self,
        witness: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
        self.check_witness(witness)?;
        let n = self.n();
        let start = Instant::now();
        let sc = self.take_scratch()?;
        let r = (|| {
            let c = self.pack_witness(&sc, witness, true, true);
            let (wp, _) = self.witness_plans(&c);
            let n_priv_gen = c.general - c.general_public;
            let wp = self.take_plan(wp, 2)?;
            let hp = self.take_plan(Some(Plan::new(n, n_priv_gen, 255)), 1)?;
            t.gather_us += start.elapsed().as_micros() as u64;
            let start = Instant::now();
            let g = &self.gpu;
            let r = self.beside_g2(witness, || {
                autoreleasepool(|_| {
                    crate::cb::with_retry(&g.queue, |queue| {
                        let mut sub = Submit::new(queue, &g.seal);
                        self.stages.encode(
                            &g.stages,
                            &mut sub,
                            &sc.wit_mont,
                            &sc.vectors,
                            (&sc.hl_scalars, 0),
                        );
                        self.encode_witness(&mut sub, &sc, &c, wp.as_ref().map(|(p, s)| (p, s)));
                        let (hplan, hs) = hp.as_ref().expect("always planned");
                        let points = Points {
                            scalars: &sc.hl_scalars,
                            scalar_off: 0,
                            idx: Words {
                                buf: &sc.general,
                                off: 4 * c.general_public,
                            },
                            idx_add: (n as u32).wrapping_sub(self.pk.n_public as u32 + 1),
                        };
                        encode_plan(
                            &g.msm,
                            &mut sub,
                            hplan,
                            points,
                            &[Bases {
                                buf: &self.hl,
                                off: 0,
                            }],
                            hs,
                        );
                        self.encode_l_ones(&mut sub, &sc, &c);
                        sub.finish()
                    })
                })?;
                let (a_g1, b_g1) = self.witness_results(&sc, &c, wp.as_ref().map(|(p, s)| (p, s)));
                let (hplan, hs) = hp.as_ref().expect("always planned");
                let mut hl = combine(hplan, hs, 0);
                hl.add_assign(&combine_ones(&sc.ones_partials[2], c.ones - c.ones_public));
                Ok((a_g1, b_g1, projective(&hl)))
            });
            self.give_plan(wp);
            self.give_plan(hp);
            t.msm_us += start.elapsed().as_micros() as u64;
            r
        })();
        self.give(sc);
        let ((a_g1, b_g1, l_g1), b_g2) = r?;
        Ok(MsmOutputsOf {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1: G1Projective::zero(),
        })
    }

    fn h_to_host(&self, h: &HPolyOf<Bls12_381>) -> Option<Vec<Fr>> {
        match h {
            HPolyOf::Host(v) => Some(v.clone()),
            HPolyOf::Device { .. } => h.device_handle::<HHandle>(NAME)?.to_host(),
        }
    }
}
