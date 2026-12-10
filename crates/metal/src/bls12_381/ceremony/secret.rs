//! The key scale for a contribution's secret scalars: `P_i *= first * inc^i` with `first`
//! and `inc` the toxic waste, over the kernels of `shaders/bls12_381/ceremony_secret.metal`.
//!
//! [`super::BlsMetalCeremony::apply_key`]'s kernel follows its scalar: it skips zero
//! digits, indexes its table by the digit and adds with formulas that branch on the
//! identity and on equal inputs. This one is the CPU's constant-time ladder
//! (`snarkrs_msm::bls12_381::batch::secret`) a thread: the same split, every digit odd
//! and nonzero, the table read by a masked scan, the complete projective formulas, so a
//! thread's instructions, loads and stores are a function of its position alone. On the
//! host the powers are raw-layer products, the split is fixed-length arithmetic and the
//! way back to affine one fixed-chain inversion a chunk
//! (`snarkrs_msm::bls12_381::accel::secret`); the scalars, their split and the device's
//! projective results are zeroed once read.
//!
//! The library is its own, compiled the first time a secret key reaches the device: the
//! public commands never pay for it. Submissions are cut and sealed as the public
//! products are, so a killed command buffer is re-run whole. A slab's readback is held to
//! reduced coordinates and to the curve, and three of its points to the CPU's ladder; a
//! slab that fails is run once more, then reported.
//!
//! What a call sends is a function of the point count and the group: [`SecretDispatch`].

use ark_ec::short_weierstrass::Affine;
use snarkrs_field::bls12_381::raw::RawFr;
use snarkrs_gpu_layout::bls12_381::emit::complete;
use snarkrs_gpu_layout::Reduced;
use snarkrs_msm::bls12_381::accel::scale_secret;
use snarkrs_msm::bls12_381::accel::secret as host;

use super::*;

/// The secret key scale's kernels. Need the emitted field, both curves and both groups'
/// complete formulas in front.
pub const SECRET_MSL: &str = include_str!("../../shaders/bls12_381/ceremony_secret.metal");

/// Points per task of [`cpu`], the batch its ladders share an inversion across.
const CPU_TASK: usize = 1024;

/// Attempts a slab gets when its readback fails the checks.
const ATTEMPTS: usize = 2;

/// Mirrors `BlsSecParams` in ceremony_secret.metal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SecParams {
    n: u32,
    first: u32,
    pad: [u32; 2],
}
const _: () = assert!(core::mem::size_of::<SecParams>() == 16);

/// Mirrors `BlsSecConsts` in ceremony_secret.metal: [`CerConsts`] and the factor of
/// `psi^2` on `x`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct SecConsts {
    beta: PackedFq,
    cx: PackedFq,
    cy: PackedFq2,
    psi2: PackedFq,
}
const _: () = assert!(core::mem::size_of::<SecConsts>() == 240);

// SAFETY: five packed field elements, all `u32` words, no padding (asserted above), and
// every bit pattern is a value.
unsafe impl crate::layout::Packed for SecConsts {}

impl SecConsts {
    fn new() -> Self {
        let c = CerConsts::new();
        // psi(1, 1) = (cx u, cy), so psi^2 (x, y) = (N(cx u) x, N(cy) y) = (cx^2 x, -y).
        let one = [RawFq2::ONE, RawFq2::ONE];
        let [x, y] =
            snarkrs_field::bls12_381::point::psi(snarkrs_field::bls12_381::point::psi(one));
        assert!(
            x.c1.is_zero() && y == RawFq2::ONE.neg(),
            "psi^2 is not (c x, -y)"
        );
        SecConsts {
            beta: c.beta,
            cx: c.cx,
            cy: c.cy,
            psi2: PackedFq::from_raw(&x.c0),
        }
    }
}

/// One group's side of the secret kernels.
pub(crate) trait SecGroup: CerGroup {
    /// A coordinate as the kernels write it.
    type Co: Copy + Default + Send + Sync + Reduced;
    fn co(c: &Self::Co) -> Self::F;
    /// [`CerGroup::CPU_SHARE`] for the constant-time ladders on both sides, permille.
    const SECRET_CPU_SHARE: usize;
    const SECRET_SHARE_VAR: &'static str;
}

impl SecGroup for g1::Config {
    type Co = PackedFq;
    fn co(c: &PackedFq) -> RawFq {
        c.to_raw()
    }
    const SECRET_CPU_SHARE: usize = 200;
    const SECRET_SHARE_VAR: &'static str = "G16_BLS_METAL_SECRET_CPU_SHARE_G1";
}

impl SecGroup for g2::Config {
    type Co = PackedFq2;
    fn co(c: &PackedFq2) -> RawFq2 {
        c.to_raw()
    }
    const SECRET_CPU_SHARE: usize = 350;
    const SECRET_SHARE_VAR: &'static str = "G16_BLS_METAL_SECRET_CPU_SHARE_G2";
}

/// The secret library as one translation unit.
pub fn source(o: &Options) -> String {
    let mut s = emit::field(Dialect::Msl, o);
    for g in [EmitGroup::G1, EmitGroup::G2] {
        s.push_str(&emit::curve(Dialect::Msl, o, g));
        s.push_str(&complete::emit(Dialect::Msl, g));
    }
    format!("{s}\n{SECRET_MSL}\n{}\n", crate::kernels::SEAL_MSL)
}

/// The secret library's pipelines, its seal and the endomorphisms' constants.
pub(super) struct SecretKernels {
    seal: Seal,
    mul: [ComputePipelineState; 2],
    /// [`SecConsts`].
    consts: Buffer,
}

/// What a secret key scale sent to the device: a function of the point count, the group
/// and the engine's knobs, never of a scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecretDispatch {
    /// Points the CPU's constant-time ladders took.
    pub cpu_points: u64,
    /// Points the device took, a thread each.
    pub threads: u64,
    /// Submissions: slabs, each one attempt unless a readback failed.
    pub slabs: u64,
    pub dispatches: u64,
    /// Bytes of the three buffers a slab binds, summed over the slabs.
    pub point_bytes: u64,
    pub scalar_bytes: u64,
    pub out_bytes: u64,
    /// Slabs run again after a failed readback: a device fault, not a scalar.
    pub retried: u64,
}

impl SecretDispatch {
    fn add(&mut self, o: &Self) {
        self.cpu_points += o.cpu_points;
        self.threads += o.threads;
        self.slabs += o.slabs;
        self.dispatches += o.dispatches;
        self.point_bytes += o.point_bytes;
        self.scalar_bytes += o.scalar_bytes;
        self.out_bytes += o.out_bytes;
        self.retried += o.retried;
    }
}

/// [`SecGroup::SECRET_CPU_SHARE`], or its environment override, permille.
fn cpu_share<G: SecGroup>() -> usize {
    env_usize(G::SECRET_SHARE_VAR, G::SECRET_CPU_SHARE).min(1000)
}

/// The CPU's constant-time ladders over `points` for scalars the caller has, a batch a
/// task: the readback's sample.
fn cpu<G: SecGroup>(points: &mut [Affine<G>], scalars: &[RawFr]) {
    points
        .par_chunks_mut(CPU_TASK)
        .zip(scalars.par_chunks(CPU_TASK))
        .for_each(|(p, k)| {
            let mut ks: Vec<Fr> = k.iter().map(|x| x.to_fr()).collect();
            G::with_state(|st| batch::scale_secret_in::<G>(st, p, &ks));
            ks.fill(Fr::from(0u64));
        });
}

impl BlsMetalCeremony {
    /// The secret library, compiled once; an error from a failed compile, every time.
    fn secret_kernels(&self) -> Result<&SecretKernels, ProveError> {
        self.secret
            .get_or_init(|| {
                let device = &self.device;
                let o = Options::from_env(Dialect::Msl);
                let library = mtl::library(device, &source(&o))
                    .map_err(|e| format!("MSL compile failed:\n{e}"))?;
                let pso = |name: &str| -> Result<ComputePipelineState, String> {
                    let f = mtl::function(&library, name).map_err(|e| format!("{name}: {e}"))?;
                    mtl::pipeline(device, &f).map_err(|e| format!("pipeline {name}: {e}"))
                };
                Ok(SecretKernels {
                    seal: Seal::new(device, &library).map_err(|e| e.to_string())?,
                    mul: [pso("bls_sec_mul_g1")?, pso("bls_sec_mul_g2")?],
                    consts: crate::enc::buffer(device, &[SecConsts::new()])
                        .map_err(|e| e.to_string())?,
                })
            })
            .as_ref()
            .map_err(|e| bad(e.clone()))
    }

    /// `P_i *= first * inc^i` in place, affine, `first` and `inc` a contribution's secret
    /// scalars. Every point must be in the prime-order subgroup.
    pub(crate) fn apply_secret_key<G: SecGroup>(
        &self,
        points: &mut [Affine<G>],
        first: Fr,
        inc: Fr,
    ) -> Result<SecretDispatch, ProveError> {
        let mut work = SecretDispatch::default();
        if points.len() < self.min_points {
            scale_secret(points, first, inc);
            work.cpu_points = points.len() as u64;
            return Ok(work);
        }
        for (s, slab) in points.chunks_mut(SLAB).enumerate() {
            let mut scalars = host::powers(first, inc, s * SLAB, slab.len());
            let cut = slab.len() * cpu_share::<G>() / 1000;
            let (head, tail) = slab.split_at_mut(cut);
            let ks_tail = &scalars[cut..];
            // The CPU's share is the CPU engine's own secret path from the slab's first
            // power on.
            let start = scalars[0].to_fr();
            let (_, got) = rayon::join(
                || scale_secret(head, start, inc),
                || self.host.install(|| self.secret_slab::<G>(tail, ks_tail)),
            );
            scalars.fill(RawFr::ZERO);
            let (affine, sent) = got?;
            tail.copy_from_slice(&affine);
            work.cpu_points += cut as u64;
            work.add(&sent);
        }
        Ok(work)
    }

    /// `scalars[i] * points[i]` for every `i` on the device, affine, checked.
    fn secret_slab<G: SecGroup>(
        &self,
        points: &[Affine<G>],
        scalars: &[RawFr],
    ) -> Result<(Vec<Affine<G>>, SecretDispatch), ProveError> {
        let n = points.len();
        let mut work = SecretDispatch::default();
        if n == 0 {
            return Ok((Vec::new(), work));
        }
        let k = self.secret_kernels()?;
        let pts = self.packed(points, G::pack_affine)?;
        let ks = self.packed(scalars, host::split_words::<G>)?;
        let out = crate::alloc::shared(
            &self.device,
            crate::alloc::bytes(&[n, core::mem::size_of::<[G::Co; 3]>()])?,
        )?;
        let per = (env_usize("G16_BLS_CER_BUDGET", BUDGET) / G::WEIGHT).max(1);
        work.threads = n as u64;
        work.slabs = 1;
        work.dispatches = n.div_ceil(per) as u64;
        work.point_bytes = pts.length() as u64;
        work.scalar_bytes = ks.length() as u64;
        work.out_bytes = out.length() as u64;
        let mut last = None;
        for attempt in 0..ATTEMPTS {
            let r = self
                .secret_submit::<G>(k, &pts, &ks, &out, n, per)
                .and_then(|()| self.secret_read::<G>(&out, points, scalars));
            match r {
                Ok(affine) => {
                    work.retried = attempt as u64;
                    last = Some(Ok(affine));
                    break;
                }
                Err(e) => last = Some(Err(e)),
            }
        }
        // The split is the key, and a result's representative followed it.
        crate::alloc::scrub(&ks);
        crate::alloc::scrub(&out);
        last.expect("at least one attempt").map(|a| (a, work))
    }

    /// One sealed submission of the slab, re-run whole when a command buffer is killed.
    fn secret_submit<G: SecGroup>(
        &self,
        k: &SecretKernels,
        pts: &Buffer,
        ks: &Buffer,
        out: &Buffer,
        n: usize,
        per: usize,
    ) -> Result<(), ProveError> {
        autoreleasepool(|_| {
            crate::cb::with_retry(&self.queue, |queue| {
                let mut sub = Submit::new(queue, &k.seal);
                let mut first = 0;
                while first < n {
                    let len = per.min(n - first);
                    let enc = sub.enc("bls ceremony secret products");
                    enc.setComputePipelineState(&k.mul[G::INDEX]);
                    mtl::set_buffer(&enc, 0, pts, 0);
                    mtl::set_buffer(&enc, 1, ks, 0);
                    mtl::set_buffer(&enc, 2, out, 0);
                    let p = SecParams {
                        n: len as u32,
                        first: first as u32,
                        pad: [0; 2],
                    };
                    set_params(&enc, 3, &p);
                    mtl::set_buffer(&enc, 4, &k.consts, 0);
                    crate::enc::dispatch_1d(&enc, &k.mul[G::INDEX], len, 64);
                    sub.cut();
                    first += len;
                }
                sub.finish()
            })
        })
    }

    /// The slab's results as affines: every coordinate a reduced residue, every point on
    /// the curve, and the first, middle and last the CPU ladder's.
    fn secret_read<G: SecGroup>(
        &self,
        out: &Buffer,
        points: &[Affine<G>],
        scalars: &[RawFr],
    ) -> Result<Vec<Affine<G>>, ProveError> {
        let n = points.len();
        // SAFETY: `n` points written by the completed submission, three coordinates each.
        let got =
            unsafe { core::slice::from_raw_parts(out.contents().as_ptr() as *const [G::Co; 3], n) };
        if !got.par_iter().all(|p| p.iter().all(Reduced::reduced)) {
            return Err(wrong("a coordinate is not a reduced residue"));
        }
        let mut raw: Vec<[G::F; 3]> = got.par_iter().map(|p| p.map(|c| G::co(&c))).collect();
        let affine = host::normalize::<G>(&raw);
        raw.fill([G::F::ZERO; 3]);
        if !affine.par_iter().all(|a| a.infinity || a.is_on_curve()) {
            return Err(wrong("a point is off the curve"));
        }
        let mut at = vec![0, n / 2, n - 1];
        at.dedup();
        let mut want: Vec<Affine<G>> = at.iter().map(|&i| points[i]).collect();
        let pick: Vec<RawFr> = at.iter().map(|&i| scalars[i]).collect();
        cpu::<G>(&mut want, &pick);
        if at.iter().zip(&want).any(|(&i, w)| affine[i] != *w) {
            return Err(wrong("a product is not the CPU ladder's"));
        }
        Ok(affine)
    }
}

/// A readback that failed its checks.
fn wrong(what: &str) -> ProveError {
    ProveError::Device {
        backend: NAME,
        reason: format!("secret key scale readback: {what}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::short_weierstrass::Projective;
    use ark_ec::{CurveGroup, PrimeGroup};
    use snarkrs_field::bls12_381::point::GLV_LAMBDA;

    /// |z|, the base of G2's split.
    const Z: u64 = 0xd201_0000_0001_0000;

    fn engine() -> Option<BlsMetalCeremony> {
        let Some(device) = mtl::system_default() else {
            eprintln!("skipping: no Metal device");
            return None;
        };
        Some(BlsMetalCeremony::with_device(device).unwrap())
    }

    fn rand(x: &mut u64) -> Fr {
        let mut next = || {
            *x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *x
        };
        Fr::from(next()) * Fr::from(next()) * Fr::from(next()) * Fr::from(next()) + Fr::from(next())
    }

    /// The scalar families of the CPU ladder's own test: small, near `r`, random, every
    /// digit the largest, and the values around the splits' edges, zero among them.
    fn families(n: usize) -> Vec<(&'static str, Vec<Fr>)> {
        let l = Fr::from(GLV_LAMBDA);
        let z = Fr::from(Z);
        let mut x = 99u64;
        let top = Fr::from(u128::MAX >> 2) + Fr::from(u128::MAX >> 2) * l;
        let top_z = (0..4).fold(Fr::from(0u64), |a, _| a * z + Fr::from(u64::MAX >> 1));
        vec![
            ("small", (0..n).map(|i| Fr::from(1u64 << (i % 7))).collect()),
            (
                "near r",
                (0..n)
                    .map(|i| -Fr::from(1u64) - Fr::from(i as u64))
                    .collect(),
            ),
            ("random", (0..n).map(|_| rand(&mut x)).collect()),
            (
                "dense",
                (0..n)
                    .map(|i| {
                        let t = if i % 2 == 0 { top } else { top_z };
                        t - Fr::from(16 * i as u64)
                    })
                    .collect(),
            ),
            (
                "edges",
                (0..n)
                    .map(|i| match i % 12 {
                        0 => l,
                        1 => l * l,
                        2 => l + Fr::one(),
                        3 => z,
                        4 => z * z * z,
                        5 => z * z - Fr::one(),
                        6 => Fr::from(2u64),
                        7 => -l,
                        8 => Fr::from(0u64),
                        9 => Fr::one(),
                        10 => -l - Fr::one(),
                        _ => Fr::from(u64::MAX),
                    })
                    .collect(),
            ),
        ]
    }

    fn points<P: SecGroup>(n: usize) -> Vec<Affine<P>>
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let g = Projective::<P>::generator();
        let mut v: Vec<_> = (0..n).map(|i| g * Fr::from(3 * i as u64 + 7)).collect();
        if n > 8 {
            v[5] = Projective::<P>::default();
            v[6] = v[7];
        }
        Projective::<P>::normalize_batch(&v)
    }

    /// The device's products for scalars the caller picks, a slab's worth of plumbing.
    fn device<P: SecGroup>(
        e: &BlsMetalCeremony,
        pts: &[Affine<P>],
        ks: &[Fr],
    ) -> (Vec<Affine<P>>, SecretDispatch) {
        let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
        e.secret_slab::<P>(pts, &raw).unwrap()
    }

    fn case<P: SecGroup>(e: &BlsMetalCeremony, n: usize)
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let pts = points::<P>(n);
        let mut sent = Vec::new();
        for (name, ks) in families(n) {
            let (got, work) = device::<P>(e, &pts, &ks);
            // The CPU's constant-time ladder, bit for bit, and ark's double-and-add.
            let mut cpu_got = pts.clone();
            cpu::<P>(
                &mut cpu_got,
                &ks.iter().map(RawFr::from_fr).collect::<Vec<_>>(),
            );
            assert_eq!(got, cpu_got, "{name} n {n}");
            for (i, ((g, p), k)) in got.iter().zip(&pts).zip(&ks).enumerate() {
                let want =
                    ark_ec::scalar_mul::sw_double_and_add_affine(p, k.into_bigint()).into_affine();
                assert_eq!(*g, want, "{name} n {n} i {i}");
            }
            assert_eq!(work.retried, 0, "{name} n {n}");
            sent.push((name, work));
        }
        // The same submission whatever the scalars.
        for (name, w) in &sent {
            assert_eq!(*w, sent[0].1, "{name} against {} n {n}", sent[0].0);
        }
        let w = sent[0].1;
        let per = BUDGET / P::WEIGHT;
        assert_eq!(w.threads, n as u64);
        assert_eq!(w.dispatches, n.div_ceil(per) as u64);
        assert_eq!(w.scalar_bytes, 32 * n as u64);
        assert_eq!(w.out_bytes, (3 * core::mem::size_of::<P::Co>() * n) as u64);
        assert_eq!(w.point_bytes, (core::mem::size_of::<P::Aff>() * n) as u64);
    }

    #[test]
    fn secret_products_are_the_cpu_ladders_g1() {
        let Some(e) = engine() else { return };
        for n in [1, 2, 65, 3000, BUDGET + 77] {
            case::<g1::Config>(&e, n);
        }
    }

    #[test]
    fn secret_products_are_the_cpu_ladders_g2() {
        let Some(e) = engine() else { return };
        for n in [1, 3, 700, BUDGET / 2 + 5] {
            case::<g2::Config>(&e, n);
        }
    }

    /// The whole seam, CPU share and slabs included, against the CPU engine's secret path,
    /// and the same dispatch for two unlike keys.
    #[test]
    fn apply_secret_key_matches_the_cpu() {
        let Some(e) = engine() else { return };
        let keys = [
            (Fr::from(5u64), Fr::from(1234567u64).inverse().unwrap()),
            (-Fr::from(1u64), Fr::from(GLV_LAMBDA)),
            (Fr::from(1u64), Fr::from(1u64)),
        ];
        let mut sent = Vec::new();
        for (first, inc) in keys {
            let mut a = points::<g1::Config>(5000);
            let mut b = a.clone();
            let w1 = e.apply_secret_key(&mut a, first, inc).unwrap();
            scale_secret(&mut b, first, inc);
            assert_eq!(a, b);
            let mut a = points::<g2::Config>(600);
            let mut b = a.clone();
            let w2 = e.apply_secret_key(&mut a, first, inc).unwrap();
            scale_secret(&mut b, first, inc);
            assert_eq!(a, b);
            sent.push((w1, w2));
        }
        assert!(sent.iter().all(|w| *w == sent[0]));
        assert_eq!(sent[0].0.cpu_points + sent[0].0.threads, 5000);
        // Under the crossover the CPU's ladders take it all.
        let mut a = points::<g1::Config>(100);
        let mut b = a.clone();
        let w = e.apply_secret_key(&mut a, keys[0].0, keys[0].1).unwrap();
        scale_secret(&mut b, keys[0].0, keys[0].1);
        assert_eq!(a, b);
        assert_eq!((w.cpu_points, w.threads), (100, 0));
    }

    /// The device's wall time over scalar families at one size, `G16_BLS_CER_BENCH_LOG`
    /// (G2 a quarter), three rounds interleaved, beside the variable-time kernel and the
    /// CPU's constant-time ladders. Timing only.
    #[test]
    #[ignore]
    fn secret_throughput() {
        let Some(e) = engine() else { return };
        let log = env_usize("G16_BLS_CER_BENCH_LOG", 17);
        fn run<P: SecGroup>(e: &BlsMetalCeremony, n: usize)
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let pts = points::<P>(n);
            let fams = families(n);
            // Compile and page in.
            let _ = device::<P>(e, &pts[..n.min(4096)], &fams[0].1[..n.min(4096)]);
            let _ = e.mul::<P>(&pts[..n.min(4096)], &fams[0].1[..n.min(4096)]);
            for round in 0..3 {
                let mut line = format!(
                    "{} n {n} round {round}:",
                    core::any::type_name::<P>()
                        .rsplit("::")
                        .nth(1)
                        .unwrap_or("")
                );
                for (name, ks) in &fams {
                    let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
                    let t = std::time::Instant::now();
                    e.secret_slab::<P>(&pts, &raw).unwrap();
                    let secret = t.elapsed().as_secs_f64();
                    let t = std::time::Instant::now();
                    to_affine::<P>(&e.mul::<P>(&pts, ks).unwrap());
                    let variable = t.elapsed().as_secs_f64();
                    line.push_str(&format!(
                        " {name} {:.0} k/s (variable {:.0})",
                        n as f64 / secret / 1e3,
                        n as f64 / variable / 1e3
                    ));
                }
                let raw: Vec<RawFr> = fams[2].1.iter().map(RawFr::from_fr).collect();
                let mut c = pts.clone();
                let t = std::time::Instant::now();
                cpu::<P>(&mut c, &raw);
                line.push_str(&format!(
                    "; cpu ladders {:.0} k/s",
                    n as f64 / t.elapsed().as_secs_f64() / 1e3
                ));
                eprintln!("{line}");
            }
        }
        run::<g1::Config>(&e, 1 << log);
        run::<g2::Config>(&e, 1 << (log - 2));
    }
}
