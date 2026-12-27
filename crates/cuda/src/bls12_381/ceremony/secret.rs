//! The key scale for a contribution's secret scalars: `P_i *= first * inc^i` with `first`
//! and `inc` the toxic waste, over the kernels of `kernels/bls12_381/secret.cu`. The Metal
//! backend's `ceremony::secret`, on CUDA.
//!
//! `super::BlsCudaCeremony::apply_key`'s kernel indexes a 16-entry table by the scalar's
//! window and adds with formulas that branch on the identity and on equal inputs. This one
//! is the CPU's constant-time ladder (`snarkrs_msm::bls12_381::batch::secret`) a thread:
//! the same split, every digit odd and nonzero, the table read by a masked scan, the
//! complete projective formulas, so a thread's instructions, loads and stores are a
//! function of its position alone. On the host the powers are raw-layer products, the
//! split is fixed-length arithmetic and the way back to affine one fixed-chain inversion a
//! chunk (`snarkrs_msm::bls12_381::accel::secret`); the scalars are in locked memory, the
//! split and the projective results in the driver's ([`Pinned`]), and these and the device's
//! copies are zeroed once read. The driver is called on a thread of its own, whose stack is
//! locked and zeroed too.
//!
//! The unit is its own ([`super::super::source_secret`]), compiled the first time a secret
//! key reaches the device. A slab's readback is held to reduced coordinates, to the curve
//! and to no identity product of a point and a nonzero scalar; a slab that fails is a device
//! fault, run once more by the attempt loop. One point in 1024 at random is held to the
//! CPU's ladder, and a wrong product there is reported at once.
//!
//! What a call sends is a function of the point count and the group: [`SecretDispatch`].

use snarkrs_field::bls12_381::point::{psi, BlsCurve};
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2, RawFr};
use snarkrs_field::secmem::{self, Buf, Locked};
use snarkrs_field::AffineRepr;
use snarkrs_gpu_layout::bls12_381::{PackedFq, PackedFq2};
use snarkrs_gpu_layout::{Packed, Reduced};
use snarkrs_msm::bls12_381::accel::secret as host;
use snarkrs_msm::bls12_381::accel::{scale_secret, BlsAccelGroup};
use snarkrs_msm::bls12_381::batch;
use snarkrs_msm::check::Refused;

use cudarc::driver::PinnedHostSlice;

use super::*;

/// Points per task of [`cpu`], the batch its ladders share an inversion across.
const CPU_TASK: usize = 1024;

/// Mirrors `BlsSecConsts` in secret.cu: G1's GLV `beta`; `psi`'s `cx` (of `cx u`) and `cy`
/// on G2, and the factor of `psi^2` on `x`.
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
unsafe impl Packed for SecConsts {}

impl SecConsts {
    fn new() -> Self {
        // psi(u, 1) = (conj(u) cx u, cy) = (cx, cy), and psi(1, 1) = (cx u, cy), so
        // psi^2 (x, y) = (N(cx u) x, N(cy) y) = (cx^2 x, -y).
        let u = RawFq2 {
            c0: RawFq::ZERO,
            c1: RawFq::ONE,
        };
        let [x, y] = psi([u, RawFq2::ONE]);
        let [x2, y2] = psi(psi([RawFq2::ONE, RawFq2::ONE]));
        assert!(
            x.c1.is_zero() && x2.c1.is_zero() && y2 == RawFq2::ONE.neg(),
            "psi is not (conj(x) cx u, conj(y) cy)"
        );
        SecConsts {
            beta: PackedFq::from_raw(&g1::Config::glv_beta()),
            cx: PackedFq::from_raw(&x.c0),
            cy: PackedFq2::from_raw(&y),
            psi2: PackedFq::from_raw(&x2.c0),
        }
    }
}

/// A projective point as the kernels write it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Proj<T>([T; 3]);

// SAFETY: three packed field elements of one type, all `u32` words, no padding, and every
// bit pattern is a value.
unsafe impl Packed for Proj<PackedFq> {}
// SAFETY: as above.
unsafe impl Packed for Proj<PackedFq2> {}

/// One group's side of the secret kernels.
pub(super) trait SecGroup: CeremonyGroup + BlsAccelGroup {
    /// A coordinate as the kernels write it.
    type Co: Copy + Default + Send + Sync + Reduced;
    fn co(c: &Self::Co) -> <Self as BlsCurve>::F;
    fn kernel(fns: &SecretFns) -> Option<&CudaFunction>;
    /// `words` as whole points, `None` when they are not.
    fn from_words(words: &[u32]) -> Option<&[Proj<Self::Co>]>;
}

impl SecGroup for g1::Config {
    type Co = PackedFq;
    fn co(c: &PackedFq) -> RawFq {
        c.to_raw()
    }
    fn kernel(fns: &SecretFns) -> Option<&CudaFunction> {
        Some(&fns.g1)
    }
    fn from_words(words: &[u32]) -> Option<&[Proj<PackedFq>]> {
        as_points(words)
    }
}

impl SecGroup for g2::Config {
    type Co = PackedFq2;
    fn co(c: &PackedFq2) -> RawFq2 {
        c.to_raw()
    }
    fn kernel(fns: &SecretFns) -> Option<&CudaFunction> {
        fns.g2.as_ref()
    }
    fn from_words(words: &[u32]) -> Option<&[Proj<PackedFq2>]> {
        as_points(words)
    }
}

fn as_points<T: Copy>(words: &[u32]) -> Option<&[Proj<T>]>
where
    Proj<T>: Packed,
{
    let per = core::mem::size_of::<Proj<T>>() / 4;
    let whole = words.len().is_multiple_of(per);
    // SAFETY: `Packed` promises nothing but `u32`s, every bit pattern a value, so a whole
    // number of points' words are that many points.
    whole.then(|| unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), words.len() / per) })
}

/// The secret unit's kernels; G2's only when the unit has G2.
pub(crate) struct SecretFns {
    _module: Arc<CudaModule>,
    g1: CudaFunction,
    g2: Option<CudaFunction>,
}

impl SecretFns {
    pub(crate) fn new(module: Arc<CudaModule>, g2: bool) -> Result<Self, ProveError> {
        let f = |name: &str| {
            module
                .load_function(name)
                .map_err(|e| drv(&format!("load {name}"), e))
        };
        Ok(Self {
            g1: f("bls_sec_mul_g1")?,
            g2: g2.then(|| f("bls_sec_mul_g2")).transpose()?,
            _module: module,
        })
    }
}

/// What a secret key scale sent to the device: a function of the point count, the group
/// and the engine's knobs, never of a scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SecretDispatch {
    /// Points the CPU's constant-time ladders took: all of an input under the crossover.
    pub cpu_points: u64,
    /// Points the device took, a thread each.
    pub threads: u64,
    /// Launches, one a slab.
    pub launches: u64,
    /// Blocks of the launches' grids, summed.
    pub blocks: u64,
    /// Words of the three buffers a slab binds, summed over the slabs.
    pub point_words: u64,
    pub scalar_words: u64,
    pub out_words: u64,
}

/// Stack of the thread the driver is called on. Its frames are not ours to measure, and the
/// first call compiles the unit, so it gets what a main thread has.
const DRIVER_STACK: usize = 8 << 20;

/// What a call keeps locked past the CPU ladders' own: the driver's stack, the scalars of
/// the 2^18 points and a little a contribution hands over at a time, and the readback's
/// projective points a thread. The split and the readback are the driver's page-locked
/// memory, which no limit of the process counts.
pub(super) const LOCKED_BYTES: usize = DRIVER_STACK + (24 << 20);

/// The fewest words an upload of the split takes. A smaller one the driver may put into its
/// command stream, a copy nobody here can zero.
const SPLIT_WORDS: usize = 1 << 18;

/// The host's side of a slab's transfers, in memory the driver page-locks: from ordinary
/// memory it would copy the split through a buffer of its own, which stays as it was.
/// Zeroed after every slab and when it drops.
pub(super) struct Pinned {
    split: PinnedHostSlice<u32>,
    out: PinnedHostSlice<u32>,
}

impl Pinned {
    fn new(s: &Arc<CudaStream>, split: usize, out: usize) -> Result<Self, ProveError> {
        let alloc = |words: usize| {
            // SAFETY: the memory is unset and any byte pattern is a `u32`; the split is
            // written whole before it is read, and the readback before its points are.
            unsafe { s.context().alloc_pinned_with_flags::<u32>(words, 0) }
                .map_err(|e| drv("allocate the secret key scale's host buffers", e))
        };
        let mut p = Pinned {
            split: alloc(split)?,
            out: alloc(out)?,
        };
        p.wipe();
        Ok(p)
    }

    fn wipe(&mut self) {
        for b in [&mut self.split, &mut self.out] {
            // The slice comes back once the copies that use it are done; without it there
            // is a context that failed, and memory only the driver can reach.
            if let Ok(words) = b.as_mut_slice() {
                for w in words {
                    // SAFETY: an exclusive, aligned `&mut u32`.
                    unsafe { core::ptr::write_volatile(w, 0) };
                }
            }
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// The CPU's constant-time ladders over `points` for scalars the caller has, a batch a
/// task: the readback's sample.
fn cpu<P: SecGroup>(points: &mut [Affine<P>], scalars: &[RawFr]) {
    points
        .par_chunks_mut(CPU_TASK)
        .zip(scalars.par_chunks(CPU_TASK))
        .for_each(|(p, k)| {
            let ks = Locked::from_fn(k.len(), |i| k[i].to_fr());
            P::with_state(|st| batch::scale_secret_in::<P>(st, p, &ks));
        });
}

/// `f` on a thread the driver can be called from.
fn driver(f: impl FnOnce() -> Result<(), ProveError> + Send) -> Result<(), ProveError> {
    secmem::on_thread(DRIVER_STACK, || f().map_err(Box::new))
        .map_err(|e| super::super::bad(format!("a thread for the driver: {e}")))?
        .map_err(|e| *e)
}

impl BlsCudaCeremony {
    /// `P_i *= first * inc^i` in place, affine, `first` and `inc` a contribution's secret
    /// scalars. Every point must be in the prime-order subgroup.
    pub(super) fn apply_secret_key<P: SecGroup>(
        &self,
        op: &'static str,
        points: &mut [Affine<P>],
        first: Fr,
        inc: Fr,
    ) -> Result<SecretDispatch, AccelError> {
        let mut work = SecretDispatch::default();
        if points.len() < self.min_points {
            scale_secret(points, first, inc);
            work.cpu_points = points.len() as u64;
            return Ok(work);
        }
        // The first call compiles them.
        driver(|| self.gpu.secret_fns().map(|_| ())).map_err(|e| accel(op, e))?;
        let fns = self.gpu.secret_fns().map_err(|e| accel(op, e))?;
        let Some(kernel) = P::kernel(fns) else {
            return Err(unimplemented_g2());
        };
        let t = Instant::now();
        let consts = SecConsts::new();
        for (s, slab) in points.chunks_mut(SLAB).enumerate() {
            let scalars = host::powers(first, inc, s * SLAB, slab.len());
            let input = <P as CeremonyGroup>::pack(slab);
            let got = self
                .on_device(|| {
                    match self.secret_slab::<P>(kernel, &consts, &input, slab, &scalars) {
                        Err(Refused::Broken(e)) => Err(e),
                        // Not an error to `on_device`, which would run it again.
                        Err(Refused::Wrong(e)) => Ok(Err(e)),
                        Ok(got) => Ok(Ok(got)),
                    }
                })
                .and_then(|got| got)
                .map_err(|e| accel(op, e));
            drop(scalars);
            let n = slab.len();
            slab.copy_from_slice(&got?);
            work.threads += n as u64;
            work.launches += 1;
            work.blocks += u64::from((n as u32).div_ceil(FFT_THREADS).max(1));
            work.point_words += input.len() as u64;
            work.scalar_words += 8 * n as u64;
            work.out_words += (n * core::mem::size_of::<Proj<P::Co>>() / 4) as u64;
        }
        let tl = &self.tally;
        tl.mul_calls.fetch_add(1, Ordering::Relaxed);
        tl.mul_points
            .fetch_add(points.len() as u64, Ordering::Relaxed);
        tl.mul_us
            .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        Ok(work)
    }

    /// One slab on the device: `scalars[i] * points[i]`, affine, checked. The split and the
    /// results are zeroed on both sides whether or not the readback holds.
    fn secret_slab<P: SecGroup>(
        &self,
        kernel: &CudaFunction,
        consts: &SecConsts,
        input: &[u32],
        points: &[Affine<P>],
        scalars: &[RawFr],
    ) -> Result<Vec<Affine<P>>, Refused<ProveError>> {
        let n = points.len();
        let split = (8 * n).max(SPLIT_WORDS);
        let out = n * (core::mem::size_of::<Proj<P::Co>>() / 4);
        let kept = self.pinned.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut pinned = match kept {
            Some(p) if p.split.len() == split && p.out.len() == out => p,
            other => {
                let mut made = None;
                driver(|| {
                    drop(other);
                    made = Some(Pinned::new(self.stream(), split, out)?);
                    Ok(())
                })
                .map_err(Refused::Broken)?;
                made.expect("the driver's thread made them")
            }
        };
        let got = (|| {
            let words = (pinned.split.as_mut_slice())
                .map_err(|e| Refused::Broken(drv("map the split", e)))?;
            words
                .par_chunks_exact_mut(8)
                .zip(scalars.par_iter())
                .for_each(|(w, k)| w.copy_from_slice(&host::split_words::<P>(k)));
            driver(|| self.secret_run(kernel, consts, input, &mut pinned, n))
                .map_err(Refused::Broken)?;
            let words = (pinned.out.as_mut_slice())
                .map_err(|e| Refused::Broken(drv("map the secret products", e)))?;
            crate::fault::stored(words);
            read::<P>(words, points, scalars)
        })();
        pinned.wipe();
        *self.pinned.lock().unwrap_or_else(|e| e.into_inner()) = Some(pinned);
        got
    }

    /// The split up, the launch, the results down, and the device's copies of both zeroed,
    /// whether or not the launch and the download got that far.
    fn secret_run(
        &self,
        kernel: &CudaFunction,
        consts: &SecConsts,
        input: &[u32],
        pinned: &mut Pinned,
        n: usize,
    ) -> Result<(), ProveError> {
        let s = self.stream();
        let src = upload(s, input)?;
        let mut kb = s
            .clone_htod(&pinned.split)
            .map_err(|e| drv("upload the split", e))?;
        let mut dst: Option<CudaSlice<u32>> = None;
        // Every exit once the split is on the device goes through the wipe below.
        let ran = (|| {
            let cc = upload(s, as_words(core::slice::from_ref(consts)))?;
            let out = dst.insert(alloc(s, pinned.out.len())?);
            let (src_p, k_p, dst_p, cc_p, n32) = (
                dptr(s, &src),
                dptr(s, &kb),
                dptr(s, out),
                dptr(s, &cc),
                n as u32,
            );
            let cfg = LaunchConfig {
                grid_dim: (n32.div_ceil(FFT_THREADS).max(1), 1, 1),
                block_dim: (FFT_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut lb = s.launch_builder(kernel);
            lb.arg(&src_p).arg(&k_p).arg(&dst_p).arg(&cc_p).arg(&n32);
            // SAFETY: the five parameters match `bls_sec_mul_*` in order and type; `src`
            // holds `n` packed affines, `kb` at least `n` scalars of eight words, `dst` `n`
            // projective points, `cc` the 240 bytes of `BlsSecConsts`, and the kernel
            // guards its tail block.
            unsafe { lb.launch(cfg) }.map_err(|e| drv("launch bls_sec_mul", e))?;
            s.memcpy_dtoh(out, &mut pinned.out)
                .map_err(|e| drv("download the secret products", e))
        })();
        // The split is the key, and a result's representative followed it.
        let wiped = s
            .memset_zeros(&mut kb)
            .and_then(|()| dst.as_mut().map_or(Ok(()), |d| s.memset_zeros(d)))
            .and_then(|()| s.synchronize())
            .map_err(|e| drv("zero the secret key scale's buffers", e));
        ran.and(wiped)
    }
}

/// The slab's results as affines: every coordinate a reduced residue, every point on the
/// curve, none the identity but where its point is or its scalar is zero, and those of
/// [`snarkrs_msm::check::sample`] the CPU ladder's.
fn read<P: SecGroup>(
    words: &[u32],
    points: &[Affine<P>],
    scalars: &[RawFr],
) -> Result<Vec<Affine<P>>, Refused<ProveError>> {
    let wrong = |why| super::super::msm::wrong("secret key scale", why);
    let broken = |why| Err(Refused::Broken(wrong(why)));
    let n = points.len();
    let Some(packed) = P::from_words(words) else {
        return broken("length");
    };
    if !packed.par_iter().all(|p| p.0.iter().all(Reduced::reduced)) {
        return broken("a coordinate is not a reduced residue");
    }
    let mut affine = vec![Affine::<P>::identity(); n];
    packed
        .par_chunks(READ)
        .zip(affine.par_chunks_mut(READ))
        .for_each_init(Locked::new, |raw: &mut Locked<[P::F; 3]>, (p, out)| {
            raw.refill(p.iter().map(|p| p.0.map(|c| P::co(&c))));
            out.copy_from_slice(&host::normalize::<P>(raw));
        });
    if !affine.par_iter().all(|a| a.is_zero() || a.is_on_curve()) {
        return broken("a point is off the curve");
    }
    let lost = affine
        .iter()
        .zip(points)
        .zip(scalars)
        .fold(false, |l, ((a, p), k)| {
            l | crate::check::lost(a.is_zero(), p.is_zero(), &k.0)
        });
    if lost {
        return broken("a product of a point and a nonzero scalar is the identity");
    }
    let at = snarkrs_msm::check::sample(n);
    let mut want: Vec<Affine<P>> = at.iter().map(|&i| points[i]).collect();
    let pick = Locked::from_fn(at.len(), |i| scalars[at[i]]);
    cpu::<P>(&mut want, &pick);
    if at.iter().zip(&want).any(|(&i, w)| affine[i] != *w) {
        return Err(Refused::Wrong(wrong("a product is not the CPU ladder's")));
    }
    Ok(affine)
}

/// Points [`read`] takes back to affine under one inversion, [`host::normalize`]'s chunk.
const READ: usize = 1024;

#[cfg(test)]
mod tests {
    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    use super::*;
    use snarkrs_field::bls12_381::point::GLV_LAMBDA;
    use snarkrs_field::PrimeGroup;
    use snarkrs_msm::bls12_381::batch::BatchCurve;

    /// |z|, the base of G2's split.
    const Z: u64 = 0xd201_0000_0001_0000;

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

    /// `bsec_mul` on the host: the kernel's digits, table, signs and corrections as they
    /// are, over ark's group and the CPU's endomorphism.
    fn model<P: SecGroup>(p: &Affine<P>, k: &Fr) -> Affine<P>
    where
        Projective<P>: PrimeGroup<ScalarField = Fr>,
    {
        let mut w = host::split_words::<P>(&RawFr::from_fr(k));
        let (dims, top) = (P::DIMS, host::part_digits::<P>() as i32 - 1);
        let words = 8 / dims;
        let mut even = [0u32; 4];
        for h in 0..dims {
            even[h] = !w[words * h] & 1;
            w[words * h] |= 1;
        }
        let bits = |base: usize, off: u32| -> u32 {
            let (word, sh) = ((off >> 5) as usize, off & 31);
            let mut b = 0;
            if word < words {
                b = w[base + word] >> sh;
                if sh > 27 && word + 1 < words {
                    b |= w[base + word + 1] << (32 - sh);
                }
            }
            b & 31
        };
        let base: Projective<P> = (*p).into();
        let two = base + base;
        let mut tab = vec![base];
        for j in 1..8 {
            tab.push(tab[j - 1] + two);
        }
        let mut acc = Projective::<P>::default();
        for d in (-1..=top).rev() {
            if d >= 0 && d != top {
                for _ in 0..host::WINDOW {
                    acc = acc + acc;
                }
            }
            for (h, &e) in even.iter().enumerate().take(dims) {
                let (mut idx, mut neg, mut live) = (0u32, 1u32, e == 1);
                if d >= 0 {
                    live = true;
                    let v = bits(words * h, d as u32 * host::WINDOW) | 1;
                    neg = ((v >> 4) ^ 1) & 1;
                    let m = 0u32.wrapping_sub(neg);
                    idx = ((v.wrapping_sub(16) ^ m).wrapping_sub(m)) >> 1;
                    if d == top {
                        (idx, neg) = (0, 0);
                    }
                }
                let q = tab[idx as usize].into_affine();
                let mut q = if q.is_zero() {
                    q
                } else {
                    let mut xy = P::raw_xy(&q);
                    for _ in 0..h {
                        xy = P::endo(xy);
                    }
                    P::affine(Some(xy))
                };
                if (neg == 1) != P::PART_NEG[h] {
                    q = -q;
                }
                if live {
                    acc += q;
                }
            }
        }
        acc.into_affine()
    }

    #[test]
    fn the_kernels_algebra_is_the_scalar_multiple() {
        fn run<P: SecGroup>()
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let pts = points::<P>(60);
            for (name, ks) in families(60) {
                for (i, (p, k)) in pts.iter().zip(&ks).enumerate() {
                    let want: Affine<P> = (Projective::<P>::from(*p) * k).into_affine();
                    assert_eq!(model(p, k), want, "{name} i {i}");
                }
            }
        }
        run::<g1::Config>();
        run::<g2::Config>();
    }

    /// `bsec_endo` and `bsec_part_neg` on G2 against the CPU's `psi^h` and its signs, and
    /// G1's against `phi`.
    #[test]
    fn the_kernels_endomorphisms_are_the_cpus() {
        let c = SecConsts::new();
        let (cx, cy, psi2) = (c.cx.to_raw(), c.cy.to_raw(), c.psi2.to_raw());
        let conj = |a: RawFq2| RawFq2 {
            c0: a.c0,
            c1: a.c1.neg(),
        };
        for p in points::<g2::Config>(12).iter().filter(|p| !p.is_zero()) {
            let [x, y] = g2::Config::raw_xy(p);
            let mut want = [x, y];
            for h in 0..4usize {
                let (mut qx, mut qy) = (x, y);
                if h & 1 != 0 {
                    qx = RawFq2 {
                        c0: x.c1.mul(cx),
                        c1: x.c0.mul(cx),
                    };
                    qy = conj(y).mul(cy);
                }
                if h & 2 != 0 {
                    qx = RawFq2 {
                        c0: qx.c0.mul(psi2),
                        c1: qx.c1.mul(psi2),
                    };
                }
                if (h ^ (h >> 1)) & 1 != 0 {
                    qy = qy.neg();
                }
                let signed = if <g2::Config as BatchCurve>::PART_NEG[h] {
                    [want[0], want[1].neg()]
                } else {
                    want
                };
                assert_eq!([qx, qy], signed, "psi^{h}");
                want = <g2::Config as BatchCurve>::endo(want);
            }
        }
        for p in points::<g1::Config>(12).iter().filter(|p| !p.is_zero()) {
            let [x, y] = g1::Config::raw_xy(p);
            assert_eq!(
                [x.mul(c.beta.to_raw()), y],
                <g1::Config as BatchCurve>::endo([x, y])
            );
        }
    }

    fn engine() -> Option<BlsCudaCeremony> {
        match BlsCudaCeremony::new() {
            Ok(e) => Some(e.with_min_points(1)),
            Err(e) => {
                resources::skip(format_args!("bls-cuda secret key scale, no device: {e}"));
                None
            }
        }
    }

    /// One slab on the device for scalars the test picks.
    fn device<P: SecGroup>(e: &BlsCudaCeremony, pts: &[Affine<P>], ks: &[Fr]) -> Vec<Affine<P>> {
        let fns = e.gpu.secret_fns().unwrap();
        let kernel = P::kernel(fns).expect("the unit has G2");
        let raw: Vec<RawFr> = ks.iter().map(RawFr::from_fr).collect();
        let input = <P as CeremonyGroup>::pack(pts);
        e.secret_slab::<P>(kernel, &SecConsts::new(), &input, pts, &raw)
            .unwrap()
    }

    /// The device's products are the CPU constant-time ladder's and ark's on every family
    /// and both groups.
    #[test]
    fn secret_products_are_the_cpu_ladders() {
        let Some(e) = engine() else { return };
        fn run<P: SecGroup>(e: &BlsCudaCeremony, n: usize)
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let pts = points::<P>(n);
            for (name, ks) in families(n) {
                let got = device::<P>(e, &pts, &ks);
                let mut want = pts.clone();
                cpu::<P>(
                    &mut want,
                    &ks.iter().map(RawFr::from_fr).collect::<Vec<_>>(),
                );
                assert_eq!(got, want, "{name} n {n}");
                for (i, ((g, p), k)) in got.iter().zip(&pts).zip(&ks).enumerate().take(200) {
                    let ark: Affine<P> = (Projective::<P>::from(*p) * k).into_affine();
                    assert_eq!(*g, ark, "{name} n {n} i {i}");
                }
            }
        }
        for n in [1, 2, 65, 3000] {
            run::<g1::Config>(&e, n);
        }
        for n in [1, 3, 700] {
            run::<g2::Config>(&e, n);
        }
    }

    /// The whole seam against the CPU engine's secret path, across one slab and several,
    /// and the same launches, grid and buffer sizes for unlike keys.
    #[test]
    fn apply_secret_key_matches_the_cpu() {
        let Some(e) = engine() else { return };
        use snarkrs_field::Field;
        let keys = [
            (Fr::from(5u64), Fr::from(1234567u64).inverse().unwrap()),
            (-Fr::from(1u64), Fr::from(GLV_LAMBDA)),
            (Fr::from(1u64), Fr::from(1u64)),
        ];
        let mut sent = Vec::new();
        for (first, inc) in keys {
            let mut a = points::<g1::Config>(5000);
            let mut b = a.clone();
            let w1 = e.apply_secret_key("test", &mut a, first, inc).unwrap();
            scale_secret(&mut b, first, inc);
            assert_eq!(a, b);
            let mut a = points::<g2::Config>(600);
            let mut b = a.clone();
            let w2 = e.apply_secret_key("test", &mut a, first, inc).unwrap();
            scale_secret(&mut b, first, inc);
            assert_eq!(a, b);
            sent.push((w1, w2));
        }
        assert!(sent.iter().all(|w| *w == sent[0]));
        let w = sent[0].0;
        assert_eq!((w.threads, w.launches, w.cpu_points), (5000, 1, 0));
        assert_eq!(w.blocks, 5000u64.div_ceil(u64::from(FFT_THREADS)));
        assert_eq!((w.scalar_words, w.out_words), (8 * 5000, 36 * 5000));
        let (first, inc) = keys[0];
        let mut a = points::<g1::Config>(SLAB + 3);
        let mut b = a.clone();
        let w = e.apply_secret_key("test", &mut a, first, inc).unwrap();
        scale_secret(&mut b, first, inc);
        assert_eq!(a, b, "two slabs");
        assert_eq!(w.launches, 2);
        // Under the crossover the CPU's ladders take it all.
        let e = e.with_min_points(4096);
        let mut a = points::<g1::Config>(100);
        let mut b = a.clone();
        let w = e.apply_secret_key("test", &mut a, first, inc).unwrap();
        scale_secret(&mut b, first, inc);
        assert_eq!(a, b);
        assert_eq!((w.cpu_points, w.threads), (100, 0));
    }

    /// One wrong word in a slab's readback is re-run to the CPU's answer.
    #[test]
    fn a_wrong_word_in_the_secret_readback_is_retried() {
        use crate::fault::inject;
        let Some(e) = engine() else { return };
        let (first, inc) = (Fr::from(7u64), Fr::from(11u64));
        let mut a = points::<g1::Config>(300);
        let mut b = a.clone();
        scale_secret(&mut b, first, inc);
        inject::arm(Some(0));
        let got = e.apply_secret_key("test", &mut a, first, inc);
        let fired = inject::fired();
        inject::arm(None);
        assert!(fired, "the fault was not reached");
        got.unwrap();
        assert_eq!(a, b);
    }

    /// On the host, no device: a slab whose products are the CPU's passes, and the same
    /// slab with one product left as zeroed scratch where no spot check reads is refused,
    /// though the identity is on the curve. The identity point's product stays the
    /// identity and passes.
    #[test]
    fn a_product_left_unwritten_is_refused() {
        let n = 100;
        let pts = points::<g1::Config>(n);
        let raw: Vec<RawFr> = families(n)[2].1.iter().map(RawFr::from_fr).collect();
        let mut want = pts.clone();
        cpu::<g1::Config>(&mut want, &raw);
        let proj = |a: &Affine<g1::Config>| match a.is_zero() {
            true => Proj::default(),
            false => Proj([
                PackedFq::from_raw(&RawFq::from_fq(&a.x)),
                PackedFq::from_raw(&RawFq::from_fq(&a.y)),
                PackedFq::from_raw(&RawFq::ONE),
            ]),
        };
        let mut packed: Vec<Proj<PackedFq>> = want.iter().map(proj).collect();
        assert!(packed[5].0.iter().all(|c| c.to_raw().is_zero()));
        assert_eq!(
            read::<g1::Config>(as_words(&packed), &pts, &raw).unwrap(),
            want
        );
        // Every second product another point's: on the curve, reduced, and wrong.
        let mut other = packed.clone();
        for p in other.as_chunks_mut::<2>().0 {
            p[1] = p[0];
        }
        assert!(matches!(
            read::<g1::Config>(as_words(&other), &pts, &raw),
            Err(Refused::Wrong(e)) if e.to_string().contains("is not the CPU ladder's")
        ));
        packed[1] = Proj::default();
        assert!(matches!(
            read::<g1::Config>(as_words(&packed), &pts, &raw),
            Err(Refused::Broken(e)) if e.to_string().contains("is the identity")
        ));
    }

    /// Products a second on the device over the scalar families at one size,
    /// `G16_BLS_CER_BENCH_LOG` (G2 a quarter), three rounds, beside the variable-time
    /// kernel and the CPU's constant-time ladders. Timing only.
    #[test]
    #[ignore = "timing"]
    fn secret_throughput() {
        let Some(e) = engine() else { return };
        let log: u32 = std::env::var("G16_BLS_CER_BENCH_LOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(17);
        fn run<P: SecGroup>(e: &BlsCudaCeremony, n: usize, name: &str)
        where
            Projective<P>: PrimeGroup<ScalarField = Fr>,
        {
            let pts = points::<P>(n);
            let fams = families(n);
            let _ = device::<P>(e, &pts[..n.min(4096)], &fams[0].1[..n.min(4096)]);
            for round in 0..3 {
                let mut line = format!("{name} n {n} round {round}:");
                for (fam, ks) in &fams {
                    let t = Instant::now();
                    device::<P>(e, &pts, ks);
                    let secret = t.elapsed().as_secs_f64();
                    let t = Instant::now();
                    e.products("test", &pts, ks, read_affine::<P>, |a| a.is_zero())
                        .unwrap();
                    let variable = t.elapsed().as_secs_f64();
                    line.push_str(&format!(
                        " {fam} {:.0} k/s (variable {:.0})",
                        n as f64 / secret / 1e3,
                        n as f64 / variable / 1e3
                    ));
                }
                let raw: Vec<RawFr> = fams[2].1.iter().map(RawFr::from_fr).collect();
                let mut c = pts.clone();
                let t = Instant::now();
                cpu::<P>(&mut c, &raw);
                line.push_str(&format!(
                    "; cpu ladders {:.0} k/s",
                    n as f64 / t.elapsed().as_secs_f64() / 1e3
                ));
                eprintln!("{line}");
            }
        }
        run::<g1::Config>(&e, 1 << log, "g1");
        run::<g2::Config>(&e, 1 << (log - 2), "g2");
    }
}
