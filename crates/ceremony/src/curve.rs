//! What the ceremony needs to know about a curve beyond [`Curve`]: snarkjs' point sizes,
//! ffjavascript's cofactors, and which engine runs each of the hot loops.
//!
//! The commands are generic over [`CeremonyCurve`] and call the engines through it. BN254
//! keeps the tuned paths it had before there was a second curve (raw-limb GLV ladders,
//! the XYZZ group FFT, and whatever [`KeyScale`], [`GroupFft`] or [`MsmBackend`] a caller
//! hands in), so its machine code and its output are the same. BLS12-381's seams are
//! [`BlsKeyScale`], [`BlsGroupFft`] and [`BlsMsmBackend`]: [`BlsCeremony`] on the CPU, or a device
//! engine, behind [`crate::bls`]'s subgroup checks, with [`crate::ark`]'s literal
//! arithmetic for a point outside the subgroup. A contribution's private scalars are the
//! exception on both curves: [`crate::secret`] refuses such a point.

use ark_ec::short_weierstrass::Affine;
use ark_ec::CurveGroup;
use ark_ff::Zero;
use rayon::prelude::*;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, Curve, DomainOf};
use snarkrs_msm::bls12_381::{batch, BlsGroupFft, BlsKeyScale, BlsMsmBackend};
use snarkrs_msm::{glv, AccelError, GroupFft, KeyScale, MsmBackend};

use crate::bls::BlsCeremony;
use crate::ptau::PtauOf;
use crate::setup::{PointTerm, SlotRange};
use crate::spill::Spill;
use crate::transcript::CeremonyRng;
use crate::write::BinFileWriter;
use crate::CeremonyError;

/// A pairing curve the ceremony runs on, with the engine behind each of its three seams.
///
/// The seams are associated types rather than trait objects of one shape, because BN254's
/// are the `snarkrs-msm` traits over raw limbs that the Metal and CUDA crates implement,
/// and nothing implements them for another curve. A command takes `&C::KeyScale<'_>` and so on,
/// and [`CeremonyCurve::cpu_key_scale`] and its siblings are the CPU engine of each.
pub trait CeremonyCurve: Curve + Sized {
    /// Bytes per uncompressed G1 point on disk, snarkjs' `sG1`.
    const SG1: usize = 2 * Self::N8Q;
    /// Bytes per uncompressed G2 point on disk, snarkjs' `sG2`.
    const SG2: usize = 4 * Self::N8Q;
    /// Bytes per compressed G1 point, snarkjs' `scG1`.
    const SCG1: usize = Self::N8Q;
    /// Bytes per compressed G2 point, snarkjs' `scG2`.
    const SCG2: usize = 2 * Self::N8Q;

    /// ffjavascript's `cofactorG1` as little-endian u64 limbs, empty where the curve sets
    /// none. `G1.fromRng` multiplies by it (`wasm_curve.js:327-329`).
    const G1_COFACTOR: &'static [u64];
    /// ffjavascript's `cofactorG2`, the same way.
    const G2_COFACTOR: &'static [u64];

    /// Whether a random combination with 13-bit scalars proves a G2 section lies in the
    /// order-r subgroup, which needs every prime factor of the G2 cofactor above 2^13. True
    /// on BN254, whose smallest is 10069; BLS12-381's G2 cofactor has 13 as a factor, and
    /// its G1 one has 3, so there every point is checked on its own instead.
    const SWEEP_PROVES_SUBGROUP: bool;

    /// Whether setup's engines need every Lagrange base in the order-r subgroup, as GLV
    /// ladders do. Setup checks the blocks it opens on every curve and refuses a ptau that
    /// fails; this says only whether the multiexps may then skip their own check.
    const CHECKS_SUBGROUP: bool = false;

    /// `batchApplyKey`, both phases.
    type KeyScale<'a>: ?Sized + Sync + 'a;
    /// `G.lagrangeEvaluations`, `prepare phase2` and `convert`.
    type GroupFft<'a>: ?Sized + Sync + 'a;
    /// The multiexp of `ptau verify`, `zkey verify` and `groth16 setup`.
    type Msm<'a>: ?Sized + Sync + 'a;
    /// The scalar NTT `ptau verify` and `zkey verify` take, with whatever it caches.
    type Ntt;

    fn cpu_key_scale() -> &'static Self::KeyScale<'static>;
    fn cpu_group_fft() -> &'static Self::GroupFft<'static>;
    fn cpu_msm() -> Box<Self::Msm<'static>>;
    fn msm_name(msm: &Self::Msm<'_>) -> &'static str;
    fn key_scale_name(key: &Self::KeyScale<'_>) -> &'static str;
    fn new_ntt() -> Self::Ntt;
    /// In-place forward NTT over snarkjs' roots, natural order in and out.
    fn ntt_forward(ntt: &Self::Ntt, domain: &DomainOf<Self>, a: &mut [Self::ScalarField]);

    /// [`Self::ntt_forward`] on a vector it may consume, for a transform that is not in place.
    fn ntt_forward_vec(
        ntt: &Self::Ntt,
        domain: &DomainOf<Self>,
        mut a: Vec<Self::ScalarField>,
    ) -> Vec<Self::ScalarField> {
        Self::ntt_forward(ntt, domain, &mut a);
        a
    }

    /// The evaluations on `domain` of `sum_i first a[i] (inc x)^i`, natural order: the
    /// coset shift and forward NTT of `zkey verify`'s H check.
    fn coset_ntt(
        domain: &DomainOf<Self>,
        first: Self::ScalarField,
        inc: Self::ScalarField,
        mut a: Vec<Self::ScalarField>,
    ) -> Vec<Self::ScalarField> {
        let mut t = first;
        for c in a.iter_mut() {
            *c *= t;
            t *= inc;
        }
        Self::ntt_forward(&Self::new_ntt(), domain, &mut a);
        a
    }

    /// `P_i *= first * inc^i` in place.
    fn apply_key_g1(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G1Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError>;
    fn apply_key_g2(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G2Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError>;
    /// [`Self::apply_key_g1`] when `first` and `inc` are a contribution's private scalars
    /// (`contribute`, never `beacon`, whose key anyone recomputes): the constant-time
    /// ladders of `snarkrs_msm::glv::secret` on BN254 and of
    /// `snarkrs_msm::bls12_381::batch` on BLS12-381, unless the engine brings its own.
    /// Every point must be on the curve and in the order-r subgroup: the callers go
    /// through [`crate::secret`], which checks.
    fn apply_secret_key_g1(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G1Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError> {
        Self::apply_key_g1(key, points, first, inc)
    }
    /// [`Self::apply_secret_key_g1`] on G2.
    fn apply_secret_key_g2(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G2Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError> {
        Self::apply_key_g2(key, points, first, inc)
    }

    fn msm_g1(
        msm: &Self::Msm<'_>,
        bases: &[Self::G1Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G1, AccelError>;
    fn msm_g2(
        msm: &Self::Msm<'_>,
        bases: &[Self::G2Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G2, AccelError>;

    /// [`Self::msm_g1`] over bases the caller has had checked on the curve and in the
    /// order-r subgroup, in this process and from the bytes it decoded them from. An
    /// engine that checks its bases first ([`Self::CHECKS_SUBGROUP`]) then does not check
    /// them again; the sum is the same.
    fn msm_g1_in_subgroup(
        msm: &Self::Msm<'_>,
        bases: &[Self::G1Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G1, AccelError> {
        Self::msm_g1(msm, bases, scalars)
    }
    /// [`Self::msm_g1_in_subgroup`] on G2.
    fn msm_g2_in_subgroup(
        msm: &Self::Msm<'_>,
        bases: &[Self::G2Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G2, AccelError> {
        Self::msm_g2(msm, bases, scalars)
    }

    /// What `zkey verify`'s H check draws its random coefficients below, `None` for
    /// 2^128. BLS12-381 draws below the GLV eigenvalue, about 2^127.4: such a scalar is
    /// its own short half, so the multiexp over the ptau differences takes no endomorphism
    /// and is the literal sum whatever those points are, with no subgroup check of them.
    const H_COEFF_BOUND: Option<u128> = None;

    /// `hi[i] - lo[i]` into `out`, affine: the `tauG1[i + n] - tauG1[i]` of the H hash and
    /// of `zkey verify`'s H check, under one inversion. The coordinates are whatever was
    /// decoded, on the curve or not, and the result is what ark's mixed addition
    /// normalises to.
    fn g1_differences(hi: &[Self::G1Affine], lo: &[Self::G1Affine], out: &mut [Self::G1Affine]) {
        let diff: Vec<Self::G1> = hi
            .iter()
            .zip(lo)
            .map(|(a, b)| Self::G1::from(*a) - *b)
            .collect();
        out.copy_from_slice(&Self::G1::normalize_batch(&diff));
    }

    /// In-place inverse FFT over G1 on the CPU, projective in and out: `zkey export
    /// bellman` and `zkey import bellman`'s `H` transforms.
    fn group_ifft_g1(a: &mut [Self::G1]) -> Result<(), CeremonyError>;

    /// The Lagrange evaluations of one block of G1 points, as [`crate::prepare`] defines
    /// them.
    fn lagrange_evaluations_g1(
        points: &[Self::G1Affine],
        fft: &Self::GroupFft<'_>,
    ) -> Result<Vec<Self::G1Affine>, CeremonyError>;

    /// One prepared section, every block of it: `processSection` of
    /// `powersoftau_preparephase2.js:52-70`, from section `from` into the open-to-be
    /// section `to`.
    /// A block too big for `spill`'s limit goes through a scratch file
    /// ([`crate::spill`]).
    fn prepare_section_g1(
        src: &PtauOf<Self>,
        out: &mut BinFileWriter,
        from: u32,
        to: u32,
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError>;
    fn prepare_section_g2(
        src: &PtauOf<Self>,
        out: &mut BinFileWriter,
        from: u32,
        to: u32,
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError>;

    /// The four prepared sections of `prepare phase2` in the file's order, `pairs` their
    /// `(from, to)`: tau in G1, tau in G2, alpha tau and beta tau. One after another
    /// unless the curve schedules them together.
    fn prepare_sections(
        src: &PtauOf<Self>,
        out: &mut BinFileWriter,
        pairs: [(u32, u32); 4],
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError> {
        let [tau1, tau2, alpha, beta] = pairs;
        Self::prepare_section_g1(src, out, tau1.0, tau1.1, fft, spill)?;
        Self::prepare_section_g2(src, out, tau2.0, tau2.1, fft, spill)?;
        Self::prepare_section_g1(src, out, alpha.0, alpha.1, fft, spill)?;
        Self::prepare_section_g1(src, out, beta.0, beta.1, fft, spill)
    }

    /// One output point per accumulator slot of `groth16 setup`: see
    /// [`crate::setup::compose_points_g1`].
    fn compose_g1<B, S>(
        slots: SlotRange<'_>,
        base: B,
        scalar: S,
        msm: &Self::Msm<'_>,
    ) -> Result<Vec<Self::G1Affine>, CeremonyError>
    where
        B: Fn(&PointTerm) -> Result<Self::G1Affine, CeremonyError> + Sync,
        S: Fn(&PointTerm) -> Result<Self::ScalarField, CeremonyError> + Sync;
    fn compose_g2<B, S>(
        slots: SlotRange<'_>,
        base: B,
        scalar: S,
        msm: &Self::Msm<'_>,
    ) -> Result<Vec<Self::G2Affine>, CeremonyError>
    where
        B: Fn(&PointTerm) -> Result<Self::G2Affine, CeremonyError> + Sync,
        S: Fn(&PointTerm) -> Result<Self::ScalarField, CeremonyError> + Sync;

    /// The first point of `points` off the curve or outside the order-r subgroup, in one
    /// batched check; `None` where [`Self::CHECKS_SUBGROUP`] does not hold, which needs
    /// [`Self::SWEEP_PROVES_SUBGROUP`] to, since `zkey verify` relies on one or the other.
    fn first_outside_g1(points: &[Self::G1Affine]) -> Option<usize> {
        let _ = points;
        None
    }
    fn first_outside_g2(points: &[Self::G2Affine]) -> Option<usize> {
        let _ = points;
        None
    }

    /// `a b` for a contribution's private scalars: one raw Montgomery product, whose
    /// reduction is a masked subtraction, where ark's ends on a compare and branch.
    fn secret_fr_mul(a: &Self::ScalarField, b: &Self::ScalarField) -> Self::ScalarField;
    /// `base^exp` for a private `base` by [`Self::secret_fr_mul`]; `exp` is public.
    fn secret_fr_pow(base: &Self::ScalarField, exp: u64) -> Self::ScalarField;
    /// `1 / x` for a private nonzero `x`, as `x^(r - 2)` by the same products. ark's
    /// inverse is a binary GCD whose steps follow the value.
    fn secret_fr_inv(x: &Self::ScalarField) -> Self::ScalarField;
    /// `p * k` for a private `k` and a `p` on the curve and in the order-r subgroup: the
    /// constant-time ladder of [`Self::apply_secret_key_g1`], a batch of one, on the CPU.
    fn secret_mul_g1(p: &Self::G1Affine, k: &Self::ScalarField) -> Self::G1Affine;
    /// [`Self::secret_mul_g1`] on G2.
    fn secret_mul_g2(p: &Self::G2Affine, k: &Self::ScalarField) -> Self::G2Affine;

    /// The first point of `points` a contribution must not multiply by its secret, one off
    /// the curve or outside the order-r subgroup, or `None`: what [`crate::secret`] asks
    /// before any private scalar meets a point. On the curve is tested per point on both
    /// curves. BN254's G1 has prime order, so that is the whole test there; its G2 takes
    /// [`crate::contribute::SWEEPS`] random combinations with 13-bit scalars seeded from
    /// the OS, which miss a point outside the subgroup with probability at most `2^-130`
    /// (`reduce` in [`crate::contribute`] has the argument). BLS12-381 takes the batched
    /// check of [`snarkrs_field::bls12_381::subgroup`] in both groups, `2^-64` a call.
    fn first_unsafe_g1(points: &[Self::G1Affine]) -> Option<usize>;
    /// [`Self::first_unsafe_g1`] on G2.
    fn first_unsafe_g2(points: &[Self::G2Affine]) -> Option<usize>;

    /// `zkey verify`'s random check: add `sum_i c_i * P_i` to each of `sums`, every `c_i`
    /// fresh and below 2^13. Only called where [`Self::SWEEP_PROVES_SUBGROUP`] holds.
    fn sweep_g2(points: &[Self::G2Affine], rng: &mut CeremonyRng, sums: &mut [Self::G2]);
}

/// BN254's cofactor of G2, `Scalar.toLEBuff(cofactorG2)` (`bn128.js:43`), as u64 limbs.
const BN254_G2_COFACTOR: [u64; 4] = [
    0x345f_2299_c0f9_fa8d,
    0x06ce_ecda_572a_2489,
    0xb850_45b6_8181_585e,
    0x3064_4e72_e131_a029,
];

/// BLS12-381's `cofactorG1` (`bls12381.js:39`).
const BLS12_381_G1_COFACTOR: [u64; 2] = [0x8c00_aaab_0000_aaab, 0x396c_8c00_5555_e156];

/// BLS12-381's `cofactorG2` (`bls12381.js:40`), the whole 508-bit cofactor of the twist,
/// not the shorter effective one the IETF hash-to-curve clears with.
const BLS12_381_G2_COFACTOR: [u64; 8] = [
    0xcf1c_38e3_1c72_38e5,
    0x1616_ec6e_786f_0c70,
    0x2153_7e29_3a66_91ae,
    0xa628_f1cb_4d9e_82ef,
    0xa68a_205b_2e5a_7ddf,
    0xcd91_de45_4708_5aba,
    0x091d_5079_2876_a202,
    0x05d5_43a9_5414_e7f1,
];

impl CeremonyCurve for Bn254 {
    const G1_COFACTOR: &'static [u64] = &[];
    const G2_COFACTOR: &'static [u64] = &BN254_G2_COFACTOR;
    const SWEEP_PROVES_SUBGROUP: bool = true;

    type KeyScale<'a> = dyn KeyScale + 'a;
    type GroupFft<'a> = dyn GroupFft + 'a;
    type Msm<'a> = dyn MsmBackend + 'a;
    type Ntt = snarkrs_ntt::CpuNtt;

    fn cpu_key_scale() -> &'static (dyn KeyScale + 'static) {
        &crate::CpuKeyScale
    }

    fn cpu_group_fft() -> &'static (dyn GroupFft + 'static) {
        &crate::CpuGroupFft
    }

    fn cpu_msm() -> Box<dyn MsmBackend> {
        Box::new(snarkrs_msm::CpuMsm::new())
    }

    fn msm_name(msm: &Self::Msm<'_>) -> &'static str {
        msm.name()
    }

    fn key_scale_name(key: &Self::KeyScale<'_>) -> &'static str {
        key.name()
    }

    fn new_ntt() -> snarkrs_ntt::CpuNtt {
        snarkrs_ntt::CpuNtt::new()
    }

    #[inline]
    fn ntt_forward(
        ntt: &snarkrs_ntt::CpuNtt,
        domain: &DomainOf<Bn254>,
        a: &mut [snarkrs_field::Fr],
    ) {
        ntt.ntt(domain, a, snarkrs_ntt::Direction::Forward);
    }

    #[inline]
    fn apply_key_g1(
        key: &Self::KeyScale<'_>,
        points: &mut [snarkrs_field::G1Affine],
        first: snarkrs_field::Fr,
        inc: snarkrs_field::Fr,
    ) -> Result<(), AccelError> {
        key.apply_key_g1(points, first, inc)
    }

    #[inline]
    fn apply_key_g2(
        key: &Self::KeyScale<'_>,
        points: &mut [snarkrs_field::G2Affine],
        first: snarkrs_field::Fr,
        inc: snarkrs_field::Fr,
    ) -> Result<(), AccelError> {
        key.apply_key_g2(points, first, inc)
    }

    /// [`KeyScale::apply_secret_key_g1`]: the CPU's constant-time ladders unless `key` has
    /// a path of its own that promises not to follow the scalar, as the Metal engine's does.
    fn apply_secret_key_g1(
        key: &Self::KeyScale<'_>,
        points: &mut [snarkrs_field::G1Affine],
        first: snarkrs_field::Fr,
        inc: snarkrs_field::Fr,
    ) -> Result<(), AccelError> {
        key.apply_secret_key_g1(points, first, inc)
    }

    fn apply_secret_key_g2(
        key: &Self::KeyScale<'_>,
        points: &mut [snarkrs_field::G2Affine],
        first: snarkrs_field::Fr,
        inc: snarkrs_field::Fr,
    ) -> Result<(), AccelError> {
        key.apply_secret_key_g2(points, first, inc)
    }

    #[inline]
    fn msm_g1(
        msm: &Self::Msm<'_>,
        bases: &[snarkrs_field::G1Affine],
        scalars: &[snarkrs_field::Fr],
    ) -> Result<snarkrs_field::G1Projective, AccelError> {
        msm.try_msm_g1(bases, scalars)
    }

    #[inline]
    fn msm_g2(
        msm: &Self::Msm<'_>,
        bases: &[snarkrs_field::G2Affine],
        scalars: &[snarkrs_field::Fr],
    ) -> Result<snarkrs_field::G2Projective, AccelError> {
        msm.try_msm_g2(bases, scalars)
    }

    fn group_ifft_g1(a: &mut [snarkrs_field::G1Projective]) -> Result<(), CeremonyError> {
        crate::prepare::group_ifft_g1(a, &crate::CpuGroupFft)
    }

    fn lagrange_evaluations_g1(
        points: &[snarkrs_field::G1Affine],
        fft: &Self::GroupFft<'_>,
    ) -> Result<Vec<snarkrs_field::G1Affine>, CeremonyError> {
        crate::prepare::lagrange_evaluations_g1(points, fft)
    }

    fn prepare_section_g1(
        src: &crate::ptau::Ptau,
        out: &mut BinFileWriter,
        from: u32,
        to: u32,
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError> {
        crate::prepare::process_section::<snarkrs_field::g1::Config>(src, out, from, to, fft, spill)
    }

    fn prepare_section_g2(
        src: &crate::ptau::Ptau,
        out: &mut BinFileWriter,
        from: u32,
        to: u32,
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError> {
        crate::prepare::process_section::<snarkrs_field::g2::Config>(src, out, from, to, fft, spill)
    }

    fn prepare_sections(
        src: &crate::ptau::Ptau,
        out: &mut BinFileWriter,
        pairs: [(u32, u32); 4],
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError> {
        crate::prepare::prepare_sections(src, out, pairs, fft, spill)
    }

    fn compose_g1<B, S>(
        slots: SlotRange<'_>,
        base: B,
        scalar: S,
        msm: &Self::Msm<'_>,
    ) -> Result<Vec<snarkrs_field::G1Affine>, CeremonyError>
    where
        B: Fn(&PointTerm) -> Result<snarkrs_field::G1Affine, CeremonyError> + Sync,
        S: Fn(&PointTerm) -> Result<snarkrs_field::Fr, CeremonyError> + Sync,
    {
        let run;
        let device = match msm.products() {
            Some(d) => {
                run = move |p: &[_], k: &[_]| d.products_g1(p, k);
                Some(crate::setup::Ladders {
                    piece: d.piece_g1(),
                    nanos: d.nanos_g1(),
                    run: &run,
                })
            }
            None => None,
        };
        crate::setup::compose(slots, base, scalar, |b, s| msm.try_msm_g1(b, s), device)
    }

    fn compose_g2<B, S>(
        slots: SlotRange<'_>,
        base: B,
        scalar: S,
        msm: &Self::Msm<'_>,
    ) -> Result<Vec<snarkrs_field::G2Affine>, CeremonyError>
    where
        B: Fn(&PointTerm) -> Result<snarkrs_field::G2Affine, CeremonyError> + Sync,
        S: Fn(&PointTerm) -> Result<snarkrs_field::Fr, CeremonyError> + Sync,
    {
        let run;
        let device = match msm.products() {
            Some(d) => {
                run = move |p: &[_], k: &[_]| d.products_g2(p, k);
                Some(crate::setup::Ladders {
                    piece: d.piece_g2(),
                    nanos: d.nanos_g2(),
                    run: &run,
                })
            }
            None => None,
        };
        crate::setup::compose(slots, base, scalar, |b, s| msm.try_msm_g2(b, s), device)
    }

    fn secret_fr_mul(a: &snarkrs_field::Fr, b: &snarkrs_field::Fr) -> snarkrs_field::Fr {
        glv::secret::fr_mul(a, b)
    }

    fn secret_fr_pow(base: &snarkrs_field::Fr, exp: u64) -> snarkrs_field::Fr {
        glv::secret::fr_pow(base, &[exp])
    }

    fn secret_fr_inv(x: &snarkrs_field::Fr) -> snarkrs_field::Fr {
        glv::secret::fr_inv(x)
    }

    fn secret_mul_g1(
        p: &snarkrs_field::G1Affine,
        k: &snarkrs_field::Fr,
    ) -> snarkrs_field::G1Affine {
        let mut out = [*p];
        glv::secret::scale_secret_in(&mut Default::default(), &mut out, &[*k]);
        out[0]
    }

    fn secret_mul_g2(
        p: &snarkrs_field::G2Affine,
        k: &snarkrs_field::Fr,
    ) -> snarkrs_field::G2Affine {
        let mut out = [*p];
        glv::secret::scale_secret_in(&mut Default::default(), &mut out, &[*k]);
        out[0]
    }

    fn first_unsafe_g1(points: &[snarkrs_field::G1Affine]) -> Option<usize> {
        points.par_iter().position_first(|p| !p.is_on_curve())
    }

    fn first_unsafe_g2(points: &[snarkrs_field::G2Affine]) -> Option<usize> {
        if let Some(i) = points.par_iter().position_first(|p| !p.is_on_curve()) {
            return Some(i);
        }
        let mut seed = [0u8; 32];
        if let Err(e) = getrandom::getrandom(&mut seed) {
            // A predictable seed lets whoever wrote the points pick ones that pass.
            panic!("no OS entropy for the subgroup check: {e}");
        }
        let mut rng = CeremonyRng::from_digest(&seed);
        let mut sums = vec![snarkrs_field::G2Projective::zero(); crate::contribute::SWEEPS];
        Self::sweep_g2(points, &mut rng, &mut sums);
        if sums
            .iter()
            .all(|s| s.into_affine().is_in_correct_subgroup_assuming_on_curve())
        {
            return None;
        }
        // Some point is outside: find the first, per point.
        let bad = points
            .par_iter()
            .position_first(|p| !p.is_in_correct_subgroup_assuming_on_curve())
            .expect("a combination left the subgroup, so some point is outside it");
        Some(bad)
    }

    fn sweep_g2(
        points: &[snarkrs_field::G2Affine],
        rng: &mut CeremonyRng,
        sums: &mut [snarkrs_field::G2Projective],
    ) {
        crate::contribute::sweep::<snarkrs_field::g2::Config>(points, rng, sums)
    }
}

impl CeremonyCurve for Bls12_381 {
    const G1_COFACTOR: &'static [u64] = &BLS12_381_G1_COFACTOR;
    const G2_COFACTOR: &'static [u64] = &BLS12_381_G2_COFACTOR;
    const SWEEP_PROVES_SUBGROUP: bool = false;
    const CHECKS_SUBGROUP: bool = true;
    const H_COEFF_BOUND: Option<u128> = Some(snarkrs_field::bls12_381::point::GLV_LAMBDA);

    type KeyScale<'a> = dyn BlsKeyScale + 'a;
    type GroupFft<'a> = dyn BlsGroupFft + 'a;
    type Msm<'a> = dyn BlsMsmBackend + 'a;
    type Ntt = ();

    fn cpu_key_scale() -> &'static (dyn BlsKeyScale + 'static) {
        &BlsCeremony
    }

    fn cpu_group_fft() -> &'static (dyn BlsGroupFft + 'static) {
        &BlsCeremony
    }

    fn cpu_msm() -> Box<dyn BlsMsmBackend> {
        Box::new(BlsCeremony)
    }

    fn msm_name(msm: &Self::Msm<'_>) -> &'static str {
        msm.name()
    }

    fn key_scale_name(key: &Self::KeyScale<'_>) -> &'static str {
        key.name()
    }

    fn first_outside_g1(points: &[Self::G1Affine]) -> Option<usize> {
        crate::bls::first_outside(points)
    }

    fn first_outside_g2(points: &[Self::G2Affine]) -> Option<usize> {
        crate::bls::first_outside(points)
    }

    fn g1_differences(hi: &[Self::G1Affine], lo: &[Self::G1Affine], out: &mut [Self::G1Affine]) {
        crate::bls::differences(hi, lo, out)
    }

    fn new_ntt() {}

    /// `snarkrs_ntt`'s transform gathers into a second vector, so this copies; the in-RAM
    /// callers hand their vector to [`Self::ntt_forward_vec`] instead.
    fn ntt_forward(_: &(), domain: &DomainOf<Bls12_381>, a: &mut [Self::ScalarField]) {
        let out = Self::ntt_forward_vec(&(), domain, a.to_vec());
        a.copy_from_slice(&out);
    }

    fn ntt_forward_vec(
        _: &(),
        domain: &DomainOf<Bls12_381>,
        a: Vec<Self::ScalarField>,
    ) -> Vec<Self::ScalarField> {
        use ark_ff::One;
        let one = Self::ScalarField::one();
        snarkrs_ntt::bls12_381::coset_ntt(domain, one, one, a)
    }

    fn coset_ntt(
        domain: &DomainOf<Bls12_381>,
        first: Self::ScalarField,
        inc: Self::ScalarField,
        a: Vec<Self::ScalarField>,
    ) -> Vec<Self::ScalarField> {
        snarkrs_ntt::bls12_381::coset_ntt(domain, inc, first, a)
    }

    fn apply_key_g1(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G1Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError> {
        crate::bls::apply_key_with(key, points, first, inc)
    }

    fn apply_key_g2(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G2Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError> {
        crate::bls::apply_key_with(key, points, first, inc)
    }

    fn apply_secret_key_g1(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G1Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError> {
        crate::bls::apply_secret_key_with(key, points, first, inc)
    }

    fn apply_secret_key_g2(
        key: &Self::KeyScale<'_>,
        points: &mut [Self::G2Affine],
        first: Self::ScalarField,
        inc: Self::ScalarField,
    ) -> Result<(), AccelError> {
        crate::bls::apply_secret_key_with(key, points, first, inc)
    }

    fn msm_g1(
        msm: &Self::Msm<'_>,
        bases: &[Self::G1Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G1, AccelError> {
        crate::bls::msm("msm_g1", msm, bases, scalars)
    }

    fn msm_g2(
        msm: &Self::Msm<'_>,
        bases: &[Self::G2Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G2, AccelError> {
        crate::bls::msm("msm_g2", msm, bases, scalars)
    }

    fn msm_g1_in_subgroup(
        msm: &Self::Msm<'_>,
        bases: &[Self::G1Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G1, AccelError> {
        crate::bls::msm_in_subgroup("msm_g1", msm, bases, scalars)
    }

    fn msm_g2_in_subgroup(
        msm: &Self::Msm<'_>,
        bases: &[Self::G2Affine],
        scalars: &[Self::ScalarField],
    ) -> Result<Self::G2, AccelError> {
        crate::bls::msm_in_subgroup("msm_g2", msm, bases, scalars)
    }

    fn group_ifft_g1(a: &mut [Self::G1]) -> Result<(), CeremonyError> {
        crate::bls::group_ifft_g1(a)
    }

    fn lagrange_evaluations_g1(
        points: &[Self::G1Affine],
        fft: &Self::GroupFft<'_>,
    ) -> Result<Vec<Self::G1Affine>, CeremonyError> {
        crate::bls::lagrange_evaluations_with(fft, points)
    }

    fn prepare_section_g1(
        src: &PtauOf<Self>,
        out: &mut BinFileWriter,
        from: u32,
        to: u32,
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError> {
        crate::bls::prepare_section::<crate::G1>(src, out, from, to, fft, spill)
    }

    fn prepare_section_g2(
        src: &PtauOf<Self>,
        out: &mut BinFileWriter,
        from: u32,
        to: u32,
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError> {
        crate::bls::prepare_section::<crate::G2>(src, out, from, to, fft, spill)
    }

    fn prepare_sections(
        src: &PtauOf<Self>,
        out: &mut BinFileWriter,
        pairs: [(u32, u32); 4],
        fft: &Self::GroupFft<'_>,
        spill: &Spill,
    ) -> Result<(), CeremonyError> {
        crate::bls::prepare_sections(src, out, pairs, fft, spill)
    }

    fn compose_g1<B, S>(
        slots: SlotRange<'_>,
        base: B,
        scalar: S,
        msm: &Self::Msm<'_>,
    ) -> Result<Vec<Self::G1Affine>, CeremonyError>
    where
        B: Fn(&PointTerm) -> Result<Self::G1Affine, CeremonyError> + Sync,
        S: Fn(&PointTerm) -> Result<Self::ScalarField, CeremonyError> + Sync,
    {
        crate::bls::compose(slots, base, scalar, msm)
    }

    fn compose_g2<B, S>(
        slots: SlotRange<'_>,
        base: B,
        scalar: S,
        msm: &Self::Msm<'_>,
    ) -> Result<Vec<Self::G2Affine>, CeremonyError>
    where
        B: Fn(&PointTerm) -> Result<Self::G2Affine, CeremonyError> + Sync,
        S: Fn(&PointTerm) -> Result<Self::ScalarField, CeremonyError> + Sync,
    {
        crate::bls::compose(slots, base, scalar, msm)
    }

    fn secret_fr_mul(a: &Self::ScalarField, b: &Self::ScalarField) -> Self::ScalarField {
        batch::fr_mul(a, b)
    }

    fn secret_fr_pow(base: &Self::ScalarField, exp: u64) -> Self::ScalarField {
        batch::fr_pow(base, &[exp])
    }

    fn secret_fr_inv(x: &Self::ScalarField) -> Self::ScalarField {
        batch::fr_inv(x)
    }

    fn secret_mul_g1(p: &Self::G1Affine, k: &Self::ScalarField) -> Self::G1Affine {
        let mut out = [*p];
        batch::scale_secret_in(&mut Default::default(), &mut out, &[*k]);
        out[0]
    }

    fn secret_mul_g2(p: &Self::G2Affine, k: &Self::ScalarField) -> Self::G2Affine {
        let mut out = [*p];
        batch::scale_secret_in(&mut Default::default(), &mut out, &[*k]);
        out[0]
    }

    fn first_unsafe_g1(points: &[Self::G1Affine]) -> Option<usize> {
        crate::bls::first_outside(points)
    }

    fn first_unsafe_g2(points: &[Self::G2Affine]) -> Option<usize> {
        crate::bls::first_outside(points)
    }

    fn sweep_g2(points: &[Self::G2Affine], rng: &mut CeremonyRng, sums: &mut [Self::G2]) {
        crate::ark::sweep(points, rng, sums)
    }
}

/// G1, as a parameter of the code [`Group`] makes generic over the two groups.
pub struct G1;
/// G2, likewise.
pub struct G2;

/// The two groups a ceremony file holds points of, with the encodings and engine calls
/// that differ between them. Every per-group loop in the crate is one function over this
/// rather than a pair.
pub trait Group<C: CeremonyCurve>: Send + Sync + 'static {
    type Config: ark_ec::short_weierstrass::SWCurveConfig<ScalarField = C::ScalarField>;
    /// `sG`, bytes on disk; the uncompressed hash form is the same width.
    const SG: usize;
    /// `scG`, bytes compressed.
    const SCG: usize;
    /// "G1" or "G2", for messages.
    const NAME: &'static str;
    /// Combinations `zkey verify`'s random check sweeps a section of this group with, to
    /// show it lies in the order-r subgroup: none in G1, whose BN254 curve has prime order,
    /// and none at all where [`CeremonyCurve::SWEEP_PROVES_SUBGROUP`] does not hold.
    const SWEEPS: usize;

    fn decode_lem(b: &[u8]) -> Result<Affine<Self::Config>, snarkrs_formats::ZkeyError>;
    fn encode_lem(p: &Affine<Self::Config>, out: &mut [u8]);
    fn encode_uncompressed(p: &Affine<Self::Config>, out: &mut [u8]);
    fn encode_compressed(p: &Affine<Self::Config>, out: &mut [u8]);
    fn decode_uncompressed(b: &[u8]) -> Result<Affine<Self::Config>, CeremonyError>;
    fn decode_compressed(b: &[u8]) -> Result<Affine<Self::Config>, CeremonyError>;
    fn write_slice(
        w: &mut BinFileWriter,
        points: &[Affine<Self::Config>],
    ) -> Result<(), CeremonyError>;
    /// The sweep [`Self::SWEEPS`] counts.
    fn sweep(
        points: &[Affine<Self::Config>],
        rng: &mut CeremonyRng,
        sums: &mut [ark_ec::short_weierstrass::Projective<Self::Config>],
    );
    fn apply_key(
        key: &C::KeyScale<'_>,
        points: &mut [Affine<Self::Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError>;
    /// [`CeremonyCurve::apply_secret_key_g1`] or `_g2`.
    fn apply_secret_key(
        key: &C::KeyScale<'_>,
        points: &mut [Affine<Self::Config>],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError>;
    fn msm(
        msm: &C::Msm<'_>,
        bases: &[Affine<Self::Config>],
        scalars: &[C::ScalarField],
    ) -> Result<ark_ec::short_weierstrass::Projective<Self::Config>, AccelError>;
    /// [`CeremonyCurve::msm_g1_in_subgroup`] or `_g2`.
    fn msm_in_subgroup(
        msm: &C::Msm<'_>,
        bases: &[Affine<Self::Config>],
        scalars: &[C::ScalarField],
    ) -> Result<ark_ec::short_weierstrass::Projective<Self::Config>, AccelError>;
    /// [`CeremonyCurve::first_outside_g1`] or `_g2`.
    fn first_outside(points: &[Affine<Self::Config>]) -> Option<usize>;
    /// [`CeremonyCurve::first_unsafe_g1`] or `_g2`.
    fn first_unsafe(points: &[Affine<Self::Config>]) -> Option<usize>;
}

impl<C: CeremonyCurve> Group<C> for G1 {
    type Config = C::G1Config;
    const SG: usize = C::SG1;
    const SCG: usize = C::SCG1;
    const NAME: &'static str = "G1";
    const SWEEPS: usize = 0;

    #[inline(always)]
    fn decode_lem(b: &[u8]) -> Result<C::G1Affine, snarkrs_formats::ZkeyError> {
        snarkrs_formats::binfile::g1_of::<C>(b)
    }
    #[inline(always)]
    fn encode_lem(p: &C::G1Affine, out: &mut [u8]) {
        crate::write::g1_lem_into::<C>(p, out)
    }
    #[inline(always)]
    fn encode_uncompressed(p: &C::G1Affine, out: &mut [u8]) {
        crate::transcript::g1_uncompressed_into::<C>(p, out)
    }
    #[inline(always)]
    fn encode_compressed(p: &C::G1Affine, out: &mut [u8]) {
        crate::transcript::g1_compressed_into::<C>(p, out)
    }
    fn decode_uncompressed(b: &[u8]) -> Result<C::G1Affine, CeremonyError> {
        crate::transcript::g1_from_uncompressed_of::<C>(b)
    }
    fn decode_compressed(b: &[u8]) -> Result<C::G1Affine, CeremonyError> {
        crate::transcript::g1_from_compressed_of::<C>(b)
    }
    fn write_slice(w: &mut BinFileWriter, points: &[C::G1Affine]) -> Result<(), CeremonyError> {
        w.write_g1_slice_of::<C>(points)
    }
    fn sweep(points: &[C::G1Affine], rng: &mut CeremonyRng, sums: &mut [C::G1]) {
        crate::ark::sweep(points, rng, sums)
    }
    #[inline]
    fn apply_key(
        key: &C::KeyScale<'_>,
        points: &mut [C::G1Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        C::apply_key_g1(key, points, first, inc)
    }
    #[inline]
    fn apply_secret_key(
        key: &C::KeyScale<'_>,
        points: &mut [C::G1Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        C::apply_secret_key_g1(key, points, first, inc)
    }
    #[inline]
    fn msm(
        msm: &C::Msm<'_>,
        bases: &[C::G1Affine],
        scalars: &[C::ScalarField],
    ) -> Result<C::G1, AccelError> {
        C::msm_g1(msm, bases, scalars)
    }
    #[inline]
    fn msm_in_subgroup(
        msm: &C::Msm<'_>,
        bases: &[C::G1Affine],
        scalars: &[C::ScalarField],
    ) -> Result<C::G1, AccelError> {
        C::msm_g1_in_subgroup(msm, bases, scalars)
    }
    #[inline]
    fn first_outside(points: &[C::G1Affine]) -> Option<usize> {
        C::first_outside_g1(points)
    }
    #[inline]
    fn first_unsafe(points: &[C::G1Affine]) -> Option<usize> {
        C::first_unsafe_g1(points)
    }
}

impl<C: CeremonyCurve> Group<C> for G2 {
    type Config = C::G2Config;
    const SG: usize = C::SG2;
    const SCG: usize = C::SCG2;
    const NAME: &'static str = "G2";
    const SWEEPS: usize = if C::SWEEP_PROVES_SUBGROUP {
        crate::contribute::SWEEPS
    } else {
        0
    };

    #[inline(always)]
    fn decode_lem(b: &[u8]) -> Result<C::G2Affine, snarkrs_formats::ZkeyError> {
        snarkrs_formats::binfile::g2_of::<C>(b)
    }
    #[inline(always)]
    fn encode_lem(p: &C::G2Affine, out: &mut [u8]) {
        crate::write::g2_lem_into::<C>(p, out)
    }
    #[inline(always)]
    fn encode_uncompressed(p: &C::G2Affine, out: &mut [u8]) {
        crate::transcript::g2_uncompressed_into::<C>(p, out)
    }
    #[inline(always)]
    fn encode_compressed(p: &C::G2Affine, out: &mut [u8]) {
        crate::transcript::g2_compressed_into::<C>(p, out)
    }
    fn decode_uncompressed(b: &[u8]) -> Result<C::G2Affine, CeremonyError> {
        crate::transcript::g2_from_uncompressed_of::<C>(b)
    }
    fn decode_compressed(b: &[u8]) -> Result<C::G2Affine, CeremonyError> {
        crate::transcript::g2_from_compressed_of::<C>(b)
    }
    fn write_slice(w: &mut BinFileWriter, points: &[C::G2Affine]) -> Result<(), CeremonyError> {
        w.write_g2_slice_of::<C>(points)
    }
    fn sweep(points: &[C::G2Affine], rng: &mut CeremonyRng, sums: &mut [C::G2]) {
        C::sweep_g2(points, rng, sums)
    }
    #[inline]
    fn apply_key(
        key: &C::KeyScale<'_>,
        points: &mut [C::G2Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        C::apply_key_g2(key, points, first, inc)
    }
    #[inline]
    fn apply_secret_key(
        key: &C::KeyScale<'_>,
        points: &mut [C::G2Affine],
        first: C::ScalarField,
        inc: C::ScalarField,
    ) -> Result<(), AccelError> {
        C::apply_secret_key_g2(key, points, first, inc)
    }
    #[inline]
    fn msm(
        msm: &C::Msm<'_>,
        bases: &[C::G2Affine],
        scalars: &[C::ScalarField],
    ) -> Result<C::G2, AccelError> {
        C::msm_g2(msm, bases, scalars)
    }
    #[inline]
    fn msm_in_subgroup(
        msm: &C::Msm<'_>,
        bases: &[C::G2Affine],
        scalars: &[C::ScalarField],
    ) -> Result<C::G2, AccelError> {
        C::msm_g2_in_subgroup(msm, bases, scalars)
    }
    #[inline]
    fn first_outside(points: &[C::G2Affine]) -> Option<usize> {
        C::first_outside_g2(points)
    }
    #[inline]
    fn first_unsafe(points: &[C::G2Affine]) -> Option<usize> {
        C::first_unsafe_g2(points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::bls12_381::Fr;

    /// BLS12-381's forward transform, both entry points, against [`crate::ark::ntt`], the
    /// reference it replaced, on every domain to 2^12 and on 2^16 (two wide passes past a
    /// fused block).
    #[test]
    fn bls_ntt_forward_matches_the_reference() {
        for bits in (0..=12).chain([16]) {
            let n = 1usize << bits;
            let domain = DomainOf::<Bls12_381>::new(n).unwrap();
            let a: Vec<Fr> = (0..n as u64)
                .map(|i| Fr::from(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5555))
                .collect();
            let mut want = a.clone();
            crate::ark::ntt(&mut want, domain.group_gen());
            let mut got = a.clone();
            Bls12_381::ntt_forward(&(), &domain, &mut got);
            assert_eq!(got, want, "2^{bits} in place");
            assert_eq!(
                Bls12_381::ntt_forward_vec(&(), &domain, a),
                want,
                "2^{bits} by vector"
            );
        }
    }
}
