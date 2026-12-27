//! What a device engine's own secret key scale ([`crate::KeyScale::apply_secret_key_g1`])
//! does on the host, so the engines share it: the scalars, their split and the way back to
//! affine, none of it following a scalar. `bls12_381::accel::secret` on BN254's split.

use ark_ec::short_weierstrass::Affine;
use rayon::prelude::*;
use snarkrs_field::raw::{RawField, RawFr};
use snarkrs_field::secmem::Locked;
use snarkrs_field::Fr;

use super::{digits, WIN};
use crate::glv::GlvField;
use crate::xyzz::RawCurve;

/// Bits a digit of the device ladders, the CPU ladder's: radix 16, every digit odd.
pub const WINDOW: u32 = WIN;

/// Digits a part on `F` takes, the last always `+1` or `-1` by the part's sign.
pub fn part_digits<F: GlvField>() -> usize {
    digits::<F>()
}

/// 32-bit words a part's magnitude takes on the wire: four on G1, three on G2. The top
/// word's bit 31 is free on both ([`GlvField::PART_BITS`]) and carries the part's sign.
pub fn part_words<F: GlvField>() -> usize {
    (F::PART_BITS as usize).div_ceil(32)
}

/// `base^e` for a public `e`: which products run follows `e` alone.
fn pow_public(base: RawFr, e: u64) -> RawFr {
    let mut r = RawFr::from_fr(&<Fr as ark_ff::Field>::ONE);
    for i in (0..64 - e.leading_zeros()).rev() {
        r = r.sqr();
        if e >> i & 1 == 1 {
            r = r.mul(base);
        }
    }
    r
}

/// `first * inc^(start + i)` for `i < n`, in parallel runs, on the raw layer, whose
/// products end on a masked subtraction where ark's end on a branch. The positions are
/// public.
pub fn powers(first: Fr, inc: Fr, start: usize, n: usize) -> Locked<RawFr> {
    const RUN: usize = 1 << 12;
    let (first, inc) = (RawFr::from_fr(&first), RawFr::from_fr(&inc));
    let mut v = Locked::zeroed(n);
    v.par_chunks_mut(RUN).enumerate().for_each(|(c, run)| {
        let mut t = first.mul(pow_public(inc, (start + c * RUN) as u64));
        for x in run {
            *x = t;
            t = t.mul(inc);
        }
    });
    v
}

/// `k`'s parts as a device reads them, into `out`'s `DIMS * part_words` little-endian
/// words: [`GlvField::split_limbs`] of the standard form, each part's magnitude taken
/// under a mask and its sign in bit 31 of its top word.
pub fn split_words<F: GlvField>(k: &RawFr, out: &mut [u32]) {
    let parts = F::split_limbs(&k.mul(RawFr([1, 0, 0, 0])).0);
    let per = part_words::<F>();
    for d in 0..F::DIMS {
        let s = (parts[d] >> 127) as u128;
        let mag = (parts[d] as u128 ^ s).wrapping_sub(s);
        for i in 0..per {
            out[per * d + i] = (mag >> (32 * i)) as u32;
        }
        out[per * d + per - 1] |= (s as u32 & 1) << 31;
    }
}

/// Homogeneous `(X : Y : Z)` to affine, `Z = 0` the identity, for results whose
/// representative followed a secret: one inversion a chunk, the constant-time safegcd,
/// and raw products. Which outputs are the identity is the result's, public. On this
/// thread: a device engine's workers call it beside a pool that is in the CPU's ladders.
pub fn normalize<P: RawCurve>(v: &[[P::RF; 3]]) -> Vec<Affine<P>> {
    let one = <<P::RF as GlvField>::Norm as RawField>::ONE;
    let norm = |p: &[P::RF; 3]| {
        if p[2].is_zero() {
            one
        } else {
            p[2].norm()
        }
    };
    let mut out = vec![Affine::<P>::identity(); v.len()];
    let mut pre = Locked::with_capacity(v.len().min(1024));
    for (c, out) in v.chunks(1024).zip(out.chunks_mut(1024)) {
        pre.clear();
        let mut acc = one;
        for p in c {
            pre.push(acc);
            acc = acc.mul(norm(p));
        }
        let mut inv = acc.inv_ct();
        for ((p, pre), o) in c.iter().zip(pre.iter()).zip(out.iter_mut()).rev() {
            let z = p[2].inv_from_norm(inv.mul(*pre));
            inv = inv.mul(norm(p));
            if !p[2].is_zero() {
                *o = Affine::new_unchecked(P::field_back(p[0].mul(z)), P::field_back(p[1].mul(z)));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{AffineRepr, CurveGroup};
    use ark_ff::{Field, UniformRand};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_field::raw::{RawFq, RawFq2};
    use snarkrs_field::{g1, g2};

    /// The words are the split's parts, sign and magnitude, and the powers ark's.
    #[test]
    fn split_words_are_the_parts() {
        fn check<F: GlvField>(k: &Fr) {
            let per = part_words::<F>();
            let mut w = vec![0u32; F::DIMS * per];
            split_words::<F>(&RawFr::from_fr(k), &mut w);
            let parts = F::split(k);
            for d in 0..F::DIMS {
                let mut mag = 0u128;
                for i in 0..per {
                    mag |= u128::from(w[per * d + i]) << (32 * i);
                }
                let neg = mag >> (32 * per - 1) & 1 == 1;
                mag &= !(1u128 << (32 * per - 1));
                assert!(mag >> (F::PART_BITS - 1) == 0, "a part past its bits");
                let got = if neg { -(mag as i128) } else { mag as i128 };
                assert_eq!(got, parts[d], "part {d} of {k}");
            }
        }
        let mut rng = StdRng::seed_from_u64(0x5ec0);
        let mut ks = vec![
            Fr::from(0u64),
            Fr::from(1u64),
            -Fr::from(1u64),
            Fr::from(2u64),
        ];
        ks.extend((0..500).map(|_| Fr::rand(&mut rng)));
        for k in &ks {
            check::<RawFq>(k);
            check::<RawFq2>(k);
        }
        let (first, inc) = (Fr::rand(&mut rng), Fr::rand(&mut rng));
        let got = powers(first, inc, 4000, 5000);
        for i in [0usize, 1, 95, 96, 97, 4095, 4096, 4999] {
            assert_eq!(got[i].to_fr(), first * inc.pow([(4000 + i) as u64]));
        }
    }

    #[test]
    fn normalize_is_affine() {
        let mut rng = StdRng::seed_from_u64(0x5ec1);
        let g1s: Vec<_> = (0..2100)
            .map(|i| {
                let p = (g1::G1Affine::generator() * Fr::rand(&mut rng)).into_affine();
                let z = RawFq::from_fq(&snarkrs_field::Fq::rand(&mut rng));
                let (x, y) = g1::Config::raw_xy(&p);
                if i % 97 == 3 {
                    (
                        [RawFq::ZERO, RawFq::ONE, RawFq::ZERO],
                        g1::G1Affine::identity(),
                    )
                } else {
                    ([x.mul(z), y.mul(z), z], p)
                }
            })
            .collect();
        let raw: Vec<_> = g1s.iter().map(|p| p.0).collect();
        let want: Vec<_> = g1s.iter().map(|p| p.1).collect();
        assert_eq!(normalize::<g1::Config>(&raw), want);
        let g2s: Vec<_> = (0..1100)
            .map(|i| {
                let p = (g2::G2Affine::generator() * Fr::rand(&mut rng)).into_affine();
                let z = RawFq2::from_fq2(&snarkrs_field::Fq2::rand(&mut rng));
                let (x, y) = g2::Config::raw_xy(&p);
                if i % 97 == 3 {
                    (
                        [RawFq2::ZERO, RawFq2::ONE, RawFq2::ZERO],
                        g2::G2Affine::identity(),
                    )
                } else {
                    ([x.mul(z), y.mul(z), z], p)
                }
            })
            .collect();
        let raw: Vec<_> = g2s.iter().map(|p| p.0).collect();
        let want: Vec<_> = g2s.iter().map(|p| p.1).collect();
        assert_eq!(normalize::<g2::Config>(&raw), want);
    }
}
