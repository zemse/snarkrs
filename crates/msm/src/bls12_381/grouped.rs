//! An MSM over scalars that repeat values: each value's bases summed first, then one
//! Pippenger over the distinct values.
//!
//! `k P + k Q + k R` is `k (P + Q + R)`: a value that `n` scalars share costs `n - 1`
//! batched affine additions and one entry in the windows, where each scalar was an entry
//! of its own. A circuit's witness repeats values (js_16x16_d32's 138,292 nonzero entries
//! hold 23,994), and its ones are one value among them.
//!
//! [`Groups`] is the grouping of one scalar vector, which every MSM under those scalars
//! shares; [`msm_grouped_on`] is one MSM under it. What runs follows the scalar values, as
//! [`Work::Variable`] does, so neither belongs under [`Work::Constant`].

use ark_ec::short_weierstrass::Projective;
use ark_ff::Zero;
use rayon::prelude::*;
use snarkrs_field::bls12_381::fill::BucketFill;
use snarkrs_field::bls12_381::point::{glv_mul_x, Xyzz};
use snarkrs_field::bls12_381::Fr;
use snarkrs_field::mont::MontField;
use snarkrs_field::raw::RawField;

use super::{msm_scan, prescan, BasesView, Images, MsmCurve, Work, BATCH, RECODE_BITS};
#[cfg(test)]
use crate::groups::{distinct, GROUP_CAP};
use crate::wipe::Wiped;

/// The nonzero scalars of one vector by value, the ones among them: the grouping on
/// BLS12-381.
pub type Groups = crate::groups::Groups<Fr, false>;

/// The sum of each group's bases, its GLV image's x, and whether it is the identity.
struct Sums<P: MsmCurve> {
    xy: Wiped<[P::F; 2]>,
    images: Wiped<P::F>,
    infinity: Wiped<bool>,
}

/// Each group's sum of its bases, scalar `i`'s base being `bases[i - from]` and a scalar
/// below `from` having none.
/// Batched affine additions, a round a member: the groups of a task are of one length but
/// for the bases at infinity, so a round holds one addition a group.
fn sums<P: MsmCurve>(bases: BasesView<'_, P>, groups: &Groups, from: usize) -> Sums<P> {
    let n = groups.len();
    let mut xy: Wiped<[P::F; 2]> = vec![[P::F::ZERO; 2]; n].into();
    let mut images: Wiped<P::F> = vec![P::F::ZERO; n].into();
    let mut infinity: Wiped<bool> = vec![true; n].into();
    let mut parts = Vec::new();
    let (mut xy_rest, mut inf_rest) = (&mut xy[..], &mut infinity[..]);
    let mut im_rest = &mut images[..];
    for task in groups.tasks() {
        let (x, xr) = xy_rest.split_at_mut(task.len());
        let (m, mr) = im_rest.split_at_mut(task.len());
        let (i, ir) = inf_rest.split_at_mut(task.len());
        (xy_rest, im_rest, inf_rest) = (xr, mr, ir);
        parts.push((task, x, m, i));
    }
    parts
        .into_par_iter()
        .for_each(|(task, xy, images, infinity)| {
            let mut fill = BucketFill::<P>::new(task.len(), BATCH);
            let longest = groups.group(task.start).len();
            for k in 0..longest {
                for g in task.clone() {
                    let Some(&m) = groups.group(g).get(k) else {
                        break;
                    };
                    let Some(i) = (m as usize).checked_sub(from) else {
                        continue;
                    };
                    if !bases.infinity[i] {
                        fill.insert(g - task.start, bases.slot(2 * i));
                    }
                }
                // A round a member, or a group's next one finds its bucket busy.
                fill.settle();
            }
            for (b, ((xy, image), inf)) in xy.iter_mut().zip(images).zip(infinity).enumerate() {
                let p = match fill.bucket(b) {
                    (None, None) => continue,
                    (Some(p), None) => p,
                    (a, Some(side)) => {
                        let mut acc = *side;
                        if let Some([x, y]) = a {
                            acc.madd(x, y);
                        }
                        match affine::<P>(&acc) {
                            Some(p) => p,
                            None => continue,
                        }
                    }
                };
                *xy = p;
                *image = glv_mul_x::<P>(p[0]);
                *inf = false;
            }
        });
    Sums {
        xy,
        images,
        infinity,
    }
}

/// `p` as raw affine coordinates, `None` for the identity.
fn affine<P: MsmCurve>(p: &Xyzz<P::F>) -> Option<[P::F; 2]> {
    if p.is_zero() {
        return None;
    }
    Some([p.x.mul(p.zz.inv_ct()), p.y.mul(p.zzz.inv_ct())])
}

/// `sum_i scalars[i] * bases[i - from]` over the scalars `groups` was made of, from scalar
/// `from` on, planned for `threads` threads as [`super::msm_view_on`]: the same point as
/// that MSM over `scalars[from..]`. `None` where `bases` holds the IFMA fill's rows and
/// not the coordinates the sums are made of.
pub fn msm_grouped_on<P: MsmCurve>(
    bases: BasesView<'_, P>,
    groups: &Groups,
    from: usize,
    threads: usize,
) -> Option<Projective<P>> {
    if !bases.rows.is_empty() {
        return None;
    }
    if groups.is_empty() {
        return Some(Projective::zero());
    }
    let sums = sums(bases, groups, from);
    let view = BasesView {
        xy: &sums.xy,
        images: Some(Images {
            lo: &sums.images,
            hi: &[],
            split: groups.len(),
        }),
        infinity: &sums.infinity,
        rows: &[],
        public: false,
    };
    let scan = prescan(view, &groups.values, Work::Variable);
    Some(msm_scan(
        view,
        &scan,
        RECODE_BITS - 1,
        Work::Variable,
        threads,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::{msm_view_on, Bases};
    use super::*;
    use ark_ec::short_weierstrass::Affine;
    use ark_ec::{AdditiveGroup, CurveGroup, PrimeGroup};
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
    use snarkrs_field::bls12_381::{g1, g2};

    /// Points with one at infinity, an equal pair and an opposite pair among them, then
    /// the same points again, so a group can hold a point twice.
    fn points<P: MsmCurve<ScalarField = Fr>>(n: usize, rng: &mut impl Rng) -> Vec<Affine<P>> {
        let g = Projective::<P>::generator() * Fr::rand(rng);
        let mut acc = g;
        let mut v: Vec<Projective<P>> = (0..n.div_ceil(2))
            .map(|_| {
                acc += g;
                acc.double_in_place();
                acc
            })
            .collect();
        if n > 20 {
            v[3] = Projective::zero();
            v[5] = v[4];
            v[7] = -v[6];
        }
        v.extend_from_within(..n / 2);
        Projective::normalize_batch(&v)
    }

    /// Scalar vectors a witness can be: repeats of a few values with zeros and ones, all
    /// distinct, one value, bits, all ones, all zeros, and a run longer than a task.
    fn witnesses(n: usize, rng: &mut impl Rng) -> Vec<(&'static str, Vec<Fr>)> {
        let pool: Vec<Fr> = (0..n.div_ceil(6)).map(|_| Fr::rand(rng)).collect();
        let v = Fr::rand(rng);
        vec![
            (
                "repeats",
                (0..n)
                    .map(|_| match rng.gen_range(0..10) {
                        0 => Fr::from(0u64),
                        1 => Fr::from(1u64),
                        2 => -Fr::from(1u64),
                        _ => pool[rng.gen_range(0..pool.len())],
                    })
                    .collect(),
            ),
            ("distinct", (0..n).map(|_| Fr::rand(rng)).collect()),
            ("one value", vec![v; n]),
            ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
            ("ones", vec![Fr::from(1u64); n]),
            ("zeros", vec![Fr::from(0u64); n]),
            (
                "a long run",
                (0..n)
                    .map(|i| if i % 5 == 0 { Fr::rand(rng) } else { v })
                    .collect(),
            ),
        ]
    }

    fn case<P: MsmCurve<ScalarField = Fr>>(n: usize, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let b = points::<P>(n, &mut rng);
        for images in [true, false] {
            let bases = Bases::<P>::build(&[&b], false, images);
            for (name, s) in witnesses(n, &mut rng) {
                assert!(Groups::of(&s, |_, _| false).is_none());
                let groups = Groups::of(&s, |members, groups| {
                    members == s.iter().filter(|x| !x.is_zero()).count() && groups <= members
                })
                .unwrap();
                assert_eq!(groups.members(), s.iter().filter(|x| !x.is_zero()).count());
                assert!((0..groups.len()).all(|g| {
                    let m = groups.group(g);
                    !m.is_empty()
                        && m.len() <= GROUP_CAP
                        && m.iter().all(|&i| s[i as usize] == groups.values[g])
                }));
                for from in [0, 1, n / 3] {
                    let view = bases.view(0..n - from);
                    let want = msm_view_on(view, &s[from..], Work::Variable, 3);
                    let got = msm_grouped_on(view, &groups, from, 3).unwrap();
                    assert_eq!(got, want, "{name} n {n} from {from} images {images}");
                }
            }
        }
    }

    #[test]
    fn grouped_matches_plain_g1() {
        for (n, seed) in [(1, 1), (2, 2), (40, 3), (1000, 4), (40_000, 5)] {
            case::<g1::Config>(n, seed);
        }
    }

    #[test]
    fn grouped_matches_plain_g2() {
        for (n, seed) in [(1, 6), (40, 7), (3000, 8), (20_000, 9)] {
            case::<g2::Config>(n, seed);
        }
    }

    /// The count a short vector is asked about first is its distinct values', or one less.
    #[test]
    fn distinct_counts_low_limbs() {
        assert_eq!(distinct(&[]), 0);
        let keys = [7, 0, 7, u64::MAX, 3, 3, 3, 1 << 63, 0];
        let entries: Vec<(u64, u32)> = keys.iter().map(|&k| (k, 0)).collect();
        assert_eq!(distinct(&entries), 4);
        let mut rng = StdRng::seed_from_u64(11);
        for (name, s) in witnesses(1000, &mut rng) {
            let live: Vec<Fr> = s.into_iter().filter(|x| !x.is_zero()).collect();
            let entries: Vec<(u64, u32)> = live.iter().map(|x| (x.0 .0[0], 0)).collect();
            let mut values = live.clone();
            values.sort();
            values.dedup();
            assert_eq!(distinct(&entries), values.len(), "{name}");
        }
    }

    /// Bases whose sum is the identity take their group out of the windows.
    #[test]
    fn a_sum_at_infinity_is_dropped() {
        let mut rng = StdRng::seed_from_u64(10);
        let p = (Projective::<g1::Config>::generator() * Fr::rand(&mut rng)).into_affine();
        let b = [p, -p, p, -p, p];
        let bases = Bases::<g1::Config>::build(&[&b], false, true);
        let k = Fr::rand(&mut rng);
        let groups = Groups::of(&[k; 5], |_, _| true).unwrap();
        let Sums { infinity, .. } = sums(bases.view(0..4), &groups, 1);
        assert_eq!(&infinity[..], &[true]);
        assert_eq!(msm_grouped_on(bases.all(), &groups, 0, 1).unwrap(), p * k);
    }
}
