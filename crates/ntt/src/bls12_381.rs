//! The BLS12-381 coset transform: evaluations on the domain to evaluations on snarkjs' odd
//! coset, on `snarkrs_field::bls12_381::raw`'s branch-free `Fr`.
//!
//! Fresh for this curve; BN254's transforms above are untouched. One vector goes through a
//! decimation-in-frequency inverse (natural in, bit-reversed out), the coset scale
//! `shift^i / n` applied in that bit-reversed order, and a decimation-in-time forward
//! (bit-reversed in, natural out), so no permutation is ever paid. The last
//! `log BLOCK` passes of the inverse, the scale and the first `log BLOCK` passes of the
//! forward all work on the same contiguous `BLOCK`-element pieces, so they run fused, one
//! cache-resident piece per task; only the remaining wide passes stream the whole vector.
//!
//! The roots are [`DomainOf`]'s, `5^t` squared down as snarkjs takes them, not ark's, unless
//! the domain is [`DomainOf::gnark`]'s. [`CosetNtt::coset_to_coefficients`] is the inverse
//! half on its own, coset evaluations to bit-reversed coefficients, for a gnark key's H.
//!
//! On x86_64 with AVX-512 IFMA, domains of 64 elements and more run `ifma`'s kernels
//! instead, which leave the same values to the bit.

use rayon::prelude::*;
use snarkrs_field::bls12_381::raw::{fr_slice_as_raw_mut, RawFr};
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{DomainOf, Field};

#[cfg(target_arch = "x86_64")]
mod ifma;

/// Elements a fused piece holds: 16 Ki `Fr`, 512 KiB, inside a performance core's L2 share.
const BLOCK: usize = 1 << 14;

/// Butterflies per task in a wide pass.
const GRAIN: usize = 1 << 11;

/// Twiddles and the coset table for one domain and shift.
pub struct CosetNtt {
    n: usize,
    /// `w^k` for `k <= n / 2`. The inverse reads it mirrored, `w^-k = -w^(n/2 - k)`, and
    /// takes the sign by swapping the difference it multiplies.
    tw: Vec<RawFr>,
    /// Position `p` holds `shift^bitrev(p) / n`: the coset scale in the order the inverse
    /// leaves the coefficients.
    coset: Split,
    /// Position `p` holds `factor * shift^-bitrev(p) / n`, from [`CosetNtt::with_coefficients`]
    /// only; empty otherwise.
    back: Split,
    /// Whether [`CosetNtt::with_coefficients`] built this.
    coefficients: bool,
    /// `Some` where the IFMA kernels run, see `ifma`; `coset` and `back` are then empty,
    /// their contents in its tables.
    #[cfg(target_arch = "x86_64")]
    ifma: Option<ifma::Ifma>,
}

/// A table of `scale * shift^bitrev(p)` as two factors: position `p = h * block + l` takes
/// `lo[l] * hi[h]`, `block = min(n, BLOCK)`, so `lo[l] = scale * (shift^(n / block))^bitrev(l)`
/// and `hi[h] = shift^bitrev(h)`. `block + n / block` entries where the table was `n`.
#[derive(Default)]
struct Split {
    lo: Vec<RawFr>,
    hi: Vec<RawFr>,
}

impl Split {
    fn new(n: usize, shift: Fr, scale: RawFr) -> Self {
        let block = BLOCK.min(n);
        Split {
            lo: bitrev_scaled(&powers(shift.pow([(n / block) as u64]), block), scale),
            hi: bitrev_scaled(&powers(shift, n / block), RawFr::ONE),
        }
    }

    /// `x *= lo[l] * hi[h]` over piece `h`. `hi[0]` is one.
    #[inline]
    fn scale(&self, piece: &mut [RawFr], h: usize) {
        if h == 0 {
            for (x, s) in piece.iter_mut().zip(&self.lo) {
                *x = x.mul(*s);
            }
            return;
        }
        let c = self.hi[h];
        for (x, s) in piece.iter_mut().zip(&self.lo) {
            *x = x.mul(*s).mul(c);
        }
    }
}

/// `pw[bitrev(p)] * scale` at each position `p`.
fn bitrev_scaled(pw: &[RawFr], scale: RawFr) -> Vec<RawFr> {
    let n = pw.len();
    let log = n.trailing_zeros();
    (0..n)
        .into_par_iter()
        .map(|p| {
            let i = if log == 0 {
                0
            } else {
                p.reverse_bits() >> (usize::BITS - log)
            };
            pw[i].mul(scale)
        })
        .collect()
}

fn powers(base: Fr, n: usize) -> Vec<RawFr> {
    let mut out = vec![RawFr::ZERO; n];
    let chunk = 1 << 12;
    out.par_chunks_mut(chunk).enumerate().for_each(|(c, part)| {
        let b = RawFr::from_fr(&base);
        let mut x = RawFr::from_fr(&base.pow([(c * chunk) as u64]));
        for o in part {
            *o = x;
            x = x.mul(b);
        }
    });
    out
}

impl CosetNtt {
    /// Tables for `domain` and the coset `shift`.
    pub fn new(domain: &DomainOf<Bls12_381>, shift: Fr) -> Self {
        Self::build(domain, shift, None, true)
    }

    /// [`Self::new`] with the table [`Self::coset_to_coefficients`] needs, which multiplies
    /// every coefficient by `factor` on the way.
    pub fn with_coefficients(domain: &DomainOf<Bls12_381>, shift: Fr, factor: Fr) -> Self {
        Self::build(domain, shift, Some(factor), true)
    }

    /// [`Self::new`] or [`Self::with_coefficients`] that never uses the IFMA kernels.
    pub fn scalar(domain: &DomainOf<Bls12_381>, shift: Fr, factor: Option<Fr>) -> Self {
        Self::build(domain, shift, factor, false)
    }

    /// Whether the IFMA kernels run this transform.
    pub fn uses_ifma(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            self.ifma.is_some()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Whether this machine runs a domain of `n` on the IFMA kernels.
    fn vectorised(n: usize) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            n >= ifma::MIN && ifma::available()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = n;
            false
        }
    }

    fn build(domain: &DomainOf<Bls12_381>, shift: Fr, factor: Option<Fr>, vector: bool) -> Self {
        let n = domain.size();
        let vector = vector && Self::vectorised(n);
        let tw = powers(domain.group_gen(), n / 2 + 1);
        let scale = RawFr::from_fr(&domain.size_inv());
        let back = factor.map(|factor| {
            let shift_inv = shift.inverse().expect("a coset shift is nonzero");
            (shift_inv, RawFr::from_fr(&(domain.size_inv() * factor)))
        });
        #[cfg(target_arch = "x86_64")]
        if vector {
            // The kernels take the tables whole and keep them in their own form.
            let coset = bitrev_scaled(&powers(shift, n), scale);
            let back = back.map_or_else(Vec::new, |(s, k)| bitrev_scaled(&powers(s, n), k));
            return CosetNtt {
                n,
                ifma: Some(ifma::Ifma::new(&tw[..n / 2], &coset, &back)),
                tw,
                coset: Split::default(),
                back: Split::default(),
                coefficients: factor.is_some(),
            };
        }
        let _ = vector;
        CosetNtt {
            n,
            tw,
            coset: Split::new(n, shift, scale),
            back: back.map_or_else(Split::default, |(s, k)| Split::new(n, s, k)),
            coefficients: factor.is_some(),
            #[cfg(target_arch = "x86_64")]
            ifma: None,
        }
    }

    pub fn size(&self) -> usize {
        self.n
    }

    /// Evaluations on the domain to evaluations on the coset, in place, natural order.
    pub fn intt_coset_ntt(&self, v: &mut [Fr]) {
        assert_eq!(v.len(), self.n, "vector length is not the domain size");
        let v = fr_slice_as_raw_mut(v);
        let n = self.n;
        #[cfg(target_arch = "x86_64")]
        if let Some(x) = &self.ifma {
            return x.intt_coset_ntt(v);
        }
        if n == 1 {
            v[0] = v[0].mul(self.coset.lo[0]);
            return;
        }
        let block = BLOCK.min(n);
        // Wide inverse passes, len = n down to 2 * block.
        let mut len = n;
        while len > block {
            dif_pass(v, &self.tw, n, len);
            len /= 2;
        }
        v.par_chunks_mut(block).enumerate().for_each(|(k, piece)| {
            dif_local(piece, &self.tw, n);
            self.coset.scale(piece, k);
            dit_local(piece, &self.tw, n);
        });
        let mut len = 2 * block;
        while len <= n {
            dit_pass(v, &self.tw, n, len);
            len *= 2;
        }
    }

    /// Evaluations on the coset, natural order, to `factor` times the coefficients of the
    /// polynomial they interpolate, in place, in bit-reversed order: the decimation-in-
    /// frequency inverse and the coset scale of [`Self::intt_coset_ntt`] without the forward
    /// transform. Needs a transform from [`Self::with_coefficients`].
    pub fn coset_to_coefficients(&self, v: &mut [Fr]) {
        assert_eq!(v.len(), self.n, "vector length is not the domain size");
        assert!(self.coefficients, "built without with_coefficients");
        let v = fr_slice_as_raw_mut(v);
        let n = self.n;
        #[cfg(target_arch = "x86_64")]
        if let Some(x) = &self.ifma {
            return x.coset_to_coefficients(v);
        }
        let block = BLOCK.min(n);
        let mut len = n;
        while len > block {
            dif_pass(v, &self.tw, n, len);
            len /= 2;
        }
        v.par_chunks_mut(block).enumerate().for_each(|(k, piece)| {
            dif_local(piece, &self.tw, n);
            self.back.scale(piece, k);
        });
    }

    /// The forward transform alone, natural order in and out, for tests: the local and wide
    /// decimation-in-time passes after a bit-reversal.
    pub fn ntt(&self, v: &mut [Fr]) {
        assert_eq!(v.len(), self.n);
        let n = self.n;
        let log = n.trailing_zeros();
        if n == 1 {
            return;
        }
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - log);
            if i < j {
                v.swap(i, j);
            }
        }
        let v = fr_slice_as_raw_mut(v);
        let block = BLOCK.min(n);
        v.par_chunks_mut(block)
            .for_each(|piece| dit_local(piece, &self.tw, n));
        let mut len = 2 * block;
        while len <= n {
            dit_pass(v, &self.tw, n, len);
            len *= 2;
        }
    }
}

/// The evaluations on `domain` of `sum_i factor v[i] (shift x)^i`, natural order in and
/// out: the coefficients' coset scale and the forward transform, with no inverse in front.
/// `zkey verify`'s H check takes it at `shift = w_2n`, the odd coset its H bases sit on.
///
/// The coefficients are scaled where they are, gathered in bit-reversed order and
/// transformed by the decimation-in-time passes, on the IFMA kernels where
/// [`CosetNtt::new`] would take them.
pub fn coset_ntt(domain: &DomainOf<Bls12_381>, shift: Fr, factor: Fr, mut v: Vec<Fr>) -> Vec<Fr> {
    let n = domain.size();
    assert_eq!(v.len(), n, "vector length is not the domain size");
    let chunk = 1 << 12;
    fr_slice_as_raw_mut(&mut v)
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(c, part)| {
            let b = RawFr::from_fr(&shift);
            let mut x = RawFr::from_fr(&(factor * shift.pow([(c * chunk) as u64])));
            for o in part {
                *o = o.mul(x);
                x = x.mul(b);
            }
        });
    let log = n.trailing_zeros();
    let mut out: Vec<Fr> = (0..n)
        .into_par_iter()
        .map(|p| {
            v[if log == 0 {
                0
            } else {
                p.reverse_bits() >> (usize::BITS - log)
            }]
        })
        .collect();
    drop(v);
    let raw = fr_slice_as_raw_mut(&mut out);
    let tw = powers(domain.group_gen(), n / 2);
    #[cfg(target_arch = "x86_64")]
    if CosetNtt::vectorised(n) {
        ifma::Ifma::forward(&tw).ntt(raw);
        return out;
    }
    let block = BLOCK.min(n);
    raw.par_chunks_mut(block)
        .for_each(|piece| dit_local(piece, &tw, n));
    let mut len = 2 * block;
    while len <= n {
        dit_pass(raw, &tw, n, len);
        len *= 2;
    }
    out
}

/// One inverse decimation-in-frequency pass over butterflies of span `len`, parallel, on
/// the forward table `tw` of `n / 2 + 1` twiddles read mirrored: `w^-k = -w^(n/2 - k)`.
fn dif_pass(v: &mut [RawFr], tw: &[RawFr], n: usize, len: usize) {
    let half = len / 2;
    let stride = n / len;
    v.par_chunks_mut(len).for_each(|blk| {
        let (lo, hi) = blk.split_at_mut(half);
        lo.par_chunks_mut(GRAIN)
            .zip(hi.par_chunks_mut(GRAIN))
            .enumerate()
            .for_each(|(g, (l, h))| {
                let j0 = g * GRAIN;
                for (j, (a, b)) in l.iter_mut().zip(h.iter_mut()).enumerate() {
                    let (x, y) = (*a, *b);
                    *a = x.add(y);
                    *b = y.sub(x).mul(tw[n / 2 - (j0 + j) * stride]);
                }
            });
    });
}

/// One decimation-in-time pass over butterflies of span `len`, parallel.
fn dit_pass(v: &mut [RawFr], tw: &[RawFr], n: usize, len: usize) {
    let half = len / 2;
    let stride = n / len;
    v.par_chunks_mut(len).for_each(|blk| {
        let (lo, hi) = blk.split_at_mut(half);
        lo.par_chunks_mut(GRAIN)
            .zip(hi.par_chunks_mut(GRAIN))
            .enumerate()
            .for_each(|(g, (l, h))| {
                let j0 = g * GRAIN;
                for (j, (a, b)) in l.iter_mut().zip(h.iter_mut()).enumerate() {
                    let t = b.mul(tw[(j0 + j) * stride]);
                    let x = *a;
                    *a = x.add(t);
                    *b = x.sub(t);
                }
            });
    });
}

/// The inverse decimation-in-frequency passes of span `piece.len()` down to 2, serial, with
/// the twiddles of the full transform of size `n` read as [`dif_pass`] reads them.
fn dif_local(piece: &mut [RawFr], tw: &[RawFr], n: usize) {
    let mut len = piece.len();
    while len >= 2 {
        let half = len / 2;
        let stride = n / len;
        for blk in piece.chunks_exact_mut(len) {
            let (lo, hi) = blk.split_at_mut(half);
            for (j, (a, b)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                let (x, y) = (*a, *b);
                *a = x.add(y);
                *b = y.sub(x).mul(tw[n / 2 - j * stride]);
            }
        }
        len /= 2;
    }
}

/// The decimation-in-time passes of span 2 up to `piece.len()`, serial.
fn dit_local(piece: &mut [RawFr], tw: &[RawFr], n: usize) {
    let mut len = 2;
    while len <= piece.len() {
        let half = len / 2;
        let stride = n / len;
        for blk in piece.chunks_exact_mut(len) {
            let (lo, hi) = blk.split_at_mut(half);
            for (j, (a, b)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                let t = b.mul(tw[j * stride]);
                let x = *a;
                *a = x.add(t);
                *b = x.sub(t);
            }
        }
        len *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::PrimeField;

    fn pseudo(n: usize, seed: u64) -> Vec<Fr> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                let mut b = [0u8; 64];
                for c in b.chunks_mut(8) {
                    x = x.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = x;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    c.copy_from_slice(&(z ^ (z >> 31)).to_le_bytes());
                }
                Fr::from_le_bytes_mod_order(&b)
            })
            .collect()
    }

    /// Radix-2 on ark's `Fr`, natural order: `v[i] <- sum_j v[j] w^(ij)`.
    fn reference_ntt(v: &mut [Fr], w: Fr) {
        let n = v.len();
        let log = n.trailing_zeros();
        if n <= 1 {
            return;
        }
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - log);
            if i < j {
                v.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let wm = w.pow([(n / (2 * half)) as u64]);
            for blk in v.chunks_mut(2 * half) {
                let mut x = Fr::from(1u64);
                for k in 0..half {
                    let t = blk[half + k] * x;
                    blk[half + k] = blk[k] - t;
                    blk[k] += t;
                    x *= wm;
                }
            }
            half *= 2;
        }
    }

    /// Against the definition on small domains, and against a plain radix-2 reference on
    /// domains past [`BLOCK`], where the wide passes run.
    #[test]
    fn coset_transform_matches_the_definition() {
        for log in [0u32, 1, 2, 3, 5, 8, 15, 17] {
            let d = DomainOf::<Bls12_381>::new(1 << log).unwrap();
            let shift = d.proving_coset_shift().unwrap();
            let t = CosetNtt::new(&d, shift);
            let n = d.size();
            if !t.uses_ifma() {
                assert_eq!(t.tw.len(), n / 2 + 1);
                assert_eq!(t.coset.lo.len(), n.min(BLOCK));
                assert_eq!(t.coset.hi.len(), n / n.min(BLOCK));
            }
            let input = pseudo(n, log as u64);
            let mut want = input.clone();
            reference_ntt(&mut want, d.group_gen_inv());
            let mut x = d.size_inv();
            for c in want.iter_mut() {
                *c *= x;
                x *= shift;
            }
            reference_ntt(&mut want, d.group_gen());
            let mut got = input.clone();
            t.intt_coset_ntt(&mut got);
            assert_eq!(got, want, "coset 2^{log}");
            if log <= 5 {
                // and the reference against the definition
                let coef = pseudo(n, 99);
                let eval = |x: Fr| coef.iter().rev().fold(Fr::from(0u64), |acc, c| acc * x + c);
                let mut f = coef.clone();
                t.ntt(&mut f);
                for (i, got) in f.iter().enumerate() {
                    assert_eq!(*got, eval(d.group_gen().pow([i as u64])), "ntt 2^{log} {i}");
                }
            }
            let mut f = input.clone();
            let mut r = input;
            t.ntt(&mut f);
            reference_ntt(&mut r, d.group_gen());
            assert_eq!(f, r, "ntt 2^{log}");
        }
    }

    /// [`coset_ntt`] against the reference on the scaled coefficients, on every domain
    /// size to 2^20 (below the IFMA kernels' smallest, one block, each shape of wide sweep)
    /// and both root conventions, with edge vectors.
    #[test]
    fn coset_ntt_matches_the_reference() {
        for log in 0..=20u32 {
            for d in [
                DomainOf::<Bls12_381>::new(1 << log).unwrap(),
                DomainOf::<Bls12_381>::gnark(1 << log).unwrap(),
            ] {
                let n = d.size();
                let shift = d.proving_coset_shift().unwrap();
                let factor = -Fr::from(2u64);
                for (which, coef) in [
                    pseudo(n, 31 + log as u64),
                    vec![Fr::from(0u64); n],
                    vec![-Fr::from(1u64); n],
                ]
                .into_iter()
                .enumerate()
                {
                    if log > 12 && which > 0 && log % 4 != 0 {
                        continue;
                    }
                    let mut want = coef.clone();
                    let mut x = factor;
                    for c in want.iter_mut() {
                        *c *= x;
                        x *= shift;
                    }
                    reference_ntt(&mut want, d.group_gen());
                    assert_eq!(coset_ntt(&d, shift, factor, coef), want, "2^{log} {which}");
                }
            }
        }
    }

    /// Coefficients evaluated on the coset by the reference come back, scaled and in
    /// bit-reversed order, on gnark's domain as on snarkjs'.
    #[test]
    fn coset_to_coefficients_inverts_a_coset_evaluation() {
        for log in [0u32, 1, 2, 3, 5, 8, 15, 17] {
            for d in [
                DomainOf::<Bls12_381>::new(1 << log).unwrap(),
                DomainOf::<Bls12_381>::gnark(1 << log).unwrap(),
            ] {
                let shift = d.proving_coset_shift().unwrap();
                let factor = Fr::from(77u64);
                let t = CosetNtt::with_coefficients(&d, shift, factor);
                let n = d.size();
                let coef = pseudo(n, 5 + log as u64);
                // P(shift w^i) = sum_j (c_j shift^j) w^ij
                let mut v = coef.clone();
                let mut x = Fr::from(1u64);
                for c in v.iter_mut() {
                    *c *= x;
                    x *= shift;
                }
                reference_ntt(&mut v, d.group_gen());
                t.coset_to_coefficients(&mut v);
                for (p, got) in v.iter().enumerate() {
                    let j = if log == 0 {
                        0
                    } else {
                        p.reverse_bits() >> (usize::BITS - log)
                    };
                    assert_eq!(*got, coef[j] * factor, "2^{log} position {p}");
                }
            }
        }
    }
    /// The transforms `new` picks against the scalar ones, bit for bit, on every domain
    /// size to 2^20: below the IFMA kernels' smallest, one block, and each shape of wide
    /// sweep. Edge vectors too, all zero and all `r - 1`.
    #[test]
    fn vector_transforms_match_scalar() {
        for log in 0..=20u32 {
            for (which, d) in [
                DomainOf::<Bls12_381>::new(1 << log).unwrap(),
                DomainOf::<Bls12_381>::gnark(1 << log).unwrap(),
            ]
            .into_iter()
            .enumerate()
            {
                if which == 1 && log > 12 && log % 4 != 0 {
                    continue;
                }
                let shift = d.proving_coset_shift().unwrap();
                let factor = Fr::from(77u64);
                let fast = CosetNtt::with_coefficients(&d, shift, factor);
                let slow = CosetNtt::scalar(&d, shift, Some(factor));
                assert!(!slow.uses_ifma());
                let n = d.size();
                let inputs = [
                    pseudo(n, 31 + log as u64),
                    vec![Fr::from(0u64); n],
                    vec![-Fr::from(1u64); n],
                ];
                for (k, input) in inputs.iter().enumerate() {
                    let (mut got, mut want) = (input.clone(), input.clone());
                    fast.intt_coset_ntt(&mut got);
                    slow.intt_coset_ntt(&mut want);
                    assert!(got == want, "coset 2^{log} domain {which} input {k}");
                    let (mut got, mut want) = (input.clone(), input.clone());
                    fast.coset_to_coefficients(&mut got);
                    slow.coset_to_coefficients(&mut want);
                    assert!(got == want, "back 2^{log} domain {which} input {k}");
                }
            }
        }
    }
}
