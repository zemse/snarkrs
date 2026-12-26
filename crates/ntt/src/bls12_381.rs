//! The BLS12-381 coset transform: evaluations on the domain to evaluations on snarkjs' odd
//! coset, on `snarkrs_field::bls12_381::raw`'s branch-free `Fr`.
//!
//! Fresh for this curve; BN254's transforms above are untouched. One vector goes through a
//! decimation-in-frequency inverse (natural in, bit-reversed out), the coset scale
//! `shift^i / n` applied in that bit-reversed order, and a decimation-in-time forward
//! (bit-reversed in, natural out), so no permutation is ever paid. The passes are a tree
//! (`Twiddles::node`): a run of the vector takes the inverse's two widest passes as one
//! trip, hands its four quarters on as runs of their own and takes the forward's two widest
//! on the way back, and a run of one leaf, 1 or 2 Ki elements, takes every pass that is
//! left of the inverse, the scale and the same passes of the forward while it sits in L1.
//!
//! The roots are [`Domain`]'s, `5^t` squared down as snarkjs takes them, not ark's, unless
//! the domain is [`Domain::gnark`]'s. [`CosetNtt::coset_to_coefficients`] is the inverse
//! half on its own, coset evaluations to bit-reversed coefficients, for a gnark key's H.
//!
//! On x86_64 with AVX-512 IFMA, domains of 64 elements and more run `ifma`'s kernels
//! instead, which leave the same values to the bit.
//!
//! [`CosetNtt::coset_to_coefficients`]: crate::bls12_381::CosetNtt::coset_to_coefficients

use rayon::prelude::*;
use snarkrs_field::bls12_381::raw::{fr_slice_as_raw_mut, RawFr};
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::pages::zeroed;
use snarkrs_field::{Domain, Field};

#[cfg(target_arch = "x86_64")]
mod ifma;

/// A leaf holds `2^LEAF_LOG` elements or twice that, whichever leaves an even number of
/// levels above it: 32 or 64 KiB of `Fr`, inside a performance core's L1d.
const LEAF_LOG: u32 = 10;

/// Quads per task in a level's pass.
const GRAIN: usize = 1 << 12;

/// The leaf of a domain of `n`: `n` itself to 2^11, a serial transform.
fn leaf_len(n: usize) -> usize {
    let log = n.trailing_zeros();
    if log <= LEAF_LOG + 1 {
        n
    } else {
        1 << (LEAF_LOG + (log - LEAF_LOG) % 2)
    }
}

/// Twiddles and the coset table for one domain and shift.
pub struct CosetNtt {
    n: usize,
    tw: Twiddles,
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

/// The twiddles of one domain, and the tree of passes that reads them.
struct Twiddles {
    /// Elements a leaf of the tree holds, [`leaf_len`]'s.
    leaf: usize,
    /// `w^k` for `k <= n / 2`. The inverse reads it mirrored, `w^-k = -w^(n/2 - k)`, and
    /// takes the sign by swapping the difference it multiplies.
    full: Vec<RawFr>,
    /// `packed[i]` is the table of the transform of `leaf * 4^i` elements, `full` at a
    /// stride, for every such size under `n`: a level's passes read their twiddles side by
    /// side. A third of `full` in all.
    packed: Vec<Vec<RawFr>>,
}

impl Twiddles {
    /// `packed` false leaves the tree's tables out, for the IFMA kernels' own.
    fn new(n: usize, root: Fr, packed: bool) -> Self {
        let full = powers(root, n / 2 + 1);
        let leaf = leaf_len(n);
        let sizes = (0..)
            .map(|i| leaf << (2 * i))
            .take_while(|len| packed && *len < n);
        let packed = sizes
            .map(|len| full.par_iter().step_by(n / len).copied().collect())
            .collect();
        Twiddles { leaf, full, packed }
    }

    /// The table of the transform of `len` elements, a leaf's or a level's.
    fn table(&self, len: usize) -> &[RawFr] {
        match self
            .packed
            .get((len / self.leaf).trailing_zeros() as usize / 2)
        {
            Some(t) => t,
            None => &self.full,
        }
    }

    /// One node of the tree over `v`, an aligned run of the vector that starts at leaf `h`.
    /// A run of one leaf is `leaf`'s. A longer one takes the inverse's two passes of span
    /// `v.len()` and half of it (`DOWN`), then its four quarters as nodes of their own, in
    /// parallel, then the forward's two passes of the same spans (`UP`). So only the root's
    /// passes hold the whole vector up, a run stays with the cores that took it from its
    /// first pass down to its last one up, and nothing is larger than a leaf's work or a
    /// pass's [`GRAIN`] when a slow core takes it.
    fn node<const DOWN: bool, const UP: bool, F>(&self, v: &mut [RawFr], h: usize, leaf: &F)
    where
        F: Fn(&mut [RawFr], usize) + Sync,
    {
        if v.len() == self.leaf {
            return leaf(v, h);
        }
        let t = self.table(v.len());
        if DOWN {
            quad_dif(v, t);
        }
        let step = v.len() / 4 / self.leaf;
        let [v0, v1, v2, v3] = strips(v);
        rayon::join(
            || {
                rayon::join(
                    || self.node::<DOWN, UP, F>(v0, h, leaf),
                    || self.node::<DOWN, UP, F>(v1, h + step, leaf),
                )
            },
            || {
                rayon::join(
                    || self.node::<DOWN, UP, F>(v2, h + 2 * step, leaf),
                    || self.node::<DOWN, UP, F>(v3, h + 3 * step, leaf),
                )
            },
        );
        if UP {
            quad_dit(v, t);
        }
    }

    /// The forward transform, bit-reversed order in and natural order out.
    fn forward(&self, v: &mut [RawFr]) {
        let t = self.table(self.leaf);
        self.node::<false, true, _>(v, 0, &|piece, _| dit_leaf(piece, t));
    }
}

/// A table of `scale * shift^bitrev(p)` as two factors: position `p = h * block + l` takes
/// `lo[l] * hi[h]`, `block` the domain's leaf, so `lo[l] = scale * (shift^(n / block))^bitrev(l)`
/// and `hi[h] = shift^bitrev(h)`. `block + n / block` entries where the table was `n`.
#[derive(Default)]
struct Split {
    lo: Vec<RawFr>,
    hi: Vec<RawFr>,
}

impl Split {
    fn new(n: usize, shift: Fr, scale: RawFr) -> Self {
        let block = leaf_len(n);
        Split {
            lo: bitrev_scaled(&powers(shift.pow([(n / block) as u64]), block), scale),
            hi: bitrev_scaled(&powers(shift, n / block), RawFr::ONE),
        }
    }

    /// `hi[h]`, leaf `h`'s own factor, for [`dif_leaf`] to carry; none where it is one.
    #[inline]
    fn factor(&self, h: usize) -> Option<RawFr> {
        (h != 0).then(|| self.hi[h])
    }

    /// `x *= lo[l]` over a leaf.
    #[inline]
    fn scale(&self, piece: &mut [RawFr]) {
        for (x, s) in piece.iter_mut().zip(&self.lo) {
            *x = x.mul(*s);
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
    let mut out = zeroed::<RawFr>(n);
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
    pub fn new(domain: &Domain<Bls12_381>, shift: Fr) -> Self {
        Self::build(domain, shift, None, true)
    }

    /// [`Self::new`] with the table [`Self::coset_to_coefficients`] needs, which multiplies
    /// every coefficient by `factor` on the way.
    pub fn with_coefficients(domain: &Domain<Bls12_381>, shift: Fr, factor: Fr) -> Self {
        Self::build(domain, shift, Some(factor), true)
    }

    /// [`Self::new`] or [`Self::with_coefficients`] that never uses the IFMA kernels.
    pub fn scalar(domain: &Domain<Bls12_381>, shift: Fr, factor: Option<Fr>) -> Self {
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

    fn build(domain: &Domain<Bls12_381>, shift: Fr, factor: Option<Fr>, vector: bool) -> Self {
        let n = domain.size();
        let vector = vector && Self::vectorised(n);
        let tw = Twiddles::new(n, domain.group_gen(), !vector);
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
                ifma: Some(ifma::Ifma::new(&tw.full[..n / 2], &coset, &back)),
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
        #[cfg(target_arch = "x86_64")]
        if let Some(x) = &self.ifma {
            return x.intt_coset_ntt(v);
        }
        let t = self.tw.table(self.tw.leaf);
        self.tw.node::<true, true, _>(v, 0, &|piece, h| {
            dif_leaf(piece, t, self.coset.factor(h));
            self.coset.scale(piece);
            dit_leaf(piece, t);
        });
    }

    /// Evaluations on the coset, natural order, to `factor` times the coefficients of the
    /// polynomial they interpolate, in place, in bit-reversed order: the decimation-in-
    /// frequency inverse and the coset scale of [`Self::intt_coset_ntt`] without the forward
    /// transform. Needs a transform from [`Self::with_coefficients`].
    pub fn coset_to_coefficients(&self, v: &mut [Fr]) {
        assert_eq!(v.len(), self.n, "vector length is not the domain size");
        assert!(self.coefficients, "built without with_coefficients");
        let v = fr_slice_as_raw_mut(v);
        #[cfg(target_arch = "x86_64")]
        if let Some(x) = &self.ifma {
            return x.coset_to_coefficients(v);
        }
        let t = self.tw.table(self.tw.leaf);
        self.tw.node::<true, false, _>(v, 0, &|piece, h| {
            dif_leaf(piece, t, self.back.factor(h));
            self.back.scale(piece);
        });
    }

    /// The forward transform alone, natural order in and out, for tests: the tree's
    /// decimation-in-time half after a bit-reversal.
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
        // The IFMA kernels' build leaves the tree's tables out.
        #[cfg(target_arch = "x86_64")]
        if self.ifma.is_some() {
            return ifma::Ifma::forward(&self.tw.full[..n / 2]).ntt(v);
        }
        self.tw.forward(v);
    }
}

/// The evaluations on `domain` of `sum_i factor v[i] (shift x)^i`, natural order in and
/// out: the coefficients' coset scale and the forward transform, with no inverse in front.
/// `zkey verify`'s H check takes it at `shift = w_2n`, the odd coset its H bases sit on.
///
/// The coefficients are scaled where they are, gathered in bit-reversed order and
/// transformed by the tree's decimation-in-time half, on the IFMA kernels where
/// [`CosetNtt::new`] would take them.
pub fn coset_ntt(domain: &Domain<Bls12_381>, shift: Fr, factor: Fr, mut v: Vec<Fr>) -> Vec<Fr> {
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
    #[cfg(target_arch = "x86_64")]
    if CosetNtt::vectorised(n) {
        ifma::Ifma::forward(&powers(domain.group_gen(), n / 2)).ntt(raw);
        return out;
    }
    Twiddles::new(n, domain.group_gen(), true).forward(raw);
    out
}

/// A run's four quarters.
fn strips(v: &mut [RawFr]) -> [&mut [RawFr]; 4] {
    let q = v.len() / 4;
    let (lo, hi) = v.split_at_mut(2 * q);
    let (v0, v1) = lo.split_at_mut(q);
    let (v2, v3) = hi.split_at_mut(q);
    [v0, v1, v2, v3]
}

/// `f` over the quads of `v`'s four quarters, [`GRAIN`] of them a task, with the index of
/// each task's first quad.
fn quads(v: &mut [RawFr], f: impl Fn([&mut [RawFr]; 4], usize) + Sync) {
    let [v0, v1, v2, v3] = strips(v);
    if v0.len() <= GRAIN {
        return f([v0, v1, v2, v3], 0);
    }
    v0.par_chunks_mut(GRAIN)
        .zip(v1.par_chunks_mut(GRAIN))
        .zip(v2.par_chunks_mut(GRAIN))
        .zip(v3.par_chunks_mut(GRAIN))
        .enumerate()
        .for_each(|(g, (((a, b), c), d))| f([a, b, c, d], g * GRAIN));
}

/// The inverse decimation-in-frequency passes of span `v.len()` and half of it as one trip
/// over `v`, on `t`, the forward table of the transform of `v.len()` elements read mirrored:
/// `w^-k = -w^(len/2 - k)`, the sign taken by swapping the difference. Quad `j` is
/// `v[j + i * len / 4]`; the first pass pairs its elements 0 with 2 and 1 with 3, the second
/// 0 with 1 and 2 with 3. The four multiplies the two passes spend, half their loads and
/// stores.
fn quad_dif(v: &mut [RawFr], t: &[RawFr]) {
    let q = v.len() / 4;
    quads(v, |[y0, y1, y2, y3], j0| {
        let wa = t[q + 1..].iter().rev().skip(j0);
        let wb = t[1..=q].iter().rev().skip(j0);
        let wc = t[2..].iter().rev().step_by(2).skip(j0);
        let ys = y0.iter_mut().zip(y1).zip(y2).zip(y3);
        for ((((y0, y1), y2), y3), ((wa, wb), wc)) in ys.zip(wa.zip(wb).zip(wc)) {
            let (z0, z1, z2, z3) = (*y0, *y1, *y2, *y3);
            let a0 = z0.add(z2);
            let a2 = z2.sub(z0).mul(*wa);
            let a1 = z1.add(z3);
            let a3 = z3.sub(z1).mul(*wb);
            *y0 = a0.add(a1);
            *y1 = a1.sub(a0).mul(*wc);
            *y2 = a2.add(a3);
            *y3 = a3.sub(a2).mul(*wc);
        }
    });
}

/// The decimation-in-time passes of span half of `v.len()` and `v.len()`, [`quad_dif`]'s
/// mirror: the first pass pairs a quad's elements 0 with 1 and 2 with 3, the second 0 with
/// 2 and 1 with 3.
fn quad_dit(v: &mut [RawFr], t: &[RawFr]) {
    let q = v.len() / 4;
    quads(v, |[x0, x1, x2, x3], j0| {
        let wa = t.iter().step_by(2).skip(j0);
        let wb = t.iter().skip(j0);
        let wc = t[q..].iter().skip(j0);
        let xs = x0.iter_mut().zip(x1).zip(x2).zip(x3);
        for ((((x0, x1), x2), x3), ((wa, wb), wc)) in xs.zip(wa.zip(wb).zip(wc)) {
            let (t1, t3) = (x1.mul(*wa), x3.mul(*wa));
            let (a0, a1) = (x0.add(t1), x0.sub(t1));
            let (a2, a3) = (x2.add(t3), x2.sub(t3));
            let (t2, t3) = (a2.mul(*wb), a3.mul(*wc));
            *x0 = a0.add(t2);
            *x2 = a0.sub(t2);
            *x1 = a1.add(t3);
            *x3 = a1.sub(t3);
        }
    });
}

/// One inverse decimation-in-frequency pass of span `len` over a leaf, on its table `t`.
#[inline]
fn dif_pass(piece: &mut [RawFr], t: &[RawFr], len: usize) {
    let half = len / 2;
    let stride = piece.len() / len;
    for blk in piece.chunks_exact_mut(len) {
        let (lo, hi) = blk.split_at_mut(half);
        let tw = t.iter().rev().step_by(stride);
        for ((a, b), w) in lo.iter_mut().zip(hi.iter_mut()).zip(tw) {
            let (x, y) = (*a, *b);
            *a = x.add(y);
            *b = y.sub(x).mul(*w);
        }
    }
}

/// One decimation-in-time pass of span `len` over a leaf.
#[inline]
fn dit_pass(piece: &mut [RawFr], t: &[RawFr], len: usize) {
    let half = len / 2;
    let stride = piece.len() / len;
    for blk in piece.chunks_exact_mut(len) {
        let (lo, hi) = blk.split_at_mut(half);
        let tw = t.iter().step_by(stride);
        for ((a, b), w) in lo.iter_mut().zip(hi.iter_mut()).zip(tw) {
            let t = b.mul(*w);
            let x = *a;
            *a = x.add(t);
            *b = x.sub(t);
        }
    }
}

/// The inverse decimation-in-frequency passes of a leaf, span `piece.len()` down to 2, on
/// `t`, the table of the transform of its size read mirrored as [`quad_dif`] reads one, and
/// every element times `factor`. The spans 8, 4 and 2 go as one kernel over every aligned
/// run of eight ([`dif_tail`]).
///
/// The factor rides the multiplies the passes spend anyway. A pass multiplies the upper half
/// of each block by a twiddle, so the pass of span 16 takes its eight twiddles times the
/// factor and leaves the upper run of every sixteen scaled; the lower run's kernel takes
/// its three twiddles times the factor and multiplies the five values that meet none.
/// 5 multiplies a sixteen where a pass over the leaf spends 16.
fn dif_leaf(piece: &mut [RawFr], t: &[RawFr], factor: Option<RawFr>) {
    let m = piece.len();
    let mut len = m;
    while len > 16 || (m < 16 && len >= 2) {
        dif_pass(piece, t, len);
        len /= 2;
    }
    if m < 16 {
        debug_assert!(factor.is_none(), "a domain of one leaf has no leaf factor");
        return;
    }
    let w = [t[3 * m / 8], t[m / 4], t[m / 8]];
    let Some(c) = factor else {
        for run in piece.as_chunks_mut::<16>().0 {
            let (lo, hi) = run.split_at_mut(8);
            for (j, (a, b)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                let (x, y) = (*a, *b);
                *a = x.add(y);
                *b = y.sub(x).mul(t[m / 2 - j * (m / 16)]);
            }
            dif_tail(lo, w, w[1], None);
            dif_tail(hi, w, w[1], None);
        }
        return;
    };
    let wide: [RawFr; 8] = std::array::from_fn(|j| t[m / 2 - j * (m / 16)].mul(c));
    let scaled = w.map(|x| x.mul(c));
    for run in piece.as_chunks_mut::<16>().0 {
        let (lo, hi) = run.split_at_mut(8);
        for ((a, b), w) in lo.iter_mut().zip(hi.iter_mut()).zip(&wide) {
            let (x, y) = (*a, *b);
            *a = x.add(y);
            *b = y.sub(x).mul(*w);
        }
        dif_tail(lo, scaled, w[1], Some(c));
        dif_tail(hi, w, w[1], None);
    }
}

/// The inverse passes of span 8, 4 and 2 over one run of eight. Their twiddles are the
/// eighth roots, mirrored, `w` for the first pass and `w2` for the second, so seven of the
/// twelve multiplies the three passes would spend are by one and are not done. With `w`
/// times a factor and the factor as `c`, the run comes out times the factor.
#[inline(always)]
fn dif_tail(run: &mut [RawFr], w: [RawFr; 3], w2: RawFr, c: Option<RawFr>) {
    let x: &mut [RawFr; 8] = run.try_into().expect("a run of eight");
    let (mut u0, mut u4) = (x[0].add(x[4]), x[0].sub(x[4]));
    let (mut u1, u5) = (x[1].add(x[5]), x[5].sub(x[1]).mul(w[0]));
    let (mut u2, u6) = (x[2].add(x[6]), x[6].sub(x[2]).mul(w[1]));
    let (mut u3, u7) = (x[3].add(x[7]), x[7].sub(x[3]).mul(w[2]));
    if let Some(c) = c {
        (u0, u1, u2, u3, u4) = (u0.mul(c), u1.mul(c), u2.mul(c), u3.mul(c), u4.mul(c));
    }
    let (v0, v2) = (u0.add(u2), u0.sub(u2));
    let (v1, v3) = (u1.add(u3), u3.sub(u1).mul(w2));
    let (v4, v6) = (u4.add(u6), u4.sub(u6));
    let (v5, v7) = (u5.add(u7), u7.sub(u5).mul(w2));
    *x = [
        v0.add(v1),
        v0.sub(v1),
        v2.add(v3),
        v2.sub(v3),
        v4.add(v5),
        v4.sub(v5),
        v6.add(v7),
        v6.sub(v7),
    ];
}

/// The decimation-in-time passes of a leaf, span 2 up to `piece.len()`: [`dif_leaf`]'s
/// mirror, the spans 2, 4 and 8 as one kernel.
fn dit_leaf(piece: &mut [RawFr], t: &[RawFr]) {
    let m = piece.len();
    let mut len = 2;
    if m >= 8 {
        let (w1, w2, w3) = (t[m / 8], t[m / 4], t[3 * m / 8]);
        for c in piece.as_chunks_mut::<8>().0 {
            let x = *c;
            let (a0, a1) = (x[0].add(x[1]), x[0].sub(x[1]));
            let (a2, a3) = (x[2].add(x[3]), x[2].sub(x[3]));
            let (a4, a5) = (x[4].add(x[5]), x[4].sub(x[5]));
            let (a6, a7) = (x[6].add(x[7]), x[6].sub(x[7]));
            let (b0, b2) = (a0.add(a2), a0.sub(a2));
            let t3 = a3.mul(w2);
            let (b1, b3) = (a1.add(t3), a1.sub(t3));
            let (b4, b6) = (a4.add(a6), a4.sub(a6));
            let t7 = a7.mul(w2);
            let (b5, b7) = (a5.add(t7), a5.sub(t7));
            let (t5, t6, t7) = (b5.mul(w1), b6.mul(w2), b7.mul(w3));
            *c = [
                b0.add(b4),
                b1.add(t5),
                b2.add(t6),
                b3.add(t7),
                b0.sub(b4),
                b1.sub(t5),
                b2.sub(t6),
                b3.sub(t7),
            ];
        }
        len = 16;
    }
    while len <= m {
        dit_pass(piece, t, len);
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
    /// domains of more than a leaf, where the tree's passes run.
    #[test]
    fn coset_transform_matches_the_definition() {
        for log in [0u32, 1, 2, 3, 5, 8, 15, 17] {
            let d = Domain::<Bls12_381>::new(1 << log).unwrap();
            let shift = d.proving_coset_shift().unwrap();
            let t = CosetNtt::new(&d, shift);
            let n = d.size();
            if !t.uses_ifma() {
                assert_eq!(t.tw.full.len(), n / 2 + 1);
                assert_eq!(t.coset.lo.len(), leaf_len(n));
                assert_eq!(t.coset.hi.len(), n / leaf_len(n));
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

    /// The coset transform against the reference on every domain size to 2^20, both leaf
    /// sizes at every depth of the tree, and both root conventions, with edge vectors.
    #[test]
    fn coset_transform_matches_the_reference() {
        for log in 0..=20u32 {
            for d in [
                Domain::<Bls12_381>::new(1 << log).unwrap(),
                Domain::<Bls12_381>::gnark(1 << log).unwrap(),
            ] {
                let n = d.size();
                let shift = d.proving_coset_shift().unwrap();
                let t = CosetNtt::new(&d, shift);
                for (which, input) in [
                    pseudo(n, 57 + log as u64),
                    vec![Fr::from(0u64); n],
                    vec![-Fr::from(1u64); n],
                ]
                .into_iter()
                .enumerate()
                {
                    if log > 12 && which > 0 && log % 4 != 0 {
                        continue;
                    }
                    let mut want = input.clone();
                    reference_ntt(&mut want, d.group_gen_inv());
                    let mut x = d.size_inv();
                    for c in want.iter_mut() {
                        *c *= x;
                        x *= shift;
                    }
                    reference_ntt(&mut want, d.group_gen());
                    let mut got = input;
                    t.intt_coset_ntt(&mut got);
                    assert!(got == want, "2^{log} {which}");
                }
            }
        }
    }

    /// The tree's tables: a leaf of 2^10 or 2^11 with an even number of levels over it, a
    /// packed table for the leaf and every second level under the root, each the full
    /// table at its stride.
    #[test]
    fn tables_follow_the_leaf() {
        for log in 0..=20u32 {
            let n = 1usize << log;
            let d = Domain::<Bls12_381>::new(n).unwrap();
            let tw = Twiddles::new(n, d.group_gen(), true);
            let leaf = leaf_len(n);
            assert_eq!(tw.leaf, leaf);
            if log <= LEAF_LOG + 1 {
                assert_eq!(leaf, n);
            } else {
                assert!(leaf == 1 << LEAF_LOG || leaf == 2 << LEAF_LOG);
            }
            assert_eq!((n / leaf).trailing_zeros() % 2, 0, "2^{log}");
            assert_eq!(tw.packed.len(), (n / leaf).trailing_zeros() as usize / 2);
            let mut len = leaf;
            while len <= n {
                let t = tw.table(len);
                assert_eq!(t.len(), len / 2 + 1, "2^{log} table {len}");
                for (k, w) in t.iter().enumerate().step_by(1 + len / 64) {
                    assert_eq!(*w, tw.full[k * (n / len)], "2^{log} table {len} entry {k}");
                }
                len *= 4;
            }
            assert!(Twiddles::new(n, d.group_gen(), false).packed.is_empty());
        }
    }

    /// [`coset_ntt`] against the reference on the scaled coefficients, on every domain
    /// size to 2^20 (below the IFMA kernels' smallest, one leaf, each depth of the tree)
    /// and both root conventions, with edge vectors.
    #[test]
    fn coset_ntt_matches_the_reference() {
        for log in 0..=20u32 {
            for d in [
                Domain::<Bls12_381>::new(1 << log).unwrap(),
                Domain::<Bls12_381>::gnark(1 << log).unwrap(),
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
                Domain::<Bls12_381>::new(1 << log).unwrap(),
                Domain::<Bls12_381>::gnark(1 << log).unwrap(),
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
    /// size to 2^20: below the IFMA kernels' smallest, one leaf, and each depth of the
    /// tree. Edge vectors too, all zero and all `r - 1`.
    #[test]
    fn vector_transforms_match_scalar() {
        for log in 0..=20u32 {
            for (which, d) in [
                Domain::<Bls12_381>::new(1 << log).unwrap(),
                Domain::<Bls12_381>::gnark(1 << log).unwrap(),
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
