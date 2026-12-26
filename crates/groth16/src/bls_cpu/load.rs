//! [`CpuBackend::load`] on BLS12-381: a zkey's five query sections decoded straight into the
//! MSMs' bases. Loaded and then prepared, every point is written twice into fresh pages, once
//! as an arkworks affine and once as the bases hold it.

use std::path::Path;

use ark_ec::short_weierstrass::Affine;
use rayon::join;
use snarkrs_field::bls12_381::point::BlsCurve;
use snarkrs_field::bls12_381::raw::{RawFq, RawFq2};
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr, G1Affine, G2Affine};
use snarkrs_field::raw::RawField;
use snarkrs_field::stages::stage;
use snarkrs_field::AffineRepr;
use snarkrs_formats::{CsrInto, FormatError, KeySink, LoadOptions, PointsInto, ProvingKey};
use snarkrs_msm::bls12_381::{ifma_fill, G1Bases, G2Bases};
use snarkrs_ntt::bls12_381::CosetNtt;

use super::{key_glv_images, BlsBases};
use crate::cpu::{CpuBackend, CpuCircuit};
use crate::{Backend, LoadError, PreparedCircuit};

/// The [`KeySink`] that takes sections 5 to 9 and leaves the coefficients in the key, where
/// stage 0 reads them.
#[derive(Default)]
struct BasesSink {
    domain_size: usize,
    a: Option<G1Bases>,
    b_g1: Option<G1Bases>,
    b_g2: Option<G2Bases>,
    /// H then L, though the loader asks for L first.
    hl: Option<G1Bases>,
}

impl CpuBackend<Bls12_381> {
    /// [`ProvingKey::load`] and [`Backend::prepare`] as one pass over the zkey: every check
    /// `load` makes runs, with its errors, and the circuit is the one `prepare` builds of the
    /// same key. On keccak256 (240,257 wires, a 155 MB key) the points are written once and
    /// 150 MB of arkworks affines never.
    ///
    /// Where the IFMA fill runs, whose rows are not the points' coordinates, it is the two
    /// calls one after the other.
    pub fn load(&self, zkey: &Path) -> Result<Box<dyn PreparedCircuit<Bls12_381>>, LoadError> {
        if ifma_fill() {
            return Ok(self.prepare(ProvingKey::load(zkey)?)?);
        }
        let mut sink = BasesSink::default();
        let pk = ProvingKey::load_with(zkey, LoadOptions::default(), &mut sink)?;
        let BasesSink {
            domain_size,
            a: Some(a),
            b_g1: Some(b_g1),
            b_g2: Some(b_g2),
            hl: Some(hl),
        } = sink
        else {
            unreachable!("a key loads with every query section asked for");
        };
        let circuit = stage("prepare the key", || {
            CpuCircuit::build(pk, domain_size, |pk, domain, shift| {
                let bases = [hl.len(), a.len(), b_g2.len(), b_g1.len()];
                let images = key_glv_images(bases, pk.n_vars, domain_size, true);
                let (ntt, _) = join(
                    || stage("NTT tables", || CosetNtt::new(domain, shift)),
                    || images[0].then(|| hl.store_images(0)),
                );
                let bases = BlsBases {
                    a,
                    b_g1,
                    b_g2,
                    hl,
                    h_shifted: None,
                    images,
                };
                Ok((ntt, bases))
            })
        })?;
        Ok(self.finish(circuit))
    }
}

impl KeySink<Bls12_381> for BasesSink {
    type G1 = [RawFq; 2];
    type G2 = [RawFq2; 2];
    type Fr = Fr;

    #[inline(always)]
    fn g1(p: &G1Affine) -> [RawFq; 2] {
        raw_xy::<g1::Config>(p)
    }
    #[inline(always)]
    fn g2(p: &G2Affine) -> [RawFq2; 2] {
        raw_xy::<g2::Config>(p)
    }
    fn fr(v: &Fr) -> Fr {
        *v
    }

    fn g1_section(
        &mut self,
        section: u32,
        n: usize,
    ) -> Result<Option<PointsInto<'_, [RawFq; 2]>>, FormatError> {
        let (bases, part) = match section {
            5 => (self.a.insert(G1Bases::zeroed([n, 0])), 0),
            6 => (self.b_g1.insert(G1Bases::zeroed([n, 0])), 0),
            8 => (self.hl.insert(G1Bases::zeroed([self.domain_size, n])), 1),
            9 => (self.hl.as_mut().expect("section 8 comes before 9"), 0),
            _ => return Ok(None),
        };
        let (points, infinity) = bases.part_mut(part);
        Ok(Some(PointsInto { points, infinity }))
    }

    fn g2_section(&mut self, n: usize) -> Result<Option<PointsInto<'_, [RawFq2; 2]>>, FormatError> {
        let bases = self.b_g2.insert(G2Bases::zeroed([n, 0]));
        let (points, infinity) = bases.part_mut(0);
        Ok(Some(PointsInto { points, infinity }))
    }

    /// Asked before any query section, and says how many bases of H stand before L's.
    fn coefficients(
        &mut self,
        rows: usize,
        _: [usize; 2],
    ) -> Result<Option<[CsrInto<'_, Fr>; 2]>, FormatError> {
        self.domain_size = rows;
        Ok(None)
    }
}

/// A point as the bases hold it, the identity as zeros.
#[inline(always)]
fn raw_xy<P: BlsCurve>(p: &Affine<P>) -> [P::F; 2] {
    if p.is_zero() {
        [P::F::ZERO; 2]
    } else {
        P::raw_xy(p)
    }
}
