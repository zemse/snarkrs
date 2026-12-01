//! A query's bases in the x86 IFMA fill's own layout, built once per key.
//!
//! Without one, every MSM on an AVX-512 IFMA machine converts the bases its scalars reach
//! to radix 2^52 before the first window, two products a coordinate and a fresh buffer of
//! 80 bytes a G1 base (160 a G2 one), and a proof does that for every query. The bases are
//! key constants, so a [`PackedBases`] converts each of them once, in key order, and the
//! MSMs read it by key index. Elsewhere [`PackedBases::new`] declines and there is nothing
//! to build.

use super::*;
use core::marker::PhantomData;

/// `bases` in the IFMA fill's radix-2^52 layout, a row per base in key order.
pub struct PackedBases<P: SWCurveConfig> {
    rows: Vec<u64>,
    len: usize,
    _curve: PhantomData<P>,
}

pub type PackedG1 = PackedBases<snarkrs_field::g1::Config>;
pub type PackedG2 = PackedBases<snarkrs_field::g2::Config>;

fn pack<P: FastFill>(bases: &[Affine<P>]) -> Option<PackedBases<P>>
where
    P::BaseField: Send + Sync,
{
    P::pack(bases).map(|rows| PackedBases {
        rows,
        len: bases.len(),
        _curve: PhantomData,
    })
}

impl PackedG1 {
    /// `None` where the CPU has no IFMA fill.
    pub fn new(bases: &[G1Affine]) -> Option<Self> {
        pack(bases)
    }
}

impl PackedG2 {
    /// `None` where the CPU has no IFMA fill.
    pub fn new(bases: &[G2Affine]) -> Option<Self> {
        pack(bases)
    }
}

impl<P: SWCurveConfig> PackedBases<P> {
    /// Bytes a [`PackedBases`] of `n` bases takes: each coordinate's 256 bits as five
    /// 52-bit limbs, so 80 bytes a G1 base and 160 a G2 one.
    pub fn bytes_for(n: usize) -> usize {
        n * 2 * size_of::<P::BaseField>() / 4 * 5
    }

    /// Bytes the rows take.
    pub fn bytes(&self) -> usize {
        self.rows.len() * size_of::<u64>()
    }

    /// The rows, for the query they were built from.
    pub(crate) fn rows_for(&self, bases: &[Affine<P>]) -> &[u64] {
        assert_eq!(
            self.len,
            bases.len(),
            "packed bases built for another query"
        );
        &self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::AffineRepr;

    #[test]
    fn bytes_for_is_what_packing_takes() {
        assert_eq!(PackedG1::bytes_for(3), 240);
        assert_eq!(PackedG2::bytes_for(3), 480);
        let g1 = vec![G1Affine::generator(); 5];
        let g2 = vec![G2Affine::generator(); 5];
        match (PackedG1::new(&g1), PackedG2::new(&g2)) {
            (Some(p1), Some(p2)) => {
                assert_eq!(p1.bytes(), PackedG1::bytes_for(5));
                assert_eq!(p2.bytes(), PackedG2::bytes_for(5));
            }
            (None, None) => assert!(!crate::ifma_fill()),
            _ => panic!("one group packed and the other did not"),
        }
    }
}
