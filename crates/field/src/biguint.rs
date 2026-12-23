//! Field elements to and from `num_bigint::BigUint`. arkworks implements both conversions,
//! but against its own num-bigint 0.4 while the workspace is on 0.5, so these go through
//! little-endian bytes, which is what arkworks' own impls do.

use ark_ff::{BigInteger, PrimeField};
use num_bigint::BigUint;

/// The modulus of `F`.
pub fn modulus<F: PrimeField>() -> BigUint {
    BigUint::from_bytes_le(&F::MODULUS.to_bytes_le())
}

/// `x` as an integer below the modulus.
pub fn to_biguint<F: PrimeField>(x: &F) -> BigUint {
    BigUint::from_bytes_le(&x.into_bigint().to_bytes_le())
}

/// `n` reduced modulo the modulus of `F`.
pub fn from_biguint<F: PrimeField>(n: &BigUint) -> F {
    F::from_le_bytes_mod_order(&n.to_bytes_le())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fq, Fr};

    #[test]
    fn round_trips_and_reduces() {
        let p = modulus::<Fr>();
        assert_eq!(p.to_string(), Fr::MODULUS.to_string());
        assert_eq!(modulus::<Fq>().to_string(), Fq::MODULUS.to_string());
        let x = -Fr::from(5u64);
        assert_eq!(to_biguint(&x), &p - 5u32);
        assert_eq!(from_biguint::<Fr>(&to_biguint(&x)), x);
        assert_eq!(from_biguint::<Fr>(&(&p + 7u32)), Fr::from(7u64));
        assert_eq!(to_biguint(&Fr::from(0u64)), BigUint::from(0u32));
    }
}
