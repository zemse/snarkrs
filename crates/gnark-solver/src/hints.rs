//! Hints, and the gnark standard hints the solver ships.
//!
//! A gnark hint is `func(q *big.Int, inputs, outputs []*big.Int) error`, called with each
//! input linear expression evaluated and reduced, and each output reduced mod r once it
//! returns. Here a hint takes and gives the circuit's scalar field elements directly; one
//! that wants the integer calls `into_bigint`. The standard ones are generic over the field.

use snarkrs_field::{BigInteger, Fr, PrimeField};

/// A hint over BN254's scalar field.
pub type Hint = HintOf<Fr>;

/// A hint: the evaluated inputs in, one slot per output wire out (each 0 going in, as
/// gnark's are), or a message for the error the solve then stops with.
pub type HintOf<F> = dyn Fn(&[F], &mut [F]) -> Result<(), String> + Send + Sync;

/// gnark's hint ID for a hint function's fully qualified name: its 32-bit FNV-1a
/// (`solver.GetHintID`).
pub const fn hint_id(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0x811c9dc5;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x01000193);
        i += 1;
    }
    h
}

pub const N_BITS: &str = "github.com/consensys/gnark/std/math/bits.nBits";
pub const ITH_BIT: &str = "github.com/consensys/gnark/std/math/bits.ithBit";
pub const N_TRITS: &str = "github.com/consensys/gnark/std/math/bits.nTrits";
pub const INV_ZERO: &str = "github.com/consensys/gnark/constraint/solver.InvZeroHint";

pub(crate) fn register_std<F: crate::SolverField>(s: &mut crate::SolverOf<F>) {
    s.register(N_BITS, n_bits);
    s.register(ITH_BIT, ith_bit);
    s.register(N_TRITS, n_trits);
    s.register(INV_ZERO, inv_zero);
}

fn one_input<F: PrimeField>(inputs: &[F]) -> Result<F, String> {
    match inputs {
        [x] => Ok(*x),
        _ => Err(format!("expects 1 input, got {}", inputs.len())),
    }
}

/// `bits.nBits`: the low bits of the input, one per output.
pub fn n_bits<F: PrimeField>(inputs: &[F], outputs: &mut [F]) -> Result<(), String> {
    let n = one_input(inputs)?.into_bigint();
    let bits = 64 * n.as_ref().len();
    for (i, o) in outputs.iter_mut().enumerate() {
        *o = F::from(u64::from(i < bits && n.get_bit(i)));
    }
    Ok(())
}

/// `bits.ithBit`: bit `inputs[1]` of `inputs[0]`, 0 when the index is past a u64.
pub fn ith_bit<F: PrimeField>(inputs: &[F], outputs: &mut [F]) -> Result<(), String> {
    let [n, i] = inputs else {
        return Err(format!("expects 2 inputs, got {}", inputs.len()));
    };
    let (n, i) = (n.into_bigint(), i.into_bigint());
    let (n, i) = (n.as_ref(), i.as_ref());
    let bits = 64 * n.len() as u64;
    let bit = i[1..].iter().all(|&l| l == 0)
        && i[0] < bits
        && (n[(i[0] / 64) as usize] >> (i[0] % 64)) & 1 == 1;
    if let Some(o) = outputs.first_mut() {
        *o = F::from(u64::from(bit));
    }
    Ok(())
}

/// `bits.nTrits`: the low base-3 digits of the input, one per output. Divided by 3 in place,
/// limb by limb, so no copy of the input goes to the heap.
pub fn n_trits<F: PrimeField>(inputs: &[F], outputs: &mut [F]) -> Result<(), String> {
    let mut n = one_input(inputs)?.into_bigint();
    for o in outputs.iter_mut() {
        let mut digit = 0u128;
        for limb in n.as_mut().iter_mut().rev() {
            let x = (digit << 64) | u128::from(*limb);
            *limb = (x / 3) as u64;
            digit = x % 3;
        }
        *o = F::from(digit as u64);
    }
    Ok(())
}

/// `solver.InvZeroHint`: `1 / x`, or 0 for 0.
pub fn inv_zero<F: PrimeField>(inputs: &[F], outputs: &mut [F]) -> Result<(), String> {
    let x = one_input(inputs)?;
    if let Some(o) = outputs.first_mut() {
        *o = x.inverse().unwrap_or_else(F::zero);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::Zero;

    #[test]
    fn ids_are_gnarks() {
        // Read off the SP1 v6.1.0 circuit's MHintsDependencies.
        assert_eq!(hint_id(N_BITS), 4115454955);
        assert_eq!(hint_id(INV_ZERO), 2534161455);
        assert_eq!(hint_id(ITH_BIT), 3428870437);
        assert_eq!(hint_id(N_TRITS), 2140186541);
    }

    #[test]
    fn std_hints() {
        let mut out = [Fr::zero(); 5];
        n_bits(&[Fr::from(0b10110u64)], &mut out).unwrap();
        assert_eq!(out, [0, 1, 1, 0, 1].map(|b: u64| Fr::from(b)));
        n_trits(&[Fr::from(5u64 + 2 * 9 + 81)], &mut out).unwrap();
        assert_eq!(out, [2, 1, 2, 0, 1].map(|b: u64| Fr::from(b)));
        // A full-width input, against the integer's own base-3 digits.
        let x = -Fr::from(12345u64);
        let mut trits = [Fr::zero(); 161];
        n_trits(&[x], &mut trits).unwrap();
        let mut n = num_bigint::BigUint::from_bytes_le(&x.into_bigint().to_bytes_le());
        for t in trits {
            let digit = &n % 3u32;
            assert_eq!(t, Fr::from(digit.iter_u64_digits().next().unwrap_or(0)));
            n /= 3u32;
        }
        let mut one = [Fr::zero()];
        ith_bit(&[Fr::from(8u64), Fr::from(3u64)], &mut one).unwrap();
        assert_eq!(one[0], Fr::from(1u64));
        ith_bit(&[Fr::from(8u64), -Fr::from(1u64)], &mut one).unwrap();
        assert_eq!(one[0], Fr::zero());
        inv_zero(&[Fr::zero()], &mut one).unwrap();
        assert_eq!(one[0], Fr::zero());
        inv_zero(&[Fr::from(7u64)], &mut one).unwrap();
        assert_eq!(one[0] * Fr::from(7u64), Fr::from(1u64));
    }
}
