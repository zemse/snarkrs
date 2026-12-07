//! The GLV split of a BLS12-381 scalar along the 128-bit eigenvalue `lambda = z^2 - 1`.
//!
//! `r = lambda^2 + lambda + 1`, so for `k < r` the quotient and remainder of `k` by `lambda`
//! are a split `k = k1 + k2 lambda` with `k1 < lambda < 2^128` and `k2 <= lambda + 1 = z^2
//! < 2^128`. No lattice and no rounding: one Barrett division.

use snarkrs_field::bls12_381::point::GLV_LAMBDA;

/// `floor(2^256 / lambda)`, 129 bits, little-endian.
const MU: [u64; 3] = mu();

const fn mu() -> [u64; 3] {
    // Long division of 2^256 by lambda, a bit at a time, at compile time.
    let l = GLV_LAMBDA;
    let mut q = [0u64; 5];
    let mut rem: u128 = 0;
    let mut i = 256usize;
    loop {
        // rem < lambda < 2^128 before the shift; the bit shifted out is tracked in `top`.
        let top = rem >> 127;
        rem = (rem << 1) | if i == 256 { 1 } else { 0 };
        if top == 1 || rem >= l {
            rem = rem.wrapping_sub(l);
            q[i / 64] |= 1u64 << (i % 64);
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    assert!(q[3] == 0 && q[4] == 0 && q[2] < 2);
    [q[0], q[1], q[2]]
}

#[inline(always)]
fn mac(a: u64, b: u64, acc: u64, carry: u64) -> (u64, u64) {
    let t = a as u128 * b as u128 + acc as u128 + carry as u128;
    (t as u64, (t >> 64) as u64)
}

/// `(k mod lambda, k / lambda)` for a scalar's standard-form limbs, `k < r`.
#[inline]
pub fn split(k: &[u64; 4]) -> (u128, u128) {
    // q_est = floor(k mu / 2^256) is q, q - 1 or q - 2.
    let mut prod = [0u64; 7];
    for (i, &ki) in k.iter().enumerate() {
        let mut carry = 0;
        for (j, &mj) in MU.iter().enumerate() {
            (prod[i + j], carry) = mac(ki, mj, prod[i + j], carry);
        }
        prod[i + 3] = carry;
    }
    let mut q = (prod[4] as u128) | ((prod[5] as u128) << 64);
    debug_assert_eq!(prod[6], 0);
    // rem = k - q lambda, in 256-bit arithmetic: q lambda < 2^256.
    let k_lo = (k[0] as u128) | ((k[1] as u128) << 64);
    let k_hi = (k[2] as u128) | ((k[3] as u128) << 64);
    let (ql_lo, ql_hi) = mul128(q, GLV_LAMBDA);
    let (mut rem, borrow) = k_lo.overflowing_sub(ql_lo);
    let mut rem_hi = k_hi.wrapping_sub(ql_hi).wrapping_sub(borrow as u128);
    while rem_hi != 0 || rem >= GLV_LAMBDA {
        let (r, b) = rem.overflowing_sub(GLV_LAMBDA);
        rem = r;
        rem_hi = rem_hi.wrapping_sub(b as u128);
        q += 1;
    }
    (rem, q)
}

/// `a b` as `(lo, hi)`.
#[inline(always)]
fn mul128(a: u128, b: u128) -> (u128, u128) {
    let (a0, a1) = (a as u64 as u128, a >> 64);
    let (b0, b1) = (b as u64 as u128, b >> 64);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
    let lo = (p00 as u64 as u128) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{BigInteger, PrimeField, UniformRand};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_field::bls12_381::Fr;

    fn check(k: Fr) {
        let limbs = k.into_bigint().0;
        let (k1, k2) = split(&limbs);
        assert!(k1 < GLV_LAMBDA, "{k}");
        assert!(k2 <= GLV_LAMBDA + 1, "{k}");
        assert_eq!(Fr::from(k1) + Fr::from(k2) * Fr::from(GLV_LAMBDA), k, "{k}");
    }

    #[test]
    fn split_recomposes_and_is_short() {
        let mut rng = StdRng::seed_from_u64(7);
        let l = Fr::from(GLV_LAMBDA);
        let one = Fr::from(1u64);
        for k in [
            Fr::from(0u64),
            one,
            -one,
            l,
            l - one,
            l + one,
            l * l,
            l * l - one,
            l * l + l,
            Fr::from(u64::MAX),
        ] {
            check(k);
        }
        for _ in 0..100_000 {
            check(Fr::rand(&mut rng));
        }
        let _ = Fr::MODULUS.to_bytes_le();
    }
}
