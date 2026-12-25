// examples/fixtures/multiplier on either curve: its r1cs with the curve's prime, and a
// witness of it.

use snarkrs_field::{Curve, CurveId};
use std::path::{Path, PathBuf};

/// The fixture's `file`.
#[allow(dead_code)]
pub fn fixture(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/fixtures/multiplier")
        .join(file)
}

/// The circuit's r1cs over `curve`'s scalar field. Its coefficients are 1 and -1, so the
/// prime and the two values of -1 are all that names a field.
pub fn r1cs(curve: CurveId) -> Vec<u8> {
    let (bn, r) = (CurveId::Bn254.r_le(), curve.r_le());
    // Both primes are odd, so -1 is the prime with its last bit off.
    let less_one = |p: &[u8]| {
        let mut p = p.to_vec();
        p[0] -= 1;
        p
    };
    let mut bytes = std::fs::read(fixture("circuit.r1cs")).unwrap();
    for (from, to) in [(bn.to_vec(), r.to_vec()), (less_one(&bn), less_one(&r))] {
        let at: Vec<usize> = (0..=bytes.len() - from.len())
            .filter(|&i| bytes[i..].starts_with(&from))
            .collect();
        assert!(!at.is_empty());
        for i in at {
            bytes[i..i + to.len()].copy_from_slice(&to);
        }
    }
    bytes
}

/// The witness of a = 3, b = 5, c = 7: one, out, a, b, c, ab.
#[allow(dead_code)]
pub fn witness<C: Curve>() -> Vec<C::ScalarField> {
    [1u64, 105, 3, 5, 7, 15].map(C::ScalarField::from).to_vec()
}
