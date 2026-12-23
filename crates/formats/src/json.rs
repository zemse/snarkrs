//! The snarkjs JSON point codec: decimal coordinates in normal form, projective triples,
//! `Fq2` pairs `c0` first. One copy for `verification_key.json` (this crate) and for
//! `proof.json` and `public.json` (`snarkrs-groth16`'s `json`, which re-exports it).
//!
//! Every coordinate is parsed before `z` is looked at, and refused unless it is below the
//! modulus. A point is refused off the curve or outside the prime-order subgroup. `z` must
//! be exactly 1, or 0 for the point at infinity.

use num_bigint::BigUint;
use serde_json::Value;
use snarkrs_field::*;

use crate::decimal::{self, Strictness};

/// Anything wrong with a snarkjs JSON value.
///
/// One variant carrying a sentence, because every caller either prints it (the CLI) or
/// converts it to a `JsError` (the browser), and nobody branches on the reason.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct JsonError(pub String);

fn err<T>(msg: impl Into<String>) -> Result<T, JsonError> {
    Err(JsonError(msg.into()))
}

/// What `z = 0` must come with to be the point at infinity.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Identity {
    /// Exactly ffjavascript's `(0, 1, 0)`, what snarkjs writes.
    Exact,
    /// Any `x` and `y`, as ffjavascript reads a projective zero.
    AnyXy,
}

/// Normal-form decimal, the only representation snarkjs understands.
pub fn dec<F: PrimeField>(x: F) -> String {
    BigUint::from_bytes_le(&x.into_bigint().to_bytes_le()).to_string()
}

/// A field element from a decimal string, leading zeros refused under
/// [`Strictness::Strict`]. Digits alone, which is all snarkjs converts; see
/// [`crate::decimal`].
pub fn read_fe<F: PrimeField>(
    v: &Value,
    what: &str,
    strictness: Strictness,
) -> Result<F, JsonError> {
    let Some(s) = v.as_str() else {
        return err(format!("{what}: expected a decimal string, got {v}"));
    };
    // Reducing silently would turn a malformed proof into a different, valid-looking
    // one, which is precisely the class of bug a verifier must not have.
    decimal::parse(s, what, strictness).map_err(|e| JsonError(format!("{what}: {e}")))
}

fn elements<'a>(v: &'a Value, n: usize, what: &str) -> Result<&'a [Value], JsonError> {
    let Some(a) = v.as_array() else {
        return err(format!("{what}: expected an array of {n}"));
    };
    if a.len() != n {
        return err(format!("{what}: expected {n} entries, got {}", a.len()));
    }
    Ok(a)
}

fn read_fq2<C: Curve>(
    v: &Value,
    what: &str,
    strictness: Strictness,
) -> Result<ark_ff::Fp2<C::Fq2Config>, JsonError> {
    let a = elements(v, 2, what)?;
    Ok(ark_ff::Fp2::new(
        read_fe(&a[0], what, strictness)?,
        read_fe(&a[1], what, strictness)?,
    ))
}

/// `[x, y, z]` with `z` exactly `"1"`, or exactly `["0","1","0"]` for the point at
/// infinity, which is what snarkjs writes.
///
/// The reader used to return the identity on `z == 0` without reading `x` and `y`, so
/// `[{"lol":1},[1,2,3],"0"]` was an accepted `pi_a`, and it divided through by any other
/// nonzero `z`, which gave every proof about 2^254 accepted encodings. Neither is anything
/// snarkjs writes.
pub fn read_g1<C: Curve>(
    v: &Value,
    what: &str,
    strictness: Strictness,
) -> Result<C::G1Affine, JsonError> {
    g1::<C>(v, what, strictness, Identity::Exact)
}

/// `[x, y, z]` over `Fq2`, with `z` exactly `["1","0"]`, or the whole point exactly
/// `[["0","0"],["1","0"],["0","0"]]` for infinity. Same rules as [`read_g1`].
pub fn read_g2<C: Curve>(
    v: &Value,
    what: &str,
    strictness: Strictness,
) -> Result<C::G2Affine, JsonError> {
    g2::<C>(v, what, strictness, Identity::Exact)
}

pub(crate) fn g1<C: Curve>(
    v: &Value,
    what: &str,
    strictness: Strictness,
    identity: Identity,
) -> Result<C::G1Affine, JsonError> {
    let a = elements(v, 3, what)?;
    let x: C::BaseField = read_fe(&a[0], what, strictness)?;
    let y: C::BaseField = read_fe(&a[1], what, strictness)?;
    let z: C::BaseField = read_fe(&a[2], what, strictness)?;
    if z.is_zero() {
        if identity == Identity::AnyXy || (x.is_zero() && y.is_one()) {
            return Ok(C::G1Affine::identity());
        }
        return err(format!(
            "{what}: z = 0 but (x, y) is not ffjavascript's (0, 1)"
        ));
    }
    if !z.is_one() {
        return err(format!("{what}: z = {}, expected 1", dec(z)));
    }
    let p = C::G1Affine::new_unchecked(x, y);
    // ark takes the pair (0, 0) as its identity, but at z = 1 it is a point off the curve.
    if p.is_zero() || !p.is_on_curve() {
        return err(format!("{what}: point is not on the curve"));
    }
    if !p.is_in_correct_subgroup_assuming_on_curve() {
        return err(format!("{what}: point is not in the prime-order subgroup"));
    }
    Ok(p)
}

pub(crate) fn g2<C: Curve>(
    v: &Value,
    what: &str,
    strictness: Strictness,
    identity: Identity,
) -> Result<C::G2Affine, JsonError> {
    let a = elements(v, 3, what)?;
    let x = read_fq2::<C>(&a[0], what, strictness)?;
    let y = read_fq2::<C>(&a[1], what, strictness)?;
    let z = read_fq2::<C>(&a[2], what, strictness)?;
    if z.is_zero() {
        if identity == Identity::AnyXy || (x.is_zero() && y.is_one()) {
            return Ok(C::G2Affine::identity());
        }
        return err(format!(
            "{what}: z = 0 but (x, y) is not ffjavascript's (0, 1)"
        ));
    }
    if !z.is_one() {
        return err(format!("{what}: z is not [1, 0]"));
    }
    let p = C::G2Affine::new_unchecked(x, y);
    if p.is_zero() || !p.is_on_curve() {
        return err(format!("{what}: point is not on the curve"));
    }
    // G2 has a large cofactor on both curves, so this check is doing real work here: an
    // attacker-supplied off-subgroup point would otherwise reach the Miller loop.
    if !p.is_in_correct_subgroup_assuming_on_curve() {
        return err(format!("{what}: point is not in the prime-order subgroup"));
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A projective zero with any `x` and `y` is the identity only where ffjavascript's
    /// reading is kept, a verification key under `Compatible`; `proof.json` and `Strict`
    /// take only `(0, 1, 0)`.
    #[test]
    fn the_identity_rule_follows_the_reader() {
        let loose = serde_json::json!(["5", "7", "0"]);
        let exact = serde_json::json!(["0", "1", "0"]);
        let s = Strictness::Compatible;
        assert!(g1::<Bn254>(&loose, "p", s, Identity::AnyXy)
            .unwrap()
            .is_zero());
        let e = read_g1::<Bn254>(&loose, "p", s).unwrap_err().to_string();
        assert!(e.contains("not ffjavascript's (0, 1)"), "{e}");
        assert!(read_g1::<Bn254>(&exact, "p", Strictness::Strict)
            .unwrap()
            .is_zero());
    }

    /// The affine `(0, 0)` at `z = 1` is off the curve, though ark-ec 0.6 stores its
    /// identity as that pair.
    #[test]
    fn affine_zero_is_off_the_curve() {
        let s = Strictness::Compatible;
        let e = read_g1::<Bn254>(&serde_json::json!(["0", "0", "1"]), "p", s).unwrap_err();
        assert!(e.to_string().contains("not on the curve"), "{e}");
        let z2 = serde_json::json!([["0", "0"], ["0", "0"], ["1", "0"]]);
        let e = read_g2::<Bn254>(&z2, "p", s).unwrap_err();
        assert!(e.to_string().contains("not on the curve"), "{e}");
    }
}
