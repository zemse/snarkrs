//! snarkjs-compatible JSON for `proof.json` and `public.json`.
//!
//! This encoding is the interop contract the whole benchmark rests on: `snarkjs groth16
//! verify` is one of the three oracles, and it reads exactly these two files. Three
//! things have to be right or the proof is rejected at the very last step, after the
//! expensive part already ran:
//!
//! * every coordinate is a decimal string of the **normal** (non-Montgomery) integer;
//! * `pi_b`'s `Fq2` pairs are written `c0` first, `c1` second, which is ffjavascript's
//!   `toObject` order and the opposite of how the extension is usually printed;
//! * the third component is the projective/Jacobian `z`, written `"1"` and `["1","0"]`
//!   because snarkjs always normalises before writing.
//!
//! The reader is deliberately stricter than the writer: it rejects coordinates that are
//! not less than the modulus, points off the curve, and points outside the prime-order
//! subgroup. A verifier that reads untrusted JSON and calls `Affine::new` instead would
//! panic, or worse, accept a small-order point.
//!
//! # Why this is in `snarkrs-groth16` and not next to the CLI
//!
//! It lived in the CLI crate until U13, which is fine while a proof only ever leaves this
//! workspace through a file. The browser prover has no filesystem and hands its proof to
//! `snarkjs.groth16.verify` across the JS boundary as a string, so it needs exactly these
//! three rules and nothing else in the CLI. Two copies of a `c0`/`c1` ordering is how
//! one of them ends up wrong, and the copy that would have been wrong is the one no `cargo
//! test` on this machine ever exercises. The path-taking half, `read_proof`, `read_public`,
//! `write_proof` and `write_public`, is `snarkrs_lib::json` in the library facade.
//!
//! `anyhow` does not appear here. A library that returns `anyhow::Error` forces the choice on
//! everything downstream, and `snarkrs-wgpu`'s wasm entry point turns errors into `JsError`.

use crate::{Proof, ProofOf};
use num_bigint::BigUint;
use serde_json::Value;
use snarkrs_field::*;
use snarkrs_formats::decimal;
pub use snarkrs_formats::Strictness;

/// Anything wrong with a `proof.json` or a `public.json`.
///
/// One variant carrying a sentence, because every caller either prints it (the CLI) or
/// converts it to a `JsError` (the browser), and nobody branches on the reason.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct JsonError(pub String);

fn err<T>(msg: impl Into<String>) -> Result<T, JsonError> {
    Err(JsonError(msg.into()))
}

/// Normal-form decimal, the only representation snarkjs understands.
pub fn dec<F: PrimeField>(x: F) -> String {
    BigUint::from_bytes_le(&x.into_bigint().to_bytes_le()).to_string()
}

pub fn parse_field<F: PrimeField>(v: &Value, what: &str) -> Result<F, JsonError> {
    parse_field_with(v, what, Strictness::Compatible)
}

/// [`parse_field`], with leading zeros refused under [`Strictness::Strict`]. Digits alone,
/// which is all snarkjs converts; see [`snarkrs_formats::decimal`].
pub fn parse_field_with<F: PrimeField>(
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

fn g1_string<C: Curve>(p: &C::G1Affine) -> String {
    if p.infinity {
        // ffjavascript's zero is [0, 1, 0]. A real proof never contains it, but writing
        // the affine (0, 0) here would be a point that is not on the curve.
        r#"["0","1","0"]"#.to_string()
    } else {
        format!("[\"{}\",\"{}\",\"1\"]", dec(p.x), dec(p.y))
    }
}

fn fq2_string<C: Curve>(x: &ark_ff::Fp2<C::Fq2Config>) -> String {
    format!("[\"{}\",\"{}\"]", dec(x.c0), dec(x.c1))
}

fn g2_string<C: Curve>(p: &C::G2Affine) -> String {
    if p.infinity {
        r#"[["0","0"],["1","0"],["0","0"]]"#.to_string()
    } else {
        format!(
            "[{},{},[\"1\",\"0\"]]",
            fq2_string::<C>(&p.x),
            fq2_string::<C>(&p.y)
        )
    }
}

/// `proof.json` in snarkjs' key order. Written by hand rather than through `serde_json`
/// because `serde_json`'s default map is sorted, which would emit `curve` first and make
/// a diff against snarkjs' own output unreadable. The bytes are still ordinary JSON.
pub fn proof_to_string<C: Curve>(p: &ProofOf<C>) -> String {
    format!(
        "{{\n \"pi_a\": {},\n \"pi_b\": {},\n \"pi_c\": {},\n \"protocol\": \"groth16\",\n \"curve\": \"{}\"\n}}\n",
        g1_string::<C>(&p.a),
        g2_string::<C>(&p.b),
        g1_string::<C>(&p.c),
        C::ID.snarkjs_name(),
    )
}

/// `public.json`: a flat array of decimal strings, one per public signal.
pub fn public_to_string<F: PrimeField>(public: &[F]) -> String {
    let items: Vec<String> = public.iter().map(|x| format!("\"{}\"", dec(*x))).collect();
    format!("[\n {}\n]\n", items.join(",\n "))
}

fn checked_g1<C: Curve>(
    x: C::BaseField,
    y: C::BaseField,
    what: &str,
) -> Result<C::G1Affine, JsonError> {
    let p = C::G1Affine::new_unchecked(x, y);
    if !p.is_on_curve() {
        return err(format!("{what}: point is not on the curve"));
    }
    if !p.is_in_correct_subgroup_assuming_on_curve() {
        return err(format!("{what}: point is not in the prime-order subgroup"));
    }
    Ok(p)
}

fn checked_g2<C: Curve>(
    x: ark_ff::Fp2<C::Fq2Config>,
    y: ark_ff::Fp2<C::Fq2Config>,
    what: &str,
) -> Result<C::G2Affine, JsonError> {
    let p = C::G2Affine::new_unchecked(x, y);
    if !p.is_on_curve() {
        return err(format!("{what}: point is not on the curve"));
    }
    // G2 has a large cofactor on both curves, so this check is doing real work here: an
    // attacker-supplied off-subgroup B would otherwise reach the Miller loop.
    if !p.is_in_correct_subgroup_assuming_on_curve() {
        return err(format!("{what}: point is not in the prime-order subgroup"));
    }
    Ok(p)
}

/// `[x, y, z]` with `z` exactly `"1"`, or exactly `["0","1","0"]` for the point at
/// infinity, which is what [`proof_to_string`] and snarkjs write.
///
/// Every coordinate is parsed before `z` is looked at. The reader used to return the
/// identity on `z == 0` without reading `x` and `y`, so `[{"lol":1},[1,2,3],"0"]` was an
/// accepted `pi_a`, and it divided through by any other nonzero `z`, which gave every
/// proof about 2^254 accepted encodings. Neither is anything snarkjs writes.
pub fn read_g1(v: &Value, what: &str) -> Result<G1Affine, JsonError> {
    read_g1_of::<Bn254>(v, what)
}

/// [`read_g1`] on any curve.
pub fn read_g1_of<C: Curve>(v: &Value, what: &str) -> Result<C::G1Affine, JsonError> {
    g1::<C>(v, what, Strictness::Compatible)
}

fn g1<C: Curve>(v: &Value, what: &str, strictness: Strictness) -> Result<C::G1Affine, JsonError> {
    let a = elements(v, 3, what)?;
    let x: C::BaseField = parse_field_with(&a[0], what, strictness)?;
    let y: C::BaseField = parse_field_with(&a[1], what, strictness)?;
    let z: C::BaseField = parse_field_with(&a[2], what, strictness)?;
    if z.is_zero() {
        if x.is_zero() && y.is_one() {
            return Ok(C::G1Affine::identity());
        }
        return err(format!(
            "{what}: z = 0 but (x, y) is not ffjavascript's (0, 1)"
        ));
    }
    if !z.is_one() {
        return err(format!("{what}: z = {}, expected 1", dec(z)));
    }
    checked_g1::<C>(x, y, what)
}

fn read_fq2<C: Curve>(
    v: &Value,
    what: &str,
    strictness: Strictness,
) -> Result<ark_ff::Fp2<C::Fq2Config>, JsonError> {
    let a = elements(v, 2, what)?;
    Ok(ark_ff::Fp2::new(
        parse_field_with(&a[0], what, strictness)?,
        parse_field_with(&a[1], what, strictness)?,
    ))
}

/// `[x, y, z]` over `Fq2`, with `z` exactly `["1","0"]`, or the whole point exactly
/// `[["0","0"],["1","0"],["0","0"]]` for infinity. Same rules as [`read_g1`].
pub fn read_g2(v: &Value, what: &str) -> Result<G2Affine, JsonError> {
    read_g2_of::<Bn254>(v, what)
}

/// [`read_g2`] on any curve.
pub fn read_g2_of<C: Curve>(v: &Value, what: &str) -> Result<C::G2Affine, JsonError> {
    g2::<C>(v, what, Strictness::Compatible)
}

fn g2<C: Curve>(v: &Value, what: &str, strictness: Strictness) -> Result<C::G2Affine, JsonError> {
    let a = elements(v, 3, what)?;
    let x = read_fq2::<C>(&a[0], what, strictness)?;
    let y = read_fq2::<C>(&a[1], what, strictness)?;
    let z = read_fq2::<C>(&a[2], what, strictness)?;
    if z.is_zero() {
        if x.is_zero() && y.is_one() {
            return Ok(C::G2Affine::identity());
        }
        return err(format!(
            "{what}: z = 0 but (x, y) is not ffjavascript's (0, 1)"
        ));
    }
    if !z.is_one() {
        return err(format!("{what}: z is not [1, 0]"));
    }
    checked_g2::<C>(x, y, what)
}

pub fn proof_from_value(v: &Value) -> Result<Proof, JsonError> {
    proof_from_value_of::<Bn254>(v)
}

/// [`proof_from_value`] on any curve. The `curve` tag, when present, must be the name
/// snarkjs writes for `C`.
pub fn proof_from_value_of<C: Curve>(v: &Value) -> Result<ProofOf<C>, JsonError> {
    proof_from_value_with::<C>(v, Strictness::Compatible)
}

/// [`proof_from_value_of`], every coordinate read by [`parse_field_with`].
pub fn proof_from_value_with<C: Curve>(
    v: &Value,
    strictness: Strictness,
) -> Result<ProofOf<C>, JsonError> {
    // The protocol/curve tags are cheap to check and turn "the pairing failed" into
    // "you handed me a plonk proof", which is a different bug entirely.
    match v.get("protocol").and_then(Value::as_str) {
        Some("groth16") | None => {}
        Some(other) => return err(format!("proof protocol is {other:?}, expected groth16")),
    }
    let name = C::ID.snarkjs_name();
    match v.get("curve").and_then(Value::as_str) {
        None => {}
        Some(n) if n == name => {}
        Some(other) => return err(format!("proof curve is {other:?}, expected {name}")),
    }
    let field = |k: &str| {
        v.get(k)
            .ok_or_else(|| JsonError(format!("proof has no {k}")))
    };
    Ok(ProofOf {
        a: g1::<C>(field("pi_a")?, "pi_a", strictness)?,
        b: g2::<C>(field("pi_b")?, "pi_b", strictness)?,
        c: g1::<C>(field("pi_c")?, "pi_c", strictness)?,
    })
}

/// `public.json` as a flat array of decimal strings.
pub fn public_from_value(v: &Value) -> Result<Vec<Fr>, JsonError> {
    public_from_value_of(v)
}

/// [`public_from_value`] in any scalar field.
pub fn public_from_value_of<F: PrimeField>(v: &Value) -> Result<Vec<F>, JsonError> {
    public_from_value_with(v, Strictness::Compatible)
}

/// [`public_from_value_of`], every signal read by [`parse_field_with`].
pub fn public_from_value_with<F: PrimeField>(
    v: &Value,
    strictness: Strictness,
) -> Result<Vec<F>, JsonError> {
    let Some(a) = v.as_array() else {
        return err("expected a flat JSON array of public signals");
    };
    a.iter()
        .enumerate()
        .map(|(i, x)| parse_field_with::<F>(x, &format!("public signal {i}"), strictness))
        .collect()
}

/// Parse a whole `proof.json` document.
pub fn proof_from_str(text: &str) -> Result<Proof, JsonError> {
    proof_from_str_of::<Bn254>(text)
}

/// [`proof_from_str`] on any curve.
pub fn proof_from_str_of<C: Curve>(text: &str) -> Result<ProofOf<C>, JsonError> {
    proof_from_str_with::<C>(text, Strictness::Compatible)
}

/// [`proof_from_str_of`] under [`proof_from_value_with`]'s rules.
pub fn proof_from_str_with<C: Curve>(
    text: &str,
    strictness: Strictness,
) -> Result<ProofOf<C>, JsonError> {
    let v: Value = serde_json::from_str(text)
        .map_err(|e| JsonError(format!("proof is not valid JSON: {e}")))?;
    proof_from_value_with::<C>(&v, strictness)
}

/// Parse a whole `public.json` document.
pub fn public_from_str(text: &str) -> Result<Vec<Fr>, JsonError> {
    public_from_str_of(text)
}

/// [`public_from_str`] in any scalar field.
pub fn public_from_str_of<F: PrimeField>(text: &str) -> Result<Vec<F>, JsonError> {
    public_from_str_with(text, Strictness::Compatible)
}

/// [`public_from_str_of`] under [`public_from_value_with`]'s rules.
pub fn public_from_str_with<F: PrimeField>(
    text: &str,
    strictness: Strictness,
) -> Result<Vec<F>, JsonError> {
    let v: Value = serde_json::from_str(text)
        .map_err(|e| JsonError(format!("public signals are not valid JSON: {e}")))?;
    public_from_value_with(&v, strictness)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIG: &str =
        "9020364924940609075849147236082127323856579967152124139933407338728413863223";
    const R: &str = "21888242871839275222246405745257275088548364400416034343698204186575808495617";

    fn public(s: &str, strictness: Strictness) -> Result<Vec<Fr>, JsonError> {
        public_from_str_with(&format!("[\"{s}\", \"1\"]"), strictness)
    }

    /// The audit's `public_alt.json` and `public_us.json`, which `groth16 verify` took as
    /// the signal they spell and snarkjs 0.7.6 refuses.
    #[test]
    fn a_signal_has_one_spelling_snarkjs_does_not_refuse() {
        let sig: Fr = public(SIG, Strictness::Strict).unwrap()[0];
        for s in [
            format!("+{SIG}"),
            format!("+00{SIG}"),
            format!("{}_{}", &SIG[..10], &SIG[10..]),
            "+0_0_1".into(),
            format!(" {SIG}"),
        ] {
            for strictness in [Strictness::Compatible, Strictness::Strict] {
                let e = public(&s, strictness).unwrap_err().to_string();
                assert!(e.contains("is not a decimal integer"), "{e}");
            }
        }
        let padded = format!("00{SIG}");
        assert_eq!(public(&padded, Strictness::Compatible).unwrap()[0], sig);
        let e = public(&padded, Strictness::Strict).unwrap_err().to_string();
        assert!(
            e.contains("public signal 0") && e.contains("leading zeros"),
            "{e}"
        );
    }

    #[test]
    fn a_signal_from_r_up_is_refused() {
        let r_plus_1 = format!("{}8", &R[..R.len() - 1]);
        for s in [R, &r_plus_1, &format!("0{R}")] {
            let e = public(s, Strictness::Compatible).unwrap_err().to_string();
            assert!(e.contains("not less than the field modulus"), "{e}");
        }
    }

    /// The audit's `public_big4.json`: 4 MB of digits in one signal, 14 s before the fix.
    #[test]
    fn a_4_mb_signal_is_refused_at_once() {
        let text = format!("[\"{}\"]", "9".repeat(4 << 20));
        let start = std::time::Instant::now();
        let e = public_from_str(&text).unwrap_err().to_string();
        let took = start.elapsed();
        assert!(e.contains("not less than the field modulus"), "{e}");
        assert!(e.len() < 200, "the message echoes the whole string");
        assert!(took < std::time::Duration::from_millis(500), "{took:?}");
    }

    #[test]
    fn proof_coordinates_follow_the_same_rules() {
        let g1 = |x: &str| format!("[\"{x}\",\"2\",\"1\"]");
        let g2 = r#"[["0","0"],["1","0"],["0","0"]]"#;
        let proof = |x: &str| {
            format!(
                "{{\"pi_a\":{},\"pi_b\":{g2},\"pi_c\":{},\"protocol\":\"groth16\"}}",
                g1(x),
                g1("1")
            )
        };
        let ok = proof_from_str_with::<Bn254>(&proof("1"), Strictness::Strict).unwrap();
        assert_eq!(proof_from_str(&proof("0001")).unwrap(), ok);
        let e = proof_from_str_with::<Bn254>(&proof("0001"), Strictness::Strict)
            .unwrap_err()
            .to_string();
        assert!(e.contains("pi_a") && e.contains("leading zeros"), "{e}");
        for x in ["+1", "0_1"] {
            let e = proof_from_str(&proof(x)).unwrap_err().to_string();
            assert!(e.contains("is not a decimal integer"), "{e}");
        }
    }
}
