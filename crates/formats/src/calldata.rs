//! `zkey export soliditycalldata` (alias `generatecall`) for a groth16 proof: the argument
//! list a Solidity `verifyProof` call takes, as the one line snarkjs 0.7.6 prints.
//!
//! `groth16_exportsoliditycalldata.js:22-44`, which is string assembly over
//! `unstringifyBigInts(proof)` and `unstringifyBigInts(public)`:
//!
//! * **Every number is `"0x"` plus 64 lowercase hex digits**, left padded with zeros
//!   (`p256`). A value wider than 256 bits is not truncated; the padding loop only ever
//!   adds.
//! * **The G2 coordinates are swapped**, `[x1, x0]` then `[y1, y0]`, because the EVM
//!   precompile wants `Fq2` imaginary part first. `pi_b[2]`, the projective `z`, is
//!   dropped along with `pi_a[2]` and `pi_c[2]`.
//! * **Separators are not uniform.** The proof points are joined with `", "` and `","`
//!   where the template happens to have them, and the public inputs with a bare `","`.
//!   This is what makes the output impossible to produce by serialising a JSON array.
//!
//! `unstringifyBigInts` only converts strings that are all decimal digits or `0x` hex
//! (`ffjavascript/src/utils.js:23-27`). Any other string survives as itself and `p256`
//! pads it as text, and a JSON number goes through `Number.prototype.toString(16)`. Both
//! are reproduced for the cases that have one meaning; a value snarkjs would crash on (a
//! missing coordinate, `null`) or print as a float in base 16 is an error here instead.
//!
//! Which exporter runs is decided by the caller on `proof.protocol` (`cli.js:678-686`);
//! this is the `"groth16"` arm.

use num_bigint::BigUint;
use serde_json::Value;

use crate::FormatError;

/// `snarkjs zkey export soliditycalldata <public.json> <proof.json>` for a groth16 proof:
/// the text it prints, without the trailing newline `console.log` adds.
pub fn groth16_solidity_calldata(proof: &Value, public: &Value) -> Result<String, FormatError> {
    let at = |path: &[usize], key: &str| -> Result<String, FormatError> {
        let mut v = proof
            .get(key)
            .ok_or_else(|| FormatError::BadJson(format!("proof has no {key}")))?;
        for &i in path {
            v = v
                .get(i)
                .ok_or_else(|| FormatError::BadJson(format!("proof {key} has no element {i}")))?;
        }
        p256(v)
    };
    let inputs = public
        .as_array()
        .ok_or_else(|| FormatError::BadJson("public signals are not an array".into()))?
        .iter()
        .map(p256)
        .collect::<Result<Vec<_>, _>>()?
        .join(",");
    Ok(format!(
        "[{}, {}],[[{}, {}],[{}, {}]],[{}, {}],[{}]",
        at(&[0], "pi_a")?,
        at(&[1], "pi_a")?,
        at(&[0, 1], "pi_b")?,
        at(&[0, 0], "pi_b")?,
        at(&[1, 1], "pi_b")?,
        at(&[1, 0], "pi_b")?,
        at(&[0], "pi_c")?,
        at(&[1], "pi_c")?,
        inputs,
    ))
}

/// `zkey export soliditycalldata` for a BLS12-381 groth16 proof: the arguments of the
/// EIP-2537 contract `zkey export solidityverifier` writes for a BLS12-381 key.
///
/// snarkjs 0.7.6 runs the BN254 exporter above on a BLS12-381 proof and prints 96-digit
/// words no ABI accepts, so this is snarkjs 0.8's line instead, whose contract takes the
/// same arguments as ours. Each `Fp` coordinate is two words, the high 128 bits then the
/// low 256 (EIP-2537's 64-byte encoding), and the G2 halves keep `proof.json`'s `c0, c1`
/// order, which is EIP-2537's:
///
/// `[ax_hi, ax_lo, ay_hi, ay_lo],[bx0_hi, bx0_lo, bx1_hi, bx1_lo, by0_hi, by0_lo, by1_hi,
/// by1_lo],[cx_hi, cx_lo, cy_hi, cy_lo],[pub...]`, every word `"0x"` and 64 hex digits,
/// with no space after a comma. A point with `z = 0` is all zeros, EIP-2537's infinity.
///
/// With no public signals the last array is one zero, which the contract takes there.
///
/// Numbers must be decimal or `0x` hex strings. A coordinate of 384 bits or more, or a
/// public signal of more than 256, has no encoding and is an error.
pub fn groth16_solidity_calldata_bls12_381(
    proof: &Value,
    public: &Value,
) -> Result<String, FormatError> {
    let fp = |path: &[usize], key: &str| -> Result<String, FormatError> {
        let mut v = proof
            .get(key)
            .ok_or_else(|| FormatError::BadJson(format!("proof has no {key}")))?;
        for &i in path {
            v = v
                .get(i)
                .ok_or_else(|| FormatError::BadJson(format!("proof {key} has no element {i}")))?;
        }
        let n = strict_number(v)?;
        if is_infinity(&proof[key]) {
            return Ok(format!("{0},{0}", word(&BigUint::ZERO)));
        }
        if n.bits() > 384 {
            return Err(FormatError::BadJson(format!(
                "proof {key} coordinate {n} does not fit an EIP-2537 field element"
            )));
        }
        let lo = &n & ((BigUint::from(1u8) << 256) - 1u8);
        Ok(format!("{},{}", word(&(&n >> 256)), word(&lo)))
    };
    let mut inputs = public
        .as_array()
        .ok_or_else(|| FormatError::BadJson("public signals are not an array".into()))?
        .iter()
        .map(|v| {
            let n = strict_number(v)?;
            if n.bits() > 256 {
                return Err(FormatError::BadJson(format!(
                    "public signal {n} does not fit a uint256"
                )));
            }
            Ok(word(&n))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if inputs.is_empty() {
        inputs.push(word(&BigUint::ZERO));
    }
    Ok(format!(
        "[{},{}],[{},{},{},{}],[{},{}],[{}]",
        fp(&[0], "pi_a")?,
        fp(&[1], "pi_a")?,
        fp(&[0, 0], "pi_b")?,
        fp(&[0, 1], "pi_b")?,
        fp(&[1, 0], "pi_b")?,
        fp(&[1, 1], "pi_b")?,
        fp(&[0], "pi_c")?,
        fp(&[1], "pi_c")?,
        inputs.join(","),
    ))
}

/// A decimal or `0x` hex string as a number.
fn strict_number(v: &Value) -> Result<BigUint, FormatError> {
    let s = v
        .as_str()
        .ok_or_else(|| FormatError::BadJson(format!("{v} is not a number string")))?;
    let parsed = if let Some(h) = s.strip_prefix("0x") {
        is_all(h, |c| c.is_ascii_hexdigit()).then(|| BigUint::parse_bytes(h.as_bytes(), 16))
    } else {
        is_all(s, |c| c.is_ascii_digit()).then(|| BigUint::parse_bytes(s.as_bytes(), 10))
    };
    parsed
        .flatten()
        .ok_or_else(|| FormatError::BadJson(format!("{s:?} is not a decimal or 0x hex number")))
}

/// Whether the projective `z` of a proof point is there and zero.
fn is_infinity(p: &Value) -> bool {
    let zero = |v: &Value| strict_number(v).is_ok_and(|n| n == BigUint::ZERO);
    match p.get(2) {
        Some(Value::Array(z)) => z.iter().all(zero),
        Some(z) => zero(z),
        None => false,
    }
}

/// `n < 2^256` as `"0x"` and 64 hex digits, quoted.
fn word(n: &BigUint) -> String {
    format!("\"0x{:0>64}\"", n.to_str_radix(16))
}

/// `p256` over what `unstringifyBigInts` left behind, quoted.
fn p256(v: &Value) -> Result<String, FormatError> {
    let hex = match v {
        Value::String(s) => {
            let parsed = if let Some(h) = s.strip_prefix("0x") {
                is_all(h, |c| c.is_ascii_hexdigit()).then(|| BigUint::parse_bytes(h.as_bytes(), 16))
            } else {
                is_all(s, |c| c.is_ascii_digit()).then(|| BigUint::parse_bytes(s.as_bytes(), 10))
            };
            match parsed.flatten() {
                Some(n) => n.to_str_radix(16),
                // Not a number to ffjavascript, so it is still a string, and
                // `String.prototype.toString(16)` ignores the radix.
                None => s.clone(),
            }
        }
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                js_int_hex(u as f64, u)
            } else if let Some(i) = n.as_i64() {
                format!("-{}", js_int_hex(i.unsigned_abs() as f64, i.unsigned_abs()))
            } else {
                return Err(FormatError::BadJson(format!(
                    "{n} is not an integer; snarkjs would print it as a base-16 float"
                )));
            }
        }
        other => {
            return Err(FormatError::BadJson(format!(
                "{other} is not a number snarkjs can print as calldata"
            )))
        }
    };
    let pad = 64usize.saturating_sub(hex.chars().count());
    Ok(format!("\"0x{}{hex}\"", "0".repeat(pad)))
}

fn is_all(s: &str, f: impl Fn(char) -> bool) -> bool {
    !s.is_empty() && s.chars().all(f)
}

/// `Number.prototype.toString(16)` of an integer that `JSON.parse` has already rounded to
/// a double. Exact below 2^53; above it the double is the value snarkjs sees.
fn js_int_hex(as_double: f64, exact: u64) -> String {
    if exact < (1u64 << 53) {
        format!("{exact:x}")
    } else {
        format!("{:x}", as_double as u128)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p256_follows_unstringify() {
        let s = |v: &str| p256(&Value::String(v.into())).unwrap();
        assert_eq!(s("255"), format!("\"0x{}ff\"", "0".repeat(62)));
        assert_eq!(s("0xFF"), format!("\"0x{}ff\"", "0".repeat(62)));
        assert_eq!(s("007"), format!("\"0x{}7\"", "0".repeat(63)));
        // Left alone by `unstringifyBigInts`, then padded as text.
        assert_eq!(s("-5"), format!("\"0x{}-5\"", "0".repeat(62)));
        assert_eq!(
            p256(&serde_json::json!(-5)).unwrap(),
            format!("\"0x{}-5\"", "0".repeat(62))
        );
        assert_eq!(
            p256(&serde_json::json!(16)).unwrap(),
            format!("\"0x{}10\"", "0".repeat(62))
        );
        assert!(p256(&Value::Null).is_err());
        assert!(p256(&serde_json::json!(1.5)).is_err());
    }

    /// Each coordinate splits at bit 256, and the G2 halves stay in `proof.json` order.
    #[test]
    fn bls12_381_calldata_splits_each_coordinate() {
        let hi_lo = |hi: u64, lo: u64| format!("\"0x{hi:064x}\",\"0x{lo:064x}\"");
        // 3 * 2^256 + 5.
        let big = "347376267711948586270712955026063723559809953996921692118372752023739388919813";
        let proof = serde_json::json!({
            "pi_a": [big, "1", "1"],
            "pi_b": [["2", "3"], ["4", "0x10"], ["1", "0"]],
            "pi_c": ["6", "7", "1"],
        });
        let got = groth16_solidity_calldata_bls12_381(&proof, &serde_json::json!(["9"])).unwrap();
        assert_eq!(
            got,
            format!(
                "[{},{}],[{},{},{},{}],[{},{}],[\"0x{:064x}\"]",
                hi_lo(3, 5),
                hi_lo(0, 1),
                hi_lo(0, 2),
                hi_lo(0, 3),
                hi_lo(0, 4),
                hi_lo(0, 16),
                hi_lo(0, 6),
                hi_lo(0, 7),
                9
            )
        );
        let mut zero = proof.clone();
        zero["pi_c"] = serde_json::json!(["0", "1", "0"]);
        let got = groth16_solidity_calldata_bls12_381(&zero, &serde_json::json!(["9"])).unwrap();
        assert!(got.contains(&format!(",[{0},{0}],[", hi_lo(0, 0))), "{got}");
        let got = groth16_solidity_calldata_bls12_381(&proof, &serde_json::json!([])).unwrap();
        assert!(got.ends_with(&format!(",[\"0x{:064x}\"]", 0)), "{got}");
        let wide = serde_json::json!({
            "pi_a": [format!("0x1{}", "0".repeat(96)), "1"],
            "pi_b": [["2", "3"], ["4", "5"]],
            "pi_c": ["6", "7"],
        });
        assert!(groth16_solidity_calldata_bls12_381(&wide, &serde_json::json!([])).is_err());
        assert!(groth16_solidity_calldata_bls12_381(&proof, &serde_json::json!([-1])).is_err());
    }
}
