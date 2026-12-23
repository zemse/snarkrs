//! Field elements as the decimal strings of snarkjs' JSON: `public.json`, `proof.json` and
//! `verification_key.json`.
//!
//! snarkjs 0.7.6 runs every such string through `unstringifyBigInts`, which converts only
//! `/^[0-9]+$/` and `0x` hex (`ffjavascript/src/utils.js:23-27`). Any other string stays a
//! string and the verify fails or refuses it: `"+5"`, `" 5"`, `"-5"` and `"5_0"` are all
//! rejected, `"005"` and `"0x5"` are accepted. This reader takes digits alone, so it refuses
//! the sign and the separator `BigUint`'s own parser allows, and hex as it always has.
//!
//! Leading zeros are the one form snarkjs reads and never writes. They make one value many
//! strings, which matters to anything that keys a table on the string, so they are taken
//! with a warning by default and refused under [`Strictness::Strict`].
//!
//! The length check comes before the parse. `BigUint`'s decimal parse is quadratic, and a
//! verifier that parsed a 4 MB string before comparing it with the modulus spent 14 s on
//! it; here anything with more significant digits than the modulus is refused unparsed,
//! and the zeros in front are only counted.

use num_bigint::BigUint;
use snarkrs_field::PrimeField;

/// How a reader treats input that snarkjs accepts but never writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Strictness {
    /// Accept it, with a warning on stderr, so every file snarkjs verifies still reads.
    #[default]
    Compatible,
    /// Refuse it.
    Strict,
}

/// Why a string is not a field element.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DecimalError {
    #[error("{0} is not a decimal integer")]
    NotDecimal(String),
    #[error("{0} is not less than the field modulus")]
    NotBelowModulus(String),
    #[error("{0} has leading zeros")]
    LeadingZeros(String),
}

/// At most this many characters of a bad string go into a message.
const SHOWN: usize = 96;

/// `s` quoted, cut short when it is long, so a multi-megabyte string is not echoed back.
pub fn excerpt(s: &str) -> String {
    let mut chars = s.char_indices();
    match chars.nth(SHOWN) {
        None => format!("{s:?}"),
        Some((cut, _)) => format!("{:?}... ({} bytes)", &s[..cut], s.len()),
    }
}

/// `s` as an element of `F`, in time linear in its length.
///
/// `what` names the value in the warning a [`Strictness::Compatible`] read prints for
/// leading zeros.
pub fn parse<F: PrimeField>(
    s: &str,
    what: &str,
    strictness: Strictness,
) -> Result<F, DecimalError> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(DecimalError::NotDecimal(excerpt(s)));
    }
    let digits = s.trim_start_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    if digits.len() != s.len() {
        if strictness == Strictness::Strict {
            return Err(DecimalError::LeadingZeros(excerpt(s)));
        }
        eprintln!(
            "warning: {what}: {} has leading zeros, which snarkjs accepts but never writes",
            excerpt(s)
        );
    }
    let modulus = snarkrs_field::biguint::modulus::<F>();
    if digits.len() > modulus.to_string().len() {
        return Err(DecimalError::NotBelowModulus(excerpt(s)));
    }
    let n: BigUint = digits.parse().expect("ASCII digits");
    if n >= modulus {
        return Err(DecimalError::NotBelowModulus(excerpt(s)));
    }
    Ok(snarkrs_field::biguint::from_biguint(&n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::Fr;

    const R: &str = "21888242871839275222246405745257275088548364400416034343698204186575808495617";

    #[test]
    fn digits_alone_are_field_elements() {
        let c = Strictness::Compatible;
        assert_eq!(parse::<Fr>("0", "x", c), Ok(Fr::from(0u64)));
        assert_eq!(parse::<Fr>("12345", "x", c), Ok(Fr::from(12345u64)));
        let r_minus_1 = format!("{}6", &R[..R.len() - 1]);
        assert_eq!(parse::<Fr>(&r_minus_1, "x", c), Ok(-Fr::from(1u64)));
    }

    /// The sign, the separator, whitespace and a fraction are refused by `snarkjs groth16
    /// verify` 0.7.6 in `public.json` and `proof.json`; `BigUint` took the first two. Hex
    /// snarkjs reads, and this reader never has.
    #[test]
    fn what_snarkjs_refuses_is_refused() {
        for s in [
            "", "+5", "+005", "-5", " 5", "5 ", "5_0", "+0_0_1", "5.0", "5e3", "٣", "0x5",
        ] {
            for strictness in [Strictness::Compatible, Strictness::Strict] {
                assert!(
                    matches!(
                        parse::<Fr>(s, "x", strictness),
                        Err(DecimalError::NotDecimal(_))
                    ),
                    "{s:?}"
                );
            }
        }
    }

    #[test]
    fn values_from_the_modulus_up_are_refused() {
        let over = format!("1{R}");
        for s in [R, &over, &"9".repeat(78), &format!("000{R}")] {
            assert!(
                matches!(
                    parse::<Fr>(s, "x", Strictness::Compatible),
                    Err(DecimalError::NotBelowModulus(_))
                ),
                "{s}"
            );
        }
    }

    #[test]
    fn leading_zeros_warn_unless_strict() {
        for (s, v) in [
            ("00", 0u64),
            ("007", 7),
            (&*format!("{}5", "0".repeat(1000)), 5),
        ] {
            assert_eq!(parse::<Fr>(s, "x", Strictness::Compatible), Ok(Fr::from(v)));
            assert!(matches!(
                parse::<Fr>(s, "x", Strictness::Strict),
                Err(DecimalError::LeadingZeros(_))
            ));
        }
    }

    /// The audit's 4 MB `public.json` signal took 14 s through `BigUint`'s parse.
    #[test]
    fn a_long_string_is_refused_before_it_is_parsed() {
        let digits = "1".repeat(4 << 20);
        let padded = format!("{}{}", "0".repeat(2 << 20), "1".repeat(2 << 20));
        let zeros = format!("{}1", "0".repeat(4 << 20));
        let start = std::time::Instant::now();
        for s in [&digits, &padded] {
            let e = parse::<Fr>(s, "x", Strictness::Compatible).unwrap_err();
            assert!(matches!(e, DecimalError::NotBelowModulus(_)));
            assert!(e.to_string().len() < 200, "{e}");
        }
        assert_eq!(
            parse::<Fr>(&zeros, "x", Strictness::Compatible),
            Ok(Fr::from(1u64))
        );
        let took = start.elapsed();
        assert!(took < std::time::Duration::from_millis(500), "{took:?}");
    }

    #[test]
    fn excerpt_cuts_long_strings_on_a_character() {
        assert_eq!(excerpt("12"), "\"12\"");
        let long = "é".repeat(200);
        let e = excerpt(&long);
        assert!(e.ends_with("... (400 bytes)"), "{e}");
        assert_eq!(e.chars().filter(|&c| c == 'é').count(), SHOWN);
    }
}
