//! A circuit's input JSON, read the way `snarkjs wtns calculate` reads it.
//!
//! snarkjs runs `JSON.parse`, then ffjavascript's `unstringifyBigInts`, then circom_runtime's
//! `flatArray` and `normalize` (`BigInt(v) % p`, lifted to `[0, p)`). Every step leaves a
//! trace in what a given file means, so each is reproduced rather than approximated:
//!
//! - A JSON number is a double, so `12345678901234567890` is the integer nearest to it,
//!   not that integer, and `1.5` is a RangeError.
//! - A string goes through `BigInt(string)`: surrounding whitespace is dropped, the empty
//!   string is 0, `0x`, `0o` and `0b` prefixes work without a sign, decimal takes one.
//! - `true` is 1, `false` 0, `null` a TypeError and an object a SyntaxError.
//! - Nested arrays flatten depth first.
//! - Keys keep `Object.keys` order: array-index keys ascending, then the rest in the order
//!   the file first names them, and a repeated key keeps its first place and its last
//!   value. The order decides which error a bad file reports, and whether the circuit ran
//!   (and logged) before it.

use std::collections::HashMap;

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

use snarkrs_field::PrimeField;

use crate::{JsKind, WitnessError};

/// A parsed JSON value, keeping what `serde_json::Value` would lose: object key order and
/// the fact that every number is a double.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// The circuit's inputs: signal names in the order they are set, each with its values.
#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub(crate) signals: Vec<(String, Json)>,
}

impl Input {
    /// `JSON.parse` of the file's text, keys in `Object.keys` order.
    pub fn from_json_str(text: &str) -> Result<Self, WitnessError> {
        let json: Json = serde_json::from_str(text).map_err(|e| WitnessError::Js {
            kind: JsKind::SyntaxError,
            message: format!("{e} is not valid JSON"),
        })?;
        Self::from_json(json)
    }

    /// From a `serde_json::Value`. Its objects are sorted by key unless serde_json's
    /// `preserve_order` is on, so the signals are set in that order; for a well-formed
    /// input the witness is the same either way.
    pub fn from_value(value: &serde_json::Value) -> Result<Self, WitnessError> {
        Self::from_json(Json::from(value))
    }

    fn from_json(json: Json) -> Result<Self, WitnessError> {
        let signals = match json {
            Json::Object(o) => o,
            Json::Array(a) => a
                .into_iter()
                .enumerate()
                .map(|(i, v)| (i.to_string(), v))
                .collect(),
            Json::String(s) => s
                .chars()
                .enumerate()
                .map(|(i, c)| (i.to_string(), Json::String(c.to_string())))
                .collect(),
            Json::Null => {
                return Err(WitnessError::Js {
                    kind: JsKind::TypeError,
                    message: "Cannot convert undefined or null to object".into(),
                })
            }
            Json::Bool(_) | Json::Number(_) => Vec::new(),
        };
        Ok(Self { signals })
    }

    /// The signal names, in the order they will be set.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.signals.iter().map(|(k, _)| k.as_str())
    }
}

impl TryFrom<&serde_json::Value> for Input {
    type Error = WitnessError;
    fn try_from(v: &serde_json::Value) -> Result<Self, WitnessError> {
        Self::from_value(v)
    }
}

impl From<&serde_json::Value> for Json {
    fn from(v: &serde_json::Value) -> Self {
        use serde_json::Value as V;
        match v {
            V::Null => Json::Null,
            V::Bool(b) => Json::Bool(*b),
            V::Number(n) => Json::Number(n.as_f64().unwrap_or(f64::NAN)),
            V::String(s) => Json::String(s.clone()),
            V::Array(a) => Json::Array(a.iter().map(Json::from).collect()),
            V::Object(o) => Json::Object(order_keys(
                o.iter().map(|(k, v)| (k.clone(), Json::from(v))).collect(),
            )),
        }
    }
}

/// `OrdinaryOwnPropertyKeys`: array indices (canonical decimal, below 2^32 - 1) ascending,
/// then every other key in insertion order. `entries` has no duplicates.
fn order_keys(entries: Vec<(String, Json)>) -> Vec<(String, Json)> {
    let (mut idx, rest): (Vec<_>, Vec<_>) = entries
        .into_iter()
        .partition(|(k, _)| array_index(k).is_some());
    idx.sort_by_key(|(k, _)| array_index(k));
    idx.extend(rest);
    idx
}

fn array_index(k: &str) -> Option<u32> {
    let n: u32 = k.parse().ok()?;
    (n != u32::MAX && n.to_string() == k).then_some(n)
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, b: bool) -> Result<Json, E> {
                Ok(Json::Bool(b))
            }
            // Rounded to the nearest double, which is what JSON.parse does with the digits.
            fn visit_u64<E>(self, n: u64) -> Result<Json, E> {
                Ok(Json::Number(n as f64))
            }
            fn visit_i64<E>(self, n: i64) -> Result<Json, E> {
                Ok(Json::Number(n as f64))
            }
            fn visit_f64<E>(self, n: f64) -> Result<Json, E> {
                Ok(Json::Number(n))
            }
            fn visit_str<E>(self, s: &str) -> Result<Json, E> {
                Ok(Json::String(s.to_owned()))
            }
            fn visit_string<E>(self, s: String) -> Result<Json, E> {
                Ok(Json::String(s))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut v = Vec::new();
                while let Some(x) = seq.next_element()? {
                    v.push(x);
                }
                Ok(Json::Array(v))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                let mut v: Vec<(String, Json)> = Vec::new();
                let mut at: HashMap<String, usize> = HashMap::new();
                while let Some((k, x)) = map.next_entry::<String, Json>()? {
                    // JSON.parse: a repeated key keeps its first position and its last value.
                    match at.get(&k) {
                        Some(&i) => v[i].1 = x,
                        None => {
                            at.insert(k.clone(), v.len());
                            v.push((k, x));
                        }
                    }
                }
                Ok(Json::Object(order_keys(v)))
            }
        }
        d.deserialize_any(V)
    }
}

/// circom_runtime's `flatArray`: arrays flatten depth first, anything else is a leaf.
pub(crate) fn flatten(v: &Json) -> Vec<&Json> {
    fn fill<'a>(out: &mut Vec<&'a Json>, v: &'a Json) {
        match v {
            Json::Array(a) => a.iter().for_each(|x| fill(out, x)),
            other => out.push(other),
        }
    }
    let mut out = Vec::new();
    fill(&mut out, v);
    out
}

/// circom_runtime's `normalize(BigInt(v), p)` for `F`'s prime `p`: `BigInt(v) % p`, lifted
/// to `[0, p)`, with V8's messages for what `BigInt` refuses. The value is reduced in `F` as
/// it is read, a word of digits at a time, so no heap buffer ever holds it and the time is
/// linear in the digits where `BigInt` of a decimal string is quadratic.
pub(crate) fn to_field<F: PrimeField>(v: &Json) -> Result<F, WitnessError> {
    let err = |kind, message: String| WitnessError::Js { kind, message };
    match v {
        Json::Bool(b) => Ok(F::from(*b as u64)),
        Json::Null => Err(err(
            JsKind::TypeError,
            "Cannot convert null to a BigInt".into(),
        )),
        Json::Number(n) => f64_to_field(*n).ok_or_else(|| {
            err(
                JsKind::RangeError,
                format!(
                    "The number {} cannot be converted to a BigInt because it is not an integer",
                    js_number(*n)
                ),
            )
        }),
        Json::String(s) => string_to_field(s).ok_or_else(|| {
            err(
                JsKind::SyntaxError,
                format!("Cannot convert {s} to a BigInt"),
            )
        }),
        Json::Object(_) => Err(err(
            JsKind::SyntaxError,
            "Cannot convert [object Object] to a BigInt".into(),
        )),
        // `flatten` never yields one.
        Json::Array(_) => unreachable!("arrays are flattened before conversion"),
    }
}

/// The exact integer value of an integral double, in `F`.
fn f64_to_field<F: PrimeField>(n: f64) -> Option<F> {
    if !n.is_finite() || n.fract() != 0.0 {
        return None;
    }
    let bits = n.to_bits();
    let negative = bits >> 63 == 1;
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let frac = bits & ((1 << 52) - 1);
    if exp == 0 {
        // Zero or subnormal, and a nonzero subnormal is not integral.
        return Some(F::zero());
    }
    let mantissa = frac | (1 << 52);
    let shift = exp - 1075;
    // An integral double other than zero is at least 1, so a right shift is below 53.
    let mag = if shift >= 0 {
        F::from(mantissa) * F::from(2u64).pow([shift as u64])
    } else {
        F::from(mantissa >> -shift)
    };
    Some(if negative { -mag } else { mag })
}

/// `Number.prototype.toString` for the doubles that reach an error: non-integers, which
/// are always below 1e21, so only the small end switches to exponent form.
fn js_number(n: f64) -> String {
    if n != 0.0 && n.abs() < 1e-6 {
        format!("{n:e}")
    } else {
        format!("{n}")
    }
}

/// `StringToBigInt`, in `F`. None where V8 throws a SyntaxError.
fn string_to_field<F: PrimeField>(s: &str) -> Option<F> {
    let t = s.trim_matches(is_js_space);
    if t.is_empty() {
        return Some(F::zero());
    }
    let b = t.as_bytes();
    if b.len() > 2 && b[0] == b'0' {
        let radix = match b[1] {
            b'x' | b'X' => 16,
            b'o' | b'O' => 8,
            b'b' | b'B' => 2,
            _ => 0,
        };
        if radix != 0 {
            return reduce_digits(&b[2..], radix);
        }
    }
    let (negative, digits) = match b[0] {
        b'-' => (true, &b[1..]),
        b'+' => (false, &b[1..]),
        _ => (false, b),
    };
    let mag = reduce_digits::<F>(digits, 10)?;
    Some(if negative { -mag } else { mag })
}

/// ASCII `digits` in `radix` mod `F`'s prime, as many digits to a word as fit in 64 bits.
/// None unless there is at least one digit and every one is in `radix`.
fn reduce_digits<F: PrimeField>(digits: &[u8], radix: u32) -> Option<F> {
    let value = |c: u8| (c as char).to_digit(radix).map(u64::from);
    if digits.is_empty() || !digits.iter().all(|c| value(*c).is_some()) {
        return None;
    }
    let per_word = match radix {
        2 => 63,
        8 => 21,
        10 => 19,
        _ => 15,
    };
    let mut acc = F::zero();
    for chunk in digits.chunks(per_word) {
        let word = chunk
            .iter()
            .fold(0u64, |w, c| w * u64::from(radix) + value(*c).unwrap_or(0));
        acc = acc * F::from(u64::from(radix).pow(chunk.len() as u32)) + F::from(word);
    }
    Some(acc)
}

/// ECMAScript's WhiteSpace and LineTerminator.
fn is_js_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\x0b' | '\x0c' | '\r' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
    )
}

/// circom_runtime's `fnvHash`: 64-bit FNV-1a over the name's UTF-16 code units, split into
/// the two 32-bit halves the module takes, high first.
pub(crate) fn fnv_hash(name: &str) -> (u32, u32) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for u in name.encode_utf16() {
        h ^= u as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h >> 32) as u32, h as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::{BigInt, BigUint, Sign};
    use snarkrs_field::BigInteger;

    fn prime<F: PrimeField>() -> BigUint {
        BigUint::from_bytes_le(&F::MODULUS.to_bytes_le())
    }

    fn field<F: PrimeField>(v: &Json) -> BigUint {
        BigUint::from_bytes_le(&to_field::<F>(v).unwrap().into_bigint().to_bytes_le())
    }

    /// `n % p`, lifted to `[0, p)`.
    fn lifted(n: &BigInt, p: &BigUint) -> BigUint {
        let p = BigInt::from(p.clone());
        let mut n = n % &p;
        if n.sign() == Sign::Minus {
            n += &p;
        }
        n.magnitude().clone()
    }

    /// `v` reads as the integer `want`, reduced, on both curves.
    fn reads_as(v: &Json, want: &str) {
        let want: BigInt = want.parse().unwrap();
        assert_eq!(
            field::<snarkrs_field::Fr>(v),
            lifted(&want, &prime::<snarkrs_field::Fr>()),
            "{v:?}"
        );
        assert_eq!(
            field::<snarkrs_field::bls12_381::Fr>(v),
            lifted(&want, &prime::<snarkrs_field::bls12_381::Fr>()),
            "{v:?}"
        );
    }

    fn refused(v: &Json) -> WitnessError {
        to_field::<snarkrs_field::Fr>(v).unwrap_err()
    }

    /// `BigInt(s)` by num-bigint, for a string `BigInt` takes: the oracle `to_field` is held to.
    fn bigint_of(s: &str) -> BigInt {
        let t = s.trim_matches(is_js_space);
        let b = t.as_bytes();
        if b.len() > 2 && b[0] == b'0' {
            let radix = match b[1] {
                b'x' | b'X' => 16,
                b'o' | b'O' => 8,
                b'b' | b'B' => 2,
                _ => 0,
            };
            if radix != 0 {
                return BigInt::parse_bytes(&b[2..], radix).unwrap();
            }
        }
        if t.is_empty() {
            return BigInt::default();
        }
        BigInt::parse_bytes(b, 10).unwrap()
    }

    #[test]
    fn keys_follow_object_keys_order() {
        let i = Input::from_json_str(r#"{"b":1,"a":2,"10":3,"2":4,"b":5,"01":6}"#).unwrap();
        assert_eq!(i.names().collect::<Vec<_>>(), ["2", "10", "b", "a", "01"]);
        assert_eq!(i.signals[2].1, Json::Number(5.0));
    }

    #[test]
    fn numbers_are_doubles() {
        let i = Input::from_json_str(r#"{"a":12345678901234567890}"#).unwrap();
        reads_as(&i.signals[0].1, "12345678901234567168");
        reads_as(&Json::Number(-0.0), "0");
        reads_as(&Json::Number(1e21), "1000000000000000000000");
        reads_as(&Json::Number(-3.0), "-3");
        reads_as(&Json::Number(4503599627370497.0), "4503599627370497");
        let two = |e: usize| (BigInt::from(1) << e).to_string();
        reads_as(&Json::Number(2f64.powi(255)), &two(255));
        reads_as(
            &Json::Number(-(2f64.powi(1000))),
            &format!("-{}", two(1000)),
        );
        let max: BigInt = ((BigInt::from(1) << 53) - 1) << 971;
        reads_as(&Json::Number(f64::MAX), &max.to_string());
        reads_as(&Json::Number(f64::MIN), &(-max).to_string());
        let e = refused(&Json::Number(1.5));
        assert_eq!(
            e.to_string(),
            "The number 1.5 cannot be converted to a BigInt because it is not an integer"
        );
        assert_eq!(e.js_name(), "RangeError");
        let e = refused(&Json::Number(1.5e-7));
        assert!(e.to_string().starts_with("The number 1.5e-7 "), "{e}");
        for n in [f64::NAN, f64::INFINITY, f64::MIN_POSITIVE / 2.0] {
            assert_eq!(refused(&Json::Number(n)).js_name(), "RangeError");
        }
    }

    #[test]
    fn strings_follow_string_to_bigint() {
        for (s, want) in [
            ("12", "12"),
            (" 12\n", "12"),
            ("", "0"),
            ("  ", "0"),
            ("-5", "-5"),
            ("+5", "5"),
            ("0x1F", "31"),
            ("0X1f", "31"),
            ("0o17", "15"),
            ("0b101", "5"),
            ("007", "7"),
            ("-0", "0"),
        ] {
            reads_as(&Json::String(s.into()), want);
        }
        for s in [
            "abc", "-0x5", "+0x5", "0x", "0b", "0o", "1e3", "1_000", "0x1_0", "1.0", "- 5", "0xg",
            "0b102", "0o18", "-", "+", "\u{663}",
        ] {
            let e = refused(&Json::String(s.into()));
            assert_eq!(e.to_string(), format!("Cannot convert {s} to a BigInt"));
            assert_eq!(e.js_name(), "SyntaxError");
        }
    }

    #[test]
    fn other_leaves() {
        reads_as(&Json::Bool(true), "1");
        reads_as(&Json::Bool(false), "0");
        let e = refused(&Json::Null);
        assert_eq!(
            (e.js_name(), e.to_string().as_str()),
            ("TypeError", "Cannot convert null to a BigInt")
        );
        let e = refused(&Json::Object(vec![]));
        assert_eq!(e.to_string(), "Cannot convert [object Object] to a BigInt");
    }

    #[test]
    fn arrays_flatten_depth_first() {
        let v: Json = serde_json::from_str(r#"[[1,[2,3]],[],4,[[5]]]"#).unwrap();
        let flat: Vec<&Json> = flatten(&v);
        let want = [1.0, 2.0, 3.0, 4.0, 5.0].map(Json::Number);
        assert_eq!(flat, want.iter().collect::<Vec<_>>());
    }

    /// The reference values from circom_runtime's `fnvHash`, computed with node.
    #[test]
    fn fnv_matches_circom_runtime() {
        assert_eq!(fnv_hash("a"), (0xaf63dc4c, 0x8601ec8c));
        assert_eq!(fnv_hash(""), (0xcbf29ce4, 0x84222325));
    }

    #[test]
    fn top_level_shapes() {
        assert!(Input::from_json_str("5").unwrap().signals.is_empty());
        let e = Input::from_json_str("null").unwrap_err();
        assert_eq!(e.js_name(), "TypeError");
        let e = Input::from_json_str("not json").unwrap_err();
        assert_eq!(e.js_name(), "SyntaxError");
        let v = serde_json::json!({"b": "1", "a": ["2"]});
        let i = Input::from_value(&v).unwrap();
        assert_eq!(i.names().collect::<Vec<_>>(), ["a", "b"]);
    }

    /// A key repeated among 200,000 keeps its first place and its last value, and the
    /// object parses in time linear in its keys, where finding each key among those before
    /// it took 32 s.
    #[test]
    fn many_keys_parse_in_linear_time() {
        let n = 200_000;
        let mut text = String::from("{");
        for i in 0..n {
            text.push_str(&format!("\"k{i}\":{i},"));
        }
        text.push_str("\"k7\":-1}");
        let started = std::time::Instant::now();
        let i = Input::from_json_str(&text).unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(i.signals.len(), n);
        assert_eq!(i.signals[7], ("k7".into(), Json::Number(-1.0)));
        assert_eq!(i.signals[n - 1].0, format!("k{}", n - 1));
    }

    /// Decimal strings of every length to 2,000 digits, signed, zero-padded and spaced, and
    /// hex, octal and binary ones across their word boundaries, are `BigInt(s) % p` lifted,
    /// on both curves. A 4 MB string reduces in time linear in its digits, where `BigInt` of
    /// it took 14 s.
    #[test]
    fn long_decimals_reduce_as_bigint_does() {
        fn check<F: PrimeField>(cases: &[String]) {
            let p = prime::<F>();
            for c in cases {
                let v = Json::String(c.clone());
                assert_eq!(field::<F>(&v), lifted(&bigint_of(c), &p), "{c:?}");
            }
            for c in [p.to_string(), format!("-{p}"), (&p + 1u32).to_string()] {
                let v = Json::String(c.clone());
                assert_eq!(field::<F>(&v), lifted(&bigint_of(&c), &p), "{c:?}");
            }
            for bad in ["abc", "-", "1e3", "- 5"] {
                let e = to_field::<F>(&Json::String(bad.into())).unwrap_err();
                assert_eq!(e.to_string(), format!("Cannot convert {bad} to a BigInt"));
            }
        }
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        let mut digit = |radix: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            char::from_digit(((x >> 32) % radix) as u32, radix as u32).unwrap()
        };
        let mut cases: Vec<String> = Vec::new();
        for len in (1..=2000).step_by(37).chain([77, 78, 79, 154, 155]) {
            let d: String = (0..len).map(|_| digit(10)).collect();
            cases.extend([
                d.clone(),
                format!("-{d}"),
                format!("+{d}"),
                format!("000{d}"),
                format!(" \t{d}\n"),
            ]);
        }
        for (prefix, radix, word) in [("0x", 16, 15), ("0o", 8, 21), ("0b", 2, 63)] {
            for len in (1..=400)
                .step_by(13)
                .chain([word - 1, word, word + 1, 2 * word])
            {
                let d: String = (0..len).map(|_| digit(radix)).collect();
                cases.extend([
                    format!("{prefix}{d}"),
                    format!("{}{}", prefix, d.to_uppercase()),
                ]);
            }
        }
        cases.extend(["", " ", "0", "-0", "0x1F", "0b101", "0o17"].map(String::from));
        check::<snarkrs_field::Fr>(&cases);
        check::<snarkrs_field::bls12_381::Fr>(&cases);
        let long = Json::String((0..4 << 20).map(|_| digit(10)).collect());
        let started = std::time::Instant::now();
        to_field::<snarkrs_field::Fr>(&long).unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(4));
    }
}
