//! `zkey export verificationkey`: the four verifier points, the precomputed pairing, and
//! IC, as snarkjs' `verification_key.json`.
//!
//! `zkey_export_verificationkey.js:55-89` builds the object and `cli.js:589-601` writes it
//! with bfj at one space of indentation per level. Key order is JS object insertion order,
//! so `IC` is last because `vKey.IC` is assigned after the literal. `vk_beta_1` and
//! `vk_delta_1` are **not** exported: only the four points a verifier needs, plus IC.
//!
//! Three encoding details, none of them the same as anything on disk:
//!
//! * Every coordinate is a **decimal string** in normal, non-Montgomery form, and every
//!   point is in projective triple form, so G1 is `[x, y, "1"]` and G2 is
//!   `[[x0, x1], [y0, y1], ["1", "0"]]` (`wasm_curve.js:338-356`).
//! * G2 nests `c0` first, the opposite of the `c1`-first order the same points take when
//!   they enter a transcript hash.
//! * `nPublic` stays a JSON **number**. `stringifyBigInts` returns non-bigint values
//!   unchanged, so it is the one field that is not a string.
//!
//! `vk_alphabeta_12` is `e(alpha_1, beta_2)` in `F12`, nested 2 x 3 x 2 for twelve decimal
//! strings (`engine.js:30-33`). It is redundant, a precomputed pairing verifiers may use.
//!
//! The text is [`snarkrs_formats::VerifyingKeyOf::write_snarkjs_json`]'s, the one writer of
//! this file, byte-identical to snarkjs' for all thirteen artifacts, whitespace included.
//! bfj's layout is `JSON.stringify(v, null, 1)`'s except on an empty container, which a
//! verification key never holds ([`snarkrs_formats::json_out`]).

use std::path::Path;

use serde_json::Value;
use snarkrs_field::Bn254;
use snarkrs_formats::{Blinding, VerifyingKeyOf};

use crate::{CeremonyCurve, CeremonyError};

/// The verifying key in `zkey`, through [`crate::solidity::export_points`]'s gates.
fn verifying_key<C: CeremonyCurve>(
    zkey: &Path,
    blinding: Blinding,
) -> Result<VerifyingKeyOf<C>, CeremonyError> {
    let (header, ic) = crate::solidity::export_points::<C>(zkey, blinding)?;
    Ok(VerifyingKeyOf {
        alpha_g1: header.alpha_g1,
        beta_g2: header.beta_g2,
        gamma_g2: header.gamma_g2,
        delta_g2: header.delta_g2,
        ic,
    })
}

/// Build the JSON object from a zkey's section 2 and section 3.
///
/// The returned map is sorted by key, not in snarkjs' order. Use
/// [`export_verification_key`] for a file that matches byte for byte.
///
/// A key with `gamma_g2 == delta_g2`, no phase-2 contribution, is refused
/// ([`snarkrs_formats::unblinded_export_error`]): a verifier given it accepts forged
/// proofs. snarkjs exports it.
#[deprecated(note = "parse the text `VerifyingKeyOf::to_snarkjs_json` writes instead")]
pub fn verification_key_json(zkey: &Path) -> Result<Value, CeremonyError> {
    let text = verifying_key::<Bn254>(zkey, Blinding::Require)?.to_snarkjs_json();
    Ok(serde_json::from_str(&text)?)
}

/// `verification_key.json` for `zkey` written to `out`, byte-identical to `snarkjs zkey
/// export verificationkey`.
///
/// Refuses a key with `gamma_g2 == delta_g2`, no phase-2 contribution
/// ([`snarkrs_formats::unblinded_export_error`]): a verifier given it accepts forged
/// proofs. snarkjs exports it.
pub fn export_verification_key(zkey: &Path, out: &Path) -> Result<(), CeremonyError> {
    export_verification_key_with(zkey, out, Blinding::Require)
}

/// [`export_verification_key`] without the `gamma_g2 != delta_g2` refusal, for a
/// development key. Anyone can forge a proof the exported key accepts.
pub fn export_verification_key_allowing_unblinded(
    zkey: &Path,
    out: &Path,
) -> Result<(), CeremonyError> {
    export_verification_key_with(zkey, out, Blinding::AllowForBenchmarks)
}

/// [`export_verification_key`], the `gamma_g2 != delta_g2` refusal as `blinding` says.
pub fn export_verification_key_with(
    zkey: &Path,
    out: &Path,
    blinding: Blinding,
) -> Result<(), CeremonyError> {
    let text = verifying_key::<Bn254>(zkey, blinding)?.to_snarkjs_json();
    crate::write::staged(out, |stage| Ok(std::fs::write(stage, text)?))
}

/// The text [`export_verification_key`] writes, for a key held in memory rather than read
/// from a zkey, such as one converted from gnark's.
pub fn verification_key_text(vk: &snarkrs_formats::VerifyingKey) -> String {
    vk.to_snarkjs_json()
}

/// [`verification_key_text`] on any curve, the `curve` name and the widths `C`'s: byte for
/// byte what `snarkjs zkey export verificationkey` writes for a zkey holding `vk`.
pub fn verification_key_text_of<C: snarkrs_field::Curve>(
    vk: &snarkrs_formats::VerifyingKeyOf<C>,
) -> String {
    vk.to_snarkjs_json()
}
