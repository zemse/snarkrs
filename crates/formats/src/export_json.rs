//! `zkey export json` and `wtns export json`: the two binfiles this crate already reads,
//! written back out as the JSON snarkjs 0.8.1 produces for them, byte for byte. The
//! lines cited are 0.7.6's.
//!
//! Neither command goes through [`crate::ProvingKey`] or [`crate::wtns::Witness`]. Both of
//! those decode into the shapes the prover wants, sort section 4 into CSR and drop
//! everything the prover does not need, while the export is a straight transcription in
//! file order. They also validate more than snarkjs does (a witness whose first element is
//! not 1, a key with no phase-2 contribution), and an export tool that refuses to show you
//! the file you are trying to debug is the wrong tool.
//!
//! # zkey
//!
//! `zkey_export_json.js:22-28` is `readZKey(name, true)`, then `delete curve`, then
//! `stringifyBigInts`. So the JSON is the object `readZKey` builds (`zkey_utils.js:341-441`),
//! in its insertion order, with every point turned into `toObject` form:
//!
//! * **Points are projective triples** of decimal strings, `[x, y, "1"]` in G1 and
//!   `[[x0, x1], [y0, y1], ["1", "0"]]` in G2, coordinates taken out of Montgomery. The
//!   point at infinity, stored as all zero bytes, becomes `["0", "1", "0"]` (and the
//!   `Fq2` equivalent), not `(0, 0)` (`wasm_curve.js:338-355`).
//! * **`C` starts with `nPublic + 1` nulls.** `readZKey` fills it from index `nPublic + 1`
//!   (`zkey_utils.js:414-420`), so the array has holes where the public signals would be
//!   and bfj writes each hole as `null`.
//! * **`ccoefs[].value` is the plain coefficient**: the stored `v*R^2` times `R^-2`
//!   (`readFr2`, `zkey_utils.js:443-446`), which is [`crate::binfile::fr_double_montgomery`]
//!   without its range check, because `F1Field.mul` reduces whatever it is handed.
//! * **`power` is `log2(domainSize)`**, snarkjs' bit-trick floor log (`misc.js:53-56`).
//!
//! The container is opened with max version 1, not the 2 the prover accepts: `readZKey`
//! passes 1 to `readBinFile` (`zkey_utils.js:342`). Sections 1 to 9 are read and 10, the
//! contributions, is not.
//!
//! # wtns
//!
//! `wtns_utils.js:read` reads `nWitness` integers of `n8` bytes each and nothing else, and
//! `cli.js:476` stringifies them. No reduction, no check of the prime, no check that
//! `w[0] == 1`. Values are decoded as plain little-endian integers of whatever width the
//! header says, so this is the one reader in the crate that does not care which curve the
//! file is for.

use std::io::{BufWriter, Write};
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use num_bigint::BigUint;
use snarkrs_field::*;

use crate::binfile::{self, BinFile, Cursor};
use crate::json_out::JsonWriter;
use crate::{Blinding, FormatError, Input};

/// `readZKey` opens with `maxVersion = 1` (`zkey_utils.js:342`).
const ZKEY_EXPORT_MAX_VERSION: u32 = 1;
/// `zkey_export_verificationkey.js` reads the header with `readBinFile`'s default, 2.
const ZKEY_VKEY_MAX_VERSION: u32 = 2;

/// `snarkjs zkey export json <zkey> <json>`: write the groth16 key as `zkey_export_json.js`
/// does. Streams; nothing is held beyond the mapped file and one point.
#[cfg(not(target_family = "wasm"))]
pub fn zkey_export_json<W: Write>(zkey: &Path, out: W) -> Result<(), FormatError> {
    zkey_export_json_io(zkey, out)
}

/// [`zkey_export_json`] of a key at a path or in memory.
pub fn zkey_export_json_io<W: Write>(zkey: impl Into<Input>, out: W) -> Result<(), FormatError> {
    let file = zkey.into().binfile(b"zkey", ZKEY_EXPORT_MAX_VERSION)?;
    let mut w = JsonWriter::new(BufWriter::new(out));
    write_zkey(&file, &mut w)?;
    w.finish()?;
    Ok(())
}

fn write_zkey<W: Write>(file: &BinFile, w: &mut JsonWriter<W>) -> Result<(), FormatError> {
    let mut s1 = Cursor::new(file.unique_section(1)?, 1);
    let protocol = s1.u32()?;
    if protocol != 1 {
        // plonk (2) and fflonk (10) have their own headers and their own export shape.
        return Err(FormatError::UnsupportedProtocol(protocol));
    }
    trailing(&s1, 1)?;

    let mut s2 = Cursor::new(file.unique_section(2)?, 2);
    let n8q = s2.u32()?;
    let q_le = s2.take(n8q as usize)?;
    let n8r = s2.u32()?;
    let r_le = s2.take(n8r as usize)?;
    // Every coordinate below is decoded out of the Montgomery form of the curve the moduli
    // name, as snarkjs' `getCurveFromQ` picks it.
    match (CurveId::from_q_le(q_le), CurveId::from_r_le(r_le)) {
        (Some(CurveId::Bn254), Some(CurveId::Bn254)) => {
            write_zkey_on::<Bn254, W>(file, w, s2, n8q, q_le, n8r, r_le)
        }
        (Some(CurveId::Bls12_381), Some(CurveId::Bls12_381)) => {
            write_zkey_on::<bls12_381::Bls12_381, W>(file, w, s2, n8q, q_le, n8r, r_le)
        }
        _ => Err(FormatError::UnsupportedCurve),
    }
}

fn write_zkey_on<C: Curve, W: Write>(
    file: &BinFile,
    w: &mut JsonWriter<W>,
    mut s2: Cursor<'_>,
    n8q: u32,
    q_le: &[u8],
    n8r: u32,
    r_le: &[u8],
) -> Result<(), FormatError> {
    let (q, r) = (BigUint::from_bytes_le(q_le), BigUint::from_bytes_le(r_le));
    let (g1_bytes, g2_bytes) = (2 * C::N8Q, 4 * C::N8Q);
    let n_vars = s2.u32()?;
    let n_public = s2.u32()?;
    let domain_size = s2.u32()?;

    w.begin_object()?;
    w.field_string("protocol", "groth16")?;
    w.field_raw("n8q", &n8q.to_string())?;
    w.field_string("q", &q.to_string())?;
    w.field_raw("n8r", &n8r.to_string())?;
    w.field_string("r", &r.to_string())?;
    w.field_raw("nVars", &n_vars.to_string())?;
    w.field_raw("nPublic", &n_public.to_string())?;
    w.field_raw("domainSize", &domain_size.to_string())?;
    w.field_raw("power", &js_log2(domain_size).to_string())?;
    for (name, g2) in [
        ("vk_alpha_1", false),
        ("vk_beta_1", false),
        ("vk_beta_2", true),
        ("vk_gamma_2", true),
        ("vk_delta_1", false),
        ("vk_delta_2", true),
    ] {
        w.key(name)?;
        if g2 {
            g2_object::<C, W>(w, s2.take(g2_bytes)?)?;
        } else {
            g1_object::<C, W>(w, s2.take(g1_bytes)?)?;
        }
    }
    trailing(&s2, 2)?;

    let n_ic = n_public as usize + 1;
    w.key("IC")?;
    g1_section::<C, W>(w, file, 3, 0, n_ic)?;

    let s4 = file.unique_section(4)?;
    let mut c4 = Cursor::new(s4, 4);
    let n_coefs = c4.u32()? as usize;
    binfile::expect_records(&s4[4..], n_coefs, 12 + n8r as usize, 4)?;
    let r_inv2 = binfile::r_inv::<C>().square();
    w.key("ccoefs")?;
    w.begin_array()?;
    for _ in 0..n_coefs {
        let matrix = c4.u32()?;
        let constraint = c4.u32()?;
        let signal = c4.u32()?;
        let value = C::ScalarField::from_le_bytes_mod_order(c4.take(n8r as usize)?) * r_inv2;
        w.begin_object()?;
        w.field_raw("matrix", &matrix.to_string())?;
        w.field_raw("constraint", &constraint.to_string())?;
        w.field_raw("signal", &signal.to_string())?;
        w.field_string("value", &value.into_bigint().to_string())?;
        w.end()?;
    }
    w.end()?;

    let n_vars = n_vars as usize;
    w.key("A")?;
    g1_section::<C, W>(w, file, 5, 0, n_vars)?;
    w.key("B1")?;
    g1_section::<C, W>(w, file, 6, 0, n_vars)?;
    w.key("B2")?;
    let s7 = file.unique_section(7)?;
    binfile::expect_records(s7, n_vars, g2_bytes, 7)?;
    w.begin_array()?;
    for p in s7.chunks_exact(g2_bytes) {
        g2_object::<C, W>(w, p)?;
    }
    w.end()?;
    // `for (i = nPublic+1; i < nVars; i++) C[i] = ...`: the leading holes are real array
    // slots, and a key with `nVars <= nPublic` gets an empty array, not a negative count.
    w.key("C")?;
    g1_section::<C, W>(w, file, 8, n_ic, n_vars.saturating_sub(n_ic))?;
    w.key("hExps")?;
    g1_section::<C, W>(w, file, 9, 0, domain_size as usize)?;
    w.end()?;
    Ok(())
}

/// `snarkjs zkey export verificationkey <zkey> <json>`: the four verifier points, the
/// precomputed pairing and IC, as `zkey_export_verificationkey.js:55-89` builds them and
/// `cli.js:589-601` writes them with bfj at one space. On either curve, from the header's
/// moduli as [`zkey_export_json`] picks it.
///
/// Key order is snarkjs' insertion order: `protocol`, `curve`, `nPublic` (a JSON number,
/// the one field `stringifyBigInts` leaves alone), `vk_alpha_1`, `vk_beta_2`,
/// `vk_gamma_2`, `vk_delta_2`, `vk_alphabeta_12`, `IC`. `vk_beta_1` and `vk_delta_1` are
/// not exported. The points are transcribed as `zkey export json` transcribes them, and
/// `vk_alphabeta_12` is `e(alpha_1, beta_2)` in `F12`, nested 2 x 3 x 2 by the tower
/// `Fq12 = Fq6[w]`, `Fq6 = Fq2[v]` (`engine.js:30-33`).
///
/// The text is [`crate::VerifyingKey::write_snarkjs_json`]'s, which `snarkrs-ceremony`'s
/// `vkey` writes too.
///
/// A key with `gamma_2 == delta_2`, no phase-2 contribution, is refused before anything is
/// written ([`crate::unblinded_export_error`]): a verifier given that key accepts forged
/// proofs. snarkjs 0.7.6 exports it, 0.8 does not. [`zkey_export_verificationkey_with`] does too, under
/// [`Blinding::AllowForBenchmarks`].
#[cfg(not(target_family = "wasm"))]
pub fn zkey_export_verificationkey<W: Write>(zkey: &Path, out: W) -> Result<(), FormatError> {
    zkey_export_verificationkey_with(zkey, out, Blinding::Require)
}

/// [`zkey_export_verificationkey`], the `gamma_2 != delta_2` refusal as `blinding` says.
/// [`Blinding::AllowForBenchmarks`] is for a development key: anyone can forge a proof the
/// exported key accepts.
#[cfg(not(target_family = "wasm"))]
pub fn zkey_export_verificationkey_with<W: Write>(
    zkey: &Path,
    out: W,
    blinding: Blinding,
) -> Result<(), FormatError> {
    zkey_export_verificationkey_io(zkey, out, blinding)
}

/// [`zkey_export_verificationkey_with`] of a key at a path or in memory.
pub fn zkey_export_verificationkey_io<W: Write>(
    zkey: impl Into<Input>,
    out: W,
    blinding: Blinding,
) -> Result<(), FormatError> {
    let file = (zkey.into()).binfile(crate::zkey::MAGIC, ZKEY_VKEY_MAX_VERSION)?;
    crate::zkey::check_protocol(&file)?;
    let mut s2 = Cursor::new(file.unique_section(2)?, 2);
    let n8q = s2.u32()? as usize;
    let q_le = s2.take(n8q)?;
    let n8r = s2.u32()? as usize;
    let r_le = s2.take(n8r)?;
    match (CurveId::from_q_le(q_le), CurveId::from_r_le(r_le)) {
        (Some(CurveId::Bn254), Some(CurveId::Bn254)) => {
            write_vkey_on::<Bn254, _>(&file, out, blinding)
        }
        (Some(CurveId::Bls12_381), Some(CurveId::Bls12_381)) => {
            write_vkey_on::<bls12_381::Bls12_381, _>(&file, out, blinding)
        }
        _ => Err(FormatError::UnsupportedCurve),
    }
}

/// [`crate::zkey::export_points`]'s gates, so no verifier is exported from a key the loader
/// refuses, then the one writer. Nothing reaches `out` before the gates pass.
fn write_vkey_on<C: Curve, W: Write>(
    file: &BinFile,
    out: W,
    blinding: Blinding,
) -> Result<(), FormatError> {
    let (header, ic) = crate::zkey::export_points::<C>(file, blinding)?;
    let vk = crate::VerifyingKey::<C> {
        alpha_g1: header.alpha_g1,
        beta_g2: header.beta_g2,
        gamma_g2: header.gamma_g2,
        delta_g2: header.delta_g2,
        ic,
    };
    vk.write_snarkjs_json(out)?;
    Ok(())
}

impl<C: Curve> crate::VerifyingKey<C> {
    /// `verification_key.json` as `snarkjs zkey export verificationkey` writes it for a
    /// zkey holding this key, byte for byte: `zkey_export_verificationkey.js:55-89` builds
    /// the object and `cli.js:589-601` writes it with bfj at one space, no trailing newline.
    ///
    /// Key order is snarkjs' insertion order: `protocol`, `curve`, `nPublic` (a JSON number,
    /// the one field `stringifyBigInts` leaves alone, `ic.len() - 1`), `vk_alpha_1`,
    /// `vk_beta_2`, `vk_gamma_2`, `vk_delta_2`, `vk_alphabeta_12`, `IC`. Points are
    /// `toObject` triples of normal-form decimals, G2 `c0` first, and the identity is
    /// `["0", "1", "0"]` (`wasm_curve.js:338-356`). `vk_alphabeta_12` is `e(alpha_1,
    /// beta_2)` in `F12`, nested 2 x 3 x 2 by the tower `Fq12 = Fq6[w]`, `Fq6 = Fq2[v]`
    /// (`engine.js:30-33`).
    ///
    /// No check runs here: the key is written as it is. The zkey exports gate it first.
    pub fn write_snarkjs_json<W: Write>(&self, out: W) -> std::io::Result<()> {
        let mut w = JsonWriter::new(BufWriter::new(out));
        self.write_snarkjs_json_on(&mut w)?;
        w.finish()?;
        Ok(())
    }

    /// [`Self::write_snarkjs_json`] as a `String`.
    pub fn to_snarkjs_json(&self) -> String {
        let mut out = Vec::new();
        self.write_snarkjs_json(&mut out)
            .expect("writing to a Vec cannot fail");
        String::from_utf8(out).expect("the writer emits UTF-8")
    }

    fn write_snarkjs_json_on<W: Write>(&self, w: &mut JsonWriter<W>) -> std::io::Result<()> {
        w.begin_object()?;
        w.field_string("protocol", "groth16")?;
        w.field_string("curve", C::ID.snarkjs_name())?;
        w.field_raw("nPublic", &self.ic.len().saturating_sub(1).to_string())?;
        w.key("vk_alpha_1")?;
        g1_point::<C, W>(w, &self.alpha_g1)?;
        for (name, p) in [
            ("vk_beta_2", &self.beta_g2),
            ("vk_gamma_2", &self.gamma_g2),
            ("vk_delta_2", &self.delta_g2),
        ] {
            w.key(name)?;
            g2_point::<C, W>(w, p)?;
        }
        let ab: Vec<String> = C::pairing(self.alpha_g1, self.beta_g2)
            .0
            .to_base_prime_field_elements()
            .map(|x| x.into_bigint().to_string())
            .collect();
        w.key("vk_alphabeta_12")?;
        w.begin_array()?;
        for half in ab.chunks(6) {
            w.begin_array()?;
            for pair in half.chunks(2) {
                w.begin_array()?;
                for c in pair {
                    w.string(c)?;
                }
                w.end()?;
            }
            w.end()?;
        }
        w.end()?;
        w.key("IC")?;
        w.begin_array()?;
        for p in &self.ic {
            g1_point::<C, W>(w, p)?;
        }
        w.end()?;
        w.end()
    }
}

/// `G1.toObject` of a decoded point, as [`g1_object`] writes a stored one.
fn g1_point<C: Curve, W: Write>(w: &mut JsonWriter<W>, p: &C::G1Affine) -> std::io::Result<()> {
    w.begin_array()?;
    match p.xy() {
        None => {
            for c in ["0", "1", "0"] {
                w.string(c)?;
            }
        }
        Some((x, y)) => {
            w.string(&x.into_bigint().to_string())?;
            w.string(&y.into_bigint().to_string())?;
            w.string("1")?;
        }
    }
    w.end()
}

/// `G2.toObject` of a decoded point, as [`g2_object`] writes a stored one.
fn g2_point<C: Curve, W: Write>(w: &mut JsonWriter<W>, p: &C::G2Affine) -> std::io::Result<()> {
    let pairs: [[String; 2]; 3] = match p.xy() {
        None => [["0", "0"], ["1", "0"], ["0", "0"]].map(|c| c.map(String::from)),
        Some((x, y)) => [
            [
                x.c0.into_bigint().to_string(),
                x.c1.into_bigint().to_string(),
            ],
            [
                y.c0.into_bigint().to_string(),
                y.c1.into_bigint().to_string(),
            ],
            ["1".into(), "0".into()],
        ],
    };
    w.begin_array()?;
    for pair in &pairs {
        w.begin_array()?;
        for c in pair {
            w.string(c)?;
        }
        w.end()?;
    }
    w.end()
}

/// `snarkjs wtns export json <wtns> <json>`: every witness value as a decimal string.
#[cfg(not(target_family = "wasm"))]
pub fn wtns_export_json<W: Write>(wtns: &Path, out: W) -> Result<(), FormatError> {
    wtns_export_json_io(wtns, out)
}

/// [`wtns_export_json`] of a witness at a path or in memory. Bytes nobody else holds are
/// zeroed when it returns.
pub fn wtns_export_json_io<W: Write>(wtns: impl Into<Input>, out: W) -> Result<(), FormatError> {
    let mut file = (wtns.into()).binfile(crate::wtns::MAGIC, crate::wtns::VERSION)?;
    let mut w = JsonWriter::new(BufWriter::new(out));
    let written = write_wtns(&file, &mut w);
    // The witness is secret; see `Witness::parse`. A mapped file has no copy to scrub, so
    // this only matters to a caller that handed over bytes, but it costs nothing.
    file.scrub();
    written?;
    w.finish()?;
    Ok(())
}

fn write_wtns<W: Write>(file: &BinFile, w: &mut JsonWriter<W>) -> Result<(), FormatError> {
    let header = crate::wtns::Header::read(file)?;
    if header.trailing != 0 {
        return Err(FormatError::Malformed {
            section: 1,
            reason: format!("{} bytes left after reading the section", header.trailing),
        });
    }
    let (n8, n_witness) = (header.n8 as usize, header.n_witness as usize);
    let data = file.unique_section(2)?;
    // `endReadSection` refuses a section whose length is not exactly what was read.
    binfile::expect_records(data, n_witness, n8, 2)?;
    w.begin_array()?;
    if n8 > 0 {
        for v in data.chunks_exact(n8) {
            w.string(&BigUint::from_bytes_le(v).to_string())?;
        }
    } else {
        // `n8 == 0` reads `nWitness` empty buffers, each of which is the integer 0.
        for _ in 0..n_witness {
            w.string("0")?;
        }
    }
    w.end()?;
    Ok(())
}

/// `endReadSection` (`binfileutils.js:81-87`): a section is read to its exact end or the
/// read fails.
fn trailing(cur: &Cursor, section: u32) -> Result<(), FormatError> {
    if cur.remaining() != 0 {
        return Err(FormatError::Malformed {
            section,
            reason: format!("{} bytes left after reading the section", cur.remaining()),
        });
    }
    Ok(())
}

/// `n` G1 points of section `id` as an array, preceded by `holes` nulls.
fn g1_section<C: Curve, W: Write>(
    w: &mut JsonWriter<W>,
    file: &BinFile,
    id: u32,
    holes: usize,
    n: usize,
) -> Result<(), FormatError> {
    let data = file.unique_section(id)?;
    let g1_bytes = 2 * C::N8Q;
    binfile::expect_records(data, n, g1_bytes, id)?;
    w.begin_array()?;
    for _ in 0..holes {
        w.raw("null")?;
    }
    for p in data.chunks_exact(g1_bytes) {
        g1_object::<C, W>(w, p)?;
    }
    w.end()?;
    Ok(())
}

/// One coordinate out of Montgomery, as a decimal string.
fn fq_dec<C: Curve>(b: &[u8]) -> Result<String, FormatError> {
    Ok(binfile::fq::<C>(b)?.into_bigint().to_string())
}

/// `G1.toObject` (`wasm_curve.js:338-355`) of a stored LEM point.
///
/// # Panics
///
/// Panics unless `b` is at least `2 * C::N8Q` long.
pub fn g1_object<C: Curve, W: Write>(w: &mut JsonWriter<W>, b: &[u8]) -> Result<(), FormatError> {
    let n = C::N8Q;
    w.begin_array()?;
    if b[..2 * n].iter().all(|&x| x == 0) {
        for c in ["0", "1", "0"] {
            w.string(c)?;
        }
    } else {
        w.string(&fq_dec::<C>(&b[..n])?)?;
        w.string(&fq_dec::<C>(&b[n..2 * n])?)?;
        w.string("1")?;
    }
    w.end()?;
    Ok(())
}

/// `G2.toObject` of a stored LEM point: three `Fq2` pairs, `c0` first.
///
/// # Panics
///
/// Panics unless `b` is at least `4 * C::N8Q` long.
pub fn g2_object<C: Curve, W: Write>(w: &mut JsonWriter<W>, b: &[u8]) -> Result<(), FormatError> {
    let n = C::N8Q;
    w.begin_array()?;
    if b[..4 * n].iter().all(|&x| x == 0) {
        for pair in [["0", "0"], ["1", "0"], ["0", "0"]] {
            w.begin_array()?;
            for c in pair {
                w.string(c)?;
            }
            w.end()?;
        }
    } else {
        for coord in 0..2 {
            w.begin_array()?;
            for half in 0..2 {
                let at = (coord * 2 + half) * n;
                w.string(&fq_dec::<C>(&b[at..at + n])?)?;
            }
            w.end()?;
        }
        w.begin_array()?;
        w.string("1")?;
        w.string("0")?;
        w.end()?;
    }
    w.end()?;
    Ok(())
}

/// `misc.js:53-56`, a floor log2 over 32 bits that returns 0 for 0.
fn js_log2(v: u32) -> u32 {
    v.checked_ilog2().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The identity is the one point whose encoding no artifact pins, because no
    /// well-formed key carries one. Both spellings are ffjavascript's `toObject`
    /// (`wasm_curve.js:338-345`), which is what `zkey export verificationkey` writes
    /// through.
    #[test]
    fn the_identity_is_the_projective_zero_in_both_groups() {
        let vk = crate::VerifyingKey::<Bn254> {
            alpha_g1: G1Affine::identity(),
            beta_g2: G2Affine::identity(),
            gamma_g2: G2Affine::identity(),
            delta_g2: G2Affine::identity(),
            ic: vec![G1Affine::identity()],
        };
        let v: serde_json::Value = serde_json::from_str(&vk.to_snarkjs_json()).unwrap();
        assert_eq!(v["IC"], serde_json::json!([["0", "1", "0"]]));
        assert_eq!(
            v["vk_beta_2"],
            serde_json::json!([["0", "0"], ["1", "0"], ["0", "0"]])
        );
        assert_eq!(v["nPublic"], serde_json::json!(0));
    }
}
