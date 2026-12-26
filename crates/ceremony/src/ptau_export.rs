//! `powersoftau export json`, `powersoftau truncate` and `powersoftau convert`: the three
//! ptau commands that reshape a finished file rather than contribute to it, reproduced
//! byte for byte against snarkjs 0.8.1.
//!
//! # export json
//!
//! `powersoftau_export_json.js:34-132`: `q`, `power`, the contributions, then every point
//! section the file has. A point is the projective triple `zkey export json` writes
//! ([`snarkrs_formats::export_json`]), a hash is lowercase hex, and a section the file
//! lacks is left out: the Lagrange ones before `prepare phase2`, all of them after an
//! import without points. 0.7.6 printed one number a point, no coordinate of it, through
//! the scalar field's `toString`.
//!
//! A Lagrange section is exported one block per power, as many as its size holds, so
//! `lTauG1` ends in section 12's `power+1` block. A section that is not `2^k - 1` points,
//! such as the section 12 `convert` leaves behind, is refused. The progress lines go to
//! stdout through `console.log`, unframed.
//!
//! # truncate
//!
//! One file per power `1 .. power`, each a prefix of every point section, section 7
//! whole, and the header keeping the source's `ceremonyPower` so the result is marked as
//! truncated (`powersoftau_truncate.js:22-60`). The name is the CLI's template, the input
//! name up to its last dot plus `_`, then the power as two digits: [`truncate_template`].
//!
//! # convert
//!
//! `powersoftau_convert.js:25-69` upgrades a file prepared by a snarkjs that stopped
//! section 12 at `power`: it copies everything, and appends to section 12 one more block,
//! the Lagrange evaluations at `power+1`. It appends unconditionally. Converting a file
//! that already has the block, which is every file a current snarkjs prepares, doubles it
//! up and leaves section 12 one block longer than any reader expects. That is reproduced.
//! Like `prepare phase2` it writes the header without a `ceremonyPower`, so a truncated
//! file comes out unmarked. The block is computed by [`crate::prepare`]'s transform, the
//! same one `prepare phase2` runs.

use std::io::{BufWriter, Write};
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};

use snarkrs_field::{FftField, PrimeField};
use snarkrs_formats::export_json::{g1_object, g2_object};
use snarkrs_formats::io::Draft;
use snarkrs_formats::json_out::JsonWriter;

use crate::ptau::{
    contribution_prefix_bytes, expected_section_bytes, Ptau, PTAU_MAGIC, S_ALPHA_TAU_G1, S_BETA_G2,
    S_BETA_TAU_G1, S_CONTRIBUTIONS, S_HEADER, S_LAGRANGE_ALPHA_TAU_G1, S_LAGRANGE_BETA_TAU_G1,
    S_LAGRANGE_TAU_G1, S_LAGRANGE_TAU_G2, S_TAU_G1, S_TAU_G2,
};
use crate::snarkjs_log::SnarkjsLog;
use crate::transcript::ptau_pubkey_bytes;
use crate::write::BinFileWriter;
use crate::{CeremonyCurve, CeremonyError, ContributionParams, Output};

/// Every writer here emits container version 1 (`createBinFile(..., "ptau", 1, 11)`).
const PTAU_VERSION: u32 = 1;
/// Both commands write the prepared layout's 11 sections.
const PTAU_SECTIONS: u32 = crate::phase1::PTAU_PREPARED_SECTIONS;

/// `exportSection` logs every this many points (`powersoftau_export_json.js:95`).
const PROGRESS_EVERY: usize = 10_000;

/// `snarkjs powersoftau export json <ptau> <json>`: write the JSON, and the progress lines
/// snarkjs prints to stdout on `progress`.
pub fn ptau_export_json<C: CeremonyCurve, W: Write, P: Write>(
    ptau: &Ptau<C>,
    out: W,
    progress: &mut P,
) -> Result<(), CeremonyError> {
    let power = ptau.power();
    let n = 1usize << power;
    let mut w = JsonWriter::new(BufWriter::new(out));
    w.begin_object()?;
    w.field_string("q", &<C::BaseField as PrimeField>::MODULUS.to_string())?;
    w.field_raw("power", &power.to_string())?;
    w.key("contributions")?;
    write_contributions(ptau, &mut w)?;

    for (key, id, count) in [
        ("tauG1", S_TAU_G1, 2 * n - 1),
        ("tauG2", S_TAU_G2, n),
        ("alphaTauG1", S_ALPHA_TAU_G1, n),
        ("betaTauG1", S_BETA_TAU_G1, n),
        ("betaG2", S_BETA_G2, 1),
    ] {
        if !ptau.has_section(id) {
            continue;
        }
        let g2 = matches!(id, S_TAU_G2 | S_BETA_G2);
        let stride = if g2 { C::SG2 } else { C::SG1 };
        let data = ptau.section(id)?;
        // `endReadSection` refuses a section that is not exactly what was read.
        if data.len() != count * stride {
            return Err(CeremonyError::malformed(
                id,
                format!("{} bytes, expected {count} points", data.len()),
            ));
        }
        w.key(key)?;
        w.begin_array()?;
        for (i, p) in data.chunks_exact(stride).enumerate() {
            if i != 0 && i % PROGRESS_EVERY == 0 {
                writeln!(progress, "{key}: {i}")?;
            }
            write_point::<C, _>(&mut w, p, g2)?;
        }
        w.end()?;
    }

    for (key, id) in [
        ("lTauG1", S_LAGRANGE_TAU_G1),
        ("lTauG2", S_LAGRANGE_TAU_G2),
        ("lAlphaTauG1", S_LAGRANGE_ALPHA_TAU_G1),
        ("lBetaTauG1", S_LAGRANGE_BETA_TAU_G1),
    ] {
        if !ptau.has_section(id) {
            continue;
        }
        let g2 = id == S_LAGRANGE_TAU_G2;
        let stride = if g2 { C::SG2 } else { C::SG1 };
        let data = ptau.section(id)?;
        // `2^(last + 1) - 1` points, the blocks of the powers `0 ..= last`.
        let n_section = data.len() / stride;
        if !data.len().is_multiple_of(stride) || !(n_section + 1).is_power_of_two() {
            return Err(CeremonyError::malformed(
                id,
                format!(
                    "{} bytes are not whole blocks of Lagrange points",
                    data.len()
                ),
            ));
        }
        let mut points = data.chunks_exact(stride);
        w.key(key)?;
        w.begin_array()?;
        for p in 0..(n_section + 1).ilog2() {
            writeln!(progress, "{key}: Power: {p}")?;
            let n_points = 1usize << p;
            w.begin_array()?;
            for (i, point) in points.by_ref().take(n_points).enumerate() {
                if i != 0 && i % PROGRESS_EVERY == 0 {
                    writeln!(progress, "{key}: {i}/{n_points}")?;
                }
                write_point::<C, _>(&mut w, point, g2)?;
            }
            w.end()?;
        }
        w.end()?;
    }
    w.end()?;
    w.finish()?;
    Ok(())
}

/// One stored point as its group's `toObject`.
fn write_point<C: CeremonyCurve, W: Write>(
    w: &mut JsonWriter<W>,
    point: &[u8],
    g2: bool,
) -> Result<(), CeremonyError> {
    if g2 {
        g2_object::<C, W>(w, point)?;
    } else {
        g1_object::<C, W>(w, point)?;
    }
    Ok(())
}

/// `byteArray2hex` (`misc.js`).
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Section 7 in the key order of `exportContribution`
/// (`powersoftau_export_json.js:60-87`).
fn write_contributions<C: CeremonyCurve, W: Write>(
    ptau: &Ptau<C>,
    w: &mut JsonWriter<W>,
) -> Result<(), CeremonyError> {
    let (sg1, sg2, prefix) = (C::SG1, C::SG2, contribution_prefix_bytes::<C>());
    // Decoded once for what the raw bytes do not hold: the response hash is recomputed
    // from the partial hash and the pubkey, and the params are parsed.
    let parsed = ptau.contributions()?;
    let mut data = &ptau.section(S_CONTRIBUTIONS)?[4..];
    w.begin_array()?;
    for c in &parsed {
        let head = &data[..prefix];
        let param_len =
            u32::from_le_bytes(head[prefix - 4..].try_into().expect("4 bytes")) as usize;
        data = &data[prefix + param_len..];

        let mut at = 0usize;
        let mut take = |n: usize| {
            let s = &head[at..at + n];
            at += n;
            s
        };
        w.begin_object()?;
        for (key, g2) in [
            ("tauG1", false),
            ("tauG2", true),
            ("alphaG1", false),
            ("betaG1", false),
            ("betaG2", true),
        ] {
            w.key(key)?;
            write_point::<C, _>(w, take(if g2 { sg2 } else { sg1 }), g2)?;
        }
        let key = take(ptau_pubkey_bytes::<C>());

        // `fromPtauPubKeyRpr` reads six G1 points then three G2, but builds the object as
        // tau, alpha, beta, each `g1_s, g1_sx, g2_spx`; the export follows the object.
        w.key("key")?;
        w.begin_object()?;
        for (k, name) in ["tau", "alpha", "beta"].iter().enumerate() {
            w.key(name)?;
            w.begin_object()?;
            w.key("g1_s")?;
            write_point::<C, _>(w, &key[2 * k * sg1..], false)?;
            w.key("g1_sx")?;
            write_point::<C, _>(w, &key[(2 * k + 1) * sg1..], false)?;
            w.key("g2_spx")?;
            write_point::<C, _>(w, &key[6 * sg1 + k * sg2..], true)?;
            w.end()?;
        }
        w.end()?;

        w.field_string("partialHash", &hex(&c.partial_hash))?;
        w.field_string("nextChallenge", &hex(&c.next_challenge))?;
        w.field_string("responseHash", &hex(&c.response_hash()?))?;
        w.field_raw("type", &c.kind.as_u32().to_string())?;
        let ContributionParams {
            name,
            num_iterations_exp,
            beacon_hash,
        } = &c.params;
        if let Some(name) = name {
            w.field_string("name", name)?;
        }
        if let Some(exp) = num_iterations_exp {
            w.field_raw("numIterationsExp", &exp.to_string())?;
        }
        if let Some(hash) = beacon_hash {
            w.field_string("beaconHash", &hex(hash))?;
        }
        w.end()?;
    }
    w.end()?;
    Ok(())
}

/// The name template `cli.js:889-905` builds for `powersoftau truncate`: everything
/// before the last `.` of the input name, then `_`. A name without a dot is consumed
/// whole by that loop, leaving just `_`.
pub fn truncate_template(ptau_name: &str) -> String {
    match ptau_name.rfind('.') {
        Some(dot) => format!("{}_", &ptau_name[..dot]),
        None => "_".to_string(),
    }
}

/// `snarkjs powersoftau truncate <ptau>`: write `<template><pp>.ptau` for every power
/// `1 .. power`, `pp` at least two digits, and return the paths in order.
///
/// Every file is staged before any is published, so a failure at one power leaves all
/// of them as they were, where snarkjs keeps the ones it had finished. The renames that
/// publish them are one after another: a crash between two still leaves a partial set.
#[cfg(not(target_family = "wasm"))]
pub fn ptau_truncate<C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    ptau: &Ptau<C>,
    template: &str,
    log: &mut L,
) -> Result<Vec<PathBuf>, CeremonyError> {
    let all: Vec<u32> = (1..ptau.power()).collect();
    ptau_truncate_powers(ptau, template, &all, log)
}

/// [`ptau_truncate`] for the listed powers only, each file the same bytes the full run
/// writes for it. Every power of a power-28 file is about 300 GB, which is why this exists.
///
/// The powers are sorted and deduplicated, and each must be in `1 .. power`. An
/// unprepared file is refused before anything is written, where snarkjs' `copySection`
/// throws on the missing section 12 after leaving a partial `_01.ptau` behind.
#[cfg(not(target_family = "wasm"))]
pub fn ptau_truncate_powers<C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    ptau: &Ptau<C>,
    template: &str,
    powers: &[u32],
    log: &mut L,
) -> Result<Vec<PathBuf>, CeremonyError> {
    check_powers(ptau, powers)?;
    let mut powers = powers.to_vec();
    powers.sort_unstable();
    powers.dedup();
    let paths: Vec<PathBuf> = powers
        .iter()
        .map(|p| PathBuf::from(format!("{template}{p:02}.ptau")))
        .collect();
    let destinations: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    crate::write::staged_all(&destinations, |stages| {
        for (&p, stage) in powers.iter().zip(stages) {
            log.debug(&format!("Writing Power: {p:02}"))?;
            truncate_one(ptau, p, Draft::create(stage)?)?;
        }
        Ok::<_, CeremonyError>(())
    })?;
    Ok(paths)
}

/// The one file [`ptau_truncate`] writes for `power`, to a path or to memory.
pub fn ptau_truncate_io<'o, C: CeremonyCurve>(
    ptau: &Ptau<C>,
    power: u32,
    out: impl Into<Output<'o>>,
) -> Result<(), CeremonyError> {
    check_powers(ptau, &[power])?;
    out.into()
        .write(|draft| Ok(((), truncate_one(ptau, power, draft)?)))
}

/// That `ptau` can be truncated to each of `powers`.
fn check_powers<C: CeremonyCurve>(ptau: &Ptau<C>, powers: &[u32]) -> Result<(), CeremonyError> {
    let h = *ptau.header();
    if let Some(p) = powers.iter().find(|p| !(1..h.power).contains(*p)) {
        return Err(CeremonyError::BadParams(format!(
            "cannot truncate a power-{} file to power {p}: it must be between 1 and {}",
            h.power,
            h.power - 1
        )));
    }
    if !powers.is_empty() && !ptau.is_prepared() {
        return Err(CeremonyError::NotPrepared);
    }
    Ok(())
}

/// One `ptau_truncate` output at power `p`.
fn truncate_one<C: CeremonyCurve>(
    ptau: &Ptau<C>,
    p: u32,
    draft: Draft,
) -> Result<Draft, CeremonyError> {
    let h = *ptau.header();
    let mut out = BinFileWriter::on(draft, PTAU_MAGIC, PTAU_VERSION, PTAU_SECTIONS)?;
    write_header::<C>(&mut out, p, h.ceremony_power)?;
    for id in [
        S_TAU_G1,
        S_TAU_G2,
        S_ALPHA_TAU_G1,
        S_BETA_TAU_G1,
        S_BETA_G2,
        S_CONTRIBUTIONS,
        S_LAGRANGE_TAU_G1,
        S_LAGRANGE_TAU_G2,
        S_LAGRANGE_ALPHA_TAU_G1,
        S_LAGRANGE_BETA_TAU_G1,
    ] {
        let body = ptau.section(id)?;
        // Section 7 goes whole; every other section's prefix is exactly the full size
        // of that section at power `p` (`powersoftau_truncate.js:48-57`).
        let len = match expected_section_bytes::<C>(id, p) {
            Some(len) => len as usize,
            None => body.len(),
        };
        let prefix = body.get(..len).ok_or_else(|| {
            CeremonyError::malformed(id, format!("{} bytes, too short for power {p}", body.len()))
        })?;
        out.write_section_verbatim(id, prefix)?;
    }
    out.into_draft()
}

/// `snarkjs powersoftau convert <old.ptau> <new.ptau>`: copy the file and append the
/// `power+1` Lagrange block to section 12, with `fft` doing the transform.
#[cfg(not(target_family = "wasm"))]
pub fn ptau_convert<C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    ptau: &Ptau<C>,
    new_ptau: &Path,
    fft: &C::GroupFft<'_>,
    log: &mut L,
) -> Result<(), CeremonyError> {
    ptau_convert_io(ptau, new_ptau, fft, log)
}

/// [`ptau_convert`] to a path or to memory.
pub fn ptau_convert_io<'o, C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    ptau: &Ptau<C>,
    new_ptau: impl Into<Output<'o>>,
    fft: &C::GroupFft<'_>,
    log: &mut L,
) -> Result<(), CeremonyError> {
    let power = ptau.power();
    // The appended block is `2^(power+1)` points, and the transform stops one past the
    // two-adicity, so this is `prepare phase2`'s own ceiling.
    if power > <C::ScalarField as FftField>::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(power));
    }
    (new_ptau.into()).write(|draft| Ok(((), convert_into(ptau, draft, fft, log)?)))
}

fn convert_into<C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    ptau: &Ptau<C>,
    new_ptau: Draft,
    fft: &C::GroupFft<'_>,
    log: &mut L,
) -> Result<Draft, CeremonyError> {
    let power = ptau.power();
    let mut out = BinFileWriter::on(new_ptau, PTAU_MAGIC, PTAU_VERSION, PTAU_SECTIONS)?;
    write_header::<C>(&mut out, power, power)?;
    for id in [
        S_TAU_G1,
        S_TAU_G2,
        S_ALPHA_TAU_G1,
        S_BETA_TAU_G1,
        S_BETA_G2,
        S_CONTRIBUTIONS,
    ] {
        out.write_section_verbatim(id, ptau.section(id)?)?;
    }

    log.debug("Starting section: tauG1")?;
    out.start_section(S_LAGRANGE_TAU_G1)?;
    out.write_bytes(ptau.section(S_LAGRANGE_TAU_G1)?)?;
    // Section 2 holds `2n - 1` points and the block wants `2n`, so the last input is the
    // point at infinity, exactly as in `prepare phase2`.
    let m = 1usize << (power + 1);
    let mut input = ptau.g1_points(S_TAU_G1, 0, m - 1)?;
    input.push(C::G1Affine::identity());
    let block = C::lagrange_evaluations_g1(&input, fft)?;
    out.write_g1_slice::<C>(&block)?;
    out.end_section()?;

    for id in [
        S_LAGRANGE_TAU_G2,
        S_LAGRANGE_ALPHA_TAU_G1,
        S_LAGRANGE_BETA_TAU_G1,
    ] {
        out.write_section_verbatim(id, ptau.section(id)?)?;
    }
    out.into_draft()
}

/// `writePTauHeader` (`powersoftau_utils.js:26-50`), including its `ceremonyPower || power`.
fn write_header<C: CeremonyCurve>(
    out: &mut BinFileWriter,
    power: u32,
    ceremony_power: u32,
) -> Result<(), CeremonyError> {
    out.start_section(S_HEADER)?;
    out.write_prime(&C::ID.q_le())?;
    out.write_u32(power)?;
    out.write_u32(if ceremony_power == 0 {
        power
    } else {
        ceremony_power
    })?;
    out.end_section()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_follows_the_cli_loop() {
        assert_eq!(
            truncate_template("pot/ppot_0080_20.ptau"),
            "pot/ppot_0080_20_"
        );
        assert_eq!(truncate_template("a.b.ptau"), "a.b_");
        assert_eq!(truncate_template("noext"), "_");
    }
}
