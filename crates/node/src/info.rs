//! `fileInfo`: what any of the four binary files says it is, read leniently so that a
//! truncated download is described rather than refused, as `snarkrs file info` does.

use std::path::Path;

use anyhow::{bail, Context, Result};
use napi::bindgen_prelude::Object;
use napi::Env;
use napi_derive::napi;
use serde_json::{json, Map, Value};
use snarkrs_lib::ceremony::contribute::MpcParams;
use snarkrs_lib::ceremony::ptau::{Ptau, PtauInfo, PTAU_MAGIC, PTAU_MAX_VERSION};
use snarkrs_lib::ceremony::r1cs::{R1cs, R1CS_MAGIC, R1CS_MAX_VERSION};
use snarkrs_lib::ceremony::{CeremonyCurve, ContributionKind};
use snarkrs_lib::formats::binfile::{BinFile, Cursor, Scan};
use snarkrs_lib::formats::{wtns, zkey};
use snarkrs_lib::{CurveId, FormatError};

use crate::on_curve;
use crate::report::Report;
use crate::task::{promise, QUICK};

/// The curve named by the modulus at the head of `section`, for bytes no probe reads: a ptau
/// and an r1cs name it in section 1, a zkey in section 2.
pub fn curve_in(bytes: &[u8], section: u32) -> Result<CurveId, FormatError> {
    let missing = || FormatError::MissingSection(section);
    let u32_at = |at: usize| {
        let word = bytes.get(at..)?.first_chunk::<4>()?;
        Some(u32::from_le_bytes(*word))
    };
    let mut at = 12usize;
    for _ in 0..u32_at(8).ok_or_else(missing)? {
        let id = u32_at(at).ok_or_else(missing)?;
        let len = bytes.get(at + 4..).and_then(|b| b.first_chunk::<8>());
        let len = u64::from_le_bytes(*len.ok_or_else(missing)?);
        at += 12;
        if id == section {
            return modulus(&bytes[at.min(bytes.len())..], section);
        }
        at = usize::try_from(len)
            .ok()
            .and_then(|len| at.checked_add(len))
            .filter(|at| *at < bytes.len())
            .ok_or_else(missing)?;
    }
    Err(missing())
}

fn modulus(section: &[u8], id: u32) -> Result<CurveId, FormatError> {
    let mut cur = Cursor::new(section, id);
    let n8 = cur.u32()? as usize;
    let prime = cur.take(n8)?;
    CurveId::from_q_le(prime)
        .or_else(|| CurveId::from_r_le(prime))
        .ok_or(FormatError::UnsupportedCurve)
}

/// The report as JSON text.
#[napi]
pub fn file_info<'e>(env: &'e Env, file: String) -> napi::Result<Object<'e>> {
    let job = move |_: &Report| {
        info(Path::new(&file))
            .map(|info| Value::Object(info).to_string())
            .with_context(|| format!("reading {file}"))
    };
    promise(env, &QUICK, Report::new(None)?, job, |json| json)
}

fn info(path: &Path) -> Result<Map<String, Value>> {
    use std::io::Read;
    let mut magic = [0u8; 4];
    std::fs::File::open(path)?.read_exact(&mut magic)?;
    let max_version = match &magic {
        PTAU_MAGIC => PTAU_MAX_VERSION,
        zkey::MAGIC => zkey::MAX_VERSION,
        R1CS_MAGIC => R1CS_MAX_VERSION,
        wtns::MAGIC => wtns::VERSION,
        other => bail!(
            "not a ptau, zkey, r1cs or wtns file (it starts with {:?})",
            String::from_utf8_lossy(other)
        ),
    };
    let file = BinFile::open_with(path, &magic, max_version, Scan::Lenient)?;
    let header = if &magic == zkey::MAGIC { 2 } else { 1 };
    let curve = file
        .unique_section(header)
        .and_then(|section| modulus(section, header))
        .ok();
    let truncation = file.truncation();
    let sections: Vec<Value> = file
        .sections()
        .iter()
        .map(|s| {
            let short = truncation.filter(|t| t.section == Some(s.id));
            json!({
                "id": s.id,
                "offset": s.start,
                "bytes": s.len,
                "declared": short.map_or(s.len as u64, |t| t.declared),
            })
        })
        .collect();
    let mut out = Map::new();
    out.insert("type".into(), String::from_utf8_lossy(&magic).into());
    out.insert("curve".into(), curve.map(CurveId::snarkjs_name).into());
    out.insert("bytes".into(), file.total_len().into());
    out.insert("truncated".into(), truncation.is_some().into());
    out.insert("declaredSections".into(), file.declared_sections().into());
    out.insert("sections".into(), sections.into());
    // What the headers add. One that does not read, in a file cut short of it, adds nothing.
    let more = match &magic {
        PTAU_MAGIC => curve.and_then(|c| on_curve!(c, ptau(path))),
        zkey::MAGIC => curve.and_then(|c| on_curve!(c, key(&file))),
        R1CS_MAGIC => curve.and_then(|c| on_curve!(c, circuit(path))),
        _ => wtns::Header::read(&file)
            .ok()
            .map(|h| json!({ "nWitness": h.n_witness })),
    };
    if let Some(Value::Object(more)) = more {
        out.extend(more);
    }
    Ok(out)
}

fn kind(kind: ContributionKind) -> &'static str {
    match kind {
        ContributionKind::Contribute => "contribution",
        ContributionKind::Beacon => "beacon",
    }
}

fn ptau<C: CeremonyCurve>(path: &Path) -> Option<Value> {
    let info: PtauInfo = Ptau::<C>::open_lenient(path).ok()?.info();
    let contributions: Vec<Value> = info
        .summaries
        .iter()
        .map(|c| json!({ "type": kind(c.kind), "name": c.name }))
        .collect();
    Some(json!({
        "power": info.power,
        "ceremonyPower": info.ceremony_power,
        "prepared": info.prepared,
        "complete": info.is_complete(),
        "contributions": contributions,
    }))
}

fn key<C: CeremonyCurve>(file: &BinFile) -> Option<Value> {
    zkey::check_protocol(file).ok()?;
    let h = zkey::Header::<C>::read(file.unique_section(zkey::S_HEADER).ok()?).ok()?;
    let contributions = file
        .unique_section(zkey::S_MPC_PARAMS)
        .ok()
        .and_then(|section| MpcParams::<C>::read(section).ok())
        .map(|mpc| {
            let all = mpc.contributions.iter();
            all.map(|c| json!({ "type": kind(c.kind), "name": c.params.name }))
                .collect::<Vec<Value>>()
        });
    Some(json!({
        "protocol": "groth16",
        "nVars": h.n_vars,
        "nPublic": h.n_public,
        "domainSize": h.domain_size,
        "contributions": contributions,
    }))
}

fn circuit<C: CeremonyCurve>(path: &Path) -> Option<Value> {
    let r1cs = R1cs::<C>::open(path).ok()?;
    let h = r1cs.header();
    Some(json!({
        "nVars": h.n_vars,
        "nConstraints": h.n_constraints,
        "nOutputs": h.n_outputs,
        "nPubInputs": h.n_pub_inputs,
        "nPrvInputs": h.n_prv_inputs,
        "nLabels": h.n_labels,
        "customGates": r1cs.uses_custom_gates(),
    }))
}
