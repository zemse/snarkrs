//! snarkjs' `r1cs`.

use anyhow::{Context, Result};
use napi::bindgen_prelude::{Buffer, Either, Object};
use napi::Env;
use napi_derive::napi;
use serde_json::json;
use snarkrs_lib::ceremony::{r1cs::R1cs, r1cs_export, sym::Syms, CeremonyCurve};
use snarkrs_lib::field::PrimeField;
use snarkrs_lib::formats::probe;
use snarkrs_lib::CurveId;

use crate::info::curve_in;
use crate::on_curve;
use crate::options::{or_bn254, owned, Source};
use crate::report::{Callback, Report};
use crate::task::{promise, HEAVY};

fn curve(source: &Source) -> CurveId {
    match source {
        Source::Path(path) => or_bn254(probe::r1cs_curve(path)),
        Source::Bytes(bytes) => or_bn254(curve_in(bytes, 1)),
    }
}

fn open<C: CeremonyCurve>(source: Source) -> Result<R1cs<C>> {
    let context = format!("opening {source}");
    match source {
        Source::Path(path) => R1cs::open(&path),
        Source::Bytes(bytes) => R1cs::from_bytes(owned(bytes)),
    }
    .context(context)
}

/// The header as JSON text, `prime` a decimal string.
#[napi]
pub fn r1cs_info<'e>(
    env: &'e Env,
    r1cs: Either<String, Buffer>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let source = Source::from(r1cs);
    let job = move |report: &Report| on_curve!(curve(&source), info_on(source, report));
    promise(env, &HEAVY, Report::new(report)?, job, |json| json)
}

fn info_on<C: CeremonyCurve>(source: Source, report: &Report) -> Result<String> {
    let r1cs = open::<C>(source)?;
    r1cs_export::r1cs_info(&r1cs, &mut report.clone())?;
    let h = r1cs.header();
    let info = json!({
        "n8": 32,
        "prime": C::ScalarField::MODULUS.to_string(),
        "curve": C::ID.snarkjs_name(),
        "nVars": h.n_vars,
        "nOutputs": h.n_outputs,
        "nPubInputs": h.n_pub_inputs,
        "nPrvInputs": h.n_prv_inputs,
        "nLabels": h.n_labels,
        "nConstraints": h.n_constraints,
        "useCustomGates": r1cs.uses_custom_gates(),
    });
    Ok(info.to_string())
}

#[napi]
pub fn r1cs_print<'e>(
    env: &'e Env,
    r1cs: Either<String, Buffer>,
    sym: Either<String, Buffer>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let (source, sym) = (Source::from(r1cs), Source::from(sym));
    let job = move |report: &Report| {
        let syms = match &sym {
            Source::Path(path) => Syms::load(path).with_context(|| format!("loading {sym}"))?,
            Source::Bytes(bytes) => Syms::parse(&String::from_utf8_lossy(bytes)),
        };
        on_curve!(curve(&source), print_on(source, &syms, report))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| ())
}

fn print_on<C: CeremonyCurve>(source: Source, syms: &Syms, report: &Report) -> Result<()> {
    let r1cs = open::<C>(source)?;
    Ok(r1cs_export::r1cs_print(&r1cs, syms, &mut report.clone())?)
}

/// The JSON's text, which `index.js` parses.
#[napi]
pub fn r1cs_export_json<'e>(
    env: &'e Env,
    r1cs: Either<String, Buffer>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let source = Source::from(r1cs);
    let job = move |_: &Report| on_curve!(curve(&source), export_json_on(source));
    promise(env, &HEAVY, Report::new(report)?, job, Buffer::from)
}

fn export_json_on<C: CeremonyCurve>(source: Source) -> Result<Vec<u8>> {
    let r1cs = open::<C>(source)?;
    let mut json = Vec::new();
    r1cs_export::r1cs_export_json(&r1cs, &mut json)?;
    Ok(json)
}
