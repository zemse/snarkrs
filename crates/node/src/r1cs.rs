//! snarkjs' `r1cs`.

use anyhow::{Context, Result};
use napi::bindgen_prelude::{Buffer, Object};
use napi::Env;
use napi_derive::napi;
use serde_json::json;
use snarkrs_lib::ceremony::{r1cs::R1cs, r1cs_export, sym::Syms, CeremonyCurve};
use snarkrs_lib::field::PrimeField;
use snarkrs_lib::formats::probe;
use snarkrs_lib::CurveId;

use crate::on_curve;
use crate::options::{or_bn254, source, File, JsonOut, Source};
use crate::report::{Callback, Report};
use crate::task::{promise, HEAVY};

fn curve(source: &Source) -> CurveId {
    or_bn254(probe::r1cs_curve_io(source))
}

fn open<C: CeremonyCurve>(source: Source) -> Result<R1cs<C>> {
    let context = format!("opening {source}");
    R1cs::open_io(source).context(context)
}

/// The header as JSON text, `prime` a decimal string.
#[napi]
pub fn r1cs_info<'e>(
    env: &'e Env,
    r1cs: File,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let circuit = source(r1cs);
    let job = move |report: &Report| on_curve!(curve(&circuit), info_on(circuit, report));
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
    r1cs: File,
    sym: File,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let (circuit, sym) = (source(r1cs), source(sym));
    let job = move |report: &Report| {
        let syms = Syms::load_io(&sym).with_context(|| format!("loading {sym}"))?;
        on_curve!(curve(&circuit), print_on(circuit, &syms, report))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| ())
}

fn print_on<C: CeremonyCurve>(source: Source, syms: &Syms, report: &Report) -> Result<()> {
    let r1cs = open::<C>(source)?;
    Ok(r1cs_export::r1cs_print(&r1cs, syms, &mut report.clone())?)
}

/// The JSON's text, which `index.js` parses, where it goes to no file.
#[napi]
pub fn r1cs_export_json<'e>(
    env: &'e Env,
    r1cs: File,
    to: JsonOut,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let circuit = source(r1cs);
    let job = move |_: &Report| on_curve!(curve(&circuit), export_json_on(circuit, &to));
    promise(env, &HEAVY, Report::new(report)?, job, |json| {
        json.map(Buffer::from)
    })
}

fn export_json_on<C: CeremonyCurve>(source: Source, to: &JsonOut) -> Result<Option<Vec<u8>>> {
    let r1cs = open::<C>(source)?;
    to.export(false, |out| Ok(r1cs_export::r1cs_export_json(&r1cs, out)?))
}
