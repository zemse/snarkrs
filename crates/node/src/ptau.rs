//! snarkjs' `powersOfTau`.

use std::path::Path;

use anyhow::{Context, Result};
use napi::bindgen_prelude::{Buffer, Either, Object};
use napi::Env;
use napi_derive::napi;
use snarkrs_cli::auto::{self, Step};
use snarkrs_cli::curve::CliCeremony;
use snarkrs_lib::ceremony::phase1::{self, verify};
use snarkrs_lib::ceremony::snarkjs_log::Level::Info;
use snarkrs_lib::ceremony::transcript::Digest;
use snarkrs_lib::ceremony::{
    challenge, prepare, ptau::Ptau, ptau_export, CeremonyCurve, KeySource,
};
use snarkrs_lib::formats::probe;

use crate::ceremony::{hash_array, log_hash, shown, verdict, Beacon, Contribution, Entropy};
use crate::on_curve;
use crate::options::{curve_of, or_bn254, owned, Options, Source};
use crate::report::{Callback, Report};
use crate::task::{promise, HEAVY};

#[napi]
pub fn ptau_new<'e>(
    env: &'e Env,
    curve: String,
    power: u32,
    out: String,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let path = Path::new(&out);
        let hash = on_curve!(curve_of(&curve)?, new_on(power, path))?;
        log_hash(report, Info, &hash, "First Contribution Hash:");
        Ok(hash)
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

fn new_on<C: CeremonyCurve>(power: u32, out: &Path) -> Result<Digest> {
    phase1::ptau_new::<C>(power, out).with_context(|| format!("writing {}", out.display()))
}

#[napi]
pub fn ptau_contribute<'e>(
    env: &'e Env,
    from: String,
    to: String,
    name: Option<String>,
    entropy: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution { from, to, name };
    let entropy = Entropy::new(entropy);
    let job = move |report: &Report| {
        contribute(
            &files,
            entropy.source(),
            Step::PtauContribute,
            &options,
            report,
        )
        .with_context(|| format!("contributing to {}", shown(&files.from)))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

#[napi]
#[allow(clippy::too_many_arguments)] // snarkjs' own argument list
pub fn ptau_beacon<'e>(
    env: &'e Env,
    from: String,
    to: String,
    name: Option<String>,
    beacon_hash: String,
    num_iterations_exp: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution { from, to, name };
    let job = move |report: &Report| {
        let beacon = Beacon::parse(&beacon_hash, &num_iterations_exp)?;
        contribute(&files, beacon.source(), Step::PtauBeacon, &options, report)
            .with_context(|| format!("beaconing {}", shown(&files.from)))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

fn contribute(
    files: &Contribution,
    source: KeySource<'_>,
    step: Step,
    options: &Options,
    report: &Report,
) -> Result<Digest> {
    let curve = or_bn254(probe::ptau_curve(files.paths().0));
    on_curve!(curve, contribute_on(files, source, step, options, report))
}

fn contribute_on<C: CliCeremony>(
    files: &Contribution,
    source: KeySource<'_>,
    step: Step,
    options: &Options,
    report: &Report,
) -> Result<Digest> {
    let (from, to) = files.paths();
    let power = || auto::ptau_power::<C>(from);
    let key = options.engine::<C, _>(step, power, C::key_scale, report)?;
    let done = phase1::contribute_with::<C>(
        from,
        to,
        files.name(),
        source,
        key.as_ref(),
        &report.contribute_options(),
    )?;
    log_phase1(report, &done);
    Ok(done.response_hash)
}

fn log_phase1(report: &Report, done: &phase1::Phase1Report) {
    let title = "Contribution Response Hash imported: ";
    log_hash(report, Info, &done.response_hash, title);
    log_hash(report, Info, &done.next_challenge, "Next Challenge Hash: ");
}

#[napi]
pub fn ptau_export_challenge<'e>(
    env: &'e Env,
    ptau: String,
    out: String,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let (ptau, out) = (Path::new(&ptau), Path::new(&out));
        let curve = or_bn254(probe::ptau_curve(ptau));
        let done = on_curve!(curve, export_challenge_on(ptau, out))?;
        let last = &done.last_response_hash;
        log_hash(report, Info, last, "Last Response Hash: ");
        log_hash(report, Info, &done.challenge_hash, "New Challenge Hash: ");
        Ok(done.challenge_hash)
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

fn export_challenge_on<C: CeremonyCurve>(
    ptau: &Path,
    out: &Path,
) -> Result<challenge::ExportedChallenge> {
    challenge::export_challenge::<C>(ptau, out)
        .with_context(|| format!("exporting from {}", ptau.display()))
}

#[napi]
pub fn ptau_challenge_contribute<'e>(
    env: &'e Env,
    curve: String,
    challenge: String,
    response: String,
    entropy: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let entropy = Entropy::new(entropy);
    let job = move |report: &Report| {
        let (from, to) = (Path::new(&challenge), Path::new(&response));
        let curve = curve_of(&curve)?;
        let source = entropy.source();
        on_curve!(
            curve,
            challenge_contribute_on(from, to, source, &options, report)
        )
        .with_context(|| format!("contributing to {}", from.display()))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| ())
}

fn challenge_contribute_on<C: CliCeremony>(
    from: &Path,
    to: &Path,
    source: KeySource<'_>,
    options: &Options,
    report: &Report,
) -> Result<()> {
    let power = || auto::challenge_power::<C>(from);
    let key = options.engine::<C, _>(Step::PtauContribute, power, C::key_scale, report)?;
    let done = challenge::challenge_contribute_with::<C>(
        from,
        to,
        source,
        key.as_ref(),
        &report.contribute_options(),
    )?;
    report.debug(format_args!("Power to tau size: {}", done.power));
    for (hash, title) in [
        (
            &done.claimed_previous_response,
            "Claimed Previous Response Hash: ",
        ),
        (&done.challenge_hash, "Current Challenge Hash: "),
        (&done.response_hash, "Contribution Response Hash: "),
    ] {
        log_hash(report, Info, hash, title);
    }
    Ok(())
}

#[napi]
pub fn ptau_import_response<'e>(
    env: &'e Env,
    from: String,
    response: String,
    to: String,
    name: Option<String>,
    import_points: bool,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution { from, to, name };
    let job = move |report: &Report| {
        let curve = or_bn254(probe::ptau_curve(files.paths().0));
        let path = Path::new(&response);
        on_curve!(curve, import_on(&files, path, import_points, report))
            .with_context(|| format!("importing {}", path.display()))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

/// The hash is snarkjs' own return, the next challenge, which without the points is the
/// `0xff` placeholder the file holds.
fn import_on<C: CeremonyCurve>(
    files: &Contribution,
    response: &Path,
    points: bool,
    report: &Report,
) -> Result<Digest> {
    let (from, to) = files.paths();
    let options = report.contribute_options();
    let done =
        challenge::import_response_with::<C>(from, response, to, files.name(), points, &options)?;
    log_phase1(report, &done);
    Ok(done.next_challenge)
}

#[napi]
pub fn ptau_prepare<'e>(
    env: &'e Env,
    from: String,
    to: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let (from, to) = (Path::new(&from), Path::new(&to));
        let curve = or_bn254(probe::ptau_curve(from));
        on_curve!(curve, prepare_on(from, to, &options, report))
            .with_context(|| format!("preparing {}", from.display()))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| ())
}

fn prepare_on<C: CliCeremony>(
    from: &Path,
    to: &Path,
    options: &Options,
    report: &Report,
) -> Result<()> {
    let power = || auto::ptau_power::<C>(from);
    let prepare = prepare::PrepareOptions {
        spill: options.spill()?,
        progress: report.progress(),
    };
    let fft = options.engine::<C, _>(Step::Prepare, power, C::group_fft, report)?;
    Ok(prepare::prepare_phase2::<C>(
        from,
        to,
        fft.as_ref(),
        &prepare,
    )?)
}

#[napi]
pub fn ptau_convert<'e>(
    env: &'e Env,
    from: String,
    to: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let (from, to) = (Path::new(&from), Path::new(&to));
        let curve = or_bn254(probe::ptau_curve(from));
        on_curve!(curve, convert_on(from, to, &options, report))
            .with_context(|| format!("converting {}", from.display()))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| ())
}

fn convert_on<C: CliCeremony>(
    from: &Path,
    to: &Path,
    options: &Options,
    report: &Report,
) -> Result<()> {
    let power = || auto::ptau_power::<C>(from);
    let fft = options.engine::<C, _>(Step::Convert, power, C::group_fft, report)?;
    let ptau = Ptau::<C>::open(from)?;
    let log = &mut report.clone();
    Ok(ptau_export::ptau_convert(&ptau, to, fft.as_ref(), log)?)
}

#[napi]
pub fn ptau_truncate<'e>(
    env: &'e Env,
    ptau: String,
    template: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let path = Path::new(&ptau);
        let curve = or_bn254(probe::ptau_curve(path));
        let powers = options.powers.as_deref();
        on_curve!(curve, truncate_on(path, &template, powers, report))
            .with_context(|| format!("truncating {}", path.display()))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| true)
}

fn truncate_on<C: CeremonyCurve>(
    ptau: &Path,
    template: &str,
    powers: Option<&[u32]>,
    report: &Report,
) -> Result<()> {
    let ptau = Ptau::<C>::open(ptau)?;
    let log = &mut report.clone();
    match powers {
        None => ptau_export::ptau_truncate(&ptau, template, log),
        Some(powers) => ptau_export::ptau_truncate_powers(&ptau, template, powers, log),
    }?;
    Ok(())
}

#[napi]
pub fn ptau_verify<'e>(
    env: &'e Env,
    ptau: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let path = Path::new(&ptau);
        let options = options.ptau_verify(report)?;
        let checked = on_curve!(or_bn254(probe::ptau_curve(path)), verify(path, &options));
        let context = || format!("verifying {}", path.display());
        let Some(found) = verdict(checked, report, context)? else {
            return Ok(false);
        };
        report.debug(format_args!(
            "power {}, ceremony power {}, prepared {}",
            found.power, found.ceremony_power, found.prepared
        ));
        // Newest first, as snarkjs logs them.
        for (i, hash) in found.contribution_hashes.iter().enumerate().rev() {
            let title = format!("Contribution #{} Response Hash:", i + 1);
            log_hash(report, Info, hash, &title);
        }
        if !found.next_challenge_checked {
            report.warn("next challenge NOT checked: this file is truncated");
        }
        if !found.prepared {
            report.warn(
                "this file does not contain phase2 precalculated values: run \
                 powersOfTau.preparePhase2 to use it in the phase 2 ceremony",
            );
        }
        report.info("Powers of Tau Ok!");
        Ok(true)
    };
    promise(env, &HEAVY, Report::new(report)?, job, |ok| ok)
}

/// The JSON's text, which `index.js` parses.
#[napi]
pub fn ptau_export_json<'e>(
    env: &'e Env,
    ptau: Either<String, Buffer>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let source = Source::from(ptau);
    let job = move |report: &Report| {
        let context = format!("exporting from {source}");
        let curve = match &source {
            Source::Path(path) => or_bn254(probe::ptau_curve(path)),
            Source::Bytes(bytes) => or_bn254(crate::info::curve_in(bytes, 1)),
        };
        report.debug(format_args!("curve {curve}"));
        on_curve!(curve, export_json_on(source)).context(context)
    };
    promise(env, &HEAVY, Report::new(report)?, job, Buffer::from)
}

fn export_json_on<C: CeremonyCurve>(source: Source) -> Result<Vec<u8>> {
    let ptau = match source {
        Source::Path(path) => Ptau::<C>::open(&path)?,
        Source::Bytes(bytes) => Ptau::<C>::from_bytes(owned(bytes))?,
    };
    let mut json = Vec::new();
    ptau_export::ptau_export_json(&ptau, &mut json, &mut std::io::sink())?;
    Ok(json)
}
