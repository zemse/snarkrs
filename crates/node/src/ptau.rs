//! snarkjs' `powersOfTau`.

use anyhow::{Context, Result};
use napi::bindgen_prelude::{Buffer, Object};
use napi::Env;
use napi_derive::napi;
use snarkrs_cli::auto::{self, Step};
use snarkrs_cli::curve::CliCeremony;
use snarkrs_lib::ceremony::phase1::{self, verify_io};
use snarkrs_lib::ceremony::snarkjs_log::Level::Info;
use snarkrs_lib::ceremony::{
    challenge, prepare, ptau::Ptau, ptau_export, CeremonyCurve, ContributeOptions,
    ContributionState, KeySource,
};
use snarkrs_lib::formats::probe;

use crate::ceremony::{
    file_alone, hashed, log_hash, state, verdict, Beacon, Contribution, Entropy, Hashed,
};
use crate::on_curve;
use crate::options::{curve_of, or_bn254, source, written, File, JsonOut, Options, Source};
use crate::report::{Callback, Report};
use crate::task::{promise, HEAVY};

#[napi]
pub fn ptau_new<'e>(
    env: &'e Env,
    curve: String,
    power: u32,
    out: Option<String>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let done = on_curve!(curve_of(&curve)?, new_on(power, out.as_deref()))?;
        log_hash(report, Info, &done.0, "First Contribution Hash:");
        Ok(done)
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

fn new_on<C: CeremonyCurve>(power: u32, out: Option<&str>) -> Result<Hashed> {
    written(out, |out| phase1::ptau_new_io::<C>(power, out))
        .with_context(|| format!("writing {}", out.unwrap_or("the new ptau")))
}

#[napi]
pub fn ptau_contribute<'e>(
    env: &'e Env,
    from: File,
    to: Option<String>,
    name: Option<String>,
    entropy: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution::new(from, to, name);
    let entropy = Entropy::new(entropy);
    let job = move |report: &Report| {
        contribute(
            &files,
            entropy.source(),
            Step::PtauContribute,
            &options,
            report,
        )
        .with_context(|| format!("contributing to {}", files.from))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

/// What a contribution to the ptau builds on.
#[napi]
pub fn ptau_contribution_state<'e>(env: &'e Env, from: File) -> napi::Result<Object<'e>> {
    let from = source(from);
    let job = move |_: &Report| {
        let curve = or_bn254(probe::ptau_curve_io(&from));
        on_curve!(curve, state_on(&from)).with_context(|| format!("reading {from}"))
    };
    promise(env, &HEAVY, Report::new(None)?, job, state)
}

fn state_on<C: CeremonyCurve>(from: &Source) -> Result<ContributionState> {
    Ok(phase1::contribution_state::<C>(from)?)
}

/// The hash of a whole challenge file, which names the state it carries.
#[napi]
pub fn ptau_challenge_hash<'e>(
    env: &'e Env,
    challenge: File,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let from = source(challenge);
    let job = move |report: &Report| {
        let hash = challenge::challenge_hash(&from, &report.progress())
            .with_context(|| format!("reading {from}"))?;
        Ok((hash, None))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

#[napi]
#[allow(clippy::too_many_arguments)] // snarkjs' own argument list
pub fn ptau_beacon<'e>(
    env: &'e Env,
    from: File,
    to: Option<String>,
    name: Option<String>,
    beacon_hash: String,
    num_iterations_exp: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution::new(from, to, name);
    let job = move |report: &Report| {
        let beacon = Beacon::parse(&beacon_hash, &num_iterations_exp)?;
        contribute(&files, beacon.source(), Step::PtauBeacon, &options, report)
            .with_context(|| format!("beaconing {}", files.from))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

fn contribute(
    files: &Contribution,
    source: KeySource<'_>,
    step: Step,
    options: &Options,
    report: &Report,
) -> Result<Hashed> {
    let curve = or_bn254(probe::ptau_curve_io(&files.from));
    on_curve!(curve, contribute_on(files, source, step, options, report))
}

fn contribute_on<C: CliCeremony>(
    files: &Contribution,
    source: KeySource<'_>,
    step: Step,
    options: &Options,
    report: &Report,
) -> Result<Hashed> {
    let power = || auto::ptau_power_io::<C>(&files.from);
    let key = options.engine::<C, _>(step, power, C::key_scale, report)?;
    let options = options.contribute(report)?;
    let (done, data) = written(files.to(), |to| {
        phase1::contribute_io::<C>(
            &files.from,
            to,
            files.name(),
            source,
            key.as_ref(),
            &options,
        )
    })?;
    log_phase1(report, &done);
    Ok((done.response_hash, data))
}

fn log_phase1(report: &Report, done: &phase1::Phase1Report) {
    let title = "Contribution Response Hash imported: ";
    log_hash(report, Info, &done.response_hash, title);
    log_hash(report, Info, &done.next_challenge, "Next Challenge Hash: ");
}

#[napi]
pub fn ptau_export_challenge<'e>(
    env: &'e Env,
    ptau: File,
    out: Option<String>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let ptau = source(ptau);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::ptau_curve_io(&ptau));
        let (done, data) = on_curve!(curve, export_challenge_on(&ptau, out.as_deref()))?;
        let last = &done.last_response_hash;
        log_hash(report, Info, last, "Last Response Hash: ");
        log_hash(report, Info, &done.challenge_hash, "New Challenge Hash: ");
        Ok((done.challenge_hash, data))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

fn export_challenge_on<C: CeremonyCurve>(
    ptau: &Source,
    out: Option<&str>,
) -> Result<(challenge::ExportedChallenge, Option<Vec<u8>>)> {
    written(out, |out| challenge::export_challenge_io::<C>(ptau, out))
        .with_context(|| format!("exporting from {ptau}"))
}

#[napi]
pub fn ptau_challenge_contribute<'e>(
    env: &'e Env,
    curve: String,
    challenge: File,
    response: Option<String>,
    entropy: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let (from, entropy) = (source(challenge), Entropy::new(entropy));
    let job = move |report: &Report| {
        let curve = curve_of(&curve)?;
        let (to, source) = (response.as_deref(), entropy.source());
        on_curve!(
            curve,
            challenge_contribute_on(&from, to, source, &options, report)
        )
        .with_context(|| format!("contributing to {from}"))
    };
    promise(env, &HEAVY, Report::new(report)?, job, file_alone)
}

fn challenge_contribute_on<C: CliCeremony>(
    from: &Source,
    to: Option<&str>,
    source: KeySource<'_>,
    options: &Options,
    report: &Report,
) -> Result<((), Option<Vec<u8>>)> {
    let power = || auto::challenge_power_io::<C>(from);
    let key = options.engine::<C, _>(Step::PtauContribute, power, C::key_scale, report)?;
    let options = options.contribute(report)?;
    let (done, data) = written(to, |to| {
        challenge::challenge_contribute_io::<C>(from, to, source, key.as_ref(), &options)
    })?;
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
    Ok(((), data))
}

#[napi]
pub fn ptau_import_response<'e>(
    env: &'e Env,
    from: File,
    response: File,
    to: Option<String>,
    name: Option<String>,
    import_points: bool,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution::new(from, to, name);
    let response = source(response);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::ptau_curve_io(&files.from));
        on_curve!(curve, import_on(&files, &response, import_points, report))
            .with_context(|| format!("importing {response}"))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

/// The hash is snarkjs' own return, the next challenge, which without the points is the
/// `0xff` placeholder the file holds.
fn import_on<C: CeremonyCurve>(
    files: &Contribution,
    response: &Source,
    points: bool,
    report: &Report,
) -> Result<Hashed> {
    let (from, name) = (&files.from, files.name());
    let options = ContributeOptions::default().with_progress(report.progress());
    let (done, data) = written(files.to(), |to| {
        challenge::import_response_io::<C>(from, response, to, name, points, &options)
    })?;
    log_phase1(report, &done);
    Ok((done.next_challenge, data))
}

#[napi]
pub fn ptau_prepare<'e>(
    env: &'e Env,
    from: File,
    to: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let from = source(from);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::ptau_curve_io(&from));
        on_curve!(curve, prepare_on(&from, to.as_deref(), &options, report))
            .with_context(|| format!("preparing {from}"))
    };
    promise(env, &HEAVY, Report::new(report)?, job, file_alone)
}

fn prepare_on<C: CliCeremony>(
    from: &Source,
    to: Option<&str>,
    options: &Options,
    report: &Report,
) -> Result<((), Option<Vec<u8>>)> {
    let power = || auto::ptau_power_io::<C>(from);
    let prepare = prepare::PrepareOptions {
        spill: options.spill()?,
        progress: report.progress(),
    };
    let fft = options.engine::<C, _>(Step::Prepare, power, C::group_fft, report)?;
    Ok(written(to, |to| {
        prepare::prepare_phase2_io::<C>(from, to, fft.as_ref(), &prepare)
    })?)
}

#[napi]
pub fn ptau_convert<'e>(
    env: &'e Env,
    from: File,
    to: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let from = source(from);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::ptau_curve_io(&from));
        on_curve!(curve, convert_on(&from, to.as_deref(), &options, report))
            .with_context(|| format!("converting {from}"))
    };
    promise(env, &HEAVY, Report::new(report)?, job, file_alone)
}

fn convert_on<C: CliCeremony>(
    from: &Source,
    to: Option<&str>,
    options: &Options,
    report: &Report,
) -> Result<((), Option<Vec<u8>>)> {
    let power = || auto::ptau_power_io::<C>(from);
    let fft = options.engine::<C, _>(Step::Convert, power, C::group_fft, report)?;
    let ptau = Ptau::<C>::open_io(from)?;
    let log = &mut report.clone();
    Ok(written(to, |to| {
        ptau_export::ptau_convert_io(&ptau, to, fft.as_ref(), log)
    })?)
}

#[napi]
pub fn ptau_truncate<'e>(
    env: &'e Env,
    ptau: File,
    template: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let ptau = source(ptau);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::ptau_curve_io(&ptau));
        let powers = options.powers.as_deref();
        on_curve!(curve, truncate_on(&ptau, &template, powers, report))
            .with_context(|| format!("truncating {ptau}"))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| true)
}

fn truncate_on<C: CeremonyCurve>(
    ptau: &Source,
    template: &str,
    powers: Option<&[u32]>,
    report: &Report,
) -> Result<()> {
    let ptau = Ptau::<C>::open_io(ptau)?;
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
    ptau: File,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let ptau = source(ptau);
    let job = move |report: &Report| {
        let options = options.ptau_verify(report)?;
        let curve = or_bn254(probe::ptau_curve_io(&ptau));
        let checked = on_curve!(curve, verify_io(&ptau, &options));
        let context = || format!("verifying {ptau}");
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

/// The JSON's text, which `index.js` parses, where it goes to no file.
#[napi]
pub fn ptau_export_json<'e>(
    env: &'e Env,
    ptau: File,
    to: JsonOut,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let ptau = source(ptau);
    let job = move |report: &Report| {
        let context = format!("exporting from {ptau}");
        let curve = or_bn254(probe::ptau_curve_io(&ptau));
        report.debug(format_args!("curve {curve}"));
        on_curve!(curve, export_json_on(ptau, &to)).context(context)
    };
    promise(env, &HEAVY, Report::new(report)?, job, |json| {
        json.map(Buffer::from)
    })
}

fn export_json_on<C: CeremonyCurve>(ptau: Source, to: &JsonOut) -> Result<Option<Vec<u8>>> {
    let ptau = Ptau::<C>::open_io(ptau)?;
    to.export(false, |out| {
        Ok(ptau_export::ptau_export_json(
            &ptau,
            out,
            &mut std::io::sink(),
        )?)
    })
}
