//! snarkjs' `zKey`.

use anyhow::{Context, Result};
use napi::bindgen_prelude::{Buffer, Object, Uint8Array};
use napi::Env;
use napi_derive::napi;
use snarkrs_cli::auto::{self, Step};
use snarkrs_cli::curve::CliCeremony;
use snarkrs_lib::ceremony::bellman;
use snarkrs_lib::ceremony::snarkjs_log::Level::Info;
use snarkrs_lib::ceremony::{
    contribute as zkey_mpc, contribute::Phase2Record, setup, solidity, CeremonyCurve,
    CeremonyError, ContributionKind, ContributionState, KeySource,
};
use snarkrs_lib::formats::{export_json, probe};

use crate::ceremony::{
    file_alone, hashed, log_hash, state, verdict, Beacon, Contribution, Entropy, Hashed,
};
use crate::on_curve;
use crate::options::{
    curve_of, or_bn254, source, written, File, JsonOut, Options, Source, Written,
};
use crate::report::{Callback, Report};
use crate::task::{promise, HEAVY};

#[napi]
pub fn zkey_new<'e>(
    env: &'e Env,
    r1cs: File,
    ptau: File,
    zkey: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let (r1cs, ptau) = (source(r1cs), source(ptau));
    let job = move |report: &Report| {
        let curve = or_bn254(probe::r1cs_curve_io(&r1cs));
        let to = zkey.as_deref();
        on_curve!(curve, new_on([&r1cs, &ptau], to, &options, report))
            .with_context(|| format!("setting up {r1cs}"))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

fn new_on<C: CliCeremony>(
    [r1cs, ptau]: [&Source; 2],
    zkey: Option<&str>,
    options: &Options,
    report: &Report,
) -> Result<Hashed> {
    let setup = setup::SetupOptions {
        trust_ptau: options.trust_ptau.unwrap_or(false),
        spill: options.spill()?,
        custom_gates: match options.strict() {
            true => setup::CustomGates::Refuse,
            false => setup::CustomGates::Warn,
        },
        log: report.sink(),
        progress: report.progress(),
    };
    let power = || auto::r1cs_power_io::<C>(r1cs);
    let msm = options.engine::<C, _>(Step::Setup, power, C::msm, report)?;
    let (done, data) = written(zkey, |zkey| {
        setup::setup_io::<C>(r1cs, ptau, zkey, msm.as_ref(), &setup)
    })?;
    report.debug(format_args!(
        "constraints {}, vars {}, public {}, domain size {}",
        done.n_constraints, done.n_vars, done.n_public, done.domain_size
    ));
    log_hash(report, Info, &done.cs_hash, "Circuit hash: ");
    Ok((done.cs_hash, data))
}

#[napi]
pub fn zkey_contribute<'e>(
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
            Step::ZkeyContribute,
            &options,
            report,
        )
        .with_context(|| format!("contributing to {}", files.from))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

/// What a contribution to the key builds on, or with `curve` to a bellman MPCParameters file.
#[napi]
pub fn zkey_contribution_state<'e>(
    env: &'e Env,
    from: File,
    curve: Option<String>,
) -> napi::Result<Object<'e>> {
    let from = source(from);
    let job = move |_: &Report| {
        match &curve {
            Some(curve) => on_curve!(curve_of(curve)?, bellman_state_on(&from)),
            None => {
                let curve = or_bn254(probe::zkey_curve_io(&from));
                on_curve!(curve, state_on(&from))
            }
        }
        .with_context(|| format!("reading {from}"))
    };
    promise(env, &HEAVY, Report::new(None)?, job, state)
}

fn state_on<C: CeremonyCurve>(from: &Source) -> Result<ContributionState> {
    Ok(zkey_mpc::contribution_state::<C>(from)?)
}

fn bellman_state_on<C: CeremonyCurve>(from: &Source) -> Result<ContributionState> {
    Ok(bellman::contribution_state::<C>(from)?)
}

#[napi]
#[allow(clippy::too_many_arguments)] // snarkjs' own argument list
pub fn zkey_beacon<'e>(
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
        contribute(&files, beacon.source(), Step::ZkeyBeacon, &options, report)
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
    let curve = or_bn254(probe::zkey_curve_io(&files.from));
    on_curve!(curve, contribute_on(files, source, step, options, report))
}

fn contribute_on<C: CliCeremony>(
    files: &Contribution,
    source: KeySource<'_>,
    step: Step,
    options: &Options,
    report: &Report,
) -> Result<Hashed> {
    let power = || auto::zkey_power_io::<C>(&files.from);
    let key = options.engine::<C, _>(step, power, C::key_scale, report)?;
    let options = options.contribute(report)?;
    let (done, data) = written(files.to(), |to| {
        zkey_mpc::contribute_io::<C>(
            &files.from,
            to,
            files.name(),
            source,
            key.as_ref(),
            &options,
        )
    })?;
    log_hash(report, Info, &done.hash, "Contribution Hash: ");
    Ok((done.hash, data))
}

#[napi]
pub fn zkey_verify_from_r1cs<'e>(
    env: &'e Env,
    r1cs: File,
    ptau: File,
    zkey: File,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = [r1cs, ptau, zkey].map(source);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::zkey_curve_io(&files[2]));
        on_curve!(curve, verify_on(Initial::R1cs, &files, &options, report))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |ok| ok)
}

#[napi]
pub fn zkey_verify_from_init<'e>(
    env: &'e Env,
    init: File,
    ptau: File,
    zkey: File,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = [init, ptau, zkey].map(source);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::zkey_curve_io(&files[2]));
        on_curve!(curve, verify_on(Initial::Zkey, &files, &options, report))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |ok| ok)
}

/// What the first file of a verify is.
#[derive(Clone, Copy)]
enum Initial {
    R1cs,
    Zkey,
}

/// The checks run on the CPU whatever `backend` says, as the CLI's do: a device that wrongly
/// returned equal sums on both sides would pass a bad key. `backend` moves only the r1cs
/// form's recompute, which a wrong point fails.
fn verify_on<C: CliCeremony>(
    initial: Initial,
    [first, ptau, zkey]: &[Source; 3],
    options: &Options,
    report: &Report,
) -> Result<bool> {
    let check = options.check()?;
    let limits = options.zkey_verify(report)?;
    let trust_ptau = options.trust_ptau.unwrap_or(false);
    let cpu = C::cpu_msm();
    let cpu = cpu.as_ref();
    let checked = match initial {
        Initial::Zkey => zkey_mpc::verify_init_io::<C>(first, ptau, zkey, cpu, check, &limits),
        Initial::R1cs => {
            let power = || auto::r1cs_power_io::<C>(first);
            let recompute = options.engine::<C, _>(Step::Setup, power, C::msm, report)?;
            let msm = recompute.as_ref();
            zkey_mpc::verify_r1cs_io::<C>(first, ptau, zkey, msm, cpu, check, trust_ptau, &limits)
        }
    };
    let context = || format!("verifying {zkey}");
    let Some(found) = verdict(checked, report, context)? else {
        return Ok(false);
    };
    report.debug(format_args!(
        "vars {}, public {}, domain size {}",
        found.n_vars, found.n_public, found.domain_size
    ));
    // Newest first, as snarkjs logs them, each with its record's type, which no hash covers.
    let records = found
        .contribution_hashes
        .iter()
        .zip(&found.contribution_kinds);
    for (i, (hash, kind)) in records.enumerate().rev() {
        let kind = match kind {
            ContributionKind::Contribute => "contribution",
            ContributionKind::Beacon => "beacon",
        };
        log_hash(report, Info, hash, &format!("{kind} #{}:", i + 1));
    }
    if let Initial::Zkey = initial {
        report.debug("this checks the chain, not that the key matches a circuit");
    }
    report.info("ZKey Ok!");
    Ok(true)
}

#[napi]
pub fn zkey_export_bellman<'e>(
    env: &'e Env,
    zkey: File,
    out: Option<String>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let zkey = source(zkey);
    let job = move |_: &Report| {
        let curve = or_bn254(probe::zkey_curve_io(&zkey));
        written(
            out.as_deref(),
            |out| snarkrs_lib::on_curve!(curve, C => bellman::export_bellman_io::<C>(&zkey, out)),
        )
        .with_context(|| format!("exporting from {zkey}"))
    };
    promise(env, &HEAVY, Report::new(report)?, job, file_alone)
}

#[napi]
pub fn zkey_bellman_contribute<'e>(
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
        let done = on_curve!(
            curve,
            bellman_contribute_on(&from, to, source, &options, report)
        )
        .with_context(|| format!("contributing to {from}"))?;
        log_hash(report, Info, &done.0, "Contribution Hash: ");
        Ok(done)
    };
    promise(env, &HEAVY, Report::new(report)?, job, hashed)
}

fn bellman_contribute_on<C: CliCeremony>(
    from: &Source,
    to: Option<&str>,
    source: KeySource<'_>,
    options: &Options,
    report: &Report,
) -> Result<Hashed> {
    let power = || auto::bellman_power_io::<C>(from);
    let key = options.engine::<C, _>(Step::ZkeyContribute, power, C::key_scale, report)?;
    let options = options.contribute(report)?;
    Ok(written(to, |to| {
        bellman::bellman_contribute_with::<C>(from, to, source, key.as_ref(), &options)
    })?)
}

#[napi]
pub fn zkey_import_bellman<'e>(
    env: &'e Env,
    from: File,
    params: File,
    to: Option<String>,
    name: Option<String>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution::new(from, to, name);
    let params = source(params);
    let job = move |report: &Report| {
        let curve = or_bn254(probe::zkey_curve_io(&files.from));
        match on_curve!(curve, import_on(&files, &params)) {
            Ok((added, data)) => {
                report.debug(format_args!("{added} contributions imported"));
                Ok((true, data))
            }
            // Parameters that do not continue this zkey's chain are snarkjs' `false`.
            Err(CeremonyError::Verification(why)) => {
                report.error(why);
                Ok((false, None))
            }
            Err(e) => Err(e).with_context(|| format!("importing {params}")),
        }
    };
    let into = |(ok, data): (bool, Option<Vec<u8>>)| Written {
        ok: Some(ok),
        data: data.map(Uint8Array::from),
        ..Default::default()
    };
    promise(env, &HEAVY, Report::new(report)?, job, into)
}

fn import_on<C: CeremonyCurve>(
    files: &Contribution,
    params: &Source,
) -> Result<(usize, Option<Vec<u8>>), CeremonyError> {
    let (done, data) = written(files.to(), |to| {
        bellman::import_bellman_io::<C>(&files.from, params, to, files.name())
    })?;
    Ok((done.contribution_hashes.len() - done.n_prior, data))
}

/// The JSON's text, which `index.js` parses.
#[napi]
pub fn zkey_export_vkey<'e>(
    env: &'e Env,
    zkey: File,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let zkey = source(zkey);
    let job = move |report: &Report| {
        verifier_export(&zkey, &options, report, |zkey| {
            let mut json = Vec::new();
            export_json::zkey_export_verificationkey_io(zkey, &mut json, options.blinding())?;
            Ok(json)
        })
    };
    promise(env, &HEAVY, Report::new(report)?, job, Buffer::from)
}

#[napi]
pub fn zkey_export_solidity<'e>(
    env: &'e Env,
    zkey: File,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let zkey = source(zkey);
    let job = move |report: &Report| {
        verifier_export(&zkey, &options, report, |zkey| {
            Ok(solidity::solidity_verifier_io(zkey, options.blinding())?)
        })
    };
    promise(env, &HEAVY, Report::new(report)?, job, |source| source)
}

fn verifier_export<T>(
    zkey: &Source,
    options: &Options,
    report: &Report,
    export: impl FnOnce(&Source) -> Result<T>,
) -> Result<T> {
    report.info("EXPORT VERIFICATION KEY STARTED");
    check_phase2(zkey, options.strict(), report)?;
    let exported = export(zkey).with_context(|| format!("exporting from {zkey}"))?;
    report.info("> Detected protocol: groth16");
    report.info("EXPORT VERIFICATION KEY FINISHED");
    Ok(exported)
}

/// The CLI's warning, or under `strict` its refusal, for a key whose phase 2 records no
/// contribution or beacons alone. A section 10 that does not read is the same.
fn check_phase2(zkey: &Source, strict: bool, report: &Report) -> Result<()> {
    let shown = match zkey {
        Source::Path(path) => path.display().to_string(),
        Source::Bytes(_) => "the zkey given".into(),
    };
    let problem = match zkey_mpc::phase2_record_io(zkey) {
        Ok(Phase2Record::Empty) => format!(
            "{shown} records no phase-2 contribution, so nothing shows that anyone kept its \
             delta secret"
        ),
        Ok(Phase2Record::BeaconsOnly) => format!(
            "every phase-2 contribution to {shown} is a beacon, so its delta follows from \
             public values and anyone can forge a proof against it"
        ),
        Ok(Phase2Record::Contributed) => return Ok(()),
        Err(e) => format!("the phase-2 contributions of {shown} do not read: {e}"),
    };
    anyhow::ensure!(!strict, "{problem}; strict refuses it");
    report.warn(problem);
    Ok(())
}

/// The JSON's text, which `index.js` parses, where it goes to no file.
#[napi]
pub fn zkey_export_json<'e>(
    env: &'e Env,
    zkey: File,
    to: JsonOut,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let zkey = source(zkey);
    let job = move |_: &Report| {
        let context = format!("exporting from {zkey}");
        to.export(false, |out| {
            Ok(export_json::zkey_export_json_io(zkey, out)?)
        })
        .context(context)
    };
    promise(env, &HEAVY, Report::new(report)?, job, |json| {
        json.map(Buffer::from)
    })
}
