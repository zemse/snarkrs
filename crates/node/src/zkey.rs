//! snarkjs' `zKey`.

use std::path::Path;

use anyhow::{Context, Result};
use napi::bindgen_prelude::{Buffer, Object};
use napi::Env;
use napi_derive::napi;
use snarkrs_cli::auto::{self, Step};
use snarkrs_cli::curve::CliCeremony;
use snarkrs_lib::ceremony::bellman::{self, export_bellman};
use snarkrs_lib::ceremony::snarkjs_log::Level::Info;
use snarkrs_lib::ceremony::transcript::Digest;
use snarkrs_lib::ceremony::{
    contribute as zkey_mpc, setup, solidity, zkey::ZkeyFile, CeremonyCurve, CeremonyError,
    ContributionKind, KeySource,
};
use snarkrs_lib::formats::{export_json, probe};

use crate::ceremony::{hash_array, log_hash, shown, verdict, Beacon, Contribution, Entropy};
use crate::on_curve;
use crate::options::{curve_of, or_bn254, Options};
use crate::report::{Callback, Report};
use crate::task::{promise, HEAVY};

#[napi]
pub fn zkey_new<'e>(
    env: &'e Env,
    r1cs: String,
    ptau: String,
    zkey: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let paths = [&r1cs, &ptau, &zkey].map(Path::new);
        let curve = or_bn254(probe::r1cs_curve(paths[0]));
        on_curve!(curve, new_on(paths, &options, report))
            .with_context(|| format!("setting up {}", shown(&r1cs)))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

fn new_on<C: CliCeremony>(
    [r1cs, ptau, zkey]: [&Path; 3],
    options: &Options,
    report: &Report,
) -> Result<Digest> {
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
    let power = || auto::r1cs_power::<C>(r1cs);
    let msm = options.engine::<C, _>(Step::Setup, power, C::msm, report)?;
    let done = setup::setup::<C>(r1cs, ptau, zkey, msm.as_ref(), &setup)?;
    report.debug(format_args!(
        "constraints {}, vars {}, public {}, domain size {}",
        done.n_constraints, done.n_vars, done.n_public, done.domain_size
    ));
    log_hash(report, Info, &done.cs_hash, "Circuit hash: ");
    Ok(done.cs_hash)
}

#[napi]
pub fn zkey_contribute<'e>(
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
            Step::ZkeyContribute,
            &options,
            report,
        )
        .with_context(|| format!("contributing to {}", shown(&files.from)))
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

#[napi]
#[allow(clippy::too_many_arguments)] // snarkjs' own argument list
pub fn zkey_beacon<'e>(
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
        contribute(&files, beacon.source(), Step::ZkeyBeacon, &options, report)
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
    let curve = or_bn254(probe::zkey_curve(files.paths().0));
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
    let power = || auto::zkey_power::<C>(from);
    let key = options.engine::<C, _>(step, power, C::key_scale, report)?;
    let done = zkey_mpc::contribute_with::<C>(
        from,
        to,
        files.name(),
        source,
        key.as_ref(),
        &report.contribute_options(),
    )?;
    log_hash(report, Info, &done.hash, "Contribution Hash: ");
    Ok(done.hash)
}

#[napi]
pub fn zkey_verify_from_r1cs<'e>(
    env: &'e Env,
    r1cs: String,
    ptau: String,
    zkey: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let paths = [&r1cs, &ptau, &zkey].map(Path::new);
        let curve = or_bn254(probe::zkey_curve(paths[2]));
        on_curve!(curve, verify_on(Initial::R1cs, paths, &options, report))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |ok| ok)
}

#[napi]
pub fn zkey_verify_from_init<'e>(
    env: &'e Env,
    init: String,
    ptau: String,
    zkey: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let paths = [&init, &ptau, &zkey].map(Path::new);
        let curve = or_bn254(probe::zkey_curve(paths[2]));
        on_curve!(curve, verify_on(Initial::Zkey, paths, &options, report))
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
    [first, ptau, zkey]: [&Path; 3],
    options: &Options,
    report: &Report,
) -> Result<bool> {
    let check = options.check()?;
    let limits = options.zkey_verify(report)?;
    let recompute = match initial {
        Initial::Zkey => None,
        Initial::R1cs => {
            let power = || auto::r1cs_power::<C>(first);
            Some(options.engine::<C, _>(Step::Setup, power, C::msm, report)?)
        }
    };
    let from = match &recompute {
        None => zkey_mpc::ZkeyVerifyFrom::Init(first),
        Some(msm) => zkey_mpc::ZkeyVerifyFrom::R1cs {
            r1cs: first,
            setup_msm: msm.as_ref(),
            trust_ptau: options.trust_ptau.unwrap_or(false),
        },
    };
    let cpu = C::cpu_msm();
    let checked = zkey_mpc::verify::<C>(from, ptau, zkey, cpu.as_ref(), check, &limits);
    let context = || format!("verifying {}", zkey.display());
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
    zkey: String,
    out: String,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |_: &Report| {
        let (zkey, out) = (Path::new(&zkey), Path::new(&out));
        let curve = or_bn254(probe::zkey_curve(zkey));
        on_curve!(curve, export_bellman(zkey, out))
            .with_context(|| format!("exporting from {}", zkey.display()))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |()| ())
}

#[napi]
pub fn zkey_bellman_contribute<'e>(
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
        let hash = on_curve!(
            curve,
            bellman_contribute_on(from, to, source, &options, report)
        )
        .with_context(|| format!("contributing to {}", from.display()))?;
        log_hash(report, Info, &hash, "Contribution Hash: ");
        Ok(hash)
    };
    promise(env, &HEAVY, Report::new(report)?, job, hash_array)
}

fn bellman_contribute_on<C: CliCeremony>(
    from: &Path,
    to: &Path,
    source: KeySource<'_>,
    options: &Options,
    report: &Report,
) -> Result<Digest> {
    let power = || auto::bellman_power::<C>(from);
    let key = options.engine::<C, _>(Step::ZkeyContribute, power, C::key_scale, report)?;
    Ok(bellman::bellman_contribute::<C>(
        from,
        to,
        source,
        key.as_ref(),
    )?)
}

#[napi]
pub fn zkey_import_bellman<'e>(
    env: &'e Env,
    from: String,
    params: String,
    to: String,
    name: Option<String>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let files = Contribution { from, to, name };
    let job = move |report: &Report| {
        let params = Path::new(&params);
        let curve = or_bn254(probe::zkey_curve(files.paths().0));
        match on_curve!(curve, import_on(&files, params)) {
            Ok(added) => {
                report.debug(format_args!("{added} contributions imported"));
                Ok(true)
            }
            // Parameters that do not continue this zkey's chain are snarkjs' `false`.
            Err(CeremonyError::Verification(why)) => {
                report.error(why);
                Ok(false)
            }
            Err(e) => Err(e).with_context(|| format!("importing {}", params.display())),
        }
    };
    promise(env, &HEAVY, Report::new(report)?, job, |ok| ok)
}

fn import_on<C: CeremonyCurve>(
    files: &Contribution,
    params: &Path,
) -> Result<usize, CeremonyError> {
    let (from, to) = files.paths();
    let done = bellman::import_bellman::<C>(from, params, to, files.name())?;
    Ok(done.contribution_hashes.len() - done.n_prior)
}

/// The JSON's text, which `index.js` parses.
#[napi]
pub fn zkey_export_vkey<'e>(
    env: &'e Env,
    zkey: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        verifier_export(&zkey, &options, report, |zkey| {
            let mut json = Vec::new();
            export_json::zkey_export_verificationkey_with(zkey, &mut json, options.blinding())?;
            Ok(json)
        })
    };
    promise(env, &HEAVY, Report::new(report)?, job, Buffer::from)
}

#[napi]
pub fn zkey_export_solidity<'e>(
    env: &'e Env,
    zkey: String,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        verifier_export(&zkey, &options, report, |zkey| {
            Ok(solidity::solidity_verifier_with(zkey, options.blinding())?)
        })
    };
    promise(env, &HEAVY, Report::new(report)?, job, |source| source)
}

fn verifier_export<T>(
    zkey: &str,
    options: &Options,
    report: &Report,
    export: impl FnOnce(&Path) -> Result<T>,
) -> Result<T> {
    let path = Path::new(zkey);
    report.info("EXPORT VERIFICATION KEY STARTED");
    check_phase2(path, options.strict(), report)?;
    let exported = export(path).with_context(|| format!("exporting from {}", path.display()))?;
    report.info("> Detected protocol: groth16");
    report.info("EXPORT VERIFICATION KEY FINISHED");
    Ok(exported)
}

/// The CLI's warning, or under `strict` its refusal, for a key whose phase 2 records no
/// contribution or beacons alone. A section 10 that does not read is the same.
fn check_phase2(zkey: &Path, strict: bool, report: &Report) -> Result<()> {
    let curve = or_bn254(probe::zkey_curve(zkey));
    let shown = zkey.display();
    let problem = match on_curve!(curve, phase2_kinds(zkey)) {
        Ok(kinds) if kinds.is_empty() => format!(
            "{shown} records no phase-2 contribution, so nothing shows that anyone kept its \
             delta secret"
        ),
        Ok(kinds) if kinds.iter().all(|k| *k == ContributionKind::Beacon) => format!(
            "every phase-2 contribution to {shown} is a beacon, so its delta follows from \
             public values and anyone can forge a proof against it"
        ),
        Ok(_) => return Ok(()),
        Err(e) => format!("the phase-2 contributions of {shown} do not read: {e}"),
    };
    anyhow::ensure!(!strict, "{problem}; strict refuses it");
    report.warn(problem);
    Ok(())
}

/// The kind of each record in `zkey`'s section 10, oldest first.
fn phase2_kinds<C: CeremonyCurve>(zkey: &Path) -> Result<Vec<ContributionKind>, CeremonyError> {
    let mpc = ZkeyFile::<C>::open(zkey)?.mpc()?;
    Ok(mpc.contributions.iter().map(|c| c.kind).collect())
}

/// The JSON's text, which `index.js` parses.
#[napi]
pub fn zkey_export_json<'e>(
    env: &'e Env,
    zkey: String,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |_: &Report| {
        let mut json = Vec::new();
        export_json::zkey_export_json(Path::new(&zkey), &mut json)
            .with_context(|| format!("exporting from {}", shown(&zkey)))?;
        Ok(json)
    };
    promise(env, &HEAVY, Report::new(report)?, job, Buffer::from)
}
