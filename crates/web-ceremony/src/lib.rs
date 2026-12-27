//! The trusted setup and the commands that need no GPU, for `@snarkrs/web/ceremony`: a wasm
//! module of its own beside the prover's, for both curves, on the CPU and one thread.
//!
//! What it says and returns is the Node package's (crates/node), over the same `_io` forms.
//! npm/web/src/ceremony-run.js drives it, on a fresh instance each call: it hands the files
//! over with [`input`], makes one call, takes the file that wrote with [`output`], then zeroes
//! the instance's whole memory and drops it. So a panic, which aborts, costs that call alone,
//! and neither entropy, a witness nor what a stack slot kept of a key outlives it. A browser has
//! no way to lock memory, so while the call runs the system may write any of them to swap.

#![cfg(target_arch = "wasm32")]

mod report;

use std::cell::RefCell;

use anyhow::{Context, Result};
use snarkrs_ceremony::contribute::{self as zkey_mpc, Check, Phase2Record, ZkeyVerifyOptions};
use snarkrs_ceremony::phase1::{self, PtauVerifyOptions, BEACON_ITERATIONS_MAX};
use snarkrs_ceremony::{
    challenge, r1cs::R1cs, r1cs_export, solidity, wtns_check, CeremonyCurve, CeremonyError,
    ContributionKind, Input, KeySource,
};
use snarkrs_field::{bls12_381::Bls12_381, Bn254, CurveId, PrimeField};
use snarkrs_formats::{calldata, export_json, probe, Blinding, FormatError};
use wasm_bindgen::prelude::*;

use report::Report;

thread_local! {
    static INPUTS: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Option<Vec<u8>>> = const { RefCell::new(None) };
}

/// `f::<C>(args)` on the curve `curve` is.
macro_rules! on_curve {
    ($curve:expr, $f:ident($($arg:expr),* $(,)?)) => {
        match $curve {
            CurveId::Bn254 => $f::<Bn254>($($arg),*),
            CurveId::Bls12_381 => $f::<Bls12_381>($($arg),*),
        }
    };
}

/// The curve a file's header names. One that cannot be read is left to the BN254 reader,
/// whose own open says what is wrong with it.
fn or_bn254<E>(curve: Result<CurveId, E>) -> CurveId {
    curve.unwrap_or(CurveId::Bn254)
}

fn js<T>(call: impl FnOnce() -> Result<T>) -> Result<T, JsError> {
    call().map_err(|e| JsError::new(&format!("{e:#}")))
}

/// Once an instance, before anything else: `report` is told what [`Report`] says.
#[wasm_bindgen]
pub fn start(report: js_sys::Function) {
    report::set(report);
}

/// Room for the next file of the call, of `len` bytes, which JavaScript writes where this
/// points. An error where there is none, not the abort of an allocation that fails.
#[wasm_bindgen]
pub fn input(len: usize) -> Result<*mut u8, JsError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(|_| {
        JsError::new(&format!(
            "a file of {len} bytes does not fit in what is left of wasm's 4 GB"
        ))
    })?;
    bytes.resize(len, 0);
    let at = bytes.as_mut_ptr();
    INPUTS.with_borrow_mut(|inputs| inputs.push(bytes));
    Ok(at)
}

/// The call's files, in the order they were handed over.
fn inputs<const N: usize>() -> Result<[Input; N]> {
    let files = INPUTS.take().into_iter().map(Input::from);
    let files: Vec<Input> = files.collect();
    let n = files.len();
    files
        .try_into()
        .map_err(|_| anyhow::anyhow!("{n} files given, {N} expected"))
}

/// The file the call wrote, if it wrote one.
#[wasm_bindgen]
pub fn output() -> Option<Vec<u8>> {
    OUTPUT.take()
}

/// `write` to memory, for [`output`].
fn written<T, E>(write: impl FnOnce(&mut Vec<u8>) -> Result<T, E>) -> Result<T, E> {
    let mut bytes = Vec::new();
    let done = write(&mut bytes)?;
    OUTPUT.set(Some(bytes));
    Ok(done)
}

/// An empty name is none, as in snarkjs.
fn named(name: &Option<String>) -> Option<&str> {
    name.as_deref().filter(|n| !n.is_empty())
}

/// A contributor's entropy, which 64 bytes of `crypto.getRandomValues` are mixed with, and
/// are all there is where none was given.
fn secret(entropy: &Option<String>) -> KeySource<'_> {
    KeySource::Entropy(entropy.as_deref().unwrap_or_default())
}

/// A hash logged as snarkjs lays it out: four rows of four words.
fn log_hash(hash: &[u8], title: &str) {
    let row = |row: &[u8]| row.chunks(4).map(hex::encode).collect::<Vec<_>>().join(" ");
    let rows: Vec<String> = hash.chunks(16).map(|r| format!("\t\t{}", row(r))).collect();
    Report.info(format_args!("{title}\n{}", rows.join("\n")));
}

/// What a verify made of a file: its report, or `None` for a file that does not verify, with
/// the reason logged as an error. A file that is not of its format says nothing about the
/// ceremony, so it stays an error.
fn verdict<T>(checked: Result<T, CeremonyError>, context: &'static str) -> Result<Option<T>> {
    use FormatError::{Malformed, NonCanonical, UnsafeVerifyingKey};
    match checked {
        Ok(found) => Ok(Some(found)),
        Err(
            e @ (CeremonyError::Verification(_)
            | CeremonyError::Malformed { .. }
            | CeremonyError::Zkey(Malformed { .. } | NonCanonical(_) | UnsafeVerifyingKey(_))),
        ) => {
            Report.error(e);
            Ok(None)
        }
        Err(e) => Err(e).context(context),
    }
}

fn max_beacon_exp(given: Option<u32>, default: u8) -> Result<u8> {
    let Some(n) = given else { return Ok(default) };
    let n = u8::try_from(n).ok().filter(|n| *n <= BEACON_ITERATIONS_MAX);
    n.with_context(|| format!("maxBeaconExp must be at most {BEACON_ITERATIONS_MAX}"))
}

/// Resolves to the contribution hash.
#[wasm_bindgen]
pub fn zkey_contribute(name: Option<String>, entropy: Option<String>) -> Result<Vec<u8>, JsError> {
    js(|| zkey_step(&name, secret(&entropy)).context("contributing to the zkey"))
}

#[wasm_bindgen]
pub fn zkey_beacon(name: Option<String>, hash: &str, exp: &str) -> Result<Vec<u8>, JsError> {
    js(|| {
        let (hash, exp) = phase1::parse_beacon_args(hash, exp)?;
        zkey_step(&name, KeySource::Beacon { hash: &hash, exp }).context("beaconing the zkey")
    })
}

fn zkey_step(name: &Option<String>, source: KeySource<'_>) -> Result<Vec<u8>> {
    let [zkey] = inputs()?;
    let curve = or_bn254(probe::zkey_curve_io(&zkey));
    on_curve!(curve, zkey_step_on(zkey, named(name), source))
}

fn zkey_step_on<C: CeremonyCurve>(
    zkey: Input,
    name: Option<&str>,
    source: KeySource<'_>,
) -> Result<Vec<u8>> {
    let key = C::cpu_key_scale();
    let options = report::contribute_options();
    let done = written(|out| zkey_mpc::contribute_io::<C>(zkey, out, name, source, key, &options))?;
    log_hash(&done.hash, "Contribution Hash: ");
    Ok(done.hash.to_vec())
}

/// Of the initial key, or with `r1cs` the circuit, then the ptau and the key.
#[wasm_bindgen]
pub fn zkey_verify(
    r1cs: bool,
    strict: bool,
    max_beacon_exp: Option<u32>,
    random: bool,
    trust_ptau: bool,
) -> Result<bool, JsError> {
    js(|| {
        let files = inputs::<3>()?;
        let default = ZkeyVerifyOptions::default();
        let options = ZkeyVerifyOptions {
            strict,
            max_beacon_exp: self::max_beacon_exp(max_beacon_exp, default.max_beacon_exp)?,
            log: report::sink(),
            progress: report::progress(),
            ..default
        };
        let check = match random {
            true => Check::Random,
            false => Check::Exact,
        };
        let curve = or_bn254(probe::zkey_curve_io(&files[2]));
        on_curve!(
            curve,
            zkey_verify_on(files, r1cs, check, trust_ptau, &options)
        )
    })
}

fn zkey_verify_on<C: CeremonyCurve>(
    [first, ptau, zkey]: [Input; 3],
    r1cs: bool,
    check: Check,
    trust_ptau: bool,
    options: &ZkeyVerifyOptions,
) -> Result<bool> {
    let msm = C::cpu_msm();
    let msm = msm.as_ref();
    let checked = match r1cs {
        false => zkey_mpc::verify_init_io::<C>(first, ptau, zkey, msm, check, options),
        true => {
            zkey_mpc::verify_r1cs_io::<C>(first, ptau, zkey, msm, msm, check, trust_ptau, options)
        }
    };
    let Some(found) = verdict(checked, "verifying the zkey")? else {
        return Ok(false);
    };
    Report.debug(format_args!(
        "vars {}, public {}, domain size {}",
        found.n_vars, found.n_public, found.domain_size
    ));
    // Newest first, as snarkjs logs them, each with its record's type, which no hash covers.
    let hashes = found.contribution_hashes.iter();
    let records = hashes.zip(&found.contribution_kinds);
    for (i, (hash, kind)) in records.enumerate().rev() {
        let kind = match kind {
            ContributionKind::Contribute => "contribution",
            ContributionKind::Beacon => "beacon",
        };
        log_hash(hash, &format!("{kind} #{}:", i + 1));
    }
    if !r1cs {
        Report.debug("this checks the chain, not that the key matches a circuit");
    }
    Report.info("ZKey Ok!");
    Ok(true)
}

/// The JSON's text.
#[wasm_bindgen]
pub fn zkey_export_vkey(strict: bool, allow_unblinded: bool) -> Result<String, JsError> {
    js(|| {
        verifier_export(strict, |zkey| {
            let mut json = Vec::new();
            let blinding = blinding(allow_unblinded);
            export_json::zkey_export_verificationkey_io(zkey, &mut json, blinding)?;
            Ok(String::from_utf8(json)?)
        })
    })
}

#[wasm_bindgen]
pub fn zkey_export_solidity(strict: bool, allow_unblinded: bool) -> Result<String, JsError> {
    js(|| {
        verifier_export(strict, |zkey| {
            let blinding = blinding(allow_unblinded);
            Ok(solidity::solidity_verifier_io(zkey, blinding)?)
        })
    })
}

fn blinding(allow_unblinded: bool) -> Blinding {
    match allow_unblinded {
        true => Blinding::AllowForBenchmarks,
        false => Blinding::Require,
    }
}

fn verifier_export(strict: bool, export: impl FnOnce(Input) -> Result<String>) -> Result<String> {
    let [zkey] = inputs()?;
    Report.info("EXPORT VERIFICATION KEY STARTED");
    check_phase2(&zkey, strict)?;
    let exported = export(zkey).context("exporting from the zkey")?;
    Report.info("> Detected protocol: groth16");
    Report.info("EXPORT VERIFICATION KEY FINISHED");
    Ok(exported)
}

/// The CLI's warning, or under `strict` its refusal, for a key whose phase 2 records no
/// contribution or beacons alone. A section 10 that does not read is the same.
fn check_phase2(zkey: &Input, strict: bool) -> Result<()> {
    let problem = match zkey_mpc::phase2_record_io(zkey) {
        Ok(Phase2Record::Empty) => "the zkey given records no phase-2 contribution, so nothing \
                                    shows that anyone kept its delta secret"
            .to_string(),
        Ok(Phase2Record::BeaconsOnly) => "every phase-2 contribution to the zkey given is a \
                                          beacon, so its delta follows from public values and \
                                          anyone can forge a proof against it"
            .to_string(),
        Ok(Phase2Record::Contributed) => return Ok(()),
        Err(e) => format!("the phase-2 contributions of the zkey given do not read: {e}"),
    };
    anyhow::ensure!(!strict, "{problem}; strict refuses it");
    Report.warn(problem);
    Ok(())
}

/// Resolves to the response hash.
#[wasm_bindgen]
pub fn ptau_contribute(name: Option<String>, entropy: Option<String>) -> Result<Vec<u8>, JsError> {
    js(|| {
        let [ptau] = inputs()?;
        let curve = or_bn254(probe::ptau_curve_io(&ptau));
        on_curve!(
            curve,
            ptau_contribute_on(ptau, named(&name), secret(&entropy))
        )
        .context("contributing to the ptau")
    })
}

fn ptau_contribute_on<C: CeremonyCurve>(
    ptau: Input,
    name: Option<&str>,
    source: KeySource<'_>,
) -> Result<Vec<u8>> {
    let key = C::cpu_key_scale();
    let options = report::contribute_options();
    let done = written(|out| phase1::contribute_io::<C>(ptau, out, name, source, key, &options))?;
    let title = "Contribution Response Hash imported: ";
    log_hash(&done.response_hash, title);
    log_hash(&done.next_challenge, "Next Challenge Hash: ");
    Ok(done.response_hash.to_vec())
}

#[wasm_bindgen]
pub fn ptau_challenge_contribute(curve: &str, entropy: Option<String>) -> Result<(), JsError> {
    js(|| {
        let [challenge] = inputs()?;
        let id = CurveId::from_snarkjs_name(curve);
        let id = id.with_context(|| format!("Curve not supported: {curve}"))?;
        on_curve!(id, challenge_contribute_on(challenge, secret(&entropy)))
            .context("contributing to the challenge")
    })
}

fn challenge_contribute_on<C: CeremonyCurve>(from: Input, source: KeySource<'_>) -> Result<()> {
    let key = C::cpu_key_scale();
    let options = report::contribute_options();
    let done =
        written(|out| challenge::challenge_contribute_io::<C>(from, out, source, key, &options))?;
    Report.debug(format_args!("Power to tau size: {}", done.power));
    let claimed = &done.claimed_previous_response;
    log_hash(claimed, "Claimed Previous Response Hash: ");
    log_hash(&done.challenge_hash, "Current Challenge Hash: ");
    log_hash(&done.response_hash, "Contribution Response Hash: ");
    Ok(())
}

#[wasm_bindgen]
pub fn ptau_verify(strict: bool, max_beacon_exp: Option<u32>) -> Result<bool, JsError> {
    js(|| {
        let [ptau] = inputs()?;
        let default = PtauVerifyOptions::default();
        let options = PtauVerifyOptions {
            strict,
            max_beacon_exp: self::max_beacon_exp(max_beacon_exp, default.max_beacon_exp)?,
            log: report::sink(),
            progress: report::progress(),
            ..default
        };
        let curve = or_bn254(probe::ptau_curve_io(&ptau));
        on_curve!(curve, ptau_verify_on(ptau, &options))
    })
}

fn ptau_verify_on<C: CeremonyCurve>(ptau: Input, options: &PtauVerifyOptions) -> Result<bool> {
    let checked = phase1::verify_io::<C>(ptau, options);
    let Some(found) = verdict(checked, "verifying the ptau")? else {
        return Ok(false);
    };
    Report.debug(format_args!(
        "power {}, ceremony power {}, prepared {}",
        found.power, found.ceremony_power, found.prepared
    ));
    // Newest first, as snarkjs logs them.
    for (i, hash) in found.contribution_hashes.iter().enumerate().rev() {
        log_hash(hash, &format!("Contribution #{} Response Hash:", i + 1));
    }
    if !found.next_challenge_checked {
        Report.warn("next challenge NOT checked: this file is truncated");
    }
    if !found.prepared {
        Report.warn(
            "this file does not contain phase2 precalculated values: it has to be prepared for \
             the phase 2 ceremony",
        );
    }
    Report.info("Powers of Tau Ok!");
    Ok(true)
}

/// The header as JSON text, `prime` a decimal string.
#[wasm_bindgen]
pub fn r1cs_info() -> Result<String, JsError> {
    js(|| {
        let [r1cs] = inputs()?;
        on_curve!(or_bn254(probe::r1cs_curve_io(&r1cs)), r1cs_info_on(r1cs))
    })
}

fn r1cs_info_on<C: CeremonyCurve>(r1cs: Input) -> Result<String> {
    let r1cs = R1cs::<C>::open_io(r1cs).context("opening the r1cs")?;
    r1cs_export::r1cs_info(&r1cs, &mut Report)?;
    let h = r1cs.header();
    let info = serde_json::json!({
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

#[wasm_bindgen]
pub fn wtns_check() -> Result<bool, JsError> {
    js(|| {
        let [r1cs, wtns] = inputs()?;
        on_curve!(
            or_bn254(probe::r1cs_curve_io(&r1cs)),
            wtns_check_on(r1cs, wtns)
        )
        .context("checking the witness against the r1cs")
    })
}

fn wtns_check_on<C: CeremonyCurve>(r1cs: Input, wtns: Input) -> Result<bool> {
    Ok(wtns_check::wtns_check_io::<C, _>(r1cs, wtns, &mut Report)?)
}

/// The arguments of a Solidity `verifyProof` call: snarkjs' text on BN254, and on BLS12-381
/// the words of the EIP-2537 contract.
#[wasm_bindgen]
pub fn solidity_calldata(proof: &str, public: &str) -> Result<String, JsError> {
    js(|| {
        let proof = serde_json::from_str(proof).context("reading the proof")?;
        let public = serde_json::from_str(public).context("reading the public signals")?;
        Ok(match probe::json_curve(&proof) {
            Some(CurveId::Bls12_381) => {
                calldata::groth16_solidity_calldata_bls12_381(&proof, &public)?
            }
            _ => calldata::groth16_solidity_calldata(&proof, &public)?,
        })
    })
}
