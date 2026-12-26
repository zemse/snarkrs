//! The commands, one module a family (`powersoftau`, `groth16`, `zkey`, `r1cs`, `wtns`,
//! `file`, `gnark`) and `trace`, and the arguments and helpers more than one of them takes.

pub(crate) mod file;
pub(crate) mod gnark;
pub(crate) mod groth16;
pub(crate) mod prove;
pub(crate) mod ptau;
pub(crate) mod r1cs;
pub(crate) mod trace;
pub(crate) mod wtns;
pub(crate) mod zkey;

use crate::{log, progress, CeremonyKind};
use anyhow::Result;
use snarkrs_ceremony::progress::ProgressSink;
use snarkrs_ceremony::snarkjs_log::{self, SnarkjsLog};
use snarkrs_ceremony::{contribute as zkey_mpc, phase1, spill::Spill, ContributeOptions};
use snarkrs_field::CurveId;
use snarkrs_formats::FormatError;
use snarkrs_witness::GenerateOptions;

/// `--name` and `--entropy` as snarkjs reads them: `-n=VALUE`, and a bare `-n` is the
/// string "true", which is what `options.name` holds in that case.
#[derive(clap::Args)]
pub(crate) struct Contributor {
    /// Recorded in the contribution and printed by every later `verify`.
    #[arg(
        short,
        long,
        value_name = "NAME",
        require_equals = true,
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    name: Option<String>,
}

#[derive(clap::Args)]
pub(crate) struct Entropy {
    /// Mixed with 64 bytes from the OS CSPRNG. Prompted for on stdin when absent, as
    /// snarkjs does.
    #[arg(
        short,
        long,
        value_name = "TEXT",
        require_equals = true,
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    entropy: Option<String>,
}

/// cpu or metal, and cuda for `groth16 setup`, `zkey verify r1cs` and `ptau prepare` (on
/// BLS12-381 for every command). Every one must write byte-identical output; that
/// equivalence is what carries the snarkjs one.
/// `auto` is [`crate::auto::step`]'s.
#[derive(clap::Args)]
pub(crate) struct CeremonyBackend {
    /// Where the heavy primitive runs. Every backend writes the same bytes. `auto` takes
    /// the one `snarkrs speed` measured as the faster on this machine at this size, or goes
    /// by fixed rules; -v says which and why.
    #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
    backend: CeremonyKind,
}

/// [`CeremonyBackend`] for the four contributions from your own entropy, whose key is
/// secret: it is applied by a constant-time ladder on every backend.
#[derive(clap::Args)]
pub(crate) struct ContributeBackend {
    /// Where the secret key is applied, by a constant-time ladder: the CPU's, or with metal
    /// the device's own beside it (and with cuda, on BLS12-381). Every backend writes the
    /// same bytes. `auto` takes the one of these `snarkrs speed` measured as the faster on
    /// this machine at this size, or goes by fixed rules; -v says which and why.
    #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
    backend: CeremonyKind,
}

/// `--native`, for the commands that run a witness generator. Ours, not snarkjs'.
#[derive(clap::Args)]
pub(crate) struct Native {
    /// Run the generator when it is an executable and not a wasm module: circom's --c
    /// binary. It runs as you, outside the wasm sandbox, so without this flag such a file
    /// is refused, whatever its name.
    #[arg(long)]
    native: bool,
    #[command(flatten)]
    timeout: WitnessTimeout,
}

impl Native {
    fn options(&self) -> GenerateOptions {
        GenerateOptions {
            allow_native: self.native,
            time_limit: self.timeout.limit(),
        }
    }
}

/// `--witness-timeout`, for the commands that run circuit.wasm. Ours, not snarkjs'.
#[derive(clap::Args)]
pub(crate) struct WitnessTimeout {
    /// Stop the wasm witness calculator once it has run this many seconds, as an error.
    /// A module compiled for a limit checks the clock in every loop and call, which costs
    /// 15 to 20% of the witness's time, so there is none by default. A native binary
    /// cannot be stopped this way and is refused with it.
    #[arg(
        long,
        value_name = "SECS",
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    witness_timeout: Option<u64>,
}

impl WitnessTimeout {
    fn limit(&self) -> Option<std::time::Duration> {
        self.witness_timeout.map(std::time::Duration::from_secs)
    }
}

/// What `powersoftau verify` and `zkey verify` refuse beyond snarkjs. Ours, not snarkjs'.
#[derive(clap::Args)]
pub(crate) struct VerifyStrict {
    /// Refuse a file whose every contribution is a beacon, which verifies with a warning
    /// otherwise, as in snarkjs: its secrets follow from public values, so anyone can
    /// forge a proof against a key made from it. The record kind is covered by no hash,
    /// so this catches a mistake, not someone who relabels a beacon.
    #[arg(long)]
    strict: bool,
    /// The largest beacon exponent recomputed. A beacon that claims more rounds is
    /// refused before any runs, since the exponent is covered by no hash. 2^36 rounds is
    /// about 40 minutes of SHA-256; up to 63 checks everything snarkjs accepts.
    #[arg(
        long,
        value_name = "N",
        default_value_t = phase1::BEACON_VERIFY_EXP_MAX,
        value_parser = clap::value_parser!(u8).range(..=phase1::BEACON_ITERATIONS_MAX as i64)
    )]
    max_beacon_exp: u8,
}

impl VerifyStrict {
    fn ptau(&self, progress: ProgressSink) -> phase1::PtauVerifyOptions {
        phase1::PtauVerifyOptions {
            strict: self.strict,
            max_beacon_exp: self.max_beacon_exp,
            spill: Spill::from_env(),
            log: log::sink(),
            progress,
        }
    }

    fn zkey(&self, progress: ProgressSink) -> zkey_mpc::ZkeyVerifyOptions {
        zkey_mpc::ZkeyVerifyOptions {
            strict: self.strict,
            max_beacon_exp: self.max_beacon_exp,
            spill: Spill::from_env(),
            log: log::sink(),
            progress,
        }
    }
}

/// `contribute` under options that report it on stderr ([`progress::watch`]).
fn watch_contribution<R>(contribute: impl FnOnce(&ContributeOptions) -> R) -> R {
    progress::watch(|sink| contribute(&ContributeOptions::default().with_progress(sink)))
}

/// `getRandomRng` in snarkjs' `misc.js`: no `-e`, or an empty one, and the contributor is
/// asked on stdin until they type something. A closed stdin is an error rather than
/// snarkjs' silent exit, so a script that forgot `-e` fails instead of hanging.
fn entropy_or_prompt(given: Option<String>) -> Result<String> {
    if let Some(e) = given.filter(|e| !e.is_empty()) {
        return Ok(e);
    }
    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    loop {
        print!("Enter a random text. (Entropy): ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            anyhow::bail!("no entropy: stdin closed before a line was read. Pass -e=TEXT");
        }
        let line = line.trim_end_matches(['\r', '\n']);
        if !line.is_empty() {
            return Ok(line.to_string());
        }
    }
}

/// The lines a `snarkrs_ceremony` command hands snarkjs' logger, printed as ours.
struct CliLog;

impl SnarkjsLog for CliLog {
    fn log(&mut self, level: snarkjs_log::Level, msg: &str) -> std::io::Result<()> {
        match level {
            snarkjs_log::Level::Debug => log::debug(msg),
            snarkjs_log::Level::Info => log::info(msg),
            snarkjs_log::Level::Warn => log::warn(msg),
            snarkjs_log::Level::Error => log::error(msg),
        }
        Ok(())
    }
}

/// The curve a ceremony input's header names. A file whose curve cannot be read is left to
/// the BN254 command, whose own open says what is wrong with it.
fn curve_or_bn254(curve: Result<CurveId, FormatError>) -> CurveId {
    curve.unwrap_or(CurveId::Bn254)
}
