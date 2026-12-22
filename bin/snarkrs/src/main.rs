//! `snarkrs` - a drop-in for the snarkjs 0.7.6 command line, Groth16 on BN254 and
//! BLS12-381.
//!
//!   snarkrs powersoftau new bn128 <power> [powersoftau_0000.ptau]         (ptn)
//!   snarkrs powersoftau contribute <in.ptau> <out.ptau> [-e=TEXT] [-n=NAME] (ptc)
//!   snarkrs powersoftau beacon <in.ptau> <out.ptau> <hashHex> <iterExp>    (ptb)
//!   snarkrs powersoftau prepare phase2 <in.ptau> <out.ptau>                (pt2)
//!   snarkrs powersoftau verify <in.ptau> [--strict] [--max-beacon-exp N]   (ptv)
//!   snarkrs powersoftau truncate <in.ptau> [--power P]...                  (ptt)
//!   snarkrs powersoftau export challenge <in.ptau> [challenge]            (ptec)
//!   snarkrs powersoftau challenge contribute bn128 <challenge> [response] [-e=TEXT]
//!                                                                          (ptcc)
//!   snarkrs powersoftau import response <old.ptau> <response> <new.ptau> [-n=NAME]
//!                                                  [-nopoints]             (ptir)
//!   snarkrs groth16 setup [circuit.r1cs] [powersoftau.ptau] [circuit_0000.zkey] [--strict]
//!                                                                          (g16s)
//!   snarkrs groth16 prove [circuit_final.zkey] [witness.wtns] [proof.json] [public.json]
//!                                                                          (g16p)
//!   snarkrs groth16 fullprove [input.json] [circuit.wasm] [circuit_final.zkey] [proof.json]
//!                                                  [public.json] [--native]
//!                                                  [--witness-timeout SECS] (g16f)
//!   snarkrs groth16 verify [verification_key.json] [public.json] [proof.json] [--strict]
//!                                                                          (g16v)
//!   snarkrs wtns calculate [circuit.wasm] [input.json] [witness.wtns] [--native]
//!                                                  [--witness-timeout SECS] (wc)
//!   snarkrs wtns debug [circuit.wasm] [input.json] [witness.wtns] [circuit.sym] [-g] [-s] [-t]
//!                                                                          (wd)
//!   snarkrs zkey contribute <in.zkey> <out.zkey> [-e=TEXT] [-n=NAME]       (zkc)
//!   snarkrs zkey beacon <in.zkey> <out.zkey> <hashHex> <iterExp>           (zkb)
//!   snarkrs zkey verify r1cs [circuit.r1cs] [powersoftau.ptau] [circuit_final.zkey] (zkv)
//!   snarkrs zkey verify init [circuit_0000.zkey] [powersoftau.ptau] [circuit_final.zkey]
//!                                                                          (zkvi)
//!                  both forms: [--check exact|random] [--strict] [--max-beacon-exp N]
//!   snarkrs zkey export verificationkey [circuit_final.zkey] [circuit_vk.json]    (zkev)
//!   snarkrs zkey export solidityverifier [circuit_final.zkey] [verifier.sol]     (zkesv)
//!                  both: [--allow-unblinded] [--strict]
//!   snarkrs zkey export bellman <in.zkey> [circuit.mpcparams]              (zkeb)
//!   snarkrs zkey bellman contribute bn128 <in.mpcparams> <out.mpcparams> [-e=TEXT] (zkbc)
//!   snarkrs zkey import bellman <old.zkey> <in.mpcparams> <new.zkey> [-n=NAME]    (zkib)
//!   snarkrs file info <file>                                               (fi)
//!
//!   snarkrs bench  --artifacts DIR [--variant NAME]... [--reps 15] [--backend auto|cpu|...]
//!                  [--mode cold-inprocess|cold-process|warm|both] [--csv out.csv]
//!                  [--threads N]
//!   snarkrs trace  --zkey c.zkey --witness c.wtns [--backend cpu|wgpu|...] [--out t.txt]
//!   snarkrs fft-bench --power N [--variants NAME,...] [--block-size N,...]  (cuda only)
//!
//! The snarkjs commands take snarkjs' words, aliases, positionals, defaults and options;
//! `cli.rs` turns that line into one clap parses, and has the table. Our own options sit on
//! top as `--` flags: `groth16 prove` and `fullprove` take `--backend auto|cpu|wgpu|metal|cuda`,
//! `--stage-timings`, `--self-verify true|false`, `--vkey vkey.json`, `--fallback`,
//! `--constant-work` and `--threads N`, the ceremony commands take `--backend cpu|metal`
//! (and `cuda` for `groth16 setup`, `zkey verify r1cs` and `ptau prepare`, and on BLS12-381
//! for every ceremony command), `wtns calculate` and `fullprove` take `--native`, without
//! which an executable generator that is not wasm is refused, and with `wtns debug`
//! `--witness-timeout SECS`, which stops the wasm calculator after that long (none by
//! default),
//! `zkey verify` takes `--check exact|random` (or `--check-exact`, `--check-random`),
//! `powersoftau verify` and `zkey verify` take `--strict`, which refuses a file of beacons
//! alone where snarkjs takes it and we warn, and `--max-beacon-exp N`, the largest beacon
//! recomputed (36 by default, up to snarkjs' 63), `groth16 verify --strict` refuses a field
//! string with leading zeros in public.json or proof.json, which snarkjs reads and we warn
//! on, `groth16 setup --strict` refuses a circuit with custom gates, which snarkjs sets up
//! and we warn on, and
//! `zkey export verificationkey` and `solidityverifier` take `--allow-unblinded`: without
//! it they refuse a key with no phase-2 contribution, which snarkjs exports. They warn on
//! a key whose phase 2 records no contribution or beacons alone, and `--strict` refuses it.
//!
//! The curve is the files', as in snarkjs: the zkey's header for `groth16 prove` and
//! `fullprove`, the vkey's `curve` for `groth16 verify`, the wasm's prime for `wtns
//! calculate`. Every command runs on BN254. On BLS12-381, `groth16 prove`, `fullprove`,
//! `verify`, `wtns calculate`, `debug` and `export json`, `zkey export verificationkey`,
//! `json`, `file info`, `trace` and `bench` run, proving on the CPU, Metal, CUDA and wgpu
//! (`curve.rs`); `zkey export solidityverifier` and `soliditycalldata` write and call
//! snarkrs' own contract on the EIP-2537 precompiles, where snarkjs' is BN254's; the r1cs
//! commands and `wtns check` run; and the ceremony commands run on the CPU, Metal and CUDA.
//!
//! Exit codes are snarkjs': 0 for success, 1 for a failure or a proof or file that does not
//! verify, 99 for a line that names no command or gives it the wrong parameters. Results
//! such as `OK!` go to stdout bare, and warnings and errors to stderr (`log.rs`).
//!
//! `groth16 prove` writes snarkjs' `proof.json` and `public.json` verbatim, so the output is
//! checkable by `snarkjs groth16 verify` and by rapidsnark's verifier, not only by ours.
//! Cold and warm are `bench`'s whole reason to exist: see `bench.rs` for what each one
//! puts inside the timed region and why reporting only one of them misleads.
//!
//! The ceremony commands are the same trade in the other direction: they write files
//! snarkjs itself has to accept, so their formats are not ours to choose. `snarkrs-ceremony`
//! carries the byte-level reasoning and the snarkjs line numbers; this file only parses
//! arguments and prints what came back.
//!
//! Their `--backend` is not `prove`'s. `prove` selects a whole `snarkrs_groth16::Backend`; a
//! ceremony command selects one primitive, and the ones that have the flag are the ones
//! with a primitive worth moving. The bar every one of them is held to is that
//! `--backend cpu`, `--backend metal` and, where it is accepted, `--backend cuda` write
//! **byte-identical** files, which is what carries the snarkjs equivalence the CPU path
//! already has.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::builder::styling::{AnsiColor, Effects, Style, Styles};
use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use snarkrs_ceremony::snarkjs_log::{self, SnarkjsLog};
use snarkrs_ceremony::{
    bellman, challenge, contribute as zkey_mpc, phase1, prepare, ptau as ptau_file, ptau_export,
    r1cs::R1csOf, r1cs_export, setup, solidity, spill::Spill, sym::Syms, vkey, wtns_check,
    BlsCeremony, CeremonyCurve, CeremonyError, ContributionKind,
};
use snarkrs_cli::curve::CliCurve;
use snarkrs_cli::{
    bench, bls_fft_backend, bls_key_backend, bls_msm_backend,
    cli::{self, Parsed},
    fft_backend, json, key_backend, log, msm_backend, publish, BackendKind, CeremonyKind,
    ProveBackend,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::{
    calldata, export_json, probe, wtns::WitnessOf, ProvingKeyOf, Strictness, VerifyingKeyOf,
    ZkeyError,
};
use snarkrs_groth16::{
    prove::{prove, prove_trace, prove_unchecked},
    verify::{verify, VerifyError},
    PreparedCircuit, ProveError, StageTimings,
};
#[cfg(feature = "witness-wasm")]
use snarkrs_witness::Input;
use snarkrs_witness::{native, WitnessError};

/// snarkjs' exit code for a line it could not use.
const BAD_USAGE: u8 = 99;

/// The zkey size below which `groth16 prove` keeps malloc's large cache rather than
/// re-exec without it. js_1x1_d8's 2.4 MB key peaks at the same max RSS either way, and
/// at 1 MB more footprint on the CPU and 4 MB more on Metal.
const SMALL_KEY_BYTES: u64 = 4 << 20;

/// cargo's colours: green headings, cyan commands, options and values. anstream drops them
/// when the stream is not a terminal or `NO_COLOR` is set.
const STYLES: Styles = Styles::styled()
    .header(AnsiColor::Green.on_default().effects(Effects::BOLD))
    .usage(AnsiColor::Green.on_default().effects(Effects::BOLD))
    .literal(AnsiColor::Cyan.on_default().effects(Effects::BOLD))
    .placeholder(AnsiColor::Cyan.on_default())
    .error(AnsiColor::Red.on_default().effects(Effects::BOLD))
    .valid(AnsiColor::Cyan.on_default().effects(Effects::BOLD))
    .invalid(AnsiColor::Yellow.on_default().effects(Effects::BOLD))
    .context(Style::new().effects(Effects::DIMMED))
    .context_value(AnsiColor::Cyan.on_default());

#[derive(Parser)]
#[command(
    name = "snarkrs",
    version,
    about = "A drop-in for the snarkjs 0.7.6 command line: Groth16 on BN254 and BLS12-381",
    disable_help_subcommand = true,
    styles = STYLES
)]
struct Cli {
    /// Print debug-level log lines.
    #[arg(short, long, global = true, display_order = 100)]
    verbose: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Powers of tau: the circuit-independent phase 1 ceremony.
    Powersoftau {
        #[command(subcommand)]
        cmd: PtauCmd,
    },
    /// Groth16 setup, prove and verify.
    Groth16 {
        #[command(subcommand)]
        cmd: Groth16Cmd,
    },
    /// Proving keys: the circuit-specific phase 2 ceremony.
    Zkey {
        #[command(subcommand)]
        cmd: ZkeyCmd,
    },
    /// Circuits: what a .r1cs holds, for a person to read.
    R1cs {
        #[command(subcommand)]
        cmd: R1csCmd,
    },
    /// Witnesses: compute, debug, check and export them.
    Wtns {
        #[command(subcommand)]
        cmd: WtnsCmd,
    },
    /// Describe any iden3 binary file: .ptau, .zkey, .r1cs or .wtns.
    File {
        #[command(subcommand)]
        cmd: FileCmd,
    },
    /// Benchmark proving, cold and warm, verifying every proof.
    Bench(bench::Args),
    /// Print a deterministic execution trace, to diff two machines.
    ///
    /// Debugging only. It pins stage 10's blinders, so it emits no proof.json: see
    /// `snarkrs_groth16::trace`. With the blinders public the output is a function of the
    /// witness alone and confirms any guess of it: trace test witnesses only, and never
    /// share a trace of a real one.
    Trace {
        /// The proving key.
        #[arg(long, value_name = "FILE")]
        zkey: PathBuf,
        /// The witness to prove.
        #[arg(long, value_name = "FILE")]
        witness: PathBuf,
        /// The backend whose stages to trace.
        #[arg(long, value_enum, default_value_t = BackendKind::Cpu)]
        backend: BackendKind,
        /// Write the trace here instead of to stdout, so two of them can be diffed.
        #[arg(long, value_name = "FILE")]
        out: Option<PathBuf>,
    },
    /// Sweep the CUDA FFT kernel variants.
    ///
    /// One NVRTC compile carries every candidate, and the fixed context and compile cost
    /// is paid once for the whole table.
    #[cfg(feature = "cuda")]
    FftBench(snarkrs_cli::fftbench::Args),
}

/// `--name` and `--entropy` as snarkjs reads them: `-n=VALUE`, and a bare `-n` is the
/// string "true", which is what `options.name` holds in that case.
#[derive(clap::Args)]
struct Contributor {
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
struct Entropy {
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
/// `auto` is Metal on BLS12-381 where it is built and opens, then CUDA for the group FFT and
/// the key scaling, the CPU otherwise and on BN254.
#[derive(clap::Args)]
struct CeremonyBackend {
    /// Where the heavy primitive runs. Every backend writes the same bytes.
    #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
    backend: CeremonyKind,
}

/// [`CeremonyBackend`] for the four contributions from your own entropy, whose key is
/// secret: it is applied by a constant-time ladder on every backend.
#[derive(clap::Args)]
struct ContributeBackend {
    /// Where the secret key is applied, by a constant-time ladder: the CPU's, or with metal
    /// the device's own beside it (and with cuda, on BLS12-381). Every backend writes the
    /// same bytes.
    #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
    backend: CeremonyKind,
}

#[derive(Subcommand)]
enum PtauCmd {
    /// Start a ceremony: a fresh accumulator at 2^POWER.
    ///
    /// Fully determined by the power: no randomness and no timestamps, so two runs produce
    /// identical bytes.
    New {
        /// bn128 (also bn254, alt_bn128) or bls12381.
        curve: String,
        /// log2 of the largest circuit the ceremony serves, 1 to 28.
        power: String,
        /// Defaults to powersOfTau<POWER>_0000.ptau.
        out: Option<PathBuf>,
    },
    /// Add a contribution from your own entropy.
    ///
    /// Non-deterministic by design: the entropy string is mixed with 64 bytes from the OS
    /// CSPRNG, so the same string twice gives two different keys.
    Contribute {
        /// The ptau to contribute to.
        ptau: PathBuf,
        /// Where the ptau with the new contribution goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
    /// Add the final contribution from a public beacon, the one anyone can reproduce.
    Beacon {
        /// The ptau to contribute to.
        ptau: PathBuf,
        /// Where the ptau with the beacon goes.
        out: PathBuf,
        /// Hex, even length, at most 255 bytes.
        beacon_hash: String,
        /// SHA-256 is iterated 2^N times over the beacon hash. 10 to 63.
        num_iterations_exp: String,
        #[command(flatten)]
        contributor: Contributor,
        #[command(flatten)]
        backend: CeremonyBackend,
    },
    /// Prepare a ptau for phase 2.
    Prepare {
        #[command(subcommand)]
        cmd: PrepareCmd,
    },
    /// Convert a ptau prepared by a snarkjs older than 0.3.
    ///
    /// Copies the file and recomputes its last Lagrange block.
    Convert {
        /// The old ptau.
        ptau: PathBuf,
        /// Where the converted ptau goes.
        out: PathBuf,
        /// cpu, metal or cuda, as `prepare phase2`.
        #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
        backend: CeremonyKind,
    },
    /// Check the contribution chain and recompute the challenge hashes.
    ///
    /// A prepared block's check scalars that would not fit in free RAM go through a
    /// scratch file beside the ptau instead, with the same verdict:
    /// G16_CEREMONY_MEM=auto|off|<MiB> sets the limit, G16_CEREMONY_SPILL_DIR the directory.
    Verify {
        /// The ptau to check.
        ptau: PathBuf,
        #[command(flatten)]
        strict: VerifyStrict,
    },
    /// Write a prepared ptau at every smaller power.
    ///
    /// `pot.ptau` gives `pot_01.ptau` up to one below its own power, beside it.
    Truncate {
        /// Kept as given: the output names are cut from this text, as snarkjs cuts them.
        ptau: String,
        /// Write only these powers, not all of them. Repeatable or comma-separated. Every
        /// power of a power-28 file is about 300 GB. Ours, not snarkjs'.
        #[arg(long = "power", value_name = "P", value_delimiter = ',')]
        powers: Vec<u32>,
    },
    /// Export the challenge for the next contribution, or the whole file as JSON.
    Export {
        #[command(subcommand)]
        cmd: PtauExportCmd,
    },
    /// Contribute to a challenge file, without the ptau.
    Challenge {
        #[command(subcommand)]
        cmd: PtauChallengeCmd,
    },
    /// Import a response made from a challenge.
    Import {
        #[command(subcommand)]
        cmd: PtauImportCmd,
    },
}

#[derive(Subcommand)]
enum PtauExportCmd {
    /// Write the challenge for the next contribution.
    ///
    /// The last response hash and the points, uncompressed. Deterministic, byte for byte
    /// snarkjs'.
    Challenge {
        /// The ptau to export from.
        ptau: PathBuf,
        /// Where the challenge goes.
        #[arg(default_value = "challenge")]
        out: PathBuf,
    },
    /// Write every section as snarkjs' JSON.
    ///
    /// The points as decimal coordinates, and the contributions with their hashes.
    Json {
        /// The ptau to export.
        ptau: PathBuf,
        /// Where the JSON goes.
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum PtauChallengeCmd {
    /// Contribute to a challenge file, writing a response to import.
    Contribute {
        /// bn128 (also bn254, alt_bn128) or bls12381.
        curve: String,
        /// The challenge, from `powersoftau export challenge`.
        challenge: String,
        /// Defaults to the challenge name with its extension changed to `.response`.
        response: Option<PathBuf>,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
}

#[derive(Subcommand)]
enum PtauImportCmd {
    /// Import a response as a new contribution to the ptau its challenge came from.
    Response {
        /// The ptau the challenge was exported from.
        ptau: PathBuf,
        /// The response to import.
        response: PathBuf,
        /// Where the ptau with the new contribution goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
        /// Write only the header and the contribution chain. A later import onto the file
        /// works; nothing else that needs the points does.
        #[arg(long)]
        nopoints: bool,
        /// Accepted and ignored, as in snarkjs 0.7.6, whose check is a TODO.
        #[arg(long)]
        nocheck: bool,
    },
}

#[derive(Subcommand)]
enum PrepareCmd {
    /// Precompute the Lagrange sections phase 2 needs.
    ///
    /// The expensive one: every butterfly of its inverse FFT is a full point scalar
    /// multiplication. A block that would not fit in free RAM is transformed through a
    /// scratch file beside the output instead, with the same bytes out:
    /// G16_CEREMONY_MEM=auto|off|<MiB> sets the limit, G16_CEREMONY_SPILL_DIR the directory.
    Phase2 {
        /// The ptau to prepare.
        ptau: PathBuf,
        /// Where the prepared ptau goes.
        out: PathBuf,
        /// cpu, metal or cuda, or auto (on BLS12-381 Metal where it opens, then CUDA). All
        /// must write byte-identical output; that equivalence is what carries the snarkjs one.
        #[arg(long, value_enum, default_value_t = CeremonyKind::Cpu)]
        backend: CeremonyKind,
    },
}

/// `groth16 prove`'s options of ours, which `fullprove` takes too.
#[derive(clap::Args)]
struct ProveOpts {
    /// Where to prove. `auto` proves on the CPU when the circuit is too small to repay a
    /// CUDA device and on CUDA otherwise (CUDA builds only; elsewhere it is the CPU). A
    /// BLS12-381 key proves on every backend, and its `auto` takes Metal from a 2^15
    /// domain where it is built, then CUDA past about 3,500 CPU points a thread.
    #[arg(long, value_enum, default_value_t = ProveBackend::Cpu)]
    backend: ProveBackend,
    /// Print the per-stage split of the proving time.
    #[arg(long)]
    stage_timings: bool,
    /// Verify the proof before writing it, and fail rather than emit one that does not
    /// verify. On by default; the cost is under 3% of a proof. Off, a key from someone
    /// else can read the witness out of a proof that fails it, so keep it on for any key
    /// `zkey verify` has not checked.
    #[arg(long, value_name = "BOOL", default_value_t = true, action = clap::ArgAction::Set)]
    self_verify: bool,
    /// The circuit's verification_key.json, from a source independent of the zkey.
    /// Checked against the zkey's public-input count before proving, and the proof is
    /// verified against it before anything is written.
    #[arg(long, value_name = "FILE")]
    vkey: Option<PathBuf>,
    /// When a GPU proof fails its self-verify or the device faults, prove once more on
    /// the same backend and then on the CPU, reporting each failure. A logic bug fails
    /// the same way every time; a transient accelerator fault does not. A GPU with too
    /// little free memory for the proof goes to the CPU at once. No effect with
    /// --self-verify false or --backend cpu.
    #[arg(long, value_name = "BOOL", default_value_t = true, action = clap::ArgAction::Set)]
    fallback: bool,
    /// Fix scalar-dependent MSM sizing and disable zero/one fast paths. cpu, metal,
    /// wgpu and cuda backends on BN254 and BLS12-381. Slower by a circuit-dependent
    /// amount; this is not a constant-time guarantee.
    #[arg(long)]
    constant_work: bool,
    /// Size of the rayon pool to prove on. Default: RAYON_NUM_THREADS, else the
    /// machine's logical cores.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,
    /// Check every query point of the zkey in the prime-order subgroup as it loads, not
    /// only on the curve. Without it a bad point is still caught, as a proof the self-verify
    /// refuses. About 70 us a point over the pool: on js_16x16_d32 it adds about 5 s to a
    /// BLS12-381 proof, whose G1 and G2 points are otherwise only checked on the curve,
    /// and about 3 s to a BN254 one, whose G2 points are.
    #[arg(long)]
    subgroup_check: bool,
}

/// `--native`, for the commands that run a witness generator. Ours, not snarkjs'.
#[derive(clap::Args)]
struct Native {
    /// Run the generator when it is an executable and not a wasm module: circom's --c
    /// binary. It runs as you, outside the wasm sandbox, so without this flag such a file
    /// is refused, whatever its name.
    #[arg(long)]
    native: bool,
    #[command(flatten)]
    timeout: WitnessTimeout,
}

/// `--witness-timeout`, for the commands that run circuit.wasm. Ours, not snarkjs'.
#[derive(clap::Args)]
struct WitnessTimeout {
    /// Stop the wasm witness calculator once it has run this many seconds, as an error.
    /// A module compiled for a limit checks the clock in every loop and call, which costs
    /// 15 to 20% of the witness's time, so there is none by default. A native binary
    /// cannot be stopped this way and is refused with it.
    #[arg(
        long,
        alias = "witness_timeout",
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

#[derive(Subcommand)]
enum Groth16Cmd {
    /// Phase 2 setup: circuit + prepared powers of tau -> an initial zkey.
    ///
    /// The key this writes has delta = 1 and is not safe to prove with. It is the input to
    /// `zkey contribute`, which is what gives it a delta nobody knows.
    ///
    /// Term lists that would not fit in free RAM go through a scratch file beside the zkey
    /// instead, with the same bytes out: G16_CEREMONY_MEM=auto|off|<MiB> sets the limit,
    /// G16_CEREMONY_SPILL_DIR the directory.
    Setup {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// A ptau prepared for phase 2, of at least the circuit's power.
        #[arg(default_value = "powersoftau.ptau")]
        ptau: PathBuf,
        /// Where the initial zkey goes.
        #[arg(default_value = "circuit_0000.zkey")]
        out: PathBuf,
        #[command(flatten)]
        backend: CeremonyBackend,
        /// Refuse a circuit with circom's custom gates (r1cs sections 4 and 5), which is
        /// set up with a warning otherwise, as snarkjs sets it up: a Groth16 key cannot hold
        /// them, so every relation they hold is left unconstrained.
        #[arg(long)]
        strict: bool,
        /// Skip checking that every ptau point the key is built from is on the curve and
        /// in the order-r subgroup, for a ptau a run without this flag has already
        /// accepted. The check stops a malformed or malicious ptau from making a key whose
        /// proofs can be unsound, and it reads every point a second time: anon-aadhaar's
        /// (2^21) CPU setup on an M2 Max is 2.3 s checked and 1.2 s trusted, and the saving
        /// grows with the circuit, so trusting a ptau you have checked makes every later run
        /// on it faster. A bad ptau trusted this way gives a bad key and no error.
        #[arg(long)]
        trust_ptau: bool,
    },
    /// Prove a witness: zkey + witness -> proof.json and public.json.
    Prove {
        /// The proving key.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// The witness, from `wtns calculate`.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        /// Where the proof goes.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
        /// Where the public signals go.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        #[command(flatten)]
        opts: ProveOpts,
        /// snarkjs' `-protocol`, which its groth16 prove accepts and never reads.
        #[arg(long, hide = true, require_equals = true, num_args = 0..=1)]
        protocol: Option<String>,
    },
    /// Compute the witness and prove it: input.json -> proof.json and public.json.
    ///
    /// The generator is circom's circuit.wasm or, with --native, the native binary
    /// `circom --c` builds, told apart by content. With the wasm the witness never touches
    /// the disk.
    Fullprove {
        /// The circuit's input signals.
        #[arg(default_value = "input.json")]
        input: PathBuf,
        /// The witness generator: circom's wasm or native binary.
        // snarkjs' usage line says circuit_final.wasm; the code it runs defaults to
        // circuit.wasm, and so does this.
        #[arg(default_value = "circuit.wasm")]
        wasm: PathBuf,
        /// The proving key.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the proof goes.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
        /// Where the public signals go.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        #[command(flatten)]
        opts: ProveOpts,
        #[command(flatten)]
        native: Native,
    },
    /// Verify a proof against snarkjs' verification_key.json.
    Verify {
        /// The verification key, from `zkey export verificationkey`.
        #[arg(default_value = "verification_key.json")]
        vkey: PathBuf,
        /// The public signals.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        /// The proof.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
        /// Refuse a field string in public.json or proof.json that snarkjs reads but never
        /// writes, a leading zero, which is taken with a warning otherwise.
        #[arg(long)]
        strict: bool,
    },
}

#[derive(Subcommand)]
enum ZkeyCmd {
    /// Add a contribution from your own entropy.
    ///
    /// Sections 3 to 7 are copied verbatim, so this costs two MSM-free rescalings and
    /// nothing else.
    Contribute {
        /// The zkey to contribute to.
        zkey: PathBuf,
        /// Where the zkey with the new contribution goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
    /// Add the final contribution from a public beacon.
    Beacon {
        /// The zkey to contribute to.
        zkey: PathBuf,
        /// Where the zkey with the beacon goes.
        out: PathBuf,
        /// Hex, even length, at most 255 bytes.
        beacon_hash: String,
        /// SHA-256 is iterated 2^N times over the beacon hash. 10 to 63.
        num_iterations_exp: String,
        #[command(flatten)]
        contributor: Contributor,
        #[command(flatten)]
        backend: CeremonyBackend,
    },
    /// Check a zkey's contribution chain.
    ///
    /// Checks the chain and that the final key is a consistent rescaling of the initial
    /// one.
    Verify {
        #[command(subcommand)]
        cmd: ZkeyVerifyCmd,
    },
    /// Export the verification key, a Solidity verifier, JSON or a bellman file.
    Export {
        #[command(subcommand)]
        cmd: ZkeyExportCmd,
    },
    /// Contribute to a bellman MPCParameters file.
    Bellman {
        #[command(subcommand)]
        cmd: ZkeyBellmanCmd,
    },
    /// Import the contributions a bellman MPCParameters file adds.
    Import {
        #[command(subcommand)]
        cmd: ZkeyImportCmd,
    },
}

#[derive(Subcommand)]
enum ZkeyBellmanCmd {
    /// Contribute to a bellman MPCParameters file, as Zcash's phase2 tool does.
    ///
    /// The result goes back into the zkey with `zkey import bellman`.
    Contribute {
        /// bn128 (also bn254, alt_bn128) or bls12381.
        curve: String,
        /// The MPCParameters file, from `zkey export bellman`.
        input: PathBuf,
        /// Where the response goes.
        output: PathBuf,
        #[command(flatten)]
        entropy: Entropy,
        #[command(flatten)]
        backend: ContributeBackend,
    },
}

#[derive(Subcommand)]
enum ZkeyImportCmd {
    /// Import a bellman response onto the zkey it was exported from.
    ///
    /// Takes the contributions the MPCParameters file adds. Deterministic, byte for byte
    /// snarkjs'.
    Bellman {
        /// The zkey the MPCParameters file was exported from.
        zkey: PathBuf,
        /// The MPCParameters file with the new contributions.
        mpcparams: PathBuf,
        /// Where the zkey with them goes.
        out: PathBuf,
        #[command(flatten)]
        contributor: Contributor,
    },
}

#[derive(Subcommand)]
enum ZkeyVerifyCmd {
    /// Check a zkey against the circuit and ptau it was set up from.
    ///
    /// Re-runs the whole setup to produce the initial key, then checks the chain from it.
    /// The only form that checks the key against the circuit, and it costs a full setup.
    ///
    /// `--backend` runs that setup's MSMs; the checks themselves always run on the CPU.
    ///
    /// The setup's term lists and the H check's scalars that would not fit in free RAM go
    /// through a scratch file beside the zkey instead, with the same verdict:
    /// G16_CEREMONY_MEM=auto|off|<MiB> sets the limit, G16_CEREMONY_SPILL_DIR the directory.
    R1cs {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// The ptau the setup used.
        #[arg(default_value = "powersoftau.ptau")]
        ptau: PathBuf,
        /// The zkey to check.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        #[command(flatten)]
        backend: CeremonyBackend,
        #[command(flatten)]
        check: VerifyCheck,
        #[command(flatten)]
        strict: VerifyStrict,
        /// Skip checking that every ptau point the key is built from is on the curve and
        /// in the order-r subgroup, for a ptau a run without this flag has already
        /// accepted. The check stops a malformed or malicious ptau from making a key whose
        /// proofs can be unsound, and it reads every point a second time: about 1.1 s of
        /// anon-aadhaar's (2^21) recompute on an M2 Max, more on larger circuits, so trusting
        /// a ptau you have checked makes every later verify on it faster. A bad ptau
        /// trusted this way can let a bad key pass.
        #[arg(long)]
        trust_ptau: bool,
    },
    /// Check a zkey's chain from a given initial key.
    ///
    /// Nothing ties that key to any circuit.
    ///
    /// The H check's scalars that would not fit in free RAM go through a scratch file
    /// beside the zkey instead, with the same verdict: G16_CEREMONY_MEM=auto|off|<MiB> sets
    /// the limit, G16_CEREMONY_SPILL_DIR the directory.
    Init {
        /// The initial zkey, from `groth16 setup`.
        #[arg(default_value = "circuit_0000.zkey")]
        init: PathBuf,
        /// The ptau the setup used.
        #[arg(default_value = "powersoftau.ptau")]
        ptau: PathBuf,
        /// The zkey to check.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        #[command(flatten)]
        check: VerifyCheck,
        #[command(flatten)]
        strict: VerifyStrict,
    },
}

impl ZkeyVerifyCmd {
    fn check(&self) -> &VerifyCheck {
        match self {
            ZkeyVerifyCmd::R1cs { check, .. } | ZkeyVerifyCmd::Init { check, .. } => check,
        }
    }

    fn strict(&self) -> &VerifyStrict {
        match self {
            ZkeyVerifyCmd::R1cs { strict, .. } | ZkeyVerifyCmd::Init { strict, .. } => strict,
        }
    }
}

/// What `powersoftau verify` and `zkey verify` refuse beyond snarkjs. Ours, not snarkjs'.
#[derive(clap::Args)]
struct VerifyStrict {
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
        alias = "max_beacon_exp",
        value_name = "N",
        default_value_t = phase1::BEACON_VERIFY_EXP_MAX,
        value_parser = clap::value_parser!(u8).range(..=phase1::BEACON_ITERATIONS_MAX as i64)
    )]
    max_beacon_exp: u8,
}

impl VerifyStrict {
    fn ptau(&self) -> phase1::PtauVerifyOptions {
        phase1::PtauVerifyOptions {
            strict: self.strict,
            max_beacon_exp: self.max_beacon_exp,
        }
    }

    fn zkey(&self) -> zkey_mpc::ZkeyVerifyOptions {
        zkey_mpc::ZkeyVerifyOptions {
            strict: self.strict,
            max_beacon_exp: self.max_beacon_exp,
            trust_ptau: false,
        }
    }
}

/// What the verifier exports refuse beyond snarkjs. Ours, not snarkjs'.
#[derive(clap::Args)]
struct ExportStrict {
    /// Refuse a key whose phase 2 records no contribution, or beacons alone, which is
    /// exported with a warning otherwise, as snarkjs exports it: nothing in it shows that
    /// anyone kept delta secret. The record kind is covered by no hash, so this catches a
    /// mistake, not someone who relabels a beacon.
    #[arg(long)]
    strict: bool,
}

/// How `zkey verify` checks the A, B1 and B2 sections. Ours, not snarkjs'.
#[derive(clap::Args)]
struct VerifyCheck {
    /// exact, the default, compares every A, B1 and B2 point byte for byte, which in the
    /// r1cs form means composing each one. random holds one random linear combination of
    /// each section against the same combination of what it should hold, after decoding
    /// and checking every point: about twice as fast on a large circuit, and wrong with
    /// probability under 2^-126.
    #[arg(long, value_enum, value_name = "METHOD")]
    check: Vec<CheckKind>,
    /// Same as --check exact.
    #[arg(long, action = clap::ArgAction::Count)]
    check_exact: u8,
    /// Same as --check random.
    #[arg(long, action = clap::ArgAction::Count)]
    check_random: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum CheckKind {
    Exact,
    Random,
}

impl VerifyCheck {
    /// The one method every spelling on the line names. Two different ones are a usage
    /// error rather than the last one winning, because a script that says both meant one
    /// of them and this cannot tell which.
    fn method(&self) -> Result<zkey_mpc::Check, clap::Error> {
        let mut named = self
            .check
            .iter()
            .copied()
            .chain((self.check_exact > 0).then_some(CheckKind::Exact))
            .chain((self.check_random > 0).then_some(CheckKind::Random));
        let first = named.next();
        if named.any(|k| Some(k) != first) {
            return Err(Cli::command().error(
                clap::error::ErrorKind::ArgumentConflict,
                "--check exact and --check random contradict each other",
            ));
        }
        Ok(match first {
            None | Some(CheckKind::Exact) => zkey_mpc::Check::Exact,
            Some(CheckKind::Random) => zkey_mpc::Check::Random,
        })
    }
}

impl Cli {
    /// What clap cannot check on its own, as a clap error, so it exits 99 like the rest.
    fn validate(&self) -> Result<(), clap::Error> {
        match &self.cmd {
            Cmd::Zkey {
                cmd: ZkeyCmd::Verify { cmd },
            } => cmd.check().method().map(drop),
            _ => Ok(()),
        }
    }
}

#[derive(Subcommand)]
enum ZkeyExportCmd {
    /// Write snarkjs' verification_key.json.
    ///
    /// The four verifier points, the precomputed pairing, and IC.
    Verificationkey {
        /// The zkey to export from.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the verification key goes.
        // snarkjs' usage line says verification_key.json; the code it runs writes
        // circuit_vk.json, and so does this.
        #[arg(default_value = "circuit_vk.json")]
        out: PathBuf,
        /// Export a key with no phase-2 contribution (gamma_2 equal to delta_2), which is
        /// refused otherwise because anyone can forge a proof its verifier accepts. snarkjs
        /// exports it without asking. For development keys only.
        #[arg(long)]
        allow_unblinded: bool,
        #[command(flatten)]
        strict: ExportStrict,
    },
    /// Write a Solidity verifier with snarkjs' interface.
    ///
    /// snarkjs' soliditycalldata calls it unchanged. The contract is our own MIT one, not
    /// snarkjs' GPL-3.0 template. A BLS12-381 key gets a contract on the EIP-2537
    /// precompiles, with two words per coordinate, which our soliditycalldata calls.
    Solidityverifier {
        /// The zkey to export from.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the contract goes.
        #[arg(default_value = "verifier.sol")]
        out: PathBuf,
        /// Export a key with no phase-2 contribution (gamma_2 equal to delta_2), which is
        /// refused otherwise because anyone can forge a proof its verifier accepts. snarkjs
        /// exports it without asking. For development keys only.
        #[arg(long)]
        allow_unblinded: bool,
        #[command(flatten)]
        strict: ExportStrict,
    },
    /// Write the zkey as a bellman MPCParameters file for Zcash's phase2 tool.
    ///
    /// Deterministic, byte for byte snarkjs'.
    Bellman {
        /// The zkey to export.
        zkey: PathBuf,
        /// Where the MPCParameters file goes.
        #[arg(default_value = "circuit.mpcparams")]
        out: PathBuf,
    },
    /// Write the whole key as snarkjs' JSON, byte for byte.
    ///
    /// Streams: a 2^20 key is about 400 MB of text.
    Json {
        /// The zkey to export.
        #[arg(default_value = "circuit_final.zkey")]
        zkey: PathBuf,
        /// Where the JSON goes.
        #[arg(default_value = "circuit_final.zkey.json")]
        out: PathBuf,
    },
    /// Print the arguments of a Solidity `verifyProof` call for a proof, as one line.
    ///
    /// snarkjs' bytes on BN254; on a BLS12-381 proof, the words our EIP-2537 contract takes.
    Soliditycalldata {
        /// The public signals.
        #[arg(default_value = "public.json")]
        public: PathBuf,
        /// The proof.
        #[arg(default_value = "proof.json")]
        proof: PathBuf,
    },
}

#[derive(Subcommand)]
enum R1csCmd {
    /// Print the curve and the counts of wires, constraints, inputs, labels and outputs.
    Info {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
    },
    /// Print every constraint as `[ A ] * [ B ] - [ C ] = 0`, with signal names.
    Print {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// Defaults to the r1cs name with its extension changed to `.sym`.
        sym: Option<PathBuf>,
    },
    /// Export the circuit as JSON.
    Export {
        #[command(subcommand)]
        cmd: R1csExportCmd,
    },
}

#[derive(Subcommand)]
enum R1csExportCmd {
    /// Write the circuit as snarkjs' JSON, byte for byte.
    Json {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// Defaults to the r1cs name with its extension changed to `.json`.
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum WtnsCmd {
    /// Compute the witness for an input, byte for byte the file snarkjs writes.
    ///
    /// The generator is circom's circuit.wasm or, with --native, the native binary
    /// `circom --c` builds (with its .dat beside it), told apart by content and not by name.
    Calculate {
        /// The witness generator: circom's wasm or native binary.
        #[arg(default_value = "circuit.wasm")]
        wasm: PathBuf,
        /// The circuit's input signals.
        #[arg(default_value = "input.json")]
        input: PathBuf,
        /// Where the witness goes.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        #[command(flatten)]
        native: Native,
    },
    /// Compute the witness with the module's own sanity checks on. Wasm only.
    Debug {
        /// circom's wasm witness generator.
        #[arg(default_value = "circuit.wasm")]
        wasm: PathBuf,
        /// The circuit's input signals.
        #[arg(default_value = "input.json")]
        input: PathBuf,
        /// Where the witness goes.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        /// Defaults to the wasm's name with its extension changed to `.sym`.
        sym: Option<PathBuf>,
        /// Log every signal read. circom 2 modules have no hook for it, so, as in snarkjs,
        /// this prints nothing for them.
        #[arg(short, long)]
        get: bool,
        /// Log every signal write. As `--get`.
        #[arg(short, long)]
        set: bool,
        /// Log every component start and finish. As `--get`.
        #[arg(short, long)]
        trigger: bool,
        #[command(flatten)]
        timeout: WitnessTimeout,
    },
    /// Export the witness as JSON.
    Export {
        #[command(subcommand)]
        cmd: WtnsExportCmd,
    },
    /// Check that a witness satisfies every constraint of the circuit.
    ///
    /// Exit 1 names the first constraint it fails.
    Check {
        /// The circuit.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// The witness to check.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
    },
}

#[derive(Subcommand)]
enum WtnsExportCmd {
    /// Write the witness as a JSON array of decimal strings, byte for byte snarkjs'.
    ///
    /// A new file is readable by its owner alone, as the witness is.
    Json {
        /// The witness to export.
        #[arg(default_value = "witness.wtns")]
        witness: PathBuf,
        /// Where the JSON goes.
        #[arg(default_value = "witness.json")]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum FileCmd {
    /// Print a file's header, section sizes and contribution count.
    ///
    /// Every section's declared and present size. Reads leniently, so it describes a
    /// truncated download instead of refusing to open it. That is the only command here
    /// that does.
    ///
    /// The file is optional in snarkjs' usage line and required by the code behind it,
    /// which throws without one. So it fails here too, with exit 1 and not clap's 99.
    Info {
        /// The file to describe.
        file: Option<PathBuf>,
    },
}

/// The clap tree with what the derive cannot say: each snarkjs command's shortcut in its
/// family's list and in its usage, our own commands under a heading of their own, and the
/// whole shortcut table at the end of the top-level `--help`.
fn command() -> clap::Command {
    let mut root = Cli::command().bin_name("snarkrs");
    let styles = root.get_styles().clone();
    let (header, literal, usage) = (
        styles.get_header(),
        styles.get_literal(),
        styles.get_usage(),
    );
    let (ctx, ctx_value) = (styles.get_context(), styles.get_context_value());
    let commands: Vec<_> = cli::COMMANDS
        .iter()
        .filter(|c| c.support == cli::Support::Yes)
        .map(|c| {
            let short = c.shortcut().expect("every snarkjs command has a shortcut");
            (c.words(), short)
        })
        .collect();

    // Before the build, which is when clap decides whether a command has a long help.
    let mut table = Vec::new();
    for (words, short) in &commands {
        let sub = find_mut(&mut root, words);
        let about = sub
            .get_about()
            .map(|a| a.ansi().to_string())
            .unwrap_or_default();
        let mut taken = std::mem::take(sub);
        if taken.get_long_about().is_none() {
            taken = taken.long_about(about.clone());
        }
        *sub = taken.about(format!(
            "{about} {ctx}[shortcut: {ctx:#}{ctx_value}{short}{ctx_value:#}{ctx}]{ctx:#}"
        ));
        table.push(format!(
            "  {literal}{short}{literal:#}{:pad$} {}",
            "",
            words.join(" "),
            pad = 6 - short.len()
        ));
    }

    // Ours, after the snarkjs families, in a section of their own: clap has one heading
    // for a command's subcommands, so they are hidden from it and listed here in its shape.
    let width = root
        .get_subcommands()
        .filter(|c| !cli::EXTRAS.contains(&c.get_name()))
        .map(|c| c.get_name().len())
        .max()
        .unwrap_or(0);
    let mut tools = Vec::new();
    for name in cli::EXTRAS {
        let sub = find_mut(&mut root, &[name]);
        let about = sub
            .get_about()
            .map(|a| a.ansi().to_string())
            .unwrap_or_default();
        tools.push(format!(
            "  {literal}{name}{literal:#}{:pad$}  {about}",
            "",
            pad = width.saturating_sub(name.len())
        ));
        *sub = std::mem::take(sub).hide(true);
    }
    root = root
        .help_template(format!(
            "{{about-with-newline}}\n\
             {{usage-heading}} {{usage}}\n\n\
             {header}Commands:{header:#}\n{{subcommands}}\n\n\
             {header}Tools:{header:#}\n{}\n\n\
             {header}Options:{header:#}\n{{options}}{{after-help}}",
            tools.join("\n")
        ))
        .after_help(format!(
            "snarkjs' shortcuts work too ({literal}ptn{literal:#}, {literal}g16p{literal:#}, \
             {literal}zkc{literal:#}, ...): {literal}--help{literal:#} lists them."
        ))
        .after_long_help(format!(
            "{header}Shortcuts:{header:#}\n{}\n\n\
             Every snarkjs line works as it is, options anywhere and with any number of \
             dashes.",
            table.join("\n")
        ));

    // After it, which is when each command learns its full name.
    root.build();
    let usage_heading = format!("{usage}Usage:{usage:#} ");
    for (words, short) in &commands {
        let sub = find_mut(&mut root, words);
        let full = sub.render_usage().ansi().to_string();
        let full = full
            .strip_prefix(&usage_heading)
            .unwrap_or(&full)
            .to_string();
        let bin = sub.get_bin_name().unwrap_or_default().to_string();
        let shortened = full.replacen(&bin, &format!("snarkrs {short}"), 1);
        *sub = std::mem::take(sub).override_usage(format!("{full}\n       {shortened}"));
    }
    root
}

/// The subcommand at `words` under `root`.
fn find_mut<'a>(root: &'a mut clap::Command, words: &[&str]) -> &'a mut clap::Command {
    words
        .iter()
        .try_fold(root, |cmd, w| cmd.find_subcommand_mut(w))
        .unwrap_or_else(|| panic!("`{}` is not in the clap tree", words.join(" ")))
}

/// clap's error for a line that names no command, with a tip when the word it stopped at
/// is a command of a family the line left out: `prove` for `groth16 prove`.
fn with_tip(mut e: clap::Error) -> clap::Error {
    let tip = match e.get(ContextKind::InvalidSubcommand) {
        Some(ContextValue::String(word))
            if e.kind() == ErrorKind::InvalidSubcommand
                && e.get(ContextKind::SuggestedSubcommand).is_none() =>
        {
            cli::commands_with_word(word)
        }
        _ => Vec::new(),
    };
    match tip.len() {
        0 => {}
        1 => {
            e.insert(
                ContextKind::SuggestedSubcommand,
                ContextValue::String(tip[0].clone()),
            );
        }
        _ => {
            e.insert(ContextKind::SuggestedSubcommand, ContextValue::Strings(tip));
        }
    }
    e
}

fn main() -> ExitCode {
    // Every command, before any secret is read: an entropy string, a contribution's key, a
    // witness or the random check's scalars.
    no_core_dumps();
    // A `+adx,+bmi2` build runs mulx everywhere; say so instead of dying on SIGILL.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "adx",
        target_feature = "bmi2"
    ))]
    if !snarkrs_cli::cpu_has_adx_bmi2() {
        log::error(
            "this snarkrs build needs a CPU with ADX and BMI2 (Intel Broadwell, AMD Zen or newer)",
        );
        return ExitCode::FAILURE;
    }
    let mut cmd = command();
    let line = match cli::normalise(std::env::args_os()) {
        Parsed::Clap(line) => line,
        Parsed::Help { long } => {
            let _ = match long {
                true => cmd.print_long_help(),
                false => cmd.print_help(),
            };
            return ExitCode::SUCCESS;
        }
        // The help, on stderr, and snarkjs' 99.
        Parsed::NoCommand => vec!["snarkrs".into()],
        Parsed::Unknown(words) => std::iter::once("snarkrs".to_string())
            .chain(words)
            .map(Into::into)
            .collect(),
        Parsed::Unsupported(c) => {
            log::error(format!(
                "`{}` is not supported: snarkrs is Groth16 only",
                c.words().join(" ")
            ));
            return ExitCode::FAILURE;
        }
    };
    let cli = match cmd
        .try_get_matches_from_mut(line)
        .and_then(|m| Cli::from_arg_matches(&m))
        .and_then(|cli| cli.validate().map(|()| cli))
    {
        Ok(cli) => cli,
        Err(e) => {
            // Help and version are errors to clap and successes to everyone else.
            let e = with_tip(e);
            let _ = e.print();
            return match e.use_stderr() {
                true => ExitCode::from(BAD_USAGE),
                false => ExitCode::SUCCESS,
            };
        }
    };
    log::set_verbose(cli.verbose);
    // One proof and exit, so there is nothing for the cache to be reused by. Not `bench`,
    // whose warm loop is a long-lived prover and would fault its buffers in on every rep.
    // fullprove's native witness binary inherits the setting, as `snarkrs-csp-mem`'s does.
    // A prove from a key under `SMALL_KEY_BYTES` skips it: the exec is a second process
    // start, 3.5 ms on the M2 Max, and on such a key the cache costs no max RSS at all.
    let reexec = match &cli.cmd {
        Cmd::Groth16 {
            cmd: Groth16Cmd::Prove { zkey, .. },
        } => std::fs::metadata(zkey).map_or(true, |m| m.len() >= SMALL_KEY_BYTES),
        Cmd::Groth16 {
            cmd: Groth16Cmd::Fullprove { .. },
        } => true,
        _ => false,
    };
    if reexec {
        snarkrs_groth16::malloc::reexec_without_large_cache();
    }
    match run(cli.cmd) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            log::error(format!("{e:#}"));
            ExitCode::FAILURE
        }
    }
}

/// Runs one command. `Ok(1)` is a verdict: a proof or a file that does not verify.
fn run(cmd: Cmd) -> Result<u8> {
    match cmd {
        Cmd::Powersoftau { cmd } => run_ptau(cmd),
        Cmd::Groth16 { cmd } => run_groth16(cmd),
        Cmd::Zkey { cmd } => run_zkey(cmd),
        Cmd::R1cs { cmd } => run_r1cs(cmd),
        Cmd::Wtns { cmd } => run_wtns(cmd),
        Cmd::File {
            cmd: FileCmd::Info { file },
        } => {
            let file = file.ok_or_else(|| anyhow::anyhow!("file info needs a file"))?;
            run_file_info(&file).map(|()| 0)
        }
        Cmd::Bench(args) => bench::run(args).map(|()| 0),
        Cmd::Trace {
            zkey,
            witness,
            backend,
            out,
        } => match probe::zkey_curve(&zkey) {
            Ok(CurveId::Bls12_381) => {
                run_trace::<Bls12_381>(&zkey, &witness, backend, out.as_deref())
            }
            _ => run_trace::<Bn254>(&zkey, &witness, backend, out.as_deref()),
        }
        .map(|()| 0),
        #[cfg(feature = "cuda")]
        Cmd::FftBench(args) => snarkrs_cli::fftbench::run(args).map(|()| 0),
    }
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

fn run_ptau(cmd: PtauCmd) -> Result<u8> {
    match cmd {
        PtauCmd::New { curve, power, out } => {
            let curve = cli::check_curve(&curve)?;
            let power: u32 = power
                .parse()
                .ok()
                .filter(|p| (1..=28).contains(p))
                .ok_or_else(|| anyhow::anyhow!("Power must be between 1 and 28"))?;
            let out = out.unwrap_or_else(|| format!("powersOfTau{power}_0000.ptau").into());
            let challenge = match curve {
                CurveId::Bn254 => phase1::ptau_new(power, &out),
                CurveId::Bls12_381 => phase1::ptau_new_of::<Bls12_381>(power, &out),
            }
            .with_context(|| format!("writing {}", out.display()))?;
            log::info(log::format_hash(&challenge, "First Contribution Hash:"));
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Contribute {
            ptau,
            out,
            contributor,
            entropy,
            backend,
        } => {
            let curve = curve_or_bn254(probe::ptau_curve(&ptau));
            let key = ceremony_key(curve, backend.backend)?;
            let entropy = entropy_or_prompt(entropy.entropy)?;
            let name = contributor.name.as_deref();
            let report = match key {
                CeremonyKey::Bls(key) => {
                    phase1::contribute_of::<Bls12_381>(&ptau, &out, name, &entropy, key.as_ref())
                }
                CeremonyKey::Bn254(key) => {
                    phase1::contribute(&ptau, &out, name, &entropy, key.as_ref())
                }
            }
            .with_context(|| format!("contributing to {}", ptau.display()))?;
            print_phase1(&report, &out);
        }
        PtauCmd::Beacon {
            ptau,
            out,
            beacon_hash,
            num_iterations_exp,
            contributor,
            backend,
        } => {
            let (hash, exp) = phase1::parse_beacon_args(&beacon_hash, &num_iterations_exp)?;
            let curve = curve_or_bn254(probe::ptau_curve(&ptau));
            let key = ceremony_key(curve, backend.backend)?;
            let name = contributor.name.as_deref();
            let report = match key {
                CeremonyKey::Bls(key) => {
                    phase1::beacon_of::<Bls12_381>(&ptau, &out, name, &hash, exp, key.as_ref())
                }
                CeremonyKey::Bn254(key) => {
                    phase1::beacon(&ptau, &out, name, &hash, exp, key.as_ref())
                }
            }
            .with_context(|| format!("beaconing {}", ptau.display()))?;
            print_phase1(&report, &out);
        }
        PtauCmd::Prepare {
            cmd: PrepareCmd::Phase2 { ptau, out, backend },
        } => {
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => {
                    prepare::prepare_phase2(&ptau, &out, fft_backend(backend.bn254())?.as_ref())
                }
                CurveId::Bls12_381 => {
                    let fft = bls_fft_backend(backend)?;
                    prepare::prepare_phase2_of::<Bls12_381>(&ptau, &out, fft.as_ref())
                }
            }
            .with_context(|| format!("preparing {}", ptau.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Convert { ptau, out, backend } => {
            let opened = |e| anyhow::Error::from(e).context(format!("opening {}", ptau.display()));
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => {
                    let fft = fft_backend(backend.bn254())?;
                    let src = ptau_file::Ptau::open(&ptau).map_err(opened)?;
                    ptau_export::ptau_convert(&src, &out, fft.as_ref(), &mut CliLog)
                }
                CurveId::Bls12_381 => {
                    let fft = bls_fft_backend(backend)?;
                    let src = ptau_file::PtauOf::<Bls12_381>::open(&ptau).map_err(opened)?;
                    ptau_export::ptau_convert(&src, &out, fft.as_ref(), &mut CliLog)
                }
            }
            .with_context(|| format!("converting {}", ptau.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Verify { ptau, strict } => {
            let options = strict.ptau();
            let verified = match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => phase1::verify_with_of::<Bn254>(&ptau, &options),
                CurveId::Bls12_381 => phase1::verify_with_of::<Bls12_381>(&ptau, &options),
            };
            let report = match verified {
                Ok(r) => r,
                // A file that cannot be read is not a verdict on it.
                Err(
                    e @ (CeremonyError::Io(_)
                    | CeremonyError::Zkey(snarkrs_formats::ZkeyError::Io(_))),
                ) => return Err(e).with_context(|| format!("reading {}", ptau.display())),
                // A file that does not verify is a verdict, as in snarkjs: the reason on
                // an ERROR line and exit 1.
                Err(e) => {
                    log::error(format!("{:#}", anyhow::Error::from(e)));
                    return Ok(1);
                }
            };
            log::info("Powers Of tau file OK!");
            log::debug(format!(
                "power {}, ceremony power {}, prepared {}",
                report.power, report.ceremony_power, report.prepared
            ));
            // Newest first, as `powersoftau_verify.js` prints them.
            for (i, h) in report.contribution_hashes.iter().enumerate().rev() {
                log::info("-----------------------------------------------------");
                log::info(format!("Contribution #{}:", i + 1));
                log::info(log::format_hash(h, "Response Hash:"));
            }
            log::info("-----------------------------------------------------");
            // Saying which check was skipped is the point: a truncated file cannot have
            // its final next-challenge compared, and reporting "OK" without that caveat
            // overstates what was verified.
            if !report.next_challenge_checked {
                log::warn("next challenge NOT checked: this file is truncated");
            }
            if !report.prepared {
                log::warn(
                    "this file does not contain phase2 precalculated values. Please run: \n   \
                     snarkrs \"powersoftau prepare phase2\" to prepare this file to be used in \
                     the phase2 ceremony.",
                );
            }
            log::info("Powers of Tau Ok!");
        }
        PtauCmd::Truncate { ptau, powers } => {
            let template = ptau_export::truncate_template(&ptau);
            let written = match curve_or_bn254(probe::ptau_curve(Path::new(&ptau))) {
                CurveId::Bn254 => truncate::<Bn254>(&ptau, &template, &powers),
                CurveId::Bls12_381 => truncate::<Bls12_381>(&ptau, &template, &powers),
            }?;
            for path in written {
                log::debug(format!("wrote {}", path.display()));
            }
        }
        PtauCmd::Export {
            cmd: PtauExportCmd::Challenge { ptau, out },
        } => {
            let report = match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => challenge::export_challenge(&ptau, &out),
                CurveId::Bls12_381 => challenge::export_challenge_of::<Bls12_381>(&ptau, &out),
            }
            .with_context(|| format!("exporting from {}", ptau.display()))?;
            log::info(log::format_hash(
                &report.last_response_hash,
                "Last Response Hash: ",
            ));
            log::info(log::format_hash(
                &report.challenge_hash,
                "New Challenge Hash: ",
            ));
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Export {
            cmd: PtauExportCmd::Json { ptau, out },
        } => {
            match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => export_ptau_json::<Bn254>(&ptau, &out),
                CurveId::Bls12_381 => export_ptau_json::<Bls12_381>(&ptau, &out),
            }
            .with_context(|| format!("exporting from {}", ptau.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        PtauCmd::Challenge {
            cmd:
                PtauChallengeCmd::Contribute {
                    curve,
                    challenge,
                    response,
                    entropy,
                    backend,
                },
        } => {
            let curve = cli::check_curve(&curve)?;
            let response =
                response.unwrap_or_else(|| cli::change_ext(&challenge, "response").into());
            let key = ceremony_key(curve, backend.backend)?;
            let entropy = entropy_or_prompt(entropy.entropy)?;
            let challenge_path = Path::new(&challenge);
            let report = match key {
                CeremonyKey::Bls(key) => challenge::challenge_contribute_of::<Bls12_381>(
                    challenge_path,
                    &response,
                    &entropy,
                    key.as_ref(),
                ),
                CeremonyKey::Bn254(key) => challenge::challenge_contribute(
                    challenge_path,
                    &response,
                    &entropy,
                    key.as_ref(),
                ),
            }
            .with_context(|| format!("contributing to {challenge}"))?;
            log::debug(format!("Power to tau size: {}", report.power));
            log::info(log::format_hash(
                &report.claimed_previous_response,
                "Claimed Previous Response Hash: ",
            ));
            log::info(log::format_hash(
                &report.challenge_hash,
                "Current Challenge Hash: ",
            ));
            log::info(log::format_hash(
                &report.response_hash,
                "Contribution Response Hash: ",
            ));
            log::debug(format!("wrote {}", response.display()));
        }
        PtauCmd::Import {
            cmd:
                PtauImportCmd::Response {
                    ptau,
                    response,
                    out,
                    contributor,
                    nopoints,
                    nocheck: _,
                },
        } => {
            let name = contributor.name.as_deref();
            let report = match curve_or_bn254(probe::ptau_curve(&ptau)) {
                CurveId::Bn254 => {
                    challenge::import_response(&ptau, &response, &out, name, !nopoints)
                }
                CurveId::Bls12_381 => challenge::import_response_of::<Bls12_381>(
                    &ptau, &response, &out, name, !nopoints,
                ),
            }
            .with_context(|| format!("importing {}", response.display()))?;
            // Without the points there is no next challenge to hash, only the `0xff`
            // placeholder, and snarkjs prints no line for it.
            if nopoints {
                log::info(log::format_hash(
                    &report.response_hash,
                    "Contribution Response Hash imported: ",
                ));
            } else {
                print_phase1(&report, &out);
            }
        }
    }
    Ok(0)
}

fn print_phase1(report: &phase1::Phase1Report, out: &Path) {
    log::info(log::format_hash(
        &report.response_hash,
        "Contribution Response Hash imported: ",
    ));
    log::info(log::format_hash(
        &report.next_challenge,
        "Next Challenge Hash: ",
    ));
    log::debug(format!(
        "contribution #{} written to {}",
        report.index,
        out.display()
    ));
}

fn run_groth16(cmd: Groth16Cmd) -> Result<u8> {
    match cmd {
        Groth16Cmd::Setup {
            r1cs,
            ptau,
            out,
            backend,
            strict,
            trust_ptau,
        } => {
            // The r1cs names the curve; a ptau on the other one is refused by name when the
            // setup opens it.
            let curve = curve_or_bn254(probe::r1cs_curve(&r1cs));
            // A file that does not open is the setup's to report.
            let custom_gates = strict
                && match curve {
                    CurveId::Bn254 => R1csOf::<Bn254>::open(&r1cs).map(|f| f.uses_custom_gates()),
                    CurveId::Bls12_381 => {
                        R1csOf::<Bls12_381>::open(&r1cs).map(|f| f.uses_custom_gates())
                    }
                }
                .unwrap_or(false);
            if custom_gates {
                anyhow::bail!(
                    "{} has custom gates (r1cs sections 4 and 5), which a Groth16 key cannot \
                     hold, and --strict refuses it: every relation they hold would be left \
                     unconstrained",
                    r1cs.display()
                );
            }
            let options = setup::SetupOptions { trust_ptau };
            let report = match curve {
                CurveId::Bn254 => setup::setup_options_of::<Bn254>(
                    &r1cs,
                    &ptau,
                    &out,
                    msm_backend(backend.backend.bn254())?.as_ref(),
                    &options,
                ),
                CurveId::Bls12_381 => {
                    let msm = bls_msm_backend(backend.backend)?;
                    setup::setup_options_of::<Bls12_381>(&r1cs, &ptau, &out, msm.as_ref(), &options)
                }
            }
            .with_context(|| format!("setting up {}", r1cs.display()))?;
            log::debug(format!(
                "constraints {}, vars {}, public {}, domain size {} (2^{}), coefficients {}",
                report.n_constraints,
                report.n_vars,
                report.n_public,
                report.domain_size,
                report.cir_power,
                report.n_coefs
            ));
            let phases: Vec<String> = report
                .phases
                .iter()
                .map(|(name, t)| format!("{name} {:.1} s", t.as_secs_f64()))
                .collect();
            log::debug(format!("stages: {}", phases.join(", ")));
            log::info(log::format_hash(&report.cs_hash, "Circuit hash: "));
            log::debug(format!("wrote {}", out.display()));
            Ok(0)
        }
        Groth16Cmd::Prove {
            zkey,
            witness,
            proof,
            public,
            opts,
            protocol: _,
        } => match probe::zkey_curve(&zkey) {
            Ok(CurveId::Bls12_381) => {
                run_prove::<Bls12_381>(&zkey, WitnessFrom::File(&witness), &proof, &public, &opts)
            }
            _ => run_prove::<Bn254>(&zkey, WitnessFrom::File(&witness), &proof, &public, &opts),
        }
        .map(|()| 0),
        Groth16Cmd::Fullprove {
            input,
            wasm,
            zkey,
            proof,
            public,
            opts,
            native,
        } => match probe::zkey_curve(&zkey) {
            Ok(CurveId::Bls12_381) => {
                run_fullprove::<Bls12_381>(&input, &wasm, &native, &zkey, &proof, &public, &opts)
            }
            _ => run_fullprove::<Bn254>(&input, &wasm, &native, &zkey, &proof, &public, &opts),
        },
        Groth16Cmd::Verify {
            vkey,
            public,
            proof,
            strict,
        } => run_verify(&vkey, &public, &proof, strictness(strict)),
    }
}

fn run_zkey(cmd: ZkeyCmd) -> Result<u8> {
    match cmd {
        ZkeyCmd::Contribute {
            zkey,
            out,
            contributor,
            entropy,
            backend,
        } => {
            let curve = curve_or_bn254(probe::zkey_curve(&zkey));
            let key = ceremony_key(curve, backend.backend)?;
            let entropy = entropy_or_prompt(entropy.entropy)?;
            let name = contributor.name.as_deref();
            let report = match key {
                CeremonyKey::Bls(key) => {
                    zkey_mpc::contribute_of::<Bls12_381>(&zkey, &out, name, &entropy, key.as_ref())
                        .map(|r| (r.index, r.hash))
                }
                CeremonyKey::Bn254(key) => {
                    zkey_mpc::contribute(&zkey, &out, name, &entropy, key.as_ref())
                        .map(|r| (r.index, r.hash))
                }
            }
            .with_context(|| format!("contributing to {}", zkey.display()))?;
            let report = ZkeyContributed {
                index: report.0,
                hash: report.1,
            };
            log::info(log::format_hash(&report.hash, "Contribution Hash: "));
            log::debug(format!(
                "contribution #{} written to {}",
                report.index,
                out.display()
            ));
        }
        ZkeyCmd::Beacon {
            zkey,
            out,
            beacon_hash,
            num_iterations_exp,
            contributor,
            backend,
        } => {
            let (hash, exp) = phase1::parse_beacon_args(&beacon_hash, &num_iterations_exp)?;
            let curve = curve_or_bn254(probe::zkey_curve(&zkey));
            let key = ceremony_key(curve, backend.backend)?;
            let name = contributor.name.as_deref();
            let report = match key {
                CeremonyKey::Bls(key) => {
                    zkey_mpc::beacon_of::<Bls12_381>(&zkey, &out, name, &hash, exp, key.as_ref())
                        .map(|r| (r.index, r.hash))
                }
                CeremonyKey::Bn254(key) => {
                    zkey_mpc::beacon(&zkey, &out, name, &hash, exp, key.as_ref())
                        .map(|r| (r.index, r.hash))
                }
            }
            .with_context(|| format!("beaconing {}", zkey.display()))?;
            let report = ZkeyContributed {
                index: report.0,
                hash: report.1,
            };
            log::info(log::format_hash(&report.hash, "Contribution Hash: "));
            log::debug(format!(
                "contribution #{} written to {}",
                report.index,
                out.display()
            ));
        }
        ZkeyCmd::Verify { cmd } => {
            // The L and H checks run on the CPU whatever `--backend` says, because a device
            // MSM that wrongly returned equal sums on both sides would pass a bad key.
            // `--backend` moves only the r1cs form's recompute of the initial key, which
            // fails closed: a wrong point fails the byte comparison. What it gives up is
            // independence. A key set up on the same faulty backend carries the same wrong
            // points, and those compare equal, so `--backend cpu`, the default, is the
            // check that shares nothing with a GPU-built key.
            let method = cmd.check().method()?;
            let options = zkey_mpc::ZkeyVerifyOptions {
                trust_ptau: matches!(
                    cmd,
                    ZkeyVerifyCmd::R1cs {
                        trust_ptau: true,
                        ..
                    }
                ),
                ..cmd.strict().zkey()
            };
            let spill = Spill::from_env();
            // The final key names the curve; an r1cs, init key or ptau on the other one is
            // refused by name when the check opens it.
            let curve = match &cmd {
                ZkeyVerifyCmd::R1cs { zkey, .. } | ZkeyVerifyCmd::Init { zkey, .. } => {
                    curve_or_bn254(probe::zkey_curve(zkey))
                }
            };
            let (report, zkey) = match (&cmd, curve) {
                (
                    ZkeyVerifyCmd::R1cs {
                        r1cs,
                        ptau,
                        zkey,
                        backend,
                        ..
                    },
                    CurveId::Bn254,
                ) => {
                    let check = msm_backend(BackendKind::Cpu)?;
                    let setup = msm_backend(backend.backend.bn254())?;
                    (
                        zkey_mpc::verify_from_r1cs_options_of::<Bn254>(
                            r1cs,
                            ptau,
                            zkey,
                            setup.as_ref(),
                            check.as_ref(),
                            method,
                            &spill,
                            &options,
                        ),
                        zkey,
                    )
                }
                (
                    ZkeyVerifyCmd::R1cs {
                        r1cs,
                        ptau,
                        zkey,
                        backend,
                        ..
                    },
                    CurveId::Bls12_381,
                ) => {
                    let setup = bls_msm_backend(backend.backend)?;
                    (
                        zkey_mpc::verify_from_r1cs_options_of::<Bls12_381>(
                            r1cs,
                            ptau,
                            zkey,
                            setup.as_ref(),
                            &BlsCeremony,
                            method,
                            &spill,
                            &options,
                        ),
                        zkey,
                    )
                }
                (
                    ZkeyVerifyCmd::Init {
                        init, ptau, zkey, ..
                    },
                    CurveId::Bn254,
                ) => {
                    let check = msm_backend(BackendKind::Cpu)?;
                    (
                        zkey_mpc::verify_from_init_options_of::<Bn254>(
                            init,
                            ptau,
                            zkey,
                            check.as_ref(),
                            method,
                            &spill,
                            &options,
                        ),
                        zkey,
                    )
                }
                (
                    ZkeyVerifyCmd::Init {
                        init, ptau, zkey, ..
                    },
                    CurveId::Bls12_381,
                ) => (
                    zkey_mpc::verify_from_init_options_of::<Bls12_381>(
                        init,
                        ptau,
                        zkey,
                        &BlsCeremony,
                        method,
                        &spill,
                        &options,
                    ),
                    zkey,
                ),
            };
            let report = match report {
                Ok(r) => r,
                Err(e) => {
                    let e = anyhow::Error::from(e).context(format!("verifying {}", zkey.display()));
                    log::error(format!("{e:#}"));
                    return Ok(1);
                }
            };
            log::debug(format!(
                "vars {}, public {}, domain size {}",
                report.n_vars, report.n_public, report.domain_size
            ));
            let phases: Vec<String> = report
                .phases
                .iter()
                .map(|(name, t)| format!("{name} {:.1} s", t.as_secs_f64()))
                .collect();
            if let Some(backend) = report.setup_backend {
                log::debug(format!(
                    "initial key recomputed on {backend}, checked on cpu"
                ));
            }
            log::debug(match report.check {
                zkey_mpc::Check::Exact => "check exact: A, B1 and B2 compared byte for byte",
                zkey_mpc::Check::Random => {
                    "check random: A, B1 and B2 checked by random linear combination"
                }
            });
            log::debug(format!("stages: {}", phases.join(", ")));
            if let Some(hint) = random_check_hint(report.check, &report.phases) {
                log::tip(&hint);
            }
            // Newest first, as `zkey_verify_frominit.js` prints them, each with its record's
            // type, which no hash covers.
            let records = report
                .contribution_hashes
                .iter()
                .zip(&report.contribution_kinds);
            for (i, (h, kind)) in records.enumerate().rev() {
                log::info("-------------------------");
                log::info(log::format_hash(h, &format!("contribution #{}:", i + 1)));
                log::info(match kind {
                    ContributionKind::Contribute => "Type: contribution",
                    ContributionKind::Beacon => "Type: beacon",
                });
            }
            log::info("-------------------------");
            if matches!(cmd, ZkeyVerifyCmd::Init { .. }) {
                log::debug("the init form checks the chain, not that the key matches a circuit");
            }
            log::info("ZKey Ok!");
        }
        ZkeyCmd::Export {
            cmd:
                ZkeyExportCmd::Verificationkey {
                    zkey,
                    out,
                    allow_unblinded,
                    strict,
                },
        } => {
            log::info("EXPORT VERIFICATION KEY STARTED");
            check_phase2(&zkey, strict.strict)?;
            match (probe::zkey_curve(&zkey), allow_unblinded) {
                // The BN254 export is snarkrs-ceremony's; formats' writes the same file, on
                // either curve.
                (Ok(CurveId::Bls12_381), false) => publish::publish_with(&out, |file| {
                    export_json::zkey_export_verificationkey(&zkey, file).map_err(Into::into)
                }),
                (Ok(CurveId::Bls12_381), true) => publish::publish_with(&out, |file| {
                    export_json::zkey_export_verificationkey_allowing_unblinded(&zkey, file)
                        .map_err(Into::into)
                }),
                (_, false) => vkey::export_verification_key(&zkey, &out).map_err(Into::into),
                (_, true) => vkey::export_verification_key_allowing_unblinded(&zkey, &out)
                    .map_err(Into::into),
            }
            .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::info("> Detected protocol: groth16");
            log::info("EXPORT VERIFICATION KEY FINISHED");
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd:
                ZkeyExportCmd::Solidityverifier {
                    zkey,
                    out,
                    allow_unblinded,
                    strict,
                },
        } => {
            // snarkjs renders its BN254 template from any key, so on BLS12-381 it writes a
            // contract that verifies nothing. A BLS12-381 key gets snarkrs' own contract on
            // the EIP-2537 precompiles instead.
            //
            // snarkjs builds the contract from the verification key, and prints that
            // export's three lines on the way.
            log::info("EXPORT VERIFICATION KEY STARTED");
            check_phase2(&zkey, strict.strict)?;
            let source = if allow_unblinded {
                solidity::solidity_verifier_allowing_unblinded(&zkey)
            } else {
                solidity::solidity_verifier(&zkey)
            }
            .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::info("> Detected protocol: groth16");
            log::info("EXPORT VERIFICATION KEY FINISHED");
            publish::publish(&out, source.as_bytes())?;
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd: ZkeyExportCmd::Bellman { zkey, out },
        } => {
            match curve_or_bn254(probe::zkey_curve(&zkey)) {
                CurveId::Bn254 => bellman::export_bellman(&zkey, &out),
                CurveId::Bls12_381 => bellman::export_bellman_of::<Bls12_381>(&zkey, &out),
            }
            .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd: ZkeyExportCmd::Json { zkey, out },
        } => {
            publish::publish_with(&out, |file| {
                export_json::zkey_export_json(&zkey, file).map_err(Into::into)
            })
            .with_context(|| format!("exporting from {}", zkey.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        ZkeyCmd::Export {
            cmd: ZkeyExportCmd::Soliditycalldata { public, proof },
        } => {
            let read = |path: &Path| -> Result<serde_json::Value> {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("loading {}", path.display()))?;
                serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
            };
            let (public, proof) = (read(&public)?, read(&proof)?);
            // snarkjs picks the exporter on the proof's protocol (`cli.js:678-686`).
            match proof.get("protocol").and_then(|p| p.as_str()) {
                Some("groth16") => {}
                Some(p @ ("plonk" | "fflonk")) => {
                    anyhow::bail!("a {p} proof: snarkrs is Groth16 only")
                }
                _ => anyhow::bail!("Invalid Protocol"),
            }
            // snarkjs prints BN254-shaped words for a BLS12-381 proof too, which fit no
            // contract; this one fits `solidityverifier`'s EIP-2537 contract.
            if proof.get("curve").and_then(|c| c.as_str()) == Some("bls12381") {
                println!(
                    "{}",
                    calldata::groth16_solidity_calldata_bls12_381(&proof, &public)?
                );
            } else {
                println!("{}", calldata::groth16_solidity_calldata(&proof, &public)?);
            }
        }
        ZkeyCmd::Bellman {
            cmd:
                ZkeyBellmanCmd::Contribute {
                    curve,
                    input,
                    output,
                    entropy,
                    backend,
                },
        } => {
            let curve = cli::check_curve(&curve)?;
            let key = ceremony_key(curve, backend.backend)?;
            let entropy = entropy_or_prompt(entropy.entropy)?;
            let hash = match key {
                CeremonyKey::Bls(key) => bellman::bellman_contribute_of::<Bls12_381>(
                    &input,
                    &output,
                    &entropy,
                    key.as_ref(),
                ),
                CeremonyKey::Bn254(key) => {
                    bellman::bellman_contribute(&input, &output, &entropy, key.as_ref())
                }
            }
            .with_context(|| format!("contributing to {}", input.display()))?;
            log::info(log::format_hash(&hash, "Contribution Hash: "));
            log::debug(format!("wrote {}", output.display()));
        }
        ZkeyCmd::Import {
            cmd:
                ZkeyImportCmd::Bellman {
                    zkey,
                    mpcparams,
                    out,
                    contributor,
                },
        } => {
            let name = contributor.name.as_deref();
            let imported = match curve_or_bn254(probe::zkey_curve(&zkey)) {
                CurveId::Bn254 => bellman::import_bellman(&zkey, &mpcparams, &out, name),
                CurveId::Bls12_381 => {
                    bellman::import_bellman_of::<Bls12_381>(&zkey, &mpcparams, &out, name)
                }
            };
            match imported {
                Ok(report) => log::debug(format!(
                    "{} contributions imported onto {}, written to {}",
                    report.contribution_hashes.len() - report.n_prior,
                    zkey.display(),
                    out.display()
                )),
                // A file that does not continue this zkey's chain is a verdict, as in
                // `zkey_import_bellman.js`: its reason on an ERROR line and exit 1.
                Err(CeremonyError::Verification(why)) => {
                    log::error(capitalise(&why));
                    return Ok(1);
                }
                Err(e) => {
                    return Err(anyhow::Error::from(e)
                        .context(format!("importing {}", mpcparams.display())))
                }
            }
        }
    }
    Ok(0)
}

/// The curve a ceremony input's header names. A file whose curve cannot be read is left to
/// the BN254 command, whose own open says what is wrong with it.
fn curve_or_bn254(curve: Result<CurveId, ZkeyError>) -> CurveId {
    curve.unwrap_or(CurveId::Bn254)
}

/// A verifier export's warning, or under `--strict` its refusal, for a key whose phase 2
/// records no contribution or beacons alone. A section 10 that does not read is the same.
fn check_phase2(zkey: &Path, strict: bool) -> Result<()> {
    let kinds = match curve_or_bn254(probe::zkey_curve(zkey)) {
        CurveId::Bn254 => phase2_kinds::<Bn254>(zkey),
        CurveId::Bls12_381 => phase2_kinds::<Bls12_381>(zkey),
    };
    let problem = match kinds {
        Ok(kinds) if kinds.is_empty() => format!(
            "{} records no phase-2 contribution, so nothing shows that anyone kept its delta \
             secret",
            zkey.display()
        ),
        Ok(kinds) if kinds.iter().all(|k| *k == ContributionKind::Beacon) => format!(
            "every phase-2 contribution to {} is a beacon, so its delta follows from public \
             values and anyone can forge a proof against it",
            zkey.display()
        ),
        Ok(_) => return Ok(()),
        Err(e) => format!(
            "the phase-2 contributions of {} do not read: {e}",
            zkey.display()
        ),
    };
    if strict {
        anyhow::bail!("{problem}; --strict refuses it");
    }
    log::warn(problem);
    Ok(())
}

/// The kind of each record in `zkey`'s section 10, oldest first.
fn phase2_kinds<C: CeremonyCurve>(zkey: &Path) -> Result<Vec<ContributionKind>> {
    let file =
        snarkrs_formats::binfile::BinFile::open(zkey, setup::ZKEY_MAGIC, setup::ZKEY_MAX_VERSION)?;
    let mpc = zkey_mpc::MpcParamsOf::<C>::read(file.unique_section(setup::S_MPC_PARAMS)?)?;
    Ok(mpc.contributions.iter().map(|c| c.kind).collect())
}

/// The key-scaling engine of a contribution, as `--backend` picks it on the key's curve.
enum CeremonyKey {
    Bn254(Box<dyn snarkrs_msm::KeyScale>),
    Bls(Box<dyn snarkrs_msm::bls12_381::BlsKeyScale>),
}

fn ceremony_key(curve: CurveId, backend: CeremonyKind) -> Result<CeremonyKey> {
    Ok(match curve {
        CurveId::Bn254 => CeremonyKey::Bn254(key_backend(backend.bn254())?),
        CurveId::Bls12_381 => CeremonyKey::Bls(bls_key_backend(backend)?),
    })
}

/// The `--check random` tip after an exact r1cs check whose composing of A, B1 and B2 took
/// over twice its H check. The random check swaps that composing for three MSMs over the
/// domain, which cost a little under twice the H check (2.0 to 2.2 s against 1.1 to 1.4 at
/// 2^19 on a c7i), so past twice it is the faster one. With +-1 coefficients composing is
/// cheap and the random check the slower: a 2^19 circuit of them verifies in 3.9 s exact,
/// 5.6 random, one of general coefficients in 21.7 exact, 13.5 random.
fn random_check_hint(
    check: zkey_mpc::Check,
    phases: &[(&'static str, std::time::Duration)],
) -> Option<String> {
    let secs = |names: &[&str]| -> f64 {
        phases
            .iter()
            .filter(|(n, _)| names.contains(n))
            .map(|(_, t)| t.as_secs_f64())
            .sum()
    };
    let compose = secs(&["A", "B1", "B2"]);
    let h = secs(&["H check"]);
    (check == zkey_mpc::Check::Exact && h > 0.0 && compose > 2.0 * h).then(|| {
        format!(
            "composing A, B1 and B2 took {compose:.1} s; --check random holds one random \
             linear combination of each instead, usually faster here, and passes a wrong key \
             with probability under 2^-126"
        )
    })
}

/// What both zkey contribution commands print, from either curve's report.
struct ZkeyContributed {
    index: usize,
    hash: snarkrs_ceremony::transcript::Digest,
}

/// `powersoftau truncate` on `C`.
fn truncate<C: CeremonyCurve>(ptau: &str, template: &str, powers: &[u32]) -> Result<Vec<PathBuf>> {
    let src =
        ptau_file::PtauOf::<C>::open(Path::new(ptau)).with_context(|| format!("opening {ptau}"))?;
    match powers.is_empty() {
        true => ptau_export::ptau_truncate(&src, template, &mut CliLog),
        false => ptau_export::ptau_truncate_powers(&src, template, powers, &mut CliLog),
    }
    .with_context(|| format!("truncating {ptau}"))
}

/// `powersoftau export json` on `C`.
fn export_ptau_json<C: CeremonyCurve>(ptau: &Path, out: &Path) -> Result<()> {
    let src = ptau_file::PtauOf::<C>::open(ptau)
        .with_context(|| format!("opening {}", ptau.display()))?;
    publish::publish_with(out, |file| {
        ptau_export::ptau_export_json(&src, file, &mut std::io::stdout().lock()).map_err(Into::into)
    })
}

/// snarkjs starts its verdicts with a capital; snarkrs-ceremony's errors do not.
fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map_or_else(String::new, |f| f.to_uppercase().chain(c).collect())
}

/// `file info`. For a ptau this is our lenient report rather than snarkjs' section table:
/// it keeps working on a truncated download, which is when anyone runs it.
fn run_file_info(file: &Path) -> Result<()> {
    let ext = file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    // The other three, and a BLS12-381 ptau, get snarkjs' own section table, which reads
    // any binfile on either curve.
    let table = match ext {
        "ptau" => probe::ptau_curve(file).is_ok_and(|c| c == CurveId::Bls12_381),
        "zkey" | "r1cs" | "wtns" => true,
        _ => anyhow::bail!("Extension {ext} is not allowed."),
    };
    if table {
        snarkrs_formats::file_info::file_info(
            &file.to_string_lossy(),
            &mut std::io::stdout().lock(),
            &mut std::io::stderr().lock(),
        )?;
        return Ok(());
    }
    let file = ptau_file::Ptau::open_lenient(file)
        .with_context(|| format!("opening {}", file.display()))?;
    let info = file.info();
    println!("power          {}", info.power);
    println!("ceremony power {}", info.ceremony_power);
    println!("prepared       {}", info.prepared);
    println!("contributions  {}", info.n_contributions);
    println!(
        "sections       {} of {} declared",
        info.sections.len(),
        info.declared_sections
    );
    println!(
        "bytes          {} (chain ends at {})",
        info.file_bytes, info.chain_end
    );
    // Declared, present and expected are printed side by side rather than reduced to a
    // verdict: a length that is short is truncation, a length that disagrees with `power`
    // is corruption, and the two need different responses.
    println!("  id     declared      present     expected");
    for s in &info.sections {
        let expected = match s.expected {
            Some(e) => e.to_string(),
            None => "-".to_string(),
        };
        println!(
            "  {:>3} {:>12} {:>12} {:>12}",
            s.id, s.declared, s.present, expected
        );
    }
    if let Some(t) = info.truncation {
        println!(
            "TRUNCATED: section {:?} declares {} bytes, {} present",
            t.section, t.declared, t.present
        );
    }
    Ok(())
}

/// A witness that could not be computed is an error line and exit 1. The message is
/// snarkjs', with its JavaScript class in front unless that is the plain `Error`.
fn witness_failed(e: &WitnessError) -> u8 {
    match e.js_name() {
        "Error" => log::error(e),
        _ => log::error(e.snarkjs_line()),
    }
    1
}

/// The witness for `input`, in memory, from either kind of generator; a native one only
/// with `--native`.
fn generate_witness<C: CliCurve>(
    generator: &Path,
    native: &Native,
    input: &Path,
) -> Result<Vec<C::ScalarField>, WitnessError> {
    // snarkjs reads the input before it opens the wasm, so a missing input is reported
    // first.
    let text = snarkrs_witness::read_file(input)?;
    match detect(generator, native)? {
        native::Kind::Wasm => wasm_witness(
            &calculator(generator, native.timeout.limit())?,
            &text,
            false,
        ),
        native::Kind::Native => C::native_witness(generator, input),
    }
}

/// The generator's kind, a native binary only with `--native` and never under
/// `--witness-timeout`, which only the wasm calculator can keep.
fn detect(generator: &Path, native: &Native) -> Result<native::Kind, WitnessError> {
    let kind = native::detect(generator, native.native)?;
    if kind == native::Kind::Native && native.timeout.witness_timeout.is_some() {
        return Err(WitnessError::Unsupported(format!(
            "--witness-timeout stops the wasm witness calculator, and {} is a native binary, \
             which it cannot stop. Drop the flag to run it without a limit",
            generator.display()
        )));
    }
    Ok(kind)
}

#[cfg(feature = "witness-wasm")]
fn calculator(
    wasm: &Path,
    limit: Option<std::time::Duration>,
) -> Result<snarkrs_witness::WitnessCalculator, WitnessError> {
    snarkrs_witness::WitnessCalculator::from_file_with_time_limit(wasm, limit)
}

/// The field `calc` computes in: a circuit compiled with circom's `-p bls12381` is
/// BLS12-381's, and anything else is left to the BN254 calculator, which names a prime it
/// does not know.
#[cfg(feature = "witness-wasm")]
fn wasm_curve(calc: &snarkrs_witness::WitnessCalculator) -> Result<CurveId, WitnessError> {
    Ok(calc.curve()?.unwrap_or(CurveId::Bn254))
}

#[cfg(feature = "witness-wasm")]
fn wasm_witness<F: snarkrs_field::PrimeField>(
    calc: &snarkrs_witness::WitnessCalculator,
    input: &[u8],
    sanity_check: bool,
) -> Result<Vec<F>, WitnessError> {
    let input = Input::from_json_str(&String::from_utf8_lossy(input))?;
    match sanity_check {
        true => calc.calculate_sanity_checked_of(&input),
        false => calc.calculate_of(&input),
    }
}

/// Stands in for the calculator in a build without wasmtime, so every caller fails here.
#[cfg(not(feature = "witness-wasm"))]
enum NoCalculator {}

#[cfg(not(feature = "witness-wasm"))]
fn calculator(wasm: &Path, _: Option<std::time::Duration>) -> Result<NoCalculator, WitnessError> {
    Err(WitnessError::Unsupported(format!(
        "{} is a wasm witness calculator, and this snarkrs was built without the \
         `witness-wasm` feature. Pass the native binary circom --c builds, or rebuild with \
         `cargo build --release --features witness-wasm`.",
        wasm.display()
    )))
}

#[cfg(not(feature = "witness-wasm"))]
fn wasm_curve(calc: &NoCalculator) -> Result<CurveId, WitnessError> {
    match *calc {}
}

#[cfg(not(feature = "witness-wasm"))]
fn wasm_witness<F>(calc: &NoCalculator, _: &[u8], _: bool) -> Result<Vec<F>, WitnessError> {
    match *calc {}
}

/// The wasm's witness for `input`, in its own curve's field, written to `out` and zeroed.
fn wasm_witness_to_file(
    wasm: &Path,
    limit: Option<std::time::Duration>,
    input: &[u8],
    sanity_check: bool,
    out: &Path,
) -> Result<(), WitnessError> {
    let calc = calculator(wasm, limit)?;
    match wasm_curve(&calc)? {
        CurveId::Bn254 => write_witness::<Bn254>(&calc, input, sanity_check, out),
        CurveId::Bls12_381 => write_witness::<Bls12_381>(&calc, input, sanity_check, out),
    }
}

#[cfg(feature = "witness-wasm")]
type Calculator = snarkrs_witness::WitnessCalculator;
#[cfg(not(feature = "witness-wasm"))]
type Calculator = NoCalculator;

fn write_witness<C: CliCurve>(
    calc: &Calculator,
    input: &[u8],
    sanity_check: bool,
    out: &Path,
) -> Result<(), WitnessError> {
    let mut w: Vec<C::ScalarField> = wasm_witness(calc, input, sanity_check)?;
    let r = snarkrs_witness::write_wtns_of(out, &w);
    snarkrs_groth16::scrub(&mut w);
    r
}

fn run_wtns(cmd: WtnsCmd) -> Result<u8> {
    match cmd {
        WtnsCmd::Calculate {
            wasm,
            input,
            witness,
            native,
        } => {
            let done =
                snarkrs_witness::read_file(&input).and_then(|text| match detect(&wasm, &native)? {
                    native::Kind::Wasm => {
                        let limit = native.timeout.limit();
                        wasm_witness_to_file(&wasm, limit, &text, false, &witness)
                    }
                    native::Kind::Native => native::calculate_to_file(&wasm, &input, &witness),
                });
            if let Err(e) = done {
                return Ok(witness_failed(&e));
            }
            log::debug(format!("wrote {}", witness.display()));
            log::tip_witness();
        }
        WtnsCmd::Debug {
            wasm,
            input,
            witness,
            sym,
            get: _,
            set: _,
            trigger: _,
            timeout,
        } => {
            let sym = sym.unwrap_or_else(|| cli::change_ext(&wasm.to_string_lossy(), "sym").into());
            let done = snarkrs_witness::read_file(&input).and_then(|text| {
                if native::detect(&wasm, true)? == native::Kind::Native {
                    return Err(WitnessError::Unsupported(format!(
                        "wtns debug runs the wasm witness calculator only, and {} is a native \
                         binary. Use wtns calculate with it, or pass circuit.wasm",
                        wasm.display()
                    )));
                }
                // snarkjs loads the symbols whatever the flags, so a missing .sym fails here
                // too. A circom 2 module calls none of the hooks that would print them.
                snarkrs_witness::read_file(&sym)?;
                wasm_witness_to_file(&wasm, timeout.limit(), &text, true, &witness)
            });
            if let Err(e) = done {
                return Ok(witness_failed(&e));
            }
            log::debug(format!("wrote {}", witness.display()));
        }
        WtnsCmd::Export {
            cmd: WtnsExportCmd::Json { witness, out },
        } => {
            publish::publish_private_with(&out, |file| {
                export_json::wtns_export_json(&witness, file).map_err(Into::into)
            })
            .with_context(|| format!("exporting from {}", witness.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
        WtnsCmd::Check { r1cs, witness } => {
            // The r1cs names the curve; a witness on the other one is snarkjs' own refusal.
            let ok = match curve_or_bn254(probe::r1cs_curve(&r1cs)) {
                CurveId::Bn254 => wtns_check::wtns_check(&r1cs, &witness, &mut CliLog),
                CurveId::Bls12_381 => {
                    wtns_check::wtns_check_of::<Bls12_381, _>(&r1cs, &witness, &mut CliLog)
                }
            }
            .with_context(|| {
                format!("checking {} against {}", witness.display(), r1cs.display())
            })?;
            return Ok(u8::from(!ok));
        }
    }
    Ok(0)
}

fn run_r1cs(cmd: R1csCmd) -> Result<u8> {
    let path = match &cmd {
        R1csCmd::Info { r1cs }
        | R1csCmd::Print { r1cs, .. }
        | R1csCmd::Export {
            cmd: R1csExportCmd::Json { r1cs, .. },
        } => r1cs,
    };
    match curve_or_bn254(probe::r1cs_curve(path)) {
        CurveId::Bn254 => run_r1cs_of::<Bn254>(cmd),
        CurveId::Bls12_381 => run_r1cs_of::<Bls12_381>(cmd),
    }
}

/// The r1cs commands on a circuit over `C`'s scalar field.
fn run_r1cs_of<C: CeremonyCurve>(cmd: R1csCmd) -> Result<u8> {
    let open = |path: &Path| {
        R1csOf::<C>::open(path).with_context(|| format!("opening {}", path.display()))
    };
    match cmd {
        R1csCmd::Info { r1cs } => r1cs_export::r1cs_info(&open(&r1cs)?, &mut CliLog)?,
        R1csCmd::Print { r1cs, sym } => {
            let sym = sym.unwrap_or_else(|| cli::change_ext(&r1cs.to_string_lossy(), "sym").into());
            let syms = Syms::load(&sym).with_context(|| format!("loading {}", sym.display()))?;
            r1cs_export::r1cs_print(&open(&r1cs)?, &syms, &mut CliLog)?;
        }
        R1csCmd::Export {
            cmd: R1csExportCmd::Json { r1cs, out },
        } => {
            let out =
                out.unwrap_or_else(|| cli::change_ext(&r1cs.to_string_lossy(), "json").into());
            let circuit = open(&r1cs)?;
            publish::publish_with(&out, |file| {
                r1cs_export::r1cs_export_json(&circuit, file).map_err(Into::into)
            })
            .with_context(|| format!("exporting from {}", r1cs.display()))?;
            log::debug(format!("wrote {}", out.display()));
        }
    }
    Ok(0)
}

/// `groth16 fullprove`: `prove`, with the witness computed here instead of read from a file.
/// From the wasm it stays in memory; a native binary writes it to a private temp file that
/// is zeroed and removed before the key is even loaded.
fn run_fullprove<C: CliCurve>(
    input: &Path,
    generator: &Path,
    native: &Native,
    zkey: &Path,
    proof: &Path,
    public: &Path,
    opts: &ProveOpts,
) -> Result<u8> {
    let generate = || generate_witness::<C>(generator, native, input).map_err(anyhow::Error::from);
    match run_prove::<C>(
        zkey,
        WitnessFrom::Generate(Box::new(generate)),
        proof,
        public,
        opts,
    ) {
        Ok(()) => {
            log::tip_witness();
            Ok(0)
        }
        Err(e) => match e.downcast_ref::<WitnessError>() {
            Some(we) => Ok(witness_failed(we)),
            None => Err(e),
        },
    }
}

/// Where `run_prove` gets its witness, in the field `F`.
enum WitnessFrom<'a, F> {
    /// A `.wtns`, as `groth16 prove` takes it.
    File(&'a Path),
    /// Computed in this process, as `groth16 fullprove` does. Called once the process can
    /// no longer dump core, while the key loads beside it; a bad input is reported ahead
    /// of anything wrong with the key.
    Generate(Box<dyn FnOnce() -> Result<Vec<F>> + 'a>),
}

/// A witness that is zeroed when it drops, on the error paths as well.
struct Scrubbed<P: ark_ff::FpConfig<4>>(Vec<ark_ff::Fp256<P>>);

impl<P: ark_ff::FpConfig<4>> Drop for Scrubbed<P> {
    fn drop(&mut self) {
        snarkrs_groth16::scrub(&mut self.0);
    }
}

/// What `run_prove` reads the zkey into: the key, for a backend to prepare, or the
/// circuit itself where the backend loads a key in one pass.
enum Key<C: CliCurve> {
    Loaded(Box<ProvingKeyOf<C>>),
    Prepared(Box<dyn PreparedCircuit<C>>),
}

fn run_prove<C: CliCurve>(
    zkey: &Path,
    witness: WitnessFrom<C::ScalarField>,
    proof_out: &Path,
    public_out: &Path,
    opts: &ProveOpts,
) -> Result<()> {
    let ProveOpts {
        backend,
        stage_timings,
        self_verify,
        ref vkey,
        fallback,
        constant_work,
        threads,
        subgroup_check,
    } = *opts;
    if let Some(n) = threads {
        snarkrs_cli::set_threads(n)?;
    }
    // Before the key is read: a backend this binary cannot run, or one that cannot keep
    // --constant-work's promise, is refused without the load.
    let backend_of = |kind| C::backend(kind, constant_work);
    // A backend that loads the key in one pass (Metal on BN254) is the explicit one. It
    // makes every check the key's load makes but the subgroup check, so --subgroup-check
    // loads, then prepares.
    let one_pass = match backend.kind() {
        Some(kind) if !subgroup_check => C::one_pass(kind, constant_work)?,
        _ => None,
    };
    // `auto` needs the key and the witness to choose, so it is built below, at prepare.
    let explicit = match one_pass {
        Some(_) => None,
        None => backend.kind().map(backend_of).transpose()?,
    };
    let load = || {
        match subgroup_check {
            true => ProvingKeyOf::<C>::load_subgroup_checked(zkey),
            false => ProvingKeyOf::<C>::load(zkey),
        }
        .with_context(|| format!("loading {}", zkey.display()))
    };
    let load_key = || -> Result<Key<C>> {
        let Some(one_pass) = &one_pass else {
            return load().map(|pk| Key::Loaded(Box::new(pk)));
        };
        match one_pass.load(zkey) {
            // As a key refused for memory at prepare does below.
            Err(e)
                if fallback
                    && matches!(e.downcast_ref(), Some(ProveError::DeviceMemory { .. })) =>
            {
                let cause = snarkrs_cli::fallback::Cause::DeviceMemory(e.to_string());
                eprintln!(
                    "warning: the {} proof {cause}; proving on the cpu",
                    one_pass.name()
                );
                Ok(Key::Prepared(
                    backend_of(BackendKind::Cpu)?.prepare(load()?)?,
                ))
            }
            loaded => loaded
                .map(Key::Prepared)
                .with_context(|| format!("loading {}", zkey.display())),
        }
    };
    let (generated, witness, key) = match witness {
        WitnessFrom::File(path) => (None, Some(path), load_key()?),
        // The key loads on a second thread while the witness is computed on this one: the
        // wasm calculator runs single threaded, so the load's parallel decode has the rest
        // of the machine. A witness error still wins, once the load has been waited out.
        WitnessFrom::Generate(generate) => {
            let (w, pk) = std::thread::scope(|s| {
                let pk = s.spawn(load_key);
                let w = generate().map(Scrubbed);
                (w, pk.join().expect("the key load does not panic"))
            });
            (Some(w?), None, pk?)
        }
    };
    let (n_public, n_vars) = match &key {
        Key::Loaded(pk) => (pk.n_public, pk.n_vars),
        Key::Prepared(circuit) => (circuit.n_public(), circuit.n_vars()),
    };
    // `n_public` comes from the zkey and decides how much of the witness is written to
    // public.json. A key that overstates it publishes private wires, and its own vk agrees
    // with it, so self-verify cannot tell. An independent vkey can: its IC has exactly one
    // point per public input plus the constant wire.
    let vk = vkey
        .as_deref()
        .map(|path| {
            VerifyingKeyOf::<C>::from_json(path)
                .with_context(|| format!("loading {}", path.display()))
        })
        .transpose()?;
    match &vk {
        Some(vk) => anyhow::ensure!(
            vk.ic.len() == n_public + 1,
            "the zkey says {n_public} public inputs and the vkey says {}; they are not the \
             same circuit, and proving would write {} to public.json",
            vk.ic.len() - 1,
            if n_public + 1 > vk.ic.len() {
                "private wires"
            } else {
                "too few signals"
            }
        ),
        // With no vkey, the one lie that can be refused without one: a key that calls every
        // wire public would write the whole witness out.
        None => anyhow::ensure!(
            n_public + 1 < n_vars,
            "the zkey declares all {} witness wires public, so public.json would hold the \
             entire witness; pass --vkey to confirm the circuit really has no private inputs",
            n_vars - 1
        ),
    }
    let owned = match (generated, witness) {
        (Some(w), _) => {
            // A generator built from another circuit, which a .wtns cannot be checked for
            // until the prover trips over it.
            anyhow::ensure!(
                w.0.len() == n_vars,
                "the witness generator produced {} wires and the zkey has {}: they are not \
                 the same circuit",
                w.0.len(),
                n_vars
            );
            w
        }
        (None, Some(path)) => Scrubbed(
            WitnessOf::<C>::load(path)
                .with_context(|| format!("loading {}", path.display()))?
                .0,
        ),
        (None, None) => unreachable!("a witness is either a file or generated"),
    };
    let w: &[C::ScalarField] = &owned.0;
    // Checked here, not at the slice below, so a witness that does not match the key costs
    // the load and nothing else. On a large circuit the proof is tens of seconds.
    anyhow::ensure!(
        w.len() > n_public,
        "witness has {} entries, too short for {n_public} public signals",
        w.len()
    );
    // A key the device has no room for is refused before anything is uploaded and would be
    // refused again, so under --fallback it goes straight to the CPU, as a proof refused for
    // memory does.
    let circuit = match key {
        Key::Prepared(circuit) => circuit,
        Key::Loaded(pk) => {
            let prover = match explicit {
                Some(prover) => prover,
                None => {
                    C::auto(
                        &pk,
                        w,
                        constant_work,
                        snarkrs_cli::auto::Residency::OneShot,
                        snarkrs_cli::auto::pool_threads(threads),
                    )?
                    .1
                }
            };
            match prover.prepare(*pk) {
                Err(e @ ProveError::DeviceMemory { .. }) if fallback => {
                    let cause = snarkrs_cli::fallback::Cause::DeviceMemory(e.to_string());
                    eprintln!(
                        "warning: the {} proof {cause}; proving on the cpu",
                        prover.name()
                    );
                    backend_of(BackendKind::Cpu)?.prepare(load()?)?
                }
                prepared => prepared?,
            }
        }
    };

    // Stage 10's blinders come from the OS CSPRNG. Nothing on this command offers a seed
    // override: a reused (r, s) across two proofs of different witnesses leaks the witness.
    // `snarkrs trace` does fix them, and writes no proof.json for exactly that reason.
    let mut rng = ark_std::rand::thread_rng();
    let mut t = StageTimings::default();
    let started = std::time::Instant::now();
    // Verify before writing, not after, so a bad proof never reaches the filesystem where
    // something downstream might pick it up. `prove` does it, and validates the proof's
    // points first; see its docs for why that check is also what keeps a hostile key from
    // reading the witness out of `C`.
    // Set when the proof came from the CPU fallback, so --stage-timings names the backend
    // that actually produced the numbers it prints.
    let fell_back = std::cell::Cell::new(false);
    let proof = if self_verify {
        let attempt = if fallback {
            snarkrs_cli::fallback::prove_with_fallback_of(
                circuit.as_ref(),
                w,
                &mut rng,
                &mut t,
                || {
                    // The key moved into the accelerator at prepare, so the CPU loads its
                    // own. Under --constant-work the fallback keeps the promise too.
                    Ok(backend_of(BackendKind::Cpu)?.prepare(load()?)?)
                },
                &mut |step| {
                    use snarkrs_cli::fallback::Fallback::*;
                    if matches!(step, Cpu { .. } | Refused { .. }) {
                        fell_back.set(true);
                    }
                    match step {
                        Retry { backend, cause } => eprintln!(
                            "warning: the {backend} proof {cause}; proving again on {backend}"
                        ),
                        Refused { backend, cause } => {
                            eprintln!("warning: the {backend} proof {cause}; proving on the cpu")
                        }
                        Cpu { backend, cause } => eprintln!(
                            "warning: the second {backend} proof {cause}; proving on the cpu"
                        ),
                        DeviceSuspect { backend } => eprintln!(
                            "warning: the cpu proof verified, so {backend} failed the same \
                             proof twice; treat that device as suspect"
                        ),
                    }
                },
            )
        } else {
            prove(circuit.as_ref(), w, &mut rng, &mut t).map_err(Into::into)
        };
        // No hint to turn the check off: from a hostile key, an unverified proof is what
        // carries the witness out (`prove`'s docs).
        attempt.map_err(|e| {
            e.context(
                "Nothing has been written. A proof that fails its own key is a wrong witness, a \
                 bad key or a faulty backend: check the witness with `snarkrs wtns check`, the \
                 key with `snarkrs zkey verify` against the circuit and the ptau, and retry \
                 with --backend cpu.",
            )
        })?
    } else {
        prove_unchecked(circuit.as_ref(), w, &mut rng, &mut t)?
    };
    let elapsed = started.elapsed();

    // The public signals are the witness prefix, which is what snarkjs publishes. Taken
    // from the witness rather than copied from an existing public.json so that `prove`
    // needs nothing but the zkey and the witness.
    let public = &w[1..=n_public];
    if let (true, Some(vk)) = (self_verify, &vk) {
        verify(vk, public, &proof).map_err(|e| {
            anyhow::anyhow!(
                "the proof verifies against the zkey's own key but not against --vkey ({e}). \
                 Nothing has been written. The two keys disagree, or the zkey was misread."
            )
        })?;
    }

    // As one set, so a failure on public.json does not leave a new proof beside the old
    // signals, as snarkjs can.
    publish::publish_proof(proof_out, &proof, public_out, public)?;
    // Written out, so the in-memory copy has nothing left to do. `Scrubbed` zeroes it as
    // it drops, and the backend's own scratch (H, stage 0's B and C) is zeroed by
    // `snarkrs-groth16` as it drops.

    if stage_timings {
        let total = elapsed.as_micros() as u64;
        let known =
            t.gather_us + t.ntt_us + t.pointwise_us + t.msm_us + t.assemble_us + t.verify_us;
        let auto = match backend {
            ProveBackend::Auto => ", auto",
            _ => "",
        };
        match fell_back.get() {
            true => println!(
                "backend        cpu (fallback from {}{auto})",
                circuit.backend_name()
            ),
            false if auto.is_empty() => println!("backend        {}", circuit.backend_name()),
            false => println!("backend        {} (auto)", circuit.backend_name()),
        }
        println!("domain size    {}", circuit.domain_size());
        println!("gather      us {:>10}", t.gather_us);
        println!("ntt         us {:>10}", t.ntt_us);
        println!("pointwise   us {:>10}", t.pointwise_us);
        println!("msm         us {:>10}", t.msm_us);
        println!("assemble    us {:>10}", t.assemble_us);
        println!("verify      us {:>10}", t.verify_us);
        // Only under `G16_MSM_SERIAL=1` on the cpu backend, where `msm` above is their sum,
        // so they are not added to `attributed` again.
        if let Some(m) = t.msm_split {
            println!("msm a       us {:>10}", m.a_us);
            println!("msm b_g2    us {:>10}", m.b_g2_us);
            println!("msm b_g1    us {:>10}", m.b_g1_us);
            println!("msm l       us {:>10}", m.l_us);
            println!("msm h       us {:>10}", m.h_us);
        }
        // Attributed and total are printed separately rather than one being derived from
        // the other, so any stage that forgets to report shows up as a gap.
        println!("attributed  us {:>10}", known);
        println!("total       us {:>10}", total);
        println!("proved in {:.1} ms", elapsed.as_secs_f64() * 1000.0);
    }
    Ok(())
}

/// No core file for this process or the witness binaries it runs, so a crash while a
/// witness or a contribution's key is in memory cannot write it to disk: `panic = "abort"`
/// means a crash runs no destructor, so nothing gets to scrub it first. On Linux the
/// process is also marked non-dumpable, which additionally stops another process of the
/// same user from attaching to it or reading `/proc/<pid>/mem`. Best effort: failures are
/// ignored, because refusing to run would not make anything safer.
fn no_core_dumps() {
    #[cfg(unix)]
    {
        let zero = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `zero` is a valid, initialised `rlimit` that outlives the call.
        unsafe {
            libc::setrlimit(libc::RLIMIT_CORE, &zero);
        }
        #[cfg(target_os = "linux")]
        // SAFETY: PR_SET_DUMPABLE takes an integer argument and no pointers.
        unsafe {
            libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0);
        }
    }
}

/// Prints what two machines must agree on, given the same zkey and witness.
///
/// No `--self-verify` and no `--proof`: this is not a way to obtain a proof. The blinders are
/// fixed constants, so the proof it computes is one nobody may publish, and the only reason
/// stage 11 runs at all is that a difference which first shows up in the assembled points and
/// not in any MSM would say the fault is in `assemble` rather than on the device.
fn run_trace<C: CliCurve>(
    zkey: &std::path::Path,
    witness: &std::path::Path,
    backend: BackendKind,
    out: Option<&std::path::Path>,
) -> Result<()> {
    // The circuit `groth16 prove` would build, so through the one-pass load where the
    // backend has one.
    let circuit = match C::one_pass(backend, false)? {
        Some(one_pass) => one_pass
            .load(zkey)
            .with_context(|| format!("loading {}", zkey.display()))?,
        None => {
            let pk = ProvingKeyOf::<C>::load(zkey)
                .with_context(|| format!("loading {}", zkey.display()))?;
            C::backend(backend, false)?.prepare(pk)?
        }
    };
    let w = WitnessOf::<C>::load(witness)
        .with_context(|| format!("loading {}", witness.display()))?
        .0;
    let mut t = StageTimings::default();
    let trace = prove_trace(circuit.as_ref(), &w, &mut t)?;

    match out {
        Some(path) => {
            publish::publish(path, trace.to_text().as_bytes())?;
            eprintln!("wrote {}", path.display());
        }
        None => print!("{}", trace.to_text()),
    }
    Ok(())
}

/// `--strict` as the readers take it.
fn strictness(strict: bool) -> Strictness {
    if strict {
        Strictness::Strict
    } else {
        Strictness::Compatible
    }
}

/// `groth16 verify`: the verdict on an INFO or ERROR line and in the exit code, worded as
/// `groth16_verify.js` words it. A file that cannot be read is an error, not a verdict.
fn run_verify(vkey: &Path, public: &Path, proof: &Path, strictness: Strictness) -> Result<u8> {
    // The vkey's `curve`, as snarkjs' `getCurveFromName(vk_verifier.curve)` picks it. A
    // vkey that cannot be read or names no curve is the BN254 reader's to report.
    let curve = std::fs::read_to_string(vkey)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .and_then(|v| probe::json_curve(&v));
    match curve {
        Some(CurveId::Bls12_381) => run_verify_on::<Bls12_381>(vkey, public, proof, strictness),
        _ => run_verify_on::<Bn254>(vkey, public, proof, strictness),
    }
}

fn run_verify_on<C: CliCurve>(
    vkey: &Path,
    public: &Path,
    proof: &Path,
    strictness: Strictness,
) -> Result<u8> {
    let vk = VerifyingKeyOf::<C>::from_json(vkey)
        .with_context(|| format!("loading {}", vkey.display()))?;
    let public = json::read_public_with::<C::ScalarField>(public, strictness)?;
    let proof = json::read_proof_with::<C>(proof, strictness)?;
    match verify(&vk, &public, &proof) {
        Ok(()) => {
            log::info("OK!");
            Ok(0)
        }
        Err(VerifyError::PairingFailed) => {
            log::error("Invalid proof");
            Ok(1)
        }
        Err(VerifyError::InvalidProof(what)) => {
            log::error("Proof commitments are not valid.");
            log::debug(format!("proof element {what}"));
            Ok(1)
        }
        Err(e) => {
            log::error(format!("Invalid proof: {e}"));
            Ok(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_cli::CeremonySeam;

    /// The tip follows composing's share of an exact r1cs check, not the circuit's size.
    #[test]
    fn random_check_hint_only_when_composing_dominates() {
        use std::time::Duration;
        let s = Duration::from_secs_f64;
        let general = [
            ("A", s(3.0)),
            ("B1", s(3.0)),
            ("B2", s(2.5)),
            ("H check", s(1.4)),
        ];
        let unit = [
            ("A", s(0.1)),
            ("B1", s(0.1)),
            ("B2", s(0.1)),
            ("H check", s(1.4)),
        ];
        let tip = random_check_hint(zkey_mpc::Check::Exact, &general).unwrap();
        assert!(
            tip.contains("8.5 s") && tip.contains("--check random"),
            "{tip}"
        );
        assert!(random_check_hint(zkey_mpc::Check::Exact, &unit).is_none());
        assert!(random_check_hint(zkey_mpc::Check::Random, &general).is_none());
        // The init form has no composing and its H check alone.
        assert!(random_check_hint(zkey_mpc::Check::Exact, &[("H check", s(1.4))]).is_none());
    }

    /// clap checks a derive tree only when asked, and a clash between a global `--verbose`
    /// and a subcommand's flag would otherwise surface as a panic on some user's line.
    #[test]
    fn the_clap_tree_is_consistent() {
        Cli::command().debug_assert();
        command().debug_assert();
    }

    /// Every command the table marks as supported has to reach a clap subcommand, or the
    /// normaliser hands clap words it rejects with exit 99.
    #[test]
    fn every_supported_snarkjs_command_parses() {
        for c in cli::COMMANDS
            .iter()
            .filter(|c| c.support == cli::Support::Yes)
        {
            let mut line = vec!["snarkrs".to_string()];
            line.extend(c.words().iter().map(|w| w.to_string()));
            // The required positionals, so only the words are under test.
            let required = c
                .params()
                .split_whitespace()
                .filter(|p| p.starts_with('<'))
                .count();
            line.extend((0..required).map(|i| format!("p{i}")));
            if let Err(e) = Cli::try_parse_from(&line) {
                panic!("{line:?}: {e}");
            }
        }
    }

    fn backend_error<T>(result: Result<T>) -> String {
        match result {
            Ok(_) => panic!("selected an unavailable ceremony backend"),
            Err(e) => e.to_string(),
        }
    }

    /// Exercise clap and the command handlers, not just the capability selector.
    #[test]
    fn unsupported_ceremony_commands_fail_before_io_or_entropy_prompt() {
        let dir = std::env::temp_dir().join(format!("snarkrs-capabilities-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("output");
        for kind in [BackendKind::Wgpu, BackendKind::Cuda, BackendKind::Metal] {
            for (seam, words) in [
                (CeremonySeam::Msm, &["groth16", "setup"][..]),
                (
                    CeremonySeam::GroupFft,
                    &["powersoftau", "prepare", "phase2"][..],
                ),
                (CeremonySeam::KeyScale, &["zkey", "contribute"][..]),
            ] {
                let unavailable = match kind {
                    BackendKind::Wgpu => true,
                    BackendKind::Cuda => {
                        !cfg!(feature = "cuda") || matches!(seam, CeremonySeam::KeyScale)
                    }
                    BackendKind::Metal => !cfg!(all(feature = "metal", target_os = "macos")),
                    BackendKind::Cpu => false,
                };
                if !unavailable {
                    continue;
                }
                let mut args: Vec<std::ffi::OsString> = std::iter::once("snarkrs")
                    .chain(words.iter().copied())
                    .map(Into::into)
                    .collect();
                args.push(dir.join("missing-input").into_os_string());
                if matches!(seam, CeremonySeam::Msm) {
                    args.push(dir.join("missing-ptau").into_os_string());
                }
                args.push(out.as_os_str().to_owned());
                // If selection regresses, the test must still never prompt on stdin.
                if matches!(seam, CeremonySeam::KeyScale) {
                    args.push("--entropy=test".into());
                }
                args.extend(["--backend".into(), kind.as_str().into()]);
                let cli = Cli::try_parse_from(args).unwrap();
                let e = backend_error(run(cli.cmd));
                assert!(
                    e.contains(&format!("backend `{}` is unavailable", kind.as_str())),
                    "{seam:?}: {e}"
                );
                assert!(!out.exists(), "{seam:?}: unsupported backend wrote output");
            }
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
