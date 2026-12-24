//! `snarkrs` - a drop-in for the snarkjs 0.7.6 command line, Groth16 on BN254 and
//! BLS12-381.
//!
//! ```text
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
//! ```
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
//! carries the byte-level reasoning and the snarkjs line numbers; `commands/` only parses
//! arguments and prints what came back.
//!
//! Their `--backend` is not `prove`'s. `prove` selects a whole `snarkrs_groth16::Backend`; a
//! ceremony command selects one primitive, and the ones that have the flag are the ones
//! with a primitive worth moving. The bar every one of them is held to is that
//! `--backend cpu`, `--backend metal` and, where it is accepted, `--backend cuda` write
//! **byte-identical** files, which is what carries the snarkjs equivalence the CPU path
//! already has.

// clap prints these doc comments as the help text, where `<MiB>` and `<POWER>` are
// placeholders rather than HTML.
#[allow(rustdoc::invalid_html_tags)]
mod commands;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::builder::styling::{AnsiColor, Effects, Style, Styles};
use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use commands::file::{self, FileCmd};
use commands::groth16::{self, Groth16Cmd};
use commands::ptau::{self, PtauCmd};
use commands::r1cs::{self, R1csCmd};
use commands::trace;
use commands::wtns::{self, WtnsCmd};
use commands::zkey::{self, ZkeyCmd};
use snarkrs_cli::{
    bench,
    cli::{self, Parsed},
    log, BackendKind,
};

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
        Cmd::Powersoftau { cmd } => ptau::run(cmd),
        Cmd::Groth16 { cmd } => groth16::run(cmd),
        Cmd::Zkey { cmd } => zkey::run(cmd),
        Cmd::R1cs { cmd } => r1cs::run(cmd),
        Cmd::Wtns { cmd } => wtns::run(cmd),
        Cmd::File { cmd } => file::run(cmd),
        Cmd::Bench(args) => bench::run(args).map(|()| 0),
        Cmd::Trace {
            zkey,
            witness,
            backend,
            out,
        } => trace::run(&zkey, &witness, backend, out.as_deref()),
        #[cfg(feature = "cuda")]
        Cmd::FftBench(args) => snarkrs_cli::fftbench::run(args).map(|()| 0),
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_cli::CeremonySeam;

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
