//! The command line's dispatch: snarkjs' line normalised, parsed by clap and run, with
//! snarkjs' exit codes. `main.rs` is [`run`] on the process's arguments.

use std::ffi::OsString;
use std::path::PathBuf;

use crate::commands::file::{self, FileCmd};
use crate::commands::gnark::{self, GnarkCmd};
use crate::commands::groth16::{self, Groth16Cmd};
use crate::commands::ptau::{self, PtauCmd};
use crate::commands::r1cs::{self, R1csCmd};
use crate::commands::trace;
use crate::commands::wtns::{self, WtnsCmd};
use crate::commands::zkey::{self, ZkeyCmd};
use crate::{
    bench,
    cli::{self, Parsed},
    log, speed, BackendKind,
};
use anyhow::Result;
use clap::builder::styling::{AnsiColor, Effects, Style, Styles};
use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};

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
    about = "A drop-in for the snarkjs 0.8.1 command line: Groth16 on BN254 and BLS12-381",
    disable_help_subcommand = true,
    styles = STYLES
)]
pub(crate) struct Cli {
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
    /// Compare this machine's CPU and GPU, and suggest a backend for each phase.
    ///
    /// Operations a second of the arithmetic and of the kernels the commands run, for each
    /// curve, then where to run phase 1, phase 2 and proving. The commands' times are kept
    /// for `--backend auto`, which picks by them on this machine; no other `--backend`
    /// changes. `--no-save` keeps nothing. Figures of an earlier run stay over rougher ones,
    /// so a run on a busy machine does not undo one on an idle machine.
    ///
    /// Both curves and one GPU take a minute or two on a busy laptop and less on an idle
    /// one, a few seconds more the first time, when shaders compile. Most of it is
    /// `--seconds` for each backend on each of 23 measurements a curve; the rest finds the
    /// sizes, writes a few hundred MB to the temporary directory, removed after, and starts
    /// processes to time a start. `-v` prints where it went.
    Speed(speed::Args),
    /// gnark v0.14's Groth16 keys, proofs and witnesses: prove, verify, solve and convert.
    ///
    /// On BN254 and BLS12-381, found from the files. The other files here are snarkjs' own,
    /// for the other commands. A circuit that calls api.Commit (BSB22 commitments) is refused
    /// everywhere, as are files of another gnark version or curve.
    #[command(after_long_help = gnark::FILES)]
    Gnark {
        #[command(subcommand)]
        cmd: GnarkCmd,
    },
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
        #[arg(long, value_parser = crate::backend_kinds(), default_value_t = BackendKind::Cpu)]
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
    FftBench(crate::fftbench::Args),
}

impl Cmd {
    /// `--threads`, of the commands that have it.
    fn threads(&self) -> Option<usize> {
        match self {
            Cmd::Groth16 {
                cmd: Groth16Cmd::Prove { opts, .. } | Groth16Cmd::Fullprove { opts, .. },
            } => opts.threads,
            Cmd::Bench(args) => args.threads,
            Cmd::Gnark {
                cmd: GnarkCmd::Prove { opts, .. },
            } => opts.threads,
            _ => None,
        }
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
             dashes.\n\n\
             A ceremony command that takes a while says how far it is on stderr. \
             SNARKRS_NO_PROGRESS=1 turns that off.",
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

/// The `snarkrs` command line on `args`, `args[0]` being the program name, returning the
/// exit code: 0, 1 for a failure or a verdict that does not verify, 99 for bad usage.
///
/// A one-proof `groth16 prove` or `fullprove` on macOS re-executes the current process
/// without malloc's large cache (`snarkrs_groth16::malloc`), with the process's own
/// arguments, so this is for a process that is the command line. A host that runs it
/// in-process takes [`run_embedded`].
pub fn run<I: IntoIterator<Item = OsString>>(args: I) -> u8 {
    dispatch(args, true)
}

/// [`run`] without the re-exec, for a process that runs the command line among other work,
/// as often as it likes: `--threads N` is a pool for that command alone, where [`run`] sizes
/// the process's. What a GPU backend runs on threads of its own beside the device is still on
/// the process's pool.
pub fn run_embedded<I: IntoIterator<Item = OsString>>(args: I) -> u8 {
    dispatch(args, false)
}

fn dispatch<I: IntoIterator<Item = OsString>>(args: I, own_process: bool) -> u8 {
    // Every command, before any secret is read: an entropy string, a contribution's key, a
    // witness or the random check's scalars.
    no_core_dumps();
    if own_process {
        crate::interrupt::ours();
    }
    // A `+adx,+bmi2` build runs mulx everywhere; say so instead of dying on SIGILL.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "adx",
        target_feature = "bmi2"
    ))]
    if !crate::cpu_has_adx_bmi2() {
        log::error(
            "this snarkrs build needs a CPU with ADX and BMI2 (Intel Broadwell, AMD Zen or newer)",
        );
        return 1;
    }
    let mut cmd = command();
    let line = match cli::normalise(args) {
        Parsed::Clap(line) => line,
        Parsed::Help { long } => {
            let _ = match long {
                true => cmd.print_long_help(),
                false => cmd.print_help(),
            };
            return 0;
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
            return 1;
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
                true => BAD_USAGE,
                false => 0,
            };
        }
    };
    log::set_verbose(cli.verbose);
    // One proof and exit, so there is nothing for the cache to be reused by. Not `bench`,
    // whose warm loop is a long-lived prover and would fault its buffers in on every rep.
    // fullprove's native witness binary inherits the setting, as `snarkrs-csp-mem`'s does.
    // A prove from a key under `SMALL_KEY_BYTES` skips it: the exec is a second process
    // start, 3.5 ms on the M2 Max, and on such a key the cache costs no max RSS at all.
    let reexec = own_process
        && match &cli.cmd {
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
    let ran = match cli.cmd.threads() {
        // 0 is left for the command to refuse.
        Some(n) if !own_process && n > 0 => crate::on_threads(n, || run_cmd(cli.cmd)),
        _ => run_cmd(cli.cmd),
    };
    match ran {
        Ok(code) => code,
        Err(e) => {
            log::error(format!("{e:#}"));
            1
        }
    }
}

/// Runs one command. `Ok(1)` is a verdict: a proof or a file that does not verify.
fn run_cmd(cmd: Cmd) -> Result<u8> {
    match cmd {
        Cmd::Powersoftau { cmd } => ptau::run(cmd),
        Cmd::Groth16 { cmd } => groth16::run(cmd),
        Cmd::Zkey { cmd } => zkey::run(cmd),
        Cmd::R1cs { cmd } => r1cs::run(cmd),
        Cmd::Wtns { cmd } => wtns::run(cmd),
        Cmd::File { cmd } => file::run(cmd),
        Cmd::Bench(args) => bench::run(args).map(|()| 0),
        Cmd::Speed(args) => speed::run(args).map(|()| 0),
        Cmd::Gnark { cmd } => gnark::run(cmd),
        Cmd::Trace {
            zkey,
            witness,
            backend,
            out,
        } => trace::run(&zkey, &witness, backend, out.as_deref()),
        #[cfg(feature = "cuda")]
        Cmd::FftBench(args) => crate::fftbench::run(args).map(|()| 0),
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
    use crate::CeremonySeam;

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
                let e = backend_error(run_cmd(cli.cmd));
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

    /// A host runs `--threads N` as often as it likes, each on a pool of that size, with the
    /// process's own pool in use before, between and after.
    #[test]
    fn an_embedded_command_takes_its_own_thread_count_every_time() {
        use snarkrs_field::Bn254;
        let global = rayon::current_num_threads();
        assert_eq!(rayon::broadcast(|_| ()).len(), global);
        for n in [2, 1, 3, 2] {
            let size = || -> Result<_> {
                crate::set_threads(n)?;
                Ok((
                    rayon::current_num_threads(),
                    crate::HostInfo::detect().cores,
                ))
            };
            assert_eq!(crate::on_threads(n, size).unwrap(), (n, n));
        }
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/fixtures/multiplier"
        );
        let dir = std::env::temp_dir().join(format!("snarkrs-embedded-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (proof, public) = (dir.join("proof.json"), dir.join("public.json"));
        let run = |command: &str, files: &[&str], threads: &str| {
            let files = files.iter().map(|f| format!("{fixture}/{f}").into());
            let line = ["snarkrs", "groth16", command].map(OsString::from);
            let line = line.into_iter().chain(files);
            let out = [&proof, &public].map(|p| p.clone().into_os_string());
            let flags = ["--threads", threads].map(OsString::from);
            run_embedded(line.chain(out).chain(flags))
        };
        let vk = snarkrs_formats::VerifyingKey::<Bn254>::from_json(
            format!("{fixture}/verification_key.json").as_ref(),
        )
        .unwrap();
        for threads in ["2", "1", "3", "2"] {
            for (command, files) in [
                ("prove", &["circuit.zkey", "witness.wtns"][..]),
                ("fullprove", &["input.json", "circuit.wasm", "circuit.zkey"]),
            ] {
                if command == "fullprove" && !cfg!(feature = "witness-wasm") {
                    continue;
                }
                assert_eq!(run(command, files, threads), 0, "{command} {threads}");
                let public = crate::json::read_public(&public).unwrap();
                let proof = crate::json::read_proof(&proof).unwrap();
                snarkrs_groth16::verify::verify(&vk, &public, &proof).unwrap();
            }
            std::fs::remove_file(&proof).unwrap();
        }
        assert_eq!(run("prove", &["circuit.zkey", "witness.wtns"], "0"), 1);
        assert_eq!(rayon::current_num_threads(), global);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
