//! `snarkrs speed`: what this machine's CPU and each GPU backend do a second, and where to
//! run each phase. Named after `openssl speed`.
//!
//! Three parts a curve:
//!
//! * **Operations** ([`ops`]): the field and curve arithmetic alone, on every core. A GPU
//!   cell is filled where setup's product kernel measures it and blank elsewhere: the other
//!   operations have no kernel of their own, only ones they are part of.
//! * **Kernels**: the engines behind the commands, called as the commands call them, with
//!   the transfers to the device and back in the time.
//! * **Suggestions** ([`suggest`]): from the commands themselves, run whole in this process
//!   on files of [`synth`]'s at two sizes and scaled to `--power`, with what a process of
//!   its own takes to start and open the device added ([`Engine::start`]). `powersoftau
//!   prepare phase2` alone is worked out from its kernel, since the sizes a second allows
//!   are not the ones a device is for.
//!
//! A rate is the best of the runs that fit in `--seconds`, two at least, and the backends
//! take turns, so what else the machine does falls on all of them ([`measure`]). A speedup is
//! given as closely as the runs agreed and had the cores to themselves
//! ([`suggest::Range`]). `-v` says where the time went ([`clock`]).
//! A GPU backend is rarely the GPU alone: several commands give the CPU a share of the work,
//! and the table marks the rates where both ran ([`report`]).

mod clock;
mod measure;
mod ops;
mod report;
mod suggest;
mod synth;

use std::time::Instant;

use anyhow::Result;
use serde_json::json;
use snarkrs_field::{bls12_381::Bls12_381, Bn254, CurveId};

use crate::{cli, log, progress, BackendKind, CeremonyKind};
use measure::{Session, Took};
use ops::SpeedCurve;

#[derive(clap::Args, Debug)]
pub struct Args {
    /// bn128 (also bn254, alt_bn128), bls12381 or all.
    #[arg(long, value_name = "CURVE", default_value = "all", value_parser = curves)]
    pub curve: Curves,
    /// Seconds each backend gets for each measurement, twice or three times at least one
    /// run. 1 is steadier, runs the commands at larger sizes and takes three times as long.
    #[arg(long, value_name = "N", default_value_t = 0.25, value_parser = seconds)]
    pub seconds: f64,
    /// The backends to compare with the CPU, comma separated. Default: every one this
    /// binary has that opens.
    #[arg(long, value_enum, value_name = "LIST", value_delimiter = ',')]
    pub backend: Vec<BackendKind>,
    /// log2 of the size to suggest for: a ptau's power, a circuit's domain.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 16,
        value_parser = clap::value_parser!(u32).range(10..=28)
    )]
    pub power: u32,
    /// Print one JSON object instead of the tables.
    #[arg(long)]
    pub json: bool,
    /// Open one engine of the first `--backend` on `--curve` and exit: what the parent
    /// `speed` times to know what a command pays before it starts.
    #[arg(long, value_enum, hide = true)]
    pub open: Option<Engine>,
}

/// The engine behind a command, by what the table of opening times calls it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Engine {
    Prove,
    Contribute,
    Prepare,
    Setup,
}

impl Engine {
    const ALL: [Engine; 4] = [
        Engine::Prove,
        Engine::Contribute,
        Engine::Prepare,
        Engine::Setup,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Engine::Prove => "prove",
            Engine::Contribute => "contribute",
            Engine::Prepare => "prepare",
            Engine::Setup => "setup",
        }
    }

    /// Opens it and drops it.
    fn open<C: SpeedCurve>(self, kind: BackendKind) -> Result<()> {
        let cer = ceremony(kind);
        match self {
            Engine::Prove => match C::one_pass(kind, false)? {
                Some(_) => {}
                None => drop(C::backend(kind, false)?),
            },
            Engine::Contribute => drop(C::key_scale(cer)?),
            Engine::Prepare => drop(C::group_fft(cer)?),
            Engine::Setup => C::ready(C::msm(cer)?.as_ref()),
        }
        Ok(())
    }

    /// Seconds a process of its own takes to start and open it on `kind`, the best of two
    /// that agree or of five, the shaders compiled and in the system's cache: this process
    /// has opened it.
    /// `None` where this is not the `snarkrs` binary and starting it would run another
    /// program, as in a host that embeds the command line.
    fn start(self, curve: CurveId, kind: BackendKind) -> Option<Took> {
        let exe = std::env::current_exe().ok()?;
        if exe.file_stem()? != "snarkrs" {
            return None;
        }
        let run = || {
            let start = Instant::now();
            let status = std::process::Command::new(&exe)
                .args(["speed", "--curve", curve.snarkjs_name()])
                .args(["--backend", kind.as_str(), "--open", self.as_str()])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .ok()?;
            status.success().then(|| start.elapsed().as_secs_f64())
        };
        let mut runs = vec![run()?, run()?];
        while runs.len() < 5 && measure::agreement(&runs) < 0.9 {
            runs.push(run()?);
        }
        Some(Took::best(&runs))
    }
}

/// `--curve`: one, or every one there is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curves {
    All,
    One(CurveId),
}

fn curves(name: &str) -> Result<Curves> {
    match name.eq_ignore_ascii_case("all") {
        true => Ok(Curves::All),
        false => cli::check_curve(name).map(Curves::One),
    }
}

fn seconds(text: &str) -> Result<f64, String> {
    match text.parse() {
        Ok(s) if (0.001..=3600.0).contains(&s) => Ok(s),
        _ => Err("not a number of seconds from 0.001 to 3600".into()),
    }
}

/// The CPU, which everything is held against, then what `--backend` names or, without it,
/// what this binary was built with.
fn wanted(named: &[BackendKind]) -> Vec<BackendKind> {
    use BackendKind::{Cpu, Cuda, Metal, Wgpu};
    let built = [
        (Metal, cfg!(all(feature = "metal", target_os = "macos"))),
        (Cuda, cfg!(feature = "cuda")),
        (Wgpu, cfg!(feature = "wgpu")),
    ];
    let gpus = built.into_iter().filter(|&(kind, built)| match named {
        [] => built,
        _ => named.contains(&kind),
    });
    std::iter::once(Cpu).chain(gpus.map(|(k, _)| k)).collect()
}

pub fn run(args: Args) -> Result<()> {
    if let (Some(engine), Some(&kind)) = (args.open, args.backend.first()) {
        return match args.curve {
            Curves::One(CurveId::Bls12_381) => engine.open::<Bls12_381>(kind),
            _ => engine.open::<Bn254>(kind),
        };
    }
    let kinds = wanted(&args.backend);
    let threads = rayon::current_num_threads();
    let load = load_average();
    if let Some(load) = load.filter(|l| *l > threads as f64 / 2.0) {
        log::warn(format!(
            "the machine is busy (load average {load:.1} over {threads} threads): the CPU's \
             rates come out low, and the suggestions with them lean to the GPU"
        ));
    }
    if !args.json {
        log::info(format!(
            "{threads} CPU threads, {} s a measurement, the best run of each",
            args.seconds
        ));
    }
    let ids = match args.curve {
        Curves::All => CurveId::ALL.to_vec(),
        Curves::One(id) => vec![id],
    };
    let reports = progress::report(|progress| {
        let curve = |id: &CurveId| {
            progress.phase(&format!("measuring {id}"), Some(measure::STEPS));
            match id {
                CurveId::Bn254 => Session::<Bn254>::run(&args, &kinds, progress),
                CurveId::Bls12_381 => Session::<Bls12_381>::run(&args, &kinds, progress),
            }
        };
        ids.iter().map(curve).collect::<Result<Vec<_>>>()
    })?;
    if args.json {
        let report = json!({
            "threads": threads,
            "load_average": load,
            "seconds": args.seconds,
            "power": args.power,
            "curves": reports,
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    Ok(())
}

/// The one-minute load average, where there is one.
fn load_average() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut load = [0f64; 1];
        // SAFETY: `load` has room for the one sample asked for.
        if unsafe { libc::getloadavg(load.as_mut_ptr(), 1) } == 1 {
            return Some(load[0]);
        }
    }
    None
}

fn ceremony(kind: BackendKind) -> CeremonyKind {
    match kind {
        BackendKind::Cpu => CeremonyKind::Cpu,
        BackendKind::Wgpu => CeremonyKind::Wgpu,
        BackendKind::Metal => CeremonyKind::Metal,
        BackendKind::Cuda => CeremonyKind::Cuda,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: Args,
    }

    fn parse(line: &str) -> Result<Args, clap::Error> {
        let words = std::iter::once("speed").chain(line.split_whitespace());
        Line::try_parse_from(words).map(|l| l.args)
    }

    #[test]
    fn the_defaults_are_every_curve_for_a_quarter_second_a_measurement() {
        let args = parse("").unwrap();
        assert_eq!(args.curve, Curves::All);
        assert_eq!((args.seconds, args.power, args.json), (0.25, 16, false));
        assert!(args.backend.is_empty());
    }

    #[test]
    fn arguments_parse_as_the_other_commands_spell_them() {
        let args = parse("--curve BLS12-381 --backend cpu,metal --seconds 0.2 --power 20 --json");
        let args = args.unwrap();
        assert_eq!(args.curve, Curves::One(CurveId::Bls12_381));
        assert_eq!(args.backend, [BackendKind::Cpu, BackendKind::Metal]);
        assert_eq!((args.seconds, args.power, args.json), (0.2, 20, true));
        for name in ["bn128", "bn254", "alt_bn128"] {
            let args = parse(&format!("--curve {name}")).unwrap();
            assert_eq!(args.curve, Curves::One(CurveId::Bn254), "{name}");
        }
        for bad in [
            "--curve secp256k1",
            "--seconds 0",
            "--seconds nan",
            "--seconds soon",
            "--power 9",
            "--power 29",
            "--backend opencl",
            "--backend auto",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_cpu_is_always_measured_and_first() {
        use BackendKind::{Cpu, Cuda, Metal, Wgpu};
        assert_eq!(wanted(&[Cpu]), [Cpu]);
        assert_eq!(wanted(&[Wgpu]), [Cpu, Wgpu]);
        assert_eq!(wanted(&[Cuda, Metal, Cpu]), [Cpu, Metal, Cuda]);
        assert_eq!(wanted(&[])[0], Cpu);
        assert_eq!(wanted(&[]).contains(&Wgpu), cfg!(feature = "wgpu"));
    }

    #[derive(Default)]
    struct Steps(std::sync::atomic::AtomicU64);

    impl snarkrs_ceremony::progress::Progress for Steps {
        fn phase(&self, _: &str, _: Option<u64>) {}
        fn advance(&self, steps: u64) {
            self.0
                .fetch_add(steps, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Every measurement, on the CPU alone, for as short as each allows.
    #[test]
    fn a_very_short_run_measures_and_suggests() {
        let args = parse("--curve bn128 --backend cpu --seconds 0.001 --power 10 --json");
        let args = args.unwrap();
        let steps = Steps::default();
        let report = Session::<Bn254>::run(&args, &[BackendKind::Cpu], &steps).unwrap();
        assert_eq!(steps.0.into_inner(), measure::STEPS);
        assert_eq!(report["curve"], "bn128");
        let rates = report["rates"].as_array().unwrap();
        assert!(rates.len() > 10);
        for row in rates {
            assert!(row["per_second"]["cpu"].as_f64().unwrap() > 0.0, "{row}");
        }
        let suggestions = report["suggestions"].as_array().unwrap();
        assert_eq!(suggestions.len(), 6);
        for s in suggestions {
            assert_eq!(s["backends"], json!(["cpu"]), "{s}");
            assert!(s["seconds"]["cpu"].as_f64().unwrap() > 0.0, "{s}");
            assert_eq!(s["speedup"], json!(null), "{s}");
        }
    }
}
