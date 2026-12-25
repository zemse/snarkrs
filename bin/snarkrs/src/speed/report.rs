//! What `speed` prints: the table as its rows come in, the suggestions after it, and the
//! same as JSON.

use serde_json::{json, Map, Value};
use snarkrs_field::CurveId;

use super::measure::{Command, Row, Times, Took};
use super::suggest::{self, Pick};
use super::Engine;
use crate::{log, BackendKind};

/// Widths of the first column and of a rate's.
const NAME: usize = 24;
const CELL: usize = 12;

/// What a backend took to open each engine here and takes a process of its own.
type Open<'a> = [(BackendKind, &'a Vec<(Engine, f64, Took)>)];

/// One curve's rates.
pub struct Table {
    curve: CurveId,
    /// The CPU, then the GPUs.
    kinds: Vec<BackendKind>,
    rows: Vec<Row>,
    /// Whether to print each row as it comes.
    print: bool,
}

impl Table {
    pub fn new(curve: CurveId, kinds: Vec<BackendKind>, print: bool) -> Self {
        let table = Table {
            curve,
            kinds,
            rows: Vec::new(),
            print,
        };
        let rates = table.kinds.iter().map(|k| k.as_str().to_string());
        let ratios = table.gpus().map(|k| format!("{}/cpu", k.as_str()));
        let cells: Vec<String> = rates.chain(ratios).collect();
        if print {
            log::info(format!("\n{curve}"));
            log::info(line("operations a second", "size", &cells, ""));
        }
        table
    }

    fn gpus(&self) -> impl Iterator<Item = BackendKind> + '_ {
        self.kinds[1..].iter().copied()
    }

    pub fn row(&self, name: &str) -> Option<&Row> {
        self.rows.iter().find(|r| r.name == name)
    }

    pub fn push(&mut self, row: Row) {
        let rates = self.kinds.iter().map(|k| {
            let mark = if row.beside.contains(k) { "+" } else { " " };
            row.rate(*k).map_or(String::new(), |x| si(x) + mark)
        });
        let ratios = self.gpus();
        let ratios = ratios.map(|k| row.ratio(k).map_or(String::new(), |r| r.cell()));
        let cells: Vec<String> = rates.chain(ratios).collect();
        let size = row.power.map_or(String::new(), |p| format!("2^{p}"));
        if self.print {
            log::info(line(row.name, &size, &cells, row.unit));
        }
        self.rows.push(row);
    }
}

fn line(name: &str, size: &str, cells: &[String], unit: &str) -> String {
    let cells: String = cells.iter().map(|c| format!("{c:>CELL$}")).collect();
    let line = format!("{name:NAME$} {size:>5} {cells}  {unit}");
    line.trim_end().to_string()
}

/// Everything after the table: its legend, the opening times, the suggestions at `power`
/// and the notes.
pub fn print(table: &Table, open: &Open, commands: &[Command], notes: &[String], power: u32) {
    if table
        .rows
        .iter()
        .any(|r| r.times.iter().any(|t| r.beside.contains(&t.0)))
    {
        log::info(
            "+ the GPU and the CPU together, as that backend runs it; so too in the suggestions",
        );
    }
    if !open.is_empty() {
        log::info("ms for a process to start and open its device (and to open it here):");
    }
    for (kind, engines) in open {
        let each: Vec<String> = (engines.iter())
            .map(|(engine, here, start)| {
                let (here, start) = (here * 1e3, start.seconds * 1e3);
                format!("{} {start:.0} ({here:.0})", engine.as_str())
            })
            .collect();
        log::info(format!("  {:6} {}", kind.as_str(), each.join(", ")));
    }
    log::info(format!(
        "\n{} suggestions at 2^{power}, a ptau's power or a circuit's domain",
        table.curve
    ));
    for phase in phases(commands) {
        let of: Vec<&Command> = commands.iter().filter(|c| c.phase == phase).collect();
        let picks: Vec<Pick> = of.iter().map(|c| c.pick(power)).collect();
        let open = |c: &&Command| c.speedup(power).is_some_and(|by| by.open());
        let open = of.iter().any(open);
        log::info(format!("{phase}: {}", verdict(&picks, open)));
        for (c, pick) in of.iter().zip(&picks) {
            let line = format!("  {:27} {}", c.timed.name(), describe(c, pick, power));
            log::info(line.trim_end());
        }
    }
    // What `likely` and a range say of the runs, where there was one.
    if commands
        .iter()
        .any(|c| c.speedup(power).is_some_and(|s| s.rough()))
    {
        log::info(
            "A range, `or more` and `likely` are as much as the runs show: they were scaled, \
             disagreed\nor had not every core. --seconds 1 on an idle machine says more.",
        );
    }
    // tornado's, on an M2 Max: 0.57 s on the CPU against 0.74 on Metal at 2^15.
    log::info(
        "The circuit is synthetic, in the shape of a join-split's. One whose coefficients are \
         nearly\nall 1 leaves setup few ladders, and the CPU may win it there.",
    );
    for note in notes {
        log::info(format!("note: {note}"));
    }
}

/// A phase in a word: the backend all of its commands can take, or that there is none.
/// `open` when the runs of one of them leave its side open.
fn verdict(picks: &[Pick], open: bool) -> String {
    match suggest::agree(picks).as_slice() {
        [] => "by command".to_string(),
        all if open => format!("likely {}", suggest::names(all)),
        all => suggest::names(all),
    }
}

/// [`print`] and the table as JSON.
pub fn json(
    table: &Table,
    open: &Open,
    commands: &[Command],
    notes: &[String],
    power: u32,
) -> Value {
    let by_kind = |values: Vec<(BackendKind, f64)>| -> Map<String, Value> {
        let each = values.iter().map(|(k, x)| (k.as_str().into(), json!(x)));
        each.collect()
    };
    let seconds = |times: &Times| by_kind(times.iter().map(|t| (t.0, t.1.seconds)).collect());
    let names =
        |kinds: &[BackendKind]| -> Vec<&str> { kinds.iter().map(BackendKind::as_str).collect() };
    let rates = table.rows.iter().map(|r| {
        let kinds = r.times.iter().map(|t| t.0);
        let beside: Vec<BackendKind> = kinds.clone().filter(|k| r.beside.contains(k)).collect();
        let rates = kinds.filter_map(|k| Some((k, r.rate(k)?))).collect();
        json!({
            "name": r.name,
            "power": r.power,
            "unit": if r.unit.is_empty() { "operations" } else { r.unit },
            "per_second": by_kind(rates),
            "with_cpu": names(&beside),
        })
    });
    let open = open.iter().map(|(kind, engines)| {
        let each = engines.iter().map(|(engine, here, start)| {
            let times = json!({ "process": start.seconds, "here": here });
            (engine.as_str().to_string(), times)
        });
        (kind.as_str().to_string(), Value::Object(each.collect()))
    });
    let suggestions = commands.iter().map(|c| {
        let pick = c.pick(power);
        let speedup = c.speedup(power);
        let runs = c.runs.iter();
        let runs = runs.map(|(p, times)| json!({ "power": p, "seconds": seconds(times) }));
        json!({
            "phase": c.phase,
            "command": c.timed.name(),
            "backends": names(&pick.kinds()),
            "speedup": speedup.map(|s| s.by),
            "speedup_range": speedup.map(|s| [s.low, s.high]),
            "seconds": by_kind(c.times(power)),
            "gpu_from_power": c.crossover(power).and_then(|from| from.1),
            "runs": runs.collect::<Vec<_>>(),
        })
    });
    json!({
        "curve": table.curve.snarkjs_name(),
        "backends": names(&table.kinds),
        "rates": rates.collect::<Vec<_>>(),
        "open_seconds": Value::Object(open.collect()),
        "suggestions": suggestions.collect::<Vec<_>>(),
        "notes": notes,
    })
}

/// The phases of `commands`, in order.
fn phases(commands: &[Command]) -> Vec<&'static str> {
    let mut phases: Vec<_> = commands.iter().map(|c| c.phase).collect();
    phases.dedup();
    phases
}

/// `metal 2.9x  --backend metal  metal from about 2^13; run at 2^12 and 2^15`.
fn describe(c: &Command, pick: &Pick, power: u32) -> String {
    let verdict = match pick {
        Pick::Faster(..) => match c.speedup(power) {
            Some(by) if !by.open() => format!("{} {}", pick.name(), by.text()),
            _ => format!("likely {}", pick.name()),
        },
        Pick::Even(_) => format!("either, {}", pick.name()),
        Pick::Alone => "cpu, the only one".to_string(),
    };
    let flag = match pick {
        Pick::Faster(kinds, _) if c.flag => format!("--backend {}", kinds[0].as_str()),
        _ => String::new(),
    };
    let from = match c.crossover(power) {
        None => String::new(),
        Some((kind, None)) => format!("{} no faster at any size; ", kind.as_str()),
        Some((kind, Some(p))) if p == *suggest::POWERS.start() => {
            format!("{} at every size; ", kind.as_str())
        }
        Some((kind, Some(p))) => format!("{} from about 2^{p}; ", kind.as_str()),
    };
    let how = match c.runs.as_slice() {
        [(small, _), (large, _)] if *large == power => format!("run at 2^{small} and 2^{large}"),
        [(small, _), (large, _)] => format!("run at 2^{small} and 2^{large}, scaled"),
        _ => "from the group FFT's rates".to_string(),
    };
    format!("{verdict:22} {flag:16} {from}{how}")
}

/// Three figures and a prefix: `41.2 M`.
fn si(x: f64) -> String {
    let (scale, prefix) = match x {
        x if x >= 1e9 => (1e9, "G"),
        x if x >= 1e6 => (1e6, "M"),
        x if x >= 1e3 => (1e3, "k"),
        _ => (1.0, ""),
    };
    let x = x / scale;
    let digits = match x {
        x if x >= 99.95 => 0,
        x if x >= 9.995 => 1,
        _ => 2,
    };
    format!("{x:.digits$} {prefix}").trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use BackendKind::{Cpu, Metal};

    #[test]
    fn rates_have_three_figures_and_a_prefix() {
        for (x, want) in [
            (0.5, "0.50"),
            (12.34, "12.3"),
            (999.4, "999"),
            (1234.0, "1.23 k"),
            (45_678.0, "45.7 k"),
            (6.54e8, "654 M"),
            (3.0e9, "3.00 G"),
        ] {
            assert_eq!(si(x), want);
        }
    }

    /// A command that takes the CPU `cpu(p)` seconds and Metal `metal(p)`.
    fn command(cpu: fn(u32) -> f64, metal: fn(u32) -> f64) -> Command {
        Command {
            phase: "phase 1",
            timed: crate::profile::Timed::PtauContribute,
            flag: true,
            runs: vec![(12, vec![]), (15, vec![])],
            sure: vec![(Cpu, 1.0), (Metal, 1.0)],
            at: vec![(Cpu, Box::new(cpu)), (Metal, Box::new(metal))],
        }
    }

    #[test]
    fn a_suggestion_names_the_flag_the_size_and_where_it_was_run() {
        let work = |p: u32| f64::from(1u32 << p);
        let gpu = command(work, |p| 5000.0 + f64::from(1u32 << p) / 4.0);
        let line = describe(&gpu, &gpu.pick(15), 15);
        assert!(line.starts_with("metal 2.5x"), "{line}");
        assert!(line.contains("--backend metal"), "{line}");
        assert!(line.contains("metal from about 2^13; run at 2^12 and 2^15"));
        assert!(!line.contains("scaled"), "{line}");
        // Scaled three doublings past the runs, it is a range.
        let line = describe(&gpu, &gpu.pick(18), 18);
        assert!(line.starts_with("metal 2.8x to 4.9x"), "{line}");
        assert!(line.ends_with("scaled"), "{line}");

        let cpu = command(work, |p| 2.0 * f64::from(1u32 << p));
        let line = describe(&cpu, &cpu.pick(15), 15);
        assert!(line.starts_with("cpu 2.0x") && line.contains("--backend cpu"));
        assert!(line.contains("metal no faster at any size"), "{line}");

        // Runs that had a quarter of the cores say which side at most, and not always that.
        let busy = |gpu| Command {
            sure: vec![(Cpu, 0.25), (Metal, 0.8)],
            ..command(work, gpu)
        };
        let far = busy(|p| f64::from(1u32 << p) / 12.0);
        let line = describe(&far, &far.pick(15), 15);
        assert!(line.starts_with("metal 3.0x or more"), "{line}");
        let near = busy(|p| f64::from(1u32 << p) / 2.0);
        let line = describe(&near, &near.pick(15), 15);
        assert!(line.starts_with("likely metal ") && line.contains("--backend metal"));

        // Even is said so, with no flag to pass.
        let even = command(work, |p| 1.05 * f64::from(1u32 << p));
        let line = describe(&even, &even.pick(15), 15);
        assert!(line.starts_with("either, cpu or metal"), "{line}");
        assert!(!line.contains("--backend"), "{line}");
    }

    #[test]
    fn a_phase_is_named_only_when_its_commands_agree() {
        let (gpu, cpu) = (Pick::Faster(vec![Metal], 3.0), Pick::Faster(vec![Cpu], 1.5));
        let both = [gpu.clone(), gpu.clone()];
        assert_eq!(verdict(&both, false), "metal");
        assert_eq!(verdict(&both, true), "likely metal");
        assert_eq!(verdict(&[gpu, cpu], false), "by command");
    }
}
