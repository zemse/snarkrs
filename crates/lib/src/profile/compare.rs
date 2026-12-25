//! Which backend times say is the faster one, and how far they can be trusted: what
//! `snarkrs speed` suggests by and [`Entry::verdict`](super::Entry::verdict) decides by.

use crate::BackendKind;

/// Two times this close are called even: a rate moves by as much between two runs.
pub const EVEN: f64 = 1.10;

/// How many times faster one side is than the other, and what the runs allow it to be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub low: f64,
    pub by: f64,
    pub high: f64,
}

impl Range {
    /// Of a side that took `slow` seconds over one that took `fast`. The second of each is
    /// how sure its time is: the least an idle machine may take, as a share of it, 1 when
    /// the runs agree and had every core. `margin` is how far the way both were carried to
    /// this size may be off.
    pub fn of(slow: (f64, f64), fast: (f64, f64), margin: f64) -> Range {
        let by = slow.0 / fast.0;
        Range {
            low: by * slow.1 / margin,
            by,
            high: by / fast.1 * margin,
        }
    }

    /// Whether the runs support a figure rather than a range.
    fn close(&self) -> bool {
        self.high <= 1.25 * self.low
    }

    /// Whether they support a range or less.
    pub fn rough(&self) -> bool {
        !self.close()
    }

    /// Whether they leave open which side is faster, or that it matters.
    pub fn open(&self) -> bool {
        self.low <= EVEN
    }

    /// `2.9x`, `2.1x to 3.8x` or `2.1x or more`; empty when even the side is open.
    pub fn text(&self) -> String {
        if self.open() {
            String::new()
        } else if self.close() {
            format!("{:.1}x", self.by)
        } else if self.high <= 2.0 * self.low {
            format!("{:.1}x to {:.1}x", self.low, self.high)
        } else {
            format!("{:.1}x or more", self.low)
        }
    }

    /// For the table: `2.93x`, or `~3x` where the runs do not support more.
    pub fn cell(&self) -> String {
        match self.by {
            by if self.close() => format!("{by:.2}x"),
            by if by < 2.0 => format!("~{by:.1}x"),
            by if by < 10.0 => format!("~{by:.0}x"),
            by => format!("~{:.0}x", (by / 10.0).round() * 10.0),
        }
    }
}

/// How far a time carried to `power` may be off, from the largest power that `ran`, `None`
/// for one worked out from its kernel: a tenth for each doubling past what ran. The model
/// was within a quarter of most real runs of prepare phase2.
pub fn margin(ran: Option<u32>, power: u32) -> f64 {
    match ran {
        Some(ran) => 1.1f64.powi(power.saturating_sub(ran) as i32),
        None => 1.25,
    }
}

/// How much faster [`Pick::of`]'s side is than the best on the other, `None` without one.
/// The third of `times` is how sure each is, as [`Range::of`] takes it.
pub fn speedup(times: &[(BackendKind, f64, f64)], margin: f64) -> Option<Range> {
    let seconds: Vec<_> = times.iter().map(|t| (t.0, t.1)).collect();
    let Pick::Faster(kinds, _) = Pick::of(&seconds) else {
        return None;
    };
    let cpu = kinds.contains(&BackendKind::Cpu);
    let fastest = |cpu: bool| {
        let times = times.iter().filter(|t| (t.0 == BackendKind::Cpu) == cpu);
        let fastest = times.min_by(|a, b| a.1.total_cmp(&b.1))?;
        Some((fastest.1, fastest.2))
    };
    Some(Range::of(fastest(!cpu)?, fastest(cpu)?, margin))
}

/// Where to run something, from each backend's seconds.
#[derive(Clone, Debug, PartialEq)]
pub enum Pick {
    /// These, one unless GPUs tie, and how many times faster the fastest is than the best on
    /// the other side: a GPU than the CPU, the CPU than the best GPU.
    Faster(Vec<BackendKind>, f64),
    /// These are within [`EVEN`] of the fastest, the CPU among them.
    Even(Vec<BackendKind>),
    /// Only the CPU was timed.
    Alone,
}

impl Pick {
    /// `times` has the CPU's, and a backend that was not timed is not in it.
    pub fn of(times: &[(BackendKind, f64)]) -> Pick {
        let fastest = |cpu: bool| {
            times
                .iter()
                .filter(|(k, _)| (*k == BackendKind::Cpu) == cpu)
                .min_by(|a, b| a.1.total_cmp(&b.1))
        };
        let (Some(&(_, cpu)), Some(&(_, gpu))) = (fastest(true), fastest(false)) else {
            return Pick::Alone;
        };
        let even = |t: f64| t <= EVEN * cpu.min(gpu);
        let kinds = times.iter().filter(|&&(_, t)| even(t)).map(|&(k, _)| k);
        let kinds = kinds.collect();
        match (even(cpu), even(gpu)) {
            (true, true) => Pick::Even(kinds),
            _ => Pick::Faster(kinds, cpu.max(gpu) / cpu.min(gpu)),
        }
    }

    /// The backends it leaves open, for a phase of several commands to agree on.
    pub fn kinds(&self) -> Vec<BackendKind> {
        match self {
            Pick::Faster(kinds, _) | Pick::Even(kinds) => kinds.clone(),
            Pick::Alone => vec![BackendKind::Cpu],
        }
    }

    /// `metal`, `cpu`, or `cpu or metal`.
    pub fn name(&self) -> String {
        names(&self.kinds())
    }
}

/// `cpu or metal`.
pub fn names(kinds: &[BackendKind]) -> String {
    let names: Vec<&str> = kinds.iter().map(BackendKind::as_str).collect();
    names.join(" or ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use BackendKind::{Cpu, Metal, Wgpu};

    #[test]
    fn picks_from_tables_of_times() {
        for (times, want) in [
            // The GPU stronger, the CPU stronger, and a tie either way round.
            (
                vec![(Cpu, 3.0), (Metal, 1.0)],
                Pick::Faster(vec![Metal], 3.0),
            ),
            (vec![(Cpu, 1.0), (Metal, 2.0)], Pick::Faster(vec![Cpu], 2.0)),
            (
                vec![(Cpu, 1.0), (Metal, 1.09)],
                Pick::Even(vec![Cpu, Metal]),
            ),
            (
                vec![(Cpu, 1.09), (Metal, 1.0)],
                Pick::Even(vec![Cpu, Metal]),
            ),
            // No GPU, or none with this command.
            (vec![(Cpu, 1.0)], Pick::Alone),
            // Two GPUs: the faster one, and the CPU's lead is over it.
            (
                vec![(Cpu, 4.0), (Metal, 1.0), (Wgpu, 2.0)],
                Pick::Faster(vec![Metal], 4.0),
            ),
            (
                vec![(Cpu, 1.0), (Metal, 3.0), (Wgpu, 2.0)],
                Pick::Faster(vec![Cpu], 2.0),
            ),
            // Two GPUs even with each other are not told apart.
            (
                vec![(Cpu, 4.0), (Metal, 1.05), (Wgpu, 1.0)],
                Pick::Faster(vec![Metal, Wgpu], 4.0),
            ),
            // A tie names only those in it.
            (
                vec![(Cpu, 1.0), (Metal, 3.0), (Wgpu, 1.05)],
                Pick::Even(vec![Cpu, Wgpu]),
            ),
        ] {
            assert_eq!(Pick::of(&times), want, "{times:?}");
        }
    }

    #[test]
    fn a_speedup_is_as_precise_as_its_runs() {
        // Runs that agree on an idle machine.
        let r = Range::of((2.9, 0.98), (1.0, 0.97), 1.0);
        assert_eq!((r.text().as_str(), r.cell().as_str()), ("2.9x", "2.90x"));
        // Scaled to another size, or runs a third apart.
        let r = Range::of((2.9, 0.98), (1.0, 0.97), 1.2);
        assert_eq!(
            (r.text().as_str(), r.cell().as_str()),
            ("2.4x to 3.6x", "~3x")
        );
        // A CPU that had a quarter of its cores: 12x says little more than which side.
        let r = Range::of((12.0, 0.25), (1.0, 0.8), 1.0);
        assert_eq!(
            (r.text().as_str(), r.cell().as_str()),
            ("3.0x or more", "~10x")
        );
        // Nor even that.
        let r = Range::of((1.7, 0.25), (1.0, 0.8), 1.0);
        assert!(r.open());
        assert_eq!((r.text().as_str(), r.cell().as_str()), ("", "~1.7x"));
    }
}
