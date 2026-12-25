//! What the measurements say to run where: times on each backend at one size, picked, and
//! the size a GPU wins from. Pure functions over seconds, so tables of rates test them.
//!
//! Two kinds of time go in. A command that finishes inside the budget is run whole at two
//! sizes, and [`Line`] carries it to another one by the weight of its work:
//!
//! * `powersoftau contribute`: `2^(p+2)` G1 and `2^p` G2 products by a secret, so `2^p`.
//! * `groth16 setup`, `zkey contribute` and a proof: a product or an MSM term a wire, a
//!   constraint and a domain point, so `2^p` too. The transforms' `log` is left out.
//!
//! `powersoftau prepare phase2` does not finish, and its small sizes say nothing of its
//! large ones, whose blocks are what a device is for. [`Prepare`] adds it up from the group
//! FFT's rates instead: a block of `2^k` points is `k 2^(k-1)` butterflies, and a file of
//! power `p` has the blocks `2^0` to `2^p` of three sections (alpha tau and beta tau in G1,
//! tau in G2) and those to `2^(p+1)` of tau in G1.

use crate::BackendKind;

/// Two times this close are called even: a rate moves by as much between two runs.
pub const EVEN: f64 = 1.10;

/// Powers the crossover is looked for in.
pub const POWERS: std::ops::RangeInclusive<u32> = 8..=26;

/// A command's seconds as a fixed cost and a cost a unit of work, through two runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub fixed: f64,
    pub per_unit: f64,
}

impl Line {
    /// Through `(power, seconds)` at two sizes, the fixed cost from nothing to `most` of the
    /// small run: noise in it would otherwise be scaled with the size.
    pub fn through((p0, t0): (u32, f64), (p1, t1): (u32, f64), most: f64) -> Self {
        let (w0, w1) = (work(p0), work(p1));
        let fixed = t0 - (t1 - t0) / (w1 - w0) * w0;
        let fixed = fixed.clamp(0.0, most * t0.min(t1));
        Line {
            fixed,
            per_unit: (t1 - fixed) / w1,
        }
    }

    pub fn at(&self, power: u32) -> f64 {
        self.fixed + self.per_unit * work(power)
    }
}

fn work(power: u32) -> f64 {
    (1u64 << power) as f64
}

/// Butterflies of the blocks `2^from` to `2^to`.
fn butterflies(from: u32, to: u32) -> f64 {
    (from.max(1)..=to).map(|k| f64::from(k) * work(k - 1)).sum()
}

/// `powersoftau prepare phase2` out of the group FFT's butterflies a second, G1 then G2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prepare {
    pub cpu: [f64; 2],
    pub device: Option<Device>,
}

/// A device's side of [`Prepare`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Device {
    pub rate: [f64; 2],
    /// The smallest block it takes, as a power; the CPU has the rest.
    pub min_block: u32,
    /// Whether the CPU takes large blocks beside it, or waits for it.
    pub beside: bool,
    /// Seconds to open it.
    pub open: f64,
}

impl Prepare {
    pub fn at(&self, power: u32) -> f64 {
        let blocks = |from, to: u32| {
            let g2 = butterflies(from, to.min(power));
            [butterflies(from, to.min(power + 1)) + 2.0 * g2, g2]
        };
        let all = blocks(0, u32::MAX);
        let Some(d) = self.device else {
            return all[0] / self.cpu[0] + all[1] / self.cpu[1];
        };
        let small = blocks(0, d.min_block.saturating_sub(1));
        let large = [all[0] - small[0], all[1] - small[1]];
        let small = small[0] / self.cpu[0] + small[1] / self.cpu[1];
        if !d.beside {
            return d.open + small + large[0] / d.rate[0] + large[1] / d.rate[1];
        }
        d.open + self.beside(d.rate, small, large)
    }

    /// Seconds two sides that both start at once take over `large`, each on the group it is
    /// better at until that runs out, the CPU with `small` seconds of blocks of its own.
    fn beside(&self, device: [f64; 2], small: f64, large: [f64; 2]) -> f64 {
        let first = usize::from(device[1] / self.cpu[1] > device[0] / self.cpu[0]);
        let other = 1 - first;
        // What the CPU still has to do when the device stops after `t`.
        let left = |t: f64| {
            let on_first = t.min(large[first] / device[first]);
            let rest_first = large[first] - on_first * device[first];
            let rest_other = (large[other] - (t - on_first) * device[other]).max(0.0);
            small + rest_first / self.cpu[first] + rest_other / self.cpu[other]
        };
        let (mut lo, mut hi) = (0.0, left(0.0));
        for _ in 0..60 {
            let t = (lo + hi) / 2.0;
            if left(t) > t {
                lo = t;
            } else {
                hi = t;
            }
        }
        hi
    }
}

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

    /// The backends it leaves open, for [`agree`].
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

/// The backends every one of a phase's picks leaves open; empty when two disagree and the
/// commands have to be named one by one.
pub fn agree(picks: &[Pick]) -> Vec<BackendKind> {
    let mut picks = picks.iter().map(|p| p.kinds());
    let first = picks.next().unwrap_or_default();
    picks.fold(first, |all, next| {
        all.into_iter().filter(|k| next.contains(k)).collect()
    })
}

/// The power from which `gpu` beats `cpu` by more than [`EVEN`] and goes on doing so, over
/// [`POWERS`]. `None` if it does not at the largest.
pub fn crossover(cpu: impl Fn(u32) -> f64, gpu: impl Fn(u32) -> f64) -> Option<u32> {
    POWERS.rev().take_while(|&p| cpu(p) > EVEN * gpu(p)).last()
}

#[cfg(test)]
mod tests {
    use super::*;
    use BackendKind::{Cpu, Cuda, Metal, Wgpu};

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
    fn a_phase_whose_commands_disagree_has_no_one_backend() {
        let metal = Pick::Faster(vec![Metal], 3.0);
        let cpu = Pick::Faster(vec![Cpu], 2.0);
        let even = Pick::Even(vec![Cpu, Metal]);
        let both = |a: &Pick, b: &Pick| agree(&[a.clone(), b.clone()]);
        assert_eq!(both(&metal, &metal), [Metal]);
        assert_eq!(both(&metal, &even), [Metal]);
        assert_eq!(both(&even, &even), [Cpu, Metal]);
        assert_eq!(both(&metal, &cpu), []);
        // CUDA has no BN254 key scale: its contribution is the CPU's, its prepare CUDA's.
        assert_eq!(both(&Pick::Alone, &Pick::Faster(vec![Cuda], 9.0)), []);
        assert_eq!(both(&Pick::Alone, &even), [Cpu]);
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

    #[test]
    fn a_line_goes_through_both_runs_and_scales_with_the_work() {
        let l = Line::through((10, 0.1 + 0.01), (12, 0.1 + 0.04), 1.0);
        assert!((l.fixed - 0.1).abs() < 1e-12);
        assert!((l.at(14) - (0.1 + 0.16)).abs() < 1e-12);
        // A small run slower than the large one is noise, not a negative rate.
        let l = Line::through((10, 0.3), (12, 0.2), 1.0);
        assert!(l.at(20) >= l.at(12) && l.fixed <= 0.2);
        // A small run better than its share leaves no fixed cost, not a negative one.
        let l = Line::through((10, 0.01), (12, 0.4), 1.0);
        assert_eq!(l.fixed, 0.0);
        assert!((l.at(13) - 0.8).abs() < 1e-12);
        // A small run the machine was busy in does not make a flat line of the CPU's.
        let l = Line::through((12, 0.26), (14, 0.27), 0.5);
        assert!((l.fixed - 0.13).abs() < 1e-12);
        assert!((l.at(17) - (0.13 + 8.0 * 0.14)).abs() < 1e-12);
    }

    #[test]
    fn a_gpu_wins_from_the_size_that_repays_its_fixed_cost() {
        let cpu = Line {
            fixed: 0.0,
            per_unit: 1e-5,
        };
        let gpu = Line {
            fixed: 0.1,
            per_unit: 2e-6,
        };
        let from = crossover(|p| cpu.at(p), |p| gpu.at(p)).unwrap();
        assert_eq!(from, 14);
        assert!(cpu.at(from) > EVEN * gpu.at(from));
        assert!(cpu.at(from - 1) <= EVEN * gpu.at(from - 1));
        assert_eq!(crossover(|p| gpu.at(p), |p| cpu.at(p)), None);
    }

    #[test]
    fn prepare_adds_up_the_blocks_of_the_four_sections() {
        // Power 1: tau in G1 has blocks 2 and 4 (1 + 4 butterflies), the others 2 (1).
        let cpu = Prepare {
            cpu: [1.0, 0.5],
            device: None,
        };
        assert_eq!(cpu.at(1), 5.0 + 2.0 + 1.0 / 0.5);
        let device = |beside, min_block, open| Prepare {
            device: Some(Device {
                rate: [4.0, 0.5],
                min_block,
                beside,
                open,
            }),
            ..cpu
        };
        // Alone, the device's seconds; under its smallest block, the CPU's.
        assert_eq!(device(false, 0, 0.0).at(1), 7.0 / 4.0 + 1.0 / 0.5);
        assert_eq!(device(false, 9, 3.0).at(1), 3.0 + cpu.at(1));
        // Beside the CPU, both sides stop together, sooner than either alone.
        let both = device(true, 0, 0.0).at(12);
        assert!(both < device(false, 0, 0.0).at(12) && both < cpu.at(12));
        // The device's rate is all in G1, so with nothing of G2 on it the CPU's G2 is the
        // floor: 2 of G1 a second and 0.5 of G2 against 4 and 0.5.
        let g2 = butterflies(0, 12) / 0.5;
        let g1 = (butterflies(0, 13) + 2.0 * butterflies(0, 12)) / 4.0;
        assert!(
            (both - g1.max(g2)).abs() < 0.35 * g1.max(g2),
            "{both} {g1} {g2}"
        );
    }
}
