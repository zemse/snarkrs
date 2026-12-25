//! The measurements: every backend's engines opened, then raced on the raw operations, the
//! kernels and the commands.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::Value;
use snarkrs_ceremony::setup::{self, BaseTag, PointTerm, Slots};
use snarkrs_ceremony::{contribute, phase1, transcript, KeySource};
use snarkrs_field::CurveId;
use snarkrs_groth16::prove::prove_unchecked;
use snarkrs_groth16::{Backend, PreparedCircuit, StageTimings};
use snarkrs_msm::KeyScale;

use super::ops::{self, Op, SpeedCurve};
use super::report::{self, Table};
use super::suggest::{Device, Line, Pick, Prepare};
use super::synth::{self, Points, Scratch};
use super::{ceremony, suggest, Args, Engine};
use crate::{load_key, BackendKind, Key, OnePassLoad};

/// Seconds `f` takes.
fn timed<T>(f: impl FnOnce() -> Result<T>) -> Result<f64> {
    let start = Instant::now();
    let out = f()?;
    let took = start.elapsed().as_secs_f64();
    drop(out);
    Ok(took)
}

/// What a measurement could not do, for the end of the table.
type Notes = RefCell<Vec<String>>;

/// Seconds, or a rate, of each backend that has it.
pub type Times = Vec<(BackendKind, f64)>;

/// One run of a measurement on one backend: the seconds of it that count.
type Runner<'a> = Box<dyn FnMut() -> Result<f64> + 'a>;

/// A side of a race, what `K` tells apart, and the seconds of runs it gets.
struct Lane<'a, K> {
    key: K,
    kind: BackendKind,
    budget: f64,
    run: Runner<'a>,
    best: f64,
    spent: f64,
    runs: usize,
}

impl<'a, K> Lane<'a, K> {
    fn new(key: K, kind: BackendKind, budget: f64, run: Runner<'a>) -> Self {
        Lane {
            key,
            kind,
            budget,
            run,
            best: f64::INFINITY,
            spent: 0.0,
            runs: 0,
        }
    }

    fn done(&self) -> bool {
        self.runs >= 2 && self.spent >= self.budget
    }
}

/// The best seconds of each lane: a run each that is not counted, then turns until every
/// lane has had its budget and two runs. A lane that fails is dropped with a note.
fn race<K>(mut lanes: Vec<Lane<K>>, what: &str, notes: &Notes) -> Vec<(K, f64)> {
    let mut warm = false;
    while !lanes.iter().all(Lane::done) {
        lanes.retain_mut(|lane| {
            if lane.done() {
                return true;
            }
            match (lane.run)() {
                Ok(t) if warm => {
                    lane.best = lane.best.min(t);
                    lane.spent += t;
                    lane.runs += 1;
                }
                Ok(_) => {}
                Err(e) => {
                    let note = format!("{} failed {what}: {e:#}", lane.kind.as_str());
                    notes.borrow_mut().push(note);
                    return false;
                }
            }
            true
        });
        warm = true;
    }
    lanes.into_iter().map(|l| (l.key, l.best)).collect()
}

/// The largest power in `from..=to` whose run should fit in `budget` seconds, tried from
/// the smallest up, each step as far as a time that doubles with the power allows.
fn largest(
    (from, to): (u32, u32),
    budget: f64,
    mut run: impl FnMut(u32) -> Result<f64>,
) -> Result<u32> {
    let mut power = from;
    // Not counted: the first run of anything also pays for what it is the first to touch.
    run(from)?;
    loop {
        let doublings = (budget / run(power)?.max(1e-9)).log2().floor();
        if power == to || doublings < 1.0 {
            return Ok(power);
        }
        power = (power + doublings.min(32.0) as u32).min(to);
    }
}

/// One backend's engines on `C`, `None` where it has none.
struct Engines<C: SpeedCurve> {
    kind: BackendKind,
    prover: Option<Box<dyn Backend<C>>>,
    /// The prover's own way to load a key, where it has one.
    one_pass: Option<Box<dyn OnePassLoad<C>>>,
    key: Option<Box<dyn KeyScale<C>>>,
    fft: Option<Box<C::GroupFft<'static>>>,
    msm: Option<Box<C::Msm<'static>>>,
    /// Seconds each took to open here, compiling its shaders if this is their first run on
    /// the machine, and [`Engine::start`].
    open: Vec<(Engine, f64, f64)>,
}

impl<C: SpeedCurve> Engines<C> {
    /// `None`, with a note, when the backend has nothing here; a note when it lacks some.
    fn open(kind: BackendKind, notes: &Notes) -> Option<Self> {
        let mut open = Vec::new();
        let mut missing = Vec::new();
        for engine in Engine::ALL {
            match timed(|| engine.open::<C>(kind)) {
                Ok(here) => {
                    let start = engine.start(C::ID, kind).unwrap_or(here);
                    open.push((engine, here, start));
                }
                Err(e) => missing.push((engine, format!("{e:#}"))),
            }
        }
        if let Some((_, why)) = missing.first() {
            if open.is_empty() {
                notes.borrow_mut().push(why.clone());
                return None;
            }
            let what: Vec<&str> = missing.iter().map(|m| m.0.as_str()).collect();
            let what = what.join(", ");
            notes
                .borrow_mut()
                .push(format!("{} does not {what}: {why}", kind.as_str()));
        }
        let cer = ceremony(kind);
        let engines = Engines {
            kind,
            prover: C::backend(kind, false).ok(),
            one_pass: C::one_pass(kind, false).ok().flatten(),
            key: C::key_scale(cer).ok(),
            fft: C::group_fft(cer).ok(),
            msm: C::msm(cer).ok(),
            open,
        };
        if let Some(msm) = &engines.msm {
            C::ready(msm);
        }
        Some(engines)
    }

    /// [`Engine::start`] of `engine`.
    fn start(&self, engine: Engine) -> f64 {
        let open = self.open.iter().find(|o| o.0 == engine);
        open.map_or(0.0, |o| o.2)
    }
}

/// One line of the table.
pub struct Row {
    pub name: &'static str,
    /// log2 of the points, terms or domain, for a kernel.
    pub power: Option<u32>,
    pub unit: &'static str,
    /// Units a second.
    pub rates: Times,
    /// The GPU backends whose rate has the CPU's work in it.
    pub beside: Vec<BackendKind>,
}

impl Row {
    pub fn rate(&self, kind: BackendKind) -> Option<f64> {
        self.rates.iter().find(|r| r.0 == kind).map(|r| r.1)
    }
}

/// Seconds of a command at a power.
pub type TimeAt = Box<dyn Fn(u32) -> f64>;

/// A command, how long it takes on each backend that has it, and how that is known.
pub struct Command {
    pub phase: &'static str,
    pub name: &'static str,
    /// Whether it is a command line, which takes `--backend` and starts a process.
    pub flag: bool,
    /// The runs, power by power, without the start; empty for the one worked out from its
    /// kernel.
    pub runs: Vec<(u32, Times)>,
    pub at: Vec<(BackendKind, TimeAt)>,
}

impl Command {
    pub fn times(&self, power: u32) -> Times {
        self.at.iter().map(|(k, at)| (*k, at(power))).collect()
    }

    pub fn pick(&self, power: u32) -> Pick {
        Pick::of(&self.times(power))
    }

    /// The fastest GPU at `power` and the size it wins from.
    pub fn crossover(&self, power: u32) -> Option<(BackendKind, Option<u32>)> {
        let (_, cpu) = self.at.iter().find(|a| a.0 == BackendKind::Cpu)?;
        let gpus = self.at.iter().filter(|a| a.0 != BackendKind::Cpu);
        let (kind, gpu) = gpus.min_by(|a, b| a.1(power).total_cmp(&b.1(power)))?;
        Some((*kind, suggest::crossover(cpu, gpu)))
    }
}

/// Something at the smaller size and at the larger.
type Sizes<T> = (T, T);

fn side<T>(large: bool, sizes: &Sizes<T>) -> &T {
    match large {
        true => &sizes.1,
        false => &sizes.0,
    }
}

type Prepared<C> = Arc<dyn PreparedCircuit<C>>;

/// A key at two sizes, a witness for each, and both loaded on every backend that proves.
struct Circuits<C: SpeedCurve> {
    powers: Sizes<u32>,
    zkey: Sizes<PathBuf>,
    witness: Sizes<Arc<[C::ScalarField]>>,
    prepared: Vec<(BackendKind, Sizes<Prepared<C>>)>,
}

/// The largest kernel, a block or an MSM of `2^MAX`, and the largest files the commands run
/// on: a ptau of that power is 144 MB on BN254 and 216 on BLS12-381.
const MAX: u32 = 17;

/// The measurements of one curve.
pub struct Session<'a, C: SpeedCurve> {
    args: &'a Args,
    /// The CPU's first.
    engines: Vec<Engines<C>>,
    points: Points<C>,
    scalars: Vec<C::ScalarField>,
    dir: Scratch,
    table: Table,
    notes: Notes,
}

impl<'a, C: SpeedCurve> Session<'a, C> {
    /// Measures `kinds`, the CPU the first of them, prints what `args` asks for and returns
    /// the same as JSON.
    pub fn run(args: &'a Args, kinds: &[BackendKind]) -> Result<Value> {
        let notes = Notes::default();
        let engines = kinds.iter().filter_map(|&k| Engines::<C>::open(k, &notes));
        let engines: Vec<_> = engines.collect();
        let kinds: Vec<BackendKind> = engines.iter().map(|e| e.kind).collect();
        if kinds.len() == 1 {
            let why = "no GPU backend to compare with: these are the CPU's rates alone";
            notes.borrow_mut().push(why.to_string());
        }
        let mut s = Session {
            args,
            engines,
            points: Points::new(MAX),
            scalars: synth::scalars(1 << MAX),
            dir: Scratch::new()?,
            table: Table::new(C::ID, kinds, !args.json),
            notes,
        };
        s.operations();
        let context = || format!("on files in {}", s.dir.file("").display());
        let circuits = s.circuits().with_context(context)?;
        s.kernels(&circuits)?;
        let context = || format!("on files in {}", s.dir.file("").display());
        let commands = s.commands(&circuits).with_context(context)?;
        let open: Vec<_> = s.engines[1..].iter().map(|e| (e.kind, &e.open)).collect();
        let notes = s.notes.borrow();
        if !args.json {
            report::print(&s.table, &open, &commands, &notes, args.power);
        }
        Ok(report::json(&s.table, &open, &commands, &notes, args.power))
    }

    /// The raw operations, the scalar products of the GPUs that have them among them.
    fn operations(&mut self) {
        let budget = self.args.seconds;
        for op in Op::ALL {
            let step = || C::step(op, &self.points, &self.scalars);
            let mut rates = vec![(BackendKind::Cpu, ops::all_cores(budget, step))];
            // Enough products for a device to be worth its submission.
            let n = match op {
                Op::G1Mul => 1 << 16,
                _ => 1 << 14,
            };
            let scalars = &self.scalars[..n];
            let lanes = self.engines[1..].iter().filter_map(|e| {
                let msm = e.msm.as_deref()?;
                let run = match op {
                    Op::G1Mul => C::products_g1(msm, &self.points.g1[..n], scalars),
                    Op::G2Mul => C::products_g2(msm, &self.points.g2[..n], scalars),
                    _ => None,
                }?;
                let run: Runner = Box::new(move || timed(|| Ok(run()?)));
                Some(Lane::new(e.kind, e.kind, budget, run))
            });
            let best = race(lanes.collect(), op.name(), &self.notes);
            rates.extend(best.into_iter().map(|(k, t)| (k, n as f64 / t)));
            // BLS12-381's Metal products are shared with the CPU, BN254's are the GPU's.
            let beside = match C::ID {
                CurveId::Bls12_381 if rates.len() > 1 => vec![BackendKind::Metal],
                _ => vec![],
            };
            self.table.push(Row {
                name: op.name(),
                power: None,
                unit: "",
                rates,
                beside,
            });
        }
    }

    /// One kernel on every backend that has it, at the largest of `powers` the CPU runs in
    /// a third of the budget. A run at power `p` is `units(p)` of `unit`, and `lane` is one
    /// backend's, or `None`.
    fn kernel<'s>(
        &'s self,
        (name, unit): (&'static str, &'static str),
        powers: (u32, u32),
        beside: &[BackendKind],
        units: fn(u32) -> f64,
        lane: impl Fn(&'s Engines<C>, u32) -> Option<Runner<'s>>,
    ) -> Result<Row> {
        let budget = self.args.seconds;
        let power = largest(powers, budget / 3.0, |p| {
            lane(&self.engines[0], p).map_or(Ok(0.0), |mut run| run())
        })?;
        let lanes = self.engines.iter();
        let lanes = lanes.filter_map(|e| Some(Lane::new(e.kind, e.kind, budget, lane(e, power)?)));
        let best = race(lanes.collect(), name, &self.notes);
        let rates = best.into_iter().map(|(k, t)| (k, units(power) / t));
        Ok(Row {
            name,
            power: Some(power),
            unit,
            rates: rates.collect(),
            beside: beside.to_vec(),
        })
    }

    /// The engines behind the commands.
    fn kernels(&mut self, circuits: &Circuits<C>) -> Result<()> {
        use BackendKind::{Cuda, Metal};
        const POINTS: fn(u32) -> f64 = |p| (1u64 << p) as f64;
        const BUTTERFLIES: fn(u32) -> f64 = |p| f64::from(p) * POINTS(p) / 2.0;
        const SIX: fn(u32) -> f64 = |p| 6.0 * BUTTERFLIES(p);
        // Terms of a sum of setup's.
        const TERMS: usize = 4;
        // Fixed and public: no key of anyone's.
        let (first, inc) = (self.scalars[0], self.scalars[1]);
        // BN254 on CUDA has no ladders for setup's sums: they are the CPU's there.
        let sums: &[BackendKind] = match C::ID {
            CurveId::Bn254 => &[Metal, Cuda],
            CurveId::Bls12_381 => &[Metal],
        };

        macro_rules! msm {
            ($name:expr, $group:ident, $call:ident) => {
                let what = ($name, "points");
                let row = self.kernel(what, (12, MAX), &[], POINTS, |e, p| {
                    let msm = e.msm.as_deref()?;
                    let bases = &self.points.$group[..1 << p];
                    let scalars = &self.scalars[..1 << p];
                    let run = move || Ok(C::$call(msm, bases, scalars)?);
                    Some(Box::new(move || timed(run)))
                })?;
                self.table.push(row);
            };
        }
        macro_rules! fft {
            ($name:expr, $group:ident, $call:path) => {
                let what = ($name, "butterflies");
                let row = self.kernel(what, (13, 15), &[], BUTTERFLIES, |e, p| {
                    let fft = e.fft.as_deref()?;
                    let block = &self.points.$group[..1 << p];
                    Some(Box::new(move || timed(|| Ok($call(block, fft)?))))
                })?;
                self.table.push(row);
            };
        }
        macro_rules! scale {
            ($name:expr, $group:ident, $call:ident) => {
                let what = ($name, "points");
                let row = self.kernel(what, (12, 16), &[Metal], POINTS, |e, p| {
                    let key = e.key.as_deref()?;
                    let points = &self.points.$group[..1 << p];
                    Some(Box::new(move || {
                        let mut points = points.to_vec();
                        timed(|| Ok(key.$call(&mut points, first, inc)?))
                    }))
                })?;
                self.table.push(row);
            };
        }
        macro_rules! sums {
            ($name:expr, $group:ident, $call:ident) => {
                let what = ($name, "terms");
                let row = self.kernel(what, (12, 16), sums, POINTS, |e, p| {
                    let msm = e.msm.as_deref()?;
                    // Term `i` is point `i` by coefficient `i`.
                    let term = |i| PointTerm::new(BaseTag::TauG1, i as u32, Some(i as u64));
                    let list = |s| (s * TERMS..(s + 1) * TERMS).map(term).collect();
                    let lists: Vec<Vec<_>> = (0..(1 << p) / TERMS).map(list).collect();
                    let slots = Slots::from_lists(&lists);
                    let base = |t: &PointTerm| Ok(self.points.$group[t.index() as usize]);
                    let scalar = |t: &PointTerm| Ok(self.scalars[t.index() as usize]);
                    Some(Box::new(move || {
                        timed(|| Ok(C::$call(slots.all(), base, scalar, msm)?))
                    }))
                })?;
                self.table.push(row);
            };
        }

        msm!("MSM G1", g1, msm_g1_in_subgroup);
        msm!("MSM G2", g2, msm_g2_in_subgroup);
        let (_, power) = circuits.powers;
        let what = ("NTT, a proof's six", "butterflies");
        let row = self.kernel(what, (power, power), &[], SIX, |e, _| {
            let (_, circuit) = circuits.prepared.iter().find(|c| c.0 == e.kind)?;
            let (circuit, witness) = (circuit.1.clone(), circuits.witness.1.clone());
            Some(Box::new(move || {
                timed(|| Ok(circuit.compute_h(&witness, &mut StageTimings::default())?))
            }))
        })?;
        self.table.push(row);
        fft!("group FFT G1", g1, C::lagrange_evaluations_g1);
        fft!("group FFT G2", g2, C::lagrange_g2);
        scale!("secret key scale G1", g1, apply_secret_key_g1);
        scale!("secret key scale G2", g2, apply_secret_key_g2);
        scale!("public key scale G1", g1, apply_key_g1);
        scale!("public key scale G2", g2, apply_key_g2);
        sums!("setup sums G1", g1, compose_g1);
        sums!("setup sums G2", g2, compose_g2);
        Ok(())
    }

    /// The smaller size the commands run at, and the largest the larger may be.
    fn sizes(&self) -> Sizes<u32> {
        let small = 12.min(self.args.power - 2);
        (small, self.args.power.clamp(small + 2, MAX))
    }

    /// The two sizes for a command whose files `make` writes and which it then runs on the
    /// CPU: the larger as large as the budget allows, and at least four times the smaller.
    fn fit(&self, make: impl Fn(u32) -> Result<f64>) -> Result<Sizes<u32>> {
        let (small, cap) = self.sizes();
        let large = largest((small, cap), self.args.seconds, &make)?;
        if large < small + 2 {
            make(small + 2)?;
        }
        Ok((small, large.max(small + 2)))
    }

    fn circuits(&self) -> Result<Circuits<C>> {
        let zkey = |p| self.dir.file(&format!("{p}.zkey"));
        let powers = self.fit(|p| {
            synth::write_zkey::<C>(&zkey(p), p, &self.points)?;
            prove_cold(&self.engines[0], &zkey(p), &synth::witness(p))
        })?;
        let mut prepared = Vec::new();
        for e in &self.engines {
            let Some(prover) = &e.prover else { continue };
            let load = |p| -> Result<Prepared<C>> {
                let key = snarkrs_formats::ProvingKey::<C>::load(&zkey(p))?;
                Ok(Arc::from(prover.prepare(key)?))
            };
            match load(powers.0).and_then(|small| Ok((small, load(powers.1)?))) {
                Ok(circuits) => prepared.push((e.kind, circuits)),
                Err(why) => {
                    let note = format!("{} does not prove: {why:#}", e.kind.as_str());
                    self.notes.borrow_mut().push(note);
                }
            }
        }
        let witness = |p| synth::witness(p).into();
        Ok(Circuits {
            powers,
            zkey: (zkey(powers.0), zkey(powers.1)),
            witness: (witness(powers.0), witness(powers.1)),
            prepared,
        })
    }

    /// The commands of the three phases.
    fn commands(&self, circuits: &Circuits<C>) -> Result<Vec<Command>> {
        let ptau = |p| self.dir.file(&format!("{p}.ptau"));
        let r1cs = |p| self.dir.file(&format!("{p}.r1cs"));
        let write_ptau = |p| match ptau(p).exists() {
            true => Ok(()),
            false => synth::write_ptau(&ptau(p), p, &self.points),
        };
        let out = self.dir.file("out");
        let (one, two, proving) = ("phase 1", "phase 2", "proving");
        let (contribute, setup) = (Some(Engine::Contribute), Some(Engine::Setup));

        let powers = self.fit(|p| {
            write_ptau(p)?;
            contribute_ptau::<C>(C::cpu_key_scale(), &ptau(p), &out)
        })?;
        let ptaus = (ptau(powers.0), ptau(powers.1));
        let name = "powersoftau contribute";
        let contribute_ptau = self.command((one, name), contribute, powers, |e, large| {
            let (key, ptau) = (e.key.as_deref()?, side(large, &ptaus).clone());
            let out = out.clone();
            Some(Box::new(move || contribute_ptau::<C>(key, &ptau, &out)))
        });

        let powers = self.fit(|p| {
            write_ptau(p)?;
            synth::write_r1cs::<C>(&r1cs(p), p)?;
            set_up::<C>(C::cpu_msm().as_ref(), &r1cs(p), &ptau(p), &out)
        })?;
        let ptaus = (ptau(powers.0), ptau(powers.1));
        let r1css = (r1cs(powers.0), r1cs(powers.1));
        let set_up = self.command((two, "groth16 setup"), setup, powers, |e, large| {
            let msm = e.msm.as_deref()?;
            let (r1cs, ptau) = (side(large, &r1css).clone(), side(large, &ptaus).clone());
            let out = out.clone();
            Some(Box::new(move || set_up::<C>(msm, &r1cs, &ptau, &out)))
        });

        let zkey = |p| self.dir.file(&format!("{p}.zkey"));
        let powers = self.fit(|p| {
            if !zkey(p).exists() {
                synth::write_zkey::<C>(&zkey(p), p, &self.points)?;
            }
            contribute_zkey::<C>(C::cpu_key_scale(), &zkey(p), &out)
        })?;
        let zkeys = (zkey(powers.0), zkey(powers.1));
        let name = "zkey contribute";
        let contribute_zkey = self.command((two, name), contribute, powers, |e, large| {
            let (key, zkey) = (e.key.as_deref()?, side(large, &zkeys).clone());
            let out = out.clone();
            Some(Box::new(move || contribute_zkey::<C>(key, &zkey, &out)))
        });
        let (engine, powers) = (Some(Engine::Prove), circuits.powers);
        let cold = self.command((proving, "groth16 prove"), engine, powers, |e, large| {
            e.prover.as_ref()?;
            let zkey = side(large, &circuits.zkey).clone();
            let witness = side(large, &circuits.witness).clone();
            Some(Box::new(move || prove_cold(e, &zkey, &witness)))
        });
        let name = "a proof, the key loaded";
        let warm = self.command((proving, name), None, powers, |e, large| {
            let (_, circuit) = circuits.prepared.iter().find(|c| c.0 == e.kind)?;
            let circuit = side(large, circuit).clone();
            let witness = side(large, &circuits.witness).clone();
            Some(Box::new(move || prove_warm(circuit.as_ref(), &witness)))
        });
        let prepare = Command {
            phase: one,
            name: "powersoftau prepare phase2",
            flag: true,
            runs: Vec::new(),
            at: self.prepare_phase2(),
        };
        Ok(vec![
            contribute_ptau,
            prepare,
            set_up,
            contribute_zkey,
            cold,
            warm,
        ])
    }

    /// A command from `run` at both of `powers`, the larger when its flag is set, on every
    /// backend it is not `None` on, with the start of a process that opens `engine` before
    /// it. No `engine` is a proof in a process that keeps its key.
    fn command(
        &self,
        (phase, name): (&'static str, &'static str),
        engine: Option<Engine>,
        powers: Sizes<u32>,
        run: impl for<'e> Fn(&'e Engines<C>, bool) -> Option<Runner<'e>>,
    ) -> Command {
        // Both sizes in one race, so that what else the machine does falls on both.
        let budget = self.args.seconds;
        let lanes = self.engines.iter().flat_map(|e| {
            [(false, budget / 2.0), (true, budget)].map(|(large, budget)| {
                let run = run(e, large)?;
                Some(Lane::new((e.kind, large), e.kind, budget, run))
            })
        });
        let best = race(lanes.flatten().collect(), name, &self.notes);
        let of = |large| -> Times {
            let of = best.iter().filter(|((_, l), _)| *l == large);
            of.map(|&((kind, _), t)| (kind, t)).collect()
        };
        let (small, large) = (of(false), of(true));
        let of = |times: &Times, kind| times.iter().find(|t| t.0 == kind).map(|t| t.1);
        let at = self.engines.iter().filter_map(|e| {
            let small = (powers.0, of(&small, e.kind)?);
            // The CPU has little to do before the work; a device's submissions, and the
            // sizes it leaves to the CPU, can be all of a small run.
            let most = match e.kind {
                BackendKind::Cpu => 0.5,
                _ => 1.0,
            };
            let line = Line::through(small, (powers.1, of(&large, e.kind)?), most);
            let start = engine.map_or(0.0, |engine| e.start(engine));
            let at: TimeAt = Box::new(move |power| start + line.at(power));
            Some((e.kind, at))
        });
        Command {
            phase,
            name,
            flag: engine.is_some(),
            at: at.collect(),
            runs: vec![(powers.0, small), (powers.1, large)],
        }
    }

    /// [`Prepare`] on each backend with a group FFT, from the table's rates of it.
    fn prepare_phase2(&self) -> Vec<(BackendKind, TimeAt)> {
        let rates = |kind| {
            let rate = |name| self.table.row(name)?.rate(kind);
            Some([rate("group FFT G1")?, rate("group FFT G2")?])
        };
        let Some(cpu) = rates(BackendKind::Cpu) else {
            return Vec::new();
        };
        let at = self.engines.iter().filter_map(|e| {
            let device = match e.kind {
                BackendKind::Cpu => None,
                kind => {
                    let (min_block, beside) = C::fft_shape(e.fft.as_deref()?);
                    Some(Device {
                        rate: rates(kind)?,
                        min_block,
                        beside,
                        open: e.start(Engine::Prepare),
                    })
                }
            };
            let model = Prepare { cpu, device };
            let at: TimeAt = Box::new(move |power| model.at(power));
            Some((e.kind, at))
        });
        at.collect()
    }
}

/// The key of a contribution, the same every run: nothing it is applied to is kept.
fn fixed_key() -> KeySource<'static> {
    KeySource::Rng(transcript::rng_from_entropy_with(&[7; 64], "snarkrs speed"))
}

/// Seconds of `powersoftau contribute`, its engine open.
fn contribute_ptau<C: SpeedCurve>(key: &dyn KeyScale<C>, ptau: &Path, out: &Path) -> Result<f64> {
    timed(|| Ok(phase1::contribute::<C>(ptau, out, None, fixed_key(), key)?))
}

/// Seconds of `zkey contribute`, its engine open.
fn contribute_zkey<C: SpeedCurve>(key: &dyn KeyScale<C>, zkey: &Path, out: &Path) -> Result<f64> {
    timed(|| {
        let made = contribute::contribute::<C>(zkey, out, None, fixed_key(), key)?;
        Ok(made)
    })
}

/// Seconds of `groth16 setup`, its engine open.
fn set_up<C: SpeedCurve>(
    msm: &C::Msm<'static>,
    r1cs: &Path,
    ptau: &Path,
    out: &Path,
) -> Result<f64> {
    let options = setup::SetupOptions::default();
    timed(|| Ok(setup::setup::<C>(r1cs, ptau, out, msm, &options)?))
}

/// Seconds of `groth16 prove`, its backend open, but for the files of the witness and the
/// proof and the self-verify, which this witness fails: the key loaded and one proof.
fn prove_cold<C: SpeedCurve>(
    engines: &Engines<C>,
    zkey: &Path,
    witness: &[C::ScalarField],
) -> Result<f64> {
    timed(|| {
        let context = || format!("loading {}", zkey.display());
        let one_pass = engines.one_pass.as_deref();
        let circuit = match load_key(zkey, one_pass, false, false, false, &context)? {
            Key::Prepared(circuit) => circuit,
            Key::Loaded(pk) => {
                let prover = engines.prover.as_ref().context("no prover")?;
                prover.prepare(*pk)?
            }
        };
        prove_warm(circuit.as_ref(), witness)
    })
}

/// Seconds of one proof on a prepared circuit.
fn prove_warm<C: SpeedCurve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
) -> Result<f64> {
    let mut rng = ark_std::rand::thread_rng();
    timed(|| {
        let mut t = StageTimings::default();
        Ok(prove_unchecked(circuit, witness, &mut rng, &mut t)?)
    })
}
