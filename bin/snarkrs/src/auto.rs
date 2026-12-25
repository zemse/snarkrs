//! `--backend auto`: the backend `snarkrs speed` measured as the faster one on this machine
//! at this size, and fixed rules where it has not.
//!
//! [`decide`] holds the predicted seconds of the machine's profile ([`crate::profile`])
//! against each other at the command's own size. A backend that wins by more than a tenth
//! however far off the runs may be is taken. With no profile, or one too rough or too close
//! to tell, the fixed rule decides: [`step_metal_from`] and [`step_cuda`] for the ceremony,
//! [`choose`], [`BN_METAL_ONE_SHOT`] and `curve::bls_auto_order` for a proof. `auto` never
//! measures anything itself. `-v` says which backend, why and the predicted seconds.
//!
//! What a profile cannot do is choose a backend this binary lacks, one with no kernel for
//! the command ([`runs`]), or for a contribution one that applies the secret key in variable
//! time ([`constant_time`]). Under `--constant-work`, which `speed` does not run, a proof is
//! the fixed rule's.
//!
//! A BN254 proof on CUDA has a floor the CPU does not. Warm, it is about 12 ms on a T4 for
//! anything past tiny_mul; one proof per process (the CLI) adds the context, the kernel load
//! and the key upload, about 0.5 s. Below that the CPU is faster, by 2x on tiny_mul warm and
//! by 50x on it cold. The crossover is measured, not derived:
//! `bench/results/cuda-auto-2026-11-11.md`.
//!
//! The choice needs the size of the CPU's work, and the CPU's work is not the constraint
//! count. Its MSMs skip the witness entries that are 0 or 1, which are 92 to 100% of the
//! wires of sha256, keccak256, rsa2048 and anon-aadhaar, so variable work is counted as the
//! H MSM's `domain_size` dense scalars plus the wires whose scalar is neither; constant work
//! skips nothing and counts every wire. That over the rayon pool is the CPU's share, and
//! CUDA is chosen when it is above the threshold for the residency.
//!
//! Only `auto` is decided here. An explicit `--backend` is always what runs.

use std::path::Path;

use anyhow::Result;
use snarkrs_ceremony::{
    ptau::Ptau,
    r1cs::{R1cs, TERM_BYTES},
    CeremonyCurve,
};
use snarkrs_field::{Curve, CurveId, PrimeField};
use snarkrs_formats::{binfile::BinFile, zkey, ProvingKey};
use snarkrs_groth16::Backend;

use crate::curve::CliCurve;
use crate::profile::{self, Profile, Timed};
use crate::{log, BackendKind, CeremonyKind, CeremonySeam, OnePassLoad};

/// How many proofs one prepared circuit serves, which decides what CUDA's setup costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// One proof per prepare: the CLI, `bench --mode cold-process` and `cold-inprocess`.
    /// CUDA pays its context, kernel load and key upload on every proof.
    OneShot,
    /// Many proofs per prepare: `bench --mode warm`, a resident service. Setup is amortised.
    Resident,
}

/// What the CPU would have to do for one proof, as far as the choice needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Workload {
    pub domain_size: usize,
    pub n_vars: usize,
    /// Witness entries other than 0 and 1, which the CPU MSMs cannot skip.
    pub live: usize,
    pub constant_work: bool,
}

impl Workload {
    pub fn of<C: Curve>(
        pk: &ProvingKey<C>,
        witness: &[C::ScalarField],
        constant_work: bool,
    ) -> Self {
        Self {
            domain_size: pk.domain_size,
            n_vars: pk.n_vars,
            live: live_scalars(witness),
            constant_work,
        }
    }

    /// The CPU's work in scalar-point products: H's dense `domain_size`, then every wire
    /// under constant work or the live ones otherwise.
    pub fn cpu_points(&self) -> usize {
        let wires = if self.constant_work {
            self.n_vars
        } else {
            self.live
        };
        self.domain_size + wires
    }

    /// log2 of the domain `speed`'s circuit, every wire live and five for eight points of
    /// the domain, would have for this work. It carries both sides: from js_16x16_d32 to
    /// keccak256, one domain with 138,292 live wires and with none, a proof's time past the
    /// start of its process fell to 0.58 of itself on the CPU and to 0.55 on Metal (M2 Max,
    /// one proof a process, 2026-12-25), and this work to 0.65.
    fn power(&self) -> f64 {
        (self.cpu_points() as f64 * 8.0 / 13.0).log2()
    }
}

/// Witness entries other than 0 and 1.
pub fn live_scalars<F: PrimeField>(witness: &[F]) -> usize {
    witness
        .iter()
        .filter(|w| !w.is_zero() && !w.is_one())
        .count()
}

/// Points per CPU thread above which CUDA is faster, by residency and work mode. Measured on
/// a T4 (g4dn.xlarge and 2xlarge); see the module docs.
pub const fn threshold(residency: Residency, constant_work: bool) -> usize {
    match (residency, constant_work) {
        (Residency::Resident, false) => RESIDENT_VARIABLE,
        (Residency::Resident, true) => RESIDENT_CONSTANT,
        (Residency::OneShot, false) => ONE_SHOT_VARIABLE,
        (Residency::OneShot, true) => ONE_SHOT_CONSTANT,
    }
}

// Warm, CUDA's floor is about 12 ms for any circuit past tiny_mul, which the CPU reaches
// between domain 2^9 and 2^11 on 8 threads (chain_500 and chain_2000), in either work mode.
const RESIDENT_VARIABLE: usize = 192;
const RESIDENT_CONSTANT: usize = 192;
// One shot, CUDA's floor is 0.46 s (0.55 s constant work), which the CPU reaches between
// rsa2048 and js_16x16_d32 on 8 threads (variable), js_8x8_d32 and js_16x16_d32 (constant).
const ONE_SHOT_VARIABLE: usize = 40_000;
const ONE_SHOT_CONSTANT: usize = 32_000;

/// The fixed rule for a BN254 proof on CUDA: there when this binary has it and the CPU's
/// share of the work is over the threshold, else the CPU.
pub fn choose(work: &Workload, residency: Residency, threads: usize, cuda: bool) -> BackendKind {
    let per_thread = work.cpu_points() / threads.max(1);
    if cuda && per_thread > threshold(residency, work.constant_work) {
        BackendKind::Cuda
    } else {
        BackendKind::Cpu
    }
}

/// CPU points ([`Workload::cpu_points`]) from which the fixed rule gives a BN254 proof to
/// Metal, not a thread's share of them: a Mac's GPU grows with its CPU. Measured as
/// [`step_metal_from`] was, cpu against metal in ms. One proof a process, Metal's start is
/// about 50 ms: js_8x8_d32 (200 k points) 134 and 112, keccak256 (262 k) 210 and 137,
/// js_16x16_d32 (400 k) 229 and 146. Warm (`bench --mode warm`): js_2x2_d16 (26 k) 61 and 51
/// at the closest, js_2x2_d32 (50 k) 45 and 17, sha256 (66 k) 50 and 13, js_16x16_d32 193
/// and 63. Not under constant work, which was not measured.
const BN_METAL_ONE_SHOT: usize = 1 << 18;
const BN_METAL_RESIDENT: usize = 1 << 15;

/// The fixed rule for a BN254 proof: Metal past its crossover where it is built, else
/// [`choose`].
pub fn bn_rule(work: &Workload, residency: Residency, threads: usize) -> BackendKind {
    let from = match residency {
        Residency::OneShot => BN_METAL_ONE_SHOT,
        Residency::Resident => BN_METAL_RESIDENT,
    };
    if sound(BackendKind::Metal) && !work.constant_work && work.cpu_points() >= from {
        return BackendKind::Metal;
    }
    choose(work, residency, threads, BackendKind::Cuda.built())
}

/// The size of the rayon pool proving runs on: `--threads`, else what rayon will give the
/// global pool. Read without building the pool, which costs tiny_mul's CPU proof 8% when
/// that proof never needed it.
pub fn pool_threads(threads: Option<usize>) -> usize {
    threads
        .or_else(|| {
            std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|n| n.parse().ok())
                .filter(|&n| n > 0)
        })
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// A ceremony command `auto` places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// `powersoftau contribute` and `challenge contribute`.
    PtauContribute,
    PtauBeacon,
    Prepare,
    Convert,
    /// `groth16 setup`, and `zkey verify r1cs`, whose recompute is a setup and whose other
    /// work is the CPU's either way.
    Setup,
    /// `zkey contribute` and `bellman contribute`.
    ZkeyContribute,
    ZkeyBeacon,
}

impl Step {
    /// What `speed` times of it. Not a beacon, whose key is public and goes through other
    /// kernels than a contribution's.
    fn timed(self) -> Option<Timed> {
        match self {
            Step::PtauContribute => Some(Timed::PtauContribute),
            Step::Prepare => Some(Timed::Prepare),
            Step::Setup => Some(Timed::Setup),
            Step::ZkeyContribute => Some(Timed::ZkeyContribute),
            Step::PtauBeacon | Step::Convert | Step::ZkeyBeacon => None,
        }
    }

    fn seam(self) -> CeremonySeam {
        match self {
            Step::Prepare | Step::Convert => CeremonySeam::GroupFft,
            Step::Setup => CeremonySeam::Msm,
            _ => CeremonySeam::KeyScale,
        }
    }

    /// Whether the key it applies is a contributor's own.
    fn secret(self) -> bool {
        matches!(self, Step::PtauContribute | Step::ZkeyContribute)
    }

    fn name(self) -> &'static str {
        match self {
            Step::PtauBeacon => "powersoftau beacon",
            Step::Convert => "powersoftau convert",
            Step::ZkeyBeacon => "zkey beacon",
            Step::PtauContribute | Step::Prepare | Step::Setup | Step::ZkeyContribute => {
                self.timed().map_or("", Timed::name)
            }
        }
    }
}

/// Whether `kind` has a kernel behind `seam` on `curve`: BACKENDS.md's ceremony table.
fn runs(curve: CurveId, seam: CeremonySeam, kind: BackendKind) -> bool {
    match (kind, seam) {
        (BackendKind::Cpu | BackendKind::Metal, _) => true,
        (BackendKind::Cuda, CeremonySeam::KeyScale) => curve == CurveId::Bls12_381,
        (BackendKind::Cuda, _) => true,
        (BackendKind::Wgpu, _) => false,
    }
}

/// Whether `kind` applies a contributor's secret key in constant time on `curve`
/// (BACKENDS.md). No other backend is chosen for a contribution, whatever a profile says.
fn constant_time(curve: CurveId, kind: BackendKind) -> bool {
    match kind {
        BackendKind::Cpu | BackendKind::Metal => true,
        BackendKind::Cuda => curve == CurveId::Bls12_381,
        BackendKind::Wgpu => false,
    }
}

/// The power from which the fixed rule gives `step` to Metal. One command a process on the
/// M2 Max, `--backend cpu` and `metal` by turns in two sessions of 3 to 6 rounds, 2026-12-25;
/// medians in seconds. Other work held the load average at 15 to 40, which slows the CPU's
/// side more, so BN254, which had no rule, starts where Metal led by 1.4x or more both times:
///
/// | BN254 | a size under: cpu, metal | from: cpu, metal |
/// |---|---|---|
/// | contribute | 2^13: 0.43, 0.40 | 2^14: 0.64, 0.41; 2^16: 2.50, 0.84 |
/// | beacon | 2^14: 0.37, 0.28 | 2^15: 0.63, 0.38; 2^16: 1.94, 0.85 |
/// | prepare | 2^10: 0.34, 0.26 | 2^11: 0.79, 0.45; 2^14: 5.05, 1.17 |
/// | convert | 2^10: 0.06, 0.10 | 2^12: 0.20, 0.14; 2^15: 1.23, 0.41 |
/// | setup | 2^15.3: 2.68, 2.71 | 2^16.9: 1.31, 0.80; 2^17.9: 3.35, 1.65 |
/// | zkey contribute | 2^14: 0.13, 0.12 | 2^15: 0.21, 0.12; 2^18: 1.72, 0.39 |
/// | zkey beacon | 2^14: 0.17, 0.13 | 2^15: 0.21, 0.15; 2^17: 0.64, 0.22 |
///
/// Setup's sizes are [`r1cs_power`]'s: the 2^15.3 is anon-aadhaar, whose domain is 2^21.
///
/// BLS12-381 was Metal's at every size and gives up the ones the CPU led at: prepare at 2^10
/// (0.34 against 0.53; 2^11 is a tie, 2^12 1.44 against 1.02), convert at 2^10 (0.09 against
/// 0.18; 2^12 0.29 against 0.24) and setup of js_1x1_d8, 2^12.7, and keccak256, 2^8.4 (0.20
/// against 0.28 and 0.81 against 0.90; sha256, 2^13.3, 0.80 against 0.68). Its contributions
/// and beacons stay: at 2^10 they took 0.44 and 0.23 against 0.28 and 0.14, and js_1x1_d8's
/// zkey 0.13 and 0.11 against 0.11 and 0.11.
fn step_metal_from(curve: CurveId, step: Step) -> u32 {
    match (curve, step) {
        (CurveId::Bn254, Step::PtauContribute) => 14,
        (CurveId::Bn254, Step::PtauBeacon) => 15,
        (CurveId::Bn254, Step::Setup) => 16,
        (CurveId::Bn254, Step::ZkeyContribute | Step::ZkeyBeacon) => 15,
        (_, Step::Prepare) => 11,
        (_, Step::Convert) => 12,
        (CurveId::Bls12_381, Step::Setup) => 13,
        (CurveId::Bls12_381, _) => 0,
    }
}

/// The backends the fixed rules may name: what is built, but Metal only from macOS 14. On
/// macOS 13 a G2 addition hangs the M1's GPU, and a ceremony command has no CPU to fall back
/// to once it runs. A profile needs no such guard: `speed` drops a backend whose runs fail.
pub fn sound(kind: BackendKind) -> bool {
    kind.built() && (kind != BackendKind::Metal || macos().is_none_or(|major| major >= 14))
}

/// macOS's major version.
fn macos() -> Option<u32> {
    #[cfg(target_os = "macos")]
    {
        profile::sysctl(c"kern.osproductversion")?
            .split('.')
            .next()?
            .parse()
            .ok()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Whether the fixed rule gives `step` to CUDA: BLS12-381's group FFT and key scalings, at
/// any size. On a T4 (g4dn.xlarge) CUDA is 11x the CPU's `ptau prepare phase2` at 2^16 (23 s
/// against 253), 14x its `ptau convert` and 6x its `ptau beacon` (3.4 s against 20.8, and
/// 0.56 against 1.38 at 2^12); only a key as small as js_1x1_d8's pays more for the context
/// than it saves (`zkey beacon` 0.54 s against 0.45). Not the multiexp: setup and zkey verify
/// r1cs of js_2x2_d16 there took 5.65 and 6.03 s on CUDA against 5.45 and 5.74 on the CPU,
/// the device's context costing more than its share of the work. Nor BN254, whose CUDA
/// ceremony has no timed run.
fn step_cuda(curve: CurveId, step: Step) -> bool {
    curve == CurveId::Bls12_381 && !matches!(step, Step::Setup)
}

/// What `auto` is asked to place.
struct Ask {
    curve: CurveId,
    what: &'static str,
    /// The entry of a profile that is about it.
    timed: Option<Timed>,
    /// log2 of its size, `None` where the file did not say.
    power: Option<f64>,
    /// What the fixed rule takes.
    rule: BackendKind,
}

/// A backend and why, for `-v`.
#[derive(Clone, Debug, PartialEq)]
struct Choice {
    kind: BackendKind,
    why: String,
}

/// The profile's backend where it is clear, else the rule's, of the ones that are `able`.
fn decide(
    ask: &Ask,
    threads: usize,
    able: impl Fn(BackendKind) -> bool,
    profile: Option<&Profile>,
) -> Choice {
    let rule = |because: String| Choice {
        kind: match able(ask.rule) {
            true => ask.rule,
            false => BackendKind::Cpu,
        },
        why: format!("fixed rule, {because}"),
    };
    let Some(timed) = ask.timed else {
        return rule("speed does not measure this".into());
    };
    let Some(profile) = profile else {
        return rule("no speed profile".into());
    };
    if profile.machine.threads != threads {
        let of = profile.machine.threads;
        return rule(format!(
            "the speed profile is of {of} threads, not {threads}"
        ));
    }
    let verdict = ask.power.and_then(|power| {
        let entry = profile.get(ask.curve, timed)?;
        entry.verdict(power, &able)
    });
    match verdict {
        None => rule("the speed profile has nothing on this".into()),
        Some(v) => match v.clear {
            Some(kind) => Choice {
                kind,
                why: format!("speed profile: {}", v.text()),
            },
            None => rule(format!("the speed profile cannot tell: {}", v.text())),
        },
    }
}

/// `-v`'s line of a choice.
fn say(ask: &Ask, choice: &Choice) {
    let size = ask.power.map_or(String::new(), |p| {
        let p = format!("{p:.1}");
        format!(" at 2^{}", p.trim_end_matches(".0"))
    });
    log::debug(format_args!(
        "backend auto: {} for {} {}{size} ({})",
        choice.kind.as_str(),
        ask.curve,
        ask.what,
        choice.why
    ));
}

/// Opens what `choice` names. A device that does not open goes to the CPU with a warning:
/// `auto` promised a result, not a device.
fn open<T>(
    ask: &Ask,
    choice: Choice,
    open: impl Fn(BackendKind) -> Result<T>,
) -> Result<(BackendKind, T)> {
    let kind = choice.kind;
    say(ask, &choice);
    match open(kind) {
        Err(e) if kind != BackendKind::Cpu => {
            log::warn(format_args!("{e}; backend auto uses the cpu"));
            Ok((BackendKind::Cpu, open(BackendKind::Cpu)?))
        }
        opened => opened.map(|b| (kind, b)),
    }
}

/// The backend a proof runs on, and its kind.
pub fn prover<C: CliCurve>(
    work: &Workload,
    residency: Residency,
    threads: usize,
) -> Result<(BackendKind, Box<dyn Backend<C>>)> {
    let ask = proof::<C>(work, residency, threads);
    let choice = decide(&ask, threads, |k| k.built(), profile::current());
    open(&ask, choice, |kind| C::backend(kind, work.constant_work))
}

/// The backend a proof of `zkey` runs on and its one-pass load ([`OnePassLoad`]), where it
/// has one and no witness would change the choice, so it can be made before the key is read.
/// `None` leaves both to [`prover`], a device that does not open among them.
pub fn one_pass<C: CliCurve>(
    zkey: &Path,
    constant_work: bool,
    residency: Residency,
    threads: usize,
) -> Option<(BackendKind, Box<dyn OnePassLoad<C>>)> {
    let header = zkey_header::<C>(zkey)?;
    let n_vars = header.n_vars as usize;
    let of = |live| {
        let work = Workload {
            domain_size: header.domain_size as usize,
            n_vars,
            live,
            constant_work,
        };
        let ask = proof::<C>(&work, residency, threads);
        let choice = decide(&ask, threads, |k| k.built(), profile::current());
        (ask, choice)
    };
    let ((ask, least), (_, most)) = (of(0), of(n_vars));
    if least.kind != most.kind {
        return None;
    }
    let one_pass = C::one_pass(least.kind, constant_work).ok()??;
    say(&ask, &least);
    Some((least.kind, one_pass))
}

fn proof<C: CliCurve>(work: &Workload, residency: Residency, threads: usize) -> Ask {
    let timed = match residency {
        Residency::OneShot => Timed::Prove,
        Residency::Resident => Timed::WarmProof,
    };
    Ask {
        curve: C::ID,
        what: timed.name(),
        timed: (!work.constant_work).then_some(timed),
        power: Some(work.power()),
        rule: C::auto_rule(work, residency, threads),
    }
}

/// `--backend` of a ceremony command: `named`, or what `auto` picks for `step` at the size
/// its input has.
pub fn step<C: CeremonyCurve, E: ?Sized>(
    named: CeremonyKind,
    step: Step,
    power: impl FnOnce() -> Option<f64>,
    engine: impl Fn(BackendKind) -> Result<Box<E>>,
) -> Result<Box<E>> {
    if let Some(kind) = named.named() {
        return engine(kind);
    }
    let ask = ceremony(C::ID, step, power(), sound);
    let choice = decide(
        &ask,
        pool_threads(None),
        able(C::ID, step, BackendKind::built),
        profile::current(),
    );
    open(&ask, choice, engine).map(|(_, e)| e)
}

type Built = fn(BackendKind) -> bool;

/// What may run `step`, of the backends that are `built`.
fn able(curve: CurveId, step: Step, built: Built) -> impl Fn(BackendKind) -> bool {
    move |k| {
        let safe = !step.secret() || constant_time(curve, k);
        built(k) && runs(curve, step.seam(), k) && safe
    }
}

fn ceremony(curve: CurveId, step: Step, power: Option<f64>, built: Built) -> Ask {
    let from = f64::from(step_metal_from(curve, step));
    let metal = power.is_some_and(|p| p >= from);
    let rule = if metal && built(BackendKind::Metal) {
        BackendKind::Metal
    } else if step_cuda(curve, step) {
        BackendKind::Cuda
    } else {
        BackendKind::Cpu
    };
    Ask {
        curve,
        what: step.name(),
        timed: step.timed(),
        power,
        rule,
    }
}

/// A ptau's power, from its header. This and the ones below leave a file they cannot read
/// to the command, whose own open says what is wrong with it.
pub fn ptau_power<C: CeremonyCurve>(ptau: &Path) -> Option<f64> {
    Some(f64::from(Ptau::<C>::open(ptau).ok()?.power()))
}

/// log2 of the domain `speed`'s circuit would have for the scalar multiplications setup
/// owes to an r1cs ([`ladders`]): that circuit has ten a constraint and five constraints for
/// eight points. The domain says little: at 2^18 js_16x16_d32 comes to 2^17.9, 2.6 s on the
/// CPU against 1.4 on Metal, and keccak256 to 2^8.4, 0.34 against 0.39. Reading them is
/// a hundredth of the setup.
pub fn r1cs_power<C: CeremonyCurve>(r1cs: &Path) -> Option<f64> {
    let r1cs = R1cs::<C>::open(r1cs).ok()?;
    let ladders = ladders(r1cs.constraint_bytes().ok()?, &C::ID.r_le())?;
    Some((ladders.max(1.0) / 6.25).log2())
}

/// The terms of `constraints` in whole scalar multiplications, `None` where the bytes run
/// out inside one. A coefficient `c` is a ladder as long as the shorter of `c` and `r - c`,
/// up to the half of a scalar the endomorphism leaves; 1 and -1 are none.
fn ladders(constraints: &[u8], r: &[u8]) -> Option<f64> {
    const HALF: u32 = 127;
    let limbs = |b: &[u8; 32]| -> [u64; 4] {
        std::array::from_fn(|i| u64::from_le_bytes(std::array::from_fn(|j| b[8 * i + j])))
    };
    let bits = |x: [u64; 4]| {
        let top = x.iter().rposition(|l| *l != 0);
        top.map_or(0, |i| 64 * i as u32 + x[i].ilog2() + 1)
    };
    let r = limbs(r.try_into().ok()?);
    let minus = |x: [u64; 4]| {
        let mut borrow = false;
        std::array::from_fn(|i| {
            let (d, under) = r[i].overflowing_sub(x[i]);
            let (d, again) = d.overflowing_sub(u64::from(borrow));
            borrow = under || again;
            d
        })
    };
    let steps = |term: &[u8; TERM_BYTES]| {
        let c = limbs(term.last_chunk().unwrap_or(&[0; 32]));
        match bits(c).min(bits(minus(c))) {
            0 | 1 => 0,
            n => u64::from(n.min(HALF)),
        }
    };
    let mut rest = constraints;
    let mut all = 0;
    while !rest.is_empty() {
        let (count, terms) = rest.split_first_chunk::<4>()?;
        let bytes = (u32::from_le_bytes(*count) as usize).checked_mul(TERM_BYTES)?;
        let (terms, after) = terms.split_at_checked(bytes)?;
        all += terms.as_chunks().0.iter().map(steps).sum::<u64>();
        rest = after;
    }
    Some(all as f64 / f64::from(HALF))
}

/// The power of a zkey's domain, from its header.
pub fn zkey_power<C: CeremonyCurve>(zkey: &Path) -> Option<f64> {
    let domain = zkey_header::<C>(zkey)?.domain_size;
    domain.checked_ilog2().map(f64::from)
}

fn zkey_header<C: Curve>(path: &Path) -> Option<zkey::Header<C>> {
    let file = BinFile::open(path, zkey::MAGIC, zkey::MAX_VERSION).ok()?;
    zkey::Header::<C>::read(file.unique_section(zkey::S_HEADER).ok()?).ok()
}

/// The power a challenge file is of: its size is `4 sG1 + sG2` a point and under one of
/// those more.
pub fn challenge_power<C: CeremonyCurve>(challenge: &Path) -> Option<f64> {
    let per = (4 * C::SG1 + C::SG2) as u64;
    let points = std::fs::metadata(challenge).ok()?.len() / per;
    points.checked_ilog2().map(f64::from)
}

/// The power of the domain of bellman's params, one more than the count of its H query,
/// which follows the verifying key.
pub fn bellman_power<C: CeremonyCurve>(params: &Path) -> Option<f64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(params).ok()?;
    let mut count = |at: u64| {
        let mut n = [0u8; 4];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut n).ok()?;
        Some(u64::from(u32::from_be_bytes(n)))
    };
    let (sg1, sg2) = (C::SG1 as u64, C::SG2 as u64);
    let ic = 3 * (sg1 + sg2);
    let n = count(ic)?;
    let h = count(ic + 4 + n * sg1)?;
    (h + 1).checked_ilog2().map(f64::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::Fr;

    fn work(domain_size: usize, n_vars: usize, live: usize, constant_work: bool) -> Workload {
        Workload {
            domain_size,
            n_vars,
            live,
            constant_work,
        }
    }

    #[test]
    fn zero_and_one_are_not_live() {
        let w = [
            Fr::from(0u64),
            Fr::from(1u64),
            Fr::from(2u64),
            -Fr::from(1u64),
        ];
        assert_eq!(live_scalars(&w), 2);
        assert_eq!(live_scalars::<Fr>(&[]), 0);
    }

    #[test]
    fn constant_work_counts_every_wire() {
        assert_eq!(work(1 << 16, 59_170, 0, false).cpu_points(), 1 << 16);
        assert_eq!(
            work(1 << 16, 59_170, 0, true).cpu_points(),
            (1 << 16) + 59_170
        );
        assert_eq!(
            work(1 << 15, 20_154, 18_406, false).cpu_points(),
            32_768 + 18_406
        );
    }

    #[test]
    fn without_cuda_auto_is_the_cpu() {
        let huge = work(1 << 24, 1 << 24, 1 << 24, false);
        for r in [Residency::OneShot, Residency::Resident] {
            assert_eq!(choose(&huge, r, 1, false), BackendKind::Cpu);
            assert_eq!(choose(&huge, r, 1, true), BackendKind::Cuda);
        }
    }

    #[test]
    fn a_tiny_circuit_stays_on_the_cpu_in_every_mode() {
        for cw in [false, true] {
            let tiny = work(4, 6, 5, cw);
            for r in [Residency::OneShot, Residency::Resident] {
                assert_eq!(choose(&tiny, r, 1, true), BackendKind::Cpu, "{r:?} {cw}");
            }
        }
    }

    /// One proof per process pays CUDA's setup, so it needs more work before CUDA pays.
    #[test]
    fn one_shot_needs_more_work_than_resident() {
        for cw in [false, true] {
            assert!(threshold(Residency::OneShot, cw) > threshold(Residency::Resident, cw));
        }
    }

    /// `(name, domain_size, n_vars, live)` of the measured ladder, and the faster backend on a
    /// T4 per box (4 and 8 threads) as `[warm var, warm cw, one-shot var, one-shot cw]`,
    /// `c` cpu, `g` cuda, `.` within 5% either way. bench/results/cuda-auto-2026-11-11.md.
    const LADDER: &[(&str, usize, usize, usize, &str, &str)] = &[
        ("tiny_mul", 8, 6, 5, "cccc", "cccc"),
        ("chain_120", 128, 122, 121, "cccc", "cccc"),
        ("chain_500", 512, 502, 501, "ggcc", "cccc"),
        ("chain_2000", 2048, 2002, 2001, "ggcc", "ggcc"),
        ("js_1x1_d8", 4096, 3373, 3234, "ggcc", "ggcc"),
        ("js_2x2_d16", 16384, 10194, 9906, "ggcc", "ggcc"),
        ("js_2x2_d32", 32768, 18002, 17682, "ggcc", "ggcc"),
        ("railgun-01x01", 32768, 20154, 18406, "ggcc", "ggcc"),
        ("tornado", 32768, 28300, 27595, "ggcc", "ggcc"),
        ("sha256", 65536, 59170, 0, "ggc.", "ggcc"),
        ("js_8x8_d32", 131072, 70640, 69372, "gggg", "ggcc"),
        ("js_16x16_d32", 262144, 140824, 138292, "gggg", "gggg"),
        ("railgun-13x01", 262144, 141499, 139399, "gggg", "ggg."),
        ("rsa2048", 262144, 190035, 5254, "gggg", "ggcg"),
        ("keccak256", 262144, 240257, 0, "gggg", "ggcg"),
        ("anon-aadhaar", 2097152, 1101048, 87385, "gggg", "gggg"),
    ];

    #[test]
    fn auto_picks_the_faster_backend_on_every_measured_circuit() {
        let cells = [
            (Residency::Resident, false),
            (Residency::Resident, true),
            (Residency::OneShot, false),
            (Residency::OneShot, true),
        ];
        for &(name, domain, n_vars, live, x4, x8) in LADDER {
            for (threads, want) in [(4, x4), (8, x8)] {
                for (&(r, cw), want) in cells.iter().zip(want.chars()) {
                    let got = choose(&work(domain, n_vars, live, cw), r, threads, true);
                    let ok = match want {
                        'c' => got == BackendKind::Cpu,
                        'g' => got == BackendKind::Cuda,
                        _ => true,
                    };
                    assert!(ok, "{name} {threads} threads {r:?} cw={cw}: {got:?}");
                }
            }
        }
    }

    #[test]
    fn threads_given_on_the_command_line_are_the_pool() {
        assert_eq!(pool_threads(Some(3)), 3);
        assert!(pool_threads(None) >= 1);
    }

    /// The threshold is per thread: the same circuit on a bigger CPU pool can stay there.
    #[test]
    fn more_cpu_threads_keep_more_on_the_cpu() {
        let t = threshold(Residency::OneShot, false);
        let w = work(t * 2, t * 2, 0, false);
        assert_eq!(choose(&w, Residency::OneShot, 1, true), BackendKind::Cuda);
        assert_eq!(choose(&w, Residency::OneShot, 4, true), BackendKind::Cpu);
    }

    use crate::profile::tests::{entry, profile, scratch, CROSSING};
    use snarkrs_field::{bls12_381::Bls12_381, Bn254};
    use BackendKind::{Cpu, Cuda, Metal, Wgpu};

    fn ask(timed: Option<Timed>, power: f64, rule: BackendKind) -> Ask {
        Ask {
            curve: CurveId::Bn254,
            what: "a test",
            timed,
            power: Some(power),
            rule,
        }
    }

    /// The profile where it is clear, on either side of its crossover near 2^13.6; the rule
    /// where there is none, or one that is rough, even, of other commands or other threads.
    #[test]
    fn a_clear_profile_decides_and_the_rule_otherwise() {
        let setup = Some(Timed::Setup);
        let sure = profile(vec![entry(Timed::Setup, 1.0, &CROSSING)]);
        let rough = profile(vec![entry(Timed::Setup, 0.5, &CROSSING)]);
        let mut elsewhere = sure.clone();
        elsewhere.machine.threads = 4;
        let other = profile(vec![entry(Timed::Prove, 1.0, &CROSSING)]);
        let mut bls = sure.clone();
        bls.entries[0].curve = CurveId::Bls12_381;
        let alone = profile(vec![entry(Timed::Setup, 1.0, &CROSSING[..1])]);
        for (profile, timed, power, want) in [
            (Some(&sure), setup, 12.0, Ok(Cpu)),
            (
                Some(&sure),
                setup,
                13.6,
                Err("fixed rule, the speed profile cannot tell"),
            ),
            (Some(&sure), setup, 15.0, Ok(Metal)),
            (
                Some(&sure),
                setup,
                40.0,
                Err("fixed rule, the speed profile has nothing"),
            ),
            (
                Some(&rough),
                setup,
                15.0,
                Err("fixed rule, the speed profile cannot tell"),
            ),
            (
                Some(&elsewhere),
                setup,
                15.0,
                Err("fixed rule, the speed profile is of 4"),
            ),
            (
                Some(&other),
                setup,
                15.0,
                Err("fixed rule, the speed profile has nothing"),
            ),
            (
                Some(&bls),
                setup,
                15.0,
                Err("fixed rule, the speed profile has nothing"),
            ),
            (
                Some(&alone),
                setup,
                15.0,
                Err("fixed rule, the speed profile has nothing"),
            ),
            (None, setup, 15.0, Err("fixed rule, no speed profile")),
            (
                Some(&sure),
                None,
                15.0,
                Err("fixed rule, speed does not measure"),
            ),
        ] {
            for rule in [Cpu, Metal] {
                let got = decide(&ask(timed, power, rule), 8, |_| true, profile);
                match want {
                    Ok(kind) => {
                        assert_eq!(got.kind, kind, "{}", got.why);
                        assert!(got.why.starts_with("speed profile: cpu "), "{}", got.why);
                    }
                    Err(why) => {
                        assert_eq!(got.kind, rule, "{}", got.why);
                        assert!(got.why.starts_with(why), "{}", got.why);
                    }
                }
            }
        }
        // Nothing past a header that did not read.
        let mut unread = ask(setup, 0.0, Cpu);
        unread.power = None;
        assert_eq!(decide(&unread, 8, |_| true, Some(&sure)).kind, Cpu);
    }

    /// A profile that has every backend a thousand times the CPU moves no contribution onto
    /// one that would apply the secret key in variable time, or that has no kernel for it.
    #[test]
    fn a_contribution_never_leaves_the_constant_time_paths() {
        for curve in CurveId::ALL {
            for step in [Step::PtauContribute, Step::ZkeyContribute] {
                assert!(step.secret());
                for fast in [Metal, Cuda, Wgpu] {
                    let lines = [(Cpu, 0.0, 1e-2), (fast, 0.0, 1e-5)];
                    let mut p = profile(vec![entry(step.timed().unwrap(), 1.0, &lines)]);
                    p.entries[0].curve = curve;
                    for power in [8.0, 14.0, 22.0] {
                        let ask = ceremony(curve, step, Some(power), |_| true);
                        let able = able(curve, step, |_| true);
                        for profile in [Some(&p), None] {
                            let kind = decide(&ask, 8, &able, profile).kind;
                            assert!(constant_time(curve, kind), "{curve} {step:?} {kind:?}");
                            assert!(runs(curve, CeremonySeam::KeyScale, kind));
                        }
                        let safe = constant_time(curve, fast);
                        let kind = decide(&ask, 8, &able, Some(&p)).kind;
                        assert_eq!(kind == fast, safe, "{curve} {step:?} {fast:?}");
                    }
                }
            }
        }
        // BACKENDS.md: CUDA has the ladder on BLS12-381 alone, wgpu on neither.
        assert!(!constant_time(CurveId::Bn254, Cuda) && constant_time(CurveId::Bls12_381, Cuda));
        assert!(CurveId::ALL.iter().all(|c| !constant_time(*c, Wgpu)));
    }

    /// What is not built is neither the profile's nor the rule's.
    #[test]
    fn a_backend_this_binary_lacks_is_not_chosen() {
        let p = profile(vec![entry(Timed::Prepare, 1.0, &CROSSING)]);
        for curve in CurveId::ALL {
            let cpu = |k| k == Cpu;
            let ask = ceremony(curve, Step::Prepare, Some(20.0), cpu);
            let able = able(curve, Step::Prepare, cpu);
            assert_eq!(decide(&ask, 8, able, Some(&p)).kind, Cpu);
        }
    }

    #[test]
    fn the_capabilities_are_the_constructors() {
        use crate::curve::CliCeremony;
        fn check<C: CliCeremony>() {
            for kind in BackendKind::ALL.into_iter().filter(|k| !k.built()) {
                assert!(C::key_scale(kind).is_err(), "{kind:?}");
            }
            // wgpu is refused by name whether or not it is built.
            assert!(!runs(C::ID, CeremonySeam::Msm, Wgpu) && C::msm(Wgpu).is_err());
            assert!(!runs(C::ID, CeremonySeam::GroupFft, Wgpu) && C::group_fft(Wgpu).is_err());
        }
        check::<Bn254>();
        check::<Bls12_381>();
        assert!(
            Bn254::key_scale(Cuda).is_err() && !runs(CurveId::Bn254, CeremonySeam::KeyScale, Cuda)
        );
    }

    #[test]
    fn a_device_that_does_not_open_goes_to_the_cpu() {
        let choice = |kind| Choice {
            kind,
            why: String::new(),
        };
        let ask = ask(None, 15.0, Cpu);
        let opens = |only: BackendKind| {
            move |kind| match kind == only {
                true => Ok(kind),
                false => Err(anyhow::anyhow!("no device")),
            }
        };
        assert_eq!(
            open(&ask, choice(Metal), opens(Metal)).unwrap(),
            (Metal, Metal)
        );
        assert_eq!(open(&ask, choice(Metal), opens(Cpu)).unwrap(), (Cpu, Cpu));
        assert!(open(&ask, choice(Cpu), opens(Metal)).is_err());
        // A named backend that does not open is an error.
        let engine = |kind| match kind {
            Cpu => Ok(Box::new(kind)),
            _ => Err(anyhow::anyhow!("no device")),
        };
        let named = step::<Bn254, _>(CeremonyKind::Metal, Step::Setup, || None, engine);
        assert!(named.is_err());
        let auto = step::<Bn254, _>(CeremonyKind::Auto, Step::Setup, || None, engine);
        assert_eq!(*auto.unwrap(), Cpu);
    }

    /// Constant work is not what `speed` runs, so no profile is asked about it.
    #[test]
    fn constant_work_goes_by_the_fixed_rule() {
        for residency in [Residency::OneShot, Residency::Resident] {
            let big = |cw| work(1 << 20, 1 << 19, 1 << 19, cw);
            assert!(proof::<Bn254>(&big(false), residency, 8).timed.is_some());
            assert!(proof::<Bn254>(&big(true), residency, 8).timed.is_none());
            assert_eq!(proof::<Bls12_381>(&big(true), residency, 8).rule, Cpu);
        }
    }

    /// `speed`'s circuit is of its own domain, and one of zeros and ones of a smaller one.
    #[test]
    fn a_proofs_size_is_that_of_speeds_circuit_with_its_work() {
        let synthetic = work(1 << 16, 5 << 13, 5 << 13, false);
        assert_eq!(synthetic.power(), 16.0);
        let bits = work(1 << 16, 59_170, 0, false);
        assert!((bits.power() - 15.3).abs() < 0.01, "{}", bits.power());
    }

    #[test]
    fn a_files_size_is_read_from_its_header() {
        use snarkrs_ceremony::{bellman, challenge, phase1};
        let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/fixtures/multiplier");
        let dir = scratch("sizes");
        let file = |name| dir.join(name);
        let zkey = tiny.join("circuit.zkey");
        let domain = ProvingKey::<Bn254>::load(&zkey).unwrap().domain_size;
        let power = Some(f64::from(domain.ilog2()));
        assert_eq!(zkey_power::<Bn254>(&zkey), power);
        bellman::export_bellman::<Bn254>(&zkey, &file("params")).unwrap();
        assert_eq!(bellman_power::<Bn254>(&file("params")), power);
        fn phase_one<C: CeremonyCurve>(ptau: &Path, exported: &Path) {
            for p in [1, 4, 7] {
                phase1::ptau_new::<C>(p, ptau).unwrap();
                challenge::export_challenge::<C>(ptau, exported).unwrap();
                assert_eq!(ptau_power::<C>(ptau), Some(f64::from(p)));
                assert_eq!(challenge_power::<C>(exported), Some(f64::from(p)));
            }
        }
        phase_one::<Bn254>(&file("ptau"), &file("challenge"));
        phase_one::<Bls12_381>(&file("ptau"), &file("challenge"));
        // Not one of them, and no file at all.
        for path in [file("ptau"), file("missing")] {
            assert_eq!(zkey_power::<Bn254>(&path), None);
            assert_eq!(r1cs_power::<Bn254>(&path), None);
            assert_eq!(ptau_power::<Bn254>(&path), None);
        }
        assert_eq!(bellman_power::<Bn254>(&file("missing")), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_coefficient_of_one_or_minus_one_is_no_ladder() {
        use ark_ff::{BigInteger, Field, One};
        let r = CurveId::Bn254.r_le();
        let bytes = |lists: &[&[Fr]]| {
            let mut out = Vec::new();
            for list in lists {
                out.extend((list.len() as u32).to_le_bytes());
                for c in *list {
                    out.extend(7u32.to_le_bytes());
                    out.extend(c.into_bigint().to_bytes_le());
                }
            }
            out
        };
        let (one, two) = (Fr::one(), Fr::from(2u64));
        let row = bytes(&[&[one, -one, two], &[], &[-two, one]]);
        assert_eq!(ladders(&row, &r), Some(2.0 * 2.0 / 127.0));
        assert_eq!(ladders(&[], &r), Some(0.0));
        // Half a scalar is as long as they get, and minus a small one is a small one.
        let long = Fr::from(3u64).inverse().unwrap();
        assert_eq!(ladders(&bytes(&[&[long, -long]]), &r), Some(2.0));
        let byte = Fr::from(255u64);
        assert_eq!(
            ladders(&bytes(&[&[byte], &[-byte]]), &r),
            Some(16.0 / 127.0)
        );
        assert_eq!(ladders(&row[..row.len() - 1], &r), None);
        assert_eq!(ladders(&u32::MAX.to_le_bytes(), &r), None);
    }
}
