//! Faults at small sizes: every submission of a proof failed in each way the driver fails
//! one, and every dispatch cut short, must still give the CPU's MSM results through the
//! retry; a fault no retry gets past must be a device error, and the circuit must prove
//! correctly after it. The same under constant work, which also must submit and dispatch
//! the same whatever the witness holds.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::Path;

use ark_std::UniformRand;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{Backend, MsmOutputs, PreparedCircuit, ProveError, StageTimings};

use super::BlsMetalBackend;
use crate::cb::inject::{self, Fault, Rest};

fn load(name: &str) -> Option<(ProvingKey<Bls12_381>, Witness<Bls12_381>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts-bls12381")
        .join(name);
    if !dir.join("circuit.zkey").is_file() {
        resources::skip(format_args!("no {}", dir.display()));
        return None;
    }
    Some((
        ProvingKey::<Bls12_381>::load_unchecked(&dir.join("circuit.zkey")).unwrap(),
        Witness::<Bls12_381>::load(&dir.join("circuit.wtns")).unwrap(),
    ))
}

/// The MSM results with `l_g1 + h_g1` folded into `l_g1`, so two backends that split them
/// differently compare equal.
fn merged(m: MsmOutputs<Bls12_381>) -> MsmOutputs<Bls12_381> {
    MsmOutputs {
        l_g1: m.l_g1 + m.h_g1,
        h_g1: Default::default(),
        ..m
    }
}

fn run(c: &dyn PreparedCircuit<Bls12_381>, w: &[Fr]) -> Result<MsmOutputs<Bls12_381>, ProveError> {
    c.h_and_msms(w, &mut StageTimings::default()).map(merged)
}

/// Resets the injector however the test leaves.
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        inject::arm(None);
    }
}

#[test]
fn faults_at_every_submission_and_dispatch_are_retried_to_the_cpu_result() {
    faults_are_retried(BlsMetalBackend::new, "tiny_mul");
}

#[test]
fn constant_work_faults_are_retried_to_the_cpu_result() {
    faults_are_retried(BlsMetalBackend::constant_work, "tiny_mul");
}

/// The same on a witness the backend groups by value, where an attempt waits on the
/// pre-sums' buffers, reads them back and encodes the witness plan behind H.
#[test]
fn grouped_witness_faults_are_retried_to_the_cpu_result() {
    faults_are_retried(BlsMetalBackend::new, "js_2x2_d16");
}

/// Keeps the ones sums on the device until dropped.
struct DeviceOnes;
impl DeviceOnes {
    fn new() -> Self {
        super::backend::DEVICE_ONES.set(true);
        Self
    }
}
impl Drop for DeviceOnes {
    fn drop(&mut self) {
        super::backend::DEVICE_ONES.set(false);
    }
}

/// The same with the ones sums on the device, where a proof with more ones than the host
/// takes has them: their three dispatches and partials under every fault.
#[test]
fn device_ones_faults_are_retried_to_the_cpu_result() {
    let _device = DeviceOnes::new();
    faults_are_retried(BlsMetalBackend::new, "tiny_mul");
}

/// The ones sums on the host and on the device both give the CPU's MSMs, the host's with
/// two or three dispatches fewer, and a wrong store behind any wait is still refused with the
/// device's partials read back.
#[test]
fn ones_sums_agree_on_the_host_and_the_device() {
    let _reset = Reset;
    for name in ["tiny_mul", "js_1x1_d8", "js_2x2_d16"] {
        let Some((pk, w)) = load(name) else {
            return;
        };
        let want = merged(
            CpuBackend::<Bls12_381>::new()
                .prepare(load(name).unwrap().0)
                .unwrap()
                .h_and_msms(&w, &mut StageTimings::default())
                .unwrap(),
        );
        let c = BlsMetalBackend::new().unwrap().prepare_circuit(pk).unwrap();
        let c: &dyn PreparedCircuit<Bls12_381> = &c;
        inject::arm(None);
        assert_eq!(run(c, &w).unwrap(), want, "{name}, host");
        let host = inject::dispatches();
        let _device = DeviceOnes::new();
        inject::arm(None);
        assert_eq!(run(c, &w).unwrap(), want, "{name}, device");
        // L's is not encoded when every one is public.
        let more = inject::dispatches() - host;
        assert!((2..=3).contains(&more), "{name}: {more}");
    }
    let _device = DeviceOnes::new();
    wrong_stores_are_retried("js_1x1_d8");
}

/// The same with every accumulation cut in time, five entries of a slice a dispatch and
/// the open runs in their state slots between two, which a circuit this small is not on
/// its own: a retry runs over the state a stopped attempt left.
#[test]
fn cut_accumulation_faults_are_retried_to_the_cpu_result() {
    struct Unforce;
    impl Drop for Unforce {
        fn drop(&mut self) {
            super::msm::force_dispatches(None);
        }
    }
    let _unforce = Unforce;
    super::msm::force_dispatches(Some((usize::MAX, 5)));
    faults_are_retried(BlsMetalBackend::new, "js_2x2_d16");
}

fn faults_are_retried(backend: fn() -> Result<BlsMetalBackend, ProveError>, name: &str) {
    let Some((pk, w)) = load(name) else {
        return;
    };
    let _reset = Reset;
    inject::quick_retries(true);
    let want = merged(
        CpuBackend::<Bls12_381>::new()
            .prepare(load(name).unwrap().0)
            .unwrap()
            .h_and_msms(&w, &mut StageTimings::default())
            .unwrap(),
    );
    let c = backend().unwrap().prepare_circuit(pk).unwrap();
    // Steering would move the split between runs, and with it the dispatch count.
    c.pin_g2_share(Some(500));
    let c: &dyn PreparedCircuit<Bls12_381> = &c;
    inject::arm(None);
    assert_eq!(run(c, &w).unwrap(), want);
    let (submissions, dispatches) = (inject::calls(), inject::dispatches());
    assert!(
        submissions > 4 && dispatches > 10,
        "{submissions} {dispatches}"
    );
    for fault in [
        Fault::Status,
        Fault::Ignored,
        Fault::Stale,
        Fault::MissingToken,
    ] {
        // A missing token is armed at encode time by the count of waits so far, and an
        // attempt encodes every buffer before its first wait, so only the first can be
        // hit that way; the cuts below drop the token of every other buffer. A grouped
        // witness's plan is encoded after the pre-sums' waits, so its first buffer is
        // hit that way too and the rest of the indices never fire.
        let ats = if fault == Fault::MissingToken {
            0..1
        } else {
            0..submissions
        };
        for at in ats {
            inject::arm_with(Some((at, fault)), false);
            assert_eq!(run(c, &w).unwrap(), want, "submission {at}, {fault:?}");
            assert!(inject::fired(), "submission {at}, {fault:?}");
        }
    }
    for rest in [Rest::Buffer, Rest::Attempt] {
        for at in 0..dispatches {
            inject::arm_cut(at, rest);
            assert_eq!(run(c, &w).unwrap(), want, "dispatch {at}, {rest:?}");
            assert!(inject::fired(), "dispatch {at}, {rest:?}");
        }
    }
    for (fault, at) in [(Fault::Ignored, submissions - 1), (Fault::MissingToken, 0)] {
        inject::arm_with(Some((at, fault)), true);
        assert!(
            matches!(run(c, &w), Err(ProveError::Device { .. })),
            "{fault:?} on every attempt"
        );
        inject::arm(None);
        assert_eq!(run(c, &w).unwrap(), want, "after {fault:?}");
    }
    eprintln!("{name}: {submissions} submissions and {dispatches} dispatches survive every fault");
}

/// One store behind each submission in turn wrong with status and token in place (BUG-28),
/// on a partial the combine adds: the readback checks refuse it and the attempt runs again
/// to the CPU's result, on both work modes and both paths.
#[test]
fn a_wrong_partial_is_retried_to_the_cpu_result() {
    wrong_stores_are_retried("js_1x1_d8");
}

/// The same on a witness the backend groups by value: the pre-sums the host reads back
/// and normalises are behind a wait of their own, and a wrong one is refused there.
#[test]
fn a_wrong_pre_sum_is_retried_to_the_cpu_result() {
    wrong_stores_are_retried("js_2x2_d16");
}

fn wrong_stores_are_retried(name: &str) {
    let Some((_, w)) = load(name) else {
        return;
    };
    let _reset = Reset;
    inject::quick_retries(true);
    let cpu = CpuBackend::<Bls12_381>::new()
        .prepare(load(name).unwrap().0)
        .unwrap();
    let mut t = StageTimings::default();
    let want = merged(cpu.h_and_msms(&w, &mut t).unwrap());
    let h_cpu = cpu.compute_h(&w, &mut t).unwrap();
    let want_two = cpu.msms(&w, &h_cpu, &mut t).unwrap();
    for backend in [BlsMetalBackend::new, BlsMetalBackend::constant_work] {
        let pk = load(name).unwrap().0;
        let c = backend().unwrap().prepare_circuit(pk).unwrap();
        let c: &dyn PreparedCircuit<Bls12_381> = &c;
        inject::arm(None);
        assert_eq!(run(c, &w).unwrap(), want);
        let submissions = inject::calls();
        for at in 0..submissions {
            inject::arm_with(Some((at, Fault::WrongStore)), false);
            assert_eq!(run(c, &w).unwrap(), want, "wait {at}");
            assert!(inject::fired(), "wait {at}");
            assert!(inject::calls() > submissions, "wait {at}: no retry");
        }
        let h = c.compute_h(&w, &mut t).unwrap();
        inject::arm(None);
        assert_eq!(c.msms(&w, &h, &mut t).unwrap(), want_two);
        let submissions = inject::calls();
        for at in 0..submissions {
            inject::arm_with(Some((at, Fault::WrongStore)), false);
            assert_eq!(c.msms(&w, &h, &mut t).unwrap(), want_two, "msms wait {at}");
            assert!(inject::fired(), "msms wait {at}");
            assert!(inject::calls() > submissions, "msms wait {at}: no retry");
        }
    }
}

/// The H scan refuses a word at BLS12-381's `r` and above, and passes `r - 1`.
#[test]
fn an_h_word_outside_the_field_is_found() {
    use objc2_metal::MTLBuffer;
    use snarkrs_gpu_layout::bls12_381::{PackedScalar, FR_MODULUS};
    let device = crate::mtl::system_default().expect("no Metal device");
    let n = (1 << 16) + 3;
    let buf = super::stages::fr_buffer(&device, n).unwrap();
    // SAFETY: shared storage of `n` scalars, nothing in flight.
    let words =
        unsafe { core::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut PackedScalar, n) };
    words.fill(PackedScalar::default());
    let mut below = FR_MODULUS;
    below[0] -= 1;
    words[5] = PackedScalar { v: below };
    assert_eq!(crate::stages::off_field(&buf, n, &FR_MODULUS), None);
    words[1 << 16] = PackedScalar { v: FR_MODULUS };
    words[n - 1] = PackedScalar { v: [u32::MAX; 8] };
    assert_eq!(
        crate::stages::off_field(&buf, n, &FR_MODULUS),
        Some((2, 1 << 16))
    );
}

/// The two-call path (`compute_h`, then `msms` on the device handle) under a fault in
/// its submissions, and `msms` over a host H.
#[test]
fn the_two_call_path_retries_too() {
    let Some((pk, w)) = load("js_1x1_d8") else {
        return;
    };
    let _reset = Reset;
    let cpu = CpuBackend::<Bls12_381>::new()
        .prepare(load("js_1x1_d8").unwrap().0)
        .unwrap();
    let mut t = StageTimings::default();
    let h_cpu = cpu.compute_h(&w, &mut t).unwrap();
    let want = cpu.msms(&w, &h_cpu, &mut t).unwrap();
    let c = BlsMetalBackend::new().unwrap().prepare(pk).unwrap();
    for at in [None, Some(0), Some(2), Some(3)] {
        inject::arm(at);
        let h = c.compute_h(&w, &mut t).unwrap();
        assert_eq!(c.h_to_host(&h).unwrap(), h_cpu.to_host().unwrap(), "{at:?}");
        inject::arm(at.map(|a| a % 2));
        assert_eq!(c.msms(&w, &h, &mut t).unwrap(), want, "{at:?}");
        inject::arm(None);
        assert_eq!(c.msms(&w, &h_cpu, &mut t).unwrap(), want, "host H");
    }
}

/// Witnesses of every pattern over a key's length: the real one, then all zeros, all ones,
/// bits, one value repeated and dense values, wire 0 kept at one. Only the first has H a
/// quotient; the MSMs and the proof are comparable on all of them.
fn patterns(w: &[Fr]) -> Vec<(&'static str, Vec<Fr>)> {
    let mut rng = ark_std::test_rng();
    let n = w.len();
    let v = Fr::rand(&mut rng);
    let mut out = vec![
        ("witness", w.to_vec()),
        ("zeros", vec![Fr::from(0u64); n]),
        ("ones", vec![Fr::from(1u64); n]),
        ("bits", (0..n).map(|i| Fr::from((i % 2) as u64)).collect()),
        ("one value", vec![v; n]),
        ("dense", (0..n).map(|_| Fr::rand(&mut rng)).collect()),
    ];
    for (_, w) in &mut out {
        w[0] = Fr::from(1u64);
    }
    out
}

/// Constant work on every witness pattern: the one-submission path and the two-call one
/// give the CPU constant-work backend's points, with a share of B-in-G2 on the GPU, and
/// every proof submits the same command buffers and dispatches the same kernels whatever
/// the witness holds. The variable path is shown to dispatch differently on the same
/// witnesses, so the count is known to see the difference.
#[test]
fn constant_work_dispatches_the_same_on_every_witness() {
    for name in ["tiny_mul", "js_1x1_d8"] {
        let Some((pk, w)) = load(name) else {
            return;
        };
        let _reset = Reset;
        let cpu = CpuBackend::<Bls12_381>::constant_work()
            .prepare(load(name).unwrap().0)
            .unwrap();
        let constant = BlsMetalBackend::constant_work()
            .unwrap()
            .prepare_circuit(pk)
            .unwrap();
        constant.pin_g2_share(Some(500));
        let variable = BlsMetalBackend::new()
            .unwrap()
            .prepare_circuit(load(name).unwrap().0)
            .unwrap();
        variable.pin_g2_share(Some(500));
        let mut shapes = Vec::new();
        let mut varied = Vec::new();
        for (pattern, w) in patterns(&w) {
            let mut t = StageTimings::default();
            let want = cpu.h_and_msms(&w, &mut t).map(merged).unwrap();
            inject::arm(None);
            assert_eq!(run(&constant, &w).unwrap(), want, "{name} {pattern}");
            shapes.push((inject::calls(), inject::dispatches()));
            inject::arm(None);
            assert_eq!(
                run(&variable, &w).unwrap(),
                want,
                "{name} {pattern} variable"
            );
            varied.push((inject::calls(), inject::dispatches()));

            let h_cpu = cpu.compute_h(&w, &mut t).unwrap();
            let h = constant.compute_h(&w, &mut t).unwrap();
            assert_eq!(
                constant.h_to_host(&h).unwrap(),
                h_cpu.to_host().unwrap(),
                "{name} {pattern} h"
            );
            let want = cpu.msms(&w, &h_cpu, &mut t).unwrap();
            assert_eq!(
                constant.msms(&w, &h, &mut t).unwrap(),
                want,
                "{name} {pattern} msms"
            );
        }
        assert!(shapes.iter().all(|s| *s == shapes[0]), "{name}: {shapes:?}");
        assert!(varied.iter().any(|s| *s != varied[0]), "{name}: {varied:?}");
        eprintln!(
            "{name}: constant work {:?} (submissions, dispatches) on six witnesses, variable {varied:?}",
            shapes[0]
        );
    }
}
