//! Faults at small sizes: every submission of a proof failed in each way the driver fails
//! one, and every dispatch cut short, must still give the CPU's MSM results through the
//! retry; a fault no retry gets past must be a device error, and the circuit must prove
//! correctly after it.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::Path;

use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::bls12_381::{ProvingKey, Witness};
use snarkrs_groth16::bls_cpu::BlsCpuBackend;
use snarkrs_groth16::{Backend, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};

use super::BlsMetalBackend;
use crate::cb::inject::{self, Fault, Rest};

fn load(name: &str) -> Option<(ProvingKey, Vec<Fr>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts-bls12381")
        .join(name);
    if !dir.join("circuit.zkey").is_file() {
        resources::skip(format_args!("no {}", dir.display()));
        return None;
    }
    Some((
        ProvingKey::load_unchecked(&dir.join("circuit.zkey")).unwrap(),
        Witness::load(&dir.join("circuit.wtns")).unwrap().0,
    ))
}

/// The MSM results with `l_g1 + h_g1` folded into `l_g1`, so two backends that split them
/// differently compare equal.
fn merged(m: MsmOutputsOf<Bls12_381>) -> MsmOutputsOf<Bls12_381> {
    MsmOutputsOf {
        l_g1: m.l_g1 + m.h_g1,
        h_g1: Default::default(),
        ..m
    }
}

fn run(
    c: &dyn PreparedCircuit<Bls12_381>,
    w: &[Fr],
) -> Result<MsmOutputsOf<Bls12_381>, ProveError> {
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
    let Some((pk, w)) = load("tiny_mul") else {
        return;
    };
    let _reset = Reset;
    let want = merged(
        BlsCpuBackend::new()
            .prepare(load("tiny_mul").unwrap().0)
            .unwrap()
            .h_and_msms(&w, &mut StageTimings::default())
            .unwrap(),
    );
    let c = BlsMetalBackend::new().unwrap().prepare_circuit(pk).unwrap();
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
        // hit that way; the cuts below drop the token of every other buffer.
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
    eprintln!(
        "tiny_mul: {submissions} submissions and {dispatches} dispatches survive every fault"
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
    let cpu = BlsCpuBackend::new()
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
