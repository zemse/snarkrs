//! Faults on the device: every readback of a proof coming back with one wrong word must
//! still give the CPU's MSM results through the retry; a fault no retry gets past must be a
//! device error, and the circuit must prove correctly after it.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::PathBuf;

use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::bls12_381::{ProvingKey, Witness};
use snarkrs_groth16::bls_cpu::BlsCpuBackend;
use snarkrs_groth16::{Backend, MsmOutputsOf, PreparedCircuit, ProveError, StageTimings};

use super::BlsCudaBackend;
use crate::fault::inject::{self, Fault};

/// `G16_BLS_ARTIFACTS`, else the checkout's `bench/artifacts-bls12381`.
fn root() -> PathBuf {
    std::env::var_os("G16_BLS_ARTIFACTS").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381"),
        PathBuf::from,
    )
}

fn load(name: &str) -> Option<(ProvingKey, Vec<Fr>)> {
    let dir = root().join(name);
    if !dir.join("circuit.zkey").is_file() {
        resources::skip(format_args!("no {}", dir.display()));
        return None;
    }
    Some((
        ProvingKey::load_unchecked(&dir.join("circuit.zkey")).unwrap(),
        Witness::load(&dir.join("circuit.wtns")).unwrap().0,
    ))
}

fn backend() -> Option<BlsCudaBackend> {
    match BlsCudaBackend::new() {
        Ok(b) => Some(b),
        Err(e) => {
            resources::skip(format_args!("bls-cuda test, no usable device: {e}"));
            None
        }
    }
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
fn a_wrong_word_in_any_readback_is_retried_to_the_cpu_result() {
    let Some((pk, w)) = load("js_1x1_d8") else {
        return;
    };
    let Some(gpu) = backend() else {
        return;
    };
    let _reset = Reset;
    let want = merged(
        BlsCpuBackend::new()
            .prepare(load("js_1x1_d8").unwrap().0)
            .unwrap()
            .h_and_msms(&w, &mut StageTimings::default())
            .unwrap(),
    );
    for share in [0, 500] {
        let c = gpu.prepare_circuit(load("js_1x1_d8").unwrap().0).unwrap();
        // Steering would move the split between runs, and with it the readback count.
        c.pin_g2_share(Some(share));
        let c: &dyn PreparedCircuit<Bls12_381> = &c;
        inject::arm(None);
        assert_eq!(run(c, &w).unwrap(), want, "share {share}");
        let readbacks = inject::calls();
        assert!(readbacks >= 4, "{readbacks}");
        for at in 0..readbacks {
            inject::arm_with(Some((at, Fault::WrongStore)), false);
            assert_eq!(run(c, &w).unwrap(), want, "share {share}, readback {at}");
            assert!(inject::fired(), "share {share}, readback {at}");
        }
        // Every readback from the first wrong: no attempt passes, the proof is refused as
        // a device fault, and the next proof is clean.
        inject::arm_with(Some((0, Fault::WrongStore)), true);
        assert!(
            matches!(run(c, &w), Err(ProveError::Device { .. })),
            "share {share}: a fault on every attempt"
        );
        inject::arm(None);
        assert_eq!(run(c, &w).unwrap(), want, "share {share}: after the faults");
        eprintln!("js_1x1_d8 share {share}: {readbacks} readbacks survive a wrong word each");
    }
    drop(pk);
}

/// The two-call path (`compute_h`, then `msms` on the device handle) gives the CPU's H and
/// MSMs, and so does `msms` over a host H.
#[test]
fn the_two_call_path_gives_the_cpu_results() {
    let Some((pk, w)) = load("js_1x1_d8") else {
        return;
    };
    let Some(gpu) = backend() else {
        return;
    };
    let cpu = BlsCpuBackend::new()
        .prepare(load("js_1x1_d8").unwrap().0)
        .unwrap();
    let mut t = StageTimings::default();
    let h_cpu = cpu.compute_h(&w, &mut t).unwrap();
    let want = cpu.msms(&w, &h_cpu, &mut t).unwrap();
    let c = gpu.prepare(pk).unwrap();
    let h = c.compute_h(&w, &mut t).unwrap();
    assert_eq!(c.h_to_host(&h).unwrap(), h_cpu.to_host().unwrap());
    assert_eq!(c.msms(&w, &h, &mut t).unwrap(), want);
    assert_eq!(c.msms(&w, &h_cpu, &mut t).unwrap(), want, "host H");
}
