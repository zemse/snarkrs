//! Faults on the device: every readback of a proof coming back with one wrong word must
//! still give the CPU's MSM results through the retry; a fault no retry gets past must be a
//! device error, and the circuit must prove correctly after it. The same under constant
//! work, which also must launch the same whatever the witness holds.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::PathBuf;

use ark_std::UniformRand;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::{wtns::Witness, ProvingKey};
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{Backend, MsmOutputs, PreparedCircuit, ProveError, StageTimings};

use super::msm::launches;
use super::BlsCudaBackend;
use crate::fault::inject::{self, Fault};

/// `G16_BLS_ARTIFACTS`, else the checkout's `bench/artifacts-bls12381`.
fn root() -> PathBuf {
    std::env::var_os("G16_BLS_ARTIFACTS").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381"),
        PathBuf::from,
    )
}

fn load(name: &str) -> Option<(ProvingKey<Bls12_381>, Witness<Bls12_381>)> {
    let dir = root().join(name);
    if !dir.join("circuit.zkey").is_file() {
        resources::skip(format_args!("no {}", dir.display()));
        return None;
    }
    Some((
        ProvingKey::<Bls12_381>::load_unchecked(&dir.join("circuit.zkey")).unwrap(),
        Witness::<Bls12_381>::load(&dir.join("circuit.wtns")).unwrap(),
    ))
}

fn backend() -> Option<BlsCudaBackend> {
    open(BlsCudaBackend::new)
}

fn open(make: fn() -> Result<BlsCudaBackend, ProveError>) -> Option<BlsCudaBackend> {
    match make() {
        Ok(b) => Some(b),
        Err(e) => {
            resources::skip(format_args!("bls-cuda test, no usable device: {e}"));
            None
        }
    }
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
fn a_wrong_word_in_any_readback_is_retried_to_the_cpu_result() {
    wrong_words_are_retried(BlsCudaBackend::new);
}

#[test]
fn constant_work_wrong_words_are_retried_to_the_cpu_result() {
    wrong_words_are_retried(BlsCudaBackend::constant_work);
}

fn wrong_words_are_retried(make: fn() -> Result<BlsCudaBackend, ProveError>) {
    let Some((pk, w)) = load("js_1x1_d8") else {
        return;
    };
    let Some(gpu) = open(make) else {
        return;
    };
    let _reset = Reset;
    let want = merged(
        CpuBackend::<Bls12_381>::new()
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
        // Constant work at share 0 reads back three times (T4), the variable path four.
        assert!(readbacks >= 3, "{readbacks}");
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
    let cpu = CpuBackend::<Bls12_381>::new()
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

/// Constant work on every witness pattern: the one-launch path and the two-call one give
/// the CPU constant-work backend's points, with a share of B-in-G2 on the GPU, and every
/// proof makes the same MSM launches over the same threads and the same readbacks whatever
/// the witness holds. The variable path is shown to launch differently on the same
/// witnesses, so the count is known to see the difference.
#[test]
fn constant_work_launches_the_same_on_every_witness() {
    for name in ["tiny_mul", "js_1x1_d8"] {
        let Some((pk, w)) = load(name) else {
            return;
        };
        let Some(gpu) = open(BlsCudaBackend::constant_work) else {
            return;
        };
        let _reset = Reset;
        let cpu = CpuBackend::<Bls12_381>::constant_work()
            .prepare(load(name).unwrap().0)
            .unwrap();
        let constant = gpu.prepare_circuit(pk).unwrap();
        constant.pin_g2_share(Some(500));
        let variable = BlsCudaBackend::new()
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
            launches::take();
            assert_eq!(run(&constant, &w).unwrap(), want, "{name} {pattern}");
            shapes.push((launches::take(), inject::calls()));
            inject::arm(None);
            assert_eq!(
                run(&variable, &w).unwrap(),
                want,
                "{name} {pattern} variable"
            );
            varied.push((launches::take(), inject::calls()));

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
            "{name}: constant work ((launches, threads), readbacks) {:?} on six witnesses, \
             variable {varied:?}",
            shapes[0]
        );
    }
}
