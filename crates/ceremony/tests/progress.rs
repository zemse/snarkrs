//! What each command tells a [`Progress`]: phases in order, and for a phase with a total
//! exactly that much work, on both curves, whichever path the blocks or the lists take.
//! A command that reports is the command that does not, byte for byte.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

mod common;

use common::beacon_bytes;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use snarkrs_ceremony::contribute::{self, Check, ZkeyVerifyFrom, ZkeyVerifyOptions};
use snarkrs_ceremony::phase1::{self, PtauVerifyOptions};
use snarkrs_ceremony::prepare::{prepare_phase2, PrepareOptions};
use snarkrs_ceremony::progress::{Progress, ProgressSink};
use snarkrs_ceremony::setup::{self, SetupOptions};
use snarkrs_ceremony::spill::{RamPolicy, Spill};
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::{challenge, CeremonyCurve, ContributeOptions, KeySource};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;

/// Every phase with its total and the work it was told of, and every note.
#[derive(Default)]
struct Recorder {
    phases: Mutex<Vec<(String, Option<u64>, u64)>>,
    notes: Mutex<Vec<String>>,
}

impl Progress for Recorder {
    fn phase(&self, name: &str, total: Option<u64>) {
        let mut phases = self.phases.lock().unwrap();
        phases.push((name.to_string(), total, 0));
    }
    fn advance(&self, work: u64) {
        let mut phases = self.phases.lock().unwrap();
        phases.last_mut().expect("work before any phase").2 += work;
    }
    fn note(&self, msg: &str) {
        self.notes.lock().unwrap().push(msg.to_string());
    }
}

/// Run `f` with a recorder's sink and hold each phase that has a total to it. The names, in
/// order.
#[track_caller]
fn told(what: &str, f: impl FnOnce(ProgressSink)) -> (Vec<String>, Arc<Recorder>) {
    let recorder = Arc::new(Recorder::default());
    f(ProgressSink::shared(recorder.clone()));
    let phases = std::mem::take(&mut *recorder.phases.lock().unwrap());
    for (name, total, done) in &phases {
        if let Some(total) = total {
            assert_eq!(done, total, "{what}: {name}");
        }
    }
    (phases.into_iter().map(|p| p.0).collect(), recorder)
}

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-progress-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn limit(bytes: u64) -> Spill {
    Spill {
        policy: RamPolicy::Limit(bytes),
        dir: None,
    }
}

#[track_caller]
fn assert_same(a: &Path, b: &Path) {
    assert!(
        std::fs::read(a).unwrap() == std::fs::read(b).unwrap(),
        "{} and {} differ",
        a.display(),
        b.display()
    );
}

fn beacon(hash: &[u8]) -> KeySource<'_> {
    KeySource::Beacon { hash, exp: 10 }
}

const TRANSFORMING: &str = "transforming the Lagrange sections";

/// Phase 1 and the setup for it on `C` at `power`.
fn phase1_commands<C: CeremonyCurve>(test: &str, power: u32) {
    let dir = tmp_dir(test);
    let at = |name: &str| dir.join(name);
    let key = C::cpu_key_scale();
    let hash = beacon_bytes();
    let rng = || KeySource::Rng(rng_from_entropy_with(&[7; 64], "progress"));
    let reporting = |sink| ContributeOptions::default().with_progress(sink);
    phase1::ptau_new::<C>(power, &at("new")).unwrap();

    let (new, out) = (&at("new"), &at("beacon"));
    let (names, _) = told("beacon", |sink| {
        phase1::contribute_with::<C>(new, out, None, beacon(&hash), key, &reporting(sink)).unwrap();
    });
    let scaling = ["scaling the powers of tau", "hashing the next challenge"];
    assert_eq!(names[0], "running the beacon's SHA-256 rounds");
    assert_eq!(names[1..], scaling);
    phase1::contribute::<C>(new, &at("quiet"), None, beacon(&hash), key).unwrap();
    assert_same(out, &at("quiet"));

    let (names, _) = told("contribute", |sink| {
        phase1::contribute_with::<C>(out, &at("two"), None, rng(), key, &reporting(sink)).unwrap();
    });
    assert_eq!(names, scaling);

    challenge::export_challenge::<C>(out, &at("challenge")).unwrap();
    let (names, _) = told("challenge contribute", |sink| {
        let options = reporting(sink);
        let (from, to) = (at("challenge"), at("response"));
        challenge::challenge_contribute_with::<C>(&from, &to, rng(), key, &options).unwrap();
    });
    assert_eq!(names, ["hashing the challenge", scaling[0]]);
    for points in [true, false] {
        let (names, _) = told("import response", |sink| {
            let (response, to) = (at("response"), at("imported"));
            let options = reporting(sink);
            challenge::import_response_with::<C>(out, &response, &to, None, points, &options)
                .unwrap();
        });
        let all = ["importing the response", scaling[1]];
        assert_eq!(names, all[..1 + usize::from(points)]);
    }

    // In RAM, and with the blocks from a few KiB up through the scratch file.
    let fft = C::cpu_group_fft();
    prepare_phase2::<C>(&at("two"), &at("quiet"), fft, &PrepareOptions::default()).unwrap();
    for spill in [Spill::off(), limit(64 << 10)] {
        let spills = spill != Spill::off();
        let (names, recorder) = told("prepare phase2", |progress| {
            let options = PrepareOptions { spill, progress };
            prepare_phase2::<C>(&at("two"), &at("prepared"), fft, &options).unwrap();
        });
        assert_eq!(names, ["copying the powers of tau", TRANSFORMING]);
        assert_same(&at("prepared"), &at("quiet"));
        let notes = recorder.notes.lock().unwrap();
        assert_eq!(!notes.is_empty(), spills, "{notes:?}");
    }

    for spill in [Spill::off(), limit(64 << 10)] {
        let (names, _) = told("verify", |progress| {
            let options = PtauVerifyOptions {
                spill,
                progress,
                ..Default::default()
            };
            phase1::verify::<C>(&at("prepared"), &options).unwrap();
        });
        let checks = [
            "hashing the first challenge",
            "checking the powers of tau",
            "checking the Lagrange sections",
        ];
        assert_eq!(names[..3], checks);
        assert!(names[3..].iter().all(|n| n == "recomputing the beacons"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bn254_phase1_reports_all_of_its_work() {
    phase1_commands::<Bn254>("bn254", 9);
}

#[test]
fn bls12_381_phase1_reports_all_of_its_work() {
    phase1_commands::<Bls12_381>("bls", 8);
}

/// The CPU as a device beside the pool: the blocks go off the queue, and the ones a backend
/// takes count when it is done with them.
#[test]
fn a_backend_with_a_rate_reports_all_of_its_work() {
    struct Rated;
    impl snarkrs_msm::GroupFft for Rated {
        fn name(&self) -> &'static str {
            "rated"
        }
        fn min_block(&self) -> usize {
            16
        }
        fn cpu_rate_g1(&self) -> usize {
            270
        }
        fn cpu_rate_g2(&self) -> usize {
            720
        }
        fn ifft_g1(
            &self,
            a: &mut [snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq>],
        ) -> Result<(), snarkrs_msm::AccelError> {
            snarkrs_msm::GroupFft::ifft_g1(&snarkrs_ceremony::CpuGroupFft, a)
        }
        fn ifft_g2(
            &self,
            a: &mut [snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq2>],
        ) -> Result<(), snarkrs_msm::AccelError> {
            snarkrs_msm::GroupFft::ifft_g2(&snarkrs_ceremony::CpuGroupFft, a)
        }
    }
    let dir = tmp_dir("rated");
    phase1::ptau_new::<Bn254>(9, &dir.join("new")).unwrap();
    for spill in [Spill::off(), limit(64 << 10)] {
        let queued = spill == Spill::off();
        let (names, _) = told("prepare phase2", |progress| {
            let options = PrepareOptions { spill, progress };
            prepare_phase2::<Bn254>(&dir.join("new"), &dir.join("out"), &Rated, &options).unwrap();
        });
        let all = [
            "copying the powers of tau",
            TRANSFORMING,
            "writing the Lagrange sections",
        ];
        assert_eq!(names, all[..2 + usize::from(queued)]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Phase 2 on `C` over one circuit: setup, a contribution, a beacon, and both forms of
/// verify under both checks, the setups with the term lists in RAM and through the scratch
/// file.
fn phase2_commands<C: CeremonyCurve>(test: &str, r1cs: &Path, ptau: &Path) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench");
    let (r1cs, ptau) = (&root.join(r1cs), &root.join(ptau));
    if !r1cs.is_file() || !ptau.is_file() {
        return resources::skip(format_args!("{test}: artifact missing"));
    }
    let dir = tmp_dir(test);
    let at = |name: &str| dir.join(name);
    let msm = &*C::cpu_msm();
    let key = C::cpu_key_scale();
    let hash = beacon_bytes();

    let composed = |h: bool| {
        let mut names = vec!["reading the constraints", "composing IC"];
        names.extend(h.then_some("gathering H"));
        names.extend(["hashing H", "composing C", "composing A", "composing B1"]);
        names.extend(["composing B2", "hashing the circuit"]);
        names
    };
    setup::setup::<C>(r1cs, ptau, &at("quiet"), msm, &SetupOptions::default()).unwrap();
    for spill in [Spill::off(), limit(1)] {
        let (names, _) = told("setup", |progress| {
            let options = SetupOptions {
                spill,
                progress,
                ..Default::default()
            };
            setup::setup::<C>(r1cs, ptau, &at("init"), msm, &options).unwrap();
        });
        assert_eq!(names, composed(true));
        assert_same(&at("init"), &at("quiet"));
    }

    let scaling = ["copying sections 3 to 7", "scaling sections 8 and 9"];
    let rng = KeySource::Rng(rng_from_entropy_with(&[7; 64], "progress"));
    for (from, to, source) in [("init", "one", rng), ("one", "two", beacon(&hash))] {
        let (names, _) = told("zkey contribute", |sink| {
            let options = ContributeOptions::default().with_progress(sink);
            contribute::contribute_with::<C>(&at(from), &at(to), None, source, key, &options)
                .unwrap();
        });
        assert_eq!(names[names.len() - 2..], scaling);
        assert_eq!(names.len(), if to == "two" { 3 } else { 2 });
    }

    for check in [Check::Exact, Check::Random] {
        for spill in [Spill::off(), limit(1 << 20)] {
            let init = at("init");
            let from = |init_form: bool| match init_form {
                true => ZkeyVerifyFrom::Init(&init),
                false => ZkeyVerifyFrom::R1cs {
                    r1cs,
                    setup_msm: msm,
                    trust_ptau: false,
                },
            };
            for init_form in [true, false] {
                let (names, _) = told("zkey verify", |progress| {
                    let options = ZkeyVerifyOptions {
                        spill: spill.clone(),
                        progress,
                        ..Default::default()
                    };
                    let key = at("two");
                    contribute::verify::<C>(from(init_form), ptau, &key, msm, check, &options)
                        .unwrap();
                });
                let mut want = vec!["recomputing the beacons"];
                match (init_form, check) {
                    (true, _) => want.extend(["comparing sections 3 to 7", "checking section 8"]),
                    (false, Check::Exact) => want.extend(composed(false)),
                    (false, Check::Random) => {
                        want.extend(composed(false));
                        want.retain(|n| !["A", "B1", "B2"].iter().any(|s| n.ends_with(s)));
                        want.insert(want.len() - 1, "combining A, B1 and B2");
                    }
                }
                want.push("checking section 9");
                assert_eq!(names, want, "init form {init_form}, {check:?}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bn254_phase2_reports_all_of_its_work() {
    phase2_commands::<Bn254>(
        "bn254-zkey",
        Path::new("artifacts/js_2x2_d16/circuit.r1cs"),
        Path::new("ptau/ppot_0080_16.ptau"),
    );
}

#[test]
fn bls12_381_phase2_reports_all_of_its_work() {
    phase2_commands::<Bls12_381>(
        "bls-zkey",
        Path::new("artifacts-bls12381/js_1x1_d8/circuit.r1cs"),
        Path::new("ptau/bls12381_local_18.ptau"),
    );
}
