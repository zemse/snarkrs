//! Every command on files in memory: the bytes a path gets, from paths, from memory and from a
//! mix of the two, on both curves. What a verify refuses on disk it refuses in memory, a
//! damaged file is an error that leaves the output as it was, and nothing reaches the disk.

mod common;
mod multiplier {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/multiplier.rs"
    ));
}

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use common::beacon_bytes;
use snarkrs_ceremony::contribute::{self, Check, Phase2Record, ZkeyVerifyOptions};
use snarkrs_ceremony::phase1::{self, PtauVerifyOptions};
use snarkrs_ceremony::prepare::{prepare_phase2_io, PrepareOptions};
use snarkrs_ceremony::progress::{Progress, ProgressSink};
use snarkrs_ceremony::ptau::Ptau;
use snarkrs_ceremony::r1cs::R1cs;
use snarkrs_ceremony::setup::{self, SetupOptions};
use snarkrs_ceremony::snarkjs_log::Level;
use snarkrs_ceremony::spill::{RamPolicy, Spill};
use snarkrs_ceremony::sym::Syms;
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::{
    bellman, challenge, ptau_export, r1cs_export, solidity, vkey, wtns_check, CeremonyCurve,
    CeremonyError, Input, KeySource, Output,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;
use snarkrs_formats::wtns::wtns_bytes;
use snarkrs_formats::{export_json, file_info, Blinding};

const POWER: u32 = 4;

type Log = Vec<(Level, String)>;

/// A directory of a test's own, and the files in it by name.
struct Dir(PathBuf);

impl Dir {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "snarkrs-ceremony-memory-{test}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.at(name)).unwrap()
    }

    fn mem(&self, name: &str) -> Input {
        self.read(name).into()
    }

    fn count(&self) -> usize {
        std::fs::read_dir(&self.0).unwrap().count()
    }

    /// `step` to the file `out` from the paths of `inputs`, then from memory, from a mix each
    /// way, to a path and to memory: one file whichever.
    fn agree(
        &self,
        out: &str,
        inputs: &[&str],
        step: impl Fn(&[Input], Output<'_>) -> Result<(), CeremonyError>,
    ) {
        let from = |in_memory: &dyn Fn(usize) -> bool| -> Vec<Input> {
            let pick = |(i, name): (usize, &&str)| match in_memory(i) {
                true => self.mem(name),
                false => Input::from(self.at(name)),
            };
            inputs.iter().enumerate().map(pick).collect()
        };
        step(&from(&|_| false), Output::from(&self.at(out))).unwrap();
        let want = self.read(out);
        let files = self.count();
        for (what, inputs) in [
            ("paths", from(&|_| false)),
            ("memory", from(&|_| true)),
            ("even in memory", from(&|i| i % 2 == 0)),
            ("odd in memory", from(&|i| i % 2 == 1)),
        ] {
            let mut bytes = b"old".to_vec();
            step(&inputs, Output::from(&mut bytes)).unwrap();
            assert!(bytes == want, "{out} from {what} to memory differs");
            assert_eq!(self.count(), files, "{out} from {what} left a file");
            step(&inputs, Output::from(&self.at("again"))).unwrap();
            assert!(self.read("again") == want, "{out} from {what} differs");
            std::fs::remove_file(self.at("again")).unwrap();
        }
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rng(seed: u8) -> KeySource<'static> {
    KeySource::Rng(rng_from_entropy_with(&[seed; 64], "memory"))
}

fn no_spill() -> Spill {
    Spill::off()
}

fn setup_options() -> SetupOptions {
    SetupOptions {
        spill: no_spill(),
        ..Default::default()
    }
}

/// Phase 1 to a prepared file and phase 2 to a contributed key, every step held to the paths'.
fn ceremony<C: CeremonyCurve>(dir: &Dir) {
    let key = C::cpu_key_scale();
    let (hash, options) = (beacon_bytes(), Default::default());
    let beacon = || KeySource::Beacon {
        hash: &hash,
        exp: 10,
    };
    std::fs::write(dir.at("circuit.r1cs"), multiplier::r1cs(C::ID)).unwrap();

    dir.agree("new.ptau", &[], |_, out| {
        phase1::ptau_new_io::<C>(POWER, out).map(drop)
    });
    dir.agree("one.ptau", &["new.ptau"], |i, out| {
        phase1::contribute_io::<C>(&i[0], out, Some("a"), rng(1), key, &options).map(drop)
    });
    dir.agree("challenge", &["one.ptau"], |i, out| {
        challenge::export_challenge_io::<C>(&i[0], out).map(drop)
    });
    dir.agree("response", &["challenge"], |i, out| {
        challenge::challenge_contribute_io::<C>(&i[0], out, rng(2), key, &options).map(drop)
    });
    for (name, points) in [("two.ptau", true), ("bare.ptau", false)] {
        dir.agree(name, &["one.ptau", "response"], |i, out| {
            challenge::import_response_io::<C>(&i[0], &i[1], out, Some("b"), points, &options)
                .map(drop)
        });
    }
    dir.agree("final.ptau", &["two.ptau"], |i, out| {
        phase1::contribute_io::<C>(&i[0], out, None, beacon(), key, &options).map(drop)
    });
    let fft = C::cpu_group_fft();
    dir.agree("pot.ptau", &["final.ptau"], |i, out| {
        let options = PrepareOptions {
            spill: no_spill(),
            ..Default::default()
        };
        prepare_phase2_io::<C>(&i[0], out, fft, &options)
    });
    dir.agree("cut.ptau", &["pot.ptau"], |i, out| {
        ptau_export::ptau_truncate_io(&Ptau::<C>::open_io(&i[0])?, 3, out)
    });
    let template = format!("{}/t_", dir.0.display());
    let pot = Ptau::<C>::open(&dir.at("pot.ptau")).unwrap();
    ptau_export::ptau_truncate_powers(&pot, &template, &[3], &mut Log::new()).unwrap();
    assert!(dir.read("t_03.ptau") == dir.read("cut.ptau"));
    dir.agree("converted.ptau", &["pot.ptau"], |i, out| {
        let ptau = Ptau::<C>::open_io(&i[0])?;
        ptau_export::ptau_convert_io(&ptau, out, fft, &mut Log::new())
    });

    let msm = C::cpu_msm();
    dir.agree("init.zkey", &["circuit.r1cs", "pot.ptau"], |i, out| {
        setup::setup_io::<C>(&i[0], &i[1], out, msm.as_ref(), &setup_options()).map(drop)
    });
    dir.agree("one.zkey", &["init.zkey"], |i, out| {
        contribute::contribute_io::<C>(&i[0], out, Some("a"), rng(3), key, &options).map(drop)
    });
    dir.agree("one.mpcparams", &["one.zkey"], |i, out| {
        bellman::export_bellman_io::<C>(&i[0], out)
    });
    dir.agree("two.mpcparams", &["one.mpcparams"], |i, out| {
        bellman::bellman_contribute_io::<C>(&i[0], out, rng(4), key).map(drop)
    });
    dir.agree("two.zkey", &["one.zkey", "two.mpcparams"], |i, out| {
        bellman::import_bellman_io::<C>(&i[0], &i[1], out, Some("b")).map(drop)
    });
    dir.agree("final.zkey", &["two.zkey"], |i, out| {
        contribute::contribute_io::<C>(&i[0], out, None, beacon(), key, &options).map(drop)
    });
    dir.agree("vkey.json", &["final.zkey"], |i, out| {
        vkey::export_verification_key_io::<C>(&i[0], out, Blinding::Require)
    });
    dir.agree("verifier.sol", &["final.zkey"], |i, out| {
        solidity::export_solidity_verifier_io(&i[0], out, Blinding::Require)
    });
}

/// The verdict on `zkey` of both forms and both checks, from the inputs `file` makes.
fn verdicts<C: CeremonyCurve>(
    file: &dyn Fn(&str) -> Input,
    zkey: &Input,
) -> Vec<Result<(), String>> {
    let msm = C::cpu_msm();
    let msm = msm.as_ref();
    let options = ZkeyVerifyOptions {
        spill: no_spill(),
        ..Default::default()
    };
    let mut out = Vec::new();
    for check in [Check::Exact, Check::Random] {
        let (init, ptau, r1cs) = (file("init.zkey"), file("pot.ptau"), file("circuit.r1cs"));
        let from_init = contribute::verify_init_io::<C>(init, &ptau, zkey, msm, check, &options);
        let from_r1cs =
            contribute::verify_r1cs_io::<C>(r1cs, &ptau, zkey, msm, msm, check, false, &options);
        for verdict in [from_init, from_r1cs] {
            out.push(verdict.map(drop).map_err(|e| e.to_string()));
        }
    }
    out
}

fn both_ways<C: CeremonyCurve>(test: &str) {
    let dir = Dir::new(test);
    ceremony::<C>(&dir);
    let path = |name: &str| Input::from(dir.at(name));
    let mem = |name: &str| dir.mem(name);

    // Secret entropy in memory, verified from a path, and the reverse.
    let (key, options) = (C::cpu_key_scale(), Default::default());
    let entropy = || KeySource::Entropy("some text");
    let mut bytes = Vec::new();
    phase1::contribute_io::<C>(mem("new.ptau"), &mut bytes, None, entropy(), key, &options)
        .unwrap();
    std::fs::write(dir.at("mem.ptau"), &bytes).unwrap();
    let out = &dir.at("disk.ptau");
    phase1::contribute_io::<C>(path("new.ptau"), out, None, entropy(), key, &options).unwrap();
    assert!(dir.read("disk.ptau") != bytes, "two draws of one key");
    let ptau_options = PtauVerifyOptions {
        spill: no_spill(),
        ..Default::default()
    };
    for ptau in [path("mem.ptau"), mem("disk.ptau"), mem("pot.ptau")] {
        phase1::verify_io::<C>(ptau, &ptau_options).unwrap();
    }

    let mut bytes = Vec::new();
    contribute::contribute_io::<C>(mem("init.zkey"), &mut bytes, None, entropy(), key, &options)
        .unwrap();
    std::fs::write(dir.at("mem.zkey"), &bytes).unwrap();
    let out = &dir.at("disk.zkey");
    contribute::contribute_io::<C>(path("init.zkey"), out, None, entropy(), key, &options).unwrap();
    for (files, zkey) in [
        (&path as &dyn Fn(&str) -> Input, path("mem.zkey")),
        (&mem, mem("disk.zkey")),
        (&mem, path("final.zkey")),
        (&path, mem("final.zkey")),
    ] {
        assert_eq!(verdicts::<C>(files, &zkey), vec![Ok(()); 4]);
    }

    // One byte of each section of the key changed: the two refuse it with the same words.
    let good = dir.read("final.zkey");
    let sections: Vec<(usize, usize)> = {
        let file = Input::from(good.clone()).binfile(b"zkey", 1).unwrap();
        let at = |s: &snarkrs_formats::binfile::Section| (s.start, s.len);
        file.sections().iter().map(at).collect()
    };
    for (start, len) in sections {
        let mut bad = good.clone();
        bad[start + len / 2] ^= 1;
        std::fs::write(dir.at("bad.zkey"), &bad).unwrap();
        let from_path = verdicts::<C>(&path, &path("bad.zkey"));
        assert_eq!(verdicts::<C>(&mem, &mem("bad.zkey")), from_path);
        assert!(from_path.iter().all(Result::is_err), "byte {start}+{len}/2");
    }
    let mut bad = dir.read("pot.ptau");
    let middle = bad.len() / 2;
    bad[middle] ^= 1;
    assert!(phase1::verify_io::<C>(bad, &ptau_options).is_err());

    exports::<C>(&dir);
    damaged::<C>(&dir);
}

/// What reads one file and says something of it.
fn exports<C: CeremonyCurve>(dir: &Dir) {
    let files = |name: &str| [Input::from(dir.at(name)), dir.mem(name)];
    for zkey in files("init.zkey") {
        let record = contribute::phase2_record_io(&zkey).unwrap();
        assert_eq!(record, Phase2Record::Empty);
        let refused = solidity::solidity_verifier_io(&zkey, Blinding::Require);
        assert!(refused.is_err(), "a key nobody contributed to");
    }
    for zkey in files("final.zkey") {
        let record = contribute::phase2_record_io(&zkey).unwrap();
        assert_eq!(record, Phase2Record::Contributed);
    }

    let w = multiplier::witness::<C>();
    std::fs::write(dir.at("good.wtns"), wtns_bytes(&w)).unwrap();
    let mut wrong = w.clone();
    wrong[5] += C::ScalarField::from(1u64);
    std::fs::write(dir.at("wrong.wtns"), wtns_bytes(&wrong)).unwrap();
    for (name, want) in [("good.wtns", true), ("wrong.wtns", false)] {
        let mut logs = Vec::new();
        for (r1cs, wtns) in files("circuit.r1cs").into_iter().zip(files(name)) {
            let mut log = Log::new();
            let ok = wtns_check::wtns_check_io::<C, _>(r1cs, wtns, &mut log).unwrap();
            assert_eq!(ok, want);
            logs.push(log);
        }
        assert_eq!(logs[0], logs[1]);
    }

    type Export<'a> = &'a dyn Fn(&Input, &mut Vec<u8>);
    let ptau: Export<'_> = &|file, out| {
        let ptau = Ptau::<C>::open_io(file).unwrap();
        ptau_export::ptau_export_json(&ptau, out, &mut std::io::sink()).unwrap()
    };
    let r1cs: Export<'_> = &|file, out| {
        let r1cs = R1cs::<C>::open_io(file).unwrap();
        r1cs_export::r1cs_export_json(&r1cs, out).unwrap()
    };
    let zkey: Export<'_> = &|file, out| export_json::zkey_export_json_io(file, out).unwrap();
    let vkey: Export<'_> = &|file, out| {
        export_json::zkey_export_verificationkey_io(file, out, Blinding::Require).unwrap()
    };
    let wtns: Export<'_> = &|file, out| export_json::wtns_export_json_io(file, out).unwrap();
    for (name, export) in [
        ("pot.ptau", ptau),
        ("circuit.r1cs", r1cs),
        ("final.zkey", zkey),
        ("final.zkey", vkey),
        ("good.wtns", wtns),
    ] {
        let [a, b] = files(name).map(|file| {
            let mut out = Vec::new();
            export(&file, &mut out);
            out
        });
        assert!(!a.is_empty() && a == b, "{name} exported");
    }

    std::fs::write(dir.at("circuit.sym"), "1,1,0,main.out\n").unwrap();
    for sym in files("circuit.sym") {
        assert_eq!(Syms::load_io(sym).unwrap().var_name(1), Some("main.out"));
    }
    let name = dir.at("final.zkey").display().to_string();
    let (mut a, mut b, mut err) = (Vec::new(), Vec::new(), Vec::new());
    file_info::file_info(&name, &mut a, &mut err).unwrap();
    file_info::file_info_bytes(&name, &dir.read("final.zkey"), &mut b, &mut err).unwrap();
    assert!(!a.is_empty() && a == b && err.is_empty());
}

/// Files cut short, and ones whose counts and lengths lie: an error from every command, and the
/// output as it was.
fn damaged<C: CeremonyCurve>(dir: &Dir) {
    type Step<'a> = &'a dyn Fn(&[Input], Output<'_>) -> Result<(), CeremonyError>;
    let (key, options) = (C::cpu_key_scale(), Default::default());
    let (msm, fft) = (C::cpu_msm(), C::cpu_group_fft());
    let prepare = PrepareOptions {
        spill: no_spill(),
        ..Default::default()
    };
    let steps: [(&[&str], Step<'_>); 9] = [
        (&["one.ptau"], &|i, out| {
            phase1::contribute_io::<C>(&i[0], out, None, rng(1), key, &options).map(drop)
        }),
        (&["one.ptau"], &|i, out| {
            challenge::export_challenge_io::<C>(&i[0], out).map(drop)
        }),
        (&["challenge"], &|i, out| {
            challenge::challenge_contribute_io::<C>(&i[0], out, rng(1), key, &options).map(drop)
        }),
        (&["one.ptau", "response"], &|i, out| {
            challenge::import_response_io::<C>(&i[0], &i[1], out, None, true, &options).map(drop)
        }),
        (&["final.ptau"], &|i, out| {
            prepare_phase2_io::<C>(&i[0], out, fft, &prepare)
        }),
        (&["circuit.r1cs", "pot.ptau"], &|i, out| {
            setup::setup_io::<C>(&i[0], &i[1], out, msm.as_ref(), &setup_options()).map(drop)
        }),
        (&["one.zkey"], &|i, out| {
            contribute::contribute_io::<C>(&i[0], out, None, rng(1), key, &options).map(drop)
        }),
        (&["one.mpcparams"], &|i, out| {
            bellman::bellman_contribute_io::<C>(&i[0], out, rng(1), key).map(drop)
        }),
        (&["one.zkey", "two.mpcparams"], &|i, out| {
            bellman::import_bellman_io::<C>(&i[0], &i[1], out, None).map(drop)
        }),
    ];
    for (names, step) in steps {
        for (k, name) in names.iter().enumerate() {
            let whole = dir.read(name);
            let mut cases: Vec<(String, Vec<u8>)> = [0, 1, 11, 12, 30, 90]
                .into_iter()
                .chain((1..8).map(|i| whole.len() * i / 8))
                .chain([whole.len() - 1])
                .map(|n| (format!("cut to {n}"), whole[..n].to_vec()))
                .collect();
            if ["ptau", "zkey", "r1cs"].iter().any(|t| name.ends_with(t)) {
                // `nSections`, and the first section's length.
                for (at, len) in [(8, 4), (16, 8), (19, 4)] {
                    let mut lying = whole.clone();
                    lying[at..at + len].fill(0xff);
                    cases.push((format!("{len} bytes of ff at {at}"), lying));
                }
            }
            for (what, bytes) in cases {
                let mut inputs: Vec<Input> = names.iter().map(|n| dir.mem(n)).collect();
                inputs[k] = bytes.into();
                let mut out = b"old".to_vec();
                let done = step(&inputs, Output::from(&mut out));
                assert!(done.is_err(), "{name} {what}, of {names:?}");
                assert_eq!(out, b"old", "{name} {what}, of {names:?}");
            }
        }
    }
}

#[test]
fn bn254_in_memory_is_the_paths_ceremony() {
    both_ways::<Bn254>("bn254");
}

#[test]
fn bls12_381_in_memory_is_the_paths_ceremony() {
    both_ways::<Bls12_381>("bls12_381");
}

/// A file read more than once is one buffer throughout, and a witness is scrubbed only by its
/// last holder.
#[test]
fn shared_bytes_are_the_callers() {
    let r1cs = Arc::new(multiplier::r1cs(snarkrs_field::CurveId::Bn254));
    let w = Arc::new(wtns_bytes(&multiplier::witness::<Bn254>()));
    let before = w.to_vec();
    for _ in 0..2 {
        let (r1cs, w) = (r1cs.clone(), w.clone());
        assert!(wtns_check::wtns_check_io::<Bn254, _>(r1cs, w, &mut Log::new()).unwrap());
    }
    assert_eq!(*w, before);
    assert_eq!((Arc::strong_count(&w), Arc::strong_count(&r1cs)), (1, 1));
}

#[derive(Default)]
struct Notes(Mutex<Vec<String>>);

impl Progress for Notes {
    fn phase(&self, _: &str, _: Option<u64>) {}
    fn advance(&self, _: u64) {}
    fn note(&self, msg: &str) {
        self.0.lock().unwrap().push(msg.to_string());
    }
}

/// Under a limit nothing fits, a step in memory spills into a directory it is given and holds
/// everything without one.
fn spills_only_where_told<C: CeremonyCurve>(test: &str) {
    let dir = Dir::new(test);
    ceremony::<C>(&dir);
    let scratch = dir.at("scratch");
    std::fs::create_dir(&scratch).unwrap();
    let (fft, msm) = (C::cpu_group_fft(), C::cpu_msm());
    let msm = msm.as_ref();
    for given in [false, true] {
        let spill = Spill {
            policy: RamPolicy::Limit(1),
            dir: given.then(|| scratch.clone()),
        };
        let notes = Arc::new(Notes::default());
        let options = PrepareOptions {
            spill: spill.clone(),
            progress: ProgressSink::shared(notes.clone()),
        };
        let mut out = Vec::new();
        let prepared = prepare_phase2_io::<C>(dir.mem("final.ptau"), &mut out, fft, &options);
        if given {
            // The least a budget can be here holds no split of the largest block, so asking for
            // the scratch file is what shows it was gone to.
            if prepared.is_ok() {
                assert!(out == dir.read("pot.ptau"));
            }
            assert!(!notes.0.lock().unwrap().is_empty(), "nothing spilled");
        } else {
            prepared.unwrap();
            assert!(out == dir.read("pot.ptau"));
            assert!(notes.0.lock().unwrap().is_empty(), "spilled unasked");
        }

        let options = SetupOptions {
            spill: spill.clone(),
            ..Default::default()
        };
        let (r1cs, ptau) = (dir.mem("circuit.r1cs"), dir.mem("pot.ptau"));
        let mut out = Vec::new();
        setup::setup_io::<C>(&r1cs, &ptau, &mut out, msm, &options).unwrap();
        assert!(out == dir.read("init.zkey"));

        let options = ZkeyVerifyOptions {
            spill: spill.clone(),
            ..Default::default()
        };
        let zkey = dir.mem("final.zkey");
        let check = Check::Random;
        contribute::verify_r1cs_io::<C>(&r1cs, &ptau, &zkey, msm, msm, check, false, &options)
            .unwrap();
        let options = PtauVerifyOptions {
            spill,
            ..Default::default()
        };
        phase1::verify_io::<C>(&ptau, &options).unwrap();
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    }
}

#[test]
fn bn254_spills_only_where_told() {
    spills_only_where_told::<Bn254>("spill-bn254");
}

#[test]
fn bls12_381_spills_only_where_told() {
    spills_only_where_told::<Bls12_381>("spill-bls12_381");
}
