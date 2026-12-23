//! `groth16 setup` and `zkey verify r1cs` with the term lists through the scratch file
//! (`SetupOptions::spill`) against the in-RAM path.
//!
//! The spilled path only runs where the lists do not fit the RAM limit, which at the sizes a
//! test can afford means forcing the limit to a byte: every list then splits into ranges
//! of a few KiB, so IC, C, A, B1 and B2 each load tens to hundreds of them, and every chunk
//! boundary falls on a range's. The in-RAM key is held to snarkjs by `tests/setup.rs`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use snarkrs_ceremony::contribute::{self, Check};
use snarkrs_ceremony::setup;
use snarkrs_ceremony::spill::{RamPolicy, Spill};
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{CeremonyCurve, CpuKeyScale};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;
use snarkrs_msm::{CpuMsm, KeyScale};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-setup-spill-{test}-{}",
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

/// Nothing but the inputs and outputs is left in `dir`: the scratch files are gone.
fn assert_no_scratch(dir: &Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name();
        assert!(
            !name.to_string_lossy().contains("g16-spill"),
            "scratch file {name:?} left behind"
        );
    }
}

/// `(circuit, r1cs, ptau)`: 2^14 with 6 public signals, and 2^16 with 256, whose IC
/// bucket and public-signal tail span many of C's and A's ranges.
const CASES: [(&str, &str, &str); 2] = [
    ("js_2x2_d16", "circuit.r1cs", "local_19.ptau"),
    ("sha256", "sha256.r1cs", "ppot_0080_16.ptau"),
];

fn inputs(circuit: &str, r1cs: &str, ptau: &str) -> Option<(PathBuf, PathBuf)> {
    let r1cs = root().join("bench/artifacts").join(circuit).join(r1cs);
    let ptau = root().join("bench/ptau").join(ptau);
    (r1cs.is_file() && ptau.is_file()).then_some((r1cs, ptau))
}

/// The key setup writes through the scratch file is the in-RAM key byte for byte.
#[test]
fn spilled_setup_is_the_in_ram_bytes() {
    let msm = CpuMsm::new();
    let mut ran = 0;
    for (circuit, r1cs, ptau) in CASES {
        let Some((r1cs, ptau)) = inputs(circuit, r1cs, ptau) else {
            resources::skip(format_args!("{circuit}: artifact missing"));
            continue;
        };
        let dir = tmp_dir(circuit);
        let ram = dir.join("ram.zkey");
        let spilled = dir.join("spilled.zkey");
        let want = setup::setup_options_of::<Bn254>(
            &r1cs,
            &ptau,
            &ram,
            &msm,
            &setup::SetupOptions {
                spill: Spill::off(),
                ..setup::SetupOptions::default()
            },
        )
        .unwrap();
        let got = setup::setup_options_of::<Bn254>(
            &r1cs,
            &ptau,
            &spilled,
            &msm,
            &setup::SetupOptions {
                spill: limit(1),
                ..setup::SetupOptions::default()
            },
        )
        .unwrap();
        assert_eq!(got.cs_hash, want.cs_hash, "{circuit}: csHash");
        assert_eq!(got.n_coefs, want.n_coefs, "{circuit}: coefficients");
        assert!(
            std::fs::read(&spilled).unwrap() == std::fs::read(&ram).unwrap(),
            "{circuit}: the spilled key differs from the in-RAM one"
        );
        assert_no_scratch(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        ran += 1;
    }
    assert!(ran > 0, "no artifacts present, nothing was checked");
}

/// `zkey verify r1cs` through the scratch file accepts a contributed key, under both
/// checks, and still rejects one with a byte of section 5 changed.
#[test]
fn spilled_verify_accepts_and_rejects_as_in_ram() {
    let (circuit, r1cs, ptau) = CASES[0];
    let Some((r1cs, ptau)) = inputs(circuit, r1cs, ptau) else {
        resources::skip(format_args!("{circuit}: artifact missing"));
        return;
    };
    let msm = CpuMsm::new();
    verify_cases::<Bn254>("verify", &r1cs, &ptau, &msm, &CpuKeyScale);
}

/// The same on BLS12-381, whose H coefficients are drawn under the curve's own bound and
/// whose scalar transform is another.
#[test]
fn bls12_381_spilled_verify_accepts_and_rejects_as_in_ram() {
    type C = Bls12_381;
    let r1cs = root().join("bench/artifacts-bls12381/js_2x2_d16/circuit.r1cs");
    let ptau = root().join("bench/ptau/bls12381_local_18.ptau");
    if !(r1cs.is_file() && ptau.is_file()) {
        resources::skip(format_args!(
            "BLS12-381 js_2x2_d16: artifact missing (bench/scripts/gen-artifacts-bls12381.sh \
             makes both; the ptau alone, `cargo test --release -p snarkrs-ceremony --test \
             bls12_381 zkey_verify_refuses`)"
        ));
        return;
    }
    let msm = C::cpu_msm();
    verify_cases::<C>("verify-bls", &r1cs, &ptau, msm.as_ref(), C::cpu_key_scale());
}

/// A contributed key verified in RAM and at a one-byte limit, where setup's lists go
/// through the scratch file in ranges of a few KiB and the H check's scalars through it a
/// `sqrt(n)` slab at a time: both accept it under both checks, and both reject each of
/// four changed keys with the same words. The init form takes the same limit for its H
/// check and gives the same verdicts.
fn verify_cases<C: CeremonyCurve>(
    test: &str,
    r1cs: &Path,
    ptau: &Path,
    msm: &C::Msm<'_>,
    key: &dyn KeyScale<C>,
) {
    let dir = tmp_dir(test);
    let init = dir.join("init.zkey");
    let good = dir.join("good.zkey");
    setup::setup_options_of::<C>(
        r1cs,
        ptau,
        &init,
        msm,
        &setup::SetupOptions {
            spill: Spill::off(),
            ..setup::SetupOptions::default()
        },
    )
    .unwrap();
    contribute::contribute_source_of::<C>(
        &init,
        &good,
        None,
        KeySource::Entropy("spilled verify"),
        key,
    )
    .unwrap();
    let verify = |key: &Path, check: Check, spill: &Spill| {
        contribute::verify_options_of::<C>(
            contribute::ZkeyVerifyFrom::R1cs {
                r1cs,
                setup_msm: msm,
                trust_ptau: false,
            },
            ptau,
            key,
            msm,
            check,
            &contribute::ZkeyVerifyOptions {
                spill: spill.clone(),
                ..contribute::ZkeyVerifyOptions::default()
            },
        )
    };
    let verify_init = |key: &Path, check: Check, spill: &Spill| {
        contribute::verify_options_of::<C>(
            contribute::ZkeyVerifyFrom::Init(&init),
            ptau,
            key,
            msm,
            check,
            &contribute::ZkeyVerifyOptions {
                spill: spill.clone(),
                ..contribute::ZkeyVerifyOptions::default()
            },
        )
    };
    for check in [Check::Exact, Check::Random] {
        for spill in [Spill::off(), limit(1)] {
            for report in [
                verify(&good, check, &spill),
                verify_init(&good, check, &spill),
            ] {
                let report = report.expect("the untouched key verifies");
                assert_eq!(report.contribution_hashes.len(), 1);
            }
        }
    }

    let bytes = std::fs::read(&good).unwrap();
    let file = snarkrs_formats::binfile::BinFile::open(&good, b"zkey", 2).unwrap();
    let section = |id: u32| {
        let body = file.unique_section(id).unwrap();
        let at = body.as_ptr() as usize - file.bytes().as_ptr() as usize;
        at..at + body.len()
    };
    let sg1 = C::SG1;
    // Two points of a section exchanged: every point still one of the group's, the section
    // no longer the one the check wants.
    let swapped = |id: u32, i: usize, j: usize| {
        let (mut out, at) = (bytes.clone(), section(id).start);
        out.copy_within(at + j * sg1..at + (j + 1) * sg1, at + i * sg1);
        out[at + j * sg1..at + (j + 1) * sg1].copy_from_slice(&bytes[at + i * sg1..][..sg1]);
        out
    };
    let h_points = section(9).len() / sg1;
    let cases: [(&str, Vec<u8>, &str); 4] = [
        // A low byte of the first A point's x, which the exact check compares byte for
        // byte and the random one decodes.
        (
            "A byte",
            {
                let mut out = bytes.clone();
                out[section(5).start + 10] ^= 1;
                out
            },
            "A section",
        ),
        ("L swap", swapped(8, 0, 1), "L section does not match"),
        (
            "H swap",
            swapped(9, 3, h_points - 2),
            "H section does not match",
        ),
        // A point of H that is no point of the curve: its y is its neighbour's.
        (
            "H off the curve",
            {
                let (mut out, at) = (bytes.clone(), section(9).start);
                let (to, from) = (at + 5 * sg1 + sg1 / 2, at + 6 * sg1 + sg1 / 2);
                out.copy_within(from..from + sg1 / 2, to);
                out
            },
            "H section does not match: point 5 is off the curve",
        ),
    ];
    let bad = dir.join("bad.zkey");
    for (what, changed, want) in cases {
        std::fs::write(&bad, &changed).unwrap();
        for check in [Check::Exact, Check::Random] {
            let ram = verify(&bad, check, &Spill::off())
                .expect_err(what)
                .to_string();
            let spilled = verify(&bad, check, &limit(1)).expect_err(what).to_string();
            assert!(ram.contains(want), "{what}: {ram}");
            assert_eq!(spilled, ram, "{what}");
            let ram = verify_init(&bad, check, &Spill::off())
                .expect_err(what)
                .to_string();
            let spilled = verify_init(&bad, check, &limit(1))
                .expect_err(what)
                .to_string();
            assert!(ram.contains(want), "{what}, init form: {ram}");
            assert_eq!(spilled, ram, "{what}, init form");
        }
    }
    assert_no_scratch(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}
