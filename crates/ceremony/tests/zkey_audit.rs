//! `zkey verify` on keys snarkjs accepts and a production key should not be: a phase 2 of
//! beacons alone, warned about by default and refused under [`ZkeyVerifyOptions::strict`],
//! and a beacon exponent no verify returns from, refused before a round runs.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

mod common;

use std::path::{Path, PathBuf};

use common::beacon_bytes;
use snarkrs_ceremony::contribute::{self, Check, ZkeyVerifyOptions};
use snarkrs_ceremony::phase1::BEACON_VERIFY_EXP_MAX;
use snarkrs_ceremony::spill::Spill;
use snarkrs_ceremony::{CeremonyError, ContributionKind, CpuKeyScale};
use snarkrs_field::Bn254;
use snarkrs_msm::CpuMsm;

const BEACON_EXP: u8 = 10;

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-zkey-audit-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// tiny_mul's r1cs and a ptau for it, or a skip.
fn inputs(test: &str) -> Option<(PathBuf, PathBuf)> {
    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench");
    let (r1cs, ptau) = (
        bench.join("artifacts/tiny_mul/circuit.r1cs"),
        bench.join("ptau/local_13.ptau"),
    );
    if r1cs.is_file() && ptau.is_file() {
        Some((r1cs, ptau))
    } else {
        resources::skip(format_args!("{test}: no tiny_mul or local_13.ptau"));
        None
    }
}

/// Both forms of `zkey verify` under `options`.
fn verify(
    r1cs: &Path,
    ptau: &Path,
    init: &Path,
    key: &Path,
    options: ZkeyVerifyOptions,
) -> [Result<contribute::ZkeyVerifyReport, CeremonyError>; 2] {
    let msm = CpuMsm::new();
    let spill = Spill::from_env();
    [
        contribute::verify_from_init_options_of::<Bn254>(
            init,
            ptau,
            key,
            &msm,
            Check::Exact,
            &spill,
            &options,
        ),
        contribute::verify_from_r1cs_options_of::<Bn254>(
            r1cs,
            ptau,
            key,
            &msm,
            &msm,
            Check::Exact,
            &spill,
            &options,
        ),
    ]
}

const STRICT: ZkeyVerifyOptions = ZkeyVerifyOptions {
    strict: true,
    max_beacon_exp: BEACON_VERIFY_EXP_MAX,
    trust_ptau: false,
};

/// groth16-soundness-2: a key whose phase 2 is a beacon alone has a delta anyone can
/// recompute, and passed every check. It still verifies by default, as in snarkjs, with a
/// warning on stderr and its record kinds in the report; strict refuses it. A real
/// contribution followed by the same beacon passes strict.
#[test]
fn a_beacon_only_key_is_warned_about_and_refused_under_strict() {
    let Some((r1cs, ptau)) = inputs("beacon-only") else {
        return;
    };
    let dir = tmp_dir("beacon-only");
    let init = dir.join("init.zkey");
    snarkrs_ceremony::setup::setup(&r1cs, &ptau, &init, &CpuMsm::new()).unwrap();
    let beaconed = dir.join("beacon.zkey");
    contribute::beacon(
        &init,
        &beaconed,
        None,
        &beacon_bytes(),
        BEACON_EXP,
        &CpuKeyScale,
    )
    .unwrap();
    for report in verify(&r1cs, &ptau, &init, &beaconed, ZkeyVerifyOptions::default()) {
        let report = report.expect("a beacon-only key verifies by default");
        assert_eq!(report.contribution_kinds, [ContributionKind::Beacon]);
    }
    for verdict in verify(&r1cs, &ptau, &init, &beaconed, STRICT) {
        let err = verdict.expect_err("strict accepted a beacon-only key");
        assert!(
            matches!(&err, CeremonyError::Verification(s)
                if s.contains("every contribution to this key is a beacon")),
            "{err}"
        );
    }

    let contributed = dir.join("c1.zkey");
    contribute::contribute(&init, &contributed, None, "zkey audit", &CpuKeyScale).unwrap();
    let both = dir.join("c1-beacon.zkey");
    contribute::beacon(
        &contributed,
        &both,
        None,
        &beacon_bytes(),
        BEACON_EXP,
        &CpuKeyScale,
    )
    .unwrap();
    for options in [ZkeyVerifyOptions::default(), STRICT] {
        for report in verify(&r1cs, &ptau, &init, &both, options) {
            let report = report.expect("a contributed key verifies");
            assert_eq!(
                report.contribution_kinds,
                [ContributionKind::Contribute, ContributionKind::Beacon]
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// ceremony-phase2-setup-3: a record's beacon exponent is covered by no hash, so anyone
/// can raise it to 63 and `zkey verify` spent 2^63 SHA-256 rounds on it. A beacon over
/// [`ZkeyVerifyOptions::max_beacon_exp`], [`BEACON_VERIFY_EXP_MAX`] by default as in
/// `powersoftau verify`, is now refused before a round runs, in both forms and whatever
/// `strict` says; the bound is the caller's to move.
#[test]
fn a_beacon_exponent_over_the_verify_bound_is_refused_before_it_runs() {
    let Some((r1cs, ptau)) = inputs("beacon-cap") else {
        return;
    };
    let dir = tmp_dir("beacon-cap");
    let init = dir.join("init.zkey");
    snarkrs_ceremony::setup::setup(&r1cs, &ptau, &init, &CpuMsm::new()).unwrap();
    let contributed = dir.join("c1.zkey");
    contribute::contribute(&init, &contributed, None, "zkey audit", &CpuKeyScale).unwrap();
    let beaconed = dir.join("beacon.zkey");
    contribute::beacon(
        &contributed,
        &beaconed,
        None,
        &beacon_bytes(),
        BEACON_EXP,
        &CpuKeyScale,
    )
    .unwrap();

    // The beacon is the last record and carries no name, so its params blob is the last
    // 36 bytes of section 10: `2, exp, 3, 32`, then the hash.
    let file = snarkrs_formats::binfile::BinFile::open(&beaconed, b"zkey", 2).unwrap();
    let section = file.sections().iter().find(|s| s.id == 10).unwrap();
    let at = section.start + section.len - 35;
    drop(file);
    let pristine = std::fs::read(&beaconed).unwrap();
    assert_eq!(
        (
            pristine[at - 1],
            pristine[at],
            pristine[at + 1],
            pristine[at + 2]
        ),
        (2, BEACON_EXP, 3, 32),
        "the params blob is not where this test edits"
    );
    let raised = dir.join("raised.zkey");
    for exp in [BEACON_VERIFY_EXP_MAX + 1, 63] {
        let mut bytes = pristine.clone();
        bytes[at] = exp;
        std::fs::write(&raised, bytes).unwrap();
        let at = std::time::Instant::now();
        for options in [ZkeyVerifyOptions::default(), STRICT] {
            for verdict in verify(&r1cs, &ptau, &init, &raised, options) {
                let err = verdict.expect_err("a raised beacon exponent was accepted");
                assert!(
                    matches!(&err, CeremonyError::Verification(s)
                        if s.contains(&format!("the beacon in contribution #2 takes 2^{exp} rounds"))),
                    "{err}"
                );
            }
        }
        assert!(
            at.elapsed().as_secs() < 60,
            "the refusal came after the rounds"
        );
    }
    // The bound is inclusive and the caller's: the untouched key's exponent at it passes,
    // and one under it refuses.
    let at_bound = |max_beacon_exp| ZkeyVerifyOptions {
        strict: true,
        max_beacon_exp,
        trust_ptau: false,
    };
    for report in verify(&r1cs, &ptau, &init, &beaconed, at_bound(BEACON_EXP)) {
        report.unwrap();
    }
    for verdict in verify(&r1cs, &ptau, &init, &beaconed, at_bound(BEACON_EXP - 1)) {
        let err = verdict.expect_err("an exponent over the caller's bound was accepted");
        assert!(err.to_string().contains("raise max_beacon_exp"), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
