//! `powersoftau verify` on beacons: the bound on the exponent it recomputes, chains of
//! many beacons, and a chain of nothing but beacons.

mod common;

use common::beacon_bytes;

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use snarkrs_ceremony::phase1::{self, PtauVerifyOptions, BEACON_VERIFY_EXP_MAX};
use snarkrs_ceremony::spill::Spill;
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{ContributionKind, ContributionParams, CpuKeyScale};
use snarkrs_field::Bn254;

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-phase1-beacon-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn contribute(from: &Path, to: &Path) {
    phase1::contribute_with_params::<Bn254>(
        from,
        to,
        ContributionParams {
            name: Some("x".into()),
            ..Default::default()
        },
        rng_from_entropy_with(&[7u8; 64], "e"),
        &CpuKeyScale,
    )
    .unwrap();
}

fn beacon(from: &Path, to: &Path) {
    phase1::contribute::<Bn254>(
        from,
        to,
        None,
        KeySource::Beacon {
            hash: &beacon_bytes(),
            exp: 10,
        },
        &CpuKeyScale,
    )
    .unwrap();
}

/// Verify `path` on a thread of its own, or panic if it takes longer than a minute: a
/// verify that recomputes 2^63 rounds would hold the suite forever.
fn verify(path: &Path, options: PtauVerifyOptions) -> Result<phase1::PtauVerifyReport, String> {
    let (tx, rx) = mpsc::channel();
    let path = path.to_owned();
    std::thread::spawn(move || {
        let options = PtauVerifyOptions {
            spill: Spill::off(),
            ..options
        };
        let r = phase1::verify::<snarkrs_field::Bn254>(&path, &options);
        let _ = tx.send(r.map_err(|e| e.to_string()));
    });
    rx.recv_timeout(Duration::from_secs(60))
        .expect("verify did not return within a minute")
}

/// The last record's `numIterationsExp` set to `exp`, in place. A beacon record without a
/// name has params `2, exp, 3, len, hash`, and they are not hashed into the chain.
fn set_exp(path: &Path, exp: u8) {
    let mut bytes = std::fs::read(path).unwrap();
    let hash = beacon_bytes();
    let mut tail = vec![2u8, 10, 3, hash.len() as u8];
    tail.extend_from_slice(&hash);
    let at = bytes
        .windows(tail.len())
        .rposition(|w| w == tail)
        .expect("the beacon's params");
    bytes[at + 1] = exp;
    std::fs::write(path, bytes).unwrap();
}

/// ceremony-phase1-6: a beacon claiming 2^63 rounds, or anything over the bound, is
/// refused at once where it was a verify that never returned; the bound moves with
/// [`PtauVerifyOptions::max_beacon_exp`].
#[test]
fn a_beacon_over_the_bound_is_refused_before_any_round() {
    let dir = tmp_dir("bound");
    let (new, c1, b) = (
        dir.join("new.ptau"),
        dir.join("c1.ptau"),
        dir.join("b.ptau"),
    );
    phase1::ptau_new::<Bn254>(4, &new).unwrap();
    contribute(&new, &c1);
    beacon(&c1, &b);
    verify(&b, PtauVerifyOptions::default()).unwrap();

    for exp in [63, BEACON_VERIFY_EXP_MAX + 1] {
        let bad = dir.join(format!("exp{exp}.ptau"));
        std::fs::copy(&b, &bad).unwrap();
        set_exp(&bad, exp);
        let err = verify(&bad, PtauVerifyOptions::default()).unwrap_err();
        assert!(
            err.contains(&format!("2^{exp} rounds")) && err.contains("max_beacon_exp"),
            "{exp}: {err}"
        );
    }

    let tight = PtauVerifyOptions {
        max_beacon_exp: 9,
        ..Default::default()
    };
    let err = verify(&b, tight).unwrap_err();
    assert!(err.contains("contribution #2"), "{err}");
    let exact = PtauVerifyOptions {
        max_beacon_exp: 10,
        ..Default::default()
    };
    verify(&b, exact).unwrap();
}

/// More beacons than the threads that recompute them, between real contributions: each
/// gets its own verdict.
#[test]
fn a_chain_of_many_beacons_verifies() {
    let dir = tmp_dir("many");
    let mut cur = dir.join("0.ptau");
    phase1::ptau_new::<Bn254>(3, &cur).unwrap();
    let mut kinds = Vec::new();
    for i in 1..=9 {
        let next = dir.join(format!("{i}.ptau"));
        if i % 4 == 1 {
            contribute(&cur, &next);
            kinds.push(ContributionKind::Contribute);
        } else {
            beacon(&cur, &next);
            kinds.push(ContributionKind::Beacon);
        }
        cur = next;
    }
    let report = verify(&cur, PtauVerifyOptions::default()).unwrap();
    assert_eq!(report.contribution_kinds, kinds);
    assert_eq!(report.contribution_hashes.len(), 9);

    // A beacon in the middle that does not reproduce is still caught.
    let bad = dir.join("bad.ptau");
    std::fs::copy(&cur, &bad).unwrap();
    set_exp(&bad, 11);
    let err = verify(&bad, PtauVerifyOptions::default()).unwrap_err();
    assert!(err.contains("BEACON key"), "{err}");
}

/// ceremony-phase1-10: a chain of beacons alone verifies, with its kinds in the report and
/// a warning, and strict refuses it; one real contribution under the beacon satisfies
/// strict.
#[test]
fn a_chain_of_beacons_alone_is_refused_under_strict() {
    let dir = tmp_dir("alone");
    let (new, b, c1, cb) = (
        dir.join("new.ptau"),
        dir.join("b.ptau"),
        dir.join("c1.ptau"),
        dir.join("cb.ptau"),
    );
    phase1::ptau_new::<Bn254>(4, &new).unwrap();
    beacon(&new, &b);
    let report = verify(&b, PtauVerifyOptions::default()).unwrap();
    assert_eq!(report.contribution_kinds, [ContributionKind::Beacon]);

    let strict = PtauVerifyOptions {
        strict: true,
        ..Default::default()
    };
    let err = verify(&b, strict.clone()).unwrap_err();
    assert!(
        err.contains("every contribution to this file is a beacon"),
        "{err}"
    );

    contribute(&new, &c1);
    beacon(&c1, &cb);
    let report = verify(&cb, strict).unwrap();
    assert_eq!(
        report.contribution_kinds,
        [ContributionKind::Contribute, ContributionKind::Beacon]
    );
}
