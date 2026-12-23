//! Setup and `zkey verify` against ptau and key points with a component outside the
//! order-r subgroup, on both curves.
//!
//! Each case builds a small ptau of its own, so nothing here depends on the checked-in
//! ptau files; the circuits are the checked-in `tiny_mul` artifacts.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use snarkrs_ceremony::contribute::{self, Check};
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{
    phase1, prepare, ptau, setup, CeremonyCurve, CeremonyError, ContributionParams, Group, G1, G2,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{AffineRepr, Bn254, CurveGroup, One, PrimeField};

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-setup-audit-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tiny_mul(dir: &str) -> Option<PathBuf> {
    let r1cs = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench")
        .join(dir)
        .join("tiny_mul/circuit.r1cs");
    if r1cs.is_file() {
        Some(r1cs)
    } else {
        resources::skip(format_args!("no {}", r1cs.display()));
        None
    }
}

/// A prepared ptau of `power` with one contribution, in `dir`.
fn prepared_ptau<C: CeremonyCurve>(dir: &Path, power: u32) -> PathBuf {
    let (new, contributed, prepared) = (
        dir.join("new.ptau"),
        dir.join("c1.ptau"),
        dir.join("prep.ptau"),
    );
    phase1::ptau_new_of::<C>(power, &new).unwrap();
    phase1::contribute_with_of::<C>(
        &new,
        &contributed,
        ContributionParams {
            name: Some("setup audit".into()),
            ..Default::default()
        },
        rng_from_entropy_with(&[7u8; 64], "setup audit"),
        C::cpu_key_scale(),
    )
    .unwrap();
    prepare::prepare_phase2_options_of::<C>(
        &contributed,
        &prepared,
        C::cpu_group_fft(),
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    prepared
}

fn section(path: &Path, magic: &[u8; 4], id: u32) -> (usize, usize) {
    let file = snarkrs_formats::binfile::BinFile::open(path, magic, 2).unwrap();
    file.sections()
        .iter()
        .find(|s| s.id == id)
        .map(|s| (s.start, s.len))
        .unwrap()
}

/// A BLS12-381 G1 point on the curve with no order-r component: a curve point times `r`.
fn bls_g1_torsion() -> snarkrs_field::bls12_381::G1Affine {
    use snarkrs_field::bls12_381::{Fq, Fr, G1Affine};
    let mut x = Fq::one();
    loop {
        if let Some(p) = G1Affine::get_point_from_x_unchecked(x, false) {
            let t = p.mul_bigint(Fr::MODULUS).into_affine();
            if !t.infinity {
                return t;
            }
        }
        x += Fq::one();
    }
}

/// The same on BN254's twist, whose cofactor's smallest prime is 10069.
fn bn254_g2_torsion() -> snarkrs_field::G2Affine {
    use snarkrs_field::{Fq2, Fr, G2Affine};
    let mut x = Fq2::one();
    loop {
        if let Some(p) = G2Affine::get_point_from_x_unchecked(x, false) {
            let t = p.mul_bigint(Fr::MODULUS).into_affine();
            if !t.infinity {
                assert!(t.is_on_curve() && !t.is_in_correct_subgroup_assuming_on_curve());
                return t;
            }
        }
        x += Fq2::one();
    }
}

/// Add `t` to point `at` of section `id` in `bytes`.
fn add_at<C: CeremonyCurve, G: Group<C>>(
    bytes: &mut [u8],
    (start, _): (usize, usize),
    at: usize,
    t: ark_ec::short_weierstrass::Affine<G::Config>,
) {
    let slot = &mut bytes[start + at * G::SG..][..G::SG];
    let p = G::decode_lem(slot).unwrap();
    let moved = (p + t).into_affine();
    assert!(moved.is_on_curve() && !moved.is_in_correct_subgroup_assuming_on_curve());
    G::encode_lem(&moved, slot);
}

#[track_caller]
fn assert_refused<T: std::fmt::Debug>(got: Result<T, CeremonyError>, want: &str) {
    let err = got.expect_err("accepted").to_string();
    assert!(err.contains(want), "{err}");
}

/// ceremony-phase1-7: the H block of section 12 went into the key's section 9 unchecked,
/// so a torsion point there, which `powersoftau verify` accepts about a third of the time
/// on BLS12-381, came out in the key's H. Setup now refuses it, wherever in the block.
#[test]
fn setup_refuses_a_bls12_381_h_point_outside_the_subgroup() {
    let Some(r1cs) = tiny_mul("artifacts-bls12381") else {
        return;
    };
    let dir = tmp_dir("bls-h");
    let ptau = prepared_ptau::<Bls12_381>(&dir, 6);
    let msm = Bls12_381::cpu_msm();
    let good = setup::setup_options_of::<Bls12_381>(
        &r1cs,
        &ptau,
        &dir.join("good.zkey"),
        msm.as_ref(),
        &setup::SetupOptions::default(),
    )
    .expect("the untouched ptau sets up");
    let n = good.domain_size;
    let pristine = std::fs::read(&ptau).unwrap();
    let block = section(&ptau, b"ptau", ptau::S_LAGRANGE_TAU_G1);
    let bad = dir.join("bad.ptau");
    // The `2n` block starts at element `2n - 1`, and H is its odd elements: `2n + 2j`.
    for j in [0, n / 2, n - 1] {
        let mut bytes = pristine.clone();
        add_at::<Bls12_381, G1>(&mut bytes, block, 2 * n + 2 * j, bls_g1_torsion());
        std::fs::write(&bad, &bytes).unwrap();
        assert_refused(
            setup::setup_options_of::<Bls12_381>(
                &r1cs,
                &bad,
                &dir.join("bad.zkey"),
                msm.as_ref(),
                &setup::SetupOptions::default(),
            ),
            &format!("H point {j} is off the curve or outside the order-r subgroup"),
        );
        // An even element of the block is not read, and is not refused.
        let mut bytes = pristine.clone();
        add_at::<Bls12_381, G1>(&mut bytes, block, 2 * n - 1 + 2 * j, bls_g1_torsion());
        std::fs::write(&bad, &bytes).unwrap();
        setup::setup_options_of::<Bls12_381>(
            &r1cs,
            &bad,
            &dir.join("even.zkey"),
            msm.as_ref(),
            &setup::SetupOptions::default(),
        )
        .expect("an element setup does not read was refused");
        assert_eq!(
            std::fs::read(dir.join("even.zkey")).unwrap(),
            std::fs::read(dir.join("good.zkey")).unwrap()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// ceremony-phase2-setup-10: BN254 setup composed B2 from the ptau's Lagrange G2 points
/// with no subgroup check, and the exact forms of `zkey verify` compared the result
/// against itself. Setup now refuses the ptau, and `zkey verify init` refuses a key whose
/// init carries such a point, under the exact check as the random one always did.
#[test]
fn bn254_g2_torsion_is_refused_by_setup_and_by_every_verify() {
    let Some(r1cs) = tiny_mul("artifacts") else {
        return;
    };
    let dir = tmp_dir("bn-g2");
    let ptau = prepared_ptau::<Bn254>(&dir, 5);
    let msm = Bn254::cpu_msm();
    let t = bn254_g2_torsion();

    // Every point of the G2 Lagrange section, as the audit's file had it, and one alone.
    let pristine = std::fs::read(&ptau).unwrap();
    let lagrange = section(&ptau, b"ptau", ptau::S_LAGRANGE_TAU_G2);
    let bad = dir.join("bad.ptau");
    let mut all = pristine.clone();
    for i in 0..lagrange.1 / Bn254::SG2 {
        add_at::<Bn254, G2>(&mut all, lagrange, i, t);
    }
    let mut one = pristine.clone();
    // Element 0 of the 8-point block tiny_mul's domain reads, which starts at element 7.
    add_at::<Bn254, G2>(&mut one, lagrange, 7, t);
    for bytes in [all, one] {
        std::fs::write(&bad, &bytes).unwrap();
        assert_refused(
            setup::setup_options_of::<Bn254>(
                &r1cs,
                &bad,
                &dir.join("bad.zkey"),
                msm.as_ref(),
                &setup::SetupOptions::default(),
            ),
            "Lagrange point 0 is off the curve or outside the order-r subgroup",
        );
    }
    // beta_g2, the header's one G2 point from the ptau.
    let mut bytes = pristine.clone();
    add_at::<Bn254, G2>(&mut bytes, section(&ptau, b"ptau", ptau::S_BETA_G2), 0, t);
    std::fs::write(&bad, &bytes).unwrap();
    assert_refused(
        setup::setup_options_of::<Bn254>(
            &r1cs,
            &bad,
            &dir.join("bad.zkey"),
            msm.as_ref(),
            &setup::SetupOptions::default(),
        ),
        "point 0 is off the curve or outside the order-r subgroup",
    );

    // An init key carrying the point all the same, as another setup would write it.
    let init = dir.join("init.zkey");
    setup::setup_options_of::<Bn254>(
        &r1cs,
        &ptau,
        &init,
        msm.as_ref(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    let good = dir.join("good.zkey");
    contribute::contribute_source_of::<Bn254>(
        &init,
        &good,
        Some("c"),
        KeySource::Entropy("ent"),
        Bn254::cpu_key_scale(),
    )
    .unwrap();
    for check in [Check::Exact, Check::Random] {
        contribute::verify_options_of::<Bn254>(
            contribute::ZkeyVerifyFrom::Init(&init),
            &ptau,
            &good,
            msm.as_ref(),
            check,
            &contribute::ZkeyVerifyOptions::default(),
        )
        .expect("the untouched key verifies");
    }
    let b2 = section(&init, b"zkey", 7);
    let mut bytes = std::fs::read(&init).unwrap();
    let first = (0..b2.1 / Bn254::SG2)
        .find(|&i| bytes[b2.0 + i * Bn254::SG2..][..Bn254::SG2] != [0; 128])
        .unwrap();
    add_at::<Bn254, G2>(&mut bytes, b2, first, t);
    let bad_init = dir.join("bad-init.zkey");
    std::fs::write(&bad_init, &bytes).unwrap();
    let contributed = dir.join("c1.zkey");
    contribute::contribute_source_of::<Bn254>(
        &bad_init,
        &contributed,
        Some("c"),
        KeySource::Entropy("ent"),
        Bn254::cpu_key_scale(),
    )
    .unwrap();
    assert_refused(
        contribute::verify_options_of::<Bn254>(
            contribute::ZkeyVerifyFrom::Init(&bad_init),
            &ptau,
            &contributed,
            msm.as_ref(),
            Check::Exact,
            &contribute::ZkeyVerifyOptions::default(),
        ),
        &format!(
            "B2 section does not match: point {first} is off the curve or outside the order-r \
             subgroup"
        ),
    );
    assert_refused(
        contribute::verify_options_of::<Bn254>(
            contribute::ZkeyVerifyFrom::Init(&bad_init),
            &ptau,
            &contributed,
            msm.as_ref(),
            Check::Random,
            &contribute::ZkeyVerifyOptions::default(),
        ),
        "outside the order-r subgroup",
    );
    for check in [Check::Exact, Check::Random] {
        assert!(contribute::verify_options_of::<Bn254>(
            contribute::ZkeyVerifyFrom::R1cs {
                r1cs: &r1cs,
                setup_msm: msm.as_ref(),
                trust_ptau: false
            },
            &ptau,
            &contributed,
            msm.as_ref(),
            check,
            &contribute::ZkeyVerifyOptions::default()
        )
        .is_err());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The same exact-form pass on BLS12-381's G1 sections, whose cofactor has 3 in it.
#[test]
fn bls12_381_init_verify_refuses_an_a_point_outside_the_subgroup() {
    let Some(r1cs) = tiny_mul("artifacts-bls12381") else {
        return;
    };
    let dir = tmp_dir("bls-a");
    let ptau = prepared_ptau::<Bls12_381>(&dir, 6);
    let msm = Bls12_381::cpu_msm();
    let init = dir.join("init.zkey");
    setup::setup_options_of::<Bls12_381>(
        &r1cs,
        &ptau,
        &init,
        msm.as_ref(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    let a = section(&init, b"zkey", 5);
    let sg1 = Bls12_381::SG1;
    let mut bytes = std::fs::read(&init).unwrap();
    let first = (0..a.1 / sg1)
        .find(|&i| bytes[a.0 + i * sg1..][..sg1].iter().any(|&b| b != 0))
        .unwrap();
    add_at::<Bls12_381, G1>(&mut bytes, a, first, bls_g1_torsion());
    let bad_init = dir.join("bad-init.zkey");
    std::fs::write(&bad_init, &bytes).unwrap();
    let contributed = dir.join("c1.zkey");
    contribute::contribute_source_of::<Bls12_381>(
        &bad_init,
        &contributed,
        Some("c"),
        KeySource::Entropy("ent"),
        Bls12_381::cpu_key_scale(),
    )
    .unwrap();
    assert_refused(
        contribute::verify_options_of::<Bls12_381>(
            contribute::ZkeyVerifyFrom::Init(&bad_init),
            &ptau,
            &contributed,
            msm.as_ref(),
            Check::Exact,
            &contribute::ZkeyVerifyOptions::default(),
        ),
        &format!(
            "A section does not match: point {first} is off the curve or outside the order-r \
             subgroup"
        ),
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// formats-inputs-7: `nVars` and `nConstraints` sized setup's per-signal and
/// per-constraint allocations with nothing tying them to the file, so a hundred-byte r1cs
/// claiming 2^32 - 1 signals had setup touch about 48 GB. Both are now refused at open when
/// the file cannot hold them, before anything is allocated.
#[test]
fn r1cs_counts_the_file_cannot_hold_are_refused_at_open() {
    let Some(r1cs) = tiny_mul("artifacts") else {
        return;
    };
    let (header, _) = section(&r1cs, b"r1cs", snarkrs_ceremony::r1cs::S_HEADER);
    let pristine = std::fs::read(&r1cs).unwrap();
    // `n8`, the prime, then nVars, nOutputs, nPubInputs, nPrvInputs, nLabels (u64) and
    // nConstraints.
    let n_vars_at = header + 4 + 32;
    let n_constraints_at = n_vars_at + 4 * 4 + 8;
    let parsed = snarkrs_ceremony::r1cs::R1cs::<Bn254>::from_bytes(pristine.clone()).unwrap();
    let (n_vars, n_constraints) = (parsed.header().n_vars, parsed.header().n_constraints);
    assert!(!parsed.uses_custom_gates());
    drop(parsed);
    for (at, value, want) in [
        (n_vars_at, u32::MAX, "signals is more than"),
        (n_vars_at, n_vars + 64, "signals is more than"),
        (n_constraints_at, u32::MAX, "constraints cannot fit"),
        (
            n_constraints_at,
            n_constraints * 64,
            "constraints cannot fit",
        ),
    ] {
        let mut bytes = pristine.clone();
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        let err = snarkrs_ceremony::r1cs::R1cs::<Bn254>::from_bytes(bytes)
            .err()
            .unwrap_or_else(|| panic!("{value} at {at} was accepted"))
            .to_string();
        assert!(err.contains(want), "{err}");
    }
    // A count the file can hold still opens, however far it is from the real one.
    for (at, value) in [
        (n_vars_at, n_vars + 1),
        (n_constraints_at, n_constraints - 1),
    ] {
        let mut bytes = pristine.clone();
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        snarkrs_ceremony::r1cs::R1cs::<Bn254>::from_bytes(bytes).unwrap();
    }
}

/// formats-inputs-6: circom's custom-gate sections are ignored by setup, as by snarkjs, and
/// now said to be; the key is the same bytes as without them.
#[test]
fn custom_gate_sections_are_reported_and_do_not_change_the_key() {
    let Some(r1cs) = tiny_mul("artifacts") else {
        return;
    };
    let ptau = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ptau/local_13.ptau");
    if !ptau.is_file() {
        resources::skip(format_args!("no {}", ptau.display()));
        return;
    }
    let dir = tmp_dir("custom-gates");
    // Two more sections: a list of one gate and its uses, as bytes setup never reads.
    let mut bytes = std::fs::read(&r1cs).unwrap();
    let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    bytes[8..12].copy_from_slice(&(n + 2).to_le_bytes());
    for id in [4u32, 5] {
        bytes.extend_from_slice(&id.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
    }
    let gated = dir.join("gated.r1cs");
    std::fs::write(&gated, &bytes).unwrap();
    assert!(snarkrs_ceremony::r1cs::R1cs::<Bn254>::open(&gated)
        .unwrap()
        .uses_custom_gates());
    let msm = Bn254::cpu_msm();
    setup::setup_options_of::<Bn254>(
        &r1cs,
        &ptau,
        &dir.join("plain.zkey"),
        msm.as_ref(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    setup::setup_options_of::<Bn254>(
        &gated,
        &ptau,
        &dir.join("gated.zkey"),
        msm.as_ref(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(dir.join("plain.zkey")).unwrap(),
        std::fs::read(dir.join("gated.zkey")).unwrap()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `SetupOptions::trust_ptau` skips the bulk point checks and nothing else: on a good ptau
/// the key is byte for byte the checked one on both curves, and a ptau the checked setup
/// refuses for a G2 torsion point in its Lagrange block sets up when trusted, because the
/// caller said it was checked.
#[test]
fn a_trusted_ptau_sets_up_the_same_key_unchecked() {
    let trusted = setup::SetupOptions {
        trust_ptau: true,
        ..Default::default()
    };
    if let Some(r1cs) = tiny_mul("artifacts-bls12381") {
        let dir = tmp_dir("trust-bls");
        let ptau = prepared_ptau::<Bls12_381>(&dir, 6);
        let msm = Bls12_381::cpu_msm();
        let (checked, fast) = (dir.join("checked.zkey"), dir.join("trusted.zkey"));
        setup::setup_options_of::<Bls12_381>(
            &r1cs,
            &ptau,
            &checked,
            msm.as_ref(),
            &setup::SetupOptions::default(),
        )
        .unwrap();
        setup::setup_options_of::<Bls12_381>(&r1cs, &ptau, &fast, msm.as_ref(), &trusted).unwrap();
        assert_eq!(
            std::fs::read(&checked).unwrap(),
            std::fs::read(&fast).unwrap()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
    let Some(r1cs) = tiny_mul("artifacts") else {
        return;
    };
    let dir = tmp_dir("trust-bn");
    let ptau = prepared_ptau::<Bn254>(&dir, 5);
    let msm = Bn254::cpu_msm();
    let (checked, fast) = (dir.join("checked.zkey"), dir.join("trusted.zkey"));
    setup::setup_options_of::<Bn254>(
        &r1cs,
        &ptau,
        &checked,
        msm.as_ref(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    setup::setup_options_of::<Bn254>(&r1cs, &ptau, &fast, msm.as_ref(), &trusted).unwrap();
    assert_eq!(
        std::fs::read(&checked).unwrap(),
        std::fs::read(&fast).unwrap()
    );

    let mut bytes = std::fs::read(&ptau).unwrap();
    let lagrange = section(&ptau, b"ptau", ptau::S_LAGRANGE_TAU_G2);
    add_at::<Bn254, G2>(&mut bytes, lagrange, 7, bn254_g2_torsion());
    let bad = dir.join("bad.ptau");
    std::fs::write(&bad, &bytes).unwrap();
    assert_refused(
        setup::setup_options_of::<Bn254>(
            &r1cs,
            &bad,
            &dir.join("bad.zkey"),
            msm.as_ref(),
            &setup::SetupOptions::default(),
        ),
        "Lagrange point 0 is off the curve or outside the order-r subgroup",
    );
    setup::setup_options_of::<Bn254>(&r1cs, &bad, &dir.join("bad.zkey"), msm.as_ref(), &trusted)
        .expect("a trusted ptau was checked");
    let _ = std::fs::remove_dir_all(&dir);
}
