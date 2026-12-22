//! `powersoftau verify` against the files of the 2026-12-21 audit's phase 1 lane: points
//! outside the prime-order subgroup in the point sections, raw and prepared, on both
//! curves.
//!
//! Every tampered file has its last record's next challenge rewritten over the tampered
//! points where they are in the hashed sections, so the hash comparison cannot be what
//! refuses it: the subgroup check has to.

use std::path::{Path, PathBuf};

use ark_ec::short_weierstrass::Affine;

use snarkrs_ceremony::ptau::{self, PtauOf};
use snarkrs_ceremony::spill::{RamPolicy, Spill};
use snarkrs_ceremony::transcript::{rng_from_entropy_with, Transcript};
use snarkrs_ceremony::{phase1, prepare, CeremonyCurve, ContributionParams, Group, G1, G2};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{AffineRepr, Bn254, CurveGroup, One, PrimeField};

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-audit-phase1-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A one-contribution file at `power` in `dir`, and the same prepared.
fn chain<C: CeremonyCurve>(dir: &Path, power: u32) -> (PathBuf, PathBuf) {
    let (new, c1, prep) = (
        dir.join("new.ptau"),
        dir.join("c1.ptau"),
        dir.join("prep.ptau"),
    );
    phase1::ptau_new_of::<C>(power, &new).unwrap();
    phase1::contribute_with_of::<C>(
        &new,
        &c1,
        ContributionParams {
            name: Some("x".into()),
            ..Default::default()
        },
        rng_from_entropy_with(&[7u8; 64], "e"),
        C::cpu_key_scale(),
    )
    .unwrap();
    phase1::verify_options_of::<C>(&c1, &phase1::PtauVerifyOptions::default()).unwrap();
    prepare::prepare_phase2_options_of::<C>(
        &c1,
        &prep,
        C::cpu_group_fft(),
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    phase1::verify_options_of::<C>(&prep, &phase1::PtauVerifyOptions::default()).unwrap();
    (c1, prep)
}

fn section(path: &Path, id: u32) -> usize {
    let f = snarkrs_formats::binfile::BinFile::open(path, b"ptau", 1).unwrap();
    f.sections().iter().find(|s| s.id == id).unwrap().start
}

/// Add `t` to element `at` of section `id`, in place.
fn add_to<C: CeremonyCurve, G: Group<C>>(path: &Path, id: u32, at: usize, t: Affine<G::Config>) {
    let start = section(path, id);
    let mut bytes = std::fs::read(path).unwrap();
    let slot = &mut bytes[start + at * G::SG..][..G::SG];
    let p = G::decode_lem(slot).unwrap();
    let moved = (p + t).into_affine();
    assert!(moved.is_on_curve() && !moved.is_in_correct_subgroup_assuming_on_curve());
    G::encode_lem(&moved, slot);
    std::fs::write(path, bytes).unwrap();
}

/// Rewrite the last record's next challenge over the file's own points, as a contributor
/// who wrote the tampered points would have.
fn fix_next_challenge<C: CeremonyCurve>(path: &Path) {
    let file = PtauOf::<C>::open(path).unwrap();
    let n = 1usize << file.header().power;
    let cs = file.contributions().unwrap();
    assert_eq!(cs.len(), 1);
    let mut h = Transcript::new();
    h.update(&cs[0].response_hash().unwrap());
    fn absorb<C: CeremonyCurve, G: Group<C>>(f: &PtauOf<C>, id: u32, k: usize, h: &mut Transcript) {
        for p in f.points::<G>(id, 0, k).unwrap() {
            let mut b = vec![0u8; G::SG];
            G::encode_uncompressed(&p, &mut b);
            h.update(&b);
        }
    }
    absorb::<C, G1>(&file, ptau::S_TAU_G1, 2 * n - 1, &mut h);
    absorb::<C, G2>(&file, ptau::S_TAU_G2, n, &mut h);
    absorb::<C, G1>(&file, ptau::S_ALPHA_TAU_G1, n, &mut h);
    absorb::<C, G1>(&file, ptau::S_BETA_TAU_G1, n, &mut h);
    absorb::<C, G2>(&file, ptau::S_BETA_G2, 1, &mut h);
    let digest = h.finalize();
    drop(file);
    let at =
        section(path, ptau::S_CONTRIBUTIONS) + 4 + ptau::contribution_prefix_bytes::<C>() - 8 - 64;
    let mut bytes = std::fs::read(path).unwrap();
    bytes[at..at + 64].copy_from_slice(&digest);
    std::fs::write(path, bytes).unwrap();
}

/// The verdict on `path` is a refusal naming the subgroup, whatever the verifier's coins.
fn refused<C: CeremonyCurve>(path: &Path, spill: &Spill, what: &str) {
    let err = phase1::verify_options_of::<C>(
        path,
        &phase1::PtauVerifyOptions {
            spill: spill.clone(),
            ..phase1::PtauVerifyOptions::default()
        },
    )
    .expect_err(what)
    .to_string();
    assert!(err.contains("prime-order subgroup"), "{what}: {err}");
}

/// A point of order dividing `cofactor` on `G`, the curve's point at `x` for the first `x`
/// from 1 whose multiple by `r` and by `k` is not the identity.
macro_rules! torsion {
    ($affine:ty, $field:ty, $k:expr) => {{
        let mut x = <$field>::one();
        loop {
            if let Some(p) = <$affine>::get_point_from_x_unchecked(x, false) {
                let t = p
                    .mul_bigint(snarkrs_field::bls12_381::Fr::MODULUS)
                    .into_affine()
                    .mul_bigint($k)
                    .into_affine();
                if !t.infinity {
                    break t;
                }
            }
            x += <$field>::one();
        }
    }};
}

/// BLS12-381 G1's cofactor over 3: its multiple of a torsion point has order 3.
const H1_OVER_3: u128 = 0x396c8c005555e1568c00aaab0000aaab / 3;

fn order_3() -> snarkrs_field::bls12_381::G1Affine {
    use snarkrs_field::bls12_381::{Fq, G1Affine};
    let t = torsion!(G1Affine, Fq, [H1_OVER_3 as u64, (H1_OVER_3 >> 64) as u64]);
    assert!(t.mul_bigint([3u64]).into_affine().infinity);
    t
}

/// ceremony-phase1-2: torsion in raw sections 2, 4 and 5 of an unprepared file, with the
/// next challenge over it, verified every time before.
#[test]
fn bls12_381_g1_torsion_in_an_unprepared_file_is_refused() {
    use snarkrs_field::bls12_381::{Fq, G1Affine};
    type C = Bls12_381;
    let dir = tmp_dir("unprepared");
    let (c1, _) = chain::<C>(&dir, 6);
    let t = torsion!(G1Affine, Fq, [1u64]);
    for (id, at) in [
        (ptau::S_TAU_G1, 3),
        (ptau::S_ALPHA_TAU_G1, 5),
        (ptau::S_BETA_TAU_G1, 63),
    ] {
        let bad = dir.join(format!("bad_{id}.ptau"));
        std::fs::copy(&c1, &bad).unwrap();
        add_to::<C, G1>(&bad, id, at, t);
        fix_next_challenge::<C>(&bad);
        refused::<C>(&bad, &Spill::off(), &format!("section {id}"));
    }
}

/// ceremony-phase1-7: an order-3 part in section 12's block of 16 (the H points of a
/// domain of 8), and in raw tauG1[5] of a prepared file, passed about a third of the
/// time before. Every draw of the verifier's coins refuses it now, in RAM and through the
/// scratch file.
#[test]
fn order_3_torsion_in_a_prepared_file_is_refused_every_time() {
    type C = Bls12_381;
    let dir = tmp_dir("prepared");
    let (_, prep) = chain::<C>(&dir, 6);
    let t = order_3();
    let spilled = Spill {
        policy: RamPolicy::Limit(16 << 10),
        dir: None,
    };
    for (id, at) in [(ptau::S_LAGRANGE_TAU_G1, 16), (ptau::S_TAU_G1, 5)] {
        let bad = dir.join(format!("bad_{id}.ptau"));
        std::fs::copy(&prep, &bad).unwrap();
        add_to::<C, G1>(&bad, id, at, t);
        if id == ptau::S_TAU_G1 {
            fix_next_challenge::<C>(&bad);
        }
        for trial in 0..12 {
            refused::<C>(&bad, &Spill::off(), &format!("section {id}, trial {trial}"));
        }
        refused::<C>(&bad, &spilled, &format!("section {id}, spilled"));
    }
}

/// G2 torsion on BLS12-381, raw tauG2 and section 13.
#[test]
fn bls12_381_g2_torsion_is_refused() {
    use snarkrs_field::bls12_381::{Fq2, G2Affine};
    type C = Bls12_381;
    let dir = tmp_dir("bls-g2");
    let (_, prep) = chain::<C>(&dir, 5);
    let t = torsion!(G2Affine, Fq2, [1u64]);
    for (id, at) in [(ptau::S_TAU_G2, 3), (ptau::S_LAGRANGE_TAU_G2, 9)] {
        let bad = dir.join(format!("bad_{id}.ptau"));
        std::fs::copy(&prep, &bad).unwrap();
        add_to::<C, G2>(&bad, id, at, t);
        if id == ptau::S_TAU_G2 {
            fix_next_challenge::<C>(&bad);
        }
        refused::<C>(&bad, &Spill::off(), &format!("section {id}"));
    }
}

/// BN254: G2 torsion in raw tauG2 and in section 13, and a G1 point off the curve. The
/// pairings refused them before, but by accident of the combination, not as a check.
#[test]
fn bn254_g2_torsion_and_g1_off_the_curve_are_refused() {
    type C = Bn254;
    let dir = tmp_dir("bn254");
    let (c1, prep) = chain::<C>(&dir, 5);
    let t = {
        use snarkrs_field::{Fq2, Fr, G2Affine};
        let mut x = Fq2::one();
        loop {
            if let Some(p) = G2Affine::get_point_from_x_unchecked(x, false) {
                let t = p.mul_bigint(Fr::MODULUS).into_affine();
                if !t.infinity {
                    break t;
                }
            }
            x += Fq2::one();
        }
    };
    for (src, id, at) in [
        (&c1, ptau::S_TAU_G2, 3),
        (&prep, ptau::S_LAGRANGE_TAU_G2, 9),
    ] {
        let bad = dir.join(format!("bad_{id}.ptau"));
        std::fs::copy(src, &bad).unwrap();
        add_to::<C, G2>(&bad, id, at, t);
        if id == ptau::S_TAU_G2 {
            fix_next_challenge::<C>(&bad);
        }
        refused::<C>(&bad, &Spill::off(), &format!("section {id}"));
    }

    let bad = dir.join("off_curve.ptau");
    std::fs::copy(&c1, &bad).unwrap();
    let start = section(&bad, ptau::S_TAU_G1);
    let mut bytes = std::fs::read(&bad).unwrap();
    bytes[start + 4 * C::SG1] ^= 1;
    std::fs::write(&bad, bytes).unwrap();
    fix_next_challenge::<C>(&bad);
    refused::<C>(&bad, &Spill::off(), "tauG1[4] off the curve");
}
