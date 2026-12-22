//! A contribution refuses input it must not multiply by its secret.
//!
//! The points `powersoftau contribute`, `challenge contribute`, `zkey contribute` and
//! `zkey bellman contribute` scale by tau, alpha, beta or `1/delta` come out of the
//! previous contributor's file. One off the curve, or on it and outside the order-r
//! subgroup, would come back multiplied by the secret in a group of smooth order. Each
//! command here is handed a file with one such point, in G1 and in G2, on both curves, and
//! has to fail naming the section, before it writes its output.
//!
//! The zkey commands start from `bench/artifacts*/tiny_mul/circuit.zkey` and skip without
//! it; phase 1 needs nothing.

use std::path::{Path, PathBuf};

use ark_ec::short_weierstrass::{Affine, SWCurveConfig};
use ark_ec::AffineRepr;
use ark_ff::One;
use snarkrs_ceremony::transcript::{g1_uncompressed_into, g2_uncompressed_into};
use snarkrs_ceremony::write::{g1_lem_into, g2_lem_into};
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{bellman, challenge, contribute, phase1, CeremonyCurve, CeremonyError};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;

const POWER: u32 = 5;

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-secret-input-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The generator with its `y` moved off the curve.
fn off_curve<P: SWCurveConfig>() -> Affine<P> {
    let g = Affine::<P>::generator();
    let p = Affine::new_unchecked(g.x, g.y + P::BaseField::one());
    assert!(!p.is_on_curve());
    p
}

/// A point on the curve and outside the order-r subgroup, where the curve has one: not on
/// BN254's G1, whose order is prime.
fn off_subgroup<P: SWCurveConfig>() -> Option<Affine<P>> {
    let mut x = P::BaseField::one();
    for _ in 0..200 {
        x += P::BaseField::one();
        if let Some(p) = Affine::<P>::get_point_from_x_unchecked(x, false) {
            if !p.is_in_correct_subgroup_assuming_on_curve() {
                assert!(p.is_on_curve());
                return Some(p);
            }
        }
    }
    None
}

/// `src` copied to `dst` with `bytes` over record `index` of section `id`.
fn tamper(src: &Path, dst: &Path, id: u32, index: usize, bytes: &[u8]) {
    let mut file = std::fs::read(src).unwrap();
    let mut at = 12;
    loop {
        let sid = u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        let len = u64::from_le_bytes(file[at + 4..at + 12].try_into().unwrap()) as usize;
        at += 12;
        if sid == id {
            let from = at + index * bytes.len();
            assert!(from + bytes.len() <= at + len, "record inside section {id}");
            file[from..from + bytes.len()].copy_from_slice(bytes);
            break;
        }
        at += len;
    }
    std::fs::write(dst, file).unwrap();
}

fn g1_bytes<C: CeremonyCurve>(p: &C::G1Affine) -> Vec<u8> {
    let mut b = vec![0u8; C::SG1];
    g1_lem_into::<C>(p, &mut b);
    b
}

fn g2_bytes<C: CeremonyCurve>(p: &C::G2Affine) -> Vec<u8> {
    let mut b = vec![0u8; C::SG2];
    g2_lem_into::<C>(p, &mut b);
    b
}

/// A bad point as a ptau or zkey holds it and as a challenge file does.
struct Bad {
    label: &'static str,
    lem: Vec<u8>,
    uncompressed: Vec<u8>,
    g2: bool,
}

fn bad_g1<C: CeremonyCurve>(label: &'static str, p: &C::G1Affine) -> Bad {
    let mut uncompressed = vec![0u8; C::SG1];
    g1_uncompressed_into::<C>(p, &mut uncompressed);
    Bad {
        label,
        lem: g1_bytes::<C>(p),
        uncompressed,
        g2: false,
    }
}

fn bad_g2<C: CeremonyCurve>(label: &'static str, p: &C::G2Affine) -> Bad {
    let mut uncompressed = vec![0u8; C::SG2];
    g2_uncompressed_into::<C>(p, &mut uncompressed);
    Bad {
        label,
        lem: g2_bytes::<C>(p),
        uncompressed,
        g2: true,
    }
}

/// The bad points of `C`.
fn bad_points<C: CeremonyCurve>() -> Vec<Bad> {
    let mut v = vec![
        bad_g1::<C>("G1 off the curve", &off_curve::<C::G1Config>()),
        bad_g2::<C>("G2 off the curve", &off_curve::<C::G2Config>()),
    ];
    if let Some(p) = off_subgroup::<C::G1Config>() {
        v.push(bad_g1::<C>("G1 outside the subgroup", &p));
    }
    let p = off_subgroup::<C::G2Config>().expect("G2 has a cofactor on both curves");
    v.push(bad_g2::<C>("G2 outside the subgroup", &p));
    v
}

/// `src` copied to `dst` with `bytes` over point `index` of section `id` of a challenge
/// file of [`POWER`]: the 64-byte hash, then the five sections uncompressed, unframed.
fn tamper_challenge<C: CeremonyCurve>(src: &Path, dst: &Path, id: u32, index: usize, bytes: &[u8]) {
    let n = 1usize << POWER;
    let lens = [(2 * n - 1) * C::SG1, n * C::SG2, n * C::SG1, n * C::SG1];
    let at = 64 + lens[..id as usize - 2].iter().sum::<usize>() + index * bytes.len();
    let mut file = std::fs::read(src).unwrap();
    file[at..at + bytes.len()].copy_from_slice(bytes);
    std::fs::write(dst, file).unwrap();
}

/// The error names `section` and the subgroup, and `out` was not written.
fn refused<T: std::fmt::Debug>(
    what: &str,
    got: Result<T, CeremonyError>,
    section: u32,
    names: &str,
    out: &Path,
) {
    match got {
        Err(CeremonyError::Malformed { section: s, reason }) => {
            assert_eq!(s, section, "{what}: {reason}");
            assert!(
                reason.contains("prime-order subgroup") && reason.contains(names),
                "{what}: {reason}"
            );
        }
        other => panic!("{what}: expected a refusal, got {other:?}"),
    }
    assert!(!out.exists(), "{what}: {} was written", out.display());
    // Nothing staged is left behind either.
    let dir = out.parent().unwrap();
    let name = out.file_name().unwrap().to_str().unwrap();
    for e in std::fs::read_dir(dir).unwrap() {
        let e = e.unwrap().file_name();
        assert!(
            !e.to_str().unwrap().contains(name),
            "{what}: left {e:?} behind"
        );
    }
}

fn phase1_refuses<C: CeremonyCurve>(tag: &str) {
    let dir = scratch(&format!("phase1-{tag}"));
    let clean = dir.join("clean.ptau");
    phase1::ptau_new_of::<C>(POWER, &clean).unwrap();
    let key = C::cpu_key_scale();
    // A clean file still takes a contribution.
    let ok = dir.join("ok.ptau");
    phase1::contribute_source_of::<C>(&clean, &ok, None, KeySource::Entropy("entropy"), key)
        .unwrap();
    assert!(ok.exists());

    let clean_challenge = dir.join("clean.challenge");
    challenge::export_challenge_of::<C>(&ok, &clean_challenge).unwrap();

    for Bad {
        label,
        lem: bytes,
        uncompressed,
        g2,
    } in bad_points::<C>()
    {
        // tauG1 and alphaTauG1, or tauG2 and betaG2; a point past the first chunk too.
        let places: &[(u32, usize, &str)] = if g2 {
            &[(3, 9, "tauG2"), (6, 0, "betaG2")]
        } else {
            &[(2, 40, "tauG1"), (4, 3, "alphaTauG1"), (5, 31, "betaTauG1")]
        };
        let group = if g2 { "G2" } else { "G1" };
        for &(id, index, section) in places {
            let what = format!("{tag} {label} in section {id}");
            let bad = dir.join("bad.ptau");
            tamper(&ok, &bad, id, index, &bytes);

            let out = dir.join("out.ptau");
            let got = phase1::contribute_source_of::<C>(
                &bad,
                &out,
                None,
                KeySource::Entropy("entropy"),
                key,
            );
            refused(
                &format!("powersoftau contribute, {what}"),
                got,
                id,
                &format!("{group} point {index}"),
                &out,
            );

            // The same points through a challenge file, which has no section ids.
            let chal = dir.join("challenge");
            tamper_challenge::<C>(&clean_challenge, &chal, id, index, &uncompressed);
            let resp = dir.join("response");
            let got = challenge::challenge_contribute_source_of::<C>(
                &chal,
                &resp,
                KeySource::Entropy("entropy"),
                key,
            );
            refused(
                &format!("challenge contribute, {what}"),
                got,
                0,
                &format!("{section}: {group} point {index}"),
                &resp,
            );
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn phase1_contribute_refuses_bad_points_bn254() {
    phase1_refuses::<Bn254>("bn254");
}

#[test]
fn phase1_contribute_refuses_bad_points_bls12_381() {
    phase1_refuses::<Bls12_381>("bls12-381");
}

fn phase2_refuses<C: CeremonyCurve>(tag: &str, artifacts: &str) {
    let zkey = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench")
        .join(artifacts)
        .join("tiny_mul/circuit.zkey");
    if !zkey.exists() {
        eprintln!("skipping phase 2 on {tag}: no {}", zkey.display());
        return;
    }
    let dir = scratch(&format!("phase2-{tag}"));
    let key = C::cpu_key_scale();
    let ok = dir.join("ok.zkey");
    contribute::contribute_source_of::<C>(&zkey, &ok, None, KeySource::Entropy("entropy"), key)
        .unwrap();
    assert!(ok.exists());

    for Bad {
        label,
        lem: bytes,
        g2,
        ..
    } in bad_points::<C>()
    {
        // Sections 8 and 9, the ones a contribution scales, hold G1 points only.
        if g2 {
            continue;
        }
        for (id, section) in [(8u32, "L"), (9, "H")] {
            let what = format!("{tag} {label} in section {id}");
            let bad = dir.join("bad.zkey");
            tamper(&ok, &bad, id, 1, &bytes);
            let out = dir.join("out.zkey");
            let got = contribute::contribute_source_of::<C>(
                &bad,
                &out,
                None,
                KeySource::Entropy("entropy"),
                key,
            );
            refused(
                &format!("zkey contribute, {what}"),
                got,
                id,
                "G1 point 1",
                &out,
            );

            // `export bellman` copies L as it is.
            if id == 8 {
                let params = dir.join("bad.mpcparams");
                bellman::export_bellman_of::<C>(&bad, &params).unwrap();
                let out = dir.join("out.mpcparams");
                let got = bellman::bellman_contribute_source_of::<C>(
                    &params,
                    &out,
                    KeySource::Entropy("entropy"),
                    key,
                );
                refused(
                    &format!("bellman contribute, {what}"),
                    got,
                    0,
                    &format!("{section}: G1 point 1"),
                    &out,
                );
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn phase2_contribute_refuses_bad_points_bn254() {
    phase2_refuses::<Bn254>("bn254", "artifacts");
}

#[test]
fn phase2_contribute_refuses_bad_points_bls12_381() {
    phase2_refuses::<Bls12_381>("bls12-381", "artifacts-bls12381");
}
