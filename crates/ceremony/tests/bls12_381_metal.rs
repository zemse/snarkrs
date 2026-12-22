//! The BLS12-381 ceremony on Metal (`snarkrs_metal::bls12_381::ceremony::BlsMetalCeremony`)
//! against the CPU engine and snarkjs 0.7.6, byte for byte.
//!
//! Phase 1 at 2^8 with every block and every key scale forced onto the device: contribute
//! (pinned entropy) equals the CPU's file; beacon and prepare phase2 equal the CPU's and
//! snarkjs'. Phase 2 on `tiny_mul` against that ptau: setup and zkey beacon equal snarkjs',
//! a zkey contribution the CPU's, and the Metal multiexp verifies the result. Then setup on
//! the larger BLS circuits against the 2^18 ptau at the engine's own crossovers, against the
//! CPU, and `zkey verify` on the Metal multiexp. Points outside the subgroup take the literal
//! path whichever engine runs.
//!
//! snarkjs is `$SNARKJS` as in `bls12_381.rs`; without it, or without a Metal device, the
//! tests skip with a message, or fail under `G16_REQUIRE_TESTS=1`.

#![cfg(target_os = "macos")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use common::{beacon_bytes, BEACON_HEX};
use snarkrs_ceremony::contribute::{self, Check};
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{phase1, prepare, setup, CeremonyCurve, ContributionParams};
use snarkrs_field::bls12_381::{g1, Bls12_381, Fr, G1Projective};
use snarkrs_field::{AffineRepr, CurveGroup, PrimeGroup};
use snarkrs_metal::bls12_381::ceremony::BlsMetalCeremony;
use snarkrs_msm::bls12_381::{BlsGroupFft, BlsMsmBackend};
use snarkrs_msm::KeyScale;

type C = Bls12_381;

const POWER: u32 = 8;

fn snarkjs() -> Option<Command> {
    let mut c = resources::snarkjs();
    match Command::new(c.get_program())
        .args(c.get_args())
        .arg("--version")
        .output()
    {
        Ok(o) if String::from_utf8_lossy(&o.stdout).starts_with("snarkjs@0.7.6") => {
            c.env("NODE_OPTIONS", "--max-old-space-size=8192");
            Some(c)
        }
        _ => {
            resources::skip("need snarkjs@0.7.6 (point $SNARKJS at its cli.js)");
            None
        }
    }
}

fn sj(base: &Command, args: &[&str]) {
    let mut c = Command::new(base.get_program());
    c.args(base.get_args()).args(args);
    let o = c.output().unwrap();
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(
        o.status.success() && !text.contains("[ERROR]"),
        "snarkjs {args:?} failed:\n{text}{}",
        String::from_utf8_lossy(&o.stderr)
    );
}

fn engine() -> Option<BlsMetalCeremony> {
    match snarkrs_metal::mtl::system_default().is_some() {
        true => Some(BlsMetalCeremony::new().unwrap()),
        false => {
            resources::skip("no Metal device");
            None
        }
    }
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-bls-metal-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn p(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn same(what: &str, a: &Path, b: &Path) {
    let (x, y) = (std::fs::read(a).unwrap(), std::fs::read(b).unwrap());
    let at = x.iter().zip(&y).position(|(u, v)| u != v);
    assert!(
        x == y,
        "{what}: {} bytes against {}, first difference at {at:?}",
        x.len(),
        y.len()
    );
    eprintln!("{what}: byte-identical ({} bytes)", x.len());
}

fn os_bytes() -> [u8; 64] {
    std::array::from_fn(|i| (3 * i) as u8)
}

fn artifact(name: &str) -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/artifacts-bls12381")
        .join(name);
    resources::complete_files(&dir, &["circuit.r1cs"], name).then_some(dir)
}

/// Phase 1 and phase 2 on the device at every size: against the CPU and snarkjs.
#[test]
fn small_ceremony_on_metal_matches_cpu_and_snarkjs() {
    let Some(sjs) = snarkjs() else { return };
    let Some(metal) = engine() else { return };
    let Some(tiny) = artifact("tiny_mul") else {
        return;
    };
    let metal = metal.with_min_block(2).with_min_points(1);
    let (key, fft, msm): (&dyn KeyScale<C>, &dyn BlsGroupFft, &dyn BlsMsmBackend) =
        (&metal, &metal, &metal);
    let cpu_key = C::cpu_key_scale();
    let dir = scratch("small");
    let f = |n: &str| dir.join(n);

    phase1::ptau_new_of::<C>(POWER, &f("new.ptau")).unwrap();
    for (name, k) in [("c1.metal.ptau", key), ("c1.cpu.ptau", cpu_key)] {
        let params = ContributionParams {
            name: Some("metal".into()),
            ..Default::default()
        };
        let rng = rng_from_entropy_with(&os_bytes(), "metal entropy");
        phase1::contribute_with_of::<C>(&f("new.ptau"), &f(name), params, rng, k).unwrap();
    }
    same(
        "ptau contribute, metal vs cpu",
        &f("c1.metal.ptau"),
        &f("c1.cpu.ptau"),
    );

    phase1::contribute_source_of::<C>(
        &f("c1.cpu.ptau"),
        &f("b2.metal.ptau"),
        Some("b"),
        KeySource::Beacon {
            hash: &beacon_bytes(),
            exp: 10,
        },
        key,
    )
    .unwrap();
    phase1::contribute_source_of::<C>(
        &f("c1.cpu.ptau"),
        &f("b2.cpu.ptau"),
        Some("b"),
        KeySource::Beacon {
            hash: &beacon_bytes(),
            exp: 10,
        },
        cpu_key,
    )
    .unwrap();
    sj(
        &sjs,
        &[
            "powersoftau",
            "beacon",
            p(&f("c1.cpu.ptau")),
            p(&f("b2.sj.ptau")),
            BEACON_HEX,
            "10",
            "-n=b",
        ],
    );
    same(
        "ptau beacon, metal vs cpu",
        &f("b2.metal.ptau"),
        &f("b2.cpu.ptau"),
    );
    same(
        "ptau beacon, metal vs snarkjs",
        &f("b2.metal.ptau"),
        &f("b2.sj.ptau"),
    );

    prepare::prepare_phase2_options_of::<C>(
        &f("b2.cpu.ptau"),
        &f("prep.metal.ptau"),
        fft,
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    prepare::prepare_phase2_options_of::<C>(
        &f("b2.cpu.ptau"),
        &f("prep.cpu.ptau"),
        C::cpu_group_fft(),
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    sj(
        &sjs,
        &[
            "powersoftau",
            "prepare",
            "phase2",
            p(&f("b2.cpu.ptau")),
            p(&f("prep.sj.ptau")),
        ],
    );
    same(
        "prepare phase2, metal vs cpu",
        &f("prep.metal.ptau"),
        &f("prep.cpu.ptau"),
    );
    same(
        "prepare phase2, metal vs snarkjs",
        &f("prep.metal.ptau"),
        &f("prep.sj.ptau"),
    );

    let r1cs = tiny.join("circuit.r1cs");
    let ptau = f("prep.cpu.ptau");
    setup::setup_options_of::<C>(
        &r1cs,
        &ptau,
        &f("init.metal.zkey"),
        msm,
        &setup::SetupOptions::default(),
    )
    .unwrap();
    sj(
        &sjs,
        &[
            "groth16",
            "setup",
            p(&r1cs),
            p(&ptau),
            p(&f("init.sj.zkey")),
        ],
    );
    same(
        "groth16 setup, metal vs snarkjs",
        &f("init.metal.zkey"),
        &f("init.sj.zkey"),
    );

    for (name, k) in [("z1.metal.zkey", key), ("z1.cpu.zkey", cpu_key)] {
        let rng = rng_from_entropy_with(&os_bytes(), "zkey entropy");
        contribute::contribute_source_of::<C>(
            &f("init.sj.zkey"),
            &f(name),
            Some("m"),
            KeySource::Rng(rng),
            k,
        )
        .unwrap();
    }
    same(
        "zkey contribute, metal vs cpu",
        &f("z1.metal.zkey"),
        &f("z1.cpu.zkey"),
    );
    contribute::contribute_source_of::<C>(
        &f("z1.cpu.zkey"),
        &f("z2.metal.zkey"),
        Some("b"),
        KeySource::Beacon {
            hash: &beacon_bytes(),
            exp: 10,
        },
        key,
    )
    .unwrap();
    sj(
        &sjs,
        &[
            "zkey",
            "beacon",
            p(&f("z1.cpu.zkey")),
            p(&f("z2.sj.zkey")),
            BEACON_HEX,
            "10",
            "-n=b",
        ],
    );
    same(
        "zkey beacon, metal vs snarkjs",
        &f("z2.metal.zkey"),
        &f("z2.sj.zkey"),
    );
    for check in [Check::Exact, Check::Random] {
        contribute::verify_options_of::<C>(
            contribute::ZkeyVerifyFrom::R1cs {
                r1cs: &r1cs,
                setup_msm: msm,
                trust_ptau: false,
            },
            &ptau,
            &f("z2.metal.zkey"),
            msm,
            check,
            &contribute::ZkeyVerifyOptions::default(),
        )
        .unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Setup at the engine's own crossovers on the larger circuits, against the 2^18 ptau:
/// the same bytes as the CPU, and `zkey verify` (random) on the Metal multiexp.
#[test]
fn setup_on_metal_matches_cpu() {
    let Some(metal) = engine() else { return };
    let ptau =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/ptau/bls12381_local_18.ptau");
    if !resources::complete_files(ptau.parent().unwrap(), &["bls12381_local_18.ptau"], "setup") {
        return;
    }
    let dir = scratch("setup");
    let cpu = C::cpu_msm();
    for name in ["js_1x1_d8", "js_2x2_d16", "js_8x8_d32"] {
        let Some(art) = artifact(name) else { continue };
        let r1cs = art.join("circuit.r1cs");
        let (a, b) = (
            dir.join(format!("{name}.metal.zkey")),
            dir.join(format!("{name}.cpu.zkey")),
        );
        let t = Instant::now();
        setup::setup_options_of::<C>(&r1cs, &ptau, &a, &metal, &setup::SetupOptions::default())
            .unwrap();
        let tm = t.elapsed();
        let t = Instant::now();
        setup::setup_options_of::<C>(
            &r1cs,
            &ptau,
            &b,
            cpu.as_ref(),
            &setup::SetupOptions::default(),
        )
        .unwrap();
        let tc = t.elapsed();
        same(&format!("{name} setup, metal vs cpu"), &a, &b);
        eprintln!("{name}: setup metal {tm:?}, cpu {tc:?}");
        let (za, zb) = (
            dir.join(format!("{name}.metal.z1")),
            dir.join(format!("{name}.cpu.z1")),
        );
        let t = Instant::now();
        let rng = rng_from_entropy_with(&os_bytes(), "zkey entropy");
        contribute::contribute_source_of::<C>(&a, &za, Some("m"), KeySource::Rng(rng), &metal)
            .unwrap();
        let tm = t.elapsed();
        let t = Instant::now();
        let rng = rng_from_entropy_with(&os_bytes(), "zkey entropy");
        contribute::contribute_source_of::<C>(
            &b,
            &zb,
            Some("m"),
            KeySource::Rng(rng),
            C::cpu_key_scale(),
        )
        .unwrap();
        let tc = t.elapsed();
        same(&format!("{name} zkey contribute, metal vs cpu"), &za, &zb);
        eprintln!("{name}: zkey contribute metal {tm:?}, cpu {tc:?}");
        let t = Instant::now();
        contribute::verify_options_of::<C>(
            contribute::ZkeyVerifyFrom::R1cs {
                r1cs: &r1cs,
                setup_msm: &metal,
                trust_ptau: false,
            },
            &ptau,
            &za,
            &metal,
            Check::Random,
            &contribute::ZkeyVerifyOptions::default(),
        )
        .unwrap();
        let tm = t.elapsed();
        let t = Instant::now();
        contribute::verify_options_of::<C>(
            contribute::ZkeyVerifyFrom::R1cs {
                r1cs: &r1cs,
                setup_msm: cpu.as_ref(),
                trust_ptau: false,
            },
            &ptau,
            &za,
            cpu.as_ref(),
            Check::Random,
            &contribute::ZkeyVerifyOptions::default(),
        )
        .unwrap();
        eprintln!(
            "{name}: zkey verify random metal {tm:?}, cpu {:?}",
            t.elapsed()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A block or a key with a point of order 3 in it goes to arkworks' literal arithmetic in
/// front of the engine, so the Metal engine gives the CPU's answer there too.
#[test]
fn off_subgroup_input_takes_the_literal_path_on_metal() {
    let Some(metal) = engine() else { return };
    let metal = metal.with_min_block(2).with_min_points(1);
    let g = G1Projective::generator();
    let mut pts: Vec<_> = (0..512u64)
        .map(|i| (g * Fr::from(i + 1)).into_affine())
        .collect();
    let t = snarkrs_field::bls12_381::G1Affine::new_unchecked(
        ark_ff::MontFp!("0"),
        ark_ff::MontFp!("2"),
    );
    pts[100] = (pts[100].into_group() + t).into_affine();
    let want = snarkrs_ceremony::ark::lagrange_evaluations::<C, g1::Config>(&pts).unwrap();
    assert_eq!(
        snarkrs_ceremony::bls::lagrange_evaluations_with(&metal, &pts).unwrap(),
        want
    );
    let (first, inc) = (Fr::from(9u64), Fr::from(77u64));
    let mut a = pts.clone();
    let mut b = pts.clone();
    snarkrs_ceremony::bls::apply_key_with(&metal, &mut a, first, inc).unwrap();
    snarkrs_ceremony::ark::apply_key(&mut b, first, inc);
    assert_eq!(a, b);
    assert!(pts[0].is_on_curve());
}
