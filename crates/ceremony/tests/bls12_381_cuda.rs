//! BLS12-381's ceremony on CUDA (`snarkrs_cuda::bls12_381::BlsCudaCeremony`) against its
//! CPU engine (`BlsCeremony`), which `tests/bls12_381.rs` holds to snarkjs 0.7.6 byte for
//! byte: the three seams call for call, then `ptau prepare`, `ptau convert`, `groth16
//! setup`, `zkey verify` and the contribute and beacon commands of both phases file for
//! file, so cpu-against-cuda equality carries the snarkjs claim across without running
//! snarkjs.
//!
//! The seams get what a file can hand them: points at infinity, repeated and negated ones,
//! points on the curve outside the prime-order subgroup (where the CPU takes its literal
//! path), short and full scalars, zeros and ones. A readback fault in the group FFT is
//! re-run to the right answer, and one no re-run gets past is an error.
//!
//! `G16_BLS_PTAU` names a prepared BLS12-381 ptau for setup (by default
//! `bench/ptau/bls12381_local_18.ptau`) and `G16_BLS_ARTIFACTS` the circuits;
//! `G16_BLS_CER_POWER` the phase-1 power prepared both ways (10). Every test skips loudly
//! with no NVIDIA device.

#![cfg(feature = "cuda")]

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::time::Instant;

use ark_ec::short_weierstrass::{Affine, Projective};
use snarkrs_ceremony::bls::{self, lagrange_evaluations_with, BlsCeremony};
use snarkrs_ceremony::contribute::{self, Check};
use snarkrs_ceremony::ptau::PtauOf;
use snarkrs_ceremony::ptau_export::ptau_convert;
use snarkrs_ceremony::transcript::rng_from_entropy_with;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{phase1, prepare, setup, CeremonyCurve, ContributionParams};
use snarkrs_cuda::bls12_381::BlsCudaCeremony;
use snarkrs_cuda::inject;
use snarkrs_field::bls12_381::{g1, g2, Bls12_381, Fr};
use snarkrs_field::{AffineRepr, CurveGroup, PrimeGroup, Zero};
use snarkrs_msm::bls12_381::accel::cpu_mul_sums;
use snarkrs_msm::bls12_381::{BlsAccelGroup, BlsGroupFft, BlsMsmBackend};
use snarkrs_msm::KeyScale;

type C = Bls12_381;

fn cuda() -> Option<BlsCudaCeremony> {
    match BlsCudaCeremony::new() {
        Ok(c) => Some(c),
        Err(e) => {
            resources::skip(format_args!("no bls-cuda ceremony engine: {e}"));
            None
        }
    }
}

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bls-cer-cuda-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn bench(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench")
        .join(rel)
}

fn assert_same_file(what: &str, a: &Path, b: &Path) {
    let (x, y) = (std::fs::read(a).unwrap(), std::fs::read(b).unwrap());
    assert_eq!(x.len(), y.len(), "{what}: lengths differ");
    if let Some(i) = x.iter().zip(&y).position(|(p, q)| p != q) {
        panic!("{what}: first difference at byte {i}");
    }
}

/// `n` points of the group: multiples of the generator, with the identity, a repeat, a
/// negation and, with `outside`, two points on the curve off the subgroup among them.
fn points<P: BlsAccelGroup>(n: usize, outside: bool, seed: u64) -> Vec<Affine<P>>
where
    P::ScalarField: From<u64>,
{
    let g = Projective::<P>::generator();
    let mut v: Vec<Projective<P>> = (0..n)
        .map(|i| g * P::ScalarField::from(seed.wrapping_mul(i as u64 + 1) | 1))
        .collect();
    if n >= 8 {
        v[n - 1] = Projective::zero();
        v[2] = v[1];
        v[5] = -v[4];
    }
    let mut a = Projective::normalize_batch(&v);
    if outside && n >= 8 {
        let t = off_subgroup::<P>();
        a[3] = t;
        a[6] = (a[6].into_group() + t).into_affine();
    }
    a
}

/// A point on `P`'s curve outside the prime-order subgroup: `x` counted up from 1 until
/// `x^3 + b` is a square and the point fails the subgroup test.
fn off_subgroup<P: BlsAccelGroup>() -> Affine<P> {
    use snarkrs_field::Field;
    let mut x = P::BaseField::ONE;
    loop {
        if let Some(p) = Affine::<P>::get_point_from_x_unchecked(x, false) {
            if !p.is_in_correct_subgroup_assuming_on_curve() {
                return p;
            }
        }
        x += P::BaseField::ONE;
    }
}

fn scalars(n: usize, seed: u64, short: bool) -> Vec<Fr> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            match i % 11 {
                0 => Fr::zero(),
                1 => Fr::from(1u64),
                2 => -Fr::from(1u64),
                _ if short => Fr::from(s as u32 as u64),
                _ => Fr::from(s) * Fr::from(s.rotate_left(17)) * Fr::from(s ^ 0xabcdef),
            }
        })
        .collect()
}

/// The group FFT on the device equals the CPU's on blocks of every size up to 2^12 in G1
/// and 2^10 in G2, inside and outside the subgroup. The device's ladder has no GLV, so
/// outside it is held to the literal transform the CPU's checked path falls back to (the
/// CPU engine's own GLV ladder is right only inside).
#[test]
fn the_group_fft_is_the_cpus() {
    let Some(gpu) = cuda() else { return };
    let cpu = BlsCeremony;
    let t = Instant::now();
    for outside in [false, true] {
        for bits in 0..=12 {
            let x = points::<g1::Config>(1 << bits, outside, 7 + bits);
            assert_eq!(
                gpu.lagrange_g1(&x).unwrap(),
                lagrange_evaluations_with(&cpu, &x).unwrap(),
                "G1 2^{bits}, outside {outside}"
            );
        }
        for bits in 0..=10 {
            let x = points::<g2::Config>(1 << bits, outside, 11 + bits);
            assert_eq!(
                gpu.lagrange_g2(&x).unwrap(),
                lagrange_evaluations_with(&cpu, &x).unwrap(),
                "G2 2^{bits}, outside {outside}"
            );
        }
    }
    eprintln!(
        "group FFT blocks agree ({:.1} s)",
        t.elapsed().as_secs_f64()
    );
}

/// The multiexp on the device equals the CPU's over sizes across one run and several, full
/// and 32-bit scalars, inside and outside the subgroup. Both engines are GLV Pippengers,
/// right only inside, so outside each is called through the checked `bls::msm`, which hands
/// a subgroup failure with full scalars to the literal multiexp, as the ceremony does.
#[test]
fn the_multiexp_is_the_cpus() {
    let Some(gpu) = cuda() else { return };
    let cpu = BlsCeremony;
    for (n, outside, short) in [
        (1, false, false),
        (300, true, false),
        (5000, false, true),
        (5000, true, false),
        (70_000, false, false),
    ] {
        let s = scalars(n, n as u64, short);
        let b1 = points::<g1::Config>(n, outside, 3);
        let (g, c) = if outside {
            (
                bls::msm("test", &gpu, &b1, &s),
                bls::msm("test", &cpu, &b1, &s),
            )
        } else {
            (gpu.msm_g1(&b1, &s), cpu.msm_g1(&b1, &s))
        };
        assert_eq!(
            g.unwrap().into_affine(),
            c.unwrap().into_affine(),
            "G1 n {n}, outside {outside}, short {short}"
        );
        let b2 = points::<g2::Config>(n.min(20_000), outside, 5);
        let s2 = &s[..b2.len()];
        let (g, c) = if outside {
            (
                bls::msm("test", &gpu, &b2, s2),
                bls::msm("test", &cpu, &b2, s2),
            )
        } else {
            (gpu.msm_g2(&b2, s2), cpu.msm_g2(&b2, s2))
        };
        assert_eq!(
            g.unwrap().into_affine(),
            c.unwrap().into_affine(),
            "G2 n {}, outside {outside}, short {short}",
            b2.len()
        );
    }
}

/// One wrong word in the transformed block is re-run to the CPU's answer; a fault on every
/// readback is a device error.
#[test]
fn a_wrong_word_in_the_fft_readback_is_retried() {
    let Some(gpu) = cuda() else { return };
    let x = points::<g1::Config>(1 << 8, false, 3);
    let want = BlsCeremony.lagrange_g1(&x).unwrap();
    inject::arm(Some(0));
    let got = gpu.lagrange_g1(&x);
    assert!(inject::fired(), "the fault was not reached");
    assert_eq!(got.unwrap(), want);
    inject::arm_with(Some((0, inject::Fault::WrongStore)), true);
    let err = gpu.lagrange_g1(&x).unwrap_err();
    inject::arm(None);
    assert!(err.to_string().contains("not one the GPU wrote"), "{err}");
    assert_eq!(gpu.lagrange_g1(&x).unwrap(), want, "after the fault");
}

/// The key scale on the device equals the CPU's in both groups, over lengths across one
/// slab and several (the identity among the points), and setup's slot sums do too, empty
/// slots, zero and one scalars included.
#[test]
fn the_key_scale_and_slot_sums_are_the_cpus() {
    let Some(gpu) = cuda() else { return };
    let cpu = BlsCeremony;
    use snarkrs_field::Field;
    let (first, inc) = (Fr::from(5u64), Fr::from(1_234_567u64).inverse().unwrap());
    let slab = snarkrs_cuda::bls12_381::ceremony::SLAB;
    for n in [1, 300, 5000, slab + 3] {
        let mut a = points::<g1::Config>(n, false, 3);
        let mut b = a.clone();
        gpu.apply_key_g1(&mut a, first, inc).unwrap();
        cpu.apply_key_g1(&mut b, first, inc).unwrap();
        assert_eq!(a, b, "G1 key scale over {n}");
        let m = n.min(20_000);
        let mut a = points::<g2::Config>(m, false, 5);
        let mut b = a.clone();
        gpu.apply_key_g2(&mut a, first, inc).unwrap();
        cpu.apply_key_g2(&mut b, first, inc).unwrap();
        assert_eq!(a, b, "G2 key scale over {m}");
    }
    for n in [1, 700, 5000] {
        let s = scalars(n, n as u64, false);
        // Slots of 0 to 9 terms, the empty ones included.
        let mut ends = Vec::new();
        let mut at = 0;
        while at < n {
            at = (at + ends.len() % 10).min(n);
            ends.push(at);
        }
        let p1 = points::<g1::Config>(n, false, 7);
        assert_eq!(
            gpu.mul_sums_g1(&p1, &s, &ends).unwrap(),
            cpu_mul_sums("mul_sums", &p1, &s, &ends).unwrap(),
            "G1 slot sums over {n}"
        );
        let p2 = points::<g2::Config>(n, false, 9);
        assert_eq!(
            gpu.mul_sums_g2(&p2, &s, &ends).unwrap(),
            cpu_mul_sums("mul_sums", &p2, &s, &ends).unwrap(),
            "G2 slot sums over {n}"
        );
    }
}

/// `powersoftau contribute` and `beacon`, then `zkey contribute` and `beacon`, with the
/// key scale on the device: the CPU's bytes, from the same entropy.
#[test]
fn contribute_and_beacon_are_the_cpus_bytes() {
    let Some(gpu) = cuda() else { return };
    let gpu = gpu.with_min_points(1);
    let dir = tmp_dir("contribute");
    let f = |n: &str| dir.join(n);
    let src = phase1_ptau(&dir);
    let params = || ContributionParams {
        name: Some("bls-cuda key".into()),
        ..Default::default()
    };
    let rng = || rng_from_entropy_with(&[11u8; 64], "bls cuda key entropy");
    for (key, tag) in [
        (C::cpu_key_scale(), "cpu"),
        (&gpu as &dyn KeyScale<C>, "gpu"),
    ] {
        let t = Instant::now();
        phase1::contribute_with_of::<C>(&src, &f(&format!("{tag}.c.ptau")), params(), rng(), key)
            .unwrap();
        let hash = [0x5au8; 32];
        phase1::contribute_source_of::<C>(
            &f(&format!("{tag}.c.ptau")),
            &f(&format!("{tag}.b.ptau")),
            Some("bls-cuda beacon"),
            KeySource::Beacon {
                hash: &hash,
                exp: 10,
            },
            key,
        )
        .unwrap();
        eprintln!(
            "ptau contribute and beacon, key scale on {tag}: {:.2} s",
            t.elapsed().as_secs_f64()
        );
    }
    assert_same_file("ptau contribute", &f("cpu.c.ptau"), &f("gpu.c.ptau"));
    assert_same_file("ptau beacon", &f("cpu.b.ptau"), &f("gpu.b.ptau"));

    let root = std::env::var_os("G16_BLS_ARTIFACTS")
        .map_or_else(|| bench("artifacts-bls12381"), PathBuf::from);
    let zkey = root.join("js_1x1_d8").join("circuit.zkey");
    if !zkey.is_file() {
        resources::skip(format_args!("no {}", zkey.display()));
        return;
    }
    for (key, tag) in [
        (C::cpu_key_scale(), "cpu"),
        (&gpu as &dyn KeyScale<C>, "gpu"),
    ] {
        contribute::contribute_source_of::<C>(
            &zkey,
            &f(&format!("{tag}.z1.zkey")),
            Some("bls-cuda"),
            KeySource::Rng(rng()),
            key,
        )
        .unwrap();
        contribute::contribute_source_of::<C>(
            &f(&format!("{tag}.z1.zkey")),
            &f(&format!("{tag}.z2.zkey")),
            Some("bls-cuda beacon"),
            KeySource::Beacon {
                hash: &[0xa5u8; 32],
                exp: 10,
            },
            key,
        )
        .unwrap();
    }
    assert_same_file("zkey contribute", &f("cpu.z1.zkey"), &f("gpu.z1.zkey"));
    assert_same_file("zkey beacon", &f("cpu.z2.zkey"), &f("gpu.z2.zkey"));
    std::fs::remove_dir_all(dir).ok();
}

/// Phase 1 at `G16_BLS_CER_POWER` (10) on the CPU, contributed once, as the input of the
/// file tests.
fn phase1_ptau(dir: &Path) -> PathBuf {
    let power = std::env::var("G16_BLS_CER_POWER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let new = dir.join("new.ptau");
    phase1::ptau_new_of::<C>(power, &new).unwrap();
    let out = dir.join("c1.ptau");
    phase1::contribute_with_of::<C>(
        &new,
        &out,
        ContributionParams {
            name: Some("bls-cuda".into()),
            ..Default::default()
        },
        rng_from_entropy_with(&[7u8; 64], "bls cuda entropy"),
        C::cpu_key_scale(),
    )
    .unwrap();
    out
}

/// `ptau prepare` and `ptau convert` on the device at the shipped crossover and with every
/// block on it: the CPU's bytes.
#[test]
fn prepare_and_convert_are_the_cpus_bytes() {
    let Some(gpu) = cuda() else { return };
    let dir = tmp_dir("prepare");
    let src = phase1_ptau(&dir);
    let f = |n: &str| dir.join(n);
    let t = Instant::now();
    prepare::prepare_phase2_options_of::<C>(
        &src,
        &f("cpu.ptau"),
        C::cpu_group_fft(),
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    let cpu_s = t.elapsed().as_secs_f64();
    // convert re-derives section 12 of a prepared ptau.
    let ptau = PtauOf::<C>::open(&f("cpu.ptau")).unwrap();
    ptau_convert(
        &ptau,
        &f("cpu.conv.ptau"),
        C::cpu_group_fft(),
        &mut Vec::new(),
    )
    .unwrap();
    let min_block = gpu.min_block();
    let all = BlsCudaCeremony::new().unwrap().with_min_block(1);
    for (fft, tag) in [(&gpu, format!("shipped {min_block}")), (&all, "1".into())] {
        let t = Instant::now();
        prepare::prepare_phase2_options_of::<C>(
            &src,
            &f("gpu.ptau"),
            fft,
            &prepare::PrepareOptions::default(),
        )
        .unwrap();
        eprintln!(
            "prepare at min_block {tag}: cuda {:.2} s, cpu {cpu_s:.2} s",
            t.elapsed().as_secs_f64()
        );
        assert_same_file(&format!("prepare, {tag}"), &f("cpu.ptau"), &f("gpu.ptau"));
        ptau_convert(&ptau, &f("gpu.conv.ptau"), fft, &mut Vec::new()).unwrap();
        assert_same_file(
            &format!("convert, {tag}"),
            &f("cpu.conv.ptau"),
            &f("gpu.conv.ptau"),
        );
    }
    std::fs::remove_dir_all(dir).ok();
}

/// `groth16 setup` with every multiexp slot on the device writes the CPU's zkey, and `zkey
/// verify` from the r1cs passes on the device, both checks.
#[test]
fn setup_and_verify_are_the_cpus() {
    let Some(gpu) = cuda() else { return };
    let gpu = gpu.with_min_points(1);
    let ptau = std::env::var_os("G16_BLS_PTAU")
        .map_or_else(|| bench("ptau/bls12381_local_18.ptau"), PathBuf::from);
    if !ptau.is_file() {
        resources::skip(format_args!("no prepared BLS ptau at {}", ptau.display()));
        return;
    }
    let root = std::env::var_os("G16_BLS_ARTIFACTS")
        .map_or_else(|| bench("artifacts-bls12381"), PathBuf::from);
    let dir = tmp_dir("setup");
    let cpu = C::cpu_msm();
    for name in ["tiny_mul", "js_1x1_d8", "js_2x2_d16"] {
        let r1cs = root.join(name).join("circuit.r1cs");
        if !r1cs.is_file() {
            resources::skip(format_args!("no {}", r1cs.display()));
            continue;
        }
        let (a, b) = (dir.join("cpu.zkey"), dir.join("gpu.zkey"));
        let t = Instant::now();
        setup::setup_options_of::<C>(
            &r1cs,
            &ptau,
            &a,
            cpu.as_ref(),
            &setup::SetupOptions::default(),
        )
        .unwrap();
        let cpu_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        setup::setup_options_of::<C>(&r1cs, &ptau, &b, &gpu, &setup::SetupOptions::default())
            .unwrap();
        eprintln!(
            "{name}: setup cuda {:.2} s, cpu {cpu_s:.2} s",
            t.elapsed().as_secs_f64()
        );
        assert_same_file(&format!("setup {name}"), &a, &b);
        // verify refuses a key with no contribution.
        let z1 = dir.join("z1.zkey");
        contribute::contribute_source_of::<C>(
            &b,
            &z1,
            Some("bls-cuda"),
            KeySource::Rng(rng_from_entropy_with(&[9u8; 64], "zkey entropy")),
            C::cpu_key_scale(),
        )
        .unwrap();
        for check in [Check::Exact, Check::Random] {
            contribute::verify_options_of::<C>(
                contribute::ZkeyVerifyFrom::R1cs {
                    r1cs: &r1cs,
                    setup_msm: &gpu,
                    trust_ptau: false,
                },
                &ptau,
                &z1,
                &gpu,
                check,
                &contribute::ZkeyVerifyOptions::default(),
            )
            .unwrap();
        }
    }
    std::fs::remove_dir_all(dir).ok();
}
