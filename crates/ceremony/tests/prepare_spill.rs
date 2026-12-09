//! `prepare phase2` through the scratch file ([`snarkrs_ceremony::spill`]) against the
//! in-RAM path and snarkjs.
//!
//! The spill path only runs where a block does not fit the RAM limit, which at the powers a
//! test can afford means forcing the limit down to KiB, so blocks from 2^6 up go through
//! the four-step transform, at slab shapes from one column a slab to many. BN254's outputs are held to the digests `tests/prepare.rs` pins against snarkjs;
//! BLS12-381's to the in-RAM path's bytes, which `tests/bls12_381.rs` holds to snarkjs.
//!
//! The two-coset split only a power-28 file reaches is checked in `src/prepare.rs`.

mod common;

use common::beacon_bytes;

use std::path::{Path, PathBuf};

use sha2::{Digest as _, Sha256};
use snarkrs_ceremony::prepare::prepare_phase2_with;
use snarkrs_ceremony::spill::{RamPolicy, Spill};
use snarkrs_ceremony::{phase1, CeremonyCurve, CpuGroupFft, CpuKeyScale};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-spill-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn digest_of(path: &Path) -> String {
    Sha256::digest(std::fs::read(path).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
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

/// The pinned chain of `tests/prepare.rs`: `ptau new` then its beacon, prepared through
/// the scratch file at limits from 16 KiB (every block from 2^6 spills, the top one a
/// column a slab) to 1 MiB (power 8 fits, power 10's top block spills), each to snarkjs'
/// digest.
#[test]
fn bn254_spilled_prepare_is_snarkjs_byte_for_byte() {
    const CASES: [(u32, &str); 2] = [
        (
            8,
            "37f6a4d59570d9a8de687f1f1aa2ec90dfce589df1a366a2e4dde57970a5c301",
        ),
        (
            10,
            "6593600af97edaeb4b676fc16d9deb89329d13fb30091e47adeb08fb68050cd3",
        ),
    ];
    let dir = tmp_dir("bn254");
    for (power, want) in CASES {
        let fresh = dir.join(format!("new_{power}.ptau"));
        let input = dir.join(format!("in_{power}.ptau"));
        phase1::ptau_new(power, &fresh).unwrap();
        phase1::beacon(
            &fresh,
            &input,
            Some("final beacon"),
            &beacon_bytes(),
            12,
            &CpuKeyScale,
        )
        .unwrap();
        for kib in [16u64, 64, 256, 1024] {
            let out = dir.join(format!("prepared_{power}_{kib}.ptau"));
            prepare_phase2_with::<Bn254>(&input, &out, &CpuGroupFft, &limit(kib << 10)).unwrap();
            assert_eq!(digest_of(&out), want, "power {power}, limit {kib} KiB");
        }
    }
    assert_no_scratch(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A contributed BLS12-381 file prepared in RAM and through the scratch file at several
/// limits; the bytes must not move.
#[test]
fn bls12_381_spilled_prepare_is_the_in_ram_bytes() {
    type C = Bls12_381;
    let dir = tmp_dir("bls");
    for power in [6u32, 9] {
        let fresh = dir.join(format!("new_{power}.ptau"));
        let input = dir.join(format!("in_{power}.ptau"));
        phase1::ptau_new_of::<C>(power, &fresh).unwrap();
        phase1::beacon_of::<C>(
            &fresh,
            &input,
            Some("final beacon"),
            &beacon_bytes(),
            10,
            C::cpu_key_scale(),
        )
        .unwrap();
        let ram = dir.join(format!("ram_{power}.ptau"));
        prepare_phase2_with::<C>(&input, &ram, C::cpu_group_fft(), &Spill::off()).unwrap();
        let want = digest_of(&ram);
        for kib in [16u64, 32, 256] {
            let out = dir.join(format!("spilled_{power}_{kib}.ptau"));
            prepare_phase2_with::<C>(&input, &out, C::cpu_group_fft(), &limit(kib << 10)).unwrap();
            assert_eq!(digest_of(&out), want, "power {power}, limit {kib} KiB");
        }
    }
    assert_no_scratch(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A limit no split fits is refused with an error, and leaves neither the output nor a
/// scratch file.
#[test]
fn a_limit_too_small_to_split_is_an_error() {
    let dir = tmp_dir("tiny");
    let fresh = dir.join("new.ptau");
    let input = dir.join("in.ptau");
    phase1::ptau_new(8, &fresh).unwrap();
    phase1::beacon(&fresh, &input, None, &beacon_bytes(), 10, &CpuKeyScale).unwrap();
    let out = dir.join("out.ptau");
    let err = prepare_phase2_with::<Bn254>(&input, &out, &CpuGroupFft, &limit(64)).unwrap_err();
    assert!(err.to_string().contains("cannot be split"), "{err}");
    assert!(!out.exists());
    assert_no_scratch(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}
