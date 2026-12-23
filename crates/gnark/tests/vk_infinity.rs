//! A `G1.K` point at infinity, which gnark writes for a public input no constraint reads:
//! taken with a warning by default and refused under [`Strictness::Strict`].

use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{AffineRepr, Bn254};
use snarkrs_formats::Strictness;
use snarkrs_gnark::{GnarkCurve, GnarkVerifyingKey};
use std::path::PathBuf;

fn vk(dir: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-support/gnark")
        .join(dir)
        .join("vk.bin");
    std::fs::read(path).unwrap()
}

/// The toy key with `G1.K[1]` replaced by gnark's compressed infinity: the flag in the top
/// bits of the first byte and every other byte zero.
fn check<C: GnarkCurve>(dir: &str, g1: usize, flag: u8) {
    let b = vk(dir);
    let honest = GnarkVerifyingKey::<C>::from_bytes_with(&b, Strictness::Strict).unwrap();
    assert!(honest.k.len() > 1 && honest.k.iter().all(|p| !p.is_zero()));

    let at = 3 * g1 + 3 * 2 * g1 + 4 + g1;
    let mut b = b;
    b[at..at + g1].fill(0);
    b[at] = flag;
    let read = GnarkVerifyingKey::<C>::from_bytes(&b).unwrap();
    assert!(read.k[1].is_zero() && read.k[0] == honest.k[0], "{dir}");
    let e = GnarkVerifyingKey::<C>::from_bytes_with(&b, Strictness::Strict)
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("G1.K point 1 is the point at infinity"),
        "{dir}: {e}"
    );
}

#[test]
fn a_k_point_at_infinity_warns_unless_strict() {
    check::<Bn254>("toy", 32, 0b01 << 6);
    check::<Bls12_381>("toy-bls12-381", 48, 0b110 << 5);
}
