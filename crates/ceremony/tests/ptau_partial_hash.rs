//! A `partialHash` snarkjs wrote past 4 GiB of response: it keeps the byte count's low 32
//! bits alone, and the record's response hash is recovered from the ceremony power.
//! Large snapshots are synthetic or a real record with its count cut by hand; no 4 GiB
//! input is hashed.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use snarkrs_ceremony::ptau::{response_bytes_before_pubkey, PtauOf};
use snarkrs_ceremony::transcript::{Transcript, PARTIAL_HASH_BYTES};
use snarkrs_ceremony::CeremonyCurve;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;

fn ptau(name: &str) -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench/ptau")
        .join(name);
    if p.is_file() {
        Some(p)
    } else {
        resources::skip(format_args!("missing {}", p.display()));
        None
    }
}

/// A snapshot holding `pos` buffered bytes and `w16`, `w17` as the count's words.
fn blob(w16: u32, w17: u32, pos: u32) -> [u8; PARTIAL_HASH_BYTES] {
    let mut b = [0u8; PARTIAL_HASH_BYTES];
    for (i, x) in b[..192].iter_mut().enumerate() {
        *x = (i * 7 + 3) as u8;
    }
    b[192..196].copy_from_slice(&w16.to_le_bytes());
    b[196..200].copy_from_slice(&w17.to_le_bytes());
    b[200..204].copy_from_slice(&pos.to_le_bytes());
    b
}

fn digest(mut t: Transcript) -> [u8; 64] {
    t.update(&[5u8; 768]);
    t.finalize()
}

/// The count the formula gives is the one each shipped file stores: snarkjs' own small
/// files on both curves, and the perpetual powers of tau's records at ceremony power 28,
/// whose older writer kept all 64 bits (12 * 2^32).
#[test]
fn the_derived_count_is_the_stored_one() {
    fn check<C: CeremonyCurve>(name: &str) {
        let Some(path) = ptau(name) else { return };
        let file = PtauOf::<C>::open(&path).unwrap();
        let power = file.header().ceremony_power;
        let absorbed = response_bytes_before_pubkey::<C>(power).unwrap();
        let records = file.contributions().unwrap();
        assert!(!records.is_empty(), "{name}");
        for c in &records {
            let w = |at: usize| u64::from_le_bytes(c.partial_hash[at..at + 8].try_into().unwrap());
            assert_eq!(w(192) + w(200), absorbed, "{name}");
        }
    }
    check::<Bn254>("local_13.ptau");
    check::<Bn254>("ppot_0080_15.ptau");
    check::<Bls12_381>("bls12381_local_18.ptau");
}

/// ceremony-phase1-4 leftover: a snapshot cut to 32 bits by snarkjs at a power past 4 GiB
/// resumes to the hasher it came from, a whole count resumes as stored, and under 4 GiB
/// both snapshots resume byte for byte as `from_partial_hash` reads them.
#[test]
fn a_count_cut_to_32_bits_is_recovered_past_4_gib() {
    fn check<C: CeremonyCurve>(curve: &str) {
        for power in 1..=28 {
            let absorbed = response_bytes_before_pubkey::<C>(power).unwrap();
            for pos in [1u32, 64, 128] {
                let count = absorbed - pos as u64;
                let whole = blob(count as u32, (count >> 32) as u32, pos);
                let cut = blob(count as u32, 0, pos);
                let live = Transcript::from_partial_hash(&whole).unwrap();
                let at = format!("{curve} power {power} pos {pos}");

                let ours = Transcript::from_partial_hash_absorbed(&whole, absorbed).unwrap();
                assert_eq!(ours.partial_hash(), whole, "{at}");
                let theirs = Transcript::from_partial_hash_absorbed(&cut, absorbed).unwrap();
                assert_eq!(theirs.partial_hash(), whole, "{at}");
                assert_eq!(digest(theirs), digest(live.clone()), "{at}");

                let plain = Transcript::from_partial_hash(&cut).unwrap();
                if count >> 32 == 0 {
                    assert_eq!(whole, cut, "{at}");
                    assert_eq!(digest(plain), digest(live), "{at}");
                } else {
                    assert_ne!(digest(plain), digest(live), "{at}");
                }
            }
        }
    }
    check::<Bn254>("BN254");
    check::<Bls12_381>("BLS12-381");
}

/// A low word that is not the derived count's, or a count that is not the ceremony's,
/// resumes as stored: only a snapshot the derived count explains is changed.
#[test]
fn a_count_the_power_does_not_explain_resumes_as_stored() {
    let absorbed = response_bytes_before_pubkey::<Bn254>(28).unwrap();
    let count = absorbed - 128;
    for b in [
        blob(count as u32 ^ 1, 0, 128),
        blob(count as u32, 0, 64),
        blob(count as u32, 3, 128),
    ] {
        let t = Transcript::from_partial_hash_absorbed(&b, absorbed).unwrap();
        assert_eq!(t.partial_hash(), b);
    }
    // A power-13 count read against power 28 is under 4 GiB itself, so it stands.
    let small = response_bytes_before_pubkey::<Bn254>(13).unwrap() - 96;
    let b = blob(small as u32, 0, 96);
    let t = Transcript::from_partial_hash_absorbed(&b, absorbed).unwrap();
    assert_eq!(t.partial_hash(), b);
}

/// A real record at ceremony power 28 (12 * 2^32 bytes before the snapshot): its response
/// hash is unchanged, and with word 17 cleared, as snarkjs 0.7.6 would have written it,
/// `response_hash` resumes 2^32 * 12 short while `response_hash_at(28)` recovers it. A
/// small file's records hash the same either way.
#[test]
fn a_record_cut_to_32_bits_hashes_whole() {
    if let Some(path) = ptau("ppot_0080_15.ptau") {
        let file = PtauOf::<Bn254>::open(&path).unwrap();
        let power = file.header().ceremony_power;
        assert_eq!(power, 28);
        let mut record = file.contributions().unwrap().swap_remove(0);
        let whole = record.response_hash().unwrap();
        assert_eq!(record.response_hash_at(power).unwrap(), whole);
        record.partial_hash[196..200].fill(0);
        assert_ne!(record.response_hash().unwrap(), whole);
        assert_eq!(record.response_hash_at(power).unwrap(), whole);
    }
    if let Some(path) = ptau("local_13.ptau") {
        let file = PtauOf::<Bn254>::open(&path).unwrap();
        let power = file.header().ceremony_power;
        for c in file.contributions().unwrap() {
            assert_eq!(
                c.response_hash_at(power).unwrap(),
                c.response_hash().unwrap()
            );
        }
    }
}
