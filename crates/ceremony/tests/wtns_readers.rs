//! The three readers of a `.wtns`, each held to the inputs it accepts today, so sharing the
//! header walk between them cannot move any one of them: the prover's
//! ([`snarkrs_formats::wtns::Witness`]), strict, 32-byte values on the exact prime only;
//! `wtns export json`, any width and any prime, nothing after the header; and `wtns check`,
//! nothing after the header and the prime compared as an integer.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use snarkrs_ceremony::wtns_check::wtns_check;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;
use snarkrs_field::CurveId;

/// `n8`, the prime in `n8` bytes and the count, then `extra` zero bytes in section 1, then
/// every value widened to `n8` bytes.
fn wtns(n8: usize, prime: &[u8], extra: usize, values: &[Vec<u8>]) -> Vec<u8> {
    let mut s1 = (n8 as u32).to_le_bytes().to_vec();
    let mut p = prime.to_vec();
    p.resize(n8, 0);
    s1.extend_from_slice(&p);
    s1.extend_from_slice(&(values.len() as u32).to_le_bytes());
    s1.resize(s1.len() + extra, 0);
    let mut s2 = Vec::new();
    for v in values {
        let mut v = v.clone();
        v.resize(n8, 0);
        s2.extend_from_slice(&v);
    }
    let mut b = b"wtns".to_vec();
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&2u32.to_le_bytes());
    for (id, body) in [(1u32, s1), (2, s2)] {
        b.extend_from_slice(&id.to_le_bytes());
        b.extend_from_slice(&(body.len() as u64).to_le_bytes());
        b.extend_from_slice(&body);
    }
    b
}

/// What each reader made of one file: `Ok` with a short summary, or the error's text.
struct Seen {
    prove: Result<usize, String>,
    export: Result<usize, String>,
    check: Result<bool, String>,
}

fn read(r1cs: &Path, path: &Path) -> Seen {
    Seen {
        prove: snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(path)
            .map(|w| w.0.len())
            .map_err(|e| e.to_string()),
        export: {
            let mut out = Vec::new();
            snarkrs_formats::export_json::wtns_export_json(path, &mut out)
                .map(|()| out.len())
                .map_err(|e| e.to_string())
        },
        check: wtns_check::<Bn254, _>(r1cs, path, &mut Vec::new()).map_err(|e| e.to_string()),
    }
}

#[test]
fn each_reader_keeps_its_acceptance() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    if !resources::complete_files(
        &dir,
        &["circuit.r1cs", "circuit.wtns"],
        "each_reader_keeps_its_acceptance",
    ) {
        return;
    }
    let r1cs = dir.join("circuit.r1cs");
    let w = snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&dir.join("circuit.wtns"))
        .unwrap();
    let values: Vec<Vec<u8>> =
        w.0.iter()
            .map(|x| {
                snarkrs_field::BigInteger::to_bytes_le(&snarkrs_field::PrimeField::into_bigint(*x))
            })
            .collect();
    let n = values.len();
    let r = CurveId::Bn254.r_le();
    let tmp: PathBuf =
        std::env::temp_dir().join(format!("snarkrs-wtns-readers-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let file = |name: &str, bytes: Vec<u8>| {
        let p = tmp.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    };

    let s = read(&r1cs, &file("pristine.wtns", wtns(32, &r, 0, &values)));
    assert_eq!(s.prove, Ok(n));
    assert!(s.export.is_ok(), "{:?}", s.export);
    assert_eq!(s.check, Ok(true));

    // Four bytes after the count: the prover does not look, the other two refuse.
    let s = read(&r1cs, &file("trailing.wtns", wtns(32, &r, 4, &values)));
    assert_eq!(s.prove, Ok(n));
    assert_eq!(
        s.export.unwrap_err(),
        "malformed section 1: 4 bytes left after reading the section"
    );
    assert_eq!(
        s.check.unwrap_err(),
        "malformed section 1: 4 bytes left after the witness header"
    );

    // 48-byte values on the same prime, zero padded: the prover wants 32, the export
    // reads any width, and the check takes the prime by value and slices by 32.
    let s = read(&r1cs, &file("padded.wtns", wtns(48, &r, 0, &values)));
    assert_eq!(s.prove.unwrap_err(), "unsupported curve: expected BN254");
    assert!(s.export.is_ok(), "{:?}", s.export);
    assert!(s.check.is_ok(), "{:?}", s.check);

    // BLS12-381's prime on a BN254 circuit.
    let bls = CurveId::Bls12_381.r_le();
    let s = read(&r1cs, &file("bls.wtns", wtns(32, &bls, 0, &values)));
    assert_eq!(
        s.prove.unwrap_err(),
        "unsupported curve: expected BN254, the file is on BLS12-381"
    );
    assert!(s.export.is_ok(), "{:?}", s.export);
    assert_eq!(
        s.check.unwrap_err(),
        "Curve of the witness does not match the curve of the proving key"
    );
    assert!(snarkrs_formats::wtns::Witness::<Bls12_381>::load(&tmp.join("bls.wtns")).is_ok());

    // A count one past the values: every reader refuses section 2's length.
    let mut short = wtns(32, &r, 0, &values);
    let at = 12 + 12 + 4 + 32;
    short[at..at + 4].copy_from_slice(&(n as u32 + 1).to_le_bytes());
    let s = read(&r1cs, &file("short.wtns", short));
    assert!(
        s.prove.is_err() && s.export.is_err(),
        "{:?} {:?}",
        s.prove,
        s.export
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
