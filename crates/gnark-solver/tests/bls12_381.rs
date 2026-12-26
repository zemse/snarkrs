//! The solver on a BLS12-381 R1CS: the toy circuit of `test-support/gnark/toy-bls12-381`,
//! solved from its inputs, must give the bytes gnark's own `Solve` wrote into `witness.bin`
//! (W, A.w and B.w, in the dump layout `write_dump` writes). Each field's reader refuses the
//! other field's file.

use snarkrs_field::bls12_381::Fr;
use snarkrs_gnark_solver::{r1cs_curve, GnarkR1cs, ReadError, SolveError, Solver, SolverField};
use std::path::PathBuf;

fn toy(curve: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-support/gnark")
        .join(curve)
        .join(name)
}

/// W from a witness dump: the marker, a u64 count, then four Montgomery limbs each.
fn wires(dump: &[u8]) -> Vec<Fr> {
    let n = u64::from_le_bytes(dump[8..16].try_into().unwrap()) as usize;
    dump[16..16 + 32 * n]
        .chunks(32)
        .map(|b| {
            let limbs = std::array::from_fn(|i| {
                u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap())
            });
            Fr::from_montgomery(ark_ff::BigInt::new(limbs))
        })
        .collect()
}

#[test]
fn solves_the_bls_toy_as_gnark() {
    let r1cs = GnarkR1cs::<Fr>::read(&toy("toy-bls12-381", "circuit.r1cs")).unwrap();
    assert_eq!(r1cs.gnark_version(), (0, 14, 0));
    assert_eq!((r1cs.nb_public(), r1cs.nb_secret()), (5, 1000));
    assert_eq!((r1cs.nb_constraints(), r1cs.nb_wires()), (2071, 3072));
    let want = std::fs::read(toy("toy-bls12-381", "witness.bin")).unwrap();
    let w = wires(&want);
    let (public, secret) = (&w[1..5], &w[5..1005]);
    let solution = Solver::<Fr>::new().solve(&r1cs, public, secret).unwrap();
    let mut got = Vec::new();
    solution.write_dump(&mut got).unwrap();
    assert!(got == want, "the solution differs from gnark's");

    // A wrong public input is refused as gnark refuses it, with gnark's message.
    let mut bad = public.to_vec();
    bad[1] += Fr::from(1u64);
    let e = Solver::<Fr>::new()
        .solve(&r1cs, &bad, secret)
        .err()
        .unwrap();
    assert!(matches!(e, SolveError::Unsatisfied { .. }), "{e}");
}

#[test]
fn each_field_refuses_the_others_file() {
    let e = GnarkR1cs::<snarkrs_field::Fr>::read(&toy("toy-bls12-381", "circuit.r1cs"))
        .err()
        .unwrap();
    assert!(
        matches!(e, ReadError::Malformed { .. }) && e.to_string().contains("not BN254's"),
        "{e}"
    );
    let e = GnarkR1cs::<Fr>::read(&toy("toy", "circuit.r1cs"))
        .err()
        .unwrap();
    assert!(e.to_string().contains("BLS12-381"), "{e}");
}

#[test]
fn a_file_names_its_curve() {
    use snarkrs_field::CurveId;
    for (dir, curve) in [
        ("toy", CurveId::Bn254),
        ("toy-bls12-381", CurveId::Bls12_381),
    ] {
        let mut bytes = std::fs::read(toy(dir, "circuit.r1cs")).unwrap();
        assert_eq!(r1cs_curve(&bytes).unwrap(), curve);
        assert!(r1cs_curve(&bytes[..100]).is_err());
        bytes[16] = 13;
        let e = r1cs_curve(&bytes).err().unwrap();
        assert!(matches!(e, ReadError::UnsupportedVersion(_)), "{e}");
    }
}
