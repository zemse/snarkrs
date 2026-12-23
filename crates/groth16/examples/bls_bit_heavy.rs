//! A synthetic bit-heavy BLS12-381 circuit, for the constant-work overhead and the zero and
//! one fast paths it removes: `count` private values of `bits` bits, each split into its
//! bits, so all but `count + 2` of the witness entries are zero or one, as in a hash
//! circuit. No circom: the example writes `circuit.r1cs` and `circuit.wtns` itself.
//!
//! Wire 0 is one, wire 1 the public output (the first value), then each value followed by
//! its bits, least significant first. Per value, `bits` constraints `b * (b - 1) = 0` and
//! one `sum 2^j b_j = x`; one more makes the output the first value. So the constraints are
//! `count * (bits + 1) + 1`, the domain the next power of two above that plus two.
//!
//! `cargo run --release -p snarkrs-groth16 --example bls_bit_heavy -- <dir> [count] [bits]`
//! (default 1000 values of 254 bits, 255,001 constraints, domain 2^18), then the key from
//! any BLS12-381 ptau at least that large, e.g.
//!
//! ```text
//! snarkrs groth16 setup <dir>/circuit.r1cs bench/ptau/bls12381_local_18.ptau <dir>/k0.zkey
//! snarkrs zkey contribute <dir>/k0.zkey <dir>/circuit.zkey --name=bench -e=not-secret
//! snarkrs zkey export verificationkey <dir>/circuit.zkey <dir>/vkey.json
//! ```
//!
//! Benchmark data only: the values come from a fixed seed.

use ark_ff::{BigInteger, PrimeField};
use snarkrs_field::bls12_381::Fr;
use std::path::Path;

/// `(wire, coefficient)` terms of one linear combination.
type Lc = Vec<(u32, Fr)>;

fn push_lc(out: &mut Vec<u8>, lc: &Lc) {
    out.extend_from_slice(&(lc.len() as u32).to_le_bytes());
    for (w, c) in lc {
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&c.into_bigint().to_bytes_le());
    }
}

fn section(out: &mut Vec<u8>, kind: u32, body: &[u8]) {
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(body);
}

/// iden3's r1cs v1: header, constraints, and the identity wire-to-label map.
fn r1cs(n_wires: u32, constraints: &[[Lc; 3]]) -> Vec<u8> {
    let mut head = Vec::new();
    head.extend_from_slice(&32u32.to_le_bytes());
    head.extend_from_slice(&Fr::MODULUS.to_bytes_le());
    head.extend_from_slice(&n_wires.to_le_bytes());
    // one public output; no public or private inputs counted, the values are intermediates
    head.extend_from_slice(&1u32.to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    head.extend_from_slice(&(n_wires as u64).to_le_bytes());
    head.extend_from_slice(&(constraints.len() as u32).to_le_bytes());
    let mut body = Vec::new();
    for c in constraints {
        for lc in c {
            push_lc(&mut body, lc);
        }
    }
    let labels: Vec<u8> = (0..n_wires as u64).flat_map(u64::to_le_bytes).collect();
    let mut out = b"r1cs".to_vec();
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    section(&mut out, 1, &head);
    section(&mut out, 2, &body);
    section(&mut out, 3, &labels);
    out
}

/// iden3's wtns v2.
fn wtns(w: &[Fr]) -> Vec<u8> {
    let mut head = 32u32.to_le_bytes().to_vec();
    head.extend_from_slice(&Fr::MODULUS.to_bytes_le());
    head.extend_from_slice(&(w.len() as u32).to_le_bytes());
    let body: Vec<u8> = w
        .iter()
        .flat_map(|x| x.into_bigint().to_bytes_le())
        .collect();
    let mut out = b"wtns".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    section(&mut out, 1, &head);
    section(&mut out, 2, &body);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(
        args.get(1)
            .expect("usage: bls_bit_heavy <dir> [count] [bits]"),
    );
    let count: usize = args.get(2).map_or(1000, |a| a.parse().expect("count"));
    let bits: usize = args.get(3).map_or(254, |a| a.parse().expect("bits"));
    assert!(
        count > 0 && (1..=254).contains(&bits),
        "count > 0 and bits in 1..=254"
    );

    let one = Fr::from(1u64);
    let mut w = vec![one, Fr::from(0u64)];
    let mut constraints: Vec<[Lc; 3]> = Vec::with_capacity(count * (bits + 1) + 1);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..count {
        let x_wire = w.len() as u32;
        let mut le = vec![0u8; 32];
        for b in le.chunks_mut(8) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            b.copy_from_slice(&s.to_le_bytes());
        }
        let mut x = num_bigint::BigUint::from_bytes_le(&le);
        x %= num_bigint::BigUint::from(1u8) << bits;
        w.push(snarkrs_field::biguint::from_biguint::<Fr>(&x));
        let mut sum: Lc = Vec::with_capacity(bits);
        let mut pow = one;
        for j in 0..bits {
            let b = Fr::from(x.bit(j as u64) as u64);
            let wire = w.len() as u32;
            w.push(b);
            constraints.push([vec![(wire, one)], vec![(wire, one), (0, -one)], vec![]]);
            sum.push((wire, pow));
            pow += pow;
        }
        constraints.push([sum, vec![(0, one)], vec![(x_wire, one)]]);
    }
    w[1] = w[2];
    constraints.push([vec![(2, one)], vec![(0, one)], vec![(1, one)]]);

    std::fs::create_dir_all(dir).expect("creating the directory");
    std::fs::write(dir.join("circuit.r1cs"), r1cs(w.len() as u32, &constraints)).unwrap();
    std::fs::write(dir.join("circuit.wtns"), wtns(&w)).unwrap();
    let small = w
        .iter()
        .filter(|v| **v == one || **v == Fr::from(0u64))
        .count();
    println!(
        "{}: {} constraints, {} wires, {small} of them zero or one",
        dir.display(),
        constraints.len(),
        w.len()
    );
}
