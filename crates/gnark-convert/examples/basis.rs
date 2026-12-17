//! Time the H basis change both ways on a domain of `2^k`, and check the round trip.
//!
//! ```text
//! cargo run --release -p snarkrs-gnark-convert --example basis -- [--curve <name>] <k>
//! ```
//!
//! `--curve` is `bn128` (the default) or `bls12381`, folded as snarkjs folds curve names.
//! The points are multiples of the generator, which costs the transform what any key's
//! points cost it.

mod common;

use rayon::prelude::*;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::*;
use snarkrs_gnark_convert::ConvertCurve;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let curve = common::curve_flag(&mut args)?;
    let [k] = &args[..] else {
        return Err("usage: basis [--curve <name>] <k>".into());
    };
    let k: u32 = k.parse()?;
    match curve {
        CurveId::Bn254 => run::<Bn254>(k),
        CurveId::Bls12_381 => run::<Bls12_381>(k),
    }
}

fn run<C: ConvertCurve>(k: u32) -> Result<(), Box<dyn std::error::Error>> {
    let n = 1usize << k;
    let chunk = 1 << 12;
    let g = C::G1Affine::generator();
    let h: Vec<C::G1Affine> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .flat_map_iter(|c| {
            let mut p = g * C::ScalarField::from((c * chunk + 1) as u64);
            let mut run = Vec::with_capacity(chunk);
            for _ in 0..chunk.min(n) {
                run.push(p);
                p += g;
            }
            C::G1::normalize_batch(&run)
        })
        .collect();
    let fft = C::cpu_group_fft();
    let name = C::ID.display_name();

    let t = Instant::now();
    let z = C::gnark_z_from_zkey_h(&h, fft)?;
    println!(
        "{name} 2^{k}: zkey H to gnark Z in {:.2} s",
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let back = C::zkey_h_from_gnark_z(&z, fft)?;
    println!(
        "{name} 2^{k}: gnark Z to zkey H in {:.2} s",
        t.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    if C::gnark_z_from_zkey_h(&back, fft)? != z {
        return Err("the round trip does not give gnark's Z back".into());
    }
    println!(
        "{name} 2^{k}: round trip checked in {:.2} s",
        t.elapsed().as_secs_f64()
    );
    Ok(())
}
