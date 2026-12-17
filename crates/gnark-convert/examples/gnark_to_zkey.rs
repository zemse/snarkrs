//! A gnark key and its R1CS to a zkey, and optionally a gnark witness dump to the `.wtns`
//! that proves with it.
//!
//! ```text
//! cargo run --release -p snarkrs-gnark-convert --example gnark_to_zkey -- [--curve <name>] \
//!     <pk.dump> <vk.bin> <circuit.r1cs> <out.zkey> [<witness.bin> <out.wtns>]
//! ```
//!
//! gnark's files do not name their curve, so `--curve` does: `bn128` (the default) or
//! `bls12381`. `snarkjs groth16 prove out.zkey out.wtns proof.json public.json` then proves,
//! and the `proof` example turns its output into gnark's files for gnark's verifier. Peak
//! RSS is the caller's to measure, `/usr/bin/time -l` on macOS. An `<out.zkey>` of
//! `/dev/null` times the conversion without the disk space for its output.

mod common;

use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_gnark::{GnarkProvingKeyOf, GnarkVerifyingKeyOf, GnarkWitnessOf};
use snarkrs_gnark_convert::to_zkey::{write_zkey_of, write_zkey_unstaged_of};
use snarkrs_gnark_convert::ConvertCurve;
use snarkrs_gnark_solver::GnarkR1csOf;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let curve = common::curve_flag(&mut args)?;
    let args: Vec<PathBuf> = args.into_iter().map(PathBuf::from).collect();
    let (pk, vk, r1cs, out, wtns) = match &args[..] {
        [pk, vk, r1cs, out] => (pk, vk, r1cs, out, None),
        [pk, vk, r1cs, out, w, wtns] => (pk, vk, r1cs, out, Some((w.as_path(), wtns.as_path()))),
        _ => {
            return Err(
                "usage: gnark_to_zkey [--curve <name>] <pk.dump> <vk.bin> <circuit.r1cs> \
                        <out.zkey> [<witness.bin> <out.wtns>]"
                    .into(),
            )
        }
    };
    match curve {
        CurveId::Bn254 => run::<Bn254>(pk, vk, r1cs, out, wtns),
        CurveId::Bls12_381 => run::<Bls12_381>(pk, vk, r1cs, out, wtns),
    }
}

fn run<C: ConvertCurve>(
    pk_path: &Path,
    vk_path: &Path,
    r1cs_path: &Path,
    out: &Path,
    wtns: Option<(&Path, &Path)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let t = Instant::now();
    let vk = GnarkVerifyingKeyOf::<C>::read(vk_path)?;
    let pk = GnarkProvingKeyOf::<C>::read_dump(pk_path)?;
    println!("{} key loaded in {:.2} s", C::ID.display_name(), secs(t));
    let t = Instant::now();
    let r1cs = GnarkR1csOf::<C::ScalarField>::read(r1cs_path)?;
    println!(
        "R1CS loaded in {:.2} s: {} constraints, {} wires",
        secs(t),
        r1cs.nb_constraints(),
        r1cs.nb_wires()
    );

    let t = Instant::now();
    let fft = C::cpu_group_fft();
    let report = if out.as_os_str() == "/dev/null" {
        write_zkey_unstaged_of(&pk, &vk, &r1cs, out, fft)?
    } else {
        write_zkey_of(&pk, &vk, &r1cs, out, fft)?
    };
    println!("zkey written in {:.2} s: {report:?}", secs(t));

    if let Some((w, wtns)) = wtns {
        let t = Instant::now();
        let witness = GnarkWitnessOf::<C>::read_dump(w)?;
        snarkrs_witness::write_wtns_of(wtns, witness.w())?;
        println!("wtns written in {:.2} s", secs(t));
    }
    Ok(())
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}
