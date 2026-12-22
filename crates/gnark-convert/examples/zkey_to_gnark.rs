//! A zkey to gnark's `WriteDump` proving key and `WriteTo` verifying key, and optionally a
//! `.wtns` to the witness dump (W, A.w and B.w) snarkrs' gnark path proves from.
//!
//! ```text
//! cargo run --release -p snarkrs-gnark-convert --example zkey_to_gnark -- \
//!     <circuit.zkey> <out dir> [<circuit.wtns>]
//! ```
//!
//! The curve is the zkey's, BN254 or BLS12-381, read from its header as snarkjs reads it.
//! Writes `<out dir>/pk.dump`, `<out dir>/vk.bin` and, with a `.wtns`, `<out dir>/witness.bin`,
//! which `cargo run --release -p snarkrs-gnark --example prove -- [--curve bls12381]
//! <out dir>/pk.dump <out dir>/vk.bin <out dir>/witness.bin <proof dir>` proves. gnark's own
//! prover needs a gnark R1CS of the circuit as well, which this does not write.

use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::probe::zkey_curve;
use snarkrs_formats::wtns::WitnessOf;
use snarkrs_formats::ProvingKeyOf;
use snarkrs_gnark_convert::proof::gnark_vk;
use snarkrs_gnark_convert::to_gnark::{gnark_keys_of, write_dump_of};
use snarkrs_gnark_convert::{gnark_rows, ConvertCurve};
use snarkrs_gnark_solver::SolutionOf;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let (zkey, out, wtns) = match &args[..] {
        [zkey, out] => (zkey, out, None),
        [zkey, out, wtns] => (zkey, out, Some(wtns.as_path())),
        _ => return Err("usage: zkey_to_gnark <circuit.zkey> <out dir> [<circuit.wtns>]".into()),
    };
    match zkey_curve(zkey)? {
        CurveId::Bn254 => run::<Bn254>(zkey, out, wtns),
        CurveId::Bls12_381 => run::<Bls12_381>(zkey, out, wtns),
    }
}

fn run<C: ConvertCurve>(
    zkey_path: &Path,
    out: &Path,
    wtns: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let t = Instant::now();
    let zkey = ProvingKeyOf::<C>::load(zkey_path)?;
    println!(
        "{} zkey loaded in {:.2} s: {} wires, domain {}",
        C::ID.display_name(),
        secs(t),
        zkey.n_vars,
        zkey.domain_size
    );
    std::fs::create_dir_all(out)?;

    if let Some(wtns) = wtns {
        let w = WitnessOf::<C>::load(wtns)?.to_vec();
        // In gnark's row order, which on BLS12-381 is not the zkey's.
        let [a, b] = gnark_rows(&zkey, &w)?;
        let solution = SolutionOf { w, a, b };
        solution.write_dump(BufWriter::new(std::fs::File::create(
            out.join("witness.bin"),
        )?))?;
    }

    let t = Instant::now();
    let (pk, vk) = gnark_keys_of(&zkey, C::cpu_group_fft())?;
    drop(zkey);
    println!("converted in {:.2} s", secs(t));
    let t = Instant::now();
    write_dump_of(
        &pk,
        BufWriter::new(std::fs::File::create(out.join("pk.dump"))?),
    )?;
    std::fs::write(out.join("vk.bin"), gnark_vk(&vk, true))?;
    println!("wrote {} in {:.2} s", out.display(), secs(t));
    Ok(())
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}
