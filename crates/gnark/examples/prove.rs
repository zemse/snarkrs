//! Prove a gnark witness dump against a gnark key on the CPU, check the proof with snarkrs'
//! verifier, and write it for gnark's.
//!
//! ```text
//! cargo run --release -p snarkrs-gnark --example prove -- [--curve <name>] \
//!     <pk.dump> <vk.bin> <witness.bin> <out dir>
//! ```
//!
//! gnark's files do not name their curve, so `--curve` does: `bn128` (the default) or
//! `bls12381`, folded as snarkjs folds curve names. Writes `<out dir>/proof.bin` (gnark
//! `Proof.WriteRawTo`) and `<out dir>/public.bin`, which `go run . [-curve bls12-381] verify
//! <vk.bin> <out dir>/public.bin <out dir>/proof.bin` in `test-support/gnark` checks with
//! gnark's `groth16.Verify`.

use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_gnark::proof::{write_proof, write_public};
use snarkrs_gnark::{GnarkCurve, GnarkProvingKeyOf, GnarkVerifyingKeyOf, GnarkWitnessOf};
use snarkrs_groth16::bls_cpu::BlsCpuBackend;
use snarkrs_groth16::cpu::CpuBackend;
use snarkrs_groth16::{Backend, StageTimings};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let curve = match args.iter().position(|a| a == "--curve") {
        Some(i) if i + 1 < args.len() => {
            let name = args.drain(i..i + 2).nth(1).expect("two arguments");
            CurveId::from_snarkjs_name(&name).ok_or(format!("curve not supported: {name}"))?
        }
        Some(_) => return Err("--curve takes a name".into()),
        None => CurveId::Bn254,
    };
    let args: Vec<PathBuf> = args.into_iter().map(PathBuf::from).collect();
    let [pk, vk, w, out] = &args[..] else {
        return Err(
            "usage: prove [--curve <name>] <pk.dump> <vk.bin> <witness.bin> <out dir>".into(),
        );
    };
    match curve {
        CurveId::Bn254 => run::<Bn254>(&CpuBackend::new(), pk, vk, w, out),
        CurveId::Bls12_381 => run::<Bls12_381>(&BlsCpuBackend::new(), pk, vk, w, out),
    }
}

fn run<C: GnarkCurve>(
    backend: &dyn Backend<C>,
    pk_path: &Path,
    vk_path: &Path,
    w_path: &Path,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let t = Instant::now();
    let vk = GnarkVerifyingKeyOf::<C>::read(vk_path)?;
    let pk = GnarkProvingKeyOf::<C>::read_dump(pk_path)?.into_proving_key(&vk)?;
    println!("{} key loaded in {:.0} ms", C::ID.display_name(), ms(t));

    let t = Instant::now();
    let circuit = backend.prepare(pk)?;
    println!("prepared in {:.0} ms", ms(t));

    let t = Instant::now();
    let witness = GnarkWitnessOf::<C>::read_dump(w_path)?;
    println!("witness loaded in {:.0} ms", ms(t));

    let mut timings = StageTimings::default();
    let t = Instant::now();
    let proof = snarkrs_gnark::prove(
        &*circuit,
        &witness,
        &mut ark_std::rand::thread_rng(),
        &mut timings,
    )?;
    println!("proved and self-verified in {:.0} ms: {timings:?}", ms(t));

    let public = witness
        .public(vk.n_public())
        .ok_or("the witness is shorter than the public inputs")?;
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("proof.bin"), write_proof(&proof))?;
    std::fs::write(out.join("public.bin"), write_public(public))?;
    println!("wrote {}", out.display());
    Ok(())
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
