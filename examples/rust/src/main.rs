//! Warm proving with snarkrs-lib: load and prepare the key once, then compute a witness and
//! prove for several inputs, verifying each proof.
//!
//!   cargo run --release                   # CPU
//!   cargo run --release --features metal  # Apple GPU
//!   cargo run --release --features cuda   # NVIDIA GPU
use std::time::Instant;

use snarkrs_lib::witness::{Input, WitnessCalculator};
use snarkrs_lib::{prove, verify, Backend, Bn254, ProvingKey, StageTimings};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/multiplier");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = |f: &str| format!("{DIR}/{f}");

    // Parse the key once. On a GPU, prepare is also where it is uploaded.
    let pk = ProvingKey::<Bn254>::load(path("circuit.zkey").as_ref())?;
    let n_public = pk.n_public;
    #[cfg(feature = "metal")]
    let circuit = snarkrs_lib::metal::MetalBackend::new()?.prepare(pk)?;
    #[cfg(all(feature = "cuda", not(feature = "metal")))]
    let circuit = snarkrs_lib::cuda::CudaBackend::new()?.prepare(pk)?;
    #[cfg(not(any(feature = "metal", feature = "cuda")))]
    let circuit = snarkrs_lib::CpuBackend::<Bn254>::new().prepare(pk)?;

    // Compile the witness generator once too.
    let calc = WitnessCalculator::from_file(path("circuit.wasm").as_ref())?;

    for (a, b, c) in [(3, 5, 7), (2, 4, 6), (11, 13, 17)] {
        let input = format!(r#"{{"a": "{a}", "b": "{b}", "c": "{c}"}}"#);
        let w = calc.calculate(&Input::from_json_str(&input)?)?;

        let t0 = Instant::now();
        let proof = prove(
            circuit.as_ref(),
            &w,
            &mut snarkrs_lib::rand::thread_rng(),
            &mut StageTimings::default(),
        )?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;

        let public = &w[1..=n_public];
        verify(&circuit.key().vk, public, &proof)?;
        println!("a={a} b={b} c={c}: proved in {ms:.1} ms, verified");
    }

    // Proof and public signals in snarkjs' JSON, for snarkjs groth16 verify.
    let w = calc.calculate(&Input::from_json_str(r#"{"a": "3", "b": "5", "c": "7"}"#)?)?;
    let proof = prove(
        circuit.as_ref(),
        &w,
        &mut snarkrs_lib::rand::thread_rng(),
        &mut StageTimings::default(),
    )?;
    snarkrs_lib::write_proof("proof.json".as_ref(), &proof)?;
    snarkrs_lib::write_public("public.json".as_ref(), &w[1..=n_public])?;
    println!("wrote proof.json and public.json");
    Ok(())
}
