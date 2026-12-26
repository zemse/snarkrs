//! The library snippets from README.md, kept compilable.
//!
//! A README example that does not build is worse than no example: it is read as a promise
//! about the API. This is an example rather than a doctest because it needs the `metal`
//! feature, and it exists so `cargo build --examples --features metal` fails the moment a
//! snippet and the real API disagree. The witness snippet also needs `witness-wasm`. Off macOS
//! `metal` is empty, so there it compiles to nothing.
#[cfg(target_os = "macos")]
use snarkrs_lib::{prove, verify, Backend, Bn254, ProvingKey, StageTimings, Witness};

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Parse once. On a GPU backend `prepare` is also where the key is uploaded, so hold the
    // prepared circuit and prove against it repeatedly: that is exactly the difference
    // between the warm and the cold columns in the README.
    let pk = ProvingKey::load("circuit.zkey".as_ref())?;
    let n_public = pk.n_public;
    let circuit = snarkrs_lib::metal::MetalBackend::new()?.prepare(pk)?;

    let w = Witness::<Bn254>::load("circuit.wtns".as_ref())?;
    let mut t = StageTimings::default();
    let proof = prove(
        circuit.as_ref(),
        &w,
        &mut snarkrs_lib::rand::thread_rng(),
        &mut t,
    )?;

    // The public signals are the witness prefix, which is what snarkjs publishes.
    let public = &w[1..=n_public];
    verify(&circuit.key().vk, public, &proof)?;
    snarkrs_lib::write_proof("proof.json".as_ref(), &proof)?;
    snarkrs_lib::write_public("public.json".as_ref(), public)?;

    from_files()?;
    #[cfg(feature = "witness-wasm")]
    witness_from_memory()?;
    Ok(())
}

/// "A proof from files", the README's own lines.
#[cfg(target_os = "macos")]
fn from_files() -> Result<(), Box<dyn std::error::Error>> {
    use snarkrs_lib::{formats::probe, on_curve, prove_files, BackendChoice, ProveOptions};

    let zkey = std::path::Path::new("circuit.zkey");
    let options = ProveOptions {
        backend: BackendChoice::Auto,
        ..ProveOptions::default()
    };
    on_curve!(probe::zkey_curve(zkey)?, C => {
        let proved = prove_files::<C>(zkey, "circuit.wtns".as_ref(), &options)?;
        snarkrs_lib::write_proof("proof.json".as_ref(), &proved.proof)?;
        snarkrs_lib::write_public("public.json".as_ref(), &proved.public)?;
    });
    Ok(())
}

/// "witness from memory": the witness goes from the calculator to the prover as `Vec<Fr>`,
/// with no `.wtns` in between.
#[cfg(all(target_os = "macos", feature = "witness-wasm"))]
fn witness_from_memory() -> Result<(), Box<dyn std::error::Error>> {
    use snarkrs_lib::witness::{Input, WitnessCalculator};

    let pk = ProvingKey::load("circuit.zkey".as_ref())?;
    let circuit = snarkrs_lib::metal::MetalBackend::new()?.prepare(pk)?;

    // Compile the wasm once, then one witness per input.
    let calc = WitnessCalculator::from_file("circuit_js/circuit.wasm".as_ref())?;
    let w = calc.calculate(&Input::from_json_str(r#"{"a": "3", "b": "11"}"#)?)?;

    let mut t = StageTimings::default();
    let _proof = prove(
        circuit.as_ref(),
        &w,
        &mut snarkrs_lib::rand::thread_rng(),
        &mut t,
    )?;
    Ok(())
}
