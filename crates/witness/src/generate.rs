//! A witness from either kind of generator circom writes, told apart by content.

use std::path::Path;
use std::time::Duration;

use snarkrs_field::Curve;

use crate::{native, WitnessError};

/// How [`generate`] runs a generator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenerateOptions {
    /// Run the generator when it is circom's `--c` binary. It runs as this user, outside the
    /// wasm sandbox, so without this such a file is refused, whatever its name (`--native` on
    /// the command line).
    pub allow_native: bool,
    /// Stop the wasm calculator once it has run this long (`--witness-timeout`). A native
    /// binary cannot be stopped this way and is refused with it.
    pub time_limit: Option<Duration>,
}

impl GenerateOptions {
    /// What the file at `generator` is, or why these options do not run it.
    pub fn detect(&self, generator: &Path) -> Result<native::Kind, WitnessError> {
        let kind = native::detect(generator, self.allow_native)?;
        if kind == native::Kind::Native && self.time_limit.is_some() {
            return Err(WitnessError::Unsupported(format!(
                "--witness-timeout stops the wasm witness calculator, and {} is a native \
                 binary, which it cannot stop. Drop the flag to run it without a limit",
                generator.display()
            )));
        }
        Ok(kind)
    }
}

/// The witness on curve `C` of the input JSON at `input`, in memory, from circom's
/// `circuit.wasm` or its native binary at `generator`. The caller zeroes it, as
/// [`snarkrs_formats::wtns::Witness`] does when it drops.
///
/// A circuit of many inputs compiles its wasm once with `WitnessCalculator` instead.
pub fn generate<C: Curve>(
    generator: &Path,
    input: &Path,
    options: &GenerateOptions,
) -> Result<Vec<C::ScalarField>, WitnessError> {
    // snarkjs reads the input before it opens the wasm, so a missing input is reported
    // first.
    let text = crate::read_file(input)?;
    match options.detect(generator)? {
        native::Kind::Wasm => wasm(generator, &text, options.time_limit),
        native::Kind::Native => native::calculate::<C>(generator, input, None),
    }
}

#[cfg(feature = "wasm")]
fn wasm<F: snarkrs_field::PrimeField>(
    generator: &Path,
    input: &[u8],
    limit: Option<Duration>,
) -> Result<Vec<F>, WitnessError> {
    let calc = crate::WitnessCalculator::from_file_with_time_limit(generator, limit)?;
    calc.calculate(&crate::Input::from_json_str(&String::from_utf8_lossy(
        input,
    ))?)
}

#[cfg(not(feature = "wasm"))]
fn wasm<F>(generator: &Path, _: &[u8], _: Option<Duration>) -> Result<Vec<F>, WitnessError> {
    Err(without_wasm(generator))
}

/// The refusal of a wasm generator in a build without the calculator.
pub fn without_wasm(generator: &Path) -> WitnessError {
    WitnessError::Unsupported(format!(
        "{} is a wasm witness calculator, and this snarkrs was built without the \
         `witness-wasm` feature. Pass the native binary circom --c builds, or rebuild with \
         `cargo build --release --features witness-wasm`.",
        generator.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::Bn254;

    fn multiplier(file: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/fixtures/multiplier")
            .join(file)
    }

    #[test]
    fn the_wasm_gives_the_fixtures_witness_or_says_it_is_not_built() {
        let (wasm, input) = (multiplier("circuit.wasm"), multiplier("input.json"));
        let got = generate::<Bn254>(&wasm, &input, &GenerateOptions::default());
        if cfg!(feature = "wasm") {
            let want = snarkrs_formats::wtns::Witness::<Bn254>::load(&multiplier("witness.wtns"));
            assert_eq!(got.unwrap()[..], want.unwrap()[..]);
        } else {
            let e = got.unwrap_err().to_string();
            assert!(e.contains("without the `witness-wasm` feature"), "{e}");
        }
    }

    /// A missing input is named ahead of a missing generator, an executable is run only when
    /// asked for, and never under a limit it cannot be held to.
    #[cfg(unix)]
    #[test]
    fn a_generator_is_refused_before_it_runs() {
        use std::os::unix::fs::PermissionsExt;
        let bin = std::env::temp_dir().join(format!("snarkrs-generate-{}", std::process::id()));
        std::fs::write(&bin, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&bin, PermissionsExt::from_mode(0o700)).unwrap();
        let input = multiplier("input.json");
        let error = |input: &Path, options: &GenerateOptions| {
            generate::<Bn254>(&bin, input, options)
                .unwrap_err()
                .to_string()
        };
        let native = GenerateOptions {
            allow_native: true,
            time_limit: None,
        };
        let limited = GenerateOptions {
            time_limit: Some(Duration::from_secs(1)),
            ..native
        };
        assert!(error(&input, &GenerateOptions::default()).contains("--native"));
        assert!(error(&input, &limited).contains("--witness-timeout"));
        assert!(error(&input, &native).contains(".dat is missing"));
        assert!(error(Path::new("missing.json"), &native).contains("missing.json"));
        std::fs::remove_file(bin).unwrap();
    }
}
