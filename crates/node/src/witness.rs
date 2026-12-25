//! snarkjs' `wtns`, and the witness of `groth16.fullProve`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use napi::bindgen_prelude::{Buffer, Either, Object, Uint8Array};
use napi::Env;
use napi_derive::napi;
use snarkrs_cli::curve::CliCurve;
use snarkrs_lib::ceremony::wtns_check;
use snarkrs_lib::field::PrimeField;
use snarkrs_lib::formats::{binfile::BinFile, export_json, probe, wtns};
use snarkrs_lib::json::dec;
use snarkrs_lib::witness::{native, write_wtns, wtns_bytes, Input, WitnessCalculator};
use snarkrs_lib::{Curve, CurveId, Witness};

use crate::on_curve;
use crate::options::{or_bn254, owned, Options, Source};
use crate::report::{Callback, Report};
use crate::task::{promise, HEAVY};

/// What a witness is computed from: the circuit's inputs, as JSON text or in a file, and the
/// generator, circom's wasm or its native binary.
pub struct Generate {
    input: Signals,
    generator: Source,
}

enum Signals {
    Json(String),
    File(PathBuf),
}

impl Generate {
    /// `json` or the path `file`, whichever `index.js` was given.
    pub fn new(
        json: Option<String>,
        file: Option<String>,
        generator: Either<String, Buffer>,
    ) -> napi::Result<Self> {
        let input = match (json, file) {
            (Some(json), _) => Signals::Json(json),
            (None, Some(file)) => Signals::File(file.into()),
            (None, None) => return Err(napi::Error::from_reason("no input signals")),
        };
        Ok(Self {
            input,
            generator: generator.into(),
        })
    }

    fn signals(&self) -> Result<Input> {
        Ok(match &self.input {
            Signals::Json(text) => Input::from_json_str(text)?,
            Signals::File(path) => {
                let text = snarkrs_lib::witness::read_file(path)?;
                Input::from_json_str(&String::from_utf8_lossy(&text))?
            }
        })
    }

    /// The native binary and its input file, or `None` for a wasm module. The binary runs as
    /// this user, outside the wasm sandbox, so only `nativeWitness` lets it; and it reads its
    /// input from a file and cannot be stopped, so it takes neither an object nor a timeout.
    fn native(&self, options: &Options) -> Result<Option<(&Path, &Path)>> {
        let Source::Path(path) = &self.generator else {
            return Ok(None);
        };
        if native::detect(path, true)? == native::Kind::Wasm {
            return Ok(None);
        }
        let shown = path.display();
        if !options.native_witness.unwrap_or(false) {
            bail!(
                "{shown} is an executable file and not a wasm module: a native witness binary \
                 runs as this user, outside the wasm sandbox, so it runs only with \
                 nativeWitness: true"
            );
        }
        if options.witness_timeout.is_some() {
            bail!("{shown} is a native binary, which witnessTimeout cannot stop");
        }
        match &self.input {
            Signals::File(input) => Ok(Some((path, input))),
            Signals::Json(_) => bail!(
                "{shown} is a native binary, which reads its input from a file: pass the \
                 path of input.json"
            ),
        }
    }

    fn calculator(&self, options: &Options, report: &Report) -> Result<WitnessCalculator> {
        let limit = options.time_limit()?;
        let calculator = match &self.generator {
            Source::Path(path) => WitnessCalculator::from_file_with_time_limit(path, limit)?,
            Source::Bytes(bytes) => WitnessCalculator::new_with_time_limit(bytes, limit)?,
        };
        Ok(calculator.with_console(Arc::new(report.clone())))
    }

    /// The witness on `C`, in memory. A native binary's goes through a private temporary file,
    /// zeroed and removed here, as `snarkrs groth16 fullprove --native` does it.
    pub fn witness<C: CliCurve>(&self, options: &Options, report: &Report) -> Result<Witness<C>> {
        if let Some((binary, input)) = self.native(options)? {
            return Ok(C::native_witness(binary, input)?.into());
        }
        let input = self.signals()?;
        compute::<C>(&self.calculator(options, report)?, &input, options)
    }
}

fn compute<C: Curve>(
    calculator: &WitnessCalculator,
    input: &Input,
    options: &Options,
) -> Result<Witness<C>> {
    Ok(match options.sanity_check.unwrap_or(false) {
        true => calculator.calculate_sanity_checked::<C::ScalarField>(input)?,
        false => calculator.calculate::<C::ScalarField>(input)?,
    }
    .into())
}

/// The witness at `out`, 0600 when new, or its bytes where there is no `out`. With `sym` it
/// is snarkjs' `wtns.debug`, which reads the symbols before it runs the circuit.
#[napi]
#[allow(clippy::too_many_arguments)] // snarkjs' own argument list
pub fn wtns_calculate<'e>(
    env: &'e Env,
    input: Option<String>,
    input_file: Option<String>,
    generator: Either<String, Buffer>,
    out: Option<String>,
    sym: Option<String>,
    options: Options,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let generate = Generate::new(input, input_file, generator)?;
    let job = move |report: &Report| {
        let out = out.as_deref().map(Path::new);
        if let Some(sym) = &sym {
            snarkrs_lib::witness::read_file(Path::new(sym))?;
        }
        if let Some((binary, input)) = generate.native(&options)? {
            let Some(out) = out.filter(|_| sym.is_none()) else {
                bail!(
                    "{} is a native binary, which wtns.calculate runs with a file for its \
                     output and wtns.debug does not run",
                    binary.display()
                );
            };
            native::calculate_to_file(binary, input, out)?;
            return Ok(None);
        }
        let input = generate.signals()?;
        let calculator = generate.calculator(&options, report)?;
        // A prime that is neither curve's is the calculator's to name.
        let curve = calculator.curve()?.unwrap_or(CurveId::Bn254);
        on_curve!(curve, calculate_on(&calculator, &input, &options, out))
    };
    let bytes = |bytes: Option<Vec<u8>>| bytes.map(Uint8Array::from);
    promise(env, &HEAVY, Report::new(report)?, job, bytes)
}

fn calculate_on<C: Curve>(
    calculator: &WitnessCalculator,
    input: &Input,
    options: &Options,
    out: Option<&Path>,
) -> Result<Option<Vec<u8>>> {
    let w = compute::<C>(calculator, input, options)?;
    Ok(match out {
        Some(out) => {
            write_wtns(out, &w)?;
            None
        }
        None => Some(wtns_bytes(&w)),
    })
}

#[napi]
pub fn wtns_check<'e>(
    env: &'e Env,
    r1cs: String,
    witness: String,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let job = move |report: &Report| {
        let (r1cs, witness) = (Path::new(&r1cs), Path::new(&witness));
        let log = &mut report.clone();
        match or_bn254(probe::r1cs_curve(r1cs)) {
            CurveId::Bn254 => wtns_check::wtns_check::<snarkrs_lib::Bn254, _>(r1cs, witness, log),
            CurveId::Bls12_381 => {
                type C = snarkrs_lib::bls12_381::Bls12_381;
                wtns_check::wtns_check::<C, _>(r1cs, witness, log)
            }
        }
        .with_context(|| format!("checking {} against {}", witness.display(), r1cs.display()))
    };
    promise(env, &HEAVY, Report::new(report)?, job, |ok| ok)
}

/// The JSON's text, which `index.js` parses.
#[napi]
pub fn wtns_export_json<'e>(
    env: &'e Env,
    witness: Either<String, Buffer>,
    report: Option<Callback<'_>>,
) -> napi::Result<Object<'e>> {
    let source = Source::from(witness);
    let job = move |_: &Report| {
        let context = format!("exporting from {source}");
        match source {
            Source::Path(path) => {
                let mut json = Vec::new();
                export_json::wtns_export_json(&path, &mut json).context(context)?;
                Ok(json)
            }
            Source::Bytes(bytes) => {
                let file = BinFile::from_bytes(owned(bytes), wtns::MAGIC, wtns::VERSION)?;
                let curve = wtns::Header::read(&file)?.curve();
                let curve = curve.unwrap_or(CurveId::Bn254);
                on_curve!(curve, decimals(file)).context(context)
            }
        }
    };
    promise(env, &HEAVY, Report::new(report)?, job, Buffer::from)
}

fn decimals<C: Curve>(file: BinFile) -> Result<Vec<u8>> {
    let w = Witness::<C>::from_binfile(file)?;
    let quoted: Vec<String> = w.iter().map(|x| quote(*x)).collect();
    Ok(format!("[{}]", quoted.join(",")).into_bytes())
}

fn quote<F: PrimeField>(x: F) -> String {
    format!("\"{}\"", dec(x))
}
