//! [`prove_files`](super::prove_files) for gnark: a `WriteDump` proving key, its verifying key
//! and a solved witness.

use std::path::Path;
use std::time::Instant;

use snarkrs_field::CurveId;
use snarkrs_gnark::pk::DumpHeader;
use snarkrs_gnark::{GnarkCurve, GnarkError, GnarkProvingKey, GnarkVerifyingKey, GnarkWitness};
use snarkrs_groth16::{Backend, PreparedCircuit, ProveError, StageTimings};

use super::{PipelineError, Proved};
use crate::backend::{BackendError, BackendKind, ProveCurve};
use crate::fallback::{with_fallback, Cause, Fallback, FallbackError};
use crate::{Event, Report};

/// How [`prove_gnark_files`] proves; each field is [`ProveOptions`](super::ProveOptions)'s of
/// its name. There is no `auto`, whose rules and measurements are of zkeys.
#[derive(Clone, Copy)]
pub struct GnarkProveOptions<'a> {
    pub backend: BackendKind,
    pub constant_work: bool,
    pub self_verify: bool,
    pub fallback: bool,
    pub report: Report<'a>,
}

impl Default for GnarkProveOptions<'_> {
    fn default() -> Self {
        GnarkProveOptions {
            backend: BackendKind::Cpu,
            constant_work: false,
            self_verify: true,
            fallback: true,
            report: &|_| {},
        }
    }
}

/// `kind` where it proves a gnark key on `C`, refused before anything is opened or read.
fn backend<C: ProveCurve>(
    kind: BackendKind,
    constant_work: bool,
) -> Result<Box<dyn Backend<C>>, BackendError> {
    let from_rows = match kind {
        BackendKind::Cpu | BackendKind::Cuda => true,
        BackendKind::Metal | BackendKind::Wgpu => C::ID == CurveId::Bls12_381,
    };
    match from_rows {
        true => C::backend(kind, constant_work),
        false => Err(BackendError::NoGnark { kind, curve: C::ID }),
    }
}

/// A proof under the gnark key `pk` (`ProvingKey.WriteDump`) with verifying key `vk`
/// (`WriteTo` or `WriteRawTo`) of the solved witness at `solution`: W, A.w and B.w as
/// [`GnarkWitness::read_dump`] reads them and `snarkrs_gnark_solver`'s `Solution::write_dump`
/// writes them. [`snarkrs_gnark::proof::write_proof`] writes the proof for gnark.
///
/// Every backend proves one on BLS12-381, and the CPU and CUDA on BN254; another is
/// [`BackendError::NoGnark`].
pub fn prove_gnark_files<C: ProveCurve + GnarkCurve>(
    pk: &Path,
    vk: &Path,
    solution: &Path,
    options: &GnarkProveOptions,
) -> Result<Proved<C>, PipelineError> {
    let GnarkProveOptions {
        constant_work,
        self_verify,
        fallback,
        report,
        ..
    } = *options;
    let prover = backend::<C>(options.backend, constant_work)?;
    let at = |path: &Path| {
        let path = path.to_path_buf();
        move |error| PipelineError::Gnark { path, error }
    };
    let key = GnarkVerifyingKey::<C>::read(vk).map_err(at(vk))?;
    // The header alone, so a witness of another circuit costs no key load.
    let n_wires = DumpHeader::read::<C>(pk).map_err(at(pk))?.n_wires;
    let witness = GnarkWitness::<C>::read_dump(solution).map_err(at(solution))?;
    if witness.w().len() != n_wires {
        return Err(at(solution)(GnarkError::Mismatch {
            part: "witness",
            reason: format!("{} wires, the proving key has {n_wires}", witness.w().len()),
        }));
    }
    let read = || {
        GnarkProvingKey::<C>::read_dump(pk)
            .and_then(|dump| dump.into_proving_key(&key))
            .map_err(at(pk))
    };
    let cpu = || {
        let cpu = C::backend(BackendKind::Cpu, constant_work)?;
        cpu.prepare(read()?).map_err(PipelineError::Prepare)
    };
    let circuit = match prover.prepare(read()?) {
        Err(e @ ProveError::DeviceMemory { .. }) if fallback => {
            report(Event::Fallback(Fallback::Refused {
                backend: prover.name(),
                cause: Cause::DeviceMemory(e.to_string()),
            }));
            cpu()?
        }
        prepared => prepared.map_err(PipelineError::Prepare)?,
    };

    // The blinders are the OS CSPRNG's, as in `prove_files`.
    let mut rng = crate::rand::thread_rng();
    let mut timings = StageTimings::default();
    let mut fell_back = false;
    let started = Instant::now();
    let mut prove = |circuit: &dyn PreparedCircuit<C>, timings: &mut StageTimings| match self_verify
    {
        true => snarkrs_gnark::prove(circuit, &witness, &mut rng, timings),
        false => snarkrs_gnark::prove_unchecked(circuit, &witness, &mut rng, timings),
    };
    let proof = if self_verify && fallback {
        let mut steps = |step| {
            fell_back |= matches!(step, Fallback::Cpu { .. } | Fallback::Refused { .. });
            report(Event::Fallback(step));
        };
        with_fallback(circuit.as_ref(), prove, &mut timings, cpu, &mut steps).map_err(
            |e| match e {
                FallbackError::Prove(e) => PipelineError::Prove(e),
                e => PipelineError::Fallback(Box::new(e)),
            },
        )?
    } else {
        prove(circuit.as_ref(), &mut timings).map_err(PipelineError::Prove)?
    };
    let elapsed = started.elapsed();
    let public = witness.public(circuit.n_public());
    let prepared_on = circuit.backend_name();
    Ok(Proved {
        proof,
        public: public.expect("the witness has the key's wires").to_vec(),
        backend: if fell_back { "cpu" } else { prepared_on },
        fell_back_from: fell_back.then_some(prepared_on),
        domain_size: circuit.domain_size(),
        timings,
        elapsed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::{bls12_381::Bls12_381, Bn254};
    use snarkrs_groth16::verify::verify;
    use std::path::PathBuf;

    fn toy(curve: CurveId, name: &str) -> PathBuf {
        let dir = match curve {
            CurveId::Bn254 => "toy",
            CurveId::Bls12_381 => "toy-bls12-381",
        };
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-support/gnark");
        fixtures.join(dir).join(name)
    }

    /// gnark's toy proves under its own key, and a solution of the other curve is an error
    /// that names its file.
    #[test]
    fn a_gnark_key_proves_its_own_witness() {
        fn check<C: ProveCurve + GnarkCurve>(other: CurveId) {
            let [pk, vk, w] = ["pk.dump", "vk.bin", "witness.bin"].map(|f| toy(C::ID, f));
            let key = GnarkVerifyingKey::<C>::read(&vk)
                .unwrap()
                .to_verifying_key();
            for (self_verify, constant_work) in [(true, false), (false, true)] {
                let options = GnarkProveOptions {
                    self_verify,
                    constant_work,
                    ..GnarkProveOptions::default()
                };
                let proved = prove_gnark_files::<C>(&pk, &vk, &w, &options).unwrap();
                assert_eq!((proved.domain_size, proved.public.len()), (4096, 4));
                verify(&key, &proved.public, &proved.proof).unwrap();
            }
            let w = toy(other, "witness.bin");
            let e = prove_gnark_files::<C>(&pk, &vk, &w, &GnarkProveOptions::default());
            assert!(matches!(e, Err(PipelineError::Gnark { path, .. }) if path == w));
        }
        check::<Bn254>(CurveId::Bls12_381);
        check::<Bls12_381>(CurveId::Bn254);
    }

    /// Refused by the curve before the build or the device is asked.
    #[test]
    fn bn254_on_metal_or_wgpu_is_refused() {
        for kind in [BackendKind::Metal, BackendKind::Wgpu] {
            let e = backend::<Bn254>(kind, false).err().unwrap();
            assert!(matches!(e, BackendError::NoGnark { .. }), "{e}");
            let e = backend::<Bls12_381>(kind, false).err();
            assert!(!matches!(e, Some(BackendError::NoGnark { .. })));
        }
    }
}
