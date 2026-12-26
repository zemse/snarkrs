//! `gnark`: gnark v0.14's files proved, verified, solved and carried to snarkjs' and back.
//! `export` is out of gnark's files into snarkjs', `import` the other way.

use std::fmt::Display;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::curve::CliCurve;
use crate::{json, log, publish, BackendKind};
use anyhow::{anyhow, Context, Result};
use clap::Subcommand;
use snarkrs_field::wipe::Wiped;
use snarkrs_field::{bls12_381::Bls12_381, Bn254, CurveId};
use snarkrs_formats::{probe as snarkjs, wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::verify::{verify, VerifyError};
use snarkrs_lib::gnark::pk::DumpHeader;
use snarkrs_lib::gnark::probe::{probe, FileKind, Probed};
use snarkrs_lib::gnark::proof::read_proof;
use snarkrs_lib::gnark::{witness::read_inputs, GnarkProvingKey, GnarkVerifyingKey, GnarkWitness};
use snarkrs_lib::gnark_convert::proof::{
    gnark_proof, gnark_public_witness, gnark_vk, gnark_vk_from_snarkjs, read_public_inputs,
    snarkjs_vk,
};
use snarkrs_lib::gnark_convert::to_gnark::{gnark_keys, write_dump};
use snarkrs_lib::gnark_convert::{gnark_rows, to_zkey::write_zkey, ConvertCurve};
use snarkrs_lib::gnark_solver::{r1cs_curve, sp1, GnarkR1cs, Solution, SolveError, Solver};
use snarkrs_lib::pipeline::PipelineError;
use snarkrs_lib::{on_curve, prove_gnark_files, BackendError, GnarkProveOptions};

use super::groth16::strictness;
use super::prove::print_timings;

/// Where each file comes from, at the end of `gnark --help`.
pub(crate) const FILES: &str = "\
Files, and the Go that writes each to an io.Writer f:
  pk.dump       pk.WriteDump(f), not pk.WriteTo
  vk.bin        vk.WriteTo(f) or vk.WriteRawTo(f)
  proof.bin     proof.WriteTo(f) or proof.WriteRawTo(f)
  circuit.r1cs  ccs.WriteTo(f), of a circuit compiled with r1cs.NewBuilder
  witness.bin   w.WriteTo(f), w from frontend.NewWitness
  public.bin    public.WriteTo(f), public from w.Public()
  solution.bin  every wire and each constraint's A.w and B.w. `snarkrs gnark solve` writes it
                from circuit.r1cs and witness.bin. For a circuit with hints of its own, in Go,
                with cs gnark's constraint/bn254 and unsafe gnark-crypto's utils/unsafe:
                  s, err := ccs.Solve(w)
                  sol := s.(*cs.R1CSSolution)
                  unsafe.WriteMarker(f)
                  unsafe.WriteSlice(f, sol.W)
                  unsafe.WriteSlice(f, sol.A)
                  unsafe.WriteSlice(f, sol.B)";

/// `gnark prove`'s options, [`super::groth16::ProveOpts`]' where a gnark key has them.
#[derive(clap::Args)]
pub(crate) struct GnarkProveOpts {
    /// Where to prove. cpu and cuda on either curve, metal and wgpu on BLS12-381 only.
    #[arg(long, value_parser = crate::backend_kinds(), default_value_t = BackendKind::Cpu)]
    backend: BackendKind,
    /// Write the proof uncompressed, as proof.WriteRawTo does. gnark reads either.
    #[arg(long)]
    raw: bool,
    /// Print the per-stage split of the proving time.
    #[arg(long)]
    stage_timings: bool,
    /// Verify the proof before writing it, and fail rather than emit one that does not
    /// verify. Off, a key from someone else can read the witness out of a proof that fails
    /// it.
    #[arg(long, value_name = "BOOL", default_value_t = true, action = clap::ArgAction::Set)]
    self_verify: bool,
    /// When a GPU proof fails its self-verify or the device faults, prove once more on the
    /// same backend and then on the CPU, reporting each failure. No effect with
    /// --self-verify false or --backend cpu.
    #[arg(long, value_name = "BOOL", default_value_t = true, action = clap::ArgAction::Set)]
    fallback: bool,
    /// Fix scalar-dependent MSM sizing and disable zero/one fast paths. Slower by a
    /// circuit-dependent amount; this is not a constant-time guarantee.
    #[arg(long)]
    constant_work: bool,
    /// Size of the rayon pool to prove on. Default: RAYON_NUM_THREADS, else the machine's
    /// logical cores.
    #[arg(long, value_name = "N")]
    pub(crate) threads: Option<usize>,
}

#[derive(Subcommand)]
pub(crate) enum GnarkCmd {
    /// Prove a solved witness: pk.dump + vk.bin + solution.bin -> proof.bin and public.bin.
    ///
    /// The proof is what gnark's groth16.Verify takes, and so is public.bin.
    Prove {
        /// The proving key, from pk.WriteDump.
        #[arg(default_value = "pk.dump")]
        pk: PathBuf,
        /// Its verifying key, from vk.WriteTo.
        #[arg(default_value = "vk.bin")]
        vk: PathBuf,
        /// The solved witness, from `gnark solve` or from Go (see `gnark --help`).
        #[arg(default_value = "solution.bin")]
        solution: PathBuf,
        /// Where the proof goes.
        #[arg(default_value = "proof.bin")]
        proof: PathBuf,
        /// Where the public witness goes.
        #[arg(default_value = "public.bin")]
        public: PathBuf,
        #[command(flatten)]
        opts: GnarkProveOpts,
    },
    /// Verify a gnark proof.
    Verify {
        /// The verifying key, from vk.WriteTo.
        #[arg(default_value = "vk.bin")]
        vk: PathBuf,
        /// The public witness, from w.Public() and WriteTo, or the inputs alone as 32
        /// big-endian bytes each.
        #[arg(default_value = "public.bin")]
        public: PathBuf,
        /// The proof, from proof.WriteTo.
        #[arg(default_value = "proof.bin")]
        proof: PathBuf,
        /// Refuse a key that binds a public input to nothing, which gnark writes for one no
        /// constraint reads and which is taken with a warning otherwise.
        #[arg(long)]
        strict: bool,
    },
    /// Solve a circuit for its inputs: circuit.r1cs + witness.bin -> solution.bin.
    ///
    /// Any circuit whose hints are those behind api.ToBinary, Cmp, AssertIsLessOrEqual and
    /// IsZero, or SP1's four in its wrap circuit. Another hint is an error that names it:
    /// solve such a circuit in Go (see `gnark --help`).
    Solve {
        /// The circuit, from ccs.WriteTo.
        #[arg(default_value = "circuit.r1cs")]
        r1cs: PathBuf,
        /// The inputs, public and secret, from frontend.NewWitness and WriteTo; or, for SP1's
        /// circuit, the witness JSON SP1 writes.
        #[arg(default_value = "witness.bin")]
        witness: PathBuf,
        /// Where the solved witness goes. It holds the secrets: a new file is yours alone.
        #[arg(default_value = "solution.bin")]
        out: PathBuf,
    },
    /// Say what a gnark file is, its curve and its sizes.
    Info {
        /// Any file `gnark --help` lists.
        file: PathBuf,
    },
    /// Convert gnark's files to snarkjs'.
    Export {
        #[command(subcommand)]
        cmd: ExportCmd,
    },
    /// Convert snarkjs' files to gnark's.
    Import {
        #[command(subcommand)]
        cmd: ImportCmd,
    },
}

#[derive(Subcommand)]
pub(crate) enum ExportCmd {
    /// Convert a proving key to a .zkey that `groth16 prove` and snarkjs prove with.
    ///
    /// Its witness is `gnark export wtns`'s. No ceremony made this key, so `zkey verify`
    /// refuses it: its security is that of gnark's setup.
    Zkey {
        /// The proving key, from pk.WriteDump.
        pk: PathBuf,
        /// Its verifying key, from vk.WriteTo.
        vk: PathBuf,
        /// The circuit it was set up for, from ccs.WriteTo.
        r1cs: PathBuf,
        /// Where the zkey goes.
        zkey: PathBuf,
    },
    /// Convert a solved witness to the .wtns of an exported zkey.
    Wtns {
        /// The solved witness, from `gnark solve` or from Go.
        solution: PathBuf,
        /// Where the .wtns goes. A new file is yours alone.
        wtns: PathBuf,
    },
    /// Convert a verifying key to verification_key.json.
    Vkey {
        /// The verifying key, from vk.WriteTo.
        vk: PathBuf,
        /// Where the JSON goes.
        json: PathBuf,
    },
    /// Convert a proof to proof.json, without verifying it.
    Proof {
        /// The proof, from proof.WriteTo.
        proof: PathBuf,
        /// Where the JSON goes.
        json: PathBuf,
    },
    /// Convert a public witness to public.json.
    Public {
        /// The public witness, from w.Public() and WriteTo.
        public: PathBuf,
        /// Where the JSON goes.
        json: PathBuf,
    },
}

#[derive(Subcommand)]
pub(crate) enum ImportCmd {
    /// Convert a .zkey to a proving key dump and its verifying key.
    ///
    /// `gnark prove` proves with them, given `gnark import wtns`'s witness, and gnark verifies
    /// the proofs. gnark's own prover cannot use the key: it needs the circuit as a gnark
    /// R1CS, which a zkey does not hold.
    Zkey {
        /// The proving key.
        zkey: PathBuf,
        /// Where the dump goes, for pk.ReadDump.
        pk: PathBuf,
        /// Where the verifying key goes, for vk.ReadFrom.
        vk: PathBuf,
        /// Write vk.bin uncompressed, as vk.WriteRawTo does. gnark reads either.
        #[arg(long)]
        raw: bool,
    },
    /// Convert a .wtns to the solved witness of an imported zkey.
    Wtns {
        /// The .zkey, whose matrices give A.w and B.w.
        zkey: PathBuf,
        /// The witness, from `wtns calculate`.
        wtns: PathBuf,
        /// Where the solved witness goes. A new file is yours alone.
        solution: PathBuf,
    },
    /// Convert verification_key.json to a verifying key.
    ///
    /// The JSON does not hold G1.Beta and G1.Delta, which no verifier reads, so they are
    /// written as the point at infinity. `gnark verify` and gnark take that and `gnark prove`
    /// does not; `gnark import zkey` writes them.
    Vkey {
        /// The verification key, from `zkey export verificationkey`.
        json: PathBuf,
        /// Where the verifying key goes, for vk.ReadFrom.
        vk: PathBuf,
        /// Write it uncompressed, as vk.WriteRawTo does. gnark reads either.
        #[arg(long)]
        raw: bool,
    },
    /// Convert proof.json to a gnark proof, without verifying it.
    Proof {
        /// The proof.
        json: PathBuf,
        /// Where the gnark proof goes, for proof.ReadFrom.
        proof: PathBuf,
        /// Write it uncompressed, as proof.WriteRawTo does. gnark reads either.
        #[arg(long)]
        raw: bool,
    },
    /// Convert public.json to a public witness.
    Public {
        /// The public signals.
        json: PathBuf,
        /// Where the public witness goes, for witness.ReadFrom.
        public: PathBuf,
    },
}

pub(crate) fn run(cmd: GnarkCmd) -> Result<u8> {
    match cmd {
        GnarkCmd::Prove {
            pk,
            vk,
            solution,
            proof,
            public,
            opts,
        } => on_curve!(curve_of(&pk, FileKind::ProvingKey)?, C => {
            run_prove::<C>([&pk, &vk, &solution], &proof, &public, &opts)
        })
        .map(|()| 0),
        GnarkCmd::Verify {
            vk,
            public,
            proof,
            strict,
        } => on_curve!(curve_of(&vk, FileKind::VerifyingKey)?, C => {
            run_verify::<C>(&vk, &public, &proof, strict)
        }),
        GnarkCmd::Solve { r1cs, witness, out } => run_solve(&r1cs, &witness, &out).map(|()| 0),
        GnarkCmd::Info { file } => run_info(&file).map(|()| 0),
        GnarkCmd::Export { cmd } => run_export(cmd).map(|()| 0),
        GnarkCmd::Import { cmd } => run_import(cmd).map(|()| 0),
    }
}

/// The curve of the gnark file at `path`, which must be a `want`.
fn curve_of(path: &Path, want: FileKind) -> Result<CurveId> {
    let found = probe(path).with_context(|| format!("loading {}", path.display()))?;
    match found {
        Some(Probed {
            kind,
            curve: Some(curve),
        }) if kind == want => Ok(curve),
        Some(found) => Err(another(path, found, want)),
        None => Err(anyhow!(
            "{} is not a file of gnark v0.14's on BN254 or BLS12-381; this takes a {want}",
            path.display()
        )),
    }
}

/// The refusal of a gnark file that is not the `want` a command takes.
fn another(path: &Path, found: Probed, want: FileKind) -> anyhow::Error {
    let hint = match (found.kind, want) {
        (FileKind::EncodedProvingKey, _) => {
            ": in Go, read it with pk.ReadFrom and write it \
                                             again with pk.WriteDump"
        }
        (FileKind::Witness, FileKind::Solution) => ": `snarkrs gnark solve` makes one from it",
        _ => "",
    };
    let on = found.curve.map(|c| format!(" on {c}")).unwrap_or_default();
    anyhow!(
        "{} is a {}{on}, and this takes a {want}{hint}",
        path.display(),
        found.kind
    )
}

/// `error` from reading `path` as a `want` on `curve`, or what the file is where it is
/// something else.
fn unread(path: &Path, want: FileKind, curve: CurveId, error: anyhow::Error) -> anyhow::Error {
    match probe(path) {
        Ok(Some(found)) if found.kind != want => another(path, found, want),
        Ok(Some(Probed {
            curve: Some(other), ..
        })) if other != curve => anyhow!(
            "{} is a {want} on {other}, and the key is on {curve}",
            path.display()
        ),
        _ => error,
    }
}

fn read<T, E: Into<anyhow::Error>>(
    path: &Path,
    want: FileKind,
    curve: CurveId,
    parse: impl FnOnce(&[u8]) -> Result<T, E>,
) -> Result<T> {
    let loading = || format!("loading {}", path.display());
    let bytes = std::fs::read(path).with_context(loading)?;
    parse(&bytes).map_err(|e| unread(path, want, curve, e.into().context(loading())))
}

fn run_prove<C: CliCurve + ConvertCurve>(
    [pk, vk, solution]: [&Path; 3],
    proof_out: &Path,
    public_out: &Path,
    opts: &GnarkProveOpts,
) -> Result<()> {
    if let Some(n) = opts.threads {
        crate::set_threads(n)?;
    }
    let options = GnarkProveOptions {
        backend: opts.backend,
        constant_work: opts.constant_work,
        self_verify: opts.self_verify,
        fallback: opts.fallback,
        report: &log::event,
    };
    let proved = prove_gnark_files::<C>(pk, vk, solution, &options).map_err(|e| {
        let of = |path: &Path| match path {
            p if p == vk => FileKind::VerifyingKey,
            p if p == solution => FileKind::Solution,
            _ => FileKind::ProvingKey,
        };
        match e {
            PipelineError::Gnark { ref path, .. } => {
                let (path, kind) = (path.clone(), of(path));
                unread(&path, kind, C::ID, e.into())
            }
            PipelineError::Backend(BackendError::NoGnark { .. }) => {
                anyhow!("{e}. Use `--backend cpu` or `--backend cuda`.")
            }
            PipelineError::Prove(_) | PipelineError::Fallback(_) if opts.self_verify => {
                anyhow::Error::from(e).context(
                    "Nothing has been written. A proof that fails its own key is a wrong \
                     witness, a bad key or a faulty backend: check that the solved witness is \
                     of this key's circuit, and retry with --backend cpu.",
                )
            }
            e => e.into(),
        }
    })?;
    // As one set, as `groth16 prove` writes its two.
    publish_all(
        &[proof_out, public_out],
        &[
            &gnark_proof(&proved.proof, !opts.raw),
            &gnark_public_witness(&proved.public),
        ],
    )?;
    if opts.stage_timings {
        print_timings(&proved, false);
    }
    Ok(())
}

/// The verdict as `groth16 verify` words it.
fn run_verify<C: ConvertCurve>(vk: &Path, public: &Path, proof: &Path, strict: bool) -> Result<u8> {
    let key = GnarkVerifyingKey::<C>::read_for_verifying(vk, strictness(strict))
        .with_context(|| format!("loading {}", vk.display()))?;
    let public = read(public, FileKind::Witness, C::ID, read_public_inputs::<C>)?;
    let proof = read(proof, FileKind::Proof, C::ID, read_proof::<C>)?;
    match verify(&key.to_verifying_key(), &public, &proof) {
        Ok(()) => {
            log::info("OK!");
            Ok(0)
        }
        Err(VerifyError::PairingFailed) => {
            log::error("Invalid proof");
            Ok(1)
        }
        Err(e) => {
            log::error(format!("Invalid proof: {e}"));
            Ok(1)
        }
    }
}

fn run_solve(r1cs: &Path, witness: &Path, out: &Path) -> Result<()> {
    let (bytes, curve) = read_r1cs(r1cs)?;
    let binary =
        || std::fs::read(witness).with_context(|| format!("loading {}", witness.display()));
    match curve {
        CurveId::Bn254 => {
            let raw = Wiped::from(binary()?);
            let inputs = match raw.first() {
                Some(b'{') => sp1::Witness::from_json(&raw)
                    .and_then(|w| w.assignment())
                    .map(|(public, secret)| [public.into(), secret.into()])
                    .map_err(|e| anyhow!("loading {}: {e}", witness.display()))?,
                _ => inputs::<Bn254>(witness, &raw)?,
            };
            solve::<Bn254>(r1cs, bytes, Solver::sp1(), &inputs, out)
        }
        CurveId::Bls12_381 => {
            let inputs = inputs::<Bls12_381>(witness, &Wiped::from(binary()?))?;
            solve::<Bls12_381>(r1cs, bytes, Solver::new(), &inputs, out)
        }
    }
}

/// A gnark R1CS in memory, and its curve.
fn read_r1cs(path: &Path) -> Result<(Vec<u8>, CurveId)> {
    let loading = || format!("loading {}", path.display());
    let bytes = std::fs::read(path).with_context(loading)?;
    let curve = r1cs_curve(&bytes).map_err(|e| {
        // A file that is no R1CS has no curve that could differ.
        let e = anyhow::Error::from(e).context(loading());
        unread(path, FileKind::R1cs, CurveId::Bn254, e)
    })?;
    Ok((bytes, curve))
}

fn inputs<C: ConvertCurve>(path: &Path, bytes: &[u8]) -> Result<[Wiped<C::ScalarField>; 2]> {
    read_inputs::<C>(bytes).map_err(|e| {
        let e = anyhow::Error::from(e).context(format!("loading {}", path.display()));
        unread(path, FileKind::Witness, C::ID, e)
    })
}

fn solve<C: ConvertCurve>(
    path: &Path,
    r1cs: Vec<u8>,
    solver: Solver<C::ScalarField>,
    [public, secret]: &[Wiped<C::ScalarField>; 2],
    out: &Path,
) -> Result<()> {
    let r1cs = GnarkR1cs::from_vec(r1cs).with_context(|| format!("loading {}", path.display()))?;
    let solution = solver.solve(&r1cs, public, secret).map_err(|e| match e {
        SolveError::MissingHints(_) => anyhow!(
            "{e}: snarkrs solves circuits that call gnark's own hints alone. Solve this one in \
             Go and write the solution as `snarkrs gnark --help` shows"
        ),
        e => e.into(),
    })?;
    write_solution(&solution, out)
}

fn write_solution<F: snarkrs_lib::gnark_solver::SolverField>(
    solution: &Solution<F>,
    out: &Path,
) -> Result<()> {
    publish::publish_private_with(out, |file| {
        let mut file = BufWriter::new(file);
        solution.write_dump(&mut file)?;
        Ok(file.flush()?)
    })?;
    wrote(out);
    Ok(())
}

fn run_info(path: &Path) -> Result<()> {
    let loading = || format!("loading {}", path.display());
    let Some(Probed { kind, curve }) = probe(path).with_context(loading)? else {
        anyhow::bail!(
            "{} is not a file of gnark v0.14's on BN254 or BLS12-381 (`snarkrs file info` \
             describes snarkjs')",
            path.display()
        );
    };
    let line = |what: &str, value: &dyn Display| println!("{what:<14} {value}");
    line("kind", &kind);
    let Some(curve) = curve else {
        return match kind {
            FileKind::R1cs => {
                let (bytes, curve) = read_r1cs(path)?;
                line("curve", &curve);
                match curve {
                    CurveId::Bn254 => r1cs_info::<Bn254>(bytes, Solver::sp1()),
                    CurveId::Bls12_381 => r1cs_info::<Bls12_381>(bytes, Solver::new()),
                }
                .with_context(loading)
            }
            _ => {
                let bytes = Wiped::from(std::fs::read(path).with_context(loading)?);
                // The larger field, as the probe reads one: the file does not name its own.
                let [public, secret] = read_inputs::<Bls12_381>(&bytes).with_context(loading)?;
                line("public inputs", &public.len());
                line("secret inputs", &secret.len());
                Ok(())
            }
        };
    };
    line("curve", &curve);
    on_curve!(curve, C => match kind {
        FileKind::ProvingKey => {
            let header = DumpHeader::read::<C>(path).with_context(loading)?;
            line("wires", &header.n_wires);
            line("public inputs", &(header.n_public_wires() - 1));
            line("domain size", &header.domain_size);
        }
        FileKind::VerifyingKey => {
            let strictness = strictness(false);
            let key = GnarkVerifyingKey::<C>::read_for_verifying(path, strictness);
            line("public inputs", &key.with_context(loading)?.n_public());
        }
        FileKind::Proof => {
            read(path, kind, curve, read_proof::<C>)?;
        }
        FileKind::Solution => {
            let witness = GnarkWitness::<C>::read_dump(path).with_context(loading)?;
            line("wires", &witness.w().len());
            line("constraints", &witness.n_constraints());
        }
        FileKind::EncodedProvingKey | FileKind::Witness | FileKind::R1cs => {}
    });
    Ok(())
}

fn r1cs_info<C: ConvertCurve>(bytes: Vec<u8>, solver: Solver<C::ScalarField>) -> Result<()> {
    let r1cs = GnarkR1cs::<C::ScalarField>::from_vec(bytes)?;
    println!("wires          {}", r1cs.nb_wires());
    println!("constraints    {}", r1cs.nb_constraints());
    println!("public inputs  {}", r1cs.nb_public() - 1);
    println!("secret inputs  {}", r1cs.nb_secret());
    let missing = solver.missing_hints(&r1cs);
    match missing.is_empty() {
        true => println!("solvable here  yes"),
        false => println!("solvable here  no, hints unknown: {}", missing.join(", ")),
    }
    Ok(())
}

fn run_export(cmd: ExportCmd) -> Result<()> {
    match cmd {
        ExportCmd::Zkey { pk, vk, r1cs, zkey } => {
            on_curve!(curve_of(&pk, FileKind::ProvingKey)?, C => {
                export_zkey::<C>(&pk, &vk, &r1cs, &zkey)?
            })
        }
        ExportCmd::Wtns { solution, wtns } => {
            on_curve!(curve_of(&solution, FileKind::Solution)?, C => {
                let witness = GnarkWitness::<C>::read_dump(&solution)
                    .with_context(|| format!("loading {}", solution.display()))?;
                snarkrs_witness::write_wtns(&wtns, witness.w())?;
                wrote(&wtns);
            })
        }
        ExportCmd::Vkey { vk, json } => {
            let text = on_curve!(curve_of(&vk, FileKind::VerifyingKey)?, C => {
                let key = GnarkVerifyingKey::<C>::read_for_verifying(&vk, strictness(false))
                    .with_context(|| format!("loading {}", vk.display()))?;
                snarkjs_vk(&key)
            });
            publish(&json, text.as_bytes())?;
        }
        ExportCmd::Proof { proof, json } => {
            let curve = curve_of(&proof, FileKind::Proof)?;
            let text = on_curve!(curve, C => {
                json::proof_to_string(&read(&proof, FileKind::Proof, curve, read_proof::<C>)?)
            });
            publish(&json, text.as_bytes())?;
        }
        ExportCmd::Public { public, json } => {
            // The file does not name its curve and the integers are the same on both, so they
            // are held against the larger modulus here and the key's when they are verified.
            let curve = CurveId::Bls12_381;
            let values = read(
                &public,
                FileKind::Witness,
                curve,
                read_public_inputs::<Bls12_381>,
            )?;
            publish(&json, json::public_to_string(&values).as_bytes())?;
        }
    }
    Ok(())
}

fn export_zkey<C: ConvertCurve>(pk: &Path, vk: &Path, r1cs: &Path, zkey: &Path) -> Result<()> {
    let from_bytes = GnarkVerifyingKey::<C>::from_bytes;
    let key = read(vk, FileKind::VerifyingKey, C::ID, from_bytes)?;
    let circuit = GnarkR1cs::read(r1cs).map_err(|e| {
        let e = anyhow::Error::from(e).context(format!("loading {}", r1cs.display()));
        unread(r1cs, FileKind::R1cs, C::ID, e)
    })?;
    let proving =
        GnarkProvingKey::<C>::read_dump(pk).with_context(|| format!("loading {}", pk.display()))?;
    write_zkey(&proving, &key, &circuit, zkey, C::cpu_group_fft())
        .with_context(|| format!("converting {}", pk.display()))?;
    wrote(zkey);
    Ok(())
}

fn run_import(cmd: ImportCmd) -> Result<()> {
    match cmd {
        ImportCmd::Zkey { zkey, pk, vk, raw } => {
            on_curve!(zkey_curve(&zkey)?, C => import_zkey::<C>(&zkey, &pk, &vk, raw)?)
        }
        ImportCmd::Wtns {
            zkey,
            wtns,
            solution,
        } => on_curve!(zkey_curve(&zkey)?, C => {
            import_wtns::<C>(&zkey, &wtns, &solution)?
        }),
        ImportCmd::Vkey { json, vk, raw } => {
            let bytes = on_curve!(json_curve(&json), C => {
                let key = VerifyingKey::<C>::from_json(&json)
                    .with_context(|| format!("loading {}", json.display()))?;
                gnark_vk(&gnark_vk_from_snarkjs(&key, None, None), !raw)
            });
            publish(&vk, &bytes)?;
        }
        ImportCmd::Proof { json, proof, raw } => {
            let bytes = on_curve!(json_curve(&json), C => {
                gnark_proof(&json::read_proof::<C>(&json)?, !raw)
            });
            publish(&proof, &bytes)?;
        }
        ImportCmd::Public { json, public } => {
            // Under the larger modulus, as `export public` reads them.
            type F = snarkrs_field::bls12_381::Fr;
            let values = json::read_public::<F>(&json)?;
            publish(&public, &gnark_public_witness(&values))?;
        }
    }
    Ok(())
}

fn load_zkey<C: ConvertCurve>(zkey: &Path) -> Result<ProvingKey<C>> {
    ProvingKey::load(zkey).with_context(|| format!("loading {}", zkey.display()))
}

fn import_zkey<C: ConvertCurve>(zkey: &Path, pk: &Path, vk: &Path, raw: bool) -> Result<()> {
    let key = load_zkey::<C>(zkey)?;
    let (proving, verifying) = gnark_keys(&key, C::cpu_group_fft())
        .with_context(|| format!("converting {}", zkey.display()))?;
    drop(key);
    publish::publish_all(&[pk, vk], anyhow::Error::from, |stages| {
        let mut dump = BufWriter::new(std::fs::File::create(&stages[0])?);
        write_dump(&proving, &mut dump)?;
        dump.flush()?;
        Ok(std::fs::write(&stages[1], gnark_vk(&verifying, !raw))?)
    })
    .with_context(|| format!("writing {} and {}", pk.display(), vk.display()))?;
    wrote(pk);
    wrote(vk);
    Ok(())
}

fn import_wtns<C: ConvertCurve>(zkey: &Path, wtns: &Path, solution: &Path) -> Result<()> {
    let key = load_zkey::<C>(zkey)?;
    let witness =
        Witness::<C>::load(wtns).with_context(|| format!("loading {}", wtns.display()))?;
    anyhow::ensure!(
        witness.len() == key.n_vars,
        "{} has {} wires and {} has {}: they are not of one circuit",
        wtns.display(),
        witness.len(),
        zkey.display(),
        key.n_vars
    );
    let [a, b] = gnark_rows(&key, &witness)?;
    let w = witness.to_vec();
    write_solution(&Solution { w, a, b }, solution)
}

fn zkey_curve(zkey: &Path) -> Result<CurveId> {
    snarkjs::zkey_curve(zkey).with_context(|| format!("loading {}", zkey.display()))
}

/// The curve a snarkjs JSON file names. One that cannot be read or names none is the BN254
/// reader's to report, as in `groth16 verify`.
fn json_curve(json: &Path) -> CurveId {
    std::fs::read_to_string(json)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .and_then(|v| snarkjs::json_curve(&v))
        .unwrap_or(CurveId::Bn254)
}

fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    publish::publish(path, bytes)?;
    wrote(path);
    Ok(())
}

/// `files` at `paths` as one set.
fn publish_all(paths: &[&Path; 2], files: &[&[u8]; 2]) -> Result<()> {
    publish::publish_all(paths, anyhow::Error::from, |stages| {
        for (stage, bytes) in stages.iter().zip(files) {
            std::fs::write(stage, bytes)?;
        }
        Ok(())
    })
    .with_context(|| format!("writing {} and {}", paths[0].display(), paths[1].display()))
}

fn wrote(path: &Path) {
    log::debug(format!("wrote {}", path.display()));
}
