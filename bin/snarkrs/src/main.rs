//! `snarkrs` - a drop-in for the snarkjs 0.8.1 command line, Groth16 on BN254 and
//! BLS12-381.
//!
//! ```text
//!   snarkrs powersoftau new bn128 <power> [powersoftau_0000.ptau]         (ptn)
//!   snarkrs powersoftau contribute <in.ptau> <out.ptau> [-e=TEXT] [-n=NAME] (ptc)
//!   snarkrs powersoftau beacon <in.ptau> <out.ptau> <hashHex> <iterExp>    (ptb)
//!   snarkrs powersoftau prepare phase2 <in.ptau> <out.ptau>                (pt2)
//!   snarkrs powersoftau verify <in.ptau> [--strict] [--max-beacon-exp N]   (ptv)
//!   snarkrs powersoftau truncate <in.ptau> [--power P]...                  (ptt)
//!   snarkrs powersoftau export challenge <in.ptau> [challenge]            (ptec)
//!   snarkrs powersoftau challenge contribute bn128 <challenge> [response] [-e=TEXT]
//!                                                                          (ptcc)
//!   snarkrs powersoftau import response <old.ptau> <response> <new.ptau> [-n=NAME]
//!                                                  [-nopoints]             (ptir)
//!   snarkrs groth16 setup [circuit.r1cs] [powersoftau.ptau] [circuit_0000.zkey] [--strict]
//!                                                                          (g16s)
//!   snarkrs groth16 prove [circuit_final.zkey] [witness.wtns] [proof.json] [public.json]
//!                                                                          (g16p)
//!   snarkrs groth16 fullprove [input.json] [circuit.wasm] [circuit_final.zkey] [proof.json]
//!                                                  [public.json] [--native]
//!                                                  [--witness-timeout SECS] (g16f)
//!   snarkrs groth16 verify [verification_key.json] [public.json] [proof.json] [--strict]
//!                                                                          (g16v)
//!   snarkrs wtns calculate [circuit.wasm] [input.json] [witness.wtns] [--native]
//!                                                  [--witness-timeout SECS] (wc)
//!   snarkrs wtns debug [circuit.wasm] [input.json] [witness.wtns] [circuit.sym] [-g] [-s] [-t]
//!                                                                          (wd)
//!   snarkrs zkey contribute <in.zkey> <out.zkey> [-e=TEXT] [-n=NAME]       (zkc)
//!   snarkrs zkey beacon <in.zkey> <out.zkey> <hashHex> <iterExp>           (zkb)
//!   snarkrs zkey verify r1cs [circuit.r1cs] [powersoftau.ptau] [circuit_final.zkey] (zkv)
//!   snarkrs zkey verify init [circuit_0000.zkey] [powersoftau.ptau] [circuit_final.zkey]
//!                                                                          (zkvi)
//!                  both forms: [--check exact|random] [--strict] [--max-beacon-exp N]
//!   snarkrs zkey export verificationkey [circuit_final.zkey] [circuit_vk.json]    (zkev)
//!   snarkrs zkey export solidityverifier [circuit_final.zkey] [verifier.sol]     (zkesv)
//!                  both: [--allow-unblinded] [--strict]
//!   snarkrs zkey export bellman <in.zkey> [circuit.mpcparams]              (zkeb)
//!   snarkrs zkey bellman contribute bn128 <in.mpcparams> <out.mpcparams> [-e=TEXT] (zkbc)
//!   snarkrs zkey import bellman <old.zkey> <in.mpcparams> <new.zkey> [-n=NAME]    (zkib)
//!   snarkrs file info <file>                                               (fi)
//!
//!   snarkrs bench  --artifacts DIR [--variant NAME]... [--reps 15] [--backend auto|cpu|...]
//!                  [--mode cold-inprocess|cold-process|warm|both] [--csv out.csv]
//!                  [--threads N]
//!   snarkrs speed  [--curve bn128|bls12381|all] [--seconds N] [--backend cpu,metal,...]
//!                  [--power N] [--json]
//!   snarkrs gnark prove [pk.dump] [vk.bin] [solution.bin] [proof.bin] [public.bin]
//!                  [--backend cpu|cuda|metal|wgpu] [--raw]
//!   snarkrs gnark verify [vk.bin] [public.bin] [proof.bin] [--strict]
//!   snarkrs gnark solve [circuit.r1cs] [witness.bin] [solution.bin]
//!   snarkrs gnark info <file>
//!   snarkrs gnark export zkey <pk.dump> <vk.bin> <circuit.r1cs> <circuit.zkey>
//!   snarkrs gnark export wtns|vkey|proof|public <gnark file> <snarkjs file>
//!   snarkrs gnark import zkey <circuit.zkey> <pk.dump> <vk.bin>
//!   snarkrs gnark import wtns <circuit.zkey> <witness.wtns> <solution.bin>
//!   snarkrs gnark import vkey|proof|public <snarkjs file> <gnark file>
//!   snarkrs trace  --zkey c.zkey --witness c.wtns [--backend cpu|wgpu|...] [--out t.txt]
//!   snarkrs fft-bench --power N [--variants NAME,...] [--block-size N,...]  (cuda only)
//! ```
//!
//! The snarkjs commands take snarkjs' words, aliases, positionals, defaults and options;
//! `cli.rs` turns that line into one clap parses, and has the table. Our own options sit on
//! top as `--` flags: `groth16 prove` and `fullprove` take `--backend auto|cpu|wgpu|metal|cuda`,
//! `--stage-timings`, `--self-verify true|false`, `--vkey vkey.json`, `--fallback`,
//! `--constant-work` and `--threads N`, the ceremony commands take `--backend cpu|metal`
//! (and `cuda` for `groth16 setup`, `zkey verify r1cs` and `ptau prepare`, and on BLS12-381
//! for every ceremony command), `wtns calculate` and `fullprove` take `--native`, without
//! which an executable generator that is not wasm is refused, and with `wtns debug`
//! `--witness-timeout SECS`, which stops the wasm calculator after that long (none by
//! default),
//! `zkey verify` takes `--check exact|random` (or `--check-exact`, `--check-random`),
//! `powersoftau verify` and `zkey verify` take `--strict`, which refuses a file of beacons
//! alone where snarkjs takes it and we warn, and `--max-beacon-exp N`, the largest beacon
//! recomputed (36 by default, up to snarkjs' 63), `groth16 verify --strict` refuses a field
//! string with leading zeros in public.json or proof.json, which snarkjs reads and we warn
//! on, `groth16 setup --strict` refuses a circuit with custom gates, which snarkjs sets up
//! and we warn on,
//! the four contributions from your own entropy take `--expect HASH`, which refuses a file at
//! any state but the one of that hash, and `--allow-swap`, without which they do not start
//! where the key's memory cannot be locked and there is swap (`commands/entropy.rs`), and
//! `zkey export verificationkey` and `solidityverifier` take `--allow-unblinded`: without
//! it they refuse a key with no phase-2 contribution, as snarkjs does from 0.8 and 0.7.6 does
//! not. They warn on a key whose phase 2 records no contribution or beacons alone, and
//! `--strict` refuses it.
//!
//! The curve is the files', as in snarkjs: the zkey's header for `groth16 prove` and
//! `fullprove`, the vkey's `curve` for `groth16 verify`, the wasm's prime for `wtns
//! calculate`. Every command runs on BN254. On BLS12-381, `groth16 prove`, `fullprove`,
//! `verify`, `wtns calculate`, `debug` and `export json`, `zkey export verificationkey`,
//! `json`, `file info`, `trace` and `bench` run, proving on the CPU, Metal, CUDA and wgpu
//! (`curve.rs`); `zkey export solidityverifier` and `soliditycalldata` write and call
//! snarkrs' own contract on the EIP-2537 precompiles, with the interface snarkjs' has from
//! 0.8 on; the r1cs commands and `wtns check` run; and the ceremony commands run on the CPU,
//! Metal and CUDA.
//!
//! Exit codes are snarkjs': 0 for success, 1 for a failure or a proof or file that does not
//! verify, 99 for a line that names no command or gives it the wrong parameters. Results
//! such as `OK!` go to stdout bare, and warnings and errors to stderr (`log.rs`), as does
//! how far a long ceremony command is (`progress.rs`), unless `SNARKRS_NO_PROGRESS=1`.
//!
//! `groth16 prove` writes snarkjs' `proof.json` and `public.json` verbatim, so the output is
//! checkable by `snarkjs groth16 verify` and by rapidsnark's verifier, not only by ours.
//! Cold and warm are `bench`'s whole reason to exist: see `bench.rs` for what each one
//! puts inside the timed region and why reporting only one of them misleads.
//!
//! The ceremony commands are the same trade in the other direction: they write files
//! snarkjs itself has to accept, so their formats are not ours to choose. `snarkrs-ceremony`
//! carries the byte-level reasoning and the snarkjs line numbers; `commands/` only parses
//! arguments and prints what came back.
//!
//! Their `--backend` is not `prove`'s. `prove` selects a whole `snarkrs_groth16::Backend`; a
//! ceremony command selects one primitive, and the ones that have the flag are the ones
//! with a primitive worth moving. The bar every one of them is held to is that
//! `--backend cpu`, `--backend metal` and, where it is accepted, `--backend cuda` write
//! **byte-identical** files, which is what carries the snarkjs equivalence the CPU path
//! already has.

use std::process::ExitCode;

fn main() -> ExitCode {
    ExitCode::from(snarkrs_cli::run(std::env::args_os()))
}
