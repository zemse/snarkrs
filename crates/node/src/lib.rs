//! The Node addon behind the `snarkrs` npm package: snarkjs' API ([`ptau`], [`zkey`],
//! [`r1cs`], [`witness`], [`prover`]), a prover that keeps one prepared circuit for many
//! proofs ([`prover::NativeProver`]), which is the warm column of the README's tables, and the
//! command line in-process ([`run_cli`]).
//!
//! `npm/snarkrs/index.js` wraps these: it turns paths, buffers and options into the arguments
//! here and parses the JSON strings that come back, so the shapes a user sees are snarkjs'.
//! All but [`run_cli`] and [`prover::verify`] return a promise and run on threads of the
//! addon's own ([`task`]), and none but [`run_cli`] prints ([`report`]).

// `#[napi]` registers nothing in a test build, which `clippy --all-targets` still checks.
#![cfg_attr(test, allow(dead_code))]

use std::ffi::OsString;
use std::io::Write;

use napi_derive::napi;

mod ceremony;
mod info;
mod options;
mod prover;
mod ptau;
mod r1cs;
mod report;
mod task;
mod witness;
mod zkey;

/// The `snarkrs` command line on `argv`, the arguments after the program name, as the binary
/// runs it: output on the process's stdout and stderr, and its exit code (0, 1, or 99 for bad
/// usage). Synchronous, as a command line is. Unlike the binary it never re-executes the
/// process to drop macOS malloc's large cache, since the process is Node.
#[napi]
pub fn run_cli(argv: Vec<String>) -> u32 {
    let args = std::iter::once(OsString::from("snarkrs")).chain(argv.into_iter().map(Into::into));
    let code = snarkrs_cli::run_embedded(args);
    // `-v` is for the process, and a later call of the API prints nothing.
    snarkrs_cli::log::set_verbose(false);
    // Rust's stdout is line buffered, and nothing flushes it when Node exits.
    let _ = std::io::stdout().flush();
    u32::from(code)
}
