//! `wtns check`: does a witness satisfy every constraint of a circuit, `A.w * B.w = C.w`,
//! with the log lines and the verdict snarkjs 0.8.1 gives (`wtns_check.js:26-156`).
//!
//! The check is only as strict as snarkjs' and the reading is only as loose, because a
//! verdict that differs from snarkjs' on the same two files is a bug in a drop-in:
//!
//! * **Constraints are read as `readLC` reads them** ([`crate::r1cs_export`]): coefficients
//!   are reduced mod r, and a signal repeated inside one combination, or at or past
//!   `nVars`, is refused. 0.7.6 kept the last coefficient of a repeated one.
//! * **Witness values are reduced mod r too**, since `Fr.fromRprLE` is a Montgomery
//!   multiplication. A `.wtns` holding `v + r` for some wire passes where `v` does.
//! * **The witness is sliced by the curve's 32 bytes**, not by the `n8` its own header
//!   declares, and neither `nWitness` against `nVars` nor `w[0] == 1` is checked. A wrong
//!   constant wire fails only through a constraint that uses it, as it does in snarkjs.
//! * **The primes are compared as integers**: the r1cs `r` against the witness header's
//!   field, so a witness for another curve is refused before any constraint is read, with
//!   snarkjs' message ("proving key" included, though no key is involved).
//! * **The first failing constraint stops the walk** and is the one named.
//!
//! One divergence. A constraint that names a signal past the end of the witness makes
//! snarkjs read whatever sits in its wasm memory after a short slice; that is an error
//! here, since there is no value to reproduce.

#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use snarkrs_field::{PrimeField, Zero};
use snarkrs_formats::binfile::BinFile;
use snarkrs_formats::wtns;

use crate::r1cs::{R1cs, S_CUSTOM_GATES_LIST, S_CUSTOM_GATES_USES};
use crate::r1cs_export::{read_constraints, LinearCombination};
use crate::snarkjs_log::SnarkjsLog;
use crate::{CeremonyCurve, CeremonyError, Input, N8};

/// `··· processing` is logged every this many constraints (`wtns_check.js:78`).
const PROGRESS_EVERY: u32 = 500_000;

/// `snarkjs wtns check <circuit.r1cs> <witness.wtns>` for a circuit on `C`: log what
/// snarkjs logs and return whether the witness satisfies the circuit. snarkjs exits 0 on
/// `true`, 1 on `false`.
#[cfg(not(target_family = "wasm"))]
pub fn wtns_check<C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    r1cs_path: &Path,
    wtns_path: &Path,
    log: &mut L,
) -> Result<bool, CeremonyError> {
    wtns_check_io::<C, L>(r1cs_path, wtns_path, log)
}

/// [`wtns_check`] of files at a path or in memory. A witness in memory nobody else holds is
/// zeroed once it is checked.
pub fn wtns_check_io<C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    r1cs: impl Into<Input>,
    wtns: impl Into<Input>,
    log: &mut L,
) -> Result<bool, CeremonyError> {
    log.info("WITNESS CHECKING STARTED")?;
    log.info("> Reading r1cs file")?;
    let r1cs = R1cs::<C>::open_io(r1cs)?;
    log.info("> Reading witness file")?;
    let mut wtns = wtns.into().binfile(wtns::MAGIC, wtns::VERSION)?;
    let checked = check(&r1cs, &wtns, log);
    wtns.scrub();
    checked
}

fn check<C: CeremonyCurve, L: SnarkjsLog + ?Sized>(
    r1cs: &R1cs<C>,
    wtns: &BinFile,
    log: &mut L,
) -> Result<bool, CeremonyError> {
    let header = wtns::Header::read(wtns)?;
    // `readHeader` closes the section with `endReadSection`, which refuses leftovers.
    if header.trailing != 0 {
        return Err(CeremonyError::malformed(
            1,
            format!("{} bytes left after the witness header", header.trailing),
        ));
    }
    if !same_integer(header.prime, &C::ID.r_le()) {
        return Err(CeremonyError::WitnessCurveMismatch);
    }
    let witness = wtns.unique_section(2)?;

    let h = *r1cs.header();
    let has = |id: u32| r1cs.file().sections().iter().any(|s| s.id == id);
    let custom_gates = has(S_CUSTOM_GATES_LIST) && has(S_CUSTOM_GATES_USES);
    for line in [
        "----------------------------".to_string(),
        "  WITNESS CHECK".to_string(),
        format!("  Curve:          {}", C::ID.snarkjs_name()),
        format!("  Vars (wires):   {}", h.n_vars),
        format!("  Outputs:        {}", h.n_outputs),
        format!("  Public Inputs:  {}", h.n_pub_inputs),
        format!("  Private Inputs: {}", h.n_prv_inputs),
        format!(
            "  Labels:         {}",
            snarkrs_formats::json_out::js_number(h.n_labels)
        ),
        format!("  Constraints:    {}", h.n_constraints),
        format!("  Custom Gates:   {custom_gates}"),
        "----------------------------".to_string(),
    ] {
        log.info(&line)?;
    }
    log.info("> Checking witness correctness")?;

    let value = |signal: u32| -> Result<C::ScalarField, CeremonyError> {
        // Checked, since a wire past 2^27 is past what wasm32 addresses and a product that
        // wrapped would read another one's value.
        (signal as usize)
            .checked_mul(N8)
            .and_then(|at| witness.get(at..at.checked_add(N8)?))
            .map(C::ScalarField::from_le_bytes_mod_order)
            .ok_or_else(|| {
                CeremonyError::malformed(
                    2,
                    format!(
                        "the witness has {} values, a constraint reads signal {signal}",
                        witness.len() / N8
                    ),
                )
            })
    };
    let eval = |lc: &LinearCombination<C::ScalarField>| -> Result<C::ScalarField, CeremonyError> {
        let mut acc = C::ScalarField::zero();
        for (signal, coef) in lc {
            acc += value(*signal)? * coef;
        }
        Ok(acc)
    };

    let mut ok = true;
    read_constraints(r1cs, true, |i, [a, b, c]| {
        if i != 0 && i % PROGRESS_EVERY == 0 {
            log.info(&format!(
                "··· processing r1cs constraints {i}/{}",
                h.n_constraints
            ))?;
        }
        if eval(&a)? * eval(&b)? - eval(&c)? != C::ScalarField::zero() {
            log.warn(&format!("··· aborting checking process at constraint {i}"))?;
            ok = false;
            return Ok(false);
        }
        Ok(true)
    })?;

    if ok {
        log.info("WITNESS IS CORRECT")?;
        log.info("WITNESS CHECKING FINISHED SUCCESSFULLY")?;
    } else {
        log.warn("WITNESS IS NOT CORRECT")?;
        log.warn("WITNESS CHECKING FINISHED UNSUCCESSFULLY")?;
    }
    Ok(ok)
}

/// Two little-endian integers of possibly different widths, compared by value, as
/// `Scalar.eq` compares what `readBigInt` returns.
fn same_integer(a: &[u8], b: &[u8]) -> bool {
    let trim = |x: &[u8]| -> usize { x.iter().rposition(|&v| v != 0).map_or(0, |i| i + 1) };
    a[..trim(a)] == b[..trim(b)]
}
