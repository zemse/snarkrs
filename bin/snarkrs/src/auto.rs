//! `--backend auto` on the command line: [`snarkrs_lib::auto`], going by the profile
//! `snarkrs speed` keeps and with what it decides on `-v`.

use std::path::Path;

use anyhow::Result;
use snarkrs_ceremony::CeremonyCurve;
use snarkrs_groth16::Backend;
use snarkrs_lib::{BackendError, ProveCurve};

pub use snarkrs_lib::auto::*;

use crate::{hinted, log, profile, BackendKind, CeremonyKind, OnePassLoad};

/// `auto` on a pool of `threads`, by this machine's profile.
pub(crate) fn here(threads: usize) -> Auto<'static> {
    Auto {
        threads,
        profile: profile::current(),
    }
}

/// The backend a proof runs on, and its kind.
pub fn prover<C: ProveCurve>(
    work: &Workload,
    residency: Residency,
    threads: usize,
) -> Result<(BackendKind, Box<dyn Backend<C>>)> {
    Ok(here(threads).prover(work, residency, &log::event)?)
}

/// The backend a proof of `zkey` runs on and its one-pass load ([`Auto::one_pass`]).
pub fn one_pass<C: ProveCurve>(
    zkey: &Path,
    constant_work: bool,
    residency: Residency,
    threads: usize,
) -> Option<(BackendKind, Box<dyn OnePassLoad<C>>)> {
    here(threads).one_pass(zkey, constant_work, residency, &log::event)
}

/// `--backend` of a ceremony command: `named`, or what `auto` picks for `step` at the size
/// its input has ([`Auto::step`]).
pub fn step<C: CeremonyCurve, E: ?Sized>(
    named: CeremonyKind,
    step: Step,
    power: impl FnOnce() -> Option<f64>,
    engine: impl Fn(BackendKind) -> Result<Box<E>, BackendError>,
) -> Result<Box<E>> {
    // A named backend asks no profile, and says nothing of one.
    let auto = match named {
        CeremonyKind::Auto => here(pool_threads(None)),
        _ => Auto {
            threads: pool_threads(None),
            profile: None,
        },
    };
    auto.step::<C, E>(named.into(), step, power, engine, &log::event)
        .map_err(hinted)
}
