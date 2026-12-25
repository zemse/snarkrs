//! What the phase 1 and phase 2 bindings share.

use std::path::Path;

use anyhow::{Context, Result};
use napi::bindgen_prelude::Uint8Array;
use snarkrs_lib::ceremony::snarkjs_log::Level;
use snarkrs_lib::ceremony::transcript::Digest;
use snarkrs_lib::ceremony::{phase1, CeremonyError, KeySource};
use snarkrs_lib::FormatError;

use crate::report::Report;

/// The arguments of the calls that add a contribution: the file they read, the file they
/// write and the name on record. An empty name is none, as in snarkjs.
pub struct Contribution {
    pub from: String,
    pub to: String,
    pub name: Option<String>,
}

impl Contribution {
    pub fn paths(&self) -> (&Path, &Path) {
        (Path::new(&self.from), Path::new(&self.to))
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref().filter(|n| !n.is_empty())
    }
}

/// A beacon's hash and exponent, checked as snarkjs checks them.
pub struct Beacon(Vec<u8>, u8);

impl Beacon {
    pub fn parse(hash: &str, exp: &str) -> Result<Self> {
        let (hash, exp) = phase1::parse_beacon_args(hash, exp)?;
        Ok(Self(hash, exp))
    }

    pub fn source(&self) -> KeySource<'_> {
        let Self(hash, exp) = self;
        KeySource::Beacon { hash, exp: *exp }
    }
}

/// A contributor's entropy, which 64 bytes of the OS's are mixed with, and are all there is
/// where none was given. No `Debug`, so it reaches no message.
pub struct Entropy(Option<String>);

impl Entropy {
    pub fn new(given: Option<String>) -> Self {
        Self(given)
    }

    pub fn source(&self) -> KeySource<'_> {
        KeySource::Entropy(self.0.as_deref().unwrap_or_default())
    }
}

/// A hash logged at `level` as snarkjs lays it out.
pub fn log_hash(report: &Report, level: Level, hash: &[u8], title: &str) {
    report.log(level, snarkrs_cli::log::format_hash(hash, title));
}

pub fn hash_array(hash: Digest) -> Uint8Array {
    hash.to_vec().into()
}

/// What a verify made of a file: its report, or `None` for a file that does not verify, with
/// the reason logged as an error. A file that is not of its format, or that could not be read,
/// and a device that failed say nothing about the ceremony, so they stay errors.
pub fn verdict<T>(
    checked: Result<T, CeremonyError>,
    report: &Report,
    context: impl FnOnce() -> String,
) -> Result<Option<T>> {
    use FormatError::{Malformed, NonCanonical, UnsafeVerifyingKey};
    match checked {
        Ok(found) => Ok(Some(found)),
        Err(
            e @ (CeremonyError::Verification(_)
            | CeremonyError::Malformed { .. }
            | CeremonyError::Zkey(Malformed { .. } | NonCanonical(_) | UnsafeVerifyingKey(_))),
        ) => {
            report.error(e);
            Ok(None)
        }
        Err(e) => Err(e).with_context(context),
    }
}

/// `path` as text for a message.
pub fn shown(path: &str) -> std::path::Display<'_> {
    Path::new(path).display()
}
