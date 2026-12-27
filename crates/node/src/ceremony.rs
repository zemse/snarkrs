//! What the phase 1 and phase 2 bindings share.

use anyhow::{Context, Result};
use napi::bindgen_prelude::Uint8Array;
use napi_derive::napi;
use snarkrs_lib::ceremony::snarkjs_log::Level;
use snarkrs_lib::ceremony::transcript::Digest;
use snarkrs_lib::ceremony::{phase1, CeremonyError, ContributionState, KeySource};
use snarkrs_lib::field::secmem::Locked;
use snarkrs_lib::field::wipe::wipe;
use snarkrs_lib::FormatError;

use crate::options::{source, File, Source, Written};
use crate::report::Report;

/// The arguments of the calls that add a contribution: the file they read, the path they
/// write, none for memory, and the name on record. An empty name is none, as in snarkjs.
pub struct Contribution {
    pub from: Source,
    pub to: Option<String>,
    name: Option<String>,
}

impl Contribution {
    pub fn new(from: File, to: Option<String>, name: Option<String>) -> Self {
        let from = source(from);
        Self { from, to, name }
    }

    pub fn to(&self) -> Option<&str> {
        self.to.as_deref()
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
/// where none was given. No `Debug`, so it reaches no message. Our copy is in locked memory;
/// JavaScript's string is its engine's, which nobody can erase.
pub struct Entropy(Locked<u8>);

impl Entropy {
    pub fn new(given: Option<String>) -> Self {
        let mut given = given.unwrap_or_default().into_bytes();
        let mut text = Locked::new();
        text.extend_from_slice(&given);
        wipe(&mut given);
        Self(text)
    }

    pub fn source(&self) -> KeySource<'_> {
        KeySource::Entropy(core::str::from_utf8(&self.0).expect("it was a String"))
    }
}

/// What a contribution to a file would build on.
#[napi(object, object_from_js = false)]
pub struct State {
    pub contributions: u32,
    pub last_name: Option<String>,
    pub hash: Uint8Array,
}

pub fn state(found: ContributionState) -> State {
    State {
        contributions: found.contributions as u32,
        last_name: found.last_name,
        hash: found.hash.to_vec().into(),
    }
}

/// A hash logged at `level` as snarkjs lays it out.
pub fn log_hash(report: &Report, level: Level, hash: &[u8], title: &str) {
    report.log(level, snarkrs_cli::log::format_hash(hash, title));
}

/// A step's hash and its file, where that is in memory.
pub type Hashed = (Digest, Option<Vec<u8>>);

pub fn hashed((hash, data): Hashed) -> Written {
    Written {
        hash: Some(hash.to_vec().into()),
        data: data.map(Uint8Array::from),
        ..Default::default()
    }
}

/// The file of a step snarkjs returns nothing from, where that is in memory.
pub fn file_alone(((), data): ((), Option<Vec<u8>>)) -> Written {
    Written {
        data: data.map(Uint8Array::from),
        ..Default::default()
    }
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
