//! Where a contribution keeps its secrets, and what it does when that memory cannot be
//! locked.
//!
//! The seed, the key drawn from it, the running scalar and everything computed from them
//! live on the threads of one [`secmem::Session`]: their stacks and the ladders' scratch
//! are pages locked in RAM, and all of them are zeroed, on success and on error, before the
//! output is hashed and published. A system that will not lock them could write them to its
//! swap, where they outlive the process, so a caller says with [`SecretMemory`] whether that
//! is an error, and reads in a [`MemoryReport`] what happened. [`check`] asks beforehand,
//! which is before a command has anyone type anything.
//!
//! A lock does not reach a hibernation image, which is all of RAM.

use snarkrs_field::secmem::{self, Session};
use snarkrs_msm::KeyScale;

use crate::progress::{ContributeOptions, ProgressSink};
use crate::{CeremonyCurve, CeremonyError, Seed};

/// What a contribution does when the memory of its secrets cannot be locked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SecretMemory {
    /// Go on. What was not locked is in the [`MemoryReport`]
    /// [`Progress::memory`](crate::progress::Progress::memory) gets.
    #[default]
    BestEffort,
    /// Refuse if the machine has swap, and go on if it has none: nothing is written out of
    /// RAM then. What the command line asks for.
    LockedOrNoSwap,
    /// Refuse.
    Locked,
}

/// What became of the memory of a contribution's secrets.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryReport {
    /// Bytes a contribution keeps locked at one time, at most.
    pub needed: usize,
    /// The most that were locked at one time so far.
    pub locked: usize,
    /// Why some could not be, in the system's words; `None` when all were.
    pub failure: Option<String>,
    /// Bytes this process may lock, `None` for no limit.
    pub limit: Option<u64>,
    /// Whether the machine may write memory to disk; yes where that is not known.
    pub swap: bool,
}

impl MemoryReport {
    /// Whether `policy` refuses this.
    fn refused(&self, policy: SecretMemory) -> bool {
        self.failure.is_some()
            && match policy {
                SecretMemory::BestEffort => false,
                SecretMemory::LockedOrNoSwap => self.swap,
                SecretMemory::Locked => true,
            }
    }
}

/// Locked bytes a thread takes past its stack at most: a batch of the larger ladders'
/// scratch (`tests/secret_memory.rs` holds a contribution to it).
const SCRATCH: usize = 704 << 10;

/// Locked bytes the calling thread takes past that: the seed, the stream and the key, a
/// page each, with room.
const VALUES: usize = 1 << 18;

fn needed<C: CeremonyCurve>(key: &dyn KeyScale<C>) -> usize {
    rayon::current_num_threads() * (secmem::STACK + SCRATCH) + VALUES + key.secret_bytes()
}

/// Whether a contribution on `key` under `policy` would get its memory: locks as much as it
/// would and gives it back. An error is the refusal [`contribute`](crate::phase1::contribute)
/// would make.
pub fn check<C: CeremonyCurve>(
    policy: SecretMemory,
    key: &dyn KeyScale<C>,
) -> Result<MemoryReport, CeremonyError> {
    let custody = Custody::open(policy, key, true)?;
    let report = custody.report();
    custody.judge(&report)?;
    Ok(report)
}

/// The threads a contribution's secrets are on, or none for a beacon, whose key is public.
pub(crate) struct Custody {
    session: Option<Session>,
    policy: SecretMemory,
    needed: usize,
    /// Whether the stream the caller handed in is itself in locked memory.
    guarded: bool,
    progress: ProgressSink,
}

impl Custody {
    fn open<C: CeremonyCurve>(
        policy: SecretMemory,
        key: &dyn KeyScale<C>,
        guarded: bool,
    ) -> Result<Self, CeremonyError> {
        let needed = needed::<C>(key);
        let threads = rayon::current_num_threads();
        let session = Session::open(threads, secmem::STACK, needed - threads * secmem::STACK)?;
        Ok(Custody {
            session: Some(session),
            policy,
            needed,
            guarded,
            progress: ProgressSink::none(),
        })
    }

    /// For a contribution from `seed` on `key`, `secret` or a beacon's, as `options` say.
    pub fn of<C: CeremonyCurve>(
        secret: bool,
        seed: &Seed<'_>,
        options: &ContributeOptions,
        key: &dyn KeyScale<C>,
    ) -> Result<Self, CeremonyError> {
        if !secret {
            return Ok(Custody {
                session: None,
                policy: options.memory,
                needed: 0,
                guarded: true,
                progress: ProgressSink::none(),
            });
        }
        let mut custody = Self::open::<C>(options.memory, key, seed.is_guarded())?;
        custody.progress = options.progress.clone();
        let report = custody.report();
        custody.progress.memory(&report);
        custody.judge(&report)?;
        Ok(custody)
    }

    /// Whether there are threads: not for a beacon.
    pub fn is_secret(&self) -> bool {
        self.session.is_some()
    }

    /// `f`, on the threads. It is moved there, so it captures references to what is secret
    /// and never the values, and leaves what it makes in the caller's variables
    /// ([`Session::run`]).
    pub fn run(
        &self,
        f: impl FnOnce() -> Result<(), CeremonyError> + Send,
    ) -> Result<(), CeremonyError> {
        match &self.session {
            Some(s) => s.run(|| f().map_err(Box::new)).map_err(|e| *e),
            None => f(),
        }
    }

    /// The secrets are done with: their memory is zeroed and unlocked, and it is an error if
    /// some of it was refused its lock meanwhile and the policy minds.
    pub fn close(mut self) -> Result<(), CeremonyError> {
        let report = self.report();
        match self.session.take() {
            Some(session) => drop(session),
            None => return Ok(()),
        }
        self.progress.memory(&report);
        self.judge(&report)
    }

    fn report(&self) -> MemoryReport {
        let r = self.session.as_ref().map(Session::report);
        let r = r.unwrap_or_default();
        MemoryReport {
            needed: self.needed,
            locked: r.locked,
            failure: r.reason.or_else(|| {
                (!self.guarded).then(|| "the stream handed in is not in locked memory".into())
            }),
            limit: secmem::lock_limit(),
            swap: secmem::swap_present(),
        }
    }

    fn judge(&self, report: &MemoryReport) -> Result<(), CeremonyError> {
        match report.refused(self.policy) {
            true => Err(CeremonyError::NotLocked(Box::new(report.clone()))),
            false => Ok(()),
        }
    }
}
