//! Where a long command says how far it is: the [`Progress`] a caller hands in through a
//! step's options, which is told each phase as it starts and the work done as it is done.
//!
//! The work is counted by the chunk, the block or the rayon task, never by the point, from
//! public sizes alone: a contribution reports how many points it has scaled and nothing of
//! what it scaled them by. How any of it is shown is the caller's.

use std::sync::Arc;

use snarkrs_msm::accel::ifft_ladders;

use crate::memory::{MemoryReport, SecretMemory};
use crate::transcript::Digest;
use crate::{CeremonyCurve, CeremonyError, ContributionKind, Group, KeySource};

/// What a command reports to. Phases follow one another and [`Progress::advance`] may come
/// from any thread, several at once, so an implementation wants an atomic behind it.
pub trait Progress: Send + Sync {
    /// The phase `name` starts, and the one before it is over. `total` is all the work it
    /// will report, in units whose only meaning is their share of it, and `None` where that
    /// is not known or the phase reports none.
    fn phase(&self, name: &str, total: Option<u64>);

    /// `work` more of the phase is done.
    fn advance(&self, work: u64);

    /// A line for whoever runs the command, which has nowhere else to go: a block that goes
    /// through a scratch file. On stderr by default.
    fn note(&self, msg: &str) {
        eprintln!("{msg}");
    }

    /// Whether the memory of a contribution's secrets is locked, told before any is drawn and
    /// again once they are gone.
    fn memory(&self, report: &MemoryReport) {
        let _ = report;
    }
}

/// The [`Progress`] a step's options carry, shared so the options stay `Clone`. None by
/// default, which costs a branch a chunk. Two sinks are equal when they are the same one.
#[derive(Clone, Default)]
pub struct ProgressSink(Option<Arc<dyn Progress>>);

impl ProgressSink {
    /// Told to nobody, the default.
    pub const fn none() -> Self {
        Self(None)
    }

    /// Into `progress`, which the caller keeps a handle on.
    pub fn shared<P: Progress + 'static>(progress: Arc<P>) -> Self {
        Self(Some(progress))
    }

    pub(crate) fn phase(&self, name: &str, total: Option<u64>) {
        if let Some(p) = &self.0 {
            p.phase(name, total);
        }
    }

    pub(crate) fn advance(&self, work: u64) {
        if let Some(p) = &self.0 {
            p.advance(work);
        }
    }

    pub(crate) fn note(&self, msg: &str) {
        match &self.0 {
            Some(p) => p.note(msg),
            None => eprintln!("{msg}"),
        }
    }

    pub(crate) fn memory(&self, report: &MemoryReport) {
        if let Some(p) = &self.0 {
            p.memory(report);
        }
    }

    /// The phase [`KeySource::open`] is worth: a beacon's rounds, which are minutes at the
    /// exponents ceremonies use.
    pub(crate) fn open_source(&self, source: &KeySource<'_>) {
        if let KeySource::Beacon { .. } = source {
            self.phase("running the beacon's SHA-256 rounds", None);
        }
    }

    /// The phase that checks a chain of `kinds`, whose beacons' rounds are all of its time.
    pub(crate) fn check_chain(&self, mut kinds: impl Iterator<Item = ContributionKind>) {
        if kinds.any(|k| k == ContributionKind::Beacon) {
            self.phase("recomputing the beacons", None);
        }
    }
}

impl std::fmt::Debug for ProgressSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "ProgressSink"
        } else {
            "ProgressSink(none)"
        })
    }
}

impl PartialEq for ProgressSink {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Eq for ProgressSink {}

/// What a contribution takes past its key, for [`crate::phase1::contribute_with`] and its
/// siblings.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ContributeOptions {
    /// Told how far the contribution is. None by default.
    pub progress: ProgressSink,
    /// What to do when the memory of the secrets cannot be locked: go on, by default.
    pub memory: SecretMemory,
    /// The hash of the state the contribution must build on, as the `contribution_state` of
    /// its command returns it. Another one is refused before a secret is drawn. Any by
    /// default.
    pub expect: Option<Digest>,
}

impl ContributeOptions {
    /// Reporting to `progress`.
    pub fn with_progress(mut self, progress: ProgressSink) -> Self {
        self.progress = progress;
        self
    }

    /// Under `memory` when a secret's memory cannot be locked.
    pub fn with_memory(mut self, memory: SecretMemory) -> Self {
        self.memory = memory;
        self
    }

    /// On the state `hash` names and no other.
    pub fn expecting(mut self, hash: Digest) -> Self {
        self.expect = Some(hash);
        self
    }

    /// Refuse `found` unless it is the state asked for, if one was.
    pub(crate) fn check_state(&self, found: &Digest) -> Result<(), CeremonyError> {
        match &self.expect {
            Some(want) if want != found => Err(CeremonyError::OtherState {
                expected: Box::new(*want),
                found: Box::new(*found),
            }),
            _ => Ok(()),
        }
    }
}

/// What a G2 ladder or addition costs against a G1 one, near enough for a share: 54 us
/// against 28.5 in the group FFT's batches on an M2 Max.
pub(crate) const G2_WORK: u64 = 2;

/// `n` points' worth of work in a group.
pub(crate) fn point_work(n: usize, g2: bool) -> u64 {
    n as u64 * if g2 { G2_WORK } else { 1 }
}

/// [`point_work`] of `n` points of `G`.
pub(crate) fn work_of<C: CeremonyCurve, G: Group<C>>(n: usize) -> u64 {
    point_work(n, G::SG == C::SG2)
}

/// A sink and the group whose work it is told, for a group FFT: ladders in, [`point_work`]'
/// units out.
#[derive(Clone, Copy)]
pub(crate) struct Meter<'a> {
    pub sink: &'a ProgressSink,
    pub g2: bool,
}

impl Meter<'_> {
    /// `ladders` more are done.
    pub fn add(&self, ladders: u64) {
        self.sink
            .advance(ladders * if self.g2 { G2_WORK } else { 1 });
    }

    /// The whole transform of a block of `n` is done.
    pub fn block(&self, n: usize) {
        self.add(ifft_ladders(n));
    }
}

/// The work of `prepare phase2` at `power`, as [`Meter`]s count it: every block of tau in
/// G1, one power further than the rest, of tau in G2, and of alpha tau and beta tau.
pub(crate) fn prepare_work(power: u32) -> u64 {
    let section = |top: u32| (0..=top).map(|p| ifft_ladders(1 << p)).sum::<u64>();
    section(power + 1) + (2 + G2_WORK) * section(power)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinks_are_equal_when_they_are_the_same() {
        struct Quiet;
        impl Progress for Quiet {
            fn phase(&self, _: &str, _: Option<u64>) {}
            fn advance(&self, _: u64) {}
        }
        let quiet = Arc::new(Quiet);
        let a = ProgressSink::shared(quiet.clone());
        assert_eq!(a, a.clone());
        assert_eq!(a, ProgressSink::shared(quiet));
        assert_ne!(a, ProgressSink::shared(Arc::new(Quiet)));
        assert_ne!(a, ProgressSink::default());
        assert_eq!(ProgressSink::default(), ProgressSink::default());
    }
}
