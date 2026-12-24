//! What the GPU backends that run B in G2 partly on the CPU share about the split: the
//! cell a share lives in and, for BN254 on Metal and wgpu, the law that steers it.
//!
//! Each backend keeps its own law where the laws differ: BLS12-381 on Metal and CUDA move
//! a permille by the two sides' times, wgpu's BLS12-381 solves for the split from the
//! device's fixed time. BN254 on Metal and on wgpu move the same aim by the same rule,
//! [`G2Aim`], with their own [`G2Law`].
//!
//! [`G2Aim`]: crate::g2_split::G2Aim
//! [`G2Law`]: crate::g2_split::G2Law

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use snarkrs_field::Work;

/// A backend's split of B in G2, in the backend's own unit (bases, permille, or a fraction
/// as `f64` bits), and whether a pin holds it where it is.
#[derive(Debug)]
pub struct G2Share {
    value: AtomicU64,
    pinned: AtomicBool,
}

impl G2Share {
    pub fn new(value: u64, pinned: bool) -> Self {
        Self {
            value: AtomicU64::new(value),
            pinned: AtomicBool::new(pinned),
        }
    }

    pub fn get(&self) -> u64 {
        self.value.load(Ordering::Relaxed)
    }

    pub fn set(&self, value: u64) {
        self.value.store(value, Ordering::Relaxed);
    }

    /// `Some` holds the share at that value, `None` hands it back to the steering from
    /// where it is.
    pub fn pin(&self, value: Option<u64>) {
        if let Some(v) = value {
            self.set(v);
        }
        self.pinned.store(value.is_some(), Ordering::Relaxed);
    }

    pub fn pinned(&self) -> bool {
        self.pinned.load(Ordering::Relaxed)
    }

    /// Whether a proof may move the share: not when it is pinned, and never under
    /// [`Work::Constant`], since the clock it steers by follows the witness.
    pub fn steers(&self, work: Work) -> bool {
        !self.pinned() && work == Work::Variable
    }
}

/// A share pinned in thousandths by `var`, at most 1000; `None` when it is unset or does
/// not parse.
pub fn permille_from_env(var: &str) -> Option<u32> {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .map(|v| v.min(1000))
}

/// How long after the device's last result the CPU side finished, in seconds, negative
/// when it finished first.
pub fn late(done: Instant, gpu_done: Instant) -> f64 {
    if done >= gpu_done {
        done.duration_since(gpu_done).as_secs_f64()
    } else {
        -gpu_done.duration_since(done).as_secs_f64()
    }
}

/// The constants of [`G2Aim`]'s rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct G2Law {
    /// How much of the query one proof moves the aim by, per unit of `late`.
    pub gain: f64,
    /// The most `late` one proof is taken at, either way.
    pub clamp: f64,
    /// The `late` under which a proof counts as even; 0 for none.
    pub dead: f64,
    /// Steps of the share across what the device may take.
    pub grid: usize,
}

/// Where a BN254 split is: the share it aims at, in bases and before the grid, and how
/// late the CPU side was in the proof before, as [`Self::after`] takes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct G2Aim {
    pub law: G2Law,
    pub at: f64,
    pub late: f64,
}

impl G2Aim {
    /// No share, and no proof before.
    pub fn new(law: G2Law) -> Self {
        Self {
            law,
            at: 0.0,
            late: 0.0,
        }
    }

    /// The aim after one more proof over `n` bases, of which the device may take `len`:
    /// `late` is how long after the device's last result the CPU side finished, over how
    /// long that side ran.
    ///
    /// It moves only when this proof and the one before agree on which of the two
    /// finished last, by [`G2Law::gain`] of `n` per unit of `late` and by no more than
    /// [`G2Law::clamp`] of it, so that one proof another process held up moves it no
    /// further than an ordinary late one. A proof within [`G2Law::dead`] of even counts
    /// as even.
    pub fn after(self, n: usize, len: usize, late: f64) -> Self {
        let law = self.law;
        let late = if late.abs() < law.dead { 0.0 } else { late };
        let at = if late * self.late > 0.0 {
            let step = late.clamp(-law.clamp, law.clamp);
            (self.at + law.gain * n as f64 * step).clamp(0.0, len as f64)
        } else {
            self.at
        };
        Self { law, at, late }
    }

    /// The share the aim gives, in bases: on [`G2Law::grid`]'s steps across `len`.
    pub fn share(&self, len: usize) -> usize {
        let grid = (len / self.law.grid).max(1);
        ((self.at / grid as f64).round() as usize * grid).min(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAW: G2Law = G2Law {
        gain: 0.2,
        clamp: 0.08,
        dead: 0.0,
        grid: 32,
    };

    #[test]
    fn a_pinned_share_does_not_steer_and_constant_work_never_does() {
        let s = G2Share::new(7, false);
        assert!(s.steers(Work::Variable));
        assert!(!s.steers(Work::Constant));
        s.pin(Some(300));
        assert_eq!((s.get(), s.steers(Work::Variable)), (300, false));
        s.pin(None);
        assert_eq!((s.get(), s.steers(Work::Variable)), (300, true));
    }

    #[test]
    fn the_aim_moves_only_on_two_agreeing_proofs_and_stays_inside() {
        let aim = |at: f64, late: f64| G2Aim { law: LAW, at, late };
        assert_eq!(G2Aim::new(LAW).after(1000, 250, 0.05), aim(0.0, 0.05));
        assert_eq!(
            aim(0.0, 0.05).after(1000, 250, 0.05).at,
            0.2 * 1000.0 * 0.05
        );
        assert_eq!(aim(249.0, 0.05).after(1000, 250, 0.05).at, 250.0);
        let dead = G2Aim {
            law: G2Law { dead: 0.1, ..LAW },
            at: 50.0,
            late: 0.15,
        };
        assert_eq!(dead.after(1000, 1000, 0.05).late, 0.0);
        assert_eq!(aim(100.0, 0.0).share(250), 98);
        assert_eq!(aim(250.0, 0.0).share(250), 250);
        assert_eq!(aim(3.0, 0.0).share(20), 3);
    }
}
