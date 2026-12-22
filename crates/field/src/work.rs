//! Whether an MSM's cost may depend on the scalar values: the one policy type every MSM, CPU
//! or device, on either curve, is planned under. What each variant does on a backend is
//! said where that backend re-exports it.

/// Whether an MSM's cost may depend on the scalar values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Work {
    /// No scalar is classified or skipped, so the schedule, every allocation and the number
    /// of additions follow the key (the scalar count, and which bases are at infinity) and
    /// not the witness. That closes the channel of "Remote Side-Channel Attacks on
    /// Anonymous Transactions" (USENIX Security 2020), which recovered Zcash witness
    /// sparsity from proving time. Not constant time in the strict sense: which bucket a
    /// digit names still follows its value, as in every Pippenger.
    Constant,
    /// Zero scalars and digits are skipped and the plan is sized for the rest, so running
    /// time and allocation size follow how many witness entries are zero (or one).
    #[default]
    Variable,
}
