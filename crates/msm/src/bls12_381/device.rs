//! The host half the BLS12-381 GPU provers on Metal and CUDA share: what their MSM planner
//! takes from the environment.
//!
//! Both backends' planners used to read their knobs inside `Plan::new`, so a plan's shape
//! could change between two proofs of one process and the planner could not be tested
//! without setting variables. A backend now reads them once, at construction, into an
//! [`MsmTuning`] and plans with that. The names stay each backend's own
//! (`G16_BLS_METAL_*`, `G16_BLS_CUDA_*`), which bench/aws drives.

/// A planner's overrides, each `None` for the measured default. What a value means, and
/// which values a planner accepts, is the planner's: an override it refuses is the same as
/// none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MsmTuning {
    /// The window.
    pub c: Option<u32>,
    /// Entries of one slice of the accumulation, before the planner halves it for width.
    pub slice_len: Option<usize>,
    /// Threads the accumulation is cut to fill.
    pub seg_threads: Option<usize>,
    /// The reduction's lane target.
    pub reduce_threads: Option<usize>,
    /// Entries of every slice one accumulation dispatch runs, where a planner cuts in time.
    pub cut: Option<usize>,
}
