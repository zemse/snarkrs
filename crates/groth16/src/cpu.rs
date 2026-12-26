//! The CPU backend: composes `snarkrs-ntt` and `snarkrs-msm` into stages 0-9.
//!
//! One circuit, [`CpuCircuit`], proves on both curves: stage 0, the transforms' skeleton,
//! stage 4, gnark's coefficients and the five entry points are written once here, and
//! [`CpuCurve`] carries what differs per curve, the NTT plan, the MSM bases and their
//! precomputes. BN254's MSM layout is in this file and BLS12-381's in [`crate::bls_cpu`].

// Not `std::time`: `Instant::now()` compiles for wasm32-unknown-unknown and then panics at
// run time, and this backend is on the browser's path too, as the single-threaded wasm CPU
// prover that separates what the GPU contributes from what snarkjs' 12 workers do. web-time
// is a re-export of `std::time` on every other target, so no native number changes.
use web_time::Instant;

use crate::{
    Backend, Groth16Curve, HPoly, MsmOutputs, MsmSplit, PreparedCircuit, ProveError, StageTimings,
};
use rayon::prelude::*;
use snarkrs_field::pages::huge;
use snarkrs_field::raw::{RawField, RawFr};
use snarkrs_field::*;
use snarkrs_formats::{HBasis, Matrix, ProvingKey};
use snarkrs_msm::{
    CpuMsm, Groups, MsmBackend, PackedG1, PackedG2, ShiftedBases, ShiftedG1, ShiftedG2,
};
use snarkrs_ntt::{CosetPlan, CpuNtt};
use std::marker::PhantomData;

/// The tuned CPU backend on curve `C`, BN254 unless named.
///
/// No pool size of its own: the NTT and MSM crates both size their task counts against
/// the global rayon pool, so a knob here would describe a pool nobody uses. Set
/// `RAYON_NUM_THREADS` or build a `ThreadPoolBuilder` instead.
#[derive(Clone, Copy, Debug)]
pub struct CpuBackend<C: CpuCurve = Bn254> {
    work: Work,
    shifted: bool,
    curve: PhantomData<fn() -> C>,
}

impl<C: CpuCurve> Default for CpuBackend<C> {
    fn default() -> Self {
        Self {
            work: Work::Variable,
            shifted: false,
            curve: PhantomData,
        }
    }
}

impl<C: CpuCurve> CpuBackend<C> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Precompute per-window shifted copies of the MSM bases at prepare, as many as the
    /// memory free at the time allows, so it is for a circuit that proves many times.
    ///
    /// On BN254 every query may get one: each MSM it covers runs 12-15% faster, and prepare
    /// takes seconds instead of milliseconds (about 4.5 s on js_16x16_d32, M2 Max).
    /// `G16_MSM_SHIFTED` overrides it either way.
    ///
    /// On BLS12-381 only the H query does (`snarkrs_msm::bls12_381::ShiftedBases`): H's MSM
    /// then runs a fifth faster, a proof 8 to 9%, and prepare takes 1.9 s instead of 40 ms
    /// at 2^18 constraints (M2 Max), for 360 MiB. `G16_BLS_MSM_SHIFTED` overrides it either
    /// way.
    ///
    /// Either variable is `0` off, `auto` sized to free memory, `1` built whatever is free,
    /// a number a limit in MiB. Neither builds anything where the x86 IFMA fill runs, which
    /// never reads the tables.
    pub fn with_shifted_bases(mut self) -> Self {
        self.shifted = true;
        self
    }

    /// Stage 0 and the MSMs with no zero or one shortcut, so proving time does not reveal
    /// how many witness entries are zero or one. The same proof as [`Self::new`]. On BN254
    /// from 2.5% slower on a dense circuit to 4x on a bit-heavy one; see
    /// `snarkrs_msm::CpuMsm::constant_work` and `snarkrs_msm::bls12_381::Work`.
    pub fn constant_work() -> Self {
        Self {
            work: Work::Constant,
            ..Self::default()
        }
    }
}

impl<C: CpuCurve> Backend<C> for CpuBackend<C> {
    fn name(&self) -> &'static str {
        C::NAME
    }
    fn prepare(&self, pk: ProvingKey<C>) -> Result<Box<dyn PreparedCircuit<C>>, ProveError> {
        let circuit = stages::stage("prepare the key", || CpuCircuit::new(pk))?;
        Ok(self.finish(circuit))
    }
}

impl<C: CpuCurve> CpuBackend<C> {
    /// `circuit` under this backend's options, with its precomputes.
    pub(crate) fn finish(&self, mut circuit: CpuCircuit<C>) -> Box<dyn PreparedCircuit<C>> {
        circuit.work = self.work;
        let fallback = if self.shifted {
            MemPolicy::Auto
        } else {
            MemPolicy::Off
        };
        let policy = MemPolicy::from_env(C::SHIFTED_VAR).unwrap_or(fallback);
        C::precompute(&mut circuit, policy);
        Box::new(circuit)
    }
}

/// A curve [`CpuCircuit`] proves on, BN254 and BLS12-381. Sealed: what differs per curve
/// is in a crate-private supertrait.
#[allow(private_bounds)]
pub trait CpuCurve: strategy::Strategy {}

impl CpuCurve for Bn254 {}

/// What [`CpuCircuit`] leaves to its curve. Every hook is called once per stage group,
/// never per element, and is monomorphised; stage 0 and stage 4 run on [`Strategy::Raw`],
/// whose arithmetic is inlined.
pub(crate) mod strategy {
    use super::*;

    /// Stages 1-3 on one vector: evaluations on the domain to evaluations on the proving
    /// coset, in place.
    pub(crate) trait CosetTransform<F>: Sync {
        fn intt_coset_ntt(&self, v: &mut [F]);
    }

    pub(crate) trait Strategy: Groth16Curve {
        /// The backend's name in its errors.
        const NAME: &'static str;
        /// `1` forces the grouped witness MSMs on, `0` off.
        const GROUP_VAR: &'static str;
        /// Overrides [`CpuBackend::with_shifted_bases`].
        const SHIFTED_VAR: &'static str;

        /// The scalar field on its Montgomery limbs.
        type Raw: RawField;
        fn raw(x: &Self::ScalarField) -> Self::Raw;
        fn fr(x: Self::Raw) -> Self::ScalarField;

        /// The transform state kept for the life of the circuit.
        type Ntt: Send + Sync;
        /// Stages 1-3 for one proof, from [`Self::plan`].
        type Plan<'a>: CosetTransform<Self::ScalarField>;
        /// Every query in this curve's MSM layout, and its precomputes.
        type Bases: Send + Sync;
        /// The witness by value, for the grouped MSMs.
        type Groups;

        /// The transform state and the bases for `pk` on `domain`, whose proving coset is
        /// `shift`: `pk`'s query vectors move into the bases, and a query of the wrong
        /// length may be refused here.
        fn prepare(
            pk: &mut ProvingKey<Self>,
            domain: &Domain<Self>,
            shift: Self::ScalarField,
        ) -> Result<(Self::Ntt, Self::Bases), ProveError>;
        /// The per-key precomputes, sized by `policy`, once `work` is set.
        fn precompute(c: &mut CpuCircuit<Self>, policy: MemPolicy)
        where
            Self: CpuCurve;
        fn plan(c: &CpuCircuit<Self>) -> Self::Plan<'_>
        where
            Self: CpuCurve;
        /// `A*B - C` on the odd coset, in place, to the coefficients gnark's `pk.G1.Z` is a
        /// basis for, in bit-reversed order, up to a constant [`Self::msms_owned`] takes out.
        fn gnark_coefficients(c: &CpuCircuit<Self>, h: &mut [Self::ScalarField])
        where
            Self: CpuCurve;

        /// Whether the bases allow the grouped MSMs at all.
        fn groupable(c: &CpuCircuit<Self>) -> bool
        where
            Self: CpuCurve;
        fn groups_of(
            witness: &[Self::ScalarField],
            worth: impl Fn(usize, usize) -> bool,
        ) -> Option<Self::Groups>;

        /// Room behind H for the private witness, if the owned MSMs put it there: in
        /// [`PreparedCircuit::h_and_msms`], or with `rows` in
        /// [`PreparedCircuit::h_and_msms_from_rows`].
        fn merge_room(c: &CpuCircuit<Self>, rows: bool) -> Option<usize>
        where
            Self: CpuCurve;
        /// Stages 5-9 with H borrowed, [`PreparedCircuit::msms`].
        fn msms(
            c: &CpuCircuit<Self>,
            witness: &[Self::ScalarField],
            h: &[Self::ScalarField],
            t: &mut StageTimings,
        ) -> Result<MsmOutputs<Self>, ProveError>
        where
            Self: CpuCurve;
        /// Stages 5-9 with H owned, which `merge` says has [`Self::merge_room`]'s room, and
        /// `rows` that it came from the caller's rows.
        fn msms_owned(
            c: &CpuCircuit<Self>,
            witness: &[Self::ScalarField],
            h: &mut Vec<Self::ScalarField>,
            merge: bool,
            rows: bool,
            t: &mut StageTimings,
        ) -> Result<MsmOutputs<Self>, ProveError>
        where
            Self: CpuCurve;
    }
}

use strategy::{CosetTransform, Strategy};

/// A key prepared by [`CpuBackend`]: the coefficients, the
/// transform state and the queries in the curve's MSM layout. The key's own `h_query` and
/// `l_query` move into the bases, so [`PreparedCircuit::key`] returns them empty (on
/// BLS12-381 every query, dropped once copied into the GLV layout). The CPU keeps the host
/// key: gather and MSMs read its coefficient and query vectors per proof, and on BN254
/// [`CpuCircuit::h_query`] and [`CpuCircuit::l_query`] read the two it moved.
pub struct CpuCircuit<C: CpuCurve> {
    pub(crate) pk: ProvingKey<C>,
    pub(crate) domain: Domain<C>,
    /// One instance for the life of the circuit: rebuilding the tables would cost more
    /// than the transforms.
    pub(crate) ntt: C::Ntt,
    pub(crate) bases: C::Bases,
    /// The H query's length, where L starts in a joined H and L.
    pub(crate) h_len: usize,
    /// Stage 0 multiplies every term, with no zero or one shortcut, as Metal's gather does
    /// under `Work::Constant`, and the MSMs plan under it too.
    pub(crate) work: Work,
    /// The grouped witness MSMs forced on or off, [`Strategy::GROUP_VAR`] read when the
    /// circuit is built; `None` leaves it to [`worth_grouping`]. Never on under constant
    /// work.
    pub(crate) group: Option<bool>,
}

/// A `1` or `0` in `var` forcing a knob on or off, read once when a circuit is built rather
/// than on every proof, so a test that sets one builds a circuit after it.
fn forced(var: &str) -> Option<bool> {
    match std::env::var(var).as_deref() {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    }
}

/// Whether `groups` values over `members` witness entries make the grouped MSMs the cheaper
/// ones: at most four groups to five members, and never with no members. The members are
/// the entries that are not zero or one on BN254 and the nonzero ones on BLS12-381.
///
/// On BN254 a plain MSM is an addition a window a member, 17 to 20 of them, and a grouped
/// one an addition a member and those windows a group, but its bases are read out of order
/// and L leaves H's windows. On an M2 Max the four are level at 19 groups to 20 members from
/// 10,194 members to 140,824 and at 17 to 20 at 3,373, alone (`examples/msm_shape.rs`,
/// `SHARES`).
///
/// On BLS12-381 a plain MSM is about 19 batched additions a member (two GLV halves over nine
/// or ten windows) and a grouped one an addition a member and 19 a group, but its bases are
/// read out of order and L leaves H's windows. On an M2 Max the four are level at nine
/// groups to ten members, alone, from 3,373 members to 140,824, and L beside H is 3% of
/// them.
pub(crate) fn worth_grouping(members: usize, groups: usize) -> bool {
    members > 0 && 5 * (members - groups) >= members
}

/// How much memory a per-key precompute may take, from [`CpuBackend::with_shifted_bases`],
/// `G16_MSM_SHIFTED`, `G16_MSM_PACKED` or BLS12-381's `G16_BLS_MSM_SHIFTED` and
/// `G16_BLS_GLV_IMAGES`: none, as much as the memory free allows ([`spare_after`]), or up to
/// a byte count (everything, for `1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemPolicy {
    Off,
    Auto,
    Limit(usize),
}

impl MemPolicy {
    /// `None` when `var` is unset or unreadable, which leaves the backend's choice.
    pub(crate) fn from_env(var: &str) -> Option<Self> {
        Self::parse(&std::env::var(var).ok()?)
    }

    /// `0` or `off`, `auto`, `1` or `on`, or a limit in MiB.
    fn parse(v: &str) -> Option<Self> {
        Some(match v.trim() {
            "0" | "off" => MemPolicy::Off,
            "auto" => MemPolicy::Auto,
            "1" | "on" => MemPolicy::Limit(usize::MAX),
            mib => MemPolicy::Limit(mib.parse::<usize>().ok()?.saturating_mul(1 << 20)),
        })
    }

    /// The bytes to spend, `unknown` where [`spare_memory`] cannot tell; `None` for off.
    fn budget(self, circuit: &CpuCircuit<Bn254>, unknown: usize) -> Option<usize> {
        match self {
            MemPolicy::Off => None,
            MemPolicy::Auto => Some(spare_memory(circuit).unwrap_or(unknown)),
            MemPolicy::Limit(b) => Some(b),
        }
    }
}

/// What a per-key precompute may take without pushing the machine into swap, for a key
/// whose proof's working set is `working` bytes: the memory free now, the key and anything
/// built before already counted out of it, less that working set and a fifth of physical
/// memory as margin for everything else. `None` where the platform does not say.
pub(crate) fn spare_after(working: u64) -> Option<usize> {
    let (total, free) = (
        snarkrs_formats::memory::total()?,
        snarkrs_formats::memory::available()?,
    );
    Some(free.saturating_sub(working + total / 5) as usize)
}

/// Which of the four queries, H and L together, A, B in G2 and B in G1, get a build of
/// `bytes[i]`: in that order, each if it fits what the ones before left of `budget`. A
/// zero is a query with nothing to build.
pub(crate) fn pick(bytes: [usize; 4], mut budget: usize) -> [bool; 4] {
    bytes.map(|b| {
        let fits = b > 0 && b <= budget;
        if fits {
            budget -= b;
        }
        fits
    })
}

/// Stage 0's A, B and C.
type Abc<F> = (Vec<F>, Vec<F>, Vec<F>);

impl<C: CpuCurve> CpuCircuit<C> {
    /// Public alongside [`CpuCircuit::gather`], and for the same reason: a GPU backend
    /// testing one stage in isolation needs the CPU circuit as a concrete type, and
    /// `Backend::prepare` hands back a `Box<dyn PreparedCircuit>` that has no stage 0 on it.
    /// A prover still goes through `prepare`.
    pub fn new(pk: ProvingKey<C>) -> Result<Self, ProveError> {
        let h_len = pk.h_query.len();
        Self::build(pk, h_len, C::prepare)
    }

    /// The circuit of `pk`, whose H query holds `h_len` bases, on what `prepare` makes of it
    /// ([`Strategy::prepare`]).
    pub(crate) fn build(
        mut pk: ProvingKey<C>,
        h_len: usize,
        prepare: impl FnOnce(
            &mut ProvingKey<C>,
            &Domain<C>,
            C::ScalarField,
        ) -> Result<(C::Ntt, C::Bases), ProveError>,
    ) -> Result<Self, ProveError> {
        let bad = |reason: String| ProveError::Backend {
            backend: C::NAME,
            reason,
        };

        // A gnark key's queries are Lagrange bases over gnark-crypto's domain, which on
        // BN254 is snarkjs' and on BLS12-381 another root's.
        let gnark = pk.h_basis == HBasis::GnarkBitReversed;
        let domain = if gnark {
            Domain::<C>::gnark(pk.domain_size)
        } else {
            Domain::<C>::new(pk.domain_size)
        }
        .map_err(|e| bad(e.to_string()))?;
        // The CSR rows are indexed by evaluation point, so a domain that rounded up would
        // silently shorten every gather. Better to refuse the key than to prove garbage.
        if domain.size() != pk.domain_size {
            return Err(bad(format!(
                "domain size {} is not a power of two",
                pk.domain_size
            )));
        }

        // See `Domain::proving_coset_shift` for why this shift and not another.
        let shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;

        // A gnark key's matrices stay in gnark's R1CS: its stage 0 is the caller's A.w and
        // B.w, through `h_and_msms_from_rows`, and `compute_h` refuses it before a gather.
        if !gnark {
            stages::stage("check the coefficients", || {
                pk.coeffs.check_structure(domain.size(), pk.n_vars)
            })
            .map_err(|e| bad(e.to_string()))?;
        }

        // `msms` slices the private witness as `witness[n_public + 1..]`, which past
        // `n_vars` is a panic and not an error, and the workspace release profile's
        // `panic = "abort"` turns that into a SIGABRT that takes every other in-flight
        // proof with it. The three GPU backends refuse such a key in their own `new`;
        // so does this one.
        if pk.n_vars.checked_sub(pk.n_public + 1).is_none() {
            return Err(bad(format!(
                "n_public {} exceeds n_vars {}",
                pk.n_public, pk.n_vars
            )));
        }

        let (ntt, bases) = prepare(&mut pk, &domain, shift)?;
        Ok(Self {
            pk,
            domain,
            ntt,
            bases,
            h_len,
            work: Work::Variable,
            group: forced(C::GROUP_VAR),
        })
    }

    /// A [`ProveError::Backend`] of this backend.
    pub(crate) fn bad(&self, reason: String) -> ProveError {
        ProveError::Backend {
            backend: C::NAME,
            reason,
        }
    }

    /// The witness by value, if its MSMs are to run grouped: not under constant work,
    /// where what the grouping does is the witness's, nor where the bases cannot take it.
    pub(crate) fn groups(&self, witness: &[C::ScalarField]) -> Option<C::Groups> {
        if self.work == Work::Constant || self.group == Some(false) || !C::groupable(self) {
            return None;
        }
        C::groups_of(witness, |members, groups| {
            self.group == Some(true) || worth_grouping(members, groups)
        })
    }

    /// Stage 0 for one matrix: `out[c] = sum over CSR row c of value * witness[signal]`.
    ///
    /// A gather rather than snarkjs' scatter. The CSR sort in `snarkrs-formats` is what buys
    /// this: rows are disjoint, so the loop is embarrassingly parallel with no atomics.
    ///
    /// Public because it is the oracle every GPU backend's stage 0 is checked against, and
    /// `compute_h` folds stages 0 to 4 together so it cannot serve as one. A backend that
    /// only compares the final `H` can pass with a gather that is wrong and a transform
    /// that is wrong in the opposite direction, which is not a hypothetical: the two are
    /// developed in separate units here.
    ///
    /// # Panics
    ///
    /// If `m` is not 0 (A) or 1 (B). There are only two matrices in a zkey: snarkjs filters
    /// the C matrix out of section 4 before writing it, which is why stage 0 computes C
    /// rather than gathering it.
    pub fn gather(&self, matrix: Matrix, witness: &[C::ScalarField]) -> Vec<C::ScalarField> {
        let mul = |v: C::Raw, w: C::Raw| v.mul(w);
        (0..self.domain.size())
            .into_par_iter()
            .map(|c| C::fr(self.row(matrix, witness, c, &mul)))
            .collect()
    }

    /// Stage 0 whole: both gathers and `C = A*B` in one pass over the rows, so C is
    /// computed while the row's A and B are still in registers instead of in a third
    /// sweep that reads both vectors back.
    ///
    /// `a` gets room for `spare` more elements, which is where `h_and_msms` puts the
    /// private witness behind H.
    pub(crate) fn gather_abc(
        &self,
        witness: &[C::ScalarField],
        mul: impl Fn(C::Raw, C::Raw) -> C::Raw + Sync,
        spare: usize,
    ) -> Abc<C::ScalarField> {
        let n = self.domain.size();
        let (mut a, mut b, mut c) = (
            huge(Vec::with_capacity(n + spare)),
            huge(Vec::with_capacity(n)),
            huge(Vec::with_capacity(n)),
        );
        a.spare_capacity_mut()[..n]
            .par_iter_mut()
            .zip(b.spare_capacity_mut()[..n].par_iter_mut())
            .zip(c.spare_capacity_mut()[..n].par_iter_mut())
            .enumerate()
            .for_each(|(r, ((x, y), z))| {
                let p = self.row(Matrix::A, witness, r, &mul);
                let q = self.row(Matrix::B, witness, r, &mul);
                x.write(C::fr(p));
                y.write(C::fr(q));
                z.write(C::fr(p.mul(q)));
            });
        // SAFETY: the loop above wrote every one of the first `n` slots of all three.
        unsafe {
            a.set_len(n);
            b.set_len(n);
            c.set_len(n);
        }
        (a, b, c)
    }

    /// Row `c` of `matrix` times the witness, with `mul` for the terms that need a
    /// multiply.
    #[inline(always)]
    fn row(
        &self,
        matrix: Matrix,
        witness: &[C::ScalarField],
        c: usize,
        mul: &impl Fn(C::Raw, C::Raw) -> C::Raw,
    ) -> C::Raw {
        let m = matrix.index();
        let coeffs = &self.pk.coeffs;
        let lo = coeffs.row_ptr[m][c] as usize;
        let hi = coeffs.row_ptr[m][c + 1] as usize;
        let signal = &coeffs.signal[m][lo..hi];
        let value_id = &coeffs.value_id[m][lo..hi];
        let values = &coeffs.values;
        let mut acc = C::Raw::ZERO;
        for (&s, &v) in signal.iter().zip(value_id) {
            // Most witness values on the profiled circuits are bits (an audit of matrix A
            // found only 27,776 of its 225,290 nonzeros touch a witness value that is
            // neither 0 nor 1), and a limb compare is far cheaper than the Montgomery
            // multiply it skips. Exact either way: adding zero and multiplying by one are
            // both bit-identical to the slow path. Off under constant work, where the skip
            // is the leak.
            let w = C::raw(&witness[s as usize]);
            let v = C::raw(&values[v as usize]);
            if self.work == Work::Variable {
                if w.is_zero() {
                    continue;
                }
                if w == C::Raw::ONE {
                    acc = acc.add(v);
                    continue;
                }
            }
            acc = acc.add(mul(v, w));
        }
        acc
    }

    /// [`PreparedCircuit::compute_h`], H's buffer with room for `spare` more elements.
    fn compute_h_with(
        &self,
        witness: &[C::ScalarField],
        t: &mut StageTimings,
        spare: usize,
    ) -> Result<HPoly<C>, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;

        // Stage 0. There is no C matrix in the zkey: snarkjs' buildABC1 fills C by
        // multiplying the A and B evaluations pointwise, which is exact because the R1CS
        // constraint *is* a*b = c, so on the domain the C evaluations are that product.
        let start = Instant::now();
        let (a, b, c) = stage!(
            "s0 gather A and B, C = A*B",
            self.gather_abc(witness, |v, w| v.mul(w), spare)
        );
        t.gather_us += start.elapsed().as_micros() as u64;

        Ok(HPoly::Host(self.coset_h(a, b, c, t)))
    }

    /// Stages 1-4 on stage 0's three vectors, `H` on the odd coset into `a`'s buffer.
    fn coset_h(
        &self,
        mut a: Vec<C::ScalarField>,
        mut b: Vec<C::ScalarField>,
        mut c: Vec<C::ScalarField>,
        t: &mut StageTimings,
    ) -> Vec<C::ScalarField> {
        // Stages 1-3, three vectors through iNTT -> coset shift -> NTT, concurrently.
        // The previous shape ran them one after another on the grounds that each
        // transform is already internally parallel and the three would fight for the
        // pool. Measured, that claim was wrong: one transform only scales 6.1-6.8x on
        // 12 cores, so sequential left a third of the machine idle, and running the
        // three at once takes stages 1-3 from 12.4 to 10.2 ms at 2^16 and from 23.9 to
        // 20.6 at 2^17 (csp warm medians, same session).
        //
        // The plan is built (or looked up) once before fanning out, so the three never
        // race to build the same tables.
        //
        // The three windows below overlap, like the MSM annotations. `ntt_us` takes the
        // whole wall-clock window, coset shift included, so from here `pointwise_us`
        // covers stage 4 only.
        let start = Instant::now();
        let plan = C::plan(self);
        let pipeline = |v: &mut [C::ScalarField]| plan.intt_coset_ntt(v);
        rayon::join(
            || stage!("s1-3 A: iNTT, coset, NTT", pipeline(&mut a)),
            || {
                rayon::join(
                    || stage!("s1-3 B: iNTT, coset, NTT", pipeline(&mut b)),
                    || stage!("s1-3 C: iNTT, coset, NTT", pipeline(&mut c)),
                )
            },
        );
        t.ntt_us += start.elapsed().as_micros() as u64;

        // Stage 4. No division by Z. snarkjs' `joinABC` computes exactly `a*b - c` and
        // feeds it straight to the H multiexp, because the Z division is folded into the
        // section 9 bases at setup: they are the odd Lagrange polynomials of the 2n
        // domain, and P = A*B - C vanishes on the even points (those are the constraint
        // rows), so `sum_i P(inc^(2i+1)) * hExps[i]` already equals `[P(tau)]_1`, which
        // is `[H(tau) * Z(tau)]_1`. Dividing here as well would double-count the Z.
        let start = Instant::now();
        // In place into `a`: a fourth `collect` here would spend most of the stage on
        // allocation and first-touch page faults, not on the n multiplies it exists for.
        stage!(
            "s4 H = A*B - C",
            a.par_iter_mut()
                .zip(b.par_iter())
                .zip(c.par_iter())
                .for_each(|((x, y), z)| {
                    let (x0, y, z) = (C::raw(x), C::raw(y), C::raw(z));
                    *x = C::fr(x0.mul(y).sub(z));
                })
        );
        t.pointwise_us += start.elapsed().as_micros() as u64;

        // `b` and `c` are witness images too. `a` is now `H` and is zeroed when that drops.
        snarkrs_field::wipe::scrub_slice(&mut b);
        snarkrs_field::wipe::scrub_slice(&mut c);
        a
    }

    /// `A*B - C` on the odd coset, in place, to what gnark's `pk.G1.Z` is a basis for: the
    /// coefficients of `(A*B - C) / t`, in bit-reversed order, up to the constant
    /// [`Strategy::gnark_coefficients`] leaves for stage 9, the last of them checked zero and
    /// dropped.
    ///
    /// On the odd coset `t(x) = x^n - 1 = -1 - 1 = -2`, so dividing by `t` there is a
    /// constant. A polynomial's coefficients do not depend on which coset it was evaluated
    /// on, so this coset and gnark's (its multiplicative generator) agree on them. The
    /// decimation-in-frequency inverse leaves them in bit-reversed order, the order gnark's
    /// `computeH` leaves them in and `pk.G1.Z` is laid out for.
    fn to_gnark_coefficients(&self, h: &mut Vec<C::ScalarField>) -> Result<(), ProveError> {
        C::gnark_coefficients(self, h);
        // `bitrev(n - 1) = n - 1`, so the last slot is coefficient `n - 1`. `A*B - C` has
        // degree at most `2n - 2` and vanishes on the domain, so its quotient by `t` has
        // degree at most `n - 2`. C is `A*B` on the rows by construction, so this holds for
        // any witness at all: a nonzero here is the arithmetic above gone wrong, which is
        // what it is cheap enough to check for.
        let n = h.len();
        if !h[n - 1].is_zero() {
            return Err(self.bad(format!(
                "H has a nonzero coefficient {}, so the quotient by the vanishing polynomial \
                 is not exact",
                n - 1
            )));
        }
        h.truncate(n - 1);
        Ok(())
    }
}

impl<C: CpuCurve> PreparedCircuit<C> for CpuCircuit<C> {
    fn backend_name(&self) -> &'static str {
        C::NAME
    }
    fn n_vars(&self) -> usize {
        self.pk.n_vars
    }
    fn n_public(&self) -> usize {
        self.pk.n_public
    }
    fn domain_size(&self) -> usize {
        self.domain.size()
    }
    fn key(&self) -> &ProvingKey<C> {
        &self.pk
    }

    fn compute_h(
        &self,
        witness: &[C::ScalarField],
        t: &mut StageTimings,
    ) -> Result<HPoly<C>, ProveError> {
        self.compute_h_with(witness, t, 0)
    }

    fn msms(
        &self,
        witness: &[C::ScalarField],
        h: &HPoly<C>,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<C>, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;
        // The CPU backend has nowhere else to keep H, so a device handle here can only
        // have come from another backend and there is nothing sane to do with it.
        let h = h
            .to_host()
            .ok_or_else(|| self.bad("compute_h output came from another backend".to_string()))?;
        C::msms(self, witness, h, t)
    }

    /// Stages 0-9 with `H` owned here, so stage 9 converts it in place rather than holding
    /// a standard-form copy beside it for the whole MSM: 64 MiB on a 2^21 domain. What is
    /// left in the buffer is still witness-derived, and the `HPoly` scrubs it on drop.
    ///
    /// Where the curve merges them, stages 8 and 9 are one MSM, over H's bases then L's
    /// with the private witness copied in behind H, and `l_g1` carries their sum with `h_g1`
    /// zero: assembly only adds them. One Pippenger over both pays one set of bucket
    /// reductions instead of two and sizes its window on the combined count.
    fn h_and_msms(
        &self,
        witness: &[C::ScalarField],
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<C>, ProveError> {
        let merge = C::merge_room(self, false);
        let mut h = stage!(
            "stages 0-4 compute_h",
            self.compute_h_with(witness, t, merge.unwrap_or(0))
        )?;
        let HPoly::Host(h) = &mut h else {
            unreachable!("the CPU backend's compute_h returns H on the host");
        };
        stage!(
            "stages 5-9 msms",
            C::msms_owned(self, witness, h, merge.is_some(), false, t)
        )
    }

    /// Stages 1-9 from the caller's rows, which is the only way a gnark key proves; a zkey
    /// proves this way too. The rows are copied into domain-sized buffers, zero padded,
    /// because the transforms run in place; the caller's slices are only read.
    fn h_and_msms_from_rows(
        &self,
        witness: &[C::ScalarField],
        a_rows: &[C::ScalarField],
        b_rows: &[C::ScalarField],
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<C>, ProveError> {
        self.check_witness(witness)?;
        let n = self.domain.size();
        if a_rows.len() != b_rows.len() || a_rows.len() > n {
            return Err(self.bad(format!(
                "A.w has {} rows and B.w has {}; both must be one per constraint, at most the \
                 domain size {n}",
                a_rows.len(),
                b_rows.len()
            )));
        }

        // Stage 0, handed over. C is A*B on the rows for the reason `compute_h` gives, and
        // the padding rows are zero in all three. H's buffer has room for the private
        // witness behind it where the curve merges L into H.
        let merge = C::merge_room(self, true);
        let start = Instant::now();
        let pad = |rows: &[C::ScalarField], spare: usize| {
            let mut v = Vec::with_capacity(n + spare);
            v.extend_from_slice(rows);
            v.resize(n, C::ScalarField::zero());
            v
        };
        let (a, b) = stage!(
            "s0 pad A.w and B.w (concurrent)",
            rayon::join(|| pad(a_rows, merge.unwrap_or(0)), || pad(b_rows, 0))
        );
        let c: Vec<C::ScalarField> = stage!(
            "s0 build C = A*B pointwise (rows)",
            a.par_iter()
                .zip(b.par_iter())
                .map(|(x, y)| C::fr(C::raw(x).mul(C::raw(y))))
                .collect()
        );
        t.gather_us += start.elapsed().as_micros() as u64;

        // Wrapped at once, so `H` is scrubbed on every return below.
        let mut h = HPoly::<C>::Host(self.coset_h(a, b, c, t));
        let HPoly::Host(h) = &mut h else {
            unreachable!("built on the host one line up");
        };
        if self.pk.h_basis == HBasis::GnarkBitReversed {
            let start = Instant::now();
            stage!(
                "s4 H to gnark's coefficients",
                self.to_gnark_coefficients(h)
            )?;
            t.ntt_us += start.elapsed().as_micros() as u64;
        }
        stage!(
            "stages 5-9 msms (rows)",
            C::msms_owned(self, witness, h, merge.is_some(), true, t)
        )
    }
}

/// `f`'s result and its wall time in microseconds.
fn timed<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let t0 = Instant::now();
    let out = f();
    (out, t0.elapsed().as_micros() as u64)
}

/// BN254's transform state: one [`CpuNtt`] for the life of the circuit, whose twiddle and
/// coset caches a fresh one would rebuild on every proof, and the proving coset.
pub(crate) struct Bn254Ntt {
    cpu: CpuNtt,
    /// snarkjs' `inc`, from [`Domain::proving_coset_shift`].
    shift: Fr,
    /// Its inverse, for a gnark key, whose H goes back from the coset to coefficients.
    shift_inv: Fr,
}

impl CosetTransform<Fr> for CosetPlan<'_> {
    #[inline]
    fn intt_coset_ntt(&self, v: &mut [Fr]) {
        CosetPlan::intt_coset_ntt(self, v)
    }
}

/// BN254's bases: the key's own query vectors, which the MSMs read as they are, with
/// `h_query` and `l_query` moved into one buffer, and the precomputes over them.
pub(crate) struct Bn254Bases {
    msm: CpuMsm,
    /// `h_query` then `l_query`, the key's only copy of either. `h_and_msms` runs one MSM
    /// over all of it with the private witness behind H, as the proof only uses the sum.
    hl_query: Vec<G1Affine>,
    /// Per-window shifted copies of the queries, as many as memory allows; see [`Shifted`].
    shifted: Shifted,
    /// The queries without a shifted table in the x86 IFMA fill's layout; see [`Packed`].
    packed: Packed,
    /// The five MSMs one after another, `G16_MSM_SERIAL=1`, read when the circuit is
    /// built; see `msms_with`.
    serial: bool,
}

impl Strategy for Bn254 {
    const NAME: &'static str = "cpu";
    const GROUP_VAR: &'static str = "G16_CPU_GROUP";
    const SHIFTED_VAR: &'static str = "G16_MSM_SHIFTED";

    type Raw = RawFr;
    #[inline(always)]
    fn raw(x: &Fr) -> RawFr {
        RawFr::from_fr(x)
    }
    #[inline(always)]
    fn fr(x: RawFr) -> Fr {
        x.to_fr()
    }

    type Ntt = Bn254Ntt;
    type Plan<'a> = CosetPlan<'a>;
    type Bases = Bn254Bases;
    type Groups = Groups;

    fn prepare(
        pk: &mut ProvingKey,
        _: &Domain,
        shift: Fr,
    ) -> Result<(Bn254Ntt, Bn254Bases), ProveError> {
        // Each half released as soon as it is copied, so the key is never held twice whole.
        let mut hl_query = huge(Vec::with_capacity(pk.h_query.len() + pk.l_query.len()));
        for q in [&mut pk.h_query, &mut pk.l_query] {
            hl_query.extend_from_slice(q);
            crate::malloc::release(std::mem::take(q));
        }
        let ntt = Bn254Ntt {
            cpu: CpuNtt::new(),
            shift,
            shift_inv: shift.inverse().expect("a root of unity is nonzero"),
        };
        let bases = Bn254Bases {
            msm: CpuMsm::new(),
            hl_query,
            shifted: Shifted::default(),
            packed: Packed::default(),
            serial: std::env::var_os("G16_MSM_SERIAL").is_some_and(|v| v == "1"),
        };
        Ok((ntt, bases))
    }

    fn precompute(c: &mut CpuCircuit<Bn254>, policy: MemPolicy) {
        c.bases.msm.constant_work = c.work == Work::Constant;
        c.bases.shifted = Shifted::build(c, policy);
        let policy = MemPolicy::from_env("G16_MSM_PACKED").unwrap_or(MemPolicy::Auto);
        c.bases.packed = Packed::build(c, policy);
    }

    fn plan(c: &CpuCircuit<Bn254>) -> CosetPlan<'_> {
        c.ntt.cpu.coset_plan(&c.domain, c.ntt.shift)
    }

    /// The coefficients times `-2`, as the coset table divides position `p` by
    /// `shift^bitrev(p)` along with the deferred `1/n`: stage 9 multiplies its result by
    /// `-1/2`, one scalar multiplication of the MSM output instead of `n` field
    /// multiplications here.
    fn gnark_coefficients(c: &CpuCircuit<Bn254>, h: &mut [Fr]) {
        c.ntt.cpu.intt_to_bitrev(&c.domain, h);
        c.ntt.cpu.coset_scale_bitrev(&c.domain, h, c.ntt.shift_inv);
    }

    fn groupable(c: &CpuCircuit<Bn254>) -> bool {
        c.bases.msm.work() == Work::Variable
    }

    fn groups_of(witness: &[Fr], worth: impl Fn(usize, usize) -> bool) -> Option<Groups> {
        Groups::of(witness, worth)
    }

    /// The private witness goes behind H for a zkey whose H and L queries are both whole,
    /// in `h_and_msms` only: `msms`, which the trace runs, the rows and `G16_MSM_SERIAL`
    /// keep the two apart.
    fn merge_room(c: &CpuCircuit<Bn254>, rows: bool) -> Option<usize> {
        let n_priv = c.pk.n_vars.saturating_sub(c.pk.n_public + 1);
        let merged = !rows
            && !c.bases.serial
            && c.pk.h_basis == HBasis::SnarkjsOddCoset
            && c.merged_query().len() == c.domain.size() + n_priv;
        merged.then_some(n_priv)
    }

    fn msms(
        c: &CpuCircuit<Bn254>,
        witness: &[Fr],
        h: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<Bn254>, ProveError> {
        let h_msm = |_| {
            stage!(
                "s9 MSM H -> G1 (borrowed)",
                c.bases.msm.msm_g1(c.h_query(), h)
            )
        };
        c.msms_with(witness, h.len(), h_msm, false, t)
    }

    fn msms_owned(
        c: &CpuCircuit<Bn254>,
        witness: &[Fr],
        h: &mut Vec<Fr>,
        merge: bool,
        rows: bool,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<Bn254>, ProveError> {
        let len = h.len();
        let msm = &c.bases.msm;
        if c.pk.h_basis == HBasis::GnarkBitReversed {
            // `-1/2` is `1 / t` on the odd coset, see `gnark_coefficients`.
            let scale = -Fr::from(2u64).inverse().expect("2 is invertible mod r");
            let h_msm = |_| {
                stage!(
                    "s9 MSM H -> G1 (gnark rows)",
                    msm.msm_g1_in_place(c.h_query(), h) * scale
                )
            };
            return c.msms_with(witness, len, h_msm, false, t);
        }
        if !merge {
            let h_msm = |_| {
                if rows {
                    stage!("s9 MSM H -> G1 (rows)", msm.msm_g1_in_place(c.h_query(), h))
                } else {
                    stage!("s9 MSM H -> G1", msm.msm_g1_in_place(c.h_query(), h))
                }
            };
            return c.msms_with(witness, len, h_msm, false, t);
        }
        let n_priv = c.pk.n_vars.saturating_sub(c.pk.n_public + 1);
        let hl_msm = |grouped| {
            // Into the room `compute_h_with` left, so no reallocation leaves an unscrubbed
            // copy of H behind. `msms_with` has checked the private witness against
            // `l_query` by now. With the witness grouped L is an MSM of its own, and zeros
            // stand behind H, which the scan drops: H keeps `hl_query`'s table or rows.
            debug_assert!(h.capacity() >= len + n_priv);
            if grouped {
                h.resize(len + n_priv, Fr::zero());
            } else {
                h.extend_from_slice(&witness[c.pk.n_public + 1..]);
            }
            let hl = &c.bases.hl_query;
            stage!(
                "s8+9 MSM L and H -> G1",
                match (&c.bases.shifted.hl, &c.bases.packed.hl) {
                    (Some(s), _) => msm.msm_g1_shifted_in_place(hl, s, h),
                    (None, Some(p)) => msm.msm_g1_packed_in_place(hl, p, h),
                    (None, None) => msm.msm_g1_in_place(hl, h),
                }
            )
        };
        c.msms_with(witness, len, hl_msm, true, t)
    }
}

/// What a per-key precompute may take on BN254, [`spare_after`] a proof's working set:
/// stage 0's three vectors, the private witness behind H, the three scalar copies the A
/// and B prescans keep, and room for the MSMs' bucket arrays.
fn spare_memory(circuit: &CpuCircuit<Bn254>) -> Option<usize> {
    let n = circuit.domain.size() as u64;
    let m = circuit.pk.n_vars as u64;
    spare_after(3 * 32 * n + 32 * m + 3 * 36 * m + (256 << 20))
}

/// Fixed-base tables for the MSMs ([`ShiftedBases`]), built once at prepare: each removes
/// all but one of its MSM's bucket reductions and the Horner doublings, and lets the window
/// widen, at the price of a copy of the query per window. Taken in order of time saved per
/// byte, H and L together first, then A, B in G2 and B in G1, each only if it fits what is
/// left of the budget ([`pick`]). None where the x86 IFMA fill runs: it takes the ordinary
/// path past a table (flat on a Xeon 8488C, prepare 6.1 s) and would lose the [`Packed`]
/// bases.
#[derive(Default)]
struct Shifted {
    hl: Option<ShiftedG1>,
    a: Option<ShiftedG1>,
    b_g2: Option<ShiftedG2>,
    b_g1: Option<ShiftedG1>,
}

impl Shifted {
    /// Under `auto`, nothing where the platform does not say how much memory is free.
    fn build(circuit: &CpuCircuit<Bn254>, policy: MemPolicy) -> Self {
        if snarkrs_msm::ifma_fill() {
            return Self::default();
        }
        let Some(budget) = policy.budget(circuit, 0) else {
            return Self::default();
        };
        let threads = circuit.bases.msm.threads;
        let pk = &circuit.pk;
        let live = |q: &[G1Affine]| q.iter().filter(|p| !p.is_zero()).count();
        let c1 = |q: &[G1Affine]| ShiftedBases::<g1::Config>::window(live(q), threads);
        let (c_hl, c_a, c_b1) = (
            c1(circuit.merged_query()),
            c1(&pk.a_query),
            c1(&pk.b_g1_query),
        );
        let n_b2 = pk.b_g2_query.iter().filter(|p| !p.is_zero()).count();
        let c_b2 = ShiftedBases::<g2::Config>::window(n_b2, threads);
        let [hl, a, b_g2, b_g1] = pick(
            [
                ShiftedG1::bytes(circuit.merged_query().len(), c_hl),
                ShiftedG1::bytes(pk.a_query.len(), c_a),
                ShiftedG2::bytes(pk.b_g2_query.len(), c_b2),
                ShiftedG1::bytes(pk.b_g1_query.len(), c_b1),
            ],
            budget,
        );
        Shifted {
            hl: hl.then(|| ShiftedG1::new(circuit.merged_query(), c_hl)),
            a: a.then(|| ShiftedG1::new(&pk.a_query, c_a)),
            b_g2: b_g2.then(|| ShiftedG2::new(&pk.b_g2_query, c_b2)),
            b_g1: b_g1.then(|| ShiftedG1::new(&pk.b_g1_query, c_b1)),
        }
    }
}

/// The queries converted once for the x86 IFMA fill ([`PackedG1`]), which otherwise converts
/// the bases each MSM reaches on every proof. Built where that fill runs and the query has
/// no shifted table; 80 bytes a G1 base and 160 a G2 one, 490 MB on anon-aadhaar. Taken in
/// [`Shifted`]'s order, H and L first as the largest, each only if it fits `G16_MSM_PACKED`'s
/// budget (default `auto`); a query left out converts per MSM as before.
#[derive(Default)]
struct Packed {
    hl: Option<PackedG1>,
    a: Option<PackedG1>,
    b_g2: Option<PackedG2>,
    b_g1: Option<PackedG1>,
}

impl Packed {
    /// Under `auto`, everything where the platform does not say how much memory is free,
    /// as before there was a budget: it is about one more copy of the queries.
    fn build(circuit: &CpuCircuit<Bn254>, policy: MemPolicy) -> Self {
        if !snarkrs_msm::ifma_fill() {
            return Self::default();
        }
        let Some(budget) = policy.budget(circuit, usize::MAX) else {
            return Self::default();
        };
        let (pk, shifted) = (&circuit.pk, &circuit.bases.shifted);
        let g1 = |q: &[G1Affine], table: bool| {
            if table {
                0
            } else {
                PackedG1::bytes_for(q.len())
            }
        };
        let [hl, a, b_g2, b_g1] = pick(
            [
                g1(circuit.merged_query(), shifted.hl.is_some()),
                g1(&pk.a_query, shifted.a.is_some()),
                if shifted.b_g2.is_some() {
                    0
                } else {
                    PackedG2::bytes_for(pk.b_g2_query.len())
                },
                g1(&pk.b_g1_query, shifted.b_g1.is_some()),
            ],
            budget,
        );
        Packed {
            hl: hl.then(|| PackedG1::new(circuit.merged_query())).flatten(),
            a: a.then(|| PackedG1::new(&pk.a_query)).flatten(),
            b_g2: b_g2.then(|| PackedG2::new(&pk.b_g2_query)).flatten(),
            b_g1: b_g1.then(|| PackedG1::new(&pk.b_g1_query)).flatten(),
        }
    }
}

impl CpuCircuit<Bn254> {
    /// The key's `h_query`, which [`PreparedCircuit::key`] no longer holds.
    pub fn h_query(&self) -> &[G1Affine] {
        &self.bases.hl_query[..self.h_len]
    }

    /// The key's `l_query`, which [`PreparedCircuit::key`] no longer holds.
    pub fn l_query(&self) -> &[G1Affine] {
        &self.bases.hl_query[self.h_len..]
    }

    /// The bases of `h_and_msms`'s joined MSM: both queries for a zkey, none for a gnark
    /// key, which keeps L and H apart.
    fn merged_query(&self) -> &[G1Affine] {
        match self.pk.h_basis {
            HBasis::SnarkjsOddCoset => &self.bases.hl_query,
            HBasis::GnarkBitReversed => &[],
        }
    }

    /// Stages 5-9 once the caller has `H` in hand. `h_msm` is stage 9's MSM over the
    /// `h_len` coefficients, run only after every length below has been checked. With
    /// `merged` it is stage 8's as well, its result goes out as `l_g1`, and `h_g1` is zero,
    /// unless the witness is grouped: `h_msm` is told so, and is then stage 9's alone.
    fn msms_with(
        &self,
        witness: &[Fr],
        h_len: usize,
        h_msm: impl FnOnce(bool) -> G1Projective + Send,
        merged: bool,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs<Bn254>, ProveError> {
        let n = self.domain.size();
        let want_h = self.pk.h_basis.bases(n);
        if h_len != want_h {
            return Err(self.bad(match self.pk.h_basis {
                HBasis::SnarkjsOddCoset => {
                    format!("h has {h_len} entries, domain size is {n}")
                }
                HBasis::GnarkBitReversed => {
                    format!("h has {h_len} entries, a gnark key on a domain of {n} needs {want_h}")
                }
            }));
        }

        // The base vectors are checked here and not in `new` the way the GPU backends do
        // it, because this circuit is also the stage 0-4 oracle those backends are diffed
        // against and the tests that use it that way carry keys with no bases at all (see
        // `synthetic_key` in snarkrs-wgpu's stages test). Four length compares per proof is
        // nothing, and without them a short query reaches `snarkrs-msm`'s deliberate hard
        // `assert_eq!`, which under `panic = "abort"` is a SIGABRT rather than the
        // `ProveError::Backend` every other backend returns.
        for (name, got) in [
            ("a_query", self.pk.a_query.len()),
            ("b_g1_query", self.pk.b_g1_query.len()),
            ("b_g2_query", self.pk.b_g2_query.len()),
        ] {
            if got != self.pk.n_vars {
                return Err(self.bad(format!(
                    "{name} has {got} bases, n_vars is {}",
                    self.pk.n_vars
                )));
            }
        }
        if self.h_query().len() != want_h {
            let got = self.h_query().len();
            return Err(self.bad(match self.pk.h_basis {
                HBasis::SnarkjsOddCoset => {
                    format!("h_query has {got} bases, domain size is {n}")
                }
                HBasis::GnarkBitReversed => format!(
                    "h_query has {got} bases, a gnark key on a domain of {n} needs {want_h}"
                ),
            }));
        }

        // Section 8 covers the private wires only: witness[0] is the constant 1 and
        // witness[1..=n_public] are the public inputs, both of which the verifier folds
        // into L_bar through IC instead.
        let l_scalars = &witness[self.pk.n_public + 1..];
        if l_scalars.len() != self.l_query().len() {
            return Err(self.bad(format!(
                "l_query has {} bases, private witness is {} long",
                self.l_query().len(),
                l_scalars.len()
            )));
        }

        // The witness MSMs share one grouping, when the witness repeats values enough.
        let start = Instant::now();
        let groups = self.groups(witness);
        let groups = groups.as_ref();
        let merged = merged && groups.is_none();
        let n_pub = self.pk.n_public + 1;
        let msm = &self.bases.msm;
        let l_msm = || match groups {
            Some(g) => msm.msm_g1_grouped(self.l_query(), g, n_pub),
            None => msm.msm_g1(self.l_query(), l_scalars),
        };

        // `G16_MSM_SERIAL` trades the overlap below for a per-MSM cost: the five run one
        // after another, each still parallel over the pool, and `msm_us` becomes their sum
        // and the grouping's.
        // Overlapped, every MSM's thread steals the others' chunks while it waits, so all
        // five finish near the end and no per-MSM number would mean anything.
        if self.bases.serial {
            debug_assert!(
                !merged,
                "h_and_msms does not merge L into H under G16_MSM_SERIAL"
            );
            let group_us = start.elapsed().as_micros() as u64;
            let (a_g1, a_us) = timed(|| self.msm_a(witness, groups));
            let (b_g2, b_g2_us) = timed(|| self.msm_b_g2(witness, groups));
            let (b_g1, b_g1_us) = timed(|| self.msm_b_g1(witness, groups));
            let (l_g1, l_us) = timed(l_msm);
            let (h_g1, h_us) = timed(|| h_msm(groups.is_some()));
            let split = MsmSplit {
                a_us,
                b_g2_us,
                b_g1_us,
                l_us,
                h_us,
            };
            t.msm_us += group_us + a_us + b_g2_us + b_g1_us + l_us + h_us;
            MsmSplit::accumulate(&mut t.msm_split, split);
            return Ok(MsmOutputs {
                a_g1,
                b_g2,
                b_g1,
                l_g1,
                h_g1,
            });
        }

        // The five MSMs overlap through nested joins. Not because four of them are cheap:
        // only 1.80% of witness scalars are 0 or 1 on the two largest circuits, 4.12% at
        // the sparsest point on the ladder, so none of them drains early
        // (bench/results/profiling/). The nesting is worth 1.01x at 140,261 constraints
        // and 1.77x at 2, and it lifts occupancy on a pool that otherwise idles: a proof
        // measures 9.41 busy cores out of 12. `examples/msm_shape.rs` times them one at a
        // time.
        let ((a_g1, b_g2), ((b_g1, l_g1), h_g1)) = rayon::join(
            || {
                rayon::join(
                    || stage!("s5 MSM A -> G1", self.msm_a(witness, groups)),
                    || stage!("s6 MSM B -> G2", self.msm_b_g2(witness, groups)),
                )
            },
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || stage!("s7 MSM B -> G1", self.msm_b_g1(witness, groups)),
                            || {
                                if merged {
                                    return G1Projective::zero();
                                }
                                stage!("s8 MSM L -> G1", l_msm())
                            },
                        )
                    },
                    // Every one of the `domain_size` bases is used. The "only n-1 are
                    // nonzero" rule belongs to the coefficient-form convention; in
                    // snarkjs' evaluation form all n entries are generically nonzero.
                    || h_msm(groups.is_some()),
                )
            },
        );
        t.msm_us += start.elapsed().as_micros() as u64;

        let (l_g1, h_g1) = if merged {
            (h_g1, G1Projective::zero())
        } else {
            (l_g1, h_g1)
        };
        Ok(MsmOutputs {
            a_g1,
            b_g2,
            b_g1,
            l_g1,
            h_g1,
        })
    }

    /// Stage 5, grouped, or through its shifted table or packed bases when there is one.
    fn msm_a(&self, witness: &[Fr], groups: Option<&Groups>) -> G1Projective {
        let (q, msm) = (&self.pk.a_query, &self.bases.msm);
        if let Some(g) = groups {
            return msm.msm_g1_grouped(q, g, 0);
        }
        match (&self.bases.shifted.a, &self.bases.packed.a) {
            (Some(s), _) => msm.msm_g1_shifted(q, s, witness),
            (None, Some(p)) => msm.msm_g1_packed(q, p, witness),
            (None, None) => msm.msm_g1(q, witness),
        }
    }

    /// Stage 6, grouped, or through its shifted table or packed bases when there is one.
    fn msm_b_g2(&self, witness: &[Fr], groups: Option<&Groups>) -> G2Projective {
        let (q, msm) = (&self.pk.b_g2_query, &self.bases.msm);
        if let Some(g) = groups {
            return msm.msm_g2_grouped(q, g, 0);
        }
        match (&self.bases.shifted.b_g2, &self.bases.packed.b_g2) {
            (Some(s), _) => msm.msm_g2_shifted(q, s, witness),
            (None, Some(p)) => msm.msm_g2_packed(q, p, witness),
            (None, None) => msm.msm_g2(q, witness),
        }
    }

    /// Stage 7, grouped, or through its shifted table or packed bases when there is one.
    fn msm_b_g1(&self, witness: &[Fr], groups: Option<&Groups>) -> G1Projective {
        let (q, msm) = (&self.pk.b_g1_query, &self.bases.msm);
        if let Some(g) = groups {
            return msm.msm_g1_grouped(q, g, 0);
        }
        match (&self.bases.shifted.b_g1, &self.bases.packed.b_g1) {
            (Some(s), _) => msm.msm_g1_shifted(q, s, witness),
            (None, Some(p)) => msm.msm_g1_packed(q, p, witness),
            (None, None) => msm.msm_g1(q, witness),
        }
    }
}

#[cfg(test)]
mod tests {
    mod resources {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../test-support/resources.rs"
        ));
    }

    use super::*;

    fn csr_key() -> ProvingKey {
        use snarkrs_formats::{Coefficients, HBasis, VerifyingKey};

        ProvingKey {
            n_vars: 2,
            n_public: 0,
            domain_size: 4,
            alpha_g1: G1Affine::identity(),
            beta_g1: G1Affine::identity(),
            beta_g2: G2Affine::identity(),
            delta_g1: G1Affine::identity(),
            delta_g2: G2Affine::identity(),
            a_query: Vec::new(),
            b_g1_query: Vec::new(),
            b_g2_query: Vec::new(),
            l_query: Vec::new(),
            h_query: Vec::new(),
            h_basis: HBasis::SnarkjsOddCoset,
            coeffs: Coefficients {
                row_ptr: [vec![0, 1, 1, 2, 2], vec![0, 1, 1, 2, 2]],
                signal: [vec![0, 1], vec![0, 1]],
                value_id: [vec![0; 2], vec![0; 2]],
                values: vec![Fr::one()],
            },
            vk: VerifyingKey {
                alpha_g1: G1Affine::identity(),
                beta_g2: G2Affine::identity(),
                gamma_g2: G2Affine::identity(),
                delta_g2: G2Affine::identity(),
                ic: Vec::new(),
            },
        }
    }

    #[test]
    fn key_retention_preserves_cpu_key_but_h_and_l_and_assembly() {
        let g1 = |n: u64| (G1Projective::generator() * Fr::from(n)).into_affine();
        let g2 = |n: u64| (G2Projective::generator() * Fr::from(n)).into_affine();
        let mut pk = csr_key();
        pk.n_vars = 3;
        pk.n_public = 1;
        pk.alpha_g1 = g1(2);
        pk.beta_g1 = g1(3);
        pk.beta_g2 = g2(5);
        pk.delta_g1 = g1(7);
        pk.delta_g2 = g2(11);
        pk.vk.alpha_g1 = g1(13);
        pk.vk.beta_g2 = g2(17);
        pk.vk.gamma_g2 = g2(19);
        pk.vk.delta_g2 = g2(23);
        pk.vk.ic = vec![g1(29), g1(31)];
        pk.a_query = vec![g1(37); 3];
        pk.b_g1_query = vec![g1(41); 3];
        pk.b_g2_query = vec![g2(43); 3];
        pk.l_query = vec![g1(47)];
        pk.h_query = vec![g1(53); 4];

        let dimensions = (pk.n_vars, pk.n_public, pk.domain_size);
        let points = (
            pk.alpha_g1,
            pk.beta_g1,
            pk.beta_g2,
            pk.delta_g1,
            pk.delta_g2,
        );
        let vk = (
            pk.vk.alpha_g1,
            pk.vk.beta_g2,
            pk.vk.gamma_g2,
            pk.vk.delta_g2,
            pk.vk.ic.clone(),
        );
        let coefficients = (
            pk.coeffs.row_ptr.clone(),
            pk.coeffs.signal.clone(),
            pk.coeffs.value_id.clone(),
            pk.coeffs.values.clone(),
        );
        let queries = (
            pk.a_query.clone(),
            pk.b_g1_query.clone(),
            pk.b_g2_query.clone(),
            pk.l_query.clone(),
            pk.h_query.clone(),
        );
        let msms = MsmOutputs {
            a_g1: G1Projective::zero(),
            b_g1: G1Projective::zero(),
            b_g2: G2Projective::zero(),
            l_g1: G1Projective::zero(),
            h_g1: G1Projective::zero(),
        };
        let expected = crate::prove::assemble_trace(&pk, &msms, &mut StageTimings::default());
        let circuit = CpuCircuit::<Bn254>::new(pk).unwrap();
        let key = circuit.key();
        assert_eq!((key.n_vars, key.n_public, key.domain_size), dimensions);
        assert_eq!(
            (circuit.n_vars(), circuit.n_public(), circuit.domain_size()),
            dimensions
        );
        assert_eq!(
            (
                key.alpha_g1,
                key.beta_g1,
                key.beta_g2,
                key.delta_g1,
                key.delta_g2
            ),
            points
        );
        assert_eq!(
            (
                key.vk.alpha_g1,
                key.vk.beta_g2,
                key.vk.gamma_g2,
                key.vk.delta_g2,
                &key.vk.ic
            ),
            (vk.0, vk.1, vk.2, vk.3, &vk.4)
        );
        assert_eq!(
            (
                &key.coeffs.row_ptr,
                &key.coeffs.signal,
                &key.coeffs.value_id,
                &key.coeffs.values
            ),
            (
                &coefficients.0,
                &coefficients.1,
                &coefficients.2,
                &coefficients.3
            )
        );
        assert_eq!(
            (
                &key.a_query[..],
                &key.b_g1_query[..],
                &key.b_g2_query[..],
                circuit.l_query(),
                circuit.h_query()
            ),
            (
                &queries.0[..],
                &queries.1[..],
                &queries.2[..],
                &queries.3[..],
                &queries.4[..]
            )
        );
        assert!(key.l_query.is_empty() && key.h_query.is_empty());
        let got = crate::prove::assemble_trace(key, &msms, &mut StageTimings::default());
        assert_eq!((got.a, got.b, got.c), (expected.a, expected.b, expected.c));
    }

    fn rejects_csr_origin(m: usize) {
        let mut pk = csr_key();
        pk.coeffs.row_ptr[m][0] = 1;
        let Err(err) = CpuCircuit::<Bn254>::new(pk) else {
            panic!("accepted matrix {m} with a nonzero CSR origin");
        };
        assert!(matches!(err, ProveError::Backend { backend: "cpu", .. }));
        assert!(err.to_string().contains("starts at 1"), "{err}");
    }

    #[test]
    fn csr_rejects_nonzero_a_origin() {
        rejects_csr_origin(0);
    }

    #[test]
    fn csr_rejects_nonzero_b_origin() {
        rejects_csr_origin(1);
    }

    #[test]
    fn csr_accepts_empty_rows() {
        let circuit = CpuCircuit::<Bn254>::new(csr_key()).unwrap();
        let witness = [Fr::from(2u64), Fr::from(3u64)];
        for m in Matrix::BOTH {
            assert_eq!(
                circuit.gather(m, &witness),
                vec![witness[0], Fr::zero(), witness[1], Fr::zero()]
            );
        }
    }

    fn tiny_key() -> Option<ProvingKey> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/tiny_mul/circuit.zkey");
        if !path.is_file() {
            resources::skip("CPU circuit tests: missing bench/artifacts/tiny_mul/circuit.zkey");
            return None;
        }
        Some(ProvingKey::<Bn254>::load(&path).unwrap())
    }

    #[test]
    fn rejects_a_domain_that_would_round_up() {
        for size in [0, 3, 3072] {
            let Some(mut pk) = tiny_key() else { return };
            pk.domain_size = size;
            let Err(err) = CpuCircuit::<Bn254>::new(pk) else {
                panic!("accepted domain size {size}");
            };
            assert!(err.to_string().contains("not a power of two"), "{err}");
        }
    }

    /// `gather` reads a decreasing pair as an empty range, so this key would have produced
    /// a silently zeroed row rather than any kind of failure. Every GPU backend rejects it,
    /// and the reference must not be quieter than the things it is the reference for.
    #[test]
    fn rejects_a_non_monotone_row_ptr() {
        let Some(mut pk) = tiny_key() else { return };
        let rp = &mut pk.coeffs.row_ptr[0];
        // Lift the start of a nonempty row above its end. Touching a row start rather than
        // a row end leaves the last entry alone, so this fails the monotonicity check and
        // not the nonzero-count one.
        let c = (1..rp.len())
            .find(|&c| rp[c] > rp[c - 1])
            .expect("matrix A has no nonzeros");
        rp[c - 1] = rp[c] + 1;
        let Err(err) = CpuCircuit::<Bn254>::new(pk) else {
            panic!("accepted a non-monotone row_ptr");
        };
        assert!(err.to_string().contains("not monotone"), "{err}");
    }

    /// The private witness is `witness[n_public + 1..]`, and under the release profile's
    /// `panic = "abort"` a key that makes that slice out of range kills the process
    /// instead of returning.
    #[test]
    fn rejects_a_key_with_more_public_inputs_than_wires() {
        let Some(mut pk) = tiny_key() else { return };
        pk.n_public = pk.n_vars;
        let Err(err) = CpuCircuit::<Bn254>::new(pk) else {
            panic!("accepted n_public == n_vars");
        };
        assert!(err.to_string().contains("exceeds n_vars"), "{err}");
    }

    #[test]
    fn gather_bit_shortcuts_match_multiplication() {
        let Some(pk) = tiny_key() else { return };
        let circuit = CpuCircuit::<Bn254>::new(pk).unwrap();
        let mut rng = ark_std::test_rng();
        for value in [Fr::zero(), Fr::one(), -Fr::one(), Fr::rand(&mut rng)] {
            let witness = vec![value; circuit.n_vars()];
            for matrix in Matrix::BOTH {
                let m = matrix.index();
                let coeffs = &circuit.pk.coeffs;
                let want: Vec<Fr> = coeffs.row_ptr[m]
                    .windows(2)
                    .map(|row| {
                        (row[0] as usize..row[1] as usize)
                            .map(|k| coeffs.value(m, k) * witness[coeffs.signal[m][k] as usize])
                            .sum()
                    })
                    .collect();
                assert_eq!(circuit.gather(matrix, &witness), want);
            }
        }
    }

    /// Under constant work every nonzero of both matrices reaches the multiply, whatever the
    /// witness, and the result is the variable gather's. Counts terms, not time.
    #[test]
    fn constant_work_gather_matches_and_multiplies_every_term() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let variable = CpuCircuit::<Bn254>::new(pk).unwrap();
        let mut constant = CpuCircuit::<Bn254>::new(pk2).unwrap();
        constant.work = Work::Constant;
        let n = variable.n_vars();
        let mut rng = ark_std::test_rng();
        let witnesses = [
            vec![Fr::zero(); n],
            vec![Fr::one(); n],
            (0..n).map(|i| Fr::from((i % 2) as u64)).collect(),
            (0..n).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>(),
        ];
        for witness in &witnesses {
            for matrix in Matrix::BOTH {
                assert_eq!(
                    constant.gather(matrix, witness),
                    variable.gather(matrix, witness)
                );
            }
            let nnz: usize = Matrix::BOTH
                .iter()
                .map(|m| *variable.pk.coeffs.row_ptr[m.index()].last().unwrap() as usize)
                .sum();
            let terms = AtomicUsize::new(0);
            let (a, b, c) = constant.gather_abc(
                witness,
                |v, w| {
                    terms.fetch_add(1, Ordering::Relaxed);
                    v.mul(w)
                },
                0,
            );
            assert_eq!(terms.into_inner(), nnz);
            assert_eq!(a, variable.gather(Matrix::A, witness));
            assert_eq!(b, variable.gather(Matrix::B, witness));
            let want: Vec<Fr> = a.iter().zip(&b).map(|(x, y)| *x * y).collect();
            assert_eq!(c, want);
        }
    }

    /// Shifted tables change the MSMs' path and not their results; the policy takes
    /// nothing under a limit too small for any table and every table without one, and
    /// nothing at all where the IFMA fill runs, which keeps its packed bases instead.
    #[test]
    fn shifted_bases_give_the_same_msms() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/js_2x2_d32");
        if !dir.join("circuit.wtns").is_file() {
            resources::skip("shifted_bases_give_the_same_msms: missing js_2x2_d32");
            return;
        }
        let load = || {
            CpuCircuit::<Bn254>::new(ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap())
        };
        let witness =
            snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&dir.join("circuit.wtns"))
                .unwrap()
                .0;
        let plain = load().unwrap();
        let mut shifted = load().unwrap();
        let none = Shifted::build(&shifted, MemPolicy::Limit(1 << 10));
        assert!(none.hl.is_none() && none.a.is_none() && none.b_g2.is_none());
        shifted.bases.shifted = Shifted::build(&shifted, MemPolicy::Limit(usize::MAX));
        shifted.bases.packed = Packed::build(&shifted, MemPolicy::Auto);
        let (s, p) = (&shifted.bases.shifted, &shifted.bases.packed);
        if snarkrs_msm::ifma_fill() {
            assert!(s.hl.is_none() && s.a.is_none() && s.b_g2.is_none() && s.b_g1.is_none());
            assert!(p.hl.is_some() && p.a.is_some() && p.b_g2.is_some() && p.b_g1.is_some());
        } else {
            assert!(s.hl.is_some() && s.a.is_some() && s.b_g2.is_some() && s.b_g1.is_some());
            assert!(p.hl.is_none() && p.a.is_none() && p.b_g2.is_none() && p.b_g1.is_none());
        }
        let mut t = StageTimings::default();
        let want = plain.h_and_msms(&witness, &mut t).unwrap();
        let got = shifted.h_and_msms(&witness, &mut t).unwrap();
        assert_eq!(
            (got.a_g1, got.b_g2, got.b_g1, got.l_g1 + got.h_g1),
            (want.a_g1, want.b_g2, want.b_g1, want.l_g1 + want.h_g1)
        );
    }

    /// The grouped witness MSMs are the plain ones' points, in `msms` and in the merged
    /// `h_and_msms`, whose H and L only their sum compares; constant work never groups.
    #[test]
    fn grouped_msms_equal_plain() {
        let (Some(pk), Some(pk2)) = (tiny_key(), tiny_key()) else {
            return;
        };
        let mut plain = CpuCircuit::<Bn254>::new(pk).unwrap();
        let mut grouped = CpuCircuit::<Bn254>::new(pk2).unwrap();
        (plain.group, grouped.group) = (Some(false), Some(true));
        let n = plain.n_vars();
        let mut rng = ark_std::test_rng();
        let v = Fr::rand(&mut rng);
        let witnesses = [
            vec![Fr::zero(); n],
            vec![Fr::one(); n],
            (0..n).map(|i| Fr::from((i % 2) as u64)).collect(),
            (0..n).map(|_| Fr::rand(&mut rng)).collect::<Vec<_>>(),
            vec![v; n],
        ];
        for mut w in witnesses {
            w[0] = Fr::one();
            assert!(plain.groups(&w).is_none());
            assert!(grouped.groups(&w).is_some());
            let mut t = StageTimings::default();
            let a = crate::prove::prove_trace(&plain, &w, &mut t).unwrap();
            let b = crate::prove::prove_trace(&grouped, &w, &mut t).unwrap();
            assert!(crate::trace::diff(&a, &b).is_empty());
            let a = plain.h_and_msms(&w, &mut t).unwrap();
            let b = grouped.h_and_msms(&w, &mut t).unwrap();
            assert_eq!((a.a_g1, a.b_g1, a.b_g2), (b.a_g1, b.b_g1, b.b_g2));
            assert_eq!(a.l_g1 + a.h_g1, b.l_g1 + b.h_g1);
        }
        grouped.work = Work::Constant;
        assert!(grouped.groups(&[v; 4]).is_none());
        grouped.work = Work::Variable;
        grouped.bases.msm.constant_work = true;
        assert!(grouped.groups(&[v; 4]).is_none());
        assert!(worth_grouping(100, 80) && !worth_grouping(100, 81));
        assert!(!worth_grouping(0, 0) && !worth_grouping(7, 7));
    }

    /// A real witness groups by the rule, and its grouped MSMs are the plain ones' points
    /// with H on `hl_query`'s shifted table too; under constant work the forced grouping
    /// is not built and the MSMs are the same points.
    #[test]
    fn a_real_witness_groups_and_proves_the_same() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/js_2x2_d32");
        if !dir.join("circuit.wtns").is_file() {
            resources::skip("a_real_witness_groups_and_proves_the_same: missing js_2x2_d32");
            return;
        }
        let load = || {
            CpuCircuit::<Bn254>::new(ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap())
        };
        let witness =
            snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&dir.join("circuit.wtns"))
                .unwrap()
                .0;
        let mut plain = load().unwrap();
        plain.group = Some(false);
        let mut grouped = load().unwrap();
        grouped.group = None;
        let groups = grouped.groups(&witness).expect("js_2x2_d32 repeats values");
        assert!(worth_grouping(groups.members(), groups.len()));
        let mut tabled = load().unwrap();
        tabled.group = Some(true);
        tabled.bases.shifted = Shifted::build(&tabled, MemPolicy::Limit(usize::MAX));
        tabled.bases.packed = Packed::build(&tabled, MemPolicy::Auto);
        let mut constant = load().unwrap();
        constant.group = Some(true);
        constant.work = Work::Constant;
        constant.bases.msm.constant_work = true;
        assert!(constant.groups(&witness).is_none());
        let mut t = StageTimings::default();
        let want = plain.h_and_msms(&witness, &mut t).unwrap();
        for circuit in [&grouped, &tabled, &constant] {
            let got = circuit.h_and_msms(&witness, &mut t).unwrap();
            assert_eq!(
                (got.a_g1, got.b_g2, got.b_g1, got.l_g1 + got.h_g1),
                (want.a_g1, want.b_g2, want.b_g1, want.l_g1 + want.h_g1)
            );
        }
    }

    /// The deterministic trace is `ArkCpuBackend`'s row for row, under both kinds of work,
    /// on the real witness of every BN254 artifact here.
    #[test]
    fn trace_equals_ark_cpu() {
        for name in ["tiny_mul", "js_2x2_d32"] {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/artifacts")
                .join(name);
            if !dir.join("circuit.wtns").is_file() {
                resources::skip(format!("trace_equals_ark_cpu: missing {name}"));
                continue;
            }
            let load = || ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap();
            let witness = snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(
                &dir.join("circuit.wtns"),
            )
            .unwrap()
            .0;
            let ark = crate::ark_cpu::ArkCpuBackend::<Bn254>::new()
                .prepare(load())
                .unwrap();
            let mut t = StageTimings::default();
            let want = crate::prove::prove_trace(ark.as_ref(), &witness, &mut t).unwrap();
            for backend in [
                CpuBackend::<Bn254>::new(),
                CpuBackend::<Bn254>::constant_work(),
            ] {
                let fast = backend.prepare(load()).unwrap();
                let got = crate::prove::prove_trace(fast.as_ref(), &witness, &mut t).unwrap();
                assert_eq!(
                    crate::trace::diff(&got, &want),
                    vec![(
                        "shape.backend".to_string(),
                        "cpu".to_string(),
                        "ark-cpu".to_string()
                    )],
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn the_budget_is_taken_in_query_order_and_skips_what_does_not_fit() {
        assert_eq!(pick([4, 3, 2, 1], usize::MAX), [true; 4]);
        assert_eq!(pick([4, 3, 2, 1], 0), [false; 4]);
        assert_eq!(pick([4, 3, 2, 1], 6), [true, false, true, false]);
        assert_eq!(pick([4, 3, 2, 1], 5), [true, false, false, true]);
        assert_eq!(pick([0, 3, 0, 1], 10), [false, true, false, true]);
    }

    #[test]
    fn memory_policies_parse_as_documented() {
        assert_eq!(MemPolicy::parse("0"), Some(MemPolicy::Off));
        assert_eq!(MemPolicy::parse("off"), Some(MemPolicy::Off));
        assert_eq!(MemPolicy::parse(" auto "), Some(MemPolicy::Auto));
        assert_eq!(MemPolicy::parse("1"), Some(MemPolicy::Limit(usize::MAX)));
        assert_eq!(MemPolicy::parse("512"), Some(MemPolicy::Limit(512 << 20)));
        assert_eq!(MemPolicy::parse("lots"), None);
    }

    /// Packed bases are built only where the IFMA fill runs, as many as the budget takes;
    /// a partial set proves the same MSMs as a full one.
    #[test]
    fn packed_bases_follow_the_budget() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts/js_2x2_d32");
        if !dir.join("circuit.wtns").is_file() {
            resources::skip("packed_bases_follow_the_budget: missing js_2x2_d32");
            return;
        }
        let mut circuit =
            CpuCircuit::<Bn254>::new(ProvingKey::<Bn254>::load(&dir.join("circuit.zkey")).unwrap())
                .unwrap();
        let built = |p: &Packed| {
            [
                p.hl.is_some(),
                p.a.is_some(),
                p.b_g2.is_some(),
                p.b_g1.is_some(),
            ]
        };
        let hl = PackedG1::bytes_for(circuit.merged_query().len());
        let ifma = snarkrs_msm::ifma_fill();
        for (policy, want) in [
            (MemPolicy::Off, [false; 4]),
            (MemPolicy::Limit(0), [false; 4]),
            (MemPolicy::Limit(hl), [true, false, false, false]),
            (MemPolicy::Limit(usize::MAX), [true; 4]),
        ] {
            let want = if ifma { want } else { [false; 4] };
            assert_eq!(built(&Packed::build(&circuit, policy)), want, "{policy:?}");
        }
        let witness =
            snarkrs_formats::wtns::Witness::<snarkrs_field::Bn254>::load(&dir.join("circuit.wtns"))
                .unwrap()
                .0;
        let mut t = StageTimings::default();
        circuit.bases.packed = Packed::build(&circuit, MemPolicy::Limit(usize::MAX));
        let want = circuit.h_and_msms(&witness, &mut t).unwrap();
        circuit.bases.packed = Packed::build(&circuit, MemPolicy::Limit(hl));
        let got = circuit.h_and_msms(&witness, &mut t).unwrap();
        assert_eq!(
            (got.a_g1, got.b_g2, got.b_g1, got.l_g1 + got.h_g1),
            (want.a_g1, want.b_g2, want.b_g1, want.l_g1 + want.h_g1)
        );
    }

    /// The coset the prover evaluates on is fixed by the zkey's section 9 bases, so these
    /// two identities are a contract with snarkjs, not an implementation detail:
    /// `shift^2` must be the domain's own generator (so evaluation index `i` lands on
    /// `shift^(2i+1)`) and `shift^n` must be -1 (so the coset is the *odd* half of the
    /// 2n-th roots of unity, which is the half section 9 was built from).
    #[test]
    fn the_coset_shift_is_the_odd_half_of_the_2n_th_roots() {
        for log_n in 0..12u32 {
            let n = 1usize << log_n;
            let domain = Domain::<Bn254>::new(n).unwrap();
            let shift = domain.proving_coset_shift().unwrap();
            assert_eq!(shift * shift, domain.group_gen(), "n = {n}");
            assert_eq!(shift.pow([n as u64]), -Fr::one(), "n = {n}");
            // And therefore the coset misses the domain entirely, which is what makes
            // A*B - C nonzero on it.
            assert_ne!(shift.pow([n as u64]), Fr::one(), "n = {n}");
        }
    }
}
