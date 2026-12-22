//! The CPU backend: composes `snarkrs-ntt` and `snarkrs-msm` into stages 0-9.

// Not `std::time`: `Instant::now()` compiles for wasm32-unknown-unknown and then panics at
// run time, and this backend is on the browser's path too. It is the single-threaded wasm CPU
// row in ../../../webgpu-trial, which exists to separate what the GPU contributes from what
// snarkjs' 12 workers do. web-time is a re-export of `std::time` on every other target, so no
// native number changes.
use web_time::Instant;

use crate::{Backend, HPoly, MsmOutputs, MsmSplit, PreparedCircuit, ProveError, StageTimings};
use rayon::prelude::*;
use snarkrs_field::raw::RawFr;
use snarkrs_field::*;
use snarkrs_formats::{HBasis, Matrix, ProvingKey};
use snarkrs_msm::{
    CpuMsm, Groups, MsmBackend, PackedG1, PackedG2, ShiftedBases, ShiftedG1, ShiftedG2,
};
use snarkrs_ntt::CpuNtt;

/// Montgomery one, for the gather's bit shortcut.
const RAW_ONE: RawFr = RawFr(Fr::ONE.0 .0);

/// No pool size of its own: the NTT and MSM crates both size their task counts against
/// the global rayon pool, so a knob here would describe a pool nobody uses. Set
/// `RAYON_NUM_THREADS` or build a `ThreadPoolBuilder` instead.
#[derive(Default)]
pub struct CpuBackend {
    work: Work,
    shifted: bool,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Precompute per-window shifted copies of the MSM bases at prepare, as many as the
    /// memory free at the time allows: each MSM it covers runs 12-15% faster, and prepare
    /// takes seconds instead of milliseconds (about 4.5 s on js_16x16_d32, M2 Max), so it is
    /// for a circuit that proves many times. `G16_MSM_SHIFTED` overrides it either way:
    /// `0` off, `auto` sized to free memory, `1` everything, a number a limit in MiB.
    /// Neither builds anything where the x86 IFMA fill runs, which never reads the tables.
    pub fn with_shifted_bases(mut self) -> Self {
        self.shifted = true;
        self
    }

    /// MSMs whose cost follows the key and not the witness, so proving time does not reveal
    /// how many witness entries are zero or one. From 2.5% slower on a dense circuit to 4x
    /// on a bit-heavy one; see `snarkrs_msm::CpuMsm::constant_work`.
    pub fn constant_work() -> Self {
        Self {
            work: Work::Constant,
            ..Self::default()
        }
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn prepare(&self, pk: ProvingKey) -> Result<Box<dyn PreparedCircuit>, ProveError> {
        let mut circuit = CpuCircuit::new(pk)?;
        circuit.work = self.work;
        circuit.msm.constant_work = self.work == Work::Constant;
        let fallback = if self.shifted {
            MemPolicy::Auto
        } else {
            MemPolicy::Off
        };
        let policy = MemPolicy::from_env("G16_MSM_SHIFTED").unwrap_or(fallback);
        circuit.shifted = Shifted::build(&circuit, policy);
        let policy = MemPolicy::from_env("G16_MSM_PACKED").unwrap_or(MemPolicy::Auto);
        circuit.packed = Packed::build(&circuit, policy);
        Ok(Box::new(circuit))
    }
}

/// The CPU keeps the host key: gather and MSMs read its coefficient and query vectors per
/// proof. `h_query` and `l_query` move into one buffer, H then L, so [`PreparedCircuit::key`]
/// returns them empty and [`CpuCircuit::h_query`] and [`CpuCircuit::l_query`] read them.
pub struct CpuCircuit {
    pk: ProvingKey,
    domain: Domain,
    /// snarkjs' `inc`, from [`Domain::proving_coset_shift`].
    coset_shift: Fr,
    /// Its inverse, for a gnark key, whose H goes back from the coset to coefficients.
    coset_shift_inv: Fr,
    /// One instance for the life of the circuit: the twiddle cache is per instance, and
    /// a fresh one would rebuild the size/2 table on every one of the six transforms.
    ntt: CpuNtt,
    msm: CpuMsm,
    /// Stage 0 multiplies every term, with no zero or one shortcut, as Metal's gather does
    /// under `Work::Constant`. The MSMs read their own copy in `msm`.
    work: Work,
    /// `h_query` then `l_query`, the key's only copy of either. `h_and_msms` runs one MSM
    /// over all of it with the private witness behind H, as the proof only uses the sum.
    hl_query: Vec<G1Affine>,
    /// Where L starts in `hl_query`.
    h_len: usize,
    /// Per-window shifted copies of the queries, as many as memory allows; see [`Shifted`].
    shifted: Shifted,
    /// The queries without a shifted table in the x86 IFMA fill's layout; see [`Packed`].
    packed: Packed,
    /// The grouped witness MSMs forced on or off, `G16_CPU_GROUP=1|0`; `None` leaves it
    /// to [`worth_grouping`]. Never on under constant work.
    group: Option<bool>,
    /// The five MSMs one after another, `G16_MSM_SERIAL=1`; see `msms_with`.
    serial: bool,
}

/// The environment's CPU prover knobs, read once when a circuit is built rather than on
/// every proof, so a test that sets one builds a circuit after it.
struct CpuTuning {
    /// `G16_CPU_GROUP`: `1` forces the grouped witness MSMs on, `0` off.
    group: Option<bool>,
    /// `G16_MSM_SERIAL=1`.
    serial: bool,
}

impl CpuTuning {
    fn from_env() -> Self {
        Self {
            group: match std::env::var("G16_CPU_GROUP").as_deref() {
                Ok("0") => Some(false),
                Ok("1") => Some(true),
                _ => None,
            },
            serial: std::env::var_os("G16_MSM_SERIAL").is_some_and(|v| v == "1"),
        }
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
/// `G16_MSM_SHIFTED`, `G16_MSM_PACKED` or BLS12-381's `G16_BLS_GLV_IMAGES`: none, as much as
/// [`spare_memory`] allows, or up to a byte count (everything, for `1`).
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
    fn budget(self, circuit: &CpuCircuit, unknown: usize) -> Option<usize> {
        match self {
            MemPolicy::Off => None,
            MemPolicy::Auto => Some(spare_memory(circuit).unwrap_or(unknown)),
            MemPolicy::Limit(b) => Some(b),
        }
    }
}

/// What a per-key precompute may take without pushing the machine into swap: the memory
/// free now, the key and anything built before already counted out of it, less one proof's
/// working set and a fifth of physical memory as margin for everything else. `None` where
/// the platform does not say.
fn spare_memory(circuit: &CpuCircuit) -> Option<usize> {
    let n = circuit.domain.size() as u64;
    let m = circuit.pk.n_vars as u64;
    // Stage 0's three vectors, the private witness behind H, the three scalar copies
    // the A and B prescans keep, and room for the MSMs' bucket arrays.
    spare_after(3 * 32 * n + 32 * m + 3 * 36 * m + (256 << 20))
}

/// [`spare_memory`] for a key whose proof's working set is `working` bytes.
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
    fn build(circuit: &CpuCircuit, policy: MemPolicy) -> Self {
        if snarkrs_msm::ifma_fill() {
            return Self::default();
        }
        let Some(budget) = policy.budget(circuit, 0) else {
            return Self::default();
        };
        let threads = circuit.msm.threads;
        let pk = &circuit.pk;
        let live = |q: &[G1Affine]| q.iter().filter(|p| !p.infinity).count();
        let c1 = |q: &[G1Affine]| ShiftedBases::<g1::Config>::window(live(q), threads);
        let (c_hl, c_a, c_b1) = (
            c1(circuit.merged_query()),
            c1(&pk.a_query),
            c1(&pk.b_g1_query),
        );
        let n_b2 = pk.b_g2_query.iter().filter(|p| !p.infinity).count();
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
    fn build(circuit: &CpuCircuit, policy: MemPolicy) -> Self {
        if !snarkrs_msm::ifma_fill() {
            return Self::default();
        }
        let Some(budget) = policy.budget(circuit, usize::MAX) else {
            return Self::default();
        };
        let (pk, shifted) = (&circuit.pk, &circuit.shifted);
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

impl CpuCircuit {
    /// Public alongside [`CpuCircuit::gather`], and for the same reason: a GPU backend
    /// testing one stage in isolation needs the CPU circuit as a concrete type, and
    /// `Backend::prepare` hands back a `Box<dyn PreparedCircuit>` that has no stage 0 on it.
    /// A prover still goes through `prepare`.
    pub fn new(mut pk: ProvingKey) -> Result<Self, ProveError> {
        let bad = |reason: String| ProveError::Backend {
            backend: "cpu",
            reason,
        };

        let domain = Domain::new(pk.domain_size).map_err(|e| bad(e.to_string()))?;
        // The CSR rows are indexed by evaluation point, so a domain that rounded up would
        // silently shorten every gather. Better to refuse the key than to prove garbage.
        if domain.size() != pk.domain_size {
            return Err(bad(format!(
                "domain size {} is not a power of two",
                pk.domain_size
            )));
        }

        // See `Domain::proving_coset_shift` for why this shift and not another.
        let coset_shift = domain
            .proving_coset_shift()
            .map_err(|e| bad(format!("no 2n-th root of unity: {e}")))?;

        // A gnark key's matrices stay in gnark's R1CS: its stage 0 is the caller's A.w and
        // B.w, through `h_and_msms_from_rows`, and `compute_h` refuses it before a gather.
        if pk.h_basis == HBasis::SnarkjsOddCoset {
            pk.coeffs
                .check_structure(domain.size(), pk.n_vars)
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

        // Each half released as soon as it is copied, so the key is never held twice whole.
        let h_len = pk.h_query.len();
        let mut hl_query = Vec::with_capacity(h_len + pk.l_query.len());
        for q in [&mut pk.h_query, &mut pk.l_query] {
            hl_query.extend_from_slice(q);
            crate::malloc::release(std::mem::take(q));
        }
        let CpuTuning { group, serial } = CpuTuning::from_env();
        Ok(Self {
            hl_query,
            h_len,
            shifted: Shifted::default(),
            packed: Packed::default(),
            pk,
            domain,
            coset_shift,
            coset_shift_inv: coset_shift.inverse().expect("a root of unity is nonzero"),
            ntt: CpuNtt::new(),
            msm: CpuMsm::new(),
            work: Work::Variable,
            group,
            serial,
        })
    }

    /// The witness by value, if its MSMs are to run grouped: not under constant work,
    /// where what the grouping does is the witness's.
    fn groups(&self, witness: &[Fr]) -> Option<Groups> {
        if self.work == Work::Constant
            || self.msm.work() == Work::Constant
            || self.group == Some(false)
        {
            return None;
        }
        Groups::of(witness, |members, groups| {
            self.group == Some(true) || worth_grouping(members, groups)
        })
    }

    /// The key's `h_query`, which [`PreparedCircuit::key`] no longer holds.
    pub fn h_query(&self) -> &[G1Affine] {
        &self.hl_query[..self.h_len]
    }

    /// The key's `l_query`, which [`PreparedCircuit::key`] no longer holds.
    pub fn l_query(&self) -> &[G1Affine] {
        &self.hl_query[self.h_len..]
    }

    /// The bases of `h_and_msms`'s joined MSM: both queries for a zkey, none for a gnark
    /// key, which keeps L and H apart.
    fn merged_query(&self) -> &[G1Affine] {
        match self.pk.h_basis {
            HBasis::SnarkjsOddCoset => &self.hl_query,
            HBasis::GnarkBitReversed => &[],
        }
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
    pub fn gather(&self, matrix: Matrix, witness: &[Fr]) -> Vec<Fr> {
        let mul = |v: RawFr, w: RawFr| v.mul(w);
        (0..self.domain.size())
            .into_par_iter()
            .map(|c| self.row(matrix, witness, c, &mul).to_fr())
            .collect()
    }

    /// Stage 0 whole: both gathers and `C = A*B` in one pass over the rows, so C is
    /// computed while the row's A and B are still in registers instead of in a third
    /// sweep that reads both vectors back.
    ///
    /// `a` gets room for `spare` more elements, which is where `h_and_msms` puts the
    /// private witness behind H.
    fn gather_abc(
        &self,
        witness: &[Fr],
        mul: impl Fn(RawFr, RawFr) -> RawFr + Sync,
        spare: usize,
    ) -> (Vec<Fr>, Vec<Fr>, Vec<Fr>) {
        let n = self.domain.size();
        let (mut a, mut b, mut c) = (
            Vec::with_capacity(n + spare),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        a.spare_capacity_mut()[..n]
            .par_iter_mut()
            .zip(b.spare_capacity_mut()[..n].par_iter_mut())
            .zip(c.spare_capacity_mut()[..n].par_iter_mut())
            .enumerate()
            .for_each(|(r, ((x, y), z))| {
                let p = self.row(Matrix::A, witness, r, &mul);
                let q = self.row(Matrix::B, witness, r, &mul);
                x.write(p.to_fr());
                y.write(q.to_fr());
                z.write(p.mul(q).to_fr());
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
        witness: &[Fr],
        c: usize,
        mul: &impl Fn(RawFr, RawFr) -> RawFr,
    ) -> RawFr {
        let m = matrix.index();
        let row_ptr = &self.pk.coeffs.row_ptr[m];
        let signal = &self.pk.coeffs.signal[m];
        let value_id = &self.pk.coeffs.value_id[m];
        let values = &self.pk.coeffs.values;
        let lo = row_ptr[c] as usize;
        let hi = row_ptr[c + 1] as usize;
        let mut acc = RawFr::ZERO;
        for k in lo..hi {
            // Most witness values on the profiled circuits are bits (an audit of matrix A
            // found only 27,776 of its 225,290 nonzeros touch a witness value that is
            // neither 0 nor 1), and a limb compare is far cheaper than the Montgomery
            // multiply it skips. Exact either way: adding zero and multiplying by one are
            // both bit-identical to the slow path. Off under constant work, where the skip
            // is the leak.
            let w = RawFr::from_fr(&witness[signal[k] as usize]);
            let v = RawFr::from_fr(&values[value_id[k] as usize]);
            if self.work == Work::Variable {
                if w.is_zero() {
                    continue;
                }
                if w == RAW_ONE {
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
        witness: &[Fr],
        t: &mut StageTimings,
        spare: usize,
    ) -> Result<HPoly, ProveError> {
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
        mut a: Vec<Fr>,
        mut b: Vec<Fr>,
        mut c: Vec<Fr>,
        t: &mut StageTimings,
    ) -> Vec<Fr> {
        // Stages 1-3, three vectors through iNTT -> coset shift -> NTT, concurrently.
        // The previous shape ran them one after another on the grounds that each
        // transform is already internally parallel and the three would fight for the
        // pool. Measured, that claim was wrong: one transform only scales 6.1-6.8x on
        // 12 cores, so sequential left a third of the machine idle, and running the
        // three at once takes stages 1-3 from 12.4 to 10.2 ms at 2^16 and from 23.9 to
        // 20.6 at 2^17 (csp warm medians, same session).
        //
        // The bit-reversed forms rather than `CpuNtt::ntt`: a decimation-in-frequency
        // inverse hands its output to a decimation-in-time forward with both permutations
        // cancelled, and the shift stage between them indexes its cached table in the
        // same order. Only the intermediate order changes; the stage 3 output is
        // identical to the bit, and the iNTT's 1/n rides the shift table for free.
        //
        // The three windows below overlap, like the MSM annotations. `ntt_us` takes the
        // whole wall-clock window, coset shift included, so from here `pointwise_us`
        // covers stage 4 only.
        let start = Instant::now();
        self.ntt
            .prepare_intt_coset_ntt(&self.domain, self.coset_shift);
        let pipeline = |v: &mut [Fr]| self.ntt.intt_coset_ntt(&self.domain, v, self.coset_shift);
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
                    let (x0, y, z) = (RawFr::from_fr(x), RawFr::from_fr(y), RawFr::from_fr(z));
                    *x = x0.mul(y).sub(z).to_fr();
                })
        );
        t.pointwise_us += start.elapsed().as_micros() as u64;

        // `b` and `c` are witness images too. `a` is now `H` and is zeroed when that drops.
        crate::scrub(&mut b);
        crate::scrub(&mut c);
        a
    }

    /// `A*B - C` on the odd coset, in place, to what gnark's `pk.G1.Z` is a basis for:
    /// the coefficients of `(A*B - C) / t` times `-2`, in bit-reversed order, the last of
    /// them checked zero. Stage 9 multiplies its result by `-1/2`.
    ///
    /// On the odd coset `t(x) = x^n - 1 = -1 - 1 = -2`, so dividing by `t` there is a
    /// constant, and one scalar multiplication of the MSM output pays it instead of `n`
    /// field multiplications here. A polynomial's coefficients do not depend on which coset
    /// it was evaluated on, so this coset and gnark's (its multiplicative generator) agree
    /// on them. The decimation-in-frequency inverse leaves them in bit-reversed order, the
    /// order gnark's `computeH` leaves them in and `pk.G1.Z` is laid out for, and the coset
    /// table then divides position `p` by `shift^bitrev(p)` along with the deferred `1/n`.
    fn to_gnark_coefficients(&self, h: &mut [Fr]) -> Result<(), ProveError> {
        self.ntt.intt_to_bitrev(&self.domain, h);
        self.ntt
            .coset_scale_bitrev(&self.domain, h, self.coset_shift_inv);
        // `bitrev(n - 1) = n - 1`, so the last slot is coefficient `n - 1`. `A*B - C` has
        // degree at most `2n - 2` and vanishes on the domain, so its quotient by `t` has
        // degree at most `n - 2`. C is `A*B` on the rows by construction, so this holds for
        // any witness at all: a nonzero here is the arithmetic above gone wrong, which is
        // what it is cheap enough to check for.
        let n = self.domain.size();
        if !h[n - 1].is_zero() {
            return Err(ProveError::Backend {
                backend: "cpu",
                reason: format!(
                    "H has a nonzero coefficient {}, so the quotient by the vanishing \
                     polynomial is not exact",
                    n - 1
                ),
            });
        }
        Ok(())
    }
}

impl PreparedCircuit for CpuCircuit {
    fn backend_name(&self) -> &'static str {
        "cpu"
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
    fn key(&self) -> &ProvingKey {
        &self.pk
    }

    fn compute_h(&self, witness: &[Fr], t: &mut StageTimings) -> Result<HPoly, ProveError> {
        self.compute_h_with(witness, t, 0)
    }

    fn msms(
        &self,
        witness: &[Fr],
        h: &HPoly,
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        self.check_witness(witness)?;
        self.refuse_gnark_key()?;
        // The CPU backend has nowhere else to keep H, so a device handle here can only
        // have come from another backend and there is nothing sane to do with it.
        let h = h.to_host().ok_or_else(|| ProveError::Backend {
            backend: "cpu",
            reason: "compute_h output came from another backend".to_string(),
        })?;
        let h_msm = |_| {
            stage!(
                "s9 MSM H -> G1 (borrowed)",
                self.msm.msm_g1(self.h_query(), h)
            )
        };
        self.msms_with(witness, h.len(), h_msm, false, t)
    }

    /// Stages 0-9 with `H` owned here, so stage 9 converts it in place rather than holding
    /// a standard-form copy beside it for the whole MSM: 64 MiB on a 2^21 domain. What is
    /// left in the buffer is still witness-derived, and the `HPoly` scrubs it on drop.
    ///
    /// Stages 8 and 9 are one MSM here, over `hl_query` with the private witness copied in
    /// behind H, and `l_g1` carries their sum with `h_g1` zero: assembly only adds them.
    /// One Pippenger over both pays one set of bucket reductions instead of two and sizes
    /// its window on the combined count. `msms`, which the trace runs, and
    /// `G16_MSM_SERIAL` keep the two apart.
    fn h_and_msms(&self, witness: &[Fr], t: &mut StageTimings) -> Result<MsmOutputs, ProveError> {
        let n_priv = self.pk.n_vars.saturating_sub(self.pk.n_public + 1);
        let merged = !self.serial
            && self.pk.h_basis == HBasis::SnarkjsOddCoset
            && self.merged_query().len() == self.domain.size() + n_priv;
        let spare = if merged { n_priv } else { 0 };
        let mut h = stage!(
            "stages 0-4 compute_h",
            self.compute_h_with(witness, t, spare)
        )?;
        let HPoly::Host(h) = &mut h else {
            unreachable!("the CPU backend's compute_h returns H on the host");
        };
        let len = h.len();
        if !merged {
            let h_msm = |_| {
                stage!(
                    "s9 MSM H -> G1",
                    self.msm.msm_g1_in_place(self.h_query(), h)
                )
            };
            return stage!(
                "stages 5-9 msms",
                self.msms_with(witness, len, h_msm, false, t)
            );
        }
        let hl_msm = |grouped| {
            // Into the room `compute_h_with` left, so no reallocation leaves an unscrubbed
            // copy of H behind. `msms_with` has checked the private witness against
            // `l_query` by now. With the witness grouped L is an MSM of its own, and zeros
            // stand behind H, which the scan drops: H keeps `hl_query`'s table or rows.
            debug_assert!(h.capacity() >= len + n_priv);
            if grouped {
                h.resize(len + n_priv, Fr::zero());
            } else {
                h.extend_from_slice(&witness[self.pk.n_public + 1..]);
            }
            stage!(
                "s8+9 MSM L and H -> G1",
                match (&self.shifted.hl, &self.packed.hl) {
                    (Some(s), _) => self.msm.msm_g1_shifted_in_place(&self.hl_query, s, h),
                    (None, Some(p)) => self.msm.msm_g1_packed_in_place(&self.hl_query, p, h),
                    (None, None) => self.msm.msm_g1_in_place(&self.hl_query, h),
                }
            )
        };
        stage!(
            "stages 5-9 msms",
            self.msms_with(witness, len, hl_msm, true, t)
        )
    }

    /// Stages 1-9 from the caller's rows, which is the only way a gnark key proves. The rows
    /// are copied into domain-sized buffers, zero padded, because the transforms run in
    /// place; the caller's slices are only read.
    fn h_and_msms_from_rows(
        &self,
        witness: &[Fr],
        a_rows: &[Fr],
        b_rows: &[Fr],
        t: &mut StageTimings,
    ) -> Result<MsmOutputs, ProveError> {
        self.check_witness(witness)?;
        let n = self.domain.size();
        if a_rows.len() != b_rows.len() || a_rows.len() > n {
            return Err(ProveError::Backend {
                backend: "cpu",
                reason: format!(
                    "A.w has {} rows and B.w has {}; both must be one per constraint, at most \
                     the domain size {n}",
                    a_rows.len(),
                    b_rows.len()
                ),
            });
        }

        // Stage 0, handed over. C is A*B on the rows for the reason `compute_h` gives, and
        // the padding rows are zero in all three.
        let start = Instant::now();
        let pad = |rows: &[Fr]| {
            let mut v = Vec::with_capacity(n);
            v.extend_from_slice(rows);
            v.resize(n, Fr::zero());
            v
        };
        let (a, b) = stage!(
            "s0 pad A.w and B.w (concurrent)",
            rayon::join(|| pad(a_rows), || pad(b_rows))
        );
        let c: Vec<Fr> = stage!(
            "s0 build C = A*B pointwise (rows)",
            a.par_iter()
                .zip(b.par_iter())
                .map(|(x, y)| RawFr::from_fr(x).mul(RawFr::from_fr(y)).to_fr())
                .collect()
        );
        t.gather_us += start.elapsed().as_micros() as u64;

        // Wrapped at once, so `H` is scrubbed on every return below.
        let mut h = HPoly::Host(self.coset_h(a, b, c, t));
        let HPoly::Host(h) = &mut h else {
            unreachable!("built on the host one line up");
        };
        match self.pk.h_basis {
            HBasis::SnarkjsOddCoset => {
                let len = h.len();
                let h_msm = |_| {
                    stage!(
                        "s9 MSM H -> G1 (rows)",
                        self.msm.msm_g1_in_place(self.h_query(), h)
                    )
                };
                stage!(
                    "stages 5-9 msms (rows)",
                    self.msms_with(witness, len, h_msm, false, t)
                )
            }
            HBasis::GnarkBitReversed => {
                let start = Instant::now();
                stage!(
                    "s4 H to gnark's coefficients",
                    self.to_gnark_coefficients(h)
                )?;
                t.ntt_us += start.elapsed().as_micros() as u64;
                let len = n - 1;
                // `-1/2` is `1 / t` on the odd coset, see `to_gnark_coefficients`.
                let scale = -Fr::from(2u64).inverse().expect("2 is invertible mod r");
                let h_msm = |_| {
                    stage!(
                        "s9 MSM H -> G1 (gnark rows)",
                        self.msm.msm_g1_in_place(self.h_query(), &mut h[..len]) * scale
                    )
                };
                stage!(
                    "stages 5-9 msms (gnark rows)",
                    self.msms_with(witness, len, h_msm, false, t)
                )
            }
        }
    }
}

impl CpuCircuit {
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
    ) -> Result<MsmOutputs, ProveError> {
        let n = self.domain.size();
        let want_h = self.pk.h_basis.bases(n);
        if h_len != want_h {
            return Err(ProveError::Backend {
                backend: "cpu",
                reason: match self.pk.h_basis {
                    HBasis::SnarkjsOddCoset => {
                        format!("h has {h_len} entries, domain size is {n}")
                    }
                    HBasis::GnarkBitReversed => format!(
                        "h has {h_len} entries, a gnark key on a domain of {n} needs {want_h}"
                    ),
                },
            });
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
                return Err(ProveError::Backend {
                    backend: "cpu",
                    reason: format!("{name} has {got} bases, n_vars is {}", self.pk.n_vars),
                });
            }
        }
        if self.h_query().len() != want_h {
            let got = self.h_query().len();
            return Err(ProveError::Backend {
                backend: "cpu",
                reason: match self.pk.h_basis {
                    HBasis::SnarkjsOddCoset => {
                        format!("h_query has {got} bases, domain size is {n}")
                    }
                    HBasis::GnarkBitReversed => format!(
                        "h_query has {got} bases, a gnark key on a domain of {n} needs {want_h}"
                    ),
                },
            });
        }

        // Section 8 covers the private wires only: witness[0] is the constant 1 and
        // witness[1..=n_public] are the public inputs, both of which the verifier folds
        // into L_bar through IC instead.
        let l_scalars = &witness[self.pk.n_public + 1..];
        if l_scalars.len() != self.l_query().len() {
            return Err(ProveError::Backend {
                backend: "cpu",
                reason: format!(
                    "l_query has {} bases, private witness is {} long",
                    self.l_query().len(),
                    l_scalars.len()
                ),
            });
        }

        // The witness MSMs share one grouping, when the witness repeats values enough.
        let start = Instant::now();
        let groups = self.groups(witness);
        let groups = groups.as_ref();
        let merged = merged && groups.is_none();
        let n_pub = self.pk.n_public + 1;
        let l_msm = || match groups {
            Some(g) => self.msm.msm_g1_grouped(self.l_query(), g, n_pub),
            None => self.msm.msm_g1(self.l_query(), l_scalars),
        };

        // `G16_MSM_SERIAL` trades the overlap below for a per-MSM cost: the five run one
        // after another, each still parallel over the pool, and `msm_us` becomes their sum
        // and the grouping's.
        // Overlapped, every MSM's thread steals the others' chunks while it waits, so all
        // five finish near the end and no per-MSM number would mean anything.
        if self.serial {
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
}

impl CpuCircuit {
    /// Stage 5, grouped, or through its shifted table or packed bases when there is one.
    fn msm_a(&self, witness: &[Fr], groups: Option<&Groups>) -> G1Projective {
        let q = &self.pk.a_query;
        if let Some(g) = groups {
            return self.msm.msm_g1_grouped(q, g, 0);
        }
        match (&self.shifted.a, &self.packed.a) {
            (Some(s), _) => self.msm.msm_g1_shifted(q, s, witness),
            (None, Some(p)) => self.msm.msm_g1_packed(q, p, witness),
            (None, None) => self.msm.msm_g1(q, witness),
        }
    }

    /// Stage 6, grouped, or through its shifted table or packed bases when there is one.
    fn msm_b_g2(&self, witness: &[Fr], groups: Option<&Groups>) -> G2Projective {
        let q = &self.pk.b_g2_query;
        if let Some(g) = groups {
            return self.msm.msm_g2_grouped(q, g, 0);
        }
        match (&self.shifted.b_g2, &self.packed.b_g2) {
            (Some(s), _) => self.msm.msm_g2_shifted(q, s, witness),
            (None, Some(p)) => self.msm.msm_g2_packed(q, p, witness),
            (None, None) => self.msm.msm_g2(q, witness),
        }
    }

    /// Stage 7, grouped, or through its shifted table or packed bases when there is one.
    fn msm_b_g1(&self, witness: &[Fr], groups: Option<&Groups>) -> G1Projective {
        let q = &self.pk.b_g1_query;
        if let Some(g) = groups {
            return self.msm.msm_g1_grouped(q, g, 0);
        }
        match (&self.shifted.b_g1, &self.packed.b_g1) {
            (Some(s), _) => self.msm.msm_g1_shifted(q, s, witness),
            (None, Some(p)) => self.msm.msm_g1_packed(q, p, witness),
            (None, None) => self.msm.msm_g1(q, witness),
        }
    }
}

/// `f`'s result and its wall time in microseconds.
fn timed<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let t0 = Instant::now();
    let out = f();
    (out, t0.elapsed().as_micros() as u64)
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
        let circuit = CpuCircuit::new(pk).unwrap();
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
        let Err(err) = CpuCircuit::new(pk) else {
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
        let circuit = CpuCircuit::new(csr_key()).unwrap();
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
        Some(ProvingKey::load(&path).unwrap())
    }

    #[test]
    fn rejects_a_domain_that_would_round_up() {
        for size in [0, 3, 3072] {
            let Some(mut pk) = tiny_key() else { return };
            pk.domain_size = size;
            let Err(err) = CpuCircuit::new(pk) else {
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
        let Err(err) = CpuCircuit::new(pk) else {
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
        let Err(err) = CpuCircuit::new(pk) else {
            panic!("accepted n_public == n_vars");
        };
        assert!(err.to_string().contains("exceeds n_vars"), "{err}");
    }

    #[test]
    fn gather_bit_shortcuts_match_multiplication() {
        let Some(pk) = tiny_key() else { return };
        let circuit = CpuCircuit::new(pk).unwrap();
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
        let variable = CpuCircuit::new(pk).unwrap();
        let mut constant = CpuCircuit::new(pk2).unwrap();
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
        let load = || CpuCircuit::new(ProvingKey::load(&dir.join("circuit.zkey")).unwrap());
        let witness = snarkrs_formats::wtns::Witness::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;
        let plain = load().unwrap();
        let mut shifted = load().unwrap();
        let none = Shifted::build(&shifted, MemPolicy::Limit(1 << 10));
        assert!(none.hl.is_none() && none.a.is_none() && none.b_g2.is_none());
        shifted.shifted = Shifted::build(&shifted, MemPolicy::Limit(usize::MAX));
        shifted.packed = Packed::build(&shifted, MemPolicy::Auto);
        let (s, p) = (&shifted.shifted, &shifted.packed);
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
        let mut plain = CpuCircuit::new(pk).unwrap();
        let mut grouped = CpuCircuit::new(pk2).unwrap();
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
        grouped.msm.constant_work = true;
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
        let load = || CpuCircuit::new(ProvingKey::load(&dir.join("circuit.zkey")).unwrap());
        let witness = snarkrs_formats::wtns::Witness::load(&dir.join("circuit.wtns"))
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
        tabled.shifted = Shifted::build(&tabled, MemPolicy::Limit(usize::MAX));
        tabled.packed = Packed::build(&tabled, MemPolicy::Auto);
        let mut constant = load().unwrap();
        constant.group = Some(true);
        constant.work = Work::Constant;
        constant.msm.constant_work = true;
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
            CpuCircuit::new(ProvingKey::load(&dir.join("circuit.zkey")).unwrap()).unwrap();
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
        let witness = snarkrs_formats::wtns::Witness::load(&dir.join("circuit.wtns"))
            .unwrap()
            .0;
        let mut t = StageTimings::default();
        circuit.packed = Packed::build(&circuit, MemPolicy::Limit(usize::MAX));
        let want = circuit.h_and_msms(&witness, &mut t).unwrap();
        circuit.packed = Packed::build(&circuit, MemPolicy::Limit(hl));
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
            let domain = Domain::new(n).unwrap();
            let shift = domain.proving_coset_shift().unwrap();
            assert_eq!(shift * shift, domain.group_gen(), "n = {n}");
            assert_eq!(shift.pow([n as u64]), -Fr::one(), "n = {n}");
            // And therefore the coset misses the domain entirely, which is what makes
            // A*B - C nonzero on it.
            assert_ne!(shift.pow([n as u64]), Fr::one(), "n = {n}");
        }
    }
}
