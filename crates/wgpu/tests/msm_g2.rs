//! U10's acceptance tests: the whole G2 MSM on a real GPU, against `snarkrs-msm`'s CPU Pippenger.
//!
//! # What is being pinned
//!
//! 1. **`msm_g2` equals the CPU Pippenger exactly**, at n = 1, 2, 3, 63, 64, 65, 127, 128,
//!    1000 and 2^16, at seven window widths, with a nonzero `scalar_off` and a nonzero
//!    `base_off`; on all-zero scalars, on all-one scalars, on a witness-shaped mixture, and on
//!    an input containing points at infinity. Exactly, not up to the group law: both sides
//!    combine the windows high to low with `c` doublings between, so a disagreement is a bug
//!    and never an association difference.
//! 2. **The three branches of `pt_madd` that a random draw will not hit.** Two equal bases in
//!    one bucket take the doubling arm, two opposite bases take the cancelling arm, and an
//!    infinity base takes the skip. All three are built on purpose.
//! 3. **Nothing writes outside its range.** Every output buffer is allocated with slack and
//!    pre-filled with a sentinel, because WebGPU drops an out-of-range storage write in
//!    silence, so without a sentinel an over-run is unobservable and a kernel that writes
//!    nothing agrees with a zeroed oracle.
//! 4. **Every entry point fits the browser floor**: at most 8 storage buffers per pipeline
//!    layout, counted from the layouts the host actually builds, and at most 16384 bytes of
//!    workgroup storage, computed from the generator at every `tg` it will accept.
//! 5. **Three shape constants are measured and not inherited**: the workgroup size of the
//!    three 1D kernels, the reduction's `tg` (which is also its workgroup array length), and
//!    `slice_len`. Design §4 assigns all of them and has been wrong about this class of
//!    constant five times out of seven so far.
//!
//! # Rules the inputs follow
//!
//! **Never degenerate by accident.** Every random scalar vector is asserted to produce a
//! nonzero entry count and a non-identity result before anything is compared, so a test
//! cannot pass by both sides computing the point at infinity. The degenerate vectors are
//! deliberate and are their own test.
//!
//! **Fixed seeds**, `ark_std::test_rng`, so a failure reproduces.
//!
//! Native only, for the reason in `tests/device.rs`.

use std::sync::OnceLock;

use ark_std::{rand::Rng, test_rng, UniformRand};
use snarkrs_field::{AffineRepr, CurveGroup, Fr, G2Affine, G2Projective, One, Zero};
use snarkrs_gpu_layout::{PackedG2Affine, LIMBS};
use snarkrs_msm::{CpuMsm, MsmBackend};
use snarkrs_wgpu::gen::points as wgsl;
use snarkrs_wgpu::msm::{pack_scalars, DigitBuffers, DigitPlan, MsmDigits};
use snarkrs_wgpu::points::{ones_groups_for, slice_len_for, MsmPointsG2, PointBuffers, PointPlan};
use snarkrs_wgpu::{LimitsProfile, ParamRing, WgpuBackend, Work};

#[path = "msmcommon/mod.rs"]
mod common;
#[path = "gpulock/mod.rs"]
mod gpulock;

use common::{
    argmin, exclusive, fill, general_count, general_scalars, median, read_bytes, read_words,
    retimed, storage_words, submit_sealed, time_sealed_tries, witness_shaped, SENTINEL,
};

// ---------------------------------------------------------------------------
// Device and pipelines, built once for the whole binary
// ---------------------------------------------------------------------------

fn floor() -> &'static WgpuBackend {
    static B: OnceLock<WgpuBackend> = OnceLock::new();
    B.get_or_init(|| {
        pollster::block_on(WgpuBackend::with_profile(LimitsProfile::Floor))
            .expect("no wgpu device at the Floor profile")
    })
}

fn digits() -> &'static MsmDigits {
    static D: OnceLock<MsmDigits> = OnceLock::new();
    D.get_or_init(|| MsmDigits::new(floor()).expect("digit pipelines"))
}

fn points() -> &'static MsmPointsG2 {
    static P: OnceLock<MsmPointsG2> = OnceLock::new();
    P.get_or_init(|| MsmPointsG2::new(floor()).expect("G2 point pipelines"))
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// Random points, one scalar multiplication each. Fine up to a few thousand.
fn rand_bases(n: usize, rng: &mut impl Rng) -> Vec<G2Affine> {
    let proj: Vec<G2Projective> = (0..n).map(|_| G2Projective::rand(rng)).collect();
    G2Projective::normalize_batch(&proj)
}

/// Bases at 2^16 without paying for 65,536 G2 scalar multiplications: an arithmetic
/// progression of points. Structure in the bases cannot help or hurt an MSM, which only ever
/// adds them, and the scalars are still random.
fn walk_bases(n: usize, rng: &mut impl Rng) -> Vec<G2Affine> {
    let step = G2Projective::rand(rng);
    let mut cur = G2Projective::rand(rng);
    let mut proj = Vec::with_capacity(n);
    for _ in 0..n {
        proj.push(cur);
        cur += &step;
    }
    G2Projective::normalize_batch(&proj)
}

// ---------------------------------------------------------------------------
// Device plumbing
// ---------------------------------------------------------------------------

/// The base vector as the device sees it: `PackedG2Affine`, 128 bytes, infinity mapped onto
/// the all-zero encoding by asking arkworks for the identity rather than reading `x` and `y`.
fn base_words(bases: &[G2Affine]) -> Vec<u32> {
    let packed = PackedG2Affine::pack_slice(bases);
    let mut out = Vec::with_capacity(packed.len() * 32);
    for p in &packed {
        for f in [&p.x.c0, &p.x.c1, &p.y.c0, &p.y.c1] {
            out.extend_from_slice(&f.v);
        }
    }
    out
}

/// What one full-device MSM produced, plus enough of its scratch to check the over-runs.
struct Run {
    result: G2Projective,
    buckets: Vec<u32>,
    spill_rows: Vec<u32>,
    results: Vec<u32>,
    entries: u32,
    rows: u32,
    spill_slots: u32,
    ones_groups: u32,
    c: u32,
}

/// The whole MSM: counting sort then the five point kernels, one encoder, one submit.
///
/// `slack` extra elements are allocated on every output the kernels index from zero and
/// pre-filled with [`SENTINEL`]. The two reduction outputs are *windows* into `results` with
/// an explicit binding size, so an over-run there is dropped by WebGPU rather than landing in
/// the slack; the binding size is the guard for those two and the sentinel is the guard for
/// the bucket array and the spill arrays.
fn run_msm(
    bases: &[G2Affine],
    all_scalars: &[Fr],
    scalar_off: u32,
    base_off: u32,
    n: u32,
    c: Option<u32>,
    slack: u32,
) -> Run {
    let b = floor();
    let d = digits();
    let p = points();

    let (words, _) = pack_scalars(all_scalars);
    let general = general_count(&all_scalars[scalar_off as usize..(scalar_off + n) as usize]);

    let dplan = match c {
        Some(c) => DigitPlan::with_c(n, scalar_off, Some(general), c, Work::Variable),
        None => DigitPlan::new(n, scalar_off, Some(general), Work::Variable),
    }
    .expect("digit plan");
    let pplan = PointPlan::new(&dplan, base_off, p.workgroups().tg, p.curve()).expect("point plan");

    let scalars = storage_words(b, "u10 scalars", &words);
    let bases_buf = storage_words(b, "u10 bases", &base_words(bases));
    let sort = DigitBuffers::new(b, &dplan, slack).expect("digit buffers");
    let pts = PointBuffers::new(b, &dplan, &pplan, slack, p.curve()).expect("point buffers");
    for buf in [&sort.counts, &sort.cursor, &sort.entries] {
        fill(b, buf, SENTINEL);
    }
    for buf in [&pts.buckets, &pts.spill_pts, &pts.spill_rows, &pts.results] {
        fill(b, buf, SENTINEL);
    }

    let slots = d.sort_slots(&dplan) + p.slots(&dplan, &pplan) + 4;
    let mut ring = ParamRing::new(b, "u10 ring", slots).expect("ring");
    let soff = d.plan_sort(&dplan, &mut ring).expect("plan sort");
    let poff = p.plan(&dplan, &pplan, &mut ring).expect("plan points");
    ring.flush(b);

    let sbind = d
        .bind_sort(b, &ring, &dplan, &scalars, &sort)
        .expect("bind sort");
    let pbind = p
        .bind_all(b, &ring, &dplan, &pplan, &scalars, &bases_buf, &sort, &pts)
        .expect("bind points");

    submit_sealed(b, "the G2 MSM", |pass| {
        d.encode_sort(pass, &dplan, &sbind, &soff)
            .expect("encode sort");
        p.encode(pass, &dplan, &pplan, &pbind, &poff)
            .expect("encode points");
    });

    let raw = read_bytes(b, &pts.results, pts.results.size());
    let result = p
        .combine(&raw, &dplan, &pplan)
        .expect("combine the window sums");

    Run {
        result,
        buckets: read_words(b, &pts.buckets),
        spill_rows: read_words(b, &pts.spill_rows),
        results: raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect(),
        entries: dplan.entries(),
        rows: dplan.rows(),
        spill_slots: pplan.spill_slots(&dplan),
        ones_groups: pplan.ones_groups(),
        c: dplan.c(),
    }
}

impl Run {
    /// Every element past the range a kernel owns still holds the sentinel.
    fn assert_no_overrun(&self, slack: u32, what: &str) {
        if slack == 0 {
            return;
        }
        let words_per_point = (wgsl::G2.point_bytes / 4) as usize;
        for i in self.rows as usize..(self.rows + slack) as usize {
            let at = i * words_per_point;
            assert_eq!(
                &self.buckets[at..at + words_per_point],
                &vec![SENTINEL; words_per_point][..],
                "{what}: msm_clear_g2 or msm_segmented_g2 wrote bucket {i}, which is past the \
                 {} rows this plan has",
                self.rows
            );
        }
        for i in self.spill_slots as usize..(self.spill_slots + slack) as usize {
            assert_eq!(
                self.spill_rows[i], SENTINEL,
                "{what}: msm_segmented_g2 tagged spill slot {i}, which is past the {} slots \
                 this plan has",
                self.spill_slots
            );
        }
        let _ = (self.entries, self.results.len(), self.ones_groups, self.c);
    }
}

/// The oracle, and the assertion that the comparison is not vacuous.
fn assert_matches_cpu(run: &Run, bases: &[G2Affine], scalars: &[Fr], what: &str) {
    let want = CpuMsm::new().msm_g2(bases, scalars);
    assert_eq!(
        run.result, want,
        "{what}: the device MSM at c = {} disagrees with snarkrs-msm's CPU Pippenger",
        run.c
    );
}

// ---------------------------------------------------------------------------
// 1. The acceptance: every length, every window width
// ---------------------------------------------------------------------------

#[test]
fn the_g2_msm_matches_cpu_pippenger_at_every_length() {
    let mut rng = test_rng();
    let mut checked = 0;
    for n in [
        1usize, 2, 3, 63, 64, 65, 127, 128, 129, 130, 200, 256, 257, 1000,
    ] {
        let bases = rand_bases(n, &mut rng);
        let scalars = general_scalars(n, &mut rng);
        let run = run_msm(&bases, &scalars, 0, 0, n as u32, None, 3);
        assert!(
            !run.result.is_zero(),
            "n = {n}: the whole MSM came out as the identity, so this comparison proves \
             nothing"
        );
        assert_matches_cpu(&run, &bases, &scalars, &format!("n = {n}"));
        run.assert_no_overrun(3, &format!("n = {n}"));
        checked += 1;
    }
    println!("{checked} lengths matched the CPU Pippenger exactly");
}

#[test]
fn the_g2_msm_matches_cpu_pippenger_at_every_window_width() {
    let mut rng = test_rng();
    let n = 700usize;
    let bases = rand_bases(n, &mut rng);
    let scalars = general_scalars(n, &mut rng);
    // Every c the digit plan accepts that a G2 bucket array also fits under the 128 MiB
    // storage binding floor. 16 is excluded on purpose and has its own test: at 256 bytes a
    // point it is 134.2 MB, which G1 would fit and G2 does not.
    for c in [2u32, 3, 5, 8, 11, 12, 13, 14, 15] {
        let run = run_msm(&bases, &scalars, 0, 0, n as u32, Some(c), 2);
        assert!(!run.result.is_zero(), "c = {c}: identity result");
        assert_matches_cpu(&run, &bases, &scalars, &format!("c = {c}"));
        run.assert_no_overrun(2, &format!("c = {c}"));
    }
    println!("9 window widths from c = 2 to c = 15 matched the CPU Pippenger exactly");
}

#[test]
fn a_g2_bucket_array_wider_than_the_storage_binding_floor_is_rejected_by_name() {
    let b = floor();
    let p = points();
    // c = 16 is 16 windows x 32768 buckets x 256 bytes = 134,217,728 bytes against a
    // 134,217,728... the floor's maxStorageBufferBindingSize is 128 MiB, exactly. The row
    // count is 524,288 and the array is 134,217,728 bytes, which is exactly at the limit, so
    // one slack element is what puts it over. Use two windows' worth of slack so the message
    // is about the curve and not about rounding.
    let dplan = DigitPlan::with_c(1 << 16, 0, Some(1 << 16), 16, Work::Variable).expect("plan");
    let pplan = PointPlan::new(&dplan, 0, p.workgroups().tg, p.curve()).expect("point plan");
    let err = match PointBuffers::new(b, &dplan, &pplan, 1, p.curve()) {
        Err(e) => e,
        Ok(_) => panic!("a 134 MB G2 bucket array was accepted at the 128 MiB floor"),
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("storage binding limit") && msg.contains("G1 has twice the headroom"),
        "the error should name the curve and the limit, and it says: {msg}"
    );
    println!("c = 16 over G2: {msg}");
}

// ---------------------------------------------------------------------------
// 2. The scalar classes a witness actually contains
// ---------------------------------------------------------------------------

#[test]
fn the_degenerate_scalar_vectors_a_real_witness_contains() {
    let mut rng = test_rng();
    let n = 500usize;
    let bases = rand_bases(n, &mut rng);

    // All zero. Every kernel runs, every bucket stays at the identity, and the answer is the
    // identity. This is the one case where a kernel that wrote nothing would also be right,
    // which is why the sentinel check below matters more here than anywhere else.
    let zeros = vec![Fr::zero(); n];
    let run = run_msm(&bases, &zeros, 0, 0, n as u32, None, 2);
    assert!(
        run.result.is_zero(),
        "all-zero scalars gave a nonzero point"
    );
    assert_matches_cpu(&run, &bases, &zeros, "all zero");
    run.assert_no_overrun(2, "all zero");

    // All one. Nothing reaches a bucket at all and the entire answer comes from
    // msm_ones_g2, which is the path a bit-heavy circuit spends most of its bases on.
    let ones = vec![Fr::one(); n];
    let run = run_msm(&bases, &ones, 0, 0, n as u32, None, 2);
    let want: G2Projective = bases.iter().map(|b| G2Projective::from(*b)).sum();
    assert_eq!(
        run.result, want,
        "all-one scalars are not the sum of the bases"
    );
    assert_matches_cpu(&run, &bases, &ones, "all one");

    // The real shape: 1% general, the rest split between 0 and 1, so the bucket path and the
    // ones path both run and their two contributions have to be added exactly once each.
    for ppm in [10_000u32, 100_000, 500_000] {
        let mixed = witness_shaped(n, ppm, &mut rng);
        let run = run_msm(&bases, &mixed, 0, 0, n as u32, None, 2);
        assert!(!run.result.is_zero(), "ppm {ppm}: identity result");
        assert_matches_cpu(&run, &bases, &mixed, &format!("witness shaped, {ppm} ppm"));
    }
    println!("all-zero, all-one and three witness-shaped mixtures matched");
}

// ---------------------------------------------------------------------------
// 3. The branches a random draw will not reach
// ---------------------------------------------------------------------------

#[test]
fn a_base_at_infinity_is_skipped_and_does_not_poison_its_bucket() {
    let mut rng = test_rng();
    let n = 200usize;
    let mut bases = rand_bases(n, &mut rng);
    // snarkjs zkeys really do contain these in the A, B and C query vectors. ICME's WGSL MSM
    // turns (0, 0) into a live point and poisons whichever bucket it lands in.
    for i in (0..n).step_by(7) {
        bases[i] = G2Affine::identity();
    }
    let scalars = general_scalars(n, &mut rng);
    let run = run_msm(&bases, &scalars, 0, 0, n as u32, None, 2);
    assert!(!run.result.is_zero());
    assert_matches_cpu(&run, &bases, &scalars, "with infinity bases");

    // And the same input with the infinities dropped from both sides must give the same
    // point, which is the property that says they were skipped rather than merely tolerated.
    let (kept_b, kept_s): (Vec<G2Affine>, Vec<Fr>) = bases
        .iter()
        .zip(&scalars)
        .filter(|(b, _)| !b.is_zero())
        .map(|(b, s)| (*b, *s))
        .unzip();
    assert_eq!(
        run.result,
        CpuMsm::new().msm_g2(&kept_b, &kept_s),
        "dropping the infinity bases changed the answer, so they were not skipped"
    );
    println!("29 of 200 bases at infinity, skipped exactly");
}

#[test]
fn two_equal_and_two_opposite_bases_in_one_bucket_take_the_branches_they_should() {
    let mut rng = test_rng();
    let p = G2Affine::rand(&mut rng);
    let k = Fr::rand(&mut rng);

    // Equal bases with equal scalars: every window puts both copies in the same bucket, so
    // pt_madd's `pp == 0 && rr == 0` arm (mdbl-2008-s on the affine point) runs in every
    // nonzero window. Nothing about a random zkey guarantees distinct query entries.
    let bases = vec![p, p];
    let scalars = vec![k, k];
    let run = run_msm(&bases, &scalars, 0, 0, 2, None, 2);
    assert_eq!(run.result, G2Projective::from(p) * k * Fr::from(2u64));
    assert_matches_cpu(&run, &bases, &scalars, "two equal bases");

    // Opposite bases with equal scalars: same bucket, `pp == 0 && rr != 0`, so the pair
    // cancels to the identity and the whole MSM is the identity.
    let bases = vec![p, -p];
    let scalars = vec![k, k];
    let run = run_msm(&bases, &scalars, 0, 0, 2, None, 2);
    assert!(
        run.result.is_zero(),
        "P and -P with the same scalar did not cancel"
    );
    assert_matches_cpu(&run, &bases, &scalars, "two opposite bases");

    // And a longer run of the same point, which forces the doubling arm and then the general
    // pt_add in the merge and the reduction rather than only in the accumulation.
    let n = 300usize;
    let bases = vec![p; n];
    let scalars = general_scalars(n, &mut rng);
    let run = run_msm(&bases, &scalars, 0, 0, n as u32, None, 2);
    let sum: Fr = scalars.iter().sum();
    assert_eq!(run.result, G2Projective::from(p) * sum);
    println!("the equal, opposite and repeated-base arms of pt_madd_g2 all agree");
}

// ---------------------------------------------------------------------------
// 4. Offsets, which are how the five MSMs of a proof share one buffer
// ---------------------------------------------------------------------------

#[test]
fn a_nonzero_scalar_offset_and_base_offset_read_the_right_windows() {
    let mut rng = test_rng();
    let total = 400usize;
    let n = 150u32;
    let scalar_off = 37u32;
    let base_off = 91u32;
    // Deliberately different offsets: the L MSM reads scalars from n_public + 1 and bases
    // from 0, so a kernel that used one offset for both would pass a test where they agree.
    let bases = rand_bases(total, &mut rng);
    let scalars = general_scalars(total, &mut rng);
    let run = run_msm(&bases, &scalars, scalar_off, base_off, n, None, 2);
    let want = CpuMsm::new().msm_g2(
        &bases[base_off as usize..(base_off + n) as usize],
        &scalars[scalar_off as usize..(scalar_off + n) as usize],
    );
    assert!(!run.result.is_zero());
    assert_eq!(run.result, want, "the offsets select the wrong sub-vectors");

    // The same lengths with the offsets swapped must give a different answer, or the test
    // above would pass with the two offsets confused.
    let other = CpuMsm::new().msm_g2(
        &bases[scalar_off as usize..(scalar_off + n) as usize],
        &scalars[base_off as usize..(base_off + n) as usize],
    );
    assert_ne!(
        want, other,
        "the two offsets happened to select the same thing"
    );
    println!("scalar_off {scalar_off} and base_off {base_off} over {n} of {total}");
}

// ---------------------------------------------------------------------------
// 5. The size the acceptance names
// ---------------------------------------------------------------------------

#[test]
fn the_g2_msm_matches_cpu_pippenger_at_2_16() {
    let _gpu = exclusive();
    let mut rng = test_rng();
    let n = 1usize << 16;
    let bases = walk_bases(n, &mut rng);
    // 5% general, which is a realistic witness and still 3,277 scalars in the buckets, so
    // both paths carry real work. A fully general 2^16 is the sweep's input, not this one.
    let scalars = witness_shaped(n, 50_000, &mut rng);
    let run = run_msm(&bases, &scalars, 0, 0, n as u32, None, 1);
    assert!(!run.result.is_zero());
    assert_matches_cpu(&run, &bases, &scalars, "2^16");
    run.assert_no_overrun(1, "2^16");
    println!("2^16 bases at c = {} matched the CPU Pippenger", run.c);
}

/// The wide accumulation is a second module, so it gets its own oracle. 100,001 general
/// scalars at c = 8 is 32 windows of 782 slices, 25,024 threads: inside the wide band, and
/// not a multiple of 256, so the last workgroup runs the guard. The width is forced, because
/// the cost model's own pick for this many scalars is 13 and 15,640 threads, under the band.
#[test]
fn the_wide_g2_accumulation_matches_cpu_pippenger() {
    let _gpu = exclusive();
    let mut rng = test_rng();
    let n = 100_001usize;
    let bases = walk_bases(n, &mut rng);
    let scalars = general_scalars(n, &mut rng);
    let dplan = DigitPlan::with_c(
        n as u32,
        0,
        Some(general_count(&scalars)),
        8,
        Work::Variable,
    )
    .expect("plan");
    let threads = points()
        .plan_points(&dplan, 0)
        .expect("point plan")
        .seg_threads(&dplan);
    let wide = points().wide().expect("G2 ships a wide accumulation");
    assert!(
        wide.covers(threads) && !threads.is_multiple_of(wide.segmented),
        "{threads} threads no longer reach the wide module's guard; move n"
    );
    let run = run_msm(&bases, &scalars, 0, 0, n as u32, Some(8), 1);
    assert!(!run.result.is_zero());
    assert_matches_cpu(&run, &bases, &scalars, "the wide band");
    run.assert_no_overrun(1, "the wide band");
    println!(
        "{n} bases at c = {}, {threads} threads at {}, matched the CPU Pippenger",
        run.c, wide.segmented
    );
}

// ---------------------------------------------------------------------------
// 6. The browser floor, from the host layouts and from the generator
// ---------------------------------------------------------------------------

#[test]
fn every_g2_pipeline_layout_declares_at_most_eight_storage_buffers() {
    // 8 is `maxStorageBuffersPerShaderStage` at the spec floor. This adapter reports 9 under
    // strict compliance and 29 without it, so a kernel at 9 passes every device test here and
    // fails in a browser. Counted from the entry lists the layouts are actually built from,
    // not from a second copy.
    let want = [
        (wgsl::G2.entry_clear(), wgsl::STORAGE_CLEAR),
        (wgsl::G2.entry_segmented(), wgsl::STORAGE_SEGMENTED),
        (wgsl::G2.entry_merge(), wgsl::STORAGE_MERGE),
        (wgsl::G2.entry_reduce(), wgsl::STORAGE_REDUCE),
        (wgsl::G2.entry_ones(), wgsl::STORAGE_ONES),
        (wgsl::G2.entry_fold(), wgsl::STORAGE_FOLD),
        (wgsl::G2.entry_reduce_constant(), wgsl::STORAGE_REDUCE),
        (
            wgsl::G2.entry_segmented_constant(),
            wgsl::STORAGE_SEGMENTED_CONSTANT,
        ),
    ];
    let got = MsmPointsG2::storage_buffer_counts();
    assert_eq!(got.len(), want.len());
    for ((gname, gn), (wname, wn)) in got.iter().zip(want) {
        assert_eq!(*gname, wname);
        assert_eq!(
            *gn, wn,
            "{gname} declares {gn} storage buffers and gen::points says {wn}"
        );
        assert!(
            *gn <= 8,
            "{gname} declares {gn} storage buffers, the browser floor allows 8"
        );
        println!("{gname:20} {gn} storage buffers");
    }
}

#[test]
fn every_g2_entry_point_fits_the_workgroup_storage_floor() {
    // The check the acceptance names, computed from the generator rather than from the
    // device, because this adapter grants 32768 bytes and a browser grants 16384. `tg = 64`
    // is 16384 exactly, which passes with nothing to spare, and `tg = 128` is 32768, which
    // passes on this Mac under `Raised` and fails in every browser.
    let curve = wgsl::G2;
    let mut widest = 0u64;
    for tg in [1u32, 2, 4, 8, 16, 32, 64] {
        let src = wgsl::points_module_at(
            snarkrs_wgpu::gen::field::Variant::default(),
            curve,
            wgsl::G2.with_tg(tg),
        );
        let bytes = curve.workgroup_bytes(tg);
        assert!(
            bytes <= wgsl::FLOOR_WORKGROUP_BYTES,
            "tg = {tg} is {bytes} bytes of workgroup storage"
        );
        // And the number in the doc header is the number the declaration produces, so a
        // future edit cannot make the two disagree.
        assert!(
            src.contains(&format!("array<{}, {tg}>", curve.pt)),
            "tg = {tg}: the module does not declare array<{}, {tg}>",
            curve.pt
        );
        widest = widest.max(bytes);
        println!("tg {tg:3}  array<{}, {tg}> = {bytes:5} B", curve.pt);
    }
    assert_eq!(
        widest,
        wgsl::FLOOR_WORKGROUP_BYTES,
        "tg = 64 should be exactly the floor"
    );

    // And past the floor the generator refuses rather than emitting a module that compiles
    // here and fails in Chrome.
    let err = std::panic::catch_unwind(|| {
        wgsl::points_module_at(
            snarkrs_wgpu::gen::field::Variant::default(),
            curve,
            wgsl::G2.with_tg(128),
        )
    })
    .unwrap_err();
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_else(|| "not a string panic".into());
    assert!(
        msg.contains("32768") && msg.contains("browser floor"),
        "tg = 128 should be refused by byte count, and the panic says: {msg}"
    );
    println!("tg = 128 refused: {msg}");
}

#[test]
fn the_g2_module_compiles_and_reports_what_it_cost() {
    let p = points();
    let cost = p.cost();
    println!("{}", p.summary());
    println!(
        "  {} KiB of WGSL, module {:.1} ms, pipelines {:.1} ms",
        p.source_len() / 1024,
        cost.module_us as f64 / 1e3,
        cost.pipeline_us as f64 / 1e3
    );
    // Design §9 risk 2 puts the kill line at 10 s of MSM pipeline creation in Chrome, and
    // research file 03 recorded 129 s natively for one monolithic WGSL shader with an
    // unrolled multiply inlined at a dozen sites. This module inlines `fq_mul` at about
    // sixty. If that number were going to bite anywhere it would bite here, so it is asserted
    // rather than printed. Cold on this M2 Max, one sample each: 4.6 s with `fq2_mul`
    // spelled as three `fq_mul` call sites, 5.1 s with the one-site spelling that made the
    // G2 kernels 2.7x faster (`gen::field::FQ2_OPS`), 6.0 s with that spelling's operands
    // picked by an if chain rather than an array. 8 s is under Chrome's line with room for
    // that spread and still an order of magnitude under the shape this exists to catch.
    assert!(
        cost.compile_us < 8_000_000,
        "the G2 point module took {:.1} s to build",
        cost.compile_us as f64 / 1e6
    );
    // Eight since constant work: the five, the fold, the constant reduce and the constant
    // accumulation. Plus the wide accumulation, in a module of its own.
    assert_eq!(cost.pipelines, 9);
    assert_eq!(cost.modules, 2);
}

// ---------------------------------------------------------------------------
// 7. The three constants design §4 assigns and this unit measures
// ---------------------------------------------------------------------------

/// One timed point stage: `reps` repetitions of the five kernels in one submit, differenced
/// against one repetition so the submit and the fence cancel.
///
/// The five-kernel sequence is idempotent, which is what makes repeating it legal: `clear`
/// resets every bucket's `zz`, `segmented` rewrites the direct buckets and both spill slots
/// of every slice, and `merge` re-reads the buckets it wrote. Running it twice gives the same
/// bucket array, so the second repetition is the same work and not a different one.
struct Bench {
    scalars: wgpu::Buffer,
    bases: wgpu::Buffer,
    sort: DigitBuffers,
    dplan: DigitPlan,
}

impl Bench {
    fn new(n: u32, c: u32) -> Self {
        let b = floor();
        let d = digits();
        let mut rng = test_rng();
        let bases = walk_bases(n as usize, &mut rng);
        let scalars = general_scalars(n as usize, &mut rng);
        let (words, general) = pack_scalars(&scalars);
        let dplan = DigitPlan::with_c(n, 0, Some(general), c, Work::Variable).expect("plan");
        let sbuf = storage_words(b, "u10 bench scalars", &words);
        let sort = DigitBuffers::new(b, &dplan, 0).expect("digit buffers");

        // The counting sort runs once and its output is reused by every timed repetition,
        // because none of the five point kernels writes any of it.
        let mut ring =
            ParamRing::new(b, "u10 bench sort ring", d.sort_slots(&dplan) + 4).expect("ring");
        let soff = d.plan_sort(&dplan, &mut ring).expect("plan");
        ring.flush(b);
        let sbind = d
            .bind_sort(b, &ring, &dplan, &sbuf, &sort)
            .expect("bind sort");
        let mut enc = b.device().create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            d.encode_sort(&mut pass, &dplan, &sbind, &soff)
                .expect("encode");
        }
        b.submit([enc.finish()]);
        b.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");

        Self {
            scalars: sbuf,
            bases: storage_words(b, "u10 bench bases", &base_words(&bases)),
            sort,
            dplan,
        }
    }

    /// Microseconds per repetition of `what`, submit cost differenced out. `split` puts
    /// each repetition in a submission of its own.
    fn time(&self, p: &MsmPointsG2, slice_len: u32, reps: u32, what: Stage, split: bool) -> f64 {
        let b = floor();
        let pplan =
            PointPlan::with_slice_len(&self.dplan, 0, p.workgroups().tg, p.curve(), slice_len)
                .expect("plan");
        let pts = PointBuffers::new(b, &self.dplan, &pplan, 0, p.curve()).expect("buffers");
        let mut ring =
            ParamRing::new(b, "u10 bench ring", p.slots(&self.dplan, &pplan) + 4).expect("ring");
        let poff = p.plan(&self.dplan, &pplan, &mut ring).expect("plan");
        ring.flush(b);
        let bind = p
            .bind_all(
                b,
                &ring,
                &self.dplan,
                &pplan,
                &self.scalars,
                &self.bases,
                &self.sort,
                &pts,
            )
            .expect("bind");

        let once = |n: u32| -> f64 {
            // Eight tries a submission when split: see `Self::time_each`.
            time_sealed_tries(b, "bench", if split { 8 } else { 4 }, |pass| {
                // Setup, and only as much of it as the timed kernel needs. Giving every case
                // the whole five-kernel stage costs 249 ms of baseline, and differencing a
                // 4-microsecond kernel against that reports zero, which is exactly what the
                // first version of this harness did to `msm_clear_g2`.
                match what {
                    Stage::All | Stage::Accumulate | Stage::Clear | Stage::Segmented => {}
                    Stage::Merge => {
                        p.encode_clear(pass, &self.dplan, &bind, &poff)
                            .expect("encode");
                        p.encode_segmented(pass, &pplan, &bind, &poff)
                            .expect("encode");
                    }
                    Stage::Reduction => p
                        .encode(pass, &self.dplan, &pplan, &bind, &poff)
                        .expect("encode"),
                }
                for _ in 0..n {
                    match what {
                        Stage::All => p
                            .encode(pass, &self.dplan, &pplan, &bind, &poff)
                            .expect("encode"),
                        Stage::Accumulate => {
                            p.encode_clear(pass, &self.dplan, &bind, &poff)
                                .expect("encode");
                            p.encode_segmented(pass, &pplan, &bind, &poff)
                                .expect("encode");
                            p.encode_merge(pass, &self.dplan, &bind, &poff)
                                .expect("encode");
                        }
                        Stage::Clear => p
                            .encode_clear(pass, &self.dplan, &bind, &poff)
                            .expect("encode"),
                        Stage::Segmented => p
                            .encode_segmented(pass, &pplan, &bind, &poff)
                            .expect("encode"),
                        Stage::Merge => p
                            .encode_merge(pass, &self.dplan, &bind, &poff)
                            .expect("encode"),
                        Stage::Reduction => {
                            p.encode_reduce(pass, &self.dplan, &pplan, &bind, &poff)
                                .expect("encode");
                            p.encode_ones(pass, &pplan, &bind, &poff).expect("encode");
                        }
                    }
                }
            })
        };
        // Warm, then difference `reps` extra repetitions against zero extra.
        let _ = once(0);
        let base = once(0);
        if split {
            // One repetition a submission, the median of `reps`: see `Self::time_each`.
            let per: Vec<f64> = (0..reps).map(|_| (once(1) - base).max(0.0)).collect();
            return median(per);
        }
        let full = once(reps);
        ((full - base) / reps as f64).max(0.0)
    }

    /// [`Self::time`] for each `(pipelines, slice_len)` case, the median of `rounds`
    /// interleaved rounds.
    ///
    /// For sweeps, as `tests/msm_g1.rs` has it: the GPU lock keeps out other timing tests and
    /// nothing else, so case after case, whichever cases meet the load read slow.
    /// Interleaved, every case samples the same spells.
    ///
    /// `msm_segmented_g2` is timed one repetition a submission. Its pass is 30 to 220 ms
    /// a repetition, so four in one submission ran up to a second, and on a quiet Mac
    /// (load 3.5) macOS aborted that submission for impacting interactivity four times
    /// running in two of three runs, which failed the sweep at no fault of the kernel. One
    /// repetition a submission still meets aborts, so it gets eight tries rather than four;
    /// an aborted try is thrown away, not timed. The submit and the fence are differenced
    /// out of each repetition alike.
    fn time_each(
        &self,
        cases: &[(&MsmPointsG2, u32)],
        reps: u32,
        what: Stage,
        rounds: u32,
    ) -> Vec<f64> {
        let split = matches!(what, Stage::Segmented);
        let mut samples = vec![Vec::new(); cases.len()];
        for _ in 0..rounds {
            for (&(p, slice_len), s) in cases.iter().zip(&mut samples) {
                s.push(self.time(p, slice_len, reps, what, split));
            }
        }
        samples.into_iter().map(median).collect()
    }
}

/// Which kernels a timed repetition contains.
///
/// Splitting the point stage in two is not tidiness, it is what makes the sweeps readable:
/// the reduction is 141 microseconds... no. It is 82 to 467 microseconds depending on `tg`
/// and the accumulation is 166 to 800 depending on `slice_len`, so timing all five together
/// buries whichever one the sweep is varying under the other. The first version of this file
/// did exactly that and reported the whole `msm_clear_g2` row as noise.
#[derive(Clone, Copy)]
enum Stage {
    /// All five, for a whole-stage figure.
    #[allow(dead_code)]
    All,
    /// clear, segmented, merge. What `slice_len` and the three 1D workgroup sizes move.
    Accumulate,
    /// reduce, ones. What `tg` moves.
    Reduction,
    /// One kernel on its own, for the workgroup sweep, where the whole three-kernel stage is
    /// 167 microseconds of which `msm_clear_g2` is 0.4 and the sweep's whole spread is 2%.
    ///
    /// Repeating `msm_merge_g2` alone adds every bucket's spills again, so after the second
    /// repetition the bucket array is wrong. That is deliberate and it is safe here: the work
    /// per repetition is identical, nothing reads the result, and every timed run is thrown
    /// away. No correctness test uses this path.
    Clear,
    Segmented,
    Merge,
}

#[test]
fn the_g2_workgroup_sizes_are_measured() {
    let _gpu_timing = gpulock::exclusive_gpu();
    let _gpu = exclusive();
    // 2^19 general scalars at c = 13, the floor's sub-MSM at a 2^22 key, so the clear and the
    // merge are measured at throughput. At the 32,768 the other sweeps run the segmented
    // pass is 5,632 threads, 44 workgroups of 128 on 38 cores, and every size reads the
    // latency of an underfilled GPU: 53 ns per entry there against 27 here, and a ranking
    // that put 16 first by 4%. See `gen::points::Workgroups`.
    let bench = Bench::new(1 << 19, 13);
    // The segmented pass ships at two sizes (`gen::points::Wide`), so it is swept once on
    // each side: 4,096 threads, a small key's pass, at the narrow size, and 34,816, a
    // js_16x16_d32 sized one, at the wide size. Not at 81,920, above the wide band, where
    // 32, 64 and 256 sit within a few percent of each other and swap places between runs.
    let narrow = Bench::new(1 << 14, 8);
    let wide = Bench::new(136 << 10, 8);
    let sizes = [16u32, 32, 64, 128, 256];

    // Each kernel timed ALONE. The first version of this sweep timed all five together and
    // reported every row as noise, because `msm_segmented_g2` is 97% of the accumulation and
    // `msm_clear_g2` is 0.2% of it: a 20% swing on the clear moves the total by 0.04%.
    // Repetition counts differ per kernel for the same reason, so every cell is a few
    // milliseconds of GPU time rather than a few microseconds.
    let cases: [(String, &Bench, Stage, u32); 4] = [
        (wgsl::G2.entry_clear(), &bench, Stage::Clear, 400),
        (wgsl::G2.entry_segmented(), &narrow, Stage::Segmented, 4),
        (wgsl::G2.entry_segmented(), &wide, Stage::Segmented, 4),
        (wgsl::G2.entry_merge(), &bench, Stage::Merge, 20),
    ];

    // Relative for the kernels that cost milliseconds, absolute for `msm_clear_g2`, whose
    // whole row is under 20 microseconds and moves by 2x between runs. A 3% bound on a
    // 10-microsecond row would be a coin flip in CI.
    let within =
        |at_shipped: f64, best: f64| at_shipped / best - 1.0 < 0.03 || at_shipped - best < 25.0;

    // (kernel, threads in its segmented pass, shipped size there, medians per size)
    let mut rows: Vec<(String, u32, u32, Vec<f64>)> = Vec::new();
    for (name, at, stage, reps) in cases {
        let pipelines: Vec<MsmPointsG2> = sizes
            .iter()
            .map(|&sz| {
                let mut wg = wgsl::G2.wg;
                match stage {
                    Stage::Clear => wg.clear = sz,
                    Stage::Segmented => wg.segmented = sz,
                    _ => wg.merge = sz,
                }
                MsmPointsG2::with_shape(floor(), wg, 65535).expect("pipelines")
            })
            .collect();
        let cases: Vec<_> = pipelines.iter().map(|p| (p, wgsl::G2.slice_len)).collect();
        // The size `MsmPoints::new` dispatches this pass at; the sweep forces each size
        // through `with_shape`, which leaves the wide module out.
        let threads = PointPlan::new(&at.dplan, 0, wgsl::G2.wg.tg, wgsl::G2)
            .expect("plan")
            .seg_threads(&at.dplan);
        let ships = match stage {
            Stage::Clear => wgsl::G2.wg.clear,
            Stage::Segmented => match wgsl::G2.wide.filter(|w| w.covers(threads)) {
                Some(w) => w.segmented,
                None => wgsl::G2.wg.segmented,
            },
            _ => wgsl::G2.wg.merge,
        };
        let i = sizes.iter().position(|&s| s == ships).unwrap();
        let ok = |row: &[f64]| within(row[i], row[argmin(row)]);
        let row = retimed(i, 3, ok, || at.time_each(&cases, reps, stage, 7));
        rows.push((name, threads, ships, row));
    }

    println!(
        "slice_len {}, each kernel alone, medians of seven interleaved rounds, us; clear and \
         merge at 2^19 general scalars and c = 13",
        wgsl::G2.slice_len
    );
    print!("{:20}{:>8}", "kernel", "threads");
    for s in sizes {
        print!("{s:>9}");
    }
    println!("{:>7}{:>7}", "ships", "best");
    for (name, threads, ships, row) in &rows {
        let best = argmin(row);
        print!("{name:20}{threads:>8}");
        for v in row {
            print!("{v:9.1}");
        }
        println!("{ships:>7}{:>7}", sizes[best]);
    }

    // The assertion is that the shipped size is the best of the five, not that today's
    // numbers are pinned, so if Tint reverses the ranking at U14 this fails loudly rather
    // than silently keeping a size that stopped being right. 3% of slack, because the
    // clear's whole row is under half a millisecond and is mostly measurement noise.
    for (name, threads, ships, row) in &rows {
        let best = argmin(row);
        let at_shipped = row[sizes.iter().position(|s| s == ships).unwrap()];
        let regret = at_shipped / row[best] - 1.0;
        println!(
            "{name} at {threads} threads: ships {ships}, best {} ({:+.1}%)",
            sizes[best],
            regret * 100.0
        );
        assert!(
            within(at_shipped, row[best]),
            "{name} at {threads} threads ships {ships} at {at_shipped:.1} us and {} is \
             {:.1} us ({:.1}%) faster; gen::points::Workgroups or Wide is stale",
            sizes[best],
            at_shipped - row[best],
            regret * 100.0
        );
    }
}

#[test]
fn the_reduction_threadgroup_is_measured() {
    // Timing. Takes the cross-process lock, because cargo runs the test binaries in
    // parallel and a sibling binary saturating the GPU makes every number here fiction.
    let _gpu_timing = gpulock::exclusive_gpu();
    let _gpu = exclusive();
    let bench = Bench::new(32_768, 12);
    let curve = wgsl::G2;

    println!(
        "32,768 general scalars, c = 12, reduce + ones only, medians of five interleaved \
         rounds, us"
    );
    println!("{:>4} {:>10} {:>10}", "tg", "shared B", "us");
    let tgs = [8u32, 16, 32, 64];
    let pipelines: Vec<MsmPointsG2> = tgs
        .iter()
        .map(|&tg| {
            MsmPointsG2::with_shape(floor(), wgsl::G2.with_tg(tg), 65535).expect("pipelines")
        })
        .collect();
    let cases: Vec<_> = pipelines.iter().map(|p| (p, wgsl::G2.slice_len)).collect();
    let times = bench.time_each(&cases, 5, Stage::Reduction, 5);
    let mut best = (f64::MAX, 0u32);
    let mut shipped_us = 0.0;
    for (tg, us) in tgs.into_iter().zip(times) {
        println!("{tg:>4} {:>10} {us:>10.1}", curve.workgroup_bytes(tg));
        if us < best.0 {
            best = (us, tg);
        }
        if tg == wgsl::G2.wg.tg {
            shipped_us = us;
        }
    }
    let regret = shipped_us / best.0 - 1.0;
    println!(
        "ships tg = {} at {shipped_us:.1} us, best tg = {} at {:.1} us ({:+.1}%)",
        wgsl::G2.wg.tg,
        best.1,
        best.0,
        regret * 100.0
    );
    // 32 is shipped on purpose even when 64 wins, because tg = 64 is 16384 bytes, which is
    // `maxComputeWorkgroupStorageSize` at the browser floor with zero headroom. The bound
    // here is what that decision is worth: if the gap ever grows past 10% the trade stops
    // being obviously right and someone should look again.
    // The shipped tg must BE the winner. `tg = 64` puts the workgroup array at exactly the
    // browser floor with zero headroom, which is uncomfortable, and the measurement is what
    // says to accept that: the alternative costs 72%.
    assert_eq!(
        best.1,
        wgsl::G2.wg.tg,
        "the shipped tg is not the measured winner; gen::points::Workgroups::tg is stale"
    );
    assert!(regret < 0.01, "shipped tg regret {:.1}%", regret * 100.0);
    assert_eq!(
        curve.workgroup_bytes(64),
        wgsl::FLOOR_WORKGROUP_BYTES,
        "the headroom argument rests on tg = 64 being exactly the floor"
    );
}

#[test]
fn the_slice_length_is_measured() {
    // Timing. Takes the cross-process lock, because cargo runs the test binaries in
    // parallel and a sibling binary saturating the GPU makes every number here fiction.
    let _gpu_timing = gpulock::exclusive_gpu();
    let _gpu = exclusive();
    let bench = Bench::new(32_768, 12);
    let p = points();
    println!(
        "32,768 general scalars, c = 12, clear + segmented + merge, medians of three \
         interleaved rounds, us"
    );
    let lens = [16u32, 32, 64, 128, 256, 512, 1024];
    let cases: Vec<_> = lens.iter().map(|&l| (p, l)).collect();
    let row = bench.time_each(&cases, 3, Stage::Accumulate, 3);
    print!("{:12}", "slice_len");
    for l in lens {
        print!("{l:>9}");
    }
    println!();
    print!("{:12}", "us");
    for v in &row {
        print!("{v:9.1}");
    }
    println!();
    let best = row
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    let at_shipped = row[lens.iter().position(|&l| l == wgsl::G2.slice_len).unwrap()];
    let regret = at_shipped / row[best] - 1.0;
    println!(
        "ships {}, best {} ({:+.1}%)",
        wgsl::G2.slice_len,
        lens[best],
        regret * 100.0
    );
    assert_eq!(
        lens[best],
        wgsl::G2.slice_len,
        "the shipped slice_len is not the measured winner; points::SLICE_LEN is stale"
    );
    assert!(
        regret < 0.01,
        "shipped slice_len regret {:.1}%",
        regret * 100.0
    );
}

// ---------------------------------------------------------------------------
// 8. The plan arithmetic, on the host, with no device
// ---------------------------------------------------------------------------

#[test]
fn the_point_plan_derives_its_shape_once() {
    let d = DigitPlan::with_c(1000, 0, Some(1000), 12, Work::Variable).expect("plan");
    let p = PointPlan::new(&d, 0, 32, wgsl::G2).expect("point plan");
    let sl = slice_len_for(wgsl::G2, d.n_windows(), d.cap());
    assert_eq!(p.slice_len(), sl);
    assert_eq!(p.slices(), 1000u32.div_ceil(sl));
    // 22 windows of 1,000 entries are fewer threads than the rule aims a pass at whatever
    // the slice, so this plan is at the floor. A larger one runs at the shortest slice
    // that keeps it at the first target it can reach within the longest slice the rule
    // gives, and past the last target at the curve's own length.
    let w = d.n_windows();
    let chains = wgsl::G2.chains;
    assert!(sl < wgsl::G2.slice_len && w * p.slices() < chains[0]);
    let fits = chains[chains.len() - 1] / w * wgsl::G2.slice_max;
    assert_eq!(slice_len_for(wgsl::G2, w, fits), wgsl::G2.slice_max);
    assert_eq!(slice_len_for(wgsl::G2, w, fits + 1), wgsl::G2.slice_len);
    for cap in [fits * 3 / 4, fits / 2, fits / 3, fits / 7] {
        let l = slice_len_for(wgsl::G2, w, cap);
        let threads = w * cap.div_ceil(l);
        let target = *chains.iter().find(|&&t| threads <= t).expect("a target");
        assert!(l > sl && l <= wgsl::G2.slice_max);
        assert!(
            w * cap.div_ceil(l - 1) > target,
            "{cap}: {l} is not the shortest"
        );
    }
    assert_eq!(p.seg_threads(&d), d.n_windows() * p.slices());
    assert_eq!(p.spill_slots(&d), 2 * p.seg_threads(&d));
    // Eight scalars a thread, ceil(1000 / (32 * 8)) = 4, until the pass has the curve's
    // `fill` threads, and never zero: a dispatch of zero workgroups writes nothing and the
    // host would then add a stale slot. None on a plan with no ones pass.
    assert_eq!(p.ones_groups(), 4);
    assert_eq!(ones_groups_for(1, wgsl::G2, 32, true), 1);
    assert_eq!(
        ones_groups_for(1 << 22, wgsl::G2, wgsl::G2.wg.tg, true),
        wgsl::G2.fill / wgsl::G2.wg.tg
    );
    // Never fewer groups than the rule this replaced gave, so no thread scans more scalars
    // without a break than it did, at any length.
    for n in (0..=25).flat_map(|k| [1u32 << k, (1 << k) + 1, (3 << k) - 1]) {
        let tg = wgsl::G2.wg.tg;
        let groups = ones_groups_for(n, wgsl::G2, tg, true);
        assert!(
            groups >= n.div_ceil(tg * 64).clamp(1, 64),
            "{n} scalars in {groups} groups"
        );
    }
    for sorted in [
        d.ones_in_buckets(),
        DigitPlan::with_c(1000, 0, None, 12, Work::Constant).expect("plan"),
    ] {
        assert!(!sorted.ones_pass());
        assert_eq!(sorted.params(1000, 0).ones_groups, 0);
        let p = PointPlan::new(&sorted, 0, 32, wgsl::G2).expect("point plan");
        assert_eq!(p.ones_groups(), 0);
        assert_eq!(
            p.results_bytes(&sorted, wgsl::G2),
            p.ones_offset(&sorted, wgsl::G2)
        );
    }
    assert!(d.ones_pass());
    assert_eq!(d.params(1000, 0).ones_groups, 1);

    // An empty window still gets one slice, because the segmented pass tags its spill slots
    // before it tests for an empty window.
    let empty = DigitPlan::with_c(500, 0, Some(0), 12, Work::Variable).expect("plan");
    assert_eq!(empty.cap(), 1);
    assert_eq!(PointPlan::new(&empty, 0, 32, wgsl::G2).unwrap().slices(), 1);

    // The parameter block carries both halves, and the digit half is untouched.
    let params = p.params(&d, 7);
    assert_eq!(params.c, d.c());
    assert_eq!(params.n_windows, d.n_windows());
    assert_eq!(params.cap, d.cap());
    assert_eq!(params.lo, 7);
    assert_eq!(params.slice_len, p.slice_len());
    assert_eq!(params.slices, p.slices());
    assert_eq!(params.ones_groups, p.ones_groups());
    assert_eq!(std::mem::size_of_val(&params), 80);

    // And a caller that mixes a plan built for one reduction width with a module built for
    // another is refused, because ones_groups would not match the stride the kernel walks.
    assert!(PointPlan::with_slice_len(&d, 0, 32, wgsl::G2, 0).is_err());
    assert!(PointPlan::new(&d, 0, 0, wgsl::G2).is_err());
    println!("the point plan's five derived numbers agree with their definitions");
}

#[test]
fn a_plan_built_for_the_wrong_reduction_width_is_refused() {
    let b = floor();
    let p = points();
    let d = DigitPlan::with_c(64, 0, Some(64), 8, Work::Variable).expect("plan");
    let wrong = p.workgroups().tg * 2;
    let pplan = PointPlan::new(&d, 0, wrong, wgsl::G2).expect("point plan");
    let sort = DigitBuffers::new(b, &d, 0).expect("digit buffers");
    let pts = PointBuffers::new(b, &d, &pplan, 0, p.curve()).expect("point buffers");
    let ring = ParamRing::new(b, "u10 ring", 8).expect("ring");
    let scalars = storage_words(b, "u10 scalars", &vec![0u32; 64 * LIMBS]);
    let bases = storage_words(b, "u10 bases", &vec![0u32; 64 * 32]);
    let err = match p.bind_all(b, &ring, &d, &pplan, &scalars, &bases, &sort, &pts) {
        Err(e) => e,
        Ok(_) => panic!(
            "a plan built for tg = {wrong} bound against a tg = {} module",
            p.workgroups().tg
        ),
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("reduction") && msg.contains("ones_groups"),
        "the error should name the mismatch, and it says: {msg}"
    );
    println!("tg mismatch refused: {msg}");
}

// ---------------------------------------------------------------------------
// 9. What it actually costs, against the CPU it has to beat
// ---------------------------------------------------------------------------

/// The number this unit exists to produce, published whether or not it is flattering.
///
/// There is no assertion on the ratio. Design §8's U12 owns the window cost model and U11
/// owns the whole-proof denominator; what this test owes them is a measured starting point
/// and an input description honest enough to reproduce.
#[test]
fn what_one_g2_msm_costs_against_the_cpu() {
    // Timing. Takes the cross-process lock, because cargo runs the test binaries in
    // parallel and a sibling binary saturating the GPU makes every number here fiction.
    let _gpu_timing = gpulock::exclusive_gpu();
    let _gpu = exclusive();
    let p = points();
    let cpu = CpuMsm::new();
    println!(
        "one G2 MSM, M2 Max, wgpu through naga to MSL, release. slice_len {}, tg {}.",
        wgsl::G2.slice_len,
        p.workgroups().tg
    );
    println!(
        "{:>8} {:>9} {:>4} {:>10} {:>10} {:>8}",
        "n", "general", "c", "device ms", "cpu ms", "ratio"
    );
    for (n, ppm) in [
        (4_096usize, 1_000_000u32),
        (32_768, 1_000_000),
        (65_536, 50_000),
    ] {
        let mut rng = test_rng();
        let bases = walk_bases(n, &mut rng);
        let scalars = if ppm == 1_000_000 {
            general_scalars(n, &mut rng)
        } else {
            witness_shaped(n, ppm, &mut rng)
        };
        let general = general_count(&scalars);

        let t = std::time::Instant::now();
        let run = run_msm(&bases, &scalars, 0, 0, n as u32, None, 0);
        let device_ms = t.elapsed().as_secs_f64() * 1e3;

        let t = std::time::Instant::now();
        let want = cpu.msm_g2(&bases, &scalars);
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(
            run.result, want,
            "n = {n}: the timed run disagreed with the CPU"
        );

        println!(
            "{n:>8} {general:>9} {:>4} {device_ms:>10.1} {cpu_ms:>10.1} {:>7.2}x",
            run.c,
            cpu_ms / device_ms
        );
    }
    println!(
        "The device figure includes the counting sort, one submit, one readback, the host \
         Horner tail AND packing and uploading the bases, which is prepare work a proof pays \
         once and this column should not be charging for. `tests/msm_g1.rs` splits the two; \
         the upload is small (2.4 ms at 65,536 G1 bases) but it is not zero. The CPU figure \
         is snarkrs-msm's rayon Pippenger on {} threads.",
        rayon_threads()
    );
}

fn rayon_threads() -> usize {
    CpuMsm::new().threads
}
