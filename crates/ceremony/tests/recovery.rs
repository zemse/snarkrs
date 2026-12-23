//! Ceremony MSM errors must reach the caller, never the legacy panic methods.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use snarkrs_ceremony::write::BinFileWriter;
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{
    contribute, phase1, prepare, setup, transcript, CeremonyError, CpuGroupFft, CpuKeyScale,
};
use snarkrs_field::Bn254;
use snarkrs_field::{Fr, G1Affine, G1Projective, G2Affine, G2Projective, PrimeField, Zero};
use snarkrs_msm::{AccelError, CpuMsm, MsmBackend};

struct FailMsm {
    op: &'static str,
    fail_at: usize,
    calls: AtomicUsize,
    largest_slot: AtomicUsize,
}

impl FailMsm {
    fn new(op: &'static str, fail_at: usize) -> Self {
        Self {
            op,
            fail_at,
            calls: AtomicUsize::new(0),
            largest_slot: AtomicUsize::new(0),
        }
    }

    fn check(&self, op: &'static str, n: usize) -> Result<(), AccelError> {
        if op == self.op {
            self.largest_slot.fetch_max(n, Ordering::Relaxed);
            if self.calls.fetch_add(1, Ordering::Relaxed) + 1 == self.fail_at {
                return Err(AccelError::device("fake", op, "injected device loss"));
            }
        }
        Ok(())
    }
}

impl MsmBackend for FailMsm {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn msm_g1(&self, _: &[G1Affine], _: &[Fr]) -> G1Projective {
        panic!("ceremony must not call legacy G1 MSM")
    }
    fn msm_g2(&self, _: &[G2Affine], _: &[Fr]) -> G2Projective {
        panic!("ceremony must not call legacy G2 MSM")
    }
    fn try_msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> Result<G1Projective, AccelError> {
        self.check("msm_g1", bases.len())?;
        CpuMsm::new().try_msm_g1(bases, scalars)
    }
    fn try_msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> Result<G2Projective, AccelError> {
        self.check("msm_g2", bases.len())?;
        CpuMsm::new().try_msm_g2(bases, scalars)
    }
}

/// A legacy-only implementation remains source compatible and supplies an independent sum.
struct ReferenceMsm;

impl MsmBackend for ReferenceMsm {
    fn name(&self) -> &'static str {
        "reference"
    }
    fn msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> G1Projective {
        assert_eq!(bases.len(), scalars.len());
        bases
            .iter()
            .zip(scalars)
            .fold(G1Projective::zero(), |sum, (b, s)| sum + *b * s)
    }
    fn msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> G2Projective {
        assert_eq!(bases.len(), scalars.len());
        bases
            .iter()
            .zip(scalars)
            .fold(G2Projective::zero(), |sum, (b, s)| sum + *b * s)
    }
}

struct Fixture {
    dir: PathBuf,
    r1cs: PathBuf,
    ptau: PathBuf,
}

impl Fixture {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "snarkrs-msm-recovery-{test}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let r1cs = dir.join("circuit.r1cs");
        let ptau = dir.join("prepared.ptau");
        write_r1cs(&r1cs);
        let raw = dir.join("new.ptau");
        let contributed = dir.join("contributed.ptau");
        phase1::ptau_new(9, &raw).unwrap();
        phase1::contribute_source_of::<Bn254>(
            &raw,
            &contributed,
            None,
            KeySource::Rng(transcript::rng_from_entropy_with(
                &[7; 64],
                "recovery phase1",
            )),
            &CpuKeyScale,
        )
        .unwrap();
        prepare::prepare_phase2_options_of::<Bn254>(
            &contributed,
            &ptau,
            &CpuGroupFft,
            &prepare::PrepareOptions::default(),
        )
        .unwrap();
        Self { dir, r1cs, ptau }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Repeating x * 1 = y, scaled by a factor of its own each time, gives G1 and G2 slots
/// above setup's 256-term crossover that no merge of equal coefficients or of units
/// brings under it.
fn write_r1cs(path: &Path) {
    let mut w = BinFileWriter::create(path, b"r1cs", 1, 3).unwrap();
    w.start_section(1).unwrap();
    w.write_u32(32).unwrap();
    for limb in Fr::MODULUS.as_ref() {
        w.write_u64(*limb).unwrap();
    }
    for value in [3, 1, 0, 1] {
        w.write_u32(value).unwrap();
    }
    w.write_u64(3).unwrap();
    w.write_u32(257).unwrap();
    w.end_section().unwrap();
    w.start_section(2).unwrap();
    for factor in 2..259u64 {
        for signal in [2, 0, 1] {
            w.write_u32(1).unwrap();
            w.write_u32(signal).unwrap();
            w.write_fr_plain::<Bn254>(&Fr::from(factor)).unwrap();
        }
    }
    w.end_section().unwrap();
    w.start_section(3).unwrap();
    for label in 0..3 {
        w.write_u64(label).unwrap();
    }
    w.end_section().unwrap();
    w.finish().unwrap();
}

fn assert_device(error: CeremonyError, op: &'static str) {
    assert!(matches!(error, CeremonyError::Accel(AccelError::Device {
        backend: "fake", op: actual, ..
    }) if actual == op));
}

#[test]
fn setup_propagates_g1_and_g2_errors_above_crossover() {
    let fixture = Fixture::new("setup-errors");
    for op in ["msm_g1", "msm_g2"] {
        let msm = FailMsm::new(op, 1);
        let error = setup::setup_options_of::<Bn254>(
            &fixture.r1cs,
            &fixture.ptau,
            &fixture.dir.join(format!("{op}.zkey")),
            &msm,
            &setup::SetupOptions::default(),
        )
        .unwrap_err();
        assert_device(error, op);
        assert!(msm.calls.load(Ordering::Relaxed) >= 1);
        assert!(msm.largest_slot.load(Ordering::Relaxed) >= 257);
    }
}

#[test]
fn cpu_setup_matches_reference_and_verifies() {
    let fixture = Fixture::new("reference");
    let cpu = fixture.dir.join("cpu.zkey");
    let reference = fixture.dir.join("reference.zkey");
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &cpu,
        &CpuMsm::new(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &reference,
        &ReferenceMsm,
        &setup::SetupOptions::default(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(&cpu).unwrap(),
        std::fs::read(&reference).unwrap()
    );
    let final_key = fixture.dir.join("final.zkey");
    contribute::contribute_source_of::<Bn254>(
        &cpu,
        &final_key,
        None,
        KeySource::Rng(transcript::rng_from_entropy_with(
            &[9; 64],
            "recovery phase2",
        )),
        &CpuKeyScale,
    )
    .unwrap();
    contribute::verify_options_of::<Bn254>(
        contribute::ZkeyVerifyFrom::Init(&cpu),
        &fixture.ptau,
        &final_key,
        &CpuMsm::new(),
        contribute::Check::Exact,
        &contribute::ZkeyVerifyOptions::default(),
    )
    .unwrap();
    contribute::verify_options_of::<Bn254>(
        contribute::ZkeyVerifyFrom::Init(&reference),
        &fixture.ptau,
        &final_key,
        &ReferenceMsm,
        contribute::Check::Exact,
        &contribute::ZkeyVerifyOptions::default(),
    )
    .unwrap();
}

#[test]
fn zkey_verification_propagates_each_of_four_msm_errors() {
    let fixture = Fixture::new("verify-errors");
    let init = fixture.dir.join("init.zkey");
    let final_key = fixture.dir.join("final.zkey");
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &init,
        &CpuMsm::new(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    contribute::contribute_source_of::<Bn254>(
        &init,
        &final_key,
        None,
        KeySource::Rng(transcript::rng_from_entropy_with(
            &[9; 64],
            "recovery phase2",
        )),
        &CpuKeyScale,
    )
    .unwrap();
    for fail_at in 1..=4 {
        let msm = FailMsm::new("msm_g1", fail_at);
        let error = contribute::verify_options_of::<Bn254>(
            contribute::ZkeyVerifyFrom::Init(&init),
            &fixture.ptau,
            &final_key,
            &msm,
            contribute::Check::Exact,
            &contribute::ZkeyVerifyOptions::default(),
        )
        .unwrap_err();
        assert_device(error, "msm_g1");
        assert_eq!(msm.calls.load(Ordering::Relaxed), fail_at);
    }
    let msm = FailMsm::new("msm_g1", usize::MAX);
    contribute::verify_options_of::<Bn254>(
        contribute::ZkeyVerifyFrom::Init(&init),
        &fixture.ptau,
        &final_key,
        &msm,
        contribute::Check::Exact,
        &contribute::ZkeyVerifyOptions::default(),
    )
    .unwrap();
    assert_eq!(msm.calls.load(Ordering::Relaxed), 4);
}

fn entries(dir: &Path) -> Vec<std::ffi::OsString> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    entries.sort();
    entries
}

fn fake_device(error: &CeremonyError) -> bool {
    matches!(
        error,
        CeremonyError::Accel(AccelError::Device {
            backend: "fake",
            ..
        })
    )
}

fn assert_preserved(out: &Path, operation: impl FnMut(&Path) -> Result<(), CeremonyError>) {
    assert_preserved_on(out, fake_device, operation)
}

/// `operation` fails after writing part of its output, with an error `expected` accepts,
/// and neither an absent nor an existing `out` changes, nor does any stage remain.
fn assert_preserved_on(
    out: &Path,
    expected: fn(&CeremonyError) -> bool,
    mut operation: impl FnMut(&Path) -> Result<(), CeremonyError>,
) {
    for existing in [false, true] {
        if existing {
            std::fs::write(out, b"existing destination").unwrap();
        }
        let before = entries(out.parent().unwrap());
        let error = operation(out).unwrap_err();
        assert!(expected(&error), "unexpected error: {error}");
        if existing {
            assert_eq!(std::fs::read(out).unwrap(), b"existing destination");
        } else {
            assert!(!out.exists());
        }
        assert_eq!(entries(out.parent().unwrap()), before, "orphan stage");
    }
}

#[test]
fn setup_late_errors_preserve_absent_and_existing_destinations() {
    let fixture = Fixture::new("publication-setup");
    for (op, fail_at) in [("msm_g1", 2), ("msm_g2", 1)] {
        assert_preserved(&fixture.dir.join(op), |out| {
            let msm = FailMsm::new(op, fail_at);
            let result = setup::setup_options_of::<Bn254>(
                &fixture.r1cs,
                &fixture.ptau,
                out,
                &msm,
                &setup::SetupOptions::default(),
            )
            .map(|_| ());
            assert!(msm.calls.load(Ordering::Relaxed) >= fail_at);
            result
        });
    }
}

/// A device whose ladders of one group are lost on every call, the other group's left to
/// the pool.
struct FailLadders {
    op: &'static str,
    calls: AtomicUsize,
}

impl FailLadders {
    fn piece(&self, op: &'static str) -> usize {
        if op == self.op {
            LADDER_PIECE
        } else {
            0
        }
    }

    fn lost<T>(&self, op: &'static str) -> Result<T, AccelError> {
        assert_eq!(op, self.op);
        self.calls.fetch_add(1, Ordering::Relaxed);
        Err(AccelError::device("fake", op, "injected device loss"))
    }
}

impl MsmBackend for FailLadders {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn msm_g1(&self, bases: &[G1Affine], scalars: &[Fr]) -> G1Projective {
        CpuMsm::new().msm_g1(bases, scalars)
    }
    fn msm_g2(&self, bases: &[G2Affine], scalars: &[Fr]) -> G2Projective {
        CpuMsm::new().msm_g2(bases, scalars)
    }
    fn products(&self) -> Option<&dyn snarkrs_msm::Products> {
        Some(self)
    }
}

impl snarkrs_msm::Products for FailLadders {
    fn piece_g1(&self) -> usize {
        self.piece("products_g1")
    }
    fn piece_g2(&self) -> usize {
        self.piece("products_g2")
    }
    fn nanos_g1(&self) -> usize {
        1
    }
    fn nanos_g2(&self) -> usize {
        1
    }
    fn products_g1(
        &self,
        _: &[snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq>],
        _: &[Fr],
    ) -> Result<Vec<snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq>>, AccelError> {
        self.lost("products_g1")
    }
    fn products_g2(
        &self,
        _: &[snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq2>],
        _: &[Fr],
    ) -> Result<Vec<snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq2>>, AccelError> {
        self.lost("products_g2")
    }
}

/// Products a call of [`FailLadders`] asks for.
const LADDER_PIECE: usize = 2048;

/// 400 constraints whose A and B are 200 terms each over 1,000 private signals, no two
/// coefficients equal: 80 ladders a slot in A and B and twice that in C, under setup's
/// crossover, and 80,000 a section and more, so a device's takers have pieces to take.
fn write_ladder_r1cs(path: &Path) {
    let (constraints, terms, signals) = (400u32, 200u32, 1000u32);
    let mut w = BinFileWriter::create(path, b"r1cs", 1, 3).unwrap();
    w.start_section(1).unwrap();
    w.write_u32(32).unwrap();
    for limb in Fr::MODULUS.as_ref() {
        w.write_u64(*limb).unwrap();
    }
    for value in [signals + 2, 1, 0, signals] {
        w.write_u32(value).unwrap();
    }
    w.write_u64(u64::from(signals) + 2).unwrap();
    w.write_u32(constraints).unwrap();
    w.end_section().unwrap();
    w.start_section(2).unwrap();
    for c in 0..constraints {
        for side in 0..2 {
            w.write_u32(terms).unwrap();
            for t in 0..terms {
                let at = c * terms + t;
                w.write_u32(2 + at % signals).unwrap();
                let factor = 2 + at + side * constraints * terms;
                w.write_fr_plain::<Bn254>(&Fr::from(u64::from(factor)))
                    .unwrap();
            }
        }
        w.write_u32(1).unwrap();
        w.write_u32(1).unwrap();
        w.write_fr_plain::<Bn254>(&Fr::from(1u64)).unwrap();
    }
    w.end_section().unwrap();
    w.start_section(3).unwrap();
    for label in 0..u64::from(signals) + 2 {
        w.write_u64(label).unwrap();
    }
    w.end_section().unwrap();
    w.finish().unwrap();
}

/// A device's ladders beside the pool's: a call the device loses fails the setup with its
/// error, in C for G1 and in B2, the last section, for G2. On a pool of one thread, which
/// leaves the takers most of a section.
#[test]
fn setup_ladder_errors_preserve_absent_and_existing_destinations() {
    let fixture = Fixture::new("publication-ladders");
    let r1cs = fixture.dir.join("ladders.r1cs");
    write_ladder_r1cs(&r1cs);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for op in ["products_g1", "products_g2"] {
            assert_preserved(&fixture.dir.join(op), |out| {
                let device = FailLadders {
                    op,
                    calls: AtomicUsize::new(0),
                };
                let result = setup::setup_options_of::<Bn254>(
                    &r1cs,
                    &fixture.ptau,
                    out,
                    &device,
                    &setup::SetupOptions::default(),
                )
                .map(|_| ());
                assert!(device.calls.load(Ordering::Relaxed) >= 1);
                assert!(
                    matches!(&result, Err(CeremonyError::Accel(AccelError::Device {
                    op: actual, ..
                })) if *actual == op)
                );
                result
            });
        }
        // The circuit is one the pool alone sets up.
        setup::setup_options_of::<Bn254>(
            &r1cs,
            &fixture.ptau,
            &fixture.dir.join("cpu"),
            &CpuMsm::new(),
            &setup::SetupOptions::default(),
        )
        .unwrap();
    });
}

struct LateScale(AtomicUsize);

impl LateScale {
    fn check(&self) -> Result<(), AccelError> {
        if self.0.fetch_add(1, Ordering::Relaxed) == 1 {
            return Err(AccelError::device(
                "fake",
                "apply_key",
                "second section failed",
            ));
        }
        Ok(())
    }
}

impl snarkrs_msm::KeyScale for LateScale {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn apply_key_g1(&self, points: &mut [G1Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        self.check()?;
        snarkrs_msm::KeyScale::apply_key_g1(&CpuKeyScale, points, first, inc)
    }
    fn apply_key_g2(&self, points: &mut [G2Affine], first: Fr, inc: Fr) -> Result<(), AccelError> {
        self.check()?;
        snarkrs_msm::KeyScale::apply_key_g2(&CpuKeyScale, points, first, inc)
    }
}

struct LateFft(AtomicUsize);

impl snarkrs_msm::GroupFft for LateFft {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn ifft_g1(
        &self,
        a: &mut [snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq>],
    ) -> Result<(), AccelError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        snarkrs_msm::GroupFft::ifft_g1(&CpuGroupFft, a)
    }
    fn ifft_g2(
        &self,
        _: &mut [snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq2>],
    ) -> Result<(), AccelError> {
        assert!(self.0.load(Ordering::Relaxed) > 0);
        Err(AccelError::device(
            "fake",
            "ifft_g2",
            "second section failed",
        ))
    }
}

#[test]
fn prepare_late_error_preserves_absent_and_existing_destinations() {
    let fixture = Fixture::new("publication-prepare");
    assert_preserved(&fixture.dir.join("output.ptau"), |out| {
        prepare::prepare_phase2_options_of::<Bn254>(
            &fixture.dir.join("contributed.ptau"),
            out,
            &LateFft(AtomicUsize::new(0)),
            &prepare::PrepareOptions::default(),
        )
    });
}

fn scale_operation(
    kind: usize,
    input: &Path,
    output: &Path,
    scale: &dyn snarkrs_msm::KeyScale,
) -> Result<(), CeremonyError> {
    let rng = transcript::rng_from_entropy_with(&[11; 64], "publication");
    let beacon = [1; 32];
    match kind {
        0 => phase1::contribute_source_of::<Bn254>(input, output, None, KeySource::Rng(rng), scale)
            .map(|_| ()),
        1 => phase1::contribute_source_of::<Bn254>(
            input,
            output,
            None,
            KeySource::Beacon {
                hash: &beacon,
                exp: 10,
            },
            scale,
        )
        .map(|_| ()),
        2 => contribute::contribute_source_of::<Bn254>(
            input,
            output,
            None,
            KeySource::Rng(rng),
            scale,
        )
        .map(|_| ()),
        3 => contribute::contribute_source_of::<Bn254>(
            input,
            output,
            None,
            KeySource::Beacon {
                hash: &beacon,
                exp: 10,
            },
            scale,
        )
        .map(|_| ()),
        4 => snarkrs_ceremony::challenge::challenge_contribute_source_of::<Bn254>(
            input,
            output,
            KeySource::Rng(rng),
            scale,
        )
        .map(|_| ()),
        5 => snarkrs_ceremony::bellman::bellman_contribute_source_of::<Bn254>(
            input,
            output,
            KeySource::Rng(rng),
            scale,
        )
        .map(|_| ()),
        _ => unreachable!(),
    }
}

/// Whether [`scale_operation`]`(kind, ..)` is a contribution, whose scalars are private:
/// those run on the CPU's constant-time ladders and never reach the engine they are given.
fn private_scalars(kind: usize) -> bool {
    matches!(kind, 0 | 2 | 4 | 5)
}

fn scale_inputs(fixture: &Fixture) -> [PathBuf; 6] {
    let raw = fixture.dir.join("contributed.ptau");
    let init = fixture.dir.join("init.zkey");
    let challenge = fixture.dir.join("challenge");
    let bellman = fixture.dir.join("bellman");
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &init,
        &CpuMsm::new(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    snarkrs_ceremony::challenge::export_challenge(&raw, &challenge).unwrap();
    snarkrs_ceremony::bellman::export_bellman(&init, &bellman).unwrap();
    [raw.clone(), raw, init.clone(), init, challenge, bellman]
}

#[test]
fn late_scale_errors_preserve_all_six_public_operations() {
    let fixture = Fixture::new("publication-scale");
    for (kind, input) in scale_inputs(&fixture).iter().enumerate() {
        if private_scalars(kind) {
            // The engine is never called, so it cannot fail the command, and the bytes
            // are the CPU's.
            let (ours, cpu) = (
                fixture.dir.join(format!("private-{kind}")),
                fixture.dir.join(format!("private-cpu-{kind}")),
            );
            let scale = LateScale(AtomicUsize::new(0));
            scale_operation(kind, input, &ours, &scale).unwrap();
            assert_eq!(scale.0.load(Ordering::Relaxed), 0, "kind {kind}");
            scale_operation(kind, input, &cpu, &CpuKeyScale).unwrap();
            assert_eq!(std::fs::read(&ours).unwrap(), std::fs::read(&cpu).unwrap());
            std::fs::remove_file(ours).unwrap();
            std::fs::remove_file(cpu).unwrap();
            continue;
        }
        assert_preserved(&fixture.dir.join(format!("output-{kind}")), |out| {
            let scale = LateScale(AtomicUsize::new(0));
            let result = scale_operation(kind, input, out, &scale);
            assert_eq!(scale.0.load(Ordering::Relaxed), 2);
            result
        });
        let alias = fixture.dir.join(format!("failed-alias-{kind}"));
        std::fs::copy(input, &alias).unwrap();
        let original = std::fs::read(&alias).unwrap();
        let before = entries(&fixture.dir);
        let error =
            scale_operation(kind, &alias, &alias, &LateScale(AtomicUsize::new(0))).unwrap_err();
        assert!(matches!(error, CeremonyError::Accel(_)));
        assert_eq!(std::fs::read(&alias).unwrap(), original);
        assert_eq!(entries(&fixture.dir), before);
    }
}

#[test]
fn successful_in_place_operations_match_separate_outputs() {
    let fixture = Fixture::new("publication-alias");
    for (kind, input) in scale_inputs(&fixture).iter().enumerate() {
        let expected = fixture.dir.join(format!("expected-{kind}"));
        let alias = fixture.dir.join(format!("alias-{kind}"));
        std::fs::copy(input, &alias).unwrap();
        scale_operation(kind, input, &expected, &CpuKeyScale).unwrap();
        let before = entries(&fixture.dir);
        scale_operation(kind, &alias, &alias, &CpuKeyScale).unwrap();
        assert_eq!(
            std::fs::read(&alias).unwrap(),
            std::fs::read(&expected).unwrap()
        );
        assert_eq!(entries(&fixture.dir), before);
    }
    let alias = fixture.dir.join("prepare-alias");
    std::fs::copy(fixture.dir.join("contributed.ptau"), &alias).unwrap();
    prepare::prepare_phase2_options_of::<Bn254>(
        &alias,
        &alias,
        &CpuGroupFft,
        &prepare::PrepareOptions::default(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(&alias).unwrap(),
        std::fs::read(&fixture.ptau).unwrap()
    );
    let expected = fixture.dir.join("setup-expected");
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &expected,
        &CpuMsm::new(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    for source in [&fixture.r1cs, &fixture.ptau] {
        let alias = fixture.dir.join("setup-alias");
        std::fs::copy(source, &alias).unwrap();
        let (r1cs, ptau) = if source == &fixture.r1cs {
            (&alias, &fixture.ptau)
        } else {
            (&fixture.r1cs, &alias)
        };
        setup::setup_options_of::<Bn254>(
            r1cs,
            ptau,
            &alias,
            &CpuMsm::new(),
            &setup::SetupOptions::default(),
        )
        .unwrap();
        assert_eq!(
            std::fs::read(&alias).unwrap(),
            std::fs::read(&expected).unwrap()
        );
    }
}

/// The ways an output can name its input without being the same string: through `..`,
/// a symlink as the output, and a symlink as the input. Returns `(input, output, file)`,
/// where `file` is the regular file both resolve to, holding a copy of `source`.
#[cfg(unix)]
fn indirect_aliases(dir: &Path, tag: &str, source: &Path) -> [(PathBuf, PathBuf, PathBuf); 3] {
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let make = |name: String| {
        let file = dir.join(&name);
        std::fs::copy(source, &file).unwrap();
        file
    };
    let link = |name: String, target: &Path| {
        let link = dir.join(name);
        std::os::unix::fs::symlink(target.file_name().unwrap(), &link).unwrap();
        link
    };
    let dotdot = make(format!("dotdot-{tag}"));
    let via = dir.join("sub").join("..").join(dotdot.file_name().unwrap());
    let out_target = make(format!("out-target-{tag}"));
    let out_link = link(format!("out-link-{tag}"), &out_target);
    let in_target = make(format!("in-target-{tag}"));
    let in_link = link(format!("in-link-{tag}"), &in_target);
    [
        (dotdot.clone(), via, dotdot),
        (out_target.clone(), out_link, out_target),
        (in_link, in_target.clone(), in_target),
    ]
}

#[cfg(unix)]
fn assert_links_kept(dir: &Path) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        if name.contains("-link-") {
            assert!(entry.file_type().unwrap().is_symlink(), "{name} replaced");
        }
    }
}

#[cfg(unix)]
#[test]
fn indirect_in_place_operations_match_separate_outputs_or_preserve_input() {
    let fixture = Fixture::new("publication-indirect");
    for (kind, input) in scale_inputs(&fixture).iter().enumerate() {
        let expected = fixture.dir.join(format!("expected-{kind}"));
        scale_operation(kind, input, &expected, &CpuKeyScale).unwrap();
        let expected = std::fs::read(&expected).unwrap();
        let original = std::fs::read(input).unwrap();
        for (i, (from, to, file)) in indirect_aliases(&fixture.dir, &format!("{kind}"), input)
            .into_iter()
            .enumerate()
        {
            let before = entries(&fixture.dir);
            if !private_scalars(kind) {
                let error =
                    scale_operation(kind, &from, &to, &LateScale(AtomicUsize::new(0))).unwrap_err();
                assert!(fake_device(&error), "kind {kind} alias {i}: {error}");
                assert_eq!(
                    std::fs::read(&file).unwrap(),
                    original,
                    "kind {kind} alias {i}"
                );
                assert_eq!(entries(&fixture.dir), before, "kind {kind} alias {i}");
            }

            scale_operation(kind, &from, &to, &CpuKeyScale).unwrap();
            assert_eq!(
                std::fs::read(&file).unwrap(),
                expected,
                "kind {kind} alias {i}"
            );
            assert_eq!(entries(&fixture.dir), before, "kind {kind} alias {i}");
        }
        assert_links_kept(&fixture.dir);
    }
    let contributed = fixture.dir.join("contributed.ptau");
    let expected = std::fs::read(&fixture.ptau).unwrap();
    let original = std::fs::read(&contributed).unwrap();
    for (i, (from, to, file)) in indirect_aliases(&fixture.dir, "prepare", &contributed)
        .into_iter()
        .enumerate()
    {
        let before = entries(&fixture.dir);
        let error = prepare::prepare_phase2_options_of::<Bn254>(
            &from,
            &to,
            &LateFft(AtomicUsize::new(0)),
            &prepare::PrepareOptions::default(),
        )
        .unwrap_err();
        assert!(fake_device(&error), "prepare alias {i}: {error}");
        assert_eq!(std::fs::read(&file).unwrap(), original, "prepare alias {i}");
        prepare::prepare_phase2_options_of::<Bn254>(
            &from,
            &to,
            &CpuGroupFft,
            &prepare::PrepareOptions::default(),
        )
        .unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), expected, "prepare alias {i}");
        assert_eq!(entries(&fixture.dir), before, "prepare alias {i}");
    }
    assert_links_kept(&fixture.dir);
}

/// Overwrite `len` bytes at `at` with a big-endian field element above the modulus. The
/// first byte keeps both flag bits clear, so no decoder reads it as infinity.
fn corrupt_be(path: &Path, at: usize, len: usize) {
    let mut bytes = std::fs::read(path).unwrap();
    bytes[at] = 0x3f;
    bytes[at + 1..at + len].fill(0xff);
    std::fs::write(path, bytes).unwrap();
}

fn malformed_point(error: &CeremonyError) -> bool {
    !matches!(error, CeremonyError::Io(_) | CeremonyError::Accel(_))
}

struct FailFft;

impl snarkrs_msm::GroupFft for FailFft {
    fn name(&self) -> &'static str {
        "fake"
    }
    fn ifft_g1(
        &self,
        _: &mut [snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq>],
    ) -> Result<(), AccelError> {
        Err(AccelError::device(
            "fake",
            "ifft_g1",
            "lagrange block failed",
        ))
    }
    fn ifft_g2(
        &self,
        _: &mut [snarkrs_msm::xyzz::Xyzz<snarkrs_field::raw::RawFq2>],
    ) -> Result<(), AccelError> {
        unreachable!("convert transforms only G1")
    }
}

#[test]
fn convert_late_error_preserves_absent_and_existing_destinations() {
    let fixture = Fixture::new("publication-convert");
    let ptau = snarkrs_ceremony::ptau::Ptau::<Bn254>::open(&fixture.ptau).unwrap();
    assert_preserved(&fixture.dir.join("converted.ptau"), |out| {
        snarkrs_ceremony::ptau_export::ptau_convert(&ptau, out, &FailFft, &mut Vec::new())
    });
}

/// The challenge, response and bellman paths fail on a point decoded after earlier
/// sections are already in the stage.
#[test]
fn import_and_export_point_errors_preserve_destinations() {
    let fixture = Fixture::new("publication-points");
    let contributed = fixture.dir.join("contributed.ptau");
    // 2^9 powers: tauG1 holds 1023 points, so tauG2 starts after 64 + 1023 * 32 bytes of
    // response and after 80 + 1023 * 64 + 12 bytes of ptau.
    let n_tau_g1 = 1023;

    let challenge = fixture.dir.join("challenge");
    let response = fixture.dir.join("response");
    snarkrs_ceremony::challenge::export_challenge(&contributed, &challenge).unwrap();
    snarkrs_ceremony::challenge::challenge_contribute_source_of::<Bn254>(
        &challenge,
        &response,
        KeySource::Rng(transcript::rng_from_entropy_with(
            &[13; 64],
            "publication response",
        )),
        &CpuKeyScale,
    )
    .unwrap();
    corrupt_be(&response, 64 + n_tau_g1 * 32, 64);
    assert_preserved_on(&fixture.dir.join("imported.ptau"), malformed_point, |out| {
        snarkrs_ceremony::challenge::import_response(&contributed, &response, out, None, true)
            .map(|_| ())
    });

    let tampered = fixture.dir.join("tampered.ptau");
    std::fs::copy(&contributed, &tampered).unwrap();
    let tau_g2 = 80 + n_tau_g1 * 64 + 12;
    let mut bytes = std::fs::read(&tampered).unwrap();
    assert_eq!(bytes[tau_g2 - 12..tau_g2 - 8], 3u32.to_le_bytes());
    bytes[tau_g2..tau_g2 + 128].fill(0xff);
    std::fs::write(&tampered, bytes).unwrap();
    assert_preserved_on(&fixture.dir.join("exported"), malformed_point, |out| {
        snarkrs_ceremony::challenge::export_challenge(&tampered, out).map(|_| ())
    });

    let init = fixture.dir.join("init.zkey");
    let mpcparams = fixture.dir.join("mpcparams");
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &init,
        &CpuMsm::new(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    snarkrs_ceremony::bellman::export_bellman(&init, &mpcparams).unwrap();
    // Six header points, the two-point IC array, then the H count and its first point.
    let h_count = 2 * 64 + 2 * 128 + 64 + 128 + 4 + 2 * 64;
    let bytes = std::fs::read(&mpcparams).unwrap();
    assert_eq!(bytes[h_count..h_count + 4], 511u32.to_be_bytes());
    corrupt_be(&mpcparams, h_count + 4, 64);
    assert_preserved_on(&fixture.dir.join("imported.zkey"), malformed_point, |out| {
        snarkrs_ceremony::bellman::import_bellman(&init, &mpcparams, out, None).map(|_| ())
    });
}

/// Every writer that has no late failure to inject still publishes through a stage: it
/// replaces what was there and leaves nothing else behind.
#[test]
fn unaccelerated_writers_replace_destinations_without_leftovers() {
    let fixture = Fixture::new("publication-plain");
    let out = fixture.dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let init = fixture.dir.join("init.zkey");
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &init,
        &CpuMsm::new(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    let ptau = snarkrs_ceremony::ptau::Ptau::<Bn254>::open(&fixture.ptau).unwrap();
    let template = out.join("truncated_").to_str().unwrap().to_owned();
    let mut names: Vec<String> = [
        "new.ptau",
        "challenge",
        "bellman",
        "verifier.sol",
        "vkey.json",
    ]
    .map(String::from)
    .into();
    names.extend((1..9).map(|p| format!("truncated_{p:02}.ptau")));
    names.push("converted.ptau".into());
    for name in &names {
        std::fs::write(out.join(name), b"existing destination").unwrap();
    }
    phase1::ptau_new(9, &out.join("new.ptau")).unwrap();
    snarkrs_ceremony::challenge::export_challenge(&fixture.ptau, &out.join("challenge")).unwrap();
    snarkrs_ceremony::bellman::export_bellman(&init, &out.join("bellman")).unwrap();
    // `init` has no phase-2 contribution, which the default exports refuse; this test is
    // about the staged writer, not that check.
    snarkrs_ceremony::solidity::export_solidity_verifier_with(
        &init,
        &out.join("verifier.sol"),
        snarkrs_formats::Blinding::AllowForBenchmarks,
    )
    .unwrap();
    snarkrs_ceremony::vkey::export_verification_key_allowing_unblinded(
        &init,
        &out.join("vkey.json"),
    )
    .unwrap();
    snarkrs_ceremony::ptau_export::ptau_truncate(&ptau, &template, &mut Vec::new()).unwrap();
    snarkrs_ceremony::ptau_export::ptau_convert(
        &ptau,
        &out.join("converted.ptau"),
        &CpuGroupFft,
        &mut Vec::new(),
    )
    .unwrap();
    names.sort();
    let names: Vec<std::ffi::OsString> = names.into_iter().map(Into::into).collect();
    assert_eq!(entries(&out), names, "orphan stage");
    for name in &names {
        assert_ne!(
            std::fs::read(out.join(name)).unwrap(),
            b"existing destination",
            "{name:?} was not replaced"
        );
    }
}

/// A log that fails on one line, which `ptau truncate` writes before each power.
struct FailingLog(&'static str);

impl snarkrs_ceremony::snarkjs_log::SnarkjsLog for FailingLog {
    fn log(&mut self, _: snarkrs_ceremony::snarkjs_log::Level, msg: &str) -> std::io::Result<()> {
        match msg == self.0 {
            true => Err(std::io::Error::other("injected log failure")),
            false => Ok(()),
        }
    }
}

/// A failure at power 3 publishes none of powers 1 and 2, absent or existing.
#[test]
fn truncate_late_error_publishes_no_power() {
    let fixture = Fixture::new("truncate-all-or-nothing");
    let out = fixture.dir.join("truncate");
    std::fs::create_dir_all(&out).unwrap();
    let ptau = snarkrs_ceremony::ptau::Ptau::<Bn254>::open(&fixture.ptau).unwrap();
    let template = out.join("t_").to_str().unwrap().to_owned();
    let names: Vec<PathBuf> = (1..9).map(|p| out.join(format!("t_{p:02}.ptau"))).collect();
    for existing in [false, true] {
        if existing {
            for name in &names {
                std::fs::write(name, b"existing destination").unwrap();
            }
        }
        let before = entries(&out);
        let error = snarkrs_ceremony::ptau_export::ptau_truncate(
            &ptau,
            &template,
            &mut FailingLog("Writing Power: 03"),
        )
        .unwrap_err();
        assert!(
            matches!(error, CeremonyError::Io(_)),
            "unexpected error: {error}"
        );
        for name in &names {
            match existing {
                true => assert_eq!(std::fs::read(name).unwrap(), b"existing destination"),
                false => assert!(!name.exists(), "{} was published", name.display()),
            }
        }
        assert_eq!(entries(&out), before, "orphan stage");
    }
    let written =
        snarkrs_ceremony::ptau_export::ptau_truncate(&ptau, &template, &mut Vec::new()).unwrap();
    assert_eq!(written, names);
    for name in &names {
        assert_ne!(std::fs::read(name).unwrap(), b"existing destination");
    }
}

/// A chosen power is the same file the full run writes for it, a power outside
/// `1 .. power` or an unprepared source is refused, and neither refusal writes anything.
#[test]
fn truncate_to_chosen_powers_writes_the_full_runs_files() {
    use snarkrs_ceremony::ptau_export::{ptau_truncate, ptau_truncate_powers};
    let fixture = Fixture::new("truncate-powers");
    let (all, some) = (fixture.dir.join("all"), fixture.dir.join("some"));
    std::fs::create_dir_all(&all).unwrap();
    std::fs::create_dir_all(&some).unwrap();
    let ptau = snarkrs_ceremony::ptau::Ptau::<Bn254>::open(&fixture.ptau).unwrap();
    let template = |dir: &Path| dir.join("t_").to_str().unwrap().to_owned();
    ptau_truncate(&ptau, &template(&all), &mut Vec::new()).unwrap();
    let written =
        ptau_truncate_powers(&ptau, &template(&some), &[5, 2, 5], &mut Vec::new()).unwrap();
    assert_eq!(written, [some.join("t_02.ptau"), some.join("t_05.ptau")]);
    assert_eq!(entries(&some).len(), 2);
    for name in ["t_02.ptau", "t_05.ptau"] {
        assert_eq!(
            std::fs::read(some.join(name)).unwrap(),
            std::fs::read(all.join(name)).unwrap(),
            "{name}"
        );
    }
    let fresh = fixture.dir.join("fresh");
    std::fs::create_dir_all(&fresh).unwrap();
    for bad in [0, 9, 30] {
        let error =
            ptau_truncate_powers(&ptau, &template(&fresh), &[3, bad], &mut Vec::new()).unwrap_err();
        assert!(
            matches!(error, CeremonyError::BadParams(_)),
            "{bad}: {error}"
        );
    }
    let unprepared =
        snarkrs_ceremony::ptau::Ptau::<Bn254>::open(&fixture.dir.join("contributed.ptau")).unwrap();
    let error =
        ptau_truncate_powers(&unprepared, &template(&fresh), &[3], &mut Vec::new()).unwrap_err();
    assert!(matches!(error, CeremonyError::NotPrepared), "{error}");
    assert!(
        entries(&fresh).is_empty(),
        "a refusal wrote {:?}",
        entries(&fresh)
    );
}

/// `zkey verify r1cs` writes nothing beside the key, so a user file named like the old
/// `<key>.verify-init.zkey` scratch file survives it, on success and on failure.
#[test]
fn zkey_verify_r1cs_leaves_neighbouring_files_alone() {
    let fixture = Fixture::new("verify-r1cs-scratch");
    let dir = fixture.dir.join("verify");
    std::fs::create_dir_all(&dir).unwrap();
    let key = dir.join("final.zkey");
    let neighbour = dir.join("final.verify-init.zkey");
    let init = fixture.dir.join("init.zkey");
    setup::setup_options_of::<Bn254>(
        &fixture.r1cs,
        &fixture.ptau,
        &init,
        &CpuMsm::new(),
        &setup::SetupOptions::default(),
    )
    .unwrap();
    contribute::contribute_source_of::<Bn254>(
        &init,
        &key,
        None,
        KeySource::Rng(transcript::rng_from_entropy_with(
            &[9; 64],
            "recovery phase2",
        )),
        &CpuKeyScale,
    )
    .unwrap();
    std::fs::write(&neighbour, b"user file").unwrap();
    let before = entries(&dir);
    contribute::verify_options_of::<Bn254>(
        contribute::ZkeyVerifyFrom::R1cs {
            r1cs: &fixture.r1cs,
            setup_msm: &CpuMsm::new(),
            trust_ptau: false,
        },
        &fixture.ptau,
        &key,
        &CpuMsm::new(),
        contribute::Check::Exact,
        &contribute::ZkeyVerifyOptions::default(),
    )
    .unwrap();
    assert_eq!(std::fs::read(&neighbour).unwrap(), b"user file");
    assert_eq!(entries(&dir), before, "scratch key left behind");
    let msm = FailMsm::new("msm_g1", 1);
    let error = contribute::verify_options_of::<Bn254>(
        contribute::ZkeyVerifyFrom::R1cs {
            r1cs: &fixture.r1cs,
            setup_msm: &msm,
            trust_ptau: false,
        },
        &fixture.ptau,
        &key,
        &msm,
        contribute::Check::Exact,
        &contribute::ZkeyVerifyOptions::default(),
    )
    .unwrap_err();
    assert!(fake_device(&error), "unexpected error: {error}");
    assert_eq!(std::fs::read(&neighbour).unwrap(), b"user file");
    assert_eq!(entries(&dir), before, "scratch key left behind on failure");
}
