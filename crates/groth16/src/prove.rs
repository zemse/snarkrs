//! Stages 10-11: blinding and assembly, plus the top-level `prove` that drives a backend.

// Not `std::time`: `Instant::now()` panics at run time on wasm32-unknown-unknown, and
// `assemble` below is on the browser prover's path. web-time is a re-export of `std::time`
// on every other target, so nothing native changes.
use web_time::Instant;

use crate::ct::{invert_norms, mul_sum, Pt};
use crate::{Groth16Curve, MsmOutputsOf, PreparedCircuit, ProofOf, ProveError, StageTimings};
use snarkrs_field::*;
use snarkrs_formats::{ProvingKeyOf, VerifyingKeyOf};

/// Full proof: stages 0-11, then a check of the result. `rng` supplies the
/// zero-knowledge blinders `r` and `s`.
///
/// The proof is verified against the key it was proved with before it is returned, with
/// every element validated first (see [`crate::verify::verify`]). About 1 ms, and it is
/// doing two jobs:
///
/// * **Correctness.** A dropped GPU kernel error, a stale pooled buffer or a miscompiled
///   shader perturbs the proof and not the key, so it fails here instead of reaching
///   whoever consumes the proof.
/// * **Zero knowledge against a hostile key.** With `delta_g1` and `delta_g2` nonzero,
///   which every load checks, `A` and `B` are uniform and independent, and a proof that
///   verifies under a fixed key has `C` determined by `A`, `B` and the public inputs. So a
///   proof that passes this check carries nothing about the witness, however the query
///   sections were built. Without it, a key whose L query is shifted by `e` on one private
///   wire puts `w * e` into `C` for anyone holding that key's trapdoor to read back. What
///   is left is one bit per call: whether the check passed. A crafted key can choose which
///   linear condition on the witness decides that, so a key from someone you do not trust
///   still needs `g16 zkey verify` (or `snarkjs zkey verify`) against the circuit and the
///   ptau.
///
/// [`prove_unchecked`] skips the check.
pub fn prove<C: Groth16Curve, R: ark_std::rand::RngCore + ark_std::rand::CryptoRng>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    rng: &mut R,
    timings: &mut StageTimings,
) -> Result<ProofOf<C>, ProveError> {
    prove_then(circuit, witness, rng, timings, crate::verify::verify_cached)
}

/// [`prove`] with the check of the result done by
/// [`crate::verify::verify_allowing_unblinded`], for a key loaded with
/// `ProvingKey::load_allowing_unblinded`. Benchmark only: it times the same work as
/// [`prove`] on a published key with no phase-2 contribution, which [`prove`] refuses
/// because anyone can forge a proof against it.
pub fn prove_allowing_unblinded<
    C: Groth16Curve,
    R: ark_std::rand::RngCore + ark_std::rand::CryptoRng,
>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    rng: &mut R,
    timings: &mut StageTimings,
) -> Result<ProofOf<C>, ProveError> {
    prove_then(
        circuit,
        witness,
        rng,
        timings,
        crate::verify::verify_allowing_unblinded_cached,
    )
}

type Check<C> = fn(
    &VerifyingKeyOf<C>,
    &[<C as Pairing>::ScalarField],
    &ProofOf<C>,
) -> Result<(), crate::verify::VerifyError>;

fn prove_then<C: Groth16Curve, R: ark_std::rand::RngCore + ark_std::rand::CryptoRng>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    rng: &mut R,
    timings: &mut StageTimings,
    check: Check<C>,
) -> Result<ProofOf<C>, ProveError> {
    let proof = prove_unchecked(circuit, witness, rng, timings)?;
    self_verify(circuit, witness, proof, timings, check)
}

/// The check [`prove`] makes of its result, once stages 0 to 11 have refused a witness of
/// the wrong length.
fn self_verify<C: Groth16Curve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    proof: ProofOf<C>,
    timings: &mut StageTimings,
    check: Check<C>,
) -> Result<ProofOf<C>, ProveError> {
    let public = &witness[1..=circuit.n_public()];
    let start = Instant::now();
    let checked = check(&circuit.key().vk, public, &proof);
    timings.verify_us += start.elapsed().as_micros() as u64;
    checked.map_err(ProveError::SelfVerify)?;
    Ok(proof)
}

/// [`prove`] with stage 0 done by the caller, through
/// [`PreparedCircuit::h_and_msms_from_rows`]: `a_rows` and `b_rows` are each constraint's
/// `A.w` and `B.w`, as gnark's solver leaves them. The only way to prove a gnark key, and
/// checked the same way [`prove`] is.
///
/// The rows are not checked against `witness` here, and do not need to be: a proof whose
/// H came from rows that are not this witness's does not verify, so the check of the result
/// refuses it like any other wrong proof.
pub fn prove_from_rows<C: Groth16Curve, R: ark_std::rand::RngCore + ark_std::rand::CryptoRng>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    a_rows: &[C::ScalarField],
    b_rows: &[C::ScalarField],
    rng: &mut R,
    timings: &mut StageTimings,
) -> Result<ProofOf<C>, ProveError> {
    let mut b = Blinders::default();
    sample_blinders(rng, &mut b)?;
    let proof = blinded_with(circuit, witness, &b, timings, |t| {
        circuit.h_and_msms_from_rows(witness, a_rows, b_rows, t)
    });
    let proof = proof?;
    self_verify(
        circuit,
        witness,
        proof,
        timings,
        crate::verify::verify_cached,
    )
}

/// [`prove`] without the check of the result. For a benchmark that verifies outside its
/// timed region, or a caller that verifies the proof itself. A key that is not trusted
/// should never reach this function: see [`prove`] for what the check is guarding.
pub fn prove_unchecked<C: Groth16Curve, R: ark_std::rand::RngCore + ark_std::rand::CryptoRng>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    rng: &mut R,
    timings: &mut StageTimings,
) -> Result<ProofOf<C>, ProveError> {
    let mut b = Blinders::default();
    sample_blinders(rng, &mut b)?;
    prove_blinded(circuit, witness, &b, timings)
}

/// Stage 10. The whole zero-knowledge property rests on these two, which is why the bound is
/// `CryptoRng` and why the path that takes fixed blinders is behind a feature rather than a
/// default argument someone could reach for by accident.
///
/// `CryptoRng` constrains the algorithm and never the seed, so a `StdRng::from_seed` still
/// gets through, and that is exactly what the tests here do. What this can catch is the
/// broken case: a CSPRNG gives zero with probability 2^-254 a draw, and `r = s = 0` is an
/// unblinded proof that still verifies, so no later check would see it.
///
/// Drawn into the caller's holder, which every later stage borrows.
fn sample_blinders<F: PrimeField, R: ark_std::rand::RngCore + ark_std::rand::CryptoRng>(
    rng: &mut R,
    b: &mut Blinders<F>,
) -> Result<(), ProveError> {
    b.r = F::rand(rng);
    b.s = F::rand(rng);
    if b.r.is_zero() || b.s.is_zero() {
        return Err(ProveError::ZeroBlinder);
    }
    Ok(())
}

/// Stage 10's `r` and `s`, zeroed when the holder drops: with them, `A`, `B` and `C` give
/// the witness's MSM outputs back. Stages 10 and 11 take it by reference, so no frame
/// holds a copy of either; what is left is the compiler's own spills and the registers and
/// stack slots of the field products, which nothing here sees.
#[derive(Default)]
struct Blinders<F: zeroize::Zeroize> {
    r: F,
    s: F,
}

impl<F: zeroize::Zeroize> Drop for Blinders<F> {
    fn drop(&mut self) {
        self.r.zeroize();
        self.s.zeroize();
    }
}

/// Refuse to prove in a build that would take tens of minutes to do it.
///
/// The guard sits here rather than in the backends because this is the one choke point every
/// proving test reaches, and putting it in nine test files leaves the tenth unprotected.
/// [`prove_trace`] is deliberately exempt: a trace is one proof produced on purpose to debug a
/// device, which is the single case where a slow build is the point.
///
/// `cfg(unoptimized)` comes from build.rs, so at opt-level 2 or above this compiles to nothing
/// and there is no branch on the hot path to inline away.
#[inline]
fn refuse_if_unoptimized() -> Result<(), ProveError> {
    #[cfg(unoptimized)]
    if std::env::var_os("G16_ALLOW_UNOPTIMIZED_PROVING").is_none() {
        return Err(ProveError::Unoptimized);
    }
    Ok(())
}

/// Deterministic variant with caller-supplied `r`, `s`, unchecked: for tests that compare a
/// proof against a reference implementation bit for bit, and for the profiling examples,
/// which need their reps comparable. Never use in production: reusing `r`/`s` across proofs
/// of different witnesses leaks the witness, and `r = s = 0` is an unblinded proof.
///
/// Behind the `deterministic-blinders` feature, which only dev-dependencies turn on, so no
/// release build of the CLI, the browser prover or a library consumer that did not ask for
/// it can reach this.
#[cfg(any(test, feature = "deterministic-blinders"))]
pub fn prove_with_blinders<C: Groth16Curve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    r: C::ScalarField,
    s: C::ScalarField,
    timings: &mut StageTimings,
) -> Result<ProofOf<C>, ProveError> {
    prove_blinded(circuit, witness, &Blinders { r, s }, timings)
}

/// Stages 0 to 11 with blinders already drawn. The one body behind both public entry points.
fn prove_blinded<C: Groth16Curve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    b: &Blinders<C::ScalarField>,
    timings: &mut StageTimings,
) -> Result<ProofOf<C>, ProveError> {
    blinded_with(circuit, witness, b, timings, |t| {
        circuit.h_and_msms(witness, t)
    })
}

/// [`prove_blinded`] with stages 0 to 9 passed in, so the rows path shares every step
/// around them.
fn blinded_with<C: Groth16Curve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    b: &Blinders<C::ScalarField>,
    timings: &mut StageTimings,
    stages: impl FnOnce(&mut StageTimings) -> Result<MsmOutputsOf<C>, ProveError>,
) -> Result<ProofOf<C>, ProveError> {
    refuse_if_unoptimized()?;
    check_witness_shape(circuit, witness)?;
    // One call for stages 0-9 rather than `compute_h` then `msms`: only stage 9 needs
    // `H`, and a backend may overlap stages 5-8 with 0-4. The trait's default is the
    // old sequence, so nothing changes for a backend that has not opted in.
    //
    // The blinder terms ride alongside: they need only the key and `(r, s)`, so nothing
    // in them waits on the witness, on `H` or on an MSM output, and on a GPU backend
    // stages 0-9 leave every host core idle. That moves about 75% of stage 11's scalar
    // multiplication off the critical path.
    //
    // A plain thread, not `rayon::join`. Called from outside the pool, `join` injects
    // both closures and parks the caller, so stages 0-9 would run *on* a rayon worker
    // and hold it for the whole GPU wait. Eight concurrent proofs then own eight workers
    // that are all blocked on a device, and the five MSMs inside each one have nowhere
    // left to schedule: `audit_metal_vs_cpu` deadlocked for two days at 0% CPU. The
    // caller's own thread is the only safe place for a blocking wait.
    let (m, terms) = spawn_terms(circuit.key(), b, || stages(timings));
    let m = m?;
    Ok(assemble_from_terms(circuit.key(), &m, &terms, timings))
}

/// A full proof plus every intermediate value that two machines must agree on.
///
/// **Debugging only**, for the reasons in [`crate::trace`]: the blinders are the fixed
/// constants there, so this is not a proof anybody may publish. It exists because a wrong
/// 256-bit number at the end of a proof says nothing about which stage wrote it, and the
/// backend that produces one only does so on a device that is not on this desk.
///
/// Synchronous, so the GPU backends reach it only through their blocking `PreparedCircuit`
/// impl. The browser prover cannot use it at all and assembles the same `Trace` itself, for
/// the same reason [`assemble`] is public: every WebGPU readback is asynchronous.
pub fn prove_trace<C: Groth16Curve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
    timings: &mut StageTimings,
) -> Result<crate::trace::Trace, ProveError> {
    let (r, s) = crate::trace::blinders_of();
    let h = circuit.compute_h(witness, timings)?;
    let m = circuit.msms(witness, &h, timings)?;
    let proof = assemble_with(circuit.key(), &m, &Blinders { r, s }, timings);
    // After the MSMs, not before: a readback inserted ahead of them is an extra submit in
    // the middle of the sequence being investigated, and one hypothesis for the iPhone is
    // that the sequence itself is what goes wrong. The MSMs only read that buffer, so
    // copying it down afterwards sees the same values.
    let host_h = circuit.h_to_host(&h);
    Ok(crate::trace::Trace::build(
        circuit.backend_name(),
        circuit.n_vars(),
        circuit.n_public(),
        circuit.domain_size(),
        witness,
        host_h.as_deref(),
        &m,
        &proof,
    ))
}

/// Length and the constant-one wire, before any stage runs. The backends check the length
/// too, but only once the NTT is under way on some of them, and none checks `w[0]`: every
/// QAP row is written against `w[0] = 1`, so anything else is a full proof's work for a
/// proof that cannot verify. `Witness::load` already refuses it, which covers the CLI and
/// not an in-process or FFI caller.
fn check_witness_shape<C: Curve>(
    circuit: &dyn PreparedCircuit<C>,
    witness: &[C::ScalarField],
) -> Result<(), ProveError> {
    if witness.len() != circuit.n_vars() {
        return Err(ProveError::WitnessLength {
            got: witness.len(),
            want: circuit.n_vars(),
        });
    }
    if !witness[0].is_one() {
        return Err(ProveError::ConstantWire);
    }
    Ok(())
}

/// Run `stages` on this thread and [`BlinderTerms::new`] beside it, returning both.
///
/// The two are independent, and `stages` is the one that blocks, so it keeps the caller's
/// thread and the cheap half goes to a thread of its own. See [`prove_blinded`] for
/// why a rayon worker is the wrong place for the blocking half.
#[cfg(not(target_family = "wasm"))]
fn spawn_terms<'a, C: Groth16Curve, T: Send>(
    pk: &ProvingKeyOf<C>,
    b: &'a Blinders<C::ScalarField>,
    stages: impl FnOnce() -> T,
) -> (T, BlinderTerms<'a, C>) {
    std::thread::scope(|sc| {
        let terms = sc.spawn(|| BlinderTerms::new(pk, b));
        let out = stages();
        (
            out,
            terms
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e)),
        )
    })
}

/// wasm32 has no threads to spawn, so the terms cost what they always cost, in the order
/// they were always computed. The browser prover does not reach this function at all: it
/// drives the stages itself and calls [`assemble`].
#[cfg(target_family = "wasm")]
fn spawn_terms<'a, C: Groth16Curve, T>(
    pk: &ProvingKeyOf<C>,
    b: &'a Blinders<C::ScalarField>,
    stages: impl FnOnce() -> T,
) -> (T, BlinderTerms<'a, C>) {
    let out = stages();
    (out, BlinderTerms::new(pk, b))
}

/// The three stage 11 products that need only the key and the blinders.
///
/// Split out of [`assemble_from_terms`] so [`prove_blinded`] can compute them while
/// stages 0 to 9 are still running: nothing here touches the witness or an MSM output, and
/// these three are about 75% of stage 11's scalar arithmetic. The blinders travel with the
/// products so the combination cannot be handed terms built from different blinders than
/// the ones it goes on to multiply by.
struct BlinderTerms<'a, C: Groth16Curve> {
    b: &'a Blinders<C::ScalarField>,
    delta_g1_r: Pt<C::G1Config>,
    delta_g1_rs: Pt<C::G1Config>,
    delta_g2_s: Pt<C::G2Config>,
}

impl<'a, C: Groth16Curve> BlinderTerms<'a, C> {
    /// The products go through the constant-time ladder of [`crate::ct`]: `r` alone
    /// unblinds `A` and `s` alone `B`, against the public key.
    fn new(pk: &ProvingKeyOf<C>, b: &'a Blinders<C::ScalarField>) -> Self {
        stage!("s11 blind terms (3 scalar multiplications)", {
            let _dit = snarkrs_msm::glv::secret::Dit::on();
            let mut rs = C::fr_mul_secret(&b.r, &b.s);
            let mut ks = [&b.r, &b.s, &rs].map(C::fr_limbs_secret);
            let d1 = Pt::from_affine(&pk.delta_g1);
            let terms = Self {
                b,
                delta_g1_r: mul_sum([&d1], [&ks[0]]),
                delta_g1_rs: mul_sum([&d1], [&ks[2]]),
                delta_g2_s: mul_sum([&Pt::from_affine(&pk.delta_g2)], [&ks[1]]),
            };
            zeroize::Zeroize::zeroize(&mut rs);
            zeroize::Zeroize::zeroize(&mut ks);
            terms
        })
    }
}

impl<C: Groth16Curve> Drop for BlinderTerms<'_, C> {
    fn drop(&mut self) {
        self.delta_g1_r.wipe();
        self.delta_g1_rs.wipe();
        self.delta_g2_s.wipe();
    }
}

/// Stages 10 and 11 alone: draw the blinders from `rng` and blind the five MSM outputs into
/// `(A, B, C)`. Unchecked, like [`prove_unchecked`]; the caller verifies.
///
/// Split out because the browser prover cannot go through [`PreparedCircuit`] at all. That
/// trait is synchronous and every WebGPU readback is asynchronous, so `snarkrs-wgpu`'s wasm entry
/// point awaits stages 0 to 4 and 5 to 9 itself and then needs exactly this. Copying these six
/// lines into that crate instead is how a transcription error gets into one backend and not
/// the other, and the one term that invites it is `s * pi_a`: that is the *blinded* A, not
/// the raw MSM.
pub fn assemble<C: Groth16Curve, R: ark_std::rand::RngCore + ark_std::rand::CryptoRng>(
    pk: &ProvingKeyOf<C>,
    m: &MsmOutputsOf<C>,
    rng: &mut R,
    timings: &mut StageTimings,
) -> Result<ProofOf<C>, ProveError> {
    let mut b = Blinders::default();
    sample_blinders(rng, &mut b)?;
    Ok(assemble_with(pk, m, &b, timings))
}

/// [`assemble`] with [`crate::trace::blinders`], for a trace: the proof it returns is one
/// nobody may publish, for the reasons [`prove_trace`] gives.
pub fn assemble_trace<C: Groth16Curve>(
    pk: &ProvingKeyOf<C>,
    m: &MsmOutputsOf<C>,
    timings: &mut StageTimings,
) -> ProofOf<C> {
    let (r, s) = crate::trace::blinders_of();
    assemble_with(pk, m, &Blinders { r, s }, timings)
}

fn assemble_with<C: Groth16Curve>(
    pk: &ProvingKeyOf<C>,
    m: &MsmOutputsOf<C>,
    b: &Blinders<C::ScalarField>,
    timings: &mut StageTimings,
) -> ProofOf<C> {
    let start = Instant::now();
    let terms = BlinderTerms::new(pk, b);
    timings.assemble_us += start.elapsed().as_micros() as u64;
    assemble_from_terms(pk, m, &terms, timings)
}

/// The combination half of stage 11. This is the one copy of the algebra: [`assemble_with`]
/// and [`prove_blinded`] differ only in when [`BlinderTerms`] gets computed, never in
/// what is combined.
fn assemble_from_terms<C: Groth16Curve>(
    pk: &ProvingKeyOf<C>,
    m: &MsmOutputsOf<C>,
    terms: &BlinderTerms<'_, C>,
    timings: &mut StageTimings,
) -> ProofOf<C> {
    let start = Instant::now();

    // Stage 11, snarkjs' (groth16_prove.js) with C rearranged. A = alpha + sum(a_i w_i)
    // + r*delta lives in G1, B = beta + sum(b_i w_i) + s*delta in G2, and snarkjs' C is
    // L + H + s*A + r*B1 - r*s*delta, with s*A the *blinded* A and B1 the blinded B in G1.
    // Expanding the two blinded points, that is L + H + s*A0 + r*B0 + r*s*delta with
    // A0 = alpha + sum(a_i w_i) and B0 = beta + sum(b_i w_i) in G1: the same point, and so
    // the same bytes, from one double product whose doublings both scalars share.
    let (a, b, c) = stage!("s11 blind (1 double scalar multiplication)", {
        let _dit = snarkrs_msm::glv::secret::Dit::on();
        let (b3, b3_2) = (Pt::<C::G1Config>::b3(), Pt::<C::G2Config>::b3());
        let g1 = |p: &C::G1| Pt::<C::G1Config>::from_jacobian(p);
        let mut a0 = g1(&m.a_g1).add(&Pt::from_affine(&pk.alpha_g1), b3);
        let mut b0 = g1(&m.b_g1).add(&Pt::from_affine(&pk.beta_g1), b3);
        let pi_a = a0.add(&terms.delta_g1_r, b3);
        let pi_b = Pt::<C::G2Config>::from_jacobian(&m.b_g2)
            .add(&Pt::from_affine(&pk.beta_g2), b3_2)
            .add(&terms.delta_g2_s, b3_2);
        let mut ks = [&terms.b.s, &terms.b.r].map(C::fr_limbs_secret);
        let mut cross = mul_sum([&a0, &b0], [&ks[0], &ks[1]]);
        zeroize::Zeroize::zeroize(&mut ks);
        let pi_c = g1(&m.l_g1)
            .add(&g1(&m.h_g1), b3)
            .add(&cross, b3)
            .add(&terms.delta_g1_rs, b3);
        for p in [&mut a0, &mut b0, &mut cross] {
            p.wipe();
        }
        // One inversion for all three, `B`'s `z` through its norm.
        let [za, zc, nb] = invert_norms([pi_a.z, pi_c.z, pi_b.z_norm()]);
        (
            pi_a.to_affine_by(za),
            pi_b.to_affine(nb),
            pi_c.to_affine_by(zc),
        )
    });
    timings.assemble_us += start.elapsed().as_micros() as u64;

    ProofOf { a, b, c }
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
    use crate::cpu::CpuBackend;
    use crate::verify::{aggregate_public, verify, VerifyError};
    use crate::{Backend, Proof};
    use ark_std::rand::{rngs::StdRng, SeedableRng};
    use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
    use std::path::{Path, PathBuf};

    struct Artifact {
        name: String,
        dir: PathBuf,
    }

    /// A directory holding `circuit.zkey` and `circuit.wtns`, at the top of
    /// `bench/artifacts` or one level down where the csp set sits, as
    /// `crates/metal/tests/audit_metal_vs_cpu.rs` scans. `large/` is skipped, being for the
    /// tests that ask for it. An artifact missing `vkey.json` or `public.json` still fails
    /// under `G16_REQUIRE_TESTS=1`.
    fn artifacts() -> Vec<Artifact> {
        fn walk(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<Artifact>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for d in entries.flatten().map(|e| e.path()).filter(|d| d.is_dir()) {
                let name = format!("{prefix}{}", d.file_name().unwrap().to_string_lossy());
                if name == "large" {
                    continue;
                }
                if d.join("circuit.zkey").is_file() && d.join("circuit.wtns").is_file() {
                    if resources::complete_files(
                        &d,
                        &["vkey.json", "public.json"],
                        "CPU prover artifacts",
                    ) {
                        out.push(Artifact { name, dir: d });
                    }
                } else if depth > 0 {
                    walk(&d, &format!("{name}/"), depth - 1, out);
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/artifacts")
            .canonicalize();
        let Ok(root) = root else { return Vec::new() };
        let mut out = Vec::new();
        walk(&root, "", 1, &mut out);
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Runs `f` over every artifact, printing which one. An empty artifact directory
    /// reports a skip on stderr instead of passing silently, so a missing fixture cannot
    /// be mistaken for a green end-to-end test.
    fn for_each_artifact(test: &str, f: impl Fn(&Artifact)) {
        let found = artifacts();
        if found.is_empty() {
            resources::skip(format_args!(
                "{test}: no complete artifacts under bench/artifacts"
            ));
            return;
        }
        for a in &found {
            eprintln!("{test}: {}", a.name);
            f(a);
        }
    }

    fn json(path: &Path) -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn public_inputs(dir: &Path) -> Vec<Fr> {
        json(&dir.join("public.json"))
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                let n: num_bigint::BigUint = s.as_str().unwrap().parse().unwrap();
                Fr::from_le_bytes_mod_order(&n.to_bytes_le())
            })
            .collect()
    }

    /// snarkjs' own `proof.json`, read through the shipping reader.
    ///
    /// It used to be decoded here by hand, which put a second copy of the `c0`/`c1`
    /// ordering and the projective `z` convention in the crate — and the copy was wrong:
    /// it divided by `z` where ffjavascript's arithmetic is Jacobian and `crate::json`
    /// divides by `z^2` and `z^3`. Invisible only because snarkjs normalises to `z = 1`
    /// first, where both formulas agree. Going through `json::proof_from_str` also means
    /// the oracle below exercises the on-curve and subgroup checks a real caller gets.
    fn reference_proof(dir: &Path) -> Proof {
        let text = std::fs::read_to_string(dir.join("proof.json")).unwrap();
        crate::json::proof_from_str(&text).unwrap()
    }

    fn prepared(dir: &Path) -> (Box<dyn PreparedCircuit>, Vec<Fr>) {
        let pk = ProvingKey::load(&dir.join("circuit.zkey")).unwrap();
        let witness = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
        let circuit = CpuBackend::new().prepare(pk).unwrap();
        (circuit, witness)
    }

    /// The domain root has to be the *same element* ffjavascript uses, not merely some
    /// primitive root of the right order: the QAP polynomials were interpolated on
    /// snarkjs' ordering of the domain, so a different root permutes every evaluation.
    /// The two values below were printed from ffjavascript's bn128 `Fr.w`.
    #[test]
    fn domain_roots_match_ffjavascript() {
        let w = |d: &str| {
            let n: num_bigint::BigUint = d.parse().unwrap();
            Fr::from_le_bytes_mod_order(&n.to_bytes_le())
        };
        assert_eq!(
            Domain::new(1 << 28).unwrap().group_gen(),
            w("19103219067921713944291392827692070036145651957329286315305642004821462161904")
        );
        assert_eq!(
            Domain::new(16).unwrap().group_gen(),
            w("14940766826517323942636479241147756311199852622225275649687664389641784935947")
        );
    }

    /// Separates "our prover is broken" from "our verifier is broken". If this fails and
    /// the end-to-end test also fails, the verifier is the suspect.
    ///
    /// `proof.json` is not one of an artifact's required files, so an artifact without it
    /// is passed over, and only a run where none has one is a skip.
    #[test]
    fn verifier_accepts_snarkjs_own_proof() {
        let checked = std::cell::Cell::new(0);
        for_each_artifact("verifier_accepts_snarkjs_own_proof", |a| {
            if !a.dir.join("proof.json").is_file() {
                eprintln!(
                    "verifier_accepts_snarkjs_own_proof: {} has no proof.json",
                    a.name
                );
                return;
            }
            checked.set(checked.get() + 1);
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let public = public_inputs(&a.dir);
            verify(&vk, &public, &reference_proof(&a.dir)).unwrap();
        });
        if checked.get() == 0 && !artifacts().is_empty() {
            resources::skip("verifier_accepts_snarkjs_own_proof: no artifact has a proof.json");
        }
    }

    /// The test the whole project exists for: our prover, our verifier, snarkjs' key.
    #[test]
    fn end_to_end_our_proof_verifies() {
        for_each_artifact("end_to_end_our_proof_verifies", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let public = public_inputs(&a.dir);

            let mut t = StageTimings::default();
            let mut rng = StdRng::from_seed([7u8; 32]);
            let proof = prove(circuit.as_ref(), &witness, &mut rng, &mut t).unwrap();
            verify(&vk, &public, &proof).unwrap();
        });
    }

    /// The trait declares `Send + Sync` and says one instance must be safe to call from
    /// several threads, which is the whole reason `prepare` is separate: a server holds
    /// one resident key and proves many witnesses. Every other test drives one instance
    /// from one thread, so a racing cache (today the NTT twiddle map, tomorrow a device
    /// scratch buffer in a GPU backend) would only ever show up in production.
    #[test]
    fn one_prepared_circuit_proves_concurrently() {
        for_each_artifact("one_prepared_circuit_proves_concurrently", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let public = public_inputs(&a.dir);
            let circuit = circuit.as_ref();
            let (witness, vk, public) = (&witness, &vk, &public);

            std::thread::scope(|scope| {
                let threads: Vec<_> = (0..4u8)
                    .map(|seed| {
                        scope.spawn(move || {
                            let mut t = StageTimings::default();
                            let mut rng = StdRng::from_seed([seed; 32]);
                            let proof = prove(circuit, witness, &mut rng, &mut t).unwrap();
                            verify(vk, public, &proof).unwrap();
                        })
                    })
                    .collect();
                for t in threads {
                    t.join().unwrap();
                }
            });
        });
    }

    /// The public signals in `public.json` must be exactly the witness entries snarkjs
    /// publishes, otherwise `end_to_end` could pass against a self-consistent but wrong
    /// public vector.
    #[test]
    fn public_json_matches_the_witness_prefix() {
        for_each_artifact("public_json_matches_the_witness_prefix", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let public = public_inputs(&a.dir);
            assert_eq!(public.len(), circuit.n_public());
            assert_eq!(&witness[1..=circuit.n_public()], &public[..]);
        });
    }

    #[test]
    fn verifier_rejects_a_flipped_public_input() {
        for_each_artifact("verifier_rejects_a_flipped_public_input", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let mut t = StageTimings::default();
            let mut rng = StdRng::from_seed([9u8; 32]);
            let proof = prove(circuit.as_ref(), &witness, &mut rng, &mut t).unwrap();

            let mut public = public_inputs(&a.dir);
            public[0] += Fr::one();
            assert!(matches!(
                verify(&vk, &public, &proof),
                Err(VerifyError::PairingFailed)
            ));

            // A short vector is a shape error, not a pairing failure, and the two must
            // not be conflated: one is a caller bug, the other is a rejected proof.
            assert!(matches!(
                verify(&vk, &public[..public.len() - 1], &proof),
                Err(VerifyError::PublicInputCount { .. })
            ));
        });
    }

    #[test]
    fn verifier_rejects_a_negated_a() {
        for_each_artifact("verifier_rejects_a_negated_a", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let public = public_inputs(&a.dir);
            let mut t = StageTimings::default();
            let mut rng = StdRng::from_seed([11u8; 32]);
            let mut proof = prove(circuit.as_ref(), &witness, &mut rng, &mut t).unwrap();
            verify(&vk, &public, &proof).unwrap();

            proof.a = -proof.a;
            assert!(matches!(
                verify(&vk, &public, &proof),
                Err(VerifyError::PairingFailed)
            ));
        });
    }

    /// A key with random `alpha`, `beta` and `delta` and nothing else: all stage 11 reads.
    fn blinding_key<C: Groth16Curve>(rng: &mut StdRng) -> ProvingKeyOf<C> {
        let g1 = |rng: &mut StdRng| (C::G1::generator() * C::ScalarField::rand(rng)).into_affine();
        let g2 = |rng: &mut StdRng| (C::G2::generator() * C::ScalarField::rand(rng)).into_affine();
        ProvingKeyOf::<C> {
            n_vars: 0,
            n_public: 0,
            domain_size: 0,
            alpha_g1: g1(rng),
            beta_g1: g1(rng),
            beta_g2: g2(rng),
            delta_g1: g1(rng),
            delta_g2: g2(rng),
            a_query: Vec::new(),
            b_g1_query: Vec::new(),
            b_g2_query: Vec::new(),
            l_query: Vec::new(),
            h_query: Vec::new(),
            h_basis: snarkrs_formats::HBasis::SnarkjsOddCoset,
            coeffs: snarkrs_formats::CoefficientsOf {
                row_ptr: [Vec::new(), Vec::new()],
                signal: [Vec::new(), Vec::new()],
                value_id: [Vec::new(), Vec::new()],
                values: Vec::new(),
            },
            vk: VerifyingKeyOf::<C> {
                alpha_g1: C::G1Affine::identity(),
                beta_g2: C::G2Affine::identity(),
                gamma_g2: C::G2Affine::identity(),
                delta_g2: C::G2Affine::identity(),
                ic: Vec::new(),
            },
        }
    }

    /// Stage 11 on the constant-time ladders against ark's operators, as it was computed
    /// before: the same proof bit for bit, for random keys, MSM outputs and blinders, for
    /// the small blinders the tests here use, and for MSM outputs that make `pi_a`, `pib1`
    /// or every output the identity.
    fn stage_11_matches_ark<C: Groth16Curve>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let k = |rng: &mut StdRng| C::ScalarField::rand(rng);
        let g1 = |rng: &mut StdRng| C::G1::generator() * k(rng);
        let g2 = |rng: &mut StdRng| C::G2::generator() * k(rng);
        let pk = blinding_key::<C>(&mut rng);
        let ark = |m: &MsmOutputsOf<C>, r: C::ScalarField, s: C::ScalarField| {
            let pi_a = m.a_g1 + pk.alpha_g1 + pk.delta_g1 * r;
            let pi_b = m.b_g2 + pk.beta_g2 + pk.delta_g2 * s;
            let pib1 = m.b_g1 + pk.beta_g1 + pk.delta_g1 * s;
            let pi_c = m.l_g1 + m.h_g1 + pi_a * s + pib1 * r - pk.delta_g1 * (r * s);
            ProofOf::<C> {
                a: pi_a.into_affine(),
                b: pi_b.into_affine(),
                c: pi_c.into_affine(),
            }
        };
        let small = |x: i64| {
            let v = C::ScalarField::from(x.unsigned_abs());
            if x < 0 {
                -v
            } else {
                v
            }
        };
        for case in 0..12 {
            let (r, s) = match case {
                0 => (small(3), small(5)),
                1 => (small(12345), small(67890)),
                2 => (small(1), small(1)),
                3 => (small(-1), small(2)),
                _ => (k(&mut rng), k(&mut rng)),
            };
            let mut m = MsmOutputsOf::<C> {
                a_g1: g1(&mut rng),
                b_g2: g2(&mut rng),
                b_g1: g1(&mut rng),
                l_g1: g1(&mut rng),
                h_g1: g1(&mut rng),
            };
            match case {
                4 => m.a_g1 = -(pk.alpha_g1 + pk.delta_g1 * r),
                5 => m.b_g1 = -(pk.beta_g1 + pk.delta_g1 * s),
                6 => {
                    m = MsmOutputsOf::<C> {
                        a_g1: C::G1::zero(),
                        b_g2: C::G2::zero(),
                        b_g1: C::G1::zero(),
                        l_g1: C::G1::zero(),
                        h_g1: C::G1::zero(),
                    }
                }
                _ => {}
            }
            let got = assemble_with(&pk, &m, &Blinders { r, s }, &mut StageTimings::default());
            assert_eq!(got, ark(&m, r, s), "{} case {case}", C::ID);
        }
    }

    #[test]
    fn stage_11_matches_ark_on_both_curves() {
        stage_11_matches_ark::<ark_bn254::Bn254>(1);
        stage_11_matches_ark::<snarkrs_field::bls12_381::Bls12_381>(2);
    }

    /// Stage 11 takes as long for blinders 3 and 5 as for random ones, on both curves.
    /// On ark's operators it took about a twentieth: G1's GLV skips the zero bits of
    /// both halves and G2's double-and-add runs the scalar's length, so the time read
    /// out `r` and `s` (the audit's proof of concept: 2.1 us for `r = 3` against 51 to
    /// 56 for a random one). Medians of interleaved runs, against a bound of a half.
    fn stage_11_time_is_the_blinders_length_alone<C: Groth16Curve>() {
        let mut rng = StdRng::seed_from_u64(3);
        let g1 = |rng: &mut StdRng| C::G1::generator() * C::ScalarField::rand(rng);
        let g2 = |rng: &mut StdRng| C::G2::generator() * C::ScalarField::rand(rng);
        let pk = blinding_key::<C>(&mut rng);
        let m = MsmOutputsOf::<C> {
            a_g1: g1(&mut rng),
            b_g2: g2(&mut rng),
            b_g1: g1(&mut rng),
            l_g1: g1(&mut rng),
            h_g1: g1(&mut rng),
        };
        let time = |r, s| {
            let b = Blinders { r, s };
            let start = std::time::Instant::now();
            std::hint::black_box(assemble_with(&pk, &m, &b, &mut StageTimings::default()));
            start.elapsed().as_nanos()
        };
        let (mut small, mut random) = (Vec::new(), Vec::new());
        for _ in 0..41 {
            small.push(time(C::ScalarField::from(3u64), C::ScalarField::from(5u64)));
            random.push(time(
                C::ScalarField::rand(&mut rng),
                C::ScalarField::rand(&mut rng),
            ));
        }
        small.sort_unstable();
        random.sort_unstable();
        let (small, random) = (small[20], random[20]);
        assert!(
            small * 2 > random,
            "{}: {small} ns for r = 3, s = 5 against {random} for random blinders",
            C::ID
        );
    }

    #[test]
    fn stage_11_time_does_not_follow_the_blinders() {
        stage_11_time_is_the_blinders_length_alone::<ark_bn254::Bn254>();
        stage_11_time_is_the_blinders_length_alone::<snarkrs_field::bls12_381::Bls12_381>();
    }

    /// Stage 11 on the inversion-free ladder costs about what ark's variable-time products
    /// did: the terms less than ark's three, the combination less than three of ark's G1
    /// products. On the ceremony's affine ladders, a constant-time inversion a round shared
    /// by two or three points, the terms took twice ark's three and the combination eight
    /// G1 products (880 against 430 us and 520 against 66 on BN254). Medians of
    /// interleaved runs.
    fn stage_11_cost_is_arks<C: Groth16Curve>() {
        let mut rng = StdRng::seed_from_u64(4);
        let g1 = |rng: &mut StdRng| C::G1::generator() * C::ScalarField::rand(rng);
        let g2 = |rng: &mut StdRng| C::G2::generator() * C::ScalarField::rand(rng);
        let pk = blinding_key::<C>(&mut rng);
        let m = MsmOutputsOf::<C> {
            a_g1: g1(&mut rng),
            b_g2: g2(&mut rng),
            b_g1: g1(&mut rng),
            l_g1: g1(&mut rng),
            h_g1: g1(&mut rng),
        };
        let (r, s) = (
            C::ScalarField::rand(&mut rng),
            C::ScalarField::rand(&mut rng),
        );
        let b = Blinders { r, s };
        let terms = BlinderTerms::new(&pk, &b);
        let time = |f: &mut dyn FnMut()| {
            let start = std::time::Instant::now();
            f();
            start.elapsed().as_nanos()
        };
        let mut t: [Vec<u128>; 4] = Default::default();
        for _ in 0..41 {
            t[0].push(time(&mut || {
                std::hint::black_box(BlinderTerms::new(&pk, &b));
            }));
            t[1].push(time(&mut || {
                let mut timings = StageTimings::default();
                std::hint::black_box(assemble_from_terms(&pk, &m, &terms, &mut timings));
            }));
            t[2].push(time(&mut || {
                let _ = std::hint::black_box(pk.delta_g1 * r);
            }));
            t[3].push(time(&mut || {
                let _ = std::hint::black_box(pk.delta_g2 * s);
            }));
        }
        let [terms_ns, comb, ark_g1, ark_g2] = t.map(|mut v| {
            v.sort_unstable();
            v[20]
        });
        assert!(
            terms_ns < 2 * ark_g1 + ark_g2,
            "{}: terms {terms_ns} ns against ark's {ark_g1} a G1 product and {ark_g2} the G2",
            C::ID
        );
        assert!(
            comb < 3 * ark_g1,
            "{}: combination {comb} ns against ark's {ark_g1} a G1 product",
            C::ID
        );
    }

    #[test]
    fn stage_11_costs_what_arks_products_did() {
        stage_11_cost_is_arks::<ark_bn254::Bn254>();
        stage_11_cost_is_arks::<snarkrs_field::bls12_381::Bls12_381>();
    }

    /// The holder stages 10 and 11 borrow zeroes `r` and `s` where they are when it
    /// drops, and so do the terms built from them.
    #[test]
    fn blinders_and_their_terms_are_zeroed_on_drop() {
        use std::mem::MaybeUninit;
        let mut rng = StdRng::seed_from_u64(6);
        let pk = blinding_key::<ark_bn254::Bn254>(&mut rng);
        let mut b = MaybeUninit::new(Blinders::<Fr>::default());
        // SAFETY: initialised just above; dropped in place once, and read after only as the
        // plain limbs `Fr` is, which a drop that zeroes leaves valid.
        unsafe {
            sample_blinders(&mut rng, b.assume_init_mut()).unwrap();
            let mut terms = MaybeUninit::new(BlinderTerms::new(&pk, b.assume_init_ref()));
            assert!(!terms.assume_init_ref().delta_g1_r.z.is_zero());
            std::ptr::drop_in_place(terms.as_mut_ptr());
            let t = terms.assume_init_ref();
            for p in [&t.delta_g1_r, &t.delta_g1_rs] {
                assert!(p.x.is_zero() && p.y.is_zero() && p.z.is_zero());
            }
            assert!(t.delta_g2_s.z.is_zero());
            assert!(!b.assume_init_ref().r.is_zero());
            std::ptr::drop_in_place(b.as_mut_ptr());
            let b = b.assume_init_ref();
            assert!(b.r.is_zero() && b.s.is_zero());
        }
    }

    #[test]
    fn blinders_are_deterministic() {
        for_each_artifact("blinders_are_deterministic", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let (r, s) = (Fr::from(12345u64), Fr::from(67890u64));
            let mut t = StageTimings::default();
            let p1 = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).unwrap();
            let p2 = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).unwrap();
            assert_eq!(p1, p2);

            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            verify(&vk, &public_inputs(&a.dir), &p1).unwrap();
        });
    }

    /// The whole comparison rests on this: two runs of the same code over the same witness
    /// must produce byte-identical traces. If they do not, a difference between a laptop and
    /// a phone means nothing, because the laptop already disagrees with itself.
    ///
    /// It also verifies the proof the trace carries. A trace whose proof does not verify is
    /// a trace of something that is not a proof, and every row in it would be a comparison
    /// between two wrong answers.
    #[test]
    fn a_trace_is_reproducible_and_its_proof_verifies() {
        for_each_artifact("a_trace_is_reproducible", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let mut t = StageTimings::default();
            let t1 = prove_trace(circuit.as_ref(), &witness, &mut t).unwrap();
            let t2 = prove_trace(circuit.as_ref(), &witness, &mut t).unwrap();
            assert!(crate::trace::diff(&t1, &t2).is_empty());
            assert_eq!(t1.to_text(), t2.to_text());
            assert_eq!(t1.to_json(), t2.to_json());

            // Not an empty trace dressed as a matching one: the H chunks are the part that
            // would silently vanish if `compute_h` ever stopped handing back host memory.
            let text = t1.to_text();
            assert!(text.contains("h_chunk[00]"), "{text}");
            assert!(!text.contains("msm_a_g1        infinity"), "{text}");

            let (r, s) = crate::trace::blinders();
            let proof = prove_with_blinders(circuit.as_ref(), &witness, r, s, &mut t).unwrap();
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            verify(&vk, &public_inputs(&a.dir), &proof).unwrap();
        });
    }

    /// The CPU backend's `h_and_msms` owns `H` and runs stages 8 and 9 over it in place as
    /// one MSM; the trace path borrows it through `msms`. Both must give the same A, B and
    /// the same `L + H`, which is all assembly reads of the last two.
    #[test]
    fn h_and_msms_matches_compute_h_then_msms() {
        for_each_artifact("h_and_msms_matches_compute_h_then_msms", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let mut t = StageTimings::default();
            let h = circuit.compute_h(&witness, &mut t).unwrap();
            let split = circuit.msms(&witness, &h, &mut t).unwrap();
            let joined = circuit.h_and_msms(&witness, &mut t).unwrap();
            assert_eq!(
                (joined.a_g1, joined.b_g2, joined.b_g1),
                (split.a_g1, split.b_g2, split.b_g1)
            );
            assert_eq!(joined.l_g1 + joined.h_g1, split.l_g1 + split.h_g1);
        });
    }

    /// A trace that could not tell two different executions apart would report "no
    /// difference" for the bug it exists to find.
    #[test]
    fn a_trace_reports_the_stage_that_differs() {
        for_each_artifact("a_trace_reports_the_stage_that_differs", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let mut t = StageTimings::default();
            let good = prove_trace(circuit.as_ref(), &witness, &mut t).unwrap();

            // One wire changed, which is the smallest thing a miscomputed stage can look
            // like. Not the public prefix: that would move the shape block too and the
            // point here is that a matching shape does not imply a matching execution.
            let mut bent = witness.clone();
            let last = bent.len() - 1;
            bent[last] += Fr::one();
            let bad = prove_trace(circuit.as_ref(), &bent, &mut t).unwrap();

            // Section 8 covers every private wire, so the L MSM is the one row that has to
            // move whichever wire this is, and C carries L into the proof. The rest depend
            // on whether that wire appears in the A, B or C matrices, and on a real circuit
            // most of them do not: the last wire of `railgun-01x01` leaves `h_digest`
            // untouched. Asserting on the first differing row would be asserting on the
            // fixture rather than on the trace.
            let names: Vec<String> = crate::trace::diff(&good, &bad)
                .into_iter()
                .map(|(n, _, _)| n)
                .collect();
            assert!(names.iter().any(|n| n == "msm_l_g1"), "{names:?}");
            assert!(names.iter().any(|n| n == "proof_c"), "{names:?}");
        });
    }

    /// r and s must actually randomise the proof. A prover that ignored them would still
    /// pass every positive test above, and would leak the witness.
    #[test]
    fn distinct_blinders_give_distinct_proofs_that_both_verify() {
        for_each_artifact("distinct_blinders_give_distinct_proofs", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let public = public_inputs(&a.dir);

            let mut t = StageTimings::default();
            let mut rng1 = StdRng::from_seed([1u8; 32]);
            let mut rng2 = StdRng::from_seed([2u8; 32]);
            let p1 = prove(circuit.as_ref(), &witness, &mut rng1, &mut t).unwrap();
            let p2 = prove(circuit.as_ref(), &witness, &mut rng2, &mut t).unwrap();

            assert_ne!(p1.a, p2.a);
            assert_ne!(p1.b, p2.b);
            assert_ne!(p1.c, p2.c);
            verify(&vk, &public, &p1).unwrap();
            verify(&vk, &public, &p2).unwrap();
        });
    }

    /// Zero blinders make our proof a deterministic function of the witness, and the H
    /// evaluations are then the only thing standing between the MSMs and the pairing
    /// check. This is the test that fails loudly if the coset or the Z convention is
    /// wrong, because with r = s = 0 nothing masks the error.
    #[test]
    fn zero_blinders_still_verify() {
        for_each_artifact("zero_blinders_still_verify", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let mut t = StageTimings::default();
            let proof =
                prove_with_blinders(circuit.as_ref(), &witness, Fr::zero(), Fr::zero(), &mut t)
                    .unwrap();
            verify(&vk, &public_inputs(&a.dir), &proof).unwrap();
        });
    }

    /// `H` is one scalar per section 9 base, and it must not be all zeros: a degenerate
    /// H would make the H MSM the identity, at which point every later test would pass
    /// while proving nothing about stages 1-4.
    #[test]
    fn h_has_one_nonzero_scalar_per_h_query_base() {
        for_each_artifact("h_has_one_nonzero_scalar_per_h_query_base", |a| {
            let pk = ProvingKey::load(&a.dir.join("circuit.zkey")).unwrap();
            let witness = Witness::load(&a.dir.join("circuit.wtns")).unwrap().0;
            let circuit = crate::cpu::CpuCircuit::new(pk).unwrap();
            let mut t = StageTimings::default();
            let h = circuit.compute_h(&witness, &mut t).unwrap();
            assert_eq!(h.len(), circuit.domain_size());
            assert_eq!(h.len(), circuit.h_query().len());
            assert!(h.to_host().unwrap().iter().any(|x| !x.is_zero()));
            // Stage timings have to be filled in, otherwise `bench` reports a free prover.
            assert!(t.gather_us > 0 || t.ntt_us > 0 || t.pointwise_us > 0);
        });
    }

    #[test]
    fn witness_length_is_checked() {
        for_each_artifact("witness_length_is_checked", |a| {
            let (circuit, witness) = prepared(&a.dir);
            let mut t = StageTimings::default();
            let short = &witness[..witness.len() - 1];
            assert!(matches!(
                circuit.compute_h(short, &mut t),
                Err(ProveError::WitnessLength { .. })
            ));
        });
    }

    #[test]
    fn aggregate_public_is_the_ic_combination() {
        for_each_artifact("aggregate_public_is_the_ic_combination", |a| {
            let vk = VerifyingKey::from_json(&a.dir.join("vkey.json")).unwrap();
            let public = public_inputs(&a.dir);
            let got = aggregate_public(&vk, &public).unwrap();

            let mut want = vk.ic[0].into_group();
            for (ic, x) in vk.ic[1..].iter().zip(&public) {
                want += *ic * x;
            }
            assert_eq!(got, want);
            assert!(aggregate_public(&vk, &public[..public.len() - 1]).is_err());
        });
    }

    /// The zero-knowledge argument in [`prove`]'s docs, run rather than asserted.
    ///
    /// A key with one private wire's L base shifted by `E` passes every load check: every
    /// point is valid and nothing in the header moves. Proved with the same blinders, its
    /// `C` differs from the honest one by exactly `w * E`, which anyone holding that key's
    /// trapdoor can compute the honest `C` to subtract. The checked `prove` refuses to hand
    /// that proof out. The last part pins what remains: on a wire whose value is zero the
    /// shift cancels and the checked `prove` succeeds, so success or failure is the one bit
    /// a hostile key still learns.
    #[test]
    fn a_shifted_l_query_leaks_through_c_and_only_the_checked_prove_stops_it() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/js_1x1_d8");
        if !dir.join("circuit.zkey").is_file() {
            resources::skip("shifted_l_query: missing bench/artifacts/js_1x1_d8/circuit.zkey");
            return;
        }
        let witness = Witness::load(&dir.join("circuit.wtns")).unwrap().0;
        let n_public = ProvingKey::load(&dir.join("circuit.zkey"))
            .unwrap()
            .n_public;
        // L covers the private wires, which start after the constant and the public inputs.
        let first_private = n_public + 1;
        let wire = |pred: &dyn Fn(&Fr) -> bool| {
            (first_private..witness.len())
                .find(|&j| pred(&witness[j]))
                .expect("js_1x1_d8 has both a zero and a nonzero private wire")
        };
        let nonzero = wire(&|w| !w.is_zero());
        let zero = wire(&|w| w.is_zero());
        let e = G1Projective::generator() * Fr::from(0x5eedu64);

        let hostile = |j: usize| {
            let mut pk = ProvingKey::load(&dir.join("circuit.zkey")).unwrap();
            let k = j - first_private;
            pk.l_query[k] = (pk.l_query[k] + e).into_affine();
            CpuBackend::new().prepare(pk).unwrap()
        };
        let honest = CpuBackend::new()
            .prepare(ProvingKey::load(&dir.join("circuit.zkey")).unwrap())
            .unwrap();
        let (r, s) = (Fr::from(3u64), Fr::from(5u64));
        let mut t = StageTimings::default();

        // The leak: same blinders, and C moves by exactly w * E.
        let bad = hostile(nonzero);
        let p_honest = prove_with_blinders(honest.as_ref(), &witness, r, s, &mut t).unwrap();
        let p_bad = prove_with_blinders(bad.as_ref(), &witness, r, s, &mut t).unwrap();
        assert_eq!(p_bad.a, p_honest.a);
        assert_eq!(p_bad.b, p_honest.b);
        assert_eq!(
            p_bad.c.into_group() - p_honest.c.into_group(),
            e * witness[nonzero],
            "C does not carry w * E"
        );

        // The guard: the checked prove refuses to return it.
        let mut rng = StdRng::from_seed([7u8; 32]);
        assert!(matches!(
            super::prove(bad.as_ref(), &witness, &mut rng, &mut t),
            Err(ProveError::SelfVerify(VerifyError::PairingFailed))
        ));
        assert!(prove_unchecked(bad.as_ref(), &witness, &mut rng, &mut t).is_ok());

        // What is left: a zero wire cancels the shift, so the checked prove succeeds, and
        // whether it succeeds says whether that wire is zero.
        let quiet = hostile(zero);
        assert!(super::prove(quiet.as_ref(), &witness, &mut rng, &mut t).is_ok());
    }
}
