//! What `speed` runs on: points, a ptau, a circuit, a key and a witness of its own, all from fixed
//! seeds and of no use to anyone. The points are in the prime-order subgroup, as setup and
//! the key scales check, and otherwise unrelated: no command here asks a ptau whether its
//! sections are powers of one tau, only `powersoftau verify` does.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::Result;
use ark_ff::{One, UniformRand};
use ark_std::rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use snarkrs_ceremony::contribute::{MpcParams, ZkeyContribution};
use snarkrs_ceremony::ptau::{self, PREPARED_LAYOUT};
use snarkrs_ceremony::write::{self, BinFileWriter};
use snarkrs_ceremony::{r1cs, zkey, CeremonyCurve, ContributionKind};
use snarkrs_field::{AffineRepr, CurveGroup};
use snarkrs_formats::zkey::Header;

/// Public signals of the circuit: one output and one public input.
const PUBLIC: u32 = 2;
/// Terms of a constraint in A, B and C. The shape is circom's join-split circuits', whose
/// setup is ladders: js_8x8_d32 has 2.1, 3.2 and 8.1, one of each with a coefficient of 1
/// on a wire of its own and the rest on an eighth of the wires, tens of terms to a wire.
const TERMS: [usize; 3] = [2, 3, 8];
const SHARED: usize = 8;

/// Points of both groups, no two alike.
pub struct Points<C: CeremonyCurve> {
    pub g1: Vec<C::G1Affine>,
    pub g2: Vec<C::G2Affine>,
}

impl<C: CeremonyCurve> Points<C> {
    /// `2^(power + 1)` points of G1 and `2^power` of G2, as a ptau of that power has.
    pub fn new(power: u32) -> Self {
        Points {
            g1: sums(1 << (power + 1)),
            g2: sums(1 << power),
        }
    }
}

/// `n` points as sums of two of a few hundred random ones, an addition each.
fn sums<A: AffineRepr>(n: usize) -> Vec<A> {
    const LOW: usize = 256;
    let mut rng = StdRng::seed_from_u64(n as u64);
    let mut random = |n: usize| -> Vec<A> {
        let v: Vec<A::Group> = (0..n)
            .map(|_| A::generator() * A::ScalarField::rand(&mut rng))
            .collect();
        A::Group::normalize_batch(&v)
    };
    let (low, high) = (random(LOW), random(n.div_ceil(LOW)));
    let mut out: Vec<A> = high
        .par_iter()
        .flat_map_iter(|h| {
            let v: Vec<A::Group> = low.iter().map(|l| h.into_group() + l).collect();
            A::Group::normalize_batch(&v)
        })
        .collect();
    out.truncate(n);
    out
}

/// `n` random scalars.
pub fn scalars<F: UniformRand + Send>(n: usize) -> Vec<F> {
    const RUN: usize = 1 << 12;
    (0..n.div_ceil(RUN))
        .into_par_iter()
        .flat_map_iter(|c| {
            let mut rng = StdRng::seed_from_u64(c as u64);
            (0..RUN.min(n - c * RUN))
                .map(|_| F::rand(&mut rng))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// A prepared ptau of `2^power` with no contribution, out of `points`, but that its raw
/// sections start as a new one's do, with generators: what a contribution checks.
pub fn write_ptau<C: CeremonyCurve>(path: &Path, power: u32, points: &Points<C>) -> Result<()> {
    let sections = PREPARED_LAYOUT.len() as u32;
    let mut w = BinFileWriter::create(path, ptau::PTAU_MAGIC, ptau::PTAU_MAX_VERSION, sections)?;
    for id in PREPARED_LAYOUT {
        w.start_section(id)?;
        match id {
            ptau::S_HEADER => {
                w.write_prime(&C::ID.q_le())?;
                w.write_u32(power)?;
                w.write_u32(power)?;
            }
            ptau::S_CONTRIBUTIONS => w.write_u32(0)?,
            _ => {
                let n = ptau::expected_section_elements(id, power).unwrap_or(0) as usize;
                let raw = (ptau::S_TAU_G1..=ptau::S_BETA_G2).contains(&id);
                let new = if raw { n.min(2) } else { 0 };
                let n = n - new;
                if matches!(
                    id,
                    ptau::S_TAU_G2 | ptau::S_BETA_G2 | ptau::S_LAGRANGE_TAU_G2
                ) {
                    w.write_g2_slice::<C>(&[C::G2Affine::generator(); 2][..new])?;
                    repeat(&points.g2, n, |p| w.write_g2_slice::<C>(p))?;
                } else {
                    w.write_g1_slice::<C>(&[C::G1Affine::generator(); 2][..new])?;
                    repeat(&points.g1, n, |p| w.write_g1_slice::<C>(p))?;
                }
            }
        }
        w.end_section()?;
    }
    Ok(w.finish()?)
}

/// `n` of `points` to `write`, from the start again when they run out.
fn repeat<T, E>(
    points: &[T],
    mut n: usize,
    mut write: impl FnMut(&[T]) -> Result<(), E>,
) -> Result<(), E> {
    while n > 0 {
        let run = &points[..n.min(points.len())];
        write(run)?;
        n -= run.len();
    }
    Ok(())
}

/// Constraints of the circuit on a domain of `2^power`: five eighths of it, a join-split
/// circuit's share.
fn constraints(power: u32) -> usize {
    (5 << power) / 8
}

/// The circuit's wires.
pub fn wires(power: u32) -> usize {
    1 + PUBLIC as usize + constraints(power)
}

/// The terms of constraint `row` in `matrix`, wires ascending, each with its coefficient's
/// place in [`coefficients`]. Every third wire is never in B, so that share of the key's B
/// query is the point at infinity, as it is in circom's circuits.
fn terms(rng: &mut StdRng, n: usize, row: usize, matrix: usize) -> Vec<(u32, usize)> {
    let shared = n / SHARED;
    let rest = TERMS[matrix] - 1;
    let run = shared / rest;
    let wire = |w: usize| (w - usize::from(matrix == B && !in_b(w))) as u32;
    (0..rest)
        .map(|t| {
            let w = wire(t * run + rng.gen_range(0..run));
            (w, rng.gen_range(1..COEFFICIENTS))
        })
        .chain([(wire(shared + row % (n - shared)), 0)])
        .collect()
}

/// B's place in [`TERMS`].
const B: usize = 1;

fn in_b(wire: usize) -> bool {
    wire % 3 != 2
}

/// The distinct coefficients, 1 the first of them.
const COEFFICIENTS: usize = 3000;

fn coefficients<C: CeremonyCurve>() -> Vec<C::ScalarField> {
    let mut c = scalars(COEFFICIENTS);
    c[0] = C::ScalarField::one();
    c
}

/// An r1cs whose key has a domain of `2^power`.
pub fn write_r1cs<C: CeremonyCurve>(path: &Path, power: u32) -> Result<()> {
    let (m, n) = (constraints(power), wires(power));
    let mut rng = StdRng::seed_from_u64(u64::from(power));
    let coefs = coefficients::<C>();
    let mut w = BinFileWriter::create(path, r1cs::R1CS_MAGIC, r1cs::R1CS_MAX_VERSION, 3)?;
    w.start_section(r1cs::S_HEADER)?;
    w.write_prime(&C::ID.r_le())?;
    // Wires, public outputs, public inputs, private inputs, labels, constraints.
    for v in [n as u32, 1, PUBLIC - 1, 1] {
        w.write_u32(v)?;
    }
    w.write_u64(n as u64)?;
    w.write_u32(m as u32)?;
    w.end_section()?;
    w.start_section(r1cs::S_CONSTRAINTS)?;
    for row in 0..m {
        for (matrix, n_terms) in TERMS.into_iter().enumerate() {
            w.write_u32(n_terms as u32)?;
            for (wire, coef) in terms(&mut rng, n, row, matrix) {
                w.write_u32(wire)?;
                w.write_fr_plain::<C>(&coefs[coef])?;
            }
        }
    }
    w.end_section()?;
    w.start_section(r1cs::S_WIRE_TO_LABEL)?;
    for label in 0..n as u64 {
        w.write_u64(label)?;
    }
    w.end_section()?;
    Ok(w.finish()?)
}

/// A key of the same shape as [`write_r1cs`]'s, out of `points` rather than set up, so its
/// size is not bound by what a setup takes. It has the lengths, the matrices and the
/// points at infinity of a real one and proves nothing.
pub fn write_zkey<C: CeremonyCurve>(path: &Path, power: u32, points: &Points<C>) -> Result<()> {
    let (m, n) = (constraints(power), wires(power));
    let (g1, g2) = (&points.g1, &points.g2);
    // Of a delta its one record holds, as a contribution checks.
    let delta = C::ScalarField::from(u64::from(power) + 2);
    let header = Header::<C> {
        n_vars: n as u32,
        n_public: PUBLIC,
        domain_size: 1 << power,
        alpha_g1: g1[0],
        beta_g1: g1[1],
        beta_g2: g2[1],
        gamma_g2: C::G2Affine::generator(),
        delta_g1: (C::G1Affine::generator() * delta).into_affine(),
        delta_g2: (C::G2Affine::generator() * delta).into_affine(),
    };
    let mut w = zkey::create::<C>(path, &header)?;
    let of_b = |w: usize| in_b(w).then_some(w);
    for id in [
        zkey::S_IC,
        zkey::S_COEFFS,
        zkey::S_A,
        zkey::S_B1,
        zkey::S_B2,
        zkey::S_C,
        zkey::S_H,
        zkey::S_MPC_PARAMS,
    ] {
        w.start_section(id)?;
        match id {
            zkey::S_IC => w.write_g1_slice::<C>(&g1[..PUBLIC as usize + 1])?,
            zkey::S_COEFFS => {
                let mut rng = StdRng::seed_from_u64(u64::from(power));
                let coefs: Vec<Vec<u8>> = (coefficients::<C>().iter())
                    .map(write::fr_double_montgomery::<C>)
                    .collect();
                w.write_u32((m * (TERMS[0] + TERMS[B])) as u32)?;
                for row in 0..m {
                    for matrix in 0..2 {
                        for (wire, coef) in terms(&mut rng, n, row, matrix) {
                            w.write_u32(matrix as u32)?;
                            w.write_u32(row as u32)?;
                            w.write_u32(wire)?;
                            w.write_bytes(&coefs[coef])?;
                        }
                    }
                }
            }
            zkey::S_A => w.write_g1_slice::<C>(&g1[..n])?,
            zkey::S_B1 => {
                let b: Vec<_> = (0..n)
                    .map(|i| of_b(i).map_or(AffineRepr::zero(), |i| g1[i]))
                    .collect();
                w.write_g1_slice::<C>(&b)?
            }
            zkey::S_B2 => {
                let b: Vec<_> = (0..n)
                    .map(|i| of_b(i).map_or(AffineRepr::zero(), |i| g2[i]))
                    .collect();
                w.write_g2_slice::<C>(&b)?
            }
            zkey::S_C => w.write_g1_slice::<C>(&g1[..n - PUBLIC as usize - 1])?,
            zkey::S_H => w.write_g1_slice::<C>(&g1[..1 << power])?,
            _ => {
                let record = ZkeyContribution::<C> {
                    delta_after: header.delta_g1,
                    g1_s: g1[0],
                    g1_sx: g1[1],
                    g2_spx: g2[0],
                    transcript: [0; 64],
                    kind: ContributionKind::Contribute,
                    params: Default::default(),
                };
                let mpc = MpcParams::<C> {
                    cs_hash: [0; 64],
                    contributions: vec![record],
                };
                mpc.write(&mut w)?;
            }
        }
        w.end_section()?;
    }
    Ok(w.finish()?)
}

/// A witness for [`write_zkey`]'s key, whose circuit it does not satisfy: a proof of it takes
/// the same work and does not verify. Full-width values, two in five of them distinct, as a
/// join-split circuit's are; a circuit of bits (sha256) gives the MSMs far less to do.
pub fn witness<F: ark_ff::Field + UniformRand>(power: u32) -> Vec<F> {
    let n = wires(power);
    let mut rng = StdRng::seed_from_u64(u64::from(power));
    let values: Vec<F> = scalars(n / 2);
    let mut w: Vec<F> = (0..n)
        .map(|_| values[rng.gen_range(0..values.len())])
        .collect();
    w[0] = F::one();
    w
}

/// A directory of its own, removed when it goes.
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new() -> Result<Self> {
        static MADE: AtomicU32 = AtomicU32::new(0);
        let made = MADE.fetch_add(1, Ordering::Relaxed);
        let dir = format!("snarkrs-speed-{}-{made}", std::process::id());
        let dir = std::env::temp_dir().join(dir);
        std::fs::create_dir_all(&dir)?;
        Ok(Scratch(dir))
    }

    pub fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::{bls12_381::Bls12_381, Bn254};

    fn reads_back<C: CeremonyCurve>() {
        let dir = std::env::temp_dir().join(format!(
            "snarkrs-synth-{}-{}",
            std::process::id(),
            C::ID.snarkjs_name()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let [p, r, z] = ["a.ptau", "a.r1cs", "a.zkey"].map(|f| dir.join(f));
        write_ptau(&p, 8, &Points::<C>::new(4)).unwrap();
        let ptau = ptau::Ptau::<C>::open(&p).unwrap();
        assert!(ptau.is_prepared() && ptau.info().is_complete());
        write_zkey(&z, 8, &Points::<C>::new(8)).unwrap();
        let key = snarkrs_formats::ProvingKey::<C>::load(&z).unwrap();
        assert_eq!((key.n_vars, key.domain_size), (wires(8), 1 << 8));
        let at_infinity = key.b_g2_query.iter().filter(|p| p.is_zero()).count();
        assert_eq!(at_infinity, wires(8) / 3);
        write_r1cs::<C>(&r, 8).unwrap();
        let r1cs = r1cs::R1cs::<C>::open(&r).unwrap();
        assert_eq!(r1cs.header().domain_size(), 1 << 8);
        assert_eq!(r1cs.header().n_vars as usize, wires(8));
        assert_eq!(r1cs.constraints().unwrap().len(), constraints(8));
        assert_eq!(witness::<C::ScalarField>(8).len(), wires(8));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_files_are_what_the_ceremony_reads() {
        reads_back::<Bn254>();
        reads_back::<Bls12_381>();
    }
}
