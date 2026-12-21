//! A pure-Rust solver for gnark v0.14 R1CS files over BN254's or BLS12-381's scalar field:
//! given the public and secret inputs,
//! it computes what gnark's `r1cs.Solve` returns as `R1CSSolution{W, A, B}`, the full wire
//! vector and every constraint's `A·w` and `B·w`, bit for bit, with no Go anywhere.
//!
//! - [`GnarkR1cs::read`] parses a file `cs.WriteTo` wrote and checks it once, so that
//!   solving it is straight-line field arithmetic. See [`GnarkR1cs`] for what it proves.
//! - [`Solver`] holds the hints, by gnark's hint ID ([`hint_id`]), with gnark's standard
//!   ones built in, and [`Solver::solve`] runs the levels, each across the rayon pool.
//! - [`sp1`] has SP1's four KoalaBear hints and reads SP1's witness JSON, for SP1's
//!   Groth16 wrap circuit: [`Solver::sp1`] then [`sp1::Witness::assignment`].
//!
//! Only `BlueprintGenericR1C` and `BlueprintGenericHint` instructions are supported, which
//! is everything gnark's R1CS frontend emits; commitments and GKR are refused at read.
//!
//! The types are generic over the scalar field ([`SolverField`]) as `XOf<F>`, and the plain
//! names are BN254's (`GnarkR1cs = GnarkR1csOf<Fr>`). A file names its field and is refused
//! by a reader of the other one. [`sp1`] is BN254 only.

mod cbor;
pub mod hints;
mod intcomp;
mod r1cs;
mod solve;
pub mod sp1;
mod terms;

pub use hints::{hint_id, Hint, HintOf};
pub use r1cs::{GnarkR1cs, GnarkR1csOf};
pub use solve::{Solver, SolverOf};
pub use terms::Term;

use snarkrs_field::wipe::{wipe, Wiped};
use snarkrs_field::{Fr, PrimeField};

/// A scalar field a gnark R1CS can be over: BN254's or BLS12-381's `Fr`, both four
/// Montgomery limbs with `R = 2^256` as gnark's `fr.Element` is, and the branch-free
/// arithmetic of `snarkrs_field`'s raw layer the solver's hot loop runs on.
pub trait SolverField: PrimeField<BigInt = ark_ff::BigInt<4>> {
    type Raw: RawOps;
    /// `ScalarField` as gnark writes it in the R1CS body: r in lowercase hex.
    const R_HEX: &'static str;
    /// The curve, for messages.
    const NAME: &'static str;
    fn to_raw(&self) -> Self::Raw;
    fn from_raw(r: Self::Raw) -> Self;
    /// The element whose Montgomery limbs are `limbs`, which must be below the modulus.
    fn from_montgomery(limbs: ark_ff::BigInt<4>) -> Self;
    /// Its Montgomery limbs, little-endian: gnark's `fr.Element` memory.
    fn montgomery_limbs(&self) -> [u64; 4];
    /// `a * b` by ark's multiply, inlined where the concrete type is known.
    fn field_mul(a: Self, b: Self) -> Self;
}

/// The raw-layer operations the solver needs, as both `RawFr`s spell them.
pub trait RawOps: Copy {
    const ZERO: Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
}

macro_rules! solver_field {
    ($fr:ty, $raw:ty, $hex:literal, $name:literal) => {
        impl RawOps for $raw {
            const ZERO: Self = <$raw>::ZERO;
            #[inline(always)]
            fn add(self, o: Self) -> Self {
                <$raw>::add(self, o)
            }
            #[inline(always)]
            fn sub(self, o: Self) -> Self {
                <$raw>::sub(self, o)
            }
            #[inline(always)]
            fn mul(self, o: Self) -> Self {
                <$raw>::mul(self, o)
            }
        }

        impl SolverField for $fr {
            type Raw = $raw;
            const R_HEX: &'static str = $hex;
            const NAME: &'static str = $name;
            #[inline(always)]
            fn to_raw(&self) -> $raw {
                <$raw>::from_fr(self)
            }
            #[inline(always)]
            fn from_raw(r: $raw) -> Self {
                r.to_fr()
            }
            #[inline(always)]
            fn from_montgomery(limbs: ark_ff::BigInt<4>) -> Self {
                <$fr>::new_unchecked(limbs)
            }
            #[inline(always)]
            fn montgomery_limbs(&self) -> [u64; 4] {
                self.0 .0
            }
            #[inline(always)]
            fn field_mul(a: Self, b: Self) -> Self {
                a * b
            }
        }
    };
}

solver_field!(
    Fr,
    snarkrs_field::raw::RawFr,
    "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001",
    "BN254"
);
solver_field!(
    snarkrs_field::bls12_381::Fr,
    snarkrs_field::bls12_381::raw::RawFr,
    "73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001",
    "BLS12-381"
);

/// A BN254 [`SolutionOf`].
pub type Solution = SolutionOf<Fr>;

/// What gnark's `Solve` returns for an R1CS, less `C`, which the Groth16 prover never reads.
/// Its vectors are zeroed when it drops.
pub struct SolutionOf<F: Copy> {
    /// Every wire: the one wire, public, secret, internal.
    pub w: Vec<F>,
    /// Per constraint, `L·w`.
    pub a: Vec<F>,
    /// Per constraint, `R·w`.
    pub b: Vec<F>,
}

impl<F: Copy> Drop for SolutionOf<F> {
    fn drop(&mut self) {
        for v in [&mut self.w, &mut self.a, &mut self.b] {
            wipe(v);
        }
    }
}

/// The marker gnark-crypto's `unsafe.WriteMarker` writes.
const DUMP_MARKER: u64 = 0xdeadbeef;

impl<F: SolverField> SolutionOf<F> {
    /// The solution as gnark-crypto's `unsafe.WriteMarker` then `unsafe.WriteSlice` of W,
    /// A and B write it: a u64 marker, then each vector as a u64 length and its elements'
    /// Montgomery limbs, little-endian.
    pub fn write_dump(&self, mut out: impl std::io::Write) -> std::io::Result<()> {
        out.write_all(&DUMP_MARKER.to_le_bytes())?;
        let mut buf = Wiped::with_capacity(1 << 20);
        for v in [&self.w, &self.a, &self.b] {
            out.write_all(&(v.len() as u64).to_le_bytes())?;
            for chunk in v.chunks(1 << 15) {
                buf.clear();
                for x in chunk {
                    for limb in x.montgomery_limbs() {
                        buf.extend_from_slice(&limb.to_le_bytes());
                    }
                }
                out.write_all(&buf)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReadError {
    #[error("{context}: {source}")]
    Io {
        context: String,
        source: std::io::Error,
    },
    #[error("gnark {0} is not supported; this reader reads gnark 0.14 files")]
    UnsupportedVersion(String),
    #[error("malformed gnark R1CS {section}: {reason}")]
    Malformed {
        section: &'static str,
        reason: String,
    },
}

impl ReadError {
    pub(crate) fn io(path: &std::path::Path, source: std::io::Error) -> Self {
        ReadError::Io {
            context: format!("reading {}", path.display()),
            source,
        }
    }

    pub(crate) fn malformed(section: &'static str, reason: impl Into<String>) -> Self {
        ReadError::Malformed {
            section,
            reason: reason.into(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SolveError {
    #[error(
        "invalid witness size, got {public} public and {secret} secret, expected {expected_public} and {expected_secret}"
    )]
    WitnessSize {
        public: usize,
        secret: usize,
        expected_public: usize,
        expected_secret: usize,
    },
    #[error("{what} holds {len} elements, {want} expected")]
    BufferSize {
        what: &'static str,
        len: usize,
        want: usize,
    },
    /// gnark's `solver missing hint(s)`, with the names the circuit gives them.
    #[error("solver missing hint(s): {0:?}")]
    MissingHints(Vec<String>),
    /// gnark's `UnsatisfiedConstraintError`. `message` is gnark's `a ⋅ b != c`; gnark
    /// prints a constraint's debug information instead when the circuit carries some.
    #[error("constraint #{constraint} is not satisfied: {message}")]
    Unsatisfied { constraint: usize, message: String },
    #[error("hint {name} ({id}): {message}")]
    Hint {
        id: u32,
        name: String,
        message: String,
    },
}
