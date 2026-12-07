//! Groth16 keys and proofs between gnark v0.14 and snarkjs, on BN254 and BLS12-381.
//!
//! * [`proof`]: proofs, public inputs and verifying keys, gnark's binary forms (raw and
//!   compressed) to snarkjs' `proof.json`, `public.json` and `verification_key.json`, and
//!   back. No arithmetic: both libraries verify the same equation over the same points.
//! * [`to_zkey`]: a gnark `WriteDump` proving key, its verifying key and its R1CS to a
//!   `.zkey` that snarkjs' prover, rapidsnark and snarkrs' zkey path prove with.
//! * [`to_gnark`]: a `.zkey` to a gnark `WriteDump` proving key and a verifying key, for a
//!   prover that proves gnark keys from A.w and B.w rows. No gnark R1CS is written, so
//!   gnark's own prover cannot use the result: it solves the circuit from its R1CS.
//!
//! The two keys hold the same toxic waste in the same groups. Everything but the H query
//! carries over point for point, because both libraries number wires the same way (the
//! constant wire, the public wires, the rest) and put constraint `c` on `omega^c` of a
//! domain of the same size. On BN254 it is the same domain, the 2^28-th root of unity
//! squared down. On BLS12-381 it is not: snarkjs' roots are powers of 5 and gnark-crypto's
//! of 7, `omega_gnark = omega_snarkjs^k` for one odd `k` ([`RowMap`]), so gnark's constraint
//! `c` sits on snarkjs' row `k c mod n`. A query point is `sum_c coeff * L_c(tau)` over the
//! roots, so it carries over unchanged as long as the rows move with it: a converted zkey
//! puts gnark's constraint `c` at row `k c` of section 4, and a prover of a converted gnark
//! key takes zkey row `k c` as its row `c` ([`gnark_rows`]). The H query is a change of
//! basis on either curve, written in snarkjs' roots, since `G1.Z` depends on none:
//!
//! * snarkjs' section 9 is `h_i = [L_{2i+1}(tau) / delta]_1` for `i < n`, the Lagrange
//!   polynomials of the `2n`-th roots of unity at their odd points `s omega^i`, with `s`
//!   the primitive `2n`-th root whose square is `omega`.
//! * gnark's `G1.Z` is `Z_j = [tau^j t(tau) / delta]_1` for `j < n - 1`, `t = x^n - 1`,
//!   stored bit-reversed.
//!
//! `x^j t(x)` has degree below `2n` and vanishes on the even points, and `t = -2` on the
//! odd ones, so interpolating it on the `2n` roots gives `Z_j = -2 sum_i (s omega^i)^j h_i`
//! for every `j < n`: a forward DFT of `h` scaled by `-2 s^j`, exact. Inverted, that is
//! `h_i = -1/(2n) sum_j (s omega^i)^-j Z_j`, which needs `Z_{n-1}` and gnark does not keep
//! it. [`basis`] puts zero in its place. The `h'` that gives differs from the true `h` by a
//! multiple of `(s omega^i)^(1-n)`, and against the evaluations `P(s omega^i) = -2 H(s
//! omega^i)` a prover pairs with section 9 that difference contributes a multiple of the
//! sum of `x H(x)` over the coset, which is zero whenever `H` has degree at most `n - 2`
//! (every power `x^1` to `x^(n-1)` sums to zero over it). It always has: every prover
//! builds C as `A * B` on the constraint rows, so `A * B - C` is divisible by `t` with a
//! quotient of degree `n - 2` at most. So the converted section 9 proves exactly what the
//! original key proves, and is still not the section 9 a setup from a ptau would write:
//! `snarkjs zkey verify` against any ptau refuses the converted zkey, and that is expected.

pub mod basis;
pub mod proof;
pub mod to_gnark;
pub mod to_zkey;

use snarkrs_ceremony::CeremonyCurve;
use snarkrs_field::{Curve, DomainOf, Field, One};
use snarkrs_formats::ProvingKeyOf;
use snarkrs_gnark::GnarkCurve;
use snarkrs_gnark_solver::SolverField;

/// A curve both libraries prove on, with what the conversions need of each layer: gnark's
/// encodings, snarkjs' zkey writer and group FFT, and gnark's R1CS over its scalar field.
/// BN254 and BLS12-381.
pub trait ConvertCurve:
    GnarkCurve + CeremonyCurve + snarkrs_field::Pairing<ScalarField: SolverField>
{
    /// [`basis::zkey_h_from_gnark_z`] on this curve.
    fn zkey_h_from_gnark_z(
        z: &[Self::G1Affine],
        fft: &Self::GroupFft<'_>,
    ) -> Result<Vec<Self::G1Affine>, ConvertError>;

    /// [`basis::gnark_z_from_zkey_h`] on this curve.
    fn gnark_z_from_zkey_h(
        h: &[Self::G1Affine],
        fft: &Self::GroupFft<'_>,
    ) -> Result<Vec<Self::G1Affine>, ConvertError>;
}

impl ConvertCurve for snarkrs_field::Bn254 {
    fn zkey_h_from_gnark_z(
        z: &[snarkrs_field::G1Affine],
        fft: &dyn snarkrs_msm::GroupFft,
    ) -> Result<Vec<snarkrs_field::G1Affine>, ConvertError> {
        basis::zkey_h_from_gnark_z(z, fft)
    }

    fn gnark_z_from_zkey_h(
        h: &[snarkrs_field::G1Affine],
        fft: &dyn snarkrs_msm::GroupFft,
    ) -> Result<Vec<snarkrs_field::G1Affine>, ConvertError> {
        basis::gnark_z_from_zkey_h(h, fft)
    }
}

impl ConvertCurve for snarkrs_field::bls12_381::Bls12_381 {
    fn zkey_h_from_gnark_z(
        z: &[Self::G1Affine],
        _: &Self::GroupFft<'_>,
    ) -> Result<Vec<Self::G1Affine>, ConvertError> {
        basis::zkey_h_from_gnark_z_of::<Self>(z)
    }

    fn gnark_z_from_zkey_h(
        h: &[Self::G1Affine],
        _: &Self::GroupFft<'_>,
    ) -> Result<Vec<Self::G1Affine>, ConvertError> {
        basis::gnark_z_from_zkey_h_of::<Self>(h)
    }
}

/// Where gnark's constraint `c` sits among snarkjs' rows on a domain of `n`: row `k c mod
/// n`, with `k` the discrete log of gnark-crypto's generator to snarkjs' base. `k = 1` on
/// BN254, where the two domains are one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowMap {
    k: usize,
    mask: usize,
}

impl RowMap {
    /// The map for a domain of `n` on `C`, `n` a power of two the curve has roots for.
    pub fn new<C: Curve>(n: usize) -> Result<Self, ConvertError> {
        let bad = |e: snarkrs_field::DomainError| mismatch("domain", e.to_string());
        let (s, g) = (
            DomainOf::<C>::new(n).map_err(bad)?,
            DomainOf::<C>::gnark(n).map_err(bad)?,
        );
        if s.size() != n {
            return Err(mismatch("domain", format!("{n} is not a power of two")));
        }
        // Pohlig-Hellman in a group of order 2^m: bit i of k is whether
        // (g / s^(k mod 2^i))^(2^(m-1-i)) is still -1 rather than 1.
        let m = s.log_size();
        let (w, target) = (s.group_gen(), g.group_gen());
        let mut k = 0usize;
        for i in 0..m {
            let mut x = target
                * w.pow([k as u64])
                    .inverse()
                    .expect("a root of unity is a unit");
            for _ in 0..m - 1 - i {
                x.square_in_place();
            }
            if !x.is_one() {
                k |= 1 << i;
            }
        }
        debug_assert_eq!(w.pow([k as u64]), target);
        Ok(Self { k, mask: n - 1 })
    }

    /// The snarkjs row of gnark's constraint `c`.
    #[inline]
    pub fn zkey_row(&self, c: usize) -> usize {
        c.wrapping_mul(self.k) & self.mask
    }

    /// Whether the map is the identity, as it is on BN254.
    pub fn is_identity(&self) -> bool {
        self.k == 1 || self.mask == 0
    }
}
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConvertError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Gnark(#[from] snarkrs_gnark::GnarkError),
    #[error(transparent)]
    Zkey(#[from] snarkrs_formats::ZkeyError),
    #[error(transparent)]
    Ceremony(#[from] snarkrs_ceremony::CeremonyError),
    #[error(transparent)]
    R1cs(#[from] snarkrs_gnark_solver::ReadError),
    #[error(transparent)]
    Accel(#[from] snarkrs_msm::AccelError),
    #[error(transparent)]
    Json(#[from] snarkrs_groth16::json::JsonError),
    /// The inputs do not describe one circuit and one key, or a key this crate cannot
    /// carry over.
    #[error("{what}: {reason}")]
    Mismatch { what: &'static str, reason: String },
}

pub(crate) fn mismatch(what: &'static str, reason: impl Into<String>) -> ConvertError {
    ConvertError::Mismatch {
        what,
        reason: reason.into(),
    }
}

/// `j` with its low `bits` bits reversed: where gnark's bit-reversed `G1.Z` keeps `Z_j`.
pub(crate) fn bitrev(j: usize, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        j.reverse_bits() >> (usize::BITS - bits)
    }
}

/// `A.w` and `B.w` for every row of a zkey's domain from its section 4, in the zkey's row
/// order. Rows past the constraints are zero. [`gnark_rows`] is the order a gnark-style
/// prover of the converted key takes.
pub fn zkey_rows<C: Curve>(
    pk: &ProvingKeyOf<C>,
    witness: &[C::ScalarField],
) -> [Vec<C::ScalarField>; 2] {
    use rayon::prelude::*;
    use snarkrs_formats::Matrix;
    Matrix::BOTH.map(|m| {
        let m = m.index();
        let c = &pk.coeffs;
        (0..pk.domain_size)
            .into_par_iter()
            .map(|row| {
                (c.row_ptr[m][row] as usize..c.row_ptr[m][row + 1] as usize)
                    .map(|k| c.value(m, k) * witness[c.signal[m][k] as usize])
                    .sum()
            })
            .collect()
    })
}

/// [`zkey_rows`] in gnark's order for the key [`to_gnark::gnark_keys_of`] converts `pk` to:
/// the vectors a gnark-style prover of it takes, row `c` being zkey row [`RowMap::zkey_row`]
/// of `c`. The same as [`zkey_rows`] on BN254.
pub fn gnark_rows<C: Curve>(
    pk: &ProvingKeyOf<C>,
    witness: &[C::ScalarField],
) -> Result<[Vec<C::ScalarField>; 2], ConvertError> {
    use rayon::prelude::*;
    let rows = zkey_rows(pk, witness);
    let map = RowMap::new::<C>(pk.domain_size)?;
    if map.is_identity() {
        return Ok(rows);
    }
    Ok(rows.map(|v| {
        (0..v.len())
            .into_par_iter()
            .map(|c| v[map.zkey_row(c)])
            .collect()
    }))
}
