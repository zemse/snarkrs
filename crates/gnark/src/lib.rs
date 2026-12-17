//! gnark v0.14.0 Groth16 files on BN254 and BLS12-381: the proving key `WriteDump`, the
//! verifying key `WriteTo`, and the witness dump agreed for SP1 (`unsafe.WriteMarker`, then
//! `unsafe.WriteSlice` of W, A.w and B.w).
//!
//! The types are generic over [`GnarkCurve`] as `XOf<C>`, and the plain names are BN254's
//! (`GnarkProvingKey = GnarkProvingKeyOf<Bn254>`), as in `snarkrs-formats`. Free functions
//! whose curve their arguments do not name have an `_of::<C>` twin. [`GnarkDumpOf`], the
//! streaming reader the CUDA prover uses, is generic too.
//!
//! gnark writes two unrelated encodings, and every reader here has to know which one it is
//! looking at:
//!
//! * **Encoder points** (`curve.Encoder`, the dump's five header points, the verifying key,
//!   the proof) are canonical big-endian coordinates, `X` then `Y`, and for G2 `A1` before
//!   `A0`, 32 bytes a coordinate on BN254 and 48 on BLS12-381. The top bits of the first
//!   byte are a flag. BN254 has two: `00` uncompressed, `01` compressed infinity, `10` and
//!   `11` compressed with the lexicographically smaller and larger `Y`. BLS12-381 has
//!   three, the zcash layout: `000` uncompressed, `010` uncompressed infinity, `100` and
//!   `101` compressed smaller and larger, `110` compressed infinity. Decoded with
//!   [`encoded_g1_of`] and [`encoded_g2_of`].
//! * **Dumped slices** (`unsafe.WriteSlice`) are a `u64` little-endian length and then the
//!   slice's memory verbatim: `fp.Element` is four (BN254) or six (BLS12-381) Montgomery
//!   limbs, little-endian, `fr.Element` four on both, and a G2 coordinate is `A0` before
//!   `A1`. That is the layout snarkjs writes for zkey points, so
//!   [`snarkrs_formats::binfile::g1_of`] and `g2_of` decode it unchanged, the point at
//!   infinity being `(0, 0)` in both.
//!
//! BLS12-381's G1 and G2 both have cofactors, so every point read from a gnark file is
//! checked in the prime-order subgroup before any GLV code sees it: the bulk queries by
//! the batched check of `snarkrs_field::bls12_381::subgroup`, the few encoder points one by
//! one, as gnark's own decoder does.
//!
//! Every length in either encoding is bounded by the bytes actually present before
//! anything is allocated from it. gnark's own `unsafe.ReadSlice` allocates whatever the
//! length says, which is the CVE-2024-50354 class the zkey loader guards against too.

pub mod pk;
pub mod proof;
pub mod vk;
pub mod witness;

pub use pk::{GnarkDump, GnarkDumpOf, GnarkProvingKey, GnarkProvingKeyOf, Query};
pub use vk::{GnarkVerifyingKey, GnarkVerifyingKeyOf};
pub use witness::{GnarkWitness, GnarkWitnessOf};

use ark_ec::short_weierstrass::SWCurveConfig;
use ark_ff::Fp2;
use snarkrs_field::*;
use snarkrs_formats::binfile::bigint;
use snarkrs_groth16::Groth16Curve;

/// What gnark writes differently on each curve: the coordinate width and the encoder's
/// flag bits. Implemented for BN254 and BLS12-381, the two curves snarkrs proves on.
pub trait GnarkCurve: Groth16Curve {
    /// Bytes of one encoded coordinate, gnark-crypto's `fp.Bytes`.
    const FP_BYTES: usize;
    /// The flag bits of an encoder point's first byte.
    const FLAG_MASK: u8;
    const UNCOMPRESSED: u8;
    /// `RawBytes` of the point at infinity. BN254 writes an uncompressed `(0, 0)`, so this is
    /// [`Self::UNCOMPRESSED`] there; BLS12-381 flags it.
    const UNCOMPRESSED_INFINITY: u8;
    const COMPRESSED_INFINITY: u8;
    const COMPRESSED_SMALLEST: u8;
    const COMPRESSED_LARGEST: u8;
    /// gnark-crypto's `GeneratorFullMultiplicativeGroup`, the `FrMultiplicativeGen` every
    /// domain records.
    const FR_MULTIPLICATIVE_GEN: u64;
}

impl GnarkCurve for Bn254 {
    const FP_BYTES: usize = 32;
    const FLAG_MASK: u8 = 0b11 << 6;
    const UNCOMPRESSED: u8 = 0b00 << 6;
    const UNCOMPRESSED_INFINITY: u8 = 0b00 << 6;
    const COMPRESSED_INFINITY: u8 = 0b01 << 6;
    const COMPRESSED_SMALLEST: u8 = 0b10 << 6;
    const COMPRESSED_LARGEST: u8 = 0b11 << 6;
    const FR_MULTIPLICATIVE_GEN: u64 = 5;
}

impl GnarkCurve for bls12_381::Bls12_381 {
    const FP_BYTES: usize = 48;
    const FLAG_MASK: u8 = 0b111 << 5;
    const UNCOMPRESSED: u8 = 0b000 << 5;
    const UNCOMPRESSED_INFINITY: u8 = 0b010 << 5;
    const COMPRESSED_INFINITY: u8 = 0b110 << 5;
    const COMPRESSED_SMALLEST: u8 = 0b100 << 5;
    const COMPRESSED_LARGEST: u8 = 0b101 << 5;
    const FR_MULTIPLICATIVE_GEN: u64 = 7;
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GnarkError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The first eight bytes of a dump. gnark writes `0xdeadbeef` as a native `u64`, so a
    /// mismatch is either not a dump or one written on a big-endian machine.
    #[error("not a little-endian gnark dump (marker {0:02x?})")]
    BadMarker([u8; 8]),
    #[error("malformed {part}: {reason}")]
    Malformed { part: &'static str, reason: String },
    /// BSB22 commitments (`api.Commit`) add a Pedersen key and a proof element this crate
    /// has no prover for.
    #[error("{part} has {count} commitment keys; gnark's BSB22 commitments are not supported")]
    Commitments { part: &'static str, count: u64 },
    #[error("{part}: {reason}")]
    Mismatch { part: &'static str, reason: String },
}

/// The marker `unsafe.WriteMarker` writes: `0xdeadbeef` as a little-endian `u64`.
pub const DUMP_MARKER: [u8; 8] = 0xdead_beef_u64.to_le_bytes();

/// Bytes of one dumped `fr.Element`.
pub const FR_BYTES: usize = 32;

/// A forward-only reader over a gnark file, so each parse reads like gnark's own.
pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    part: &'static str,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8], part: &'static str) -> Self {
        Self { data, pos: 0, part }
    }

    /// Name what the bytes that follow belong to, for the error messages.
    pub(crate) fn part(&mut self, part: &'static str) {
        self.part = part;
    }

    pub(crate) fn bad(&self, reason: String) -> GnarkError {
        GnarkError::Malformed {
            part: self.part,
            reason,
        }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], GnarkError> {
        let left = self.remaining();
        if n > left {
            return Err(self.bad(format!(
                "wanted {n} bytes at offset {}, only {left} left",
                self.pos
            )));
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub(crate) fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    pub(crate) fn u8(&mut self) -> Result<u8, GnarkError> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u32_be(&mut self) -> Result<u32, GnarkError> {
        Ok(u32::from_be_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    pub(crate) fn u64_be(&mut self) -> Result<u64, GnarkError> {
        Ok(u64::from_be_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    pub(crate) fn u64_le(&mut self) -> Result<u64, GnarkError> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    pub(crate) fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// `n` records of `stride` bytes, refused unless every one of them is present. The
    /// length is the file's to claim, so the product is checked rather than trusted.
    pub(crate) fn records(&mut self, n: u64, stride: usize) -> Result<&'a [u8], GnarkError> {
        let bytes = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(stride))
            .filter(|&b| b <= self.remaining())
            .ok_or_else(|| {
                self.bad(format!(
                    "{n} records of {stride} bytes, only {} bytes left",
                    self.remaining()
                ))
            })?;
        self.take(bytes)
    }

    /// An `unsafe.WriteSlice`: a little-endian `u64` count, then `count * stride` bytes.
    pub(crate) fn dumped_slice(&mut self, stride: usize) -> Result<&'a [u8], GnarkError> {
        let n = self.u64_le()?;
        self.records(n, stride)
    }

    pub(crate) fn finish(self) -> Result<(), GnarkError> {
        if self.remaining() != 0 {
            return Err(self.bad(format!("{} trailing bytes", self.remaining())));
        }
        Ok(())
    }
}

/// Bytes of a compressed and an uncompressed encoder G1 point on BN254. G2 is twice each.
/// [`g1_compressed`] and kin give them on any curve.
pub const G1_COMPRESSED: usize = 32;
pub const G1_UNCOMPRESSED: usize = 64;
pub const G2_COMPRESSED: usize = 64;
pub const G2_UNCOMPRESSED: usize = 128;

/// Bytes of a compressed encoder G1 point on `C`.
pub const fn g1_compressed<C: GnarkCurve>() -> usize {
    C::FP_BYTES
}

/// Bytes of an uncompressed encoder G1 point on `C`.
pub const fn g1_uncompressed<C: GnarkCurve>() -> usize {
    2 * C::FP_BYTES
}

/// Bytes of a compressed encoder G2 point on `C`.
pub const fn g2_compressed<C: GnarkCurve>() -> usize {
    2 * C::FP_BYTES
}

/// Bytes of an uncompressed encoder G2 point on `C`.
pub const fn g2_uncompressed<C: GnarkCurve>() -> usize {
    4 * C::FP_BYTES
}

/// A canonical big-endian base-field element of `C::FP_BYTES`, refused at or above the
/// modulus as gnark's `SetBytesCanonical` refuses it.
fn fq_be<C: GnarkCurve>(b: &[u8]) -> Option<C::BaseField> {
    let b = &b[..C::FP_BYTES];
    // Equal-length big-endian byte strings order as the integers they spell.
    if b >= &C::BaseField::MODULUS.to_bytes_be()[..] {
        return None;
    }
    Some(C::BaseField::from_be_bytes_mod_order(b))
}

/// A canonical big-endian scalar.
pub(crate) fn fr_be<C: Curve>(b: &[u8]) -> Option<C::ScalarField> {
    let mut le = [0u8; 32];
    le.copy_from_slice(&b[..32]);
    le.reverse();
    C::ScalarField::from_bigint(bigint(&le))
}

/// `x` as gnark writes a coordinate, `C::FP_BYTES` big-endian, into `out`.
fn fq_to_be<C: GnarkCurve>(x: &C::BaseField, out: &mut [u8]) {
    out[..C::FP_BYTES].copy_from_slice(&x.into_bigint().to_bytes_be());
}

/// gnark's `LexicographicallyLargest`: above `(q - 1) / 2` as an integer.
fn fq_largest<F: PrimeField>(y: &F) -> bool {
    y.into_bigint() > F::MODULUS_MINUS_ONE_DIV_TWO
}

/// gnark's `E2.LexicographicallyLargest`: decided by `A1`, or by `A0` when `A1` is zero.
fn fq2_largest<P: ark_ff::Fp2Config>(y: &Fp2<P>) -> bool
where
    P::Fp: PrimeField,
{
    if y.c1.is_zero() {
        fq_largest(&y.c0)
    } else {
        fq_largest(&y.c1)
    }
}

/// How many bytes the encoder point starting with `first` takes on `C`, given its
/// compressed length.
pub(crate) fn encoded_len<C: GnarkCurve>(first: u8, compressed: usize) -> usize {
    let flag = first & C::FLAG_MASK;
    if flag == C::UNCOMPRESSED || flag == C::UNCOMPRESSED_INFINITY {
        2 * compressed
    } else {
        compressed
    }
}

/// [`encoded_g1_of`] on BN254.
pub fn encoded_g1(b: &[u8]) -> Result<G1Affine, String> {
    encoded_g1_of::<Bn254>(b)
}

/// [`encoded_g2_of`] on BN254.
pub fn encoded_g2(b: &[u8]) -> Result<G2Affine, String> {
    encoded_g2_of::<Bn254>(b)
}

/// The flag of an encoder point, the first coordinate's bytes with it cleared, and an
/// error for a flag no gnark encoder writes (BLS12-381's `001`, `011` and `111`).
fn flag_and_first<C: GnarkCurve>(b: &[u8]) -> Result<(u8, [u8; 48]), String> {
    let flag = b[0] & C::FLAG_MASK;
    if ![
        C::UNCOMPRESSED,
        C::UNCOMPRESSED_INFINITY,
        C::COMPRESSED_INFINITY,
        C::COMPRESSED_SMALLEST,
        C::COMPRESSED_LARGEST,
    ]
    .contains(&flag)
    {
        return Err(format!("flag bits {flag:#04x} are not a gnark encoding"));
    }
    let mut first = [0u8; 48];
    first[..C::FP_BYTES].copy_from_slice(&b[..C::FP_BYTES]);
    first[0] &= !C::FLAG_MASK;
    Ok((flag, first))
}

/// One encoder G1 point on `C`, compressed or not, checked on the curve and, on a curve
/// with a G1 cofactor, in the prime-order subgroup. BN254 G1 has cofactor 1, so on the
/// curve is in the subgroup. `b` must be exactly the length [`encoded_len`] gives.
pub fn encoded_g1_of<C: GnarkCurve>(b: &[u8]) -> Result<C::G1Affine, String> {
    let n = C::FP_BYTES;
    let (flag, x_bytes) = flag_and_first::<C>(b)?;
    let p = if flag == C::UNCOMPRESSED_INFINITY && flag != C::UNCOMPRESSED {
        if x_bytes[..n].iter().chain(&b[n..2 * n]).any(|&v| v != 0) {
            return Err("uncompressed infinity with nonzero bytes".into());
        }
        return Ok(C::G1Affine::identity());
    } else if flag == C::UNCOMPRESSED {
        if b.iter().all(|&v| v == 0) {
            return Ok(C::G1Affine::identity());
        }
        let (x, y) = (fq_be::<C>(&x_bytes), fq_be::<C>(&b[n..2 * n]));
        let (Some(x), Some(y)) = (x, y) else {
            return Err("coordinate is not below the base-field modulus".into());
        };
        let p = C::G1Affine::new_unchecked(x, y);
        if !p.is_on_curve() {
            return Err("point is not on the curve".into());
        }
        p
    } else if flag == C::COMPRESSED_INFINITY {
        if x_bytes[..n].iter().any(|&v| v != 0) {
            return Err("compressed infinity with nonzero bytes".into());
        }
        return Ok(C::G1Affine::identity());
    } else {
        let x = fq_be::<C>(&x_bytes).ok_or("x is not below the base-field modulus")?;
        let y2 = x.square() * x + C::G1Config::COEFF_B;
        let mut y = y2.sqrt().ok_or("x is not the abscissa of a curve point")?;
        if fq_largest(&y) != (flag == C::COMPRESSED_LARGEST) {
            y = -y;
        }
        C::G1Affine::new_unchecked(x, y)
    };
    if !C::G1_COFACTOR_ONE && !p.is_in_correct_subgroup_assuming_on_curve() {
        return Err("point is not in the prime-order subgroup".into());
    }
    Ok(p)
}

/// One encoder G2 point on `C`, compressed or not, checked on the curve and in the
/// prime-order subgroup, which gnark's own decoder checks too.
pub fn encoded_g2_of<C: GnarkCurve>(b: &[u8]) -> Result<C::G2Affine, String> {
    let n = C::FP_BYTES;
    let (flag, x1_bytes) = flag_and_first::<C>(b)?;
    let p = if flag == C::UNCOMPRESSED_INFINITY && flag != C::UNCOMPRESSED {
        if x1_bytes[..n].iter().chain(&b[n..4 * n]).any(|&v| v != 0) {
            return Err("uncompressed infinity with nonzero bytes".into());
        }
        return Ok(C::G2Affine::identity());
    } else if flag == C::UNCOMPRESSED {
        if b.iter().all(|&v| v == 0) {
            return Ok(C::G2Affine::identity());
        }
        let coords = [
            &x1_bytes[..n],
            &b[n..2 * n],
            &b[2 * n..3 * n],
            &b[3 * n..4 * n],
        ]
        .map(fq_be::<C>);
        let [Some(x1), Some(x0), Some(y1), Some(y0)] = coords else {
            return Err("coordinate is not below the base-field modulus".into());
        };
        let p = C::G2Affine::new_unchecked(Fp2::new(x0, x1), Fp2::new(y0, y1));
        if !p.is_on_curve() {
            return Err("point is not on the curve".into());
        }
        p
    } else if flag == C::COMPRESSED_INFINITY {
        if x1_bytes[..n].iter().chain(&b[n..2 * n]).any(|&v| v != 0) {
            return Err("compressed infinity with nonzero bytes".into());
        }
        return Ok(C::G2Affine::identity());
    } else {
        let (x1, x0) = (fq_be::<C>(&x1_bytes), fq_be::<C>(&b[n..2 * n]));
        let (Some(x1), Some(x0)) = (x1, x0) else {
            return Err("x is not below the base-field modulus".into());
        };
        let x = Fp2::new(x0, x1);
        let y2 = x.square() * x + C::G2Config::COEFF_B;
        let mut y = y2.sqrt().ok_or("x is not the abscissa of a curve point")?;
        if fq2_largest(&y) != (flag == C::COMPRESSED_LARGEST) {
            y = -y;
        }
        C::G2Affine::new_unchecked(x, y)
    };
    if !p.is_in_correct_subgroup_assuming_on_curve() {
        return Err("point is not in the prime-order subgroup".into());
    }
    Ok(p)
}

/// [`raw_g1_of`] on BN254.
pub fn raw_g1(p: &G1Affine) -> [u8; G1_UNCOMPRESSED] {
    raw_g1_of::<Bn254>(p).try_into().expect("64 bytes")
}

/// [`raw_g2_of`] on BN254.
pub fn raw_g2(p: &G2Affine) -> [u8; G2_UNCOMPRESSED] {
    raw_g2_of::<Bn254>(p).try_into().expect("128 bytes")
}

/// `p` as gnark's `RawBytes` on `C`: uncompressed, and for infinity all zero but the
/// curve's uncompressed-infinity flag.
pub fn raw_g1_of<C: GnarkCurve>(p: &C::G1Affine) -> Vec<u8> {
    let n = C::FP_BYTES;
    let mut out = vec![0u8; 2 * n];
    if p.infinity {
        out[0] = C::UNCOMPRESSED_INFINITY;
    } else {
        fq_to_be::<C>(&p.x, &mut out[..n]);
        fq_to_be::<C>(&p.y, &mut out[n..]);
    }
    out
}

/// `p` as gnark's `RawBytes` on `C`: `X.A1, X.A0, Y.A1, Y.A0`, and for infinity all zero
/// but the curve's uncompressed-infinity flag.
pub fn raw_g2_of<C: GnarkCurve>(p: &C::G2Affine) -> Vec<u8> {
    let n = C::FP_BYTES;
    let mut out = vec![0u8; 4 * n];
    if p.infinity {
        out[0] = C::UNCOMPRESSED_INFINITY;
    } else {
        for (i, c) in [p.x.c1, p.x.c0, p.y.c1, p.y.c0].iter().enumerate() {
            fq_to_be::<C>(c, &mut out[n * i..n * (i + 1)]);
        }
    }
    out
}

/// `p` as gnark's compressed `Bytes` on `C`.
pub fn compressed_g1_of<C: GnarkCurve>(p: &C::G1Affine) -> Vec<u8> {
    let n = C::FP_BYTES;
    let mut out = vec![0u8; n];
    if p.infinity {
        out[0] = C::COMPRESSED_INFINITY;
        return out;
    }
    fq_to_be::<C>(&p.x, &mut out);
    out[0] |= if fq_largest(&p.y) {
        C::COMPRESSED_LARGEST
    } else {
        C::COMPRESSED_SMALLEST
    };
    out
}

/// `p` as gnark's compressed `Bytes` on `C`: `X.A1, X.A0`, flagged.
pub fn compressed_g2_of<C: GnarkCurve>(p: &C::G2Affine) -> Vec<u8> {
    let n = C::FP_BYTES;
    let mut out = vec![0u8; 2 * n];
    if p.infinity {
        out[0] = C::COMPRESSED_INFINITY;
        return out;
    }
    fq_to_be::<C>(&p.x.c1, &mut out[..n]);
    fq_to_be::<C>(&p.x.c0, &mut out[n..]);
    out[0] |= if fq2_largest(&p.y) {
        C::COMPRESSED_LARGEST
    } else {
        C::COMPRESSED_SMALLEST
    };
    out
}

impl Reader<'_> {
    /// One encoder G1 point on `C`, whichever form its flag says.
    pub(crate) fn g1<C: GnarkCurve>(&mut self, what: &str) -> Result<C::G1Affine, GnarkError> {
        let first = self
            .peek()
            .ok_or_else(|| self.bad(format!("{what}: no bytes left")))?;
        let b = self.take(encoded_len::<C>(first, g1_compressed::<C>()))?;
        encoded_g1_of::<C>(b).map_err(|e| self.bad(format!("{what}: {e}")))
    }

    /// One encoder G2 point on `C`, whichever form its flag says.
    pub(crate) fn g2<C: GnarkCurve>(&mut self, what: &str) -> Result<C::G2Affine, GnarkError> {
        let first = self
            .peek()
            .ok_or_else(|| self.bad(format!("{what}: no bytes left")))?;
        let b = self.take(encoded_len::<C>(first, g2_compressed::<C>()))?;
        encoded_g2_of::<C>(b).map_err(|e| self.bad(format!("{what}: {e}")))
    }
}

/// A header point that every honest setup makes finite and valid. The zkey loader refuses
/// the same six for the same reason: a zeroed `beta` or `delta` switches zero knowledge
/// off without any verifier noticing. See `snarkrs_formats::ProvingKey::load`.
pub(crate) fn check_header_g1<C: Curve>(
    p: &C::G1Affine,
    part: &'static str,
    what: &str,
) -> Result<(), GnarkError> {
    if p.infinity {
        return Err(GnarkError::Malformed {
            part,
            reason: format!(
                "{what} is the point at infinity, which no honest setup produces; \
                 this key cannot provide zero knowledge"
            ),
        });
    }
    if !(p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve()) {
        return Err(GnarkError::Malformed {
            part,
            reason: format!("{what} is not a valid G1 point"),
        });
    }
    Ok(())
}

/// [`check_header_g1`] for G2.
pub(crate) fn check_header_g2<C: Curve>(
    p: &C::G2Affine,
    part: &'static str,
    what: &str,
) -> Result<(), GnarkError> {
    if p.infinity {
        return Err(GnarkError::Malformed {
            part,
            reason: format!(
                "{what} is the point at infinity, which no honest setup produces; \
                 this key cannot provide zero knowledge"
            ),
        });
    }
    if !(p.is_on_curve() && p.is_in_correct_subgroup_assuming_on_curve()) {
        return Err(GnarkError::Malformed {
            part,
            reason: format!("{what} is not a valid G2 point"),
        });
    }
    Ok(())
}

/// Prove `witness` against a circuit prepared from [`GnarkProvingKey::into_proving_key`],
/// and check the proof against the circuit's verifying key before returning it, as
/// `snarkrs_groth16::prove::prove` does. [`proof::write_proof`] writes it for gnark.
///
/// The CPU backends prove a gnark key (BN254's `cpu`, BLS12-381's `bls-cpu`), CUDA on
/// BN254, and Metal, CUDA and wgpu on BLS12-381; every other backend refuses it.
pub fn prove<C: Groth16Curve, R: ark_std::rand::RngCore + ark_std::rand::CryptoRng>(
    circuit: &dyn snarkrs_groth16::PreparedCircuit<C>,
    witness: &GnarkWitnessOf<'_, C>,
    rng: &mut R,
    timings: &mut snarkrs_groth16::StageTimings,
) -> Result<snarkrs_groth16::ProofOf<C>, snarkrs_groth16::ProveError> {
    snarkrs_groth16::prove::prove_from_rows(
        circuit,
        witness.w(),
        witness.aw(),
        witness.bw(),
        rng,
        timings,
    )
}

/// The whole of a file, mapped. Native only, like every path-taking loader in snarkrs.
pub(crate) fn map(path: &std::path::Path) -> Result<memmap2::Mmap, GnarkError> {
    let file = std::fs::File::open(path)?;
    // Safety: only shared slices of the mapping are handed out, and none outlives it. A
    // concurrent truncation of the file would be UB, the standard caveat of mmap on any
    // key file, as in `snarkrs_formats::binfile::BinFile::open`.
    Ok(unsafe { memmap2::Mmap::map(&file)? })
}

#[cfg(test)]
mod tests;
