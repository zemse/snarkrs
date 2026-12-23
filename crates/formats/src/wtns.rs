//! `.wtns` witness file parsing.
//!
//! Unlike the zkey, section 2 holds **plain** little-endian integers, not Montgomery
//! limbs. snarkjs proves it twice over: it lifts the public signals straight out of these
//! bytes with `Scalar.fromRprLE`, and it hands the same bytes to a multiexp whose scalars
//! are read as ordinary integers.
//!
//! One header walk ([`Header::read`]) and one writer ([`wtns_bytes_of`]) serve every
//! reader in the workspace. The readers still accept different files, on purpose: the
//! prover wants 32-byte values on its curve's exact prime and a constant wire of 1, while
//! `wtns export json` and `wtns check` read as loosely as snarkjs does.

use crate::binfile::{self, BinFile, Cursor, FR_BYTES};
use snarkrs_field::wipe::Wiped;
use snarkrs_field::*;

/// `.wtns` magic.
pub const MAGIC: &[u8; 4] = b"wtns";
/// The version circom and snarkjs write, and the highest any reader accepts
/// (`wtns_utils.js:read` opens with `maxVersion = 2`).
pub const VERSION: u32 = 2;
/// Section 1: `n8`, the prime in `n8` bytes, the value count.
pub const S_HEADER: u32 = 1;
/// Section 2: the values, `n8` bytes each, plain little-endian.
pub const S_VALUES: u32 = 2;

/// Section 1 as it is on disk, nothing checked but that it is there to read.
pub struct Header<'a> {
    /// Bytes per value, and per prime.
    pub n8: u32,
    /// The field's prime, `n8` bytes, plain little-endian.
    pub prime: &'a [u8],
    pub n_witness: u32,
    /// Bytes left in section 1 after the count. snarkjs' `endReadSection` refuses any;
    /// the prover never looked.
    pub trailing: usize,
}

impl<'a> Header<'a> {
    pub fn read(file: &'a BinFile) -> Result<Self, super::FormatError> {
        let mut cur = Cursor::new(file.unique_section(S_HEADER)?, S_HEADER);
        let n8 = cur.u32()?;
        let prime = cur.take(n8 as usize)?;
        let n_witness = cur.u32()?;
        Ok(Self {
            n8,
            prime,
            n_witness,
            trailing: cur.remaining(),
        })
    }

    /// The curve whose scalar field the prime is, compared byte for byte.
    pub fn curve(&self) -> Option<CurveId> {
        CurveId::from_r_le(self.prime)
    }
}

/// The `.wtns` snarkjs writes for `w`: version 2, two sections, the field's byte size and
/// prime, then every value as a plain little-endian integer. Byte for byte what
/// circom_runtime's `calculateWTNSBin` builds. Any 32-byte scalar field: BN254's or
/// BLS12-381's, told apart by the prime in the header.
pub fn wtns_bytes_of<F: PrimeField>(w: &[F]) -> Vec<u8> {
    const N8: usize = 32;
    let mut b = Vec::with_capacity(4 * 11 + N8 + N8 * w.len());
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&VERSION.to_le_bytes());
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&S_HEADER.to_le_bytes());
    b.extend_from_slice(&(8 + N8 as u64).to_le_bytes());
    b.extend_from_slice(&(N8 as u32).to_le_bytes());
    b.extend_from_slice(&F::MODULUS.to_bytes_le());
    b.extend_from_slice(&(w.len() as u32).to_le_bytes());
    b.extend_from_slice(&S_VALUES.to_le_bytes());
    b.extend_from_slice(&((N8 * w.len()) as u64).to_le_bytes());
    for x in w {
        b.extend_from_slice(&x.into_bigint().to_bytes_le());
    }
    b
}

/// The full BN254 witness vector `w = (1, public..., private...)`, length `n_vars`.
pub type Witness = WitnessOf<Bn254>;

/// [`Witness`] on curve `C`. The values are zeroed when it drops, on every path, so no
/// holder has to remember to; it reads as a slice through `Deref`.
pub struct WitnessOf<C: Curve>(pub Wiped<C::ScalarField>);

impl<C: Curve> core::ops::Deref for WitnessOf<C> {
    type Target = [C::ScalarField];
    fn deref(&self) -> &[C::ScalarField] {
        &self.0
    }
}

impl<C: Curve> core::ops::DerefMut for WitnessOf<C> {
    fn deref_mut(&mut self) -> &mut [C::ScalarField] {
        &mut self.0
    }
}

/// A witness built in memory, which from here on wipes itself.
impl<C: Curve> From<Vec<C::ScalarField>> for WitnessOf<C> {
    fn from(v: Vec<C::ScalarField>) -> Self {
        Self(v.into())
    }
}

impl<C: Curve> WitnessOf<C> {
    /// Native only; the browser has no filesystem, so it uses [`Witness::from_bytes`].
    #[cfg(not(target_family = "wasm"))]
    pub fn load(path: &std::path::Path) -> Result<Self, super::FormatError> {
        Self::from_binfile(BinFile::open(path, MAGIC, VERSION)?)
    }

    /// A `.wtns` already in memory. The witness is small next to the zkey (4.5 MB at
    /// 140,261 constraints against 94.4 MB), but it is regenerated per proof in the
    /// browser, so it needs the same byte path.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, super::FormatError> {
        Self::from_binfile(BinFile::from_bytes(bytes, MAGIC, VERSION)?)
    }

    /// A `.wtns` already indexed, for a caller that read [`Header`] to pick the curve.
    /// The file's bytes are scrubbed whether or not it decodes.
    pub fn from_binfile(mut file: BinFile) -> Result<Self, super::FormatError> {
        let parsed = Self::decode(&file);
        // Decoded or not, the bytes are the witness, and an owned buffer would otherwise go
        // back to the allocator as it is.
        file.scrub();
        parsed
    }

    fn decode(file: &BinFile) -> Result<Self, super::FormatError> {
        // Both curves' scalars are 32 bytes, so the prime is what tells them apart. The
        // width is refused before the prime is read, so a bogus one never runs off the
        // section.
        let wrong = |found| super::FormatError::WrongCurve {
            expected: C::ID,
            found,
        };
        if Cursor::new(file.unique_section(S_HEADER)?, S_HEADER).u32()? as usize != FR_BYTES {
            return Err(wrong(None));
        }
        let header = Header::read(file)?;
        if header.prime != C::ID.r_le() {
            return Err(wrong(header.curve()));
        }
        let n_witness = header.n_witness as usize;

        let data = file.unique_section(S_VALUES)?;
        binfile::expect_records(data, n_witness, FR_BYTES, S_VALUES)?;
        let values =
            binfile::decode_secret_records(data, FR_BYTES, C::ScalarField::zero(), |_, b| {
                binfile::fr_normal(b, 2)
            })?;

        // w[0] is the constant one wire. Every QAP row and the public-input part of the
        // verifier equation assume it, so a witness that fails here is unusable and the
        // failure is far cheaper to see now than as a proof that does not verify.
        let values = Self::from(values);
        if values.first() != Some(&C::ScalarField::ONE) {
            return Err(super::FormatError::Malformed {
                section: 2,
                reason: "witness[0] is not 1".into(),
            });
        }

        Ok(values)
    }
}
