//! The groth16 `.zkey` layout and its section 2 header, read and written here so every
//! crate that opens a zkey (the prover's loader, the JSON exports, the ceremony, gnark-convert)
//! agrees on one definition.
//!
//! Section ids are listed in id order, which is not the order a fresh zkey writes them
//! (`1, 2, 4, 3, 9, 8, 5, 6, 7, 10`, `zkey_new.js:76-168`).

use crate::binfile::{self, BinFile, Cursor};
use crate::{Blinding, FormatError};
use snarkrs_field::*;

/// `.zkey` magic.
pub const MAGIC: &[u8; 4] = b"zkey";
/// The version every snarkjs writer emits, and this workspace's.
pub const VERSION: u32 = 1;
/// Both readers in `zkey_verify_frominit.js` pass a max version of 2 while every writer
/// emits 1, so 1 and 2 are both acceptable on read.
pub const MAX_VERSION: u32 = 2;

pub const S_PROTOCOL: u32 = 1;
pub const S_HEADER: u32 = 2;
pub const S_IC: u32 = 3;
pub const S_COEFFS: u32 = 4;
pub const S_A: u32 = 5;
pub const S_B1: u32 = 6;
pub const S_B2: u32 = 7;
pub const S_C: u32 = 8;
pub const S_H: u32 = 9;
pub const S_MPC_PARAMS: u32 = 10;

/// Sections a groth16 zkey holds, and the number `createBinFile` declares
/// (`zkey_new.js:49`).
pub const SECTIONS: u32 = 10;

/// snarkjs' groth16 protocol id, section 1 (`zkey_constants.js:3`).
pub const PROTOCOL_GROTH16: u32 = 1;

/// Section 1 holds one u32 and nothing else. Checked before the header, because a plonk
/// or fflonk zkey has a different section 2 that would otherwise parse far enough to give
/// a confusing error.
pub fn check_protocol(file: &BinFile) -> Result<(), FormatError> {
    let id = Cursor::new(file.unique_section(S_PROTOCOL)?, S_PROTOCOL).u32()?;
    if id != PROTOCOL_GROTH16 {
        return Err(FormatError::UnsupportedProtocol(id));
    }
    Ok(())
}

/// Where [`Header::write`] puts section 2: the ceremony's container writer, or a buffer.
pub trait SectionWrite {
    type Error;
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
}

impl SectionWrite for Vec<u8> {
    type Error = std::convert::Infallible;
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        self.extend_from_slice(bytes);
        Ok(())
    }
}

/// zkey section 2, the groth16 header, on BN254.
pub type Groth16Header = Header<Bn254>;

/// zkey section 2, the groth16 header.
///
/// Point order is `alpha1, beta1, beta2, gamma2, delta1, delta2`. The comment block at
/// `zkey_utils.js:24-37` lists `alpha1, beta1, delta1, beta2, gamma2, delta2` and is
/// simply wrong; both writers (`zkey_new.js:102-129`, `zkey_utils.js:82-87`) and the
/// reader (`zkey_utils.js:249-254`) agree with the order here.
///
/// In a freshly generated zkey `gamma_g2`, `delta_g1` and `delta_g2` are the plain
/// generators: setup performs no division, and `zkey contribute` is what later scales
/// them (`zkey_contribute.js:63-64`).
#[derive(Clone, Debug)]
pub struct Header<C: Curve> {
    pub n_vars: u32,
    /// `nOutputs + nPubInputs`, so the constant ONE signal is excluded.
    pub n_public: u32,
    pub domain_size: u32,
    pub alpha_g1: C::G1Affine,
    pub beta_g1: C::G1Affine,
    pub beta_g2: C::G2Affine,
    pub gamma_g2: C::G2Affine,
    pub delta_g1: C::G1Affine,
    pub delta_g2: C::G2Affine,
}

impl Header<Bn254> {
    /// Bytes of section 2 on BN254: `4 + 32 + 4 + 32 + 12` of scalars, then `3*sG1 +
    /// 3*sG2` of points.
    pub const BYTES: usize = 84 + 3 * binfile::G1_BYTES + 3 * binfile::G2_BYTES;
}

impl<C: Curve> Header<C> {
    /// Bytes of section 2 on `C`: [`Header::BYTES`] with `C`'s widths.
    pub fn bytes() -> usize {
        12 + C::N8Q + C::N8R + 12 + 3 * 2 * C::N8Q + 3 * 4 * C::N8Q
    }

    /// Parse section 2, rejecting a `q` or `r` that is not `C`'s, counts that do not fit
    /// together, a domain that is not a power of two, and any of the six points off the
    /// curve or outside the prime-order subgroup.
    pub fn read(section: &[u8]) -> Result<Self, FormatError> {
        let mut cur = Cursor::new(section, S_HEADER);
        crate::check_modulus::<C>(&mut cur, crate::Modulus::Q)?;
        crate::check_modulus::<C>(&mut cur, crate::Modulus::R)?;
        let n_vars = cur.u32()?;
        let n_public = cur.u32()?;
        let domain_size = cur.u32()?;
        let malformed = |reason: String| FormatError::Malformed {
            section: S_HEADER,
            reason,
        };
        // The three counts are the only header fields anything computes with, and both
        // expressions `zkey verify` builds from them underflow on a hostile file:
        // `SG1 * (n_vars - n_public - 1)` for the L section length, and
        // `coeffs[domain_size - 1] = 0` in the H check. Debug panics on the subtraction and
        // release wraps to `usize::MAX` and panics on the index, so a verifier - the one
        // component that owes its caller an `Err` on hostile input - aborts in both
        // profiles. Checked here so every reader of section 2 gets it, the vkey export's
        // `n_public + 1` included.
        let n_ic = n_public
            .checked_add(1)
            .ok_or_else(|| malformed(format!("n_public {n_public} is impossibly large")))?;
        if n_vars < n_ic {
            return Err(malformed(format!(
                "n_vars {n_vars} does not cover 1 + n_public {n_public}"
            )));
        }
        // `zkey_new.js:199` only ever writes `1 << cirPower`, and the H check evaluates on
        // a domain of exactly this size. Zero is not a power of two, so it is this test.
        if !domain_size.is_power_of_two() {
            return Err(malformed(format!(
                "domain size {domain_size} is not a power of two"
            )));
        }
        let (g1, g2) = (2 * C::N8Q, 4 * C::N8Q);
        let alpha_g1 = binfile::g1::<C>(cur.take(g1)?)?;
        let beta_g1 = binfile::g1::<C>(cur.take(g1)?)?;
        let beta_g2 = binfile::g2::<C>(cur.take(g2)?)?;
        let gamma_g2 = binfile::g2::<C>(cur.take(g2)?)?;
        let delta_g1 = binfile::g1::<C>(cur.take(g1)?)?;
        let delta_g2 = binfile::g2::<C>(cur.take(g2)?)?;
        for (p, what) in [
            (&alpha_g1, "alpha_g1"),
            (&beta_g1, "beta_g1"),
            (&delta_g1, "delta_g1"),
        ] {
            crate::check_g1::<C>(p, S_HEADER, what)?;
        }
        for (p, what) in [
            (&beta_g2, "beta_g2"),
            (&gamma_g2, "gamma_g2"),
            (&delta_g2, "delta_g2"),
        ] {
            crate::check_g2::<C>(p, S_HEADER, what)?;
        }
        if cur.remaining() != 0 {
            return Err(malformed(format!(
                "{} bytes left after the header",
                cur.remaining()
            )));
        }
        Ok(Self {
            n_vars,
            n_public,
            domain_size,
            alpha_g1,
            beta_g1,
            beta_g2,
            gamma_g2,
            delta_g1,
            delta_g2,
        })
    }

    /// Refuse a key with `gamma_g2 == delta_g2`, which is what a key with no phase-2
    /// contribution looks like, before a verifier is exported from it. Reading such a header
    /// is fine: setup writes one and `zkey contribute` reads it.
    pub(crate) fn check_blinded(&self) -> Result<(), FormatError> {
        if self.gamma_g2 == self.delta_g2 {
            return Err(crate::unblinded_export_error());
        }
        Ok(())
    }

    /// Section 2's body as it is written: both primes, the three counts, the six points in
    /// the stored Montgomery form.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::bytes());
        for prime in [C::ID.q_le(), C::ID.r_le()] {
            out.extend_from_slice(&(prime.len() as u32).to_le_bytes());
            out.extend_from_slice(&prime);
        }
        for v in [self.n_vars, self.n_public, self.domain_size] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let (g1, g2) = (2 * C::N8Q, 4 * C::N8Q);
        let mut point = |write: &dyn Fn(&mut [u8]), n: usize| {
            let at = out.len();
            out.resize(at + n, 0);
            write(&mut out[at..]);
        };
        point(&|o| binfile::g1_lem_into::<C>(&self.alpha_g1, o), g1);
        point(&|o| binfile::g1_lem_into::<C>(&self.beta_g1, o), g1);
        point(&|o| binfile::g2_lem_into::<C>(&self.beta_g2, o), g2);
        point(&|o| binfile::g2_lem_into::<C>(&self.gamma_g2, o), g2);
        point(&|o| binfile::g1_lem_into::<C>(&self.delta_g1, o), g1);
        point(&|o| binfile::g2_lem_into::<C>(&self.delta_g2, o), g2);
        out
    }

    /// Write section 2 into an already-started section.
    pub fn write<W: SectionWrite + ?Sized>(&self, w: &mut W) -> Result<(), W::Error> {
        w.write_bytes(&self.to_bytes())
    }
}

/// What every verifier export reads from a zkey on `C`, `file` opened as a zkey: the
/// protocol, the header, IC, and the gates that keep a verifier from being exported out of
/// a key the loader refuses. A key with `gamma_g2 == delta_g2` is refused under
/// [`Blinding::Require`]; none of the six header points may be at infinity (with `alpha_1` at
/// infinity a verifier accepts `A = vk_x`, `B = gamma_2`, `C = 0` for any input); every IC
/// point must be on the curve and in the order-r subgroup.
pub fn export_points<C: Curve>(
    file: &BinFile,
    blinding: Blinding,
) -> Result<(Header<C>, Vec<C::G1Affine>), FormatError> {
    check_protocol(file)?;
    let header = Header::<C>::read(file.unique_section(S_HEADER)?)?;
    if blinding == Blinding::Require {
        header.check_blinded()?;
    }
    let g1 = 2 * C::N8Q;
    let ic_bytes = file.unique_section(S_IC)?;
    binfile::expect_records(ic_bytes, header.n_public as usize + 1, g1, S_IC)?;
    let ic = ic_bytes
        .chunks_exact(g1)
        .map(binfile::g1::<C>)
        .collect::<Result<Vec<_>, _>>()?;
    for (zero, what) in [
        (header.alpha_g1.is_zero(), "alpha_g1"),
        (header.beta_g1.is_zero(), "beta_g1"),
        (header.beta_g2.is_zero(), "beta_g2"),
        (header.gamma_g2.is_zero(), "gamma_g2"),
        (header.delta_g1.is_zero(), "delta_g1"),
        (header.delta_g2.is_zero(), "delta_g2"),
    ] {
        if zero {
            return Err(FormatError::Malformed {
                section: S_HEADER,
                reason: format!(
                    "{what} is the point at infinity, which no honest setup produces; no \
                     verifier is exported from this key"
                ),
            });
        }
    }
    if let Some(i) = ic.iter().position(|p| !crate::valid_g1::<C>(p)) {
        return Err(FormatError::Malformed {
            section: S_IC,
            reason: format!("IC point {i} is off the curve or outside the order-r subgroup"),
        });
    }
    Ok((header, ic))
}
