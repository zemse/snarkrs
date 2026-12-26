//! Which curve a file is on, from its header, the way snarkjs finds it: the base field
//! modulus `q` for a zkey and a ptau (`getCurveFromQ`), the scalar field prime for an r1cs
//! and a wtns (`getCurveFromR`), and the `curve` name for a verification key or a proof
//! (`getCurveFromName`).
//!
//! Each probe maps the file and reads one section header, nothing else, so a command can
//! pick its curve before it loads anything. The `_bytes` ones take a file already in memory
//! and copy none of it. What the file holds past that header is the loader's to check.

#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use snarkrs_field::CurveId;

#[cfg(not(target_family = "wasm"))]
use crate::binfile::BinFile;
use crate::binfile::{section_of, Cursor, Scan};
use crate::{zkey, FormatError, Input};

/// A zkey's curve, from `n8q, q` at the head of section 2.
#[cfg(not(target_family = "wasm"))]
pub fn zkey_curve(path: &Path) -> Result<CurveId, FormatError> {
    let file = BinFile::open(path, zkey::MAGIC, zkey::MAX_VERSION)?;
    modulus(file.unique_section(2)?, 2, CurveId::from_q_le)
}

/// [`zkey_curve`] of a zkey in memory.
pub fn zkey_curve_bytes(bytes: &[u8]) -> Result<CurveId, FormatError> {
    let header = section_of(bytes, zkey::MAGIC, zkey::MAX_VERSION, Scan::Strict, 2)?;
    modulus(header, 2, CurveId::from_q_le)
}

/// [`zkey_curve`] of a file at a path or in memory.
pub fn zkey_curve_io(file: &Input) -> Result<CurveId, FormatError> {
    match file {
        #[cfg(not(target_family = "wasm"))]
        Input::Path(path) => zkey_curve(path),
        Input::Bytes(bytes) => zkey_curve_bytes(bytes),
    }
}

/// A ptau's curve, from `n8, q` at the head of section 1. A truncated file still has its
/// header, so it is scanned leniently.
#[cfg(not(target_family = "wasm"))]
pub fn ptau_curve(path: &Path) -> Result<CurveId, FormatError> {
    let file = BinFile::open_with(path, b"ptau", 1, Scan::Lenient)?;
    modulus(file.unique_section(1)?, 1, CurveId::from_q_le)
}

/// [`ptau_curve`] of a ptau in memory.
pub fn ptau_curve_bytes(bytes: &[u8]) -> Result<CurveId, FormatError> {
    let header = section_of(bytes, b"ptau", 1, Scan::Lenient, 1)?;
    modulus(header, 1, CurveId::from_q_le)
}

/// [`ptau_curve`] of a file at a path or in memory.
pub fn ptau_curve_io(file: &Input) -> Result<CurveId, FormatError> {
    match file {
        #[cfg(not(target_family = "wasm"))]
        Input::Path(path) => ptau_curve(path),
        Input::Bytes(bytes) => ptau_curve_bytes(bytes),
    }
}

/// An r1cs's curve, from `n8, prime` at the head of section 1.
#[cfg(not(target_family = "wasm"))]
pub fn r1cs_curve(path: &Path) -> Result<CurveId, FormatError> {
    let file = BinFile::open(path, b"r1cs", 1)?;
    modulus(file.unique_section(1)?, 1, CurveId::from_r_le)
}

/// [`r1cs_curve`] of an r1cs in memory.
pub fn r1cs_curve_bytes(bytes: &[u8]) -> Result<CurveId, FormatError> {
    let header = section_of(bytes, b"r1cs", 1, Scan::Strict, 1)?;
    modulus(header, 1, CurveId::from_r_le)
}

/// [`r1cs_curve`] of a file at a path or in memory.
pub fn r1cs_curve_io(file: &Input) -> Result<CurveId, FormatError> {
    match file {
        #[cfg(not(target_family = "wasm"))]
        Input::Path(path) => r1cs_curve(path),
        Input::Bytes(bytes) => r1cs_curve_bytes(bytes),
    }
}

/// The curve a `verification_key.json` or `proof.json` names, folded as
/// `getCurveFromName` folds it. `None` when it names none, or one snarkrs does not have.
pub fn json_curve(v: &serde_json::Value) -> Option<CurveId> {
    v.get("curve")
        .and_then(serde_json::Value::as_str)
        .and_then(CurveId::from_snarkjs_name)
}

fn modulus(
    header: &[u8],
    section: u32,
    find: fn(&[u8]) -> Option<CurveId>,
) -> Result<CurveId, FormatError> {
    let mut c = Cursor::new(header, section);
    let n8 = c.u32()? as usize;
    find(c.take(n8)?).ok_or(FormatError::UnsupportedCurve)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A binfile of one section, `n8, modulus` and a little more.
    fn file(magic: &[u8; 4], id: u32, modulus: &[u8]) -> Vec<u8> {
        let mut out = magic.to_vec();
        for x in [1, 1, id] {
            out.extend(u32::to_le_bytes(x));
        }
        out.extend((4 + modulus.len() as u64 + 8).to_le_bytes());
        out.extend((modulus.len() as u32).to_le_bytes());
        out.extend(modulus);
        out.extend([0; 8]);
        out
    }

    type OfBytes = fn(&[u8]) -> Result<CurveId, FormatError>;
    type OfPath = fn(&Path) -> Result<CurveId, FormatError>;

    /// Both ways to probe a file name the curve of its header, on both curves, and refuse a
    /// modulus that is neither's, another file and an empty one.
    #[test]
    fn bytes_and_a_path_name_the_same_curve() {
        let path = std::env::temp_dir().join(format!("snarkrs-probe-{}", std::process::id()));
        let probes: [(&[u8; 4], u32, OfBytes, OfPath, bool); 3] = [
            (b"zkey", 2, zkey_curve_bytes, zkey_curve, true),
            (b"ptau", 1, ptau_curve_bytes, ptau_curve, true),
            (b"r1cs", 1, r1cs_curve_bytes, r1cs_curve, false),
        ];
        for (magic, id, of_bytes, of_path, by_q) in probes {
            for curve in CurveId::ALL {
                let modulus = if by_q { curve.q_le() } else { curve.r_le() };
                let bytes = file(magic, id, &modulus);
                std::fs::write(&path, &bytes).unwrap();
                assert_eq!(of_bytes(&bytes).unwrap(), curve);
                assert_eq!(of_path(&path).unwrap(), curve);
                // Only a ptau is read past a section that is cut short.
                let cut = of_bytes(&bytes[..bytes.len() - 4]);
                assert_eq!(cut.is_ok(), magic == b"ptau");
                let mut other = bytes.clone();
                other[0] ^= 1;
                assert!(matches!(
                    of_bytes(&other),
                    Err(FormatError::BadMagic { .. })
                ));
            }
            let neither = file(magic, id, &[7; 32]);
            assert!(matches!(
                of_bytes(&neither),
                Err(FormatError::UnsupportedCurve)
            ));
            assert!(of_bytes(&[]).is_err());
        }
        std::fs::remove_file(path).unwrap();
    }
}
