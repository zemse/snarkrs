//! Which curve a file is on, from its header, the way snarkjs finds it: the base field
//! modulus `q` for a zkey and a ptau (`getCurveFromQ`), the scalar field prime for an r1cs
//! and a wtns (`getCurveFromR`), and the `curve` name for a verification key or a proof
//! (`getCurveFromName`).
//!
//! Each probe maps the file and reads one section header, nothing else, so a command can
//! pick its curve before it loads anything. What the file holds past that header is the
//! loader's to check.

use std::path::Path;

use snarkrs_field::CurveId;

use crate::binfile::{BinFile, Cursor, Scan};
use crate::ZkeyError;

/// A zkey's curve, from `n8q, q` at the head of section 2.
pub fn zkey_curve(path: &Path) -> Result<CurveId, ZkeyError> {
    let file = BinFile::open(path, crate::zkey::MAGIC, crate::zkey::MAX_VERSION)?;
    modulus(&file, 2, CurveId::from_q_le)
}

/// A ptau's curve, from `n8, q` at the head of section 1. A truncated file still has its
/// header, so it is scanned leniently.
pub fn ptau_curve(path: &Path) -> Result<CurveId, ZkeyError> {
    let file = BinFile::open_with(path, b"ptau", 1, Scan::Lenient)?;
    modulus(&file, 1, CurveId::from_q_le)
}

/// An r1cs's curve, from `n8, prime` at the head of section 1.
pub fn r1cs_curve(path: &Path) -> Result<CurveId, ZkeyError> {
    let file = BinFile::open(path, b"r1cs", 1)?;
    modulus(&file, 1, CurveId::from_r_le)
}

/// A wtns's curve, from `n8, prime` at the head of section 1.
pub fn wtns_curve(path: &Path) -> Result<CurveId, ZkeyError> {
    let file = BinFile::open(path, crate::wtns::MAGIC, crate::wtns::VERSION)?;
    modulus(&file, 1, CurveId::from_r_le)
}

/// The curve a `verification_key.json` or `proof.json` names, folded as
/// `getCurveFromName` folds it. `None` when it names none, or one snarkrs does not have.
pub fn json_curve(v: &serde_json::Value) -> Option<CurveId> {
    v.get("curve")
        .and_then(serde_json::Value::as_str)
        .and_then(CurveId::from_snarkjs_name)
}

fn modulus(
    file: &BinFile,
    section: u32,
    find: fn(&[u8]) -> Option<CurveId>,
) -> Result<CurveId, ZkeyError> {
    let mut c = Cursor::new(file.unique_section(section)?, section);
    let n8 = c.u32()? as usize;
    find(c.take(n8)?).ok_or(ZkeyError::UnsupportedCurve)
}
