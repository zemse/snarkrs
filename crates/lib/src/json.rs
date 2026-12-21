//! snarkjs' `proof.json` and `public.json`: the encoding from [`snarkrs_groth16::json`], and
//! the path-taking readers and writers on top of it.
//!
//! Everything about `c0`/`c1` ordering, normal-form decimals and the projective third
//! component is documented in [`snarkrs_groth16::json`], in one copy, because the browser
//! prover has no filesystem and needs the encoding without these.

use snarkrs_field::{Curve, Fr, PrimeField};
use snarkrs_groth16::{Proof, ProofOf};
use std::path::{Path, PathBuf};

pub use snarkrs_groth16::json::{
    dec, parse_field, proof_from_str, proof_from_str_of, proof_from_str_with, proof_from_value,
    proof_from_value_of, proof_from_value_with, proof_to_string, public_from_str,
    public_from_str_of, public_from_str_with, public_from_value, public_from_value_of,
    public_from_value_with, public_to_string, read_g1, read_g1_of, read_g2, read_g2_of, JsonError,
    Strictness,
};

/// A `proof.json` or `public.json` that could not be read or written. The message names the
/// file and carries the cause, so printing it is enough.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FileError {
    #[error("{what} {}: {error}", path.display())]
    Io {
        what: &'static str,
        path: PathBuf,
        error: std::io::Error,
    },
    #[error("in {}: {error}", path.display())]
    Parse { path: PathBuf, error: JsonError },
}

fn io(what: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> FileError {
    let path = path.to_path_buf();
    move |error| FileError::Io { what, path, error }
}

fn parse(path: &Path) -> impl FnOnce(JsonError) -> FileError {
    let path = path.to_path_buf();
    move |error| FileError::Parse { path, error }
}

/// `text` at `path`, through a stage beside it that is renamed over `path` once written, so
/// an error leaves `path` as it was. [`snarkrs_formats::stage`] states what that does and
/// does not promise. A new file gets the umask's mode and an existing one keeps its own.
fn publish(path: &Path, text: String) -> std::io::Result<()> {
    snarkrs_formats::stage::staged_all_default_mode(&[path], |stages| {
        std::fs::write(&stages[0], text)
    })
}

/// `proof.json` at `path`. A failed write leaves the old file as it was.
pub fn write_proof(path: &Path, p: &Proof) -> Result<(), FileError> {
    write_proof_of(path, p)
}

/// [`write_proof`] on any curve; `curve` is the name snarkjs writes for `C`.
pub fn write_proof_of<C: Curve>(path: &Path, p: &ProofOf<C>) -> Result<(), FileError> {
    publish(path, proof_to_string(p)).map_err(io("writing proof to", path))
}

/// `public.json` at `path`. A failed write leaves the old file as it was.
pub fn write_public(path: &Path, public: &[Fr]) -> Result<(), FileError> {
    write_public_of(path, public)
}

/// [`write_public`] in any scalar field.
pub fn write_public_of<F: PrimeField>(path: &Path, public: &[F]) -> Result<(), FileError> {
    publish(path, public_to_string(public)).map_err(io("writing public signals to", path))
}

pub fn read_proof(path: &Path) -> Result<Proof, FileError> {
    read_proof_of(path)
}

/// [`read_proof`] on any curve. A `curve` tag that names another curve is refused.
pub fn read_proof_of<C: Curve>(path: &Path) -> Result<ProofOf<C>, FileError> {
    read_proof_with(path, Strictness::Compatible)
}

/// [`read_proof_of`], with what snarkjs accepts but never writes refused under
/// [`Strictness::Strict`].
pub fn read_proof_with<C: Curve>(
    path: &Path,
    strictness: Strictness,
) -> Result<ProofOf<C>, FileError> {
    let text = std::fs::read_to_string(path).map_err(io("reading proof from", path))?;
    proof_from_str_with(&text, strictness).map_err(parse(path))
}

pub fn read_public(path: &Path) -> Result<Vec<Fr>, FileError> {
    read_public_of(path)
}

/// [`read_public`] in any scalar field.
pub fn read_public_of<F: PrimeField>(path: &Path) -> Result<Vec<F>, FileError> {
    read_public_with(path, Strictness::Compatible)
}

/// [`read_public_of`], with what snarkjs accepts but never writes refused under
/// [`Strictness::Strict`].
pub fn read_public_with<F: PrimeField>(
    path: &Path,
    strictness: Strictness,
) -> Result<Vec<F>, FileError> {
    let text = std::fs::read_to_string(path).map_err(io("reading public signals from", path))?;
    public_from_str_with(&text, strictness).map_err(parse(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use snarkrs_field::{AffineRepr, Bn254, G1Affine, G2Affine};

    fn file(name: &str, text: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "snarkrs-lib-json-{name}-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        path
    }

    /// A leading zero reads compatibly and is refused strictly, naming the file; the same
    /// value without it reads both ways.
    #[test]
    fn strict_readers_refuse_leading_zeros() {
        let padded = file("public-padded", r#"["007","11"]"#);
        let plain = file("public-plain", r#"["7","11"]"#);
        let want = vec![Fr::from(7u64), Fr::from(11u64)];
        assert_eq!(read_public_of::<Fr>(&padded).unwrap(), want);
        let e = read_public_with::<Fr>(&padded, Strictness::Strict).unwrap_err();
        assert!(e.to_string().contains("leading zeros"), "{e}");
        assert!(e.to_string().contains(&padded.display().to_string()), "{e}");
        assert_eq!(
            read_public_with::<Fr>(&plain, Strictness::Strict).unwrap(),
            want
        );

        let p = Proof {
            a: G1Affine::generator(),
            b: G2Affine::generator(),
            c: G1Affine::generator(),
        };
        let text = proof_to_string(&p);
        let plain_proof = file("proof-plain", &text);
        let padded_proof = file("proof-padded", &text.replacen("\"1\"", "\"01\"", 1));
        assert_eq!(read_proof_of::<Bn254>(&padded_proof).unwrap(), p);
        let e = read_proof_with::<Bn254>(&padded_proof, Strictness::Strict).unwrap_err();
        assert!(e.to_string().contains("leading zeros"), "{e}");
        assert_eq!(
            read_proof_with::<Bn254>(&plain_proof, Strictness::Strict).unwrap(),
            p
        );
        for f in [padded, plain, plain_proof, padded_proof] {
            std::fs::remove_file(f).ok();
        }
    }
}
