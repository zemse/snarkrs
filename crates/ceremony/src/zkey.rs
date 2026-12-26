//! A zkey opened for the ceremony, and a zkey started for writing.
//!
//! The layout, the header and its checks are [`snarkrs_formats::zkey`]'s; this adds what
//! needs the ceremony: the contribution records of section 10 and the container writer.

#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use snarkrs_formats::binfile::BinFile;
use snarkrs_formats::io::Draft;
use snarkrs_formats::zkey::Header;
pub use snarkrs_formats::zkey::{
    check_protocol, MAGIC, MAX_VERSION, PROTOCOL_GROTH16, SECTIONS, S_A, S_B1, S_B2, S_C, S_COEFFS,
    S_H, S_HEADER, S_IC, S_MPC_PARAMS, S_PROTOCOL, VERSION,
};

use crate::contribute::MpcParams;
use crate::write::BinFileWriter;
use crate::{CeremonyCurve, CeremonyError, Input};

/// A groth16 zkey on `C`, opened and checked as far as every command needs: the magic and
/// version window, the protocol id, and the header ([`Header::read`]). The
/// contribution records are read only when asked for, since an export never needs them and
/// a key whose section 10 is broken still exports.
pub struct ZkeyFile<C: CeremonyCurve> {
    file: BinFile,
    pub header: Header<C>,
}

impl<C: CeremonyCurve> ZkeyFile<C> {
    #[cfg(not(target_family = "wasm"))]
    pub fn open(path: &Path) -> Result<Self, CeremonyError> {
        Self::open_io(path)
    }

    /// [`ZkeyFile::open`] of a key at a path or in memory.
    pub fn open_io(file: impl Into<Input>) -> Result<Self, CeremonyError> {
        let file = file.into().binfile(MAGIC, MAX_VERSION)?;
        check_protocol(&file)?;
        let header = Header::<C>::read(file.unique_section(S_HEADER)?)?;
        Ok(Self { file, header })
    }

    /// Section 10, the contribution records.
    pub fn mpc(&self) -> Result<MpcParams<C>, CeremonyError> {
        MpcParams::<C>::read(self.file.unique_section(S_MPC_PARAMS)?)
    }

    /// A whole section, by id.
    pub fn section(&self, id: u32) -> Result<&[u8], CeremonyError> {
        Ok(self.file.unique_section(id)?)
    }

    pub fn file(&self) -> &BinFile {
        &self.file
    }
}

/// A zkey at `path` with sections 1 and 2 written, the protocol id and `header`, left for
/// the caller to add sections 3 to 10 and finish.
#[cfg(not(target_family = "wasm"))]
pub fn create<C: CeremonyCurve>(
    path: &Path,
    header: &Header<C>,
) -> Result<BinFileWriter, CeremonyError> {
    create_on(Draft::create(path)?, header)
}

/// [`create`] on an empty draft, of a key on disk or in memory.
pub fn create_on<C: CeremonyCurve>(
    draft: Draft,
    header: &Header<C>,
) -> Result<BinFileWriter, CeremonyError> {
    let mut w = BinFileWriter::on(draft, MAGIC, VERSION, SECTIONS)?;
    w.start_section(S_PROTOCOL)?;
    w.write_u32(PROTOCOL_GROTH16)?;
    w.end_section()?;
    w.start_section(S_HEADER)?;
    header.write(&mut w)?;
    w.end_section()?;
    Ok(w)
}

#[cfg(test)]
mod tests {
    use crate::setup;

    /// `setup` still declares its own copies of the layout; they must not drift from the
    /// one definition.
    #[test]
    fn setup_constants_are_the_layout() {
        use snarkrs_formats::zkey as z;
        assert_eq!(
            [
                setup::S_PROTOCOL,
                setup::S_HEADER,
                setup::S_IC,
                setup::S_COEFFS,
                setup::S_A,
                setup::S_B1,
                setup::S_B2,
                setup::S_C,
                setup::S_H,
                setup::S_MPC_PARAMS,
                setup::ZKEY_SECTIONS,
                setup::ZKEY_VERSION,
                setup::ZKEY_MAX_VERSION,
            ],
            [
                z::S_PROTOCOL,
                z::S_HEADER,
                z::S_IC,
                z::S_COEFFS,
                z::S_A,
                z::S_B1,
                z::S_B2,
                z::S_C,
                z::S_H,
                z::S_MPC_PARAMS,
                z::SECTIONS,
                z::VERSION,
                z::MAX_VERSION,
            ]
        );
        assert_eq!(setup::ZKEY_MAGIC, z::MAGIC);
    }
}
