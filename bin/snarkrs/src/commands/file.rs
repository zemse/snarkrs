//! `file info`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Subcommand;
use snarkrs_ceremony::ptau as ptau_file;
use snarkrs_field::{Bn254, CurveId};
use snarkrs_formats::probe;

#[derive(Subcommand)]
pub(crate) enum FileCmd {
    /// Print a file's header, section sizes and contribution count.
    ///
    /// Every section's declared and present size. Reads leniently, so it describes a
    /// truncated download instead of refusing to open it. That is the only command here
    /// that does.
    ///
    /// The file is optional in snarkjs' usage line and required by the code behind it,
    /// which throws without one. So it fails here too, with exit 1 and not clap's 99.
    Info {
        /// The file to describe.
        file: Option<PathBuf>,
    },
}

pub(crate) fn run(cmd: FileCmd) -> Result<u8> {
    let FileCmd::Info { file } = cmd;
    let file = file.ok_or_else(|| anyhow::anyhow!("file info needs a file"))?;
    run_file_info(&file).map(|()| 0)
}

/// `file info`. For a ptau this is our lenient report rather than snarkjs' section table:
/// it keeps working on a truncated download, which is when anyone runs it.
fn run_file_info(file: &Path) -> Result<()> {
    let ext = file
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    // The other three, and a BLS12-381 ptau, get snarkjs' own section table, which reads
    // any binfile on either curve.
    let table = match ext {
        "ptau" => probe::ptau_curve(file).is_ok_and(|c| c == CurveId::Bls12_381),
        "zkey" | "r1cs" | "wtns" => true,
        _ => anyhow::bail!("Extension {ext} is not allowed."),
    };
    if table {
        snarkrs_formats::file_info::file_info(
            &file.to_string_lossy(),
            &mut std::io::stdout().lock(),
            &mut std::io::stderr().lock(),
        )?;
        return Ok(());
    }
    let file = ptau_file::Ptau::<Bn254>::open_lenient(file)
        .with_context(|| format!("opening {}", file.display()))?;
    let info = file.info();
    println!("power          {}", info.power);
    println!("ceremony power {}", info.ceremony_power);
    println!("prepared       {}", info.prepared);
    println!("contributions  {}", info.n_contributions);
    println!(
        "sections       {} of {} declared",
        info.sections.len(),
        info.declared_sections
    );
    println!(
        "bytes          {} (chain ends at {})",
        info.file_bytes, info.chain_end
    );
    // Declared, present and expected are printed side by side rather than reduced to a
    // verdict: a length that is short is truncation, a length that disagrees with `power`
    // is corruption, and the two need different responses.
    println!("  id     declared      present     expected");
    for s in &info.sections {
        let expected = match s.expected {
            Some(e) => e.to_string(),
            None => "-".to_string(),
        };
        println!(
            "  {:>3} {:>12} {:>12} {:>12}",
            s.id, s.declared, s.present, expected
        );
    }
    if let Some(t) = info.truncation {
        println!(
            "TRUNCATED: section {:?} declares {} bytes, {} present",
            t.section, t.declared, t.present
        );
    }
    Ok(())
}
