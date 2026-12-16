//! Discovery of benchmark artifacts: one subdirectory per circuit variant.
//!
//! A variant directory is only usable if it has all four of `circuit.zkey`,
//! `circuit.wtns`, `vkey.json` and `public.json`. Half-generated directories are skipped
//! rather than reported as failures, because `gen-artifacts.sh` leaves them behind when a
//! circuit fails to compile and a benchmark that dies on one of those is useless.

use std::path::{Path, PathBuf};

pub struct Variant {
    pub name: String,
    pub dir: PathBuf,
}

pub const REQUIRED: [&str; 4] = ["circuit.zkey", "circuit.wtns", "vkey.json", "public.json"];

impl Variant {
    pub fn zkey(&self) -> PathBuf {
        self.dir.join("circuit.zkey")
    }
    pub fn wtns(&self) -> PathBuf {
        self.dir.join("circuit.wtns")
    }
    pub fn vkey(&self) -> PathBuf {
        self.dir.join("vkey.json")
    }

    /// Constraint count from snarkjs' `r1cs-info.txt`, or -1 when it is missing.
    ///
    /// That file is snarkjs' terminal output verbatim, ANSI colour escapes included, so
    /// the count is taken as the last whitespace-separated token of the matching line
    /// rather than by parsing the line's structure. -1 is the same "unknown" marker
    /// `run-comparison.py` writes, so the two agree in a merged CSV.
    pub fn constraints(&self) -> i64 {
        let Ok(text) = std::fs::read_to_string(self.dir.join("r1cs-info.txt")) else {
            return -1;
        };
        text.lines()
            .find(|l| l.contains("# of Constraints"))
            .and_then(|l| l.split_whitespace().last())
            .and_then(|t| t.parse().ok())
            .unwrap_or(-1)
    }
}

/// Every complete variant under `root`, sorted by name. A missing or unreadable `root`
/// yields an empty list; callers decide whether that is an error.
pub fn variants(root: impl AsRef<Path>) -> Vec<Variant> {
    let Ok(entries) = std::fs::read_dir(root.as_ref()) else {
        return Vec::new();
    };
    let mut out: Vec<Variant> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|d| d.is_dir() && REQUIRED.iter().all(|f| d.join(f).is_file()))
        .map(|dir| Variant {
            name: dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            dir,
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// `variants`, filtered to `wanted` (all of them when `wanted` is empty). Naming a
/// variant that does not exist is an error: silently benchmarking nothing is how a
/// typo'd `--variant` turns into an empty CSV nobody notices. Naming one twice is the
/// same hazard pointing the other way: `bench` would emit two blocks of rows carrying the
/// same variant, backend, mode and rep indices, and nothing in the CSV tells them apart.
pub fn selected(root: impl AsRef<Path>, wanted: &[String]) -> anyhow::Result<Vec<Variant>> {
    let mut found = variants(root.as_ref());
    if wanted.is_empty() {
        if found.is_empty() {
            let incomplete = incomplete(root.as_ref());
            anyhow::bail!(
                "no complete artifact directories under {} (each needs {}){}",
                root.as_ref().display(),
                REQUIRED.join(", "),
                if incomplete.is_empty() {
                    String::new()
                } else {
                    format!("; missing {}", incomplete.join(", "))
                }
            );
        }
        return Ok(found);
    }
    // Taken before the loop, which moves each pick out of `found` as it goes: the list
    // this names is what the directory holds, not what is left to pick from.
    let have = found
        .iter()
        .map(|v| v.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let mut out: Vec<Variant> = Vec::new();
    for name in wanted {
        if out.iter().any(|v| &v.name == name) {
            anyhow::bail!("variant {name:?} given more than once");
        }
        match found.iter().position(|v| &v.name == name) {
            Some(i) => out.push(found.swap_remove(i)),
            None => {
                let dir = root.as_ref().join(name);
                let missing = missing(&dir);
                if dir.is_dir() && !missing.is_empty() {
                    anyhow::bail!(
                        "variant {name:?} is incomplete: missing {}",
                        missing
                            .iter()
                            .map(|p| p.display().to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
                anyhow::bail!(
                    "variant {name:?} not found under {} (have: {have})",
                    root.as_ref().display(),
                )
            }
        }
    }
    Ok(out)
}

/// The files of [`REQUIRED`] that `dir` lacks, as paths.
fn missing(dir: &Path) -> Vec<PathBuf> {
    REQUIRED
        .iter()
        .map(|f| dir.join(f))
        .filter(|p| !p.is_file())
        .collect()
}

/// The missing files of every directory under `root` that has some of [`REQUIRED`] but
/// not all, as paths: the half-generated ones [`variants`] skips.
fn incomplete(root: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|d| d.is_dir() && REQUIRED.iter().any(|f| d.join(f).is_file()))
        .collect();
    dirs.sort();
    dirs.iter()
        .flat_map(|d| missing(d))
        .map(|p| p.display().to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_half_generated_variant_names_its_missing_files() {
        let root =
            std::env::temp_dir().join(format!("snarkrs-cli-artifacts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let half = root.join("half");
        std::fs::create_dir_all(&half).unwrap();
        for f in ["circuit.zkey", "circuit.wtns", "vkey.json"] {
            std::fs::write(half.join(f), b"").unwrap();
        }
        let public = half.join("public.json").display().to_string();
        let e = format!("{:#}", selected(&root, &[]).err().unwrap());
        assert!(e.ends_with(&format!("; missing {public}")), "{e}");
        let e = format!("{:#}", selected(&root, &["half".into()]).err().unwrap());
        assert_eq!(
            e,
            format!("variant \"half\" is incomplete: missing {public}")
        );
        let e = format!("{:#}", selected(&root, &["none".into()]).err().unwrap());
        assert!(e.starts_with("variant \"none\" not found under "), "{e}");
        std::fs::write(&public, b"").unwrap();
        assert_eq!(selected(&root, &["half".into()]).unwrap().len(), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
