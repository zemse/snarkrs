use std::fmt::Display;
use std::path::Path;

pub fn required() -> bool {
    std::env::var_os("G16_REQUIRE_TESTS").as_deref() == Some(std::ffi::OsStr::new("1"))
}

#[track_caller]
pub fn skip(reason: impl Display) {
    assert!(!required(), "G16_REQUIRE_TESTS=1: {reason}");
    eprintln!("SKIPPED: {reason} (set G16_REQUIRE_TESTS=1 to require coverage)");
}

#[allow(dead_code)]
#[track_caller]
pub fn skip_vector(reason: impl Display) {
    assert!(
        std::env::var_os("G16_REQUIRE_VECTORS").is_none(),
        "G16_REQUIRE_VECTORS is set: {reason}"
    );
    skip(reason);
}

#[allow(dead_code)]
pub fn complete_files(dir: &Path, files: &[&str], test: &str) -> bool {
    for file in files {
        let path = dir.join(file);
        if !path.is_file() {
            skip(format_args!("{test}: missing {}", path.display()));
            return false;
        }
    }
    true
}

/// The snarkjs a test runs: `SNARKJS`, else `G16_SNARKJS`, else `snarkjs` on `PATH`.
#[allow(dead_code)]
pub fn snarkjs_bin() -> String {
    std::env::var("SNARKJS")
        .or_else(|_| std::env::var("G16_SNARKJS"))
        .unwrap_or_else(|_| "snarkjs".to_owned())
}

/// A command for the snarkjs at `bin`: a `.js`, `.cjs` or `.mjs` file runs through `node`,
/// anything else runs as an executable.
#[allow(dead_code)]
pub fn snarkjs_at(bin: impl AsRef<std::ffi::OsStr>) -> std::process::Command {
    let bin = bin.as_ref();
    let script = Path::new(bin)
        .extension()
        .is_some_and(|e| e == "js" || e == "cjs" || e == "mjs");
    if script {
        let mut c = std::process::Command::new("node");
        c.arg(bin);
        c
    } else {
        std::process::Command::new(bin)
    }
}

/// [`snarkjs_at`] on [`snarkjs_bin`].
#[allow(dead_code)]
pub fn snarkjs() -> std::process::Command {
    snarkjs_at(snarkjs_bin())
}

/// The snarkjs releases the tests are held to. 0.8.1 is the reference: where the two differ,
/// ours is its output and the test says so.
#[allow(dead_code)]
pub const SNARKJS_VERSIONS: [&str; 2] = ["0.7.6", "0.8.1"];

/// Which of [`SNARKJS_VERSIONS`] printed `banner`, the stdout of `--help` or `--version`.
#[allow(dead_code)]
pub fn snarkjs_version(banner: &[u8]) -> Option<&'static str> {
    let banner = String::from_utf8_lossy(banner);
    let named = banner.split("snarkjs@").nth(1)?.split_whitespace().next()?;
    SNARKJS_VERSIONS.into_iter().find(|v| *v == named)
}

/// Whether [`snarkjs`] is `version`, one of [`SNARKJS_VERSIONS`].
#[allow(dead_code)]
pub fn snarkjs_is(version: &str) -> bool {
    snarkjs()
        .arg("--version")
        .output()
        .is_ok_and(|o| snarkjs_version(&o.stdout) == Some(version))
}
