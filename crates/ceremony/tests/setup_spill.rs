//! `groth16 setup` and `zkey verify r1cs` with the term lists through the scratch file
//! (`setup::setup_with`) against the in-RAM path.
//!
//! The spilled path only runs where the lists do not fit the RAM limit, which at the sizes a
//! test can afford means forcing the limit to a byte: every list then splits into ranges
//! of a few KiB, so IC, C, A, B1 and B2 each load tens to hundreds of them, and every chunk
//! boundary falls on a range's. The in-RAM key is held to snarkjs by `tests/setup.rs`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

use snarkrs_ceremony::contribute::{self, Check};
use snarkrs_ceremony::setup;
use snarkrs_ceremony::spill::{RamPolicy, Spill};
use snarkrs_ceremony::CpuKeyScale;
use snarkrs_field::Bn254;
use snarkrs_msm::CpuMsm;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-setup-spill-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn limit(bytes: u64) -> Spill {
    Spill {
        policy: RamPolicy::Limit(bytes),
        dir: None,
    }
}

/// Nothing but the inputs and outputs is left in `dir`: the scratch files are gone.
fn assert_no_scratch(dir: &Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name();
        assert!(
            !name.to_string_lossy().contains("g16-spill"),
            "scratch file {name:?} left behind"
        );
    }
}

/// `(circuit, r1cs, ptau)`: 2^14 with 6 public signals, and 2^16 with 256, whose IC
/// bucket and public-signal tail span many of C's and A's ranges.
const CASES: [(&str, &str, &str); 2] = [
    ("js_2x2_d16", "circuit.r1cs", "local_19.ptau"),
    ("sha256", "sha256.r1cs", "ppot_0080_16.ptau"),
];

fn inputs(circuit: &str, r1cs: &str, ptau: &str) -> Option<(PathBuf, PathBuf)> {
    let r1cs = root().join("bench/artifacts").join(circuit).join(r1cs);
    let ptau = root().join("bench/ptau").join(ptau);
    (r1cs.is_file() && ptau.is_file()).then_some((r1cs, ptau))
}

/// The key setup writes through the scratch file is the in-RAM key byte for byte.
#[test]
fn spilled_setup_is_the_in_ram_bytes() {
    let msm = CpuMsm::new();
    let mut ran = 0;
    for (circuit, r1cs, ptau) in CASES {
        let Some((r1cs, ptau)) = inputs(circuit, r1cs, ptau) else {
            resources::skip(format_args!("{circuit}: artifact missing"));
            continue;
        };
        let dir = tmp_dir(circuit);
        let ram = dir.join("ram.zkey");
        let spilled = dir.join("spilled.zkey");
        let want = setup::setup_with::<Bn254>(&r1cs, &ptau, &ram, &msm, &Spill::off()).unwrap();
        let got = setup::setup_with::<Bn254>(&r1cs, &ptau, &spilled, &msm, &limit(1)).unwrap();
        assert_eq!(got.cs_hash, want.cs_hash, "{circuit}: csHash");
        assert_eq!(got.n_coefs, want.n_coefs, "{circuit}: coefficients");
        assert!(
            std::fs::read(&spilled).unwrap() == std::fs::read(&ram).unwrap(),
            "{circuit}: the spilled key differs from the in-RAM one"
        );
        assert_no_scratch(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        ran += 1;
    }
    assert!(ran > 0, "no artifacts present, nothing was checked");
}

/// `zkey verify r1cs` through the scratch file accepts a contributed key, under both
/// checks, and still rejects one with a byte of section 5 changed.
#[test]
fn spilled_verify_accepts_and_rejects_as_in_ram() {
    let (circuit, r1cs, ptau) = CASES[0];
    let Some((r1cs, ptau)) = inputs(circuit, r1cs, ptau) else {
        resources::skip(format_args!("{circuit}: artifact missing"));
        return;
    };
    let msm = CpuMsm::new();
    let dir = tmp_dir("verify");
    let init = dir.join("init.zkey");
    let good = dir.join("good.zkey");
    setup::setup_with::<Bn254>(&r1cs, &ptau, &init, &msm, &Spill::off()).unwrap();
    contribute::contribute(&init, &good, None, "spilled verify", &CpuKeyScale).unwrap();
    let verify = |key: &Path, check: Check| {
        contribute::verify_from_r1cs_spill_of::<Bn254>(
            &r1cs,
            &ptau,
            key,
            &msm,
            &msm,
            check,
            &limit(1),
        )
    };
    for check in [Check::Exact, Check::Random] {
        let report = verify(&good, check).expect("the untouched key verifies");
        assert_eq!(report.contribution_hashes.len(), 1);
    }

    // A low byte of the first A point's x, which the exact check compares byte for byte.
    let bad = dir.join("bad.zkey");
    let mut bytes = std::fs::read(&good).unwrap();
    let file = snarkrs_formats::binfile::BinFile::open(&good, b"zkey", 2).unwrap();
    let a = file.unique_section(5).unwrap();
    let at = a.as_ptr() as usize - file.bytes().as_ptr() as usize;
    bytes[at + 10] ^= 1;
    std::fs::write(&bad, &bytes).unwrap();
    let err = verify(&bad, Check::Exact)
        .expect_err("a changed A point")
        .to_string();
    assert!(err.contains("A section is not identical"), "{err}");
    assert_no_scratch(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}
