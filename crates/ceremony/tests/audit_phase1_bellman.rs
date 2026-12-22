//! `zkey bellman contribute` on an `.mpcparams` file whose counts claim more points than
//! the file holds (the 2026-12-21 audit's ceremony-phase1-11).

use std::path::PathBuf;

use snarkrs_ceremony::bellman;
use snarkrs_ceremony::transcript::{
    g1_uncompressed_into, g2_uncompressed_into, rng_from_entropy_with,
};
use snarkrs_ceremony::KeySource;
use snarkrs_ceremony::{CeremonyCurve, CpuKeyScale};
use snarkrs_field::{AffineRepr, Bn254, G1Affine, G2Affine};

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-audit-phase1-bellman-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The six verification-key points, delta the generators so the file gets as far as its
/// counts, then `counts` as big-endian u32s with `points` G1 points after the first.
fn mpcparams(counts: &[u32], points: usize) -> Vec<u8> {
    let (sg1, sg2) = (Bn254::SG1, Bn254::SG2);
    let mut out = vec![0u8; 2 * sg1 + 2 * sg2];
    let mut g1 = vec![0u8; sg1];
    g1_uncompressed_into::<Bn254>(&G1Affine::generator(), &mut g1);
    let mut g2 = vec![0u8; sg2];
    g2_uncompressed_into::<Bn254>(&G2Affine::generator(), &mut g2);
    out.extend_from_slice(&g1);
    out.extend_from_slice(&g2);
    for (i, n) in counts.iter().enumerate() {
        out.extend_from_slice(&n.to_be_bytes());
        if i == 0 {
            for _ in 0..points {
                out.extend_from_slice(&g1);
            }
        }
    }
    out
}

/// A count of 2^32 - 1 in a 580-byte file asked for 256 GiB before the read found the end
/// of the file, an abort where the allocation is not lazy. Each count is now held against
/// the bytes left first, and nothing is written.
#[test]
fn counts_past_the_end_of_the_file_are_refused_before_allocating() {
    let dir = tmp_dir("counts");
    for (name, counts, points) in [
        ("huge", vec![u32::MAX], 0),
        ("short", vec![3], 2),
        ("second", vec![1, 1 << 30], 1),
    ] {
        let (input, output) = (dir.join(format!("{name}.params")), dir.join("out.params"));
        std::fs::write(&input, mpcparams(&counts, points)).unwrap();
        let err = bellman::bellman_contribute_source_of::<Bn254>(
            &input,
            &output,
            KeySource::Rng(rng_from_entropy_with(&[3u8; 64], "e")),
            &CpuKeyScale,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("left in the file"), "{name}: {err}");
        assert!(!output.exists(), "{name}");
    }
}
