//! `partialHash` once the response hash has absorbed more than 4 GiB, which a BN254
//! response does from power 25 and a BLS12-381 one from 24. The midstates are synthetic:
//! the byte count is what is under test, and it costs nothing to set.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::PathBuf;

use snarkrs_ceremony::transcript::{Transcript, PARTIAL_HASH_BYTES};

/// Compressed byte counts either side of 2^32, and the responses' own at the powers
/// where they cross it.
const COUNTS: [u64; 6] = [
    (1 << 32) - 128,
    1 << 32,
    (1 << 32) + 128,
    192 << 25,
    288 << 24,
    1 << 40,
];

/// A snapshot of a hasher that has compressed `count` bytes and holds a full block.
fn blob(count: u64) -> [u8; PARTIAL_HASH_BYTES] {
    let mut b = [0u8; PARTIAL_HASH_BYTES];
    for (i, x) in b[..192].iter_mut().enumerate() {
        *x = (i * 7 + 3) as u8;
    }
    b[192..200].copy_from_slice(&count.to_le_bytes());
    b[200..208].copy_from_slice(&128u64.to_le_bytes());
    b
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// ceremony-phase1-4: the snapshot a hasher past 4 GiB writes resumes to the hasher it
/// was taken from, so the response hash off the record is the one the next challenge was
/// seeded with. The count was cut to 32 bits before.
#[test]
fn a_snapshot_past_4_gib_round_trips() {
    let pubkey = [5u8; 768];
    for count in COUNTS {
        let live = Transcript::from_partial_hash(&blob(count)).unwrap();
        let stored = live.partial_hash();
        assert_eq!(hex(&stored), hex(&blob(count)), "count {count}");
        let mut resumed = Transcript::from_partial_hash(&stored).unwrap();
        let mut live = live;
        live.update(&pubkey);
        resumed.update(&pubkey);
        assert_eq!(live.finalize(), resumed.finalize(), "count {count}");
    }
    // Under 4 GiB the high word stays zero, the bytes snarkjs writes.
    let small = Transcript::from_partial_hash(&blob(1 << 20))
        .unwrap()
        .partial_hash();
    assert_eq!(small[196..200], [0; 4]);
}

/// snarkjs' `fromPartialHash` reads the high word this writes, and resumes to the
/// response hash of the hasher the snapshot was taken from.
#[test]
fn snarkjs_resumes_a_snapshot_past_4_gib() {
    let bin = PathBuf::from(resources::snarkjs_bin());
    let misc = bin
        .parent()
        .and_then(|d| d.parent())
        .map(|d| d.join("src/misc.js"))
        .filter(|m| m.is_file());
    let Some(misc) = misc else {
        resources::skip(format_args!(
            "snarkjs_resumes_a_snapshot_past_4_gib: no src/misc.js beside {} \
             (point $SNARKJS at snarkjs 0.7.6 or 0.8.1's build/cli.cjs)",
            bin.display()
        ));
        return;
    };
    let script = "const misc = await import(process.argv[1]);\n\
        const h = misc.fromPartialHash(new Uint8Array(Buffer.from(process.argv[2], 'hex')));\n\
        h.update(new Uint8Array(Buffer.from(process.argv[3], 'hex')));\n\
        console.log(Buffer.from(h.digest()).toString('hex'));";
    let pubkey: Vec<u8> = (0..768u32).map(|i| (i * 13 + 1) as u8).collect();
    for count in COUNTS {
        let stored = Transcript::from_partial_hash(&blob(count))
            .unwrap()
            .partial_hash();
        let out = std::process::Command::new("node")
            .args(["--input-type=module", "-e", script])
            .arg(format!("file://{}", misc.display()))
            .arg(hex(&stored))
            .arg(hex(&pubkey))
            .output()
            .expect("node");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut live = Transcript::from_partial_hash(&blob(count)).unwrap();
        live.update(&pubkey);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            hex(&live.finalize()),
            "count {count}"
        );
    }
}
