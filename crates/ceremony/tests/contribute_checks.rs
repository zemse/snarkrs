//! What a contribution looks at before it draws a key: that the file is at the state asked
//! for, that its points are the ones its last contribution left, that none a ptau holds is
//! the point at infinity, and that the key will have locked memory where that is asked for.
//!
//! A zkey's sections 8 and 9 do hold the point at infinity, for a wire no constraint uses and
//! for a ptau nobody contributed to, and there it stays: the contributions on such a key are
//! held to snarkjs' bytes, its RNG pinned as in `tests/bellman.rs`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}
mod multiplier {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/multiplier.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::Command;

use snarkrs_ceremony::progress::ContributeOptions;
use snarkrs_ceremony::transcript::{parse_digest, rng_from_entropy_with, Digest};
use snarkrs_ceremony::{
    bellman, challenge, contribute, phase1, prepare, setup, CeremonyCurve, CeremonyError,
    ContributionState, KeySource,
};
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::Bn254;

const POWER: u32 = 5;

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-contribute-checks-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn pinned(seed: u8) -> KeySource<'static> {
    KeySource::Rng(rng_from_entropy_with(&[seed; 64], "checks"))
}

/// Where section `id` of the binfile `bytes` starts and how long it is.
fn section(bytes: &[u8], id: u32) -> (usize, usize) {
    let mut at = 12;
    loop {
        let sid = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[at + 4..at + 12].try_into().unwrap()) as usize;
        at += 12;
        if sid == id {
            return (at, len);
        }
        at += len;
    }
}

/// `src` at `dst` with `new` over section `id` from byte `at` of it on.
fn edited(src: &Path, dst: &Path, id: u32, at: usize, new: &[u8]) {
    let mut bytes = std::fs::read(src).unwrap();
    let (from, len) = section(&bytes, id);
    assert!(at + new.len() <= len);
    bytes[from + at..from + at + new.len()].copy_from_slice(new);
    std::fs::write(dst, bytes).unwrap();
}

fn body(path: &Path, id: u32) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    let (from, len) = section(&bytes, id);
    bytes[from..from + len].to_vec()
}

/// `got` is a refusal that says `why`, and `out` was not written, nor a stage beside it.
fn refused<T: std::fmt::Debug>(got: Result<T, CeremonyError>, why: &str, out: &Path) {
    let e = got.expect_err(why).to_string();
    assert!(e.contains(why), "{why}: {e}");
    assert!(!out.exists(), "{why}: written");
    for f in std::fs::read_dir(out.parent().unwrap()).unwrap() {
        let name = f.unwrap().file_name();
        assert!(!name.to_string_lossy().contains("stage"), "{why}: {name:?}");
    }
}

/// A ptau nobody contributed to and two contributions on it, one on the other.
fn ptaus<C: CeremonyCurve>(dir: &Path) -> [PathBuf; 3] {
    let files = ["0", "1", "2"].map(|n| dir.join(format!("{n}.ptau")));
    let [fresh, one, two] = &files;
    let key = C::cpu_key_scale();
    phase1::ptau_new::<C>(POWER, fresh).unwrap();
    phase1::contribute::<C>(fresh, one, Some("one"), pinned(1), key).unwrap();
    phase1::contribute::<C>(one, two, None, pinned(2), key).unwrap();
    files
}

/// The multiplier's initial key on `ptau`, prepared here.
fn zkey<C: CeremonyCurve>(dir: &Path, ptau: &Path) -> PathBuf {
    let [r1cs, ready, zkey] = ["c.r1cs", "ready.ptau", "0.zkey"].map(|n| dir.join(n));
    std::fs::write(&r1cs, multiplier::r1cs(C::ID)).unwrap();
    prepare::prepare_phase2::<C>(ptau, &ready, C::cpu_group_fft(), &Default::default()).unwrap();
    let msm = C::cpu_msm();
    setup::setup::<C>(&r1cs, &ready, &zkey, &msm, &Default::default()).unwrap();
    zkey
}

fn phase1_points<C: CeremonyCurve>(tag: &str) {
    let dir = scratch(&format!("points-{tag}"));
    let [fresh, one, two] = ptaus::<C>(&dir);
    let (bad, out) = (dir.join("bad"), dir.join("out"));
    let key = C::cpu_key_scale();
    let contribute =
        |from: &Path| phase1::contribute::<C>(from, &out, None, KeySource::Entropy("x"), key);

    // The point at infinity anywhere in the five sections.
    let n = 1usize << POWER;
    let (g1, g2) = (vec![0u8; C::SG1], vec![0u8; C::SG2]);
    for (id, at, zero) in [
        (2, 0, &g1),
        (2, 2 * n - 2, &g1),
        (3, n - 1, &g2),
        (4, 7, &g1),
        (5, n - 1, &g1),
    ] {
        edited(&two, &bad, id, at * zero.len(), zero);
        let why = format!("section {id}: contribute: point {at} is the point at infinity");
        refused(contribute(&bad), &why, &out);
    }
    let ch = dir.join("challenge");
    challenge::export_challenge::<C>(&two, &ch).unwrap();
    let mut bytes = std::fs::read(&ch).unwrap();
    let last = bytes.len() - C::SG2;
    bytes[last..].fill(0);
    std::fs::write(&bad, bytes).unwrap();
    let got = challenge::challenge_contribute::<C>(&bad, &out, KeySource::Entropy("x"), key);
    refused(got, "betaG2: point 0 is the point at infinity", &out);

    // The points of one file under the records of another, a section at a time, and a file
    // without a record that is not the one `powersoftau new` writes.
    for (id, what) in [
        (2, "tauG1[1]"),
        (3, "tauG2[1]"),
        (4, "alphaTauG1[0]"),
        (5, "betaTauG1[0]"),
        (6, "betaG2"),
    ] {
        for (records, points) in [(&two, &one), (&fresh, &two), (&one, &fresh)] {
            edited(records, &bad, id, 0, &body(points, id));
            let why = format!("{what} is not the point the last contribution's record holds");
            refused(contribute(&bad), &why, &out);
        }
    }
    contribute(&two).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_ptau_that_is_not_its_records_is_refused() {
    phase1_points::<Bn254>("bn254");
    phase1_points::<Bls12_381>("bls12381");
}

fn phase2_delta<C: CeremonyCurve>(tag: &str) {
    let dir = scratch(&format!("delta-{tag}"));
    let [_, one, _] = ptaus::<C>(&dir);
    let init = zkey::<C>(&dir, &one);
    let key = C::cpu_key_scale();
    let (first, other) = (dir.join("1.zkey"), dir.join("1b.zkey"));
    contribute::contribute::<C>(&init, &first, None, pinned(3), key).unwrap();
    contribute::contribute::<C>(&init, &other, None, pinned(4), key).unwrap();
    // alpha1, beta1, beta2, gamma2, delta1, delta2 end section 2.
    let len = body(&first, 2).len();
    let (d1, d2) = (len - C::SG1 - C::SG2, len - C::SG2);
    let (bad, out) = (dir.join("bad.zkey"), dir.join("out"));
    let theirs = body(&other, 2);
    for (from, at, to, why) in [
        (
            &first,
            d1,
            d2,
            "delta_1 is not the point the last contribution's record holds",
        ),
        (
            &first,
            d2,
            len,
            "delta_1 and delta_2 are not the same multiple",
        ),
        (&init, d1, len, "delta_1 is not the generator"),
    ] {
        edited(from, &bad, 2, at, &theirs[at..to]);
        let got = contribute::contribute::<C>(&bad, &out, None, KeySource::Entropy("x"), key);
        refused(got, why, &out);
        let params = dir.join("bad.mpcparams");
        bellman::export_bellman::<C>(&bad, &params).unwrap();
        let got = bellman::bellman_contribute::<C>(&params, &out, KeySource::Entropy("x"), key);
        refused(got, why, &out);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_zkey_whose_delta_is_not_its_records_is_refused() {
    phase2_delta::<Bn254>("bn254");
    phase2_delta::<Bls12_381>("bls12381");
}

/// The state is what the last contribution printed, and another is refused.
fn states<C: CeremonyCurve>(tag: &str) {
    let dir = scratch(&format!("states-{tag}"));
    let key = C::cpu_key_scale();
    let [a, b, out] = ["a.ptau", "b.ptau", "out"].map(|n| dir.join(n));
    let is = |s: ContributionState, n, name: Option<&str>, hash: Digest| {
        assert_eq!((s.contributions, s.last_name.as_deref()), (n, name));
        assert_eq!(s.hash, hash);
    };
    let expecting = |hash| ContributeOptions::default().expecting(hash);
    let elsewhere = [5; 64];

    let first = phase1::ptau_new::<C>(POWER, &a).unwrap();
    is(phase1::contribution_state::<C>(&a).unwrap(), 0, None, first);
    let run = |from: &Path, to: &Path, name, hash| {
        phase1::contribute_with::<C>(from, to, name, pinned(6), key, &expecting(hash))
    };
    refused(run(&a, &b, None, elsewhere), "not the one expected", &b);
    let report = run(&a, &b, Some("Alice"), first).unwrap();
    let (state, next) = (phase1::contribution_state::<C>(&b), report.next_challenge);
    is(state.unwrap(), 1, Some("Alice"), next);
    refused(run(&b, &out, None, first), "not the one expected", &out);

    // The challenge exported from it is at the same hash.
    let ch = dir.join("challenge");
    challenge::export_challenge::<C>(&b, &ch).unwrap();
    let hash = challenge::challenge_hash(&ch, &Default::default()).unwrap();
    assert_eq!(hash, next);
    let info = challenge::challenge_info::<C>(&ch).unwrap();
    assert_eq!(info.power, POWER);
    assert_eq!(info.claimed_previous_response, report.response_hash);
    let run = |to: &Path, hash| {
        challenge::challenge_contribute_with::<C>(&ch, to, pinned(7), key, &expecting(hash))
    };
    refused(run(&out, elsewhere), "not the one expected", &out);
    run(&dir.join("response"), next).unwrap();

    let init = zkey::<C>(&dir, &b);
    let circuit: Digest = body(&init, 10)[..64].try_into().unwrap();
    let state = contribute::contribution_state::<C>(&init).unwrap();
    is(state, 0, None, circuit);
    let one = dir.join("1.zkey");
    let run = |from: &Path, to: &Path, hash| {
        contribute::contribute_with::<C>(from, to, Some("Bob"), pinned(8), key, &expecting(hash))
    };
    refused(run(&init, &one, elsewhere), "not the one expected", &one);
    let report = run(&init, &one, circuit).unwrap();
    let state = contribute::contribution_state::<C>(&one).unwrap();
    is(state, 1, Some("Bob"), report.hash);
    refused(run(&one, &out, circuit), "not the one expected", &out);

    let params = dir.join("1.mpcparams");
    bellman::export_bellman::<C>(&one, &params).unwrap();
    let state = bellman::contribution_state::<C>(&params).unwrap();
    is(state, 1, None, report.hash);
    let run = |to: &Path, hash| {
        bellman::bellman_contribute_with::<C>(&params, to, pinned(9), key, &expecting(hash))
    };
    refused(run(&out, circuit), "not the one expected", &out);
    run(&out, report.hash).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_contribution_builds_on_the_state_asked_for() {
    states::<Bn254>("bn254");
    states::<Bls12_381>("bls12381");
}

#[test]
fn a_hash_is_read_from_what_is_published() {
    let hash: Digest = core::array::from_fn(|i| i as u8 * 3);
    let rows: Vec<String> = hash
        .chunks(16)
        .map(|row| {
            let words = row
                .chunks(4)
                .map(|w| w.iter().map(|b| format!("{b:02X}")).collect());
            format!("\t\t{}\n", words.collect::<Vec<String>>().join(" "))
        })
        .collect();
    assert_eq!(parse_digest(&rows.concat()).unwrap(), hash);
    assert!(parse_digest(&rows[1..].concat()).is_err());
}

/// The package directory behind the `snarkjs` in use, for importing `src/*.js` directly.
fn snarkjs_pkg() -> Option<PathBuf> {
    let bin = resources::snarkjs_bin();
    let path = if bin.contains('/') {
        PathBuf::from(bin)
    } else {
        let out = Command::new("which").arg(bin).output().ok()?;
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    };
    std::fs::canonicalize(path)
        .ok()?
        .ancestors()
        .find(|d| d.join("src/zkey_contribute.js").is_file())
        .map(Path::to_path_buf)
}

/// A key on a ptau nobody contributed to, whose every Lagrange point but the first is the
/// point at infinity, and one with that point put in both sections: the file a contribution
/// writes is snarkjs', the points at infinity where they were.
fn infinity<C: CeremonyCurve>(tag: &str, pkg: &Path) {
    let dir = scratch(&format!("infinity-{tag}"));
    let [fresh, one, _] = ptaus::<C>(&dir);
    let on_fresh = dir.join("fresh.zkey");
    std::fs::rename(zkey::<C>(&dir, &fresh), &on_fresh).unwrap();
    let (some, both) = (zkey::<C>(&dir, &one), dir.join("both.zkey"));
    let zero = vec![0u8; C::SG1];
    edited(&some, &both, 8, 0, &zero);
    edited(&both, &both, 9, C::SG1, &zero);
    let at_infinity = |path: &Path| -> usize {
        [8, 9]
            .iter()
            .flat_map(|&id| {
                let zeros = body(path, id)
                    .chunks(C::SG1)
                    .map(|p| p == zero)
                    .collect::<Vec<_>>();
                zeros.into_iter().filter(|z| *z)
            })
            .count()
    };
    assert!(at_infinity(&on_fresh) > 0 && at_infinity(&both) >= 2);
    for from in [&on_fresh, &both] {
        let (ours, theirs) = (dir.join("ours.zkey"), dir.join("theirs.zkey"));
        let source = KeySource::Rng(rng_from_entropy_with(&[11; 64], "pinned"));
        contribute::contribute::<C>(from, &ours, Some("n"), source, C::cpu_key_scale()).unwrap();
        let script = dir.join("run.mjs");
        std::fs::write(
            &script,
            format!(
                r#"import crypto from "crypto";
const OS = new Uint8Array(64).fill(11);
crypto.randomFillSync = (a) => {{ a.set(OS.subarray(0, a.length)); return a; }};
const {{ default: run }} = await import({:?});
await run({from:?}, {theirs:?}, "n", "pinned");
process.exit(0);
"#,
                pkg.join("src/zkey_contribute.js"),
            ),
        )
        .unwrap();
        let out = Command::new("node").arg(&script).output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{tag} {}: {log}", from.display());
        let same = std::fs::read(&ours).unwrap() == std::fs::read(&theirs).unwrap();
        assert!(same, "{tag} {}: not snarkjs' bytes", from.display());
        assert_eq!(at_infinity(&ours), at_infinity(from));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn infinity_in_a_zkey_is_scaled_as_snarkjs_does() {
    let Some(pkg) = snarkjs_pkg() else {
        resources::skip("no snarkjs package to pin the RNG of");
        return;
    };
    infinity::<Bn254>("bn254", &pkg);
    infinity::<Bls12_381>("bls12381", &pkg);
}

/// With no room to lock memory, by policy, in a process of its own whose limit this lowers.
#[cfg(unix)]
mod no_room {
    use std::sync::{Arc, Mutex};

    use snarkrs_ceremony::memory::{self, MemoryReport, SecretMemory};
    use snarkrs_ceremony::progress::{Progress, ProgressSink};
    use snarkrs_field::secmem;

    use super::*;

    const CHILD: &str = "SNARKRS_NO_ROOM";

    #[derive(Default)]
    struct Said(Mutex<Vec<MemoryReport>>);

    impl Progress for Said {
        fn phase(&self, _: &str, _: Option<u64>) {}
        fn advance(&self, _: u64) {}
        fn memory(&self, report: &MemoryReport) {
            self.0.lock().unwrap().push(report.clone());
        }
    }

    #[test]
    fn the_policy_decides_when_nothing_can_be_locked() {
        if std::env::var_os(CHILD).is_none() {
            let test = "no_room::the_policy_decides_when_nothing_can_be_locked";
            let out = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{text}");
            return;
        }
        let limit = libc::rlimit {
            rlim_cur: 64 << 10,
            rlim_max: 64 << 10,
        };
        // SAFETY: `limit` is a valid `rlimit`.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &limit) }, 0);
        assert_eq!(secmem::lock_limit(), Some(64 << 10));

        let dir = scratch("no-room");
        let [from, want, out] = ["0.ptau", "1.ptau", "out"].map(|n| dir.join(n));
        phase1::ptau_new::<Bn254>(POWER, &from).unwrap();
        let key = Bn254::cpu_key_scale();
        let said = Arc::new(Said::default());
        let run = |to: &Path, policy| {
            let options = ContributeOptions::default()
                .with_memory(policy)
                .with_progress(ProgressSink::shared(said.clone()));
            phase1::contribute_with::<Bn254>(&from, to, None, pinned(1), key, &options)
        };
        // Best effort, the default: it goes on, says so, and the bytes are the same.
        run(&want, SecretMemory::BestEffort).unwrap();
        let reports = std::mem::take(&mut *said.0.lock().unwrap());
        assert_eq!(reports.len(), 2);
        for r in &reports {
            assert!(r.failure.is_some() && r.limit == Some(64 << 10), "{r:?}");
            assert!(r.needed > 64 << 10, "{r:?}");
        }
        phase1::contribute::<Bn254>(&from, &out, None, pinned(1), key).unwrap();
        assert_eq!(std::fs::read(&want).unwrap(), std::fs::read(&out).unwrap());
        std::fs::remove_file(&out).unwrap();

        refused(
            run(&out, SecretMemory::Locked),
            "cannot be locked in RAM",
            &out,
        );
        assert!(memory::check::<Bn254>(SecretMemory::Locked, key).is_err());
        assert!(memory::check::<Bn254>(SecretMemory::BestEffort, key).is_ok());
        let either = run(&out, SecretMemory::LockedOrNoSwap);
        match secmem::swap_present() {
            true => refused(either, "may write it to its swap", &out),
            false => drop(either.unwrap()),
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
