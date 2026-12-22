//! The exported verifiers on keys and chains the loader refuses: the Solidity contract
//! where a precompile is missing, and both exports on a key whose points fail the
//! loader's gates.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};

fn tmp_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-ceremony-zkey-audit-solidity-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compile `source` with solc and deploy it to the anvil at `url`, returning its address.
fn deploy(url: &str, source: &Path) -> String {
    let out = run(std::process::Command::new("solc")
        .args(["--optimize", "--bin"])
        .arg(source));
    let bin = out
        .lines()
        .skip_while(|l| !l.starts_with("Binary"))
        .nth(1)
        .expect("solc printed no binary")
        .trim()
        .to_owned();
    let json = run(std::process::Command::new("cast").args([
        "send",
        "--rpc-url",
        url,
        "--private-key",
        // anvil's first well-known dev account.
        "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",
        "--json",
        "--create",
        &format!("0x{bin}"),
    ]));
    let receipt: serde_json::Value = serde_json::from_str(&json).unwrap();
    receipt["contractAddress"].as_str().unwrap().to_owned()
}

fn run(cmd: &mut std::process::Command) -> String {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("running {cmd:?}: {e}"));
    assert!(
        out.status.success(),
        "{cmd:?} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// An anvil killed on drop.
struct Anvil(std::process::Child, String);

impl Drop for Anvil {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// groth16-soundness-3: the BN254 verifier read the pairing's answer from memory without
/// checking the call returned one, so where `0x08` has no code the verdict was the low bit
/// of `vk_x.x`, which a free public signal grinds to 1 for any proof. Deployed with each
/// precompile pointed at an empty account, the contract now refuses a garbage proof under
/// every public input, and still accepts the real proof as generated.
#[test]
fn the_bn254_verifier_fails_closed_without_its_precompiles() {
    let have = |bin: &str| {
        std::process::Command::new(bin)
            .arg("--version")
            .output()
            .is_ok()
    };
    if !(have("solc") && have("anvil") && have("cast")) {
        resources::skip("solc, anvil or cast is not installed");
        return;
    }
    let art = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts/tiny_mul");
    if !resources::complete_files(
        &art,
        &["circuit.zkey", "proof.json", "public.json"],
        "the_bn254_verifier_fails_closed...",
    ) {
        return;
    }
    let dir = tmp_dir("solidity");
    let port = 40000 + (std::process::id() % 20000) as u16;
    let url = format!("http://127.0.0.1:{port}");
    let anvil = Anvil(
        std::process::Command::new("anvil")
            .args(["--port", &port.to_string(), "--silent"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawning anvil"),
        url.clone(),
    );
    let up = (0..100).any(|_| {
        let ok = std::process::Command::new("cast")
            .args(["chain-id", "--rpc-url", &anvil.1])
            .output()
            .is_ok_and(|o| o.status.success());
        if !ok {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        ok
    });
    assert!(up, "anvil did not come up on {url}");

    let source = snarkrs_ceremony::solidity::solidity_verifier(&art.join("circuit.zkey")).unwrap();
    let call = |addr: &str, a: &str, b: &str, c: &str, public: &str| -> bool {
        let out = run(std::process::Command::new("cast").args([
            "call",
            "--rpc-url",
            &url,
            addr,
            "verifyProof(uint256[2],uint256[2][2],uint256[2],uint256[3])(bool)",
            a,
            b,
            c,
            public,
        ]));
        match out.trim() {
            "true" => true,
            "false" => false,
            other => panic!("verifyProof returned {other:?}"),
        }
    };

    let real = dir.join("real.sol");
    std::fs::write(&real, &source).unwrap();
    let real = deploy(&url, &real);
    let p: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(art.join("proof.json")).unwrap()).unwrap();
    let public: Vec<String> =
        serde_json::from_str(&std::fs::read_to_string(art.join("public.json")).unwrap()).unwrap();
    let s = |v: &serde_json::Value| v.as_str().unwrap().to_owned();
    let (a, b, c) = (
        format!("[{},{}]", s(&p["pi_a"][0]), s(&p["pi_a"][1])),
        format!(
            "[[{},{}],[{},{}]]",
            s(&p["pi_b"][0][1]),
            s(&p["pi_b"][0][0]),
            s(&p["pi_b"][1][1]),
            s(&p["pi_b"][1][0])
        ),
        format!("[{},{}]", s(&p["pi_c"][0]), s(&p["pi_c"][1])),
    );
    let valid_public = format!("[{}]", public.join(","));
    assert!(call(&real, &a, &b, &c, &valid_public), "the real proof");

    // An address with no code on any hardfork anvil runs.
    for missing in ["0x08", "0x07", "0x06"] {
        let call_to = format!("staticcall(gas(), {missing},");
        assert!(source.contains(&call_to));
        let broken = dir.join(format!("no{missing}.sol"));
        std::fs::write(
            &broken,
            source.replace(&call_to, "staticcall(gas(), 0xdead00,"),
        )
        .unwrap();
        let addr = deploy(&url, &broken);
        assert!(
            !call(&addr, &a, &b, &c, &valid_public),
            "{missing}: the real proof"
        );
        for s0 in 1..=16 {
            let public = format!("[{s0},{},{}]", public[1], public[2]);
            assert!(
                !call(&addr, "[1,2]", "[[0,0],[0,0]]", "[1,2]", &public),
                "{missing}: a garbage proof was accepted for public[0] = {s0}"
            );
        }
    }
    drop(anvil);
    let _ = std::fs::remove_dir_all(&dir);
}

/// formats-inputs-9: the vkey and Solidity exporters skipped the loader's point gates, so
/// a key with `alpha_1` at infinity, which the loader refuses, exported a verifier that
/// accepts `A = vk_x`, `B = gamma_2`, `C = 0` for any input. Every export now refuses it,
/// and an IC point off the curve, on both curves; the untouched key still exports.
#[test]
fn the_exports_refuse_what_the_loader_refuses() {
    for (curve, root) in [("bn254", "artifacts"), ("bls12-381", "artifacts-bls12381")] {
        let zkey = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench")
            .join(root)
            .join("tiny_mul/circuit.zkey");
        if !zkey.is_file() {
            resources::skip(format_args!("no {}", zkey.display()));
            continue;
        }
        let dir = tmp_dir(&format!("exports-{curve}"));
        let file = snarkrs_formats::binfile::BinFile::open(&zkey, b"zkey", 2).unwrap();
        let body = |id: u32| {
            let s = file.sections().iter().find(|s| s.id == id).unwrap();
            (s.start, s.len)
        };
        let ((header, _), (ic, ic_len)) = (body(2), body(3));
        drop(file);
        // `n8q`, q, `n8r`, r, then three u32 counts before alpha_1.
        let pristine = std::fs::read(&zkey).unwrap();
        let n8q = u32::from_le_bytes(pristine[header..header + 4].try_into().unwrap()) as usize;
        let at = header + 4 + n8q;
        let n8r = u32::from_le_bytes(pristine[at..at + 4].try_into().unwrap()) as usize;
        let alpha = at + 4 + n8r + 12;
        let g1 = 2 * n8q;
        assert_eq!(ic_len % g1, 0);

        let exports = |key: &Path| -> Vec<(&str, Result<(), String>)> {
            let mut out = vec![
                (
                    "formats vkey",
                    snarkrs_formats::export_json::zkey_export_verificationkey(key, Vec::new())
                        .map_err(|e| e.to_string()),
                ),
                (
                    "solidity",
                    snarkrs_ceremony::solidity::solidity_verifier(key)
                        .map(drop)
                        .map_err(|e| e.to_string()),
                ),
            ];
            if curve == "bn254" {
                out.push((
                    "ceremony vkey",
                    snarkrs_ceremony::vkey::export_verification_key(key, &dir.join("vkey.json"))
                        .map_err(|e| e.to_string()),
                ));
            }
            out
        };
        for (what, got) in exports(&zkey) {
            got.unwrap_or_else(|e| panic!("{curve}: {what}: the untouched key: {e}"));
        }

        let bad = dir.join("bad.zkey");
        let mut bytes = pristine.clone();
        bytes[alpha..alpha + g1].fill(0);
        std::fs::write(&bad, &bytes).unwrap();
        for (what, got) in exports(&bad) {
            let err = got.expect_err(&format!("{curve}: {what} exported alpha at infinity"));
            assert!(
                err.contains("alpha_g1 is the point at infinity"),
                "{curve}: {what}: {err}"
            );
        }

        // The low bit of IC[1]'s y flipped: still below q, and off the curve.
        let mut bytes = pristine.clone();
        bytes[ic + g1 + n8q] ^= 1;
        std::fs::write(&bad, &bytes).unwrap();
        for (what, got) in exports(&bad) {
            let err = got.expect_err(&format!("{curve}: {what} exported IC off the curve"));
            assert!(
                err.contains("ic[1] is not a valid G1 point")
                    || err.contains("IC point 1 is off the curve"),
                "{curve}: {what}: {err}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A plonk or fflonk zkey has its own section 2, which the verifier exports read far
/// enough to give a confusing error before they skipped the protocol id. Section 1
/// patched to plonk's 2 is now refused as that, by every export, on both curves.
#[test]
fn the_exports_refuse_a_key_of_another_protocol() {
    for (curve, root) in [("bn254", "artifacts"), ("bls12-381", "artifacts-bls12381")] {
        let zkey = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench")
            .join(root)
            .join("tiny_mul/circuit.zkey");
        if !zkey.is_file() {
            resources::skip(format_args!("no {}", zkey.display()));
            continue;
        }
        let dir = tmp_dir(&format!("protocol-{curve}"));
        let file = snarkrs_formats::binfile::BinFile::open(&zkey, b"zkey", 2).unwrap();
        let s1 = file.sections().iter().find(|s| s.id == 1).unwrap().start;
        drop(file);
        let mut bytes = std::fs::read(&zkey).unwrap();
        bytes[s1..s1 + 4].copy_from_slice(&2u32.to_le_bytes());
        let bad = dir.join("plonk.zkey");
        std::fs::write(&bad, &bytes).unwrap();

        let mut got = vec![
            (
                "formats vkey",
                snarkrs_formats::export_json::zkey_export_verificationkey(&bad, Vec::new())
                    .map_err(|e| e.to_string()),
            ),
            (
                "solidity",
                snarkrs_ceremony::solidity::solidity_verifier(&bad)
                    .map(drop)
                    .map_err(|e| e.to_string()),
            ),
        ];
        if curve == "bn254" {
            got.push((
                "ceremony vkey",
                snarkrs_ceremony::vkey::export_verification_key(&bad, &dir.join("vkey.json"))
                    .map_err(|e| e.to_string()),
            ));
        }
        for (what, got) in got {
            let err = got.expect_err(&format!("{curve}: {what} exported a plonk key"));
            assert!(
                err.contains("unsupported protocol id 2"),
                "{curve}: {what}: {err}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
