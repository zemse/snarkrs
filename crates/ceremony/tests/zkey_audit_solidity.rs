//! The exported Solidity verifier on a chain where a precompile is missing.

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
