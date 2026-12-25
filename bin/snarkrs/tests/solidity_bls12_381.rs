//! The BLS12-381 Solidity verifier, run on a real EVM with the EIP-2537 precompiles.
//!
//! For every artifact under `bench/artifacts-bls12381`, `zkey export solidityverifier`
//! writes the contract, `solc` compiles it, and it is deployed to a throwaway `anvil` on
//! the Prague hardfork. Proofs from `groth16 prove --backend cpu`, the artifact's
//! checked-in `proof.json`, and (when `SNARKJS` names 0.7.6 or 0.8.1) a fresh `snarkjs groth16
//! prove` go through `zkey export soliditycalldata` into `verifyProof`, which must
//! answer `true`; the tamperings in [`cases`] must answer `false`. The first artifact is
//! also deployed to a Cancun `anvil`, which has no BLS12-381 precompiles, where the valid
//! proof must answer `false` too. A circuit with no public signals gets a test of its own.
//!
//! Skips with a message when `solc`, `anvil`, `cast` or the artifacts are absent, and
//! fails instead under `G16_REQUIRE_TESTS=1`.

mod resources {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/resources.rs"
    ));
}

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use ark_ec::short_weierstrass::SWCurveConfig;
use num_bigint::BigUint;
use snarkrs_ceremony::r1cs::{R1CS_MAGIC, R1CS_MAX_VERSION};
use snarkrs_ceremony::write::BinFileWriter;
use snarkrs_field::bls12_381::{g1, g2, Fq, Fq2, Fr, G1Affine, G2Affine};
use snarkrs_field::{CurveId, Field};

/// anvil's first well-known dev account.
const DEV_KEY: &str = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80";

fn artifacts() -> Vec<(String, PathBuf)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/artifacts-bls12381");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .map(|it| {
            it.flatten()
                .map(|e| e.path())
                .filter(|d| {
                    ["circuit.zkey", "circuit.wtns", "proof.json", "public.json"]
                        .iter()
                        .all(|f| d.join(f).is_file())
                })
                .collect()
        })
        .unwrap_or_default();
    dirs.sort_by_key(|d| std::fs::metadata(d.join("circuit.zkey")).map_or(0, |m| m.len()));
    dirs.into_iter()
        .map(|d| (d.file_name().unwrap().to_string_lossy().into_owned(), d))
        .collect()
}

fn have(bin: &str) -> bool {
    Command::new(bin).arg("--version").output().is_ok()
}

/// snarkjs 0.7.6 or 0.8.1, named by `SNARKJS`, or none.
fn snarkjs_bin() -> Option<String> {
    let bin = resources::snarkjs_bin();
    let out = resources::snarkjs_at(&bin).arg("--help").output().ok()?;
    resources::snarkjs_version(&out.stdout).map(|_| bin)
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "snarkrs-bls-solidity-{test}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(cmd: &mut Command) -> String {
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

fn snarkrs(dir: &Path, line: &str) -> String {
    run(Command::new(env!("CARGO_BIN_EXE_snarkrs"))
        .args(line.split_whitespace())
        .current_dir(dir)
        .env("SNARKRS_NO_TIPS", "1")
        .stdin(Stdio::null()))
}

/// An anvil on its own port and hardfork, killed on drop.
struct Anvil {
    child: Child,
    url: String,
}

impl Anvil {
    fn start(hardfork: &str, slot: u32) -> Self {
        let port = 20000 + ((std::process::id() * 3 + slot) % 20000) as u16;
        let child = Command::new("anvil")
            .args([
                "--port",
                &port.to_string(),
                "--hardfork",
                hardfork,
                "--silent",
                // The 256 public signals of sha256 and keccak256 are past EIP-170's limit,
                // in snarkjs' contract too.
                "--disable-code-size-limit",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawning anvil");
        let anvil = Self {
            child,
            url: format!("http://127.0.0.1:{port}"),
        };
        for _ in 0..100 {
            let up = Command::new("cast")
                .args(["chain-id", "--rpc-url", &anvil.url])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            if up {
                return anvil;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        panic!("anvil did not come up on {}", anvil.url);
    }

    /// Deploy `bin`, solc's hex, returning the address.
    fn deploy(&self, bin: &str) -> String {
        let json = run(Command::new("cast").args([
            "send",
            "--rpc-url",
            &self.url,
            "--private-key",
            DEV_KEY,
            "--json",
            "--create",
            &format!("0x{bin}"),
        ]));
        let receipt: serde_json::Value = serde_json::from_str(&json).unwrap();
        receipt["contractAddress"].as_str().unwrap().to_owned()
    }

    fn call(&self, addr: &str, c: &Calldata) -> bool {
        let out = run(Command::new("cast")
            .args(["call", "--rpc-url", &self.url, addr, &c.signature()])
            .args(c.args()));
        match out.trim() {
            "true" => true,
            "false" => false,
            other => panic!("verifyProof returned {other:?}"),
        }
    }

    /// Gas used by a transaction calling `verifyProof` with a generous limit, as in the
    /// BN254 test (`crates/ceremony/tests/solidity.rs`).
    fn gas_used(&self, addr: &str, c: &Calldata) -> u64 {
        let json = run(Command::new("cast")
            .args([
                "send",
                "--rpc-url",
                &self.url,
                "--private-key",
                DEV_KEY,
                "--gas-limit",
                "2000000",
                "--json",
                addr,
                &c.signature(),
            ])
            .args(c.args()));
        let receipt: serde_json::Value = serde_json::from_str(&json).unwrap();
        let used = receipt["gasUsed"]
            .as_str()
            .unwrap()
            .trim_start_matches("0x");
        u64::from_str_radix(used, 16).unwrap()
    }
}

impl Drop for Anvil {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Compile `source` with `solc`, returning the one contract's hex.
fn compile(source: &Path) -> String {
    let out = run(Command::new("solc")
        .args(["--optimize", "--bin"])
        .arg(source));
    out.lines()
        .skip_while(|l| !l.starts_with("Binary"))
        .nth(1)
        .expect("solc printed no binary")
        .trim()
        .to_owned()
}

/// `verifyProof`'s arguments as numbers: `a` and `c` four words, `b` eight.
#[derive(Clone)]
struct Calldata {
    a: Vec<BigUint>,
    b: Vec<BigUint>,
    c: Vec<BigUint>,
    public: Vec<BigUint>,
}

impl Calldata {
    /// `zkey export soliditycalldata` output.
    fn parse(text: &str) -> Self {
        let v: Vec<Vec<String>> = serde_json::from_str(&format!("[{text}]")).unwrap();
        let words = |xs: &[String]| -> Vec<BigUint> {
            xs.iter()
                .map(|h| {
                    let h = h.strip_prefix("0x").unwrap();
                    assert_eq!(h.len(), 64, "{h}");
                    BigUint::parse_bytes(h.as_bytes(), 16).unwrap()
                })
                .collect()
        };
        assert_eq!(v.len(), 4);
        let c = Self {
            a: words(&v[0]),
            b: words(&v[1]),
            c: words(&v[2]),
            public: words(&v[3]),
        };
        assert_eq!((c.a.len(), c.b.len(), c.c.len()), (4, 8, 4));
        c
    }

    fn signature(&self) -> String {
        format!(
            "verifyProof(uint256[4],uint256[8],uint256[4],uint256[{}])(bool)",
            self.public.len()
        )
    }

    fn args(&self) -> [String; 4] {
        let arr = |xs: &[BigUint]| {
            let xs: Vec<String> = xs
                .iter()
                .map(|x| format!("0x{}", x.to_str_radix(16)))
                .collect();
            format!("[{}]", xs.join(","))
        };
        [arr(&self.a), arr(&self.b), arr(&self.c), arr(&self.public)]
    }
}

fn p() -> BigUint {
    snarkrs_field::biguint::modulus::<Fq>()
}

fn r() -> BigUint {
    snarkrs_field::biguint::modulus::<Fr>()
}

/// An `Fp` as calldata's `(hi, lo)`.
fn split(x: &BigUint) -> [BigUint; 2] {
    [x >> 256, x & ((BigUint::from(1u8) << 256) - 1u8)]
}

fn join(hi: &BigUint, lo: &BigUint) -> BigUint {
    (hi << 256) | lo
}

fn fp_words(x: &Fq) -> [BigUint; 2] {
    split(&snarkrs_field::biguint::to_biguint(x))
}

/// A point on `y^2 = x^3 + b` outside the order-r subgroup, from the smallest `x` that
/// gives one. Almost every curve point qualifies, since both cofactors are large.
fn g1_outside_subgroup() -> Vec<BigUint> {
    (1u64..)
        .find_map(|i| {
            let x = Fq::from(i);
            let y = (x.square() * x + g1::Config::COEFF_B).sqrt()?;
            let pt = G1Affine::new_unchecked(x, y);
            (pt.is_on_curve() && !pt.is_in_correct_subgroup_assuming_on_curve()).then_some(pt)
        })
        .map(|pt| [pt.x, pt.y].iter().flat_map(fp_words).collect())
        .unwrap()
}

/// [`g1_outside_subgroup`] on the twist.
fn g2_outside_subgroup() -> Vec<BigUint> {
    (1u64..)
        .find_map(|i| {
            let x = Fq2::new(Fq::from(i), Fq::from(1u64));
            let y = (x.square() * x + g2::Config::COEFF_B).sqrt()?;
            let pt = G2Affine::new_unchecked(x, y);
            (pt.is_on_curve() && !pt.is_in_correct_subgroup_assuming_on_curve()).then_some(pt)
        })
        .map(|pt| {
            [pt.x.c0, pt.x.c1, pt.y.c0, pt.y.c1]
                .iter()
                .flat_map(fp_words)
                .collect()
        })
        .unwrap()
}

/// Every call a verifier must answer: the valid proof, and the tamperings, all `false`.
fn cases(valid: &Calldata) -> Vec<(&'static str, Calldata, bool)> {
    let mut out = vec![("valid", valid.clone(), true)];
    let mut push = |what, f: &dyn Fn(&mut Calldata)| {
        let mut t = valid.clone();
        f(&mut t);
        out.push((what, t, false));
    };
    push("public[0] + 1", &|t| {
        t.public[0] = (&t.public[0] + 1u8) % r()
    });
    // The same value mod r: G1MSM takes any 32-byte scalar, so only the range check
    // refuses it.
    push("public[0] + r", &|t| t.public[0] += r());
    push("A replaced by C", &|t| t.a = valid.c.clone());
    push("B with c0 and c1 swapped", &|t| {
        for coord in [0, 4] {
            t.b.swap(coord, coord + 2);
            t.b.swap(coord + 1, coord + 3);
        }
    });
    push("A.y + p, not canonical", &|t| {
        let y = join(&t.a[2], &t.a[3]) + p();
        [t.a[2], t.a[3]] = split(&y);
    });
    push("A.x with a nonzero top byte", &|t| {
        t.a[0] |= BigUint::from(1u8) << 255
    });
    push("A off the curve", &|t| {
        let y = (join(&t.a[2], &t.a[3]) + 1u8) % p();
        [t.a[2], t.a[3]] = split(&y);
    });
    push("C off the curve", &|t| {
        let y = (join(&t.c[2], &t.c[3]) + 1u8) % p();
        [t.c[2], t.c[3]] = split(&y);
    });
    push("B off the curve", &|t| {
        let y = (join(&t.b[4], &t.b[5]) + 1u8) % p();
        [t.b[4], t.b[5]] = split(&y);
    });
    push("A outside the subgroup", &|t| t.a = g1_outside_subgroup());
    push("B outside the subgroup", &|t| t.b = g2_outside_subgroup());
    out
}

#[test]
fn bls12_381_verifier_accepts_proofs_and_refuses_tampering_on_eip_2537() {
    if !(have("solc") && have("anvil") && have("cast")) {
        resources::skip("solc, anvil or cast is not installed");
        return;
    }
    let found = artifacts();
    if found.is_empty() {
        resources::skip("no BLS12-381 artifacts under bench/artifacts-bls12381");
        return;
    }
    let snarkjs = snarkjs_bin();
    if snarkjs.is_none() {
        resources::skip("snarkjs 0.7.6 or 0.8.1 not found (set SNARKJS): no snarkjs proofs");
    }
    let prague = Anvil::start("prague", 0);
    let cancun = Anvil::start("cancun", 1);

    for (i, (name, art)) in found.iter().enumerate() {
        let dir = scratch(name);
        for f in ["circuit.zkey", "circuit.wtns", "proof.json", "public.json"] {
            std::fs::copy(art.join(f), dir.join(f)).unwrap();
        }
        snarkrs(
            &dir,
            "zkey export solidityverifier circuit.zkey verifier.sol",
        );
        let bin = compile(&dir.join("verifier.sol"));
        let addr = prague.deploy(&bin);

        snarkrs(
            &dir,
            "groth16 prove circuit.zkey circuit.wtns ours.json ours_public.json --backend cpu",
        );
        let mut proofs = vec![("snarkrs", "ours.json", "ours_public.json")];
        proofs.push(("checked-in", "proof.json", "public.json"));
        if let Some(js) = &snarkjs {
            run(resources::snarkjs_at(js)
                .args([
                    "groth16",
                    "prove",
                    "circuit.zkey",
                    "circuit.wtns",
                    "js.json",
                    "js_public.json",
                ])
                .current_dir(&dir));
            proofs.push(("snarkjs", "js.json", "js_public.json"));
        }
        let calldata: Vec<(&str, Calldata)> = proofs
            .iter()
            .map(|(who, proof, public)| {
                let text = snarkrs(
                    &dir,
                    &format!("zkey export soliditycalldata {public} {proof}"),
                );
                (*who, Calldata::parse(text.trim()))
            })
            .collect();

        for (who, c) in &calldata {
            assert!(prague.call(&addr, c), "{name}: {who}'s proof");
        }
        // 0.8 has a BLS12-381 contract, which takes our calldata as ours takes its own.
        if let Some(js) = snarkjs.as_ref().filter(|_| resources::snarkjs_is("0.8.1")) {
            let js_run =
                |args: [&str; 5]| run(resources::snarkjs_at(js).args(args).current_dir(&dir));
            js_run([
                "zkey",
                "export",
                "solidityverifier",
                "circuit.zkey",
                "js.sol",
            ]);
            let theirs = prague.deploy(&compile(&dir.join("js.sol")));
            for (who, c) in &calldata {
                assert!(prague.call(&theirs, c), "{name}: snarkjs' on {who}'s proof");
            }
            assert_eq!(
                js_run([
                    "zkey",
                    "export",
                    "soliditycalldata",
                    "public.json",
                    "proof.json"
                ]),
                snarkrs(&dir, "zkey export soliditycalldata public.json proof.json"),
                "{name}: calldata"
            );
        }
        let ours = &calldata[0].1;
        for (what, c, want) in cases(ours) {
            assert_eq!(prague.call(&addr, &c), want, "{name}: {what}");
        }
        if i == 0 {
            let without = cancun.deploy(&bin);
            assert!(
                !cancun.call(&without, ours),
                "{name}: a valid proof verified on a chain without EIP-2537"
            );
        }
        eprintln!(
            "{name}: nPublic {}, verifyProof transaction gas {}",
            ours.public.len(),
            prague.gas_used(&addr, ours)
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `a * b = c` with every signal private, and its witness 2 * 3 = 6, into `dir`.
fn write_private_circuit(dir: &Path) {
    let mut w =
        BinFileWriter::create(&dir.join("circuit.r1cs"), R1CS_MAGIC, R1CS_MAX_VERSION, 3).unwrap();
    w.start_section(1).unwrap();
    w.write_prime(&CurveId::Bls12_381.r_le()).unwrap();
    // nWires, nPubOut, nPubIn, nPrvIn, nLabels, nConstraints.
    for v in [4, 0, 0, 3] {
        w.write_u32(v).unwrap();
    }
    w.write_u64(4).unwrap();
    w.write_u32(1).unwrap();
    w.end_section().unwrap();
    w.start_section(2).unwrap();
    let mut one = [0u8; 32];
    one[0] = 1;
    for signal in [1, 2, 3] {
        w.write_u32(1).unwrap();
        w.write_u32(signal).unwrap();
        w.write_bytes(&one).unwrap();
    }
    w.end_section().unwrap();
    w.start_section(3).unwrap();
    for label in 0..4 {
        w.write_u64(label).unwrap();
    }
    w.end_section().unwrap();
    w.finish().unwrap();
    let witness = [1u64, 2, 3, 6].map(Fr::from);
    std::fs::write(
        dir.join("circuit.wtns"),
        snarkrs_formats::wtns::wtns_bytes(&witness),
    )
    .unwrap();
}

/// With no public signals `verifyProof` takes a `uint256[1]` that must hold zero, in our
/// contract as in snarkjs 0.8's: each accepts the other's calldata, which are one line.
#[test]
fn a_circuit_with_no_public_signals_takes_one_zero() {
    if !(have("solc") && have("anvil") && have("cast")) {
        resources::skip("solc, anvil or cast is not installed");
        return;
    }
    let dir = scratch("no-public");
    write_private_circuit(&dir);
    for line in [
        "powersoftau new bls12381 3 new.ptau",
        "powersoftau contribute new.ptau tau.ptau -e=entropy",
        "powersoftau prepare phase2 tau.ptau pot.ptau",
        "groth16 setup circuit.r1cs pot.ptau circuit_0.zkey",
        "zkey contribute circuit_0.zkey circuit.zkey -e=entropy",
        "zkey export solidityverifier circuit.zkey ours.sol",
        "groth16 prove circuit.zkey circuit.wtns proof.json public.json --backend cpu",
    ] {
        snarkrs(&dir, line);
    }
    let text = snarkrs(&dir, "zkey export soliditycalldata public.json proof.json");
    let valid = Calldata::parse(text.trim());
    assert_eq!(valid.public, [BigUint::ZERO]);

    let anvil = Anvil::start("prague", 2);
    let mut contracts = vec![("ours", anvil.deploy(&compile(&dir.join("ours.sol"))))];
    if resources::snarkjs_is("0.8.1") {
        let js_run = |line: &str| {
            run(resources::snarkjs()
                .args(line.split_whitespace())
                .current_dir(&dir))
        };
        js_run("zkey export solidityverifier circuit.zkey js.sol");
        contracts.push(("snarkjs'", anvil.deploy(&compile(&dir.join("js.sol")))));
        assert_eq!(
            js_run("zkey export soliditycalldata public.json proof.json"),
            text,
            "calldata"
        );
    }
    let tampered = |f: &dyn Fn(&mut Calldata)| {
        let mut t = valid.clone();
        f(&mut t);
        t
    };
    for (whose, addr) in &contracts {
        for (what, c, want) in [
            ("valid", valid.clone(), true),
            ("a public 1", tampered(&|t| t.public[0] += 1u8), false),
            ("a public r", tampered(&|t| t.public[0] += r()), false),
            (
                "A replaced by C",
                tampered(&|t| t.a = valid.c.clone()),
                false,
            ),
        ] {
            assert_eq!(anvil.call(addr, &c), want, "{whose} on {what}");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
