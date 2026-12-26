//! The `gnark` commands through the binary, on both curves: gnark's own files from
//! `test-support/gnark` solved, proved, verified and carried to snarkjs' forms and back, a
//! snarkjs key carried to gnark's, and what each command refuses. gnark's verifier runs too
//! where Go is installed.

#[path = "../../../crates/gnark-convert/tests/common/mod.rs"]
mod common;
mod multiplier {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-support/multiplier.rs"
    ));
}

use common::harness;
use snarkrs_field::bls12_381::Bls12_381;
use snarkrs_field::{Bn254, Curve, CurveId, PrimeField};
use snarkrs_formats::wtns::wtns_bytes;
use snarkrs_lib::gnark::{GnarkCurve, GnarkWitness};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

/// The inputs of either toy, `test-support/gnark/main.go`.
const TOY_PUBLIC: usize = 4;
const TOY_SECRET: usize = 1000;

struct Dir(PathBuf);

impl Dir {
    /// An empty directory holding `curve`'s toy, its solved witness as `solution.bin` and
    /// its inputs as gnark's `witness.WriteTo` would have written them to `witness.bin`.
    fn toy(test: &str, curve: CurveId) -> Self {
        let dir = Self::empty(&format!("{test}-{}", curve.snarkjs_name()));
        for (from, to) in [
            ("pk.dump", "pk.dump"),
            ("vk.bin", "vk.bin"),
            ("circuit.r1cs", "circuit.r1cs"),
            ("witness.bin", "gnark.solution"),
            ("proof.bin", "gnark.proof"),
            ("public.bin", "gnark.public"),
        ] {
            std::fs::copy(toy(curve, from), dir.at(to)).unwrap();
        }
        let inputs = match curve {
            CurveId::Bn254 => witness_file::<Bn254>(&dir.at("gnark.solution")),
            CurveId::Bls12_381 => witness_file::<Bls12_381>(&dir.at("gnark.solution")),
        };
        std::fs::write(dir.at("witness.bin"), inputs).unwrap();
        dir
    }

    fn empty(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("snarkrs-gnark-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }

    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn read(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.at(name)).unwrap()
    }

    fn run(&self, line: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_snarkrs"))
            .args(line.split_whitespace())
            .current_dir(&self.0)
            .env("SNARKRS_NO_TIPS", "1")
            .stdin(Stdio::null())
            .output()
            .unwrap()
    }

    /// `line` exits 0; what it printed on stdout.
    #[track_caller]
    fn ok(&self, line: &str) -> String {
        let o = self.run(line);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success(), "{line}: {err}");
        String::from_utf8(o.stdout).unwrap()
    }

    /// `line` exits `code` and says `what` on stderr, and no file comes or goes.
    #[track_caller]
    fn fails(&self, line: &str, code: i32, what: &str) {
        let before = self.entries();
        let o = self.run(line);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(code), "{line}: {err}");
        assert!(err.contains(what), "{line}: {err}");
        assert_eq!(self.entries(), before, "{line}");
    }

    fn entries(&self) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn toy(curve: CurveId, name: &str) -> PathBuf {
    let dir = match curve {
        CurveId::Bn254 => "toy",
        CurveId::Bls12_381 => "toy-bls12-381",
    };
    harness().join(dir).join(name)
}

/// `witness.WriteTo` of the toy's inputs, read off its solution.
fn witness_file<C: GnarkCurve>(solution: &Path) -> Vec<u8> {
    let solved = GnarkWitness::<C>::read_dump(solution).unwrap();
    let mut out = Vec::new();
    for n in [TOY_PUBLIC, TOY_SECRET, TOY_PUBLIC + TOY_SECRET] {
        out.extend((n as u32).to_be_bytes());
    }
    for x in &solved.w()[1..1 + TOY_PUBLIC + TOY_SECRET] {
        let mut b = [0u8; 32];
        for (at, limb) in b.chunks_mut(8).zip(x.into_bigint().as_ref().iter().rev()) {
            at.copy_from_slice(&limb.to_be_bytes());
        }
        out.extend(b);
    }
    out
}

/// gnark's `groth16.Verify`'s verdict, `None` without Go.
fn gnark_says(curve: CurveId, dir: &Dir, vk: &str, public: &str, proof: &str) -> Option<bool> {
    let files = [vk, public, proof].map(|f| dir.at(f));
    match curve {
        CurveId::Bn254 => common::gnark_verify(&files[0], &files[1], &files[2]),
        CurveId::Bls12_381 => common::gnark_verify_bls(&files[0], &files[1], &files[2]),
    }
}

/// gnark's own files, solved and proved: the solution is gnark's to the byte, and the proof
/// passes `gnark verify`, `groth16 verify` as JSON, and gnark.
#[test]
fn a_gnark_circuit_is_solved_proved_and_verified() {
    for curve in CurveId::ALL {
        let dir = Dir::toy("prove", curve);
        dir.ok("gnark solve");
        assert_eq!(dir.read("solution.bin"), dir.read("gnark.solution"));
        dir.ok("gnark prove");
        assert_eq!(dir.ok("gnark verify"), "OK!\n");
        assert_eq!(
            dir.ok("gnark verify vk.bin gnark.public gnark.proof"),
            "OK!\n"
        );
        // Raw is gnark's WriteRawTo, whose size the fixture has.
        dir.ok("gnark prove pk.dump vk.bin solution.bin raw.bin public.bin --raw --threads 2");
        assert_eq!(dir.read("raw.bin").len(), dir.read("gnark.proof").len());
        dir.ok("gnark verify vk.bin public.bin raw.bin");
        for proof in ["proof.bin", "raw.bin"] {
            if let Some(ok) = gnark_says(curve, &dir, "vk.bin", "public.bin", proof) {
                assert!(ok, "gnark refused {proof} on {curve}");
            }
        }
        dir.ok("gnark prove --self-verify false --constant-work --stage-timings");
        dir.ok("gnark verify");

        // The same proof as snarkjs' files, and back.
        dir.ok("gnark export vkey vk.bin vk.json");
        dir.ok("gnark export proof proof.bin proof.json");
        dir.ok("gnark export public public.bin public.json");
        assert_eq!(
            dir.ok("groth16 verify vk.json public.json proof.json"),
            "OK!\n"
        );
        dir.ok("gnark import vkey vk.json vk2.bin");
        dir.ok("gnark import proof proof.json proof2.bin");
        dir.ok("gnark import public public.json public2.bin");
        assert_eq!(dir.read("proof2.bin"), dir.read("proof.bin"));
        assert_eq!(dir.read("public2.bin"), dir.read("public.bin"));
        dir.ok("gnark verify vk2.bin public2.bin proof2.bin");
        if let Some(ok) = gnark_says(curve, &dir, "vk2.bin", "public2.bin", "proof2.bin") {
            assert!(ok, "gnark refused the converted files on {curve}");
        }
        dir.ok("gnark export vkey vk2.bin vk2.json");
        assert_eq!(dir.read("vk2.json"), dir.read("vk.json"));
        dir.ok("gnark import proof proof.json raw2.bin --raw");
        dir.ok("gnark import vkey vk.json rawvk.bin --raw");
        dir.ok("gnark verify rawvk.bin public.bin raw2.bin");
        // Such a key verifies and does not prove.
        dir.fails(
            "gnark prove pk.dump vk2.bin",
            1,
            "G1.Beta is the point at infinity",
        );
    }
}

/// A gnark key as a zkey that `groth16 prove` proves with, whose proofs verify in both forms,
/// and the zkey back as the very key gnark wrote.
#[test]
fn a_gnark_key_goes_to_a_zkey_and_back() {
    for curve in CurveId::ALL {
        let dir = Dir::toy("zkey", curve);
        dir.ok("gnark export zkey pk.dump vk.bin circuit.r1cs c.zkey");
        dir.ok("gnark export wtns gnark.solution w.wtns");
        dir.ok("groth16 prove c.zkey w.wtns proof.json public.json");
        dir.ok("zkey export verificationkey c.zkey vk.json --allow-unblinded");
        dir.ok("groth16 verify vk.json public.json proof.json");
        dir.ok("gnark import proof proof.json proof.bin");
        dir.ok("gnark import public public.json public.bin");
        dir.ok("gnark verify");
        if let Some(ok) = gnark_says(curve, &dir, "vk.bin", "public.bin", "proof.bin") {
            assert!(ok, "gnark refused the zkey's proof on {curve}");
        }
        dir.ok("gnark export vkey vk.bin vk2.json");
        assert_eq!(dir.read("vk2.json"), dir.read("vk.json"));

        dir.ok("gnark import zkey c.zkey pk2.dump vk2.bin");
        assert!(dir.read("pk2.dump") == dir.read("pk.dump"), "{curve}");
        assert_eq!(dir.read("vk2.bin"), dir.read("vk.bin"));
        dir.ok("gnark export zkey pk2.dump vk2.bin circuit.r1cs c2.zkey");
        assert!(dir.read("c2.zkey") == dir.read("c.zkey"), "{curve}");
        dir.ok("gnark import wtns c.zkey w.wtns s.bin");
        dir.ok("gnark prove pk2.dump vk2.bin s.bin");
        dir.ok("gnark verify");
    }
}

/// A circom key from a ceremony, proved as gnark's: the proof passes the zkey's own vkey.
#[test]
fn a_circom_key_proves_as_gnarks() {
    for curve in CurveId::ALL {
        let name = curve.snarkjs_name();
        let dir = Dir::empty(&format!("circom-{name}"));
        std::fs::write(dir.at("circuit.r1cs"), multiplier::r1cs(curve)).unwrap();
        fn wtns<C: Curve>() -> Vec<u8> {
            wtns_bytes(&multiplier::witness::<C>())
        }
        let bytes = match curve {
            CurveId::Bn254 => wtns::<Bn254>(),
            CurveId::Bls12_381 => wtns::<Bls12_381>(),
        };
        std::fs::write(dir.at("w.wtns"), bytes).unwrap();
        dir.ok(&format!("powersoftau new {name} 3 0.ptau"));
        dir.ok("powersoftau contribute 0.ptau 1.ptau -e=test");
        dir.ok("powersoftau prepare phase2 1.ptau p.ptau");
        dir.ok("groth16 setup circuit.r1cs p.ptau 0.zkey");
        dir.ok("zkey contribute 0.zkey c.zkey -e=test");
        dir.ok("zkey export verificationkey c.zkey vk.json");

        dir.ok("gnark import zkey c.zkey pk.dump vk.bin --raw");
        dir.ok("gnark import wtns c.zkey w.wtns solution.bin");
        dir.ok("gnark prove");
        dir.ok("gnark verify");
        if let Some(ok) = gnark_says(curve, &dir, "vk.bin", "public.bin", "proof.bin") {
            assert!(ok, "gnark refused the circom key's proof on {curve}");
        }
        dir.ok("gnark export proof proof.bin proof.json");
        dir.ok("gnark export public public.bin public.json");
        dir.ok("groth16 verify vk.json public.json proof.json");
        // A witness of another circuit, by its wires.
        std::fs::copy(toy(curve, "witness.bin"), dir.at("toy.solution")).unwrap();
        let toy = "gnark prove pk.dump vk.bin toy.solution";
        dir.fails(toy, 1, "3072 wires, the proving key has 6");
        dir.ok("gnark export wtns toy.solution toy.wtns");
        let line = "gnark import wtns c.zkey toy.wtns s.bin";
        dir.fails(line, 1, "not of one circuit");
        // Nor has a circom key a gnark R1CS to go back with.
        std::fs::copy(toy_r1cs(curve), dir.at("toy.r1cs")).unwrap();
        let line = "gnark export zkey pk.dump vk.bin toy.r1cs x.zkey";
        dir.fails(line, 1, "converting pk.dump");
    }
}

fn toy_r1cs(curve: CurveId) -> PathBuf {
    toy(curve, "circuit.r1cs")
}

/// What does not verify exits 1, whether it is a wrong proof or no proof at all.
#[test]
fn a_tampered_proof_or_input_does_not_verify() {
    for curve in CurveId::ALL {
        let dir = Dir::toy("tampered", curve);
        let verify = |public: &str, proof: &str| format!("gnark verify vk.bin {public} {proof}");
        let mut public = dir.read("gnark.public");
        public[31] ^= 1;
        std::fs::write(dir.at("public.bad"), &public).unwrap();
        dir.fails(&verify("public.bad", "gnark.proof"), 1, "Invalid proof");
        std::fs::write(dir.at("public.short"), &public[..96]).unwrap();
        dir.fails(&verify("public.short", "gnark.proof"), 1, "Invalid proof");
        public[..32].fill(0xff);
        std::fs::write(dir.at("public.big"), &public).unwrap();
        let what = "input 0 is not below the scalar modulus";
        dir.fails(&verify("public.big", "gnark.proof"), 1, what);

        // Krs as Ar: points that decode, and no proof.
        let good = dir.read("gnark.proof");
        let g1 = match curve {
            CurveId::Bn254 => 64,
            CurveId::Bls12_381 => 96,
        };
        let mut proof = good.clone();
        proof.copy_within(..g1, 3 * g1);
        std::fs::write(dir.at("proof.bad"), &proof).unwrap();
        dir.fails(&verify("gnark.public", "proof.bad"), 1, "Invalid proof");
        let mut proof = good.clone();
        proof[g1 - 1] ^= 1;
        std::fs::write(dir.at("proof.off"), &proof).unwrap();
        dir.fails(&verify("gnark.public", "proof.off"), 1, "not on the curve");
        std::fs::write(dir.at("proof.cut"), &good[..good.len() - 1]).unwrap();
        dir.fails(&verify("gnark.public", "proof.cut"), 1, "malformed proof");

        // A witness that does not satisfy the circuit has no solution, and a solution that
        // is not one no proof.
        let mut witness = dir.read("witness.bin");
        witness[12 + 31] ^= 1;
        std::fs::write(dir.at("witness.bad"), &witness).unwrap();
        let what = "is not satisfied";
        dir.fails("gnark solve circuit.r1cs witness.bad", 1, what);
        let mut solution = dir.read("gnark.solution");
        // The low limb of W[1].
        solution[8 + 8 + 32] ^= 1;
        std::fs::write(dir.at("solution.bad"), &solution).unwrap();
        let what = "Nothing has been written";
        dir.fails("gnark prove pk.dump vk.bin solution.bad", 1, what);
    }
}

/// A file of another kind, curve, version or circuit is named for what it is.
#[test]
fn the_wrong_file_is_refused_by_name() {
    let bn = Dir::toy("wrong", CurveId::Bn254);
    let other = Dir::toy("wrong", CurveId::Bls12_381);
    for f in [
        "vk.bin",
        "gnark.proof",
        "gnark.solution",
        "circuit.r1cs",
        "witness.bin",
    ] {
        std::fs::copy(other.at(f), bn.at(&format!("bls.{f}"))).unwrap();
    }
    bn.ok("gnark export zkey pk.dump vk.bin circuit.r1cs c.zkey");
    // Where `pk.WriteTo` differs from the dump: no marker, the domain first.
    std::fs::write(bn.at("pk.bin"), &bn.read("pk.dump")[8..]).unwrap();
    for (line, what) in [
        ("prove vk.bin", "vk.bin is a gnark verifying key (vk.WriteTo) on BN254, and this takes a gnark proving key dump"),
        ("prove pk.bin", "write it again with pk.WriteDump"),
        ("prove c.zkey", "c.zkey is not a file of gnark v0.14's"),
        ("prove missing", "No such file"),
        ("prove pk.dump gnark.proof gnark.solution", "gnark.proof is a gnark proof"),
        ("prove pk.dump bls.vk.bin gnark.solution", "on BLS12-381, and the key is on BN254"),
        ("prove pk.dump vk.bin witness.bin", "`snarkrs gnark solve` makes one"),
        ("prove pk.dump vk.bin bls.gnark.solution", "on BLS12-381, and the key is on BN254"),
        ("verify pk.dump", "this takes a gnark verifying key"),
        ("verify vk.bin gnark.public bls.gnark.proof", "on BLS12-381, and the key is on BN254"),
        ("verify vk.bin gnark.public vk.bin", "this takes a gnark proof"),
        ("verify vk.bin witness.bin gnark.proof", "a public witness has no secret ones"),
        ("solve pk.dump", "this takes a gnark constraint system"),
        ("solve circuit.r1cs gnark.solution", "this takes a gnark witness"),
        ("solve c.zkey", "loading c.zkey"),
        ("export zkey pk.dump vk.bin bls.circuit.r1cs x", "not BN254's"),
        ("export zkey pk.dump vk.bin witness.bin x", "this takes a gnark constraint system"),
        ("export wtns witness.bin x", "this takes a solved gnark witness"),
        ("export vkey gnark.proof x", "this takes a gnark verifying key"),
        ("export proof vk.bin x", "this takes a gnark proof"),
        ("import zkey pk.dump x y", "loading pk.dump"),
        ("import proof vk.bin x", "vk.bin"),
        ("info c.zkey", "`snarkrs file info` describes snarkjs'"),
    ] {
        bn.fails(&format!("gnark {line}"), 1, what);
    }
    for line in [
        "gnark",
        "gnark prov",
        "gnark export",
        "gnark export proof a",
        "gnark import wtns a b",
    ] {
        bn.fails(line, 99, "Usage");
    }
    bn.fails("gnark prove --backend auto", 99, "auto");

    // api.Commit, as each file shows it, and another gnark.
    let mut proof = bn.read("gnark.proof");
    proof[2 * 64 + 128 + 3] = 1;
    std::fs::write(bn.at("bsb22.proof"), &proof).unwrap();
    let what = "BSB22 commitments are not supported";
    bn.fails("gnark verify vk.bin gnark.public bsb22.proof", 1, what);
    bn.fails("gnark export proof bsb22.proof x", 1, what);
    let mut r1cs = bn.read("circuit.r1cs");
    r1cs[16] = 15;
    std::fs::write(bn.at("later.r1cs"), &r1cs).unwrap();
    bn.fails("gnark solve later.r1cs", 1, "gnark 0.15.0 is not supported");

    // A key of the same curve and another setup.
    bn.ok("gnark export vkey vk.bin vk.json");
    let mut vk = bn.read("vk.bin");
    // G1.Beta, compressed, as its negative.
    vk[32] ^= 0b01 << 6;
    std::fs::write(bn.at("other.vk"), &vk).unwrap();
    let what = "G1.Beta differs from the proving key's";
    bn.fails("gnark prove pk.dump other.vk gnark.solution", 1, what);
    bn.fails("gnark export zkey pk.dump other.vk circuit.r1cs x", 1, what);
}

/// Metal and wgpu prove a gnark key on BLS12-381 and refuse one on BN254 before they open.
#[test]
fn a_backend_proves_a_gnark_key_or_refuses_it() {
    let bn = Dir::toy("backends", CurveId::Bn254);
    for backend in ["metal", "wgpu"] {
        let line = format!("gnark prove pk.dump vk.bin gnark.solution --backend {backend}");
        let what = format!("backend `{backend}` does not prove a gnark key on BN254");
        bn.fails(&line, 1, &what);
    }
    if cfg!(not(feature = "cuda")) {
        let line = "gnark prove pk.dump vk.bin gnark.solution --backend cuda";
        bn.fails(line, 1, "--features cuda");
    }
    let bls = Dir::toy("backends", CurveId::Bls12_381);
    if cfg!(all(feature = "metal", target_os = "macos")) {
        for flags in ["", "--constant-work", "--self-verify false"] {
            let line = "gnark prove pk.dump vk.bin gnark.solution --stage-timings --backend";
            let out = bls.ok(&format!("{line} metal {flags}"));
            assert!(out.contains("metal"), "{out}");
            bls.ok("gnark verify");
            if let Some(ok) = gnark_says(
                CurveId::Bls12_381,
                &bls,
                "vk.bin",
                "public.bin",
                "proof.bin",
            ) {
                assert!(ok, "gnark refused the Metal proof ({flags})");
            }
        }
    }
    if cfg!(all(feature = "wgpu", target_os = "macos")) {
        bls.ok("gnark prove pk.dump vk.bin gnark.solution --backend wgpu");
        bls.ok("gnark verify");
    }
}

#[test]
fn info_says_what_each_file_is() {
    for curve in CurveId::ALL {
        let dir = Dir::toy("info", curve);
        for (file, lines) in [
            (
                "pk.dump",
                &["pk.WriteDump", "wires          3072", "domain size    4096"][..],
            ),
            ("vk.bin", &["verifying key", "public inputs  4"]),
            ("gnark.proof", &["gnark proof"]),
            (
                "gnark.solution",
                &["solved", "wires          3072", "constraints    2071"],
            ),
            (
                "circuit.r1cs",
                &[
                    "constraint system",
                    "secret inputs  1000",
                    "solvable here  yes",
                ],
            ),
        ] {
            let out = dir.ok(&format!("gnark info {file}"));
            let curve = format!("curve          {curve}\n");
            assert!(out.contains(&curve), "{file}: {out}");
            for line in lines {
                assert!(out.contains(line), "{file}: {out}");
            }
        }
        let out = dir.ok("gnark info witness.bin");
        assert!(
            out.contains("public inputs  4\nsecret inputs  1000\n"),
            "{out}"
        );
    }
}

/// SP1's hints and gnark's in one circuit, and an output that cannot be written leaves the
/// old file and no stage. A solved witness is its owner's alone.
#[test]
fn a_solution_is_written_whole_and_private() {
    let dir = Dir::toy("staged", CurveId::Bn254);
    std::fs::create_dir(dir.at("taken")).unwrap();
    dir.fails(
        "gnark solve circuit.r1cs witness.bin taken",
        1,
        "writing taken",
    );
    let line = "gnark prove pk.dump vk.bin gnark.solution p.bin taken";
    dir.fails(line, 1, "writing p.bin and taken");
    let lowlevel = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/gnark-solver/testdata/lowlevel.r1cs");
    std::fs::copy(lowlevel, dir.at("low.r1cs")).unwrap();
    let out = dir.ok("gnark info low.r1cs");
    assert!(out.contains("solvable here  yes"), "{out}");
    dir.fails("gnark solve low.r1cs", 1, "invalid witness size");
    dir.ok("gnark solve");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.at("solution.bin"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
