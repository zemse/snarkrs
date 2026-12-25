import os
from pathlib import Path
import subprocess
import tempfile
import unittest


RUN = Path(__file__).resolve().parent / "run-benchmark.sh"


class BenchmarkVerifierTests(unittest.TestCase):
    def test_independent_verifier_is_passed_to_both_and_cold_process(self):
        source = RUN.read_text()
        # Run the actual dispatch loop with a recording CLI, without builds or proofs.
        loop = source.split("for b in $BACKENDS; do\n", 1)[1]
        loop = "for b in $BACKENDS; do\n" + loop.split("# The external provers", 1)[0]
        setup = """
set -eu
log() { :; }
check_load() { :; }
g16() { printf '%s\\0' CALL "$@" >> "$CALLS"; }
G16=g16
BACKENDS='cpu cuda'
READY='fixture'
REPS=2
"""
        for verifier in ["/independent verifier/snarkjs", ""]:
            with self.subTest(verifier=verifier), tempfile.TemporaryDirectory() as directory:
                calls_path = Path(directory) / "calls"
                env = dict(os.environ, CALLS=str(calls_path), SNARKJS=verifier,
                           TMP=directory, ARTIFACTS=f"{directory}/artifacts")
                result = subprocess.run(["bash", "-c", setup + loop], env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                calls = calls_path.read_bytes().decode().split("CALL\0")[1:]
                self.assertEqual(len(calls), 4)
                for call, (backend, mode) in zip(calls, [
                    ("cpu", "both"), ("cpu", "cold-process"),
                    ("cuda", "both"), ("cuda", "cold-process"),
                ]):
                    args = call.rstrip("\0").split("\0")
                    suffix = "-process" if mode == "cold-process" else ""
                    expected = [
                        "bench", "--artifacts", env["ARTIFACTS"], "--variant", "fixture",
                        "--backend", backend, "--mode", mode, "--reps", "2",
                        "--csv", f"{directory}/{backend}-fixture{suffix}.csv",
                    ]
                    if verifier:
                        expected += ["--snarkjs", verifier]
                    self.assertEqual(args, expected)

    def test_rapidsnark_runs_on_bls12381_only_from_a_versioned_build(self):
        section = RUN.read_text().split('RAPIDSNARK="$BENCH/bin/rapidsnark"\n', 1)[1]
        section = 'RAPIDSNARK="$BENCH/bin/rapidsnark"\n' + section.split("# snarkjs is usually", 1)[0]
        section += '\necho "$RAPIDSNARK|$RAPIDSNARK_WARM|$RAPIDSNARK_VERIFY|$RAPIDSNARK_VERSION"\n'
        with tempfile.TemporaryDirectory() as directory:
            binaries = Path(directory) / "bin"
            binaries.mkdir()
            for name in ("rapidsnark", "rapidsnark-warm", "rapidsnark-verify"):
                (binaries / name).touch(mode=0o755)
            all_three = "|".join(str(binaries / n) for n in
                                 ("rapidsnark", "rapidsnark-warm", "rapidsnark-verify"))

            def detect(curve):
                result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + section],
                                        env=dict(os.environ, BENCH=directory, CURVE=curve),
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout.strip()

            self.assertEqual(detect("bn254"), all_three + "|")
            self.assertEqual(detect("bls12381"), "|||")
            (binaries / "rapidsnark.version").write_text("v0.1.0 (9f2d959d)\n")
            for curve in ("bn254", "bls12381"):
                self.assertEqual(detect(curve), all_three + "|v0.1.0 (9f2d959d)")

    def test_snarkjs_version_is_read_from_its_banner(self):
        section = RUN.read_text().split('SNARKJS_VERSION=""\n', 1)[1].split("\n\n", 1)[0]
        section = 'SNARKJS_VERSION=""\n' + section + '\necho "$SNARKJS_VERSION"\n'
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "snarkjs"
            fake.write_text("#!/bin/sh\necho snarkjs@0.8.1\necho usage\nexit 99\n")
            fake.chmod(0o755)
            for path, version in ((str(fake), "0.8.1"), ("", "")):
                result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + section],
                                        env=dict(os.environ, SNARKJS=path),
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), version)


if __name__ == "__main__":
    unittest.main()
