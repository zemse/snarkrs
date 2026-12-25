import contextlib
import csv
import io
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

import render_machine

HEADER = ["variant", "constraints", "prover", "backend", "mode", "rep", "ms", "verified"]


class ColdModes(unittest.TestCase):
    def render(self, rows, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "ours.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(HEADER)
                for i, (mode, ms) in enumerate(rows, 1):
                    w.writerow(["v", "8", "ours", "cpu", mode, i, ms, "yes"])
            out = root / "machine.md"
            args = ["render_machine.py", "--csv-dir", str(root), "--machine", "m",
                    "--reps", "2", "--backends", "cpu", "--provers", "", "--out", str(out),
                    *extra]
            with mock.patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                render_machine.main()
            return out.read_text()

    def cell(self, text, section):
        body = re.search(rf"^## {section}\s*$(.*?)(?=^## |\Z)", text, re.M | re.S).group(1)
        row = next(l for l in body.splitlines() if l.startswith("| `v`"))
        return row.split("|")[3].strip()

    def test_cold_column_is_the_fresh_process_and_inprocess_gets_its_own_section(self):
        text = self.render([("cold-process", 10), ("cold-process", 12),
                            ("cold-inprocess", 5), ("warm", 1)])
        self.assertEqual(self.cell(text, "cold"), "11.0")
        self.assertEqual(self.cell(text, "cold-inprocess"), "5.0")
        self.assertEqual(self.cell(text, "warm"), "1.0")

    def test_csv_from_before_the_split_renders_as_it_did(self):
        text = self.render([("cold", 7), ("warm", 1)])
        self.assertEqual(self.cell(text, "cold"), "7.0")
        self.assertNotIn("## cold-inprocess", text)

    def test_contention_guard_ceiling_is_recorded(self):
        text = self.render([("warm", 1)], "--contention", "foreign CPU baseline 5%, ceiling 55%")
        self.assertIn("contention guard: foreign CPU baseline 5%, ceiling 55%", text)

    def test_curve_is_recorded_and_bn254_is_the_default(self):
        self.assertIn("\ncurve: BN254\n", self.render([("warm", 1)]))
        text = self.render([("warm", 1)], "--curve", "bls12381")
        self.assertIn("\ncurve: BLS12-381\n", text)
        self.assertIn("`rapidsnark` proves this curve from v0.1.0 on", text)

    def test_rapidsnark_version_is_recorded_when_it_ran(self):
        version = ["--curve", "bls12381", "--rapidsnark-version", "v0.1.0 (9f2d959d)"]
        text = self.render([("warm", 1)], *version, "--provers", "rapidsnark")
        self.assertIn("\nrapidsnark: v0.1.0 (9f2d959d)\n", text)
        self.assertNotIn("from v0.1.0 on", text)
        self.assertNotIn("\nrapidsnark:", self.render([("warm", 1)], *version))

    def test_snarkjs_version_is_recorded_when_it_ran(self):
        version = ["--snarkjs-version", "0.8.1"]
        self.assertIn("\nsnarkjs: 0.8.1\n",
                      self.render([("warm", 1)], *version, "--provers", "snarkjs"))
        self.assertNotIn("\nsnarkjs:", self.render([("warm", 1)], *version))


if __name__ == "__main__":
    unittest.main()
