import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import render_readme_table as renderer


class ReadmeTables(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        sources = self.root / "machines"
        sources.mkdir()
        self.source = sources / "machine.md"
        self.source.write_text(self.record("", "| `small` | 1,234 | 10.0 | 2.0 |  | - |  |",
                                           "| `small` | 1,234 | 12.0 | 5.0 |  | - | 900.0 |"))
        # Outside the CLI tests' --dir, which hold the BN254 record only.
        (self.root / "bls").mkdir()
        self.bls = self.root / "bls" / "machine-bls12381.md"
        self.bls.write_text(self.record("curve: BLS12-381\n",
                                        "| `small` | 1,300 | 20.0 | 4.0 |  |  |  |",
                                        "| `small` | 1,300 | 24.0 | 9.0 |  |  | 1500.0 |"))
        self.table = self.render([self.source])
        self.readme = self.root / "README.md"
        self.write_readme(self.table)

    @staticmethod
    def record(curve, warm, cold):
        head = ("| circuit | constraints | gpu-snark cpu | gpu-snark metal | "
                "gpu-snark cuda | rapidsnark | snarkjs |\n"
                "|---|---:|---:|---:|---:|---:|---:|\n")
        return (f"# test-machine\n\nCommit `abc123`.\n{curve}\n## warm\n\n{head}{warm}\n\n"
                f"## cold\n\n{head}{cold}\n")

    def render(self, files):
        records = renderer.machine_records(files)["test-machine"]
        return renderer.readme_table(records, "warm")

    def write_readme(self, tables):
        if isinstance(tables, str):
            tables = (tables,)
        self.readme.write_text(
            "# project\n\n## benchmarks\n\n### test-machine\n\n"
            + "\n\nprose\n\n".join(tables) + "\n\n"
            "**trusted setup**:\n\n| cpu | metal |\n| 10 | 20 |\n\n"
            "## using it\n\nUnrelated prose.\n")

    def edit(self, old, new):
        self.write_readme(self.table.replace(old, new))

    def check(self, files=None):
        with contextlib.redirect_stdout(io.StringIO()):
            renderer.check_readme(self.readme, files or [self.source])

    def test_matching_table(self):
        self.check()
        warm = self.table
        self.assertIn("snarkrs metal (ms)", warm)
        self.assertIn("snarkjs, cold (ms)", warm)
        # snarkjs has no warm mode, so the warm table carries its cold time.
        self.assertIn('<tr><td><code>small</code></td><td>BN254</td><td align="right">1,234</td>'
                      '<td align="right">2.0</td><td align="right">10.0</td>'
                      '<td align="right">-</td><td align="right">900.0</td></tr>', warm)

    def test_rapidsnark_version_is_described_and_its_cell_rendered(self):
        self.assertNotIn("rapidsnark", renderer.describe(renderer.parse_machine_file(self.bls)))
        self.bls.write_text(self.bls.read_text()
                            .replace("curve: BLS12-381\n",
                                     "curve: BLS12-381\nrapidsnark: v0.1.0 (9f2d959d)\n")
                            .replace("| 4.0 |  |  |  |", "| 4.0 |  | 30.0 |  |"))
        self.assertIn(", rapidsnark v0.1.0 (9f2d959d).",
                      renderer.describe(renderer.parse_machine_file(self.bls)))
        self.assertIn('<td align="right">20.0</td><td align="right">30.0</td>',
                      self.render([self.source, self.bls]))

    def test_rapidsnark_version_is_in_the_header(self):
        self.assertIn(">rapidsnark (ms)<", self.table)
        timed = self.source.read_text().replace("| 2.0 |  | - |  |", "| 2.0 |  | 7.0 |  |")
        versioned = "Commit `abc123`.\nrapidsnark: v0.1.0 (9f2d959d)\n"
        self.source.write_text(timed.replace("Commit `abc123`.\n", versioned))
        self.assertIn(">rapidsnark v0.1.0 (ms)<", self.render([self.source, self.bls]))
        # The BLS12-381 record timed it too, with a build that recorded no version.
        self.bls.write_text(self.bls.read_text().replace("| 4.0 |  |  |  |", "| 4.0 |  | 30.0 |  |"))
        with self.assertRaisesRegex(ValueError, "two rapidsnark versions: unrecorded, v0.1.0"):
            self.render([self.source, self.bls])

    def test_snarkjs_version_is_in_the_header_and_described(self):
        self.assertIn(">snarkjs, cold (ms)<", self.table)
        for source in (self.source, self.bls):
            source.write_text(source.read_text().replace("Commit `abc123`.\n",
                                                         "Commit `abc123`.\nsnarkjs: 0.8.1\n"))
        self.assertIn(">snarkjs 0.8.1, cold (ms)<", self.render([self.source, self.bls]))
        self.assertIn(", snarkjs 0.8.1.", renderer.describe(renderer.parse_machine_file(self.bls)))
        self.bls.write_text(self.bls.read_text().replace("snarkjs: 0.8.1", "snarkjs: 0.7.6"))
        with self.assertRaisesRegex(ValueError, "two snarkjs versions: 0.7.6, 0.8.1"):
            self.render([self.source, self.bls])

    def test_both_curves(self):
        warm = self.render([self.source, self.bls])
        self.write_readme(warm)
        self.check([self.source, self.bls])
        self.assertIn('<tr><td rowspan="2"><code>small</code></td><td>BLS12-381</td>'
                      '<td align="right">1,300</td><td align="right">4.0</td>'
                      '<td align="right">20.0</td><td align="right"></td>'
                      '<td align="right">1500.0</td></tr>\n<tr><td>BN254</td>', warm)
        with self.assertRaisesRegex(ValueError, "warm table is stale"):
            self.check([self.source])

    def test_circuit_without_a_twin_gets_a_blank_row(self):
        self.source.write_text(self.source.read_text().replace(
            "| `small` | 1,234 | 10.0 | 2.0 |  | - |  |",
            "| `small` | 1,234 | 10.0 | 2.0 |  | - |  |\n| `big` | 9,999 | 50.0 | 8.0 |  | - |  |"))
        warm = self.render([self.source, self.bls])
        self.assertIn('<tr><td rowspan="2"><code>big</code></td><td>BLS12-381</td>'
                      + '<td align="right"></td>' * 5 + '</tr>', warm)
        self.assertLess(warm.index("<code>small</code>"), warm.index("<code>big</code>"))

    def test_bls_without_bn254_record(self):
        with self.assertRaisesRegex(ValueError, "no BN254 record"):
            self.check([self.bls])

    def test_unknown_curve(self):
        self.bls.write_text(self.bls.read_text().replace("BLS12-381", "BLS12-377"))
        with self.assertRaisesRegex(ValueError, "unknown curve"):
            self.check([self.source, self.bls])

    def test_stale_timing(self):
        self.edit(">2.0<", ">1.0<")
        with self.assertRaisesRegex(ValueError, "warm table is stale"):
            self.check()

    def test_stale_snarkjs_cold_timing(self):
        self.edit(">900.0<", ">800.0<")
        with self.assertRaisesRegex(ValueError, "warm table is stale"):
            self.check()

    def test_stale_constraint_count(self):
        self.edit("1,234", "1,233")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.check()

    def test_missing_row(self):
        self.write_readme("\n".join(line for line in self.table.splitlines()
                                    if "<code>small</code>" not in line))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.check()

    def test_wrong_backend_label(self):
        self.edit("snarkrs metal", "snarkrs cuda")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.check()

    def test_blank_is_not_failure(self):
        self.edit('<td align="right">-</td>', '<td align="right"></td>')
        with self.assertRaisesRegex(ValueError, "stale"):
            self.check()

    def test_missing_machine(self):
        self.readme.write_text("## benchmarks\n\n## using it\n")
        with self.assertRaisesRegex(ValueError, "machines differ"):
            self.check()

    def test_duplicate_sources(self):
        with self.assertRaisesRegex(ValueError, "multiple source records"):
            self.check([self.source, self.source])

    def test_suspect_source_cannot_support_table(self):
        self.source.write_text(self.source.read_text() + "\nSUSPECT\n")
        with self.assertRaisesRegex(ValueError, "no non-suspect"):
            self.check()

    def test_source_without_warm_rows(self):
        self.source.write_text(self.source.read_text().replace("## warm", "## hot"))
        with self.assertRaisesRegex(ValueError, "no warm"):
            self.check()

    def test_cuda_table(self):
        self.source.write_text(self.source.read_text().replace("| 2.0 |  |", "|  | 2.0 |")
                               .replace("| 5.0 |  |", "|  | 5.0 |"))
        self.write_readme(self.table.replace("snarkrs metal", "snarkrs cuda"))
        self.check()

    def test_ambiguous_gpu_columns(self):
        self.source.write_text(self.source.read_text().replace("| 2.0 |  |", "| 2.0 | 3.0 |"))
        with self.assertRaisesRegex(ValueError, "exactly one measured GPU"):
            self.check()

    def test_missing_table(self):
        self.write_readme(())
        with self.assertRaisesRegex(ValueError, "expected one warm"):
            self.check()

    def test_extra_table(self):
        self.write_readme((self.table, self.table))
        with self.assertRaisesRegex(ValueError, "expected one warm"):
            self.check()

    def test_missing_benchmarks_section(self):
        self.readme.write_text("# project\n")
        with self.assertRaisesRegex(ValueError, "no benchmarks section"):
            self.check()

    def test_cli_success_without_writing_readme(self):
        before = self.readme.read_bytes()
        result = subprocess.run(
            [sys.executable, renderer.__file__, "--dir", str(self.source.parent),
             "--check-readme", str(self.readme)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 README machines' warm tables match", result.stdout)
        self.assertEqual(self.readme.read_bytes(), before)

    def test_cli_exits_nonzero_without_writing_stale_readme(self):
        self.edit(">2.0<", ">1.0<")
        before = self.readme.read_bytes()
        result = subprocess.run(
            [sys.executable, renderer.__file__, "--dir", str(self.source.parent),
             "--check-readme", str(self.readme)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stale", result.stderr)
        self.assertEqual(self.readme.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
