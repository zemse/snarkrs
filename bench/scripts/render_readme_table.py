#!/usr/bin/env python3
"""Build the README's benchmark section from the committed machine result files.

The README quotes numbers. Numbers that are retyped by hand drift from the numbers that
were measured, and the drift is always in the flattering direction, so nothing here is
retyped: this reads `bench/results/machines/*.md`, which are the written-up record of
actual runs, and emits the section from them. A figure can therefore always be traced back
to the machine and the commit that produced it.

One section per machine rather than one table with a machine column. Proving time varies
more between machines than between circuits, so interleaving them puts two numbers that
differ by 5x on adjacent lines and invites reading down a column that is not a comparison
of anything. Grouped by machine, each table compares provers on one box, which is the only
comparison the numbers actually support.

  render_readme_table.py [--dir bench/results/machines] [--out FILE]
  render_readme_table.py --check-readme README.md

Each machine gets one warm proving table. A machine with a BLS12-381 record has a
BLS12-381 row above each circuit's BN254 row, blank where that circuit has no BLS12-381
build. snarkjs has no warm mode, so the table's snarkjs column is its cold time.

The check covers the README's proving tables, not the separate ceremony timings.
"""
import argparse
import glob
import os
import re
import sys

COLUMNS = ["gpu-snark cpu", "gpu-snark metal", "gpu-snark cuda", "rapidsnark", "snarkjs"]

# The README's row order within a circuit. A file with no `curve:` line is BN254.
CURVES = ["BLS12-381", "BN254"]


def parse_machine_file(path):
    with open(path) as f:
        text = f.read()

    def field(pat, default=""):
        m = re.search(pat, text, re.M)
        return m.group(1).strip() if m else default

    machine = field(r"^# (.+)$", os.path.basename(path))
    commit = field(r"^Commit `([^`]+)`", "unknown")
    cpu = field(r"^cpu: (.+)$")
    gpu = field(r"^accelerator: (.+)$")
    curve = field(r"^curve: (.+)$", "BN254")
    # Absent from records made before the versions were recorded.
    rapidsnark = field(r"^rapidsnark: (.+)$")
    snarkjs = field(r"^snarkjs: (.+)$")
    if curve not in CURVES:
        raise ValueError(f"{path}: unknown curve {curve}")

    m = re.search(r"^`([^`]+)`, (\d+) logical cores, os `([^`]+)`", text, re.M)
    arch, cores, osname = (m.group(1), m.group(2), m.group(3)) if m else ("?", "?", "?")

    # A file recorded through the contention guard's override says so in its own note. Those
    # timings include whatever else was running, so they never reach the README.
    suspect = "SUSPECT" in text

    modes = {}
    for mode in ("warm", "cold"):
        body = re.search(rf"^## {mode}\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
        if not body:
            continue
        rows = {}
        for line in body.group(1).splitlines():
            line = line.strip()
            if not line.startswith("| `"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != 2 + len(COLUMNS):
                continue
            try:
                constraints = int(cells[1].replace(",", ""))
            except ValueError:
                continue
            rows[cells[0].strip("`")] = {
                "constraints": constraints,
                **dict(zip(COLUMNS, cells[2:])),
            }
        if rows:
            modes[mode] = rows

    return {
        "machine": machine, "commit": commit, "cpu": cpu, "gpu": gpu, "curve": curve,
        "rapidsnark": rapidsnark, "snarkjs": snarkjs,
        "arch": arch, "cores": cores, "os": osname,
        "modes": modes, "suspect": suspect,
    }


def describe(info):
    """The line under the heading: what this machine is, in the machine's own words.

    The heading itself is the slug, which for EC2 is the bare instance type. That is the
    canonical name for the box and the string you type to rent the same one again, so it
    should not be decorated. Everything else the run detected goes here instead of being
    concatenated into the slug.
    """
    bits = [f"`{info['arch']}`", f"{info['cores']} logical cores", info["os"]]
    if info["cpu"]:
        bits.append(info["cpu"])
    if info["gpu"]:
        bits.append(info["gpu"])
    for prover in ("rapidsnark", "snarkjs"):
        if info[prover]:
            bits.append(f"{prover} {info[prover]}")
    return ", ".join(bits) + f". Measured at commit `{info['commit']}`."


def gpu_backend(records):
    backends = [b for b in ("metal", "cuda")
                if any(r[f"gpu-snark {b}"] for rec in records.values()
                       for rows in rec["modes"].values() for r in rows.values())]
    if len(backends) != 1:
        raise ValueError("README tables require exactly one measured GPU backend")
    return backends[0]


def prover_label(records, prover):
    """`rapidsnark v0.1.0`, or no version where the records predate recording it."""
    versions = {rec[prover].split()[0] if rec[prover] else ""
                for rec in records.values()
                if any(r[prover] not in ("", "-") for rows in rec["modes"].values()
                       for r in rows.values())}
    if len(versions) > 1:
        raise ValueError(f"one table cannot name two {prover} versions: "
                         + ", ".join(sorted(v or "unrecorded" for v in versions)))
    return " ".join([prover, *filter(None, versions)])


def readme_table(records, mode):
    """One machine's warm or cold table, from its records keyed by curve.

    The circuits are the BN254 record's, smallest first, then any other curve's leftovers.
    With more than one curve every circuit gets a row per curve, blank where that curve has
    no build of it, so a missing twin reads as missing rather than silently dropped.
    """
    backend = gpu_backend(records)
    curves = [c for c in CURVES if c in records]
    snarkjs = prover_label(records, "snarkjs") + (", cold (ms)" if mode == "warm" else " (ms)")
    out = ["<table>", "<thead>",
           '<tr><th rowspan="2">program</th><th rowspan="2">curve</th>'
           '<th rowspan="2" align="right">constraints</th>'
           '<th>GPU</th><th colspan="3">CPU</th></tr>',
           f'<tr><th align="right">snarkrs {backend} (ms)</th>'
           '<th align="right">snarkrs cpu (ms)</th>'
           f'<th align="right">{prover_label(records, "rapidsnark")} (ms)</th>'
           f'<th align="right">{snarkjs}</th></tr>',
           "</thead>", "<tbody>"]

    def rows_of(curve, m):
        return records[curve]["modes"].get(m, {})

    order = []
    for curve in sorted(curves, key=lambda c: c != "BN254"):
        rows = rows_of(curve, mode)
        order += [c for c in sorted(rows, key=lambda c: rows[c]["constraints"])
                  if c not in order]
    columns = [f"gpu-snark {backend}", "gpu-snark cpu", "rapidsnark"]
    for circuit in order:
        for i, curve in enumerate(curves):
            cells = rows_of(curve, mode).get(circuit)
            if cells:
                # snarkjs is only ever measured cold.
                cold = rows_of(curve, "cold").get(circuit, {})
                values = ([f"{cells['constraints']:,}"] + [cells[c] for c in columns]
                          + [cold.get("snarkjs", "")])
            else:
                values = [""] * (len(columns) + 2)
            name = f"<code>{circuit}</code>"
            head = ""
            if i == 0:
                span = f' rowspan="{len(curves)}"' if len(curves) > 1 else ""
                head = f"<td{span}>{name}</td>"
            out.append(f"<tr>{head}<td>{curve}</td>" +
                       "".join(f'<td align="right">{v}</td>' for v in values) + "</tr>")
    return "\n".join(out + ["</tbody>", "</table>"])


def machine_records(files):
    """Non-suspect records as {machine: {curve: info}}, one record per machine and curve."""
    records = {}
    for file in files:
        info = parse_machine_file(file)
        if info["suspect"]:
            continue
        by_curve = records.setdefault(info["machine"], {})
        if info["curve"] in by_curve:
            raise ValueError(f"{info['machine']} {info['curve']}: multiple source records; "
                             "select one explicitly")
        for mode in ("warm", "cold"):
            if mode not in info["modes"]:
                raise ValueError(f"{file}: no {mode} measurements")
        by_curve[info["curve"]] = info
    for machine, by_curve in records.items():
        if "BN254" not in by_curve:
            raise ValueError(f"{machine}: no BN254 record")
    return records


def check_readme(path, files):
    with open(path) as f:
        text = f.read()
    benchmark = re.search(r"^## benchmarks\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not benchmark:
        raise ValueError("README has no benchmarks section")
    sections = re.findall(r"^### ([^\n]+)\n(.*?)(?=^### |\Z)",
                          benchmark.group(1), re.M | re.S)
    actual = {}
    for machine, body in sections:
        tables = re.findall(r"<table>.*?</table>", body, re.S)
        if machine in actual or len(tables) != 1:
            raise ValueError(f"{machine}: expected one warm proving table")
        actual[machine] = tables[0]

    records = machine_records(files)
    if not records:
        raise ValueError("no non-suspect measurements")
    if actual.keys() != records.keys():
        raise ValueError("README machines differ from non-suspect source records")
    for machine, by_curve in records.items():
        if actual[machine] != readme_table(by_curve, "warm"):
            raise ValueError(f"{machine}: README warm table is stale; "
                             "update it from the recorded results")
    print(f"{len(records)} README machines' warm tables match the recorded results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="bench/results/machines")
    ap.add_argument("--out", default="-")
    ap.add_argument("--check-readme", metavar="FILE",
                    help="fail if README proving tables differ from the recorded results")
    a = ap.parse_args()
    if a.check_readme and a.out != "-":
        ap.error("--check-readme cannot be combined with --out")

    files = sorted(glob.glob(os.path.join(a.dir, "*.md")))
    if not files:
        sys.exit(f"no machine files under {a.dir}; run bench/scripts/run-benchmark.sh first")

    if a.check_readme:
        try:
            check_readme(a.check_readme, files)
        except ValueError as e:
            sys.exit(str(e))
        return

    skipped = [i for i in map(parse_machine_file, files) if i["suspect"]]
    try:
        records = machine_records(files)
    except ValueError as e:
        sys.exit(str(e))
    L = []
    for machine, by_curve in records.items():
        L.append(f"### {machine}")
        L.append("")
        for info in by_curve.values():
            L.append(f"{info['curve']}: " + describe(info))
        L.append("")
        L.append("**proving (warm)**:")
        L.append("")
        L.append(readme_table(by_curve, "warm"))
        L.append("")

    text = "\n".join(L).rstrip() + "\n"
    if a.out == "-":
        sys.stdout.write(text)
    else:
        with open(a.out, "w") as f:
            f.write(text)
    for info in skipped:
        print(f"skipped {info['machine']} at {info['commit']}: recorded on a loaded box",
              file=sys.stderr)
    print(f"{len(records)} machines rendered", file=sys.stderr)


if __name__ == "__main__":
    main()
