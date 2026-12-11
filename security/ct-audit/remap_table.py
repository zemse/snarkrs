#!/usr/bin/env python3
"""lines.tbl carried from the commit it was written for to the working tree.

    remap_table.py lines.tbl OLD_COMMIT > remapped.tbl

Every span moves by the hunks of `git diff -U0 OLD_COMMIT` in its file: a line before a
hunk keeps its place, one after it moves by the hunk's growth, and one inside it goes to
the hunk's first new line. A row that a hunk overlaps is marked on stderr: its span is a
guess, to be read against the source before the table is trusted.
"""
import re
import subprocess
import sys

old = sys.argv[2]
hunks = {}


def hunks_of(path):
    if path not in hunks:
        out = subprocess.run(
            ["git", "diff", "-U0", old, "--", path], capture_output=True, text=True
        ).stdout
        hs = []
        for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", out, re.M):
            a, an, b, bn = (int(x) if x is not None else 1 for x in m.groups())
            hs.append((a, an, b, bn))
        hunks[path] = hs
    return hunks[path]


def move(path, line, end):
    """The new line of old `line`; `end` picks the last new line of a hunk it falls in."""
    shift, hit = 0, False
    for a, an, b, bn in hunks_of(path):
        if an == 0:
            # Pure insertion after old line `a`.
            if line > a:
                shift = b + bn - 1 - a
            continue
        if line < a:
            break
        if line < a + an:
            return (b + max(bn, 1) - 1 if end else b), True
        # A pure deletion's `+b,0` names the line before it.
        shift = (b + bn if bn else b + 1) - (a + an)
    return line + shift, hit


for row in open(sys.argv[1]):
    row = row.rstrip("\n")
    if not row or row.startswith("#"):
        print(row)
        continue
    where, rest = row.split(" | ", 1)
    path, _, span = where.rpartition(":")
    lo, _, hi = span.partition("-")
    lo, hi = int(lo), int(hi or lo)
    if lo == 0 or not path.startswith("crates/"):
        print(row)
        continue
    nlo, h1 = move(path, lo, False)
    nhi, h2 = move(path, hi, True)
    inside = any(a < hi and a + max(an, 1) > lo for a, an, _, _ in hunks_of(path))
    if h1 or h2 or inside:
        print("review: %s:%s -> %d-%d" % (path, span, nlo, nhi), file=sys.stderr)
    span = "%d-%d" % (nlo, nhi) if nhi != nlo else "%d" % nlo
    print("%s:%s | %s" % (path, span, rest))
