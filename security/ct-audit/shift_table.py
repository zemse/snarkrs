#!/usr/bin/env python3
"""lines.tbl for a tree that differs from the audited one by added lines.

    shift_table.py lines.tbl PATH:AFTER:N [PATH:AFTER:N ..] > shifted.tbl

Every row of PATH whose lines lie after line AFTER moves down by N.
"""
import sys

shifts = {}
for a in sys.argv[2:]:
    path, after, n = a.rsplit(":", 2)
    shifts[path] = (int(after), int(n))
for line in open(sys.argv[1]):
    row = line.rstrip("\n")
    if not row or row.startswith("#"):
        print(row)
        continue
    where, rest = row.split(" | ", 1)
    path, _, span = where.rpartition(":")
    if path in shifts:
        after, n = shifts[path]
        lo, _, hi = span.partition("-")
        lo, hi = int(lo), int(hi or lo)
        lo, hi = (lo + n if lo > after else lo), (hi + n if hi > after else hi)
        span = "%d-%d" % (lo, hi) if hi != lo else "%d" % lo
    print("%s:%s | %s" % (path, span, rest))
