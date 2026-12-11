#!/usr/bin/env python3
"""Where a ladder's digit meets control flow, for the constant-time audit.

    branches.py BINARY PATTERN --disasm | digit_scan.py

A digit of the secret ladders is a byte whose low seven bits are a table index
(`x & 127`), and that mask is the only 0x7f in them. For every such mask in the
disassembly on stdin this looks at the next 40 instructions for a compare (or a decrement
or subtraction) of the masked register and, within nine instructions of it, a conditional or indirect branch:
the shape of a lookup compiled to a branch tree or a jump table. A masked scan has none:
it compares the index with each entry and keeps the result as data.
"""
import collections
import re
import sys

X86 = {
    "a": ["al", "ax", "eax", "rax"],
    "b": ["bl", "bx", "ebx", "rbx"],
    "c": ["cl", "cx", "ecx", "rcx"],
    "d": ["dl", "dx", "edx", "rdx"],
    "si": ["sil", "si", "esi", "rsi"],
    "di": ["dil", "di", "edi", "rdi"],
    "bp": ["bpl", "bp", "ebp", "rbp"],
}
for i in range(8, 16):
    X86["r%d" % i] = ["r%db" % i, "r%dw" % i, "r%dd" % i, "r%d" % i]


def family(reg):
    reg = reg.lstrip("%")
    for names in X86.values():
        if reg in names:
            return ["%" + n for n in names]
    if re.match(r"[wx]\d+$", reg):
        return ["w" + reg[1:], "x" + reg[1:]]
    return [reg]


MASK = re.compile(r"and\s+([wx]\d+), [wx]\d+, #0x7f\b|and[bwlq]?\s+\$0x7f, (%\w+)")
BRANCH = re.compile(r": (j(?!mp 0x)[a-z]+|b\.[a-z]+|cbn?z|tbn?z|br|jmpq?\s+\*)")

lines = sys.stdin.read().split("\n")
found = collections.Counter()
fn = "?"
for i, line in enumerate(lines):
    if not line.startswith(" "):
        fn = line
        continue
    m = MASK.search(line)
    if not m:
        continue
    names = family(m.group(1) or m.group(2))
    kind = "kept as data"
    for j in range(i + 1, min(i + 41, len(lines))):
        t = lines[j]
        if re.search(r": (cmp|dec|sub)[bwlq]?\s", t) and any(re.search(re.escape(n) + r"\b", t) for n in names):
            for k in range(j + 1, min(j + 10, len(lines))):
                b = BRANCH.search(lines[k])
                if b:
                    kind = "BRANCH (%s)" % b.group(1).split()[0]
                    break
            break
    found[(fn, kind)] += 1
bad = 0
for (fn, kind), n in sorted(found.items()):
    print("%3d %-16s %s" % (n, kind, fn[:140]))
    bad += kind != "kept as data"
sys.exit(1 if bad else 0)
