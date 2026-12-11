#!/usr/bin/env python3
"""Where a ladder's digit meets control flow, for the constant-time audit.

    branches.py BINARY PATTERN --disasm | digit_scan.py

A digit of the secret ladders is a byte whose low seven bits are a table index
(`x & 127`), and that mask is the only 0x7f in them. For every such mask in the
disassembly on stdin this looks at the next 40 instructions for a compare (or a decrement
or subtraction) of the masked register and, within nine instructions of it, a conditional or indirect branch:
the shape of a lookup compiled to a branch tree or a jump table. A masked scan has none:
it compares the index with each entry and keeps the result as data.

The AVX-512 IFMA ladders (`ifma::ladder::run_secret`, `glv::secret::lanes`) hold their
digits, signs and zero tests in vectors and `k` registers, which no branch reads. What
this looks for there is the way out: every `kmov` from a `k` register to a general one
(`lane masks`), followed through moves and logic for 24 instructions to the first
instruction that sets the flags from it; a conditional branch, `setcc` or `cmovcc` that
reads those flags is the shape of finding 40's prefilter, `kmovw %k2, %ecx` ..
`xorb $-0x1, %al; je`. The `tables` functions are left out: they are built from the
points alone and branch on their masks by design.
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

# Lane masks that leave the mask registers, in the IFMA ladders.
LANES = re.compile(r"ifma::ladder::run_secret|glv::secret::lanes::")
TABLES = re.compile(r"(ladder|lanes)::tables::")
KMOV = re.compile(r": kmov[bwdq]\s+%k\d, (%\w+)$")
OPS = re.compile(r": (\w+)\s+(.*)$")
FLAGS = re.compile(r"(cmp|test|and|or|xor|sub|add|dec|inc|neg|sh[lr]|sar|bt)[bwlq]?$")
COPY = re.compile(r"(mov|movz|movs|and|or|xor|not|sh[lr]|sar|lea|add|sub)[a-z]*$")
READS = re.compile(r"(j(?!mp)[a-z]+|set[a-z]+|cmov[a-z]+)$")


def regs(text):
    out = set()
    for r in re.findall(r"%\w+", text):
        out.update(family(r))
    return out


fn = "?"
for i, line in enumerate(lines):
    if not line.startswith(" "):
        fn = line
        continue
    m = KMOV.search(line)
    if not m or not LANES.search(fn) or TABLES.search(fn):
        continue
    taint = set(family(m.group(1)))
    kind = "kept as data"
    for j in range(i + 1, min(i + 25, len(lines))):
        o = OPS.search(lines[j])
        if not o or not lines[j].startswith(" "):
            break
        op, args = o.group(1), o.group(2).split("#")[0]
        parts = [a.strip() for a in re.split(r",\s*(?![^()]*\))", args)]
        used = regs(args) & taint
        if used and FLAGS.match(op):
            # The flags now follow the mask: what reads them before they are set again?
            for k in range(j + 1, min(j + 10, len(lines))):
                n = OPS.search(lines[k])
                if not n:
                    break
                if READS.match(n.group(1)):
                    kind = "BRANCH (%s)" % n.group(1)
                    break
                if FLAGS.match(n.group(1)) or n.group(1).startswith(("call", "ret", "jmp")):
                    break
            if kind != "kept as data":
                break
        dst = parts[-1] if parts else ""
        if COPY.match(op) and len(parts) > 1 and regs(",".join(parts[:-1])) & taint:
            if dst.startswith("%"):
                taint.update(family(dst))
        elif dst.startswith("%") and op.startswith(("mov", "lea", "pop", "kmov")):
            # Overwritten from something else.
            taint.difference_update(family(dst))
        if not taint:
            break
    found[(fn, "lane mask: " + kind)] += 1
bad = 0
for (fn, kind), n in sorted(found.items()):
    print("%3d %-16s %s" % (n, kind, fn[:140]))
    bad += not kind.endswith("kept as data")
sys.exit(1 if bad else 0)
