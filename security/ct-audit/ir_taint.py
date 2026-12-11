#!/usr/bin/env python3
"""Taint pass over textual LLVM IR for the constant-time audit (security/README.md).

    ir_taint.py FILE.ll FUNCTION ARG[,ARG..]

Marks what the listed arguments (%0, %1, ..) point at or hold as secret, carries the mark
through every instruction, phi, load, store and memcpy of FUNCTION (memory by the alloca
or argument a pointer is derived from, to a fixed point), and prints every conditional
branch, switch and variable address index, each as `secret` or `public`. Exit status 1 if
any is secret. A callee is not entered: its result is secret when any argument is. Coarse
on purpose: anything stored to a stack slot taints the whole slot.
"""
import re
import sys


def body(lines, name):
    out, on = [], False
    for no, line in enumerate(lines, 1):
        if line.startswith("define") and "@%s(" % name in line:
            on = True
            continue
        if on and line.startswith("}"):
            return out
        if on:
            out.append((no, line))
    sys.exit("no function %s" % name)


NAME = re.compile(r"%[\w.]+")


def main():
    path, fn, args = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    ins = body(open(path).read().split("\n"), fn)
    defs = {}
    for _, line in ins:
        m = re.match(r"\s*(%[\w.]+) = (.*)", line)
        if m:
            defs[m.group(1)] = m.group(2)

    def base(p, depth=0):
        d = defs.get(p)
        if d is None or depth > 64:
            return p
        m = re.match(r"getelementptr[^%]*(%[\w.]+)", d)
        if m:
            return base(m.group(1), depth + 1)
        return p

    val = set(args)  # secret values (a secret pointer argument: what it points at)
    mem = set(args)  # secret memory, by base
    changed = True
    while changed:
        changed = False

        def mark(s, x):
            nonlocal changed
            if x not in s:
                s.add(x)
                changed = True

        for _, line in ins:
            m = re.match(r"\s*(%[\w.]+) = (.*)", line)
            if m:
                dst, rhs = m.groups()
                ops = NAME.findall(rhs)
                if rhs.startswith("load"):
                    p = ops[-1] if ops else None
                    if p and (base(p) in mem or p in val - set(args)):
                        mark(val, dst)
                elif rhs.startswith("getelementptr"):
                    # A pointer is secret only through its indices.
                    if any(o in val and o not in args for o in ops[1:]):
                        mark(val, dst)
                elif rhs.startswith("alloca"):
                    pass
                elif "call" in rhs.split("(")[0]:
                    if any(o in val or base(o) in mem for o in ops):
                        mark(val, dst)
                        mark(mem, dst)
                elif any(o in val and o not in args for o in ops):
                    mark(val, dst)
                continue
            m = re.match(r"\s*store [^%]*?(%[\w.]+)?, ptr (%[\w.]+)", line)
            if m and m.group(1) and (m.group(1) in val or base(m.group(1)) in mem):
                mark(mem, base(m.group(2)))
            m = re.match(r"\s*(?:tail )?call void @llvm\.mem(?:cpy|move)[^(]*\((.*)", line)
            if m:
                ops = NAME.findall(m.group(1))
                if len(ops) >= 2 and base(ops[1]) in mem:
                    mark(mem, base(ops[0]))
            m = re.match(r"\s*(?:tail )?call void @(?!llvm)[\w.]+\((.*)", line)
            if m:
                ops = NAME.findall(m.group(1))
                if any(o in val or base(o) in mem for o in ops):
                    for o in ops:
                        mark(mem, base(o))

    secret = lambda x: x in val and x not in args
    counts = {"branch": [0, 0], "switch": [0, 0], "index": [0, 0]}
    bad = []
    for no, line in ins:
        kind, ops = None, []
        m = re.match(r"\s*br i1 (%[\w.]+)", line)
        if m:
            kind, ops = "branch", [m.group(1)]
        m = re.match(r"\s*switch \w+ (%[\w.]+)", line)
        if m:
            kind, ops = "switch", [m.group(1)]
        m = re.match(r"\s*%[\w.]+ = getelementptr[^%]*%[\w.]+(.*)", line)
        if m and NAME.search(m.group(1)):
            kind, ops = "index", NAME.findall(m.group(1))
        if kind is None:
            continue
        s = any(secret(o) for o in ops)
        counts[kind][s] += 1
        if s:
            bad.append("%s:%d: secret %s: %s" % (path, no, kind, line.strip()[:120]))
    sel = sum(1 for _, l in ins if re.search(r"= select ", l))
    print(
        "%s: conditional branches %d public %d secret, switches %d/%d, "
        "variable indices %d public %d secret, selects %d"
        % (
            fn,
            counts["branch"][0],
            counts["branch"][1],
            counts["switch"][0],
            counts["switch"][1],
            counts["index"][0],
            counts["index"][1],
            sel,
        )
    )
    for b in bad:
        print("  " + b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
