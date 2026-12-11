#!/usr/bin/env python3
"""Whether a stripped build holds the audited functions' instructions.

    find_code.py SYMBOLIZED_BINARY STRIPPED_BINARY

The x86_64 release is linked without a symbol table, so its functions cannot be named.
This takes every function of SYMBOLIZED_BINARY that functions.re selects, as its sequence
of mnemonics and register operands (addresses, branch targets and hexadecimal immediates
blanked, as in same_code.sh), and looks for that sequence in the .text of STRIPPED_BINARY.
Prints how many were found whole, and fails if one is missing.
"""
import os
import re
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import branches  # noqa: E402


def norm(text):
    text = re.sub(r"<.*$", "", text)
    text = re.sub(r"#.*$", "", text)
    text = re.sub(r"-?0x[0-9a-f]+", "", text)
    return " ".join(text.split())


def main():
    sym, stripped = sys.argv[1], sys.argv[2]
    pattern = open(os.path.join(here, "functions.re")).read().strip()
    out = subprocess.run(
        [sys.executable, os.path.join(here, "branches.py"), sym, pattern, "--disasm"],
        capture_output=True,
        text=True,
    ).stdout
    funcs, cur = [], None
    for line in out.split("\n"):
        if not line.startswith(" "):
            cur = [line, []]
            funcs.append(cur)
        elif cur is not None and ": " in line:
            cur[1].append(norm(line.split(": ", 1)[1]))
    raw = subprocess.run(
        [branches.tool("OBJDUMP", "llvm-objdump"), "-d", "--no-show-raw-insn", "-j", ".text", stripped],
        capture_output=True,
        text=True,
    ).stdout
    hay = "\n".join(
        norm(m.group(1)) for m in re.finditer(r"^\s+[0-9a-f]+:\s+(.*)$", raw, re.M)
    )
    hay = "\n" + hay + "\n"
    found = missing = insns = 0
    for name, body in funcs:
        if not body:
            continue
        if "\n" + "\n".join(body) + "\n" in hay:
            found += 1
            insns += len(body)
        else:
            missing += 1
            print("not found: %s (%d instructions)" % (name[:120], len(body)))
    print("%d functions found whole (%d instructions), %d missing" % (found, insns, missing))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
