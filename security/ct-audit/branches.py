#!/usr/bin/env python3
"""Control flow and memory indices of compiled functions, for the constant-time audit
(security/README.md).

    branches.py BINARY PATTERN [--closure] [--stop=REGEX] [--lines] [--calls] [--list]
                [--table=FILE] [--only=REGEX] [--show=PATH:LINE[,..]] [--context=N] [--disasm]

Disassembles BINARY (x86_64 or aarch64 ELF, arm64 Mach-O, or an x86_64 PE) with the
llvm-objdump of the Rust toolchain's llvm-tools (or $OBJDUMP) and prints, for every
function whose demangled name matches the regular expression PATTERN: instructions,
conditional branches, indirect branches and calls, direct calls, and memory operands that
carry an index register.

  --closure  also every function reached from those by direct calls and tail calls, not
             descending into names that match --stop (default: the runtime, see STOP)
  --calls    the direct callees of each function
  --lines    the source line of every conditional branch, indirect transfer and indexed
             operand, counted: the innermost frame in this workspace, and the inlined
             library line under it where there is one. Needs line tables
             (CARGO_PROFILE_RELEASE_DEBUG=line-tables-only; on macOS run dsymutil on the
             binary first) and llvm-symbolizer ($SYMBOLIZER, PATH or Homebrew's llvm)
  --list     only the names
  --table    with --lines: sort every conditional branch, indirect transfer and indexed
             operand into a class and print the counts. `loop` and `check` are decided
             by the inlined library line (a range or slice iterator's end test; a bounds,
             capacity or unwrap check), `runtime` is code with no workspace frame in its
             inline stack (thread pool, allocator, locks); everything else is looked up by
             its workspace
             line in FILE, whose rows are `path:line[-line] | class | why`, class one of
             public, documented, secret, position (public for an indexed operand,
             unlisted for a branch) or scan (public for an indexed operand, secret for
             a branch). A line FILE does not have is `unlisted`. Exit
             status 1 if anything is secret or unlisted
  --show     with --lines: the disassembly around every conditional branch and indirect
             transfer whose workspace line is one of PATH:LINE, N instructions each side
             (default 6)
  --disasm   the instructions of each function, one a line

A PE that lld linked (cargo zigbuild for x86_64-pc-windows-gnu) has no symbol table, so
its functions are the .pdata entries (llvm-readobj, $READOBJ) and the stretches between
them, named by the linkage name the DWARF gives at their first instruction: build it with
CARGO_PROFILE_RELEASE_DEBUG=limited, as line tables alone name a function by its last
path segment. Its .debug_aranges leave most of the LTO unit out, so lines are read from
a copy without them (llvm-objcopy, $OBJCOPY).
  --only     with --table: count only what has a frame matching REGEX in its inline
             stack (for a caller that is mostly file handling around inlined secret
             arithmetic)

What is counted:
  x86_64   conditional: jcc, loop*, jrcxz    indirect: jmp or call through a register or
           memory (cmovcc, setcc, sbb and adc are data flow, not counted)
  aarch64  conditional: b.cc, cbz, cbnz, tbz, tbnz    indirect: br, blr
           (csel, csinc, csetm and friends are data flow, not counted)
"""
import atexit
import bisect
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

STOP = (
    r"^(core::panicking|core::slice::index|core::option::|core::result::|core::fmt|"
    r"core::str|alloc::|std::|__rust|__rdl|rayon|<rayon|<alloc|<std|<core::fmt|"
    r"_?_?mem(cpy|set|move|cmp)|_?bzero|_platform_|DYLD-STUB|.*@plt)"
)


def tool(env, name):
    if os.environ.get(env):
        return os.environ[env]
    root = subprocess.run(
        ["rustc", "--print", "sysroot"], capture_output=True, text=True
    ).stdout.strip()
    hits = glob.glob(root + "/lib/rustlib/*/bin/" + name)
    hits += glob.glob(
        os.path.expanduser("~/.rustup/toolchains/stable-*/lib/rustlib/*/bin/" + name)
    )
    hits += [p for p in [shutil.which(name), "/opt/homebrew/opt/llvm/bin/" + name] if p]
    hits = [h for h in hits if os.path.exists(h)]
    if not hits:
        sys.exit("no %s: rustup component add llvm-tools, or set $%s" % (name, env))
    return hits[0]


X86_COND = re.compile(r"^(j(?!mp)[a-z]+|loop[a-z]*)$")
ARM_COND = re.compile(r"^(b\.[a-z]+|cbz|cbnz|tbz|tbnz)$")
HEAD = re.compile(r"^[0-9a-f]+ <(.*)>:$")
INSN = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")


def target(ops):
    """The symbol a direct transfer names, without its offset."""
    a, b = ops.find("<"), ops.rfind(">")
    if a < 0 or b < a:
        return None
    return re.sub(r"\+0x[0-9a-f]+$", "", ops[a + 1 : b])


def classify(mn, ops):
    """(kind, has_index) of one instruction."""
    kind = None
    if X86_COND.match(mn) or ARM_COND.match(mn):
        kind = "cond"
    elif mn in ("br", "blr", "braa", "blraa"):
        kind = "indirect"
    elif mn in ("jmpq", "jmp", "callq", "call") and ops.startswith("*"):
        # Through the GOT is a direct call to a named import.
        kind = "call" if "(%rip)" in ops else "indirect"
    elif mn in ("callq", "call", "bl"):
        kind = "call"
    elif mn in ("jmpq", "jmp", "b") and "<" in ops:
        kind = "jump"
    index = False
    # x86 AT&T: disp(base,index,scale); aarch64: [xN, xM, lsl #3] or [xN, wM, uxtw #2].
    if re.search(r"\(%?\w*,%\w+(,\d)?\)", ops):
        index = not mn.startswith("lea") and not mn.startswith("nop")
    elif re.search(r"\[\w+, [xw]\d+(, \w+( #\d+)?)?\]", ops):
        index = True
    return kind, index


def short(path):
    path = path.replace("\\", "/")
    m = re.search(r"/library/(.*)$", path)
    if m:
        return "std:" + m.group(1)
    for anchor in ("/crates/", "/bin/snarkrs/"):
        i = path.find(anchor)
        if i >= 0:
            return path[i + 1 :]
    m = re.search(r"/registry/src/[^/]+/(.*)$", path)
    if m:
        return m.group(1)
    return path


def symbolize(binary, addrs):
    """addr -> label: the innermost workspace frame, and the inlined library line."""
    if not addrs:
        return {}
    cmd = [
        tool("SYMBOLIZER", "llvm-symbolizer"),
        "--obj=" + binary,
        "--inlines",
        "--output-style=JSON",
    ]
    if os.path.isdir(binary + ".dSYM"):
        cmd.append("--dsym-hint=" + binary + ".dSYM")
    out = subprocess.run(
        cmd,
        input="\n".join("0x%x" % a for a in addrs) + "\n",
        capture_output=True,
        text=True,
    ).stdout
    labels = {}
    for line in out.split("\n"):
        if not line.startswith("{"):
            continue
        j = json.loads(line)
        frames = [
            (short(f.get("FileName", "?")), f.get("Line", 0))
            for f in j.get("Symbol", [])
        ]
        if not frames:
            continue
        inner = "%s:%d" % frames[0]
        # A frame the compiler gave no line (line 0) stands for the one that inlined it.
        ours = next(
            ("%s:%d" % f for f in frames if f[0].startswith(("crates/", "bin/")) and f[1]),
            None,
        )
        label = inner if ours in (None, inner) else "%s (%s)" % (ours, inner)
        stack = " < ".join("%s:%d" % f for f in frames)
        labels[int(j["Address"], 16)] = (label, ours or inner, inner, stack)
    return labels


LOOP = re.compile(r"^std:core/src/(iter/|slice/iter)")
CHECK = re.compile(
    r"^std:(core/src/(slice/(index|mod)\.rs|option\.rs|result\.rs|ptr/|array/|mem/)|"
    r"alloc/src/(raw_vec|vec/|alloc\.rs|boxed|slice\.rs))"
)


# With no workspace frame at all: the thread pool, the allocator, locks and panics.
RUNTIME = re.compile(r"^(std:|rayon|crossbeam|hashbrown|cudarc|objc2|metal|\?)")


def load_table(path):
    rows = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        where, cls, why = [x.strip() for x in line.split("|", 2)]
        f, _, span = where.rpartition(":")
        a, _, b = span.partition("-")
        for k in range(int(a), int(b or a) + 1):
            rows["%s:%d" % (f, k)] = (cls, why)
    return rows


def sort_out(table, label, kind):
    """The class of one branch or index from its (label, ours, inner, stack)."""
    _, ours, inner, _ = label
    if ours != inner and LOOP.match(inner):
        return "loop"
    if ours != inner and CHECK.match(inner):
        return "check"
    if not ours.startswith(("crates/", "bin/")) and RUNTIME.match(ours):
        return "runtime"
    cls = table.get(ours, ("unlisted", ""))[0]
    if cls == "position":
        # Says where an operand lives, nothing about a branch.
        return "public" if kind == "index" else "unlisted"
    if cls == "scan":
        # A masked scan reads every entry by position; a branch on its line picks one.
        return "public" if kind == "index" else "secret"
    return cls


def pe_functions(binary, lines):
    """[(start, name)] of a PE without symbols, named from `lines`, the copy of it without
    .debug_aranges: each .pdata entry, and in the stretches between them (leaf functions,
    which need no unwind entry) each 16-byte boundary where the DWARF's function changes."""
    out = subprocess.run(
        [tool("READOBJ", "llvm-readobj"), "--unwind", binary],
        capture_output=True,
        text=True,
    ).stdout
    pairs = re.findall(
        r"StartAddress: \((0x[0-9A-Fa-f]+)\)\s+EndAddress: \((0x[0-9A-Fa-f]+)\)", out
    )
    ranges = sorted({(int(a, 16), int(b, 16)) for a, b in pairs})
    starts = [a for a, _ in ranges]
    gaps = []
    for (_, b), (nxt, _) in zip(ranges, ranges[1:]):
        gaps += range((b + 15) & ~15, nxt, 16)
    addrs = starts + gaps
    cmd = [
        tool("SYMBOLIZER", "llvm-symbolizer"),
        "--obj=" + lines,
        "--functions=linkage",
        "--no-inlines",
        "--output-style=JSON",
    ]
    res = subprocess.run(
        cmd,
        input="\n".join("0x%x" % a for a in addrs) + "\n",
        capture_output=True,
        text=True,
    ).stdout
    names = {}
    for line in res.split("\n"):
        if line.startswith("{"):
            j = json.loads(line)
            frame = (j.get("Symbol") or [{}])[0]
            names[int(j["Address"], 16)] = frame.get("FunctionName") or ""
    funcs = [(a, names.get(a) or "fn_%x" % a) for a in starts]
    last = None
    for a in gaps:
        n = names.get(a)
        if n and n != last:
            funcs.append((a, n))
        last = n
    return sorted(funcs)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {
        a.split("=")[0]: a.partition("=")[2] for a in sys.argv[1:] if a.startswith("--")
    }
    binary, pattern = args[0], re.compile(args[1])
    stop = re.compile(flags.get("--stop") or STOP)
    out = subprocess.run(
        [tool("OBJDUMP", "llvm-objdump"), "-d", "-C", "--no-show-raw-insn", binary],
        capture_output=True,
        text=True,
    ).stdout
    funcs = collections.OrderedDict()
    cur = None
    heads = [m.group(1) for m in map(HEAD.match, out.split("\n")) if m]
    pe, lines_of = [], binary
    if heads and all(h.startswith(".") for h in heads):
        tmp = tempfile.mkdtemp()
        atexit.register(shutil.rmtree, tmp, True)
        lines_of = os.path.join(tmp, "lines.exe")
        strip = [tool("OBJCOPY", "llvm-objcopy"), "--remove-section=.debug_aranges"]
        subprocess.run(strip + [binary, lines_of], check=True)
        pe = pe_functions(binary, lines_of)
    starts = dict(pe)
    begins = [a for a, _ in pe]

    def head(name):
        # Local symbols can repeat a name: keep every copy apart.
        key, k = name, 1
        while key in funcs:
            k += 1
            key = "%s #%d" % (name, k)
        funcs[key] = {"insns": [], "callees": collections.Counter(), "name": name}
        return funcs[key]

    for line in out.split("\n"):
        m = HEAD.match(line)
        if m:
            cur = None if pe else head(m.group(1))
            continue
        m = INSN.match(line)
        if not m:
            continue
        addr, mn, ops = int(m.group(1), 16), m.group(2), m.group(3)
        if addr in starts:
            cur = head(starts[addr])
        if pe and "<" in ops:
            # No symbols to name a target by: the function holding its address.
            t = re.search(r"(0x[0-9a-f]+) <", ops)
            if t:
                i = bisect.bisect_right(begins, int(t.group(1), 16)) - 1
                if i >= 0:
                    ops = ops[: ops.index("<")] + "<%s>" % pe[i][1]
        if cur is None:
            continue
        kind, index = classify(mn, ops)
        if kind == "jump":
            t = target(ops)
            kind = "call" if t and t != cur["name"] else None
        if kind == "call":
            cur["callees"][target(ops) or ops] += 1
        cur["insns"].append((addr, kind, index))
        cur.setdefault("text", []).append("%x: %s %s" % (addr, mn, ops))

    picked = [n for n, f in funcs.items() if pattern.search(f["name"])]
    depth = {n: 0 for n in picked}
    if "--closure" in flags:
        queue = list(picked)
        while queue:
            n = queue.pop(0)
            for c in funcs[n]["callees"]:
                if c in funcs and c not in depth and not stop.search(c):
                    depth[c] = depth[n] + 1
                    queue.append(c)
        picked = list(depth)

    table = load_table(flags["--table"]) if flags.get("--table") else None
    only = re.compile(flags["--only"]) if flags.get("--only") else None
    total, bad = collections.Counter(), []
    labels = {}
    if "--lines" in flags:
        want = [
            a
            for n in picked
            for a, kind, index in funcs[n]["insns"]
            if kind in ("cond", "indirect") or index
        ]
        labels = symbolize(lines_of, want)

    for n in picked:
        f = funcs[n]
        if "--list" in flags:
            print(n)
            continue
        count = collections.Counter(k for _, k, _ in f["insns"])
        idx = sum(1 for _, _, i in f["insns"] if i)
        print(
            "%s\n  instructions %d, conditional branches %d, indirect %d, calls %d, "
            "indexed operands %d"
            % (n, len(f["insns"]), count["cond"], count["indirect"], count["call"], idx)
        )
        if "--closure" in flags:
            print("  depth %d" % depth[n])
        if "--calls" in flags:
            for c, k in sorted(f["callees"].items()):
                print("    call x%d %s" % (k, c))
        if "--disasm" in flags:
            print("\n".join("    " + t for t in f["text"]))
            continue
        if flags.get("--show"):
            ctx = int(flags.get("--context") or 6)
            for i, (a, kind, index) in enumerate(f["insns"]):
                if kind in ("cond", "indirect") and labels.get(a, ("",) * 4)[1] in flags["--show"].split(","):
                    print("    -- %s" % labels[a][3][:300])
                    for j in range(max(0, i - ctx), min(len(f["text"]), i + ctx + 1)):
                        print("    %s %s" % (">" if j == i else " ", f["text"][j][:150]))
            continue
        if "--lines" in flags:
            lines = collections.Counter()
            classes = collections.Counter()
            unknown = ("?", "?", "?", "?")
            for a, kind, index in f["insns"]:
                label = labels.get(a, unknown)
                if only and not only.search(label[3]):
                    continue
                for k in [kind if kind in ("cond", "indirect") else None, "index" if index else None]:
                    if k is None:
                        continue
                    cls = sort_out(table, label, k) if table is not None else ""
                    classes[(k, cls)] += 1
                    total[(k, cls)] += 1
                    if cls in ("secret", "unlisted"):
                        bad.append((n, k, cls, label[0]))
                    if table is None or cls not in ("loop", "check"):
                        lines[(k, cls, label[0])] += 1
            if table is not None:
                for k in ("cond", "indirect", "index"):
                    row = ["%s %d" % (c, v) for (kk, c), v in sorted(classes.items()) if kk == k]
                    if row:
                        print("    %-8s %s" % (k, ", ".join(row)))
            for (kind, cls, where), k in sorted(lines.items()):
                print("      %-8s x%-3d %-10s %s" % (kind, k, cls, where))
    if table is not None:
        print("total")
        for k in ("cond", "indirect", "index"):
            row = ["%s %d" % (c, v) for (kk, c), v in sorted(total.items()) if kk == k]
            print("    %-8s %s" % (k, ", ".join(row) or "0"))
        for n, k, cls, where in bad:
            print("  %s %s in %s at %s" % (cls, k, n[:80], where))
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
