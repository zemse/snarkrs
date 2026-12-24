"""The npm packages: `@snarkrs/native`, and one `@snarkrs/<platform>` package per release target
holding the Node addon (`crates/node`), which npm installs through `optionalDependencies`.
They are versioned with the `snarkrs` crate, whose version release-plz bumps, and `pack` writes
it into every package.json first, so the committed versions need no bump by hand.

    python3 npm/scripts/npm.py version            fail unless every package is at the snarkrs crate's version
    python3 npm/scripts/npm.py version --write    set every package to the snarkrs crate's version
    python3 npm/scripts/npm.py native TARGET DIR  copy the addon cargo built in DIR into its package
    python3 npm/scripts/npm.py pack OUT [PKG...]  set the versions, then `npm pack` the packages (default: all with an addon) into OUT

The Makefile's `npm-native` and `npm-pack` call these, and .github/workflows/npm.yml calls those.
"""

import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NPM = os.path.join(ROOT, "npm")
WRAPPER = os.path.join(NPM, "snarkrs")

# Rust target, the package directory under npm/platforms, and the shared object cargo writes.
TARGETS = {
    "aarch64-apple-darwin": ("darwin-arm64", "libsnarkrs_node.dylib"),
    "x86_64-unknown-linux-gnu": ("linux-x64-gnu", "libsnarkrs_node.so"),
    "aarch64-unknown-linux-gnu": ("linux-arm64-gnu", "libsnarkrs_node.so"),
    "x86_64-pc-windows-msvc": ("win32-x64-msvc", "snarkrs_node.dll"),
}

# Shipped in every package, copied from the repository root at pack time.
LICENSES = ["LICENSE-MIT", "LICENSE-APACHE"]


def platform_dir(name):
    return os.path.join(NPM, "platforms", name)


def packages():
    return [WRAPPER] + [platform_dir(name) for name, _ in TARGETS.values()]


def snarkrs_version():
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return next(p["version"] for p in json.loads(out)["packages"] if p["name"] == "snarkrs")


def read(pkg):
    with open(os.path.join(pkg, "package.json")) as f:
        return json.load(f)


def write(pkg, manifest):
    with open(os.path.join(pkg, "package.json"), "w", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def version(argv):
    want = snarkrs_version()
    wrong = []
    for pkg in packages():
        m = read(pkg)
        deps = m.get("optionalDependencies", {})
        if m["version"] == want and all(v == want for v in deps.values()):
            continue
        if "--write" in argv:
            m["version"] = want
            for d in deps:
                deps[d] = want
            write(pkg, m)
        else:
            wrong.append(f"{m['name']} {m['version']}")
    if wrong:
        sys.exit(f"snarkrs is at {want}, but: {', '.join(wrong)} (npm.py version --write)")


def native(argv):
    target, built = argv
    name, lib = TARGETS[target]
    dest = os.path.join(platform_dir(name), f"snarkrs.{name}.node")
    shutil.copyfile(os.path.join(built, lib), dest)
    print(f"{dest} ({os.path.getsize(dest)} bytes)")


def pack(argv):
    out, *names = argv
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    version(["--write"])
    chosen = [WRAPPER] if not names else []
    for name, _ in TARGETS.values():
        has_addon = os.path.exists(os.path.join(platform_dir(name), f"snarkrs.{name}.node"))
        if (name in names) or (not names and has_addon):
            chosen.append(platform_dir(name))
    if "snarkrs" in names:
        chosen.insert(0, WRAPPER)
    for pkg in chosen:
        for f in LICENSES:
            shutil.copyfile(os.path.join(ROOT, f), os.path.join(pkg, f))
        # On Windows `npm` is npm.cmd, which only a shell finds.
        subprocess.run(
            ["npm", "pack", "--pack-destination", out], cwd=pkg, check=True, shell=os.name == "nt"
        )


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["help"]
    {"version": version, "native": native, "pack": pack}.get(
        cmd, lambda _: sys.exit(__doc__)
    )(rest)
