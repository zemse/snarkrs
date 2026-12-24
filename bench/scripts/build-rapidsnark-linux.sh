#!/usr/bin/env bash
# Linux/x86_64 twin of build-rapidsnark.sh, for the EC2 GPU box.
#
# Same baseline at the same pinned version, same warm wrapper, different toolchain triple:
# rapidsnark's Makefile calls the native target "host" and drops it in package/ rather than
# package_macos_arm64/. The build_gmp.sh mirror-fallback patch is applied here too, because
# the bug is in the script and not in the platform: it breaks out of the mirror loop on
# transfer success, verifies the checksum only after the loop, and deletes the archive on
# mismatch, so a single corrupt mirror kills the build with two good mirrors left untried.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$HERE/vendor"
TAG=v0.1.0
REV=9f2d959d6a100869c11b40cdb6a58447f4a41ace
SRC="$VENDOR/rapidsnark-$TAG"

mkdir -p "$VENDOR"
if [ ! -d "$SRC" ]; then
  git clone --recursive --depth 1 --branch "$TAG" https://github.com/iden3/rapidsnark.git "$SRC"
fi
cd "$SRC"
[ "$(git rev-parse HEAD)" = "$REV" ] || { echo "$SRC is not rapidsnark $TAG ($REV)" >&2; exit 1; }
if [ ! -f build_gmp.sh.orig ]; then
  cp build_gmp.sh build_gmp.sh.orig
  patch -p0 < "$HERE/scripts/rapidsnark-gmp-mirror-fallback.patch" || {
    echo "patch did not apply; continuing with upstream build_gmp.sh" >&2
    cp build_gmp.sh.orig build_gmp.sh
  }
fi

[ -d depends/gmp/package ] || ./build_gmp.sh host
# The Makefile's -j$(nproc) reads an unset make variable, so without this -j has no limit.
[ -x package/bin/prover ]  || make host nproc="$(nproc)"

PKG="$SRC/package"
mkdir -p "$HERE/bin"
cp "$PKG/bin/prover" "$HERE/bin/rapidsnark"
cp "$PKG/bin/verifier" "$HERE/bin/rapidsnark-verify"

# Warm wrapper: the stock CLI reparses the zkey on every invocation, so it cannot measure
# steady state. Its library's object API parses once, in groth16_prover_create, which lands
# outside the timed region. librapidsnark-fr-fq.a holds the prover and both curves' field
# code, built with OpenMP here, so the link needs -fopenmp.
g++ -std=c++17 -O3 -fopenmp -o "$HERE/bin/rapidsnark-warm" \
  "$HERE/wrappers/rapidsnark-warm/main.cpp" \
  -I"$PKG/include" -I"$SRC/src" -I"$SRC/depends/ffiasm/c" \
  "$PKG/lib/librapidsnark-fr-fq.a" "$PKG/lib/libgmp.a" -lpthread

echo "$TAG (${REV:0:8})" > "$HERE/bin/rapidsnark.version"
echo "built: $HERE/bin/rapidsnark $HERE/bin/rapidsnark-verify $HERE/bin/rapidsnark-warm from $TAG"
