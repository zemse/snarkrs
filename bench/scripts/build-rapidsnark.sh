#!/usr/bin/env bash
# Build rapidsnark (the CPU baseline) and our warm-mode wrapper around its library.
#
# Pinned to v0.1.0, the first release that proves BLS12-381 as well as BN254. Each version
# has its own source tree under bench/vendor, and bench/bin/rapidsnark.version names the one
# the binaries came from, which run-benchmark.sh writes into its record.
#
# One local fix is needed, and it is not ours to keep: build_gmp.sh aborts the whole build
# when the first GNU mirror serves a corrupt tarball instead of falling through to the other
# two (it verifies the checksum after the mirror loop has already broken out of it, and
# deletes the archive on failure). v0.1.0 still does. Worth upstreaming.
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
  patch -p0 < "$HERE/scripts/rapidsnark-gmp-mirror-fallback.patch"
fi

[ -d depends/gmp/package_macos_arm64 ] || ./build_gmp.sh macos_arm64
# The Makefile's -j$(nproc) reads an unset make variable, so without this -j has no limit.
[ -x package_macos_arm64/bin/prover ]  || make macos_arm64 nproc="$(sysctl -n hw.ncpu)"

# Warm wrapper: rapidsnark's stock CLI reparses the zkey on every invocation, so it
# cannot measure steady state. Its library's object API parses once, in
# groth16_prover_create. Same proving code, the setup just lands outside the timed region.
# librapidsnark-fr-fq.a holds the prover and both curves' field code.
PKG="$SRC/package_macos_arm64"
mkdir -p "$HERE/bin"
clang++ -std=c++17 -O3 -o "$HERE/bin/rapidsnark-warm" \
  "$HERE/wrappers/rapidsnark-warm/main.cpp" \
  -I"$PKG/include" -I"$SRC/src" -I"$SRC/depends/ffiasm/c" \
  "$PKG/lib/librapidsnark-fr-fq.a" "$PKG/lib/libgmp.a"

cp "$PKG/bin/prover"   "$HERE/bin/rapidsnark"
cp "$PKG/bin/verifier" "$HERE/bin/rapidsnark-verify"
echo "$TAG (${REV:0:8})" > "$HERE/bin/rapidsnark.version"
echo "built: $HERE/bin/{rapidsnark,rapidsnark-verify,rapidsnark-warm} from $TAG"
