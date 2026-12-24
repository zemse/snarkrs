#!/usr/bin/env bash
# Builds both wasm packages of the browser prover into npm/web/dist for `@snarkrs/web`:
# dist/bn254 (the default crates/web build) and dist/bls12381 (the `bls12-381` feature).
# dist is gitignored; `npm pack` in npm/web ships it.
#
# The same build as web/scripts/build-wasm.sh, minus the site's static/pkg copy and
# content hash. Keep the wasm-bindgen check: a CLI at another version than Cargo.lock's
# builds fine and then `requestAdapter()` quietly resolves to nothing. See that script.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pkg="$(cd "$here/.." && pwd)"
root="$(cd "$pkg/../.." && pwd)"
dist="$pkg/dist"
out="$root/target/npm-web"

command -v wasm-pack >/dev/null || { echo "wasm-pack is not installed" >&2; exit 1; }
command -v wasm-opt  >/dev/null || { echo "wasm-opt is not installed (brew install binaryen)" >&2; exit 1; }

want="$(awk '/^name = "wasm-bindgen"$/{getline; gsub(/[",]/,""); print $3; exit}' "$root/Cargo.lock")"
echo "wasm-bindgen in Cargo.lock: $want"

rm -rf "$dist" "$out"
mkdir -p "$dist"

# build <name> [cargo args...]: wasm-pack into target/npm-web/<name>, wasm-opt into dist/<name>.
build() {
  local name="$1"; shift
  ( cd "$root" && wasm-pack build crates/web --target web --release \
      --out-dir "$out/$name" --out-name snarkrs_web "$@" )
  local raw="$root/target/wasm32-unknown-unknown/release/snarkrs_web.wasm"
  local got
  got="$(strings -a "$raw" | grep -o '"version":"[0-9.]*"' | head -1 | cut -d'"' -f4 || true)"
  if [ "$got" != "$want" ]; then
    echo "wasm-bindgen skew: the .wasm was built against '$got', Cargo.lock has $want." >&2
    exit 1
  fi
  mkdir -p "$dist/$name"
  wasm-opt -O -o "$dist/$name/snarkrs_web_bg.wasm" "$out/$name/snarkrs_web_bg.wasm"
  cp "$out/$name/snarkrs_web.js" "$out/$name/snarkrs_web.d.ts" "$dist/$name/"
  printf '%-10s %10d bytes after wasm-opt -O\n' "$name" "$(wc -c < "$dist/$name/snarkrs_web_bg.wasm")"
}

build bn254
build bls12381 -- --features bls12-381

cp "$root/LICENSE-MIT" "$root/LICENSE-APACHE" "$pkg/"
