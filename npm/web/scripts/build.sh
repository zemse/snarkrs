#!/usr/bin/env bash
# Builds the wasm packages of `@snarkrs/web` into npm/web/dist: the browser prover as dist/bn254
# (the default crates/web build) and dist/bls12381 (the `bls12-381` feature), and the trusted
# setup on both curves as dist/ceremony (crates/web-ceremony).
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

# build <name> <crate> [cargo args...]: wasm-pack of crates/<crate> into target/npm-web/<name>,
# wasm-opt into dist/<name>.
build() {
  local name="$1" crate="$2"; shift 2
  local file="snarkrs_${crate//-/_}"
  ( cd "$root" && wasm-pack build "crates/$crate" --target web --release \
      --out-dir "$out/$name" --out-name "$file" "$@" )
  local raw="$root/target/wasm32-unknown-unknown/release/$file.wasm"
  local got
  got="$(strings -a "$raw" | grep -o '"version":"[0-9.]*"' | head -1 | cut -d'"' -f4 || true)"
  if [ "$got" != "$want" ]; then
    echo "wasm-bindgen skew: the .wasm was built against '$got', Cargo.lock has $want." >&2
    exit 1
  fi
  mkdir -p "$dist/$name"
  wasm-opt -O -o "$dist/$name/${file}_bg.wasm" "$out/$name/${file}_bg.wasm"
  cp "$out/$name/$file.js" "$out/$name/$file.d.ts" "$dist/$name/"
  printf '%-10s %10d bytes after wasm-opt -O\n' "$name" "$(wc -c < "$dist/$name/${file}_bg.wasm")"
}

build bn254 web
build bls12381 web -- --features bls12-381
# For size but in the crates with the field and the ladders: 6.8 MB against 11.2 for the release
# profile's opt-level 3 throughout, and a contribution takes as long.
hot=()
for crate in snarkrs-field snarkrs-msm ark-ff ark-ec; do
  hot+=(--config "profile.release.package.$crate.opt-level=3")
done
CARGO_PROFILE_RELEASE_OPT_LEVEL=s build ceremony web-ceremony -- "${hot[@]}"

# The ceremony runs each call on a fresh instance, and the glue keeps the first one it makes for
# good (wasm-bindgen's own way out, --experimental-reset-state-function, is not one wasm-pack
# passes on). So the glue gets a `reset` that forgets it, and its views of the memory.
glue="$dist/ceremony/snarkrs_web_ceremony.js"
for line in 'let wasmModule, wasmInstance, wasm;' 'let __wbg_init_promise;'; do
  grep -qx "$line" "$glue" || {
    echo "wasm-bindgen's glue has changed: $glue has no line \`$line\`" >&2
    exit 1
  }
done
{
  printf '\n/// Added by npm/web/scripts/build.sh.\nexport function reset() {\n'
  printf '    wasmModule = wasmInstance = wasm = __wbg_init_promise = undefined;\n'
  sed -n 's/^let \(cached[A-Za-z0-9]*Memory0\) = null;$/    \1 = null;/p' "$glue"
  printf '}\n'
} > "$out/reset.js"
cat "$out/reset.js" >> "$glue"
printf 'export function reset(): void;\n' >> "${glue%.js}.d.ts"

cp "$root/LICENSE-MIT" "$root/LICENSE-APACHE" "$pkg/"
