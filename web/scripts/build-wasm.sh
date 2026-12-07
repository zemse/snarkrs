#!/usr/bin/env bash
# Builds the WebGPU prover to wasm and puts it in static/pkg, which the worker loads at
# runtime. Run this before `npm run build`; static/pkg is gitignored because it is fully
# reproducible from the workspace.
#
# The wasm-bindgen version check is the load-bearing part of this script. wgpu's WebGPU
# backend vendors its own generated bindings against one wasm-bindgen version. If the CLI
# that runs bindgen is a different version, the build succeeds, the page loads, and
# `requestAdapter()` quietly resolves to nothing: you get "no adapter on this machine" on a
# Mac that plainly has one. No compile error, no console warning.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"

command -v wasm-pack >/dev/null || { echo "wasm-pack is not installed" >&2; exit 1; }
command -v wasm-opt  >/dev/null || { echo "wasm-opt is not installed (brew install binaryen)" >&2; exit 1; }

# The single source of truth for the pin: whatever cargo actually resolved.
want="$(awk '/^name = "wasm-bindgen"$/{getline; gsub(/[",]/,""); print $3; exit}' "$root/Cargo.lock")"
echo "wasm-bindgen in Cargo.lock: $want"

# G16_WASM_DEBUG_TRACE=1 adds the `debug-trace` exports the page's `?trace=1` calls, to both
# packages. Debugging builds only: a trace runs at public blinders and reveals the witness to
# anyone who can guess it, so deploy.sh refuses a package that carries them.
trace_features=()
if [ "${G16_WASM_DEBUG_TRACE:-}" = 1 ]; then
  echo "debug-trace: building WITH the trace exports; do not deploy this package"
  trace_features=(debug-trace)
fi
join_features() { local IFS=,; echo "$*"; }

# wasm-pack's own wasm-opt is off in crates/web/Cargo.toml so the size before
# optimisation survives to be measured.
bn_args=()
[ "${#trace_features[@]}" -eq 0 ] || bn_args=(-- --features debug-trace)
( cd "$root" && wasm-pack build crates/web --target web --release \
    --out-dir pkg --out-name snarkrs_web ${bn_args[@]+"${bn_args[@]}"} )

raw="$root/target/wasm32-unknown-unknown/release/snarkrs_web.wasm"
bg="$root/crates/web/pkg/snarkrs_web_bg.wasm"

# rustc stamps the wasm-bindgen version into the schema section of its output and the CLI
# refuses to run against a section it does not understand. Comparing that stamp against
# Cargo.lock catches what the CLI cannot: a stale target/ from a build at another version.
got="$(strings -a "$raw" | grep -o '"version":"[0-9.]*"' | head -1 | cut -d'"' -f4 || true)"
[ -n "$got" ] || { echo "could not read a wasm-bindgen version out of $raw" >&2; exit 1; }
if [ "$got" != "$want" ]; then
  echo "wasm-bindgen skew: the .wasm was built against $got, Cargo.lock has $want." >&2
  echo "A skew against wgpu's vendored bindings fails at requestAdapter(), silently." >&2
  exit 1
fi
echo "wasm-bindgen stamped in the .wasm:  $got   (matches)"

before="$(wc -c < "$bg")"
wasm-opt -O -o "$bg.opt" "$bg"
mv "$bg.opt" "$bg"
after="$(wc -c < "$bg")"

rm -rf "$here/../static/pkg"
cp -R "$root/crates/web/pkg" "$here/../static/pkg"
# wasm-pack writes a package.json into its output. Left in static/ it is a public file that
# claims this directory is an npm package, which it is not.
rm -f "$here/../static/pkg/package.json" "$here/../static/pkg/.gitignore" "$here/../static/pkg/README.md"

printf '\nrustc output          %10d bytes\n' "$(wc -c < "$raw")"
printf 'after wasm-bindgen    %10d bytes\n' "$before"
# 2.2 MB, not the 1.5 MB in design section 6. That budget was written for a product prover
# shipping one circuit; this build is 1.90 MB because merging the CPU-side optimisation work
# into main brought heavily unrolled field and MSM code into the same cdylib, and because
# this page also carries the CPU control backend. Worth 400 KB on a page whose next act is to
# download 262 MB of proving keys. The check stays, so a future regression still has to be
# noticed and argued for rather than sliding through.
#
# 3.8 MB since 2026-09-28: the first deploy after 9 Sep built 3.73 MB. The growth predates the
# 27-28 Sep bug round (raw rustc output 5.29 MB at its start, 5.36 MB after it) and is being
# traced; this raise ships the round's wgpu fixes rather than holding them for it.
# The growth was the CPU MSM's batch-affine windows (387302af, 94070c48, 0412dbe2, 14 Nov) and
# the earlier 10-12 Oct GLV ladders, which inline the portable `mont_mul` at every field
# operation: 6.70 MB after wasm-opt at 1fc809b2. `mont_mul_portable` is out of line on wasm32,
# which brings it to 4.85 MB raw and 2.89 MB after wasm-opt, with Chrome's single-thread CPU
# prove of js_2x2_d16 and js_8x8_d32 level within 1%.
printf 'after wasm-opt -O     %10d bytes   budget is 3800000\n' "$after"
[ "$after" -le 3800000 ] || { echo "over the 3.8 MB budget; see the note above before raising it." >&2; exit 1; }

# The BLS12-381 package, static/pkg/bls12381: the same crate with `bls12-381`, so the BN254
# exports plus the `bls_*` ones. The worker fetches it only when a BLS12-381 key arrives.
# Built second, so the BN254 build above is the one the skew check and the budget describe.
( cd "$root" && wasm-pack build crates/web --target web --release \
    --out-dir pkg-bls12381 --out-name snarkrs_web -- \
    --features "$(join_features bls12-381 ${trace_features[@]+"${trace_features[@]}"})" )
bls_bg="$root/crates/web/pkg-bls12381/snarkrs_web_bg.wasm"
bls_before="$(wc -c < "$bls_bg")"
wasm-opt -O -o "$bls_bg.opt" "$bls_bg"
mv "$bls_bg.opt" "$bls_bg"
bls_after="$(wc -c < "$bls_bg")"
cp -R "$root/crates/web/pkg-bls12381" "$here/../static/pkg/bls12381"
rm -f "$here/../static/pkg/bls12381/package.json" "$here/../static/pkg/bls12381/.gitignore" \
  "$here/../static/pkg/bls12381/README.md"
printf '\nbls12-381 package\n'
printf 'after wasm-bindgen    %10d bytes\n' "$bls_before"
printf 'after wasm-opt -O     %10d bytes\n' "$bls_after"

# Content-address the module, because static/pkg has two files whose names never change and
# they are served immutable for a year. A returning visitor was pinned to whichever prover
# they downloaded first, and new page code then called into old glue: an iPhone reported
# "prove_h_only is not a function" against a deployment where that export plainly existed.
# Revalidating instead would fix the next visitor and not this one, since `immutable` means
# a reload does not even ask. A changed URL fixes both, and lets the long cache stay honest.
#
# Stamped into the bundle rather than fetched at runtime, so it costs no request and cannot
# itself be the stale thing. This file is generated, gitignored, and written by this script
# only: if it is missing, `vite build` fails loudly, which is the right answer to building
# the page without building the prover it loads.
hash="$(shasum -a 256 "$here/../static/pkg/snarkrs_web_bg.wasm" | cut -c1-12)"
bls_hash="$(shasum -a 256 "$here/../static/pkg/bls12381/snarkrs_web_bg.wasm" | cut -c1-12)"
cat > "$here/../src/lib/pkg-version.ts" <<TS
/// Generated by scripts/build-wasm.sh. Do not edit, do not commit.
///
/// The first twelve hex of the built wasm's sha256, appended to both static/pkg URLs so a
/// new prover is a new URL. See the note in that script for what went wrong without it.
export const PKG_VERSION = '$hash';
/// The same for static/pkg/bls12381.
export const PKG_BLS_VERSION = '$bls_hash';
TS
printf 'pkg version           %10s\n' "$hash"
printf 'bls12-381 pkg version %10s\n' "$bls_hash"
