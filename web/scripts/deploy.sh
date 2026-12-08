#!/usr/bin/env bash
# Deploys the page to Vercel from this machine, wasm and all.
#
# Why from this machine and not from a git push: static/pkg is gitignored, and building it
# needs the Rust toolchain, wasm-pack and binaryen, none of which are in Vercel's build
# image. A git-linked deploy would therefore clone a checkout with no prover in it, build
# cleanly, and serve a page that 404s on snarkrs_web_bg.wasm at init(). The CLI uploads the
# working tree instead, and .vercelignore is what keeps static/pkg in that upload.
#
# The wasm is rebuilt every time rather than reused, because the failure this guards against
# is a stale prover shipped next to fresh page code, which looks exactly like a working
# deploy. cargo caches, so an unchanged workspace costs seconds.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/.."

require_clean_repository() {
  local status
  status="$(git status --porcelain=v1 --untracked-files=all --ignore-submodules=none)" || {
    echo "cannot check repository status; refusing to deploy" >&2
    exit 1
  }
  [ -z "$status" ] || {
    echo "repository is dirty; commit or remove changes before deploying" >&2
    printf '%s\n' "$status" >&2
    exit 1
  }
}

require_clean_repository

command -v vercel >/dev/null || { echo "vercel CLI is not installed (npm i -g vercel)" >&2; exit 1; }
vercel whoami >/dev/null 2>&1 || { echo "not logged in: run 'vercel login'" >&2; exit 1; }

./scripts/build-wasm.sh

# Belt and braces on top of build-wasm.sh's own checks: the upload is only as good as what
# is on disk at this moment.
[ -f static/pkg/snarkrs_web_bg.wasm ] || { echo "static/pkg/snarkrs_web_bg.wasm is missing" >&2; exit 1; }
# A debug-trace build (G16_WASM_DEBUG_TRACE=1) exports a trace that reveals the witness, so
# it never ships. The glue names every export, which makes it the cheap place to look.
if grep -qs -e prove_trace static/pkg/snarkrs_web.js static/pkg/bls12381/snarkrs_web.js; then
  echo "static/pkg carries the debug-trace exports; rebuild without G16_WASM_DEBUG_TRACE" >&2
  exit 1
fi

# --prod so the deployment takes the project's domain. A bare `vercel` makes a preview URL
# with a random slug, which is not the thing anyone means by "deploy the site".
require_clean_repository
exec vercel deploy --prod "$@"
