#!/usr/bin/env bash
# Publishes the npm tarballs in DIR, skipping any version npm already has, so a failed run can
# simply run again. The @snarkrs/<platform> addons go before @snarkrs/native, which names them
# as optional dependencies, so npm never serves a wrapper whose addon is missing.
#
#   npm/scripts/publish.sh DIR
#
# In CI the npm login is trusted publishing (GitHub's OIDC token, npm 11.5.1 or later); from a
# laptop it is `npm login`.
set -euo pipefail
# Absolute: npm reads a relative "dir/name.tgz" as a GitHub owner/repo, not a file.
dir=$(cd "$1" && pwd)
shopt -s nullglob
ordered=("$dir"/snarkrs-darwin-*.tgz "$dir"/snarkrs-linux-*.tgz "$dir"/snarkrs-win32-*.tgz
         "$dir"/snarkrs-native-*.tgz "$dir"/snarkrs-web-*.tgz)
[ ${#ordered[@]} -gt 0 ] || { echo "no tarballs in $dir" >&2; exit 1; }
for t in "${ordered[@]}"; do
  read -r name version < <(tar -xOzf "$t" package/package.json |
    node -e 'const m = JSON.parse(require("fs").readFileSync(0)); console.log(m.name, m.version)')
  if [ "$(npm view "$name@$version" version 2>/dev/null)" = "$version" ]; then
    echo "$name $version is already on npm"
    continue
  fi
  npm publish --access public "$t"
done
