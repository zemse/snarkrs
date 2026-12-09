#!/usr/bin/env bash
# BLS12-381 CPU proving, snarkrs against taceo-groth16, cold and warm, interleaved, on a
# Linux host that already holds the binaries and snarkjs-made artifacts. No builds, no AWS.
#
#   bls-x86-baseline.sh OUT.csv VARIANT...
#
# Env: ART (artifacts dir, default ~/bench/artifacts/bls12381), ROUNDS (default 5), WARM
# (proofs per warm process, default 4, the first dropped), SNARKRS (path), TACEO (one or
# more `label=path` words, default taceo=~/bench/bin/taceo-prove), SNARKJS (default
# snarkjs), CURVE_TACEO (bls12381 or bn254, taceo's own CURVE).
#
# Each round runs, per variant, every prover warm then cold in an order that rotates by
# round. Warm: one process proves WARM times after setup; snarkrs's `bench --mode warm`
# verifies each proof with our verifier and the first with snarkjs, taceo's last proof is
# checked with snarkjs. Cold: one process per proof, timed from outside (zkey parse
# included), every proof checked with snarkjs outside the timing. A proof that fails to
# verify aborts the run. Rows: variant,prover,mode,round,rep,ms.
set -euo pipefail
OUT="$1"; shift
ART="${ART:-$HOME/bench/artifacts/bls12381}"
ROUNDS="${ROUNDS:-5}"
WARM="${WARM:-4}"
SNARKRS="${SNARKRS:?SNARKRS must name the snarkrs binary}"
TACEO="${TACEO:-taceo=$HOME/bench/bin/taceo-prove}"
SNARKJS="${SNARKJS:-snarkjs}"
export CURVE="${CURVE_TACEO:-bls12381}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
[ -f "$OUT" ] || echo "variant,prover,mode,round,rep,ms" > "$OUT"

verify() { # vkey public proof what
  "$SNARKJS" groth16 verify "$1" "$2" "$3" 2>&1 | grep -q "OK!" || { echo "!! $4 does not verify" >&2; exit 1; }
}
now() { date +%s%N; }

run() { # variant prover mode round
  local v=$1 p=$2 mode=$3 r=$4 d="$ART/$1"
  local zkey="$d/circuit.zkey" wtns="$d/circuit.wtns" vkey="$d/vkey.json"
  local proof="$TMP/proof.json" pub="$TMP/public.json"
  if [ "$p" = snarkrs ]; then
    if [ "$mode" = warm ]; then
      "$SNARKRS" bench --artifacts "$ART" --variant "$v" --backend cpu --mode warm \
        --reps "$WARM" --snarkjs "$(command -v "$SNARKJS")" --csv "$TMP/w.csv" > "$TMP/w.log" 2>&1 \
        || { cat "$TMP/w.log" >&2; exit 1; }
      python3 - "$TMP/w.csv" "$v" "$r" >> "$OUT" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
assert rows and all(x["verified"] in ("yes", "true", "1") for x in rows), rows
for x in rows[1:]:
    print(f"{sys.argv[2]},snarkrs,warm,{sys.argv[3]},{x['rep']},{x['ms']}")
EOF
    else
      local t0; t0=$(now)
      "$SNARKRS" groth16 prove "$zkey" "$wtns" "$proof" "$pub" --backend cpu --self-verify false > /dev/null
      local t1; t1=$(now)
      verify "$vkey" "$pub" "$proof" "$v snarkrs cold"
      echo "$v,snarkrs,cold,$r,1,$(( (t1 - t0) / 1000 ))e-3" >> "$OUT"
    fi
    return
  fi
  local bin=${p#*=} label=${p%%=*}
  if [ "$mode" = warm ]; then
    "$bin" "$zkey" "$wtns" "$proof" "$pub" "$WARM" > "$TMP/t.log"
    verify "$vkey" "$pub" "$proof" "$v $label warm"
    awk -v v="$v" -v l="$label" -v r="$r" '/^rep / && $2 > 1 {print v "," l ",warm," r "," $2 "," $3}' "$TMP/t.log" >> "$OUT"
  else
    local t0; t0=$(now)
    "$bin" "$zkey" "$wtns" "$proof" "$pub" > /dev/null
    local t1; t1=$(now)
    verify "$vkey" "$pub" "$proof" "$v $label cold"
    echo "$v,$label,cold,$r,1,$(( (t1 - t0) / 1000 ))e-3" >> "$OUT"
  fi
}

for r in $(seq 1 "$ROUNDS"); do
  for v in "$@"; do
    jobs=()
    for p in snarkrs $TACEO; do jobs+=("$p warm" "$p cold"); done
    k=${#jobs[@]}
    for i in $(seq 0 $((k - 1))); do
      j=$(( (i + r) % k ))
      read -r p mode <<< "${jobs[$j]}"
      echo "$(date -u +%T) round $r $v $p $mode (load $(cut -d' ' -f1 /proc/loadavg))"
      run "$v" "$p" "$mode" "$r"
    done
  done
done
echo "rows -> $OUT"
python3 - "$OUT" <<'EOF'
import csv, statistics, sys
from collections import defaultdict
g = defaultdict(list)
for x in csv.DictReader(open(sys.argv[1])):
    g[(x["variant"], x["prover"], x["mode"])].append(float(x["ms"]))
for (v, p, m), t in sorted(g.items()):
    print(f"{v:14s} {p:14s} {m:5s} median {statistics.median(t):9.1f} ms  min {min(t):9.1f}  max {max(t):9.1f}  n {len(t)}")
EOF
