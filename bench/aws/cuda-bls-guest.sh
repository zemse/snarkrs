#!/usr/bin/env bash
# Runs ON the GPU box, from a directory holding bin/ (cross-built on the Mac: the cuda lib
# test harness `lib`, `bls12_381_gpu`, `bls_cuda_ab` and the CLI `snarkrs`) and
# artifacts-bls12381/ (and artifacts/ for the BN254 rows of the A/B): the BLS12-381 CUDA gate.
#
# The bls12_381 lib tests (the unit's kernels load, every readback fault retried to the CPU
# result, the two-call path), bls12_381_gpu (trace equal to bls-cpu on every artifact over
# plain and grouped plans and G2 shares 0/333/1000, the merged path while the split steers,
# proofs verify, threads agree), then on every artifact the CLI's `groth16 prove --backend
# cuda --fallback false`, verified by the CLI, and `trace --backend cuda` against
# `--backend cpu`. The proofs stay in out/cli/ for snarkjs to verify after retrieval.
# `--ab` adds the interleaved warm A/B (bls-cuda, bls-cpu, bn254-cuda).
#
# usage: cuda-bls-guest.sh [--ab] [--ab-only]
set -uo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)
export G16_BLS_ARTIFACTS=$HERE/artifacts-bls12381 G16_ARTIFACTS=$HERE/artifacts RUST_BACKTRACE=1
BIN=$HERE/bin
OUT=$HERE/out-bls
AB=0 TESTS=1
for a in "$@"; do
  case "$a" in
    --ab) AB=1 ;;
    --ab-only) AB=1 TESTS=0 ;;
    *) echo "usage: cuda-bls-guest.sh [--ab] [--ab-only]" >&2; exit 2 ;;
  esac
done
mkdir -p "$OUT"
FAILED=()

log() { echo; echo "=== $* ($(date -u +%H:%M:%SZ))"; }

step() {
  local name=$1 min=$2 rc t0=$SECONDS
  shift 2
  log "$name"
  timeout "${min}m" "$@" > "$OUT/$name.txt" 2>&1
  rc=$?
  grep -E "^test |^test result|panicked|SKIPPED|PTX|compile|: bls-cuda|share" "$OUT/$name.txt" \
    | grep -vE " \.\.\. (ok|ignored.*)$"
  echo "  $name: rc=$rc in $((SECONDS - t0)) s"
  (( rc == 0 )) || FAILED+=("$name")
}

log "device"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader

if (( TESTS )); then
  step bls-lib 30 env G16_REQUIRE_TESTS=1 G16_CUDA_TIME=1 G16_CUDA_PREPARE=1 "$BIN/lib" \
    --test-threads=1 --nocapture bls12_381::
  step bls-gpu 30 env G16_REQUIRE_TESTS=1 "$BIN/bls12_381_gpu" --test-threads=1 --nocapture

  log "cli"
  mkdir -p "$OUT/cli"
  for d in "$G16_BLS_ARTIFACTS"/*/; do
    c=$(basename "$d")
    [[ -f "$d/circuit.zkey" ]] || continue
    "$BIN/snarkrs" groth16 prove "$d/circuit.zkey" "$d/circuit.wtns" "$OUT/cli/$c.proof.json" \
      "$OUT/cli/$c.public.json" --backend cuda --fallback false > "$OUT/cli/$c.prove.txt" 2>&1
    p=$?
    "$BIN/snarkrs" groth16 verify "$d/vkey.json" "$OUT/cli/$c.public.json" \
      "$OUT/cli/$c.proof.json" > "$OUT/cli/$c.verify.txt" 2>&1
    v=$?
    "$BIN/snarkrs" trace --zkey "$d/circuit.zkey" --witness "$d/circuit.wtns" --backend cuda \
      --out "$OUT/cli/$c.trace-cuda.txt" > /dev/null 2>&1
    "$BIN/snarkrs" trace --zkey "$d/circuit.zkey" --witness "$d/circuit.wtns" --backend cpu \
      --out "$OUT/cli/$c.trace-cpu.txt" > /dev/null 2>&1
    # The traces differ in the backend's name and nowhere else.
    tr=$(diff <(grep -v backend "$OUT/cli/$c.trace-cuda.txt") \
      <(grep -v backend "$OUT/cli/$c.trace-cpu.txt") > /dev/null && echo same || echo DIFFER)
    [[ -s "$OUT/cli/$c.trace-cuda.txt" ]] || tr=MISSING
    echo "  $c: prove rc=$p verify rc=$v trace $tr $(tail -1 "$OUT/cli/$c.verify.txt")"
    (( p == 0 && v == 0 )) || FAILED+=("cli-$c")
    [[ $tr == same ]] || FAILED+=("trace-$c")
  done

  # No device for the backend: an explicit cuda proof is refused, and with the fallback on
  # a device fault would go to the CPU; here a bad ordinal stands in for both.
  log "cli refusal"
  d=$G16_BLS_ARTIFACTS/tiny_mul
  G16_CUDA_DEVICE=7 "$BIN/snarkrs" groth16 prove "$d/circuit.zkey" "$d/circuit.wtns" \
    "$OUT/refused.proof.json" "$OUT/refused.public.json" --backend cuda > "$OUT/refused.txt" 2>&1
  p=$?
  echo "  refused: rc=$p $(grep -m1 -o 'backend .cuda. is unavailable.*' "$OUT/refused.txt" | cut -c1-90)"
  (( p != 0 )) || FAILED+=("cli-refused")
fi

if (( AB )); then
  step ab 60 env ROUNDS="${ROUNDS:-6}" REPS="${REPS:-3}" "$BIN/bls_cuda_ab" \
    js_2x2_d16 js_8x8_d32 js_16x16_d32
  sed -n '/rounds/,$p' "$OUT/ab.txt" | grep -vE "^\s*$" | sed 's/^/  /'
fi

log "result"
if (( ${#FAILED[@]} )); then echo "BLS GATE FAILED: ${FAILED[*]}"; exit 1; fi
echo "BLS GATE PASSED"
