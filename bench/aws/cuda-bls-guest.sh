#!/usr/bin/env bash
# Runs ON the GPU box, from a directory holding bin/ (cross-built on the Mac: the cuda lib
# test harness `lib`, `bls12_381_gpu`, `bls_cuda_ab` and the CLI `snarkrs`) and
# artifacts-bls12381/ (and artifacts/ for the BN254 rows of the A/B): the BLS12-381 CUDA gate.
#
# The bls12_381 lib tests (the unit's kernels load, every readback fault retried to the CPU
# result, the two-call path), bls12_381_gpu (trace equal to bls-cpu on every artifact over
# plain and grouped plans and G2 shares 0/333/1000, the merged path while the split steers,
# proofs verify, threads agree, and the same for constant work on six witness patterns),
# then on every artifact the CLI's `groth16 prove --backend cuda --fallback false`, with and
# without `--constant-work`, verified by the CLI, and `trace --backend cuda` against
# `--backend cpu`. The proofs stay in out/cli/ for snarkjs to verify after retrieval.
# The tests also prove gnark keys (gnark_bls12_381_gpu: gnark's toy and circom keys converted
# to gnark's, rows path equal to bls-cpu, proofs through bin/gnark-verifier when shipped, kept
# in out-bls/gnark/ for a Go verify elsewhere) and run the ceremony on the device
# (bls12_381_cuda: the three seams against the CPU engine, prepare, convert, setup, zkey
# verify, contribute and beacon byte for byte; ptau/bls12381_local_18.ptau for setup).
# `--ab` adds the interleaved warm A/B (bls-cuda, bls-cpu, bn254-cuda); `--cw-ab` the same
# with bls-cuda-cw on the real witness and on zeros, ones, bits, one value and dense ones
# (bls-cuda and bls-cuda-cw only). `--key-ab=P` times the key scale at power P: `powersoftau
# beacon` (deterministic) on cpu and cuda in alternating order, outputs compared with cmp,
# `contribute` (the secret key scale) both ways, each output verified, `zkey beacon` of
# js_1x1_d8 and `zkey contribute` of the largest shipped key both ways, and the secret
# kernel's products a second over scalar families beside the variable one's. `--cer-ab=P` adds the
# CLI's ceremony A/B at power P, cpu against cuda in alternating order (new and contribute on
# the CPU, then prepare phase2, setup of the circuits that fit and zkey verify r1cs, outputs
# compared with cmp); `--auto-ab` the one-proof-per-process CLI times, cpu against cuda, that
# set BLS_CUDA_AUTO_MIN_POINTS, and what `--backend auto` picks (AUTO_SET="cpu cuda wgpu
# auto" adds wgpu).
#
# usage: cuda-bls-guest.sh [--ab] [--ab-only] [--cw-ab] [--no-tests] [--cer-ab=P]...
#                          [--key-ab=P]... [--auto-ab]
set -uo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)
export G16_BLS_ARTIFACTS=$HERE/artifacts-bls12381 G16_ARTIFACTS=$HERE/artifacts RUST_BACKTRACE=1
export G16_GNARK_HARNESS=$HERE/gnark
BIN=$HERE/bin
OUT=$HERE/out-bls
AB=0 CW=0 TESTS=1 AUTO=0 CER=() KEY=()
for a in "$@"; do
  case "$a" in
    --ab) AB=1 ;;
    --ab-only) AB=1 TESTS=0 ;;
    --cw-ab) CW=1 ;;
    --no-tests) TESTS=0 ;;
    --cer-ab=*) CER+=("${a#--cer-ab=}") ;;
    --key-ab=*) KEY+=("${a#--key-ab=}") ;;
    --auto-ab) AUTO=1 ;;
    *) echo "usage: cuda-bls-guest.sh [--ab] [--ab-only] [--cw-ab] [--no-tests] [--cer-ab=P]..." \
         "[--key-ab=P]... [--auto-ab]" >&2
       exit 2 ;;
  esac
done
mkdir -p "$OUT"
FAILED=()

# The Rust tests call `go version` and `go run . [-curve C] verify ...`; with the verifier
# shipped prebuilt, those go to it, never to a compiler or a module download.
if [[ -x "$BIN/gnark-verifier" ]]; then
  mkdir -p "$OUT/oracle"
  cat > "$OUT/oracle/go" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
if [[ $# == 1 && $1 == version ]]; then
  echo "gnark prebuilt verifier adapter"
elif [[ $# -ge 6 && $1 == run && $2 == . ]]; then
  shift 2
  "$G16_GNARK_VERIFIER" "$@"
  touch "$G16_GNARK_VERIFIED"
else
  echo "unsupported gnark harness invocation: $*" >&2
  exit 2
fi
SH
  chmod +x "$OUT/oracle/go"
  export PATH="$OUT/oracle:$PATH"
  export G16_GNARK_VERIFIER="$BIN/gnark-verifier" G16_GNARK_VERIFIED="$OUT/gnark-verified"
  rm -f "$G16_GNARK_VERIFIED"
fi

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
  step bls-gnark 40 env G16_REQUIRE_TESTS=1 G16_GNARK_OUT="$OUT/gnark" \
    G16_BLS_GNARK_CASES="${GNARK_CASES:-tiny_mul,js_1x1_d8,js_2x2_d16,js_8x8_d32}" \
    "$BIN/gnark_bls12_381_gpu" --test-threads=1 --nocapture
  if [[ -x "$BIN/gnark-verifier" ]]; then
    [[ -f "$G16_GNARK_VERIFIED" ]] || FAILED+=("gnark-oracle-not-run")
  fi
  step bls-ceremony 60 env G16_REQUIRE_TESTS=1 G16_CUDA_TIME=1 \
    G16_BLS_PTAU="$HERE/ptau/bls12381_local_18.ptau" G16_BLS_CER_POWER="${CER_POWER:-12}" \
    "$BIN/bls12_381_cuda" --test-threads=1 --nocapture
  grep -E "^prepare at|: setup cuda|blocks agree|bls-cuda ceremony" "$OUT/bls-ceremony.txt" \
    | sed 's/^/  /'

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
    "$BIN/snarkrs" groth16 prove "$d/circuit.zkey" "$d/circuit.wtns" "$OUT/cli/$c.cw.proof.json" \
      "$OUT/cli/$c.cw.public.json" --backend cuda --constant-work --fallback false \
      > "$OUT/cli/$c.cw.prove.txt" 2>&1
    pc=$?
    "$BIN/snarkrs" groth16 verify "$d/vkey.json" "$OUT/cli/$c.cw.public.json" \
      "$OUT/cli/$c.cw.proof.json" > "$OUT/cli/$c.cw.verify.txt" 2>&1
    vc=$?
    "$BIN/snarkrs" trace --zkey "$d/circuit.zkey" --witness "$d/circuit.wtns" --backend cuda \
      --out "$OUT/cli/$c.trace-cuda.txt" > /dev/null 2>&1
    "$BIN/snarkrs" trace --zkey "$d/circuit.zkey" --witness "$d/circuit.wtns" --backend cpu \
      --out "$OUT/cli/$c.trace-cpu.txt" > /dev/null 2>&1
    # The traces differ in the backend's name and nowhere else.
    tr=$(diff <(grep -v backend "$OUT/cli/$c.trace-cuda.txt") \
      <(grep -v backend "$OUT/cli/$c.trace-cpu.txt") > /dev/null && echo same || echo DIFFER)
    [[ -s "$OUT/cli/$c.trace-cuda.txt" ]] || tr=MISSING
    echo "  $c: prove rc=$p verify rc=$v constant-work prove rc=$pc verify rc=$vc trace $tr" \
      "$(tail -1 "$OUT/cli/$c.verify.txt")"
    (( p == 0 && v == 0 )) || FAILED+=("cli-$c")
    (( pc == 0 && vc == 0 )) || FAILED+=("cli-cw-$c")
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

if (( CW )); then
  for w in "" zeros ones bits value dense; do
    step "cw-ab${w:+-$w}" 60 env ROUNDS="${ROUNDS:-6}" REPS="${REPS:-3}" CW=1 CPU=0 BN=0 \
      WITNESS="$w" "$BIN/bls_cuda_ab" js_2x2_d16 js_8x8_d32 js_16x16_d32
    sed -n '/rounds/,$p' "$OUT/cw-ab${w:+-$w}.txt" | grep -vE "^\s*$" | sed 's/^/  /'
  done
fi

# Prints the seconds one command took, its output kept in $OUT/<tag>.txt, and returns its
# status: called as `t=$(timed tag cmd...) || FAILED+=(tag)`, since a subshell cannot append.
timed() {
  local tag=$1 t0 rc
  shift
  t0=$(date +%s.%N)
  "$@" > "$OUT/$tag.txt" 2>&1
  rc=$?
  awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.2f\n", b - a }'
  return $rc
}

for P in ${CER[@]+"${CER[@]}"}; do
  log "ceremony A/B at power $P"
  W=$OUT/cer$P
  rm -rf "$W"; mkdir -p "$W"
  t=$(timed "cer$P-new" "$BIN/snarkrs" powersoftau new bls12381 "$P" "$W/new.ptau") \
    || FAILED+=("cer$P-new")
  t=$(timed "cer$P-contribute" "$BIN/snarkrs" powersoftau contribute "$W/new.ptau" \
    "$W/c1.ptau" -e=hp11) || FAILED+=("cer$P-contribute")
  echo "  contribute (cpu): $t s"
  circuits=()
  for c in tiny_mul js_1x1_d8 js_2x2_d16 js_8x8_d32 js_16x16_d32; do
    d=$(sed -n "s/^$c,[0-9]*,\([0-9]*\)$/\1/p" "$G16_BLS_ARTIFACTS/manifest.csv")
    [[ -n "$d" && -f "$G16_BLS_ARTIFACTS/$c/circuit.r1cs" ]] && (( d <= P )) && circuits+=("$c")
  done
  for r in $(seq 1 "${CER_ROUNDS:-3}"); do
    order="cpu cuda"
    (( r % 2 == 0 )) && order="cuda cpu"
    for b in $order; do
      t=$(timed "cer$P-prepare-$b-$r" "$BIN/snarkrs" powersoftau prepare phase2 "$W/c1.ptau" \
        "$W/p-$b.ptau" --backend "$b") || FAILED+=("cer$P-prepare-$b-$r")
      echo "  round $r prepare $b: $t s"
      for c in "${circuits[@]}"; do
        t=$(timed "cer$P-setup-$c-$b-$r" "$BIN/snarkrs" groth16 setup \
          "$G16_BLS_ARTIFACTS/$c/circuit.r1cs" "$W/p-$b.ptau" "$W/$c-$b.zkey" --backend "$b") \
          || FAILED+=("cer$P-setup-$c-$b-$r")
        echo "  round $r setup $c $b: $t s"
      done
    done
    cmp "$W/p-cpu.ptau" "$W/p-cuda.ptau" && echo "  round $r: prepared ptau identical" \
      || FAILED+=("cer$P-prepare-differs")
    for c in "${circuits[@]}"; do
      cmp "$W/$c-cpu.zkey" "$W/$c-cuda.zkey" || FAILED+=("cer$P-setup-$c-differs")
    done
  done
  # convert re-derives section 12 of a prepared ptau.
  t=$(timed "cer$P-convert-cuda" "$BIN/snarkrs" powersoftau convert "$W/p-cpu.ptau" \
    "$W/conv-cuda.ptau" --backend cuda) || FAILED+=("cer$P-convert-cuda")
  t2=$(timed "cer$P-convert-cpu" "$BIN/snarkrs" powersoftau convert "$W/p-cpu.ptau" \
    "$W/conv-cpu.ptau" --backend cpu) || FAILED+=("cer$P-convert-cpu")
  echo "  convert cuda $t s, cpu $t2 s"
  cmp "$W/conv-cpu.ptau" "$W/conv-cuda.ptau" || FAILED+=("cer$P-convert-differs")
  # verify refuses a key with no contribution, so the cuda key gets one first.
  for c in "${circuits[@]}"; do
    t=$(timed "cer$P-zcontribute-$c" "$BIN/snarkrs" zkey contribute "$W/$c-cuda.zkey" \
      "$W/$c-z1.zkey" -e=hp11) || FAILED+=("cer$P-zcontribute-$c")
    for b in cpu cuda; do
      t=$(timed "cer$P-zverify-$c-$b" "$BIN/snarkrs" zkey verify r1cs \
        "$G16_BLS_ARTIFACTS/$c/circuit.r1cs" "$W/p-cpu.ptau" "$W/$c-z1.zkey" --backend "$b") \
        || FAILED+=("cer$P-zverify-$c-$b")
      echo "  zkey verify r1cs $c $b: $t s"
    done
  done
  rm -f "$W"/*.ptau
done

for P in ${KEY[@]+"${KEY[@]}"}; do
  log "key scale A/B at power $P"
  W=$OUT/key$P
  rm -rf "$W"; mkdir -p "$W"
  t=$(timed "key$P-new" "$BIN/snarkrs" powersoftau new bls12381 "$P" "$W/new.ptau") \
    || FAILED+=("key$P-new")
  hash=0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20
  for r in $(seq 1 "${KEY_ROUNDS:-3}"); do
    order="cpu cuda"
    (( r % 2 == 0 )) && order="cuda cpu"
    for b in $order; do
      t=$(timed "key$P-beacon-$b-$r" "$BIN/snarkrs" powersoftau beacon "$W/new.ptau" \
        "$W/b-$b.ptau" "$hash" 10 --backend "$b") || FAILED+=("key$P-beacon-$b-$r")
      echo "  round $r beacon $b: $t s"
    done
    cmp "$W/b-cpu.ptau" "$W/b-cuda.ptau" && echo "  round $r: beacon ptau identical" \
      || FAILED+=("key$P-beacon-differs")
  done
  # contribute's key is secret: the constant-time ladders, the CPU's against the device's
  # (bls_sec_mul_*). The entropy is the OS's as well, so the two files differ and each is
  # verified instead.
  for r in $(seq 1 "${KEY_ROUNDS:-3}"); do
    order="cpu cuda"
    (( r % 2 == 0 )) && order="cuda cpu"
    for b in $order; do
      t=$(timed "key$P-contribute-$b-$r" env G16_CUDA_TIME=1 "$BIN/snarkrs" powersoftau \
        contribute "$W/new.ptau" "$W/c-$b.ptau" -e=hp11 --backend "$b") \
        || FAILED+=("key$P-contribute-$b-$r")
      echo "  round $r contribute $b: $t s"
    done
  done
  grep -h "bls-cuda ceremony" "$OUT/key$P-contribute-cuda-1.txt" | sed 's/^/  /'
  for b in cpu cuda; do
    t=$(timed "key$P-verify-$b" "$BIN/snarkrs" powersoftau verify "$W/c-$b.ptau" \
      --backend cuda) || FAILED+=("key$P-verify-$b")
    echo "  verify of the $b contribution: $t s"
  done
  z=$G16_BLS_ARTIFACTS/js_1x1_d8/circuit.zkey
  if [[ -f "$z" ]]; then
    for b in cpu cuda; do
      t=$(timed "key$P-zbeacon-$b" "$BIN/snarkrs" zkey beacon "$z" "$W/z-$b.zkey" "$hash" 10 \
        --backend "$b") || FAILED+=("key$P-zbeacon-$b")
      echo "  zkey beacon js_1x1_d8 $b: $t s"
    done
    cmp "$W/z-cpu.zkey" "$W/z-cuda.zkey" || FAILED+=("key$P-zbeacon-differs")
  fi
  # The largest shipped key, contributed to on each and verified against its circuit.
  for c in js_16x16_d32 js_8x8_d32 js_1x1_d8; do
    [[ -f "$G16_BLS_ARTIFACTS/$c/circuit.zkey" ]] && break
  done
  z=$G16_BLS_ARTIFACTS/$c/circuit.zkey
  if [[ -f "$z" ]]; then
    for r in $(seq 1 "${KEY_ROUNDS:-3}"); do
      order="cpu cuda"
      (( r % 2 == 0 )) && order="cuda cpu"
      for b in $order; do
        t=$(timed "key$P-zcontribute-$b-$r" env G16_CUDA_TIME=1 G16_CUDA_CER_MSM_MIN=0 \
          "$BIN/snarkrs" zkey contribute "$z" "$W/zc-$b.zkey" -e=hp11 --backend "$b") \
          || FAILED+=("key$P-zcontribute-$b-$r")
        echo "  round $r zkey contribute $c $b: $t s"
      done
    done
    # The shipped keys are setups against the 2^18 ptau.
    ptau=$HERE/ptau/bls12381_local_18.ptau
    if [[ -f "$ptau" ]]; then
      for b in cpu cuda; do
        t=$(timed "key$P-zverify-$b" "$BIN/snarkrs" zkey verify r1cs \
          "$G16_BLS_ARTIFACTS/$c/circuit.r1cs" "$ptau" "$W/zc-$b.zkey" --backend cuda) \
          || FAILED+=("key$P-zverify-$b")
        echo "  zkey verify r1cs of the $b contribution: $t s"
      done
    fi
  fi
  step "key$P-secret-throughput" 30 env G16_REQUIRE_TESTS=1 G16_BLS_CER_BENCH_LOG="$P" \
    "$BIN/lib" --ignored --test-threads=1 --nocapture \
    bls12_381::ceremony::secret::tests::secret_throughput
  grep -E "^g[12] n" "$OUT/key$P-secret-throughput.txt" | sed 's/^/  /'
  # Small powers stay for snarkjs to beacon the same file after retrieval.
  (( P <= 12 )) || rm -f "$W"/*.ptau
done

if (( AUTO )); then
  log "auto A/B: one proof per process"
  mkdir -p "$OUT/auto"
  for r in $(seq 1 "${AUTO_ROUNDS:-5}"); do
    for c in tiny_mul js_1x1_d8 js_2x2_d16 js_8x8_d32 js_16x16_d32; do
      d=$G16_BLS_ARTIFACTS/$c
      [[ -f "$d/circuit.zkey" ]] || continue
      order=${AUTO_SET:-cpu cuda auto}
      (( r % 2 == 0 )) && order=$(echo "$order" | tr ' ' '\n' | tac | tr '\n' ' ')
      line="  round $r $c:"
      for b in $order; do
        t=$(timed "auto-$c-$b-$r" "$BIN/snarkrs" groth16 prove "$d/circuit.zkey" \
          "$d/circuit.wtns" "$OUT/auto/$c.$b.proof.json" "$OUT/auto/$c.$b.public.json" \
          --backend "$b" --fallback false -v) || FAILED+=("auto-$c-$b-$r")
        line+=" $b $t"
      done
      echo "$line $(grep -o 'backend auto: [a-z]*' "$OUT/auto-$c-auto-$r.txt" | tail -1)"
    done
  done
fi

log "result"
if (( ${#FAILED[@]} )); then echo "BLS GATE FAILED: ${FAILED[*]}"; exit 1; fi
echo "BLS GATE PASSED"
