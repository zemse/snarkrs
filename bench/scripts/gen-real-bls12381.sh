#!/usr/bin/env bash
# BLS12-381 twins of the real BN254 circuits in bench/artifacts: the same circom sources
# compiled with `-p bls12381`, at the optimisation level that reproduces each BN254 build's
# constraint count. These are BENCHMARK keys, never production: both ptaus are local and
# single-party, and anon-aadhaar's Poseidon keeps circomlib's BN254 constants, which is a
# different (unanalysed) hash on this field, as are tornado's MiMCSponge and Pedersen.
#
# railgun's EdDSA checks a signature on BabyJubJub. Over BLS12-381's scalar field the same
# formulas are still a complete twisted Edwards group (a = 168700 is a square there and
# d = 168696 is not), but circomlib's hardcoded Base8 is not on it and the group order is
# unknown, so there is no key to sign with. The twin compiles railgun circuits-v2's
# JoinSplit against a copy of circomlib with BabyJubJub's constants swapped for Jubjub's
# (railgun_circomlib): a = -1, d = -10240/10241, Base8 = 8 times the jubjub crate's
# generator, and the subgroup order bound in eddsaposeidon.circom. Montgomery A and B follow
# from a and d. The constraint counts are the BN254 builds', 20,135 and 141,276, with
# circom's default --O1 as on BN254. Poseidon keeps circomlib's BN254 constants, as
# anon-aadhaar's does, and Num2Bits_strict keeps BN254's 254-bit bound, so railgun.js
# picks the signing nonce until the challenge hash passes it. The signature, Merkle root,
# nullifiers and commitments are recomputed for this field by railgun.js.
#
# tornado compiles from a circom 2 port of tornado-core's two files against circomlib 2.0.5
# (bench/circuits/programs/tornado), where gen-tornado.sh needs circom 0.5. On BN254 the port
# gives the same 28,275 constraints and 28,300 wires and accepts the BN254 input.json. Its
# root and nullifier hash are recomputed for this field by tornado.js.
#
# anon-aadhaar is 1,152,888 constraints here, against the BN254 key's 1,115,080. The vendored
# anon-aadhaar and zk-email-verify (@zk-email/circuits 6.3.3) give 1,152,888 on BN254 as well,
# so the gap is the sources, not the field: the BN254 build resolved @zk-email/circuits
# through a node_modules that is gone.
#
# Setup, contribution and beacon run on snarkrs; the witness, r1cs info, verification key
# and a reference proof on snarkjs 0.7.6. Every key then proves on snarkrs' cpu and metal
# backends, each proof verifies on both provers, and `zkey verify` checks the key against
# the circuit and ptau.
#
# usage: bench/scripts/gen-real-bls12381.sh
#   OUT, PTAU_DIR   where artifacts and ptaus go (default bench/artifacts-bls12381,
#                   bench/ptau)
#   CIRCUITS        default "sha256 keccak256 rsa2048 tornado anon-aadhaar railgun-01x01
#                   railgun-13x01"
#   VENDOR          default bench/vendor; csp-fetch.sh and gen-tornado.sh clone it, and
#                   railgun-circuits is github.com/Railgun-Privacy/circuits-v2 at 0aa2d13
#   CIRCOMLIB       circomlib 2.0.5, as bench/package.json pins (default the copy under
#                   csp-benchmarks)
#   BN              the BN254 artifacts, for input.json (default bench/artifacts)
#   SNARKRS         default target/release/snarkrs, built with --features metal
#   BACKEND         snarkrs' backend for setup, contribution and beacon (default metal)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$HERE/artifacts-bls12381}"
PTAU_DIR="${PTAU_DIR:-$HERE/ptau}"
VENDOR="${VENDOR:-$HERE/vendor}"
CIRCOMLIB="${CIRCOMLIB:-$VENDOR/csp-benchmarks/circom/circomlib}"
BN="${BN:-$HERE/artifacts}"
SNARKRS="${SNARKRS:-$HERE/../target/release/snarkrs}"
BACKEND="${BACKEND:-metal}"
NPX_MODULES="${NPX_MODULES:-$HOME/.npm/_npx/ee57ba8622dd4899/node_modules}"
SNARKJS="${SNARKJS:-$NPX_MODULES/.bin/snarkjs}"
CIRCUITS="${CIRCUITS:-sha256 keccak256 rsa2048 tornado anon-aadhaar railgun-01x01 railgun-13x01}"
export SNARKJS
# snarkjs holds a 2^21 key's sections in the JS heap
export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=32768}"

# gen-artifacts-bls12381.sh's snarkjs-made ptau serves every domain up to its power. Past it,
# one made here by snarkrs: anon-aadhaar's 1,115,089 constraints, public inputs and outputs
# are a 2^21 domain, and a power p ptau serves a 2^p domain (its tauG1 has 2^(p+1) - 1
# points), so 21 is enough.
SMALL_POW=18
SMALL_PTAU="$PTAU_DIR/bls12381_local_${SMALL_POW}.ptau"
BIG_POW="${BIG_POW:-21}"
BIG_PTAU="$PTAU_DIR/bls12381_local_${BIG_POW}.ptau"

case "$("$SNARKJS" --version 2>&1 || true)" in
  snarkjs@0.7.6*) ;;
  *) echo "$SNARKJS is not snarkjs 0.7.6" >&2; exit 1 ;;
esac
[ -x "$SNARKRS" ] || { echo "no snarkrs at $SNARKRS: cargo build --release -p snarkrs --features metal" >&2; exit 1; }
[ -f "$CIRCOMLIB/circuits/sha256/sha256.circom" ] || { echo "CIRCOMLIB=$CIRCOMLIB is not circomlib" >&2; exit 1; }
[ -f "$SMALL_PTAU" ] || { echo "no $SMALL_PTAU: gen-artifacts-bls12381.sh makes it" >&2; exit 1; }
mkdir -p "$OUT" "$PTAU_DIR"

log() { printf '\n=== %s %s ===\n' "$(date +%T)" "$*"; }
timed() { local t0=$SECONDS; "$@"; echo "$(date +%T) $(basename "$1") ${*:2:2}: $((SECONDS - t0)) s" >> "$OUT/timings.txt"; }

big_ptau() {
  [ -f "$BIG_PTAU" ] && return
  log "generating local BLS12-381 powers of tau 2^$BIG_POW with snarkrs (NOT a real ceremony)"
  local g0="$PTAU_DIR/bls_snarkrs_g0.ptau" g1="$PTAU_DIR/bls_snarkrs_g1.ptau" g2="$PTAU_DIR/bls_snarkrs_g2.ptau"
  timed "$SNARKRS" powersoftau new bls12381 "$BIG_POW" "$g0"
  timed "$SNARKRS" powersoftau contribute "$g0" "$g1" --name="bench" \
      -e="bls12381-benchmark-entropy-not-secure" --backend "$BACKEND"
  timed "$SNARKRS" powersoftau beacon "$g1" "$g2" \
      0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f 10 --name="bench beacon"
  timed "$SNARKRS" powersoftau prepare phase2 "$g2" "$BIG_PTAU.part" --backend "$BACKEND"
  mv "$BIG_PTAU.part" "$BIG_PTAU"
  rm -f "$g0" "$g1" "$g2"
}

# The include tree the BN254 builds resolved through bench/node_modules: circomlib and
# @zk-email/circuits as packages, and keccak256-circom, whose files include
# ../node_modules/circomlib, beside them.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/node_modules/@zk-email" "$WORK/keccak256-circom"
ln -s "$CIRCOMLIB" "$WORK/node_modules/circomlib"
ln -s "$VENDOR/zk-email-verify/packages/circuits" "$WORK/node_modules/@zk-email/circuits"
cp -R "$VENDOR/keccak256-circom/circuits" "$WORK/keccak256-circom/"
ln -s "$WORK/node_modules" "$WORK/keccak256-circom/node_modules"

# compile <name> <source> <circom flags...>: circuit.r1cs and circuit_js/circuit.wasm in $OUT/<name>
compile() {
  local NAME=$1 SRC=$2; shift 2
  local d="$OUT/$NAME" base
  base="$(basename "$SRC" .circom)"
  mkdir -p "$d"
  log "$NAME compile"
  timed circom "$SRC" -p bls12381 --r1cs --wasm -o "$d" "$@" > "$d/compile.log" 2>&1 ||
    { cat "$d/compile.log" >&2; exit 1; }
  if [ "$base" != circuit ]; then
    mv "$d/$base.r1cs" "$d/circuit.r1cs"
    rm -rf "$d/circuit_js"
    mv "$d/${base}_js" "$d/circuit_js"
    mv "$d/circuit_js/$base.wasm" "$d/circuit_js/circuit.wasm"
  fi
}

tornado_input() {
  local d="$OUT/tornado" h="$WORK/tornado-hashes"
  mkdir -p "$h"
  sed '/^component main/d' "$HERE/circuits/programs/tornado/withdraw.circom" > "$h/withdraw_lib.circom"
  cp "$HERE/circuits/inputs/tornado-hashes.circom" "$h/"
  circom "$h/tornado-hashes.circom" -p bls12381 --wasm --O2 -o "$h" -l "$h" \
    -l "$HERE/circuits/programs/tornado" -l "$CIRCOMLIB/circuits" > "$h/compile.log" 2>&1 ||
    { cat "$h/compile.log" >&2; exit 1; }
  node "$HERE/circuits/inputs/tornado.js" "$h/tornado-hashes_js" "$BN/tornado/input.json" "$d/input.json"
}

# railgun's sources, including ../../node_modules/circomlib, against the Jubjub circomlib
railgun_circomlib() {
  local r="$WORK/railgun" c="$WORK/railgun/node_modules/circomlib/circuits" f
  [ -d "$r" ] && return
  [ -f "$VENDOR/railgun-circuits/src/library/joinsplit.circom" ] || {
    echo "no $VENDOR/railgun-circuits: git clone https://github.com/Railgun-Privacy/circuits-v2" >&2; exit 1; }
  mkdir -p "$r/node_modules/circomlib"
  cp -R "$VENDOR/railgun-circuits/src" "$r/"
  cp -R "$CIRCOMLIB/circuits" "$r/node_modules/circomlib/"
  # BabyJubJub's a, d, Base8 and subgroup order minus one, then Jubjub's
  sed -i.bak -e 's/var a = 168700;/var a = -1;/' \
    -e 's/var d = 168696;/var d = 19257038036680949359750312669786877991949435402254120286184196891950884077233;/' \
    -e 's/5299619240641551281634865583518297030282874472190772894086521144482721001553/28336281903124990867587793011069573392383982287722241916350956173377953689573/' \
    -e 's/16950150798460657717958625567821834550301663161624707787222815936182638968203/39385640392217313770878525135509063452020585410343666726093009378539878503883/' \
    -e 's/2736030358979909402780800718157159386076813972158567259200215660948447373040/6554484396890773809930967563523245729705921265872317281365359162392183254198/' \
    "$c/babyjub.circom" "$c/montgomery.circom" "$c/escalarmulany.circom" "$c/eddsaposeidon.circom"
  rm -f "$c"/*.bak
  # the verifier's whole include tree must be patched, or a BabyJubJub constant is left in it
  for f in babyjub montgomery escalarmulany escalarmulfix eddsaposeidon; do
    if grep -qE '168700|168696|5299619240641551281634865583518297030282874472190772894086521144482721001553|2736030358979909402780800718157159386076813972158567259200215660948447373040' "$c/$f.circom"; then
      echo "railgun: $f.circom still has a BabyJubJub constant" >&2; exit 1
    fi
  done
}

railgun_input() {
  local NAME=$1 h="$WORK/railgun-hashes"
  if [ ! -d "$h/railgun-hashes_js" ]; then
    mkdir -p "$h"
    circom "$HERE/circuits/inputs/railgun-hashes.circom" -p bls12381 --wasm -o "$h" \
      -l "$CIRCOMLIB/circuits" > "$h/compile.log" 2>&1 || { cat "$h/compile.log" >&2; exit 1; }
  fi
  node "$HERE/circuits/inputs/railgun.js" "$h/railgun-hashes_js" "$BN/$NAME/input.json" \
    "$OUT/$NAME/input.json"
}

# keys <name>: setup, witness, proofs and every cross-check for $OUT/<name>
keys() {
  local NAME=$1 d="$OUT/$1"
  "$SNARKJS" r1cs info "$d/circuit.r1cs" | tee "$d/r1cs-info.txt"
  grep -q 'Curve: bls12-381' "$d/r1cs-info.txt" || { echo "$NAME: r1cs is not on bls12-381" >&2; exit 1; }
  local NC NPUB NOUT POW P
  NC=$(awk '/# of Constraints/{print $NF}' "$d/r1cs-info.txt")
  NPUB=$(awk '/# of Public Inputs/{print $NF}' "$d/r1cs-info.txt")
  NOUT=$(awk '/# of Outputs/{print $NF}' "$d/r1cs-info.txt")
  # snarkjs' domain: the constraints, public inputs and outputs plus one
  POW=0; while [ $((1 << POW)) -lt $((NC + NPUB + NOUT + 1)) ]; do POW=$((POW + 1)); done
  [ "$POW" -le "$BIG_POW" ] || { echo "$NAME: domain 2^$POW is past the ptau's 2^$BIG_POW" >&2; exit 1; }
  if [ "$POW" -le "$SMALL_POW" ]; then P="$SMALL_PTAU"; else big_ptau; P="$BIG_PTAU"; fi

  log "$NAME witness"
  timed "$SNARKJS" wtns calculate "$d/circuit_js/circuit.wasm" "$d/input.json" "$d/circuit.wtns"
  "$HERE/scripts/check-witness.sh" "$NAME" "$d/circuit.r1cs" "$d/circuit.wtns"
  "$SNARKRS" wtns check "$d/circuit.r1cs" "$d/circuit.wtns"

  log "$NAME zkey (domain 2^$POW, $(basename "$P"))"
  timed "$SNARKRS" groth16 setup "$d/circuit.r1cs" "$P" "$d/circuit_0.zkey" --backend "$BACKEND"
  timed "$SNARKRS" zkey contribute "$d/circuit_0.zkey" "$d/circuit_1.zkey" --name="bench" \
      -e="bls12381-$NAME-benchmark-entropy-not-secure" --backend "$BACKEND"
  timed "$SNARKRS" zkey beacon "$d/circuit_1.zkey" "$d/circuit.zkey" \
      0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f 10 --name="bench beacon" \
      --backend "$BACKEND"
  rm -f "$d/circuit_0.zkey" "$d/circuit_1.zkey"
  "$SNARKJS" zkey export verificationkey "$d/circuit.zkey" "$d/vkey.json"
  timed "$SNARKRS" zkey verify r1cs "$d/circuit.r1cs" "$P" "$d/circuit.zkey" --backend "$BACKEND"

  # snarkjs' proof is the reference: snarkrs must accept it, and snarkjs every snarkrs proof
  log "$NAME proofs"
  timed "$SNARKJS" groth16 prove "$d/circuit.zkey" "$d/circuit.wtns" "$d/proof.json" "$d/public.json"
  "$SNARKJS" groth16 verify "$d/vkey.json" "$d/public.json" "$d/proof.json"
  "$SNARKRS" groth16 verify "$d/vkey.json" "$d/public.json" "$d/proof.json"
  local be
  for be in cpu metal; do
    timed "$SNARKRS" groth16 prove "$d/circuit.zkey" "$d/circuit.wtns" "$WORK/proof_$be.json" \
        "$WORK/public_$be.json" --backend "$be" --self-verify false --fallback false
    cmp -s <(tr -d ' \n' < "$WORK/public_$be.json") <(tr -d ' \n' < "$d/public.json") ||
      { echo "$NAME: snarkrs $be public signals differ from snarkjs'" >&2; exit 1; }
    "$SNARKRS" groth16 verify "$d/vkey.json" "$d/public.json" "$WORK/proof_$be.json"
    "$SNARKJS" groth16 verify "$d/vkey.json" "$d/public.json" "$WORK/proof_$be.json"
  done

  grep -v "^$NAME," "$OUT/manifest.csv" > "$OUT/manifest.csv.tmp" || true
  echo "$NAME,$NC,$POW" >> "$OUT/manifest.csv.tmp"
  mv "$OUT/manifest.csv.tmp" "$OUT/manifest.csv"
  log "$NAME done: $NC constraints, zkey $(ls -lh "$d/circuit.zkey" | awk '{print $5}')"
}

touch "$OUT/manifest.csv"
for NAME in $CIRCUITS; do
  # flags as each BN254 build: --O2 reproduces sha256's and tornado's counts, circom's
  # default --O1 keccak256's, rsa2048's, anon-aadhaar's (whose build.sh passes no level) and
  # railgun's (whose compile_circuits passes none)
  case "$NAME" in
    sha256)
      compile sha256 "$HERE/circuits/programs/sha256.circom" --O2 -l "$CIRCOMLIB/circuits"
      cp "$BN/sha256/input.json" "$OUT/sha256/input.json" ;;
    keccak256)
      compile keccak256 "$HERE/circuits/programs/keccak256.circom" -l "$WORK"
      cp "$BN/keccak256/input.json" "$OUT/keccak256/input.json" ;;
    rsa2048)
      compile rsa2048 "$HERE/circuits/programs/rsa2048.circom" -l "$WORK/node_modules" \
        -l "$VENDOR/zk-email-verify/packages/circuits/lib"
      cp "$BN/rsa2048/input.json" "$OUT/rsa2048/input.json" ;;
    tornado)
      compile tornado "$HERE/circuits/programs/tornado/withdraw.circom" --O2 \
        -l "$HERE/circuits/programs/tornado" -l "$CIRCOMLIB/circuits"
      tornado_input ;;
    anon-aadhaar)
      compile anon-aadhaar "$VENDOR/anon-aadhaar/packages/circuits/src/aadhaar-verifier.circom" \
        -l "$WORK/node_modules"
      cp "$BN/anon-aadhaar/input.json" "$OUT/anon-aadhaar/input.json" ;;
    railgun-01x01|railgun-13x01)
      railgun_circomlib
      compile "$NAME" "$WORK/railgun/src/generated/${NAME#railgun-}.circom"
      railgun_input "$NAME" ;;
    *) echo "unknown circuit $NAME" >&2; exit 1 ;;
  esac
  keys "$NAME"
done

log "manifest"; cat "$OUT/manifest.csv"
