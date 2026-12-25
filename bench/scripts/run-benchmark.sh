#!/usr/bin/env bash
# One command that benchmarks this machine, whatever this machine is.
#
#   bench/scripts/run-benchmark.sh [--reps N] [--circuits "a b c"] [--no-download]
#                                  [--snarkjs-reps N] [--skip-external]
#                                  [--out FILE] [--raw-dir DIR] [--note TEXT]
#                                  [--no-build] [--commit SHA]
#                                  [--max-foreign PCT] [--allow-loaded] [--guard-only]
#                                  [--strict-t4 --expected-host HOST]
#                                  [--curve bn254|bls12381|both]
#
# It works out what backends the box can actually run, builds only those, fetches any
# missing proving keys from S3, benchmarks every circuit it has a complete artifact set
# for against rapidsnark and snarkjs as well as our own backends, and writes one markdown
# file named after the machine. Anything the box does not have is left blank in the table
# rather than reported as a zero or an error, because a missing measurement and a
# measurement of zero are not the same claim. Raw CSVs remain beside the report in a fresh
# .raw.* directory, or in --raw-dir DIR (which must not exist), even if the run fails.
#
# --curve picks the artifact set: bn254 (the default) reads bench/artifacts and writes
# <machine>-<commit>.md, bls12381 reads bench/artifacts-bls12381 and writes
# <machine>-bls12381-<commit>.md, with rapidsnark only from v0.1.0, its first with BLS12-381.
# both runs the two in turn. G16_ARTIFACTS and G16_ARTIFACTS_BLS12381 point at another
# checkout's sets.
#
# The foreign CPU ceiling defaults to max(3x the median, highest + 50) over fifteen samples
# taken at startup, capped at 200% of a core, and a run stops only when two checks in a row
# are over it. --max-foreign fixes it instead; --guard-only prints the baseline and ceiling,
# makes one check against them and exits. A reading that is not a number, or a process group
# ps cannot report, stops the run at startup (exit 4); a bad reading mid-run is written into
# the run record instead. On Linux a startup median over half a core stops it too (exit 3),
# and the cap is half a core per core when that is under 200.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH="$HERE/bench"
CURVE=bn254
OUTDIR="$BENCH/results/machines"
BUCKET="${G16_BUCKET:-gpu-snark-bench}"
S3_PREFIX="${G16_S3_PREFIX:-artifacts}"
REPS="${G16_REPS:-15}"
# snarkjs is wasm and takes minutes at 10^5 constraints. A median over a few slow reps
# buys the same answer for a fraction of the wall clock.
SNARKJS_REPS="${G16_SNARKJS_REPS:-3}"
DOWNLOAD=1
EXTERNAL=1
STRICT_T4=0
EXPECTED_HOST=""
OUT_OVERRIDE=""
RAW_DIR=""
NOTE=""
CIRCUITS="${G16_CIRCUITS:-sha256 keccak256 tornado rsa2048 anon-aadhaar}"
ARGS=("$@")

while [ $# -gt 0 ]; do
  case "$1" in
    --reps)         REPS="$2"; shift 2 ;;
    --circuits)     CIRCUITS="$2"; shift 2 ;;
    --snarkjs-reps) SNARKJS_REPS="$2"; shift 2 ;;
    --no-download)  DOWNLOAD=0; shift ;;
    --skip-external) EXTERNAL=0; shift ;;
    --strict-t4)    STRICT_T4=1; shift ;;
    --expected-host) EXPECTED_HOST="$2"; shift 2 ;;
    --out)          OUT_OVERRIDE="$2"; shift 2 ;;
    --raw-dir)      RAW_DIR="$2"; shift 2 ;;
    --note)         NOTE="$2"; shift 2 ;;
    --max-foreign)  MAX_FOREIGN="$2"; shift 2 ;;
    --allow-loaded) ALLOW_LOADED=1; shift ;;
    --commit)       COMMIT_OVERRIDE="$2"; shift 2 ;;
    --no-build)     NO_BUILD=1; shift ;;
    --guard-only)   GUARD_ONLY=1; shift ;;
    --curve)        CURVE="$2"; shift 2 ;;
    -h|--help)      sed -n '2,31p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

# both is two runs of this script, one per curve, each with its own guard and file. The
# second skips the build the first already did.
case "$CURVE" in
  bn254|bls12381) ;;
  both)
    [ -z "$OUT_OVERRIDE" ] && [ -z "$RAW_DIR" ] || {
      echo "--curve both writes two files; --out and --raw-dir name one" >&2; exit 2; }
    "$0" ${ARGS[@]+"${ARGS[@]}"} --curve bn254 || exit $?
    exec "$0" ${ARGS[@]+"${ARGS[@]}"} --curve bls12381 --no-build ;;
  *) echo "unknown curve: $CURVE (bn254, bls12381 or both)" >&2; exit 2 ;;
esac
if [ "$CURVE" = bls12381 ]; then
  ARTIFACTS="${G16_ARTIFACTS_BLS12381:-$BENCH/artifacts-bls12381}"
  S3_PREFIX="${G16_S3_PREFIX_BLS12381:-artifacts-bls12381}"
else
  ARTIFACTS="${G16_ARTIFACTS:-$BENCH/artifacts}"
fi

# ---------------------------------------------------------------- contention guard
# A timing taken while another tenant is on the box measures the other tenant. That is not
# hypothetical here: a parallel session started partway through a run, and because the
# external provers are timed last, rapidsnark absorbed nearly all of the interference and
# came out about 2x slow while our own number, taken minutes earlier, barely moved. The
# resulting table does not look contaminated. It looks like this prover winning by a mile,
# which is the most dangerous shape a wrong benchmark can take.
#
# The obvious guard, a load average ceiling, does not work mid-run. Proving saturates every
# core by design, so the run drives the load average above any sane ceiling within seconds
# and then trips on itself. run-comparison.py gets away with checking load once at startup;
# checking it repeatedly needs a measure that can tell our own work apart from somebody
# else's.
#
# So this counts CPU belonging to processes outside our own process group. Our children
# inherit it and everyone else's work does not, which is exactly the distinction the load
# average cannot make. The threshold is in percent of a single core, so 200 means two other
# cores' worth of foreign work.
#
# A desktop is never actually at zero: the window server, the terminal and the editor
# together idle around 70% of a core here, while a quiet Linux box sits near 5%. So the
# default ceiling is relative to a baseline sampled at startup, the median of fifteen
# samples a second apart: three times the baseline or the highest sample plus half a core,
# whichever is higher. An idle desktop wanders between about 25% and 175% here, so the
# median alone can land low enough that an ordinary idle spike trips the ceiling; the
# highest sample plus half a core sits over the spikes the window saw, and on a near-zero
# box still catches any process that takes a whole core. It is capped at the old fixed 200,
# so it only ever tightens: a baseline sampled while a parallel build is already running
# would otherwise lift the ceiling over the very thing it exists to catch, which was a
# parallel build sitting on ten of the twelve cores at over 1000%. An explicit
# --max-foreign skips the sampling and wins.
#
# Fifteen samples still need not see the highest idle spike, so a check over the ceiling is
# taken again one interval later and the run stops only if that one is over too. Idle
# spikes here last a second or two; the competitors this exists for, a parallel build or a
# second benchmark, hold the box for minutes.
#
# Only tightening still trusts the baseline, and on a small box that is not enough: a
# t3.small with one spinning hog at startup read a median of 99, so the ceiling came out at
# the 200 cap, which on two cores is the whole box, and nothing could ever trip it. Where
# /proc gives a real delta a quiet Linux box reads 0 to 1%, so a median over half a core,
# 50x the quiet reading and half of one hog, means something already holds the box and the
# run refuses to start (--allow-loaded warns and marks it suspect instead). The cap there is
# also half a core per core when that is lower, so the ceiling is never the whole box. The
# macOS ps path keeps neither: its idle samples wander from 26 to over 200 here.
CORES="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
ALLOW_LOADED="${ALLOW_LOADED:-0}"
LOADED_ANYWAY=0
LOADED_LIMIT=""
# An empty group would count our own work as foreign, so a failed lookup stops here too.
pgid_rc=0
MY_PGID="$(ps -o pgid= -p $$ | tr -d ' ')" || pgid_rc=$?
case "$pgid_rc:$MY_PGID" in
  0:|0:*[!0-9]*|[!0]*)
    echo "contention guard: could not read this script's process group, got '$MY_PGID' (exit $pgid_rc) from ps -o pgid=." >&2
    echo "Without it there is no telling our own work from anyone else's, so no foreign CPU" >&2
    echo "reading means anything. Fix ps before benchmarking." >&2
    exit 4 ;;
esac
INTERVAL="${G16_BASELINE_INTERVAL:-1}"
PROC="${G16_PROC:-/proc}"

# procps reports lifetime CPU, so where /proc exists the sample is a delta over the
# interval instead. macOS ps reports the scheduler's decaying recent average, which is
# already current use.
FOREIGN_CAP=200
LOADED_START_MAX=""
if [ -r "$PROC/stat" ]; then
  FOREIGN_METHOD="utime+stime deltas from $PROC"
  LOADED_START_MAX=50
  [ $(( CORES * 50 )) -ge "$FOREIGN_CAP" ] || FOREIGN_CAP=$(( CORES * 50 ))
  foreign_cpu() {
    python3 "$BENCH/scripts/foreign_cpu.py" --pgid "$MY_PGID" --interval "$INTERVAL" --proc "$PROC"
  }
  # The delta already spans an interval.
  sample_gap() { :; }
else
  FOREIGN_METHOD="ps %cpu"
  foreign_cpu() {
    ps -Ao pcpu=,pgid= | awk -v me="$MY_PGID" '$2 != me { s += $1 } END { printf "%.0f", s+0 }'
  }
  sample_gap() { sleep "$INTERVAL"; }
fi

# A failed or empty measurement is not a quiet box. Prints the reading, or on failure what
# came back instead, and returns 1.
read_foreign() {
  local r rc=0
  r="$(foreign_cpu)" || rc=$?
  case "$rc:$r" in
    0:|0:*[!0-9]*|[!0]*) echo "'$r' (exit $rc) from $FOREIGN_METHOD"; return 1 ;;
  esac
  echo "$r"
}

foreign_ceiling() {
  local b="$1" peak="$2" c
  c=$(( b * 3 ))
  [ $(( peak + 50 )) -le "$c" ] || c=$(( peak + 50 ))
  [ "$c" -le "$FOREIGN_CAP" ] || c="$FOREIGN_CAP"
  echo "$c"
}

RULE="stops on two checks in a row over it, ${INTERVAL}s apart, measured as $FOREIGN_METHOD"
if [ -n "${MAX_FOREIGN:-}" ]; then
  FOREIGN_BASELINE=""
  GUARD_DESC="foreign CPU ceiling ${MAX_FOREIGN}% of a core, set explicitly; $RULE"
else
  samples=""
  for i in $(seq 15); do
    if ! s="$(read_foreign)"; then
      echo >&2
      echo "contention guard: could not measure foreign CPU at startup, got $s." >&2
      echo "With no baseline there is no ceiling, and a run that cannot see other load" >&2
      echo "cannot say its timings are clean. Fix the measurement, or pass --max-foreign to run" >&2
      echo "with every check it cannot make written into the run record as unchecked." >&2
      exit 4
    fi
    samples="$samples $s"
    [ "$i" -eq 15 ] || sample_gap
  done
  FOREIGN_BASELINE="$(printf '%s\n' $samples | sort -n | sed -n 8p)"
  MAX_FOREIGN="$(foreign_ceiling "$FOREIGN_BASELINE" "$(printf '%s\n' $samples | sort -n | tail -1)")"
  GUARD_DESC="foreign CPU baseline ${FOREIGN_BASELINE}% of a core (median of samples:${samples}), ceiling ${MAX_FOREIGN}% = max(3x median, highest + 50) capped at ${FOREIGN_CAP}; $RULE"
  if [ -n "$LOADED_START_MAX" ] && [ "$FOREIGN_BASELINE" -gt "$LOADED_START_MAX" ]; then
    if [ "$ALLOW_LOADED" = "1" ]; then
      LOADED_ANYWAY=1
      LOADED_LIMIT="$LOADED_START_MAX% at startup, or $MAX_FOREIGN"
      echo "    WARNING: foreign CPU median ${FOREIGN_BASELINE}% of a core at startup, over the ${LOADED_START_MAX}% a quiet box stays under" >&2
    else
      echo >&2
      echo "contention guard: other processes used a median of ${FOREIGN_BASELINE}% of a core at startup on this ${CORES}-core box," >&2
      echo "over the ${LOADED_START_MAX}% limit (15 samples ${INTERVAL}s apart:${samples}, measured as $FOREIGN_METHOD)." >&2
      echo "A quiet Linux box reads 0 to 1%, so something is already running, and a ceiling" >&2
      echo "built on that baseline would let it through. Wait for the box to go idle, pass" >&2
      echo "--max-foreign to set the ceiling yourself, or pass --allow-loaded to record anyway" >&2
      echo "and mark the run as suspect." >&2
      exit 3
    fi
  fi
fi
echo "    contention guard: $GUARD_DESC"

# Checks a reading could not be taken for, counted as neither a pass nor a breach and written
# into the run record.
UNMEASURED=""
unmeasured() {
  echo "    WARNING: contention guard could not measure foreign CPU during: $1, got $2" >&2
  UNMEASURED="${UNMEASURED:+$UNMEASURED; }$1"
}

check_load() {
  local first fc
  first="$(read_foreign)" || { unmeasured "$1" "$first"; return 0; }
  [ "$first" -gt "$MAX_FOREIGN" ] || return 0
  sample_gap
  fc="$(read_foreign)" || { unmeasured "$1" "$fc"; return 0; }
  if [ "$fc" -le "$MAX_FOREIGN" ]; then
    echo "    foreign CPU at ${first}% then ${fc}% (ceiling ${MAX_FOREIGN}%), a passing spike" >&2
    return 0
  fi
  if [ "$ALLOW_LOADED" = "1" ]; then
    LOADED_ANYWAY=1
    echo "    WARNING: ${first}% then ${fc}% of a core in use by other processes during: $1" >&2
    return 0
  fi
  echo >&2
  echo "another process is using ${first}% then ${fc}% of a core (ceiling ${MAX_FOREIGN}%) on this ${CORES}-core box." >&2
  echo "Stopped during: $1" >&2
  echo "A timing taken now measures whatever else is running. Wait for the box to go" >&2
  echo "idle, or pass --allow-loaded to record anyway and mark the run as suspect." >&2
  exit 3
}

if [ "${GUARD_ONLY:-0}" = "1" ]; then
  check_load "--guard-only"
  [ -z "$UNMEASURED" ] || exit 4
  exit 0
fi

# ---------------------------------------------------------------- machine identity
# Same labels bench/scripts/run-comparison.py uses, so results from the two harnesses
# file under the same name instead of forking into two naming schemes.
detect_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 && return
  fi
  if [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string 2>/dev/null && return
  fi
  echo ""
}

detect_machine() {
  if [ "$(uname -s)" = Linux ]; then
    tok=$(curl -s -m 1 -X PUT "http://169.254.169.254/latest/api/token" \
          -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null || true)
    if [ -n "$tok" ]; then
      it=$(curl -s -m 1 "http://169.254.169.254/latest/meta-data/instance-type" \
           -H "X-aws-ec2-metadata-token: $tok" 2>/dev/null || true)
      if [ -n "$it" ]; then
        # The EC2 instance type on its own. It is the canonical name for the machine, it is
        # what you type to rent the same box again, and it already implies the accelerator.
        # An earlier version emitted aws-g4dn.2xlarge-tesla-t4, which buried a proper slug
        # inside a compound nobody can parse: a reader cannot tell where the instance type
        # ends and the GPU begins. The GPU is recorded as its own `accelerator:` field.
        echo "$it"
        return
      fi
    fi
  fi
  g=$(detect_gpu | tr ' ' '-')
  [ -n "$g" ] && echo "$g" || hostname
}

# Lowercase throughout: these strings become filenames and table keys, and a machine
# that reports "Apple M2 Max" on one path and "apple-m2-max" on another files its results
# in two places.
MACHINE="$(detect_machine | tr '[:upper:]' '[:lower:]')"

# The commit is part of the filename, not just a line inside it. Benchmarks age out of
# being re-runnable: a rented GPU box goes away, a laptop gets replaced, a circuit gets
# regenerated. Keying the file by commit means an old machine's numbers stay on disk and
# stay attributable instead of being overwritten by whatever ran last.
#
# --commit exists because the interesting machines are the ones without a checkout. A rented
# GPU box gets a cross-compiled binary shipped to it and no source and no .git, and the first
# run on one of those had to be coaxed through with a fake `git` on PATH answering
# `rev-parse`. Shimming git to get provenance right is a bad trade, so pass the commit the
# binary was built from instead.
if [ -n "${COMMIT_OVERRIDE:-}" ]; then
  COMMIT="$COMMIT_OVERRIDE"
else
  COMMIT="$(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null || echo nogit)"
  if [ -n "$(cd "$HERE" && git status --porcelain 2>/dev/null)" ]; then
    COMMIT="${COMMIT}-dirty"
  fi
fi
# BN254 keeps the name it always had, so older records and tooling still find it.
if [ "$CURVE" = bn254 ]; then
  OUT="$OUTDIR/${MACHINE}-${COMMIT}.md"
else
  OUT="$OUTDIR/${MACHINE}-${CURVE}-${COMMIT}.md"
fi
if [ -n "$OUT_OVERRIDE" ]; then OUT="$OUT_OVERRIDE"; fi

# ---------------------------------------------------------------- backend detection
# Presence is decided by what the box can run, not by what the OS could in principle
# support: a Linux host with no NVIDIA driver must not advertise cuda.
BACKENDS="cpu"
FEATURES=""
HAVE_METAL=0
HAVE_CUDA=0
if [ "$(uname -s)" = Darwin ]; then
  BACKENDS="$BACKENDS metal"; FEATURES="metal"; HAVE_METAL=1
fi
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  BACKENDS="$BACKENDS cuda"
  FEATURES="${FEATURES:+$FEATURES,}cuda"; HAVE_CUDA=1
fi

# ---------------------------------------------------------------- external prover detection
# Same defensive rule as the backends: a prover counts as present only if the thing that
# runs it is here right now. Absent means its column comes out blank, not that the run
# fails. rapidsnark ships as three binaries built by bench/scripts/build-rapidsnark.sh,
# and any of them can be missing independently.
RAPIDSNARK="$BENCH/bin/rapidsnark"
RAPIDSNARK_WARM="$BENCH/bin/rapidsnark-warm"
RAPIDSNARK_VERIFY="$BENCH/bin/rapidsnark-verify"
[ -x "$RAPIDSNARK" ]        || RAPIDSNARK=""
[ -x "$RAPIDSNARK_WARM" ]   || RAPIDSNARK_WARM=""
[ -x "$RAPIDSNARK_VERIFY" ] || RAPIDSNARK_VERIFY=""
# The build script writes the version beside the binaries. Builds from before v0.1.0 have no
# such file and prove and verify BN254 only, so on BLS12-381 they are not attempted and the
# column is blank. The verifier falls back to snarkrs, then snarkjs.
RAPIDSNARK_VERSION="$(cat "$BENCH/bin/rapidsnark.version" 2>/dev/null || true)"
if [ "$CURVE" != bn254 ] && [ -z "$RAPIDSNARK_VERSION" ]; then
  RAPIDSNARK=""; RAPIDSNARK_WARM=""; RAPIDSNARK_VERIFY=""
fi

# snarkjs is usually installed by a node package manager whose bin directory is on an
# interactive PATH and nowhere else, so check the usual install locations too.
SNARKJS=""
if command -v snarkjs >/dev/null 2>&1; then
  SNARKJS="$(command -v snarkjs)"
else
  for cand in "$HOME/Library/pnpm/snarkjs" "$HOME/.local/share/pnpm/snarkjs" \
              "$HOME/.npm-global/bin/snarkjs" "/usr/local/bin/snarkjs" \
              "/opt/homebrew/bin/snarkjs"; do
    if [ -x "$cand" ]; then SNARKJS="$cand"; break; fi
  done
fi
# The first line it prints is `snarkjs@<version>`. It exits 99 doing so.
SNARKJS_VERSION=""
if [ -n "$SNARKJS" ]; then
  SNARKJS_VERSION="$("$SNARKJS" --version 2>/dev/null | sed -n '1s/^snarkjs@\([^ ]*\).*/\1/p' || true)"
fi

# The list handed to the renderer: which external columns were attempted here. A prover
# not in this list is blank in the table; one in it that produced nothing shows `-`.
PROVERS=""
if [ "$EXTERNAL" -eq 1 ]; then
  if [ -n "$RAPIDSNARK" ] || [ -n "$RAPIDSNARK_WARM" ]; then PROVERS="$PROVERS rapidsnark"; fi
  if [ -n "$SNARKJS" ]; then PROVERS="$PROVERS snarkjs"; fi
fi
PROVERS="$(echo "$PROVERS" | xargs || true)"

# ---------------------------------------------------------------- strict T4 preflight
strict_t4_preflight() {
  [ "$STRICT_T4" = 1 ] || return 0
  [ "${CURVE:-bn254}" = bn254 ] || {
    echo "strict T4 covers the BN254 set only" >&2; exit 2;
  }
  [ -n "$EXPECTED_HOST" ] && [ "$EXPECTED_HOST" != unknown ] && \
    [ "$(hostname)" = "$EXPECTED_HOST" ] || {
      echo "strict T4 requires --expected-host matching the live hostname" >&2; exit 2;
    }
  [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] && \
    [ "$CORES" = 8 ] && [ "$MACHINE" = g4dn.2xlarge ] || {
      echo "strict T4 requires Linux/x86_64, 8 logical cores, g4dn.2xlarge" >&2; exit 2;
    }
  [ "$BACKENDS" = "cpu cuda" ] || {
    echo "strict T4 requires exactly cpu and cuda backends" >&2; exit 2;
  }
  [ "$EXTERNAL" = 1 ] && [ -n "$RAPIDSNARK" ] && [ -n "$RAPIDSNARK_WARM" ] && \
    [ -n "$RAPIDSNARK_VERIFY" ] && [ -n "$SNARKJS" ] || {
      echo "strict T4 requires all three rapidsnark binaries and SnarkJS" >&2; exit 2;
    }
  [ "$REPS" = 10 ] && [ "$SNARKJS_REPS" = 3 ] || {
    echo "strict T4 requires exactly 10 reps and 3 SnarkJS reps" >&2; exit 2;
  }
  [ "${ALLOW_LOADED:-0}" = 0 ] || {
    echo "strict T4 refuses --allow-loaded" >&2; exit 2;
  }
  local c seen="" count=0
  for c in $CIRCUITS; do
    case "$c" in
      railgun-01x01|tornado|sha256|railgun-13x01|rsa2048|keccak256|anon-aadhaar) ;;
      *) echo "strict T4: unexpected circuit $c" >&2; exit 2 ;;
    esac
    case " $seen " in
      *" $c "*) echo "strict T4: duplicate circuit $c" >&2; exit 2 ;;
    esac
    seen="$seen $c"; count=$((count + 1))
  done
  [ "$count" = 7 ] || { echo "strict T4 requires all seven circuits" >&2; exit 2; }
  # Presence is not proof of a working Node runtime or independent verification.
  log "strict T4: CSV checks only, runtime/provenance/receipts and memory guards need separate attestation"
}
strict_t4_preflight

# snarkjs never gets more reps than the run asked for overall.
if [ "$SNARKJS_REPS" -gt "$REPS" ]; then SNARKJS_REPS="$REPS"; fi

log "machine: $MACHINE"
echo "    curve:              ${CURVE:-bn254} ($ARTIFACTS)"
echo "    backends available: $BACKENDS"
echo "    cargo features:     ${FEATURES:-<none>}"
echo "    external provers:   ${PROVERS:-<none>}"
echo "    rapidsnark:         ${RAPIDSNARK:-<missing>} ${RAPIDSNARK_VERSION:-(version unknown)}"
echo "    rapidsnark-warm:    ${RAPIDSNARK_WARM:-<missing>}"
echo "    snarkjs:            ${SNARKJS:-<missing>} ${SNARKJS_VERSION:-(version unknown)}"
echo "    reps:               $REPS (snarkjs $SNARKJS_REPS)"

# ---------------------------------------------------------------- build
# --no-build for the same reason as --commit: a box holding a prebuilt binary has no source
# to build from, and running cargo there either fails or, worse, silently rebuilds something
# other than the binary that is about to be measured.
G16="$HERE/target/release/snarkrs"
if [ "${NO_BUILD:-0}" = "1" ]; then
  log "using the prebuilt binary, not building"
  [ -x "$G16" ] || { echo "--no-build given but $G16 is not executable" >&2; exit 1; }
else
  log "building"
  if [ -n "$FEATURES" ]; then
    ( cd "$HERE" && cargo build --release -p snarkrs --features "$FEATURES" )
  else
    ( cd "$HERE" && cargo build --release -p snarkrs )
  fi
fi

# ---------------------------------------------------------------- artifacts
# Proving keys are hundreds of megabytes and are not in git. Fetch only what is missing,
# and only the two files proving actually reads: the .r1cs and the wasm witness generator
# are build inputs, not prover inputs.
fetch() {
  # Split, not one `local`: bash expands every argument to `local` before it assigns any
  # of them, so "$c" and "$f" are still unset while dest is being built.
  local c="$1"
  local f="$2"
  local dest="$ARTIFACTS/$c/$f"
  [ -s "$dest" ] && return 0
  [ "$DOWNLOAD" -eq 1 ] || { echo "    missing (download disabled): $c/$f"; return 1; }
  mkdir -p "$ARTIFACTS/$c"
  echo "    fetching s3://$BUCKET/$S3_PREFIX/$c/$f"
  if command -v aws >/dev/null 2>&1 && aws s3 cp "s3://$BUCKET/$S3_PREFIX/$c/$f" "$dest" --only-show-errors 2>/dev/null; then
    return 0
  fi
  # Fall back to unsigned HTTPS so a rented benchmark box needs no AWS credentials.
  curl -fsSL --retry 3 -o "$dest" \
    "https://${BUCKET}.s3.amazonaws.com/${S3_PREFIX}/${c}/${f}" && return 0
  rm -f "$dest"; echo "    could not fetch $c/$f"; return 1
}

log "artifacts"
READY=""
for c in $CIRCUITS; do
  # All five: the two big ones proving reads, plus the three small ones the bench
  # harness needs to verify a proof and label it with a constraint count.
  ok=1
  for f in circuit.zkey circuit.wtns vkey.json public.json r1cs-info.txt; do
    fetch "$c" "$f" || ok=0
  done
  if [ "$ok" -eq 1 ]; then
    READY="$READY $c"
    echo "    ready: $c"
  else
    echo "    skipping: $c"
  fi
done
READY="$(echo "$READY" | xargs || true)"
if [ "$STRICT_T4" = 1 ]; then
  for c in $CIRCUITS; do
    case " $READY " in
      *" $c "*) ;;
      *) echo "strict T4: missing READY artifacts for $c, refusing all timings" >&2; exit 2 ;;
    esac
  done
fi
[ -n "$READY" ] || { echo "no circuits available, nothing to benchmark" >&2; exit 1; }

# ---------------------------------------------------------------- benchmark
# Keep raw evidence on failure too. Each run owns a fresh directory, never an old CSV.
mkdir -p "$(dirname "$OUT")"
if [ -n "$RAW_DIR" ]; then
  mkdir -- "$RAW_DIR"
  TMP="$(cd -- "$RAW_DIR" && pwd)"
else
  TMP="$(mktemp -d "${OUT%.md}.raw.XXXXXX")"
fi
log "raw CSVs retained at $TMP"
for b in $BACKENDS; do
  for c in $READY; do
    log "$c on $b"
    check_load "$c on $b"
    # snarkjs, when it is here, also checks one proof per mode: it shares no code with us.
    "$G16" bench --artifacts "$ARTIFACTS" --variant "$c" --backend "$b" \
                 --mode both --reps "$REPS" --csv "$TMP/${b}-${c}.csv" \
                 ${SNARKJS:+--snarkjs "$SNARKJS"} || \
      { status=$?; [ "${STRICT_T4:-0}" != 1 ] || exit "$status";
        echo "    $c on $b failed, leaving it out of the table"; }
    # `both` is cold-inprocess and warm. The table's cold column is one fresh process per
    # proof, the only cold rapidsnark and snarkjs have, so ours is measured that way too.
    "$G16" bench --artifacts "$ARTIFACTS" --variant "$c" --backend "$b" \
                 --mode cold-process --reps "$REPS" --csv "$TMP/${b}-${c}-process.csv" \
                 ${SNARKJS:+--snarkjs "$SNARKJS"} || \
      { status=$?; [ "${STRICT_T4:-0}" != 1 ] || exit "$status";
        echo "    $c on $b cold-process failed, leaving it out of the table"; }
  done
done

# The external provers write separate CSVs into the same directory with their own schema.
# The renderer tells the tools apart by the `prover` column. Outside strict mode, a failure
# here must not take the run down: our own numbers are still worth writing out.
if [ -n "$PROVERS" ]; then
  for c in $READY; do
    log "$c on external provers ($PROVERS)"
    check_load "$c on external provers"
    python3 "$BENCH/scripts/bench_external.py" \
      --artifacts "$ARTIFACTS" --variant "$c" --csv "$TMP/external-${c}.csv" \
      --reps "$REPS" --snarkjs-reps "$SNARKJS_REPS" \
      --rapidsnark "$RAPIDSNARK" --rapidsnark-warm "$RAPIDSNARK_WARM" \
      --rapidsnark-verify "$RAPIDSNARK_VERIFY" --g16 "$G16" --snarkjs "$SNARKJS" \
      || { status=$?; [ "${STRICT_T4:-0}" != 1 ] || exit "$status";
           echo "    external provers on $c failed, leaving those cells empty"; }
  done
else
  log "no external provers found, rapidsnark and snarkjs columns will be blank"
fi

# ---------------------------------------------------------------- strict T4 publication gate
if [ "$STRICT_T4" = 1 ]; then
  [ "$LOADED_ANYWAY" = 0 ] && [ -z "$UNMEASURED" ] && [ "$ALLOW_LOADED" = 0 ] || {
    echo "strict T4: SUSPECT/UNCHECKED contention state, refusing publication" >&2; exit 2;
  }
  python3 "$BENCH/scripts/validate_t4_benchmark.py" "$TMP"/*.csv \
    --expected-host "$EXPECTED_HOST" --expected-os Linux --expected-arch x86_64 \
    --expected-cores 8 > "$TMP/validation.json"
fi

# ---------------------------------------------------------------- report
mkdir -p "$(dirname "$OUT")"
# A run that was allowed through the load guard has to say so in the file itself. The
# person reading the table months from now is not the person who typed --allow-loaded.
if [ "$LOADED_ANYWAY" = "1" ]; then
  LOADED_LIMIT="${LOADED_LIMIT:-$MAX_FOREIGN}"
  NOTE="SUSPECT: recorded with --allow-loaded while other processes were using more than ${LOADED_LIMIT}% of a core on this ${CORES}-core box. Timings here include whatever else was running and should not be compared against a run taken on an idle machine.${NOTE:+ }${NOTE}"
fi

if [ -n "$UNMEASURED" ]; then
  NOTE="UNCHECKED: the contention guard could not measure other processes' CPU before: ${UNMEASURED}. Those timings were not checked against the ${MAX_FOREIGN}% ceiling.${NOTE:+ }${NOTE}"
fi

# Detected once and recorded, so the file says what it ran on rather than leaving a reader
# to decode the slug.
GPU_NAME="$(detect_gpu)"
if [ "$(uname -s)" = Darwin ]; then
  CPU_NAME="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "")"
else
  CPU_NAME="$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null || echo "")"
fi
# On a Mac detect_gpu falls back to the CPU brand string, which would make the two fields
# duplicates and imply a discrete accelerator that is not there.
[ "$GPU_NAME" = "$CPU_NAME" ] && GPU_NAME=""

python3 "$BENCH/scripts/render_machine.py" \
  --csv-dir "$TMP" --machine "$MACHINE" --reps "$REPS" \
  --gpu "$GPU_NAME" --cpu "$CPU_NAME" \
  --snarkjs-reps "$SNARKJS_REPS" \
  --backends "$BACKENDS" --provers "$PROVERS" --commit "$COMMIT" \
  --rapidsnark-version "$RAPIDSNARK_VERSION" --snarkjs-version "$SNARKJS_VERSION" \
  --curve "${CURVE:-bn254}" \
  --note "$NOTE" --contention "$GUARD_DESC on this ${CORES}-core box" \
  --out "$OUT"

log "wrote $OUT"
cat "$OUT"
