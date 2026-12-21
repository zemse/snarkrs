#!/bin/sh
# Run every target in turn, one job each, for SECS seconds (default 300). New corpus
# entries go to corpus/<target>, crashes to artifacts/<target>, the log to logs/<target>.log.
set -eu
cd "$(dirname "$0")"
secs=${1:-300}
mkdir -p logs
for t in $(cargo +nightly fuzz list); do
    mkdir -p "corpus/$t"
    extra=""
    [ "$t" = gnark_pk ] && extra="../test-support/gnark/toy ../test-support/gnark/toy-bls12-381"
    # shellcheck disable=SC2086
    cargo +nightly fuzz run "$t" "corpus/$t" "seeds/$t" $extra -- \
        -max_total_time="$secs" -rss_limit_mb=4096 -timeout=10 -print_final_stats=1 \
        >"logs/$t.log" 2>&1 || echo "$t: failed, see logs/$t.log"
    tail -n 12 "logs/$t.log" | grep -E '^(#|stat::|Done)' | tail -n 4
done
