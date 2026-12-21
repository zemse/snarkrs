#!/bin/sh
# The CPU side of the instruction-level audit in security/README.md: builds the release
# binary for aarch64-apple-darwin and x86_64-unknown-linux-gnu (+adx,+bmi2, as the
# Makefile's release-build) with line tables, and sorts every conditional branch, indirect
# transfer and indexed operand of the secret paths by lines.tbl.
#
#   run.sh OUT_DIR [aarch64-linux] [windows]
#
# aarch64-linux adds aarch64-unknown-linux-gnu, linked through zig_cc.sh; windows adds
# x86_64-pc-windows-gnu (+adx,+bmi2) with CARGO_PROFILE_RELEASE_DEBUG=limited, which
# branches.py needs to name a PE's functions. The release ships x86_64-pc-windows-msvc,
# which does not link here: the gnu build is the same LLVM codegen and Win64 ABI under
# another linker and C runtime.
#
# Needs cargo-zigbuild for the Linux and Windows links, llvm-tools (llvm-objdump,
# llvm-readobj, llvm-objcopy) and llvm-symbolizer.
# Exit status 1 while anything is secret or unlisted. lines.tbl carries the line numbers of
# the tree it is committed with: after a change to the files it names, remap_table.py.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=$1
shift
mkdir -p "$out"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$out/target}
export CARGO_PROFILE_RELEASE_DEBUG=line-tables-only CARGO_PROFILE_RELEASE_STRIP=none
cd "$root"
cargo build --release --locked -p snarkrs --bin snarkrs --features metal,cuda \
    --target aarch64-apple-darwin
RUSTFLAGS="-C target-feature=+adx,+bmi2" cargo zigbuild --release --locked -p snarkrs \
    --bin snarkrs --features metal,cuda --target x86_64-unknown-linux-gnu
arm=$CARGO_TARGET_DIR/aarch64-apple-darwin/release/snarkrs
x86=$CARGO_TARGET_DIR/x86_64-unknown-linux-gnu/release/snarkrs
dsymutil "$arm" 2>/dev/null || true
builds="aarch64=$arm x86_64=$x86"
for extra in "$@"; do
    case $extra in
    aarch64-linux)
        CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$here/zig_cc.sh" cargo zigbuild \
            --release --locked -p snarkrs --bin snarkrs --features metal,cuda \
            --target aarch64-unknown-linux-gnu
        builds="$builds aarch64-linux=$CARGO_TARGET_DIR/aarch64-unknown-linux-gnu/release/snarkrs"
        ;;
    windows)
        CARGO_PROFILE_RELEASE_DEBUG=limited RUSTFLAGS="-C target-feature=+adx,+bmi2" \
            cargo zigbuild --release --locked -p snarkrs --bin snarkrs --features metal,cuda \
            --target x86_64-pc-windows-gnu
        builds="$builds windows=$CARGO_TARGET_DIR/x86_64-pc-windows-gnu/release/snarkrs.exe"
        ;;
    *)
        echo "run.sh: unknown build $extra" >&2
        exit 2
        ;;
    esac
done
status=0
labels=
for b in $builds; do
    set -- "${b%%=*}" "${b#*=}"
    python3 "$here/branches.py" "$2" "$(cat "$here/functions.re")" --lines \
        --table="${TABLE:-$here/lines.tbl}" > "$out/$1.txt" || status=1
    python3 "$here/branches.py" "$2" "$(cat "$here/functions.re")" --disasm > "$out/$1.s"
    echo "== $1: digits (digit_scan.py)"
    python3 "$here/digit_scan.py" < "$out/$1.s" || status=1
    echo "== $1: totals (branches.py --table)"
    sed -n '/^total/,$p' "$out/$1.txt" | head -4
    labels="$labels $1=$out/$1.txt"
done
python3 "$here/summary.py" $labels
exit $status
