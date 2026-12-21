#!/bin/sh
# The linker for aarch64-unknown-linux-gnu under cargo zigbuild (run.sh aarch64-linux):
# zig cc as cargo-zigbuild calls it, without the -Wl,--fix-cortex-a53-843419 that rustc
# passes for the target and zig's linker refuses.
for a; do
    shift
    [ "$a" = -Wl,--fix-cortex-a53-843419 ] || set -- "$@" "$a"
done
exec cargo-zigbuild zig cc -- -g -fno-sanitize=all -target aarch64-linux-gnu "$@"
