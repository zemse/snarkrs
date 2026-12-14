#!/bin/sh
# Whether two builds hold the same instructions in the audited functions: the audit reads a
# build with line tables, the release ships one without.
#
#   same_code.sh BINARY_A BINARY_B
#
# Prints the md5 of the functions' instructions, one line a binary, and fails if they
# differ. Addresses, branch targets and hexadecimal immediates are blanked first: the two
# builds place their constants and panic messages at different addresses, so the page
# offsets after an adrp or a rip-relative lea differ where the code does not. The nops
# that pad a function's end to the next one's alignment are dropped, with each function's
# count line that includes them: they follow its last branch and are never run, and their
# number follows where the function lands. What is compared is every other mnemonic and
# every register operand, in order.
set -e
here=$(dirname "$0")
if command -v md5 >/dev/null 2>&1; then hash=md5; else hash=md5sum; fi
sum() {
    python3 "$here/branches.py" "$1" "$(cat "$here/functions.re")" --disasm |
        awk '/^    [0-9a-f]+: nop *$/ { pad[++n] = $0; next }
             /^    [0-9a-f]+: / { for (i = 1; i <= n; i++) print pad[i]; n = 0; print; next }
             /^  instructions / { next }
             { n = 0; print }' |
        sed -E 's/^    [0-9a-f]+: //; s/<.*$//; s/[#;].*$//; s/-?0x[0-9a-f]+//g; s/[[:space:]]+$//' |
        $hash
}
a=$(sum "$1")
b=$(sum "$2")
echo "$a  $1"
echo "$b  $2"
[ "$a" = "$b" ]
