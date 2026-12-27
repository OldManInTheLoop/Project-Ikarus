#!/bin/bash
# MAGNITUDE-012: a missing input stops the generated program before GPU init.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for bin in "$@"; do
    for ring in default driver; do
        opts=()
        if [[ $ring == driver ]]; then opts=(IKARUS_STAGING_RING=driver); fi
        rc=0
        timeout 5 env -i "${opts[@]}" /usr/bin/strace -e execve -v -s 250 -o "$tmp/log" "$bin" unused "$tmp/missing" "$tmp/out" seed 2>"$tmp/err" || rc=$?
        test "$rc" = 1
        grep -q 'No such file or directory' "$tmp/err"
        test ! -e "$tmp/out"
        if [[ $ring == default ]]; then
            test "$(grep -c '^execve(' "$tmp/log")" = 2
            grep -q 'NEOReadDebugKeys=1' "$tmp/log"
            grep -q 'DirectSubmissionBufferPlacement=1' "$tmp/log"
        else
            test "$(grep -c '^execve(' "$tmp/log")" = 1
            ! grep -q 'DirectSubmissionBufferPlacement' "$tmp/log" || exit 1
        fi
        echo "$bin $ring OK"
    done
done
