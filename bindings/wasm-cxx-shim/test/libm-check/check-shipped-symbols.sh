#!/usr/bin/env bash
# check-shipped-symbols.sh <llvm-nm> <libm.a> <name>...
#
# Asserts that the shipped libm archive defines exactly the given
# global symbols: the functions manifold's library code calls. pow,
# tanh and the other inexact functions the tests need live in
# test/test-libm/ instead, so a test-only function that drifts back
# into the shipped archive fails here.

set -euo pipefail

nm=$1
archive=$2
shift 2

expected=$(printf '%s\n' "$@" | sort -u)
actual=$("$nm" --defined-only --extern-only --just-symbol-name "$archive" \
    | grep -v -e '^$' -e ':$' | sort -u)

if [[ "$actual" != "$expected" ]]; then
    echo "libm_shipped_symbols: FAIL. Defined in ${archive##*/} vs expected:"
    diff <(echo "$expected") <(echo "$actual") || true
    exit 1
fi
echo "libm_shipped_symbols: OK ($(echo "$actual" | wc -l) symbols: $(echo $actual))"
