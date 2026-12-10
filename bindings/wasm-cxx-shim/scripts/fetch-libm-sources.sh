#!/usr/bin/env bash
# fetch-libm-sources.sh - fetch musl libm sources into libm/ at a pinned commit.
#
# Pulls from WebAssembly/wasi-libc's musl tree (NOT upstream musl), for
# its arch/wasm32 headers. The .c files fetched here are the same as
# upstream musl's.
#
# Run from anywhere; resolves the shim root from the script's location.
#
# Defaults to the wasi-libc commit the tree was last vendored from. A
# re-run reproduces the .c files byte for byte, but not six headers (see
# the note below), so check `git diff` afterwards. To move to a newer snapshot on
# purpose, set WASI_LIBC_REF=<sha-or-tag> and update the pin here and in
# libm/README.md. Note: six headers under libm/ carry provenance comments
# added after fetching; this script rewrites them without those comments,
# so restore them (git checkout) after a re-run.

set -euo pipefail

SHIM_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIBM_DIR="${SHIM_ROOT}/libm"
TEST_LIBM_DIR="${SHIM_ROOT}/test/test-libm"
WASI_LIBC_REF="${WASI_LIBC_REF:-4ec32c50873163d0d8f863393bc0a1d3a4475c24}"
BASE="https://raw.githubusercontent.com/WebAssembly/wasi-libc/${WASI_LIBC_REF}/libc-top-half/musl"

# 9 .c files in src/math/: the exact functions manifold's core calls.
# Shipped in libm/src/musl/.
MATH_C_FILES=(
    fmax.c fmin.c fmod.c frexp.c
    ldexp.c
    nextafter.c
    remquo.c round.c scalbn.c
)

# pow and tanh for the test slice, and their helpers. Test-only, in
# test/test-libm/musl/. The 2 _data.h files sit next to their .c files.
TEST_MATH_FILES=(
    __math_invalid.c __math_oflow.c
    __math_uflow.c __math_xflow.c
    exp_data.c exp_data.h expm1.c
    pow.c pow_data.c pow_data.h
    tanh.c
)

# Internal headers from src/internal/, src/include/, arch/wasm32/
INTERNAL_FILES=(
    "src/internal/libm.h"
    "src/internal/atomic.h"
    "src/include/features.h"
    "arch/wasm32/atomic_arch.h"
    "arch/wasm32/fp_arch.h"
)

# Public math.h chain, served from libm/include/.
# NOT fetched: features.h (hand-rolled to match libc/include/features.h
# verbatim — they must be identical for component-independence; the
# wasi-libc/musl features.h has wasi-bottom-half-specific bits).
# NOT fetched: bits/alltypes.h (hand-rolled).
PUBLIC_FILES=(
    "include/math.h"
)

mkdir -p "${LIBM_DIR}/src/musl" "${LIBM_DIR}/src/internal" "${LIBM_DIR}/include/bits" \
    "${TEST_LIBM_DIR}/musl"

echo "Fetching from ${BASE}..."

for f in "${MATH_C_FILES[@]}"; do
    curl -fsSL "${BASE}/src/math/${f}" -o "${LIBM_DIR}/src/musl/${f}"
done

for f in "${TEST_MATH_FILES[@]}"; do
    curl -fsSL "${BASE}/src/math/${f}" -o "${TEST_LIBM_DIR}/musl/${f}"
done

for path in "${INTERNAL_FILES[@]}"; do
    name="$(basename "${path}")"
    curl -fsSL "${BASE}/${path}" -o "${LIBM_DIR}/src/internal/${name}"
done

for path in "${PUBLIC_FILES[@]}"; do
    name="$(basename "${path}")"
    curl -fsSL "${BASE}/${path}" -o "${LIBM_DIR}/include/${name}"
done

echo "Vendored ${#MATH_C_FILES[@]} files into libm/src/musl/"
echo "Vendored ${#TEST_MATH_FILES[@]} files into test/test-libm/musl/"
echo "Vendored ${#INTERNAL_FILES[@]} headers into libm/src/internal/"
echo "Vendored ${#PUBLIC_FILES[@]} headers into libm/include/"
echo ""
echo "Hand-written (NOT fetched):"
echo "  libm/include/features.h        (must match libc/include/features.h exactly)"
echo "  libm/include/bits/alltypes.h   (must match libc/include/bits/alltypes.h exactly)"
echo "  libm/src/internal/endian.h     (5-line shim, wasm is little-endian)"
