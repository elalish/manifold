# libm — math library subset for wasm32-unknown-unknown.
#
# Independently buildable. 37 .c files vendored from musl via wasi-libc,
# plus internal helper headers and a public <math.h> chain.
#
# See README.md for symbol list, source provenance, and swap instructions.

# 37 .c files: the functions manifold and its test slice call, the
# functions those call, and their helpers.
# Glob-free for reproducibility: a stray file in src/musl/ won't silently
# get pulled in.
set(
  WASM_CXX_SHIM_LIBM_SOURCES
  src/musl/__cos.c
  src/musl/__sin.c
  src/musl/__tan.c
  src/musl/__rem_pio2.c
  src/musl/__rem_pio2_large.c
  src/musl/__math_invalid.c
  src/musl/__math_oflow.c
  src/musl/__math_uflow.c
  src/musl/__math_xflow.c
  src/musl/acos.c
  src/musl/asin.c
  src/musl/atan.c
  src/musl/atan2.c
  src/musl/ceil.c
  src/musl/copysign.c
  src/musl/cos.c
  src/musl/sin.c
  src/musl/tan.c
  src/musl/exp_data.c
  src/musl/expm1.c
  src/musl/fabs.c
  src/musl/floor.c
  src/musl/fmax.c
  src/musl/fmin.c
  src/musl/fmod.c
  src/musl/frexp.c
  src/musl/ldexp.c
  src/musl/nextafter.c
  src/musl/pow.c
  src/musl/pow_data.c
  src/musl/remquo.c
  src/musl/round.c
  src/musl/scalbn.c
  src/musl/sqrt.c
  src/musl/sqrt_data.c
  src/musl/tanh.c
  src/musl/trunc.c
)

add_library(wasm-cxx-shim-libm STATIC ${WASM_CXX_SHIM_LIBM_SOURCES})
add_library(wasm-cxx-shim::libm ALIAS wasm-cxx-shim-libm)

target_include_directories(
  wasm-cxx-shim-libm
  # Public headers consumers see: our musl-derived <math.h> chain.
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)
# `BEFORE` is load-bearing: musl's `src/include/features.h` overrides the
# public `include/features.h` to add `hidden`/`weak`/`weak_alias` macros
# that musl libm sources rely on. Keep the override path EARLIER on the
# include search than the public path.
target_include_directories(
  wasm-cxx-shim-libm
  BEFORE
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/musl
)

target_compile_options(
  wasm-cxx-shim-libm
  PRIVATE
    -Os
    # Stability: never let codegen fold mul+add into a fused-multiply-add
    # automatically. Results are then bit-identical regardless of consumer
    # compile flags or wasm runtime FMA support. We're a numerical-stack
    # shim — leaning toward determinism over a small speed win.
    -ffp-contract=off
    -fno-math-errno # match musl behavior; we don't have errno anyway
    -fno-trapping-math # match wasi-libc; redundant on wasm but harmless
    # Warning suppressions for vendored musl code (mirrors wasi-libc).
    -Wno-bitwise-op-parentheses
    -Wno-dangling-else
    -Wno-ignored-attributes
    -Wno-ignored-pragmas
    -Wno-logical-op-parentheses
    -Wno-macro-redefined # clang's <float.h> defines NAN/INFINITY ahead of musl's <math.h>
    -Wno-missing-braces
    -Wno-parentheses
    -Wno-shift-op-parentheses
    -Wno-sign-compare
    -Wno-string-plus-int
    -Wno-unknown-pragmas
    -Wno-unused-but-set-variable
    -Wno-unused-function
    -Wno-unused-parameter
    -Wno-unused-variable
)
