# test/libm-check — correctness probes for libm functions.
#
# Asserts that each shipped libm function, and the test-only pow, tanh
# and expm1 from test/test-libm/, returns the right value for
# representative inputs. Sanity, not IEEE-precision conformance:
# tolerances are fixed-eps (1e-12 for tight cases, 1e-10 where PI
# inexactness costs a few digits), not 4-ULP.
#
# Catches:
#   * regressions where a libm vendor bump changes a function's
#     behavior (e.g., ABI change, accuracy degradation),
#   * regressions where our compile-flag set (-fno-math-errno,
#     -fno-trapping-math, -ffp-contract=off) breaks something,
#   * link-time regressions where a function silently disappears
#     from the archive (the test wouldn't link).

set(_libm_check_obj "${CMAKE_CURRENT_BINARY_DIR}/libm-check.cpp.obj")
set(_libm_check_wasm "${CMAKE_CURRENT_BINARY_DIR}/libm-check.wasm")

# Compile as C++ (WCS_TEST static-initializer registration needs C++
# dynamic init). -nostdinc++ keeps libcxx out of the link.
add_custom_command(
  OUTPUT ${_libm_check_obj}
  COMMAND
    ${CMAKE_CXX_COMPILER} --target=wasm32-unknown-unknown -std=c++17 -Os
    -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -isystem
    ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/include -isystem
    ${CMAKE_SOURCE_DIR}/libm/include -isystem ${CMAKE_SOURCE_DIR}/libc/include
    -c ${CMAKE_CURRENT_SOURCE_DIR}/libm_check.cpp -o ${_libm_check_obj} -MD -MF
    ${_libm_check_obj}.d
  DEPFILE ${_libm_check_obj}.d
  DEPENDS libm_check.cpp wasm-cxx-shim-test-harness
  COMMENT "libm-check: compiling libm_check.cpp"
  VERBATIM
)

add_custom_command(
  OUTPUT ${_libm_check_wasm}
  COMMAND
    ${WASM_CXX_SHIM_WASM_LD} --no-entry --export=wcs_run_tests
    --export=wcs_log_buffer --export=wcs_log_size ${_libm_check_obj}
    $<TARGET_FILE:wasm-cxx-shim-test-harness>
    $<TARGET_FILE:wasm-cxx-shim-test-libm> $<TARGET_FILE:wasm-cxx-shim-libm>
    $<TARGET_FILE:wasm-cxx-shim-libc> -o ${_libm_check_wasm}
  DEPENDS
    ${_libm_check_obj}
    wasm-cxx-shim-test-harness
    wasm-cxx-shim-libm
    wasm-cxx-shim-test-libm
    wasm-cxx-shim-libc
  COMMENT "libm-check: linking libm-check.wasm"
  VERBATIM
)

add_custom_target(libm-check ALL DEPENDS ${_libm_check_wasm})

add_test(
  NAME libm_check_imports_check
  COMMAND
    bash ${CMAKE_SOURCE_DIR}/test/smoke/check-imports.sh
    ${WASM_OBJDUMP_EXECUTABLE} ${_libm_check_wasm}
)

add_test(
  NAME libm_check_run
  COMMAND
    ${NODE_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/run.mjs
    ${_libm_check_wasm}
)

# The shipped libm defines exactly the functions manifold's library code
# calls. pow, tanh and expm1 come from test/test-libm/ for the tests.
add_test(
  NAME libm_shipped_symbols
  COMMAND
    bash ${CMAKE_CURRENT_SOURCE_DIR}/check-shipped-symbols.sh ${CMAKE_NM}
    $<TARGET_FILE:wasm-cxx-shim-libm> fmax fmin fmod frexp ldexp nextafter
    remquo round scalbn
)
