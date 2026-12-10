# tools/wasm-test-harness/test — self-test for the harness itself.
#
# Builds a tiny wasm from self_test.cpp (C-flavored C++, no libc++)
# against the harness library + libc and runs it under a custom Node
# runner that asserts the harness's pass/fail counts and specific log
# output (assertion counts within a test, REQUIRE's early return).
# The test deliberately includes failing assertions.

set(_self_obj "${CMAKE_CURRENT_BINARY_DIR}/harness-self-test.cpp.obj")
set(_self_wasm "${CMAKE_CURRENT_BINARY_DIR}/harness-self-test.wasm")

# C++ rather than C: WCS_TEST's static-initializer registration needs
# C++ dynamic initialization. -nostdinc++ means we don't pull libc++
# (the test source includes only <wcs-test.h>).
add_custom_command(
  OUTPUT ${_self_obj}
  COMMAND
    ${CMAKE_CXX_COMPILER} --target=wasm32-unknown-unknown -std=c++17 -Os
    -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -isystem
    ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/include -isystem
    ${CMAKE_SOURCE_DIR}/libc/include -c
    ${CMAKE_CURRENT_SOURCE_DIR}/self_test.cpp -o ${_self_obj} -MD -MF
    ${_self_obj}.d
  DEPFILE ${_self_obj}.d
  DEPENDS self_test.cpp wasm-cxx-shim-test-harness # for the include header
  COMMENT "harness self-test: compiling self_test.cpp"
  VERBATIM
)

add_custom_command(
  OUTPUT ${_self_wasm}
  COMMAND
    ${WASM_CXX_SHIM_WASM_LD} --no-entry --export=wcs_run_tests
    --export=wcs_log_buffer --export=wcs_log_size ${_self_obj}
    $<TARGET_FILE:wasm-cxx-shim-test-harness> $<TARGET_FILE:wasm-cxx-shim-libc>
    -o ${_self_wasm}
  DEPENDS ${_self_obj} wasm-cxx-shim-test-harness wasm-cxx-shim-libc
  COMMENT "harness self-test: linking harness-self-test.wasm"
  VERBATIM
)

add_custom_target(
  wasm-cxx-shim-test-harness-self-test
  ALL
  DEPENDS ${_self_wasm}
)

add_test(
  NAME wasm_test_harness_self_test
  COMMAND ${NODE_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run.mjs ${_self_wasm}
)
