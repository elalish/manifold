# test/negative-link — assert that calling unimplemented libc functions
# produces a link-time error.
#
# This is a NEGATIVE test: success means the build deliberately fails.
# The shim claims that calling fopen / system / clock_gettime / open /
# read / etc. yields a link error. The source declares all of them, so
# it must compile, and every one must show up as undefined at link
# time. A compile error fails the test.
#
# What it catches: someone accidentally adding an implementation for
# an out-of-scope function. Without this test, that regression would
# slip into a release and a downstream consumer would be the one to
# notice their wasm now has a syscall they didn't expect.

add_test(
  NAME negative_link_unimplemented
  COMMAND
    bash ${CMAKE_CURRENT_SOURCE_DIR}/expect-link-failure.sh ${CMAKE_C_COMPILER}
    ${WASM_CXX_SHIM_WASM_LD} ${CMAKE_CURRENT_SOURCE_DIR}/uses_unimplemented.c
    ${CMAKE_SOURCE_DIR}/libc/include $<TARGET_FILE:wasm-cxx-shim-libc>
)

# The test itself doesn't produce a wasm artifact (its happy path is
# link-failure), so no add_custom_target and no Node runner.

# The script must not pass when the source fails to compile, since then
# the link it exists to test never runs.
add_test(
  NAME negative_link_compile_failure_fails
  COMMAND
    bash ${CMAKE_CURRENT_SOURCE_DIR}/expect-compile-failure-reported.sh
    ${CMAKE_C_COMPILER} ${WASM_CXX_SHIM_WASM_LD}
    ${CMAKE_CURRENT_SOURCE_DIR}/does_not_compile.c
    ${CMAKE_SOURCE_DIR}/libc/include $<TARGET_FILE:wasm-cxx-shim-libc>
)
