# test/malloc-check — the shim's malloc with foreign memory growth.
#
# Something else in the module (Rust's System allocator, for one) may
# call memory.grow between the shim's own sbrk calls. These tests do
# that with __builtin_wasm_memory_grow and check that malloc never hands
# out the other allocator's pages and keeps working above them. See
# malloc_check.cpp.

set(_malloc_check_obj "${CMAKE_CURRENT_BINARY_DIR}/malloc-check.cpp.obj")
set(_malloc_check_wasm "${CMAKE_CURRENT_BINARY_DIR}/malloc-check.wasm")

# Compiled as C++ for WCS_TEST registration, like libm-check.
add_custom_command(
  OUTPUT ${_malloc_check_obj}
  COMMAND
    ${CMAKE_CXX_COMPILER} --target=wasm32-unknown-unknown -std=c++17 -Os
    -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -isystem
    ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/include -isystem
    ${CMAKE_SOURCE_DIR}/libc/include -c
    ${CMAKE_CURRENT_SOURCE_DIR}/malloc_check.cpp -o ${_malloc_check_obj} -MD -MF
    ${_malloc_check_obj}.d
  DEPFILE ${_malloc_check_obj}.d
  DEPENDS malloc_check.cpp wasm-cxx-shim-test-harness
  COMMENT "malloc-check: compiling malloc_check.cpp"
  VERBATIM
)

add_custom_command(
  OUTPUT ${_malloc_check_wasm}
  COMMAND
    ${WASM_CXX_SHIM_WASM_LD} --no-entry --export=wcs_run_tests
    --export=wcs_log_buffer --export=wcs_log_size ${_malloc_check_obj}
    $<TARGET_FILE:wasm-cxx-shim-test-harness> $<TARGET_FILE:wasm-cxx-shim-libc>
    -o ${_malloc_check_wasm}
  DEPENDS ${_malloc_check_obj} wasm-cxx-shim-test-harness wasm-cxx-shim-libc
  COMMENT "malloc-check: linking malloc-check.wasm"
  VERBATIM
)

add_custom_target(malloc-check ALL DEPENDS ${_malloc_check_wasm})

add_test(
  NAME malloc_check_imports_check
  COMMAND
    bash ${CMAKE_SOURCE_DIR}/test/smoke/check-imports.sh
    ${WASM_OBJDUMP_EXECUTABLE} ${_malloc_check_wasm}
)

add_test(
  NAME malloc_check_run
  COMMAND
    ${NODE_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/run.mjs
    ${_malloc_check_wasm}
)
