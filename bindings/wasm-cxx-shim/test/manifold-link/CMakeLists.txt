# test/manifold-link - link this repo's manifold against the shim.
#
# Proves that manifold builds and links against the shim with zero
# unexpected wasm imports, and that a C program calling manifold's C
# API runs under Node. Opt-in via -DWASM_CXX_SHIM_BUILD_MANIFOLD_LINK=ON
# (the wasm32 preset turns it on), since building manifold takes
# minutes.
#
# Uses the wasm_cxx_shim_add_manifold() helper for manifold's options
# and base compile flags. This file adds the shim-side pieces: the
# `__config_site` override, the `<mutex>` and `<memory>` stubs and the
# libc++ headers location.

# Load the helper. (When this CMakeLists is consumed via the parent
# project's add_subdirectory, find_package isn't in play; include it
# directly from the source tree.)
include(${CMAKE_SOURCE_DIR}/cmake/WasmCxxShimManifold.cmake)

# Reuse the smoke test's libc++ header detection.
get_filename_component(_clang_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(_llvm_root "${_clang_dir}" DIRECTORY)
set(_libcxx_headers_for_manifold "${_llvm_root}/include/c++/v1")
if(NOT EXISTS "${_libcxx_headers_for_manifold}/vector")
  message(
    FATAL_ERROR
    "manifold-link: libc++ headers not found at ${_libcxx_headers_for_manifold}."
  )
endif()

# `-isystem` chain — caller responsibility per the helper's docstring.
# Each `-isystem PATH` pair MUST be wrapped in `SHELL:` or CMake's
# compile-flag deduplication collapses repeat `-isystem` flags
# together (only the first path is recognized; the rest are treated
# as linker inputs and produce "input unused" warnings — confusing
# because the build still attempts to compile but with the wrong
# search path).
add_compile_options(
  "SHELL:-isystem ${CMAKE_SOURCE_DIR}/test/smoke/include" # __config_site override
  "SHELL:-isystem ${CMAKE_SOURCE_DIR}/test/manifold-link/include" # <mutex> stub etc.
  "SHELL:-isystem ${_libcxx_headers_for_manifold}"
  "SHELL:-isystem ${CMAKE_SOURCE_DIR}/libm/include"
  "SHELL:-isystem ${CMAKE_SOURCE_DIR}/libc/include"
)

# manifold's options + base compile flags, then manifold itself.
wasm_cxx_shim_add_manifold()

# ---- Probe: tiny C TU calling manifold's C API ----

set(_probe_obj "${CMAKE_CURRENT_BINARY_DIR}/probe.c.obj")
set(_libcxx_extras_obj "${CMAKE_CURRENT_BINARY_DIR}/libcxx-extras.cpp.obj")
set(_probe_wasm "${CMAKE_CURRENT_BINARY_DIR}/manifold-link-probe.wasm")

# Compile libcxx-extras.cpp — the libc++ src/memory.cpp + new_helpers.cpp
# stubs that manifold needs (shared_ptr machinery + std::nothrow).
# Scoped to this test, NOT part of the main libcxx component. See the
# file's preamble for the why.
add_custom_command(
  OUTPUT ${_libcxx_extras_obj}
  COMMAND
    ${CMAKE_CXX_COMPILER} --target=wasm32-unknown-unknown -std=c++17 -Os
    -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -isystem
    ${CMAKE_SOURCE_DIR}/test/smoke/include -isystem
    ${CMAKE_SOURCE_DIR}/test/manifold-link/include -isystem
    ${_libcxx_headers_for_manifold} -isystem ${CMAKE_SOURCE_DIR}/libm/include
    -isystem ${CMAKE_SOURCE_DIR}/libc/include -c
    ${CMAKE_CURRENT_SOURCE_DIR}/libcxx-extras.cpp -o ${_libcxx_extras_obj}
  DEPENDS libcxx-extras.cpp
  COMMENT "manifold-link: compiling libcxx-extras.cpp"
  VERBATIM
)

add_custom_command(
  OUTPUT ${_probe_obj}
  COMMAND
    ${CMAKE_C_COMPILER} --target=wasm32-unknown-unknown -Os -nostdlib -isystem
    ${manifold_SOURCE_DIR}/bindings/c/include -isystem
    ${CMAKE_SOURCE_DIR}/libc/include -c ${CMAKE_CURRENT_SOURCE_DIR}/probe.c -o
    ${_probe_obj}
  DEPENDS probe.c
  COMMENT "manifold-link: compiling probe.c"
  VERBATIM
)

# Link the probe against manifold's C API (`manifoldc`), manifold and
# the shim.
add_custom_command(
  OUTPUT ${_probe_wasm}
  COMMAND
    ${WASM_CXX_SHIM_WASM_LD} --no-entry --export=probe_run ${_probe_obj}
    ${_libcxx_extras_obj} $<TARGET_FILE:manifoldc> $<TARGET_FILE:manifold>
    $<TARGET_FILE:wasm-cxx-shim-libcxx> $<TARGET_FILE:wasm-cxx-shim-libc>
    $<TARGET_FILE:wasm-cxx-shim-libm> -o ${_probe_wasm}
  DEPENDS
    ${_probe_obj}
    ${_libcxx_extras_obj}
    manifoldc
    manifold
    wasm-cxx-shim-libc
    wasm-cxx-shim-libm
    wasm-cxx-shim-libcxx
  COMMENT "manifold-link: linking probe.wasm"
  VERBATIM
)

add_custom_target(manifold-link-probe ALL DEPENDS ${_probe_wasm})

# ---- Tests ----

add_test(
  NAME manifold_link_imports_check
  COMMAND
    bash ${CMAKE_SOURCE_DIR}/test/smoke/check-imports.sh
    ${WASM_OBJDUMP_EXECUTABLE} ${_probe_wasm}
)

add_test(
  NAME manifold_link_run
  COMMAND ${NODE_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run.mjs ${_probe_wasm}
)
