# test/manifold-tests — manifold's GoogleTest-based test suite, running
# on wasm32-unknown-unknown via the wasm-test-harness.
#
# A slice of this repo's test/ files plus test/test_main.cpp (which
# defines `Options options;` and the helpers like ExpectMeshes /
# RelatedGL / CheckGL that the test files call), compiled against the
# gtest adapter, linked against manifold + the shim, and run via Node.
# ASSERTs and EXPECTs produce log lines via the harness's log buffer;
# the runner reports counts; exit status reflects pass/fail.
#
# test_main.cpp's `int main()` and filesystem-based fixture loading are
# under `#ifndef MANIFOLD_NO_FILESYSTEM`, and we compile with
# -DMANIFOLD_NO_FILESYSTEM=1, leaving just the helpers + Options. The
# wasm export is `wcs_run_tests` from the harness; the host invokes that
# directly instead of main().
#
# Adding a test file is an entry in `_manifold_test_files` below.

# Reuse the libcxx headers detection from the smoke test setup.
get_filename_component(_clang_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(_llvm_root "${_clang_dir}" DIRECTORY)
set(_libcxx_headers "${_llvm_root}/include/c++/v1")

# manifold's sources. test/manifold-link's call to
# wasm_cxx_shim_add_manifold() has added manifold by the time we get
# here, and its project() call put manifold_SOURCE_DIR in the cache.
set(_manifold_src "${manifold_SOURCE_DIR}")

# The manifold test files we compile + run in this build. Add more
# here as we extend coverage. test_main.cpp must be in the list — it
# provides Options, helpers, and (under MANIFOLD_NO_FILESYSTEM) stubs
# for the file-I/O symbols other tests reference.
set(
  _manifold_test_files
  ${_manifold_src}/test/test_main.cpp
  ${_manifold_src}/test/boolean_test.cpp
  ${_manifold_src}/test/boolean_complex_test.cpp
  ${_manifold_src}/test/cross_section_test.cpp
  ${_manifold_src}/test/manifoldc_test.cpp
  ${_manifold_src}/test/sdf_test.cpp
  ${_manifold_src}/test/smooth_test.cpp
)
# Skipped:
#   * hull_test.cpp, properties_test.cpp, samples_test.cpp — include
#     `samples.h` (the manifold/samples helper library), which we'd
#     have to pull in along with the sample-geometry sources.
#   * manifold_test.cpp — not tried with the current stubs. It was
#     left out when it relied on transitive `<set>`/`<thread>` includes,
#     and it now includes `<thread>` directly.
#   * polygon_test.cpp — TESTs registered dynamically via
#     RegisterPolygonTests, which loads from the polygons/ corpus
#     directory and is no-op'd under MANIFOLD_NO_IOSTREAM — file would
#     compile but contribute zero tests.
#   * context_test.cpp — includes <chrono> at file scope, which has
#     no stub here (include/ has a <thread> stand-in). Most of its
#     TESTs are `#if MANIFOLD_PAR == 1` anyway, so the serial-build
#     yield is small.

# Each test source compiles with:
#   * gtest-shim BEFORE real GoogleTest's include path so
#     `#include "gtest/gtest.h"` resolves to our adapter.
#   * harness <wcs-test.h> available.
#   * manifold's own test/ dir on the include path so test.h resolves.
#   * libc++ + shim public headers + __config_site override.
set(_test_objs)

set(
  _common_compile_flags
  --target=wasm32-unknown-unknown
  -std=c++17
  -Os
  -fno-exceptions
  -fno-rtti
  -nostdlib
  -nostdinc++
  -DMANIFOLD_NO_IOSTREAM=1
  -DMANIFOLD_NO_FILESYSTEM=1 # disables main()+filesystem fixture I/O in test_main.cpp
  -DMANIFOLD_PAR=-1 # serial backend; src/utils.h requires this
  -isystem
  ${CMAKE_SOURCE_DIR}/test/smoke/include # __config_site (shared with smoke + manifold-link)
  # Cross-test-dir reuse: pulls the <mutex> stub out of
  # test/manifold-link/include/ rather than duplicating it here. NOT a
  # CMake target dependency — just sharing a header file. If
  # test/manifold-link/ is ever moved or its include layout changes,
  # update this path. Keep these two test dirs together in any
  # restructuring audit.
  -isystem
  ${CMAKE_SOURCE_DIR}/test/manifold-link/include # <mutex> stub
  -isystem
  ${CMAKE_CURRENT_SOURCE_DIR}/include # <thread>, <iostream> stand-ins (tests only)
  -isystem
  ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/adapters/gtest # gtest-shim
  -isystem
  ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/include # <wcs-test.h>
  -isystem
  ${_libcxx_headers}
  -isystem
  ${CMAKE_SOURCE_DIR}/libm/include
  -isystem
  ${CMAKE_SOURCE_DIR}/libc/include
  -I
  ${_manifold_src}/include
  -I
  ${_manifold_src}/bindings/c/include # for manifold/manifoldc.h
  -I
  ${_manifold_src}/test # for test.h
  -I
  ${_manifold_src}/src # for src/utils.h
  -I
  ${manifold_BINARY_DIR}/include # for generated headers
)

# Compile each manifold test source.
foreach(_src IN LISTS _manifold_test_files)
  get_filename_component(_src_basename "${_src}" NAME_WE)
  set(_obj "${CMAKE_CURRENT_BINARY_DIR}/${_src_basename}.cpp.obj")
  add_custom_command(
    OUTPUT ${_obj}
    COMMAND
      ${CMAKE_CXX_COMPILER} ${_common_compile_flags} -c ${_src} -o ${_obj} -MD
      -MF ${_obj}.d
    DEPFILE ${_obj}.d
    DEPENDS ${_src} wasm-cxx-shim-test-harness
    COMMENT "manifold-tests: compiling ${_src_basename}.cpp"
    VERBATIM
  )
  list(APPEND _test_objs ${_obj})
endforeach()

# Link the wasm: test objects + harness + libcxx-extras + manifold +
# shim libs. Export wcs_run_tests / wcs_log_buffer /
# wcs_log_size for the Node runner.
set(_tests_wasm "${CMAKE_CURRENT_BINARY_DIR}/manifold-tests.wasm")
set(
  _libcxx_extras_obj_for_tests
  "${CMAKE_BINARY_DIR}/test/manifold-link/libcxx-extras.cpp.obj"
)

add_custom_command(
  OUTPUT ${_tests_wasm}
  COMMAND
    ${WASM_CXX_SHIM_WASM_LD} --no-entry --export=wcs_run_tests
    --export=wcs_log_buffer --export=wcs_log_size ${_test_objs}
    ${_libcxx_extras_obj_for_tests} $<TARGET_FILE:wasm-cxx-shim-test-harness>
    $<TARGET_FILE:manifoldc> $<TARGET_FILE:manifold>
    $<TARGET_FILE:wasm-cxx-shim-libcxx> $<TARGET_FILE:wasm-cxx-shim-libc>
    $<TARGET_FILE:wasm-cxx-shim-libm> -o ${_tests_wasm}
  DEPENDS
    ${_test_objs}
    ${_libcxx_extras_obj_for_tests}
    wasm-cxx-shim-test-harness
    manifoldc
    manifold
    wasm-cxx-shim-libc
    wasm-cxx-shim-libm
    wasm-cxx-shim-libcxx
  COMMENT "manifold-tests: linking manifold-tests.wasm"
  VERBATIM
)

add_custom_target(manifold-tests ALL DEPENDS ${_tests_wasm})

# Imports check: assert manifold-tests.wasm has no Import section,
# mirroring the smoke + manifold-link probe checks. The headline
# property of this project (zero unexpected imports) belongs on every
# wasm we ship, not just the lightweight ones — a future libcxx-extras
# extension could pull in a stray symbol that gets surfaced as an
# import, and we'd want CI to catch it here.
add_test(
  NAME manifold_tests_imports_check
  COMMAND
    bash ${CMAKE_SOURCE_DIR}/test/smoke/check-imports.sh
    ${WASM_OBJDUMP_EXECUTABLE} ${_tests_wasm}
)

# Test runner: `node tools/wasm-test-harness/run.mjs <wasm>`.
add_test(
  NAME manifold_tests_run
  COMMAND
    ${NODE_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/run.mjs
    ${_tests_wasm}
)

# ---- gtest adapter self-check ----
#
# Same flags and harness as the manifold tests, without manifold.
# Every FailAdapter test in gtest_adapter_check.cpp must fail and every
# other test must pass, checked by name.
set(_adapter_obj "${CMAKE_CURRENT_BINARY_DIR}/gtest_adapter_check.cpp.obj")
set(_adapter_wasm "${CMAKE_CURRENT_BINARY_DIR}/gtest-adapter-check.wasm")
add_custom_command(
  OUTPUT ${_adapter_obj}
  COMMAND
    ${CMAKE_CXX_COMPILER} ${_common_compile_flags} -c
    ${CMAKE_CURRENT_SOURCE_DIR}/gtest_adapter_check.cpp -o ${_adapter_obj} -MD
    -MF ${_adapter_obj}.d
  DEPFILE ${_adapter_obj}.d
  DEPENDS gtest_adapter_check.cpp
  COMMENT "manifold-tests: compiling gtest_adapter_check.cpp"
  VERBATIM
)
add_custom_command(
  OUTPUT ${_adapter_wasm}
  COMMAND
    ${WASM_CXX_SHIM_WASM_LD} --no-entry --export=wcs_run_tests
    --export=wcs_log_buffer --export=wcs_log_size ${_adapter_obj}
    $<TARGET_FILE:wasm-cxx-shim-test-harness> $<TARGET_FILE:wasm-cxx-shim-libc>
    -o ${_adapter_wasm}
  DEPENDS ${_adapter_obj} wasm-cxx-shim-test-harness wasm-cxx-shim-libc
  COMMENT "manifold-tests: linking gtest-adapter-check.wasm"
  VERBATIM
)
add_custom_target(gtest-adapter-check ALL DEPENDS ${_adapter_wasm})

add_test(
  NAME gtest_adapter_check
  COMMAND
    ${NODE_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/wasm-test-harness/run.mjs
    --expect-fail-suite=FailAdapter ${_adapter_wasm}
)
