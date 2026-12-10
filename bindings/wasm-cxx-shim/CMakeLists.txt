# wasm-cxx-shim - top-level CMake.
#
# Builds the three independent components (libc, libm, libcxx) and,
# when asked, their tests. Consumers link the archives from the build
# tree. Each component's CMakeLists has no dependency on the others, so
# a consumer that wants only one can `add_subdirectory()` it alone.

cmake_minimum_required(VERSION 3.25)
project(
  wasm-cxx-shim
  DESCRIPTION "Minimal C/C++ runtime shim for wasm32-unknown-unknown"
  LANGUAGES C CXX
)

# The __config_site override uses LLVM 20's numeric _LIBCPP_HAS_* macros,
# which older libc++ headers misread. libc++ 20.1.2's headers also pull in
# the locale API with localization off, which the shim leaves out. 20.1.8
# is the oldest release known to work, so stop here rather than fail
# later with libc++ errors.
if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 20.1.8)
  message(
    FATAL_ERROR
    "wasm-cxx-shim needs clang 20.1.8 or later, found ${CMAKE_CXX_COMPILER_VERSION} "
    "at ${CMAKE_CXX_COMPILER}. Set WASM_CXX_SHIM_LLVM_BIN_DIR to the bin dir of a newer LLVM."
  )
endif()

# Always emit compile_commands.json so LSPs (clangd, ccls) get the right
# target triple and headers. Without this, an LSP using Apple clang at the
# default target won't recognize __builtin_wasm_memory_grow etc.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Sanity-check the target. The `wasm32` toolchain file sets SYSTEM_NAME=Generic
# and SYSTEM_PROCESSOR=wasm32; that's the expected configuration. Anything
# else (a host-targeted Darwin/Linux/Windows build) is almost certainly a
# mistake — warn loudly so the misconfiguration doesn't reach a confusing
# downstream link error.
if(
  NOT
    (
      CMAKE_SYSTEM_NAME STREQUAL "Generic"
      AND CMAKE_SYSTEM_PROCESSOR STREQUAL "wasm32"
    )
)
  message(
    WARNING
    "wasm-cxx-shim is intended for wasm32-unknown-unknown targets. "
    "You appear to be configuring for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}. "
    "Pass -DCMAKE_TOOLCHAIN_FILE=${CMAKE_SOURCE_DIR}/cmake/toolchain-wasm32.cmake "
    "or use the `wasm32` preset (cmake --preset wasm32)."
  )
endif()

option(WASM_CXX_SHIM_BUILD_TESTS "Build the shim's own tests" OFF)
# Builds this repo's manifold for wasm32 and runs its link test and gtest
# slice. It builds all of manifold, so off by default. The wasm32
# preset turns it on. See test/manifold-tests/README.md.
option(
  WASM_CXX_SHIM_BUILD_MANIFOLD_LINK
  "Build and test this repo's manifold against the shim"
  OFF
)

add_subdirectory(libc)
add_subdirectory(libm)
add_subdirectory(libcxx)

# enable_testing() before any subdirectory that calls add_test() — the
# harness self-tests under tools/wasm-test-harness/test/ register ctest
# entries and would be silently dropped if testing weren't enabled
# beforehand.
if(WASM_CXX_SHIM_BUILD_TESTS OR WASM_CXX_SHIM_BUILD_MANIFOLD_LINK)
  enable_testing()
  # The tests run their wasms under Node and check imports with wabt's
  # wasm-objdump. Required, so a missing tool fails the configure
  # instead of quietly dropping the tests that need it.
  find_program(NODE_EXECUTABLE NAMES node nodejs REQUIRED)
  find_program(WASM_OBJDUMP_EXECUTABLE wasm-objdump REQUIRED)
  # libc++ headers from the chosen clang's install
  # (${clang_dir}/../include/c++/v1), unless WASM_CXX_SHIM_LIBCXX_HEADERS
  # names another directory. Every test compile uses this one path.
  if(NOT WASM_CXX_SHIM_LIBCXX_HEADERS)
    get_filename_component(_clang_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_llvm_root "${_clang_dir}" DIRECTORY)
    set(WASM_CXX_SHIM_LIBCXX_HEADERS "${_llvm_root}/include/c++/v1")
  endif()
  if(NOT EXISTS "${WASM_CXX_SHIM_LIBCXX_HEADERS}/vector")
    message(
      FATAL_ERROR
      "Could not find libc++ headers near ${CMAKE_CXX_COMPILER}.\n"
      "Looked at: ${WASM_CXX_SHIM_LIBCXX_HEADERS}\n"
      "Set WASM_CXX_SHIM_LIBCXX_HEADERS to the directory that holds <vector>."
    )
  endif()
  message(
    STATUS
    "wasm-cxx-shim tests: libc++ headers at ${WASM_CXX_SHIM_LIBCXX_HEADERS}"
  )
  # The test harness, which libm-check, malloc-check and manifold-tests
  # link.
  add_subdirectory(tools/wasm-test-harness)
  # pow and tanh, which libm-check and manifold-tests link. Not shipped.
  add_subdirectory(test/test-libm)
endif()

if(WASM_CXX_SHIM_BUILD_TESTS)
  add_subdirectory(test/smoke)
  add_subdirectory(test/libm-check)
  add_subdirectory(test/malloc-check)
  add_subdirectory(test/negative-link)
endif()

if(WASM_CXX_SHIM_BUILD_MANIFOLD_LINK)
  add_subdirectory(test/manifold-tests)
endif()
