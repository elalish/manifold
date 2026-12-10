# cmake/WasmCxxShimManifold.cmake
#
# Adds manifold to a wasm32-unknown-unknown build on top of
# wasm-cxx-shim. It sets manifold's CMake options and the compile
# flags a shim build needs, then adds the manifold source tree this
# file lives in (three directories up: cmake/ -> wasm-cxx-shim/ ->
# bindings/ -> the repo root).
#
# Usage, from a CMake project that uses the shim's toolchain file:
#
#     include(<shim>/cmake/WasmCxxShimManifold.cmake)
#     wasm_cxx_shim_add_manifold()
#
# To build a different manifold tree (for example a packaged copy of
# the source), set FETCHCONTENT_SOURCE_DIR_MANIFOLD to it.
#
# After the call, the `manifold` and `manifoldc` targets exist, built
# with MANIFOLD_NO_IOSTREAM=ON, MANIFOLD_PAR=OFF, MANIFOLD_TEST=OFF and
# no bindings other than C. The call also adds ambient compile options
# (-fno-exceptions, -fno-rtti, -nostdlib, -nostdinc++), which apply to
# every target added after it in the same directory scope.
#
# The caller is responsible for:
#   * the `-isystem` chain: `support/include` (the `__config_site`
#     override and the `<mutex>` and `<memory>` stubs), the libc++
#     headers, and the shim's libm and libc include paths;
#   * compiling `support/libcxx-extras.cpp` (or an equivalent) into the
#     link;
#   * the final `wasm-ld` invocation with `--no-entry --export=...`.
#
# test/manifold-tests/CMakeLists.txt is a worked example.

include_guard(GLOBAL)

function(wasm_cxx_shim_add_manifold)
  if(ARGN)
    message(
      FATAL_ERROR
      "wasm_cxx_shim_add_manifold: unexpected arguments: ${ARGN}"
    )
  endif()

  get_filename_component(
    _wasm_cxx_shim_manifold_root
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../.."
    REALPATH
  )

  # A copy of the shim outside manifold's tree has no manifold three
  # levels up. Say so here instead of adding whatever directory is there.
  if(
    NOT FETCHCONTENT_SOURCE_DIR_MANIFOLD
    AND NOT EXISTS "${_wasm_cxx_shim_manifold_root}/include/manifold/manifold.h"
  )
    message(
      FATAL_ERROR
      "wasm_cxx_shim_add_manifold: ${_wasm_cxx_shim_manifold_root} is not "
      "a manifold source tree. Set FETCHCONTENT_SOURCE_DIR_MANIFOLD to one."
    )
  endif()

  include(FetchContent)
  FetchContent_Declare(manifold SOURCE_DIR "${_wasm_cxx_shim_manifold_root}")

  # MANIFOLD_NO_IOSTREAM=ON is the load-bearing one: manifold turns it
  # into PUBLIC MANIFOLD_NO_IOSTREAM / MANIFOLD_NO_FILESYSTEM defines.
  set(MANIFOLD_NO_IOSTREAM ON CACHE BOOL "" FORCE)
  set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
  set(MANIFOLD_CBIND ON CACHE BOOL "" FORCE)
  set(MANIFOLD_PYBIND OFF CACHE BOOL "" FORCE)
  set(MANIFOLD_JSBIND OFF CACHE BOOL "" FORCE)
  set(MANIFOLD_PAR OFF CACHE BOOL "" FORCE)
  set(MANIFOLD_DEBUG OFF CACHE BOOL "" FORCE)

  # No shared libraries on wasm32-unknown-unknown. manifold defaults
  # BUILD_SHARED_LIBS to ON, and CMake warns about every SHARED library.
  set(BUILD_SHARED_LIBS OFF)

  # With CMAKE_EXPORT_COMPILE_COMMANDS on, manifold copies the compiler's
  # implicit include directories into CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES.
  # That puts clang's resource dir ahead of the -isystem chain, so its
  # <stddef.h> shadows libc++'s and <cstddef> fails. Clearing the list
  # here only affects manifold, since this is function scope.
  set(CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES "")

  add_compile_options(-fno-exceptions -fno-rtti -nostdlib -nostdinc++)

  FetchContent_MakeAvailable(manifold)
endfunction()
