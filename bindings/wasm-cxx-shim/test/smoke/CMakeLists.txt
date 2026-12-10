# test/smoke — end-to-end smoke test.
#
# Compiles smoke.cpp for wasm32-unknown-unknown using:
#   * the consumer's libc++ headers (auto-detected near the chosen clang)
#   * pca006132's __config_site override (support/include/) which
#     disables threads/filesystem/locale/etc. — without it, libc++
#     headers drag in symbols our shim doesn't and shouldn't ship
#   * libc/libm headers from this repo (for <stdio.h>, <math.h>, etc.)
# Links against the three shim components.
#
# Verifies the resulting .wasm has zero imports and produces the
# expected return value when run under Node.

# Built twice: at -Os like the other tests, and at -O0, where libc++
# keeps branches that -Os folds away and so references more of the
# runtime: every std::allocator deallocate names the sized aligned
# operator delete, and std::bind names the std::placeholders globals.
# A Debug consumer builds at -O0. The -O0 build also links
# support/libcxx-extras.cpp, compiled at -O0, which a consumer of
# manifold compiles too and which defines the placeholders.
foreach(_opt Os O0)
  if(_opt STREQUAL "Os")
    set(_sfx "")
    set(_extras_obj "")
  else()
    set(_sfx "_${_opt}")
    set(_extras_obj "${CMAKE_CURRENT_BINARY_DIR}/libcxx-extras${_sfx}.cpp.obj")
    add_custom_command(
      OUTPUT ${_extras_obj}
      COMMAND
        ${CMAKE_CXX_COMPILER} --target=wasm32-unknown-unknown -std=c++17
        -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -${_opt} -isystem
        ${CMAKE_SOURCE_DIR}/support/include -isystem
        ${WASM_CXX_SHIM_LIBCXX_HEADERS} -isystem
        ${CMAKE_SOURCE_DIR}/libm/include -isystem
        ${CMAKE_SOURCE_DIR}/libc/include -c
        ${CMAKE_SOURCE_DIR}/support/libcxx-extras.cpp -o ${_extras_obj} -MD -MF
        ${_extras_obj}.d
      DEPFILE ${_extras_obj}.d
      DEPENDS ${CMAKE_SOURCE_DIR}/support/libcxx-extras.cpp
      COMMENT "smoke: compiling libcxx-extras.cpp at -${_opt}"
      VERBATIM
    )
  endif()
  set(_smoke_obj "${CMAKE_CURRENT_BINARY_DIR}/smoke${_sfx}.cpp.obj")
  set(_smoke_wasm "${CMAKE_CURRENT_BINARY_DIR}/smoke${_sfx}.wasm")

  add_custom_command(
    OUTPUT ${_smoke_obj}
    COMMAND
      ${CMAKE_CXX_COMPILER} --target=wasm32-unknown-unknown -std=c++17
      -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -${_opt}
      # Include order matters:
      #   ours/__config_site override   ->  must beat libc++'s baked one
      #   libc++ headers                 ->  <vector>, <cmath>, <new>, etc.
      #   libm public headers            ->  <math.h> (libc++'s <cmath>
      #                                     does include_next <math.h>)
      #   libc public headers            ->  <stdio.h>, <stdlib.h>,
      #                                     <string.h>, <time.h>, etc.
      -isystem ${CMAKE_SOURCE_DIR}/support/include -isystem
      ${WASM_CXX_SHIM_LIBCXX_HEADERS} -isystem ${CMAKE_SOURCE_DIR}/libm/include
      -isystem ${CMAKE_SOURCE_DIR}/libc/include -c
      ${CMAKE_CURRENT_SOURCE_DIR}/smoke.cpp -o ${_smoke_obj} -MD -MF
      ${_smoke_obj}.d
    DEPFILE ${_smoke_obj}.d
    DEPENDS smoke.cpp
    COMMENT "smoke: compiling smoke.cpp at -${_opt} for wasm32-unknown-unknown"
    VERBATIM
  )

  add_custom_command(
    OUTPUT ${_smoke_wasm}
    # Link order: smoke object -> libcxx (operator new/delete) -> libc
    # (malloc/free/mem*) -> libm (fmod). wasm-ld resolves
    # left-to-right; libcxx's operator new pulls libc's malloc, so libc
    # must come after libcxx.
    COMMAND
      ${WASM_CXX_SHIM_WASM_LD} --no-entry --export=run ${_smoke_obj}
      ${_extras_obj} $<TARGET_FILE:wasm-cxx-shim-libcxx>
      $<TARGET_FILE:wasm-cxx-shim-libc> $<TARGET_FILE:wasm-cxx-shim-libm> -o
      ${_smoke_wasm}
    DEPENDS
      ${_smoke_obj}
      ${_extras_obj}
      wasm-cxx-shim-libc
      wasm-cxx-shim-libm
      wasm-cxx-shim-libcxx
    COMMENT "smoke: linking smoke${_sfx}.wasm"
    VERBATIM
  )

  add_custom_target(smoke${_sfx} ALL DEPENDS ${_smoke_wasm})

  add_test(
    NAME smoke${_sfx}_imports_check
    COMMAND
      bash ${CMAKE_CURRENT_SOURCE_DIR}/check-imports.sh
      ${WASM_OBJDUMP_EXECUTABLE} ${_smoke_wasm}
  )

  add_test(
    NAME smoke${_sfx}_run
    COMMAND
      ${NODE_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/run.mjs ${_smoke_wasm}
  )
endforeach()
