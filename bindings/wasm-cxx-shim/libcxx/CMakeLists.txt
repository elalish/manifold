# libcxx — C++ runtime subset for wasm32-unknown-unknown.
#
# Independently buildable. Provides ABI symbols (libc++abi territory)
# and runtime support (libc++ territory) needed to link C++ code that
# uses standard library types.
#
# Only the symbols LLVM does NOT ship for wasm32-unknown-unknown live
# here. Consumers' libc++ headers + 4 libc++ source TUs (bind.cpp /
# hash.cpp / memory.cpp / new_helpers.cpp from their LLVM tree) provide
# the rest.
#
# See README.md for the symbol list, ABI mangling reference, and the
# `__cxa_throw` policy.

set(
  WASM_CXX_SHIM_LIBCXX_SOURCES
  src/cxa.cpp # __cxa_atexit, __cxa_pure_virtual,
  # __cxa_throw (trap stub), __dso_handle
  src/operator_new_delete.cpp # 4 operator new + 3 operator delete
  src/verbose_abort.cpp # std::__1::__libcpp_verbose_abort
  src/exception.cpp # std::exception::~exception() + key fns
  src/stubs.cpp # std::__next_prime for unordered containers
)

add_library(wasm-cxx-shim-libcxx STATIC ${WASM_CXX_SHIM_LIBCXX_SOURCES})
add_library(wasm-cxx-shim::libcxx ALIAS wasm-cxx-shim-libcxx)

target_compile_options(
  wasm-cxx-shim-libcxx
  PRIVATE -Os -std=c++17 -fno-exceptions -fno-rtti
)
