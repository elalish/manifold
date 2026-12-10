# libc — minimal C runtime subset for wasm32-unknown-unknown.
#
# Independently buildable: a consumer can `add_subdirectory(libc)` from this
# repo without involving libm or libcxx.
#
# Provides: malloc/free/calloc/realloc/aligned_alloc + memcpy/memmove/memset/memcmp
# + abort + a discarding fprintf/vfprintf with stdin/stdout/stderr.
# Plus a synthetic in-wasm sbrk wrapping memory.grow.
# See README.md for symbol list, source provenance, and swap instructions.

set(
  WASM_CXX_SHIM_LIBC_SOURCES
  # dlmalloc engine + our wrapper + sbrk shim
  src/dlmalloc/dlmalloc.c
  src/dlmalloc/sbrk.c
  # musl mem*/str* (memcpy/memmove/memset/memcmp/strlen)
  src/musl/memcpy.c
  src/musl/memmove.c
  src/musl/memset.c
  src/musl/memcmp.c
  src/musl/strlen.c
  # abort as a wasm trap
  src/abort.c
  # stdin/stdout/stderr + fprintf/vfprintf that drop their output
  src/stdio.c
)

# malloc.c is #include'd from dlmalloc.c, not compiled directly. List it
# in the target so editors index it, but don't add it as a TU.
set_property(SOURCE src/dlmalloc/malloc.c PROPERTY HEADER_FILE_ONLY TRUE)
list(APPEND WASM_CXX_SHIM_LIBC_SOURCES src/dlmalloc/malloc.c)

add_library(wasm-cxx-shim-libc STATIC ${WASM_CXX_SHIM_LIBC_SOURCES})
add_library(wasm-cxx-shim::libc ALIAS wasm-cxx-shim-libc)

target_include_directories(
  wasm-cxx-shim-libc
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(
  wasm-cxx-shim-libc
  PRIVATE
    -Os
    # Don't let clang turn our memcpy back into a memcpy call (some clang
    # optimizations recognize hand-written memcpy patterns and substitute
    # the libc call, which is exactly what we're providing).
    -fno-builtin
    # dlmalloc relies on type-punning chunks via casts.
    -fno-strict-aliasing
    # Above this size in bytes, musl's mem* uses __builtin_memcpy/memset/etc
    # (which clang lowers to the wasm bulk-memory instruction). Below, the
    # inline byte/word loop is faster. 200 matches wasi-libc.
    -DBULK_MEMORY_THRESHOLD=200
    # Suppress dlmalloc's deliberately portable C; it triggers warnings
    # that reflect upstream conservatism, not bugs.
    -Wno-null-pointer-arithmetic
    -Wno-unused-but-set-variable
    -Wno-expansion-to-defined
    -Wno-pointer-sign
)
