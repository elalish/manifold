# test/manifold-link - link this repo's manifold against the shim

Proves that manifold's library and C API build and link against the
shim with zero unexpected wasm imports, and that they run. Not the
test suite: that is `test/manifold-tests/`.

## What this exercises

- manifold's library (`manifold`) and C API (`manifoldc`) from this
  checkout, compiled for `wasm32-unknown-unknown` by
  `wasm_cxx_shim_add_manifold()` (`cmake/WasmCxxShimManifold.cmake`).
- A tiny `probe.c` calling manifold's C API:
  `manifold_cube` -> `manifold_translate` -> `manifold_boolean(ADD)`
  -> `manifold_num_tri`.
- `manifold_link_imports_check`: the linked `.wasm` has no Import
  section (reuses `test/smoke/check-imports.sh`).
- `manifold_link_run`: Node runs `probe_run()` and asserts a positive
  triangle count.

If a link starts failing on a new symbol, that is the signal this test
exists to produce. Add the symbol to the right component (see the
triage list at the end), one addition at a time.

## Build and run

The `wasm32` preset turns this on (`WASM_CXX_SHIM_BUILD_MANIFOLD_LINK=ON`):

```sh
cmake --preset wasm32
cmake --build --preset wasm32 --target manifold-link-probe
ctest --preset wasm32 -R manifold_link
```

## Build settings

`wasm_cxx_shim_add_manifold()` sets `MANIFOLD_NO_IOSTREAM=ON`, which
makes manifold define `MANIFOLD_NO_IOSTREAM` and
`MANIFOLD_NO_FILESYSTEM` and drop its stream- and filesystem-using
API. It also sets `MANIFOLD_PAR=OFF` (no TBB, no threads),
`MANIFOLD_TEST=OFF` and turns off every binding but C.

The helper also clears `CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES` for
manifold. With `CMAKE_EXPORT_COMPILE_COMMANDS` on, manifold copies that
list into its standard include directories, which puts clang's
resource dir ahead of the `-isystem` chain and breaks libc++'s
`<cstddef>` -> `<stddef.h>` chain.

`libcxx-extras.cpp` provides the libc++ source-file symbols that the
main libcxx component intentionally doesn't ship: `std::nothrow`,
`std::__1::__shared_count::~__shared_count`,
`std::__1::__shared_weak_count::~__shared_weak_count` /
`__release_weak` / `lock` / `__get_deleter`, `bad_weak_ptr` key
functions, `std::align`, `std::__throw_system_error` as a trap
(reachable from `unique_lock` misuse), and an adapted port of
`std::pmr` (`get_default_resource` and friends, plus an
`unsynchronized_pool_resource` that serves every request from its
adhoc pool. `synchronized_pool_resource` and
`monotonic_buffer_resource` are not provided and fail to link). It is
scoped to this test, not part of the main libcxx component, which
stays free of `<memory>` / `<new>` includes so it does not depend on
libc++'s class layouts.

## Stub headers

Both live in `include/` and shadow libc++ via the -isystem chain.
Each addresses a header path that libc++ gates behind
`#if _LIBCPP_HAS_THREADS` (which the shim's `__config_site` sets to
0), but which manifold's source still references unconditionally.
With threads off, the stubbed operations are trivially correct.

- `include/mutex` — no-op `std::mutex` / `std::recursive_mutex` /
  `std::lock_guard` / `std::scoped_lock` / `std::unique_lock`.
  Referenced by manifold's `utils.h` and `impl.h`. Stub locks are
  no-ops (single-threaded code can't race).
- `include/memory` — `#include_next <memory>` plus stubs for the
  `std::atomic_load/store/exchange/is_lock_free(shared_ptr*)` free
  function family. Used by manifold for the
  `ExecutionContext` attached to `Manifold` via
  `std::shared_ptr<ExecutionContext> ctx_`. Stub versions are
  no-op-with-direct-copy.

A `MANIFOLD_NO_THREADS` build option in manifold that gated the
mutex and atomic `shared_ptr` uses out would make both stubs
unnecessary.

## Triage for a new missing symbol

`wasm-ld --warn-unresolved-symbols` lists them. By name pattern:

- `_Z*` C++ mangled -> `libcxx/src/stubs.cpp`, or `libcxx-extras.cpp`
                       if it comes from a libc++ source file
- `__cxa_*`         -> `libcxx/src/cxa.cpp`
- a libm name       -> `libm/`, vendored from the same wasi-libc commit
                       (`scripts/fetch-libm-sources.sh`)
- a POSIX/C name    -> `libc/`, but pause first: most POSIX APIs are
                       out of scope for the shim, and the right answer
                       may be a change on manifold's side. Check the
                       README's Scope and Non-goals.
