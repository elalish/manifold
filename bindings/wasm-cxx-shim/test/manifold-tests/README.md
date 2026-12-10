# test/manifold-tests - manifold's own test suite, on the shim

Runs a slice of this repo's GoogleTest suite (`test/`) on the shim
under Node. Validates the full stack (libc + libm + libcxx +
libcxx-extras + manifold) with manifold's own tests, not just a probe.

It runs six test files. Three of their tests cannot do what their
names say here:

- `CrossSection.ConcurrentConstAccessorsAreRaceFree` and
  `CrossSection.ConcurrentInformationAndMaterialization`: the
  `<thread>` stand-in (see below) runs each "thread" to completion in
  turn, so they exercise the code serially and cannot catch a race.
- `CBIND.meshgl_options_short_size_aborts`: its `EXPECT_DEATH` checks
  are no-ops in the gtest adapter (wasm has no child process to die),
  so it passes without testing anything.

| File | Surface |
|---|---|
| `test/boolean_test.cpp`         | 3D Boolean ops (union, difference, intersect, Minkowski, ...) |
| `test/boolean_complex_test.cpp` | Complex Boolean fixtures (gear permutations, sphere/cube unions, ...) |
| `test/cross_section_test.cpp`   | 2D ops via manifold's boolean2 engine (offset, hull, fill rules, decompose) |
| `test/manifoldc_test.cpp`       | C-ABI bindings (CSG ops, transforms, level set) |
| `test/sdf_test.cpp`             | Signed distance fields → marching cubes; libm-heavy |
| `test/smooth_test.cpp`          | Surface smoothing (Csaszar, mirrored, gyroid, ...) |

## What this exercises

- manifold's `test/test_main.cpp` compiled directly (not vendored),
  with `MANIFOLD_NO_FILESYSTEM=1` ifdef'ing out the `main()` and
  filesystem-based fixture I/O. Provides `Options options;` and the
  helpers (`ExpectMeshes`, `RelatedGL`, `CheckGL`, `CheckStrictly`,
  `CubeSTL`, `CubeUV`, ...) that consumer test files call.
- The test files compiled against the gtest-shim adapter
  at `tools/wasm-test-harness/adapters/gtest/` — `TEST(...)`,
  `EXPECT_*`, and `ASSERT_*` macros expand to `WCS_*` calls in the
  harness.
- `libm_from_manifold_math.cpp` defines the C `sin`, `cos`, `tan`,
  `asin` and `atan2` the test files call on top of `manifold::math`.
  The shim's libm leaves them out, because manifold's library code
  uses `manifold::math` instead.
- `wasm-test-harness` library (C only): registry of registered tests,
  log buffer, runner that walks the registry and reports counts via
  the `wcs_run_tests` export.
- Node ESM runner at `tools/wasm-test-harness/run.mjs` that loads the
  wasm, calls `wcs_run_tests()`, prints the captured log, and exits
  nonzero if any test failed or none ran.
- `gtest_adapter_check.cpp` checks the adapter itself: each macro has a
  `PassAdapter` test that must pass and a `FailAdapter` test that must
  fail (`run.mjs --expect-fail-suite=FailAdapter`, checked by name), so
  a macro that stops failing on bad input, or is inverted, is caught.

## How it's wired

```
                              (consumer test)
                       boolean_test.cpp
                              │
              #include "gtest/gtest.h"
                              │
                              ▼
        adapters/gtest/gtest/gtest.h   (adapter, on -isystem first)
                              │
                       maps to WCS_* macros
                              │
                              ▼
                   include/wcs-test.h    (harness primitives)
                              │
                              ▼
           src/harness.c     (registry + runner + log buffer)
                              │
                              ▼
           wcs_run_tests()   (wasm export, called from Node)
```

The adapter is the only `gtest/gtest.h` on the include path (manifold
is built with `MANIFOLD_TEST=OFF`, so it never fetches GoogleTest), so
`#include "gtest/gtest.h"` resolves to it. Test sources
compile unmodified.

## Adding more test files

Append the manifold test source path to `_manifold_test_files` in
`CMakeLists.txt`:

```cmake
set(_manifold_test_files
    ${_manifold_src}/test/test_main.cpp
    ${_manifold_src}/test/boolean_test.cpp
    ${_manifold_src}/test/boolean_complex_test.cpp
    ${_manifold_src}/test/cross_section_test.cpp
    # ... existing entries ...
    ${_manifold_src}/test/your_new_test.cpp   # <- add new ones here
)
```

Things that may need extending when you do:

- **The gtest-shim** at `tools/wasm-test-harness/adapters/gtest/` — if
  the new test file uses macros the adapter doesn't translate yet
  (test fixtures, parameterized tests, custom matchers), extend the
  adapter or rewrite the test. Things explicitly NOT supported today:
  `TEST_F`, `TEST_P`, `EXPECT_THAT`, GMock. `EXPECT_DEATH` compiles but
  checks nothing.
- **The libcxx-extras object** at `support/libcxx-extras.cpp`
  — new tests may exercise `<memory>` / `<new>` paths that need
  additional libc++ source-file symbols.
- **`samples` library**: tests that include `samples.h` (e.g.,
  `hull_test.cpp`, `properties_test.cpp`, `samples_test.cpp`) need the
  manifold/samples helper library + sample-geometry sources wired in.
  Manifold gates `samples` on `MANIFOLD_TEST=ON` which we have OFF, so
  it's not currently built.
- **`manifold_test.cpp`** was left out when it relied on transitive
  `<set>`/`<thread>` includes. It now includes `<thread>` directly and
  has not been tried with the current stubs (see the skip list in
  `CMakeLists.txt`).

## Test-only stand-in headers

`include/` here is on the include path for these tests only, ahead of
libc++:

- `thread` — a `std::thread` that runs its function in `join()` (or
  `detach()`, or its destructor), plus a no-op `std::this_thread::yield()`.
  `cross_section_test.cpp` starts threads in a test gated only on
  `#ifndef __EMSCRIPTEN__`, and with `_LIBCPP_HAS_THREADS=0` libc++
  declares no `std::thread`.
- `iostream` — real gtest.h pulls in `<iostream>`, and manifold's tests
  use `std::cerr` from it. With libc++'s localization off there is no
  usable stream, so this declares discarding `cerr` / `cout` / `clog` /
  `endl` / `flush` in libc++'s namespace. With localization on it
  forwards to the real header.

## Iostream/filesystem stripping

manifold is built with `MANIFOLD_NO_IOSTREAM=ON` (set by
`wasm_cxx_shim_add_manifold()`), and the test sources are compiled with
`-DMANIFOLD_NO_IOSTREAM=1 -DMANIFOLD_NO_FILESYSTEM=1`. That strips the
iostream- and filesystem-using bits from manifold's library code and
from `test/test_main.cpp`'s fixture helpers. See "Build settings"
below.

## Build & run

```sh
# Configure (the wasm32 preset builds manifold)
cmake --preset wasm32

# Build
cmake --build --preset wasm32 --target manifold-tests

# Run via ctest
ctest --preset wasm32 -R manifold_tests --output-on-failure

# Or directly via the harness runner (more verbose output)
node tools/wasm-test-harness/run.mjs \
    build/wasm32/test/manifold-tests/manifold-tests.wasm
```

Expected output ends with `wasm-test-harness: N passed, 0 failed, N total`.

## Why this exists

manifold's own tests exercise the whole library, so a change to manifold that needs something the shim
does not provide, or that the shim gets wrong, fails here.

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

The compile also uses the files under [`../../support/`](../../support/):
the `__config_site` override, the `<mutex>` and `<memory>` stubs, and
`libcxx-extras.cpp`. See its README.

## Triage for a new missing symbol

`wasm-ld --warn-unresolved-symbols` lists them. By name pattern:

- `_Z*` C++ mangled -> `libcxx/src/stubs.cpp`, or `support/libcxx-extras.cpp`
                       if it comes from a libc++ source file
- `__cxa_*`         -> `libcxx/src/cxa.cpp`
- a libm name       -> `libm_from_manifold_math.cpp` if manifold::math
                       has it, else `test/test-libm/` if only the
                       tests call it, else `libm/`. Both are vendored
                       from the same wasi-libc commit
                       (`scripts/fetch-libm-sources.sh`). A new call from
                       manifold's library code to an inexact function
                       (`sin`, `pow`, ...) is a bug on manifold's side.
- a POSIX/C name    -> `libc/`, but pause first: most POSIX APIs are
                       out of scope for the shim, and the right answer
                       may be a change on manifold's side. Check the
                       README's Scope and Non-goals.
