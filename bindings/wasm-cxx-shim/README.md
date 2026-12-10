# wasm-cxx-shim

A minimal C and C++ runtime shim, built with CMake, for the
`wasm32-unknown-unknown` Rust/Clang target.

`wasm32-unknown-unknown` ships with no libc, no libc++, no libc++abi,
which makes it impossible to link C++ code against it out of the box.
WASI SDK and Emscripten both fill the gap but bind you to their
respective platforms (WASI imports, JS shims). This project provides
the smaller, narrower thing you need to compile a self-contained C++
kernel and link it against `wasm-bindgen`-style wasm without dragging
in either ecosystem.

It lives in manifold's tree so that manifold can build and run on bare
wasm. CI builds this checkout's manifold against the shim, asserts
zero unexpected imports on every wasm it links, and runs a slice of
manifold's GoogleTest suite (boolean, SDF, cross-section, C API,
smoothing) under Node. It was developed as a standalone project at
[zmerlynn/wasm-cxx-shim](https://github.com/zmerlynn/wasm-cxx-shim)
and imported from its v0.8.0 tag.

## Scope

The first concrete consumer is manifold, through its Rust bindings on
`wasm32-unknown-unknown`, so consumers using `wasm-bindgen` (Bevy,
Leptos, Yew, etc.) can use it directly. Other CMake-based C++
libraries facing the same gap could use it too. But the scope grows by
demand: a symbol gets added when a real consumer reports it missing,
not proactively for completeness.

## Structure

The library is split into three buildable units that map onto the
underlying C/C++ runtime layers, so consumers can mix and match — pull in
only what they need, and replace any one with a better standalone if it
appears.

| Subdirectory | Provides | Replaces / equivalent |
|--------------|----------|------------------------|
| [`libc/`](libc/) | malloc/free, memcpy/memmove/memset | musl libc subset, `walloc` for the allocator side |
| [`libm/`](libm/) | fmod, remquo, round, ldexp, etc.: the 9 exact functions manifold's core calls ([`test/test-libm/`](test/test-libm/) has pow and tanh for its tests) | musl libm, Rust's `libm` crate |
| [`libcxx/`](libcxx/) | `__cxa_atexit`, `__cxa_pure_virtual`, `operator new`/`delete`, `__next_prime`, `__libcpp_verbose_abort` | LLVM's libc++ + libc++abi subset |

[`support/`](support/) holds what a consumer compiles with rather than
links: the libc++ `__config_site` override, the `<mutex>` and
`<memory>` stubs, and `libcxx-extras.cpp` for building manifold.

Each component subdirectory has its own `CMakeLists.txt` and is
independently buildable. A consumer configures this directory with
`cmake/toolchain-wasm32.cmake` and links the archives from the build
tree (`libc/libwasm-cxx-shim-libc.a` and so on), or adds the
directory to its own wasm32 build and links the targets:

```cmake
target_link_libraries(myproject PRIVATE
  wasm-cxx-shim::libc
  wasm-cxx-shim::libm
  wasm-cxx-shim::libcxx
)
```

…or pick individual components if they already have a better source for
some of them (e.g., satisfying libm from Rust's `libm` crate via FFI
instead of pulling ours).

## Build and test

Needs a clang with the wasm32 target, `wasm-ld`, `llvm-ar` and libc++
headers from LLVM 20.1.8 or later (CI tests 20.1.8 only). The configure
step checks the version: libc++ 20.1.2, which is what Ubuntu 24.04's
archive ships, breaks with localization off. Ubuntu 26.04's archive has
20.1.8, and so does apt.llvm.org for 24.04 and older. Also needed: CMake 3.25, Ninja, Node 20 or
later and wabt (`wasm-objdump`). `cmake/toolchain-wasm32.cmake` finds
the LLVM tools. Set `WASM_CXX_SHIM_LLVM_BIN_DIR` to point it at a
specific install.

From this directory:

```sh
cmake --preset wasm32
cmake --build --preset wasm32
ctest --preset wasm32
```

The preset builds this checkout's manifold as well and runs its link
test and test slice, which takes about a minute more. Add
`-DWASM_CXX_SHIM_BUILD_MANIFOLD_LINK=OFF` to the first command to
build and test only the shim.

## Building manifold against the shim

`cmake/WasmCxxShimManifold.cmake` has a helper that adds the manifold
source tree this directory lives in to a wasm32 build:

```cmake
include(<shim>/cmake/WasmCxxShimManifold.cmake)
wasm_cxx_shim_add_manifold()

target_link_libraries(my-wasm PRIVATE
    wasm-cxx-shim::libc wasm-cxx-shim::libm wasm-cxx-shim::libcxx
    manifoldc manifold
    my-libcxx-extras)  # support/libcxx-extras.cpp, compiled by the consumer
```

It sets `MANIFOLD_NO_IOSTREAM=ON`, which makes manifold define
`MANIFOLD_NO_FILESYSTEM` too, and turns off the parts the shim doesn't
support (Python/JS bindings, the parallel backend, the test suite). To
build a different manifold tree, set `FETCHCONTENT_SOURCE_DIR_MANIFOLD`
to it. See the file for what the caller still has to provide.

The shim's [`test/manifold-tests/`](test/manifold-tests/) is a worked
example that uses this helper, and runs a slice of manifold's test
suite on top of it.

## Why three components, not one

If someone publishes a better libm package tomorrow, you should be able
to drop ours and pick theirs without touching the libc/libcxx halves.
Same for the allocator. Keeping the units small and disjoint makes that
swap cheap.

The boundaries follow the conventional C/C++ runtime layering — libc
underneath libcxx underneath user code — but each layer here is a
**subset** sized to actual demand, not a complete reimplementation.

## Non-goals

- A complete libc / libc++ — only what real consumers need. WASI SDK
  exists for the complete-platform case.
- WASI compatibility — this targets the *no-WASI* `wasm32-unknown-unknown`
  triple specifically. There are no `__wasi_*` imports.
- Threading — no pthreads. Emscripten with `-pthread` exists for that.
- File I/O, sockets, time — out of scope. If your code needs them, you
  want WASI SDK.
- Exceptions — release builds use `-fno-exceptions`. Implicit STL throws
  (`bad_alloc`, `regex_error`) abort.

## Maintaining

Rules the tests only partly enforce:

- **No dependencies between components.** libcxx's `operator new`
  calls `malloc`, but libcxx does not link libc. A consumer that gets
  `malloc` elsewhere must be able to skip our libc.
- **No imports.** Every linked wasm must have no Import section. The
  `*_imports_check` tests assert it. Nothing may pull in syscalls,
  clocks, files or threads.
- **No threads and no exception runtime.** libc++ is configured with
  `_LIBCPP_HAS_THREADS 0` (`support/include/__config_site`),
  consumers compile `-fno-exceptions`, and the shim has no
  `__cxa_throw`, so code that throws fails to link.
- **Add symbols by demand.** A symbol is added when a real link needs
  it, each in its own change. `wasm-ld --warn-unresolved-symbols`
  lists what is missing. `test/manifold-tests/README.md` says where
  each kind of symbol goes.
- **Vendored code stays as upstream wrote it.** Keep license headers
  verbatim, record the source (a pinned commit where possible) in the
  file's top comment or the component README, mark local changes with
  `wasm-cxx-shim:` comments, and don't reformat it. libm comes from
  wasi-libc's musl tree via `scripts/fetch-libm-sources.sh`. `libm/`,
  `test/test-libm/` and `libc/include/` carry a `.clang-format` that
  turns formatting off. check_format does not scan the `.c` files in `libc/src/musl/`.
- **Only permissive licenses** (MIT, BSD-style notices, CC0,
  Apache-2.0, Apache-2.0 WITH LLVM-exception). Add the license text to `LICENSES/` and list the
  files in `LICENSES/README.md`.
- **ABI stubs don't include libc++ headers.** `libcxx/src/` declares
  what it defines locally and relies on Itanium mangling, so it does
  not depend on libc++'s headers for a given LLVM version.
  `libcxx/README.md` has the mangled names. `libcxx-extras.cpp` is
  the exception: it includes `<memory>` and is tied to libc++'s class
  layouts, which the manifold tests catch if they change.

## License

Apache-2.0, like the rest of manifold (see [LICENSE](LICENSE)). The
standalone project was MIT. Code from other projects (musl, dlmalloc,
wasi-libc, libc++) keeps its own license and attribution. See
[`LICENSES/README.md`](LICENSES/README.md).
