# libcxx — C++ runtime subset

Provides the libc++ and libc++abi symbols required by C++ code on
`wasm32-unknown-unknown` that uses standard library types (`vector`,
`unordered_map`, virtual classes, etc.).

These are the symbols LLVM's `libc++` and `libc++abi` would normally
provide. They aren't shipped for `wasm32-unknown-unknown` because LLVM
only packages them for `wasm32-wasi` (via WASI SDK) and
`wasm32-unknown-emscripten` (via Emscripten).

## Symbols provided

Each one is referenced by manifold, its C bindings, its test slice or
`support/libcxx-extras.cpp`. The referencing objects are listed so a
symbol can be dropped when its last user goes.

ABI-level (libc++abi territory):
- `__cxa_atexit` — registers static-storage destructors. Returns 0
  ("registered"); destructors are never actually run on wasm.
  Referenced by `subdivision.cpp` and `cross_section_test.cpp`
  (function-local statics with destructors).
- `__dso_handle` — opaque static-storage handle, address-only. Passed
  to `__cxa_atexit` by the same objects.
- `__cxa_pure_virtual` — `__builtin_trap()` on call. Referenced by
  the vtables of abstract classes: `csg_tree.cpp` (`CsgNode`) and
  `libcxx-extras.cpp` (`pmr::memory_resource`).

C++ runtime support (libc++ territory):
- `operator new(size_t)` — almost every object. Traps on failure.
- `operator new(size_t, const nothrow_t&)` — manifold, through
  libc++'s temporary buffer for `std::stable_sort`. Returns null on
  failure.
- `operator new(size_t, align_val_t)` — `libcxx-extras.cpp`'s
  `new_delete_resource`. Traps on failure.
- `operator delete(void*)`, `operator delete(void*, size_t)` (the sized
  form clang emits for C++14 and later), `operator delete(void*,
  align_val_t)` (`libcxx-extras.cpp`) and `operator delete(void*,
  size_t, align_val_t)` (every `std::allocator` at -O0, where libc++
  keeps its over-alignment branch). All forward to `free()`.
- `std::__1::__next_prime` — hash-bucket sizing for unordered
  containers. Referenced by `boolean3`, `edge_op`, `face_op`,
  `polygon`, `quickhull`, `subdivision` and the smoke test.
- `std::__1::__libcpp_verbose_abort` — libc++'s assertion and
  "would have thrown" entry. Traps. Referenced by nearly every object.

## Symbols NOT provided (and why)

- `__cxa_throw`, `__cxa_throw_bad_array_new_length`, and
  `std::exception`'s key functions. Consumers compile
  `-fno-exceptions`, under which libc++'s throw helpers call
  `__libcpp_verbose_abort` instead, so nothing references them. A
  consumer that does throw gets a link error rather than a trap at run
  time.
- RTTI machinery (`__cxa_demangle`, `__class_type_info`, etc.).
  Consumers compile `-fno-rtti`.
- Thread-local storage (`__tls_*`). No threads on default
  `wasm32-unknown-unknown`.
- The array forms of `new` and `delete`, and the nothrow aligned
  variants. Nothing references them. Add by demand.

### Symbols you may need to provide yourself

The original recipe ([pca006132's manifold-on-wasm
experiment](https://github.com/elalish/manifold/discussions/1046#discussioncomment-11318698))
required compiling four libc++ source TUs from the consumer's LLVM
source tree alongside the consumer's own code:

| File | Provides |
|---|---|
| [`libcxx/src/bind.cpp`](https://github.com/llvm/llvm-project/blob/main/libcxx/src/bind.cpp) | `std::placeholders::_1` … `_10` (the inline-namespace globals, not just the types) |
| [`libcxx/src/hash.cpp`](https://github.com/llvm/llvm-project/blob/main/libcxx/src/hash.cpp) | `std::__1::__next_prime` (hash-bucket sizing for unordered_map/set) |
| [`libcxx/src/memory.cpp`](https://github.com/llvm/llvm-project/blob/main/libcxx/src/memory.cpp) | `std::shared_ptr` reference-count atomics, `__shared_count::~__shared_count`, `bad_weak_ptr::~bad_weak_ptr` |
| [`libcxx/src/new_helpers.cpp`](https://github.com/llvm/llvm-project/blob/main/libcxx/src/new_helpers.cpp) | the `std::nothrow` global, `std::__throw_bad_alloc()` |

This libcxx component replaces the `hash.cpp` dependency with a
~15-line trial-division `__next_prime` stub in `libcxx/src/stubs.cpp`,
which is sufficient for `std::unordered_map` to link. It does not ship
the other three files' symbols. For manifold,
[`support/libcxx-extras.cpp`](../support/libcxx-extras.cpp), which a
consumer compiles with its own libc++ headers, provides the subset
manifold uses: the placeholders, `std::nothrow` and the `shared_ptr`
reference counts. Another consumer using `std::bind` placeholders,
`std::shared_ptr`, or `std::nothrow` (the global, not the type) without
that file will surface missing symbols at link time and either:

1. Compile the missing libc++ TU(s) into their own build (cleanest;
   they need libc++ source available, e.g. via FetchContent against
   llvm-project).
2. Stub the specific symbol they hit — fine for `std::nothrow` (a
   single global), worse for the shared_ptr atomics (real
   functionality).

This trade-off is deliberate, to avoid making the shim's smoke build
depend on a 100+ MB llvm-project checkout.

## ABI mangling reference

`__libcpp_verbose_abort` is a known trap. Verified empirically.

| C++ name | Mangled | Namespace |
|---|---|---|
| `std::__1::__libcpp_verbose_abort(char const*, ...)` | `_ZNSt3__122__libcpp_verbose_abortEPKcz` | **versioned** `std::__1::` |

The versioned namespace matters. Most of libc++ lives in `std::__1::`,
but a few names (`std::nothrow`, `std::exception`) stay in plain
`std::`. Mangling a symbol in the wrong one produces a name the
consumer's link does NOT reference, and the link fails with a
confusing missing-symbol error.

`noexcept` is **not** part of Itanium mangling for non-member
functions, so a stub omitting `noexcept` still satisfies a reference
from an LLVM-21 libc++ that declared the function `noexcept`. We
omit `<__verbose_abort>` from `verbose_abort.cpp` for that reason.

## Implementation policy

- **Stub TUs do not include libc++ headers.** Header-free pattern
  insulates us from libc++ version drift across LLVM 16 → main.
- **`std::nothrow_t` and `std::align_val_t` re-declared locally** in
  `operator_new_delete.cpp`. Itanium ABI mangling is name-based; same
  symbols, no header conflict. Editor LSPs that have
  libc++ on their include path may flag redefinition warnings — those
  are LSP false-positives; the cross-build is correct.

## What this depends on

- `malloc`, `free`, `aligned_alloc` — typically from `wasm-cxx-shim::libc`,
  but the dependency is *consumer-fulfilled*, not CMake-expressed. A
  consumer may satisfy these from any other source (custom allocator,
  Emscripten's emmalloc, etc.) and skip our libc.
- `__builtin_trap` for the trap stubs (clang intrinsic, no library).

## Component independence

This component does **not** link `wasm-cxx-shim::libc` or
`wasm-cxx-shim::libm`. The malloc/free dependency is documented here
and declared inline in `operator_new_delete.cpp` (without `#include`-ing
any libc header). A consumer can swap libc for a custom allocator
without touching libcxx.

## What about exceptions?

Out of scope, deliberately. Recommended consumer pattern: compile
with `-fno-exceptions`, accepting that:
- Explicit `throw` paths are eliminated at compile time.
- Implicit STL throws (`std::vector::at` out of range, a length
  error, etc.) call `__libcpp_verbose_abort`, which traps — an
  unrecoverable crash on the failing code path. A failed allocation
  traps in `operator new`.

For most wasm consumers this is fine: an `OOM` is unrecoverable in
the embedder anyway, and other implicit throws (e.g., `regex_error`)
indicate programming errors that should crash.

If a future consumer needs a real exception runtime, that's a
meaningfully larger project (port libc++abi's unwind machinery to wasm)
and is explicitly out of scope.

## Replacing this component

CMake target: `wasm-cxx-shim::libcxx`. Don't link it and
provide your own runtime stubs. The libc and libm components are unaffected.

A future scenario where this becomes redundant: someone packages a
real, full libc++ port for `wasm32-unknown-unknown`. At that point
this component is no longer needed.
