# support - files a consumer compiles with when building manifold on the shim

The shim's archives (`libc`, `libm`, `libcxx`) are what a consumer
links. These are what it compiles with: a libc++ configuration and
the stubs and extra symbols that manifold needs on top of that. They
live outside `test/` because consumers use them, not only the shim's
tests.

| File | Used by |
|---|---|
| `include/__config_site` | every compile that uses libc++ headers: `test/smoke`, `test/manifold-tests` (manifold itself, `libcxx-extras.cpp`, the test slice and the gtest adapter check) |
| `include/mutex`, `include/memory` | manifold's sources and tests (`test/manifold-tests`) |
| `libcxx-extras.cpp` | linked into `test/manifold-tests`, and into `test/smoke`'s `-O0` build |

The Rust bindings carry copies of these files (and of an
`__assertion_handler` the shim no longer needs) today, and are expected
to use these directly once they live in this repo.

Put `include/` first on the `-isystem` chain, ahead of the libc++
headers, then `libm/include` and `libc/include`. Compile with
`-nostdinc++ -fno-exceptions -fno-rtti`. `test/manifold-tests/CMakeLists.txt`
is a worked example.

## `include/__config_site`

`__config_site` overrides libc++'s built-in one. It turns off threads,
filesystem, localization, wide characters, the monotonic clock and the
time-zone database, so libc++'s headers don't reach for symbols the
shim does not and should not provide. It uses LLVM 20's numeric
`_LIBCPP_HAS_*` macros, which need LLVM 20. The shim as a whole needs
20.1.8 or later, which the configure step checks (see the README's
build section). It sets hardening mode none, libc++'s default, so
libc++'s own `__assertion_handler` is never reached. It derives from
libc++ and from pca006132's manifold-on-wasm experiment (see its header
and `../LICENSES/README.md`).

## `include/mutex` and `include/memory`

Both shadow libc++'s headers of the same name via the -isystem chain.
Each addresses a header path that libc++ gates behind
`#if _LIBCPP_HAS_THREADS` (which `__config_site` sets to
0), but which manifold's source still references unconditionally.
With threads off, the stubbed operations are trivially correct.

- `include/mutex` — no-op `std::mutex` / `std::recursive_mutex` /
  `std::lock_guard` / `std::scoped_lock` / `std::unique_lock`.
  Referenced by manifold's `utils.h` and `impl.h`. Stub locks are
  no-ops (single-threaded code can't race).
- `include/memory` — `#include_next <memory>` plus
  `std::atomic_load` and `std::atomic_store` for `shared_ptr`, as plain
  copies. manifold's `AtomicLoadShared` / `AtomicStoreShared`
  (`src/atomic_compat.h`) call them on
  `std::shared_ptr<ExecutionContext::Impl> ctx_`. The rest of the
  family is left out until something calls it.

A `MANIFOLD_NO_THREADS` build option in manifold that gated the
mutex and atomic `shared_ptr` uses out would make both stubs
unnecessary.

## `libcxx-extras.cpp`

`libcxx-extras.cpp` provides the libc++ source-file symbols that the
main libcxx component intentionally doesn't ship: `std::nothrow`,
the `std::placeholders` globals (which the C bindings reference at
`-O0`),
`std::__1::__shared_count::~__shared_count`,
`std::__1::__shared_weak_count::~__shared_weak_count` /
`__release_weak` / `lock` / `__get_deleter`, `std::__hash_memory` (which LLVM 21's headers need), and
an adapted port of
`std::pmr` (`get_default_resource` and friends, plus an
`unsynchronized_pool_resource` that serves every request from its
adhoc pool. `synchronized_pool_resource` and
`monotonic_buffer_resource` are not provided and fail to link). It is
not part of the main libcxx component, which stays free of `<memory>`
/ `<new>` includes so it does not depend on libc++'s class layouts.
