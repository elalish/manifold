# Plan: `wasm32-unknown-unknown` target support

Status: **implemented**. Bare-wasm browser target. `manifold3d-sys`
supplies the C and C++ runtime manifold needs on this target itself, with
no outside runtime library. Companion to the earlier
`wasm32-unknown-emscripten` support: same end goal (browser deployment),
different mechanism.

## Why

`wasm32-unknown-unknown` is the usual wasm target for browser-deployed
Rust apps because that's what `wasm-bindgen` works with. The emscripten
target is useful but doesn't compose with the wasm-bindgen ecosystem
(Bevy, Leptos, Yew, etc.). Supporting `wasm32-unknown-unknown` directly
unblocks those consumers.

The target ships no libc, no libc++ and no libc++abi. Most of the C
library gap is already filled by Rust: `compiler_builtins` defines
`memcpy`, `memmove`, `memset`, `memcmp`, `strlen` and most of libm
(`fmod`, `fmin`, `fmax`, `ldexp`, `round`, `acos`, the trig functions and
more) as weak symbols on this target, because std's own float methods
call them. That set has only grown between rustc 1.85 and 1.100. The
crate supplies the rest:

- C headers for manifold and libc++'s headers to compile against
  (`wasm32-uu/libc-include/`, trimmed from musl).
- The libc++ ABI glue and a few stdio stubs, in C and C++
  (`wasm32-uu/runtime/`, `wasm32-uu/libcxx-extras.cpp`).
- The C allocator, `abort`, and the four libm functions Rust lacks, in
  Rust (`src/wasm_uu_rt.rs`).

### History

Up to `manifold3d-sys` 4.0.0 this target built through
[`wasm-cxx-shim`](https://github.com/zmerlynn/wasm-cxx-shim) (last at
v0.8.0), which build.rs cloned and built into `OUT_DIR`, and whose
`wasm_cxx_shim_add_manifold()` CMake helper fetched and configured
manifold. We dropped it for three reasons. Rust already provides most of
libc and libm here, so the shim duplicated it. The shim ran its own
dlmalloc beside Rust's allocator, so a program had two heaps. And it was
one more thing to fetch and pin (`WASM_CXX_SHIM_TAG`). The runtime and
header files came over from the shim, and the shim repo stays for C and
C++ users.

## Scope

**In:** Build path for `wasm32-unknown-unknown` that produces a wasm
module with zero unexpected imports. The runtime pieces listed above. CI
lane.

**Out:**

- Threading. `wasm32-unknown-unknown` with `wasm-bindgen` is
  single-threaded by design (Web Workers + SharedArrayBuffer is the
  threading story, and it needs consumer-side COOP/COEP HTTP headers, same
  as the emscripten threading variant we deferred).
- Exception runtime. Compiled with `-fno-exceptions -fno-rtti`. Implicit
  STL throws (`bad_alloc`, etc.) abort.
- File I/O / OBJ I/O. Upstream's `MANIFOLD_NO_IOSTREAM` option compiles
  out manifold's iostream-using paths. Consumers can pass meshes via the
  binary `MeshGL64` API but not via OBJ files on this target.
- General `wasm-bindgen` interop glue. Out of scope for the kernel crate.
- A general-purpose libc. The runtime covers what manifold links and
  nothing more. A new manifold pin that reaches for a missing symbol shows
  up as an unexpected import in the CI lane, and the fix is to add it.

## Implementation outline

### `build.rs`

`build/wasm.rs` holds `build_wasm_unknown_unknown()`, dispatched early
when `CARGO_CFG_TARGET_ARCH=wasm32 && CARGO_CFG_TARGET_OS=unknown &&
CARGO_CFG_TARGET_ENV=""`. Steps:

1. Check the `unstable-wasm-uu` feature, check `cmake` is on PATH, and
   find LLVM (below).
2. Fetch manifold with the same code as the host build (`build/fetch.rs`)
   into `$OUT_DIR/manifold-src`, so the pin and any carry-patches are the
   same. The build dir is `$OUT_DIR/manifold-build-wasm32-uu`, separate
   from the host one so the two never share a CMake cache.
3. Configure manifold with `wasm32-uu/toolchain.cmake`. build.rs passes
   the LLVM tools (`clang`, `clang++`, `llvm-ar`, `llvm-ranlib`) and the
   flags: `-fno-exceptions -fno-rtti -nostdlib -nostdinc++ -nostdlibinc`
   and the `-isystem` chain, highest priority first: `wasm32-uu/include`,
   LLVM's libc++ headers, `wasm32-uu/libc-include`. The options are
   `MANIFOLD_CBIND=ON`, `MANIFOLD_PAR=OFF`, `MANIFOLD_NO_IOSTREAM=ON`,
   `MANIFOLD_TEST=OFF`, `MANIFOLD_PYBIND=OFF`, `MANIFOLD_JSBIND=OFF`,
   `MANIFOLD_DEBUG=OFF` and `BUILD_SHARED_LIBS=OFF`. Then build the
   `manifoldc` target.
4. Find `compiler_builtins`: `$RUSTC --print sysroot`, passing the
   target's rustflags so a `--sysroot` there counts, then
   `lib/rustlib/<target>/lib/libcompiler_builtins-*.rlib`. List what it
   defines with the `llvm-nm` next to `clang++`. If the rlib or
   `llvm-nm` is missing (for example under `-Zbuild-std`), keep all our
   definitions and print a cargo warning. `rerun-if-env-changed=RUSTC`
   and `rerun-if-changed` on the rlib rerun this when the toolchain
   changes.
5. Compile `wasm32-uu/runtime/*.c`, `wasm32-uu/runtime/*.cpp` and
   `wasm32-uu/libcxx-extras.cpp` with clang, using the same flags plus
   `-DMANIFOLD3D_BUILTINS_HAS_<name>` for each name in `BUILTINS_GATED`
   (`frexp`, `nextafter`, `remquo`, `scalbn`) that `compiler_builtins`
   defines, which leaves that wrapper in `runtime/libc.c` out. Archive
   them with `llvm-ar` as `$OUT_DIR/libmanifold_wasm_rt.a`, and warn if
   it defines anything `compiler_builtins` does.
6. Emit link directives in this order: `manifoldc` -> `manifold` ->
   `manifold_wasm_rt`. The manifold archives are found with
   `find_lib_recursive` under the build dir. The Rust half of the runtime
   (`src/wasm_uu_rt.rs`) is part of the crate, and `compiler_builtins`
   comes with every Rust link, so neither needs a directive.

### LLVM discovery

1. `WASM_CXX_SHIM_LLVM_BIN_DIR` env override. The name predates dropping
   the shim and is kept so existing setups keep working.
2. Per-platform probe: `/opt/homebrew/opt/llvm@N/bin`,
   `/usr/lib/llvm-N/bin`, etc. (newest version first, 22 down to 18).
3. PATH lookup as last resort (Apple's stock clang lacks libc++ headers
   in the expected layout, so PATH-discovered clang is unlikely to work
   on macOS but is correct on most Linux setups).

`WASM_CXX_SHIM_LIBCXX_HEADERS` overrides the libc++ header path for
unusual installs. When it is set, `find_llvm()` skips the ladder above
and takes `clang++` (or `clang`) from PATH.

### Troubleshooting / bug reports

The toolchain stack on this target (LLVM 20+ with libc++
headers, plus a matching `__config_site`) is precise enough that the most
common failure, system libc++ leaking in instead of LLVM's, is hard to
diagnose from the build log alone. Two diagnostic surfaces help:

- **`crates/manifold3d-sys/wasm32-uu/diagnose.sh`**: a standalone bash
  script that walks the same LLVM probe ladder `build.rs` uses, dumps
  Rust/cargo/cmake versions, env vars, `~/.cargo/config.toml`, and any
  cached build state under `target/` (the manifold version stamp, the
  built archives, selected `CMakeCache.txt` lines and CMake's logs). Run
  from the repo root and attach the output to a bug report:

  ```sh
  bash crates/manifold3d-sys/wasm32-uu/diagnose.sh > bugreport.txt 2>&1
  ```

- **`build.rs` failure hook**: when any wasm32-uu cmake/clang step fails,
  `build.rs` prints (after cmake's own output) the resolved `clang++`
  path, libc++ headers path, the candidates probed, key env vars, and
  tails of `CMakeError.log`/`CMakeOutput.log` from the failing build dir.
  It also points at `diagnose.sh`.

### `wasm32-uu/` directory contents

- `toolchain.cmake`: describes the target (`wasm32-unknown-unknown`,
  `CMAKE_SYSTEM_NAME Generic`, static-library try-compiles). build.rs
  passes the tools and flags.
- `include/__config_site`: libc++ build-knob overrides (no threads, no
  filesystem, no localization, etc.). Needed for the `_LIBCPP_HAS_*=0`
  knobs that gate the symbols we don't ship. It also sets libc++'s
  "fast" hardening mode, so an out-of-bounds element access in libc++
  traps. That costs about 0.7% in `libmanifold.a` size and about 10% in
  the integration tests' run time under Node (0.33 s to 0.36 s).
- `include/mutex`: stub `<mutex>` with no-op `std::mutex`,
  `std::recursive_mutex`, `lock_guard`, `scoped_lock` and `unique_lock`
  for builds without pthreads. Manifold references these even though our
  serial config doesn't need them at runtime.
- `include/memory`: `#include_next <memory>` plus
  `std::atomic_load` and `std::atomic_store` for `shared_ptr*`.
  libc++ gates these behind `_LIBCPP_HAS_THREADS`, which our
  `__config_site` sets to 0, and manifold uses them for its
  `ExecutionContext` pointer. Single-threaded code is correct without the
  atomicity.
- `libc-include/`: the C headers (`math.h`, `stdlib.h`, `string.h`,
  `stdio.h`, ...), mostly trimmed from musl. Declaring a function there
  does not provide it. See its `README.md`.
- `runtime/`: `libc.c` with the weak C names over `src/wasm_uu_rt.rs`
  (see below), weak `operator new`/`delete` (over the private allocator
  names), `__cxa_atexit`,
  `__cxa_pure_virtual`, `__dso_handle`, `std::__next_prime`,
  `std::__libcpp_verbose_abort`, and `stdio.c` with a discarding
  `fprintf` and a placeholder `stderr`, which the C bindings use.
- `libcxx-extras.cpp`: the libc++ source-file symbols manifold pulls in
  (shared_ptr internals, `std::nothrow`, the default pmr resource and
  `unsynchronized_pool_resource`).
- `LICENSES/LICENSE-musl`: musl's MIT license, for the headers.
- `LICENSES/LICENSE-llvm`: libc++'s license, for `__config_site` and the
  parts of `libcxx-extras.cpp` adapted from libc++. `LICENSES/README.md`
  maps each license to its files.
- `diagnose.sh`: see above.

### `src/wasm_uu_rt.rs` and `runtime/libc.c`

`src/wasm_uu_rt.rs` is compiled only for this target, except the
allocator logic, which also builds on the host under `cfg(test)` and is
unit-tested there under its own names. It defines, under private names
(`__manifold3d_sys_malloc` and so on):

- `malloc`, `free` and an aligned allocation (for aligned `operator
  new`, which calls it by its private name) over `std::alloc`. Nothing links `calloc` or `realloc`. Each block
  carries a small header with its size and alignment so `free` can
  rebuild the `Layout`. Manifold and Rust share one heap, and a
  `#[global_allocator]` serves both.
- `abort`, which traps.
- `frexp`, `scalbn`, `nextafter` and `remquo`, from the `libm` crate (a
  target-only dependency). All four are exact, so the result does not
  depend on which libm supplies them.

`runtime/libc.c` defines the C names as weak symbols that call these.
Stable Rust cannot emit weak symbols, so they have to be C. A consumer's
strong definition of any of them wins with no duplicate-symbol error
(`examples/wasm32_uu_own_malloc.rs` checks that for `malloc`, `free`,
`operator new` and `operator delete`, and that sized deletes reach a
replaced `operator delete(void*)`). A consumer that replaces `malloc` must replace `free` too. The
C++ `operator new` and `delete` call the private names, so they stay
paired either way. They are weak as well, as in libc++. A program that
replaces them must replace the matching `delete`s with them, and with
no exception runtime a replacement throwing `new` must trap on failure. If a consumer's definition is also weak, which one
the link keeps depends on link order.

When build.rs can read `compiler_builtins`, we never define a symbol it
already defines. Its libm is weak too, and which of two weak definitions
wins depends on link order: a weak C `fmod` in a static archive beat
compiler_builtins' weak `fmod`, but as an object file it lost. So each
of the four libm wrappers is behind `#ifndef
MANIFOLD3D_BUILTINS_HAS_<name>`, which build.rs defines for each name
the target's `compiler_builtins` has (step 5 of the build above). The
Rust function behind a left-out wrapper is still compiled, unused. The
allocator and `abort` are not gated. A `compiler_builtins` that defined
one of them would be a CI error (see CI below).

### Cargo.toml

An `unstable-wasm-uu` feature on both `manifold3d-sys` and `manifold3d`
(forwarded through the `manifold-csg-sys` / `manifold-csg` facades).
Required to build for this target: `build.rs` panics with an instructive
error if the target is `wasm32-unknown-unknown` and the feature is off.
It also emits a `cargo:warning=` on every wasm32-uu build, as a reminder
of the constraints (no exception runtime, OBJ I/O disabled). Graduating
to "stable" support means dropping the warning and keeping the feature as
a no-op for compatibility.

`libm` is a dependency only for
`cfg(all(target_arch = "wasm32", target_os = "unknown"))`.

The `parallel` feature still exists. On this target it is downgraded with
a warning (no TBB, no threads), same as for emscripten.

### Tests

- The OBJ I/O tests are compiled out on this target.
- The two `wasm_smoke_*` integration tests added for emscripten
  (`wasm_smoke_throw_path_returns_error_not_trap` and
  `wasm_smoke_memory_growth_path`) also run here.
- CI runs the integration tests under Node with `cargo test`, through
  `crates/manifold3d/wasm32-uu-runner/test-runner.mjs` (the runner
  `.cargo/config.toml` sets for this target). The libtest binary has no
  imports and runs every test in-process. std discards stdout here, so
  libtest prints nothing. A failing test traps (panic=abort), and the
  runner prints the trap stack, which names the test. The run stops at
  the first failure.
- Not run here: the 12 thread tests and the 7 tests that need unwinding
  (`catch_unwind`, `should_panic`) are `#[ignore]`d, the 3 OBJ tests are
  compiled out. The lane turns nalgebra on, so 267 of 289 run.
- manifold's own C++ gtests do not run on this target. The integration
  tests reach every function `src/wasm_uu_rt.rs` exports (checked by
  making each one trap) except `abort`, which only a failure calls.
- `crates/manifold3d/examples/wasm32_uu_smoke.rs` does a real boolean
  and checks the triangle count. `crates/manifold3d/wasm32-uu-runner/run.mjs`
  runs it under Node. `wasm32_uu_own_malloc.rs` does the same with its
  own strong `malloc`, `free`, `operator new` (plain and nothrow) and
  `operator delete`, and fails if manifold did not call each of them.
- The allocator in `src/wasm_uu_rt.rs` has unit tests, run on the host
  and, in CI, on this target under Node.

### CI

The `Wasm32 (unknown-unknown)` lane (`wasm32-uu` in `ci.yml`) runs on
ubuntu-24.04 with LLVM 20 from apt.llvm.org (`clang-20 llvm-20
libc++-20-dev`, plus `wabt`). The build runs clang, clang++, llvm-ar,
llvm-ranlib and llvm-nm, and reads libc++'s headers. Nothing links with
clang (rustc links with its own rust-lld), so lld is not installed.
libc++-20-dev depends on libc++abi-20-dev, whose headers nothing
includes. It:

1. builds `manifold3d-sys` for the target
2. installs the MSRV toolchain's wasm32 std, builds `manifold3d-sys`
   with it, and runs
   `scripts/check-wasm-uu-builtins.py` (after its self-test), which fails
   when the MSRV's `compiler_builtins` defines one of our symbols (so our
   copy can go), when stable's defines one the stable build kept (an
   ungated one, or a gated one whose `#ifndef` is missing), or when manifold
   needs a symbol only stable's defines. It only annotates the
   run when stable alone defines a gated one. See CLAUDE.md, "wasm32-uu
   and compiler_builtins".
3. builds `manifold3d` with `--tests --examples` and nalgebra on
4. checks with `wasm-objdump` that the integration test wasm and the
   two example wasms have no Import section
5. runs the two examples under Node
6. runs the integration tests (with nalgebra, so the wasm that runs is
   the one checked in step 4) and the sys crate's unit tests under Node

## Production-readiness

The emscripten plan's production-readiness checklist applies here too
(browser execution vs Node, numerical determinism, long-running
stability, performance baseline, multi-instance loading).

The main open gap for this target is **wasm-bindgen integration end to
end**. The crate produces a freestanding wasm artifact, and the
playground (`crates/manifold-csg-playground/`) consumes it through a
plain C ABI. A consumer using `wasm-bindgen` in its own crate still needs
to confirm the static archives come through its link. We'll treat that
as its own stage when a real wasm-bindgen consumer reports problems.

## Release notes

When the shim removal ships, the release notes should mention:

- No more build-time clone of `wasm-cxx-shim` for this target. The build
  fetches only manifold, as on the host.
- Behavioral: manifold's C and C++ allocations now go through Rust's
  global allocator, so a `#[global_allocator]` also serves manifold.
  Before, the shim's dlmalloc kept a second heap.
- Unchanged: the `WASM_CXX_SHIM_LLVM_BIN_DIR` and
  `WASM_CXX_SHIM_LIBCXX_HEADERS` env vars, the LLVM 20+ requirement and
  the `unstable-wasm-uu` feature.
