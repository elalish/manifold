# libm — math library subset

Provides the libm symbols required by C/C++ consumers on
`wasm32-unknown-unknown`. Built from a vendored subset of musl libm
(via wasi-libc's tree, which carries wasm-specific tweaks).

## Symbols provided

manifold's library code calls only libm functions whose results are
exact, so every correct libm returns the same value for the arguments
manifold passes:

- `fmax`, `fmin`, `fmod`, `frexp`, `ldexp`, `nextafter`, `remquo`,
  `round`, `scalbn`

C fixes only the sign and low 3 bits of `remquo`'s quotient, which is
all manifold reads, and lets `fmin` and `fmax` return either zero for
`-0` and `+0`.

It does not call the inexact ones (`sin`, `acos`, `pow`, ...), whose
last bit can differ between libm implementations. manifold brings its
own `sin`, `cos`, `tan`, `asin`, `acos`, `atan` and `atan2` in
`include/manifold/math.h` (ported from musl) so its results are the
same on every platform, and `sqrt` is correctly rounded by IEEE 754 and
compiles to the `f64.sqrt` instruction.

Those 9 are all this library defines (`libm_shipped_symbols` in
`test/libm-check/` checks it). manifold's tests also call `pow`
(`manifoldc_test.cpp`) and `tanh` (`sdf_test.cpp`).
[`test/test-libm/`](../test/test-libm/) builds those, and `expm1` and
the helpers they need, from the same musl snapshot for the test
binaries only. The tests' `sin`, `cos`, `tan`, `asin` and `atan2` are
defined on top of `manifold::math`
(`test/manifold-tests/libm_from_manifold_math.cpp`).

All double-precision. Single-precision (`*f`) variants are added on
demand.

## Symbols NOT provided

By demand:
- Trig (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`). A
  consumer that wants them can define them on top of `manifold::math`,
  as the test slice does, or add them back from musl.
- `sqrt`, `fabs`, `ceil`, `floor`, `trunc`, `copysign` as library
  symbols. With clang's defaults for wasm32 (math-errno off, builtins
  on), calls to them compile to single wasm instructions, at -O0 too.
  A build with `-fno-builtin` needs them from elsewhere, and one with
  `-fmath-errno` needs `sqrt`.
- Single-precision (`sinf`, `cosf`, `powf`, etc.) — most wasm consumers
  use double internally; add when a consumer reports needing them.
- `<complex.h>` — out of scope.
- Long-double variants (`*l`). On wasm32 `long double` is 128-bit
  binary128, which needs soft-float support.
- `pow`, `exp`, `log` and the rest of the exp and log families, the
  hyperbolic functions, `fma`, `hypot`, `ilogb`, error functions,
  gamma — add by demand. (`test/test-libm/` has `pow`, `tanh` and
  `expm1` for the tests, not for consumers.) Rust code linked into the same
  wasm gets these from `compiler_builtins`.

Permanently out:
- `errno`-setting on math errors. We compile `-fno-math-errno`
  matching musl's design. If your code depends on math `errno`, file
  an issue.

## Floating-point stability

Compile flags: `-Os -ffp-contract=off -fno-math-errno
-fno-trapping-math`.

`-ffp-contract=off` is the load-bearing one. It prevents the codegen
from folding `mul + add` into a single fused-multiply-add instruction
opportunistically. Without it, results can drift across consumer
compile-flag changes or wasm runtimes. With it, output is bit-identical
regardless of downstream conditions. We're a numerical-stack shim;
leaning toward determinism over a tiny speed win is the right
trade-off.

This is more conservative than wasi-libc's default. If you have a
specific consumer that needs the FMA path, override the flag in your
build — but verify cross-platform numerical stability matters more
than the speed difference for your case.

## Source provenance

All math sources vendored from
[WebAssembly/wasi-libc](https://github.com/WebAssembly/wasi-libc), tree
`libc-top-half/musl/`, at commit
[`4ec32c50`](https://github.com/WebAssembly/wasi-libc/tree/4ec32c50873163d0d8f863393bc0a1d3a4475c24/libc-top-half/musl)
(all `.c` files here and in `test/test-libm/musl/` are byte-identical
to it; re-checked 2026-12-10 when `tanh.c` and `expm1.c` were added). wasi-libc's musl tree is musl with
wasm tweaks applied. The only `.c` file where they differed,
`__rem_pio2.c`, went with the trig functions, so the ones left are
byte-identical to upstream musl too.

Vendored layout:
- `src/musl/` — 9 `.c` files
- `../test/test-libm/musl/` — the 9 `.c` files and 2 `*_data.h` data
  tables behind `pow`, `tanh` and `expm1`, for the tests only
- `src/internal/libm.h`, `src/internal/atomic.h` — from
  `musl/src/internal/`
- `src/internal/atomic_arch.h`, `src/internal/fp_arch.h` — from
  `musl/arch/wasm32/`
- `src/internal/features.h` — from `musl/src/include/features.h`
  (overrides public `<features.h>` with `hidden`/`weak`/`weak_alias`
  macros that musl libm sources rely on)
- `include/math.h` — from `musl/include/`, the public header
  consumers see

musl-derived, trimmed by hand (MIT, see `LICENSES/LICENSE-musl`):
- `include/features.h`, `include/bits/alltypes.h` — must stay
  byte-identical to the copies under `libc/include/`

Hand-written:
- `src/internal/endian.h` — 5-line shim. Wasm is little-endian per
  WebAssembly Core Spec §2.1.4. Duplicated from `libc/include/endian.h`
  on purpose (libm is independently buildable; can't pull from libc).

Licensing: musl ships as MIT under a project-wide LICENSE file
(reproduced as `LICENSES/LICENSE-musl` in this repo). The files here
carry no other notice. Several of the test-only files in
`test/test-libm/musl/` also carry per-file copyright headers from
FreeBSD, Sun Microsystems, or Arm Limited, preserved verbatim.

`scripts/fetch-libm-sources.sh` defaults to that commit. To re-vendor
against a newer wasi-libc snapshot, update the pin in the script and
here, then:
```sh
WASI_LIBC_REF=<sha-or-tag> ./scripts/fetch-libm-sources.sh
```

## Internal include structure

The libm CMakeLists puts `src/internal/` on the **private** include
path **before** the public `include/` path. This
matters: `src/include/features.h` (the override) defines `hidden`,
`weak`, `weak_alias` — without it, `libm.h` fails to compile because
it uses those macros on every internal extern declaration.

The `BEFORE PRIVATE` keyword in `target_include_directories` forces
this order. Don't reorder without understanding why.

## What this depends on

- A working `<math.h>` (provided here, on the libm INTERFACE include
  path)
- Clang's freestanding `<stdint.h>` and `<float.h>`
- No symbols from libc — libm and libc are independent at the CMake
  level. A consumer that satisfies math from another source can drop
  this whole component without touching libc/libcxx.

## Component independence

- No `target_link_libraries(libm libc)` — the components are
  independent. `endian.h` is duplicated rather than shared from libc
  for the same reason.

## Replacing this component

CMake target: `wasm-cxx-shim::libm`. Don't link it (or
don't add the subdirectory) and provide your own libm. The libc and libcxx components are unaffected.

A future scenario: someone publishes a smaller or faster wasm-native
libm. At that point this component becomes redundant. Or, if you have
a Rust project that already pulls the
[`libm`](https://crates.io/crates/libm) crate, FFI-export it under the
expected C names and skip this component.
