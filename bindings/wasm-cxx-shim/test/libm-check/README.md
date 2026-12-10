# libm correctness probes

Sanity-level correctness tests for every libm function the shim
ships. Not IEEE-precision conformance — these check that
`pow(2,10)=1024`, `tanh(1)≈0.7616`, `fmod(7.5,2)=1.5`, etc. against
fixed-eps tolerances.

The point isn't bit-exactness across LLVM versions; it's catching
the failure modes the no-imports check doesn't:

- A libm vendor bump (e.g., a wasi-libc rev) silently changes a
  function's behavior.
- A compile-flag change (`-fno-math-errno`, `-fno-trapping-math`,
  `-ffp-contract=off`) introduces a regression in something we
  didn't intend to touch.
- A function silently disappears from the archive (the test
  wouldn't link, surfacing the loss).

Coverage: 10 tests, exercising the 9 functions the shipped libm
defines (fmax, fmin, fmod, frexp, ldexp, nextafter, remquo, round,
scalbn: what manifold's core calls) and the 3 that
[`test/test-libm/`](../test-libm/) builds for the tests only (pow,
tanh, expm1). Every call goes through a volatile function pointer, so
clang cannot fold it to a constant and skip the archive.

A third test, `libm_shipped_symbols`, runs `llvm-nm` on the shipped
libm archive and checks that it defines exactly those 9 functions, so a
test-only function cannot drift back into it.

## Tolerances

- **1e-12** default: tight enough to catch real regressions, loose
  enough that minor accuracy variations across LLVM versions don't
  trip.
- **1e-15** for `tanh` and `expm1`, whose expected values are written
  out to full precision.
- Exact comparison where the result is exact (`fmod`, `frexp`,
  `nextafter`, `round`, special values).
- **`& 0x7`** for `remquo`'s quotient: C11 §7.12.10.3 only requires
  the low ≥3 bits of `*quo` to match the integral quotient. musl
  returns the full quotient; a different libm could legally fold.
  The mask keeps the test vendor-portable.
- The signed-zero checks on `fmin`/`fmax` test musl's ordering of -0
  below +0, which C only recommends. A libm that returns either zero
  would fail them, legitimately.

## How it's wired

```
libm_check.cpp  (compiled as C++ for WCS_TEST static-init)
        │
        ↓
   <wcs-test.h>     <math.h>
        │             │
        ↓             ↓
   wcs-test-harness.a   wasm-cxx-shim-test-libm.a (pow, tanh, expm1)
                        wasm-cxx-shim-libm.a      wasm-cxx-shim-libc.a
                            │
                            ↓
                    libm-check.wasm  →  node run.mjs
```

No libc++ involvement: `-nostdinc++` keeps libcxx out of the link;
the test source uses only `<math.h>` + `<wcs-test.h>`. Same shape as
the harness self-test, just exercising libm instead of harness
primitives.

## Files

- `libm_check.cpp` — the test source (C++, WCS_TEST registry).
- `CMakeLists.txt` — compile + link + ctest entries
  (`libm_check_imports_check`, `libm_check_run`,
  `libm_shipped_symbols`).
- `check-shipped-symbols.sh` — the `llvm-nm` check behind
  `libm_shipped_symbols`.

## Expected output

```
wasm-test-harness: starting...
[   1/  10] LibM.pow ... ok
[   2/  10] LibM.fmax_fmin ... ok
...
[  10/  10] LibM.remquo ... ok
wasm-test-harness: 10 passed, 0 failed, 10 total
```
