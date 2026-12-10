# LICENSES

License texts for third-party code vendored into wasm-cxx-shim. The
shim's own code is Apache-2.0, like the rest of manifold (see
`../LICENSE`). These files cover the upstream code it redistributes,
which keeps its own license.

| File | License | Covers |
|---|---|---|
| `LICENSE-musl` | MIT | musl sources under `libc/src/musl/`, `libm/src/musl/` and `test/test-libm/musl/`, the headers under `libm/src/internal/` except the shim's own `endian.h`, the vendored header `libm/include/math.h`, the headers `libc/include/stdio.h` and `libc/include/stdlib.h` trimmed from musl's, and the musl-derived `features.h` and `bits/alltypes.h` under both `libc/include/` and `libm/include/` |
| `LICENSE-dlmalloc` | CC0 (public domain) | `libc/src/dlmalloc/malloc.c` (Doug Lea malloc 2.8.6 as wasi-libc carries it) |
| `LICENSE-llvm` | Apache-2.0 WITH LLVM-exception (libc++'s `LICENSE.TXT` at `llvmorg-20.1.8`) | `support/include/__config_site` (adapted), the parts of `support/libcxx-extras.cpp` adapted from libc++'s `src/memory.cpp`, `src/new_helpers.cpp`, `src/bind.cpp` and `src/memory_resource.cpp`, and the wasi-libc-derived files below |

In addition, several files under `test/test-libm/musl/` carry their
own per-file copyright headers (FreeBSD/Sun Microsystems in `expm1.c`,
Arm Limited in `pow.c` and the exp and pow data tables). Those headers
are preserved verbatim within each file. Their terms are permissive
and compatible with the rest.

The musl code comes through wasi-libc's musl tree, which includes
wasi-libc's own changes and its `arch/wasm32` headers. wasi-libc offers
those under MIT as well.

The wasi-libc-derived wrapper code (`libc/src/dlmalloc/dlmalloc.c`,
`libc/src/dlmalloc/sbrk.c`) is licensed by wasi-libc under Apache-2.0
WITH LLVM-exception, Apache-2.0 or MIT. The shim redistributes it under
Apache-2.0 WITH LLVM-exception, whose text is `LICENSE-llvm`.

## Sources

- musl libc: https://www.musl-libc.org/ (mirror: https://github.com/ifduyue/musl)
- wasi-libc: https://github.com/WebAssembly/wasi-libc
- dlmalloc: https://gee.cs.oswego.edu/pub/misc/malloc.c
- libc++: https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/libcxx
