# LICENSES

License texts for third-party code in `wasm32-uu/`. The crate's own
code is Apache-2.0 (see `../../LICENSE`). The files below keep their
own licenses. A package made by `scripts/stage-package.py` also
bundles manifold and oneTBB (see the License section of the
README).

| File | License | Covers |
|---|---|---|
| `LICENSE-musl` | MIT | the C headers in `libc-include/` trimmed from musl (through wasi-libc's musl tree): `math.h`, `stdio.h`, `stdlib.h`, and the musl-derived parts of `features.h` and `bits/alltypes.h` |
| `LICENSE-llvm` | Apache-2.0 WITH LLVM-exception (libc++'s `LICENSE.TXT` at `llvmorg-20.1.8`) | `include/__config_site` (adapted from libc++'s), and the parts of `libcxx-extras.cpp` adapted from libc++'s `src/memory.cpp` and `src/new_helpers.cpp` |

These files came to this crate from wasm-cxx-shim, which carries the
same texts.

## Sources

- musl libc: https://www.musl-libc.org/
- wasi-libc: https://github.com/WebAssembly/wasi-libc
- libc++: https://github.com/llvm/llvm-project/tree/llvmorg-20.1.8/libcxx
