# libc — minimal C standard library subset

Provides the C runtime symbols required by `wasm32-unknown-unknown`
consumers that use `std::vector`, `std::string`, and other STL types
that need an allocator and a memory-copy primitive.

## Symbols provided

Allocator (dlmalloc):
- `malloc`, `free`, `calloc`, `realloc`, `aligned_alloc`

Memory + string ops (musl):
- `memcpy`, `memmove`, `memset`, `memcmp`, `strlen`

Process control (hand-written):
- `abort` - executes a wasm `unreachable` trap, the same as the libcxx
  component's `__libcpp_verbose_abort`. Nothing runs
  after it and nothing is printed.

Output (hand-written, discarding):
- `stdin`, `stdout`, `stderr` - distinct dummy `FILE` objects.
- `fprintf`, `vfprintf` - drop the output and return 0. The format
  string and arguments are not read. They exist because a library may
  print a diagnostic just before it aborts. Every other stdio function
  still fails to link.

Internal-only:
- `sbrk` — synthetic, wraps `__builtin_wasm_memory_grow`. Despite the
  name, this is **not a syscall**; it produces no WASI imports.

## Headers provided

A small set of musl-style headers consumers (and libc++) need to
compile against this shim:

| Header | Origin | Notes |
|---|---|---|
| `<string.h>` | hand-written | declares mem* family + `strlen` |
| `<endian.h>` | hand-written | wasm-cxx-shim's endian shim |
| `<features.h>` | musl-derived | source-feature flags + `__restrict`, `__inline`, `_Noreturn` |
| `<bits/alltypes.h>` | musl-derived (hand-written subset) | musl-style typedef provider keyed off `__NEED_*` macros (size_t, FILE, mbstate_t, …) |
| `<stdlib.h>` | trimmed from upstream musl | allocator API, `abort`, `abs`/`labs`/`llabs`, `ldiv`/`lldiv` and their types |
| `<stdio.h>` | trimmed from upstream musl | `FILE`, `stdin`/`stdout`/`stderr`, `EOF`, `fprintf`/`vfprintf`, `printf`, `remove` |
| `<assert.h>` | hand-written | `assert` traps unless `NDEBUG` |
| `<time.h>` | hand-written | `time_t` only, for libc++'s `<chrono>`; no `time()`/`clock_gettime()` |

`<stdlib.h>` and `<stdio.h>` keep only the declarations manifold, its
C bindings, its tests and libc++'s headers need to compile; each
header's top comment says why each one is there. libc++'s `<cstdlib>`
and `<cstdio>` import names with `using_if_exists`, so a name left out
is an error only where code uses it. A few declared functions are not
implemented (`abs`, `labs`, `llabs`, `ldiv`, `lldiv`, `printf`,
`remove`). Calling one of those, or any function the headers leave
out, fails to compile or link. That's intentional: the runtime
symbols are explicitly *not* in scope.

## Symbols NOT provided

By demand only. Not in scope:

- `posix_memalign`, `malloc_usable_size` — add when a consumer needs them.
- `errno` global, `errno.h` macros — dlmalloc is configured with
  `LACKS_ERRNO_H`; no consumer has asked for them yet.
- POSIX/syscall wrappers (`open`, `read`, `clock_gettime`, etc.) —
  permanently out of scope. If your code needs these, you want WASI SDK
  instead of this shim.
- Threading primitives — out of scope.
- `string.h` beyond the `mem*` family (the `str*` family, locale-aware
  variants, etc.) — add by demand.

## Source provenance

| File | Upstream | License | Notes |
|---|---|---|---|
| `src/abort.c` | hand-written | Apache-2.0 | `abort()` as `__builtin_trap()` |
| `src/stdio.c` | hand-written | Apache-2.0 | dummy `stdin`/`stdout`/`stderr`, discarding `fprintf`/`vfprintf` |
| `src/dlmalloc/malloc.c` | [WebAssembly/wasi-libc `dlmalloc/src/malloc.c` at `41edcb99`](https://github.com/WebAssembly/wasi-libc/blob/41edcb99e3b6a0b6ca5d07f4a442a8f730942136/dlmalloc/src/malloc.c) (Doug Lea malloc 2.8.6 with wasi-libc's changes, marked `__wasilibc_unmodified_upstream`) | CC0 / public domain | unmodified from wasi-libc |
| `src/dlmalloc/dlmalloc.c` | derived from [wasi-libc `dlmalloc/src/dlmalloc.c`](https://github.com/WebAssembly/wasi-libc/blob/41edcb99e3b6a0b6ca5d07f4a442a8f730942136/dlmalloc/src/dlmalloc.c) | Apache-2.0 WITH LLVM-exception (wasi-libc also offers Apache-2.0 or MIT) | trimmed: drops musl alias machinery, `<malloc.h>`/`<errno.h>` deps, `posix_memalign`/`malloc_usable_size`. Hardcodes wasm page size; inlines `ENOMEM`/`EINVAL` |
| `src/dlmalloc/sbrk.c` | derived from [wasi-libc `libc-bottom-half/sources/sbrk.c`](https://github.com/WebAssembly/wasi-libc/blob/41edcb99e3b6a0b6ca5d07f4a442a8f730942136/libc-bottom-half/sources/sbrk.c) | Apache-2.0 WITH LLVM-exception (wasi-libc also offers Apache-2.0 or MIT) | trimmed: `<errno.h>`/`<unistd.h>`/`<stdlib.h>` deps, `errno` set on OOM |
| `src/musl/memcpy.c`,<br>`src/musl/memmove.c`,<br>`src/musl/memset.c`,<br>`src/musl/memcmp.c`,<br>`src/musl/strlen.c` | [wasi-libc/libc-top-half/musl/src/string/ at `41edcb99`](https://github.com/WebAssembly/wasi-libc/tree/41edcb99e3b6a0b6ca5d07f4a442a8f730942136/libc-top-half/musl/src/string) (musl) | MIT | unmodified from wasi-libc (musl uses a project-wide LICENSE; no per-file headers to preserve) |

The wasi-libc-derived files inherit wasm-specific tweaks already applied
by the WASI SDK team — most importantly the bulk-memory threshold gating
in `mem*.c`.

## dlmalloc cocktail

The `#define`s in `dlmalloc.c` configure malloc.c for freestanding wasm32.
Concrete values:

```c
HAVE_MMAP=0           MORECORE_CANNOT_TRIM=1
ABORT=__builtin_unreachable()
LACKS_TIME_H=1        LACKS_ERRNO_H=1       LACKS_STDLIB_H=1
LACKS_STRING_H=1      LACKS_UNISTD_H=1      LACKS_SCHED_H=1
LACKS_SYS_PARAM_H=1   LACKS_SYS_TYPES_H=1   LACKS_FCNTL_H=1
NO_MALLINFO=1         NO_MALLOC_STATS=1
MALLOC_ALIGNMENT=16   USE_DL_PREFIX=1       DLMALLOC_EXPORT=static inline
malloc_getpagesize=65536
ENOMEM=12             EINVAL=22
MALLOC_FAILURE_ACTION=/* no-op */
```

Plus `BULK_MEMORY_THRESHOLD=200` (passed to musl `mem*.c` from
`libc/CMakeLists.txt`).

The authoritative copy is `src/dlmalloc/dlmalloc.c`. Don't change a
single value there without updating this table. The cocktail is
load-bearing for wasm correctness.

## Sharing linear memory with another allocator

In a Rust program on `wasm32-unknown-unknown`, Rust's `System`
allocator (its own dlmalloc port) calls `memory.grow` directly, so
pages can be taken between two of our `sbrk` calls. That works:

- `sbrk` returns the start of the pages its own `memory.grow` call
  added, never a remembered break, so it only hands dlmalloc pages
  nobody else has.
- When the new pages do not follow dlmalloc's current top, `sys_alloc`
  in `malloc.c` uses them anyway as a new segment (the "partial
  failure" path under `MORECORE_CONTIGUOUS`), asking for more if the
  first piece is too small. Free space on the two sides of a foreign
  region is never merged.
- The initial heap, `__heap_base` to `__heap_end`, is ours alone.
  Rust's allocator only uses pages it grows.

`test/malloc-check/` grows memory between mallocs and checks that no
allocation overlaps the foreign pages, that their contents survive,
and that the heap keeps growing above them. A mutated `sbrk` that
returns a remembered break fails it.

Two costs remain. The two heaps never give memory back to each other,
since wasm memory cannot shrink, so peak use is the sum of both peaks.
And one out-of-memory path traps instead of returning null: if the
second `sbrk` for a non-contiguous segment fails, dlmalloc gives the
first piece back with a negative `sbrk`, and ours traps on negative
increments, as wasi-libc's does.

## What this depends on

- A wasm-ld-provided `__heap_base` symbol — the linker generates it
  pointing at the top of static data. dlmalloc/sbrk grow upward from
  there. wasm-ld provides this for any wasm output by default.
- Clang's freestanding `<stddef.h>` and `<stdint.h>` headers (for
  `size_t`, `intptr_t`, `SIZE_MAX`).
- Bulk-memory wasm feature (default-on for clang ≥ 16 on wasm32). If a
  consumer disables it (`-mno-bulk-memory`), the musl `mem*` functions
  silently fall back to their inline byte/word loops; no link-time
  effect.

## Component independence

This component does **not** link `wasm-cxx-shim::libm` or
`wasm-cxx-shim::libcxx`. A downstream consumer can use this libc
without the others — say, a numeric Rust crate that only needs
`malloc` + `memcpy`. The CMake target is `wasm-cxx-shim::libc`.

## Replacing this component

If you have a better allocator or memory routines (e.g., a custom
arena allocator, or a future wasm-native allocator that beats
dlmalloc's binary size), don't link this component's
archive and provide the symbols yourself.
The libm and libcxx components are unaffected.

`libcxx`'s `operator new` calls `malloc()` directly; if you replace
this libc, your replacement must define a malloc that takes
`size_t` and returns `void*`. Same shape for `free`, `aligned_alloc`.
