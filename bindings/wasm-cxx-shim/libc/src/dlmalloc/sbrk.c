/* libc/src/dlmalloc/sbrk.c — synthetic sbrk over wasm memory.grow.
 *
 * Adapted from WebAssembly/wasi-libc/libc-bottom-half/sources/sbrk.c
 * at 41edcb99. wasi-libc licenses it under Apache-2.0 WITH
 * LLVM-exception, Apache-2.0 or MIT, and it is used here under the first.
 * Wraps __builtin_wasm_memory_grow / __builtin_wasm_memory_size so
 * dlmalloc's MORECORE call resolves entirely in-wasm — no WASI
 * import, despite the function being named `sbrk`.
 *
 * Contract dlmalloc requires (per malloc.c):
 *   sbrk(0)        → current break (top of valid linear memory)
 *   sbrk(n>0)      → grow by n bytes; return old break
 *   sbrk(n<0)      -> traps. MORECORE_CANNOT_TRIM=1 stops trimming,
 *                    but sys_alloc still gives back a partial segment
 *                    with a negative sbrk when extending it fails (see
 *                    libc/README.md, "Sharing linear memory").
 *   on OOM         → return (void*)-1
 *
 * dlmalloc rounds requests up to its granularity, which under our
 * cocktail equals the wasm page size, so increment is always a
 * multiple of PAGESIZE in practice. The trap on misuse is defensive.
 */

#include <stddef.h>
#include <stdint.h>

#define PAGESIZE 65536

void* sbrk(intptr_t increment) {
    if (increment == 0) {
        return (void*)(__builtin_wasm_memory_size(0) * PAGESIZE);
    }
    if (increment < 0 || (increment % PAGESIZE) != 0) {
        __builtin_trap();
    }
    uintptr_t old = __builtin_wasm_memory_grow(0, (uintptr_t)increment / PAGESIZE);
    if (old == SIZE_MAX) {
        return (void*)-1;
    }
    return (void*)(old * PAGESIZE);
}
