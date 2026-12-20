/* Minimal <string.h> for wasm32-unknown-unknown.
 *
 * Declares only the mem* family and strlen, which Rust's compiler_builtins defines
 * on this target. The rest of <string.h> (the str* family, locale-aware
 * variants) is out of scope. Consumers that need it need a real libc.
 */
#ifndef _WASM_CXX_SHIM_STRING_H
#define _WASM_CXX_SHIM_STRING_H

#include <stddef.h>  /* size_t */

#ifdef __cplusplus
extern "C" {
#endif

void*  memcpy(void* __restrict dest, const void* __restrict src, size_t n);
void*  memmove(void* dest, const void* src, size_t n);
void*  memset(void* dest, int c, size_t n);
int    memcmp(const void* a, const void* b, size_t n);
size_t strlen(const char* s);

#ifdef __cplusplus
}
#endif

#endif
