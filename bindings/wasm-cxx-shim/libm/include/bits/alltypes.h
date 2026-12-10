/* wasm-cxx-shim hand-rolled <bits/alltypes.h>.
 *
 * SHARED HEADER: this exact content is duplicated in both
 *   libc/include/bits/alltypes.h
 *   libm/include/bits/alltypes.h
 * — must stay byte-for-byte identical. See the matching note in
 * features.h for why.
 *
 * In musl, alltypes.h is GENERATED per-arch from alltypes.h.in via a
 * sed-substitution pass that fills in TYPEDEF macros. We hand-write it
 * here, covering ONLY the __NEED_* macros that headers we ship, and
 * libc++'s <__mbstate_t.h>, actually set. Add new __NEED_* blocks here, not by importing musl's .h.in.
 *
 * On wasm32:
 *   * size_t == unsigned long  (clang's choice for wasm32)
 *   * float_t/double_t == float/double  (since __FLT_EVAL_METHOD__ == 0)
 *
 * IMPORTANT: this file is intentionally NOT include-guarded. Musl
 * headers each set their own subset of __NEED_* macros and re-include
 * <bits/alltypes.h> — relying on the per-typedef __DEFINED_* interlock
 * to make repeat inclusion safe. An outer include guard would break
 * that pattern: a second inclusion (with a different __NEED_* set)
 * would short-circuit before emitting the new typedefs.
 */

/* size_t */
#if defined(__NEED_size_t) && !defined(__DEFINED_size_t)
typedef unsigned long size_t;
#define __DEFINED_size_t
#endif

/* mbstate_t — opaque, sized for any plausible state machine. libc++'s
 * <__mbstate_t.h> asks for it with __NEED_mbstate_t when it finds a
 * musl-style <bits/alltypes.h>. */
#if defined(__NEED_mbstate_t) && !defined(__DEFINED_mbstate_t)
typedef struct __mbstate_t {
    unsigned __opaque1;
    unsigned __opaque2;
} mbstate_t;
#define __DEFINED_mbstate_t
#endif

/* FILE — wasm32 has no real stdio, so this is an opaque type. The
 * shim's fprintf takes a FILE* and drops its output. */
#if defined(__NEED_FILE) && !defined(__DEFINED_FILE)
typedef struct _IO_FILE FILE;
#define __DEFINED_FILE
#endif

/* __isoc_va_list, for the vfprintf declaration in stdio.h */
#if defined(__NEED___isoc_va_list) && !defined(__DEFINED___isoc_va_list)
typedef __builtin_va_list __isoc_va_list;
#define __DEFINED___isoc_va_list
#endif

/* float_t / double_t — clang on wasm32 has __FLT_EVAL_METHOD__ == 0,
 * so they are simply float / double. */
#if defined(__NEED_float_t) && !defined(__DEFINED_float_t)
typedef float float_t;
#define __DEFINED_float_t
#endif

#if defined(__NEED_double_t) && !defined(__DEFINED_double_t)
typedef double double_t;
#define __DEFINED_double_t
#endif
