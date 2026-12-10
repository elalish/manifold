/* Trimmed from upstream musl include/stdlib.h.
 * Source: https://github.com/ifduyue/musl/blob/5122f9f3c99fee366167c5de98b31546312921ab/include/stdlib.h
 * License: MIT (see LICENSES/LICENSE-musl).
 *
 * Keeps only the declarations manifold, its C bindings, its tests and
 * libc++'s headers need to compile:
 *   - the allocator and abort, which this libc implements
 *     (src/dlmalloc/, src/abort.c);
 *   - abs, labs and llabs, so a call to abs(int) is not ambiguous
 *     between libc++'s long and long long overloads;
 *   - ldiv_t, lldiv_t, ldiv and lldiv, which libc++'s <stdlib.h>
 *     wrapper uses in its inline div() overloads.
 * Of those, abs, labs, llabs, ldiv and lldiv are not implemented.
 * Every other musl declaration is gone. libc++'s <cstdlib> imports
 * names with using_if_exists, so a missing one is only an error where
 * code uses it.
 */
#ifndef _STDLIB_H
#define _STDLIB_H

#ifdef __cplusplus
extern "C" {
#endif

#include <features.h>

#if __cplusplus >= 201103L
#define NULL nullptr
#elif defined(__cplusplus)
#define NULL 0L
#else
#define NULL ((void*)0)
#endif

#define __NEED_size_t

#include <bits/alltypes.h>

void *malloc (size_t);
void *calloc (size_t, size_t);
void *realloc (void *, size_t);
void free (void *);
void *aligned_alloc(size_t, size_t);

_Noreturn void abort (void);

int abs (int);
long labs (long);
long long llabs (long long);

typedef struct { long quot, rem; } ldiv_t;
typedef struct { long long quot, rem; } lldiv_t;

ldiv_t ldiv (long, long);
lldiv_t lldiv (long long, long long);

#ifdef __cplusplus
}
#endif

#endif
