/* Trimmed from upstream musl include/stdio.h.
 * Source: https://github.com/ifduyue/musl/blob/5122f9f3c99fee366167c5de98b31546312921ab/include/stdio.h
 * License: MIT (see ../LICENSES/LICENSE-musl).
 *
 * Keeps what this crate implements, and the declarations manifold, its
 * C bindings, its tests and libc++'s headers need to compile:
 *   - FILE, stderr and fprintf, which runtime/stdio.c implements as
 *     discarding stubs. The C bindings call fprintf on stderr;
 *   - EOF, which libc++'s char_traits uses;
 *   - remove, because libc++'s <cstdio> imports ::remove into std with
 *     using_if_exists, and if there is no ::remove, the unresolved
 *     import makes every call to the std::remove algorithm an error.
 * remove is not implemented. Every other musl declaration
 * is gone.
 */
#ifndef _STDIO_H
#define _STDIO_H

#ifdef __cplusplus
extern "C" {
#endif

#include <features.h>

#define __NEED_FILE

#include <bits/alltypes.h>

#undef EOF
#define EOF (-1)

extern FILE *const stderr;

#define stderr (stderr)

int remove(const char *);

int fprintf(FILE *__restrict, const char *__restrict, ...);

#ifdef __cplusplus
}
#endif

#endif
