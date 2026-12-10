/* Trimmed from upstream musl include/stdio.h.
 * Source: https://github.com/ifduyue/musl/blob/5122f9f3c99fee366167c5de98b31546312921ab/include/stdio.h
 * License: MIT (see LICENSES/LICENSE-musl).
 *
 * Keeps what this libc implements, and the declarations manifold, its
 * C bindings, its tests and libc++'s headers need to compile:
 *   - FILE, stdin/stdout/stderr, fprintf and vfprintf, which this libc
 *     implements as discarding stubs (src/stdio.c). The C bindings call
 *     fprintf on stderr;
 *   - EOF, which libc++'s char_traits uses;
 *   - remove, because libc++'s <cstdio> imports ::remove into std with
 *     using_if_exists, and if there is no ::remove, the unresolved
 *     import makes every call to the std::remove algorithm an error;
 *   - printf, which manifold's test_main.cpp names in a function the
 *     tests never call.
 * remove and printf are not implemented. Every other musl declaration
 * is gone.
 */
#ifndef _STDIO_H
#define _STDIO_H

#ifdef __cplusplus
extern "C" {
#endif

#include <features.h>

#define __NEED_FILE
#define __NEED___isoc_va_list

#include <bits/alltypes.h>

#undef EOF
#define EOF (-1)

extern FILE *const stdin;
extern FILE *const stdout;
extern FILE *const stderr;

#define stdin  (stdin)
#define stdout (stdout)
#define stderr (stderr)

int remove(const char *);

int printf(const char *__restrict, ...);
int fprintf(FILE *__restrict, const char *__restrict, ...);
int vfprintf(FILE *__restrict, const char *__restrict, __isoc_va_list);

#ifdef __cplusplus
}
#endif

#endif
