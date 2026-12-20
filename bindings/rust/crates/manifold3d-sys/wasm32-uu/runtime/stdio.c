#include <stdio.h>

/* The C bindings' fprintf on stderr, as discarding stubs. Both are weak,
 * like the names in libc.c, so a program's own definitions win.
 *
 * FILE is opaque here, so the streams are distinct addresses and nothing
 * more. Nothing reads through them. */
static char stderr_file;

__attribute__((weak)) FILE* const stderr = (FILE*)&stderr_file;

__attribute__((weak)) int fprintf(FILE* restrict f, const char* restrict fmt,
                                  ...) {
  (void)f;
  (void)fmt;
  return 0;
}
