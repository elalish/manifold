#include <stdarg.h>
#include <stdio.h>

/* FILE is opaque here, so the streams are distinct addresses and nothing
 * more. Nothing reads through them. */
static char stdin_file, stdout_file, stderr_file;

FILE *const stdin = (FILE *)&stdin_file;
FILE *const stdout = (FILE *)&stdout_file;
FILE *const stderr = (FILE *)&stderr_file;

int vfprintf(FILE *restrict f, const char *restrict fmt, va_list ap) {
    (void)f;
    (void)fmt;
    (void)ap;
    return 0;
}

int fprintf(FILE *restrict f, const char *restrict fmt, ...) {
    (void)f;
    (void)fmt;
    return 0;
}
