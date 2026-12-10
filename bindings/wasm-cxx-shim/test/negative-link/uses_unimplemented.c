// test/negative-link/uses_unimplemented.c
//
// Calls a representative sample of declared-but-unimplemented libc
// functions. Exists to be DELIBERATELY UNBUILDABLE: the corresponding
// expect-link-failure.sh wrapper asserts that compiling+linking this
// TU into wasm fails. If the build ever succeeds, someone added an
// implementation that shouldn't be there — and our README's "calling
// these produces a link-time error" claim has silently regressed.
//
// Two categories of out-of-scope functions covered:
//   1. Declared by our shipped headers but unimplemented in our libc:
//      remove and printf. <stdio.h> declares them only because
//      libc++'s <cstdio> and manifold's test_main.cpp name them.
//      Compile succeeds; link fails with undefined symbol.
//   2. NOT declared by our headers (they declare only what manifold,
//      its C bindings and its tests need to compile). Reach them via
//      extern declarations so the compile step also succeeds and the
//      link is the thing that fails.
//
// What keeps these calls alive against -Os dead-stripping: the
// expect-link-failure.sh script passes `--export=unimplemented_calls`
// to wasm-ld. Without that, --no-entry would dead-strip the entire
// function; with it, the function body's calls to fopen/etc. are
// preserved (the compiler can't prove fopen's side effects empty
// without seeing its implementation, so it can't elide the call).

#include <stdio.h>
#include <stdlib.h>

// Category 2: extern declarations bypass the missing-from-headers
// check; the link still has nothing to resolve them against.
extern FILE* fopen(const char*, const char*);
extern int  fclose(FILE*);
extern int  rename(const char*, const char*);
extern int  system(const char*);
extern int  clock_gettime(int, void*);
extern int  open(const char*, int, ...);
extern int  read(int, void*, unsigned long);
extern int  close(int);

void unimplemented_calls(void) {
    // Category 1: declared by our <stdio.h>, not implemented.
    // printf with a conversion, so clang cannot turn it into putchar.
    printf("%d", remove("/tmp/x"));

    // Category 2: not declared by our headers.
    FILE* f = fopen("/tmp/x", "r");
    fclose(f);
    rename("/tmp/x", "/tmp/y");
    (void)system("ls");
    clock_gettime(0, (void*)0);
    int fd = open("/tmp/x", 0);
    char buf[16];
    read(fd, buf, sizeof(buf));
    close(fd);
}
