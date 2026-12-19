/* runtime/libc.c - the C library names manifold links, as weak symbols.
 *
 * Each forwards to a private name that src/wasm_uu_rt.rs defines in Rust.
 * They are weak so that a strong definition elsewhere in the link (a
 * consumer's own malloc, say) wins with no duplicate-symbol error. Stable
 * Rust cannot emit weak symbols, which is why these are C.
 *
 * Replace malloc and free together: manifold frees what it mallocs, so
 * the two must come from the same allocator. Keep both in this one file,
 * so that against another weak pair they resolve together. C++ operator new and
 * delete (runtime/operator_new_delete.cpp) call the private names directly, so
 * they stay paired either way.
 *
 * If two definitions of a name are both weak, which one the linker keeps
 * depends on link order, so a weak definition elsewhere may or may not
 * replace ours.
 *
 * Rust's compiler_builtins defines none of the four libm names here on
 * the supported toolchains. If a later release defines one, which weak
 * definition the link keeps should not matter: compiler_builtins builds
 * the same libm code as the libm crate, and src/wasm_uu_rt.rs says why
 * the results manifold uses do not depend on the libm.
 */

#include <stddef.h>

void* __manifold3d_sys_malloc(size_t size);
void __manifold3d_sys_free(void* p);
_Noreturn void __manifold3d_sys_abort(void);
double __manifold3d_sys_frexp(double x, int* exp);
double __manifold3d_sys_nextafter(double x, double y);
double __manifold3d_sys_remquo(double x, double y, int* quo);
double __manifold3d_sys_scalbn(double x, int n);

__attribute__((weak)) void* malloc(size_t size) {
  return __manifold3d_sys_malloc(size);
}

__attribute__((weak)) void free(void* p) { __manifold3d_sys_free(p); }

__attribute__((weak)) _Noreturn void abort(void) { __manifold3d_sys_abort(); }

__attribute__((weak)) double frexp(double x, int* exp) {
  return __manifold3d_sys_frexp(x, exp);
}

__attribute__((weak)) double nextafter(double x, double y) {
  return __manifold3d_sys_nextafter(x, y);
}

__attribute__((weak)) double remquo(double x, double y, int* quo) {
  return __manifold3d_sys_remquo(x, y, quo);
}

__attribute__((weak)) double scalbn(double x, int n) {
  return __manifold3d_sys_scalbn(x, n);
}
