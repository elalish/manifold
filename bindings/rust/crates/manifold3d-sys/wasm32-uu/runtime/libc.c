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
 * build.rs defines MANIFOLD3D_BUILTINS_HAS_<name> for each of the libm
 * names that Rust's compiler_builtins already defines on the target, and
 * the wrapper for that name is left out. compiler_builtins' definitions
 * are weak too, so defining ours as well would make the winner depend on
 * link order. The names are BUILTINS_GATED in build/wasm.rs.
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

#ifndef MANIFOLD3D_BUILTINS_HAS_frexp
__attribute__((weak)) double frexp(double x, int* exp) {
  return __manifold3d_sys_frexp(x, exp);
}
#endif

#ifndef MANIFOLD3D_BUILTINS_HAS_nextafter
__attribute__((weak)) double nextafter(double x, double y) {
  return __manifold3d_sys_nextafter(x, y);
}
#endif

#ifndef MANIFOLD3D_BUILTINS_HAS_remquo
__attribute__((weak)) double remquo(double x, double y, int* quo) {
  return __manifold3d_sys_remquo(x, y, quo);
}
#endif

#ifndef MANIFOLD3D_BUILTINS_HAS_scalbn
__attribute__((weak)) double scalbn(double x, int n) {
  return __manifold3d_sys_scalbn(x, n);
}
#endif
