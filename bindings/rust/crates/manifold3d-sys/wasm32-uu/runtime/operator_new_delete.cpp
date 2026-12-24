// runtime/operator_new_delete.cpp - global operator new/delete.
//
// Reference for the symbol set + signatures we're replacing:
//   https://github.com/llvm/llvm-project/blob/main/libcxx/src/new.cpp
//
// Provides the variants manifold and its C bindings reference:
//   operator new(size_t)              everywhere
//   operator new(size_t, nothrow_t)   manifold (libc++'s temporary
//                                     buffer for std::stable_sort)
//   operator delete(void*), (void*, size_t)
//
// The array forms and the aligned, other sized or nothrow variants are
// not provided, since nothing references them. Add by demand: the zero
// imports check in CI fails if manifold starts to need one.
//
// Critical: this TU must NOT #include <new> or any other libc++
// header. We don't ship libc++ headers, and a consumer's <new> may
// re-declare std::nothrow_t with version-specific attributes. A local
// declaration of `std::nothrow_t` produces the SAME Itanium-mangled
// symbols (the ABI cares about qualified names, not declaration sites).
//
// The allocator is src/wasm_uu_rt.rs, called under its private names,
// not through malloc and free: a consumer may replace those (they are
// weak, see libc.c), and new and delete must stay paired whatever they
// resolve to. We declare them inline rather than including a header.
//
// Every operator here is weak, as in libc++, so a program that replaces
// operator new or delete (which the standard allows) wins with no
// duplicate-symbol error. Replace them as a family: a replaced new must
// come with the deletes that free its blocks, and the plain and nothrow
// forms must agree. There is no exception runtime, so a
// replacement throwing new must trap on failure, never return null.

#include <stddef.h>  // size_t

extern "C" {
void* __manifold3d_sys_malloc(size_t);
void __manifold3d_sys_free(void*);
}

#define WEAK __attribute__((weak))

namespace std {
struct nothrow_t {};
}  // namespace std

// ----------------------------------------------------------------------------
// operator new - throwing variant. The standard says "throw bad_alloc on
// failure"; we don't ship an exception runtime, so we trap.
// ----------------------------------------------------------------------------

WEAK void* operator new(size_t size) {
  void* p = __manifold3d_sys_malloc(size);
  if (!p) __builtin_trap();
  return p;
}

// ----------------------------------------------------------------------------
// operator new - nothrow variant. Returns null on failure rather than
// throwing.
// ----------------------------------------------------------------------------

WEAK void* operator new(size_t size, const std::nothrow_t&) noexcept {
  return __manifold3d_sys_malloc(size);
}

// ----------------------------------------------------------------------------
// operator delete. All end in the private free, which accepts null.
//
// Both sized and unsized variants must be provided: clang >= 14 with C++14+
// emits sized-delete calls (_ZdlPvm) by default. As the standard requires,
// the sized form calls the unsized one, so a program that replaces only
// operator new(size_t) and operator delete(void*) gets its own delete for
// manifold's sized deletes too. The size is not needed: the allocator
// reads it from its block header.
// ----------------------------------------------------------------------------

WEAK void operator delete(void* p) noexcept { __manifold3d_sys_free(p); }
WEAK void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
