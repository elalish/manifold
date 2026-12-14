// runtime/operator_new_delete.cpp - global operator new/delete.
//
// Reference for the symbol set + signatures we're replacing:
//   https://github.com/llvm/llvm-project/blob/main/libcxx/src/new.cpp
//
// Provides the variants manifold, its C bindings and its tests reference,
// and the aligned pair:
//   operator new(size_t)              everywhere
//   operator new(size_t, nothrow_t)   manifold (libc++'s temporary
//                                     buffer for std::stable_sort)
//   operator new(size_t, align_val_t) nothing in manifold at the moment
//   operator delete(void*), (void*, size_t), (void*, align_val_t)
//
// The sized aligned delete is left out: only -O0 code references it
// (std::allocator<T>::deallocate keeps libc++'s run-time over-alignment
// branch there), and build.rs builds manifold Release and this file -Os.
//
// The array forms and the other aligned, sized or nothrow variants
// are not provided, since nothing references them. Add by demand.
//
// Critical: this TU must NOT #include <new> or any other libc++
// header. We don't ship libc++ headers, and a consumer's <new> may
// re-declare std::nothrow_t / std::align_val_t with version-specific
// attributes. Local declarations of `std::nothrow_t` and
// `std::align_val_t` produce the SAME Itanium-mangled symbols (the
// ABI cares about qualified names, not declaration sites).
//
// The allocator is src/wasm_uu_rt.rs, called under its private names,
// not through malloc and free: a consumer may replace those (they are
// weak, see libc.c), and new and delete must stay paired whatever they
// resolve to. We declare them inline rather than including a header.
//
// Every operator here is weak, as in libc++, so a program that replaces
// operator new or delete (which the standard allows) wins with no
// duplicate-symbol error. Replace them as a family: a replaced new must
// come with the deletes that free its blocks, and the plain, nothrow and
// aligned forms must agree. There is no exception runtime, so a
// replacement throwing new must trap on failure, never return null.

#include <stddef.h>  // size_t

extern "C" {
void* __manifold3d_sys_malloc(size_t);
void __manifold3d_sys_free(void*);
void* __manifold3d_sys_aligned_alloc(size_t alignment, size_t size);
}

#define WEAK __attribute__((weak))

namespace std {
struct nothrow_t {};
enum class align_val_t : size_t {};
}  // namespace std

// ----------------------------------------------------------------------------
// operator new - throwing variants. The standard says "throw bad_alloc on
// failure"; we don't ship an exception runtime, so we trap. Consumers
// compiling -fno-exceptions get the throw paths stripped, leaving just
// the malloc result.
// ----------------------------------------------------------------------------

WEAK void* operator new(size_t size) {
  void* p = __manifold3d_sys_malloc(size);
  if (!p) __builtin_trap();
  return p;
}

WEAK void* operator new(size_t size, std::align_val_t align) {
  // Ours (src/wasm_uu_rt.rs) takes any size, so unlike C11
  // aligned_alloc the size needs no rounding to the alignment.
  void* p = __manifold3d_sys_aligned_alloc(static_cast<size_t>(align), size);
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
WEAK void operator delete(void* p, std::align_val_t) noexcept {
  __manifold3d_sys_free(p);
}
