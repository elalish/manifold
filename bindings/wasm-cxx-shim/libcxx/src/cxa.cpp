// libcxx/src/cxa.cpp — Itanium C++ ABI runtime support stubs.
//
// Documented in libcxx/README.md. None of these does any "real" work
// in the libc++abi sense — they're the minimum bodies that satisfy
// linker references from libc++ headers and from compiler-emitted code.
//
// Reference (real implementations we're stubbing):
//   __cxa_atexit:
//   https://github.com/llvm/llvm-project/blob/main/libcxxabi/src/cxa_aux_runtime.cpp
//   __cxa_pure_virtual:
//   https://github.com/llvm/llvm-project/blob/main/libcxxabi/src/cxa_virtual.cpp
// Itanium C++ ABI spec for these symbols:
//   https://itanium-cxx-abi.github.io/cxx-abi/abi.html

extern "C" {

// __cxa_atexit registers a destructor for a static-storage-duration
// object. On wasm there's no process exit and we never run the
// destructors, so we acknowledge the registration ("success") and
// forget. Static destructor order is "never runs" — document loudly
// in libcxx/README.md.
int __cxa_atexit(void (* /*func*/)(void*), void* /*arg*/,
                 void* /*dso_handle*/) {
  return 0;
}

// Called when a pure virtual function is invoked through a vtable —
// always a programming error (e.g., calling a virtual from a base-class
// constructor before the derived vtable is set up). Trap.
[[noreturn]] void __cxa_pure_virtual() { __builtin_trap(); }

// No __cxa_throw or __cxa_throw_bad_array_new_length. Consumers
// compile -fno-exceptions, and nothing in manifold or its tests
// references either, so a consumer that does throw gets a link error
// rather than a trap at run time.

// Static-storage-duration handle, referenced by __cxa_atexit call sites
// the compiler emits for thread-local / module-scoped destructors. The
// pointed-to value is opaque; only its address matters.
void* __dso_handle = nullptr;

}  // extern "C"
