// clang-format off
// Adapted from libc++ (see LICENSES/README.md) and kept close to it, so the
// repo's format check leaves this file as it is.
//
// wasm32-uu/libcxx-extras.cpp
//
// The libc++ source-file symbols manifold pulls in. This target has no
// libc++.a, so the build compiles them here:
//   * std::__1::__shared_count / __shared_weak_count out-of-line
//     methods (from libc++'s src/memory.cpp)
//   * the std::nothrow global (from libc++'s src/new_helpers.cpp)
//
// Including <memory> couples this file to libc++'s `__shared_count` /
// `__shared_weak_count` class layout. If a libc++ release changes it,
// this file breaks silently. The crate's integration tests, run on
// wasm32-unknown-unknown in CI, exercise shared_ptr through manifold
// and are what would notice. Redeclaring the classes locally with
// matching layouts would be fragile in a different way.
//
// Runtime semantics: refcount manipulation is non-atomic (correct
// for our single-threaded wasm). The last strong release calls the
// derived class's `__on_zero_shared()`, which destroys the managed
// object, and the last weak release (`__release_weak` below) its
// `__on_zero_shared_weak()`, which frees the control block. Lifetime
// correctness holds for single-threaded use; do not assume it
// generalizes to a future threaded build.
//
// References (the upstream files we're emulating):
//   https://github.com/llvm/llvm-project/blob/release/20.x/libcxx/src/memory.cpp
//   https://github.com/llvm/llvm-project/blob/release/20.x/libcxx/src/new_helpers.cpp

#include <memory>
#include <new>
#include <typeinfo>

// ---- std::nothrow (from new_helpers.cpp) ----

namespace std {  // intentionally NOT versioned (matches libc++ upstream)

const nothrow_t nothrow{};

}  // namespace std

// ---- shared_count/__shared_weak_count
//      out-of-line methods (from memory.cpp) ----

namespace std { inline namespace __1 {

__shared_count::~__shared_count() {}
__shared_weak_count::~__shared_weak_count() {}

void __shared_weak_count::__release_weak() noexcept {
    if (--__shared_weak_owners_ == -1) {
        __on_zero_shared_weak();
    }
}

__shared_weak_count* __shared_weak_count::lock() noexcept {
    long object_owners = __shared_owners_;
    while (object_owners != -1) {
        // single-threaded: just bump and return
        __shared_owners_ = object_owners + 1;
        return this;
    }
    return nullptr;
}

const void* __shared_weak_count::__get_deleter(const type_info&) const noexcept {
    return nullptr;
}

}}  // namespace std::__1
