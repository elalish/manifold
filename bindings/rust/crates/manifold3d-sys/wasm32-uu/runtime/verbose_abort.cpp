// runtime/verbose_abort.cpp - std::__1::__libcpp_verbose_abort.
//
// libc++ calls it where code would throw under -fno-exceptions (its
// __throw_length_error and friends, and bad_weak_ptr). Hardening checks
// in the fast mode this build uses (include/__config_site) trap directly
// and do not come here. Real implementations print a formatted message
// and abort(); we trap.
//
// Reference for the function declaration (so the symbol name + linkage
// match):
//   https://github.com/llvm/llvm-project/blob/main/libcxx/include/__verbose_abort
// Real implementation we're replacing:
//   https://github.com/llvm/llvm-project/blob/main/libcxx/src/verbose_abort.cpp
//
// Critical: this TU does NOT #include <__verbose_abort> or any libc++
// header. The Itanium ABI mangling of this symbol is `noexcept`-
// invariant, so a definition without `noexcept` still satisfies a
// reference from any libc++ version. Including the header would bring
// in version-specific declarations that may noexcept-mismatch this
// definition. The header-free pattern works across the LLVM 20 and later
// the build accepts.
//
// Mangled symbol (verified): _ZNSt3__122__libcpp_verbose_abortEPKcz
// Lives in the VERSIONED std::__1:: namespace, NOT the unversioned
// std:: of std::exception::~exception. Get this wrong and the link
// fails with a confusing missing-symbol error.

namespace std {
inline namespace __1 {

[[noreturn]]
__attribute__((__format__(__printf__, 1, 2))) void __libcpp_verbose_abort(
    const char* /*format*/, ...) noexcept {
  __builtin_trap();
}

}  // namespace __1
}  // namespace std
