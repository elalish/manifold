// test/smoke/smoke.cpp — STL-using smoke test.
//
// Exercises the canonical "vector + unordered_map + virtual dtor" path
// through libc++:
//   * std::vector<int> push_back / iteration → operator new (vector
//     growth), memcpy/memmove (relocation), sized operator delete
//   * std::unordered_map<int,int> insert / iterate → __next_prime (in
//     libcxx/src/stubs.cpp), bucket allocation through operator new
//   * Virtual class with virtual dtor through a base pointer →
//     vtables and virtual dispatch
//   * std::bind with std::placeholders, whose globals are referenced at
//     -O0 (smoke_O0 links support/libcxx-extras.cpp for them)
//   * std::sqrt from <cmath>, which clang lowers to the f64.sqrt
//     instruction, and std::fmod -> libm. The arguments are volatile
//     so clang cannot fold either call away.
//
// Compiled with the consumer's libc++ headers + our __config_site
// override that disables threads/filesystem/locale/etc. Linked
// against the three shim components.
//
// Returns:
//   sum(1..5)            = 15
//   sum(squares 1..5)    = 1+4+9+16+25 = 55  (from unordered_map values)
//   Impl(7).compute()    = 7
//   sqrt(1024)           = 32
//   fmod(8, 3)           = 2
//   bind(minus, _2, _1)(1, 4) = 4 - 1 = 3
//   ───────────────────────────
//   total                = 114

#include <cmath>
#include <functional>
#include <unordered_map>
#include <vector>

struct Base {
  virtual ~Base() = default;
  virtual int compute() const = 0;
};

struct Impl : Base {
  int v;
  Impl(int v_) : v(v_) {}
  int compute() const override { return v; }
};

extern "C" int run() {
  std::vector<int> nums;
  for (int i = 1; i <= 5; ++i) {
    nums.push_back(i);
  }
  int sum = 0;
  for (int n : nums) sum += n;  // 15

  std::unordered_map<int, int> squares;
  for (int n : nums) squares[n] = n * n;
  int sumsq = 0;
  for (auto& kv : squares) sumsq += kv.second;  // 1+4+9+16+25 = 55

  Base* p = new Impl(7);
  int x = p->compute();  // 7
  delete p;

  volatile double n1024 = 1024.0, eight = 8.0, three = 3.0;
  int s = static_cast<int>(std::sqrt(n1024));         // 32
  int z = static_cast<int>(std::fmod(eight, three));  // 2

  // Arguments swapped through the placeholders: (a, b) -> b - a.
  auto swapped_minus = std::bind(std::minus<int>(), std::placeholders::_2,
                                 std::placeholders::_1);
  int b = swapped_minus(1, 4);  // 3

  return sum + sumsq + x + s + z + b;  // 15 + 55 + 7 + 32 + 2 + 3 = 114
}
