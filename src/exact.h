// Copyright 2026 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once
#include <cmath>
#include <cstdint>

namespace manifold {

/**
 * Signed integer of N 64-bit words. A product has enough words for any value,
 * a sum is as wide as its terms, so callers leave room for the carry.
 */
template <int N>
struct Int {
  uint64_t w[N];  // Two's complement, lowest word first.

  Int() = default;
  Int(int64_t x) {
    w[0] = static_cast<uint64_t>(x);
    for (int i = 1; i < N; ++i) w[i] = x < 0 ? ~uint64_t(0) : 0;
  }
  // Extends, or drops high words that the caller knows to be unused.
  template <int M>
  explicit Int(const Int<M>& x) {
    for (int i = 0; i < N; ++i)
      w[i] = i < M ? x.w[i] : x.IsNegative() ? ~uint64_t(0) : 0;
  }

  bool IsNegative() const { return static_cast<int64_t>(w[N - 1]) < 0; }
};

// Returns the low word of a * b + c + carry and puts the high word in carry.
inline uint64_t MulAdd(uint64_t a, uint64_t b, uint64_t c, uint64_t& carry) {
#ifdef __SIZEOF_INT128__
  const unsigned __int128 x = static_cast<unsigned __int128>(a) * b + c + carry;
  carry = static_cast<uint64_t>(x >> 64);
  return static_cast<uint64_t>(x);
#else
  const uint64_t mask = 0xffffffff;
  const uint64_t low = (a & mask) * (b & mask);
  const uint64_t mid1 = (a >> 32) * (b & mask) + (low >> 32);
  const uint64_t mid2 = (a & mask) * (b >> 32) + (mid1 & mask);
  uint64_t high = (a >> 32) * (b >> 32) + (mid1 >> 32) + (mid2 >> 32);
  uint64_t x = (mid2 << 32) | (low & mask);
  x += c;
  high += x < c;
  x += carry;
  high += x < carry;
  carry = high;
  return x;
#endif
}

// These take any number of words, so that all widths can share their code. For
// the WASM bundle they do, while others are faster with a copy for each.
#ifdef __EMSCRIPTEN__
#define SHARED __attribute__((noinline)) inline
#else
#define SHARED inline
#endif

// x = a + b, or a - b, for n words.
SHARED void AddWords(const uint64_t* a, const uint64_t* b, int n, bool isMinus,
                     uint64_t* x) {
  uint64_t carry = isMinus;
  for (int i = 0; i < n; ++i)
    x[i] = MulAdd(isMinus ? ~b[i] : b[i], 1, a[i], carry);
}

// x = a * b, which has n + m words.
SHARED void MulWords(const uint64_t* a, int n, const uint64_t* b, int m,
                     uint64_t* x) {
  for (int i = 0; i < n + m; ++i) x[i] = 0;
  for (int i = 0; i < n; ++i) {
    uint64_t carry = 0;
    for (int j = 0; j < m; ++j) x[i + j] = MulAdd(a[i], b[j], x[i + j], carry);
    x[i + m] = carry;
  }
  // The words were read as unsigned, which is 2^(64 n) too much if negative.
  if (static_cast<int64_t>(a[n - 1]) < 0) AddWords(x + n, b, m, true, x + n);
  if (static_cast<int64_t>(b[m - 1]) < 0) AddWords(x + m, a, n, true, x + m);
}

SHARED int SignOfWords(const uint64_t* a, int n) {
  if (static_cast<int64_t>(a[n - 1]) < 0) return -1;
  for (int i = 0; i < n; ++i)
    if (a[i]) return 1;
  return 0;
}

// Not for negative ones.
SHARED double WordsToDouble(const uint64_t* a, int n) {
  double x = 0;
  for (int i = n - 1; i >= 0; --i) x = x * 0x1p64 + static_cast<double>(a[i]);
  return x;
}
#undef SHARED

template <int N>
Int<N> operator+(const Int<N>& a, const Int<N>& b) {
  Int<N> x;
  AddWords(a.w, b.w, N, false, x.w);
  return x;
}

template <int N>
Int<N> operator-(const Int<N>& a, const Int<N>& b) {
  Int<N> x;
  AddWords(a.w, b.w, N, true, x.w);
  return x;
}

template <int N, int M>
Int<N + M> operator*(const Int<N>& a, const Int<M>& b) {
  Int<N + M> x;
  MulWords(a.w, N, b.w, M, x.w);
  return x;
}

template <int N>
int Sign(const Int<N>& a) {
  return SignOfWords(a.w, N);
}

template <int N>
double ToDouble(const Int<N>& a) {
  return a.IsNegative() ? -WordsToDouble((Int<N>() - a).w, N)
                        : WordsToDouble(a.w, N);
}

/**
 * A double with a bound on its error. The sign is only known if the value is
 * larger than that, so Sign returns zero for unknown.
 */
struct Approx {
  double v;
  double e;

  Approx(double value = 0, double error = 0) : v(value), e(error) {}
};

// More than the rounding error of the value plus that of the bound itself.
constexpr double kRound = 0x1p-52;
constexpr double kGrow = 1 + 0x1p-49;

inline Approx operator+(Approx a, Approx b) {
  const double v = a.v + b.v;
  return {v, (a.e + b.e + std::abs(v) * kRound) * kGrow};
}

inline Approx operator-(Approx a, Approx b) {
  const double v = a.v - b.v;
  return {v, (a.e + b.e + std::abs(v) * kRound) * kGrow};
}

inline Approx operator*(Approx a, Approx b) {
  const double v = a.v * b.v;
  return {v, (std::abs(a.v) * b.e + a.e * (std::abs(b.v) + b.e) +
              std::abs(v) * kRound) *
                 kGrow};
}

inline Approx operator/(Approx a, Approx b) {
  const double v = a.v / b.v;
  const double low = std::abs(b.v) - b.e;
  // Also catches NaN.
  if (!(low > 0)) return {0, INFINITY};
  return {v, ((a.e + std::abs(v) * b.e) / low + std::abs(v) * kRound) * kGrow};
}

inline int Sign(Approx a) { return a.v > a.e ? 1 : a.v < -a.e ? -1 : 0; }

template <typename T>
struct Vec3 {
  T x, y, z;
  const T& operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};

template <typename T, typename U>
auto Dot(const Vec3<T>& a, const Vec3<U>& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename T, typename U>
auto Cross(const Vec3<T>& a, const Vec3<U>& b) {
  using R = decltype(a.x * b.x);
  return Vec3<R>{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                 a.x * b.y - a.y * b.x};
}

template <typename T>
Vec3<T> operator-(const Vec3<T>& a, const Vec3<T>& b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

template <typename T>
Vec3<T> operator+(const Vec3<T>& a, const Vec3<T>& b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
}  // namespace manifold
