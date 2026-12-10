// test/libm-check/libm_check.cpp
//
// Correctness probes for the libm functions the shim ships, and for
// pow, tanh and expm1, which only the tests use (test/test-libm/). Not a
// full IEEE-precision conformance test — this is "pow(2,10)=1024,
// tanh(1)≈0.7616..." sanity. Catches regressions where a libm
// vendor bump or a compile-flag change alters a function's behavior.
//
// Tolerances are fixed-eps (1e-12, or 1e-15 where the expected value
// is written out to full precision). We deliberately don't use 4-ULP
// comparison here — the goal is "the function works", not "bit-exact
// across LLVM versions".
//
// Compiled as C++ so WCS_TEST's static-initializer registration
// works (file-scope constant-init requirement of pure C). Includes
// only <math.h> + <wcs-test.h>; no libc++ involvement.

#include <math.h>
#include <wcs-test.h>

namespace {
constexpr double EPS = 1e-12;
}  // namespace

// Every function is called through a volatile function pointer. With
// constant arguments clang otherwise folds the calls away, and the test
// would pass without ever linking the archive's implementation.
static double (*volatile pow_fn)(double, double) = pow;
static double (*volatile fmax_fn)(double, double) = fmax;
static double (*volatile fmin_fn)(double, double) = fmin;
static double (*volatile round_fn)(double) = round;
static double (*volatile ldexp_fn)(double, int) = ldexp;
static double (*volatile scalbn_fn)(double, int) = scalbn;
static double (*volatile fmod_fn)(double, double) = fmod;
static double (*volatile frexp_fn)(double, int*) = frexp;
static double (*volatile nextafter_fn)(double, double) = nextafter;
static double (*volatile tanh_fn)(double) = tanh;
static double (*volatile expm1_fn)(double) = expm1;
static double (*volatile remquo_fn)(double, double, int*) = remquo;

WCS_TEST(LibM, pow) {
  WCS_CHECK_NEAR(pow_fn(2.0, 0.0), 1.0, EPS);
  WCS_CHECK_NEAR(pow_fn(2.0, 10.0), 1024.0, EPS);
  WCS_CHECK_NEAR(pow_fn(3.0, 2.0), 9.0, EPS);
  WCS_CHECK_NEAR(pow_fn(2.0, -1.0), 0.5, EPS);
  // manifold's tests call pow with fractional exponents.
  WCS_CHECK_NEAR(pow_fn(4.0, 1.5), 8.0, EPS);
  WCS_CHECK_NEAR(pow_fn(8.0, 1.0 / 3.0), 2.0, EPS);
}

WCS_TEST(LibM, fmax_fmin) {
  WCS_CHECK_NEAR(fmax_fn(1.0, 2.0), 2.0, EPS);
  WCS_CHECK_NEAR(fmax_fn(-1.0, -2.0), -1.0, EPS);
  WCS_CHECK_NEAR(fmin_fn(1.0, 2.0), 1.0, EPS);
  WCS_CHECK_NEAR(fmin_fn(-1.0, -2.0), -2.0, EPS);
  // A NaN argument is ignored, unlike wasm's f64.max and f64.min.
  WCS_CHECK_EQ(fmax_fn(NAN, 1.0), 1.0);
  WCS_CHECK_EQ(fmin_fn(1.0, NAN), 1.0);
  // musl orders -0 below +0, as C's Annex F recommends.
  WCS_CHECK(!signbit(fmax_fn(-0.0, 0.0)));
  WCS_CHECK(signbit(fmin_fn(-0.0, 0.0)));
}

WCS_TEST(LibM, round) {
  // round() is half-away-from-zero per C99.
  WCS_CHECK_EQ(round_fn(2.5), 3.0);
  WCS_CHECK_EQ(round_fn(-2.5), -3.0);
  WCS_CHECK_EQ(round_fn(2.4), 2.0);
  WCS_CHECK_EQ(round_fn(0x1p52 + 1), 0x1p52 + 1);
  double negzero = round_fn(-0.4);
  WCS_CHECK(negzero == 0.0 && signbit(negzero));
}

WCS_TEST(LibM, ldexp_scalbn) {
  WCS_CHECK_NEAR(ldexp_fn(1.0, 10), 1024.0, EPS);
  WCS_CHECK_NEAR(ldexp_fn(1.0, -10), 1.0 / 1024.0, EPS);
  WCS_CHECK_NEAR(scalbn_fn(1.0, -1), 0.5, EPS);
  WCS_CHECK_NEAR(scalbn_fn(3.0, 4), 48.0, EPS);
  // Exponents past the normal range on either side.
  WCS_CHECK_EQ(scalbn_fn(1.0, -1074), 4.9406564584124654e-324);
  WCS_CHECK_EQ(scalbn_fn(0x1p-1000, 2000), 0x1p1000);
  WCS_CHECK_EQ(ldexp_fn(0x1p1000, -2000), 0x1p-1000);
  WCS_CHECK(isinf(ldexp_fn(1.0, 1024)));
}

WCS_TEST(LibM, fmod) {
  WCS_CHECK_NEAR(fmod_fn(7.5, 2.0), 1.5, EPS);
  WCS_CHECK_NEAR(fmod_fn(-7.5, 2.0), -1.5, EPS);
  WCS_CHECK_NEAR(fmod_fn(1.0, 3.0), 1.0, EPS);
  WCS_CHECK_EQ(fmod_fn(5.0, INFINITY), 5.0);
  double negzero = fmod_fn(-0.0, 1.0);
  WCS_CHECK(negzero == 0.0 && signbit(negzero));
  WCS_CHECK(isnan(fmod_fn(1.0, 0.0)));
  WCS_CHECK(isnan(fmod_fn(INFINITY, 1.0)));
  WCS_CHECK(isnan(fmod_fn(NAN, 1.0)));
}

WCS_TEST(LibM, frexp) {
  int e = 0;
  WCS_CHECK_NEAR(frexp_fn(1024.0, &e), 0.5, EPS);
  WCS_CHECK_EQ(e, 11);
  WCS_CHECK_NEAR(frexp_fn(-3.0, &e), -0.75, EPS);
  WCS_CHECK_EQ(e, 2);
  double zero = frexp_fn(-0.0, &e);
  WCS_CHECK(zero == 0.0 && signbit(zero));
  WCS_CHECK_EQ(e, 0);
  // Smallest subnormal, 2^-1074 = 0.5 * 2^-1073.
  WCS_CHECK_EQ(frexp_fn(4.9406564584124654e-324, &e), 0.5);
  WCS_CHECK_EQ(e, -1073);
  WCS_CHECK(isinf(frexp_fn(INFINITY, &e)));
  WCS_CHECK(isnan(frexp_fn(NAN, &e)));
}

WCS_TEST(LibM, nextafter) {
  WCS_CHECK_EQ(nextafter_fn(1.0, 2.0), 1.0 + 2.220446049250313e-16);
  WCS_CHECK_EQ(nextafter_fn(1.0, 0.0), 1.0 - 1.1102230246251565e-16);
  WCS_CHECK_EQ(nextafter_fn(2.0, 2.0), 2.0);
  // Zero steps to the smallest subnormal toward y.
  WCS_CHECK_EQ(nextafter_fn(0.0, 1.0), 4.9406564584124654e-324);
  WCS_CHECK_EQ(nextafter_fn(0.0, -1.0), -4.9406564584124654e-324);
  // Equal zeros return y, so the sign comes from y.
  double negzero = nextafter_fn(0.0, -0.0);
  WCS_CHECK(negzero == 0.0 && signbit(negzero));
  WCS_CHECK(isinf(nextafter_fn(1.7976931348623157e308, INFINITY)));
  WCS_CHECK_EQ(nextafter_fn(INFINITY, 0.0), 1.7976931348623157e308);
  WCS_CHECK(isnan(nextafter_fn(NAN, 1.0)));
  WCS_CHECK(isnan(nextafter_fn(1.0, NAN)));
}

// tanh calls expm1 for |x| from 0x1p-1022 up to 20 and returns x itself
// below that. The cases cover each expm1 branch, the cutoff above 20, the
// subnormal branch, the sign handling and NaN. expm1 is checked directly
// too, since it is a public symbol of its own.

WCS_TEST(LibM, tanh) {
  WCS_CHECK_EQ(tanh_fn(0.0), 0.0);
  WCS_CHECK_NEAR(tanh_fn(0.1), 0.09966799462495582, 1e-15);
  WCS_CHECK_NEAR(tanh_fn(0.5), 0.46211715726000974, 1e-15);
  WCS_CHECK_NEAR(tanh_fn(1.0), 0.7615941559557649, 1e-15);
  WCS_CHECK_NEAR(tanh_fn(-1.0), -0.7615941559557649, 1e-15);
  WCS_CHECK_EQ(tanh_fn(30.0), 1.0);
  WCS_CHECK_EQ(tanh_fn(-30.0), -1.0);
  WCS_CHECK_EQ(tanh_fn(0x1p-1023), 0x1p-1023);
  WCS_CHECK_EQ(tanh_fn(-0x1p-1023), -0x1p-1023);
  WCS_CHECK(isnan(tanh_fn(NAN)));
}

WCS_TEST(LibM, expm1) {
  WCS_CHECK_EQ(expm1_fn(0.0), 0.0);
  WCS_CHECK_NEAR(expm1_fn(1e-10), 1.00000000005e-10, 1e-24);
  WCS_CHECK_NEAR(expm1_fn(1.0), 1.718281828459045, 1e-15);
  WCS_CHECK_NEAR(expm1_fn(-1.0), -0.6321205588285577, 1e-15);
  WCS_CHECK_EQ(expm1_fn(-INFINITY), -1.0);
  WCS_CHECK(isinf(expm1_fn(INFINITY)));
  WCS_CHECK(isnan(expm1_fn(NAN)));
}

WCS_TEST(LibM, remquo) {
  // C11 §7.12.10.3: *quo's magnitude need only match the integral
  // quotient modulo 2^n where n is implementation-defined ≥ 3.
  // Asserting the low 3 bits keeps the test vendor-portable —
  // musl returns the full quotient (3, 4) and so passes today,
  // but a future libm swap that returns a folded value still works.
  int quo = -999;
  double rem = remquo_fn(10.0, 3.0, &quo);
  WCS_CHECK_NEAR(rem, 1.0, EPS);
  WCS_CHECK_EQ(quo & 0x7, 3);

  rem = remquo_fn(7.0, 2.0, &quo);
  // 7 = 2*3 + 1, but remquo rounds-to-nearest: 7 = 2*4 - 1, so rem=-1, quo=4.
  WCS_CHECK_NEAR(rem, -1.0, EPS);
  WCS_CHECK_EQ(quo & 0x7, 4);

  // quo takes the sign of x / y.
  rem = remquo_fn(-10.0, 3.0, &quo);
  WCS_CHECK_NEAR(rem, -1.0, EPS);
  WCS_CHECK(quo < 0);
  WCS_CHECK_EQ(-quo & 0x7, 3);
}
