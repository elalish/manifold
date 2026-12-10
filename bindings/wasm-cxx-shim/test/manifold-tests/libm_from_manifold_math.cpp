// test/manifold-tests/libm_from_manifold_math.cpp
//
// The C trig functions manifold's tests call (sin, cos, tan, asin,
// atan2), defined on top of manifold's own manifold::math. manifold's
// library code calls manifold::math so its results do not depend on
// the platform's libm, and the shim's libm leaves these functions out
// for that reason. The test files still call std::sin and friends,
// which resolve to these C symbols. Defining them here keeps the test
// files as upstream wrote them.

#include "manifold/math.h"

extern "C" {
double sin(double x) { return manifold::math::sin(x); }
double cos(double x) { return manifold::math::cos(x); }
double tan(double x) { return manifold::math::tan(x); }
double asin(double x) { return manifold::math::asin(x); }
double atan2(double y, double x) { return manifold::math::atan2(y, x); }
}
