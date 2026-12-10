// test/manifold-tests/gtest_adapter_check.cpp
//
// Checks the gtest adapter itself. manifold's own tests only show that
// passing assertions pass, so an adapter macro that never failed would
// go unnoticed. Each macro gets a PassAdapter test on input that must
// pass and a FailAdapter test on input that must fail. The runner
// (run.mjs --expect-fail-suite=FailAdapter) checks every test by name,
// so a macro that stops failing, starts failing on good input, or is
// inverted is caught.
//
// The relational cases sit on the boundary (equal operands) where one
// side holds, so `<` turned into `<=` (or the reverse) also flips a
// result.

#include "gtest/gtest.h"

// Runs GOOD in PassAdapter.NAME and BAD in FailAdapter.NAME.
#define ADAPTER_CASE(NAME, GOOD, BAD) \
  TEST(PassAdapter, NAME) { GOOD; }   \
  TEST(FailAdapter, NAME) { BAD; }

ADAPTER_CASE(ExpectTrue, EXPECT_TRUE(1 + 1 == 2), EXPECT_TRUE(1 + 1 == 3))
ADAPTER_CASE(ExpectFalse, EXPECT_FALSE(1 + 1 == 3), EXPECT_FALSE(1 + 1 == 2))
ADAPTER_CASE(ExpectEq, EXPECT_EQ(2, 2), EXPECT_EQ(2, 3))
ADAPTER_CASE(ExpectNe, EXPECT_NE(2, 3), EXPECT_NE(2, 2))
ADAPTER_CASE(ExpectLt, EXPECT_LT(2, 3), EXPECT_LT(3, 3))
ADAPTER_CASE(ExpectLe, EXPECT_LE(3, 3), EXPECT_LE(4, 3))
ADAPTER_CASE(ExpectGt, EXPECT_GT(3, 2), EXPECT_GT(3, 3))
ADAPTER_CASE(ExpectGe, EXPECT_GE(3, 3), EXPECT_GE(2, 3))
// Inclusive at the tolerance, as in GoogleTest.
ADAPTER_CASE(ExpectNear, EXPECT_NEAR(1.0, 1.5, 0.5), EXPECT_NEAR(1.0, 1.2, 0.1))
// 1.0f and 1.0000002f are 2 ULP apart: equal within the 4-ULP tolerance.
ADAPTER_CASE(ExpectFloatEq, EXPECT_FLOAT_EQ(1.0f, 1.0000002f),
             EXPECT_FLOAT_EQ(1.0f, 1.001f))
ADAPTER_CASE(ExpectDoubleEq, EXPECT_DOUBLE_EQ(0.1 + 0.2, 0.3),
             EXPECT_DOUBLE_EQ(1.0, 1.0 + 1e-9))

// Equal contents at different addresses, and two nulls, are equal.
static const char kAbcCopy[] = {'a', 'b', 'c', '\0'};
ADAPTER_CASE(StreqContents, EXPECT_STREQ("abc", kAbcCopy),
             EXPECT_STREQ("abc", "abd"))
ADAPTER_CASE(StreqNull, EXPECT_STREQ(nullptr, nullptr),
             EXPECT_STREQ("abc", nullptr))
ADAPTER_CASE(StreqPrefix, EXPECT_STREQ("", ""), EXPECT_STREQ("ab", "abc"))

TEST(PassAdapter, StreamedMessage) { EXPECT_TRUE(true) << "context " << 3; }

// The failure line for this one ends in "ok", which the runner must not
// read as the test's result.
TEST(FailAdapter, ExpressionEndsInOk) {
  bool ok = false;
  EXPECT_TRUE(ok);
}

// ASSERT_* must also return from the test on failure. Each FailAdapter
// case records whether it ran past its assertion, and
// PassAdapter.AssertsReturnedEarly, registered last, checks none did.
static int g_ran_past_assert = 0;

#define ASSERT_CASE(NAME, GOOD, BAD) \
  TEST(PassAdapter, NAME) { GOOD; }  \
  TEST(FailAdapter, NAME) {          \
    BAD;                             \
    ++g_ran_past_assert;             \
  }

ASSERT_CASE(AssertTrue, ASSERT_TRUE(true), ASSERT_TRUE(false))
ASSERT_CASE(AssertFalse, ASSERT_FALSE(false), ASSERT_FALSE(true))
ASSERT_CASE(AssertEq, ASSERT_EQ(2, 2), ASSERT_EQ(2, 3))
ASSERT_CASE(AssertNe, ASSERT_NE(2, 3), ASSERT_NE(2, 2))
ASSERT_CASE(AssertLt, ASSERT_LT(2, 3), ASSERT_LT(3, 3))
ASSERT_CASE(AssertLe, ASSERT_LE(3, 3), ASSERT_LE(4, 3))
ASSERT_CASE(AssertGt, ASSERT_GT(3, 2), ASSERT_GT(3, 3))
ASSERT_CASE(AssertGe, ASSERT_GE(3, 3), ASSERT_GE(2, 3))
ASSERT_CASE(AssertNear, ASSERT_NEAR(1.0, 1.5, 0.5), ASSERT_NEAR(1.0, 1.2, 0.1))
ASSERT_CASE(AssertFloatEq, ASSERT_FLOAT_EQ(1.0f, 1.0000002f),
            ASSERT_FLOAT_EQ(1.0f, 1.001f))
ASSERT_CASE(AssertDoubleEq, ASSERT_DOUBLE_EQ(0.1 + 0.2, 0.3),
            ASSERT_DOUBLE_EQ(1.0, 1.0 + 1e-9))

TEST(PassAdapter, AssertsReturnedEarly) { EXPECT_EQ(g_ran_past_assert, 0); }
