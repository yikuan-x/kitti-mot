#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include "mot/hungarian.h"

using namespace mot;

namespace {
// exhaustive optimum for tiny matrices (independent of the implementation under test)
double bruteForce(const std::vector<double>& c, int R, int C) {
  if (R > C) {  // solve the transpose so that rows <= cols
    std::vector<double> t(c.size());
    for (int r = 0; r < R; ++r)
      for (int cc = 0; cc < C; ++cc) t[static_cast<size_t>(cc) * R + r] = c[static_cast<size_t>(r) * C + cc];
    return bruteForce(t, C, R);
  }
  std::vector<int> cols(C);
  std::iota(cols.begin(), cols.end(), 0);
  double best = 1e300;
  do {  // every permutation of the columns; row r takes cols[r] (the first R entries decide the assignment)
    double t = 0;
    for (int r = 0; r < R; ++r) t += c[static_cast<size_t>(r) * C + cols[r]];
    best = std::min(best, t);
  } while (std::next_permutation(cols.begin(), cols.end()));
  return best;
}
void expectValid(const Assignment& a, int R, int C) {
  EXPECT_EQ(static_cast<int>(a.pairs.size()), std::min(R, C));
  std::vector<int> rows(R, 0), cols(C, 0);
  for (auto [r, c] : a.pairs) {
    ASSERT_GE(r, 0); ASSERT_LT(r, R); ASSERT_GE(c, 0); ASSERT_LT(c, C);
    rows[r]++; cols[c]++;
  }
  for (int v : rows) EXPECT_LE(v, 1);
  for (int v : cols) EXPECT_LE(v, 1);
  EXPECT_EQ(static_cast<int>(a.unmatchedRows.size()), R - static_cast<int>(a.pairs.size()));
  EXPECT_EQ(static_cast<int>(a.unmatchedCols.size()), C - static_cast<int>(a.pairs.size()));
}
}  // namespace

TEST(Hungarian, CourseAntiGreedyExample) {
  // cost = 1 - IoU: greedy takes 1-A (0.20) then 2-B (0.75) = 0.95; the optimum is 1-B + 2-A = 0.60
  const auto a = hungarian(std::vector<std::vector<double>>{{0.20, 0.35}, {0.25, 0.75}});
  EXPECT_NEAR(a.totalCost, 0.60, 1e-12);
  ASSERT_EQ(a.pairs.size(), 2u);
  EXPECT_EQ(a.pairs[0], std::make_pair(0, 1));
  EXPECT_EQ(a.pairs[1], std::make_pair(1, 0));
}
TEST(Hungarian, EmptyMatrices) {
  auto a = hungarian(std::vector<double>{}, 0, 0);
  EXPECT_TRUE(a.pairs.empty());
  a = hungarian(std::vector<double>{}, 3, 0);
  EXPECT_TRUE(a.pairs.empty());
  EXPECT_EQ(a.unmatchedRows, (std::vector<int>{0, 1, 2}));
  a = hungarian(std::vector<double>{}, 0, 2);
  EXPECT_EQ(a.unmatchedCols, (std::vector<int>{0, 1}));
}
TEST(Hungarian, SingleCell) {
  const auto a = hungarian(std::vector<double>{0.7}, 1, 1);
  ASSERT_EQ(a.pairs.size(), 1u);
  EXPECT_DOUBLE_EQ(a.totalCost, 0.7);
}
TEST(Hungarian, RectangularWideAndTall) {
  // 2x3: row0 -> col2 (0.1), row1 -> col0 (0.2)
  auto a = hungarian(std::vector<std::vector<double>>{{0.9, 0.8, 0.1}, {0.2, 0.7, 0.6}});
  expectValid(a, 2, 3);
  EXPECT_NEAR(a.totalCost, 0.3, 1e-12);
  EXPECT_EQ(a.unmatchedCols, (std::vector<int>{1}));
  // 3x2 (transpose of the above)
  a = hungarian(std::vector<std::vector<double>>{{0.9, 0.2}, {0.8, 0.7}, {0.1, 0.6}});
  expectValid(a, 3, 2);
  EXPECT_NEAR(a.totalCost, 0.3, 1e-12);
  EXPECT_EQ(a.unmatchedRows, (std::vector<int>{1}));
}
TEST(Hungarian, OneByNAndNByOne) {
  auto a = hungarian(std::vector<double>{0.5, 0.2, 0.9, 0.2}, 1, 4);
  expectValid(a, 1, 4);
  EXPECT_DOUBLE_EQ(a.totalCost, 0.2);
  a = hungarian(std::vector<double>{0.5, 0.2, 0.9, 0.1}, 4, 1);
  expectValid(a, 4, 1);
  EXPECT_DOUBLE_EQ(a.totalCost, 0.1);
  EXPECT_EQ(a.pairs[0], std::make_pair(3, 0));
}
TEST(Hungarian, AllZerosAndEqualCosts) {
  auto a = hungarian(std::vector<double>(25, 0.0), 5, 5);
  expectValid(a, 5, 5);
  EXPECT_DOUBLE_EQ(a.totalCost, 0.0);
  a = hungarian(std::vector<double>(12, 0.5), 3, 4);
  expectValid(a, 3, 4);
  EXPECT_DOUBLE_EQ(a.totalCost, 1.5);
}
TEST(Hungarian, ZeroRowsAndColumns) {
  // a row and a column of zeros next to non-trivial costs
  const std::vector<double> m{0.0, 0.0, 0.0, 0.0, 0.3, 0.9, 0.0, 0.8, 0.2};
  const auto a = hungarian(m, 3, 3);
  expectValid(a, 3, 3);
  EXPECT_NEAR(a.totalCost, bruteForce(m, 3, 3), 1e-12);
}
TEST(Hungarian, NegativeCostsAreSupported) {
  const std::vector<double> m{-1.0, 2.0, 3.0, -4.0};
  EXPECT_DOUBLE_EQ(hungarian(m, 2, 2).totalCost, -5.0);
}
TEST(Hungarian, RejectsNonFiniteAndBadShapes) {
  EXPECT_THROW(hungarian(std::vector<double>{0.1, NAN, 0.3, 0.4}, 2, 2), std::invalid_argument);
  EXPECT_THROW(hungarian(std::vector<double>{0.1, INFINITY, 0.3, 0.4}, 2, 2), std::invalid_argument);
  EXPECT_THROW(hungarian(std::vector<double>{0.1, 0.2, 0.3}, 2, 2), std::invalid_argument);
  EXPECT_THROW(hungarian(std::vector<std::vector<double>>{{1, 2}, {3}}), std::invalid_argument);
}
TEST(Hungarian, MatchesBruteForceOnRandomSmallMatrices) {
  std::mt19937 rng(99);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::uniform_int_distribution<int> dim(1, 6), small(0, 3);
  for (int t = 0; t < 600; ++t) {
    const int R = dim(rng), C = dim(rng);
    std::vector<double> m(R * C);
    for (auto& x : m) x = (t % 3 == 0) ? small(rng) * 0.25 : u(rng);  // every third case has many duplicate costs
    const auto a = hungarian(m, R, C);
    expectValid(a, R, C);
    ASSERT_NEAR(a.totalCost, bruteForce(m, R, C), 1e-9) << "case " << t << " " << R << "x" << C;
  }
}
TEST(Hungarian, LargeMatrixRunsAndIsValid) {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const int R = 120, C = 150;
  std::vector<double> m(R * C);
  for (auto& x : m) x = u(rng);
  const auto a = hungarian(m, R, C);
  expectValid(a, R, C);
  // optimum can never be worse than the row-wise-greedy upper bound nor better than the sum of row minima
  double lower = 0;
  for (int r = 0; r < R; ++r) lower += *std::min_element(m.begin() + r * C, m.begin() + (r + 1) * C);
  EXPECT_GE(a.totalCost, lower - 1e-9);
}
