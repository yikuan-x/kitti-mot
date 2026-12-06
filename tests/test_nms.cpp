#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <random>
#include "mot/nms.h"

using namespace mot;
using Idx = std::vector<int>;

// ---------------------------------------------------------------- NmsGreedy
TEST(NmsGreedy, EmptyInput) { EXPECT_TRUE(nmsGreedy({}, {}, 0.5f).empty()); }
TEST(NmsGreedy, SingleBox) { EXPECT_EQ(nmsGreedy({{0, 0, 1, 1}}, {0.1f}, 0.5f), Idx({0})); }
TEST(NmsGreedy, SizeMismatchThrows) { EXPECT_THROW(nmsGreedy({{0, 0, 1, 1}}, {}, 0.5f), std::invalid_argument); }
TEST(NmsGreedy, KeepsHighestScoreAndSortsByScore) {
  std::vector<Box> b{{0, 0, 10, 10}, {1, 1, 11, 11}, {50, 50, 60, 60}};
  std::vector<float> s{0.6f, 0.9f, 0.7f};
  EXPECT_EQ(nmsGreedy(b, s, 0.5f), Idx({1, 2}));  // box 0 suppressed by box 1 (IoU 0.68)
}
TEST(NmsGreedy, DisjointBoxesAllKept) {
  std::vector<Box> b{{0, 0, 1, 1}, {2, 2, 3, 3}, {4, 4, 5, 5}};
  EXPECT_EQ(nmsGreedy(b, {0.3f, 0.5f, 0.4f}, 0.1f), Idx({1, 2, 0}));
}
TEST(NmsGreedy, OverlapEqualToThresholdIsKept) {
  // IoU is exactly 0.5 (inter 50, union 100): equal -> kept ; threshold just below -> suppressed
  std::vector<Box> b{{0, 0, 10, 10}, {0, 0, 10, 5}};
  ASSERT_DOUBLE_EQ(iou(b[0], b[1]), 0.5);
  EXPECT_EQ(nmsGreedy(b, {0.9f, 0.8f}, 0.5f), Idx({0, 1}));
  EXPECT_EQ(nmsGreedy(b, {0.9f, 0.8f}, 0.4999f), Idx({0}));
}
TEST(NmsGreedy, EqualScoresKeepInputOrder) {
  std::vector<Box> b{{0, 0, 10, 10}, {0, 0, 10, 10}, {0, 0, 10, 10}};
  EXPECT_EQ(nmsGreedy(b, {0.5f, 0.5f, 0.5f}, 0.5f), Idx({0}));
  std::vector<Box> c{{0, 0, 1, 1}, {5, 5, 6, 6}};
  EXPECT_EQ(nmsGreedy(c, {0.5f, 0.5f}, 0.5f), Idx({0, 1}));
}
TEST(NmsGreedy, ZeroAreaBoxesDoNotCrashOrSuppress) {
  std::vector<Box> b{{0, 0, 10, 10}, {5, 5, 5, 5}, {5, 5, 5, 5}};
  EXPECT_EQ(nmsGreedy(b, {0.9f, 0.8f, 0.7f}, 0.5f), Idx({0, 1, 2}));
}
TEST(NmsGreedy, ChainIsNotTransitive) {
  // A overlaps B, B overlaps C, A does not overlap C: B is removed by A, so C survives
  std::vector<Box> b{{0, 0, 10, 10}, {6, 0, 16, 10}, {12, 0, 22, 10}};
  ASSERT_GT(iou(b[0], b[1]), 0.2);
  ASSERT_GT(iou(b[1], b[2]), 0.2);
  ASSERT_DOUBLE_EQ(iou(b[0], b[2]), 0.0);
  EXPECT_EQ(nmsGreedy(b, {0.9f, 0.8f, 0.7f}, 0.2f), Idx({0, 2}));
}
TEST(NmsGreedy, GiouVariantUsesItsOwnThreshold) {
  std::vector<Box> b{{0, 0, 10, 10}, {0, 0, 10, 10}};
  EXPECT_EQ(nmsGreedy(b, {0.9f, 0.8f}, 0.9f, IouType::GIoU), Idx({0}));
  std::vector<Box> far{{0, 0, 1, 1}, {2, 0, 3, 1}};
  // GIoU of disjoint boxes is negative: with a negative threshold the pair is suppressed, with 0 it is not
  EXPECT_EQ(nmsGreedy(far, {0.9f, 0.8f}, 0.0f, IouType::GIoU), Idx({0, 1}));
  EXPECT_EQ(nmsGreedy(far, {0.9f, 0.8f}, -0.5f, IouType::GIoU), Idx({0}));
}
TEST(NmsGreedy, InvalidBoxThrows) {
  EXPECT_THROW(nmsGreedy({{0, 0, 1, 1}, {std::nanf(""), 0, 1, 1}}, {0.5f, 0.4f}, 0.5f), std::invalid_argument);
}

// ---------------------------------------------------------------- NmsClassAware
TEST(NmsClassAware, DifferentClassesNeverSuppressEachOther) {
  std::vector<Detection> d{{{0, 0, 10, 10}, 0.9f, 2}, {{0, 0, 10, 10}, 0.8f, 0}};  // a pedestrian in front of a car
  EXPECT_EQ(nmsClassAware(d, 0.5f), Idx({0, 1}));
}
TEST(NmsClassAware, SameClassSuppressedWithinClass) {
  std::vector<Detection> d{{{0, 0, 10, 10}, 0.9f, 2}, {{0, 0, 10, 10}, 0.8f, 2}, {{0, 0, 10, 10}, 0.7f, 0}};
  EXPECT_EQ(nmsClassAware(d, 0.5f), Idx({0, 2}));
}
TEST(NmsClassAware, ResultSortedByScoreAcrossClasses) {
  std::vector<Detection> d{{{0, 0, 1, 1}, 0.5f, 0}, {{5, 5, 6, 6}, 0.9f, 2}, {{9, 9, 10, 10}, 0.7f, 0}};
  EXPECT_EQ(nmsClassAware(d, 0.5f), Idx({1, 2, 0}));
}
TEST(NmsClassAware, EmptyAndSingle) {
  EXPECT_TRUE(nmsClassAware({}, 0.5f).empty());
  EXPECT_EQ(nmsClassAware({{{0, 0, 1, 1}, 0.2f, 2}}, 0.5f), Idx({0}));
}
TEST(NmsClassAware, ThresholdBoundaryEqualKept) {
  std::vector<Detection> d{{{0, 0, 10, 10}, 0.9f, 2}, {{0, 0, 10, 5}, 0.8f, 2}};
  EXPECT_EQ(nmsClassAware(d, 0.5f), Idx({0, 1}));
  EXPECT_EQ(nmsClassAware(d, 0.49f), Idx({0}));
}
TEST(NmsClassAware, OffsetVariantEqualsPerClassVariantOnRandomData) {
  // Coordinates are multiples of 1/8 and the shifts are integers, so float arithmetic is exact and the
  // two implementations must agree exactly (random boxes, 3 classes, several thresholds, negative coords too).
  std::mt19937 rng(2024);
  std::uniform_int_distribution<int> pos(-80, 600), sz(1, 160), cls(0, 2), sc(1, 1000);
  for (int trial = 0; trial < 300; ++trial) {
    std::vector<Detection> d;
    const int n = 1 + trial % 60;
    for (int i = 0; i < n; ++i) {
      const float x = pos(rng) / 8.f, y = pos(rng) / 8.f;
      d.push_back({{x, y, x + sz(rng) / 8.f, y + sz(rng) / 8.f}, sc(rng) / 1000.f, cls(rng) * 2 /* classes 0,2,4 */});
    }
    for (float thr : {0.3f, 0.45f, 0.7f})
      ASSERT_EQ(nmsClassAwareOffset(d, thr), nmsClassAware(d, thr)) << "trial " << trial << " thr " << thr;
  }
}
TEST(NmsClassAware, OffsetVariantHandlesNegativeAndLargeCoordinates) {
  std::vector<Detection> d{{{-100, -100, -50, -50}, 0.9f, 0}, {{-100, -100, -50, -50}, 0.8f, 2}, {{-100, -100, -50, -50}, 0.7f, 0},
                           {{1e4f, 1e4f, 1e4f + 50, 1e4f + 50}, 0.6f, 2}};
  EXPECT_EQ(nmsClassAwareOffset(d, 0.5f), nmsClassAware(d, 0.5f));
  EXPECT_EQ(nmsClassAwareOffset(d, 0.5f), Idx({0, 1, 3}));
  EXPECT_TRUE(nmsClassAwareOffset({}, 0.5f).empty());
}

// ---------------------------------------------------------------- SoftNms
TEST(SoftNms, GaussianDecayHandCalc) {
  // identical boxes: IoU = 1 -> new score = 0.8 * exp(-1/0.5) = 0.8 * e^-2
  std::vector<Box> b{{0, 0, 10, 10}, {0, 0, 10, 10}};
  auto r = softNms(b, {0.9f, 0.8f}, 0.5f, 0.0f);
  ASSERT_EQ(r.size(), 2u);
  EXPECT_EQ(r[0].index, 0);
  EXPECT_FLOAT_EQ(r[0].score, 0.9f);
  EXPECT_EQ(r[1].index, 1);
  EXPECT_NEAR(r[1].score, 0.8 * std::exp(-2.0), 1e-6);
}
TEST(SoftNms, DisjointBoxesKeepTheirScores) {
  std::vector<Box> b{{0, 0, 1, 1}, {5, 5, 6, 6}};
  auto r = softNms(b, {0.4f, 0.6f}, 0.5f, 0.0f);
  ASSERT_EQ(r.size(), 2u);
  EXPECT_EQ(r[0].index, 1);
  EXPECT_FLOAT_EQ(r[0].score, 0.6f);
  EXPECT_FLOAT_EQ(r[1].score, 0.4f);
}
TEST(SoftNms, ScoreThresholdDropsDecayedBoxes) {
  std::vector<Box> b{{0, 0, 10, 10}, {0, 0, 10, 10}};
  EXPECT_EQ(softNms(b, {0.9f, 0.8f}, 0.5f, 0.2f).size(), 1u);  // 0.108 < 0.2
  EXPECT_EQ(softNms(b, {0.9f, 0.8f}, 0.5f, 0.1f).size(), 2u);  // 0.108 >= 0.1
}
TEST(SoftNms, DecayedScoreCanChangeSelectionOrder) {
  // B is hit hard by A; C (lower original score, far away) must be selected before the decayed B.
  std::vector<Box> b{{0, 0, 10, 10}, {0, 0, 10, 10}, {50, 50, 60, 60}};
  auto r = softNms(b, {0.9f, 0.8f, 0.5f}, 0.5f, 0.0f);
  ASSERT_EQ(r.size(), 3u);
  EXPECT_EQ(r[0].index, 0);
  EXPECT_EQ(r[1].index, 2);
  EXPECT_EQ(r[2].index, 1);
}
TEST(SoftNms, LargerSigmaDecaysLess) {
  std::vector<Box> b{{0, 0, 10, 10}, {0, 0, 10, 10}};
  EXPECT_GT(softNms(b, {0.9f, 0.8f}, 5.f, 0.f)[1].score, softNms(b, {0.9f, 0.8f}, 0.5f, 0.f)[1].score);
}
TEST(SoftNms, InvalidSigmaThrows) {
  std::vector<Box> b{{0, 0, 1, 1}};
  EXPECT_THROW(softNms(b, {0.5f}, 0.f, 0.f), std::invalid_argument);
  EXPECT_THROW(softNms(b, {0.5f}, -1.f, 0.f), std::invalid_argument);
  EXPECT_THROW(softNms(b, {0.5f}, std::nanf(""), 0.f), std::invalid_argument);
  EXPECT_THROW(softNms(b, {0.5f}, INFINITY, 0.f), std::invalid_argument);
}
TEST(SoftNms, EmptyAndSingle) {
  EXPECT_TRUE(softNms({}, {}, 0.5f, 0.1f).empty());
  auto r = softNms({{0, 0, 1, 1}}, {0.7f}, 0.5f, 0.1f);
  ASSERT_EQ(r.size(), 1u);
  EXPECT_FLOAT_EQ(r[0].score, 0.7f);
}
TEST(SoftNms, RejectsInitialScoresBelowThresholdIncludingSingleBox) {
  EXPECT_TRUE(softNms({{0, 0, 10, 10}}, {0.2f}, 0.5f, 0.3f).empty());
  EXPECT_TRUE(softNms({{0, 0, 10, 10}, {20, 0, 30, 10}}, {0.1f, 0.2f}, 0.5f, 0.3f).empty());
  const auto equal = softNms({{0, 0, 10, 10}}, {0.3f}, 0.5f, 0.3f);
  ASSERT_EQ(equal.size(), 1u);
  EXPECT_FLOAT_EQ(equal[0].score, 0.3f);
}
TEST(SoftNms, ClassAwareDoesNotDecayAcrossClasses) {
  std::vector<Detection> d{{{0, 0, 10, 10}, 0.9f, 2}, {{0, 0, 10, 10}, 0.8f, 0}};
  auto r = softNmsClassAware(d, 0.5f, 0.0f);
  ASSERT_EQ(r.size(), 2u);
  EXPECT_FLOAT_EQ(r[0].score, 0.9f);
  EXPECT_FLOAT_EQ(r[1].score, 0.8f);  // untouched: different class
}
TEST(SoftNms, KeepsMoreBoxesThanGreedyInACrowd) {
  std::vector<Box> b{{0, 0, 10, 10}, {3, 0, 13, 10}, {6, 0, 16, 10}};
  std::vector<float> s{0.9f, 0.85f, 0.8f};
  EXPECT_LT(nmsGreedy(b, s, 0.3f).size(), softNms(b, s, 0.5f, 0.1f).size());
}
