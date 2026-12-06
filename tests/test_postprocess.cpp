#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include "mot/postprocess.h"

using namespace mot;

namespace {
constexpr int kCols = 85;

struct Raw {
  int n;
  std::vector<float> v;
  explicit Raw(int anchors = 8400) : n(anchors), v(static_cast<size_t>(anchors) * kCols, 0.f) {}
  void set(int row, float rx, float ry, float lw, float lh, float obj, int cls, float clsScore) {
    float* r = &v[static_cast<size_t>(row) * kCols];
    r[0] = rx; r[1] = ry; r[2] = lw; r[3] = lh; r[4] = obj;
    r[5 + cls] = clsScore;
  }
};
LetterboxInfo identityLb(int w = 640, int h = 640, double r = 1.0) {
  LetterboxInfo lb;
  lb.r = r; lb.origW = w; lb.origH = h; lb.dstW = lb.dstH = 640;
  lb.newW = static_cast<int>(w * r); lb.newH = static_cast<int>(h * r);
  return lb;
}
constexpr int kStride16Base = 80 * 80;           // first row of the stride-16 block
constexpr int kStride32Base = 80 * 80 + 40 * 40; // first row of the stride-32 block
}  // namespace

TEST(Postprocess, AnchorCountMatchesInputSize) {
  EXPECT_EQ(expectedAnchors(640, 640), 8400);
  EXPECT_EQ(expectedAnchors(416, 416), 3549);
  EXPECT_THROW(expectedAnchors(641, 640), std::invalid_argument);
}

TEST(Postprocess, DecodeFormulaStride16) {
  Raw raw;
  // anchor (gx=5, gy=3) on the 40x40 grid: row = base + 3*40 + 5
  raw.set(kStride16Base + 3 * 40 + 5, 0.5f, 0.25f, std::log(2.f), std::log(3.f), 0.9f, kModelCar, 0.8f);
  PostprocessParams p;
  p.scoreThr = 0.3f;
  const auto c = decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p);
  ASSERT_EQ(c.size(), 1u);
  EXPECT_NEAR(c[0].cx, (0.5f + 5) * 16, 1e-4);
  EXPECT_NEAR(c[0].cy, (0.25f + 3) * 16, 1e-4);
  EXPECT_NEAR(c[0].w, 2 * 16, 1e-3);
  EXPECT_NEAR(c[0].h, 3 * 16, 1e-3);
  EXPECT_NEAR(c[0].score, 0.9f * 0.8f, 1e-6);  // obj * cls, NOT sigmoid(obj*cls): inputs are already probabilities
  EXPECT_EQ(c[0].cls, kModelCar);
}

TEST(Postprocess, StrideOrder8Then16Then32) {
  Raw raw;
  raw.set(0, 0, 0, std::log(1.f), std::log(1.f), 1.f, kModelCar, 1.f);                       // first anchor of stride 8 -> grid (0,0)
  raw.set(79 + 80 * 79, 0, 0, std::log(1.f), std::log(1.f), 1.f, kModelCar, 1.f);          // last anchor of stride 8 -> grid (79,79)
  raw.set(kStride16Base, 0, 0, std::log(1.f), std::log(1.f), 1.f, kModelCar, 1.f);          // stride 16 first -> grid (0,0)
  raw.set(kStride32Base + 19 * 20 + 19, 0, 0, std::log(1.f), std::log(1.f), 1.f, kModelCar, 1.f);  // stride 32 last -> (19,19)
  PostprocessParams p;
  const auto c = decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p);
  ASSERT_EQ(c.size(), 4u);
  EXPECT_NEAR(c[0].cx, 0, 1e-4);        EXPECT_NEAR(c[0].w, 8, 1e-4);
  EXPECT_NEAR(c[1].cx, 79 * 8, 1e-3);   EXPECT_NEAR(c[1].cy, 79 * 8, 1e-3);
  EXPECT_NEAR(c[2].cx, 0, 1e-4);        EXPECT_NEAR(c[2].w, 16, 1e-4);
  EXPECT_NEAR(c[3].cx, 19 * 32, 1e-3);  EXPECT_NEAR(c[3].w, 32, 1e-4);
}

TEST(Postprocess, WidthHeightUseExpNotRaw) {
  Raw raw;
  raw.set(kStride32Base, 0, 0, 0.f, 0.f, 1.f, kModelCar, 1.f);  // exp(0) = 1 -> w = h = stride
  PostprocessParams p;
  const auto c = decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p);
  ASSERT_EQ(c.size(), 1u);
  EXPECT_NEAR(c[0].w, 32.f, 1e-4);
  EXPECT_NEAR(c[0].h, 32.f, 1e-4);
}

TEST(Postprocess, ClassMappingUsesModelIndices0And2) {
  Raw raw;
  raw.set(kStride16Base + 0, 0, 0, 1, 1, 1.f, 0, 0.9f);    // person
  raw.set(kStride16Base + 100, 0, 0, 1, 1, 1.f, 2, 0.9f);  // car
  raw.set(kStride16Base + 200, 0, 0, 1, 1, 1.f, 1, 0.9f);  // bicycle -> dropped
  raw.set(kStride16Base + 300, 0, 0, 1, 1, 1.f, 3, 0.9f);  // motorcycle (COCO JSON id of "car" is 3, not the model index!) -> dropped
  raw.set(kStride16Base + 400, 0, 0, 1, 1, 1.f, 79, 0.9f); // other
  PostprocessParams p;
  const auto c = decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p);
  ASSERT_EQ(c.size(), 2u);
  EXPECT_EQ(c[0].cls, kModelPedestrian);
  EXPECT_EQ(c[1].cls, kModelCar);
  EXPECT_STREQ(kittiTypeName(kModelPedestrian), "Pedestrian");
  EXPECT_STREQ(kittiTypeName(kModelCar), "Car");
  EXPECT_EQ(kittiTypeName(1), nullptr);
}

TEST(Postprocess, ScoreThresholdIsInclusive) {
  Raw raw;
  raw.set(kStride16Base, 0, 0, 1, 1, 0.5f, kModelCar, 0.5f);  // score 0.25 exactly
  PostprocessParams p;
  p.scoreThr = 0.25f;
  EXPECT_EQ(decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p).size(), 1u);
  p.scoreThr = 0.2500001f;
  EXPECT_EQ(decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p).size(), 0u);
}

TEST(Postprocess, LabelPolicyAll80VsTargetOnly) {
  Raw raw;
  raw.set(kStride16Base, 0, 0, 1, 1, 1.f, 16, 0.95f);  // class 16 ("dog") dominates ...
  raw.v[static_cast<size_t>(kStride16Base) * kCols + 5 + kModelCar] = 0.6f;  // ... but car is also plausible
  PostprocessParams p;
  p.labelPolicy = LabelPolicy::All80;
  EXPECT_TRUE(decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p).empty());
  p.labelPolicy = LabelPolicy::TargetOnly;
  const auto c = decodeCandidates(raw.v.data(), raw.n, kCols, 640, 640, p);
  ASSERT_EQ(c.size(), 1u);
  EXPECT_EQ(c[0].cls, kModelCar);
  EXPECT_NEAR(c[0].score, 0.6f, 1e-6);
}

TEST(Postprocess, RestoreDividesByRatioWithoutOffset) {
  Raw raw;
  raw.set(kStride16Base + 3 * 40 + 5, 0.5f, 0.25f, std::log(2.f), std::log(3.f), 0.9f, kModelCar, 0.8f);  // [72,28,104,76]
  PostprocessParams p;
  const auto d = postprocess(raw.v.data(), raw.n, kCols, identityLb(1280, 1280, 0.5), p);
  ASSERT_EQ(d.size(), 1u);
  EXPECT_NEAR(d[0].box.x1, 144, 1e-3);
  EXPECT_NEAR(d[0].box.y1, 56, 1e-3);
  EXPECT_NEAR(d[0].box.x2, 208, 1e-3);
  EXPECT_NEAR(d[0].box.y2, 152, 1e-3);
  EXPECT_EQ(d[0].cls, kModelCar);
}

TEST(Postprocess, ClipsToOriginalImageAndDropsDegenerate) {
  Raw raw;
  // anchor (0,0) of stride 8: centre (0,0), size exp(log 8)*8 = 64 -> x1 = y1 = -32 must be clipped to 0, x2 = y2 = 32
  raw.set(0, 0, 0, std::log(8.f), std::log(8.f), 1.f, kModelCar, 0.9f);
  // box entirely outside the image: original image is 100x100, box lies at x in [300, 332]
  raw.set(kStride32Base + 9, 0, 0, 0, 0, 1.f, kModelCar, 0.9f);
  PostprocessParams p;
  const auto d = postprocess(raw.v.data(), raw.n, kCols, identityLb(100, 100, 1.0), p);
  ASSERT_EQ(d.size(), 1u);
  EXPECT_FLOAT_EQ(d[0].box.x1, 0.f);
  EXPECT_FLOAT_EQ(d[0].box.y1, 0.f);
  EXPECT_NEAR(d[0].box.x2, 32.f, 1e-3);
  EXPECT_NEAR(d[0].box.y2, 32.f, 1e-3);
  for (const auto& x : d) {
    EXPECT_GE(x.box.x1, 0.f);
    EXPECT_LE(x.box.x2, 100.f);
    EXPECT_GT(x.box.x2, x.box.x1);
  }
}

TEST(Postprocess, NonFiniteOutputsAreRejected) {
  Raw raw;
  raw.set(kStride16Base, 0, 0, std::numeric_limits<float>::infinity(), 0.f, 1.f, kModelCar, 0.9f);  // exp(inf) -> inf box
  raw.set(kStride16Base + 1, std::nanf(""), 0, 0, 0, 1.f, kModelCar, 0.9f);
  raw.set(kStride16Base + 2, 0, 0, 0, 0, std::nanf(""), kModelCar, 0.9f);  // NaN score
  PostprocessParams p;
  EXPECT_TRUE(postprocess(raw.v.data(), raw.n, kCols, identityLb(), p).empty());
}

TEST(Postprocess, ClassAwareNmsKeepsOverlappingPedestrianAndCar) {
  Raw raw;
  // two car anchors on the same object (adjacent cells, same size) + one pedestrian on top of it
  raw.set(kStride16Base + 10 * 40 + 10, 0.5f, 0.5f, std::log(4.f), std::log(4.f), 1.f, kModelCar, 0.9f);
  raw.set(kStride16Base + 10 * 40 + 11, -0.4f, 0.5f, std::log(4.f), std::log(4.f), 1.f, kModelCar, 0.8f);
  raw.set(kStride16Base + 10 * 40 + 12, -1.3f, 0.5f, std::log(4.f), std::log(4.f), 1.f, kModelPedestrian, 0.7f);
  PostprocessParams p;
  p.nmsThr = 0.45f;
  const auto d = postprocess(raw.v.data(), raw.n, kCols, identityLb(), p);
  ASSERT_EQ(d.size(), 2u);
  EXPECT_EQ(d[0].cls, kModelCar);
  EXPECT_NEAR(d[0].score, 0.9f, 1e-6);
  EXPECT_EQ(d[1].cls, kModelPedestrian);
}

TEST(Postprocess, SoftNmsKeepsMoreAndDecaysScores) {
  Raw raw;
  raw.set(kStride16Base + 10 * 40 + 10, 0.5f, 0.5f, std::log(4.f), std::log(4.f), 1.f, kModelCar, 0.9f);
  raw.set(kStride16Base + 10 * 40 + 11, -0.5f, 0.5f, std::log(4.f), std::log(4.f), 1.f, kModelCar, 0.8f);  // exactly the same box
  PostprocessParams p;
  p.nmsMethod = NmsMethod::Soft;
  p.softSigma = 0.5f;
  p.softScoreThr = 0.05f;
  const auto d = postprocess(raw.v.data(), raw.n, kCols, identityLb(), p);
  ASSERT_EQ(d.size(), 2u);
  EXPECT_NEAR(d[0].score, 0.9f, 1e-6);
  EXPECT_LT(d[1].score, 0.8f);
  EXPECT_NEAR(d[1].score, 0.8f * std::exp(-1.0 / 0.5), 1e-5);
  EXPECT_THROW(parseNmsMethod("hard"), std::invalid_argument);
}

TEST(Postprocess, MaxDetCapsOutput) {
  Raw raw;
  for (int i = 0; i < 20; ++i) raw.set(kStride32Base + i, 0.f, 0.f, 0.f, 0.f, 1.f, kModelCar, 0.5f + i * 0.01f);
  PostprocessParams p;
  p.maxDet = 5;
  EXPECT_EQ(postprocess(raw.v.data(), raw.n, kCols, identityLb(), p).size(), 5u);
}

TEST(Postprocess, ShapeMismatchThrows) {
  Raw raw(100);
  PostprocessParams p;
  EXPECT_THROW(postprocess(raw.v.data(), raw.n, kCols, identityLb(), p), std::invalid_argument);
  Raw ok;
  EXPECT_THROW(postprocess(ok.v.data(), ok.n, 84, identityLb(), p), std::invalid_argument);
}
