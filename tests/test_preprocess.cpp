#include <gtest/gtest.h>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include "mot/preprocess.h"

using namespace mot;

namespace {
cv::Mat solid(int h, int w, cv::Vec3b bgr) { return cv::Mat(h, w, CV_8UC3, cv::Scalar(bgr[0], bgr[1], bgr[2])); }
}

TEST(Letterbox, ScaleAndSizesForKittiFrame) {
  std::vector<float> out;
  const LetterboxInfo lb = letterbox(solid(375, 1242, {10, 20, 30}), 640, 640, out);
  const double r = std::min(640.0 / 375, 640.0 / 1242);  // double, like the Python reference
  EXPECT_DOUBLE_EQ(lb.r, r);
  EXPECT_EQ(lb.newW, static_cast<int>(1242 * r));
  EXPECT_EQ(lb.newH, static_cast<int>(375 * r));
  EXPECT_EQ(lb.origW, 1242);
  EXPECT_EQ(lb.origH, 375);
  EXPECT_EQ(out.size(), static_cast<size_t>(3 * 640 * 640));
}
TEST(Letterbox, BgrOrderNchwAndRawRange) {
  std::vector<float> out;
  const LetterboxInfo lb = letterbox(solid(375, 1242, {10, 20, 30}), 640, 640, out);
  const size_t plane = 640 * 640;
  // pixel (0,0) is inside the pasted image: plane 0 = B, plane 1 = G, plane 2 = R, values 0..255 untouched
  EXPECT_FLOAT_EQ(out[0], 10.f);
  EXPECT_FLOAT_EQ(out[plane], 20.f);
  EXPECT_FLOAT_EQ(out[2 * plane], 30.f);
  (void)lb;
}
TEST(Letterbox, PaddingIs114AndImageIsTopLeft) {
  std::vector<float> out;
  const LetterboxInfo lb = letterbox(solid(375, 1242, {10, 20, 30}), 640, 640, out);
  const size_t plane = 640 * 640;
  auto at = [&](int c, int y, int x) { return out[c * plane + static_cast<size_t>(y) * 640 + x]; };
  for (int c = 0; c < 3; ++c) {
    // last pasted pixel is the image; first row/col after it is padding
    const float v = c == 0 ? 10.f : (c == 1 ? 20.f : 30.f);
    EXPECT_FLOAT_EQ(at(c, 0, 0), v);
    EXPECT_FLOAT_EQ(at(c, lb.newH - 1, lb.newW - 1), v);
    EXPECT_FLOAT_EQ(at(c, lb.newH, 0), 114.f);          // below the image: padding (NOT centred)
    EXPECT_FLOAT_EQ(at(c, 639, 639), 114.f);
    EXPECT_FLOAT_EQ(at(c, 0, lb.newW < 640 ? lb.newW : 639), lb.newW < 640 ? 114.f : v);
  }
  EXPECT_LT(lb.newH, 640);  // wide image: vertical padding only
}
TEST(Letterbox, TallImageIsPaddedOnTheRight) {
  std::vector<float> out;
  const LetterboxInfo lb = letterbox(solid(800, 300, {1, 2, 3}), 640, 640, out);
  EXPECT_DOUBLE_EQ(lb.r, 0.8);
  EXPECT_EQ(lb.newH, 640);
  EXPECT_EQ(lb.newW, 240);
  EXPECT_FLOAT_EQ(out[10 * 640 + 239], 1.f);
  EXPECT_FLOAT_EQ(out[10 * 640 + 240], 114.f);
}
TEST(Letterbox, SizeIsNotHardCoded) {
  std::vector<float> out;
  const LetterboxInfo lb = letterbox(solid(375, 1242, {5, 5, 5}), 416, 416, out);
  EXPECT_EQ(out.size(), static_cast<size_t>(3 * 416 * 416));
  EXPECT_EQ(lb.dstW, 416);
  EXPECT_NEAR(lb.r, 416.0 / 1242, 1e-12);
  letterbox(solid(100, 100, {5, 5, 5}), 320, 640, out);
  EXPECT_EQ(out.size(), static_cast<size_t>(3 * 320 * 640));
}
TEST(Letterbox, ExactFitHasNoPadding) {
  std::vector<float> out;
  const LetterboxInfo lb = letterbox(solid(640, 640, {7, 8, 9}), 640, 640, out);
  EXPECT_DOUBLE_EQ(lb.r, 1.0);
  EXPECT_EQ(lb.newH, 640);
  for (float v : out) ASSERT_NE(v, 114.f);
}
TEST(Letterbox, ResizeMatchesCvResizeLinear) {
  cv::Mat img(60, 200, CV_8UC3);
  cv::randu(img, 0, 255);
  LetterboxInfo lb;
  cv::Mat canvas = letterboxImage(img, 64, 64, &lb);
  cv::Mat expect;
  cv::resize(img, expect, cv::Size(lb.newW, lb.newH), 0, 0, cv::INTER_LINEAR);
  EXPECT_EQ(cv::norm(canvas(cv::Rect(0, 0, lb.newW, lb.newH)), expect, cv::NORM_INF), 0.0);
}
TEST(Letterbox, InvalidInputThrows) {
  std::vector<float> out;
  EXPECT_THROW(letterbox(cv::Mat(), 640, 640, out), std::invalid_argument);
  EXPECT_THROW(letterbox(cv::Mat(10, 10, CV_8UC1), 640, 640, out), std::invalid_argument);
  EXPECT_THROW(letterbox(solid(10, 10, {0, 0, 0}), 0, 640, out), std::invalid_argument);
}
