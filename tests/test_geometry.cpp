#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <random>
#include "mot/geometry.h"

using namespace mot;

TEST(IoU, NonOverlappingIsZero) { EXPECT_DOUBLE_EQ(iou({0, 0, 1, 1}, {2, 2, 3, 3}), 0.0); }
TEST(IoU, IdenticalIsOne) { EXPECT_DOUBLE_EQ(iou({1, 2, 5, 9}, {1, 2, 5, 9}), 1.0); }
TEST(IoU, TouchingEdgeIsZero) {
  EXPECT_DOUBLE_EQ(iou({0, 0, 1, 1}, {1, 0, 2, 1}), 0.0);
  EXPECT_DOUBLE_EQ(iou({0, 0, 1, 1}, {1, 1, 2, 2}), 0.0);  // touching corner
}
TEST(IoU, ContainedEqualsAreaRatio) { EXPECT_DOUBLE_EQ(iou({0, 0, 10, 10}, {2, 2, 4, 4}), 4.0 / 100.0); }
TEST(IoU, PartialOverlapKnownValue) { EXPECT_NEAR(iou({0, 0, 2, 2}, {1, 1, 3, 3}), 1.0 / 7.0, 1e-15); }
TEST(IoU, ContinuousCoordinatesNoPlusOne) {
  // a 1x1 box has area 1, not 4: the "+1 pixel" convention is deliberately not used
  EXPECT_DOUBLE_EQ(iou({0, 0, 1, 1}, {0, 0, 1, 0.5f}), 0.5);
}
TEST(IoU, Symmetric) {
  const Box a{0, 0, 4, 3}, b{1, 1, 6, 5};
  EXPECT_DOUBLE_EQ(iou(a, b), iou(b, a));
}
TEST(IoU, ZeroAreaBoxesDoNotProduceNaN) {
  EXPECT_DOUBLE_EQ(iou({1, 1, 1, 1}, {1, 1, 1, 1}), 0.0);      // identical points: union 0 -> 0 by definition
  EXPECT_DOUBLE_EQ(iou({0, 0, 5, 0}, {0, 0, 5, 5}), 0.0);      // line vs box
  EXPECT_DOUBLE_EQ(iou({2, 2, 2, 2}, {0, 0, 5, 5}), 0.0);      // point inside box
}
TEST(IoU, InvalidInputThrows) {
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  EXPECT_THROW(iou({0, 0, nan, 1}, {0, 0, 1, 1}), std::invalid_argument);
  EXPECT_THROW(iou({0, 0, 1, 1}, {0, 0, inf, 1}), std::invalid_argument);
  EXPECT_THROW(iou({2, 0, 1, 1}, {0, 0, 1, 1}), std::invalid_argument);  // x2 < x1
  EXPECT_THROW(iou({0, 2, 1, 1}, {0, 0, 1, 1}), std::invalid_argument);  // y2 < y1
}
TEST(IoU, ParseType) {
  EXPECT_EQ(parseIouType("iou"), IouType::IoU);
  EXPECT_EQ(parseIouType("ciou"), IouType::CIoU);
  EXPECT_THROW(parseIouType("IoU"), std::invalid_argument);
  EXPECT_THROW(parseIouType(""), std::invalid_argument);
}

TEST(IouVariants, GiouDisjointHandCalc) {
  // [0,0,1,1] vs [2,0,3,1]: IoU 0, union 2, enclosing 3x1 = 3 -> 0 - (3-2)/3
  EXPECT_NEAR(giou({0, 0, 1, 1}, {2, 0, 3, 1}), -1.0 / 3.0, 1e-15);
}
TEST(IouVariants, DiouDisjointHandCalc) {
  // centres 2 apart: d^2 = 4, enclosing diagonal^2 = 3^2 + 1^2 = 10
  EXPECT_NEAR(diou({0, 0, 1, 1}, {2, 0, 3, 1}), -0.4, 1e-15);
}
TEST(IouVariants, CiouEqualsDiouForSameAspectRatio) {
  const Box a{0, 0, 2, 4}, b{3, 1, 5, 5};
  EXPECT_NEAR(ciou(a, b), diou(a, b), 1e-15);
}
TEST(IouVariants, DifferentAspectHandCalc) {
  // a=[0,0,2,2], b=[0,0,4,1]: iou=1/3, giou=1/3-2/8, diou=1/3-1.25/20, ciou from v=4/pi^2*(atan(4)-atan(1))^2 (values from NumPy)
  const Box a{0, 0, 2, 2}, b{0, 0, 4, 1};
  EXPECT_NEAR(iou(a, b), 0.3333333333333333, 1e-15);
  EXPECT_NEAR(giou(a, b), 0.08333333333333331, 1e-14);
  EXPECT_NEAR(diou(a, b), 0.2708333333333333, 1e-14);
  EXPECT_NEAR(ciou(a, b), 0.2529866499829291, 1e-12);
}
TEST(IouVariants, IdenticalBoxesAreExactlyOneAndStable) {
  const Box a{3, 4, 9, 20};
  EXPECT_DOUBLE_EQ(giou(a, a), 1.0);
  EXPECT_DOUBLE_EQ(diou(a, a), 1.0);
  const double c = ciou(a, a);
  EXPECT_TRUE(std::isfinite(c));
  EXPECT_DOUBLE_EQ(c, 1.0);
}
TEST(IouVariants, ZeroHeightAndZeroAreaStayFinite) {
  for (const Box& a : {Box{0, 0, 4, 0}, Box{1, 1, 1, 1}})
    for (const Box& b : {Box{0, 0, 4, 0}, Box{0, 0, 2, 2}, Box{1, 1, 1, 1}}) {
      EXPECT_TRUE(std::isfinite(giou(a, b)));
      EXPECT_TRUE(std::isfinite(diou(a, b)));
      EXPECT_TRUE(std::isfinite(ciou(a, b)));
    }
}
TEST(IouVariants, RangeAndOrderingOnRandomBoxes) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(0.f, 100.f), s(0.1f, 60.f);
  for (int i = 0; i < 2000; ++i) {
    Box a{u(rng), u(rng), 0, 0}, b{u(rng), u(rng), 0, 0};
    a.x2 = a.x1 + s(rng); a.y2 = a.y1 + s(rng);
    b.x2 = b.x1 + s(rng); b.y2 = b.y1 + s(rng);
    const double i0 = iou(a, b), g = giou(a, b), d = diou(a, b), c = ciou(a, b);
    EXPECT_GE(i0, 0.0); EXPECT_LE(i0, 1.0);
    EXPECT_GE(g, -1.0); EXPECT_LE(g, i0 + 1e-12);   // GIoU <= IoU
    EXPECT_GE(d, -1.0); EXPECT_LE(d, i0 + 1e-12);   // DIoU <= IoU
    // CIoU = DIoU - alpha*v with alpha, v in [0,1]: it can dip below -1 (down to -2), contrary to the "[-1,1]" on the slide
    EXPECT_GE(c, -2.0); EXPECT_LE(c, d + 1e-12);    // CIoU <= DIoU
  }
}
TEST(IouVariants, CiouCanBeBelowMinusOne) {
  // far apart AND very different aspect ratio: DIoU is close to -1, the aspect penalty pushes CIoU past it
  const Box a{0, 0, 1, 100}, b{200, 0, 300, 1};
  EXPECT_LT(ciou(a, b), -1.0);
  EXPECT_GE(ciou(a, b), -2.0);
  EXPECT_GE(diou(a, b), -1.0);
}
TEST(IouVariants, OverlapDispatch) {
  const Box a{0, 0, 2, 2}, b{1, 0, 4, 3};
  EXPECT_DOUBLE_EQ(overlap(IouType::IoU, a, b), iou(a, b));
  EXPECT_DOUBLE_EQ(overlap(IouType::GIoU, a, b), giou(a, b));
  EXPECT_DOUBLE_EQ(overlap(IouType::DIoU, a, b), diou(a, b));
  EXPECT_DOUBLE_EQ(overlap(IouType::CIoU, a, b), ciou(a, b));
}
