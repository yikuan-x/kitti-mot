#include <gtest/gtest.h>
#include <cmath>
#include <memory>
#include "mot/ekf.h"
#include "mot/kalman_filter.h"

using namespace mot;

namespace {
Box boxAt(double cx, double cy, double w, double h) {
  return Box{static_cast<float>(cx - w / 2), static_cast<float>(cy - h / 2), static_cast<float>(cx + w / 2), static_cast<float>(cy + h / 2)};
}
}  // namespace

// ---------------------------------------------------------------- structure
TEST(KalmanEkf, OwnedThroughBaseDestroysDerivedObject) {
  bool destroyed = false;
  struct Probe : ExtendedKalmanFilter {
    bool& flag;
    explicit Probe(bool& f) : flag(f) {}
    ~Probe() override { flag = true; }
  };
  { std::unique_ptr<KalmanFilter> filter = std::make_unique<Probe>(destroyed); }
  EXPECT_TRUE(destroyed);
}
TEST(Kalman, MatrixShapesAndStructure) {
  KalmanFilter kf;
  const Mat7 F = kf.F();
  Mat7 expectF = Mat7::Identity();
  expectF(0, 4) = expectF(1, 5) = expectF(2, 6) = 1.0;
  EXPECT_EQ(F, expectF);
  EXPECT_EQ(F(3, 3), 1.0);
  for (int c = 0; c < 7; ++c) EXPECT_EQ(F(3, c), c == 3 ? 1.0 : 0.0);  // r has no velocity and nothing feeds it
  EXPECT_EQ(kf.H().rows(), 4);
  EXPECT_EQ(kf.H().cols(), 7);
  Mat47 expectH = Mat47::Zero();
  expectH.leftCols<4>().setIdentity();
  EXPECT_EQ(kf.H(), expectH);
}
TEST(Kalman, DefaultNoiseMatricesFollowTheCourseSlide) {
  KalmanFilter kf;
  Vec7 q;  q << 1, 1, 1, 1, 0.01, 0.01, 0.01;
  Vec7 p0; p0 << 1, 1, 1, 1, 1000, 1000, 1000;
  EXPECT_EQ(kf.Q(), Mat7(q.asDiagonal()));
  EXPECT_EQ(kf.P0(), Mat7(p0.asDiagonal()));
  Vec4 r;  r << 1, 1, 10, 10;
  EXPECT_EQ(kf.R(), Mat4(r.asDiagonal()));
}
TEST(Kalman, NoiseScalingParameters) {
  KfParams kp;
  kp.processNoiseScale = 4.0;
  kp.measurementNoiseScale = 0.5;
  kp.pVelScale = 500;
  KalmanFilter kf(kp);
  EXPECT_DOUBLE_EQ(kf.Q()(0, 0), 4.0);
  EXPECT_DOUBLE_EQ(kf.Q()(4, 4), 0.04);
  EXPECT_DOUBLE_EQ(kf.R()(0, 0), 0.5);
  EXPECT_DOUBLE_EQ(kf.R()(2, 2), 5.0);
  EXPECT_DOUBLE_EQ(kf.P0()(5, 5), 500.0);
  KfParams bad;
  bad.processNoiseScale = 0;
  EXPECT_THROW(KalmanFilter{bad}, std::invalid_argument);
}
TEST(Kalman, BoxStateRoundTrip) {
  KalmanFilter kf;
  const Box b{100.f, 50.f, 180.f, 130.5f};
  kf.init(b);
  const Box r = kf.box();
  EXPECT_NEAR(r.x1, b.x1, 1e-3);
  EXPECT_NEAR(r.y1, b.y1, 1e-3);
  EXPECT_NEAR(r.x2, b.x2, 1e-3);
  EXPECT_NEAR(r.y2, b.y2, 1e-3);
  const Vec4 z = boxToZ(b);
  EXPECT_DOUBLE_EQ(z(2), 80.0 * 80.5);
  EXPECT_DOUBLE_EQ(z(3), 80.0 / 80.5);
  EXPECT_EQ(kf.x().tail<3>(), Eigen::Vector3d::Zero());
  EXPECT_EQ(kf.P(), kf.P0());
}
TEST(Kalman, InvalidObservationsThrow) {
  EXPECT_THROW(boxToZ({0, 0, 0, 10}), std::invalid_argument);
  EXPECT_THROW(boxToZ({5, 5, 1, 9}), std::invalid_argument);
  EXPECT_THROW(boxToZ({0, 0, std::nanf(""), 10}), std::invalid_argument);
  KalmanFilter kf;
  kf.init(boxAt(50, 50, 20, 20));
  Vec4 z(NAN, 0, 1, 1);
  EXPECT_THROW(kf.update(z), std::invalid_argument);
}

// ---------------------------------------------------------------- predict / update
TEST(Kalman, PredictMovesPositionByVelocityAndGrowsCovariance) {
  KalmanFilter kf;
  kf.init(boxAt(100, 100, 40, 80));
  kf.mutableX()(4) = 5.0;   // vcx
  kf.mutableX()(5) = -3.0;  // vcy
  const Mat7 P0 = kf.P();
  kf.predict();
  EXPECT_DOUBLE_EQ(kf.x()(0), 105.0);
  EXPECT_DOUBLE_EQ(kf.x()(1), 97.0);
  EXPECT_DOUBLE_EQ(kf.x()(2), 3200.0);  // s unchanged (vs = 0)
  EXPECT_DOUBLE_EQ(kf.x()(3), 0.5);     // r unchanged
  EXPECT_DOUBLE_EQ(kf.x()(4), 5.0);     // velocity unchanged
  EXPECT_GT(kf.P()(0, 0), P0(0, 0));    // uncertainty increased
  EXPECT_GT(kf.P()(4, 4), P0(4, 4));
}
TEST(Kalman, ConstantVelocityTrajectoryIsTrackedWithoutLag) {
  KalmanFilter kf;
  kf.init(boxAt(100, 200, 40, 80));
  for (int t = 1; t <= 30; ++t) {
    kf.predict();
    kf.update(boxAt(100 + 7.0 * t, 200 - 2.0 * t, 40, 80));
  }
  EXPECT_NEAR(kf.x()(4), 7.0, 0.1);
  EXPECT_NEAR(kf.x()(5), -2.0, 0.1);
  kf.predict();  // one coasting step lands near the next true position
  EXPECT_NEAR(kf.x()(0), 100 + 7.0 * 31, 0.5);
  EXPECT_NEAR(kf.x()(1), 200 - 2.0 * 31, 0.5);
}
TEST(Kalman, StationaryObservationsConvergeAndZeroVelocity) {
  KalmanFilter kf;
  kf.init(boxAt(300, 150, 60, 60));
  double lastTrace = 1e18;
  for (int t = 0; t < 60; ++t) {
    kf.predict();
    kf.update(boxAt(310, 160, 60, 60));
    if (t >= 10) {
      const double tr = kf.P().trace();
      EXPECT_LE(tr, lastTrace + 1e-9);  // covariance settles (non-increasing once warmed up)
      lastTrace = tr;
    }
  }
  EXPECT_NEAR(kf.x()(0), 310, 1e-2);
  EXPECT_NEAR(kf.x()(1), 160, 1e-2);
  EXPECT_NEAR(kf.x()(4), 0.0, 1e-2);
}
TEST(Kalman, MissingDetectionsCoastOnPredictOnly) {
  KalmanFilter kf;
  kf.init(boxAt(100, 100, 40, 40));
  for (int t = 1; t <= 8; ++t) {
    kf.predict();
    kf.update(boxAt(100 + 5.0 * t, 100, 40, 40));
  }
  const double trBefore = kf.P().trace();
  for (int t = 0; t < 5; ++t) kf.predict();  // no update
  EXPECT_NEAR(kf.x()(0), 100 + 5.0 * 13, 1.0);
  EXPECT_GT(kf.P().trace(), trBefore);  // uncertainty grows while coasting
  EXPECT_TRUE(kf.box().finite());
}
TEST(Kalman, AreaGuardPreventsNegativeArea) {
  KalmanFilter kf;
  kf.init(boxAt(100, 100, 20, 20));  // s = 400
  kf.mutableX()(6) = -500.0;         // s + vs < 0 -> would give a negative area
  kf.predict();
  EXPECT_DOUBLE_EQ(kf.x()(6), 0.0);  // guard zeroes the area velocity BEFORE the prediction
  EXPECT_DOUBLE_EQ(kf.x()(2), 400.0);
  for (int i = 0; i < 20; ++i) kf.predict();
  EXPECT_TRUE(kf.box().finite());
  EXPECT_GT(kf.box().x2, kf.box().x1);
  // exact boundary s + vs == 0 also counts as invalid
  KalmanFilter kf2;
  kf2.init(boxAt(0, 0, 10, 10));
  kf2.mutableX()(6) = -100.0;
  kf2.predict();
  EXPECT_DOUBLE_EQ(kf2.x()(6), 0.0);
}
TEST(Kalman, StateToBoxIsAlwaysFinite) {
  for (double s : {-5.0, 0.0, 1e-9, 100.0})
    for (double r : {-1.0, 0.0, 0.5, 3.0}) {
      const Box b = stateToBox(10, 10, s, r);
      EXPECT_TRUE(b.finite());
      EXPECT_GE(b.x2, b.x1);
      EXPECT_GE(b.y2, b.y1);
    }
}
TEST(Kalman, MatchesIndependentNumpyReference) {
  // Reference computed offline with an independent NumPy implementation (textbook form, explicit inverse):
  // init [100,100,140,180], predict, update with [104,103,145,186]
  KalmanFilter kf;
  kf.init(Box{100, 100, 140, 180});
  kf.predict();
  kf.update(Box{104, 103, 145, 186});
  const Vec7 x = kf.x();
  const double ex[7] = {1.2449551346e+02, 1.4449551346e+02, 3.4009940711e+03, 4.9899598394e-01, 4.4865403789e+00, 4.4865403789e+00, 2.0059288538e+02};
  for (int i = 0; i < 7; ++i) EXPECT_NEAR(x(i), ex[i], 1e-6 * std::max(1.0, std::abs(ex[i]))) << "x(" << i << ")";
  const double pd[7] = {0.999002991, 0.999002991, 9.9011857708, 1.6666666667, 3.0010269192, 3.0010269192, 11.8677075099};
  for (int i = 0; i < 7; ++i) EXPECT_NEAR(kf.P()(i, i), pd[i], 1e-7 * std::max(1.0, pd[i])) << "P(" << i << ")";
  EXPECT_NEAR(kf.P()(0, 4), 0.9970089730808596, 1e-9);
  EXPECT_NEAR(kf.P()(2, 6), 9.88142292490124, 1e-8);
}
TEST(Kalman, CovarianceStaysSymmetricAndPositiveDefinite) {
  KalmanFilter kf;
  kf.init(boxAt(200, 100, 50, 100));
  for (int t = 0; t < 400; ++t) {
    kf.predict();
    if (t % 5 != 4) kf.update(boxAt(200 + 3.0 * (t % 7), 100 + 2.0 * (t % 5), 50 + (t % 3), 100 - (t % 4)));
    const Mat7 P = kf.P();
    ASSERT_LT((P - P.transpose()).cwiseAbs().maxCoeff(), 1e-12) << "t=" << t;
    ASSERT_GT(Eigen::SelfAdjointEigenSolver<Mat7>(P).eigenvalues().minCoeff(), 0.0) << "t=" << t;
    ASSERT_TRUE(P.allFinite());
  }
}
TEST(Kalman, GainUsesPreUpdateCovariance) {
  // After one update the posterior must satisfy P+ = (I-KH)P- with the SAME K = P- H' S^-1 (textbook identity).
  KalmanFilter kf;
  kf.init(boxAt(50, 50, 30, 30));
  kf.predict();
  const Mat7 Pm = kf.P();
  const Mat4 S = kf.H() * Pm * kf.H().transpose() + kf.R();
  const Mat74 K = Pm * kf.H().transpose() * S.inverse();
  const Mat7 expect = (Mat7::Identity() - K * kf.H()) * Pm;
  kf.update(boxAt(53, 52, 31, 29));
  EXPECT_LT((kf.P() - expect).cwiseAbs().maxCoeff(), 1e-9);
}
TEST(Kalman, LargerProcessNoiseTrustsTheObservationMore) {
  auto residualAfterJump = [](double qScale) {
    KfParams kp;
    kp.processNoiseScale = qScale;
    KalmanFilter kf(kp);
    kf.init(boxAt(100, 100, 40, 40));
    for (int t = 0; t < 20; ++t) { kf.predict(); kf.update(boxAt(100, 100, 40, 40)); }
    kf.predict();
    kf.update(boxAt(130, 100, 40, 40));  // sudden jump
    return std::abs(kf.x()(0) - 130.0);
  };
  EXPECT_LT(residualAfterJump(10.0), residualAfterJump(0.01));
}
TEST(Kalman, LargerMeasurementNoiseTrustsTheObservationLess) {
  auto residualAfterJump = [](double rScale) {
    KfParams kp;
    kp.measurementNoiseScale = rScale;
    KalmanFilter kf(kp);
    kf.init(boxAt(100, 100, 40, 40));
    for (int t = 0; t < 20; ++t) { kf.predict(); kf.update(boxAt(100, 100, 40, 40)); }
    kf.predict();
    kf.update(boxAt(130, 100, 40, 40));
    return std::abs(kf.x()(0) - 130.0);
  };
  EXPECT_GT(residualAfterJump(10.0), residualAfterJump(0.1));
}

// ---------------------------------------------------------------- EKF (corner observations)
TEST(KalmanEkf, ObservationFunctionReproducesTheBox) {
  const Box b{100.f, 50.f, 180.f, 140.f};
  KalmanFilter kf;
  kf.init(b);
  const Vec4 h = cornersFromState(kf.x());
  EXPECT_NEAR(h(0), 100, 1e-4);
  EXPECT_NEAR(h(1), 50, 1e-4);
  EXPECT_NEAR(h(2), 180, 1e-4);
  EXPECT_NEAR(h(3), 140, 1e-4);
}
TEST(KalmanEkf, JacobianMatchesCentralDifferencesOverManyScalesAndRatios) {
  for (double s : {50.0, 400.0, 3000.0, 25000.0, 1e5})
    for (double r : {0.2, 0.41, 1.0, 2.5, 4.0}) {
      Vec7 x;
      x << 321, 187, s, r, 3, -2, 1;
      const Mat47 J = cornerJacobian(x);
      Mat47 Jn = Mat47::Zero();
      for (int j = 0; j < 7; ++j) {
        const double eps = 1e-6 * std::max(1.0, std::abs(x(j)));
        Vec7 xp = x, xm = x;
        xp(j) += eps;
        xm(j) -= eps;
        Jn.col(j) = (cornersFromState(xp) - cornersFromState(xm)) / (2 * eps);
      }
      EXPECT_LT((J - Jn).cwiseAbs().maxCoeff(), 1e-6 * std::max(1.0, J.cwiseAbs().maxCoeff())) << "s=" << s << " r=" << r;
      // velocity columns do not enter the observation
      EXPECT_DOUBLE_EQ(J.rightCols<3>().cwiseAbs().maxCoeff(), 0.0);
    }
}
TEST(KalmanEkf, JacobianMatchesTheSlideEntries) {
  Vec7 x;
  x << 10, 20, 2000, 0.5, 0, 0, 0;
  const Mat47 J = cornerJacobian(x);
  EXPECT_DOUBLE_EQ(J(0, 0), 1.0);                                       // dx1/dcx
  EXPECT_NEAR(J(0, 2), -0.25 * std::sqrt(0.5 / 2000.0), 1e-15);          // dx1/ds = -1/4 sqrt(r/s)
  EXPECT_NEAR(J(0, 3), -0.25 * std::sqrt(2000.0 / 0.5), 1e-12);         // dx1/dr = -1/4 sqrt(s/r)
}
TEST(KalmanEkf, JacobianGuardedAtBoundaryValues) {
  Vec7 x;
  x << 0, 0, 0.0, 0.0, 0, 0, 0;  // degenerate state must not produce NaN/inf
  EXPECT_TRUE(cornerJacobian(x).allFinite());
  x(2) = -3.0;
  x(3) = -1.0;
  EXPECT_TRUE(cornerJacobian(x).allFinite());
  EXPECT_TRUE(cornersFromState(x).allFinite());
}
TEST(KalmanEkf, ConvergesToAStaticBoxAndKeepsPSymmetric) {
  ExtendedKalmanFilter ekf;
  ekf.init(Box{100, 100, 140, 180});
  for (int t = 0; t < 40; ++t) {
    ekf.predict();
    ekf.updateCorners(Box{104, 103, 145, 186});
  }
  const Box b = ekf.box();
  EXPECT_NEAR(b.x1, 104, 0.2);
  EXPECT_NEAR(b.y2, 186, 0.2);
  EXPECT_LT((ekf.P() - ekf.P().transpose()).cwiseAbs().maxCoeff(), 1e-12);
}
TEST(KalmanEkf, DiffersFromLinearKfOnlyThroughLinearisation) {
  // With R derived from the linear filter's R the EKF is the same estimator in a different observation
  // parameterisation: one update from the same prior must be very close but is NOT bit-identical.
  KalmanFilter kf;
  ExtendedKalmanFilter ekf;
  const Box init{100, 100, 140, 180};
  kf.init(init);
  ekf.init(init);
  kf.predict();
  ekf.predict();
  const Box obs{103, 102, 143, 183};
  kf.update(obs);
  ekf.updateCorners(obs);
  EXPECT_LT((kf.x() - ekf.x()).head<4>().cwiseAbs().maxCoeff(), 0.5);
  EXPECT_NE(kf.x()(2), ekf.x()(2));  // linearisation error makes them differ
  EXPECT_NEAR(kf.box().x1, ekf.box().x1, 0.5);
}
TEST(KalmanEkf, PixelNoiseModeIsConfigurable) {
  EkfParams e;
  e.noise = EkfNoise::Pixel;
  e.pixelSigma = 0.5;
  ExtendedKalmanFilter tight(KfParams(), e);
  e.pixelSigma = 20.0;
  ExtendedKalmanFilter loose(KfParams(), e);
  for (auto* f : {&tight, &loose}) { f->init(Box{100, 100, 140, 180}); f->predict(); f->updateCorners(Box{110, 100, 150, 180}); }
  EXPECT_GT(tight.x()(0), loose.x()(0));  // smaller sigma follows the +10 px shift more
  EkfParams bad;
  bad.pixelSigma = 0;
  EXPECT_THROW(ExtendedKalmanFilter(KfParams(), bad), std::invalid_argument);
}
