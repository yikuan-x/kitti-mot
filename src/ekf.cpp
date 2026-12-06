#include "mot/ekf.h"

#include <cmath>
#include <stdexcept>

namespace mot {

Vec4 cornersFromState(const Vec7& x) {
  const double s = std::max(x(2), 1e-6), r = std::max(x(3), 1e-6);
  const double w = std::sqrt(s * r), h = std::sqrt(s / r);
  return Vec4(x(0) - 0.5 * w, x(1) - 0.5 * h, x(0) + 0.5 * w, x(1) + 0.5 * h);
}

Mat47 cornerJacobian(const Vec7& x) {
  const double s = std::max(x(2), 1e-6), r = std::max(x(3), 1e-6);
  const double w = std::sqrt(s * r), h = std::sqrt(s / r);
  const double dwds = r / (2.0 * w), dwdr = s / (2.0 * w);
  const double dhds = 1.0 / (2.0 * std::sqrt(s * r)), dhdr = -h / (2.0 * r);
  Mat47 H = Mat47::Zero();
  H(0, 0) = 1; H(0, 2) = -0.5 * dwds; H(0, 3) = -0.5 * dwdr;
  H(1, 1) = 1; H(1, 2) = -0.5 * dhds; H(1, 3) = -0.5 * dhdr;
  H(2, 0) = 1; H(2, 2) = 0.5 * dwds;  H(2, 3) = 0.5 * dwdr;
  H(3, 1) = 1; H(3, 2) = 0.5 * dhds;  H(3, 3) = 0.5 * dhdr;
  return H;
}

Vec4 boxToCorners(const Box& b) {
  if (!b.finite()) throw std::invalid_argument("boxToCorners: non-finite box");
  return Vec4(b.x1, b.y1, b.x2, b.y2);
}

ExtendedKalmanFilter::ExtendedKalmanFilter(const KfParams& kf, const EkfParams& ekf) : KalmanFilter(kf), ekf_(ekf) {
  if (!(ekf.pixelSigma > 0)) throw std::invalid_argument("EKF pixelSigma must be positive");
}

void ExtendedKalmanFilter::updateCorners(const Box& box) {
  (void)boxToZ(box);  // validates positive size
  updateCorners(boxToCorners(box));
}

void ExtendedKalmanFilter::updateCorners(const Vec4& zc) {
  const Mat47 H = cornerJacobian(x_);  // re-linearised at the current estimate every update
  Mat4 R;
  if (ekf_.noise == EkfNoise::Pixel) {
    R = Mat4::Identity() * (ekf_.pixelSigma * ekf_.pixelSigma * params_.measurementNoiseScale);
  } else {
    // Push the centre-parameterised noise through J = d(corners)/d(cx,cy,s,r) at the current estimate.
    const Mat4 J = H.leftCols<4>();
    R = J * R_ * J.transpose();
  }
  const Eigen::VectorXd y = zc - cornersFromState(x_);  // nonlinear residual z - h(x)
  updateWith(y, H, R);
}

}  // namespace mot
