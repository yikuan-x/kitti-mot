#include "mot/kalman_filter.h"

#include <cmath>
#include <stdexcept>

namespace mot {

Vec4 boxToZ(const Box& b) {
  if (!b.finite()) throw std::invalid_argument("boxToZ: non-finite box");
  const double w = static_cast<double>(b.x2) - b.x1, h = static_cast<double>(b.y2) - b.y1;
  if (!(w > 0.0 && h > 0.0)) throw std::invalid_argument("boxToZ: box must have positive width and height");
  return Vec4(b.x1 + 0.5 * w, b.y1 + 0.5 * h, w * h, w / h);
}

Box stateToBox(double cx, double cy, double s, double r) {
  const double eps = 1e-6;
  s = std::max(s, eps);
  r = std::max(r, eps);
  const double w = std::sqrt(s * r);
  const double h = s / w;
  return Box{static_cast<float>(cx - 0.5 * w), static_cast<float>(cy - 0.5 * h), static_cast<float>(cx + 0.5 * w),
             static_cast<float>(cy + 0.5 * h)};
}

KalmanFilter::KalmanFilter(const KfParams& p) : params_(p) {
  if (!(p.pVelScale > 0 && p.qVelScale > 0 && p.rSrScale > 0 && p.processNoiseScale > 0 && p.measurementNoiseScale > 0))
    throw std::invalid_argument("Kalman noise parameters must be positive");
  F_.setIdentity();
  F_(0, 4) = F_(1, 5) = F_(2, 6) = 1.0;
  H_.setZero();
  H_.leftCols<4>().setIdentity();
  Q_.setIdentity();
  Q_.diagonal().tail<3>().setConstant(p.qVelScale);
  Q_ *= p.processNoiseScale;
  R_.setIdentity();
  R_(2, 2) = R_(3, 3) = p.rSrScale;
  R_ *= p.measurementNoiseScale;
  P0_.setIdentity();
  P0_.diagonal().tail<3>().setConstant(p.pVelScale);
  x_.setZero();
  P_ = P0_;
}

void KalmanFilter::init(const Vec4& z) {
  x_.setZero();
  x_.head<4>() = z;
  P_ = P0_;
}
void KalmanFilter::init(const Box& box) { init(boxToZ(box)); }

void KalmanFilter::predict() {
  if (x_(2) + x_(6) <= 0.0) x_(6) = 0.0;  // area must stay positive
  x_ = F_ * x_;
  P_ = F_ * P_ * F_.transpose() + Q_;
}

void KalmanFilter::updateWith(const Eigen::VectorXd& y, const Eigen::MatrixXd& H, const Eigen::MatrixXd& R) {
  if (!y.allFinite()) throw std::invalid_argument("Kalman update: non-finite innovation");
  const Eigen::MatrixXd Pm = P_;
  const Eigen::MatrixXd S = H * Pm * H.transpose() + R;
  // K = P H' S^-1, computed from the PRE-update P by a linear solve (S is SPD): K' = S^-1 (H P)
  const Eigen::MatrixXd Kt = S.ldlt().solve(H * Pm);
  const Eigen::MatrixXd K = Kt.transpose();
  x_ += K * y;
  const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(7, 7) - K * H;
  const Eigen::MatrixXd Pn = IKH * Pm * IKH.transpose() + K * R * K.transpose();  // Joseph form
  P_ = 0.5 * (Pn + Pn.transpose());                                                // keep exactly symmetric
}

void KalmanFilter::update(const Vec4& z) {
  const Eigen::VectorXd y = z - H_ * x_;
  updateWith(y, H_, R_);
}

Box KalmanFilter::box() const { return stateToBox(x_(0), x_(1), x_(2), x_(3)); }

}  // namespace mot
