// SORT-style constant-velocity Kalman filter, 7-D state, dt = 1 frame.
//   x = [cx, cy, s, r, vcx, vcy, vs]   s = w*h (area), r = w/h (aspect), r has no velocity
//   z = [cx, cy, s, r]                  H = [I4 | 0]   (4x7)
//   F = I7 with F(0,4)=F(1,5)=F(2,6)=1
// Default noise (course slide s4 p10; SORT's original code additionally uses P*=10 and Q(vs,vs)*=0.01):
//   P0 = diag(1,1,1,1, 1000,1000,1000)   unknown initial velocity -> large variance
//   Q  = qScale * diag(1,1,1,1, 0.01,0.01,0.01)
//   R  = rScale * diag(1,1,10,10)
#pragma once
#include <Eigen/Dense>
#include "mot/types.h"

namespace mot {

using Vec7 = Eigen::Matrix<double, 7, 1>;
using Vec4 = Eigen::Matrix<double, 4, 1>;
using Mat7 = Eigen::Matrix<double, 7, 7>;
using Mat4 = Eigen::Matrix<double, 4, 4>;
using Mat47 = Eigen::Matrix<double, 4, 7>;
using Mat74 = Eigen::Matrix<double, 7, 4>;

struct KfParams {
  double pVelScale = 1000.0;      // initial variance of the 3 velocity components
  double qVelScale = 0.01;        // process noise of the velocity components (relative to position terms)
  double rSrScale = 10.0;         // measurement noise multiplier on s and r
  double processNoiseScale = 1.0; // global multiplier on Q
  double measurementNoiseScale = 1.0;  // global multiplier on R
};

// Conversions. boxToZ throws std::invalid_argument for non-finite or non-positive-size boxes.
Vec4 boxToZ(const Box& b);
// Never returns NaN: s and r are floored at a tiny positive value before taking square roots.
Box stateToBox(double cx, double cy, double s, double r);

class KalmanFilter {
 public:
  explicit KalmanFilter(const KfParams& params = KfParams());
  virtual ~KalmanFilter() = default;  // trackers also own ExtendedKalmanFilter through this base
  void init(const Box& box);      // x = [z, 0,0,0], P = P0
  void init(const Vec4& z);
  void predict();                 // area guard, x = Fx, P = F P F' + Q
  void update(const Vec4& z);     // linear solve for K, Joseph form P
  void update(const Box& box) { update(boxToZ(box)); }
  Box box() const;                // current state as xyxy
  Vec4 z() const { return x_.head<4>(); }

  const Vec7& x() const { return x_; }
  const Mat7& P() const { return P_; }
  Vec7& mutableX() { return x_; }
  Mat7& mutableP() { return P_; }
  const Mat7& F() const { return F_; }
  const Mat47& H() const { return H_; }
  const Mat7& Q() const { return Q_; }
  const Mat4& R() const { return R_; }
  const Mat7& P0() const { return P0_; }
  const KfParams& params() const { return params_; }

  // Generic Kalman measurement update used by both KF (linear h) and EKF (Jacobian + nonlinear residual).
  // `y` is the innovation z - h(x), `H` the (Jacobian of the) observation matrix, `R` the noise.
  void updateWith(const Eigen::VectorXd& y, const Eigen::MatrixXd& H, const Eigen::MatrixXd& R);

 protected:
  KfParams params_;
  Mat7 F_, Q_, P0_;
  Mat47 H_;
  Mat4 R_;
  Vec7 x_;
  Mat7 P_;
};

}  // namespace mot
