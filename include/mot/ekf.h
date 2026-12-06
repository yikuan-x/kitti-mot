// Extended Kalman filter with CORNER observations z = [x1,y1,x2,y2] (course s4 p12, optional).
// State, F and Q are identical to the linear KalmanFilter; only the measurement model differs:
//   w = sqrt(s r), h = sqrt(s / r)
//   h(x) = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
// Jacobian H = dh/dx (4x7), non-zero in columns cx, cy, s, r only (see docs/ekf-jacobian.md):
//   dw/ds = r/(2w) = 0.5 sqrt(r/s)      dw/dr = s/(2w) = 0.5 sqrt(s/r)
//   dh/ds = 1/(2 sqrt(s r))            dh/dr = -h/(2r)
//   row x1: [1, 0, -dw/ds/2, -dw/dr/2, 0,0,0]   row x2: [1, 0, +dw/ds/2, +dw/dr/2, 0,0,0]
//   row y1: [0, 1, -dh/ds/2, -dh/dr/2, 0,0,0]   row y2: [0, 1, +dh/ds/2, +dh/dr/2, 0,0,0]
// Measurement noise R is either derived from the linear filter's R through the same transform
// (R_c = J R J', `FromKf`) or an isotropic pixel variance (`Pixel`).
#pragma once
#include "mot/kalman_filter.h"

namespace mot {

enum class EkfNoise { FromKf, Pixel };

struct EkfParams {
  EkfNoise noise = EkfNoise::FromKf;
  double pixelSigma = 2.0;  // used when noise == Pixel (std-dev in pixels, scaled by measurementNoiseScale)
};

Vec4 cornersFromState(const Vec7& x);          // h(x)
Mat47 cornerJacobian(const Vec7& x);           // analytic dh/dx
Vec4 boxToCorners(const Box& b);

class ExtendedKalmanFilter : public KalmanFilter {
 public:
  explicit ExtendedKalmanFilter(const KfParams& kf = KfParams(), const EkfParams& ekf = EkfParams());
  void updateCorners(const Box& box);
  void updateCorners(const Vec4& corners);
  const EkfParams& ekfParams() const { return ekf_; }

 private:
  EkfParams ekf_;
};

}  // namespace mot
