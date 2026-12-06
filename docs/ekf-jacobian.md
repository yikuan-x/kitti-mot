# EKF with corner observations: derivation

Implemented in [`include/mot/ekf.h`](../include/mot/ekf.h) / [`src/ekf.cpp`](../src/ekf.cpp) (course s4 p11-12, optional task).

State and motion model are those of the linear filter (`x = [cx, cy, s, r, vcx, vcy, vs]`, `s = w*h`, `r = w/h`,
constant velocity, `F` as in `kalman_filter.h`), so **predict is identical**. Only the measurement changes: the detector box is used
directly as corners `z = [x1, y1, x2, y2]`.

## Observation function

With `w = sqrt(s*r)` and `h = sqrt(s/r)` (because `s = w*h`, `r = w/h`):

```
h(x) = [ cx - w/2,  cy - h/2,  cx + w/2,  cy + h/2 ]
```

## Jacobian `H = dh/dx` (4 x 7)

Partial derivatives of the two non-trivial building blocks:

```
dw/ds =  r / (2w) = 1/2 * sqrt(r/s)        dw/dr =  s / (2w) = 1/2 * sqrt(s/r)
dh/ds =  1 / (2 sqrt(s r))                 dh/dr = -h / (2r) = -1/2 * sqrt(s) * r^(-3/2)
```

Rows (columns 5-7, the velocities, are zero because the corners do not depend on them):

```
          cx   cy        s              r           vcx vcy vs
x1 :  [   1    0   -1/2 dw/ds     -1/2 dw/dr          0   0   0 ]
y1 :  [   0    1   -1/2 dh/ds     -1/2 dh/dr          0   0   0 ]
x2 :  [   1    0   +1/2 dw/ds     +1/2 dw/dr          0   0   0 ]
y2 :  [   0    1   +1/2 dh/ds     +1/2 dh/dr          0   0   0 ]
```

Check against the slide: `dx1/ds = -1/2 * 1/2 sqrt(r/s) = -1/4 sqrt(r/s)` and `dx1/dr = -1/4 sqrt(s/r)` (unit test `KalmanEkf.JacobianMatchesTheSlideEntries`).
`H` depends on `s` and `r`, so it is re-evaluated at the current state every update. `s` and `r` are floored at `1e-6` inside
`cornersFromState` / `cornerJacobian` so that a pathological predicted state can never produce NaN/inf.

## Update

```
y = z - h(x)                         # nonlinear residual (NOT H x)
S = H P H' + R ;  K = P H' S^-1      # linear solve, pre-update P
x = x + K y ;  P = (I-KH) P (I-KH)' + K R K'   # Joseph form, symmetrised
```

## Measurement noise `R` (4 x 4)

* `from_kf` (default): push the linear filter's `R_c = diag(1,1,10,10)` (on `[cx,cy,s,r]`) through the same transform,
  `R = J R_c J'`, `J = dh/d[cx,cy,s,r]` at the current estimate. `J` is invertible (`det = -h/(2w)` for the (s,r) block), so `R` is positive definite.
  In this mode the EKF is the same estimator as the KF in a different parameterisation; the two differ only through linearisation error.
* `pixel`: `R = (pixel_sigma^2 * measurement_noise_scale) I`, an isotropic corner noise in pixels. This is the mode in which the EKF can
  genuinely behave differently from the KF.

## Tests

`ctest -R KalmanEkf`: the analytic Jacobian is compared with central differences for 25 (s, r) combinations spanning three decades of area
and aspect ratios 0.2-4; boundary states (`s <= 0`, `r <= 0`) stay finite; static-box convergence; `P` symmetry; EKF vs KF on one update; noise-mode behaviour.
