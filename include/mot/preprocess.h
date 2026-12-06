// YOLOX letterbox preprocessing: BGR, 0-255 (no /255, no mean), float32, NCHW,
// r = min(H/h, W/w), resized with INTER_LINEAR to (int(h*r), int(w*r)),
// pasted at the TOP-LEFT of a canvas filled with 114.
#pragma once
#include <vector>
#include <opencv2/core.hpp>

namespace mot {

struct LetterboxInfo {
  double r = 1.0;           // scale applied to the original image (double, like the Python reference)
  int origW = 0, origH = 0; // original size
  int newW = 0, newH = 0;   // size of the resized image inside the canvas
  int dstW = 0, dstH = 0;   // network input size
};

// Fills `out` with dstH*dstW*3 floats in CHW order. `bgr` must be CV_8UC3 and non-empty.
LetterboxInfo letterbox(const cv::Mat& bgr, int dstH, int dstW, std::vector<float>& out);
// Same canvas, as an 8-bit HWC image (used by the visual check and the tests).
cv::Mat letterboxImage(const cv::Mat& bgr, int dstH, int dstW, LetterboxInfo* info = nullptr);

}  // namespace mot
