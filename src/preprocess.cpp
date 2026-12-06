#include "mot/preprocess.h"

#include <algorithm>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace mot {

cv::Mat letterboxImage(const cv::Mat& bgr, int dstH, int dstW, LetterboxInfo* info) {
  if (bgr.empty() || bgr.type() != CV_8UC3) throw std::invalid_argument("letterbox: need a non-empty CV_8UC3 BGR image");
  if (dstH <= 0 || dstW <= 0) throw std::invalid_argument("letterbox: invalid target size");
  const int h = bgr.rows, w = bgr.cols;
  // double precision on purpose: int(w * r) must agree with the Python reference (float64) for every image size
  const double r = std::min(static_cast<double>(dstH) / h, static_cast<double>(dstW) / w);
  // YOLOX: int(img.shape[0] * r); truncation, at least 1 pixel.
  const int newH = std::max(1, std::min(dstH, static_cast<int>(h * r)));
  const int newW = std::max(1, std::min(dstW, static_cast<int>(w * r)));
  cv::Mat canvas(dstH, dstW, CV_8UC3, cv::Scalar(114, 114, 114));
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
  resized.copyTo(canvas(cv::Rect(0, 0, newW, newH)));
  if (info) {
    info->r = r;
    info->origW = w;
    info->origH = h;
    info->newW = newW;
    info->newH = newH;
    info->dstW = dstW;
    info->dstH = dstH;
  }
  return canvas;
}

LetterboxInfo letterbox(const cv::Mat& bgr, int dstH, int dstW, std::vector<float>& out) {
  LetterboxInfo info;
  cv::Mat canvas = letterboxImage(bgr, dstH, dstW, &info);
  const size_t plane = static_cast<size_t>(dstH) * dstW;
  out.resize(plane * 3);
  for (int y = 0; y < dstH; ++y) {
    const uchar* row = canvas.ptr<uchar>(y);
    for (int x = 0; x < dstW; ++x) {
      const size_t p = static_cast<size_t>(y) * dstW + x;
      // channel order stays B,G,R exactly as OpenCV delivers it
      out[p] = row[3 * x + 0];
      out[plane + p] = row[3 * x + 1];
      out[2 * plane + p] = row[3 * x + 2];
    }
  }
  return info;
}

}  // namespace mot
