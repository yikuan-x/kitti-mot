#include "mot/postprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "mot/nms.h"

namespace mot {

NmsMethod parseNmsMethod(const std::string& s) {
  if (s == "greedy") return NmsMethod::Greedy;
  if (s == "soft") return NmsMethod::Soft;
  throw std::invalid_argument("nms_method must be greedy|soft, got '" + s + "'");
}

LabelPolicy parseLabelPolicy(const std::string& s) {
  if (s == "all80") return LabelPolicy::All80;
  if (s == "target_only") return LabelPolicy::TargetOnly;
  throw std::invalid_argument("label_policy must be all80|target_only, got '" + s + "'");
}

int expectedAnchors(int inputH, int inputW) {
  if (inputH <= 0 || inputW <= 0 || inputH % 32 != 0 || inputW % 32 != 0)
    throw std::invalid_argument("input size must be positive multiples of 32");
  int n = 0;
  for (int s : {8, 16, 32}) n += (inputH / s) * (inputW / s);
  return n;
}

std::vector<Candidate> decodeCandidates(const float* raw, int numAnchors, int numCols, int inputH, int inputW,
                                        const PostprocessParams& p) {
  if (numAnchors != expectedAnchors(inputH, inputW))
    throw std::invalid_argument("anchor count " + std::to_string(numAnchors) + " does not match input size");
  if (numCols != 5 + p.numClasses) throw std::invalid_argument("unexpected number of output columns");
  std::vector<Candidate> out;
  int row = 0;
  for (int stride : {8, 16, 32}) {  // order must match the ONNX head concatenation
    const int hs = inputH / stride, ws = inputW / stride;
    for (int gy = 0; gy < hs; ++gy) {
      for (int gx = 0; gx < ws; ++gx, ++row) {
        const float* r = raw + static_cast<size_t>(row) * numCols;
        const float obj = r[4];
        const float* cls = r + 5;
        int label;
        if (p.labelPolicy == LabelPolicy::All80) {
          label = static_cast<int>(std::max_element(cls, cls + p.numClasses) - cls);
          if (label != kModelPedestrian && label != kModelCar) continue;
        } else {
          label = cls[kModelCar] > cls[kModelPedestrian] ? kModelCar : kModelPedestrian;
        }
        const float score = obj * cls[label];  // obj and cls are already probabilities
        if (!(score >= p.scoreThr)) continue;  // also rejects NaN
        Candidate c;
        c.cx = (r[0] + static_cast<float>(gx)) * stride;
        c.cy = (r[1] + static_cast<float>(gy)) * stride;
        c.w = std::exp(r[2]) * stride;
        c.h = std::exp(r[3]) * stride;
        c.score = score;
        c.cls = label;
        out.push_back(c);
      }
    }
  }
  return out;
}

std::vector<Detection> restoreCandidates(const float* raw, int numAnchors, int numCols, const LetterboxInfo& lb,
                                         const PostprocessParams& p) {
  if (!(lb.r > 0.0) || lb.origW <= 0 || lb.origH <= 0) throw std::invalid_argument("invalid letterbox info");
  const auto cand = decodeCandidates(raw, numAnchors, numCols, lb.dstH, lb.dstW, p);
  std::vector<Detection> dets;
  dets.reserve(cand.size());
  const float W = static_cast<float>(lb.origW), H = static_cast<float>(lb.origH);
  const float inv = static_cast<float>(1.0 / lb.r);
  for (const auto& c : cand) {
    Box b{(c.cx - c.w * 0.5f) * inv, (c.cy - c.h * 0.5f) * inv, (c.cx + c.w * 0.5f) * inv, (c.cy + c.h * 0.5f) * inv};
    if (!b.finite()) continue;
    b.x1 = std::clamp(b.x1, 0.f, W);
    b.x2 = std::clamp(b.x2, 0.f, W);
    b.y1 = std::clamp(b.y1, 0.f, H);
    b.y2 = std::clamp(b.y2, 0.f, H);
    if (!(b.x2 > b.x1 && b.y2 > b.y1)) continue;  // degenerate after clipping
    dets.push_back({b, c.score, c.cls});
  }
  return dets;
}

std::vector<Detection> applyNms(const std::vector<Detection>& dets, const PostprocessParams& p) {
  std::vector<Detection> kept;
  if (p.nmsMethod == NmsMethod::Greedy) {
    for (int i : nmsClassAware(dets, p.nmsThr, p.nmsIouType)) kept.push_back(dets[i]);
  } else {
    for (const auto& r : softNmsClassAware(dets, p.softSigma, p.softScoreThr, p.nmsIouType)) {
      Detection d = dets[r.index];
      d.score = r.score;
      kept.push_back(d);
    }
    std::stable_sort(kept.begin(), kept.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
  }
  if (p.maxDet > 0 && static_cast<int>(kept.size()) > p.maxDet) kept.resize(p.maxDet);
  return kept;
}

std::vector<Detection> postprocess(const float* raw, int numAnchors, int numCols, const LetterboxInfo& lb,
                                   const PostprocessParams& p) {
  return applyNms(restoreCandidates(raw, numAnchors, numCols, lb, p), p);
}

}  // namespace mot
