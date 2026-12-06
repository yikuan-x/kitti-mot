// Greedy / class-aware / offset / Gaussian soft NMS.
//
// Semantics (verified by tests):
//  * candidates are ordered by score descending; equal scores keep input order (stable);
//  * a candidate is suppressed only if overlap(kept, candidate) is STRICTLY greater than the threshold;
//    overlap == threshold is kept (same as torchvision);
//  * boxes of different classes never suppress each other in the class-aware functions;
//  * all functions return indices into the input arrays.
#pragma once
#include <utility>
#include <vector>
#include "mot/geometry.h"
#include "mot/types.h"

namespace mot {

// Kept indices, sorted by score descending.
std::vector<int> nmsGreedy(const std::vector<Box>& boxes, const std::vector<float>& scores, float iouThr,
                           IouType type = IouType::IoU);

// Per-class greedy NMS (variant A in the handout). Result is globally sorted by score descending.
std::vector<int> nmsClassAware(const std::vector<Detection>& dets, float iouThr, IouType type = IouType::IoU);

// Variant B: translate every class into its own region and call greedy NMS once.
// Only plain IoU is supported (GIoU/DIoU/CIoU depend on the enclosing box, which a shift changes).
// The shift per class is (maxCoord - minCoord + 1) so that negative / large coordinates are handled too.
std::vector<int> nmsClassAwareOffset(const std::vector<Detection>& dets, float iouThr);

struct SoftNmsResult {
  int index;
  float score;  // decayed score
};
// Gaussian Soft-NMS: repeatedly pick the highest score m; every remaining d gets
// score *= exp(-overlap(m,d)^2 / sigma); drop those whose updated score < scoreThr.
// Returned in selection order with their UPDATED scores. sigma must be finite and > 0.
std::vector<SoftNmsResult> softNms(const std::vector<Box>& boxes, const std::vector<float>& scores, float sigma,
                                   float scoreThr, IouType type = IouType::IoU);
std::vector<SoftNmsResult> softNmsClassAware(const std::vector<Detection>& dets, float sigma, float scoreThr,
                                             IouType type = IouType::IoU);

}  // namespace mot
