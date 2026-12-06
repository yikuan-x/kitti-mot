// YOLOX decode + class filter + NMS + coordinate restore.
//
// Fixed order (the Python reference tools/ref_pipeline.py follows the same order):
//   1. decode all anchors (grids for stride 8,16,32, row-major y then x):
//        xy = (raw_xy + grid) * stride ; wh = exp(raw_wh) * stride ; obj/cls are already sigmoid-ed
//   2. per anchor: score = obj * cls ; label chosen by `LabelPolicy`; keep only model classes 0 (Pedestrian)
//      and 2 (Car) with score >= score_thr
//   3. cxcywh -> xyxy, divide by letterbox r, clip to [0,W]x[0,H], drop non-finite / zero-area boxes
//   4. class-aware NMS (greedy or Gaussian soft) with the configured overlap type
//   5. keep the top max_det by score
#pragma once
#include <string>
#include <vector>
#include "mot/geometry.h"
#include "mot/preprocess.h"
#include "mot/types.h"

namespace mot {

enum class NmsMethod { Greedy, Soft };
// All80:      label = argmax over all 80 classes (YOLOX official). Anchors whose argmax is not 0/2 are dropped.
// TargetOnly: label = argmax over {0,2} only (an anchor can never be lost to e.g. "truck").
enum class LabelPolicy { All80, TargetOnly };

struct PostprocessParams {
  float scoreThr = 0.3f;
  float nmsThr = 0.45f;
  IouType nmsIouType = IouType::IoU;
  NmsMethod nmsMethod = NmsMethod::Greedy;
  float softSigma = 0.5f;
  float softScoreThr = 0.1f;  // Soft-NMS drops boxes whose decayed score is below this
  LabelPolicy labelPolicy = LabelPolicy::All80;
  int maxDet = 300;
  int numClasses = 80;
};

NmsMethod parseNmsMethod(const std::string& s);
LabelPolicy parseLabelPolicy(const std::string& s);

// Number of anchors for an input size: sum over strides of (H/s)*(W/s). Throws if H or W is not divisible by 32.
int expectedAnchors(int inputH, int inputW);

// `raw` is [numAnchors][5 + numClasses] row-major (the engine/ONNX output without the batch dim).
struct Candidate { float cx, cy, w, h, score; int cls; };
std::vector<Candidate> decodeCandidates(const float* raw, int numAnchors, int numCols, int inputH, int inputW,
                                        const PostprocessParams& p);
// Steps 1-3: decode, label/score filter, restore to the original image, clip, drop degenerate. NO NMS yet.
std::vector<Detection> restoreCandidates(const float* raw, int numAnchors, int numCols, const LetterboxInfo& lb,
                                         const PostprocessParams& p);
// Steps 4-5: class-aware NMS (greedy or Gaussian soft, configured overlap type) and top max_det.
// Pure function of the candidates, so NMS variants can be evaluated from a saved candidate cache.
std::vector<Detection> applyNms(const std::vector<Detection>& candidates, const PostprocessParams& p);
// restoreCandidates + applyNms
std::vector<Detection> postprocess(const float* raw, int numAnchors, int numCols, const LetterboxInfo& lb,
                                   const PostprocessParams& p);

}  // namespace mot
