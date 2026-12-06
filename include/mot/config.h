// YAML configuration for ./build/mot_run. Unknown keys are errors (typos must not silently change an experiment).
// Relative paths are resolved against the directory given by --root (default: the current directory,
// i.e. run mot_run from the repository root).
#pragma once
#include <string>
#include <vector>
#include "mot/postprocess.h"
#include "mot/sort_tracker.h"

namespace mot {

enum class DetSource { Trt, Gt, Cache, CandCache };

struct Config {
  std::string runId;
  std::string outputDir;
  bool overwrite = false;

  std::string imageRoot, labelRoot, seqmap;
  std::vector<std::string> sequences;  // empty: all sequences of the seqmap
  int maxFrames = 0;                   // 0: all frames

  DetSource source = DetSource::Trt;
  std::string engine;
  std::string cacheDir;
  PostprocessParams post;
  int warmup = 3;

  bool trackerEnabled = true;
  TrackerParams tracker;

  bool saveDetections = true;
  bool saveCache = false;   // write <out>/det_cache/<seq>.txt (post-NMS, score >= detector.score_thr)
  bool saveCandidates = false;  // write <out>/cand_cache/<seq>.txt (pre-NMS candidates, score >= detector.score_thr)
  bool saveTiming = true;

  bool videoEnabled = false;
  std::string videoMode = "tracks";  // detections | tracks
  std::vector<std::string> videoSequences;
  std::string videoDir;              // default <output_dir>/video
  std::string videoName;             // optional: file name without extension (default: <seq> or <seq>_track)
  double videoFps = 10.0;
  std::vector<int> classes = {kModelPedestrian, kModelCar};
};

// Throws std::runtime_error / std::invalid_argument with a message naming the offending key.
// `overrides` are "a.b.c=value" strings applied on top of the YAML file (value parsed as YAML, e.g. 0.3, true, iou, [a,b]).
// `effectiveYaml`, when given, receives the final YAML text (file + overrides) so a run can store exactly what it used.
Config loadConfig(const std::string& yamlPath, const std::string& root, const std::vector<std::string>& overrides = {},
                  std::string* effectiveYaml = nullptr);
std::string resolvePath(const std::string& root, const std::string& p);

}  // namespace mot
