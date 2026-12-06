// KITTI tracking file formats: seqmap, GT labels (as detections), detection cache, result writer.
#pragma once
#include <map>
#include <string>
#include <vector>
#include "mot/sort_tracker.h"
#include "mot/types.h"

namespace mot {

struct SeqInfo {
  std::string name;  // "0017"
  int start = 0;     // first frame (0)
  int length = 0;    // number of frames (TrackEval seqmap 4th field)
};

// Lines "<seq> empty <start> <length>" (TrackEval format). Throws on malformed lines / empty maps.
std::vector<SeqInfo> readSeqmap(const std::string& path);
// Sorted file names ("000000.png", ...) of one sequence directory; throws if missing/empty.
std::vector<std::string> listFrames(const std::string& seqImageDir);

// GT rows of type Car / Pedestrian as detections (score 1.0, model class ids 2 / 0), grouped by 0-based frame.
// Van, Person_sitting, DontCare, ... are NOT turned into detections (TrackEval treats them as ignore/distractor).
std::map<int, std::vector<Detection>> readGtDetections(const std::string& labelFile);

// Detection cache: "# mot-det-cache v1 score_thr=<x>" header, then "frame cls score x1 y1 x2 y2" per line.
struct DetCache {
  float scoreThr = 0.f;
  std::map<int, std::vector<Detection>> frames;
};
void writeDetCache(const std::string& path, float scoreThr, const std::map<int, std::vector<Detection>>& frames);
DetCache readDetCache(const std::string& path);

// One result file per sequence, 18 columns:
//   frame id type -1 -1 -10 x1 y1 x2 y2 -1 -1 -1 -1000 -1000 -1000 -10 score
// Every output goes through validate(): known type, finite coordinates/score, non-degenerate box,
// frame in [0, numFrames), unique id per frame. Violations throw std::runtime_error.
class KittiWriter {
 public:
  KittiWriter(std::string path, int numFrames);
  void add(int frame, const TrackOutput& t);
  void close();  // writes the file (an empty file when nothing was added)
  size_t rows() const { return rows_; }
  static std::string format(int frame, const TrackOutput& t);
 private:
  std::string path_;
  int numFrames_;
  std::vector<std::string> lines_;
  std::map<int, std::vector<int>> idsPerFrame_;
  size_t rows_ = 0;
  bool closed_ = false;
};

}  // namespace mot
