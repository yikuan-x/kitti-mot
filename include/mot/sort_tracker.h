// SORT tracker (Kalman predict -> cost 1-IoU -> Hungarian -> IoU gate -> update -> lifecycle) with the
// optional ByteTrack-style second association (low-score boxes only extend existing tracks).
//
// Per frame, for ONE class (exactly this order, every track is predicted exactly once):
//   1. every track: predict(), age++, time_since_update++
//   2. first round : tracks x first-round detections, cost = 1 - IoU, Hungarian, then pairs with
//                    IoU < match_iou_threshold are dropped (both ends become unmatched; IoU == thr is kept)
//   3. second round (optional): still-unmatched tracks x low-score detections with second_iou_threshold
//   4. matched tracks: KF/EKF update, hits++, time_since_update = 0
//   5. unmatched first-round detections (score >= new_track_thr) start new Tentative tracks (hits = 1)
//   6. tracks with time_since_update > max_age are deleted
//   7. output: confirmed (cumulative hits >= min_hits) AND matched in this frame (time_since_update == 0)
//
// Detection split. Standard SORT: first round uses every detection with score >= det_score_thr.
// Two-stage: high = score > high_thr, low = low_thr < score <= high_thr, score <= low_thr is ignored.
// The detector's own score threshold must therefore be <= low_thr in two-stage mode (checked by mot_run).
#pragma once
#include <memory>
#include <vector>
#include "mot/ekf.h"
#include "mot/kalman_filter.h"
#include "mot/types.h"

namespace mot {

struct TrackerParams {
  int minHits = 3;
  int maxAge = 15;
  float matchIouThreshold = 0.3f;
  float detScoreThr = 0.f;   // standard mode: first-round detections need score >= this
  KfParams kf;
  bool useEkf = false;
  EkfParams ekf;
  bool secondStage = false;
  float highThr = 0.5f;
  float lowThr = 0.1f;
  float secondIouThr = 0.5f;
  float newTrackThr = -1.f;  // < 0: use highThr (two-stage) / detScoreThr (standard)
  void validate() const;     // throws std::invalid_argument
};

struct TrackOutput {
  int id = 0;
  int cls = 0;
  Box box;
  float score = 0.f;
};

struct TrackState {  // read-only snapshot for tests and debugging
  int id = 0;
  int cls = 0;
  int hits = 0, age = 0, timeSinceUpdate = 0;
  int predictCalls = 0;
  bool confirmed = false;
  Box box;
};

class IdAllocator {
 public:
  int next() { return ++last_; }
  void reset() { last_ = 0; }
  int last() const { return last_; }
 private:
  int last_ = 0;
};

class SortTracker {
 public:
  SortTracker(const TrackerParams& params, int cls, IdAllocator* ids);
  ~SortTracker();
  SortTracker(SortTracker&&) noexcept;
  SortTracker& operator=(SortTracker&&) noexcept;
  // `dets` must only contain detections of this tracker's class. Call once per frame (also for empty frames).
  std::vector<TrackOutput> update(const std::vector<Detection>& dets);
  void reset();
  std::vector<TrackState> tracks() const;
  int skippedInvalid() const;  // detections ignored for non-finite / non-positive size

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Car and Pedestrian get independent trackers that share ONE id counter; ids never repeat within a
// sequence and are reset by reset() at every sequence start.
class MultiClassTracker {
 public:
  MultiClassTracker(const TrackerParams& params, std::vector<int> classes);
  MultiClassTracker(const MultiClassTracker&) = delete;  // member trackers point at ids_
  MultiClassTracker& operator=(const MultiClassTracker&) = delete;
  std::vector<TrackOutput> update(const std::vector<Detection>& dets);  // detections of any class
  void reset();
  std::vector<TrackState> tracks() const;
  int skippedInvalid() const;
 private:
  IdAllocator ids_;
  std::vector<int> classes_;
  std::vector<SortTracker> trackers_;
};

}  // namespace mot
