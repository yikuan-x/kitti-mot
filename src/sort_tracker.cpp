#include "mot/sort_tracker.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "mot/geometry.h"
#include "mot/hungarian.h"

namespace mot {

void TrackerParams::validate() const {
  auto bad = [](const char* m) { throw std::invalid_argument(std::string("tracker config: ") + m); };
  if (minHits < 1) bad("min_hits must be >= 1");
  if (maxAge < 0) bad("max_age must be >= 0");
  if (!(matchIouThreshold >= 0.f && matchIouThreshold <= 1.f)) bad("match_iou_threshold must be in [0,1]");
  if (!(detScoreThr >= 0.f && detScoreThr <= 1.f)) bad("det_score_thr must be in [0,1]");
  if (secondStage) {
    if (!(lowThr >= 0.f && lowThr < highThr && highThr <= 1.f)) bad("need 0 <= low_thr < high_thr <= 1");
    if (!(secondIouThr >= 0.f && secondIouThr <= 1.f)) bad("second_iou_threshold must be in [0,1]");
    if (newTrackThr >= 0.f && newTrackThr < highThr) bad("new_track_thr must be >= high_thr");
  }
}

namespace {

struct Track {
  int id = 0;
  int hits = 0, age = 0, tsu = 0, predictCalls = 0;
  bool confirmed = false;
  float score = 0.f;
  Box box;  // current KF box (prediction before update, posterior after)
  std::unique_ptr<KalmanFilter> kf;
  ExtendedKalmanFilter* ekf = nullptr;  // aliases kf when the EKF is selected
};

struct Pairing {
  std::vector<std::pair<int, int>> matches;  // (index into trackIdx list, index into det list)
  std::vector<int> unmatchedTracks;          // positions into trackIdx list
  std::vector<int> unmatchedDets;            // positions into det list
};

}  // namespace

struct SortTracker::Impl {
  TrackerParams p;
  int cls;
  IdAllocator* ids;
  std::vector<Track> tracks;
  int skipped = 0;

  Pairing associate(const std::vector<int>& trackIdx, const std::vector<Detection>& dets, float thr) const {
    Pairing out;
    const int R = static_cast<int>(trackIdx.size()), C = static_cast<int>(dets.size());
    std::vector<double> iouM(static_cast<size_t>(R) * C), cost(iouM.size());
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) {
        const double v = iou(tracks[trackIdx[r]].box, dets[c].box);
        iouM[static_cast<size_t>(r) * C + c] = v;
        cost[static_cast<size_t>(r) * C + c] = 1.0 - v;
      }
    const Assignment a = hungarian(cost, R, C);
    std::vector<char> tUsed(R, 0), dUsed(C, 0);
    for (const auto& [r, c] : a.pairs) {
      if (iouM[static_cast<size_t>(r) * C + c] < static_cast<double>(thr)) continue;  // gate AFTER the global matching
      out.matches.emplace_back(r, c);
      tUsed[r] = dUsed[c] = 1;
    }
    for (int r = 0; r < R; ++r) if (!tUsed[r]) out.unmatchedTracks.push_back(r);
    for (int c = 0; c < C; ++c) if (!dUsed[c]) out.unmatchedDets.push_back(c);
    return out;
  }

  void applyUpdate(Track& t, const Detection& d) {
    if (t.ekf) t.ekf->updateCorners(d.box);
    else t.kf->update(d.box);
    t.box = t.kf->box();
    t.hits += 1;
    t.tsu = 0;
    t.score = d.score;
    if (t.hits >= p.minHits) t.confirmed = true;
  }

  void spawn(const Detection& d) {
    Track t;
    t.id = ids->next();
    if (p.useEkf) {
      auto e = std::make_unique<ExtendedKalmanFilter>(p.kf, p.ekf);
      t.ekf = e.get();
      t.kf = std::move(e);
    } else {
      t.kf = std::make_unique<KalmanFilter>(p.kf);
    }
    t.kf->init(d.box);
    t.box = t.kf->box();
    t.hits = 1;  // the first observation counts as hit #1
    t.age = 0;
    t.tsu = 0;
    t.score = d.score;
    t.confirmed = t.hits >= p.minHits;
    tracks.push_back(std::move(t));
  }
};

SortTracker::SortTracker(const TrackerParams& params, int cls, IdAllocator* ids) : impl_(new Impl{params, cls, ids, {}, 0}) {
  params.validate();
  if (!ids) throw std::invalid_argument("SortTracker needs an IdAllocator");
}
SortTracker::~SortTracker() = default;
SortTracker::SortTracker(SortTracker&&) noexcept = default;
SortTracker& SortTracker::operator=(SortTracker&&) noexcept = default;

void SortTracker::reset() {
  impl_->tracks.clear();
  impl_->skipped = 0;
}
int SortTracker::skippedInvalid() const { return impl_->skipped; }

std::vector<TrackState> SortTracker::tracks() const {
  std::vector<TrackState> out;
  for (const auto& t : impl_->tracks)
    out.push_back({t.id, impl_->cls, t.hits, t.age, t.tsu, t.predictCalls, t.confirmed, t.box});
  return out;
}

std::vector<TrackOutput> SortTracker::update(const std::vector<Detection>& all) {
  Impl& m = *impl_;
  const TrackerParams& p = m.p;

  // ---- 1. predict every track exactly once
  for (auto& t : m.tracks) {
    t.kf->predict();
    t.predictCalls += 1;
    t.age += 1;
    t.tsu += 1;
    t.box = t.kf->box();
  }
  // a numerically broken track (non-finite state) can never be matched: drop it
  m.tracks.erase(std::remove_if(m.tracks.begin(), m.tracks.end(),
                                [](const Track& t) { return !t.kf->x().allFinite() || !t.box.finite(); }),
                 m.tracks.end());

  // ---- split detections
  std::vector<Detection> first, low;
  for (const auto& d : all) {
    if (d.cls != m.cls) continue;
    if (!d.box.finite() || !(d.box.x2 > d.box.x1 && d.box.y2 > d.box.y1) || !std::isfinite(d.score)) {
      m.skipped += 1;
      continue;
    }
    if (p.secondStage) {
      if (d.score > p.highThr) first.push_back(d);
      else if (d.score > p.lowThr) low.push_back(d);
    } else if (d.score >= p.detScoreThr) {
      first.push_back(d);
    }
  }

  // ---- 2. first round
  std::vector<int> allTracks(m.tracks.size());
  for (size_t i = 0; i < allTracks.size(); ++i) allTracks[i] = static_cast<int>(i);
  const Pairing r1 = m.associate(allTracks, first, p.matchIouThreshold);
  for (const auto& [ti, di] : r1.matches) m.applyUpdate(m.tracks[allTracks[ti]], first[di]);

  // ---- 3. second round on the leftover tracks
  if (p.secondStage) {
    std::vector<int> left;
    for (int ti : r1.unmatchedTracks) left.push_back(allTracks[ti]);
    const Pairing r2 = m.associate(left, low, p.secondIouThr);
    for (const auto& [ti, di] : r2.matches) m.applyUpdate(m.tracks[left[ti]], low[di]);
    // unmatched low boxes are discarded: low scores never create tracks
  }

  // ---- 5. new tracks from unmatched first-round detections
  const float newThr = p.newTrackThr >= 0.f ? p.newTrackThr : (p.secondStage ? p.highThr : p.detScoreThr);
  for (int di : r1.unmatchedDets)
    if (first[di].score >= newThr) m.spawn(first[di]);

  // ---- 6. deletion
  m.tracks.erase(std::remove_if(m.tracks.begin(), m.tracks.end(), [&](const Track& t) { return t.tsu > p.maxAge; }),
                 m.tracks.end());

  // ---- 7. output
  std::vector<TrackOutput> out;
  for (const auto& t : m.tracks)
    if (t.confirmed && t.tsu == 0) out.push_back({t.id, m.cls, t.box, t.score});
  return out;
}

// ------------------------------------------------------------------ MultiClassTracker
MultiClassTracker::MultiClassTracker(const TrackerParams& params, std::vector<int> classes) : classes_(std::move(classes)) {
  params.validate();
  for (int c : classes_) trackers_.emplace_back(params, c, &ids_);
}

std::vector<TrackOutput> MultiClassTracker::update(const std::vector<Detection>& dets) {
  std::vector<TrackOutput> out;
  for (auto& t : trackers_) {
    auto o = t.update(dets);
    out.insert(out.end(), o.begin(), o.end());
  }
  return out;
}

void MultiClassTracker::reset() {
  ids_.reset();
  for (auto& t : trackers_) t.reset();
}

std::vector<TrackState> MultiClassTracker::tracks() const {
  std::vector<TrackState> out;
  for (const auto& t : trackers_) {
    auto s = t.tracks();
    out.insert(out.end(), s.begin(), s.end());
  }
  return out;
}

int MultiClassTracker::skippedInvalid() const {
  int n = 0;
  for (const auto& t : trackers_) n += t.skippedInvalid();
  return n;
}

}  // namespace mot
