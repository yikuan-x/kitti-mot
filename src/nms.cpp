#include "mot/nms.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace mot {
namespace {

void checkSizes(size_t nb, size_t ns) {
  if (nb != ns) throw std::invalid_argument("boxes and scores must have the same length");
}

// Indices sorted by score descending, ties by ascending index.
std::vector<int> order(const std::vector<float>& scores) {
  std::vector<int> idx(scores.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return scores[a] > scores[b]; });
  return idx;
}

}  // namespace

std::vector<int> nmsGreedy(const std::vector<Box>& boxes, const std::vector<float>& scores, float iouThr,
                           IouType type) {
  checkSizes(boxes.size(), scores.size());
  if (!std::isfinite(iouThr)) throw std::invalid_argument("NMS threshold must be finite");
  std::vector<int> keep;
  std::vector<int> pending = order(scores);
  std::vector<char> removed(boxes.size(), 0);
  for (size_t p = 0; p < pending.size(); ++p) {
    const int i = pending[p];
    if (removed[i]) continue;
    keep.push_back(i);
    // Only boxes ranked after i can be suppressed by i.
    for (size_t q = p + 1; q < pending.size(); ++q) {
      const int j = pending[q];
      if (!removed[j] && overlap(type, boxes[i], boxes[j]) > iouThr) removed[j] = 1;
    }
  }
  return keep;
}

std::vector<int> nmsClassAware(const std::vector<Detection>& dets, float iouThr, IouType type) {
  std::map<int, std::vector<int>> groups;
  for (size_t i = 0; i < dets.size(); ++i) groups[dets[i].cls].push_back(static_cast<int>(i));
  std::vector<int> out;
  for (const auto& [cls, members] : groups) {
    (void)cls;
    std::vector<Box> b;
    std::vector<float> s;
    for (int m : members) {
      b.push_back(dets[m].box);
      s.push_back(dets[m].score);
    }
    for (int k : nmsGreedy(b, s, iouThr, type)) out.push_back(members[k]);
  }
  std::stable_sort(out.begin(), out.end(), [&](int a, int b) {
    if (dets[a].score != dets[b].score) return dets[a].score > dets[b].score;
    return a < b;
  });
  return out;
}

std::vector<int> nmsClassAwareOffset(const std::vector<Detection>& dets, float iouThr) {
  if (dets.empty()) return {};
  float lo = dets[0].box.x1, hi = dets[0].box.x2;
  for (const auto& d : dets) {
    if (!d.box.finite()) throw std::invalid_argument("non-finite box");
    lo = std::min({lo, d.box.x1, d.box.y1});
    hi = std::max({hi, d.box.x2, d.box.y2});
  }
  const float span = (hi - lo) + 1.f;
  // Dense class ranks so that class ids such as {0, 2} do not waste range.
  std::map<int, int> rank;
  for (const auto& d : dets) rank.emplace(d.cls, 0);
  int r = 0;
  for (auto& kv : rank) kv.second = r++;
  std::vector<Box> shifted;
  std::vector<float> s;
  shifted.reserve(dets.size());
  for (const auto& d : dets) {
    const float off = static_cast<float>(rank[d.cls]) * span;
    shifted.push_back({d.box.x1 + off, d.box.y1 + off, d.box.x2 + off, d.box.y2 + off});
    s.push_back(d.score);
  }
  return nmsGreedy(shifted, s, iouThr, IouType::IoU);
}

std::vector<SoftNmsResult> softNms(const std::vector<Box>& boxes, const std::vector<float>& scores, float sigma,
                                   float scoreThr, IouType type) {
  checkSizes(boxes.size(), scores.size());
  if (!std::isfinite(sigma) || sigma <= 0.f) throw std::invalid_argument("soft-NMS sigma must be finite and > 0");
  if (!std::isfinite(scoreThr)) throw std::invalid_argument("soft-NMS score threshold must be finite");
  std::vector<float> cur = scores;
  std::vector<int> pool(boxes.size());
  std::iota(pool.begin(), pool.end(), 0);
  std::vector<SoftNmsResult> result;
  while (!pool.empty()) {
    // highest current score; ties -> smallest index (pool stays in ascending index order)
    size_t best = 0;
    for (size_t k = 1; k < pool.size(); ++k)
      if (cur[pool[k]] > cur[pool[best]]) best = k;
    const int m = pool[best];
    if (cur[m] < scoreThr) break;  // even the highest remaining score must meet the output threshold
    pool.erase(pool.begin() + best);
    result.push_back({m, cur[m]});
    std::vector<int> next;
    next.reserve(pool.size());
    for (int d : pool) {
      const double o = overlap(type, boxes[m], boxes[d]);
      cur[d] = static_cast<float>(cur[d] * std::exp(-(o * o) / sigma));
      if (cur[d] >= scoreThr) next.push_back(d);
    }
    pool.swap(next);
  }
  return result;
}

std::vector<SoftNmsResult> softNmsClassAware(const std::vector<Detection>& dets, float sigma, float scoreThr,
                                             IouType type) {
  std::map<int, std::vector<int>> groups;
  for (size_t i = 0; i < dets.size(); ++i) groups[dets[i].cls].push_back(static_cast<int>(i));
  std::vector<SoftNmsResult> out;
  for (const auto& [cls, members] : groups) {
    (void)cls;
    std::vector<Box> b;
    std::vector<float> s;
    for (int m : members) {
      b.push_back(dets[m].box);
      s.push_back(dets[m].score);
    }
    for (const auto& r : softNms(b, s, sigma, scoreThr, type)) out.push_back({members[r.index], r.score});
  }
  std::stable_sort(out.begin(), out.end(), [](const SoftNmsResult& a, const SoftNmsResult& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.index < b.index;
  });
  return out;
}

}  // namespace mot
