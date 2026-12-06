#include "mot/kitti_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace mot {

std::vector<SeqInfo> readSeqmap(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open seqmap: " + path);
  std::vector<SeqInfo> out;
  std::string line;
  int ln = 0;
  while (std::getline(f, line)) {
    ++ln;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::istringstream ss(line);
    SeqInfo s;
    std::string empty;
    int start = 0, end = 0;
    if (!(ss >> s.name >> empty >> start >> end) || end <= start)
      throw std::runtime_error("malformed seqmap line " + std::to_string(ln) + " in " + path);
    s.start = start;
    s.length = end - start;
    out.push_back(s);
  }
  if (out.empty()) throw std::runtime_error("seqmap has no sequences: " + path);
  return out;
}

std::vector<std::string> listFrames(const std::string& dir) {
  if (!fs::is_directory(dir)) throw std::runtime_error("image directory not found: " + dir);
  std::vector<std::string> names;
  for (const auto& e : fs::directory_iterator(dir))
    if (e.is_regular_file() && e.path().extension() == ".png") names.push_back(e.path().filename().string());
  if (names.empty()) throw std::runtime_error("no PNG frames in " + dir);
  std::sort(names.begin(), names.end());
  return names;
}

std::map<int, std::vector<Detection>> readGtDetections(const std::string& labelFile) {
  std::ifstream f(labelFile);
  if (!f) throw std::runtime_error("cannot open label file: " + labelFile);
  std::map<int, std::vector<Detection>> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    int frame, tid;
    std::string type;
    double trunc, occ, alpha, x1, y1, x2, y2;
    if (!(ss >> frame >> tid >> type >> trunc >> occ >> alpha >> x1 >> y1 >> x2 >> y2))
      throw std::runtime_error("malformed label line in " + labelFile + ": " + line);
    int cls;
    if (type == "Car") cls = kModelCar;
    else if (type == "Pedestrian") cls = kModelPedestrian;
    else continue;
    Box b{static_cast<float>(x1), static_cast<float>(y1), static_cast<float>(x2), static_cast<float>(y2)};
    if (!b.finite() || !(b.x2 > b.x1 && b.y2 > b.y1)) continue;
    out[frame].push_back({b, 1.0f, cls});
  }
  return out;
}

void writeDetCache(const std::string& path, float scoreThr, const std::map<int, std::vector<Detection>>& frames) {
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot write " + path);
  f << "# mot-det-cache v1 score_thr=" << scoreThr << "\n";
  char buf[256];
  for (const auto& [frame, dets] : frames)
    for (const auto& d : dets) {
      std::snprintf(buf, sizeof buf, "%d %d %.7g %.4f %.4f %.4f %.4f\n", frame, d.cls, d.score, d.box.x1, d.box.y1,
                    d.box.x2, d.box.y2);
      f << buf;
    }
}

DetCache readDetCache(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open detection cache: " + path);
  DetCache c;
  std::string line;
  bool header = false;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') {
      const auto pos = line.find("score_thr=");
      if (line.find("mot-det-cache v1") != std::string::npos && pos != std::string::npos) {
        c.scoreThr = std::stof(line.substr(pos + 10));
        header = true;
      }
      continue;
    }
    std::istringstream ss(line);
    int frame;
    Detection d;
    if (!(ss >> frame >> d.cls >> d.score >> d.box.x1 >> d.box.y1 >> d.box.x2 >> d.box.y2))
      throw std::runtime_error("malformed detection line in " + path + ": " + line);
    c.frames[frame].push_back(d);
  }
  if (!header) throw std::runtime_error("detection cache without v1 header: " + path);
  return c;
}

// ------------------------------------------------------------------ writer
std::string KittiWriter::format(int frame, const TrackOutput& t) {
  const char* type = kittiTypeName(t.cls);
  if (!type) throw std::runtime_error("KITTI writer: unsupported class index " + std::to_string(t.cls));
  if (!t.box.finite() || !std::isfinite(t.score)) throw std::runtime_error("KITTI writer: non-finite box or score");
  if (!(t.box.x2 > t.box.x1 && t.box.y2 > t.box.y1)) throw std::runtime_error("KITTI writer: degenerate box");
  char buf[256];
  std::snprintf(buf, sizeof buf, "%d %d %s -1 -1 -10 %.4f %.4f %.4f %.4f -1 -1 -1 -1000 -1000 -1000 -10 %.6f", frame, t.id,
                type, t.box.x1, t.box.y1, t.box.x2, t.box.y2, t.score);
  return buf;
}

KittiWriter::KittiWriter(std::string path, int numFrames) : path_(std::move(path)), numFrames_(numFrames) {
  if (numFrames_ <= 0) throw std::runtime_error("KITTI writer: numFrames must be positive");
}

void KittiWriter::add(int frame, const TrackOutput& t) {
  if (frame < 0 || frame >= numFrames_)
    throw std::runtime_error("KITTI writer: frame " + std::to_string(frame) + " outside [0," + std::to_string(numFrames_) + ")");
  if (t.id < 0) throw std::runtime_error("KITTI writer: negative track id");
  std::string line = format(frame, t);  // validates class, finiteness and box before any state changes
  auto& ids = idsPerFrame_[frame];
  if (std::find(ids.begin(), ids.end(), t.id) != ids.end())
    throw std::runtime_error("KITTI writer: duplicate id " + std::to_string(t.id) + " in frame " + std::to_string(frame));
  ids.push_back(t.id);
  lines_.push_back(std::move(line));
  ++rows_;
}

void KittiWriter::close() {
  if (closed_) return;
  std::ofstream f(path_, std::ios::trunc);
  if (!f) throw std::runtime_error("cannot write " + path_);
  for (const auto& l : lines_) f << l << "\n";
  f.flush();
  if (!f) throw std::runtime_error("write failed: " + path_);
  closed_ = true;
}

}  // namespace mot
