#include "mot/config.h"

#include <filesystem>
#include <set>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace fs = std::filesystem;

namespace mot {

std::string resolvePath(const std::string& root, const std::string& p) {
  if (p.empty()) return p;
  fs::path path(p);
  if (path.is_absolute()) return path.string();
  return (fs::path(root) / path).lexically_normal().string();
}

namespace {

void allowKeys(const YAML::Node& n, const std::string& where, std::set<std::string> allowed) {
  if (!n.IsMap()) throw std::runtime_error("config: '" + where + "' must be a mapping");
  for (const auto& kv : n) {
    const std::string k = kv.first.as<std::string>();
    if (!allowed.count(k)) throw std::runtime_error("config: unknown key '" + where + (where.empty() ? "" : ".") + k + "'");
  }
}

template <class T>
T get(const YAML::Node& n, const char* key, T def) {
  if (!n[key]) return def;
  try {
    return n[key].as<T>();
  } catch (const YAML::Exception& e) {
    throw std::runtime_error(std::string("config: bad value for '") + key + "': " + e.what());
  }
}

template <class T>
T require(const YAML::Node& n, const char* key) {
  if (!n[key]) throw std::runtime_error(std::string("config: missing required key '") + key + "'");
  return get<T>(n, key, T());
}

}  // namespace

Config loadConfig(const std::string& yamlPath, const std::string& root, const std::vector<std::string>& overrides,
                  std::string* effectiveYaml) {
  YAML::Node y;
  try {
    y = YAML::LoadFile(yamlPath);
    for (const auto& o : overrides) {
      const auto eq = o.find('=');
      if (eq == std::string::npos || eq == 0) throw std::runtime_error("override must look like a.b.c=value, got '" + o + "'");
      std::vector<std::string> path;
      std::string cur;
      for (char ch : o.substr(0, eq)) {
        if (ch == '.') { path.push_back(cur); cur.clear(); } else cur += ch;
      }
      path.push_back(cur);
      YAML::Node node = y;
      for (size_t i = 0; i + 1 < path.size(); ++i) {
        if (!node[path[i]]) node[path[i]] = YAML::Node(YAML::NodeType::Map);
        node.reset(node[path[i]]);
      }
      node[path.back()] = YAML::Load(o.substr(eq + 1));
    }
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("cannot parse config " + yamlPath + ": " + e.what());
  }
  if (effectiveYaml) {
    YAML::Emitter em;
    em << y;
    *effectiveYaml = em.c_str();
  }
  allowKeys(y, "", {"run_id", "output_dir", "overwrite", "data", "detector", "tracker", "output", "video"});
  Config c;
  c.runId = require<std::string>(y, "run_id");
  c.outputDir = resolvePath(root, require<std::string>(y, "output_dir"));
  c.overwrite = get<bool>(y, "overwrite", false);

  const YAML::Node d = y["data"];
  if (!d) throw std::runtime_error("config: missing section 'data'");
  allowKeys(d, "data", {"image_root", "label_root", "seqmap", "sequences", "max_frames"});
  c.imageRoot = resolvePath(root, get<std::string>(d, "image_root", "data/kitti_tracking/training/image_02"));
  c.labelRoot = resolvePath(root, get<std::string>(d, "label_root", "data/trackeval/gt/kitti/kitti_2d_box_train/label_02"));
  c.seqmap = resolvePath(root, require<std::string>(d, "seqmap"));
  if (d["sequences"]) c.sequences = d["sequences"].as<std::vector<std::string>>();
  c.maxFrames = get<int>(d, "max_frames", 0);
  if (c.maxFrames < 0) throw std::runtime_error("config: data.max_frames must be >= 0");

  const YAML::Node det = y["detector"];
  if (!det) throw std::runtime_error("config: missing section 'detector'");
  allowKeys(det, "detector",
            {"source", "engine", "cache_dir", "score_thr", "nms_thr", "nms_iou_type", "nms_method", "soft_sigma",
             "soft_score_thr", "label_policy", "max_det", "warmup"});
  const std::string src = require<std::string>(det, "source");
  if (src == "trt") c.source = DetSource::Trt;
  else if (src == "gt") c.source = DetSource::Gt;
  else if (src == "cache") c.source = DetSource::Cache;
  else if (src == "cand_cache") c.source = DetSource::CandCache;
  else throw std::runtime_error("config: detector.source must be trt|gt|cache|cand_cache");
  if (c.source == DetSource::Trt) c.engine = resolvePath(root, require<std::string>(det, "engine"));
  if (c.source == DetSource::Cache || c.source == DetSource::CandCache) c.cacheDir = resolvePath(root, require<std::string>(det, "cache_dir"));
  c.post.scoreThr = get<float>(det, "score_thr", 0.3f);
  c.post.nmsThr = get<float>(det, "nms_thr", 0.45f);
  c.post.nmsIouType = parseIouType(get<std::string>(det, "nms_iou_type", "iou"));
  c.post.nmsMethod = parseNmsMethod(get<std::string>(det, "nms_method", "greedy"));
  c.post.softSigma = get<float>(det, "soft_sigma", 0.5f);
  c.post.softScoreThr = get<float>(det, "soft_score_thr", 0.1f);
  c.post.labelPolicy = parseLabelPolicy(get<std::string>(det, "label_policy", "all80"));
  c.post.maxDet = get<int>(det, "max_det", 300);
  c.warmup = get<int>(det, "warmup", 3);
  if (!(c.post.scoreThr >= 0.f && c.post.scoreThr <= 1.f)) throw std::runtime_error("config: detector.score_thr must be in [0,1]");
  if (!(c.post.nmsThr >= -1.f && c.post.nmsThr <= 1.f)) throw std::runtime_error("config: detector.nms_thr must be in [-1,1]");
  if (c.post.nmsMethod == NmsMethod::Soft && !(c.post.softSigma > 0.f)) throw std::runtime_error("config: detector.soft_sigma must be > 0");
  if (c.warmup < 0) throw std::runtime_error("config: detector.warmup must be >= 0");

  const YAML::Node t = y["tracker"];
  c.trackerEnabled = false;
  if (t) {
    allowKeys(t, "tracker",
              {"enabled", "min_hits", "max_age", "match_iou_threshold", "det_score_thr", "filter", "process_noise_scale",
               "measurement_noise_scale", "p_vel_scale", "q_vel_scale", "r_sr_scale", "ekf_noise", "ekf_pixel_sigma",
               "second_stage"});
    c.trackerEnabled = get<bool>(t, "enabled", true);
    TrackerParams& p = c.tracker;
    p.minHits = get<int>(t, "min_hits", 3);
    p.maxAge = get<int>(t, "max_age", 15);
    p.matchIouThreshold = get<float>(t, "match_iou_threshold", 0.3f);
    p.detScoreThr = get<float>(t, "det_score_thr", 0.f);
    const std::string filter = get<std::string>(t, "filter", "kf");
    if (filter == "kf") p.useEkf = false;
    else if (filter == "ekf") p.useEkf = true;
    else throw std::runtime_error("config: tracker.filter must be kf|ekf");
    p.kf.processNoiseScale = get<double>(t, "process_noise_scale", 1.0);
    p.kf.measurementNoiseScale = get<double>(t, "measurement_noise_scale", 1.0);
    p.kf.pVelScale = get<double>(t, "p_vel_scale", 1000.0);
    p.kf.qVelScale = get<double>(t, "q_vel_scale", 0.01);
    p.kf.rSrScale = get<double>(t, "r_sr_scale", 10.0);
    const std::string en = get<std::string>(t, "ekf_noise", "from_kf");
    if (en == "from_kf") p.ekf.noise = EkfNoise::FromKf;
    else if (en == "pixel") p.ekf.noise = EkfNoise::Pixel;
    else throw std::runtime_error("config: tracker.ekf_noise must be from_kf|pixel");
    p.ekf.pixelSigma = get<double>(t, "ekf_pixel_sigma", 2.0);
    if (t["second_stage"]) {
      const YAML::Node s = t["second_stage"];
      allowKeys(s, "tracker.second_stage", {"enabled", "high_thr", "low_thr", "iou_thr", "new_track_thr"});
      p.secondStage = get<bool>(s, "enabled", true);
      p.highThr = get<float>(s, "high_thr", 0.5f);
      p.lowThr = get<float>(s, "low_thr", 0.1f);
      p.secondIouThr = get<float>(s, "iou_thr", 0.5f);
      p.newTrackThr = get<float>(s, "new_track_thr", -1.f);
    }
    if (c.trackerEnabled) {
      p.validate();
      // The second round needs the low-score boxes: a detector threshold above low_thr would drop them early.
      if (p.secondStage && c.source != DetSource::Gt && c.post.scoreThr > p.lowThr)
        throw std::runtime_error("config: detector.score_thr (" + std::to_string(c.post.scoreThr) +
                                 ") must be <= tracker.second_stage.low_thr (" + std::to_string(p.lowThr) +
                                 ") or the low-score boxes are discarded before the second association");
    }
  }

  const YAML::Node o = y["output"];
  if (o) {
    allowKeys(o, "output", {"save_detections", "save_det_cache", "save_candidates", "save_timing"});
    c.saveDetections = get<bool>(o, "save_detections", true);
    c.saveCache = get<bool>(o, "save_det_cache", false);
    c.saveCandidates = get<bool>(o, "save_candidates", false);
    c.saveTiming = get<bool>(o, "save_timing", true);
  }
  const YAML::Node v = y["video"];
  if (v) {
    allowKeys(v, "video", {"enabled", "mode", "sequences", "dir", "name", "fps"});
    c.videoEnabled = get<bool>(v, "enabled", false);
    c.videoMode = get<std::string>(v, "mode", "tracks");
    if (c.videoMode != "detections" && c.videoMode != "tracks") throw std::runtime_error("config: video.mode must be detections|tracks");
    if (c.videoMode == "tracks" && c.videoEnabled && !c.trackerEnabled) throw std::runtime_error("config: video.mode=tracks needs the tracker enabled");
    if (v["sequences"]) c.videoSequences = v["sequences"].as<std::vector<std::string>>();
    c.videoDir = resolvePath(root, get<std::string>(v, "dir", ""));
    c.videoName = get<std::string>(v, "name", "");
    c.videoFps = get<double>(v, "fps", 10.0);
    if (!(c.videoFps > 0)) throw std::runtime_error("config: video.fps must be > 0");
  }
  return c;
}

}  // namespace mot
