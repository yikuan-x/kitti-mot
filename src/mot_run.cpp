// ./build/mot_run --config <yaml> [--root <dir>] [--dry-run]
// detector (TensorRT | GT labels | detection cache) -> optional SORT tracker -> KITTI result files.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "mot/config.h"
#include "mot/kitti_io.h"
#include "mot/postprocess.h"
#include "mot/preprocess.h"
#include "mot/sort_tracker.h"
#include "mot/stats.h"
#ifdef MOT_WITH_TRT
#include <NvInferVersion.h>
#include <cuda_runtime_api.h>
#include "mot/trt_engine.h"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace mot;

namespace {

double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct StageTimes {
  std::vector<double> load, pre, h2d, infer, d2h, post, track, write, total;
};

cv::Scalar colorForId(int id) {
  // golden-ratio hue walk: stable per id, well separated for neighbouring ids
  const double h = std::fmod(id * 0.61803398875, 1.0) * 179.0;
  cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(h, 220, 255)), bgr;
  cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
  const auto v = bgr.at<cv::Vec3b>(0, 0);
  return cv::Scalar(v[0], v[1], v[2]);
}

void drawBox(cv::Mat& img, const Box& b, const cv::Scalar& color, const std::string& label) {
  cv::rectangle(img, cv::Point(static_cast<int>(std::lround(b.x1)), static_cast<int>(std::lround(b.y1))),
                cv::Point(static_cast<int>(std::lround(b.x2)), static_cast<int>(std::lround(b.y2))), color, 2);
  int base = 0;
  const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
  const int x = static_cast<int>(std::lround(b.x1)), y = std::max(static_cast<int>(std::lround(b.y1)), ts.height + 2);
  cv::rectangle(img, cv::Point(x, y - ts.height - 3), cv::Point(x + ts.width + 2, y + 1), color, cv::FILLED);
  cv::putText(img, label, cv::Point(x + 1, y - 2), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
}

std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

std::string summaryJson(const std::string& name, const std::vector<double>& v) {
  const Summary s = summarize(v);
  std::ostringstream o;
  o << "\"" << name << "\": {\"n\": " << s.n << ", \"mean_ms\": " << s.mean << ", \"p50_ms\": " << s.p50
    << ", \"p95_ms\": " << s.p95 << ", \"max_ms\": " << s.max << "}";
  return o.str();
}

int frameNumber(const std::string& file) { return std::stoi(fs::path(file).stem().string()); }

}  // namespace

int main(int argc, char** argv) {
  std::string configPath, root = fs::current_path().string();
  std::vector<std::string> overrides;
  bool dryRun = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--config" && i + 1 < argc) configPath = argv[++i];
    else if (a == "--root" && i + 1 < argc) root = argv[++i];
    else if (a == "--set" && i + 1 < argc) overrides.push_back(argv[++i]);
    else if (a == "--dry-run") dryRun = true;
    else {
      std::cerr << "usage: mot_run --config <yaml> [--root <dir>] [--set a.b=value ...] [--dry-run]\n";
      return 2;
    }
  }
  if (configPath.empty()) {
    std::cerr << "usage: mot_run --config <yaml> [--root <dir>] [--set a.b=value ...] [--dry-run]\n";
    return 2;
  }
  try {
    std::string effectiveYaml;
    Config cfg = loadConfig(resolvePath(root, configPath), root, overrides, &effectiveYaml);

    // ---- sequences
    std::vector<SeqInfo> all = readSeqmap(cfg.seqmap);
    std::vector<SeqInfo> seqs;
    if (cfg.sequences.empty()) seqs = all;
    else
      for (const auto& name : cfg.sequences) {
        auto it = std::find_if(all.begin(), all.end(), [&](const SeqInfo& s) { return s.name == name; });
        if (it == all.end()) throw std::runtime_error("sequence " + name + " is not in the seqmap " + cfg.seqmap);
        seqs.push_back(*it);
      }
    std::map<std::string, std::vector<std::string>> frames;
    for (const auto& s : seqs) {
      frames[s.name] = listFrames(cfg.imageRoot + "/" + s.name);
      if (static_cast<int>(frames[s.name].size()) != s.length)
        throw std::runtime_error("sequence " + s.name + ": seqmap says " + std::to_string(s.length) + " frames but the image directory has " +
                                 std::to_string(frames[s.name].size()));
      if (cfg.source == DetSource::Gt && !fs::is_regular_file(cfg.labelRoot + "/" + s.name + ".txt"))
        throw std::runtime_error("missing label file for " + s.name);
      if ((cfg.source == DetSource::Cache || cfg.source == DetSource::CandCache) && !fs::is_regular_file(cfg.cacheDir + "/" + s.name + ".txt"))
        throw std::runtime_error("missing detection cache for " + s.name);
    }
    for (const auto& n : cfg.videoSequences)
      if (!std::any_of(seqs.begin(), seqs.end(), [&](const SeqInfo& s) { return s.name == n; }))
        throw std::runtime_error("video.sequences contains " + n + " which is not being processed");
    if (cfg.videoEnabled && cfg.videoSequences.empty())
      for (const auto& s : seqs) cfg.videoSequences.push_back(s.name);

    if (fs::exists(cfg.outputDir) && !fs::is_empty(cfg.outputDir) && !cfg.overwrite)
      throw std::runtime_error("output_dir " + cfg.outputDir + " is not empty (set overwrite: true or choose a new run id)");

#ifdef MOT_WITH_TRT
    std::unique_ptr<TrtEngine> engine;
    if (cfg.source == DetSource::Trt) {
      engine = std::make_unique<TrtEngine>(cfg.engine);
      if (engine->numAnchors() != expectedAnchors(engine->inputH(), engine->inputW()) || engine->numCols() != 5 + cfg.post.numClasses)
        throw std::runtime_error("engine output shape does not match a YOLOX head for its input size");
    }
#else
    if (cfg.source == DetSource::Trt) throw std::runtime_error("this build has no TensorRT support (MOT_WITH_TRT=OFF)");
#endif
    if (dryRun) {
      std::cout << "dry-run OK: " << seqs.size() << " sequences\n";
      return 0;
    }

    fs::create_directories(cfg.outputDir);
    std::ofstream(cfg.outputDir + "/config.yaml") << "# effective configuration (" << configPath << " + " << overrides.size()
                                                  << " override(s))\n" << effectiveYaml << "\n";
    if (cfg.saveDetections) fs::create_directories(cfg.outputDir + "/detections");
    if (cfg.saveCache) fs::create_directories(cfg.outputDir + "/det_cache");
    if (cfg.saveCandidates) fs::create_directories(cfg.outputDir + "/cand_cache");
    const std::string videoDir = cfg.videoDir.empty() ? cfg.outputDir + "/video" : cfg.videoDir;
    if (cfg.videoEnabled) fs::create_directories(videoDir);

    std::unique_ptr<MultiClassTracker> tracker;
    if (cfg.trackerEnabled) tracker = std::make_unique<MultiClassTracker>(cfg.tracker, cfg.classes);

    StageTimes T;
    size_t totalFrames = 0, totalDets = 0, totalTrackRows = 0;
    int invalidSkipped = 0;
    std::vector<float> inputBuf, outputBuf;
    const auto runStart = Clock::now();
    double warmupSeconds = 0.0;
    std::vector<std::string> seqSummaries;
    bool partial = false;

    for (const auto& seq : seqs) {
      if (tracker) tracker->reset();  // ids restart at 1 in every sequence
      const auto& files = frames[seq.name];
      const int nFrames = cfg.maxFrames > 0 ? std::min<int>(cfg.maxFrames, static_cast<int>(files.size())) : static_cast<int>(files.size());
      partial = partial || nFrames < static_cast<int>(files.size());
      std::map<int, std::vector<Detection>> gt, outDets, outCands;
      DetCache cache;
      if (cfg.source == DetSource::Gt) gt = readGtDetections(cfg.labelRoot + "/" + seq.name + ".txt");
      if (cfg.source == DetSource::Cache || cfg.source == DetSource::CandCache) {
        cache = readDetCache(cfg.cacheDir + "/" + seq.name + ".txt");
        if (cache.scoreThr > cfg.post.scoreThr + 1e-9f)
          throw std::runtime_error("detection cache for " + seq.name + " was written with score_thr " + std::to_string(cache.scoreThr) +
                                   " which is above the requested detector.score_thr " + std::to_string(cfg.post.scoreThr));
      }
      std::unique_ptr<KittiWriter> writer;
      if (tracker) writer = std::make_unique<KittiWriter>(cfg.outputDir + "/" + seq.name + ".txt", seq.length);

      const bool wantVideo = cfg.videoEnabled && std::find(cfg.videoSequences.begin(), cfg.videoSequences.end(), seq.name) != cfg.videoSequences.end();
      cv::VideoWriter video;
      std::string videoPath;

#ifdef MOT_WITH_TRT
      if (engine && cfg.warmup > 0) {  // warm-up inferences are not timed or recorded
        const auto warmupStart = Clock::now();
        cv::Mat img = cv::imread(cfg.imageRoot + "/" + seq.name + "/" + files[0], cv::IMREAD_COLOR);
        if (img.empty()) throw std::runtime_error("cannot read first frame of " + seq.name);
        LetterboxInfo lb = letterbox(img, engine->inputH(), engine->inputW(), inputBuf);
        (void)lb;
        for (int i = 0; i < cfg.warmup; ++i) engine->infer(inputBuf.data(), outputBuf);
        warmupSeconds += msSince(warmupStart) / 1000.0;
      }
#endif

      for (int fi = 0; fi < nFrames; ++fi) {
        const int frame = frameNumber(files[fi]);
        const auto tFrame = Clock::now();
        double load = 0, pre = 0, h2d = 0, infer = 0, d2h = 0, post = 0, track = 0, write = 0;
        cv::Mat img;
        const bool needImage = cfg.source == DetSource::Trt || wantVideo;
        if (needImage) {
          auto t0 = Clock::now();
          img = cv::imread(cfg.imageRoot + "/" + seq.name + "/" + files[fi], cv::IMREAD_COLOR);
          load = msSince(t0);
          if (img.empty()) throw std::runtime_error("cannot decode image " + files[fi] + " in " + seq.name);
        }
        std::vector<Detection> dets;
        if (cfg.source == DetSource::Trt) {
#ifdef MOT_WITH_TRT
          auto t0 = Clock::now();
          const LetterboxInfo lb = letterbox(img, engine->inputH(), engine->inputW(), inputBuf);
          pre = msSince(t0);
          const InferTiming it = engine->infer(inputBuf.data(), outputBuf);
          h2d = it.h2d;
          infer = it.enqueue;
          d2h = it.d2h;
          t0 = Clock::now();
          std::vector<Detection> cands = restoreCandidates(outputBuf.data(), engine->numAnchors(), engine->numCols(), lb, cfg.post);
          dets = applyNms(cands, cfg.post);
          post = msSince(t0);
          if (cfg.saveCandidates) outCands[frame] = std::move(cands);
#endif
        } else if (cfg.source == DetSource::Gt) {
          auto it = gt.find(frame);
          if (it != gt.end()) dets = it->second;
        } else {
          auto it = cache.frames.find(frame);
          std::vector<Detection> loaded;
          if (it != cache.frames.end())
            for (const auto& d : it->second)
              if (d.score >= cfg.post.scoreThr) loaded.push_back(d);
          if (cfg.source == DetSource::CandCache) {  // pre-NMS candidates: run the configured NMS now
            auto t0 = Clock::now();
            dets = applyNms(loaded, cfg.post);
            post = msSince(t0);
          } else {
            dets = std::move(loaded);
          }
        }
        totalDets += dets.size();

        std::vector<TrackOutput> tracks;
        if (tracker) {
          auto t0 = Clock::now();
          tracks = tracker->update(dets);
          track = msSince(t0);
        }
        {
          auto t0 = Clock::now();
          if (cfg.saveDetections || cfg.saveCache) outDets[frame] = dets;
          if (writer)
            for (const auto& t : tracks) writer->add(frame, t);
          totalTrackRows += tracks.size();
          if (wantVideo) {
            if (!video.isOpened()) {
              std::string base = cfg.videoName.empty() ? seq.name : cfg.videoName;
              if (cfg.videoName.empty() && cfg.videoMode == "tracks") base += "_track";
              videoPath = videoDir + "/" + base + ".mp4";
              if (!video.open(videoPath, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), cfg.videoFps, img.size()))
                throw std::runtime_error("cannot open video writer for " + videoPath);
            }
            cv::Mat vis = img.clone();
            if (cfg.videoMode == "detections") {
              for (const auto& d : dets) {
                char buf[64];
                std::snprintf(buf, sizeof buf, "%s %.2f", kittiTypeName(d.cls), d.score);
                drawBox(vis, d.box, d.cls == kModelCar ? cv::Scalar(255, 160, 40) : cv::Scalar(60, 200, 60), buf);
              }
            } else {
              for (const auto& t : tracks) {
                char buf[64];
                std::snprintf(buf, sizeof buf, "%s #%d", kittiTypeName(t.cls), t.id);
                drawBox(vis, t.box, colorForId(t.id), buf);
              }
            }
            char hdr[64];
            std::snprintf(hdr, sizeof hdr, "seq %s frame %d", seq.name.c_str(), frame);
            cv::putText(vis, hdr, cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
            video.write(vis);
          }
          write = msSince(t0);
        }
        const double total = msSince(tFrame);
        T.load.push_back(load); T.pre.push_back(pre); T.h2d.push_back(h2d); T.infer.push_back(infer);
        T.d2h.push_back(d2h); T.post.push_back(post); T.track.push_back(track); T.write.push_back(write); T.total.push_back(total);
        ++totalFrames;
      }
      if (writer) writer->close();
      if (video.isOpened()) video.release();
      if (cfg.saveDetections) writeDetCache(cfg.outputDir + "/detections/" + seq.name + ".txt", cfg.post.scoreThr, outDets);
      if (cfg.saveCache) writeDetCache(cfg.outputDir + "/det_cache/" + seq.name + ".txt", cfg.post.scoreThr, outDets);
      if (cfg.saveCandidates) writeDetCache(cfg.outputDir + "/cand_cache/" + seq.name + ".txt", cfg.post.scoreThr, outCands);
      if (tracker) invalidSkipped += tracker->skippedInvalid();
      std::cout << "seq " << seq.name << ": " << nFrames << " frames" << (videoPath.empty() ? "" : ", video " + videoPath) << "\n";
      seqSummaries.push_back(seq.name);
    }
    const double wallIncludingWarmupSec = msSince(runStart) / 1000.0;
    const double wallSec = wallIncludingWarmupSec - warmupSeconds;

    // ---- timing + metadata
    std::ostringstream js;
    js << "{\n  \"run_id\": " << jsonStr(cfg.runId) << ",\n  \"frames\": " << totalFrames << ",\n  \"partial_sequences\": "
       << (partial ? "true" : "false") << ",\n  \"wall_seconds\": " << wallSec
       << ",\n  \"warmup_seconds\": " << warmupSeconds
       << ",\n  \"wall_seconds_including_warmup\": " << wallIncludingWarmupSec << ",\n  \"end_to_end_fps\": "
       << (wallSec > 0 ? static_cast<double>(totalFrames) / wallSec : 0.0) << ",\n  \"fps_from_p50_total\": "
       << (summarize(T.total).p50 > 0 ? 1000.0 / summarize(T.total).p50 : 0.0) << ",\n  \"fps_from_p95_total\": "
       << (summarize(T.total).p95 > 0 ? 1000.0 / summarize(T.total).p95 : 0.0)
       << ",\n  \"video_enabled\": " << (cfg.videoEnabled ? "true" : "false") << ",\n  \"stages\": {\n    "
       << summaryJson("image_load", T.load) << ",\n    " << summaryJson("preprocess", T.pre) << ",\n    "
       << summaryJson("h2d_gpu_event", T.h2d) << ",\n    " << summaryJson("enqueue_gpu_event", T.infer) << ",\n    "
       << summaryJson("d2h_gpu_event", T.d2h) << ",\n    " << summaryJson("postprocess", T.post) << ",\n    "
       << summaryJson("tracking", T.track) << ",\n    " << summaryJson("write_and_visualize", T.write) << ",\n    "
       << summaryJson("frame_total", T.total) << "\n  },\n"
       << "  \"notes\": \"end_to_end_fps = frames / wall seconds of the frame loop (includes image load, all stages and video writing if enabled; excludes engine load and warm-up). "
          "fps_from_p50/p95 are 1000/percentile of per-frame totals and are not the same statistic. GPU stages are CUDA-event times; the rest use a monotonic clock.\",\n"
       << "  \"detections\": " << totalDets << ",\n  \"track_rows\": " << totalTrackRows << ",\n  \"invalid_detections_skipped_by_tracker\": " << invalidSkipped;
#ifdef MOT_WITH_TRT
    if (engine) {
      cudaDeviceProp prop;
      cudaGetDeviceProperties(&prop, 0);
      js << ",\n  \"gpu\": " << jsonStr(prop.name) << ",\n  \"tensorrt\": \"" << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "."
         << NV_TENSORRT_PATCH << "\",\n  \"engine\": " << jsonStr(cfg.engine) << ",\n  \"input_size\": [" << engine->inputH() << ", " << engine->inputW() << "]";
    }
#endif
    js << "\n}\n";
    if (cfg.saveTiming) {
      std::ofstream(cfg.outputDir + "/timing_summary.json") << js.str();
      std::ofstream csv(cfg.outputDir + "/timing_frames.csv");
      csv << "load_ms,preprocess_ms,h2d_ms,infer_ms,d2h_ms,postprocess_ms,tracking_ms,write_ms,total_ms\n";
      for (size_t i = 0; i < T.total.size(); ++i)
        csv << T.load[i] << "," << T.pre[i] << "," << T.h2d[i] << "," << T.infer[i] << "," << T.d2h[i] << "," << T.post[i] << ","
            << T.track[i] << "," << T.write[i] << "," << T.total[i] << "\n";
    }
    {  // run manifest: everything tools/check_consistency.py and the report scripts need to know about this run
      std::ostringstream m;
      m << "{\n  \"run_id\": " << jsonStr(cfg.runId) << ",\n  \"source\": \""
        << (cfg.source == DetSource::Trt ? "trt" : cfg.source == DetSource::Gt ? "gt" : cfg.source == DetSource::Cache ? "cache" : "cand_cache") << "\",\n  \"engine\": " << jsonStr(cfg.engine)
        << ",\n  \"image_root\": " << jsonStr(cfg.imageRoot) << ",\n  \"seqmap\": " << jsonStr(cfg.seqmap) << ",\n  \"sequences\": [";
      for (size_t i = 0; i < seqSummaries.size(); ++i) m << (i ? ", " : "") << "\"" << seqSummaries[i] << "\"";
      m << "],\n  \"max_frames\": " << cfg.maxFrames << ",\n  \"frames\": " << totalFrames << ",\n  \"score_thr\": " << cfg.post.scoreThr
        << ",\n  \"nms_thr\": " << cfg.post.nmsThr << ",\n  \"nms_iou_type\": \"" << toString(cfg.post.nmsIouType) << "\",\n  \"nms_method\": \""
        << (cfg.post.nmsMethod == NmsMethod::Greedy ? "greedy" : "soft") << "\",\n  \"soft_sigma\": " << cfg.post.softSigma
        << ",\n  \"soft_score_thr\": " << cfg.post.softScoreThr << ",\n  \"label_policy\": \""
        << (cfg.post.labelPolicy == LabelPolicy::All80 ? "all80" : "target_only") << "\",\n  \"max_det\": " << cfg.post.maxDet
        << ",\n  \"tracker_enabled\": " << (cfg.trackerEnabled ? "true" : "false") << "\n}\n";
      std::ofstream(cfg.outputDir + "/run_manifest.json") << m.str();
    }
    std::cout << "done: " << totalFrames << " frames in " << wallSec << " s -> " << cfg.outputDir << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "mot_run error: " << e.what() << "\n";
    return 1;
  }
}
