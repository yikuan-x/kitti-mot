// GPU tests (CTest names TrtContract / TrtFp16Contract / TrtFp32VsOnnx). Exit code != 0 on any failure.
//   test_trt --engine <plan> --contract-only
//   test_trt --engine <plan> --ref <dir> [--report <json>] [--max-abs 2e-3] [--mean-abs 1e-4]
// <dir> holds input.f32 (1x3xHxW float32, written by tools/ref_pipeline.py dump-tensor) and
// onnx_output.f32 (the ONNX Runtime output for exactly that tensor).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "mot/postprocess.h"
#include "mot/trt_engine.h"

namespace {
std::vector<float> readF32(const std::string& path, size_t expect) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const size_t bytes = static_cast<size_t>(f.tellg());
  if (bytes != expect * sizeof(float))
    throw std::runtime_error(path + ": expected " + std::to_string(expect * 4) + " bytes, got " + std::to_string(bytes));
  std::vector<float> v(expect);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  std::string engine, ref, report;
  bool contractOnly = false;
  double maxAbsTol = 2e-3, meanAbsTol = 1e-4;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--engine" && i + 1 < argc) engine = argv[++i];
    else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
    else if (a == "--report" && i + 1 < argc) report = argv[++i];
    else if (a == "--max-abs" && i + 1 < argc) maxAbsTol = std::stod(argv[++i]);
    else if (a == "--mean-abs" && i + 1 < argc) meanAbsTol = std::stod(argv[++i]);
    else if (a == "--contract-only") contractOnly = true;
    else { std::cerr << "bad argument " << a << "\n"; return 2; }
  }
  if (engine.empty() || (!contractOnly && ref.empty())) { std::cerr << "usage: see header\n"; return 2; }
  try {
    mot::TrtEngine eng(engine);
    // ---- model contract: names, shapes and dtypes come from the engine; they must be a YOLOX head
    const auto& in = eng.input();
    const auto& out = eng.output();
    std::printf("input  %s float32 [", in.name.c_str());
    for (auto d : in.shape) std::printf(" %lld", static_cast<long long>(d));
    std::printf(" ]\noutput %s float32 [", out.name.c_str());
    for (auto d : out.shape) std::printf(" %lld", static_cast<long long>(d));
    std::printf(" ]\n");
    if (in.dtype != "float32" || out.dtype != "float32") { std::cerr << "FAIL: I/O dtype must be float32\n"; return 1; }
    if (eng.numAnchors() != mot::expectedAnchors(eng.inputH(), eng.inputW())) { std::cerr << "FAIL: anchor count\n"; return 1; }
    if (eng.numCols() != 85) { std::cerr << "FAIL: columns != 85\n"; return 1; }
    if (contractOnly) { std::puts("PASS contract"); return 0; }

    const auto x = readF32(ref + "/input.f32", static_cast<size_t>(in.volume));
    const auto expect = readF32(ref + "/onnx_output.f32", static_cast<size_t>(out.volume));
    std::vector<float> got;
    eng.infer(x.data(), got);  // first call
    const auto t = eng.infer(x.data(), got);  // second call: results must be reproducible and buffers reusable
    double maxAbs = 0, sumAbs = 0, maxRel = 0, sumRel = 0;
    size_t relN = 0, worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      if (!std::isfinite(got[i])) { std::cerr << "FAIL: non-finite TensorRT output at " << i << "\n"; return 1; }
      const double d = std::fabs(static_cast<double>(got[i]) - expect[i]);
      sumAbs += d;
      if (d > maxAbs) { maxAbs = d; worst = i; }
      if (std::fabs(expect[i]) > 1e-2) {  // relative error only where the reference is not ~0
        const double rel = d / std::fabs(expect[i]);
        maxRel = std::max(maxRel, rel);
        sumRel += rel;
        ++relN;
      }
    }
    const double meanAbs = sumAbs / static_cast<double>(got.size());
    const double meanRel = relN ? sumRel / static_cast<double>(relN) : 0.0;
    std::printf("elements=%zu max_abs=%.3e mean_abs=%.3e max_rel(|ref|>1e-2)=%.3e mean_rel=%.3e worst_index=%zu (anchor %zu col %zu)\n",
                got.size(), maxAbs, meanAbs, maxRel, meanRel, worst, worst / 85, worst % 85);
    std::printf("gpu ms: h2d=%.3f enqueue=%.3f d2h=%.3f\n", t.h2d, t.enqueue, t.d2h);
    const bool pass = maxAbs <= maxAbsTol && meanAbs <= meanAbsTol;
    if (!report.empty()) {
      std::ofstream r(report);
      r << "{\n  \"engine\": \"" << engine << "\",\n  \"elements\": " << got.size() << ",\n  \"max_abs_error\": " << maxAbs
        << ",\n  \"mean_abs_error\": " << meanAbs << ",\n  \"max_rel_error_where_ref_gt_1e-2\": " << maxRel << ",\n  \"mean_rel_error_where_ref_gt_1e-2\": "
        << meanRel << ",\n  \"rel_elements\": " << relN << ",\n  \"tolerance_max_abs\": " << maxAbsTol << ",\n  \"tolerance_mean_abs\": " << meanAbsTol
        << ",\n  \"pass\": " << (pass ? "true" : "false") << "\n}\n";
    }
    if (!pass) { std::cerr << "FAIL: error above tolerance (max_abs<=" << maxAbsTol << ", mean_abs<=" << meanAbsTol << ")\n"; return 1; }
    std::puts("PASS fp32 vs onnxruntime");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
