// TensorRT 10 engine wrapper: RAII for runtime/engine/context/stream/buffers, name-based tensor binding
// (setTensorAddress + enqueueV3), tensor names/shapes/dtypes read from the engine (nothing hard-coded
// except the YOLOX contract that is VERIFIED against the engine: one float32 input [1,3,H,W] and one
// float32 output [1,N,C]).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mot {

struct TensorInfo {
  std::string name;
  std::vector<int64_t> shape;
  std::string dtype;  // "float32", "float16", ...
  int64_t volume = 0;
  bool isInput = false;
};

struct InferTiming {  // milliseconds measured with CUDA events on the engine's stream
  float h2d = 0, enqueue = 0, d2h = 0, total = 0;
};

class TrtEngine {
 public:
  explicit TrtEngine(const std::string& enginePath);  // throws std::runtime_error with a clear message
  ~TrtEngine();
  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  const TensorInfo& input() const { return in_; }
  const TensorInfo& output() const { return out_; }
  int inputH() const { return static_cast<int>(in_.shape[2]); }
  int inputW() const { return static_cast<int>(in_.shape[3]); }
  int numAnchors() const { return static_cast<int>(out_.shape[1]); }
  int numCols() const { return static_cast<int>(out_.shape[2]); }
  const std::vector<TensorInfo>& tensors() const { return all_; }

  // H2D -> enqueueV3 -> D2H on one stream, synchronised before returning.
  // `input` must hold input().volume floats; the result is copied into `output` (resized).
  InferTiming infer(const float* input, std::vector<float>& output);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  TensorInfo in_, out_;
  std::vector<TensorInfo> all_;
};

}  // namespace mot
