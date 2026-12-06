#include "mot/trt_engine.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace mot {
namespace {

void cudaCheck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kWARNING) std::cerr << "[TRT] " << msg << "\n";
  }
};
Logger gLogger;

const char* dtypeName(nvinfer1::DataType t) {
  switch (t) {
    case nvinfer1::DataType::kFLOAT: return "float32";
    case nvinfer1::DataType::kHALF: return "float16";
    case nvinfer1::DataType::kINT8: return "int8";
    case nvinfer1::DataType::kINT32: return "int32";
    case nvinfer1::DataType::kBOOL: return "bool";
    default: return "other";
  }
}

template <class T>
struct TrtDelete {
  void operator()(T* p) const { delete p; }  // TensorRT 10: destructors are public, no destroy()
};
template <class T>
using TrtPtr = std::unique_ptr<T, TrtDelete<T>>;


}  // namespace

struct TrtEngine::Impl {
  TrtPtr<nvinfer1::IRuntime> runtime;
  TrtPtr<nvinfer1::ICudaEngine> engine;
  TrtPtr<nvinfer1::IExecutionContext> ctx;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev[4] = {nullptr, nullptr, nullptr, nullptr};
  void* dIn = nullptr;
  void* dOut = nullptr;
  float* hIn = nullptr;   // pinned
  float* hOut = nullptr;  // pinned
  size_t inBytes = 0, outBytes = 0;

  ~Impl() {
    for (auto e : ev) if (e) cudaEventDestroy(e);
    if (stream) cudaStreamDestroy(stream);
    if (dIn) cudaFree(dIn);
    if (dOut) cudaFree(dOut);
    if (hIn) cudaFreeHost(hIn);
    if (hOut) cudaFreeHost(hOut);
    // ctx -> engine -> runtime are released by the unique_ptr members in reverse declaration order
  }
};

TrtEngine::TrtEngine(const std::string& path) : impl_(new Impl) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open engine file: " + path);
  const std::streamsize size = f.tellg();
  if (size <= 0) throw std::runtime_error("engine file is empty: " + path);
  std::vector<char> blob(static_cast<size_t>(size));
  f.seekg(0);
  if (!f.read(blob.data(), size)) throw std::runtime_error("cannot read engine file: " + path);

  impl_->runtime.reset(nvinfer1::createInferRuntime(gLogger));
  if (!impl_->runtime) throw std::runtime_error("createInferRuntime failed");
  impl_->engine.reset(impl_->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!impl_->engine)
    throw std::runtime_error("deserializeCudaEngine failed for " + path +
                             " (engines are bound to the GPU model and TensorRT version that built them)");
  impl_->ctx.reset(impl_->engine->createExecutionContext());
  if (!impl_->ctx) throw std::runtime_error("createExecutionContext failed");

  // --- read the I/O contract from the engine
  const int n = impl_->engine->getNbIOTensors();
  for (int i = 0; i < n; ++i) {
    TensorInfo t;
    t.name = impl_->engine->getIOTensorName(i);
    const auto dims = impl_->engine->getTensorShape(t.name.c_str());
    t.volume = 1;
    for (int d = 0; d < dims.nbDims; ++d) {
      if (dims.d[d] < 0) throw std::runtime_error("dynamic shape tensor '" + t.name + "' is not supported");
      t.shape.push_back(dims.d[d]);
      t.volume *= dims.d[d];
    }
    t.dtype = dtypeName(impl_->engine->getTensorDataType(t.name.c_str()));
    t.isInput = impl_->engine->getTensorIOMode(t.name.c_str()) == nvinfer1::TensorIOMode::kINPUT;
    all_.push_back(t);
  }
  int nIn = 0, nOut = 0;
  for (const auto& t : all_) {
    if (t.isInput) { in_ = t; ++nIn; } else { out_ = t; ++nOut; }
  }
  if (nIn != 1 || nOut != 1) throw std::runtime_error("expected exactly one input and one output tensor");
  if (in_.dtype != "float32" || out_.dtype != "float32")
    throw std::runtime_error("expected float32 I/O (an FP16 engine still has float32 I/O); got " + in_.dtype + "/" + out_.dtype);
  if (in_.shape.size() != 4 || in_.shape[0] != 1 || in_.shape[1] != 3)
    throw std::runtime_error("input must be [1,3,H,W]");
  if (out_.shape.size() != 3 || out_.shape[0] != 1) throw std::runtime_error("output must be [1,N,C]");

  impl_->inBytes = static_cast<size_t>(in_.volume) * sizeof(float);
  impl_->outBytes = static_cast<size_t>(out_.volume) * sizeof(float);
  cudaCheck(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
  for (auto& e : impl_->ev) cudaCheck(cudaEventCreate(&e), "cudaEventCreate");
  cudaCheck(cudaMalloc(&impl_->dIn, impl_->inBytes), "cudaMalloc input");
  cudaCheck(cudaMalloc(&impl_->dOut, impl_->outBytes), "cudaMalloc output");
  cudaCheck(cudaMallocHost(reinterpret_cast<void**>(&impl_->hIn), impl_->inBytes), "cudaMallocHost input");
  cudaCheck(cudaMallocHost(reinterpret_cast<void**>(&impl_->hOut), impl_->outBytes), "cudaMallocHost output");
  if (!impl_->ctx->setTensorAddress(in_.name.c_str(), impl_->dIn) ||
      !impl_->ctx->setTensorAddress(out_.name.c_str(), impl_->dOut))
    throw std::runtime_error("setTensorAddress failed");
}

TrtEngine::~TrtEngine() = default;

InferTiming TrtEngine::infer(const float* input, std::vector<float>& output) {
  Impl& m = *impl_;
  std::copy(input, input + in_.volume, m.hIn);  // pinned staging buffer
  cudaCheck(cudaEventRecord(m.ev[0], m.stream), "event0");
  cudaCheck(cudaMemcpyAsync(m.dIn, m.hIn, m.inBytes, cudaMemcpyHostToDevice, m.stream), "H2D");
  cudaCheck(cudaEventRecord(m.ev[1], m.stream), "event1");
  if (!m.ctx->enqueueV3(m.stream)) throw std::runtime_error("enqueueV3 failed");
  cudaCheck(cudaEventRecord(m.ev[2], m.stream), "event2");
  cudaCheck(cudaMemcpyAsync(m.hOut, m.dOut, m.outBytes, cudaMemcpyDeviceToHost, m.stream), "D2H");
  cudaCheck(cudaEventRecord(m.ev[3], m.stream), "event3");
  cudaCheck(cudaStreamSynchronize(m.stream), "stream sync");  // results are only valid after this
  output.assign(m.hOut, m.hOut + out_.volume);
  InferTiming t;
  cudaEventElapsedTime(&t.h2d, m.ev[0], m.ev[1]);
  cudaEventElapsedTime(&t.enqueue, m.ev[1], m.ev[2]);
  cudaEventElapsedTime(&t.d2h, m.ev[2], m.ev[3]);
  cudaEventElapsedTime(&t.total, m.ev[0], m.ev[3]);
  return t;
}

}  // namespace mot
