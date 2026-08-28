#include "runtime/onnx_runtime.hpp"

#include <dlfcn.h>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <stdexcept>

namespace file2md {
namespace fs = std::filesystem;

namespace {
Ort::Env &GlobalEnv() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "file2md");
  return env;
}

using SpaceMITInitFn = OrtStatus *(*)(OrtSessionOptions *, const char *const *,
                                      const char *const *, size_t);
struct SpaceMITApi {
  void *runtime_handle = nullptr;
  void *handle = nullptr;
  SpaceMITInitFn init = nullptr;
  ~SpaceMITApi() {
    if (handle)
      dlclose(handle);
    if (runtime_handle)
      dlclose(runtime_handle);
  }
};
SpaceMITApi &GlobalSpaceMITApi(const std::string &path) {
  static std::mutex mutex;
  static std::unique_ptr<SpaceMITApi> api;
  std::lock_guard<std::mutex> lock(mutex);
  if (api)
    return *api;
  auto loaded = std::make_unique<SpaceMITApi>();
  Dl_info runtime_info{};
  const void *runtime_api = static_cast<const void *>(&Ort::GetApi());
  if (!dladdr(runtime_api, &runtime_info) || !runtime_info.dli_fname)
    throw std::runtime_error(
        "Failed to locate the linked ONNX Runtime library");
  loaded->runtime_handle =
      dlopen(runtime_info.dli_fname, RTLD_NOW | RTLD_GLOBAL);
  if (!loaded->runtime_handle)
    throw std::runtime_error(
        std::string("Failed to expose ONNX Runtime symbols: ") + dlerror());
  loaded->handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!loaded->handle)
    throw std::runtime_error(std::string("Failed to load SpacemiT EP: ") +
                             dlerror());
  loaded->init = reinterpret_cast<SpaceMITInitFn>(
      dlsym(loaded->handle, "OrtSessionOptionsSpaceMITEnvInit"));
  if (!loaded->init)
    throw std::runtime_error(
        "SpacemiT EP is missing OrtSessionOptionsSpaceMITEnvInit");
  api = std::move(loaded);
  return *api;
}
} // namespace

Ort::MemoryInfo &CpuMemoryInfo() {
  static Ort::MemoryInfo info =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return info;
}

std::string ResolveOnnxPath(const std::string &path) {
  fs::path requested(path);
  if (requested.extension() == ".onnx" &&
      requested.filename().string().find(".dynq.onnx") == std::string::npos) {
    auto value = requested.string();
    fs::path quantized(value.substr(0, value.size() - 5) + ".dynq.onnx");
    if (fs::exists(quantized))
      return quantized.string();
  }
  if (!fs::exists(requested)) {
    throw std::runtime_error("ONNX model not found: " + requested.string());
  }
  return requested.string();
}

struct OnnxSession::Impl {
  Ort::SessionOptions options;
  std::unique_ptr<Ort::Session> session;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  ~Impl() { session.reset(); }
};

OnnxSession::OnnxSession(const std::string &model_path,
                         SpacemiT::File2MDProvider provider, int threads,
                         GraphOptimizationLevel optimization)
    : impl_(std::make_unique<Impl>()) {
  if (const char *configured = std::getenv("FILE2MD_ORT_GRAPH_OPT");
      configured && *configured) {
    const std::string value(configured);
    if (value == "disable" || value == "none")
      optimization = GraphOptimizationLevel::ORT_DISABLE_ALL;
    else if (value == "basic")
      optimization = GraphOptimizationLevel::ORT_ENABLE_BASIC;
    else if (value == "extended")
      optimization = GraphOptimizationLevel::ORT_ENABLE_EXTENDED;
  }
  impl_->options.SetGraphOptimizationLevel(optimization);
  impl_->options.DisableCpuMemArena();
  if (threads > 0) {
    impl_->options.SetIntraOpNumThreads(threads);
    impl_->options.SetInterOpNumThreads(threads);
  }

  // The SpacemiT EP is distributed as an ONNX Runtime shared provider. Keep
  // CPU as a deterministic fallback when the shared provider is unavailable.
  if (provider == SpacemiT::File2MDProvider::kSpacemiT) {
    const char *ep = std::getenv("FILE2MD_SPACEMIT_EP_LIBRARY");
    const std::string ep_path = ep && *ep ? ep : "libspacemit_ep.so.2";
    auto &api = GlobalSpaceMITApi(ep_path);
    Ort::ThrowOnError(api.init(impl_->options, nullptr, nullptr, 0));
  }

  impl_->session = std::make_unique<Ort::Session>(
      GlobalEnv(), ResolveOnnxPath(model_path).c_str(), impl_->options);
  Ort::AllocatorWithDefaultOptions allocator;
  for (size_t i = 0; i < impl_->session->GetInputCount(); ++i) {
    impl_->inputs.emplace_back(
        impl_->session->GetInputNameAllocated(i, allocator).get());
  }
  for (size_t i = 0; i < impl_->session->GetOutputCount(); ++i) {
    impl_->outputs.emplace_back(
        impl_->session->GetOutputNameAllocated(i, allocator).get());
  }
}

OnnxSession::~OnnxSession() = default;
OnnxSession::OnnxSession(OnnxSession &&) noexcept = default;
OnnxSession &OnnxSession::operator=(OnnxSession &&) noexcept = default;
Ort::Session &OnnxSession::Get() { return *impl_->session; }
std::vector<std::string> OnnxSession::InputNames() const {
  return impl_->inputs;
}
std::vector<std::string> OnnxSession::OutputNames() const {
  return impl_->outputs;
}

} // namespace file2md
