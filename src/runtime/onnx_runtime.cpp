#include "runtime/onnx_runtime.hpp"

#include <dlfcn.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <unistd.h>
#include <vector>
#include <nlohmann/json.hpp>

#ifndef FILE2MD_SPACEMIT_EP_NAME
#define FILE2MD_SPACEMIT_EP_NAME "spacemit-ep-2.0.8-a0-file2md"
#endif

namespace file2md {
namespace fs = std::filesystem;

namespace {
void DiagnosticWrite(const fs::path& path, const void* data, size_t bytes, bool append=false) {
  const int descriptor=::open(path.c_str(),O_WRONLY|O_CREAT|(append?O_APPEND:O_TRUNC),0600);
  if(descriptor<0) throw std::runtime_error("Cannot open inference diagnostic: "+path.string());
  const char* next=static_cast<const char*>(data);
  bool failed=false;
  while(bytes) {
    const auto written=::write(descriptor,next,bytes);
    if(written<=0) {failed=true;break;}
    bytes-=static_cast<size_t>(written);next+=written;
  }
  if(::fsync(descriptor)!=0) failed=true;
  ::close(descriptor);
  if(failed) throw std::runtime_error("Cannot persist inference diagnostic: "+path.string());
}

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
SpaceMITApi &GlobalSpaceMITApi() {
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
  // The EP resolves ONNX Runtime internals from the process, so it must come
  // from the same runtime set as the linked library. Search order:
  //   1. FILE2MD_SPACEMIT_EP_LIBRARY (explicit override);
  //   2. next to the linked ONNX Runtime (the File2MD third-party runtime set);
  //   3. the third-party cache, when the linked runtime is the validated build;
  //   4. the platform dynamic linker (system SpacemiT packages).
  std::vector<std::string> candidates;
  if (const char *configured = std::getenv("FILE2MD_SPACEMIT_EP_LIBRARY");
      configured && *configured) {
    candidates.emplace_back(configured);
  } else {
    std::error_code ignored;
    const fs::path runtime_path(runtime_info.dli_fname);
    const auto sibling = runtime_path.parent_path() / "libspacemit_ep.so.2";
    if (fs::exists(sibling, ignored))
      candidates.push_back(sibling.string());
    const auto runtime_file = fs::canonical(runtime_path, ignored).filename().string();
    if (runtime_file == "libonnxruntime.so.1.24.2+spacemit.a1") {
      const auto cached = fs::path(FILE2MD_SPACEMIT_EP_NAME) / "lib/libspacemit_ep.so.2";
      if (const char *thirdparty = std::getenv("FILE2MD_THIRDPARTY_DIR");
          thirdparty && *thirdparty)
        candidates.push_back((fs::path(thirdparty) / cached).string());
      if (const char *home = std::getenv("HOME"); home && *home)
        candidates.push_back((fs::path(home) / ".cache/file2md/thirdparty" / cached).string());
    }
    candidates.emplace_back("libspacemit_ep.so.2");
  }
  std::string errors;
  for (const auto &candidate : candidates) {
    if (candidate.find('/') != std::string::npos && !fs::exists(candidate)) {
      errors += "\n  " + candidate + ": not found";
      continue;
    }
    loaded->handle = dlopen(candidate.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (loaded->handle)
      break;
    const char *message = dlerror();
    errors += "\n  " + candidate + ": " + (message ? message : "load failed");
  }
  if (!loaded->handle)
    throw std::runtime_error(
        "Failed to load SpacemiT EP (run scripts/download_ep.sh or set "
        "FILE2MD_SPACEMIT_EP_LIBRARY):" + errors);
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
  std::string model_path;
  Ort::SessionOptions options;
  std::unique_ptr<Ort::Session> session;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  ~Impl() { session.reset(); }
};

struct OnnxSessionCache::Impl {
  std::recursive_mutex mutex;
  std::unordered_map<std::string, std::shared_ptr<OnnxSession::Impl>> sessions;
};

thread_local OnnxSessionCache* OnnxSessionCache::active_ = nullptr;
OnnxSessionCache::OnnxSessionCache() : impl_(std::make_unique<Impl>()) {}
OnnxSessionCache::~OnnxSessionCache() = default;

struct OnnxSessionCache::Scope::State {
  std::unique_lock<std::recursive_mutex> lock;
  OnnxSessionCache* previous;
  explicit State(OnnxSessionCache& cache)
      : lock(cache.impl_->mutex), previous(active_) { active_ = &cache; }
  ~State() { active_ = previous; }
};

OnnxSessionCache::Scope::Scope(OnnxSessionCache& cache)
    : state_(std::make_unique<State>(cache)) {}
OnnxSessionCache::Scope::~Scope() = default;
std::shared_ptr<OnnxSession::Impl> OnnxSessionCache::Find(const std::string& key) {
  auto found = impl_->sessions.find(key);
  return found == impl_->sessions.end() ? nullptr : found->second;
}
void OnnxSessionCache::Store(const std::string& key,
                            const std::shared_ptr<OnnxSession::Impl>& value) {
  impl_->sessions.emplace(key, value);
}

OnnxSession::OnnxSession(const std::string &model_path,
                         SpacemiT::File2MDProvider provider, int threads,
                         GraphOptimizationLevel optimization,
                         bool reuse_cached_session)
    : OnnxSession(model_path, nullptr, 0, provider, threads, optimization,
                  reuse_cached_session) {}

OnnxSession::OnnxSession(const std::string &model_path, const void *model_data,
                         size_t model_size, SpacemiT::File2MDProvider provider,
                         int threads, GraphOptimizationLevel optimization,
                         bool reuse_cached_session)
    : impl_(nullptr) {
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
  const auto resolved = model_data ? model_path : ResolveOnnxPath(model_path);
  const char* cache_option = std::getenv("FILE2MD_EP_SESSION_CACHE");
  auto* cache = reuse_cached_session &&
                        provider == SpacemiT::File2MDProvider::kSpacemiT && !model_data &&
                        (!cache_option || std::string(cache_option) != "0")
                    ? OnnxSessionCache::active_ : nullptr;
  std::string cache_key;
  if (cache) {
    const fs::path path = fs::canonical(resolved);
    cache_key = path.string() + "\n" + std::to_string(threads) + "\n" +
                std::to_string(static_cast<int>(optimization)) + "\n" +
                std::to_string(fs::file_size(path)) + "\n" +
                std::to_string(fs::last_write_time(path).time_since_epoch().count());
    impl_ = cache->Find(cache_key);
    if (impl_) return;
  }
  impl_ = std::make_shared<Impl>();
  impl_->model_path=resolved;
  impl_->options.SetGraphOptimizationLevel(optimization);
  impl_->options.DisableCpuMemArena();
  if (threads > 0) {
    impl_->options.SetIntraOpNumThreads(threads);
    impl_->options.SetInterOpNumThreads(threads);
  }

  // The SpacemiT EP is distributed as an ONNX Runtime shared provider. Keep
  // CPU as a deterministic fallback when the shared provider is unavailable.
  if (provider == SpacemiT::File2MDProvider::kSpacemiT) {
    auto &api = GlobalSpaceMITApi();
    // The SDK's native initializer registers CPU explicitly as well as EP;
    // ORT therefore rejects disable_cpu_ep_fallback=1 with this API. Keep
    // its supported registration and audit node placement through profiling.
    const std::string width = std::to_string(threads);
    const char *keys[] = {"SPACEMIT_EP_INTRA_THREAD_NUM"};
    const char *values[] = {width.c_str()};
    Ort::ThrowOnError(api.init(impl_->options, threads > 0 ? keys : nullptr,
                              threads > 0 ? values : nullptr, threads > 0 ? 1 : 0));
  }

  if(const char *directory=std::getenv("FILE2MD_ORT_PROFILE");directory && *directory) {
    fs::create_directories(directory);
    const auto prefix=(fs::path(directory)/fs::path(model_path).stem()).string();
    impl_->options.EnableProfiling(prefix.c_str());
  }

  if (model_data)
    impl_->session = std::make_unique<Ort::Session>(
        GlobalEnv(), model_data, model_size, impl_->options);
  else
    impl_->session = std::make_unique<Ort::Session>(
        GlobalEnv(), resolved.c_str(), impl_->options);
  Ort::AllocatorWithDefaultOptions allocator;
  for (size_t i = 0; i < impl_->session->GetInputCount(); ++i) {
    impl_->inputs.emplace_back(
        impl_->session->GetInputNameAllocated(i, allocator).get());
  }
  for (size_t i = 0; i < impl_->session->GetOutputCount(); ++i) {
    impl_->outputs.emplace_back(
        impl_->session->GetOutputNameAllocated(i, allocator).get());
  }
  if (cache) cache->Store(cache_key, impl_);
  if (const char* trace = std::getenv("FILE2MD_SESSION_TRACE"); trace && *trace) {
    std::ofstream stream(trace, std::ios::app);
    stream << (provider == SpacemiT::File2MDProvider::kSpacemiT ? "EP" : "CPU")
           << '\t' << threads << '\t' << resolved << '\n';
  }
}

OnnxSession::~OnnxSession() = default;
OnnxSession::OnnxSession(OnnxSession &&) noexcept = default;
OnnxSession &OnnxSession::operator=(OnnxSession &&) noexcept = default;
Ort::Session &OnnxSession::Get() { return *impl_->session; }
std::vector<Ort::Value> OnnxSession::Run(const char* const* input_names,
    const Ort::Value* input_values, size_t input_count,
    const char* const* output_names, size_t output_count) {
  const char* trace=std::getenv("FILE2MD_INFERENCE_TRACE");
  if(!trace || !*trace)
    return Get().Run(Ort::RunOptions{nullptr},input_names,input_values,input_count,output_names,output_count);
  static std::atomic<uint64_t> sequence{0};
  const auto id=++sequence;
  nlohmann::json row={{"id",id},{"model",impl_->model_path},{"event","run_begin"},
      {"inputs",nlohmann::json::array()}};
  const char* capture=std::getenv("FILE2MD_INFERENCE_CAPTURE");
  const char* match=std::getenv("FILE2MD_INFERENCE_CAPTURE_MATCH");
  const bool save=capture && *capture && (!match || !*match || impl_->model_path.find(match)!=std::string::npos);
  fs::path directory;
  if(save) {directory=fs::path(capture)/fs::path(impl_->model_path).filename();fs::create_directories(directory);}
  for(size_t i=0;i<input_count;++i) {
    const auto info=input_values[i].GetTensorTypeAndShapeInfo();
    const auto type=info.GetElementType();
    nlohmann::json item={{"name",input_names[i]},{"shape",info.GetShape()},
        {"type",static_cast<int>(type)},{"address",reinterpret_cast<uintptr_t>(input_values[i].GetTensorRawData())}};
    if(save) {
      size_t width=0;
      switch(type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:width=4;break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:width=8;break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:width=2;break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:width=1;break;
        default:throw std::runtime_error("Unsupported inference diagnostic tensor type");
      }
      const auto file=directory/(std::to_string(i)+".bin");
      DiagnosticWrite(file,input_values[i].GetTensorRawData(),info.GetElementCount()*width);
      item["file"]=file.string();item["bytes"]=info.GetElementCount()*width;
    }
    row["inputs"].push_back(std::move(item));
  }
  if(save) {
    const auto data=row.dump(2);const auto temporary=directory/"manifest.tmp";
    DiagnosticWrite(temporary,data.data(),data.size());fs::rename(temporary,directory/"manifest.json");
  }
  auto data=row.dump()+"\n";DiagnosticWrite(trace,data.data(),data.size(),true);
  const auto started=std::chrono::steady_clock::now();
  auto result=Get().Run(Ort::RunOptions{nullptr},input_names,input_values,input_count,output_names,output_count);
  row={{"id",id},{"model",impl_->model_path},{"event","run_end"},
      {"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()}};
  data=row.dump()+"\n";DiagnosticWrite(trace,data.data(),data.size(),true);
  return result;
}
std::vector<std::string> OnnxSession::InputNames() const {
  return impl_->inputs;
}
std::vector<std::string> OnnxSession::OutputNames() const {
  return impl_->outputs;
}

} // namespace file2md
