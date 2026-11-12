// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "backends/file2md_backend.hpp"
#include "file2md_service.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace SpacemiT {
namespace {
std::string ProgressTimestamp() {
  const auto now =
      std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm utc{};
  gmtime_r(&now, &utc);
  std::ostringstream out;
  out << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
  return out.str();
}

::file2md::ModelLoadFn
ModelLoadCallback(const std::shared_ptr<File2MDCallback> &callback,
                  const ConvertOptions &options) {
  const int total = 2 + (options.formula ? 1 : 0) + (options.table ? 1 : 0) +
                    (options.flowchart ? 2 : 0);
  auto terminal = std::make_shared<std::set<std::string>>();
  return
      [callback, terminal, total](const std::string &name,
                                  const std::string &status, double progress) {
        if (!callback)
          return;
        if (status == "loaded" || status == "failed")
          terminal->insert(name);
        ModelLoadProgress event;
        event.model_name = name;
        event.status = status;
        event.progress = progress;
        event.completed_models = static_cast<int>(terminal->size());
        event.total_models = total;
        event.overall_percentage =
            total > 0 ? 100.0 * terminal->size() / total : 100.0;
        event.timestamp = ProgressTimestamp();
        callback->OnModelLoad(event);
      };
}
} // namespace
struct DocumentResult::Impl {
  ::file2md::BackendResult value;
};
DocumentResult::DocumentResult() : impl_(std::make_unique<Impl>()) {}
DocumentResult::~DocumentResult() = default;
DocumentResult::DocumentResult(DocumentResult &&) noexcept = default;
DocumentResult &DocumentResult::operator=(DocumentResult &&) noexcept = default;
bool DocumentResult::IsSuccess() const { return impl_->value.success; }
bool DocumentResult::IsEmpty() const { return impl_->value.markdown.empty(); }
std::string DocumentResult::GetRequestId() const {
  return impl_->value.request_id;
}
std::string DocumentResult::GetMarkdown() const {
  return impl_->value.markdown;
}
std::string DocumentResult::GetOutputDirectory() const {
  return impl_->value.output_dir;
}
std::string DocumentResult::GetManifestJson() const {
  return impl_->value.manifest.dump(2);
}
std::string DocumentResult::GetMiddleJson() const {
  return impl_->value.middle_json.dump(2);
}
std::string DocumentResult::GetContentListJson() const {
  return impl_->value.content_list.dump(2);
}
std::string DocumentResult::GetError() const { return impl_->value.error; }
int DocumentResult::GetPageCount() const {
  return impl_->value.document.pages.size();
}
double DocumentResult::GetProcessingTime() const {
  return impl_->value.processing_ms;
}
std::vector<PageMetrics> DocumentResult::GetPageMetrics() const {
  std::vector<PageMetrics> v;
  for (auto &p : impl_->value.document.pages)
    v.push_back(p.metrics);
  return v;
}

File2MDConfig File2MDConfig::Preset(const std::string &name) {
  File2MDConfig c;
  // Padding and dynamic quantization depend on the crops in each inference
  // window. Match MinerU's default before packing OCR batches; the public
  // struct's frozen initializer remains available to explicit configurations.
  c.processing_window_size = 64;
  const char *root = std::getenv("FILE2MD_MODEL_DIR");
  if (root && *root) {
    c.model_dir = root;
  } else if (const char *home = std::getenv("HOME")) {
    c.model_dir = std::string(home) + "/.cache/models/file2md";
  } else {
    c.model_dir = ".cache/models/file2md/k3-int8";
  }
  if (name == "k3-int8") {
    // Validated K3 service configuration: every EP stage uses the 8 AI cores
    // (MFR stays capped at 6 in formula_model.cpp). MINERU_EP_EXCLUSIVE_THREADS
    // and MINERU_EP_COMPUTE_THREADS still override the EP width.
    c.provider = File2MDProvider::kSpacemiT;
    c.intra_op_threads = 8;
    c.cpu_intra_op_threads = 8;
    c.pdf_dpi = 144;
  } else if (name == "cpu") {
    c.provider = File2MDProvider::kCpu;
    c.intra_op_threads = 8;
    c.cpu_intra_op_threads = 8;
  } else
    throw std::invalid_argument("Unknown File2MD preset: " + name);
  return c;
}

struct File2MDEngine::Impl {
  File2MDConfig config;
  std::unique_ptr<::file2md::IFile2MDBackend> backend;
  std::shared_ptr<File2MDCallback> callback;
  std::thread worker;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> initialized{false};
  std::atomic<bool> async_running{false};
  std::mutex mutex;
};
File2MDEngine::File2MDEngine(const File2MDConfig &config)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = config;
  impl_->backend = ::file2md::CreateBackend(config.backend);
  std::string error;
  if (!impl_->backend || !impl_->backend->Initialize(config, &error))
    throw std::runtime_error(
        error.empty() ? "File2MD backend initialization failed" : error);
  impl_->initialized = true;
}
File2MDEngine::~File2MDEngine() { Shutdown(); }
std::shared_ptr<DocumentResult>
File2MDEngine::Call(const std::string &source, const ConvertOptions &options) {
  if (!impl_->initialized)
    throw std::runtime_error("File2MD engine is shut down");
  impl_->cancelled = false;
  std::shared_ptr<File2MDCallback> cb;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    cb = impl_->callback;
  }
  auto result = std::make_shared<DocumentResult>();
  auto progress = [cb](const ConversionProgress &value) {
    if (cb) {
      auto event = value;
      event.timestamp = ProgressTimestamp();
      cb->OnProgress(event);
      if (event.stage == "page")
        cb->OnPageComplete(event.current_page, event.total_pages);
    }
  };
  auto log = [cb](const std::string &stage, const std::string &level,
                  const std::string &message) {
    if (cb)
      cb->OnLog({ProgressTimestamp(), level, message, stage});
  };
  auto model_load = ModelLoadCallback(cb, options);
  if (cb) {
    cb->OnStart(source);
    cb->OnLog({ProgressTimestamp(), "INFO", "开始处理文档", "conversion"});
  }
  result->impl_->value = impl_->backend->Convert(source, options, progress, log,
                                                 model_load, &impl_->cancelled);
  if (cb) {
    if (result->IsSuccess()) {
      cb->OnLog({ProgressTimestamp(), "INFO", "文档处理完成", "finalize"});
      cb->OnComplete(result);
    } else {
      cb->OnLog({ProgressTimestamp(), "ERROR", result->GetError(), "error"});
      cb->OnError(result->GetError());
    }
  }
  return result;
}
std::vector<std::shared_ptr<DocumentResult>>
File2MDEngine::CallBatch(const std::vector<std::string> &sources,
                         const ConvertOptions &options) {
  std::vector<std::shared_ptr<DocumentResult>> results;
  results.reserve(sources.size());
  for (const auto &source : sources) {
    if (impl_->cancelled)
      break;
    results.push_back(Call(source, options));
  }
  return results;
}
std::vector<std::shared_ptr<DocumentResult>>
File2MDEngine::CallDirectory(const std::string &directory,
                             const ConvertOptions &options, bool recursive) {
  namespace fs = std::filesystem;
  const fs::path root(directory);
  if (!fs::is_directory(root))
    throw std::invalid_argument("Not a directory: " + directory);
  const std::vector<std::string> supported = {
      ".txt",  ".xls", ".xlsx", ".pdf", ".png", ".jpg",
      ".jpeg", ".jp2", ".webp", ".gif", ".bmp", ".tif",
      ".tiff", ".doc", ".docx", ".ppt", ".pptx"};
  std::vector<std::string> sources;
  auto add = [&](const fs::directory_entry &entry) {
    if (!entry.is_regular_file())
      return;
    auto suffix = entry.path().extension().string();
    std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (std::find(supported.begin(), supported.end(), suffix) !=
        supported.end())
      sources.push_back(entry.path().string());
  };
  if (recursive)
    for (const auto &entry : fs::recursive_directory_iterator(root))
      add(entry);
  else
    for (const auto &entry : fs::directory_iterator(root))
      add(entry);
  std::sort(sources.begin(), sources.end());
  return CallBatch(sources, options);
}
void File2MDEngine::CallAsync(const std::string &s, const ConvertOptions &o) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->async_running)
    throw std::runtime_error("A File2MD async conversion is already running");
  if (impl_->worker.joinable())
    impl_->worker.join();
  impl_->async_running = true;
  impl_->worker = std::thread([this, s, o] {
    try {
      auto r = Call(s, o);
      (void)r;
    } catch (const std::exception &e) {
      std::shared_ptr<File2MDCallback> cb;
      {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        cb = impl_->callback;
      }
      if (cb)
        cb->OnError(e.what());
    }
    impl_->async_running = false;
  });
}
void File2MDEngine::SetCallback(std::shared_ptr<File2MDCallback> c) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->callback = std::move(c);
}
bool File2MDEngine::PreloadModels(const ConvertOptions &options) {
  if (!impl_->initialized)
    throw std::runtime_error("File2MD engine is shut down");
  std::shared_ptr<File2MDCallback> cb;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    cb = impl_->callback;
  }
  std::string error;
  auto model_load = ModelLoadCallback(cb, options);
  if (cb)
    cb->OnLog({ProgressTimestamp(), "INFO", "Model preload started",
               "model_preload"});
  const bool ready = impl_->backend->PreloadModels(options, model_load, &error);
  if (cb) {
    if (ready)
      cb->OnLog({ProgressTimestamp(), "INFO", "Model preload completed",
                 "model_preload"});
    else {
      cb->OnLog({ProgressTimestamp(), "ERROR", error, "model_preload"});
      cb->OnError(error);
    }
  }
  return ready;
}
bool File2MDEngine::AreModelsReady() const {
  return impl_->initialized && impl_->backend &&
         impl_->backend->AreModelsReady();
}
std::vector<ModelState> File2MDEngine::GetModelStates() const {
  return impl_->backend ? impl_->backend->GetModelStates()
                        : std::vector<ModelState>{};
}
void File2MDEngine::Cancel() { impl_->cancelled = true; }
void File2MDEngine::Shutdown() {
  if (!impl_)
    return;
  impl_->cancelled = true;
  if (impl_->worker.joinable() &&
      impl_->worker.get_id() != std::this_thread::get_id())
    impl_->worker.join();
  if (impl_->initialized.exchange(false) && impl_->backend)
    impl_->backend->Shutdown();
}
bool File2MDEngine::IsInitialized() const { return impl_->initialized; }
std::string File2MDEngine::GetBackendName() const {
  return impl_->backend ? impl_->backend->Name() : "";
}
File2MDConfig File2MDEngine::GetConfig() const { return impl_->config; }
std::string File2MDEngine::GetVersion() { return FILE2MD_VERSION; }
namespace file2md {
std::string ConvertToMarkdown(const std::string &s, const File2MDConfig &c) {
  File2MDEngine e(c);
  auto r = e.Call(s);
  if (!r->IsSuccess())
    throw std::runtime_error(r->GetError());
  return r->GetMarkdown();
}
} // namespace file2md
} // namespace SpacemiT
