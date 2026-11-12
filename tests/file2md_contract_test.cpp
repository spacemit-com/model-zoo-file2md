#include "file2md_service.h"
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>

namespace {
class TestCallback final : public SpacemiT::File2MDCallback {
public:
  void OnProgress(const SpacemiT::ConversionProgress &value) override {
    std::lock_guard<std::mutex> lock(mutex);
    progress.push_back(value);
  }

  void OnLog(const SpacemiT::LogMessage &value) override {
    std::lock_guard<std::mutex> lock(mutex);
    logs.push_back(value);
  }

  void OnComplete(std::shared_ptr<SpacemiT::DocumentResult> value) override {
    std::lock_guard<std::mutex> lock(mutex);
    result = std::move(value);
    complete = true;
    changed.notify_one();
  }

  std::mutex mutex;
  std::condition_variable changed;
  std::shared_ptr<SpacemiT::DocumentResult> result;
  std::vector<SpacemiT::ConversionProgress> progress;
  std::vector<SpacemiT::LogMessage> logs;
  bool complete = false;
};
} // namespace

int main() {
  namespace fs = std::filesystem;
  auto root = fs::temp_directory_path() / "file2md-contract";
  fs::create_directories(root);
  std::ofstream(root / "sample.txt") << "first paragraph\n\nsecond paragraph\n";
  std::ofstream(root / "second.txt") << "batch document\n";
  const auto ep_config = SpacemiT::File2MDConfig::Preset("k3-int8");
  if(ep_config.processing_window_size!=64)
    throw std::runtime_error("EP preset must match the reference 64-page inference window");
  assert(ep_config.provider == SpacemiT::File2MDProvider::kSpacemiT &&
         ep_config.intra_op_threads == 8 &&
         ep_config.cpu_intra_op_threads == 8 &&
         ep_config.processing_window_size == 64);
  auto config = SpacemiT::File2MDConfig::Preset("cpu");
  if(config.processing_window_size!=64)
    throw std::runtime_error("CPU preset must match the reference 64-page inference window");
  assert(config.intra_op_threads == 8 && config.cpu_intra_op_threads == 8 &&
         config.processing_window_size == 64);
  config.model_dir = "/not-required-for-direct-inputs";
  config.output_dir = (root / "output").string();
  SpacemiT::File2MDEngine engine(config);
  assert(!engine.AreModelsReady());
  auto states = engine.GetModelStates();
  assert(states.size() == 7);
  for (const auto &state : states)
    assert(state.status == "unloaded");
  auto result = engine.Call((root / "sample.txt").string());
  assert(result->IsSuccess());
  assert(result->GetMarkdown().find("first paragraph") != std::string::npos);
  assert(result->GetContentListJson().find("first paragraph") !=
         std::string::npos);
  assert(result->GetManifestJson().find("direct-text") != std::string::npos);
  assert(fs::exists(root / "output/sample/auto/sample.md"));
  assert(fs::exists(root / "output/sample/auto/sample_middle.json"));
  assert(fs::exists(root / "output/sample/auto/sample_content_list.json"));

  auto batch = engine.CallBatch(
      {(root / "sample.txt").string(), (root / "second.txt").string()});
  assert(batch.size() == 2);
  assert(batch[1]->GetMarkdown().find("batch document") != std::string::npos);
  auto directory_results = engine.CallDirectory(root.string(), {}, false);
  assert(directory_results.size() == 2);
  auto callback = std::make_shared<TestCallback>();
  engine.SetCallback(callback);
  engine.CallAsync((root / "sample.txt").string());
  {
    std::unique_lock<std::mutex> lock(callback->mutex);
    assert(callback->changed.wait_for(lock, std::chrono::seconds(5),
                                      [&] { return callback->complete; }));
    assert(callback->result && callback->result->IsSuccess());
    assert(!callback->progress.empty());
    double previous = 0;
    for (const auto &event : callback->progress) {
      assert(event.percentage + 1e-9 >= previous);
      previous = event.percentage;
    }
    assert(previous == 100.0);
    assert(!callback->logs.empty());
  }
  engine.Shutdown();
  assert(!engine.IsInitialized());
  std::cout << "File2MD contract OK\n";
}
