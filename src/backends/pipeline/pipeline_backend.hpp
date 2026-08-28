#pragma once
#include "backends/file2md_backend.hpp"
#include <memory>
namespace file2md {
class PipelineBackend final : public IFile2MDBackend {
public:
  PipelineBackend();
  ~PipelineBackend() override;
  bool Initialize(const SpacemiT::File2MDConfig &, std::string *) override;
  void Shutdown() override;
  bool IsInitialized() const override;
  bool PreloadModels(const SpacemiT::ConvertOptions &, const ModelLoadFn &,
                     std::string *) override;
  bool AreModelsReady() const override;
  std::vector<SpacemiT::ModelState> GetModelStates() const override;
  BackendResult Convert(const std::string &, const SpacemiT::ConvertOptions &,
                        const ProgressFn &, const LogFn &, const ModelLoadFn &,
                        std::atomic<bool> *) override;
  std::string Name() const override { return "pipeline"; }

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace file2md
