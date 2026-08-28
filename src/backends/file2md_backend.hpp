#pragma once
#include "file2md_service.h"
#include "file2md_types.hpp"
#include <atomic>
#include <memory>
#include <string>

namespace file2md {

class IFile2MDBackend {
public:
  virtual ~IFile2MDBackend() = default;
  virtual bool Initialize(const SpacemiT::File2MDConfig &,
                          std::string *error) = 0;
  virtual void Shutdown() = 0;
  virtual bool IsInitialized() const = 0;
  virtual bool PreloadModels(const SpacemiT::ConvertOptions &options,
                             const ModelLoadFn &model_load,
                             std::string *error) = 0;
  virtual bool AreModelsReady() const = 0;
  virtual std::vector<SpacemiT::ModelState> GetModelStates() const = 0;
  virtual BackendResult Convert(const std::string &source,
                                const SpacemiT::ConvertOptions &options,
                                const ProgressFn &progress, const LogFn &log,
                                const ModelLoadFn &model_load,
                                std::atomic<bool> *cancelled) = 0;
  virtual std::string Name() const = 0;
};

std::unique_ptr<IFile2MDBackend>
CreateBackend(SpacemiT::File2MDBackendType type);
} // namespace file2md
