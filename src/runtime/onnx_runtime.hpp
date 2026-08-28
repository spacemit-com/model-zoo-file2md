#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "file2md_service.h"

namespace file2md {

class OnnxSession {
public:
    OnnxSession(
        const std::string& model_path,
        SpacemiT::File2MDProvider provider,
        int threads,
        GraphOptimizationLevel optimization =
            GraphOptimizationLevel::ORT_ENABLE_ALL);
    ~OnnxSession();
    OnnxSession(OnnxSession&&) noexcept;
    OnnxSession& operator=(OnnxSession&&) noexcept;
    OnnxSession(const OnnxSession&) = delete;
    OnnxSession& operator=(const OnnxSession&) = delete;

    Ort::Session& Get();
    std::vector<std::string> InputNames() const;
    std::vector<std::string> OutputNames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::string ResolveOnnxPath(const std::string& path);
Ort::MemoryInfo& CpuMemoryInfo();
}
