#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "file2md_service.h"

namespace file2md {

class OnnxSessionCache;

class OnnxSession {
public:
    OnnxSession(
        const std::string& model_path,
        SpacemiT::File2MDProvider provider,
        int threads,
        GraphOptimizationLevel optimization =
            GraphOptimizationLevel::ORT_ENABLE_ALL,
        bool reuse_cached_session = true);
    OnnxSession(
        const std::string& model_name, const void* model_data,
        size_t model_size, SpacemiT::File2MDProvider provider, int threads,
        GraphOptimizationLevel optimization =
            GraphOptimizationLevel::ORT_ENABLE_ALL,
        bool reuse_cached_session = true);
    ~OnnxSession();
    OnnxSession(OnnxSession&&) noexcept;
    OnnxSession& operator=(OnnxSession&&) noexcept;
    OnnxSession(const OnnxSession&) = delete;
    OnnxSession& operator=(const OnnxSession&) = delete;

    Ort::Session& Get();
    std::vector<Ort::Value> Run(const char* const* input_names,
        const Ort::Value* input_values, size_t input_count,
        const char* const* output_names, size_t output_count);
    std::vector<std::string> InputNames() const;
    std::vector<std::string> OutputNames() const;

private:
    friend class OnnxSessionCache;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// The engine owns cached EP sessions. A conversion borrows them serially,
// retaining model weights and compiled graphs until engine shutdown.
class OnnxSessionCache {
public:
    OnnxSessionCache();
    ~OnnxSessionCache();
    OnnxSessionCache(const OnnxSessionCache&) = delete;
    OnnxSessionCache& operator=(const OnnxSessionCache&) = delete;

    class Scope {
    public:
        explicit Scope(OnnxSessionCache& cache);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        struct State;
        std::unique_ptr<State> state_;
    };

private:
    friend class OnnxSession;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    static thread_local OnnxSessionCache* active_;
    std::shared_ptr<OnnxSession::Impl> Find(const std::string& key);
    void Store(const std::string& key, const std::shared_ptr<OnnxSession::Impl>& value);
};

std::string ResolveOnnxPath(const std::string& path);
Ort::MemoryInfo& CpuMemoryInfo();
}
