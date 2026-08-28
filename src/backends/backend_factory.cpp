#include "backends/file2md_backend.hpp"
#include "backends/pipeline/pipeline_backend.hpp"

namespace file2md {
std::unique_ptr<IFile2MDBackend> CreateBackend(SpacemiT::File2MDBackendType type) {
    if (type == SpacemiT::File2MDBackendType::kPipeline) {
        return std::make_unique<PipelineBackend>();
    }
    return nullptr;
}
}
