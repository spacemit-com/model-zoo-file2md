#pragma once
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_service.h"
#include "file2md_types.hpp"

namespace file2md {
class LayoutModel {
public:
    LayoutModel(const std::string& model_root, SpacemiT::File2MDProvider provider, int threads, int cpu_threads);
    ~LayoutModel();
    std::vector<LayoutRegion> Predict(const cv::Mat& rgb);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
