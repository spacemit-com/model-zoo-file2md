#pragma once
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_service.h"

namespace file2md {
class FormulaModel {
public:
    FormulaModel(const std::string& model_root, SpacemiT::File2MDProvider provider, int threads, int cpu_threads);
    ~FormulaModel();
    std::string Predict(const cv::Mat& rgb, int max_tokens = 512);
    std::vector<std::string> PredictBatch(const std::vector<cv::Mat>& images, int max_tokens = 512);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
