#pragma once
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_service.h"

namespace file2md {
// Internal deployment settings; the SDK facade and its bindings stay unchanged.
struct FormulaModelSettings {
    std::string directory;
    bool all_ep = false;
    bool decode_ep = false;
    int ep_threads = 0;
    int encoder_height = 192;
    int encoder_width = 672;
};
FormulaModelSettings ResolveFormulaModelSettings(
    const std::string& model_root, SpacemiT::File2MDProvider provider, int threads);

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
