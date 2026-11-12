#pragma once

#include <memory>
#include <functional>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_service.h"
#include "file2md_types.hpp"

namespace file2md {
class FlowchartModel {
public:
    FlowchartModel(const std::string& model_root, SpacemiT::File2MDProvider provider, int threads);
    ~FlowchartModel();
    std::string Predict(const cv::Mat& rgb, const std::vector<TextLine>& text_lines);
    std::string PredictLazy(const cv::Mat& rgb, const std::function<std::vector<TextLine>()>& text_provider,
        const std::function<std::vector<TextLine>(const cv::Mat&)>& node_text_provider = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
