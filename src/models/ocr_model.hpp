#pragma once
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_service.h"
#include "file2md_types.hpp"

namespace file2md {
class OcrModel {
public:
    OcrModel(
        const std::string& model_root,
        const std::string& language,
        SpacemiT::File2MDProvider provider,
        int threads,
        bool merge_detection_boxes = true,
        int cpu_threads = 0,
        float detector_box_threshold = 0.5f,
        bool rgb_to_bgr = false);
    ~OcrModel();
    std::vector<TextLine> Predict(const cv::Mat& rgb);
    std::vector<std::vector<TextLine>> PredictBatch(const std::vector<cv::Mat>& images);
    std::vector<std::vector<TextLine>> PredictBatch(
        const std::vector<cv::Mat>& detection_images,
        const std::vector<cv::Mat>& recognition_images);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
