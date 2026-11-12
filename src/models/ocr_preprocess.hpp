#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace file2md {
struct OcrRecognitionBatch {
  std::vector<size_t> indices;
  int width = 0;
};
std::vector<OcrRecognitionBatch> PlanOcrRecognitionBatches(
    const std::vector<cv::Mat> &crops, int minimum_width, int width_budget);
std::vector<float> OcrDetectorTensor(const cv::Mat &image, int width, int height);
std::vector<float> OcrRecognitionTensor(const std::vector<cv::Mat> &crops,
                                      const OcrRecognitionBatch &batch);
} // namespace file2md
