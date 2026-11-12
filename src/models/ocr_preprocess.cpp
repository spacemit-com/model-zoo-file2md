#include "models/ocr_preprocess.hpp"
#include "models/image_preprocess.hpp"
#include "models/reference_argsort.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace {
double Aspect(const cv::Mat &image) { return image.cols / double(image.rows); }
int PaddedWidth(double ratio, int minimum) {
  return std::clamp(int(48 * std::max(ratio, (minimum > 0 ? minimum : 320) / 48.0)),
                    16, 1280);
}
} // namespace

std::vector<OcrRecognitionBatch> PlanOcrRecognitionBatches(
    const std::vector<cv::Mat> &crops, int minimum_width, int width_budget) {
  std::vector<double> ratios;ratios.reserve(crops.size());
  for(const auto &crop:crops)ratios.push_back(Aspect(crop));
  const auto order=ReferenceArgSort(ratios);
  std::vector<size_t> indices(order.begin(),order.end());
  std::vector<OcrRecognitionBatch> batches;
  for (size_t begin = 0; begin < indices.size();) {
    size_t end = begin;
    int width = 0;
    while (end < indices.size() && end - begin < 16) {
      const int candidate_width = PaddedWidth(Aspect(crops[indices[end]]), minimum_width);
      if (end > begin && width_budget > 0 &&
          (end - begin + 1) * candidate_width > size_t(width_budget)) break;
      width = candidate_width;
      ++end;
    }
    batches.push_back({{indices.begin() + begin, indices.begin() + end}, width});
    begin = end;
  }
  return batches;
}

std::vector<float> OcrDetectorTensor(const cv::Mat &image, int width, int height) {
  // Match NormalizeImage's float32 multiply then subtract, including the
  // rounded intermediate. Fused multiply-add changes detector boundary pixels.
  static const auto lut = [] {
    std::array<std::array<float, 256>, 3> values{};
    const float mean[] = {.485f, .456f, .406f};
    const float stddev[] = {.229f, .224f, .225f};
    for (int c = 0; c < 3; ++c) {
      const float scale = (1.0f / 255.0f) / stddev[c];
      const float offset = mean[c] / stddev[c];
      for (int v = 0; v < 256; ++v) {
        volatile float product = float(v) * scale;
        values[c][v] = product - offset;
      }
    }
    return values;
  }();
  cv::Mat resized;
  resized=ResizeReferenceLinear(image,{width,height});
  std::vector<float> data(3 * height * width);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c)
        data[c * height * width + y * width + x] = lut[c][resized.at<cv::Vec3b>(y, x)[c]];
  return data;
}

std::vector<float> OcrRecognitionTensor(const std::vector<cv::Mat> &crops,
                                      const OcrRecognitionBatch &batch) {
  static const auto lut = [] {
    std::array<float, 256> values{};
    for (int v = 0; v < 256; ++v) values[v] = float(v / 127.5 - 1.0);
    return values;
  }();
  constexpr int height = 48;
  std::vector<float> data(batch.indices.size() * 3 * height * batch.width, 0);
  for (size_t i = 0; i < batch.indices.size(); ++i) {
    const auto &crop = crops[batch.indices[i]];
    const int width = std::min(batch.width, std::max(16, int(std::ceil(height * Aspect(crop)))));
    cv::Mat resized;
    resized=ResizeReferenceLinear(crop,{width,height});
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        for (int c = 0; c < 3; ++c)
          data[(i * 3 + c) * height * batch.width + y * batch.width + x] =
              lut[resized.at<cv::Vec3b>(y, x)[c]];
  }
  return data;
}
} // namespace file2md
