#pragma once
#include <memory>
#include <array>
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
        bool rgb_to_bgr = false,
        double unclip_ratio = 1.5,
        float recognition_score_threshold = 0.5f);
    ~OcrModel();
    // Internal phase lifetime: one EP detector session across all crops,
    // released before recognition or another model acquires the AI cores.
    class DetectionPhase {
    public:
        ~DetectionPhase();
        DetectionPhase(const DetectionPhase&) = delete;
        DetectionPhase& operator=(const DetectionPhase&) = delete;
    private:
        friend class OcrModel;
        explicit DetectionPhase(OcrModel& model);
        OcrModel& model_;
    };
    DetectionPhase BeginDetectionPhase();
    std::vector<TextLine> Predict(const cv::Mat& rgb);
    // Native PDF text uses the same detector and fills these boxes with PDFium
    // characters. Recognition is reserved for spans whose native text is absent.
    std::vector<TextLine> Detect(const cv::Mat& rgb);
    std::vector<std::array<cv::Point2f, 4>> DetectQuads(const cv::Mat& rgb);
    std::vector<std::pair<std::string, float>> Recognize(const std::vector<cv::Mat>& crops);
    std::vector<std::vector<TextLine>> PredictBatch(const std::vector<cv::Mat>& images);
    std::vector<std::vector<TextLine>> PredictBatch(
        const std::vector<cv::Mat>& detection_images,
        const std::vector<cv::Mat>& recognition_images);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
