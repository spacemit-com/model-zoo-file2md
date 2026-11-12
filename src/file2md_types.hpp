#pragma once

#include "file2md_service.h"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace file2md {
namespace fs = std::filesystem;

enum class InputKind { kText, kXls, kXlsx, kPdf, kImage, kOffice, kWeb };

struct InputDocument {
  InputKind kind;
  std::string source;
  std::string stem;
  std::string suffix;
  bool is_url = false;
};

struct BBox {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  float Width() const { return x2 - x1; }
  float Height() const { return y2 - y1; }
  float Area() const {
    return std::max(0.0f, Width()) * std::max(0.0f, Height());
  }
  cv::Rect Clip(int width, int height) const {
    int l = std::clamp(static_cast<int>(x1), 0, width);
    int t = std::clamp(static_cast<int>(y1), 0, height);
    int r = std::clamp(static_cast<int>(x2), 0, width);
    int b = std::clamp(static_cast<int>(y2), 0, height);
    return {l, t, std::max(0, r - l), std::max(0, b - t)};
  }
};

struct LayoutRegion {
  int class_id = -1;
  std::string label;
  float score = 0;
  BBox bbox;
  int order = 0;
};

struct NativePostOcr {
  cv::Mat crop;
  std::string fallback_text;
  float fallback_confidence = 1;
};

struct TextLine {
  struct Fragment {
    std::string text;
    BBox bbox;
    std::string type = "text";
    std::shared_ptr<NativePostOcr> post_ocr;
  };
  std::string text;
  float confidence = 0;
  BBox bbox;
  std::vector<Fragment> fragments;
  bool vertical = false;
  bool list_start = false;
  std::string type = "text";
  std::shared_ptr<NativePostOcr> post_ocr;
};

struct DocumentBlock {
  std::string type;
  BBox bbox;
  int order = 0;
  std::string text;
  std::string latex;
  std::string code_language;
  std::string reference_text_type;
  std::string formula_number;
  std::string table_markdown;
  std::string mermaid;
  std::string image_path;
  int heading_level = 0;
  bool cross_page = false;
  std::vector<TextLine> source_lines;
  std::vector<DocumentBlock> visual_children;
};

struct PageIR {
  int index = 0;
  int width = 0;
  int height = 0;
  std::vector<DocumentBlock> blocks;
  SpacemiT::PageMetrics metrics;
  bool reference_layout = false;
  double reference_scale = 1;
  int reference_height = 0;
};

struct DocumentIR {
  int schema_version = 1;
  std::string title;
  std::vector<PageIR> pages;
};

struct BackendResult {
  bool success = false;
  std::string request_id;
  std::string markdown;
  std::string output_dir;
  std::string error;
  std::string route;
  std::string classification_reason;
  double processing_ms = 0;
  DocumentIR document;
  nlohmann::json manifest;
  nlohmann::json middle_json;
  nlohmann::json content_list;
};

struct PipelineProgress {
  std::string stage;
  std::string stage_display;
  int current_page = 0;
  int total_pages = 0;
  double stage_percentage = 0.0;
};

using ProgressFn = std::function<void(const SpacemiT::ConversionProgress &)>;
using PipelineProgressFn = std::function<void(const PipelineProgress &)>;
using PageProgressFn = std::function<void(int, int)>;
using LogFn = std::function<void(const std::string &, const std::string &,
                                 const std::string &)>;
using ModelLoadFn =
    std::function<void(const std::string &, const std::string &, double)>;

inline double ElapsedMs(const std::chrono::steady_clock::time_point &start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

} // namespace file2md
