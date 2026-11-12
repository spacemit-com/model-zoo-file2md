#pragma once

#include <filesystem>
#include <opencv2/core.hpp>
#include <vector>
#include <array>
#include <string>
#include <map>

namespace file2md {
struct PdfTextChar {
  uint32_t codepoint = 0;
  std::array<double, 4> bbox{};
  double rotation = 0;
  int index = 0;
  std::string font;
};
struct PdfTextPage {
  std::vector<PdfTextChar> chars;
  int char_count = 0;
  double scale = 1;
  int height = 0;
};

// Raw, unfiltered PDFium data used by the Python-compatible auto classifier.
// These counts deliberately precede native-text deduplication and cleanup.
struct PdfClassificationSample {
  int index = 0;
  double width = 0;
  double height = 0;
  int char_count = 0;
  size_t abnormal_chars = 0;
  size_t unicode_map_errors = 0;
  std::vector<uint32_t> text;
  std::map<std::string, size_t> font_counts;
  double image_coverage = 0;
};
std::vector<PdfClassificationSample> CollectPdfiumClassificationSamples(
    const std::filesystem::path &path, const std::vector<int> &indices);
std::vector<PdfTextPage> ExtractPdfiumCharacters(const std::filesystem::path &path,
                                               int dpi, int start, int end,
                                               bool extract_text = true);

// Returns an empty vector when PDFium is unavailable; callers use Poppler.
// Throws only when PDFium was loaded but failed to render the document.
std::vector<cv::Mat> RenderPdfWithPdfium(const std::filesystem::path &path,
                                        int dpi, int start, int end);

} // namespace file2md
