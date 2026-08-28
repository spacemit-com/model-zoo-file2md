#pragma once

#include <filesystem>
#include <opencv2/core.hpp>
#include <vector>

namespace file2md {

// Returns an empty vector when PDFium is unavailable; callers use Poppler.
// Throws only when PDFium was loaded but failed to render the document.
std::vector<cv::Mat> RenderPdfWithPdfium(const std::filesystem::path &path,
                                        int dpi, int start, int end);

} // namespace file2md
