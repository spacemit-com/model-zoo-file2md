// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#pragma once
#include "file2md_types.hpp"
namespace file2md {
// MinerU names visual crops by page RGB MD5, block type, point bbox and page.
std::string WriteReferenceImage(const cv::Mat &rgb, const BBox &pixel_bbox,
                                double scale, int page_index,
                                const std::string &kind,
                                const std::filesystem::path &output_dir);
// Materialize table data URIs using the same URI SHA-256 filenames as MinerU.
std::string SaveInlineTableImages(const std::string &html,
                                 const std::filesystem::path &output_dir);
} // namespace file2md
