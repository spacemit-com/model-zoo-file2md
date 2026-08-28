#pragma once

#include <array>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_types.hpp"

namespace file2md {

std::array<cv::Point2f,4> MinimumAreaQuad(const std::vector<cv::Point2f>& polygon);
std::vector<cv::Point2f> ExpandTextPolygon(const std::vector<cv::Point2f>& polygon,float unclip_ratio);
cv::Mat CropTextQuad(const cv::Mat& image,const std::array<cv::Point2f,4>& quad);
cv::Mat RectifyTextPolygon(const cv::Mat& image,const std::vector<cv::Point2f>& polygon);
std::vector<BBox> MergeHorizontalTextBoxes(std::vector<BBox> boxes);

}
