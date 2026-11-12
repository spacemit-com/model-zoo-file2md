#pragma once

#include <array>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_types.hpp"

namespace file2md {

float MapOcrCoordinate(float coordinate, int map_extent, int image_extent);
float MapOcrDbCoordinate(float coordinate, int map_extent, int image_extent);
std::array<cv::Point2f,4> OrderOcrDetectorQuad(const std::array<cv::Point2f,4>& quad);
std::array<cv::Point2f,4> ReferenceRotatedRectPoints(const cv::RotatedRect& rect);
cv::RotatedRect ReferenceMinimumAreaRect(cv::InputArray points);
cv::Mat ReferenceWarpPerspectiveCubic(const cv::Mat& image,const cv::Mat& transform,cv::Size size);
std::array<cv::Point2f,4> MinimumAreaQuad(const std::vector<cv::Point2f>& polygon);
std::vector<cv::Point2f> ExpandTextPolygon(const std::vector<cv::Point2f>& polygon,double unclip_ratio);
cv::Mat CropTextQuad(const cv::Mat& image,const std::array<cv::Point2f,4>& quad);
cv::Mat RectifyTextPolygon(const cv::Mat& image,const std::vector<cv::Point2f>& polygon);
std::vector<BBox> MergeHorizontalTextBoxes(std::vector<BBox> boxes);
BBox HorizontalTextQuadBBox(const std::array<cv::Point2f,4>& quad);
// Preserve tilted quads for recognition; formula splitting precedes the
// axis-aligned model JSON geometry conversion in the reference pipeline.
std::vector<std::array<cv::Point2f,4>> SplitTextQuadsAtFormulas(
    const std::vector<std::array<cv::Point2f,4>>& quads,
    const std::vector<BBox>& formulas);
BBox TextQuadBBox(const std::array<cv::Point2f,4>& quad, float dx = 0, float dy = 0);

}
