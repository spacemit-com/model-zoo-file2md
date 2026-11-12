#include "models/ocr_geometry.hpp"

// Keep these behavioural checks active in Release builds (the board default).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
#include <opencv2/imgproc.hpp>

int main(){std::vector<cv::Point2f>rectangle{{20,20},{120,20},{120,50},{20,50}};const auto expanded=file2md::ExpandTextPolygon(rectangle,1.5f);assert(expanded.size()>=4);const auto original_quad=file2md::MinimumAreaQuad(rectangle),expanded_quad=file2md::MinimumAreaQuad(expanded);assert(cv::norm(expanded_quad[1]-expanded_quad[0])>cv::norm(original_quad[1]-original_quad[0]));assert(cv::norm(expanded_quad[3]-expanded_quad[0])>cv::norm(original_quad[3]-original_quad[0]));const auto merged=file2md::MergeHorizontalTextBoxes({{0,0,80,10},{70,1,150,11},{170,0,220,10},{0,30,50,40}});assert(merged.size()==3);assert(merged[0].x1==0&&merged[0].x2==150);cv::Mat image(140,240,CV_8UC3,cv::Scalar(255,255,255));std::vector<cv::Point2f>curve{{20,70},{55,45},{95,35},{140,42},{190,65},{190,95},{140,72},{95,65},{55,75},{20,100}};std::vector<cv::Point>curve_int;for(const auto&point:curve)curve_int.emplace_back(cvRound(point.x),cvRound(point.y));cv::polylines(image,curve_int,true,cv::Scalar(0,0,0),3);const auto rectified=file2md::RectifyTextPolygon(image,curve);assert(!rectified.empty());assert(rectified.cols>rectified.rows*2);std::cout<<"File2MD OCR geometry OK\n";}
