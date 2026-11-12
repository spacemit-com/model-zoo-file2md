#pragma once
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_service.h"
#include "file2md_types.hpp"
namespace file2md {
class TableModel{
public:TableModel(const std::string&model_root,SpacemiT::File2MDProvider provider,int threads);~TableModel();
std::string Predict(const cv::Mat&rgb,const std::vector<TextLine>&ocr_lines,
                    const cv::Mat& wired_image = cv::Mat());
private:struct Impl;std::unique_ptr<Impl>impl_;
};}
