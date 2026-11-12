#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>
namespace file2md {
std::vector<float> FormulaImageTensor(const cv::Mat &rgb, int height=192, int width=672);
std::string CleanFormulaLatex(std::string text);
}
