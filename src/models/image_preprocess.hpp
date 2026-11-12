// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#pragma once

#include <opencv2/core.hpp>

namespace file2md {

// RGB uint8 resize matching the antialiased bicubic preprocessing used by
// MinerU/Pillow. OpenCV INTER_CUBIC uses a different kernel and no antialiasing.
cv::Mat ResizeBicubicRgb(const cv::Mat &image, cv::Size size);
cv::Mat ResizeBilinearRgb(const cv::Mat &image, cv::Size size);

// OpenCV 5's RVV HAL uses float32 FMA interpolation, whereas the distro's
// OpenCV 4 uses fixed-point interpolation. Preserve the Python board baseline
// even when linking the C++ service to the distro library.
cv::Mat ResizeRvvLinear(const cv::Mat &image, cv::Size size);
cv::Mat ResizeReferenceLinear(const cv::Mat &image, cv::Size size);

} // namespace file2md
