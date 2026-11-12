#include "models/image_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace {

constexpr int kPrecision = 22;
constexpr int kOne = 1 << kPrecision;

double Bicubic(double x) {
  x = std::abs(x);
  if (x < 1.0)
    return ((1.5 * x - 2.5) * x) * x + 1.0;
  if (x < 2.0)
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  return 0.0;
}

struct Filter {
  int first = 0;
  std::vector<int32_t> weights;
};

std::vector<Filter> Filters(int source, int target, bool bilinear) {
  const double scale = static_cast<double>(source) / target;
  const double filter_scale = std::max(1.0, scale);
  const double support = (bilinear ? 1.0 : 2.0) * filter_scale;
  std::vector<Filter> result(target);
  for (int out = 0; out < target; ++out) {
    const double center = (out + 0.5) * scale;
    auto &filter = result[out];
    filter.first = std::max(0, static_cast<int>(center - support + 0.5));
    const int end =
        std::min(source, static_cast<int>(center + support + 0.5));
    std::vector<double> weights(end - filter.first);
    double sum = 0.0;
    for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
      const double position = (filter.first + i - center + 0.5) / filter_scale;
      weights[i] = bilinear ? std::max(0.0, 1.0 - std::abs(position)) : Bicubic(position);
      sum += weights[i];
    }
    filter.weights.reserve(weights.size());
    for (const double weight : weights) {
      const double normalized = sum != 0.0 ? weight / sum : weight;
      filter.weights.push_back(static_cast<int32_t>(
          normalized * kOne + (normalized < 0.0 ? -0.5 : 0.5)));
    }
  }
  return result;
}

uint8_t Quantize(int64_t value) {
  // Round and clamp after each axis, as for an 8-bit RGB Pillow image.
  return static_cast<uint8_t>(std::clamp<int64_t>(value >> kPrecision, 0, 255));
}

} // namespace

static cv::Mat ResizeRgb(const cv::Mat &image, cv::Size size, bool bilinear) {
  if (image.empty() || image.type() != CV_8UC3 || size.width <= 0 ||
      size.height <= 0)
    throw std::invalid_argument("bicubic resize requires RGB uint8 pixels and a positive size");

  cv::Mat horizontal;
  if (image.cols == size.width) {
    horizontal = image;
  } else {
    const auto filters = Filters(image.cols, size.width, bilinear);
    horizontal.create(image.rows, size.width, CV_8UC3);
    for (int y = 0; y < image.rows; ++y) {
      const auto *source = image.ptr<cv::Vec3b>(y);
      auto *target = horizontal.ptr<cv::Vec3b>(y);
      for (int x = 0; x < size.width; ++x) {
        const auto &filter = filters[x];
        for (int channel = 0; channel < 3; ++channel) {
          int64_t sum = kOne / 2;
          for (size_t i = 0; i < filter.weights.size(); ++i)
            sum += static_cast<int64_t>(source[filter.first + i][channel]) *
                   filter.weights[i];
          target[x][channel] = Quantize(sum);
        }
      }
    }
  }
  if (image.rows == size.height)
    return horizontal.clone();

  const auto filters = Filters(image.rows, size.height, bilinear);
  cv::Mat result(size, CV_8UC3);
  for (int y = 0; y < size.height; ++y) {
    const auto &filter = filters[y];
    auto *target = result.ptr<cv::Vec3b>(y);
    for (int x = 0; x < size.width; ++x) {
      for (int channel = 0; channel < 3; ++channel) {
        int64_t sum = kOne / 2;
        for (size_t i = 0; i < filter.weights.size(); ++i)
          sum += static_cast<int64_t>(
                     horizontal.ptr<cv::Vec3b>(filter.first + i)[x][channel]) *
                 filter.weights[i];
        target[x][channel] = Quantize(sum);
      }
    }
  }
  return result;
}

cv::Mat ResizeBicubicRgb(const cv::Mat &image, cv::Size size) {
  return ResizeRgb(image, size, false);
}

cv::Mat ResizeBilinearRgb(const cv::Mat &image, cv::Size size) {
  return ResizeRgb(image, size, true);
}

cv::Mat ResizeRvvLinear(const cv::Mat &image, cv::Size size) {
  if(image.empty() || image.depth()!=CV_8U || size.width<=0 || size.height<=0)
    throw std::invalid_argument("linear resize requires uint8 pixels and a positive size");
  if(image.size()==size)return image.clone();
  // Scalar equivalent of OpenCV 5.0 hal/riscv-rvv/src/imgproc/resize.cpp.
  // Keep each coordinate and interpolation result rounded to float32. The
  // three FMA operations and final ties-to-even conversion are significant.
  const double sx=1.0/(double(size.width)/image.cols);
  const double sy=1.0/(double(size.height)/image.rows);
  struct Position { int left,right;float weight; };
  std::vector<Position> positions(size.width);
  for(int x=0;x<size.width;++x) {
    const float coordinate=float((x+.5)*sx-.5);
    const int left=int(std::floor(coordinate));
    positions[x]={std::clamp(left,0,image.cols-1),std::clamp(left+1,0,image.cols-1),coordinate-left};
  }
  const int channels=image.channels();cv::Mat result(size,image.type());
  for(int y=0;y<size.height;++y) {
    const float coordinate=float((y+.5)*sy-.5);const int top=int(std::floor(coordinate));
    const float weight=coordinate-top;
    const auto *a=image.ptr<uint8_t>(std::clamp(top,0,image.rows-1));
    const auto *b=image.ptr<uint8_t>(std::clamp(top+1,0,image.rows-1));
    auto *target=result.ptr<uint8_t>(y);
    for(int x=0;x<size.width;++x)for(int c=0;c<channels;++c) {
      const auto &p=positions[x];
      const float av=a[p.left*channels+c],bv=b[p.left*channels+c];
      const float upper=std::fma(float(a[p.right*channels+c])-av,p.weight,av);
      const float lower=std::fma(float(b[p.right*channels+c])-bv,p.weight,bv);
      target[x*channels+c]=uint8_t(std::clamp(std::nearbyint(std::fma(lower-upper,weight,upper)),0.0f,255.0f));
    }
  }
  return result;
}

cv::Mat ResizeReferenceLinear(const cv::Mat &image, cv::Size size) {
#if defined(__riscv)
  // The RVV HAL declines rows whose byte offsets exceed uint16_t.
  if(image.depth()==CV_8U && image.cols*image.channels()<=65535)
    return ResizeRvvLinear(image,size);
#endif
  cv::Mat result;cv::resize(image,result,size);return result;
}

} // namespace file2md
