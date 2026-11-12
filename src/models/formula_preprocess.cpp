#include "models/formula_preprocess.hpp"
#include "models/image_preprocess.hpp"
#include <algorithm>
#include <array>
#include <opencv2/imgproc.hpp>

namespace file2md {
std::vector<float> FormulaImageTensor(const cv::Mat &rgb,int height,int width) {
  if(rgb.empty())return {};
  cv::Mat gray;if(rgb.channels()==3)cv::cvtColor(rgb,gray,cv::COLOR_RGB2GRAY);else gray=rgb;
  double minimum,maximum;cv::minMaxLoc(gray,&minimum,&maximum);
  cv::Mat cropped=rgb;
  if(maximum!=minimum) {
    cv::Mat binary(gray.size(),CV_8U);
    for(int y=0;y<gray.rows;++y)for(int x=0;x<gray.cols;++x) {
      // NumPy divides in float64 and truncates to uint8 before `< 200`.
      volatile double divided=(gray.at<unsigned char>(y,x)-minimum)/(maximum-minimum);
      const auto normalized=static_cast<unsigned char>(divided*255.0);
      binary.at<unsigned char>(y,x)=normalized<200?255:0;
    }
    std::vector<cv::Point> points;cv::findNonZero(binary,points);
    if(!points.empty())cropped=rgb(cv::boundingRect(points));
  }
  const double scale=std::min(height/double(cropped.rows),width/double(cropped.cols));
  const int nh=int(cropped.rows*scale),nw=int(cropped.cols*scale);
  if(nh<=0 || nw<=0)return {};
  cv::Mat resized,canvas(height,width,cropped.type(),cv::Scalar::all(0));
  // The reference resizes RGB first, then converts the padded image to gray.
  resized=ResizeReferenceLinear(cropped,{nw,nh});resized.copyTo(canvas(cv::Rect((width-nw)/2,(height-nh)/2,nw,nh)));
  if(canvas.channels()==3)cv::cvtColor(canvas,gray,cv::COLOR_RGB2GRAY);else gray=canvas;
  static const auto lut=[] {
    std::array<float,256> values{};
    const float mean=float(.7931*255.0),stddev=float(.1738*255.0);
    for(int v=0;v<256;++v){volatile float difference=float(v)-mean;values[v]=difference/stddev;}
    return values;
  }();
  const size_t plane=size_t(height)*width;std::vector<float> result(3*plane);
  for(int c=0;c<3;++c)for(int y=0;y<height;++y)for(int x=0;x<width;++x)
    result[c*plane+y*width+x]=lut[gray.at<unsigned char>(y,x)];
  return result;
}
}
