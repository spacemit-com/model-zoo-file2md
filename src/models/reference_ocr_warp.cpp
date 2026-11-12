// Adapted from OpenCV 5.0.0 modules/imgproc/src/imgwarp.cpp (genericWarp)
// and warp_kernels.simd.hpp (bicubicWeights/bicubicRef).
// The OpenCV source is subject to the Apache License 2.0; see NOTICE and
// src/third_party/opencv5/LICENSE. This private implementation preserves the
// reference's unquantized float coordinates and arithmetic order.
#include "models/ocr_geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace {
std::array<float,4> CubicWeights(float alpha) {
    constexpr float a=-.75f;
    const float alpha2=alpha*alpha,beta=1.f-alpha,beta2=beta*beta;
    const float w0=a*alpha*beta2,w3=a*alpha2*beta;
    const float w1=std::fma(alpha2,std::fma(a+2.f,alpha,-(a+3.f)),1.f);
    return {w0,w1,1.f-w0-w1-w3,w3};
}

void SampleCubic(const cv::Mat& image,float x,float y,uint8_t* destination) {
    const int channels=image.channels();
    x=std::clamp(x,-float(std::max(image.cols,16)),float(std::max(image.cols,16)*2));
    y=std::clamp(y,-float(std::max(image.rows,16)),float(std::max(image.rows,16)*2));
    const int ix=cvFloor(x),iy=cvFloor(y);
    const auto wx=CubicWeights(x-ix),wy=CubicWeights(y-iy);
    std::array<int,4> columns;
    for(int dx=0;dx<4;++dx)columns[dx]=std::clamp(ix-1+dx,0,image.cols-1)*channels;
    for(int c=0;c<channels;++c) {
        float sum=0.f;
        for(int dy=0;dy<4;++dy) {
            const auto* row=image.ptr<uint8_t>(std::clamp(iy-1+dy,0,image.rows-1));
            const float v0=row[columns[0]+c],v1=row[columns[1]+c],
                        v2=row[columns[2]+c],v3=row[columns[3]+c];
            float horizontal=std::fma(v1,wx[1],v0*wx[0]);
            horizontal=std::fma(v2,wx[2],horizontal);
            horizontal=std::fma(v3,wx[3],horizontal);
            sum=std::fma(horizontal,wy[dy],sum);
        }
        destination[c]=cv::saturate_cast<uint8_t>(sum);
    }
}
}

cv::Mat ReferenceWarpPerspectiveCubic(const cv::Mat& image,const cv::Mat& transform,cv::Size size) {
    CV_Assert(image.depth()==CV_8U && !image.empty());
    cv::Mat inverse;cv::invert(transform,inverse);
    cv::Matx33f m;
    for(int r=0;r<3;++r)for(int c=0;c<3;++c)m(r,c)=float(inverse.at<double>(r,c));
    cv::Mat result(size,image.type());
    for(int y=0;y<result.rows;++y) {
        const float mx=std::fma(float(y),m(0,1),m(0,2)),my=std::fma(float(y),m(1,1),m(1,2)),mz=std::fma(float(y),m(2,1),m(2,2));
        auto* destination=result.ptr<uint8_t>(y);
        for(int x=0;x<result.cols;++x) {
            const double invz=1./std::fma(double(m(2,0)),double(x),double(mz));
            const float sx=float(std::fma(double(m(0,0)),double(x),double(mx))*invz),sy=float(std::fma(double(m(1,0)),double(x),double(my))*invz);
            SampleCubic(image,sx,sy,destination+x*image.channels());
        }
    }
    return result;
}

} // namespace file2md
