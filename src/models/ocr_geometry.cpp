#include "models/ocr_geometry.hpp"
#include "models/reference_argsort.hpp"
#include "third_party/clipper6/clipper.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <opencv2/imgproc.hpp>

namespace file2md {
std::array<cv::Point2f,4> OrderOcrDetectorQuad(const std::array<cv::Point2f,4>& quad) {
    std::vector<float> xs;for(auto p:quad)xs.push_back(p.x);
    const auto indices=ReferenceArgSort(xs);
    std::array<cv::Point2f,4> points;
    for(size_t i=0;i<points.size();++i)points[i]=quad[indices[i]];
    // The detector runs this second ordering after DB coordinate rounding.
    // Equal x/y values must retain NumPy argsort's order within each pair.
    if(points[1].y<points[0].y)std::swap(points[0],points[1]);
    if(points[3].y<points[2].y)std::swap(points[2],points[3]);
    return {points[0],points[2],points[3],points[1]};
}
float MapOcrDbCoordinate(float coordinate, int map_extent, int image_extent) {
    // DB boxes are float32, while NumPy's shape metadata stores the original
    // image size as float64. Preserve the rounded division before promotion.
    const float normalized=coordinate/map_extent;
    return std::clamp(float(std::nearbyint(double(normalized)*image_extent)),
                      0.0f,float(image_extent));
}
float MapOcrCoordinate(float coordinate, int map_extent, int image_extent) {
    return std::min(float(image_extent-1),MapOcrDbCoordinate(coordinate,map_extent,image_extent));
}
namespace {

std::array<cv::Point2f,4> OrderQuad(const cv::Point2f raw[4]) {
    std::vector<cv::Point2f>points(raw,raw+4);std::sort(points.begin(),points.end(),[](const auto&a,const auto&b){return a.x<b.x;});cv::Point2f tl,tr,br,bl;if(points[0].y<points[1].y){tl=points[0];bl=points[1];}else{tl=points[1];bl=points[0];}if(points[2].y<points[3].y){tr=points[2];br=points[3];}else{tr=points[3];br=points[2];}return{tl,tr,br,bl};
}

struct ProjectedPoint{float s=0,t=0;};

}

std::array<cv::Point2f,4> ReferenceRotatedRectPoints(const cv::RotatedRect& rect) {
    // Match OpenCV 5's direct corner expressions and permitted multiply-add
    // contraction. Forcing each product through volatile changes half-pixel
    // rounding on RISC-V; OpenCV 4.10 also reflects the first two corners.
    const double angle=double(rect.angle)*CV_PI/180.0;
    const float a=float(std::sin(angle))*.5f,b=float(std::cos(angle))*.5f;
    const float ah=a*rect.size.height,aw=a*rect.size.width;
    const float bh=b*rect.size.height,bw=b*rect.size.width;
    return {{{rect.center.x-ah-bw,rect.center.y+bh-aw},
             {rect.center.x+ah-bw,rect.center.y-bh-aw},
             {rect.center.x+ah+bw,rect.center.y-bh+aw},
             {rect.center.x-ah+bw,rect.center.y+bh+aw}}};
}

std::array<cv::Point2f,4> MinimumAreaQuad(const std::vector<cv::Point2f>& polygon) {
    if(polygon.empty())return{};
    const auto raw=ReferenceRotatedRectPoints(ReferenceMinimumAreaRect(polygon));return OrderQuad(raw.data());
}

std::vector<cv::Point2f> ExpandTextPolygon(const std::vector<cv::Point2f>& polygon,double unclip_ratio) {
    if(polygon.size()<3)return{};
    const double area=std::abs(cv::contourArea(polygon));double perimeter=0;
    for(size_t i=0;i<polygon.size();++i){const auto &a=polygon[i],&b=polygon[(i+1)%polygon.size()];perimeter+=std::hypot(double(a.x)-b.x,double(a.y)-b.y);}
    const double distance=perimeter>0?area*unclip_ratio/perimeter:0;if(distance<=0)return polygon;
    // pyclipper converts the float contour to integer coordinates before
    // ClipperOffset. Raster dilation changes the expanded rectangle by pixels.
    ClipperLib::Path path;
    for (const auto &point : polygon)
        path.emplace_back(static_cast<ClipperLib::cInt>(point.x),
                          static_cast<ClipperLib::cInt>(point.y));
    ClipperLib::ClipperOffset offset;
    offset.AddPath(path, ClipperLib::jtRound, ClipperLib::etClosedPolygon);
    ClipperLib::Paths paths;
    offset.Execute(paths, distance);
    if (paths.size() != 1) return {};
    std::vector<cv::Point2f> expanded;
    for (const auto &point : paths.front())
        expanded.emplace_back(float(point.X), float(point.Y));
    return expanded;
}

cv::Mat CropTextQuad(const cv::Mat& image,const std::array<cv::Point2f,4>& quad) {
    std::set<float> xs, ys;
    for (const auto &point : quad) { xs.insert(point.x); ys.insert(point.y); }
    cv::Mat result;
    if (xs.size() == 2 && ys.size() == 2) {
        const int left=std::clamp(int(*xs.begin()),0,image.cols), right=std::clamp(int(*xs.rbegin()),0,image.cols);
        const int top=std::clamp(int(*ys.begin()),0,image.rows), bottom=std::clamp(int(*ys.rbegin()),0,image.rows);
        if(right>left && bottom>top) result=image(cv::Rect(left,top,right-left,bottom-top)).clone();
    }
    if(result.empty()) {
        const float width_value=std::max(cv::norm(quad[0]-quad[1]),cv::norm(quad[2]-quad[3])),height_value=std::max(cv::norm(quad[0]-quad[3]),cv::norm(quad[1]-quad[2]));const int width=std::max(1,static_cast<int>(width_value)),height=std::max(1,static_cast<int>(height_value));std::array<cv::Point2f,4>target{{{0,0},{static_cast<float>(width),0},{static_cast<float>(width),static_cast<float>(height)},{0,static_cast<float>(height)}}};const cv::Mat transform=cv::getPerspectiveTransform(quad.data(),target.data());result=ReferenceWarpPerspectiveCubic(image,transform,{width,height});
    }
    if(result.rows>=result.cols*1.5)cv::rotate(result,result,cv::ROTATE_90_COUNTERCLOCKWISE);
    return result;
}

cv::Mat RectifyTextPolygon(const cv::Mat& image,const std::vector<cv::Point2f>& polygon) {
    if(polygon.size()<5)return CropTextQuad(image,MinimumAreaQuad(polygon));
    const auto quad=MinimumAreaQuad(polygon);cv::Point2f width_axis=(quad[1]-quad[0])+(quad[2]-quad[3]),height_axis=(quad[3]-quad[0])+(quad[2]-quad[1]);cv::Point2f axis=cv::norm(width_axis)>=cv::norm(height_axis)?width_axis:height_axis;const float axis_norm=static_cast<float>(cv::norm(axis));if(axis_norm<=1e-3f)return CropTextQuad(image,quad);axis*=1.0f/axis_norm;const cv::Point2f normal(-axis.y,axis.x);std::vector<ProjectedPoint>projected;projected.reserve(polygon.size());float min_s=1e30f,max_s=-1e30f;for(const auto&point:polygon){ProjectedPoint item{point.dot(axis),point.dot(normal)};projected.push_back(item);min_s=std::min(min_s,item.s);max_s=std::max(max_s,item.s);}const int width=std::max(1,static_cast<int>(std::round(max_s-min_s)));std::vector<std::pair<float,float>>bounds(width);std::vector<float>thicknesses;
    for(int x=0;x<width;++x){const float s=min_s+(x+.5f)*(max_s-min_s)/width;std::vector<float>intersections;for(size_t i=0;i<projected.size();++i){const auto&a=projected[i],&b=projected[(i+1)%projected.size()];if(std::abs(a.s-b.s)<1e-5f)continue;if(s<std::min(a.s,b.s)||s>=std::max(a.s,b.s))continue;const float ratio=(s-a.s)/(b.s-a.s);intersections.push_back(a.t+ratio*(b.t-a.t));}if(intersections.size()>=2){const auto range=std::minmax_element(intersections.begin(),intersections.end());bounds[x]={*range.first,*range.second};thicknesses.push_back(*range.second-*range.first);}else bounds[x]={0,0};}
    if(thicknesses.empty())return CropTextQuad(image,quad);
    std::nth_element(thicknesses.begin(),thicknesses.begin()+thicknesses.size()/2,thicknesses.end());const int height=std::max(1,static_cast<int>(std::round(thicknesses[thicknesses.size()/2])));for(int x=0;x<width;++x)if(bounds[x].second<=bounds[x].first){int left=x-1,right=x+1;while(left>=0&&bounds[left].second<=bounds[left].first)--left;while(right<width&&bounds[right].second<=bounds[right].first)++right;if(left>=0&&right<width){const float ratio=(x-left)/static_cast<float>(right-left);bounds[x].first=bounds[left].first*(1-ratio)+bounds[right].first*ratio;bounds[x].second=bounds[left].second*(1-ratio)+bounds[right].second*ratio;}else if(left>=0)bounds[x]=bounds[left];else if(right<width)bounds[x]=bounds[right];else return CropTextQuad(image,quad);}
    cv::Mat map_x(height,width,CV_32F),map_y(height,width,CV_32F);for(int y=0;y<height;++y)for(int x=0;x<width;++x){const float s=min_s+(x+.5f)*(max_s-min_s)/width,ratio=(y+.5f)/height,t=bounds[x].first+(bounds[x].second-bounds[x].first)*ratio;const cv::Point2f source=axis*s+normal*t;map_x.at<float>(y,x)=source.x;map_y.at<float>(y,x)=source.y;}cv::Mat result;cv::remap(image,result,map_x,map_y,cv::INTER_CUBIC,cv::BORDER_REPLICATE);return result;
}

std::vector<BBox> MergeHorizontalTextBoxes(std::vector<BBox> boxes) {
    if(boxes.empty())return {};
    std::stable_sort(boxes.begin(),boxes.end(),[](const BBox&a,const BBox&b){return a.y1<b.y1;});
    std::vector<std::vector<BBox>> lines{{boxes.front()}};
    for(size_t i=1;i<boxes.size();++i){
        const auto &last=lines.back().back();
        const float overlap=std::max(0.0f,std::min(last.y2,boxes[i].y2)-std::max(last.y1,boxes[i].y1)),
                    height=std::min(last.Height(),boxes[i].Height());
        if(height>0 && overlap/height>.6f)lines.back().push_back(boxes[i]);
        else lines.push_back({boxes[i]});
    }
    std::vector<BBox> result;
    for(auto &line:lines){
        float min_x=1e30f,min_y=1e30f,max_x=-1e30f,max_y=-1e30f;
        for(const auto &box:line){min_x=std::min(min_x,box.x1);min_y=std::min(min_y,box.y1);max_x=std::max(max_x,box.x2);max_y=std::max(max_y,box.y2);}
        if(max_x-min_x>(max_y-min_y)*4){
            std::stable_sort(line.begin(),line.end(),[](const BBox&a,const BBox&b){return a.x1<b.x1;});
            std::vector<BBox> merged;
            for(const auto &box:line){
                if(merged.empty() || merged.back().x2<box.x1)merged.push_back(box);
                else{auto &prev=merged.back();prev={std::min(prev.x1,box.x1),std::min(prev.y1,box.y1),std::max(prev.x2,box.x2),std::max(prev.y2,box.y2)};}
            }
            result.insert(result.end(),merged.begin(),merged.end());
        }else result.insert(result.end(),line.begin(),line.end());
    }
    return result;
}

BBox HorizontalTextQuadBBox(const std::array<cv::Point2f,4>& quad) {
    // ocr_utils.points_to_bbox selects p2.x, even for a slightly skewed quad.
    // Using p3.x changes the crop width and the recognition batch padding.
    return {quad[0].x,quad[0].y,quad[1].x,quad[2].y};
}

namespace {
bool IsAngledTextQuad(const std::array<cv::Point2f,4>& q) {
    const double height=((double(q[3].y)-q[0].y)+(double(q[2].y)-q[1].y))/2;
    const double diagonal=double(q[2].y)-q[0].y;
    return diagonal<.8*height || diagonal>1.2*height;
}
}

std::vector<std::array<cv::Point2f,4>> SplitTextQuadsAtFormulas(
    const std::vector<std::array<cv::Point2f,4>>& quads,
    const std::vector<BBox>& formulas) {
    if(formulas.empty())return quads;
    std::vector<std::array<cv::Point2f,4>> result,angled;
    for(const auto &q:quads) {
        if(IsAngledTextQuad(q)){angled.push_back(q);continue;}
        std::vector<std::pair<float,float>> masks;
        for(const auto &formula:formulas) {
            const double overlap=std::max(0.0,std::min(double(q[2].y),double(formula.y2))-
                                                     std::max(double(q[0].y),double(formula.y1)));
            const double height=std::min(double(q[2].y)-q[0].y,double(formula.y2)-formula.y1);
            if(height>0 && overlap/height>.8)masks.emplace_back(formula.x1,formula.x2);
        }
        std::sort(masks.begin(),masks.end());
        std::vector<std::pair<float,float>> merged;
        for(const auto &mask:masks) {
            if(merged.empty() || merged.back().second<mask.first)merged.push_back(mask);
            else merged.back().second=std::max(merged.back().second,mask.second);
        }
        const auto append=[&](float x1,float x2){result.push_back({{{x1,q[0].y},{x2,q[0].y},{x2,q[2].y},{x1,q[2].y}}});};
        // Python points_to_bbox uses the top-right x before making a
        // horizontal box. A skewed quad can have a different bottom-right x.
        const float right=q[1].x;
        float left=q[0].x;
        for(const auto &mask:merged) {
            if(mask.first>right || mask.second<left)continue;
            if(left<mask.first)append(left,mask.first-1);
            left=std::max(left,mask.second+1);
        }
        if(left<=right)append(left,right);
    }
    result.insert(result.end(),angled.begin(),angled.end());
    return result;
}

BBox TextQuadBBox(const std::array<cv::Point2f,4>& q,float dx,float dy) {
    double x1=q[0].x,y1=q[0].y,x2=q[2].x,y2=q[2].y;
    if(IsAngledTextQuad(q)) {
        const double cx=(double(q[0].x)+q[1].x+q[2].x+q[3].x)/4,
                     cy=(double(q[0].y)+q[1].y+q[2].y+q[3].y)/4,
                     width=double(q[2].x)-q[0].x,
                     height=((double(q[3].y)-q[0].y)+(double(q[2].y)-q[1].y))/2;
        x1=cx-width/2;x2=cx+width/2;y1=cy-height/2;y2=cy+height/2;
    } else {
        // normalize_to_int_bbox encloses all four corners even when the
        // tilt is below calculate_is_angle's correction threshold.
        for(const auto &point:q) {
            x1=std::min(x1,double(point.x));y1=std::min(y1,double(point.y));
            x2=std::max(x2,double(point.x));y2=std::max(y2,double(point.y));
        }
    }
    return {float(std::floor(x1+dx)),float(std::floor(y1+dy)),
            float(std::ceil(x2+dx)),float(std::ceil(y2+dy))};
}

} // namespace file2md
