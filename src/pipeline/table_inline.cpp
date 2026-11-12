#include "pipeline/table_inline.hpp"
#include "models/table_structure.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace {
cv::Rect NormalizeBox(const BBox &box,int width,int height) {
  const int left=std::clamp(int(std::floor(box.x1)),0,width);
  const int top=std::clamp(int(std::floor(box.y1)),0,height);
  const int right=std::clamp(int(std::ceil(box.x2)),0,width);
  const int bottom=std::clamp(int(std::ceil(box.y2)),0,height);
  return {left,top,std::max(0,right-left),std::max(0,bottom-top)};
}
std::string Base64(const std::vector<unsigned char> &bytes) {
  static constexpr char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string result;result.reserve((bytes.size()+2)/3*4);
  for(size_t i=0;i<bytes.size();i+=3) {
    const unsigned value=(unsigned(bytes[i])<<16) |
        (i+1<bytes.size()?unsigned(bytes[i+1])<<8:0) |
        (i+2<bytes.size()?unsigned(bytes[i+2]):0);
    result+=alphabet[(value>>18)&63];result+=alphabet[(value>>12)&63];
    result+=i+1<bytes.size()?alphabet[(value>>6)&63]:'=';
    result+=i+2<bytes.size()?alphabet[value&63]:'=';
  }
  return result;
}
std::string EncodeImage(const cv::Mat &rgb,const cv::Rect &box) {
  cv::Mat bgr;cv::cvtColor(rgb(box),bgr,cv::COLOR_RGB2BGR);
  std::vector<unsigned char> bytes;
  if(!cv::imencode(".jpg",bgr,bytes))return {};
  return "<img src=\"data:image/jpg;base64,"+Base64(bytes)+"\"/>";
}
}
std::vector<TableInlineObject> ExtractReferenceTableInlineObjects(
    const cv::Mat &rgb,std::vector<LayoutRegion> &regions,
    const std::map<int,std::string> &formula_values,bool formula_enable) {
  struct Table { int order;cv::Rect box;std::vector<TableInlineObject> objects; };
  std::vector<Table> tables;
  for(const auto &region:regions)if(region.label=="table") {
    const auto box=NormalizeBox(region.bbox,rgb.cols,rgb.rows);
    if(!box.empty())tables.push_back({region.order,box,{}});
  }
  for(const auto &region:regions) {
    const bool image=region.label=="image";
    const bool formula=formula_enable && (region.label=="inline_formula" || region.label=="display_formula");
    if(!image && !formula)continue;
    const auto box=NormalizeBox(region.bbox,rgb.cols,rgb.rows);if(box.empty())continue;
    const double cx=box.x+box.width/2.0,cy=box.y+box.height/2.0;
    size_t best=tables.size();int best_overlap=0;
    for(size_t i=0;i<tables.size();++i) {
      const auto &table=tables[i].box;
      if(cx<table.x || cx>table.x+table.width || cy<table.y || cy>table.y+table.height)continue;
      const int overlap=(box&table).area();
      if(overlap>best_overlap){best=i;best_overlap=overlap;}
    }
    if(best==tables.size())continue;
    std::string content;
    if(image)content=EncodeImage(rgb,box);
    else {
      const auto value=formula_values.find(region.order);
      if(value!=formula_values.end() && !value->second.empty())content="<eq>"+EscapeTableText(value->second)+"</eq>";
    }
    if(content.empty())continue;
    auto &table=tables[best];const auto overlap=box&table.box;
    const BBox mask{float(overlap.x-table.box.x),float(overlap.y-table.box.y),
                    float(overlap.x+overlap.width-table.box.x),float(overlap.y+overlap.height-table.box.y)};
    TableInlineObject object;object.region_order=region.order;object.table_order=table.order;
    object.formula=formula;object.mask_bbox=mask;
    object.token.text=std::move(content);object.token.type="table_inline";
    object.token.confidence=region.score;object.token.bbox=mask;
    if(image) {
      const float x=(mask.x1+mask.x2)/2,y=(mask.y1+mask.y2)/2;
      object.token.bbox={x-5,y-5,x+5,y+5};
    }
    table.objects.push_back(std::move(object));
  }
  std::vector<TableInlineObject> result;
  for(auto &table:tables)for(auto &object:table.objects)result.push_back(std::move(object));
  // BatchAnalyze removes consumed objects from layout_res. Keeping them here
  // sends the same image through both table insertion and page rendering.
  std::set<int> consumed;
  for(const auto &object:result)consumed.insert(object.region_order);
  regions.erase(std::remove_if(regions.begin(),regions.end(),[&](const auto &region){
    return consumed.count(region.order)!=0;
  }),regions.end());
  return result;
}
}
