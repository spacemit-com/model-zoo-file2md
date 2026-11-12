#include "pipeline/table_inline.hpp"
#include "render/image_writer.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <set>
using namespace file2md;
using Json=nlohmann::json;
namespace {
Json Box(const BBox &b){return {b.x1,b.y1,b.x2,b.y2};}
}
int main() {
  Json fixture;std::ifstream(FILE2MD_TABLE_INLINE_GOLDENS)>>fixture;
  size_t differences=0;
  cv::Mat rgb(fixture["height"].get<int>(),fixture["width"].get<int>(),CV_8UC3);
  for(int y=0;y<rgb.rows;++y)for(int x=0;x<rgb.cols;++x)
    rgb.at<cv::Vec3b>(y,x)={(unsigned char)((x*17+y*3)%256),(unsigned char)((x*5+y*13)%256),(unsigned char)((x*11+y*7)%256)};
  for(const auto &test:fixture["cases"]) {
    std::vector<LayoutRegion> regions;std::map<int,std::string> formulas;
    for(const auto &input:test["layout"]) {
      const auto &b=input["bbox"];LayoutRegion region;
      region.label=input["label"];region.bbox={b[0],b[1],b[2],b[3]};
      region.order=input["order"];region.score=input["score"];
      formulas[region.order]=input.value("latex",std::string{});regions.push_back(std::move(region));
    }
    const auto original_regions=regions;
    Json actual=Json::array();std::set<int> removed;
    for(const auto &object:ExtractReferenceTableInlineObjects(rgb,regions,formulas,test["formula_enable"])) {
      actual.push_back({{"table_order",object.table_order},{"kind",object.formula?"formula":"image"},
          {"mask_bbox",Box(object.mask_bbox)},{"token_bbox",Box(object.token.bbox)},
          {"content",object.token.text},{"score",object.token.confidence}});
      removed.insert(object.region_order);
    }
    if(actual!=test["expected"] || Json(removed)!=test["removed_orders"]) {
      ++differences;
      std::cerr<<"Inline table extraction differs from Python at "<<test["name"]<<"\n";
    }
    std::vector<int> expected_remaining,actual_remaining;
    for(const auto &region:original_regions)
      if(!removed.count(region.order))expected_remaining.push_back(region.order);
    for(const auto &region:regions)actual_remaining.push_back(region.order);
    if(actual_remaining!=expected_remaining) {
      ++differences;
      std::cerr<<"Consumed table objects remain in page layout at "<<test["name"]<<"\n";
    }
  }
  const auto directory=std::filesystem::temp_directory_path()/
      ("file2md-table-assets-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  const std::string uri="data:image/jpg;base64,AQIDBA==";
  const std::string html="<table><tr><td><img src=\""+uri+"\"/></td><td><img src=\""+uri+"\"/></td></tr></table>";
  const auto saved=SaveInlineTableImages(html,directory);
  const auto image_directory=directory/"images";
  if(saved.find("base64,")!=std::string::npos || !std::filesystem::exists(image_directory))
    throw std::runtime_error("Inline table image was not persisted");
  size_t files=0;
  for(const auto &file:std::filesystem::directory_iterator(image_directory)) {
    ++files;
    if(file.path().filename()!=
        "267355cbeb44219de13d2237d40c9bb6d7ebd52ef085688010332a635d040a67.jpg")
      throw std::runtime_error("Inline image filename does not hash the complete data URI");
    std::ifstream input(file.path(),std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(input)),{});
    if(bytes!=std::string("\1\2\3\4",4))throw std::runtime_error("Inline image bytes changed");
  }
  if(files!=1 || SaveInlineTableImages(saved,directory)!=saved)
    throw std::runtime_error("Inline table image persistence is not idempotent");
  // Large real table crops must not consume a stack frame per base64 byte.
  const auto large_uri=std::string("data:image/jpg;base64,")+std::string(1024*1024,'A');
  const auto large_name="ba760709ed71e589bdcae5fe07d3367ddffd954f50adf41b69a0e261109d9d14.jpg";
  const auto large_html="<img src=\""+large_uri+"\"/>";
  if(SaveInlineTableImages(large_html,directory)!=std::string("<img src=\"images/")+large_name+"\"/>")
    throw std::runtime_error("Large inline image URI or filename changed");
  std::ifstream large_input(image_directory/large_name,std::ios::binary);
  const std::string large_bytes((std::istreambuf_iterator<char>(large_input)),{});
  if(large_bytes!=std::string(3*1024*1024/4,'\0'))
    throw std::runtime_error("Large inline image payload changed");
  const std::string invalid="<img src=\"data:image/jpg;base64,?\"/>";
  const auto mixed=invalid+html+"<img src=\"data:image/jpg;base64,\"/>";
  if(SaveInlineTableImages(mixed,directory)!=invalid+saved+"<img src=\"data:image/jpg;base64,\"/>")
    throw std::runtime_error("Inline image parsing changed invalid or adjacent attributes");
  std::filesystem::remove_all(directory);
  std::cout<<fixture["cases"].size()<<" synthetic inline-table cases; "<<differences<<" differences\n";
  return differences?1:0;
}
