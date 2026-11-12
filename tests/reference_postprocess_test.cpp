#include "models/layout_postprocess.hpp"
#include "models/table_structure.hpp"
#include "models/image_preprocess.hpp"
#include "models/reference_argsort.hpp"
#include <fstream>
#include "render/image_writer.hpp"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <unistd.h>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
using nlohmann::json;
int main() {
  json crop_cases;
  std::ifstream(std::filesystem::path(FILE2MD_POSTPROCESS_GOLDENS).parent_path()/"image-crop-coordinates.json")>>crop_cases;
  const auto crop_dir=std::filesystem::temp_directory_path()/("file2md-crop-test-"+std::to_string(getpid()));
  cv::Mat rgb(400,512,CV_8UC3);
  for(int y=0;y<rgb.rows;++y)for(int x=0;x<rgb.cols;++x)for(int c=0;c<3;++c)rgb.at<cv::Vec3b>(y,x)[c]=(x*37+y*19+c*73+x*y*11)%256;
  for(const auto &test:crop_cases) {
    const double scale=test["scale"];const auto b=test["box"].get<std::array<int,4>>();
    file2md::BBox bbox{float(b[0]*scale),float(b[1]*scale),float(b[2]*scale),float(b[3]*scale)};
    const auto name=file2md::WriteReferenceImage(rgb,bbox,scale,0,"image",crop_dir);
    if(name!=test["expected"].get<std::string>())throw std::runtime_error("Image filename differs from Python integral coordinates: "+test.dump());
    const auto crop=cv::imread((crop_dir/name).string());
    if(crop.cols!=test["width"].get<int>() || crop.rows!=test["height"].get<int>())throw std::runtime_error("Image crop extent differs from installed Python");
  }
  std::filesystem::remove_all(crop_dir);
  json fixture;std::ifstream(FILE2MD_POSTPROCESS_GOLDENS)>>fixture;
  size_t i=0;
  size_t failures=0;
  for(const auto &test:fixture.at("coverage")) {
    std::vector<file2md::TableText> texts;
    for(const auto &item:test.at("texts"))texts.push_back({{},item[0],item[1]});
    const auto actual=file2md::TableHtmlOcrCoverage(test.at("html"),texts);
    if(actual!=std::make_pair(test.at("expected")[0].get<size_t>(),test.at("expected")[1].get<size_t>()))
      throw std::runtime_error("Table OCR coverage differs from Python: "+test.dump());
  }
  for(const auto &test:fixture.at("layout")) {
    std::vector<file2md::LayoutRegion> input;
    for(const auto &b:test.at("input")){const auto &v=b.at("bbox");input.push_back({b.at("cls_id"),b.at("label"),b.at("score"),{v[0],v[1],v[2],v[3]},int(input.size())});}
    const auto output=file2md::PostProcessLayout(input,1000,1000);json actual=json::array();
    for(const auto &b:output)actual.push_back({{"cls_id",b.class_id},{"label",b.label},{"bbox",{b.bbox.x1,b.bbox.y1,b.bbox.x2,b.bbox.y2}},{"index",b.order+1}});
    json expected=test.at("expected");for(auto &b:expected)b.erase("score");
    if(actual!=expected){if(failures<5)std::cerr<<"layout case "<<i<<"\nactual="<<actual.dump()<<"\nexpected="<<expected.dump()<<"\n";++failures;}++i;
  }
  i=0;
  for(const auto &test:fixture.at("tables")) {
    std::vector<file2md::TableCell> cells;std::vector<file2md::TableText> texts;
    for(const auto &b:test.at("cells"))cells.push_back({b.at("bbox").get<file2md::TableBox>(),b.at("score"),{}});
    for(const auto &b:test.at("texts"))texts.push_back({b.at("bbox").get<file2md::TableBox>(),b.at("text"),b.at("score")});
    file2md::MatchTableText(cells,texts);
    if(file2md::RenderTableCells(cells)!=test.at("html").get<std::string>()){if(failures<5)std::cerr<<"table case "<<i<<"\nactual="<<file2md::RenderTableCells(cells)<<"\nexpected="<<test.at("html")<<"\n";++failures;}++i;
  }
  for(const auto &test:fixture.at("resize")) {
    int w=test.at("width"),h=test.at("height");cv::Mat source(h,w,CV_8UC3);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)for(int c=0;c<3;++c)source.at<cv::Vec3b>(y,x)[c]=(x*37+y*19+c*73+x*y*11)%256;
    const auto image=file2md::ResizeBilinearRgb(source,{test.at("target_width"),test.at("target_height")});
    uint64_t hash=14695981039346656037ULL;for(int y=0;y<image.rows;++y)for(int x=0;x<image.cols*3;++x){hash^=image.ptr<unsigned char>(y)[x];hash*=1099511628211ULL;}
    if(hash!=test.at("hash").get<uint64_t>())throw std::runtime_error("bilinear resize "+test.dump());
  }
  for(const auto &test:fixture.at("sort"))if(file2md::ReferenceArgSort(test.at("values").get<std::vector<int>>())!=test.at("expected").get<std::vector<int>>())throw std::runtime_error("NumPy scalar argsort mismatch");
  if(failures){std::cerr<<failures<<" oracle failures\n";return 1;}
  std::cout<<"Layout, table, Pillow bilinear and NumPy argsort match Python goldens\n";
}
