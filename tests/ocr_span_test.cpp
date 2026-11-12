#include "models/ocr_geometry.hpp"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <cmath>
#include <filesystem>

int main() {
#ifdef FILE2MD_BOXPOINTS_GOLDENS
  nlohmann::json corner_cases;std::ifstream(FILE2MD_BOXPOINTS_GOLDENS)>>corner_cases;
  for(const auto &test:corner_cases) {
    const cv::RotatedRect rect({test["center"][0],test["center"][1]},
                              {test["size"][0],test["size"][1]},test["angle"]);
    const auto actual=file2md::ReferenceRotatedRectPoints(rect);
    for(size_t i=0;i<actual.size();++i)
      if(actual[i].x!=test["points"][i][0].get<float>() ||
         actual[i].y!=test["points"][i][1].get<float>())
        throw std::runtime_error("OpenCV corner arithmetic differs from board Python: "+test.dump());
  }
#endif
#ifdef FILE2MD_MINRECT_GOLDENS
  nlohmann::json contours;std::ifstream(FILE2MD_MINRECT_GOLDENS)>>contours;
  for(const auto &test:contours) {
    std::vector<cv::Point> points;
    for(const auto &point:test["points"])points.emplace_back(point[0],point[1]);
    const auto rect=file2md::ReferenceMinimumAreaRect(points);
    const nlohmann::json actual={{rect.center.x,rect.center.y},{rect.size.width,rect.size.height},rect.angle};
    if(actual!=test["expected"])throw std::runtime_error("OpenCV minimum rectangle rounding differs from Python");
  }
#endif
  // Real en-13 DB quad: the top-right and bottom-right x coordinates differ.
  const std::array<cv::Point2f,4> skewed{{{15,43},{215,44},{214,70},{15,68}}};
  const auto horizontal=file2md::MergeHorizontalTextBoxes({file2md::HorizontalTextQuadBBox(skewed)});
  if(horizontal.size()!=1 || horizontal.front().x2!=215)
    throw std::runtime_error("Python points_to_bbox must use the top-right x for horizontal merging");
  nlohmann::json maps;
  nlohmann::json order_cases;
  std::ifstream(FILE2MD_OCR_QUAD_ORDER_GOLDENS)>>order_cases;
  for(const auto &test:order_cases.at("cases")) {
    std::array<cv::Point2f,4> input;for(size_t i=0;i<input.size();++i)input[i]={test["input"][i][0],test["input"][i][1]};
    const auto ordered=file2md::OrderOcrDetectorQuad(input);
    for(size_t i=0;i<ordered.size();++i)if(nlohmann::json({ordered[i].x,ordered[i].y})!=test["expected"][i])
      throw std::runtime_error("Rounded OCR detector point order differs from Python");
  }
  for(const auto &test:order_cases.at("db_map_cases"))
    if(file2md::MapOcrDbCoordinate(test["coordinate"],test["map_extent"],test["image_extent"])!=test["expected"].get<float>())
      throw std::runtime_error("DB scaling must precede ordering and final detector clipping");
  std::ifstream(std::filesystem::path(FILE2MD_OCR_SPAN_GOLDENS).parent_path()/"db-map.json")>>maps;
  for(const auto &test:maps) {
    const float actual=file2md::MapOcrCoordinate(test["coordinate"],test["map_extent"],test["image_extent"]);
    if(actual!=test["expected"].get<float>())
      throw std::runtime_error("NumPy DB coordinate rescaling differs: "+test.dump()+" actual="+std::to_string(actual));
  }
  const std::vector<cv::Point2f> observed={{105,2},{107,6},{109,17},{109,20},
      {107,24},{103,25},{58,34},{55,34},{52,32},{50,28},{48,17},{48,14},
      {50,10},{54,9},{99,0},{102,0}};
  const auto observed_quad=file2md::MinimumAreaQuad(observed);
  if(std::nearbyint(observed_quad[0].y)!=11)
    throw std::runtime_error("Observed zh-07 DB corner must round to 11 as in OpenCV 5");
  nlohmann::json rotations;std::ifstream(FILE2MD_ROTATED_RECT_GOLDENS)>>rotations;
  for(const auto &test:rotations) {
    const cv::RotatedRect rect({test["center"][0],test["center"][1]},
                              {test["size"][0],test["size"][1]},test["angle"]);
    const auto actual=file2md::ReferenceRotatedRectPoints(rect);
    for(int i=0;i<4;++i)
      if(std::abs(actual[i].x-test["points"][i][0].get<float>())>0.0005f ||
         std::abs(actual[i].y-test["points"][i][1].get<float>())>0.0005f ||
         std::nearbyint(actual[i].x)!=std::nearbyint(test["points"][i][0].get<float>()) ||
         std::nearbyint(actual[i].y)!=std::nearbyint(test["points"][i][1].get<float>()))
        throw std::runtime_error("OpenCV 5 rectangle corner differs at "+std::to_string(i)+
            " actual="+nlohmann::json({actual[i].x,actual[i].y}).dump()+" expected="+test.dump());
  }
  nlohmann::json fixtures;std::ifstream(FILE2MD_OCR_SPAN_GOLDENS)>>fixtures;
  for(const auto &test:fixtures) {
    std::vector<std::array<cv::Point2f,4>> quads;
    std::vector<file2md::BBox> formulas;
    for(const auto &q:test["quads"]) {
      std::array<cv::Point2f,4> quad;
      for(int i=0;i<4;++i)quad[i]={q[i][0],q[i][1]};
      quads.push_back(quad);
    }
    for(const auto &b:test["formulas"])formulas.push_back({b[0],b[1],b[2],b[3]});
    const auto split=file2md::SplitTextQuadsAtFormulas(quads,formulas);
    if(split.size()!=test["split"].size())throw std::runtime_error("OCR formula split count differs");
    nlohmann::json boxes=nlohmann::json::array();
    for(size_t i=0;i<split.size();++i) {
      for(int j=0;j<4;++j)
        if(split[i][j].x!=test["split"][i][j][0] || split[i][j].y!=test["split"][i][j][1])
          throw std::runtime_error("OCR formula split geometry differs");
      if(split[i][2].x-split[i][0].x<3)continue;
      const auto b=file2md::TextQuadBBox(split[i],15,23);
      boxes.push_back({b.x1,b.y1,b.x2,b.y2});
    }
    if(boxes!=test["boxes"])throw std::runtime_error("OCR published boxes differ");
  }
  std::cout<<fixtures.size()<<" Python OCR geometry cases passed\n";
}
