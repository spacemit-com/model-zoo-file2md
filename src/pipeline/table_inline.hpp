#pragma once
#include "file2md_types.hpp"
#include <map>

namespace file2md {
struct TableInlineObject {
  int region_order = 0;
  int table_order = 0;
  bool formula = false;
  BBox mask_bbox;
  TextLine token;
};
std::vector<TableInlineObject> ExtractReferenceTableInlineObjects(
    const cv::Mat &rgb, std::vector<LayoutRegion> &regions,
    const std::map<int,std::string> &formula_values, bool formula_enable);
}
