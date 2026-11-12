#pragma once
#include "file2md_types.hpp"
#include <vector>
namespace file2md {
// Private, model-independent layout repairs shared with the oracle tests.
std::vector<LayoutRegion> PostProcessLayout(std::vector<LayoutRegion> regions,int width,int height);
}
