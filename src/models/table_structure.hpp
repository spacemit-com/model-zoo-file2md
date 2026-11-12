#pragma once
#include <array>
#include <string>
#include <vector>
#include <utility>

namespace file2md {
using TableBox = std::array<double, 4>;
struct TableText { TableBox bbox; std::string text; double score = 0; };
struct TableCell { TableBox bbox; double score = 0; std::vector<TableText> texts; };

// Private RT-DETR postprocessing, in the scale=1 table coordinate system.
void MatchTableText(std::vector<TableCell> &cells, const std::vector<TableText> &texts);
std::string RenderTableCells(const std::vector<TableCell> &cells);
std::string EscapeTableText(const std::string &text);
std::pair<size_t,size_t> TableHtmlOcrCoverage(const std::string &html,
                                          const std::vector<TableText> &texts);
} // namespace file2md
