#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "file2md_types.hpp"

namespace file2md::flowchart {

enum class NodeShape { Rectangle, Rounded, Diamond, Circle, Parallelogram, Hexagon, Trapezoid, Unknown };
enum class ArrowType { Solid, Dashed, Thick, Dotted };

struct Node { std::string id; NodeShape shape=NodeShape::Rectangle; BBox bbox; std::string text; float text_confidence=0; };
struct Edge { std::string from_node; std::string to_node; ArrowType arrow_type=ArrowType::Solid; std::string label; float confidence=1; std::string kind="main"; bool uncertain=false; };
struct Polyline { std::vector<cv::Point2f> points; cv::Point2f First() const; cv::Point2f Last() const; float Length() const; };
class Graph;
BBox DecodeFlowchartNodeBox(const std::array<float,4>& box, double scale,
                           int left, int top, int width, int height);
std::vector<Node> PrepareFlowchartNodes(std::vector<Node> nodes);
void AssignFlowchartWords(std::vector<Node>& nodes, const std::vector<TextLine>& words);
std::string CleanFlowchartText(const std::string& text);
cv::Point2f NodeCenter(const Node& node);
bool NeedsFlowchartInference(const Graph& graph);

class Graph {
public:
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::string direction="TD";
    std::string ToMermaid() const;
    bool Validate(std::vector<std::string>* errors=nullptr) const;
};

using LabelFn = std::function<std::string(const Node&, const Node&, const std::string&)>;
std::vector<Polyline> RecoverPolylines(const std::vector<std::array<float,4>>& lines, const std::vector<Node>& nodes, int width, int height);
Graph BuildGraphFromPolylines(const std::vector<Node>& nodes, const std::vector<Polyline>& polylines, const std::vector<BBox>& arrowheads, int width, int height, const LabelFn& label_fn={});
void InferMissingConnections(Graph& graph);
bool ValidateMermaidSyntax(const std::string& code, std::vector<std::string>* errors=nullptr);
bool ValidateFlowchartQuality(const Graph& graph, std::vector<std::string>* errors=nullptr);
std::string SanitizeMermaidText(const std::string& text);

}
