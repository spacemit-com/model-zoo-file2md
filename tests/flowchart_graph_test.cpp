#include "models/flowchart_graph.hpp"

#include <algorithm>
#include <cassert>
#include <string>

using namespace file2md::flowchart;

namespace {
Node MakeNode(const char* id, NodeShape shape, float y) {
    return {id, shape, {40, y, 80, y + 20}, id, 1.0f};
}
Polyline Path(std::initializer_list<cv::Point2f> points) {
    Polyline value;
    value.points.assign(points);
    return value;
}
bool HasEdge(const Graph& graph, const std::string& from, const std::string& to) {
    return std::any_of(graph.edges.begin(), graph.edges.end(), [&](const Edge& edge) {
        return edge.from_node == from && edge.to_node == to;
    });
}
}

int main() {
    std::vector<Node> nodes{
        MakeNode("n0", NodeShape::Rectangle, 0),
        MakeNode("n1", NodeShape::Rectangle, 40),
        MakeNode("n2", NodeShape::Diamond, 80),
        MakeNode("n3", NodeShape::Rectangle, 120),
    };
    std::vector<Polyline> paths{
        Path({{60, 40}, {60, 20}}),
        Path({{60, 40}, {20, 40}, {20, 90}, {40, 90}}),
        Path({{60, 80}, {60, 60}}),
        Path({{60, 120}, {60, 100}}),
    };
    std::vector<file2md::BBox> heads{
        {58, 38, 62, 42},
        {59, 39, 63, 43},
        {58, 78, 62, 82},
        {58, 118, 62, 122},
    };
    auto graph = BuildGraphFromPolylines(
        nodes, paths, heads, 120, 160,
        [](const Node& source, const Node& target, const std::string& kind) {
            if (source.id == "n2" && target.id == "n1" && kind == "loop") return std::string("N");
            if (source.id == "n2" && target.id == "n3") return std::string("Y");
            return std::string();
        });

    assert(HasEdge(graph, "n0", "n1"));
    assert(HasEdge(graph, "n1", "n2"));
    assert(HasEdge(graph, "n2", "n3"));
    assert(HasEdge(graph, "n2", "n1"));
    const auto mermaid = graph.ToMermaid();
    assert(mermaid.find("node_n2 -->|\"Y\"| node_n3") != std::string::npos);
    assert(mermaid.find("node_n2 -->|\"N\"| node_n1") != std::string::npos);
    assert(mermaid.find("node_n2 -->|\"Y\"| node_n3") < mermaid.find("node_n2 -->|\"N\"| node_n1"));
    assert(ValidateFlowchartQuality(graph));

    Graph fragmented;
    for (int i = 0; i < 6; ++i) {
        const auto id = "f" + std::to_string(i);
        fragmented.nodes.push_back(MakeNode(id.c_str(), NodeShape::Rectangle, i * 40.0f));
    }
    fragmented.edges = {
        {"f0", "f1"}, {"f1", "f2"},
        {"f3", "f4"}, {"f4", "f5"},
    };
    assert(!ValidateFlowchartQuality(fragmented));

    Graph missing_text = graph;
    for (auto& node : missing_text.nodes) node.text.clear();
    assert(!ValidateFlowchartQuality(missing_text));
    return 0;
}
