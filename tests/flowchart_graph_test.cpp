#include "models/flowchart_graph.hpp"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>
#include <nlohmann/json.hpp>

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
    // The Python integration accepts disconnected components when the node,
    // edge and text counts pass; connectivity is an advisory validator warning.
    assert(ValidateFlowchartQuality(fragmented));

    Graph missing_text = graph;
    for (auto& node : missing_text.nodes) node.text.clear();
    assert(!ValidateFlowchartQuality(missing_text));

#ifdef FILE2MD_FLOWCHART_GOLDENS
    using nlohmann::json;
    json fixture;std::ifstream(FILE2MD_FLOWCHART_GOLDENS)>>fixture;
    for(const auto &test:fixture.at("node_decode_cases")) {
        const auto &v=test["raw"];
        const auto box=DecodeFlowchartNodeBox({v[0],v[1],v[2],v[3]},test["scale"],
            test["left"],test["top"],test["width"],test["height"]);
        if(json({box.x1,box.y1,box.x2,box.y2})!=test["expected"]) {
            std::cerr<<"Float32 detector coordinate decoding differs from Python\n";std::abort();
        }
    }
    for(const auto &test:fixture["cases"]) {
        auto fail=[&](const char *stage){std::cerr<<test["name"]<<": "<<stage<<" differs from Python\n";std::abort();};
        std::vector<Node> input;
        for(const auto &d:test["detections"]) {
            const auto &b=d["bbox"];Node node;node.bbox={b[0],b[1],b[2],b[3]};
            node.shape=d["class_id"]==3?NodeShape::Diamond:d["class_id"]==4?NodeShape::Rounded:NodeShape::Rectangle;
            input.push_back(std::move(node));
        }
        auto actual=PrepareFlowchartNodes(std::move(input));
        std::vector<file2md::TextLine> words;
        for(const auto &w:test["words"]){const auto &b=w[2];words.push_back({w[0],w[1],{b[0],b[1],b[2],b[3]}});}
        AssignFlowchartWords(actual,words);
        json actual_nodes=json::array();
        for(const auto &n:actual)actual_nodes.push_back({{"id",n.id},{"shape",int(n.shape)},{"bbox",{n.bbox.x1,n.bbox.y1,n.bbox.x2,n.bbox.y2}},{"text",n.text}});
        if(actual_nodes!=test["nodes"])fail("node sorting, geometry or word assignment");
        std::vector<std::array<float,4>> segments;
        for(const auto &v:test["lines"])segments.push_back({v[0],v[1],v[2],v[3]});
        const auto recovered=RecoverPolylines(segments,actual,test["width"],test["height"]);
        json actual_lines=json::array();for(const auto &line:recovered){json points=json::array();for(const auto &p:line.points)points.push_back({p.x,p.y});actual_lines.push_back(points);}
        if(actual_lines!=test["polylines"])fail("polyline recovery");
        std::vector<file2md::BBox> arrowheads;
        for(const auto &v:test["heads"]){const auto &b=v["bbox"];arrowheads.push_back({b[0],b[1],b[2],b[3]});}
        auto result=BuildGraphFromPolylines(actual,recovered,arrowheads,test["width"],test["height"]);
        if(NeedsFlowchartInference(result))InferMissingConnections(result);
        if(result.ToMermaid()!=test["expected_mermaid"]) {
            std::cerr<<"expected:\n"<<test["expected_mermaid"].get<std::string>()<<"\nactual:\n"<<result.ToMermaid()<<"\n";fail("topology or Mermaid");
        }
        if(ValidateFlowchartQuality(result)!=test["accepted"].get<bool>())fail("acceptance");
    }
#endif
    return 0;
}
