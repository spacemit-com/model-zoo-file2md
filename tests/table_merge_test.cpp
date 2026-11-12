#include "pipeline/table_merge.hpp"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
using json=nlohmann::json;

file2md::DocumentBlock Block(const json &spec) {
  file2md::DocumentBlock b;
  if(spec.contains("text")){b.type="text";b.text=spec["text"];return b;}
  const float width=spec.value("width",100.f);b.type="table";b.bbox={0,0,width,100};
  if(!spec["caption"].is_null()) {
    file2md::DocumentBlock child;child.type="figure_title";child.text=spec["caption"];
    child.bbox={0,spec.value("below",false)?110.f:0.f,width,spec.value("below",false)?120.f:9.f};
    b.visual_children.push_back(std::move(child));
  }
  file2md::DocumentBlock body;body.type="table";body.bbox={0,10,width,100};body.table_markdown=spec["html"];
  b.visual_children.push_back(std::move(body));
  for(const auto &text:spec["footnotes"]) {file2md::DocumentBlock child;child.type="vision_footnote";child.text=text;b.visual_children.push_back(std::move(child));}
  return b;
}
json Output(const file2md::DocumentIR &doc) {
  auto out=json::array();
  for(const auto &page:doc.pages) {
    auto rows=json::array();
    for(const auto &block:page.blocks) {
      if(block.type=="text"){rows.push_back({{"text",block.text}});continue;}
      std::string html=block.table_markdown;auto captions=json::array(),footnotes=json::array();
      for(const auto &child:block.visual_children) {
        if(child.type=="table")html=child.table_markdown;
        else if(child.type=="figure_title")captions.push_back(child.text);
        else if(child.type=="vision_footnote")footnotes.push_back(child.text);
      }
      rows.push_back({{"html",html},{"captions",captions},{"footnotes",footnotes}});
    }
    out.push_back(rows);
  }
  return out;
}
int main() {
  json fixtures;std::ifstream(FILE2MD_TABLE_MERGE_GOLDENS)>>fixtures;size_t index=0;
  for(const auto &test:fixtures.at("continuations"))
    if(file2md::IsTableContinuationText(test.at("text"))!=test.at("expected").get<bool>())
      throw std::runtime_error("Continuation caption differs from Python: "+test.dump());
  for(const auto &test:fixtures.at("cases")) {
    file2md::DocumentIR document;
    for(const auto &specs:test.at("input")) {
      file2md::PageIR page;page.index=int(document.pages.size());page.reference_layout=true;
      for(const auto &spec:specs)page.blocks.push_back(Block(spec));
      document.pages.push_back(std::move(page));
    }
    file2md::MergeReferenceTables(document);const auto actual=Output(document);
    if(actual!=test.at("expected")) {
      std::cerr<<"Table merger differs from Python case "<<index<<"\nExpected: "<<test.at("expected").dump()<<"\nActual: "<<actual.dump()<<"\n";
      return 1;
    }
    ++index;
  }
  std::cout<<index<<" independent Python table-merge cases passed\n";
  for(const auto &test:fixtures.at("ordering_cases")) {
    file2md::DocumentIR document;
    for(const auto &specs:test.at("input")) {
      file2md::PageIR page;page.reference_layout=true;
      for(const auto &spec:specs)page.blocks.push_back(Block(spec));
      auto &children=page.blocks.front().visual_children;
      for(size_t i=0;i<children.size();++i)children[i].order=static_cast<int>(i);
      if(document.pages.empty()) {
        children[0].order=test.at("body_order").get<int>()-1;
        children[1].order=test.at("body_order");
      }
      document.pages.push_back(std::move(page));
    }
    file2md::MergeReferenceTables(document);
    auto actual=json::array();
    for(const auto &child:document.pages.front().blocks.front().visual_children)
      if(child.type=="vision_footnote")actual.push_back(child.order);
    if(actual!=test.at("expected_footnote_orders"))
      throw std::runtime_error("Moved table footnote order differs from Python: "+test.dump());
  }
  std::cout<<fixtures.at("ordering_cases").size()<<" independent Python cross-page footnote-order cases passed\n";
}
