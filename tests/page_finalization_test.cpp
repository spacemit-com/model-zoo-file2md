#include "pipeline/document_pipeline.hpp"
#include "render/markdown_renderer.hpp"

#include <iostream>
#include <fstream>
#include <stdexcept>

namespace {
file2md::DocumentBlock Block(const char *type, float top, const char *text) {
  file2md::DocumentBlock result;
  result.type = type;
  result.bbox = {100, top, 900, top + 30};
  result.text = text;
  return result;
}
} // namespace

int main() {
  std::ifstream table_file(FILE2MD_TABLE_HTML_GOLDENS);
  if(!table_file)throw std::runtime_error("Python table HTML fixtures are missing");
  nlohmann::json tables;table_file>>tables;
  for(const auto &item:tables) {
    file2md::DocumentIR doc;doc.pages.resize(1);doc.pages[0].reference_layout=true;
    auto table=Block("table",100,"");table.table_markdown=item["input"].get<std::string>();
    doc.pages[0].blocks.push_back(std::move(table));
    if(file2md::MarkdownRenderer().Render(doc)!=item["expected"].get<std::string>())
      throw std::runtime_error("Table equation formatting differs from Python: "+item.dump());
  }
  std::ifstream sequences_file(FILE2MD_FORMULA_SEQUENCE_GOLDENS);
  if(!sequences_file)throw std::runtime_error("Python formula sequence fixtures are missing");
  nlohmann::json sequences;sequences_file>>sequences;
  for(const auto &item:sequences) {
    file2md::DocumentIR doc;doc.pages.resize(1);auto &page=doc.pages[0];page.reference_layout=true;
    for(const auto &input:item["blocks"]) {
      auto b=Block(input["type"].get<std::string>().c_str(),100,input["text"].get<std::string>().c_str());
      b.order=page.blocks.size();b.latex=input["latex"].get<std::string>();page.blocks.push_back(std::move(b));
    }
    file2md::OptimizeReferenceFormulaNumbers(page);
    if(file2md::MarkdownRenderer().Render(doc)!=item["expected"].get<std::string>())
      throw std::runtime_error("Formula sequence differs from Python: "+item["sequence"].get<std::string>());
  }
  std::ifstream tags_file(FILE2MD_FORMULA_TAG_GOLDENS);
  if(!tags_file)throw std::runtime_error("Python formula tag fixtures are missing");
  nlohmann::json tags;tags_file>>tags;
  for(const auto &item:tags) {
    file2md::DocumentIR doc;doc.pages.resize(1);doc.pages[0].reference_layout=true;
    auto equation=Block("display_formula",100,"");equation.latex="x";
    equation.formula_number=item["input"].get<std::string>();doc.pages[0].blocks={equation};
    const auto expected="$$\nx\\tag{"+item["expected"].get<std::string>()+"}\n$$";
    if(file2md::MarkdownRenderer().Render(doc)!=expected)
      throw std::runtime_error("Formula tag formatting differs from Python for "+equation.formula_number);
  }
  // These are ordinary body paragraphs, not footer detections. Their wording
  // and position must not cause content loss on the first page.
  const char *paragraphs[] = {
      "The University Hospital Department reviewed the study protocol.",
      "For the benchmark, the literal e-mail: field is part of the input.",
      "Correspondence and requests are included in the archival data."};
  for (int page_index : {0, 1}) {
    file2md::PageIR page;
    page.index = page_index;
    page.width = page.height = 1000;
    page.blocks.push_back(Block("header", 10, "Running header"));
    for (int i = 0; i < 3; ++i)
      page.blocks.push_back(Block("text", 700 + i * 80, paragraphs[i]));
    page.blocks.push_back(Block("footer", 960, "Running footer"));
    file2md::FinalizePageBlocks(page);
    if (page.blocks.size() != 3)
      throw std::runtime_error("ordinary body paragraphs disappeared during page finalization");
    for (int i = 0; i < 3; ++i)
      if (page.blocks[i].text != paragraphs[i] || page.blocks[i].order != i)
        throw std::runtime_error("body content or reading order changed");
    file2md::DocumentIR document;
    document.pages.push_back(std::move(page));
    const auto markdown = file2md::MarkdownRenderer().Render(document);
    for (const auto *paragraph : paragraphs)
      if (markdown.find(paragraph) == std::string::npos)
        throw std::runtime_error("body paragraph missing from Markdown");
    if (markdown.find("Running header") != std::string::npos ||
        markdown.find("Running footer") != std::string::npos)
      throw std::runtime_error("running page regions leaked into Markdown");
  }
  std::cout << "Page finalization preserves body text\n";
}
