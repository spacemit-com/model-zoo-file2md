#include "pipeline/native_text.hpp"
#include "render/markdown_renderer.hpp"
#include "models/code_language.hpp"
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
using namespace file2md;
using Json=nlohmann::json;
namespace {
BBox Box(const Json &j){return {j[0],j[1],j[2],j[3]};}
std::vector<TextLine> Lines(const Json &items) {
  std::vector<TextLine> lines;
  for(const auto &item:items) {
    TextLine line;line.bbox=Box(item["bbox"]);
    for(const auto &span:item["spans"]) {
      const auto text=span["content"].get<std::string>();
      line.fragments.push_back({text,Box(span["bbox"]),span["type"]});line.text+=text;
      if(span.contains("marker")) {
        auto &pending=line.fragments.back().post_ocr;pending=std::make_shared<NativePostOcr>();
        pending->crop=cv::Mat(2,2,CV_8UC3,cv::Scalar::all(span["marker"].get<int>()));
        pending->fallback_text=span.value("_post_ocr_fallback_content",std::string{});
      }
    }
    lines.push_back(std::move(line));
  }
  return lines;
}
Json Load(const char *path) {
  std::ifstream file(path);if(!file)throw std::runtime_error("Missing logic oracle fixture");
  Json data;file>>data;return data;
}
DocumentBlock VisualBlock(const Json &input) {
  DocumentBlock block;block.type=input["type"];block.order=input.value("order",0);
  block.image_path=input.value("image_path",std::string{});
  block.mermaid=input.value("mermaid",std::string{});
  block.table_markdown=input.value("html",std::string{});
  block.text=input.value("text",std::string{});
  if(input.contains("lines"))AssembleTextParagraph(block,Lines(input["lines"]),600);
  if(input.contains("blocks"))for(const auto &child:input["blocks"])
    block.visual_children.push_back(VisualBlock(child));
  return block;
}
}
int main() {
  size_t failures=0,count=0;
  for(const auto &test:Load(FILE2MD_PARAGRAPH_LOGIC_GOLDENS)) {
    const auto &input=test["input"];DocumentBlock block;
    block.type=input["type"]=="index"?"content":"text";block.bbox=Box(input["bbox"]);
    AssembleTextParagraph(block,Lines(input["lines"]),input["page_size"][0]);
    std::vector<bool> starts;for(const auto &line:block.source_lines)starts.push_back(line.list_start);
    if(block.text!=test["expected"].get<std::string>() || starts!=test["starts"].get<std::vector<bool>>()) {
      ++failures;std::cerr<<"Paragraph logic mismatch at case "<<count<<"\n";
      if(failures<=3)std::cerr<<Json({{"expected",test["expected"]},{"actual",block.text},{"expected_starts",test["starts"]},{"actual_starts",starts}}).dump()<<"\n";
    }
    ++count;
  }
  std::cout<<count<<" paragraph cases; "<<failures<<" differences\n";
  if(failures)throw std::runtime_error("Paragraph rules differ from the Python oracle");
  count=0;
  for(const auto &test:Load(FILE2MD_PARAGRAPH_GROUP_GOLDENS)) {
    DocumentIR doc;doc.pages.resize(test["pages"].size());
    for(size_t p=0;p<doc.pages.size();++p) {
      auto &page=doc.pages[p];const auto &input=test["pages"][p];
      page.index=input["index"];page.width=input["size"][0];
      for(const auto &item:input["blocks"]) {
        DocumentBlock block;block.type=item["type"]=="index"?"content":item["type"].get<std::string>();
        block.bbox=Box(item["bbox"]);
        if(item.contains("expected"))AssembleTextParagraph(block,Lines(item["lines"]),page.width);
        page.blocks.push_back(std::move(block));
      }
    }
    FinishReferenceParagraphs(doc);
    for(size_t p=0;p<doc.pages.size();++p)for(size_t b=0;b<doc.pages[p].blocks.size();++b) {
      const auto &expected=test["pages"][p]["blocks"][b];if(!expected.contains("expected"))continue;
      const auto &block=doc.pages[p].blocks[b];
      const auto kind=expected["expected_type"]=="index"?"content":expected["expected_type"].get<std::string>();
      if(block.text!=expected["expected"].get<std::string>() ||
          block.source_lines.size()!=expected["expected_line_count"].get<size_t>() || block.type!=kind) {
        std::cerr<<Json({{"case",test["id"]},{"page",p},{"block",b},{"expected_type",kind},{"actual_type",block.type},
          {"expected",expected["expected"]},{"actual",block.text},{"expected_lines",expected["expected_line_count"]},{"actual_lines",block.source_lines.size()}}).dump()<<"\n";
        throw std::runtime_error("Paragraph grouping differs from Python at "+test["id"].get<std::string>());
      }
      ++count;
    }
  }
  std::cout<<count<<" paragraphs in grouping/merging oracle cases passed\n";
  count=0;
  for(const auto &test:Load(FILE2MD_MARGIN_LOGIC_GOLDENS)) {
    DocumentIR document;
    for(const auto &input:test["pages"]) {
      PageIR page;page.index=input["page_idx"];page.reference_scale=input["scale"];
      page.reference_height=input["page_size"][1];page.height=int(page.reference_height*page.reference_scale);
      for(const auto &item:input["para_blocks"]) {
        DocumentBlock block;block.type=item["type"];block.text=item["id"];
        const auto box=Box(item["bbox"]);const auto s=page.reference_scale;
        block.bbox={float(box.x1*s),float(box.y1*s),float(box.x2*s),float(box.y2*s)};
        block.source_lines=Lines(item["lines"]);page.blocks.push_back(std::move(block));
      }
      document.pages.push_back(std::move(page));
    }
    RemoveReferenceHeaderFooterDuplicates(document);Json actual=Json::array();
    for(const auto &page:document.pages) {
      Json ids=Json::array();for(const auto &block:page.blocks)ids.push_back(block.text);
      actual.push_back(std::move(ids));
    }
    if(actual!=test["expected"])throw std::runtime_error("Repeated page-margin filter differs at "+test["id"].dump());
    ++count;
  }
  std::cout<<count<<" repeated page-margin cases passed\n";
  const auto post=Load(FILE2MD_POSTOCR_LOGIC_GOLDENS);
  DocumentIR pending;pending.pages.resize(post["pages"].size());
  auto build=[](const auto &self,const Json &item)->DocumentBlock {
    DocumentBlock block;block.type=item["type"];
    if(item.contains("blocks"))for(const auto &child:item["blocks"])block.visual_children.push_back(self(self,child));
    if(item.contains("lines"))AssembleTextParagraph(block,Lines(item["lines"]),600);
    return block;
  };
  for(size_t p=0;p<pending.pages.size();++p) {
    auto &page=pending.pages[p];page.width=600;
    // Discarded blocks can precede body blocks in layout reading order.
    for(const auto &key:{"discarded_blocks","preproc_blocks"})for(const auto &item:post["pages"][p][key])
      page.blocks.push_back(build(build,item));
  }
  if(!HasNativePostOcr(pending))throw std::runtime_error("Pending post-OCR spans were dropped");
  const auto crops=NativePostOcrCrops(pending);std::vector<int> order;
  for(const auto &crop:crops)order.push_back(crop.at<cv::Vec3b>(0,0)[0]);
  if(order!=post["order"].get<std::vector<int>>())throw std::runtime_error("Document post-OCR order differs from Python");
  std::vector<std::pair<std::string,float>> predictions;
  for(const auto &value:post["predictions"])predictions.emplace_back(value[0],value[1]);
  ApplyNativePostOcrResults(pending,predictions);
  if(HasNativePostOcr(pending))throw std::runtime_error("Post-OCR crops were retained after completion");
  std::map<int,Json> expected_by_marker;
  for(const auto &item:post["expected"])expected_by_marker[item["markers"][0]]=item;
  auto verify=[&](const auto &self,const DocumentBlock &block)->void {
    for(const auto &child:block.visual_children)self(self,child);
    if(block.source_lines.empty())return;
    std::vector<std::string> contents;
    for(const auto &line:block.source_lines)for(const auto &span:line.fragments)contents.push_back(span.text);
    const int marker=block.source_lines[0].fragments[0].bbox.x1/10;
    const auto &expected=expected_by_marker.at(marker);
    if(contents!=expected["contents"].get<std::vector<std::string>>() || block.text!=expected["text"].get<std::string>())
      throw std::runtime_error("Post-OCR restoration or paragraph refresh differs from Python");
  };
  for(const auto &page:pending.pages)for(const auto &block:page.blocks)verify(verify,block);
  std::cout<<order.size()<<" post-OCR crop order/threshold/restoration cases passed\n";
  count=0;failures=0;
  for(const auto &test:Load(FILE2MD_RENDERING_LOGIC_GOLDENS)) {
    DocumentBlock block;
    if(test.contains("visual"))block=VisualBlock(test["visual"]);
    else {
      block.type=test["type"]=="ref_text"?"reference_content":test["type"].get<std::string>();
      if(test.contains("html"))block.table_markdown=test["html"];
      else AssembleTextParagraph(block,Lines(test["lines"]),600);
    }
    DocumentIR doc;doc.pages.resize(1);doc.pages[0].reference_layout=true;doc.pages[0].blocks={block};
    const auto actual=MarkdownRenderer().Render(doc);
    if(actual!=test["expected"].get<std::string>()) {
      ++failures;
      if(failures<=3)std::cerr<<Json({{"render_case",count},{"expected",test["expected"]},{"actual",actual}}).dump()<<"\n";
    }
    ++count;
  }
  std::cout<<count<<" rendering cases; "<<failures<<" differences\n";
  if(failures)throw std::runtime_error("Span rendering differs from the Python oracle");
  count=0;
  for(const auto &test:Load(FILE2MD_CODE_LANGUAGE_GOLDENS)) {
    if(CodeLanguageFeatures(test["raw"])!=test["features"].get<std::vector<int32_t>>())
      throw std::runtime_error("Magika byte features differ from Python");
    if(ClassifyCodeLanguage(test["classifier_input"])!=test["label"].get<std::string>())
      throw std::runtime_error("Magika prediction differs from Python at "+test["name"].get<std::string>());
    DocumentBlock block;block.type="algorithm";
    AssembleTextParagraph(block,Lines(test["lines"]),600);
    const auto label=test["label"].get<std::string>();
    if(block.code_language!=(label=="txt"?"":label))
      throw std::runtime_error("Program code metadata differs from Python");
    DocumentIR doc;doc.pages.resize(1);doc.pages[0].reference_layout=true;doc.pages[0].blocks={block};
    if(MarkdownRenderer().Render(doc)!=test["expected"].get<std::string>())
      throw std::runtime_error("Code/algorithm rendering differs from Python at "+test["name"].get<std::string>());
    ++count;
  }
  std::cout<<count<<" code language and rendering cases passed\n";
}
