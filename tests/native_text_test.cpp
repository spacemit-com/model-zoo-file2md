#include "pipeline/native_text.hpp"
#include "pipeline/text_language.hpp"
#include "models/ocr_geometry.hpp"
#include "pipeline/visual_blocks.hpp"
#include "render/markdown_renderer.hpp"
#include <iostream>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace {
void Check(bool value,const char *message){if(!value)throw std::runtime_error(message);}
file2md::TextLine Line(const std::string &text,file2md::BBox bbox) {
  return {text,1,bbox,{{text,bbox}}};
}
}
int main() {
  using namespace file2md;
  nlohmann::json grouping_cases;
  std::ifstream(std::filesystem::path(FILE2MD_NATIVE_TEXT_GOLDENS).parent_path()/"vertical-span-grouping.json")>>grouping_cases;
  for(const auto &test:grouping_cases) {
    std::vector<TextLine> spans;
    for(const auto &span:test["input"]) {
      const auto b=span["bbox"].get<std::array<float,4>>();
      auto line=Line(span["content"],{b[0],b[1],b[2],b[3]});line.type=span["type"];spans.push_back(std::move(line));
    }
    if(IsVerticalTextSpans(spans)!=test["heuristic"].get<bool>())throw std::runtime_error("Vertical span classification differs from installed Python");
    const auto lines=GroupTextSpans(std::move(spans),test["vertical"]);
    nlohmann::json actual=nlohmann::json::array();
    for(const auto &line:lines) {
      nlohmann::json items=nlohmann::json::array();
      for(const auto &s:line.fragments)items.push_back({{"content",s.text},{"type",s.type},{"bbox",{s.bbox.x1,s.bbox.y1,s.bbox.x2,s.bbox.y2}}});
      actual.push_back({{"bbox",{line.bbox.x1,line.bbox.y1,line.bbox.x2,line.bbox.y2}},{"spans",items}});
    }
    if(actual!=test["expected"])throw std::runtime_error("Vertical span order differs from installed Python: "+test["name"].get<std::string>());
  }
  std::ifstream fixtures(FILE2MD_NATIVE_TEXT_GOLDENS);
  Check(fixtures.good(),"Native text oracle fixtures are missing");
  nlohmann::json cases;fixtures>>cases;
  std::ifstream language_fixtures(FILE2MD_LANGUAGE_GOLDENS);
  Check(language_fixtures.good(),"Language oracle fixtures are missing");
  nlohmann::json languages;language_fixtures>>languages;
  for(const auto &item:languages)
    Check(DetectTextLanguage(item["text"].get<std::string>())==item["language"].get<std::string>(),
          "Paragraph language differs from the Python fastText prediction");
  for(const auto &item:cases) {
    std::vector<PdfTextChar> input;
    for(const auto &ch:item["chars"])
      input.push_back({ch["code"].get<uint32_t>(),ch["bbox"].get<std::array<double,4>>(),
                       0,ch["index"].get<int>(),{}});
    const auto actual=ReconstructNativeText(input);
    if(actual!=item["expected"].get<std::string>())
      throw std::runtime_error("Native text oracle mismatch: "+item["name"].get<std::string>()+
          " expected="+item["expected"].get<std::string>()+" actual="+actual);
  }
  nlohmann::json vertical_cases;
  std::ifstream(std::filesystem::path(FILE2MD_NATIVE_TEXT_GOLDENS).parent_path()/"native-vertical.json")>>vertical_cases;
  for(const auto &test:vertical_cases) {
    PdfTextPage page;page.scale=test["scale"];page.char_count=test["chars"].size();
    for(const auto &ch:test["chars"])
      page.chars.push_back({ch["code"],ch["bbox"].get<std::array<double,4>>(),ch["rotation"],ch["index"],ch["font"]});
    std::vector<TextLine> spans;
    for(const auto &box:test["spans"])spans.push_back({"",1,{float(box[0].get<double>()*page.scale),float(box[1].get<double>()*page.scale),
        float(box[2].get<double>()*page.scale),float(box[3].get<double>()*page.scale)}});
    const int size=int(400*page.scale);cv::Mat image(size,size,CV_8UC3);
    for(int y=0;y<size;++y)for(int x=0;x<size;++x)image.at<cv::Vec3b>(y,x)=cv::Vec3b::all((x*37+y*19)%256);
    PrepareNativeText(spans,page,image);
    nlohmann::json actual=nlohmann::json::array();
    for(const auto &span:spans)actual.push_back({{"bbox",{span.bbox.x1/page.scale,span.bbox.y1/page.scale,span.bbox.x2/page.scale,span.bbox.y2/page.scale}},
        {"text",span.text},{"post_ocr",bool(span.post_ocr)}});
    if(actual!=test["expected"])throw std::runtime_error("Native vertical fill differs from Python: case "+test["id"].dump()+
        " expected="+test["expected"].dump()+" actual="+actual.dump());
  }
  // Body-axis script roles, script runs, control boundaries and PDF spacing.
  std::vector<PdfTextChar> chars={
    {'H',{0,5,10,15},0,0,{}},{'2',{10,0,15,5},0,1,{}},
    {'O',{15,5,25,15},0,2,{}},{13,{25,5,25,15},0,3,{}},
    {10,{25,5,25,15},0,4,{}},{0xfb05,{30,5,40,15},0,5,{}}
  };
  Check(ReconstructNativeText(chars)=="H<sup>2</sup>O ft","Native span reconstruction differs from Python");
  DocumentBlock chinese;chinese.type="text";
  AssembleTextParagraph(chinese,{Line("2018年中共",{0,0,100,10}),Line("提出战略。",{0,20,100,30})},100);
  Check(chinese.text=="2018年中共提出战略。","CJK line boundaries must not insert spaces");
  DocumentBlock english;english.type="text";
  AssembleTextParagraph(english,{Line("three-dimen-",{0,0,100,10}),Line("sional structures",{0,20,100,30})},100);
  Check(english.text=="three-dimensional structures","Lowercase continuation must remove line-end hyphen");
  DocumentIR document;document.pages.resize(1);auto &page=document.pages.front();page.reference_layout=true;page.width=300;
  DocumentBlock a;a.type="text";a.bbox={0,200,100,240};
  AssembleTextParagraph(a,{Line("A paragraph extends",{0,200,100,210}),Line("across columns into",{0,230,100,240})},300);
  DocumentBlock b;b.type="text";b.bbox={150,0,250,100};
  AssembleTextParagraph(b,{Line("the next column and",{150,0,250,10}),Line("continues for",{150,30,250,40}),Line("several more lines",{150,60,250,70}),Line("of body text.",{150,90,250,100})},300);
  page.blocks={a,b};FinishReferenceParagraphs(document);
  Check(page.blocks[1].text.empty() && page.blocks[0].text.find("into the next column")!=std::string::npos,
        "Continuous paragraphs must join across columns");
  DocumentIR continuation;continuation.pages.resize(2);
  continuation.pages[0].index=0;continuation.pages[1].index=1;
  DocumentBlock c;c.type="text";c.bbox={0,0,100,40};
  AssembleTextParagraph(c,{Line("the next page and",{0,0,100,10}),Line("ends here.",{0,30,70,40})},300);
  b.source_lines.back()=Line("continues onto",{150,90,250,100});
  continuation.pages[0].blocks={a,b};continuation.pages[1].blocks={c};
  FinishReferenceParagraphs(continuation);
  Check(continuation.pages[0].blocks[1].source_lines.empty() &&
        continuation.pages[1].blocks[0].source_lines.empty() &&
        continuation.pages[0].blocks[0].text.find("continues onto the next page")!=std::string::npos,
        "Merging across a page must preserve original column alignment bounds");
  const auto separate=MergeHorizontalTextBoxes({{74,93,1130,152},{76,151,440,203}});
  Check(separate.size()==2,"Slightly touching title lines must stay separate");
  DocumentBlock rich;rich.type="abstract";
  TextLine formula_line;formula_line.bbox={0,0,200,10};
  formula_line.fragments={{"The value",{0,0,50,10}},{"x_{i}",{55,0,65,10},"inline_equation"},{"is accu-",{70,0,200,10}}};
  AssembleTextParagraph(rich,{formula_line,Line("rate.",{0,20,200,30})},400);
  Check(rich.text=="The value $x_{i}$ is accurate.","Inline equations must preserve native line and hyphen boundaries");
  for(const auto &latex:std::vector<std::string>{"x "," x"," x ","\tx\n","\xc2\xa0x\xe3\x80\x80"," "}) {
    DocumentBlock paragraph;paragraph.type="text";
    TextLine line;line.bbox={0,0,200,10};
    line.fragments={{"The value",{0,0,50,10}},{latex,{55,0,65,10},"inline_equation"},{"is given.",{70,0,200,10}}};
    AssembleTextParagraph(paragraph,{line},400);
    Check(paragraph.text=="The value $"+latex+"$ is given.",
          "Inline equation whitespace belongs inside its math delimiters");
  }
  DocumentIR visual;visual.pages.resize(1);auto &vp=visual.pages.front();vp.reference_layout=true;vp.width=600;
  DocumentBlock algorithm;algorithm.type="algorithm";algorithm.bbox={0,0,300,80};
  auto algorithm_line=formula_line;algorithm_line.fragments.back().text="is given.";
  AssembleTextParagraph(algorithm,{Line("Algorithm 1 PPO, Actor-Critic Style",{0,0,280,10}),
      Line("for iteration=1, 2, ... do",{10,20,200,30}),
      algorithm_line,Line("end for",{10,60,80,70})},600);
  const std::string algorithm_text="Algorithm 1 PPO, Actor-Critic Style   \nfor iteration=1, 2, ... do   \nThe value $x_{i}$ is given.   \nend for";
  Check(algorithm.text==algorithm_text,"Algorithm pseudocode must preserve every source line");
  DocumentIR algorithm_document;algorithm_document.pages.resize(1);
  algorithm_document.pages[0].reference_layout=true;
  algorithm_document.pages[0].blocks={algorithm};
  Check(MarkdownRenderer().Render(algorithm_document)==algorithm_text,
        "Reference algorithm text must render without a code fence");
  DocumentBlock image;image.type="image";image.bbox={0,0,200,100};image.order=0;image.image_path="images/a.jpg";
  DocumentBlock caption;caption.type="figure_title";caption.bbox={0,110,200,120};caption.order=1;caption.text="Fig. 1.";
  DocumentBlock body;body.type="text";body.bbox={0,300,200,320};body.order=2;body.text="Body.";
  DocumentBlock note;note.type="figure_title";note.bbox={220,110,400,120};note.order=3;note.text="Second half.";
  vp.blocks={image,caption,body,note};GroupReferenceVisualBlocks(vp,1);
  Check(MarkdownRenderer().Render(visual)=="![](images/a.jpg)  \nFig. 1.  \nSecond half.\n\nBody.","Visual captions must stay with their image across unrelated body blocks");
  // A layout block without text still blocks adjacency when the visual body
  // and caption overlap vertically. Removing it early changes the parent.
  DocumentBlock before=image;before.type="chart";before.order=0;
  before.bbox={350,280,560,460};
  DocumentBlock between=caption;between.order=1;
  between.bbox={180,470,190,481};between.text="Panel label";
  DocumentBlock empty;empty.type="page_number";empty.order=2;
  empty.bbox={550,756,555,765};
  DocumentBlock after=image;after.type="chart";after.order=3;
  after.bbox={180,476,518,611};after.image_path="images/b.jpg";
  vp.blocks={before,between,empty,after};GroupReferenceVisualBlocks(vp,1);
  Check(vp.blocks.front().visual_children.size()==2 &&
        vp.blocks.front().visual_children.back().text=="Panel label",
        "Empty layout blocks must participate in visual-parent selection");
  Check(MarkdownRenderer().Render(visual)==
        "![](images/a.jpg)  \nPanel label\n\n![](images/b.jpg)",
        "Empty layout blocks must constrain grouping without emitting text");
  std::cout<<"Native text parity regressions passed\n";
}
