#include "pipeline/formula_numbers.hpp"

namespace file2md {
namespace {
struct Glyph { std::string bytes; uint32_t codepoint; };
std::vector<Glyph> Glyphs(const std::string &text) {
  std::vector<Glyph> result;
  for(size_t i=0;i<text.size();) {
    const auto lead=static_cast<unsigned char>(text[i]);size_t length=1;uint32_t cp=lead;
    if((lead&0xe0)==0xc0){length=2;cp=lead&0x1f;}
    else if((lead&0xf0)==0xe0){length=3;cp=lead&0x0f;}
    else if((lead&0xf8)==0xf0){length=4;cp=lead&0x07;}
    if(i+length>text.size())length=1;
    for(size_t j=1;j<length;++j)cp=(cp<<6)|(static_cast<unsigned char>(text[i+j])&0x3f);
    result.push_back({text.substr(i,length),cp});i+=length;
  }
  return result;
}
bool Space(uint32_t cp) {
  return (cp>=9&&cp<=13)||(cp>=28&&cp<=32)||cp==0x85||cp==0xa0||cp==0x1680||
      (cp>=0x2000&&cp<=0x200a)||cp==0x2028||cp==0x2029||cp==0x202f||cp==0x205f||cp==0x3000;
}
std::string Strip(const std::string &text) {
  const auto glyphs=Glyphs(text);size_t first=0,last=glyphs.size();
  while(first<last&&Space(glyphs[first].codepoint))++first;
  while(first<last&&Space(glyphs[last-1].codepoint))--last;
  std::string result;for(size_t i=first;i<last;++i)result+=glyphs[i].bytes;
  return result;
}
std::string NumberText(const DocumentBlock &block) {
  const auto content=Strip(block.text);
  if(!content.empty())return content;
  std::string result;
  for(const auto &line:block.source_lines) {
    if(line.fragments.empty())result+=line.text;
    else for(const auto &span:line.fragments)if(span.type=="text")result+=span.text;
  }
  return Strip(result);
}
bool AppendTag(DocumentBlock &equation,const DocumentBlock &number) {
  auto latex=equation.latex;
  if(latex.compare(0,2,"\\[")==0)latex.erase(0,2);
  if(latex.size()>=2&&latex.compare(latex.size()-2,2,"\\]")==0)latex.resize(latex.size()-2);
  latex=Strip(latex);
  if(latex.empty())return false;
  equation.latex=latex+"\\tag{"+NormalizeReferenceFormulaTag(NumberText(number))+"}";
  equation.formula_number.clear();
  return true;
}
}

std::string NormalizeReferenceFormulaTag(const std::string &text) {
  auto glyphs=Glyphs(text);
  for(auto &glyph:glyphs)if(glyph.codepoint>=0xff01&&glyph.codepoint<=0xff5e) {
    glyph.codepoint-=0xfee0;glyph.bytes=std::string(1,static_cast<char>(glyph.codepoint));
  }
  size_t first=0,last=glyphs.size();
  const auto trim=[&] {while(first<last&&Space(glyphs[first].codepoint))++first;
    while(first<last&&Space(glyphs[last-1].codepoint))--last;};
  trim();
  if(first<last&&glyphs[first].codepoint=='('){++first;trim();}
  if(first<last&&glyphs[last-1].codepoint==')'){--last;trim();}
  std::string result;for(size_t i=first;i<last;++i)result+=glyphs[i].bytes;
  return result;
}

void OptimizeReferenceFormulaNumbers(PageIR &page) {
  auto &blocks=page.blocks;
  std::vector<bool> consumed(blocks.size());
  for(size_t i=0;i<blocks.size();++i) {
    auto &number=blocks[i];
    if(number.type!="formula_number")continue;
    // Use the original neighboring blocks, including already consumed numbers.
    // Python mutates unmatched number types while iterating this same sequence.
    if(i>0&&blocks[i-1].type=="display_formula") {
      if(AppendTag(blocks[i-1],number)){consumed[i]=true;continue;}
    } else if(i+1<blocks.size()&&blocks[i+1].type=="display_formula"&&
              (i+2==blocks.size()||blocks[i+2].type!="formula_number")) {
      if(AppendTag(blocks[i+1],number)){consumed[i]=true;continue;}
    }
    number.type="text";
  }
  std::vector<DocumentBlock> kept;
  for(size_t i=0;i<blocks.size();++i)if(!consumed[i])kept.push_back(std::move(blocks[i]));
  blocks=std::move(kept);
}
}
