#include "render/table_html.hpp"
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace file2md {
namespace {
struct Glyph { std::string bytes; uint32_t cp; };
std::vector<Glyph> Glyphs(const std::string &text) {
  std::vector<Glyph> result;
  for(size_t i=0;i<text.size();) {
    const auto lead=static_cast<unsigned char>(text[i]);size_t n=1;uint32_t cp=lead;
    if((lead&0xe0)==0xc0){n=2;cp=lead&0x1f;}
    else if((lead&0xf0)==0xe0){n=3;cp=lead&0x0f;}
    else if((lead&0xf8)==0xf0){n=4;cp=lead&7;}
    if(i+n>text.size())n=1;
    for(size_t j=1;j<n;++j)cp=(cp<<6)|(static_cast<unsigned char>(text[i+j])&0x3f);
    result.push_back({text.substr(i,n),cp});i+=n;
  }
  return result;
}
bool Space(uint32_t cp) {
  return (cp>=9&&cp<=13)||(cp>=28&&cp<=32)||cp==0x85||cp==0xa0||cp==0x1680||
      (cp>=0x2000&&cp<=0x200a)||cp==0x2028||cp==0x2029||cp==0x202f||cp==0x205f||cp==0x3000;
}
bool Digit(uint32_t cp) {
  // Python 3.14's Unicode 16 decimal ranges (regex \d), independent of locale.
  static constexpr std::pair<uint32_t,uint32_t> ranges[]={
      {48,57},{1632,1641},{1776,1785},{1984,1993},{2406,2415},{2534,2543},
      {2662,2671},{2790,2799},{2918,2927},{3046,3055},{3174,3183},{3302,3311},
      {3430,3439},{3558,3567},{3664,3673},{3792,3801},{3872,3881},{4160,4169},
      {4240,4249},{6112,6121},{6160,6169},{6470,6479},{6608,6617},{6784,6793},
      {6800,6809},{6992,7001},{7088,7097},{7232,7241},{7248,7257},{42528,42537},
      {43216,43225},{43264,43273},{43472,43481},{43504,43513},{43600,43609},
      {44016,44025},{65296,65305},{66720,66729},{68912,68921},{68928,68937},
      {69734,69743},{69872,69881},{69942,69951},{70096,70105},{70384,70393},
      {70736,70745},{70864,70873},{71248,71257},{71360,71369},{71376,71395},
      {71472,71481},{71904,71913},{72016,72025},{72688,72697},{72784,72793},
      {73040,73049},{73120,73129},{73552,73561},{90416,90425},{92768,92777},
      {92864,92873},{93008,93017},{93552,93561},{118000,118009},{120782,120831},
      {123200,123209},{123632,123641},{124144,124153},{124401,124410},
      {125264,125273},{130032,130041}};
  for(const auto &range:ranges)if(cp>=range.first&&cp<=range.second)return true;
  return false;
}
void ReplaceAll(std::string &value,const std::string &from,const std::string &to) {
  size_t pos=0;
  while((pos=value.find(from,pos))!=std::string::npos){value.replace(pos,from.size(),to);pos+=to.size();}
}
std::string UnescapeEquation(const std::string &value) {
  // Table inline objects are built with html.escape: decode those five
  // entities once, preserving a literal entity that was itself escaped.
  static const std::pair<std::string,std::string> entities[]={
      {"&amp;","&"},{"&lt;","<"},{"&gt;",">"},{"&quot;","\""},{"&#x27;","'"}};
  std::string result;
  for(size_t i=0;i<value.size();) {
    bool matched=false;
    if(value[i]=='&')for(const auto &entity:entities)
      if(value.compare(i,entity.first.size(),entity.first)==0){
        result+=entity.second;i+=entity.first.size();matched=true;break;
      }
    if(!matched)result+=value[i++];
  }
  return result;
}
const std::pair<std::string,std::string> operators[]={
    {"\\approx","≈"},{"\\times","×"},{"\\leq","≤"},{"\\geq","≥"},
    {"\\neq","≠"},{"\\cdot","·"},{"\\div","÷"},{"\\pm","±"},
    {"\\le","≤"},{"\\ge","≥"}};
bool SimpleNumeric(std::string value) {
  for(const auto &op:operators)ReplaceAll(value,op.first," ");
  if(value.empty())return false;
  for(const auto &glyph:Glyphs(value))
    if(!Digit(glyph.cp)&&!Space(glyph.cp)&&
        (glyph.cp>=128||std::string(".,+-*/<>=%()").find(char(glyph.cp))==std::string::npos))return false;
  return true;
}
std::string NumericPlainText(std::string value) {
  for(const auto &op:operators)ReplaceAll(value,op.first,std::string(1,'\0')+op.second+'\0');
  std::string result;size_t start=0,index=0;
  for(;;) {
    const auto end=value.find('\0',start);
    auto part=value.substr(start,end==std::string::npos?end:end-start);
    if(index%2)result+=' '+part+' ';
    else {part.erase(std::remove(part.begin(),part.end(),' '),part.end());result+=part;}
    if(end==std::string::npos)break;
    start=end+1;++index;
  }
  const auto glyphs=Glyphs(result);size_t first=0,last=glyphs.size();
  while(first<last&&Space(glyphs[first].cp))++first;
  while(first<last&&Space(glyphs[last-1].cp))--last;
  result.clear();for(size_t i=first;i<last;++i)result+=glyphs[i].bytes;
  return result;
}
}
std::string FormatReferenceTableEquations(const std::string &html) {
  std::string result;size_t position=0;
  for(;;) {
    const auto begin=html.find("<eq>",position);
    const auto end=begin==std::string::npos?begin:html.find("</eq>",begin+4);
    if(end==std::string::npos){result+=html.substr(position);break;}
    result+=html.substr(position,begin-position);
    const auto content=UnescapeEquation(html.substr(begin+4,end-begin-4));
    result+=SimpleNumeric(content)?NumericPlainText(content):" \\("+content+"\\) ";
    position=end+5;
  }
  return result;
}
}
