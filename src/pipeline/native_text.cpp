// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "pipeline/native_text.hpp"
#include "pipeline/text_language.hpp"
#include "models/code_language.hpp"
#include <algorithm>
#include <cmath>
#include <cctype>
#include <map>
#include <numeric>
#include <regex>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace {
double Median(std::vector<double> values) {
  if(values.empty()) return 0;
  std::sort(values.begin(),values.end());
  const size_t n=values.size();
  return (values[(n-1)/2]+values[n/2])/2;
}
std::string Utf8(uint32_t cp) {
  std::string s;
  if(cp>0x10ffff || (cp>=0xd800 && cp<=0xdfff)) cp=0xfffd;
  if(cp<128) s+=char(cp);
  else if(cp<2048) {s+=char(0xc0|(cp>>6));s+=char(0x80|(cp&63));}
  else if(cp<65536) {s+=char(0xe0|(cp>>12));s+=char(0x80|((cp>>6)&63));s+=char(0x80|(cp&63));}
  else {s+=char(0xf0|(cp>>18));s+=char(0x80|((cp>>12)&63));s+=char(0x80|((cp>>6)&63));s+=char(0x80|(cp&63));}
  return s;
}
bool Space(uint32_t cp) {
  return (cp>=28 && cp<=32) || (cp>=9 && cp<=13) || cp==0x85 || cp==0xa0 || cp==0x1680 ||
         (cp>=0x2000 && cp<=0x200a) || cp==0x2028 || cp==0x2029 || cp==0x202f || cp==0x205f || cp==0x3000;
}
std::string Strip(std::string text,bool left=true) {
  // Python str.strip() uses Unicode whitespace, including vertical tabs,
  // non-breaking spaces and ideographic spaces from PDF character maps.
  size_t first=0,last=0;bool started=false;
  for(size_t i=0;i<text.size();) {
    const size_t begin=i;
    const auto c=static_cast<unsigned char>(text[i++]);uint32_t cp=c;int rest=0;
    if((c&0xe0)==0xc0){cp=c&31;rest=1;}
    else if((c&0xf0)==0xe0){cp=c&15;rest=2;}
    else if((c&0xf8)==0xf0){cp=c&7;rest=3;}
    while(rest-- && i<text.size())cp=(cp<<6)|(static_cast<unsigned char>(text[i++])&63);
    if(!Space(cp)){if(!started)first=begin;started=true;last=i;}
  }
  return started?text.substr(left?first:0,last-(left?first:0)):std::string{};
}
bool LineStop(uint32_t c) {
  static const std::vector<uint32_t> codes={'.','!','?',0x3002,0xff01,0xff1f,')',0xff09,'"',0x201d,':',0xff1a,';',0xff1b,']',0x3011,'}','>',0x300b,0x3001,',',0xff0c,'-',0x2014,0x2013};
  return std::find(codes.begin(),codes.end(),c)!=codes.end();
}
bool LineStart(uint32_t c) {
  static const std::vector<uint32_t> codes={'(',0xff08,'"',0x201c,0x3010,'{',0x300a,'<',0x300c,0x300e,'['};
  return std::find(codes.begin(),codes.end(),c)!=codes.end();
}
size_t Codepoints(const std::string &s) {
  return std::count_if(s.begin(),s.end(),[](unsigned char c){return (c&0xc0)!=0x80;});
}
std::string CharacterText(uint32_t c) {
  switch(c) {
  case 2:return "-";
  case 0xfb00:return "ff";case 0xfb01:return "fi";case 0xfb02:return "fl";
  case 0xfb03:return "ffi";case 0xfb04:return "ffl";case 0xfb05:return "ft";case 0xfb06:return "st";
  default:return Utf8(c);
  }
}
std::string NormalizeTextContent(const std::string &s) {
  std::string result;
  for(size_t i=0;i<s.size();) {
    const auto c=static_cast<unsigned char>(s[i++]);uint32_t cp=c;int rest=0;
    if((c&0xe0)==0xc0){cp=c&31;rest=1;}else if((c&0xf0)==0xe0){cp=c&15;rest=2;}else if((c&0xf8)==0xf0){cp=c&7;rest=3;}
    while(rest-- && i<s.size())cp=(cp<<6)|(static_cast<unsigned char>(s[i++])&63);
    if((cp>=0xff10&&cp<=0xff19)||(cp>=0xff21&&cp<=0xff3a)||(cp>=0xff41&&cp<=0xff5a))cp-=0xfee0;
    result+=Utf8(cp);
  }
  return result;
}
std::string CharsToContent(const std::vector<const PdfTextChar *> &chars) {
  if(chars.empty()) return {};
  std::vector<double> widths,heights,centers;
  double max_height=0;
  for(const auto *c:chars) {
    widths.push_back(c->bbox[2]-c->bbox[0]);
    if(c->codepoint!=32 && c->codepoint!=13 && c->codepoint!=10 && widths.back()>0 && c->bbox[3]-c->bbox[1]>1)
      max_height=std::max(max_height,c->bbox[3]-c->bbox[1]);
  }
  for(const auto *c:chars) if(c->codepoint!=32 && c->codepoint!=13 && c->codepoint!=10 && c->bbox[2]>c->bbox[0] &&
      c->bbox[3]-c->bbox[1]>1 && c->bbox[3]-c->bbox[1]>=max_height*.9) {
    heights.push_back(c->bbox[3]-c->bbox[1]);centers.push_back((c->bbox[1]+c->bbox[3])/2);
  }
  const double body_center=Median(centers),tolerance=Median(heights)*.15;
  auto role=[&](const PdfTextChar &ch){
    if(ch.codepoint==32 || ch.codepoint==13 || ch.codepoint==10 || ch.bbox[3]-ch.bbox[1]<=1 || ch.bbox[2]<=ch.bbox[0] || heights.empty()) return 0;
    const double center=(ch.bbox[1]+ch.bbox[3])/2;
    return center<body_center-tolerance?1:center>body_center+tolerance?2:0;
  };
  const double median_width=Median(widths);
  std::string result,run;int current=0;
  auto flush=[&](){if(run.empty())return;result+=(current==1?"<sup>":current==2?"<sub>":"")+run+(current==1?"</sup>":current==2?"</sub>":"");run.clear();};
  auto append=[&](int r,const std::string &s){if(r!=current){flush();current=r;}run+=s;};
  for(size_t i=0;i<chars.size();++i) {
    const auto &ch=*chars[i];const int r=role(ch);
    append(r,CharacterText(ch.codepoint));
    if(i+1<chars.size() && chars[i+1]->bbox[0]-ch.bbox[2]>median_width*.25 &&
       ch.codepoint!=32 && chars[i+1]->codepoint!=32)
      append(r==role(*chars[i+1])?r:0," ");
  }
  flush();return Strip(std::move(result));
}
bool StandardRotation(double rotation) {
  const double degrees=rotation*180/3.14159265358979323846;
  for(int angle:{0,90,180,270})if(std::abs(degrees-angle)<.1)return true;
  return false;
}
struct NativeLine {size_t begin,end;std::array<double,4> box;double rotation;};
std::vector<NativeLine> NativeTextLines(const std::vector<PdfTextChar> &chars) {
  if(chars.empty())return {};
  // pdftext 0.7.1 get_spans/get_lines, also used by vertical span extraction.
  auto unite=[](auto &a,const auto &b){a[0]=std::min(a[0],b[0]);a[1]=std::min(a[1],b[1]);a[2]=std::max(a[2],b[2]);a[3]=std::max(a[3],b[3]);};
  std::vector<NativeLine> spans;
  size_t begin=0;auto box=chars.front().bbox;
  for(size_t i=1;i<chars.size();++i) {
    const auto &ch=chars[i];const double height=box[3]-box[1];
    if(ch.font!=chars[begin].font || ch.rotation!=chars[begin].rotation ||
       chars[i-1].codepoint==2 || chars[i-1].codepoint==10 ||
       (ch.bbox[1]<box[1]-height*.1 && ch.bbox[3]<height*.7+box[1] && ch.bbox[0]>box[2])) {
      spans.push_back({begin,i,box,chars[begin].rotation});begin=i;box=ch.bbox;
    }else unite(box,ch.bbox);
  }
  spans.push_back({begin,chars.size(),box,chars[begin].rotation});
  std::vector<NativeLine> lines;
  for(const auto &span:spans) {
    bool split=lines.empty();
    if(!split) {
      const auto &line=lines.back();const auto code=chars[line.end-1].codepoint;
      double diff=std::fmod(std::abs(span.rotation-line.rotation),2*3.14159265358979323846);
      diff=std::min(diff,2*3.14159265358979323846-diff);
      split=code==10 || code==2 || (diff>=3.14159265358979323846/4 && diff<=3*3.14159265358979323846/4) || span.box[1]>line.box[3];
    }
    if(split)lines.push_back(span);
    else {lines.back().end=span.end;unite(lines.back().box,span.box);}
  }
  return lines;
}
std::vector<bool> NativeFillCharacters(const std::vector<PdfTextChar> &chars) {
  std::vector<bool> allowed(chars.size());
  for(size_t i=0;i<chars.size();++i)allowed[i]=StandardRotation(chars[i].rotation);
  if(std::all_of(allowed.begin(),allowed.end(),[](bool b){return b;}) || chars.empty())return allowed;
  // A tilted font inside a standard text line is valid; a whole diagonal
  // watermark remains excluded.
  for(const auto &line:NativeTextLines(chars)) {
    if(!StandardRotation(line.rotation))continue;
    bool visible_standard=false;
    for(size_t i=line.begin;i<line.end;++i) {
      const auto &c=chars[i];visible_standard=visible_standard ||
        (!Space(c.codepoint) && c.bbox[2]>c.bbox[0] && c.bbox[3]>c.bbox[1] && StandardRotation(c.rotation));
    }
    if(visible_standard)for(size_t i=line.begin;i<line.end;++i)allowed[i]=true;
  }
  return allowed;
}
bool Cjk(const std::string &s) {
  const auto language=DetectTextLanguage(s);
  return language=="zh" || language=="ja" || language=="ko";
}
BBox Union(const BBox &a,const BBox &b) {
  return {std::min(a.x1,b.x1),std::min(a.y1,b.y1),std::max(a.x2,b.x2),std::max(a.y2,b.y2)};
}
bool ListEnd(const std::string &s) {
  return !s.empty() && (s.back()=='.'||s.back()==';'||
      (s.size()>=3 && (s.compare(s.size()-3,3,"。")==0 || s.compare(s.size()-3,3,"；")==0)));
}
uint32_t BoundaryCodepoint(const std::string &text,bool last=false) {
  if(text.empty())return 0;
  size_t pos=last?text.size()-1:0;
  while(pos && (static_cast<unsigned char>(text[pos])&0xc0)==0x80)--pos;
  const auto c=static_cast<unsigned char>(text[pos++]);uint32_t cp=c;int rest=0;
  if((c&0xe0)==0xc0){cp=c&31;rest=1;}else if((c&0xf0)==0xe0){cp=c&15;rest=2;}else if((c&0xf8)==0xf0){cp=c&7;rest=3;}
  while(rest-- && pos<text.size())cp=(cp<<6)|(static_cast<unsigned char>(text[pos++])&63);
  return cp;
}
bool BoundaryDigit(const std::string &text,bool last=false) {
  const auto cp=BoundaryCodepoint(text,last);
  static const uint32_t ranges[][2]={
#include "pipeline/unicode_digits.inc"
  };
  for(const auto &range:ranges)if(cp>=range[0] && cp<=range[1])return true;
  return false;
}
bool BoundaryUppercase(const std::string &text) {
  const auto cp=BoundaryCodepoint(text);
  static const uint32_t ranges[][2]={
#include "pipeline/unicode_uppercase.inc"
  };
  for(const auto &range:ranges)if(cp>=range[0] && cp<=range[1])return true;
  return false;
}
bool BoundaryLowercase(const std::string &text) {
  const auto cp=BoundaryCodepoint(text);
  static const uint32_t ranges[][2]={
#include "pipeline/unicode_lowercase.inc"
  };
  for(const auto &range:ranges)if(cp>=range[0] && cp<=range[1])return true;
  return false;
}
std::string EscapeTextSpan(const std::string &text) {
  std::string escaped;size_t backslashes=0;
  for(const auto ch:text) {
    if(ch=='\\'){escaped+=ch;++backslashes;continue;}
    if((ch=='*' || ch=='_' || ch=='`' || ch=='~' || ch=='$') && backslashes%2==0)escaped+='\\';
    escaped+=ch;backslashes=0;
  }
  return escaped;
}
std::string JoinParagraph(const std::vector<TextLine> &lines,const std::string &line_break="  \n",bool escape_text=false) {
  std::string all;
    for(const auto &line:lines)for(const auto &span:line.fragments)if(span.type=="text")all+=NormalizeTextContent(span.text);
  const bool cjk=Cjk(all);
  std::string text;
  for(size_t i=0;i<lines.size();++i) {
    if(i>0 && lines[i].list_start)text+=line_break;
    for(size_t j=0;j<lines[i].fragments.size();++j) {
      const auto &span=lines[i].fragments[j];
      const bool formula=span.type=="inline_equation";
      // Python wraps equations before stripping the rendered span. Leading
      // and trailing whitespace inside the delimiters belongs to the LaTeX.
      auto content=span.type=="text"?NormalizeTextContent(span.text):span.text;
      if(escape_text && span.type=="text")content=EscapeTextSpan(content);
      if(formula&&!content.empty())content="$"+content+"$";
      content=Strip(std::move(content));
      if(content.empty())continue;
      const bool last=j+1==lines[i].fragments.size();
      std::smatch hyphen;
      if(!cjk && !formula && last && std::regex_search(content,hyphen,std::regex("[A-Za-z]+(-|­|‐|‑|⁃)$"))) {
        if(i+1<lines.size() && !lines[i+1].fragments.empty()) {
          // The reference tests the first normalized codepoint before strip().
          // Leading whitespace prevents joining; Unicode lowercase permits it.
          const auto &next=lines[i+1].fragments.front();const auto next_text=NormalizeTextContent(next.text);
          if(next.type=="text" && BoundaryLowercase(next_text))content.resize(content.size()-hyphen[1].length());
        }
        text+=content;
      } else {text+=content;if(!cjk || !last || formula)text+=' ';}
    }
  }
  return Strip(std::move(text),false);
}
} // namespace

std::string RenderReferenceParagraph(const DocumentBlock &block) {
  // Preserve the typed spans until rendering: literal dollars in TEXT are
  // escaped independently, while equation content is copied verbatim.
  return JoinParagraph(block.source_lines,"  \n",true);
}

std::string ReconstructNativeText(const std::vector<PdfTextChar> &chars) {
  std::vector<const PdfTextChar *> sorted;
  for(const auto &ch:chars)if(ch.codepoint!=13 && ch.codepoint!=10)sorted.push_back(&ch);
  std::stable_sort(sorted.begin(),sorted.end(),[](auto a,auto b){return a->index<b->index;});
  return CharsToContent(sorted);
}

void PrepareNativeText(std::vector<TextLine> &spans, const PdfTextPage &page,
                       const cv::Mat &rgb) {
  std::vector<double> heights;
  for(const auto &span:spans)heights.push_back(span.bbox.Height()/page.scale);
  const double median_height=Median(heights);
  std::vector<bool> vertical(spans.size());
  for(size_t i=0;i<spans.size();++i) {
    const double height=spans[i].bbox.Height()/page.scale;
    vertical[i]=height>median_height*2.3 && height>spans[i].bbox.Width()/page.scale*2.3;
    if(vertical[i])spans[i].text.clear();
  }
  // MinerU fills tall spans from complete PDF text lines. Sending those
  // spans to fallback OCR instead changes the recognizer's batch padding,
  // including the confidence of unrelated horizontal text.
  if(std::any_of(vertical.begin(),vertical.end(),[](bool value){return value;}))
    for(const auto &line:NativeTextLines(page.chars)) {
      if(!StandardRotation(line.rotation))continue;
      const auto &box=line.box;
      const double area=(box[2]-box[0])*(box[3]-box[1]);
      if(area<=0)continue;
      for(size_t i=0;i<spans.size();++i)if(vertical[i]) {
        const auto &target=spans[i].bbox;
        const double overlap=std::max(0.0,std::min(box[2],target.x2/page.scale)-std::max(box[0],target.x1/page.scale))*
            std::max(0.0,std::min(box[3],target.y2/page.scale)-std::max(box[1],target.y1/page.scale));
        if(overlap/area>.5) {
          for(size_t ci=line.begin;ci<line.end;++ci)spans[i].text+=Utf8(page.chars[ci].codepoint);
          break;
        }
      }
    }
  std::vector<size_t> order(spans.size());std::iota(order.begin(),order.end(),0);
  std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return spans[a].bbox.y1<spans[b].bbox.y1;});
  std::vector<std::vector<const PdfTextChar *>> assigned(spans.size());
  const auto fill_allowed=NativeFillCharacters(page.chars);
  for(size_t ci=0;ci<page.chars.size();++ci) {
    const auto &ch=page.chars[ci];
    if(!fill_allowed[ci] || ch.codepoint==13 || ch.codepoint==10) continue;
    const double cx=(ch.bbox[0]+ch.bbox[2])/2,cy=(ch.bbox[1]+ch.bbox[3])/2;
    for(size_t i:order) {
      if(vertical[i])continue;
      const auto &box=spans[i].bbox;const double x0=box.x1/page.scale,x1=box.x2/page.scale,
        y0=box.y1/page.scale,y1=box.y2/page.scale,height=y1-y0;
      if(!(cy>y0 && cy<y1 && std::abs(cy-(y0+y1)/2)<height*.33))continue;
      bool inside=cx>x0 && cx<x1;
      if(!inside && LineStop(ch.codepoint))inside=ch.bbox[0]>x1-height && ch.bbox[0]<x1 && cx>x0;
      else if(!inside && LineStart(ch.codepoint))inside=ch.bbox[2]>x0 && ch.bbox[2]<x0+height && cx<x1;
      if(inside){assigned[i].push_back(&ch);break;}
    }
  }
  std::vector<bool> pua_fallback(spans.size());
  for(size_t i:order) {
    if(vertical[i])continue;
    auto &chars=assigned[i];
    std::stable_sort(chars.begin(),chars.end(),[](auto a,auto b){return a->index<b->index;});
    spans[i].text=CharsToContent(chars);
    int pua=0,total=0,run=0,max_run=0;
    for(const auto *ch:chars){if(Space(ch->codepoint)){run=0;continue;}++total;
      if(ch->codepoint>=0xe000 && ch->codepoint<=0xf8ff){++pua;max_run=std::max(max_run,++run);}else run=0;}
    pua_fallback[i]=pua>=2 && (max_run>=2 || pua>=total*.05);
    if(!pua_fallback[i] && Codepoints(spans[i].text)*spans[i].bbox.Height()>=spans[i].bbox.Width()*.5)continue;
    const auto rect=spans[i].bbox.Clip(rgb.cols,rgb.rows);
    if(rect.empty())continue;
    cv::Mat gray;cv::cvtColor(rgb(rect),gray,cv::COLOR_RGB2GRAY);
    cv::Scalar mean,stddev;cv::meanStdDev(gray,mean,stddev);
    const double contrast=std::nearbyint(100*stddev[0]/(mean[0]+1e-6))/100;
    if(contrast<.17){if(!pua_fallback[i])spans[i].text.clear();continue;}
    cv::Mat crop=rgb(rect).clone();
    // Python post-OCR applies the same tall-crop rotation as ordinary OCR.
    if(crop.rows>=crop.cols*1.5)
      cv::rotate(crop,crop,cv::ROTATE_90_COUNTERCLOCKWISE);
    spans[i].post_ocr=std::make_shared<NativePostOcr>();
    spans[i].post_ocr->crop=std::move(crop);
    if(pua_fallback[i]) {
      spans[i].post_ocr->fallback_text=spans[i].text;
      spans[i].post_ocr->fallback_confidence=spans[i].confidence;
    }
    spans[i].text.clear();spans[i].confidence=1;
  }
  spans.erase(std::remove_if(spans.begin(),spans.end(),[](const auto &s){return s.text.empty() && !s.post_ocr;}),spans.end());
}

void FillNativeText(std::vector<TextLine> &spans,const PdfTextPage &page,
                    const cv::Mat &rgb,OcrModel &ocr) {
  PrepareNativeText(spans,page,rgb);
  std::vector<cv::Mat> crops;std::vector<TextLine *> targets;
  for(auto &span:spans)if(span.post_ocr){crops.push_back(span.post_ocr->crop);targets.push_back(&span);}
  const auto values=ocr.Recognize(crops);
  for(size_t i=0;i<targets.size();++i) {
    auto &span=*targets[i];span.text=values[i].second>.5f?values[i].first:span.post_ocr->fallback_text;
    span.confidence=values[i].second>.5f?values[i].second:span.post_ocr->fallback_confidence;
    span.post_ocr.reset();
  }
}

bool IsVerticalTextSpans(const std::vector<TextLine> &spans) {
  size_t valid=0,vertical=0;
  for(const auto &span:spans) {
    if(span.bbox.Width()<=0 || span.bbox.Height()<=0)continue;
    ++valid;
    if(span.bbox.Height()/span.bbox.Width()>2)++vertical;
  }
  return valid && double(vertical)/valid>.8;
}
std::vector<TextLine> GroupTextSpans(std::vector<TextLine> spans) {
  return GroupTextSpans(std::move(spans),false);
}
std::vector<TextLine> GroupTextSpans(std::vector<TextLine> spans,bool vertical) {
  std::stable_sort(spans.begin(),spans.end(),[&](const auto &a,const auto &b){
    return vertical?a.bbox.x2>b.bbox.x2:a.bbox.y1<b.bbox.y1;
  });
  auto separate=[](const TextLine &span){return span.type=="interline_equation" || span.type=="image" || span.type=="table";};
  std::vector<std::vector<TextLine>> groups;
  for(auto &span:spans) {
    if(!groups.empty()) {
      const auto &last=groups.back().back().bbox;
      const float overlap=vertical?std::min(last.x2,span.bbox.x2)-std::max(last.x1,span.bbox.x1):
          std::min(last.y2,span.bbox.y2)-std::max(last.y1,span.bbox.y1);
      const float extent=vertical?std::min(last.Width(),span.bbox.Width()):std::min(last.Height(),span.bbox.Height());
      const bool standalone=vertical && (separate(span) || std::any_of(groups.back().begin(),groups.back().end(),separate));
      if(!standalone && extent>0 && overlap>extent*.6f){groups.back().push_back(std::move(span));continue;}
    }
    groups.push_back({std::move(span)});
  }
  std::vector<TextLine> result;
  for(auto &group:groups) {
    std::stable_sort(group.begin(),group.end(),[&](const auto &a,const auto &b){return vertical?a.bbox.y1<b.bbox.y1:a.bbox.x1<b.bbox.x1;});
    TextLine line;line.bbox=group.front().bbox;line.confidence=1;line.vertical=vertical;
    for(const auto &span:group){line.bbox=Union(line.bbox,span.bbox);line.fragments.push_back({span.text,span.bbox,span.type,span.post_ocr});line.text+=span.text;}
    result.push_back(std::move(line));
  }
  return result;
}

void AssembleTextParagraph(DocumentBlock &block, std::vector<TextLine> lines, int page_width,bool classify_code) {
  AssembleTextParagraph(block,std::move(lines),page_width,classify_code,
      SpacemiT::File2MDProvider::kCpu,0);
}
void AssembleTextParagraph(DocumentBlock &block, std::vector<TextLine> lines,
    int page_width,bool classify_code,SpacemiT::File2MDProvider provider,int threads) {
  if(lines.empty())return;
  block.reference_text_type=block.type;
  BBox bbox=lines.front().bbox;std::string all_text;std::vector<std::string> line_texts;
  for(const auto &line:lines) {
    bbox=Union(bbox,line.bbox);std::string text;
    for(const auto &span:line.fragments)if(span.type=="text")text+=Strip(span.text);
    all_text+=text;line_texts.push_back(std::move(text));
  }
  const bool cjk=Cjk(all_text);
  std::vector<bool> starts(lines.size());
  // para_split.__is_list_or_index_block: preserve item boundaries geometrically.
  if(block.type=="content")std::fill(starts.begin(),starts.end(),true);
  else if(block.type=="text" && lines.size()>=2) {
    const double h=lines.front().bbox.Height(),w=bbox.Width();
    int left=0,left_far=0,right=0,right_far=0,center=0,external=0,numeric_start=0,numeric_end=0,end_count=0;
    const bool multiple=lines.front().bbox.x1-bbox.x1>h/2 &&
      std::abs(lines.back().bbox.x1-bbox.x1)<h/2 && bbox.x2-lines.back().bbox.x2>h;
    for(size_t i=0;i<lines.size();++i) {
      const auto &line=lines[i];
      const auto &b=line.bbox;
      left+=std::abs(b.x1-bbox.x1)<h/2;left_far+=b.x1-bbox.x1>h;
      if(std::abs(bbox.x2-b.x2)<h)++right;
      else right_far+=bbox.x2-b.x2>(cjk || (page_width && w/page_width>=.5)?.26:.36)*w;
      center+=std::abs((b.x1+b.x2-bbox.x1-bbox.x2)/2)<h/2;
      external+=b.x1-bbox.x1>.7*h && bbox.x2-b.x2>.7*h;
      const auto &text=line_texts[i];
      numeric_start+=BoundaryDigit(text);
      numeric_end+=BoundaryDigit(text,true);
      end_count+=ListEnd(text);
    }
    const double n=lines.size();const bool end_flag=end_count/n>=.8;
    if((left/n>=.8 || right/n>=.8) && (numeric_start/n>=.8 || numeric_end/n>=.8)) {
      block.type="content";std::fill(starts.begin(),starts.end(),true);
    } else if(external>=2 && center==int(n) && external/n>=.5 && bbox.Height()/w>.4) {
      block.type="list";std::fill(starts.begin(),starts.end(),true);
    } else if(left>=2 && (right_far>=2 || end_flag || left_far>=2) && !multiple) {
      block.type="list";
      if(left/n>.8) {
        if(end_count==0 && right/n<.5)for(size_t i=0;i<lines.size();++i)starts[i]=std::abs(bbox.x1-lines[i].bbox.x1)<h/2;
        else if(end_flag)for(size_t i=1;i<lines.size();++i)starts[i]=ListEnd(line_texts[i-1]);
        else for(size_t i=1;i<lines.size();++i)starts[i]=std::abs(bbox.x2-lines[i-1].bbox.x2)>.1*w;
      } else if(numeric_start>=2 && numeric_start==end_count) {
        for(size_t i=0;i<lines.size();++i)starts[i]=BoundaryDigit(line_texts[i]);
      } else for(size_t i=0;i<lines.size();++i)starts[i]=std::abs(bbox.x1-lines[i].bbox.x1)<h/2;
    }
  }
  // MinerU marks every algorithm body line as a list boundary. Pseudocode
  // remains Markdown text, including the spaces before each hard line break.
  if(block.type=="algorithm")std::fill(starts.begin(),starts.end(),true);
  for(size_t i=0;i<lines.size();++i)lines[i].list_start=starts[i];
  if(classify_code)block.code_language.clear();
  if(block.type=="algorithm") {
    auto code=JoinParagraph(lines,"\n");
    const auto language=classify_code?ClassifyCodeLanguage(code,provider,threads):block.code_language;
    if(!language.empty() && language!="txt" && language!="unknown") {
      block.code_language=language;
      // Python removes trailing whitespace on each code line, without Markdown escaping.
      std::string rendered;size_t begin=0;
      for(size_t end=0;end<=code.size();++end)if(end==code.size() || code[end]=='\n') {
        if(begin)rendered+='\n';
        rendered+=Strip(code.substr(begin,end-begin),false);begin=end+1;
      }
      block.text=std::move(rendered);
    } else block.text=JoinParagraph(lines);
  } else block.text=JoinParagraph(lines);
  block.source_lines=std::move(lines);
}

namespace {
bool PostOcrDiscarded(const std::string &type) {
  return type=="header" || type=="footer" || type=="page_number" || type=="aside_text" ||
    type=="page_footnote" || type=="header_image" || type=="footer_image" || type=="number" || type=="footnote";
}
void CollectPostOcr(DocumentBlock &block,std::vector<TextLine::Fragment *> &spans) {
  if(!block.visual_children.empty()) {
    for(auto &child:block.visual_children)CollectPostOcr(child,spans);
  } else for(auto &line:block.source_lines)for(auto &span:line.fragments)if(span.post_ocr)spans.push_back(&span);
}
void RefreshPostOcrText(DocumentBlock &block,int width) {
  for(auto &child:block.visual_children)RefreshPostOcrText(child,width);
  if(block.source_lines.empty())return;
  for(auto &line:block.source_lines) {
    line.text.clear();for(const auto &span:line.fragments)line.text+=span.text;
  }
  if(!block.reference_text_type.empty())block.type=block.reference_text_type;
  AssembleTextParagraph(block,block.source_lines,width,false);
}
std::vector<TextLine::Fragment *> PostOcrSpans(DocumentIR &document) {
  std::vector<TextLine::Fragment *> spans;
  for(auto &page:document.pages)for(bool discarded:{false,true})for(auto &block:page.blocks)
    if(PostOcrDiscarded(block.type)==discarded)CollectPostOcr(block,spans);
  return spans;
}
}
bool HasNativePostOcr(const DocumentIR &document) {
  auto has=[](const auto &self,const DocumentBlock &block)->bool {
    for(const auto &child:block.visual_children)if(self(self,child))return true;
    for(const auto &line:block.source_lines)for(const auto &span:line.fragments)if(span.post_ocr)return true;
    return false;
  };
  for(const auto &page:document.pages)for(const auto &block:page.blocks)if(has(has,block))return true;
  return false;
}
std::vector<cv::Mat> NativePostOcrCrops(DocumentIR &document) {
  std::vector<cv::Mat> crops;
  for(const auto *span:PostOcrSpans(document))crops.push_back(span->post_ocr->crop);
  return crops;
}
void ApplyNativePostOcrResults(DocumentIR &document,
    const std::vector<std::pair<std::string,float>> &values) {
  auto targets=PostOcrSpans(document);if(targets.empty())return;
  if(values.size()!=targets.size())throw std::invalid_argument("Post-OCR result count differs from pending spans");
  for(size_t i=0;i<targets.size();++i) {
    targets[i]->text=values[i].second>.5f?values[i].first:targets[i]->post_ocr->fallback_text;
    targets[i]->post_ocr.reset();
  }
  for(auto &page:document.pages)for(auto &block:page.blocks)RefreshPostOcrText(block,page.width);
}
void RecognizeNativePostOcr(DocumentIR &document,OcrModel &ocr) {
  const auto crops=NativePostOcrCrops(document);if(crops.empty())return;
  ApplyNativePostOcrResults(document,ocr.Recognize(crops));
}

void FinishReferenceParagraphs(DocumentIR &document) {
  auto bounds=[](const DocumentBlock &b) {
    auto box=b.bbox;
    if(!b.source_lines.empty()) {
      box=b.source_lines.front().bbox;
      for(const auto &line:b.source_lines)box=Union(box,line.bbox);
    }
    return box;
  };
  // Python snapshots bbox_fs before merging. A continuation may span another
  // column or page, so its appended lines must not change this alignment box.
  struct BlockRef {DocumentBlock *block;int page;BBox original_bounds;};
  std::vector<std::vector<BlockRef>> groups(1);
  for(auto &page:document.pages) {
    for(auto &block:page.blocks) {
      if(block.type=="text" || block.type=="list" || block.type=="content" || block.type=="vertical_text")
        groups.back().push_back({&block,page.index,bounds(block)});
      if(block.type=="abstract" || block.type=="display_formula" || block.type=="doc_title" || block.type=="paragraph_title")
        if(!groups.back().empty())groups.emplace_back();
    }
  }
  auto stop=[](const std::string &text) {
    static const std::vector<std::string> endings={".","!","?","。","！","？",")","）","\"","”",":","：",";","；"};
    for(const auto &s:endings)if(text.size()>=s.size() && text.compare(text.size()-s.size(),s.size(),s)==0)return true;
    return false;
  };
  for(auto &group:groups) {
    const bool list_group=std::all_of(group.begin(),group.end(),[](const auto &r){return r.block->type!="vertical_text" && r.block->source_lines.size()<=3;});
    for(size_t i=group.size();i>1;--i) {
      auto &current=*group[i-1].block;auto &previous=*group[i-2].block;
      if(current.source_lines.empty() || previous.source_lines.empty())continue;
      bool merge=(current.type=="list" || current.type=="content") && current.type==previous.type;
      if(current.type=="text" && previous.type=="text" && !list_group) {
        const auto &first=current.source_lines.front(),&last=previous.source_lines.back();
        const auto fs1=group[i-1].original_bounds,fs2=group[i-2].original_bounds;
        const auto start=first.fragments.empty()?std::string{}:first.fragments.front().text;
        const auto end=last.fragments.empty()?std::string{}:last.fragments.back().text;
        merge=std::abs(fs1.x1-first.bbox.x1)<first.bbox.Height()/2 &&
          std::abs(fs2.x2-last.bbox.x2)<last.bbox.Height() && !stop(end) &&
          std::abs(current.bbox.Width()-previous.bbox.Width())<std::min(current.bbox.Width(),previous.bbox.Width()) &&
          !start.empty() && !BoundaryDigit(start) &&
          !BoundaryUppercase(start) && current.bbox.y1<previous.bbox.y2 &&
          (current.source_lines.size()>1 || previous.source_lines.size()>1);
      }
      if(current.type=="vertical_text" && previous.type=="vertical_text") {
        const auto &first=current.source_lines.front(),&last=previous.source_lines.back();
        const auto fs1=group[i-1].original_bounds,fs2=group[i-2].original_bounds;
        const auto start=first.fragments.empty()?std::string{}:first.fragments.front().text;
        const auto end=last.fragments.empty()?std::string{}:last.fragments.back().text;
        merge=first.bbox.Width()>0 && last.bbox.Width()>0 &&
          std::abs(fs1.y1-first.bbox.y1)<first.bbox.Width()/2 &&
          std::abs(fs2.y2-last.bbox.y2)<last.bbox.Width() && !stop(end) &&
          std::abs(current.bbox.Height()-previous.bbox.Height())<std::min(current.bbox.Height(),previous.bbox.Height()) &&
          !start.empty() && !BoundaryDigit(start) && !BoundaryUppercase(start) &&
          current.bbox.x2>previous.bbox.x1;
      }
      if(merge) {
        previous.cross_page=previous.cross_page || current.cross_page || group[i-1].page!=group[i-2].page;
        previous.source_lines.insert(previous.source_lines.end(),current.source_lines.begin(),current.source_lines.end());
        current.source_lines.clear();current.text.clear();
        previous.text=JoinParagraph(previous.source_lines);
      }
    }
  }
  // para_split publishes merged vertical paragraphs as ordinary text.
  for(auto &page:document.pages)for(auto &block:page.blocks)
    if(block.type=="vertical_text")block.type="text";
}

void RemoveReferenceHeaderFooterDuplicates(DocumentIR &document) {
  if(document.pages.size()<3)return;
  struct Occurrence {size_t page,block;double height;};
  std::map<std::pair<std::string,bool>,std::vector<Occurrence>> candidates;
  std::vector<double> body_heights;
  for(size_t pi=0;pi<document.pages.size();++pi) {
    const auto &page=document.pages[pi];
    const double scale=page.reference_scale>0?page.reference_scale:1;
    const double height=page.reference_height>0?page.reference_height:page.height/scale;
    const double top=height*.08,bottom=height*.92;
    for(size_t bi=0;bi<page.blocks.size();++bi) {
      const auto &block=page.blocks[bi];
      auto kind=block.type;
      std::transform(kind.begin(),kind.end(),kind.begin(),[](unsigned char c){return char(std::tolower(c));});
      if(block.type!="text" && kind.find("title")==std::string::npos)continue;
      const double y1=block.bbox.y1/scale,y2=block.bbox.y2/scale,h=y2-y1;
      if(block.type=="text" && top<=y1 && y1<=bottom && h>5 && h<200)body_heights.push_back(h);
      std::string text;
      for(const auto &line:block.source_lines)for(const auto &span:line.fragments)text+=span.text;
      text=Strip(std::move(text));
      if(Codepoints(text)<5)continue;
      if(y1<top || y2>bottom)candidates[{text,y1<top}].push_back({pi,bi,h});
    }
  }
  if(body_heights.empty())return;
  std::sort(body_heights.begin(),body_heights.end());
  // Python selects the upper middle element for an even sample count.
  const double median=body_heights[body_heights.size()/2];
  std::vector<std::vector<bool>> remove;
  for(const auto &page:document.pages)remove.emplace_back(page.blocks.size(),false);
  for(const auto &[key,occurrences]:candidates) {
    if(occurrences.size()<3)continue;
    double sum=0;for(const auto &occurrence:occurrences)sum+=occurrence.height;
    if(sum/occurrences.size()<median*.8)
      for(const auto &occurrence:occurrences)remove[occurrence.page][occurrence.block]=true;
  }
  for(size_t pi=0;pi<document.pages.size();++pi) {
    auto &blocks=document.pages[pi].blocks;size_t index=0;
    blocks.erase(std::remove_if(blocks.begin(),blocks.end(),[&](const auto &){return remove[pi][index++];}),blocks.end());
  }
}
} // namespace file2md
