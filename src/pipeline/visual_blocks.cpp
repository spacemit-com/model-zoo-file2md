#include "pipeline/visual_blocks.hpp"
#include "pipeline/native_text.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <regex>
#include <tuple>

namespace file2md {
namespace {
bool Main(const std::string &s) {return s=="image" || s=="chart" || s=="table" || s=="algorithm" || s=="seal";}
bool Caption(const std::string &s) {return s=="figure_title";}
bool Footnote(const std::string &s) {return s=="vision_footnote";}
bool Child(const std::string &s) {return Caption(s)||Footnote(s);}
bool Fragment(const DocumentBlock &b) {return b.type=="text" || Footnote(b.type);}
bool Ignored(const DocumentBlock &b) {
  return b.type=="header" || b.type=="footer" || b.type=="page_number" ||
      b.type=="page_footnote" || b.type=="aside_text";
}
bool Overlap(const BBox &a,const BBox &b) {
  return a.x2>b.x1 && a.x1<b.x2 && a.y2>b.y1 && a.y1<b.y2;
}
double EdgeDistance(const BBox &a,const BBox &b) {
  return std::hypot(std::max({0.f,a.x1-b.x2,b.x1-a.x2}),std::max({0.f,a.y1-b.y2,b.y1-a.y2}));
}
double CenterDistance(const BBox &a,const BBox &b) {
  return std::hypot(a.x1+a.x2-b.x1-b.x2,a.y1+a.y2-b.y1-b.y2)/2;
}
bool OutsideGap(const BBox &b,const BBox &child,const BBox &main) {
  double top,bottom;
  if(child.y2<=main.y1){top=child.y2;bottom=main.y1;}
  else if(main.y2<=child.y1){top=main.y2;bottom=child.y1;}
  else return false;
  return !Overlap(b,child) && !Overlap(b,main) && !(b.y1<bottom && b.y2>top);
}
bool NearTable(const BBox &b,const BBox &t,double scale) {
  const double tolerance=std::max(12*scale,std::max(t.Width(),float(scale))*.03);
  return b.x2>=t.x1-tolerance && b.x1<=t.x2+tolerance;
}
void MakeCaption(DocumentBlock &b,int width) {
  b.type="figure_title";
  if(!b.source_lines.empty())AssembleTextParagraph(b,b.source_lines,width);
}
void FallbackCaptions(PageIR &page,double scale) {
  auto &bs=page.blocks;
  if(bs.size()>=3)for(size_t i=0;i<bs.size();++i) {
    if(!Fragment(bs[i]))continue;
    int prev=int(i)-1;while(prev>=0 && Ignored(bs[prev]))--prev;
    size_t next=i+1;while(next<bs.size() && Ignored(bs[next]))++next;
    if(prev<0 || next==bs.size() || !Caption(bs[prev].type) || !Main(bs[next].type))continue;
    const auto &a=bs[prev].bbox,&b=bs[i].bbox,&v=bs[next].bbox;
    const double ah=std::max(double(a.Height()),scale),bh=std::max(double(b.Height()),scale);
    const double overlap=std::min(a.y2,b.y2)-std::max(a.y1,b.y1);
    const bool same=overlap/std::max(std::min(ah,bh),scale)>=.6 || std::abs((a.y1+a.y2-b.y1-b.y2)/2)<=std::max(ah,bh)*.5;
    const double gap=v.y1-std::max(a.y2,b.y2);
    if(same && gap>=0 && gap<=std::max(12*scale,std::max(ah,bh)*1.5))MakeCaption(bs[i],page.width);
  }
  if(bs.size()>=3)for(const auto &table:bs) {
    if(table.type!="table")continue;
    std::vector<size_t> above;
    for(size_t i=0;i<bs.size();++i)
      if((Fragment(bs[i]) || Caption(bs[i].type)) && bs[i].bbox.y2<=table.bbox.y1 && NearTable(bs[i].bbox,table.bbox,scale))above.push_back(i);
    std::sort(above.begin(),above.end(),[&](size_t a,size_t b){return std::tie(bs[a].bbox.y1,bs[a].order)>std::tie(bs[b].bbox.y1,bs[b].order);});
    std::vector<size_t> cluster;double top=table.bbox.y1,max_height=scale;
    for(auto i:above) {
      const double height=std::max(double(bs[i].bbox.Height()),scale),gap=top-bs[i].bbox.y2;
      if(gap<0 || gap>std::max(12*scale,std::max(max_height,height)*1.5))break;
      cluster.push_back(i);top=bs[i].bbox.y1;max_height=std::max(max_height,height);
    }
    std::reverse(cluster.begin(),cluster.end());
    size_t last=cluster.size();
    for(size_t i=0;i<cluster.size();++i)if(Caption(bs[cluster[i]].type))last=i;
    if(last<cluster.size())for(size_t i=last+1;i<cluster.size();++i)
      if(Fragment(bs[cluster[i]]) && bs[cluster[i]].source_lines.size()<=1)MakeCaption(bs[cluster[i]],page.width);
  }
  std::vector<size_t> effective;
  for(size_t i=0;i<bs.size();++i)if(!Ignored(bs[i]))effective.push_back(i);
  size_t cursor=0;
  const std::regex continuation(R"(^\s*(?:[（(]?续表[）)]?|[（(]?表\s*[0-9０-９一二三四五六七八九十]+\s*[（(]?续[）)]?|(?:table\s*\d*\s*)?\(?continued\)?)\s*$)",std::regex::icase);
  while(cursor<effective.size()) {
    const auto &b=bs[effective[cursor]];
    if(!Fragment(b) || b.source_lines.size()>1 || !std::regex_match(b.text,continuation))break;
    ++cursor;
  }
  if(cursor>0 && cursor<effective.size() && bs[effective[cursor]].type=="table") {
    const auto &table=bs[effective[cursor]];double top=table.bbox.y1,max_height=scale;bool near=true;
    for(size_t j=cursor;j>0;--j) {
      const auto &b=bs[effective[j-1]];const double height=std::max(double(b.bbox.Height()),scale),gap=top-b.bbox.y2;
      if(!NearTable(b.bbox,table.bbox,scale) || gap>std::max(12*scale,std::max(height,max_height)*1.5) || gap<-std::max(2*scale,height*.3)){near=false;break;}
      top=b.bbox.y1;max_height=std::max(max_height,height);
    }
    if(near)for(size_t j=0;j<cursor;++j)MakeCaption(bs[effective[j]],page.width);
  }
}
}
void GroupReferenceVisualBlocks(PageIR &page,double scale) {
  auto &bs=page.blocks;
  std::stable_sort(bs.begin(),bs.end(),[](const auto &a,const auto &b){return a.order<b.order;});
  FallbackCaptions(page,scale);
  std::vector<std::vector<size_t>> members(bs.size());std::vector<bool> consumed(bs.size());
  for(size_t i=0;i<bs.size();++i) {
    if(!Child(bs[i].type))continue;
    std::vector<size_t> candidates;size_t best_diff=std::numeric_limits<size_t>::max();
    for(size_t j=0;j<bs.size();++j) {
      if(!Main(bs[j].type) || (Footnote(bs[i].type) && i<j))continue;
      bool neighbor=true;size_t diff=std::max(i,j)-std::min(i,j);
      for(size_t k=std::min(i,j)+1;k<std::max(i,j);++k) {
        if(bs[k].type==bs[i].type)--diff;
        if(Caption(bs[k].type) || (Footnote(bs[i].type) && Footnote(bs[k].type)))continue;
        if(!OutsideGap(bs[k].bbox,bs[i].bbox,bs[j].bbox)){neighbor=false;break;}
      }
      if(!neighbor || diff>best_diff)continue;
      if(diff<best_diff){candidates.clear();best_diff=diff;}
      candidates.push_back(j);
    }
    if(candidates.empty())continue;
    size_t best=candidates.front();double min_edge=EdgeDistance(bs[i].bbox,bs[best].bbox),max_edge=min_edge;
    for(size_t j:candidates) {const double d=EdgeDistance(bs[i].bbox,bs[j].bbox);min_edge=std::min(min_edge,d);max_edge=std::max(max_edge,d);}
    if(max_edge-min_edge>2*scale) {
      for(size_t j:candidates)if(EdgeDistance(bs[i].bbox,bs[j].bbox)<EdgeDistance(bs[i].bbox,bs[best].bbox))best=j;
    } else if(Caption(bs[i].type) && std::all_of(candidates.begin(),candidates.end(),[&](size_t j){return bs[j].type=="table";}))best=candidates.back();
    else if(!Footnote(bs[i].type))for(size_t j:candidates)
      if(CenterDistance(bs[i].bbox,bs[j].bbox)<CenterDistance(bs[i].bbox,bs[best].bbox))best=j;
    members[best].push_back(i);consumed[i]=true;
  }
  std::vector<DocumentBlock> result;
  for(size_t i=0;i<bs.size();++i) {
    if(consumed[i])continue;
    if(Child(bs[i].type)) {
      bs[i].type="text";
      if(!bs[i].source_lines.empty())AssembleTextParagraph(bs[i],bs[i].source_lines,page.width);
    }
    if(!Main(bs[i].type)){result.push_back(std::move(bs[i]));continue;}
    DocumentBlock parent;parent.type=bs[i].type;parent.order=bs[i].order;parent.bbox=bs[i].bbox;
    parent.code_language=bs[i].code_language;
    members[i].push_back(i);std::sort(members[i].begin(),members[i].end());
    for(size_t j:members[i])parent.visual_children.push_back(std::move(bs[j]));
    result.push_back(std::move(parent));
  }
  bs=std::move(result);
}
}
