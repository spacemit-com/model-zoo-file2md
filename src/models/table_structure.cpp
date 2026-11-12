#include "models/table_structure.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <cstdint>
#include <cctype>

namespace file2md {
namespace {
std::vector<double> Cluster(std::vector<double> values, double threshold) {
  if(values.empty()) return {};
  std::sort(values.begin(),values.end());
  values.erase(std::unique(values.begin(),values.end()),values.end());
  std::vector<double> out;
  double sum=values[0]; size_t count=1;
  for(size_t i=1;i<values.size();++i) {
    if(values[i]-values[i-1]>threshold) { out.push_back(sum/count); sum=0;count=0; }
    sum+=values[i];++count;
  }
  out.push_back(sum/count);return out;
}
double MatchScore(const TableBox &cell,const TableBox &ocr) {
  const double x=(ocr[0]+ocr[2])/2,y=(ocr[1]+ocr[3])/2;
  if(cell[0]<=x && x<=cell[2] && cell[1]<=y && y<=cell[3]) {
    const double dx=(x-(cell[0]+cell[2])/2)/std::max(cell[2]-cell[0],1.0);
    const double dy=(y-(cell[1]+cell[3])/2)/std::max(cell[3]-cell[1],1.0);
    return 1+1/(1+dx*dx+dy*dy);
  }
  const double w=std::min(cell[2],ocr[2])-std::max(cell[0],ocr[0]);
  const double h=std::min(cell[3],ocr[3])-std::max(cell[1],ocr[1]);
  if(w<=0 || h<=0) return 0;
  const double inter=w*h;
  return inter/std::max((cell[2]-cell[0])*(cell[3]-cell[1])+(ocr[2]-ocr[0])*(ocr[3]-ocr[1])-inter,1e-6);
}
std::vector<int> Span(double start,double end,const std::vector<double>&edges,double margin) {
  std::vector<int> out;
  for(size_t i=0;i<edges.size();++i) if(start-margin<=edges[i] && edges[i]<end-margin)out.push_back(int(i));
  if(out.empty())out.push_back(int(std::min_element(edges.begin(),edges.end(),[&](double a,double b){return std::abs(start-a)<std::abs(start-b);})-edges.begin()));
  return out;
}
double Margin(const std::vector<double> &edges) {
  if(edges.size()<2)return 0;
  double gap=std::numeric_limits<double>::max();
  for(size_t i=1;i<edges.size();++i)gap=std::min(gap,edges[i]-edges[i-1]);
  return gap*.25;
}
} // namespace

std::pair<size_t,size_t> TableHtmlOcrCoverage(const std::string &html,const std::vector<TableText> &texts) {
  if(html.empty() || texts.empty())return {0,0};
  const auto normalize=[](const std::string &input) {
    // The producer uses html.escape; decode once before removing markup, as
    // in BatchAnalyze._table_html_ocr_coverage (including escaped <...> text).
    std::string decoded;
    for(size_t i=0;i<input.size();) {
      if(input[i]=='&') {
        const size_t end=input.find(';',i+1);
        if(end!=std::string::npos && end-i<16) {
          const auto entity=input.substr(i+1,end-i-1);uint32_t cp=0;
          if(entity=="amp")cp='&';else if(entity=="lt")cp='<';else if(entity=="gt")cp='>';
          else if(entity=="quot")cp='"';else if(entity=="apos")cp='\'';else if(entity=="nbsp")cp=160;
          else if(!entity.empty() && entity[0]=='#')try{cp=std::stoul(entity.substr(entity.size()>1&&(entity[1]=='x'||entity[1]=='X')?2:1),nullptr,entity.size()>1&&(entity[1]=='x'||entity[1]=='X')?16:10);}catch(...){}
          if(cp>0 && cp<=0x10ffff) {
            if(cp<128)decoded+=char(cp);
            else if(cp<2048){decoded+=char(0xc0|(cp>>6));decoded+=char(0x80|(cp&63));}
            else if(cp<65536){decoded+=char(0xe0|(cp>>12));decoded+=char(0x80|((cp>>6)&63));decoded+=char(0x80|(cp&63));}
            else {decoded+=char(0xf0|(cp>>18));decoded+=char(0x80|((cp>>12)&63));decoded+=char(0x80|((cp>>6)&63));decoded+=char(0x80|(cp&63));}
            i=end+1;continue;
          }
        }
      }
      decoded+=input[i++];
    }
    std::string stripped;
    for(size_t i=0;i<decoded.size();) {
      const auto end=decoded[i]=='<'?decoded.find('>',i+1):std::string::npos;
      if(end!=std::string::npos && end>i+1){i=end+1;continue;}
      stripped+=decoded[i++];
    }
    decoded=std::move(stripped);
    std::string result;
    for(size_t i=0;i<decoded.size();) {
      const size_t start=i;const auto c=static_cast<unsigned char>(decoded[i++]);uint32_t cp=c;int rest=0;
      if((c&0xe0)==0xc0){cp=c&31;rest=1;}else if((c&0xf0)==0xe0){cp=c&15;rest=2;}else if((c&0xf8)==0xf0){cp=c&7;rest=3;}
      while(rest-- && i<decoded.size())cp=(cp<<6)|(static_cast<unsigned char>(decoded[i++])&63);
      if(!(cp==32 || (cp>=9&&cp<=13) || (cp>=28&&cp<=31) || cp==0x85 || cp==0xa0 || cp==0x1680 || (cp>=0x2000&&cp<=0x200a) || cp==0x2028 || cp==0x2029 || cp==0x202f || cp==0x205f || cp==0x3000))result+=decoded.substr(start,i-start);
    }
    return result;
  };
  auto lower=html;for(auto &c:lower)if(c>='A'&&c<='Z')c+=32;
  std::vector<std::string> cells;
  for(size_t pos=0;pos<lower.size();) {
    const auto start=std::min(lower.find("<td",pos),lower.find("<th",pos));if(start==std::string::npos)break;
    pos=start+3;
    if(pos<lower.size() && (std::isalnum(static_cast<unsigned char>(lower[pos])) || lower[pos]=='_'))continue;
    const auto begin=lower.find('>',pos);if(begin==std::string::npos)break;
    const auto end=std::min(lower.find("</td>",begin+1),lower.find("</th>",begin+1));if(end==std::string::npos)break;
    cells.push_back(normalize(html.substr(begin+1,end-begin-1)));pos=end+5;
  }
  std::map<std::string,size_t> required;
  for(const auto &text:texts)if(text.score>=.8){const auto token=normalize(text.text);if(!token.empty())++required[token];}
  size_t matched=0,total=0;
  for(const auto &item:required) {
    const auto &token=item.first;const auto length=std::count_if(token.begin(),token.end(),[](unsigned char c){return (c&0xc0)!=0x80;});size_t available=0;
    for(const auto &value:cells) {
      if(length<=2)available+=value==token;
      else for(size_t pos=0;(pos=value.find(token,pos))!=std::string::npos;pos+=token.size())++available;
    }
    matched+=std::min(available,item.second);total+=item.second;
  }
  return {matched,total};
}

std::string EscapeTableText(const std::string &text) {
  std::string out;
  for(char c:text) {
    if(c=='&')out+="&amp;";else if(c=='<')out+="&lt;";else if(c=='>')out+="&gt;";
    else if(c=='\"')out+="&quot;";else if(c=='\'')out+="&#x27;";else out+=c;
  }
  return out;
}

void MatchTableText(std::vector<TableCell> &cells,const std::vector<TableText> &texts) {
  if(cells.empty())return;
  std::vector<double> xs,ys;
  for(auto &c:cells){c.texts.clear();xs.insert(xs.end(),{c.bbox[0],c.bbox[2]});ys.insert(ys.end(),{c.bbox[1],c.bbox[3]});}
  xs=Cluster(xs,8);ys=Cluster(ys,8);
  std::vector<TableText> columns,rows;
  for(const auto &text:texts) {
    std::vector<double> inner;
    for(double x:xs)if(text.bbox[0]+6<x && x<text.bbox[2]-6)inner.push_back(x);
    std::istringstream words(text.text);std::vector<std::string> parts;std::string word;
    while(words>>word)parts.push_back(word);
    if(!inner.empty() && parts.size()==inner.size()+1) {
      inner.insert(inner.begin(),text.bbox[0]);inner.push_back(text.bbox[2]);
      for(size_t i=0;i<parts.size();++i)columns.push_back({{inner[i],text.bbox[1],inner[i+1],text.bbox[3]},parts[i],text.score});
    } else columns.push_back(text);
  }
  for(const auto &text:columns) {
    std::vector<double> inner;const double margin=std::max(6.0,(text.bbox[3]-text.bbox[1])*.3);
    for(double y:ys)if(text.bbox[1]+margin<y && y<text.bbox[3]-margin)inner.push_back(y);
    if(inner.empty())rows.push_back(text);
    else {
      inner.insert(inner.begin(),text.bbox[1]);inner.push_back(text.bbox[3]);
      for(size_t i=0;i+1<inner.size();++i)rows.push_back({{text.bbox[0],inner[i],text.bbox[2],inner[i+1]},text.text,text.score});
    }
  }
  for(const auto &text:rows) {
    TableCell *best=nullptr;double score=0;
    for(auto &cell:cells){const double candidate=MatchScore(cell.bbox,text.bbox);if(candidate>score){score=candidate;best=&cell;}}
    if(best)best->texts.push_back(text);
  }
  for(auto &cell:cells)std::stable_sort(cell.texts.begin(),cell.texts.end(),[](const auto &a,const auto &b){return a.bbox[1]!=b.bbox[1]?a.bbox[1]<b.bbox[1]:a.bbox[0]<b.bbox[0];});
}

std::string RenderTableCells(const std::vector<TableCell> &cells) {
  if(cells.empty())return {};
  std::vector<double> xs,ys;
  for(const auto &c:cells){xs.push_back(c.bbox[0]);ys.push_back(c.bbox[1]);}
  xs=Cluster(xs,15);ys=Cluster(ys,12);
  const double xm=Margin(xs),ym=Margin(ys);
  struct Placement {size_t cell;int r0,r1,c0,c1;};
  std::vector<Placement> placements;
  for(size_t i=0;i<cells.size();++i){const auto &b=cells[i].bbox;auto cols=Span(b[0],b[2],xs,xm),rows=Span(b[1],b[3],ys,ym);placements.push_back({i,rows.front(),rows.back(),cols.front(),cols.back()});}
  std::stable_sort(placements.begin(),placements.end(),[&](const auto &a,const auto &b){if(a.r0!=b.r0)return a.r0<b.r0;if(a.c0!=b.c0)return a.c0<b.c0;return cells[a.cell].bbox[0]<cells[b.cell].bbox[0];});
  std::map<std::pair<int,int>,Placement> grid;std::set<std::pair<int,int>> occupied,covered;
  for(auto p:placements) {
    const int span=p.c1-p.c0+1;
    for(;;) {
      bool conflict=false;for(int k=0;k<span;++k)if(occupied.count({p.r0,p.c0+k})){conflict=true;break;}
      if(!conflict)break;
      ++p.c0;if(p.c0+span-1>=int(xs.size())){p.c0=int(xs.size())-span;break;}
    }
    p.c1=p.c0+span-1;grid.insert_or_assign({p.r0,p.c0},p);
    for(int r=p.r0;r<=p.r1;++r)for(int c=p.c0;c<=p.c1;++c)occupied.insert({r,c});
  }
  for(const auto &[key,p]:grid)for(int r=p.r0;r<=p.r1;++r)for(int c=p.c0;c<=p.c1;++c)if(r!=p.r0||c!=p.c0)covered.insert({r,c});
  std::ostringstream out;out<<"<table>\n";
  for(int r=0;r<int(ys.size());++r) {
    out<<"  <tr>\n";
    for(int c=0;c<int(xs.size());++c) {
      if(covered.count({r,c}))continue;
      const auto it=grid.find({r,c});
      if(it==grid.end()){out<<"    <td></td>\n";continue;}
      const auto &p=it->second;out<<"    <td";
      if(p.c1>p.c0)out<<" colspan=\""<<p.c1-p.c0+1<<"\"";
      if(p.r1>p.r0)out<<" rowspan=\""<<p.r1-p.r0+1<<"\"";
      out<<">";bool first=true;
      for(const auto &t:cells[p.cell].texts){if(!first)out<<"<br>";first=false;out<<t.text;}
      out<<"</td>\n";
    }
    out<<"  </tr>\n";
  }
  out<<"</table>";return out.str();
}
} // namespace file2md
