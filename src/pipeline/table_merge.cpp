#include "pipeline/table_merge.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <libxml/HTMLparser.h>
#include <libxml/tree.h>
#include <locale>
#include <map>
#include <memory>
#include <set>
#include <sstream>

namespace file2md {
namespace {
using Node=xmlNodePtr;
std::vector<uint32_t> Codepoints(const std::string &text) {
  std::vector<uint32_t> out;
  for(size_t i=0;i<text.size();) {
    const auto c=static_cast<unsigned char>(text[i++]);uint32_t cp=c;int rest=0;
    if((c&0xe0)==0xc0){cp=c&31;rest=1;}else if((c&0xf0)==0xe0){cp=c&15;rest=2;}else if((c&0xf8)==0xf0){cp=c&7;rest=3;}
    while(rest-- && i<text.size())cp=(cp<<6)|(static_cast<unsigned char>(text[i++])&63);
    out.push_back(cp);
  }
  return out;
}
std::string Utf8(uint32_t c) {
  std::string s;
  if(c<128)s+=char(c);
  else if(c<2048){s+=char(0xc0|(c>>6));s+=char(0x80|(c&63));}
  else if(c<65536){s+=char(0xe0|(c>>12));s+=char(0x80|((c>>6)&63));s+=char(0x80|(c&63));}
  else {s+=char(0xf0|(c>>18));s+=char(0x80|((c>>12)&63));s+=char(0x80|((c>>6)&63));s+=char(0x80|(c&63));}
  return s;
}
bool Space(uint32_t c) {
  return c==32 || (c>=9&&c<=13) || (c>=0x1c&&c<=0x1f) || c==0x85 || c==0xa0 || c==0x1680 ||
    (c>=0x2000&&c<=0x200a) || c==0x2028 || c==0x2029 || c==0x202f || c==0x205f || c==0x3000;
}
std::string Normalized(const std::string &text) {
  std::string out;
  for(auto cp:Codepoints(text)){if(cp>=0xff01&&cp<=0xff5e)cp-=0xfee0;if(!Space(cp))out+=Utf8(cp);}
  return out;
}
bool Tag(Node node,const char *name) {return node && node->type==XML_ELEMENT_NODE && !xmlStrcasecmp(node->name,BAD_CAST name);}
std::vector<Node> Find(Node parent,std::initializer_list<const char *> names) {
  std::vector<Node> result;
  std::function<void(Node)> visit=[&](Node node){for(;node;node=node->next){for(auto name:names)if(Tag(node,name)){result.push_back(node);break;}visit(node->children);}};
  if(parent)visit(parent->children);return result;
}
std::string Text(Node node) {
  if(!node)return {};auto *raw=xmlNodeGetContent(node);std::string s=raw?reinterpret_cast<const char *>(raw):"";xmlFree(raw);return s;
}
int Span(Node node,const char *name) {
  auto *raw=xmlGetProp(node,BAD_CAST name);if(!raw)return 1;int value=1;
  try{value=std::max(1,std::stoi(reinterpret_cast<const char *>(raw)));}catch(...){}
  xmlFree(raw);return value;
}
void SetSpan(Node node,const char *name,int value) {
  const auto s=std::to_string(value);xmlSetProp(node,BAD_CAST name,BAD_CAST s.c_str());
}
bool Semantic(Node cell) {
  if(!Normalized(Text(cell)).empty())return true;
  return !Find(cell,{"img","svg","math","eq","table","figure","object","embed","canvas"}).empty();
}
using Marker=std::pair<int,int>;
using Grid=std::map<int,std::map<int,Marker>>;
struct Metrics {int effective=0,actual=0,segments=0;};
struct Scan {
  Grid grid,tail;std::vector<Metrics> rows;int columns=0,last=-1;
};
Scan ScanRows(const std::vector<Node> &rows,const Grid &initial={}) {
  Scan s;s.grid=initial;
  for(const auto &r:initial)if(!r.second.empty())s.columns=std::max(s.columns,r.second.rbegin()->first+1);
  for(size_t i=0;i<rows.size();++i) {
    int col=0,actual=0;const auto cells=Find(rows[i],{"td","th"});
    for(size_t j=0;j<cells.size();++j) {
      while(s.grid[int(i)].count(col))++col;
      const int cs=Span(cells[j],"colspan"),rs=Span(cells[j],"rowspan");actual+=cs;
      for(int r=0;r<rs;++r)for(int c=0;c<cs;++c)s.grid[int(i)+r][col+c]={int(i),int(j)};
      col+=cs;s.columns=std::max(s.columns,col);
    }
    const auto &occupied=s.grid[int(i)];int effective=occupied.empty()?0:occupied.rbegin()->first+1;
    int segments=0,last_col=-2;Marker previous{-2,-2};
    for(const auto &c:occupied){if(c.first!=last_col+1 || c.second!=previous)++segments;last_col=c.first;previous=c.second;}
    s.rows.push_back({effective,actual,segments});s.columns=std::max(s.columns,effective);
    if(!cells.empty())s.last=int(i);
  }
  for(const auto &r:s.grid)if(r.first>=int(rows.size()))s.tail[r.first-int(rows.size())]=r.second;
  return s;
}
std::vector<int> Mapping(const std::vector<Node> &rows,int target,const Grid &initial={}) {
  if(target<0 || target>=int(rows.size()))return {};
  const auto scan=ScanRows({rows.begin(),rows.begin()+target+1},initial);
  const auto &occupied=scan.grid.at(target);int col=0;std::vector<int> result;
  for(auto cell:Find(rows[target],{"td","th"})) {
    while(occupied.count(col) && occupied.at(col).first<target)++col;
    result.push_back(col);col+=Span(cell,"colspan");
  }
  return result;
}
struct Table {
  std::unique_ptr<xmlDoc,decltype(&xmlFreeDoc)> doc{nullptr,xmlFreeDoc};Node root=nullptr,body=nullptr;
  std::vector<Node> rows;Scan scan;
  explicit Table(const std::string &html) {
    if(html.empty())return;
    doc.reset(htmlReadMemory(html.data(),int(html.size()),nullptr,"UTF-8",HTML_PARSE_RECOVER|HTML_PARSE_NOERROR|HTML_PARSE_NOWARNING|HTML_PARSE_NONET));
    if(!doc)return;
    std::function<void(Node)> visit=[&](Node n){for(;n;n=n->next){if(n->type==XML_TEXT_NODE){const auto value=Text(n);bool all=!value.empty();for(auto cp:Codepoints(value))all=all&&Space(cp);if(all)xmlNodeSetContent(n,BAD_CAST(value.find('\n')!=std::string::npos?"\n":" "));}visit(n->children);}};
    visit(xmlDocGetRootElement(doc.get()));
    const auto element=xmlDocGetRootElement(doc.get());
    const auto tables=Tag(element,"table")?std::vector<Node>{element}:Find(element,{"table"});if(tables.empty())return;
    root=tables.front();const auto bodies=Find(root,{"tbody"});body=bodies.empty()?root:bodies.front();Refresh();
  }
  void Refresh(){rows=Find(root,{"tr"});scan=ScanRows(rows);}
};
bool SameTexts(Node a,Node b) {
  const auto x=Find(a,{"td","th"}),y=Find(b,{"td","th"});if(x.size()!=y.size())return false;
  for(size_t i=0;i<x.size();++i)if(Normalized(Text(x[i]))!=Normalized(Text(y[i])))return false;
  return true;
}
bool SameSpans(Node a,Node b,bool rowspans) {
  const auto x=Find(a,{"td","th"}),y=Find(b,{"td","th"});if(x.size()!=y.size())return false;
  for(size_t i=0;i<x.size();++i)if(Span(x[i],"colspan")!=Span(y[i],"colspan") ||
      (rowspans && Span(x[i],"rowspan")!=Span(y[i],"rowspan")))return false;
  return true;
}
int HeaderCount(const Table &a,const Table &b) {
  const int limit=std::min({5,int(a.rows.size()),int(b.rows.size())});int count=0;
  while(count<limit && a.scan.rows[count].effective==b.scan.rows[count].effective &&
      SameSpans(a.rows[count],b.rows[count],true) && SameTexts(a.rows[count],b.rows[count]))++count;
  if(!count)while(count<limit && SameTexts(a.rows[count],b.rows[count]) && a.scan.rows[count].segments==b.scan.rows[count].segments)++count;
  for(int i=0;i<count;++i)for(auto cell:Find(b.rows[i],{"td","th"}))
    count=std::min(int(b.rows.size()),std::max(count,i+Span(cell,"rowspan")));
  return count;
}
bool Compatible(const Table &a,const Table &b,int header) {
  if(!a.body || !b.body)return false;
  if(a.scan.columns==b.scan.columns)return true;
  if(a.scan.last<0 || header>=int(b.rows.size()) || header>=6)return false;
  const auto &x=a.scan.rows[a.scan.last],&y=b.scan.rows[header];
  return x.effective==y.effective || x.actual==y.actual || x.segments==y.segments;
}
void Adjust(Table &table,int start,int target,const std::vector<int> &structure,int visual,Node match) {
  for(size_t i=start;i<table.rows.size();++i) {
    auto cells=Find(table.rows[i],{"td","th"});const auto &m=table.scan.rows[i];
    if(cells.empty() || m.effective>=target || m.actual>=target)continue;
    if(int(cells.size())==visual && SameSpans(table.rows[i],match,false)) {
      if(cells.size()<=structure.size())for(size_t j=0;j<cells.size();++j)if(structure[j]>1)SetSpan(cells[j],"colspan",structure[j]);
    }else SetSpan(cells.back(),"colspan",Span(cells.back(),"colspan")+target-m.effective);
  }
}
void InsertCell(const std::vector<Node> &rows,int target,int column,Node cell) {
  const auto mapping=Mapping(rows,target);const auto cells=Find(rows[target],{"td","th"});
  for(size_t i=0;i<cells.size();++i)if(mapping[i]>=column){xmlAddPrevSibling(cells[i],cell);return;}
  xmlAddChild(rows[target],cell);
}
void ClipBlankRowspans(const std::vector<Node> &rows,const Grid &initial) {
  struct Move {Node cell;int row,col;};std::vector<Node> remove;std::vector<Move> moves;
  for(size_t i=0;i<rows.size();++i) {
    const auto cells=Find(rows[i],{"td","th"});const auto mapping=Mapping(rows,int(i));
    for(size_t j=0;j<cells.size();++j) {
      auto cell=cells[j];const int rs=Span(cell,"rowspan"),cs=Span(cell,"colspan");if(rs<=1 || Semantic(cell))continue;
      int overlap=0;
      while(overlap<rs) {
        const auto it=initial.find(int(i)+overlap);bool covered=it!=initial.end();
        if(covered)for(int c=mapping[j];c<mapping[j]+cs;++c)covered=covered&&it->second.count(c);
        if(!covered)break;++overlap;
      }
      if(!overlap || (rs>overlap && i+overlap>=rows.size()))continue;
      remove.push_back(cell);
      if(rs>overlap){auto copy=xmlCopyNode(cell,1);if(rs-overlap>1)SetSpan(copy,"rowspan",rs-overlap);else xmlUnsetProp(copy,BAD_CAST"rowspan");moves.push_back({copy,int(i)+overlap,mapping[j]});}
    }
  }
  for(auto cell:remove){xmlUnlinkNode(cell);xmlFreeNode(cell);}
  std::stable_sort(moves.begin(),moves.end(),[](const auto &a,const auto &b){return std::tie(a.row,a.col)>std::tie(b.row,b.col);});
  for(const auto &move:moves)InsertCell(rows,move.row,move.col,move.cell);
}
std::string Escape(const std::string &s,bool attribute=false) {
  std::string out;for(char c:s){if(c=='&')out+="&amp;";else if(c=='<')out+="&lt;";else if(c=='>')out+="&gt;";else if(c=='"'&&attribute)out+="&quot;";else out+=c;}return out;
}
std::string Serialize(Node node) {
  if(node->type==XML_TEXT_NODE)return Escape(Text(node));
  if(node->type==XML_COMMENT_NODE)return "<!--"+Text(node)+"-->";
  if(node->type!=XML_ELEMENT_NODE)return {};
  std::string name=reinterpret_cast<const char *>(node->name),result="<"+name;
  std::map<std::string,std::string> attrs;
  for(auto attr=node->properties;attr;attr=attr->next){auto raw=xmlGetProp(node,attr->name);attrs[reinterpret_cast<const char *>(attr->name)]=raw?reinterpret_cast<const char *>(raw):"";xmlFree(raw);}
  for(const auto &a:attrs)result+=' '+a.first+"=\""+Escape(a.second,true)+"\"";
  static const std::set<std::string> voids={"area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"};
  if(voids.count(name))return result+"/>";
  result+='>';for(auto child=node->children;child;child=child->next)result+=Serialize(child);
  return result+"</"+name+">";
}
DocumentBlock *Body(DocumentBlock &block) {
  if(block.visual_children.empty())return &block;
  for(auto &child:block.visual_children)if(child.type=="table")return &child;
  return nullptr;
}
bool Footnote(const DocumentBlock &b){return b.type=="vision_footnote" || b.type=="table_footnote";}
bool Caption(const DocumentBlock &b){return b.type=="figure_title" || b.type=="table_caption";}
bool Ignored(const DocumentBlock &b) {
  return b.type=="header" || b.type=="footer" || b.type=="page_number" || b.type=="page_footnote" || b.type=="aside_text" ||
    (b.text.empty() && b.latex.empty() && b.table_markdown.empty() && b.image_path.empty() && b.visual_children.empty());
}
bool CanMerge(DocumentBlock &previous,DocumentBlock &current) {
  auto *body=Body(current);if(!body)return false;
  int footnotes=0;for(const auto &child:previous.visual_children)footnotes+=Footnote(child);
  bool caption=false,continuation=false;
  for(const auto &child:current.visual_children)if(Caption(child)) {
    const bool marker=IsTableContinuationText(child.text);
    if(marker || child.bbox.y1<body->bbox.y2){caption=true;continuation=continuation||marker;}
  }
  if(caption ? (!continuation || footnotes>1) : footnotes>0)return false;
  const double width=std::min(previous.bbox.Width(),current.bbox.Width());
  return width>0 && std::abs(double(previous.bbox.Width())-current.bbox.Width())/width<.1;
}
} // namespace

bool IsTableContinuationText(const std::string &text) {
  auto chars=Codepoints(text);while(!chars.empty()&&Space(chars.front()))chars.erase(chars.begin());while(!chars.empty()&&Space(chars.back()))chars.pop_back();
  std::string normalized;
  for(auto c:chars){if(c>=0xff01&&c<=0xff5e)c-=0xfee0;if(c>='A'&&c<='Z')c+=32;normalized+=Utf8(c);}
  for(const auto *marker:{"(续)","(续表)","(续上表)","(continued)","(cont.)","(cont’d)","(…continued)","continued","续表"}) {
    const std::string s=marker;if(normalized.size()<s.size() || normalized.compare(normalized.size()-s.size(),s.size(),s))continue;
    if(s=="continued" && normalized.size()>s.size()) {
      const auto prefix=Codepoints(normalized.substr(0,normalized.size()-s.size()));
      static const std::locale unicode_locale = [] {
        try { return std::locale("C.UTF-8"); }
        catch (const std::exception &) { return std::locale::classic(); }
      }();
      if(!prefix.empty()&&std::isalpha(wchar_t(prefix.back()),unicode_locale))continue;
    }
    return true;
  }
  return normalized.find("(continued)")!=std::string::npos;
}

void MergeReferenceTables(DocumentIR &document) {
  for(size_t i=document.pages.size();i>1;--i) {
    auto &previous_page=document.pages[i-2],&current_page=document.pages[i-1];
    DocumentBlock *previous=nullptr,*current=nullptr;
    for(auto it=previous_page.blocks.rbegin();it!=previous_page.blocks.rend();++it)if(!Ignored(*it)){previous=&*it;break;}
    size_t current_index=0;
    for(;current_index<current_page.blocks.size();++current_index)if(!Ignored(current_page.blocks[current_index])){current=&current_page.blocks[current_index];break;}
    if(!previous || !current || previous->type!="table" || current->type!="table" || !CanMerge(*previous,*current))continue;
    auto *pb=Body(*previous),*cb=Body(*current);if(!pb || !cb)continue;
    Table a(pb->table_markdown),b(cb->table_markdown);const int header=HeaderCount(a,b);
    if(!Compatible(a,b,header))continue;
    if(header<int(b.rows.size())) {
      ClipBlankRowspans({b.rows.begin()+header,b.rows.end()},a.scan.tail);b.Refresh();
      if(!a.rows.empty() && header<int(b.rows.size())) {
        const int ac=a.scan.columns,bc=b.scan.columns;
        if(ac!=bc) {
          Node reference=ac>bc?a.rows.back():b.rows[header],match=ac>bc?b.rows[header]:a.rows.back();
          std::vector<int> structure;for(auto cell:Find(reference,{"td","th"}))structure.push_back(Span(cell,"colspan"));
          Adjust(ac>bc?b:a,ac>bc?header:0,std::max(ac,bc),structure,int(structure.size()),match);
        }
      }
    }
    for(size_t row=header;row<b.rows.size();++row){xmlUnlinkNode(b.rows[row]);xmlAddChild(a.body,xmlDocCopyNode(b.rows[row],a.doc.get(),1));xmlFreeNode(b.rows[row]);}
    pb->table_markdown=Serialize(a.root);previous->cross_page=true;
    std::vector<DocumentBlock> restored,footnotes;
    for(auto &child:current->visual_children) {
      if(Caption(child) && child.bbox.y1>=cb->bbox.y2 && !IsTableContinuationText(child.text)){auto copy=child;copy.type="text";restored.push_back(std::move(copy));}
      if(Footnote(child)){
        auto copy=child;copy.cross_page=true;
        // Reading orders belong to each source page. Rebase a moved note
        // after the retained table body, as the reference merger does.
        copy.order=pb->order+static_cast<int>(footnotes.size())+1;
        footnotes.push_back(std::move(copy));
      }
    }
    auto &children=previous->visual_children;
    children.erase(std::remove_if(children.begin(),children.end(),Footnote),children.end());
    for(auto &child:footnotes)children.push_back(std::move(child));
    current->visual_children.clear();current->table_markdown.clear();current->text.clear();current->image_path.clear();current->cross_page=true;
    current_page.blocks.insert(current_page.blocks.begin()+current_index+1,restored.begin(),restored.end());
    for(size_t k=0;k<current_page.blocks.size();++k)current_page.blocks[k].order=int(k);
  }
}
} // namespace file2md
