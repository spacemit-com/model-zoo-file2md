#include "models/table_model.hpp"
#include "runtime/onnx_runtime.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <map>
#include <numeric>
#include <regex>
#include <opencv2/imgproc.hpp>
#include <set>
#include <sstream>

namespace file2md {namespace fs=std::filesystem;
namespace{
struct Cell{BBox box;float score=0;std::vector<TextLine>texts;};
std::vector<float>Cluster(std::vector<float>values,float threshold){if(values.empty())return{};std::sort(values.begin(),values.end());std::vector<float>out,group{values[0]};for(size_t i=1;i<values.size();++i){if(values[i]-group.back()<=threshold)group.push_back(values[i]);else{out.push_back(std::accumulate(group.begin(),group.end(),0.0f)/group.size());group={values[i]};}}out.push_back(std::accumulate(group.begin(),group.end(),0.0f)/group.size());return out;}
int Nearest(const std::vector<float>&v,float value){return std::min_element(v.begin(),v.end(),[&](float a,float b){return std::abs(a-value)<std::abs(b-value);})-v.begin();}
std::string Escape(std::string value){std::string out;for(char c:value){if(c=='|')out+="\\|";else if(c=='\n'||c=='\r')out+=' ';else out+=c;}return out;}
std::string HtmlEscape(std::string value){std::string out;for(char c:value){if(c=='&')out+="&amp;";else if(c=='<')out+="&lt;";else if(c=='>')out+="&gt;";else if(c=='\"')out+="&quot;";else if(c=='\n'||c=='\r')out+=' ';else out+=c;}return out;}
// MFR emits table formulas as tokenised LaTeX (for example
// "$3 . 8 7 \\pm 0 . 4 4$").  MinerU deliberately renders this narrow
// class of statistical values as plain text while retaining structural
// formulas such as $x_i^2$ and $\\frac{1}{2}$.  Keep the same conservative
// boundary here: only a complete dollar-delimited expression containing
// numbers, punctuation and the small set of scalar operators is rewritten.
std::string NormalizeNumericFormulaText(const std::string&text){
    if(text.empty())return text;
    const bool delimited=text.size()>=2&&text.front()=='$'&&text.back()=='$';
    std::string s=delimited?text.substr(1,text.size()-2):text;
    if(s.empty())return text;
    // Formula OCR sometimes emits a vertical stroke for the digit one and
    // the TeX spacing command `\\:` between numeric tokens.  In this
    // numeric-only path they are scanner artifacts, not absolute-value
    // notation: preserve the one, discard the spacing command.
    for(size_t pos=0;(pos=s.find("\\:",pos))!=std::string::npos;)s.replace(pos,2," ");
    // MFR sometimes wraps an otherwise plain scalar statistical value in a
    // visual-only accent/font command. These decorations carry no semantic
    // value in numeric table cells and prevent the numeric-only normalizer
    // below from recognizing the value. Remove only this small formatting
    // set; any other TeX command still makes the conservative path bail out.
    static const std::array<std::string,8>formatting={
        "\\overline","\\underline","\\mathbf","\\mathrm",
        "overline","underline","mathbf","mathrm"
    };
    for(const auto&command:formatting){
        size_t pos=0;while((pos=s.find(command,pos))!=std::string::npos)
            s.erase(pos,command.size());
    }
    s.erase(std::remove(s.begin(),s.end(),'{'),s.end());
    s.erase(std::remove(s.begin(),s.end(),'}'),s.end());
    // OCR frequently inserts vertical bars around individual digits (for
    // example `$| 3 5 . 8 9 \\pm \\: | 4 . | 1$`).  In a table numeric cell
    // these bars are separators/artifacts, not absolute-value delimiters;
    // discard them before collapsing token spaces.
    s.erase(std::remove(s.begin(),s.end(),'|'),s.end());
    static const std::vector<std::pair<std::string,std::string>>ops={
        {"\\approx","≈"},{"\\times","×"},{"\\leq","≤"},{"\\geq","≥"},
        {"\\neq","≠"},{"\\cdot","·"},{"\\div","÷"},{"\\pm","±"},
        {"\\le","≤"},{"\\ge","≥"}
    };
    // Replace known operators with a sentinel.  Any remaining backslash is
    // an unsupported structural command and must be left untouched.
    constexpr char marker='\x1f';
    for(size_t index=0;index<ops.size();++index){
        size_t pos=0;
        while((pos=s.find(ops[index].first,pos))!=std::string::npos){
            std::string token;token.push_back(marker);token.push_back(static_cast<char>(index));
            s.replace(pos,ops[index].first.size(),token);pos+=token.size();
        }
    }
    for(size_t i=0;i<s.size();++i){
        const char c=s[i];
        if(c==marker&&i+1<s.size()){++i;continue;}
        const unsigned char u=static_cast<unsigned char>(c);
        if(c==marker||std::isdigit(u)||std::isspace(u)||c=='.'||c==','||c=='+'||c=='-'||
           c=='/'||c=='*'||c=='<'||c=='>'||c=='='||c=='%'||c=='('||c==')')continue;
        return text;
    }
    std::string out;std::string numeric;
    auto flush_numeric=[&]{for(char c:numeric)if(c!=' '&&!std::isspace(static_cast<unsigned char>(c)))out.push_back(c);numeric.clear();};
    for(size_t i=0;i<s.size();++i){
        const char c=s[i];
        if(c==marker&&i+1<s.size()){
            flush_numeric();
            const unsigned char index=static_cast<unsigned char>(s[++i]);
            if(index>=ops.size())return text;
            if(!out.empty()&&out.back()!=' ')out.push_back(' ');
            out+=ops[index].second;out.push_back(' ');
        } else numeric.push_back(c);
    }
    flush_numeric();
    while(!out.empty()&&out.back()==' ')out.pop_back();
    if(out.empty())return text;
    // Only rewrite dollar-delimited cells, or cells that are clearly a
    // complete tokenised numeric expression.  This keeps ordinary OCR text
    // untouched while allowing the table OCR path to normalize every cell.
    if(!delimited){
        bool numeric=false;for(char c:out)if(std::isdigit(static_cast<unsigned char>(c))){numeric=true;break;}
        if(!numeric)return text;
    }
    return out;
}
std::string FixUtf8Mojibake(const std::string&text){
    auto decode=[](const std::string&s,std::vector<uint32_t>*out){
        out->clear();
        for(size_t i=0;i<s.size();){
            const unsigned char c=s[i];uint32_t cp=0;size_t n=0;
            if(c<0x80){cp=c;n=1;}
            else if((c&0xe0)==0xc0){cp=c&0x1f;n=2;}
            else if((c&0xf0)==0xe0){cp=c&0x0f;n=3;}
            else if((c&0xf8)==0xf0){cp=c&0x07;n=4;}
            else return false;
            if(i+n>s.size())return false;
            for(size_t j=1;j<n;++j){const unsigned char x=s[i+j];if((x&0xc0)!=0x80)return false;cp=(cp<<6)|(x&0x3f);}
            if((n==2&&cp<0x80)||(n==3&&cp<0x800)||(n==4&&cp<0x10000)||cp>0x10ffff||(cp>=0xd800&&cp<=0xdfff))return false;
            out->push_back(cp);i+=n;
        }
        return true;
    };
    auto cp1252=[](uint32_t cp,int*byte){
        // U+0080..U+009F can survive a Latin-1 decode literally (for
        // example U+008F in "åº"). Preserve those byte values as well as
        // the printable CP1252 punctuation mappings below.
        if(cp<=0xff){*byte=static_cast<int>(cp);return true;}
        static const std::map<uint32_t,int>extra={{0x20ac,0x80},{0x201a,0x82},{0x0192,0x83},{0x201e,0x84},{0x2026,0x85},{0x2020,0x86},{0x2021,0x87},{0x02c6,0x88},{0x2030,0x89},{0x0160,0x8a},{0x2039,0x8b},{0x0152,0x8c},{0x017d,0x8e},{0x2018,0x91},{0x2019,0x92},{0x201c,0x93},{0x201d,0x94},{0x2022,0x95},{0x2013,0x96},{0x2014,0x97},{0x02dc,0x98},{0x2122,0x99},{0x0161,0x9a},{0x203a,0x9b},{0x0153,0x9c},{0x017e,0x9e},{0x0178,0x9f}};
        const auto it=extra.find(cp);if(it==extra.end())return false;*byte=it->second;return true;
    };
    auto quality=[&](const std::string&s){
        std::vector<uint32_t>cps;if(!decode(s,&cps))return std::pair<int,int>{-1,1000000};
        int readable=0,suspicious=0;
        for(const auto cp:cps){
            if((cp>=0x3400&&cp<=0x9fff)||(cp>=0x20000&&cp<=0x2fa1f))readable+=8;
            else if(cp>=0x80&&cp<=0xff)suspicious+=2;
            else if(cp==0x20ac||cp==0x201a||cp==0x201e||cp==0x2026||cp==0x0152||cp==0x0153)suspicious+=2;
            else if(cp>=0x20&&cp<0x7f)++readable;
        }
        return std::pair<int,int>{readable,suspicious};
    };
    std::string out=text;
    // Some table OCR/PDF text paths expose UTF-8 bytes after one or even two
    // accidental CP1252 decodes ("文章" -> "æ–‡ç« " -> "Ã¦â€¦").
    // Reverse that conversion only when the candidate is valid UTF-8 and its
    // CJK/readability score improves, so normal English, formulas and symbols
    // such as ± remain untouched.
    for(int pass=0;pass<2;++pass){
        std::vector<uint32_t>cps;if(!decode(out,&cps))break;
        std::string candidate;candidate.reserve(cps.size());bool convertible=true;
        for(const auto cp:cps){int byte=0;if(!cp1252(cp,&byte)){convertible=false;break;}candidate.push_back(static_cast<char>(byte));}
        if(!convertible)break;
        std::vector<uint32_t>check;if(!decode(candidate,&check))break;
        const auto before=quality(out),after=quality(candidate);
        if(after.first+after.second*2<=before.first-before.second)break;
        out=std::move(candidate);
    }
    const std::string bad={char(0xC3),char(0x82),char(0xC2),char(0xB1)};
    const std::string good={char(0xC2),char(0xB1)};
    size_t p=0;while((p=out.find(bad,p))!=std::string::npos){out.replace(p,bad.size(),good);p+=good.size();}
    return out;
}
float MinGap(const std::vector<float>&values){if(values.size()<2)return 0;float gap=1e30f;for(size_t i=1;i<values.size();++i)gap=std::min(gap,values[i]-values[i-1]);return gap;}
std::vector<int>Covered(float start,float end,const std::vector<float>&boundaries,float margin){std::vector<int>result;const float lo=start-margin,hi=end-margin;for(size_t i=0;i<boundaries.size();++i)if(boundaries[i]>=lo&&boundaries[i]<hi)result.push_back((int)i);if(result.empty())result.push_back(Nearest(boundaries,start));return result;}
std::string CellText(const Cell&cell,bool html){std::string text;static const std::regex markdown_image("^!\\[[^]]*\\]\\(([^)]+)\\)$");for(const auto&line:cell.texts){if(!text.empty())text+=html?"<br>":" ";if(html){std::smatch match;if(std::regex_match(line.text,match,markdown_image))text+="<img src=\""+HtmlEscape(match[1].str())+"\">";else text+=HtmlEscape(FixUtf8Mojibake(NormalizeNumericFormulaText(line.text)));}else text+=Escape(line.text);}return text;}
}
struct TableModel::Impl{
    OnnxSession classifier,wired,wireless;
    Impl(const fs::path&root,SpacemiT::File2MDProvider,int threads)
      :classifier((root/"TabCls/paddle_table_cls/PP-LCNet_x1_0_table_cls.onnx").string(),SpacemiT::File2MDProvider::kCpu,threads),
       wired((root/"TabRec/RtdetrTable/rtdetr_l_wired.onnx").string(),SpacemiT::File2MDProvider::kCpu,threads),
       wireless((root/"TabRec/RtdetrTable/rtdetr_l_wireless.onnx").string(),SpacemiT::File2MDProvider::kCpu,threads){}
    bool IsWired(const cv::Mat&rgb){
        float scale=256.0f/std::min(rgb.rows,rgb.cols);cv::Mat resized;cv::resize(rgb,resized,{int(std::round(rgb.cols*scale)),int(std::round(rgb.rows*scale))});int x=(resized.cols-224)/2,y=(resized.rows-224)/2;cv::Mat crop=resized(cv::Rect(x,y,224,224)),f32;crop.convertTo(f32,CV_32FC3,1.0/255.0);std::vector<cv::Mat>ch(3);cv::split(f32,ch);float mean[]={.485,.456,.406},sd[]={.229,.224,.225};std::vector<float>data(3*224*224);for(int c=0;c<3;++c){ch[c]=(ch[c]-mean[c])/sd[c];std::copy(ch[c].begin<float>(),ch[c].end<float>(),data.begin()+c*224*224);}std::array<int64_t,4>shape{1,3,224,224};auto tensor=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),4);const char*in[]={"x"};auto names=classifier.OutputNames();const char*out[]={names[0].c_str()};auto values=classifier.Get().Run(Ort::RunOptions{nullptr},in,&tensor,1,out,1);const float*p=values[0].GetTensorData<float>();return p[0]>=p[1];
    }
    std::vector<Cell>Detect(const cv::Mat&rgb,bool is_wired){
        cv::Mat resized,f32;cv::resize(rgb,resized,{640,640});resized.convertTo(f32,CV_32FC3,1.0/255.0);std::vector<cv::Mat>ch(3);cv::split(f32,ch);std::vector<float>data(3*640*640);for(int c=0;c<3;++c)std::copy(ch[c].begin<float>(),ch[c].end<float>(),data.begin()+c*640*640);std::array<int64_t,4>image_shape{1,3,640,640};std::array<int64_t,2>pair_shape{1,2};float im_shape[]={640,640},scale_factor[]={640.0f/rgb.rows,640.0f/rgb.cols};auto image=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),image_shape.data(),4);auto ishape=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),im_shape,2,pair_shape.data(),2);auto sf=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),scale_factor,2,pair_shape.data(),2);std::array<Ort::Value,3>inputs{std::move(ishape),std::move(image),std::move(sf)};const char*in[]={"im_shape","image","scale_factor"};const char*out[]={"fetch_name_0","fetch_name_1"};auto&session=is_wired?wired.Get():wireless.Get();auto values=session.Run(Ort::RunOptions{nullptr},in,inputs.data(),3,out,2);auto info=values[0].GetTensorTypeAndShapeInfo();size_t rows=info.GetElementCount()/6;const float*p=values[0].GetTensorData<float>();std::vector<Cell>cells;for(size_t i=0;i<rows;++i){const float*r=p+i*6;if(r[1]<.3f)continue;cells.push_back({{r[2],r[3],r[4],r[5]},r[1],{}});}return cells;
    }
};
TableModel::TableModel(const std::string&root,SpacemiT::File2MDProvider provider,int threads):impl_(std::make_unique<Impl>(root,provider,threads)){}TableModel::~TableModel()=default;
std::string TableModel::Predict(const cv::Mat&rgb,const std::vector<TextLine>&lines){
    if(rgb.empty())return{};
    auto cells=impl_->Detect(rgb,impl_->IsWired(rgb));
    if(cells.empty())return{};
    for(const auto&line:lines){float cx=(line.bbox.x1+line.bbox.x2)/2,cy=(line.bbox.y1+line.bbox.y2)/2;Cell*best=nullptr;float distance=1e30f;for(auto&cell:cells)if(cx>=cell.box.x1&&cx<=cell.box.x2&&cy>=cell.box.y1&&cy<=cell.box.y2){float ccx=(cell.box.x1+cell.box.x2)/2,ccy=(cell.box.y1+cell.box.y2)/2;float d=std::pow((cx-ccx)/std::max(1.0f,cell.box.Width()),2)+std::pow((cy-ccy)/std::max(1.0f,cell.box.Height()),2);if(d<distance){distance=d;best=&cell;}}if(best)best->texts.push_back(line);}
    for(auto&cell:cells)std::sort(cell.texts.begin(),cell.texts.end(),[](const auto&a,const auto&b){if(std::abs(a.bbox.y1-b.bbox.y1)>5)return a.bbox.y1<b.bbox.y1;return a.bbox.x1<b.bbox.x1;});
    std::vector<float>xs,ys;for(const auto&cell:cells){xs.push_back(cell.box.x1);ys.push_back(cell.box.y1);}auto cols=Cluster(xs,15),rows=Cluster(ys,12);if(cols.empty()||rows.empty())return{};const float col_margin=MinGap(cols)*.25f,row_margin=MinGap(rows)*.25f;
    struct Placement{Cell*cell;int r0,r1,c0,c1;};std::vector<Placement>placements;for(auto&cell:cells){auto covered_cols=Covered(cell.box.x1,cell.box.x2,cols,col_margin),covered_rows=Covered(cell.box.y1,cell.box.y2,rows,row_margin);placements.push_back({&cell,covered_rows.front(),covered_rows.back(),covered_cols.front(),covered_cols.back()});}
    std::sort(placements.begin(),placements.end(),[](const auto&a,const auto&b){if(a.r0!=b.r0)return a.r0<b.r0;if(a.c0!=b.c0)return a.c0<b.c0;return a.cell->box.x1<b.cell->box.x1;});std::set<std::pair<int,int>>occupied;std::map<std::pair<int,int>,Placement>grid;
    for(auto placement:placements){const int span=placement.c1-placement.c0+1;while(placement.c0+span<=(int)cols.size()){bool conflict=false;for(int c=0;c<span;++c)conflict|=occupied.count({placement.r0,placement.c0+c})>0;if(!conflict)break;++placement.c0;}if(placement.c0+span>(int)cols.size())placement.c0=std::max(0,(int)cols.size()-span);placement.c1=placement.c0+span-1;auto key=std::make_pair(placement.r0,placement.c0);auto existing=grid.find(key);if(existing!=grid.end()&&existing->second.cell->score>=placement.cell->score)continue;grid[key]=placement;for(int r=placement.r0;r<=placement.r1;++r)for(int c=placement.c0;c<=placement.c1;++c)occupied.insert({r,c});}
    std::ostringstream out;std::set<std::pair<int,int>>covered_cells;for(const auto&[key,p]:grid)for(int r=p.r0;r<=p.r1;++r)for(int c=p.c0;c<=p.c1;++c)if(r!=p.r0||c!=p.c0)covered_cells.insert({r,c});out<<"<table>\n";for(int r=0;r<(int)rows.size();++r){out<<"  <tr>\n";for(int c=0;c<(int)cols.size();++c){if(covered_cells.count({r,c}))continue;auto it=grid.find({r,c});if(it==grid.end()){out<<"    <td></td>\n";continue;}const auto&p=it->second;out<<"    <td";if(p.c1>p.c0)out<<" colspan=\""<<(p.c1-p.c0+1)<<"\"";if(p.r1>p.r0)out<<" rowspan=\""<<(p.r1-p.r0+1)<<"\"";out<<">"<<CellText(*p.cell,true)<<"</td>\n";}out<<"  </tr>\n";}out<<"</table>\n";auto result=out.str();const std::string bad={char(0xC3),char(0x82),char(0xC2),char(0xB1)},good={char(0xC2),char(0xB1)};for(size_t pos=0;(pos=result.find(bad,pos))!=std::string::npos;){result.replace(pos,bad.size(),good);pos+=good.size();}return result;
}
}
