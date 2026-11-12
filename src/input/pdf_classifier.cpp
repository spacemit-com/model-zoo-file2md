#include "input/pdf_classifier.hpp"
#include "input/pdfium_renderer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <poppler/cpp/poppler-document.h>
#include <poppler/cpp/poppler-page.h>

namespace file2md {
namespace {

constexpr int kMaxSamplePages=10;
constexpr int kCharsPerPageThreshold=50;
constexpr double kHighImageCoverage=.8;
constexpr size_t kTextQualityMinChars=300;
constexpr double kBadTextRatio=.03;

struct PageSample {
    int index=0;
    double width=0;
    double height=0;
    std::vector<uint32_t> characters;
    std::vector<uint32_t> cleaned;
    std::map<std::string,size_t> font_counts;
    size_t raw_count=0;
    size_t abnormal=0;
    size_t unicode_map_errors=0;
    double image_coverage=-1;
};

std::string Utf8(const poppler::ustring& value){const auto bytes=value.to_utf8();return{bytes.begin(),bytes.end()};}

std::vector<uint32_t> DecodeUtf8(const std::string& value) {
    std::vector<uint32_t> out;
    for(size_t i=0;i<value.size();){const unsigned char first=value[i];uint32_t code=0;size_t length=0;if(first<0x80){code=first;length=1;}else if((first&0xe0)==0xc0){code=first&0x1f;length=2;}else if((first&0xf0)==0xe0){code=first&0x0f;length=3;}else if((first&0xf8)==0xf0){code=first&0x07;length=4;}else{out.push_back(0xfffd);++i;continue;}if(i+length>value.size()){out.push_back(0xfffd);break;}bool valid=true;for(size_t j=1;j<length;++j){const unsigned char next=value[i+j];if((next&0xc0)!=0x80){valid=false;break;}code=(code<<6)|(next&0x3f);}if(!valid||(length==2&&code<0x80)||(length==3&&code<0x800)||(length==4&&code<0x10000)||code>0x10ffff||(code>=0xd800&&code<=0xdfff)){out.push_back(0xfffd);++i;continue;}out.push_back(code);i+=length;}
    return out;
}

bool Whitespace(uint32_t code){return code==' '||(code>=9&&code<=13)||(code>=0x1c&&code<=0x1f)||code==0x85||code==0xa0||code==0x1680||(code>=0x2000&&code<=0x200a)||code==0x2028||code==0x2029||code==0x202f||code==0x205f||code==0x3000;}
bool DisallowedControl(uint32_t code){return(code<32||(code>=127&&code<=159))&&code!=9&&code!=10&&code!=13;}
bool Cjk(uint32_t code){return(code>=0x3400&&code<=0x4dbf)||(code>=0x4e00&&code<=0x9fff)||(code>=0xf900&&code<=0xfaff)||(code>=0x20000&&code<=0x2ebef);}
int SuspiciousScript(uint32_t code){const std::array<std::pair<uint32_t,uint32_t>,21>ranges={{{0x0400,0x052f},{0x0600,0x06ff},{0x0700,0x074f},{0x0750,0x077f},{0x0780,0x07bf},{0x07c0,0x07ff},{0x0800,0x083f},{0x0840,0x085f},{0x0860,0x086f},{0x0870,0x089f},{0x0900,0x097f},{0x0c80,0x0cff},{0x1000,0x109f},{0x1100,0x11ff},{0x1200,0x137f},{0x13a0,0x13ff},{0x1400,0x167f},{0x1800,0x18af},{0x1a20,0x1aaf},{0x2c00,0x2c5f},{0xa000,0xa48f}}};for(size_t i=0;i<ranges.size();++i)if(code>=ranges[i].first&&code<=ranges[i].second)return static_cast<int>(i);return-1;}
bool AsciiPunctuation(uint32_t code){static const std::string chars="!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";return code<128&&chars.find(static_cast<char>(code))!=std::string::npos;}

std::string NormalizeFont(std::string value){while(!value.empty()&&std::isspace(static_cast<unsigned char>(value.front())))value.erase(value.begin());while(!value.empty()&&std::isspace(static_cast<unsigned char>(value.back())))value.pop_back();if(!value.empty()&&value.front()=='/')value.erase(value.begin());return value;}

std::vector<int> SamplePages(int start,int end) {
    const int count=end-start+1,samples=std::min(count,kMaxSamplePages);std::vector<int>indices;if(count<=0)return indices;if(samples==1)return{start};std::set<int>seen;
    for(int i=0;i<samples;++i){const int index=start+static_cast<int>(std::nearbyint(static_cast<double>(i)*(count-1)/(samples-1)));if(seen.insert(index).second)indices.push_back(index);}for(int index=start;indices.size()<static_cast<size_t>(samples)&&index<=end;++index)if(seen.insert(index).second)indices.push_back(index);std::sort(indices.begin(),indices.end());return indices;
}

std::string ShellQuote(const std::filesystem::path& path){std::string value=path.string(),out="'";for(char ch:value){if(ch=='\'')out+="'\\''";else out.push_back(ch);}return out+="'";}

std::string CommandOutput(const std::string& command) {
    std::array<char,4096>buffer{};std::string output;FILE*pipe=popen(command.c_str(),"r");if(!pipe)return{};while(std::fgets(buffer.data(),static_cast<int>(buffer.size()),pipe))output+=buffer.data();if(pclose(pipe)!=0)return{};return output;
}

std::vector<std::string> Words(const std::string& line){std::istringstream stream(line);std::vector<std::string>words;std::string word;while(stream>>word)words.push_back(std::move(word));return words;}

std::set<std::string> SuspiciousCidFonts(const std::filesystem::path& path,int page) {
    const auto output=CommandOutput("pdffonts -f "+std::to_string(page+1)+" -l "+std::to_string(page+1)+" "+ShellQuote(path)+" 2>/dev/null");std::istringstream lines(output);std::string line;std::set<std::string>fonts;
    while(std::getline(lines,line)){const auto words=Words(line);if(words.size()<9||words[0]=="name"||words[0].find('-')==0)continue;const size_t count=words.size();const std::string&encoding=words[count-6],&unicode=words[count-3];bool cid=false;for(size_t i=1;i+6<count;++i)if(words[i].find("CID")!=std::string::npos)cid=true;if(cid&&(encoding=="Identity-H"||encoding=="Identity-V")&&unicode=="no")fonts.insert(NormalizeFont(words[0]));}
    return fonts;
}

double ImageCoverage(const std::filesystem::path& path,const PageSample& sample) {
    if(sample.image_coverage>=0)return sample.image_coverage;
    const auto output=CommandOutput("pdfimages -f "+std::to_string(sample.index+1)+" -l "+std::to_string(sample.index+1)+" -list "+ShellQuote(path)+" 2>/dev/null");std::istringstream lines(output);std::string line;double area=0;
    while(std::getline(lines,line)){const auto words=Words(line);if(words.size()<14||!std::isdigit(static_cast<unsigned char>(words[0][0])))continue;try{const double width=std::stod(words[3]),height=std::stod(words[4]),xppi=std::stod(words[12]),yppi=std::stod(words[13]);if(xppi>0&&yppi>0)area+=(width*72.0/xppi)*(height*72.0/yppi);}catch(...){} }
    const double page_area=sample.width*sample.height;return page_area>0?std::min(1.0,area/page_area):0;
}

PageSample CollectPage(poppler::document& document,int index) {
    std::unique_ptr<poppler::page>page(document.create_page(index));if(!page)throw std::runtime_error("Unable to read sampled PDF page");const auto rect=page->page_rect();PageSample sample;sample.index=index;sample.width=rect.width();sample.height=rect.height();
    for(auto&box:page->text_list(poppler::page::text_list_include_font)){const auto characters=DecodeUtf8(Utf8(box.text()));sample.characters.insert(sample.characters.end(),characters.begin(),characters.end());for(uint32_t code:characters)if(!Whitespace(code))sample.cleaned.push_back(code);if(box.has_font_info()&&!characters.empty())sample.font_counts[NormalizeFont(box.get_font_name())]+=characters.size();}
    sample.raw_count=sample.characters.size();
    for(auto code:sample.characters)if(code==0||code==0xfffd||DisallowedControl(code)||(code>=0xe000&&code<=0xf8ff))++sample.abnormal;
    return sample;
}

PdfClassification Ocr(std::string reason){return{false,std::move(reason)};}

}

PdfClassification ClassifyPdf(const std::filesystem::path& path,int start_page,int end_page) {
    std::unique_ptr<poppler::document>document(poppler::document::load_from_file(path.string()));if(!document)return Ocr("pdf-open-failed");const int page_count=document->pages();if(page_count<=0)return Ocr("empty-pdf");start_page=std::clamp(start_page,0,page_count-1);end_page=end_page<0?page_count-1:std::clamp(end_page,start_page,page_count-1);const auto indices=SamplePages(start_page,end_page);std::vector<PageSample>samples;samples.reserve(indices.size());
    try{
        auto pdfium=CollectPdfiumClassificationSamples(path,indices);
        if(!pdfium.empty())for(auto& raw:pdfium){
            PageSample sample;sample.index=raw.index;sample.width=raw.width;sample.height=raw.height;
            sample.raw_count=raw.char_count;sample.abnormal=raw.abnormal_chars;
            sample.unicode_map_errors=raw.unicode_map_errors;sample.image_coverage=raw.image_coverage;
            sample.characters=std::move(raw.text);
            for(auto cp:sample.characters)if(!Whitespace(cp))sample.cleaned.push_back(cp);
            for(const auto& font:raw.font_counts)sample.font_counts[NormalizeFont(font.first)]+=font.second;
            samples.push_back(std::move(sample));
        }else for(int index:indices)samples.push_back(CollectPage(*document,index));
        for(const auto& sample:samples)if(sample.width>0&&sample.height>0&&std::max(sample.width/sample.height,sample.height/sample.width)>10)return Ocr("extreme-page-aspect-ratio");
    }catch(const std::exception&){return Ocr("sample-extraction-failed");}
    size_t cleaned_total=0,total=0,abnormal=0,cjk=0,u72xx=0,suspicious=0;std::map<int,size_t>scripts;static const std::set<uint32_t>u72_whitelist=[](){std::set<uint32_t>out;for(auto code:DecodeUtf8("犀犁犄犊犒犟犬犯状犷犹狂狄狈狐狗狙狞"))out.insert(code);return out;}();
    size_t unicode_map_errors=0,basic_cjk=0;
    for(const auto&sample:samples){cleaned_total+=sample.cleaned.size();total+=sample.raw_count;abnormal+=sample.abnormal;unicode_map_errors+=sample.unicode_map_errors;for(uint32_t code:sample.cleaned){if(Cjk(code))++cjk;if(code>=0x4e00&&code<=0x9fff)++basic_cjk;if(code>=0x7280&&code<=0x72df&&!u72_whitelist.count(code))++u72xx;const int script=SuspiciousScript(code);if(script>=0){++suspicious;++scripts[script];}}}
    if(samples.empty()||static_cast<double>(cleaned_total)/samples.size()<kCharsPerPageThreshold)return Ocr("insufficient-text");
    if(total>0&&static_cast<double>(unicode_map_errors)/total>=.04)
        return Ocr("unicode-map-errors");
    for(const auto&sample:samples){const auto fonts=SuspiciousCidFonts(path,sample.index);if(fonts.empty()||!sample.raw_count)continue;size_t cid_chars=0;for(const auto&entry:sample.font_counts)if(fonts.count(entry.first))cid_chars+=entry.second;if(cid_chars>=30&&static_cast<double>(cid_chars)/sample.raw_count>=.01)return Ocr("cid-font-without-tounicode");}
    if(total>=kTextQualityMinChars&&static_cast<double>(abnormal)/total>=kBadTextRatio)
        return Ocr("abnormal-unicode");
    size_t dense_scripts=0;for(const auto&entry:scripts)if(entry.second>=5)++dense_scripts;if(cleaned_total>=300&&cjk>=100&&suspicious>=120&&static_cast<double>(suspicious)/cleaned_total>=.18&&dense_scripts>=3)return Ocr("suspicious-cross-script-text");if(u72xx>=30&&basic_cjk>0&&static_cast<double>(u72xx)/basic_cjk>=.026)return Ocr("suspicious-u72xx-text");
    for(const auto&sample:samples){size_t punctuation=0,run_chars=0,current_run=0;std::set<uint32_t>run_types,all_run_types;for(uint32_t code:sample.cleaned){if(AsciiPunctuation(code)){++punctuation;++current_run;run_types.insert(code);}else{if(current_run>=4){run_chars+=current_run;all_run_types.insert(run_types.begin(),run_types.end());}current_run=0;run_types.clear();}}if(current_run>=4){run_chars+=current_run;all_run_types.insert(run_types.begin(),run_types.end());}const size_t chars=sample.cleaned.size();if(chars>=100&&static_cast<double>(punctuation)/chars>=.25&&static_cast<double>(run_chars)/chars>=.10&&all_run_types.size()>1)return Ocr("suspicious-ascii-punctuation");}
    size_t image_pages=0;for(const auto&sample:samples)if(ImageCoverage(path,sample)>=kHighImageCoverage)++image_pages;if(!samples.empty()&&static_cast<double>(image_pages)/samples.size()>=kHighImageCoverage)return Ocr("high-image-coverage");return{true,"usable-text-layer"};
}

}
