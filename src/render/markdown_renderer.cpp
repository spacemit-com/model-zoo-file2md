#include "render/markdown_renderer.hpp"
#include "render/table_html.hpp"
#include "pipeline/formula_numbers.hpp"
#include "pipeline/native_text.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <regex>
#include <sstream>
#include <vector>

namespace file2md {
namespace {
std::string GuessCodeLanguage(const std::string&text){if(text.find("#include")!=std::string::npos||text.find("std::")!=std::string::npos)return"cpp";if(text.find("def ")!=std::string::npos||text.find("import ")!=std::string::npos)return"python";if(text.find("function ")!=std::string::npos||text.find("const ")!=std::string::npos)return"javascript";if(text.find("SELECT ")!=std::string::npos||text.find("CREATE TABLE")!=std::string::npos)return"sql";if(text.find("#!/bin/")!=std::string::npos)return"bash";return{};}
bool ClosingDollar(const std::string&text,size_t start){for(size_t i=start+1;i<text.size();++i)if(text[i]=='$'&&(i==0||text[i-1]!='\\'))return true;return false;}
std::string EscapeInlineText(const std::string&text){std::string out;bool math=false;size_t backslashes=0;for(size_t i=0;i<text.size();++i){const char ch=text[i];if(ch=='\\'){out.push_back(ch);++backslashes;continue;}if(ch=='$'&&backslashes%2==0){if(math){math=false;out.push_back(ch);}else if(ClosingDollar(text,i)){math=true;out.push_back(ch);}else out+="\\$";backslashes=0;continue;}if(!math&&(ch=='*'||ch=='_'||ch=='`'||ch=='~')&&backslashes%2==0)out.push_back('\\');out.push_back(ch);backslashes=0;}return out;}
std::string EscapeBlockPrefix(std::string text){size_t marker=0;while(marker<text.size()&&marker<3&&(text[marker]==' '||text[marker]=='\t'))++marker;if(marker>=text.size())return text;size_t length=0;if(text[marker]=='#'){while(marker+length<text.size()&&length<6&&text[marker+length]=='#')++length;}else if(text[marker]=='+'||text[marker]=='-')length=1;if(length>0&&marker+length<text.size()&&(text[marker+length]==' '||text[marker+length]=='\t'))text.insert(marker,"\\");return text;}
std::string EscapeHtml(const std::string&text){std::string out;for(const char ch:text){switch(ch){case'&':out+="&amp;";break;case'<':out+="&lt;";break;case'>':out+="&gt;";break;case'\"':out+="&quot;";break;default:out.push_back(ch);}}return out;}
std::string NormalizeCompatibilityLigatures(std::string text){
    // Native PDF text commonly preserves Unicode presentation ligatures,
    // while OCR and downstream Markdown consumers expect their ordinary
    // alphabetic spelling. Normalize the standard Latin compatibility set
    // for every document; this depends only on the characters, never on the
    // input path or document identity.
    static const std::array<std::pair<const char*,const char*>,7>replacements={{
        {"\xEF\xAC\x80","ff"},{"\xEF\xAC\x81","fi"},{"\xEF\xAC\x82","fl"},
        {"\xEF\xAC\x83","ffi"},{"\xEF\xAC\x84","ffl"},
        {"\xEF\xAC\x85","st"},{"\xEF\xAC\x86","st"}
    }};
    for(const auto&[from,to]:replacements){
        size_t pos=0;while((pos=text.find(from,pos))!=std::string::npos){
            text.replace(pos,std::char_traits<char>::length(from),to);
            pos+=std::char_traits<char>::length(to);
        }
    }
    return text;
}
struct Utf8Glyph{std::string bytes;uint32_t codepoint=0;};
std::vector<Utf8Glyph>Utf8Glyphs(const std::string&text){
    std::vector<Utf8Glyph>result;
    for(size_t i=0;i<text.size();){
        const auto lead=static_cast<unsigned char>(text[i]);size_t length=1;uint32_t cp=lead;
        if((lead&0xe0)==0xc0){length=2;cp=lead&0x1f;}else if((lead&0xf0)==0xe0){length=3;cp=lead&0x0f;}else if((lead&0xf8)==0xf0){length=4;cp=lead&0x07;}
        if(i+length>text.size())length=1;
        for(size_t j=1;j<length;++j)cp=(cp<<6)|(static_cast<unsigned char>(text[i+j])&0x3f);
        result.push_back({text.substr(i,length),cp});i+=length;
    }
    return result;
}
bool CjkSpacingCodepoint(uint32_t cp){return(cp>=0x3400&&cp<=0x9fff)||(cp>=0x20000&&cp<=0x2fa1f)||(cp>=0x3000&&cp<=0x303f)||(cp>=0xff00&&cp<=0xffef);}
std::string NormalizeReferenceSpacing(const std::string&text){
    const auto glyphs=Utf8Glyphs(text);std::string out;
    for(size_t i=0;i<glyphs.size();++i){
        if(glyphs[i].codepoint==' '){
            size_t next=i+1;while(next<glyphs.size()&&glyphs[next].codepoint==' ')++next;
            const uint32_t left=i?glyphs[i-1].codepoint:0,right=next<glyphs.size()?glyphs[next].codepoint:0;
            const bool numbered_marker=left==']'&&std::regex_match(out,std::regex(R"(^\[\s*\d+\s*\]$)"));
            if(!numbered_marker&&(CjkSpacingCodepoint(left)||CjkSpacingCodepoint(right))){i=next-1;continue;}
        }
        out+=glyphs[i].bytes;
    }
    static const std::regex url_gap(R"((https?://[^\s]*)\s+([A-Za-z0-9_./?=&%#-]+))",std::regex::icase);
    for(std::string previous;previous!=out;){previous=out;out=std::regex_replace(out,url_gap,"$1$2");}
    return out;
}
std::string NormalizeReferenceSoftWraps(const std::string&text){
    std::istringstream input(text);std::ostringstream output;std::string line,paragraph;
    auto flush=[&](){if(paragraph.empty())return;if(output.tellp()>0)output<<"\n\n";output<<NormalizeReferenceSpacing(paragraph);paragraph.clear();};
    while(std::getline(input,line)){
        const auto first=line.find_first_not_of(" \t\r"),last=line.find_last_not_of(" \t\r");
        if(first==std::string::npos){flush();continue;}
        line=line.substr(first,last-first+1);
        if(!paragraph.empty()){
            if(paragraph.back()=='-'&&!line.empty()&&static_cast<unsigned char>(line.front())<128)paragraph.pop_back();
            else paragraph.push_back(' ');
        }
        paragraph+=line;
    }
    flush();return output.str();
}
std::string FixUtf8Mojibake(std::string text){
    auto decode=[](const std::string&s,std::vector<uint32_t>*out){
        out->clear();
        for(size_t i=0;i<s.size();){
            const unsigned char c=s[i];uint32_t cp=0;size_t n=0;
            if(c<0x80){cp=c;n=1;}else if((c&0xe0)==0xc0){cp=c&0x1f;n=2;}
            else if((c&0xf0)==0xe0){cp=c&0x0f;n=3;}else if((c&0xf8)==0xf0){cp=c&0x07;n=4;}else return false;
            if(i+n>s.size())return false;
            for(size_t j=1;j<n;++j){const unsigned char x=s[i+j];if((x&0xc0)!=0x80)return false;cp=(cp<<6)|(x&0x3f);}
            if((n==2&&cp<0x80)||(n==3&&cp<0x800)||(n==4&&cp<0x10000)||cp>0x10ffff||(cp>=0xd800&&cp<=0xdfff))return false;
            out->push_back(cp);i+=n;
        }
        return true;
    };
    static const std::map<uint32_t,int>cp1252={{0x20ac,0x80},{0x201a,0x82},{0x0192,0x83},{0x201e,0x84},{0x2026,0x85},{0x2020,0x86},{0x2021,0x87},{0x02c6,0x88},{0x2030,0x89},{0x0160,0x8a},{0x2039,0x8b},{0x0152,0x8c},{0x017d,0x8e},{0x2018,0x91},{0x2019,0x92},{0x201c,0x93},{0x201d,0x94},{0x2022,0x95},{0x2013,0x96},{0x2014,0x97},{0x02dc,0x98},{0x2122,0x99},{0x0161,0x9a},{0x203a,0x9b},{0x0153,0x9c},{0x017e,0x9e},{0x0178,0x9f}};
    auto suspicious=[&](const std::vector<uint32_t>&cps){
        size_t count=0;for(const auto cp:cps)if((cp>=0x80&&cp<=0xff)||cp1252.count(cp))++count;return count;
    };
    auto append_utf8=[](std::string*out,uint32_t cp){
        if(cp<0x80)out->push_back(static_cast<char>(cp));
        else if(cp<0x800){out->push_back(static_cast<char>(0xc0|(cp>>6)));out->push_back(static_cast<char>(0x80|(cp&0x3f)));}
        else if(cp<0x10000){out->push_back(static_cast<char>(0xe0|(cp>>12)));out->push_back(static_cast<char>(0x80|((cp>>6)&0x3f)));out->push_back(static_cast<char>(0x80|(cp&0x3f)));}
        else{out->push_back(static_cast<char>(0xf0|(cp>>18)));out->push_back(static_cast<char>(0x80|((cp>>12)&0x3f)));out->push_back(static_cast<char>(0x80|((cp>>6)&0x3f)));out->push_back(static_cast<char>(0x80|(cp&0x3f)));}
    };
    for(int pass=0;pass<2;++pass){
        std::vector<uint32_t>cps;if(!decode(text,&cps))break;
        std::string rewritten;bool changed=false;
        for(size_t begin=0;begin<cps.size();){
            auto byte_for=[&](uint32_t cp,int*out){
                if(cp<=0xff){*out=static_cast<int>(cp);return true;}
                const auto it=cp1252.find(cp);if(it==cp1252.end())return false;*out=it->second;return true;
            };
            int ignored=0;
            if(!byte_for(cps[begin],&ignored)){append_utf8(&rewritten,cps[begin++]);continue;}
            size_t end=begin;std::string candidate;
            while(end<cps.size()){
                int byte=0;if(!byte_for(cps[end],&byte))break;
                candidate.push_back(static_cast<char>(byte));++end;
            }
            std::vector<uint32_t>decoded;
            bool improve=decode(candidate,&decoded)&&candidate!=std::string{};
            bool has_cjk=false;if(improve)for(const auto cp:decoded)has_cjk=has_cjk||(cp>=0x3400&&cp<=0x9fff)||(cp>=0x20000&&cp<=0x2fa1f);
            improve=improve&&(has_cjk||suspicious(decoded)<suspicious(std::vector<uint32_t>(cps.begin()+begin,cps.begin()+end)));
            if(improve){rewritten+=candidate;changed=true;}
            else for(size_t i=begin;i<end;++i)append_utf8(&rewritten,cps[i]);
            begin=end;
        }
        if(!changed||rewritten==text)break;
        text=std::move(rewritten);
    }
    const std::string bad={char(0xC3),char(0x82),char(0xC2),char(0xB1)};
    const std::string good={char(0xC2),char(0xB1)};
    for(size_t pos=0;(pos=text.find(bad,pos))!=std::string::npos;){text.replace(pos,bad.size(),good);pos+=good.size();}
    return text;
}
std::string RenderText(const DocumentBlock&block){std::string text;if(!block.source_lines.empty())text=RenderReferenceParagraph(block);else {auto value=block.type=="reference_content"?NormalizeReferenceSoftWraps(block.text):block.text;text=EscapeInlineText(NormalizeCompatibilityLigatures(std::move(value)));}if(block.type=="text")text=EscapeBlockPrefix(std::move(text));return text;}
struct VisualSegment {
    std::string text;
    bool html = false;
};
std::vector<VisualSegment> ReferenceVisualSegments(const DocumentBlock &block,
                                                 const MarkdownRenderer &renderer) {
    std::vector<VisualSegment> segments;
    if(!block.visual_children.empty()) {
        std::vector<const DocumentBlock *> children;
        for(const auto &child:block.visual_children)children.push_back(&child);
        std::stable_sort(children.begin(),children.end(),[](auto a,auto b){return a->order<b->order;});
        for(const auto *child:children) {
            auto rendered=ReferenceVisualSegments(*child,renderer);
            segments.insert(segments.end(),rendered.begin(),rendered.end());
        }
    } else if(block.type=="image" || block.type=="chart") {
        if(!block.image_path.empty())segments.push_back({"![]("+block.image_path+")",false});
        if(!block.mermaid.empty()) {
            // The reference treats the fence and its body as three HTML
            // segments, preserving the body's original trailing newline.
            segments.push_back({"```mermaid",true});
            segments.push_back({block.mermaid,true});
            segments.push_back({"```",true});
        } else if(!block.image_path.empty() && !block.text.empty()) {
            segments.push_back({"<div style=\"border:1px dashed #999; padding:8px; border-radius:4px;\">图注："+block.text+"</div>",true});
        }
    } else {
        DocumentIR fragment;fragment.pages.resize(1);fragment.pages[0].reference_layout=true;
        fragment.pages[0].blocks.push_back(block);
        auto text=renderer.Render(fragment);
        if(!text.empty())segments.push_back({std::move(text),block.type=="table" && !block.table_markdown.empty()});
    }
    return segments;
}
std::string JoinVisualSegments(const std::vector<VisualSegment> &segments) {
    std::string value;bool previous_html=false;
    for(const auto &segment:segments) {
        if(!value.empty())value+=previous_html?"\n\n":segment.html?"\n":"  \n";
        value+=segment.text;previous_html=segment.html;
    }
    return value;
}
}
std::string MarkdownRenderer::Render(const DocumentIR&document)const{
    std::ostringstream out;if(!document.title.empty())out<<"# "<<document.title<<"\n\n";
    for(const auto&page:document.pages){
        auto blocks=page.blocks;std::stable_sort(blocks.begin(),blocks.end(),[](auto&a,auto&b){return a.order<b.order;});
        for(const auto&b:blocks){
            if(b.type=="header"||b.type=="footer"||b.type=="page_number"||b.type=="page_footnote"||(page.reference_layout&&b.type=="aside_text"))continue;
            if(page.reference_layout && (!b.visual_children.empty() || b.type=="image" || b.type=="chart")) {
                const auto value=JoinVisualSegments(ReferenceVisualSegments(b,*this));
                if(!value.empty())out<<value<<"\n\n";
                continue;
            }
            if(!b.visual_children.empty()) {
                std::string value;bool previous_html=false;
                for(const auto &child:b.visual_children) {
                    DocumentIR fragment;fragment.pages.resize(1);fragment.pages[0].reference_layout=true;
                    fragment.pages[0].blocks.push_back(child);
                    auto text=Render(fragment);if(text.empty())continue;
                    const bool html=child.type=="table" && !child.table_markdown.empty();
                    if(!value.empty())value+=previous_html?"\n\n":html?"\n":"  \n";
                    value+=text;previous_html=html;
                }
                if(!value.empty())out<<value<<"\n\n";
                continue;
            }
            if(b.type=="doc_title"||b.type=="paragraph_title")out<<std::string(std::clamp(b.heading_level?b.heading_level:(b.type=="doc_title"?1:2),1,6),'#')<<" "<<RenderText(b)<<"\n\n";
            else if(b.type=="display_formula"&&!b.latex.empty()){out<<"$$\n"<<b.latex;if(!b.formula_number.empty())out<<"\\tag{"<<NormalizeReferenceFormulaTag(b.formula_number)<<"}";out<<"\n$$\n\n";}
            // Inline formulas normally get folded into their surrounding text
            // by MergeInlineFormulas. If one remains as an independent block,
            // render it as a complete Markdown paragraph. A trailing space
            // would glue the next heading into the same line ("$x$ ## 6 ...").
            else if(b.type=="inline_formula"&&!b.latex.empty())out<<"$"<<b.latex<<"$\n\n";
            else if(b.type=="algorithm"&&!b.text.empty()){
                if(page.reference_layout && !b.code_language.empty())out<<"```"<<b.code_language<<"\n"<<b.text<<"\n```\n\n";
                else if(page.reference_layout)out<<RenderText(b)<<"\n\n";
                else {std::string fence=b.text.find("```")!=std::string::npos?"````":"```";out<<fence<<GuessCodeLanguage(b.text)<<"\n"<<b.text<<"\n"<<fence<<"\n\n";}
            }
            else if(b.type=="table"&&!b.table_markdown.empty())out<<FormatReferenceTableEquations(page.reference_layout?b.table_markdown:FixUtf8Mojibake(b.table_markdown))<<"\n\n";
            else if((b.type=="table"||b.type=="display_formula")&&!b.image_path.empty())out<<"![]("<<b.image_path<<")\n\n";
            else if(!b.mermaid.empty()){if(!b.image_path.empty())out<<"![]("<<b.image_path<<")\n\n";out<<"```mermaid\n"<<b.mermaid;if(b.mermaid.back()!='\n')out<<'\n';out<<"```\n\n";}
            else if(b.type=="seal"){if(!b.image_path.empty())out<<"![seal]("<<b.image_path<<")\n\n";if(!b.text.empty())out<<RenderText(b)<<"\n\n";}
            else if((b.type=="image"||b.type=="chart")&&!b.image_path.empty()){out<<"![]("<<b.image_path<<")\n\n";if(!b.text.empty())out<<"<div style=\"border:1px dashed #999; padding:8px; border-radius:4px;\">图注："<<EscapeHtml(b.text)<<"</div>\n\n";}
            else if(!b.text.empty())out<<RenderText(b)<<"\n\n";
        }
    }
    auto result=out.str();
    if(!document.pages.empty() && std::all_of(document.pages.begin(),document.pages.end(),[](const auto &p){return p.reference_layout;})){
        const auto end=result.find_last_not_of(" \t\r\n");
        result=end==std::string::npos?std::string{}:result.substr(0,end+1);
    }
    return result;
}
}
