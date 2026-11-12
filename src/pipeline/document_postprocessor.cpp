#include "pipeline/document_postprocessor.hpp"
#include "pipeline/native_text.hpp"
#include "pipeline/table_merge.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <libxml/HTMLparser.h>
#include <libxml/tree.h>
#include <map>
#include <regex>
#include <set>
#include <sstream>

namespace file2md {
namespace {

struct TableCell {
    std::string text;
    int colspan = 1;
    int rowspan = 1;
    bool header = false;
};

struct TableRow {
    std::vector<TableCell> cells;
};

struct TableData {
    std::vector<TableRow> rows;
    std::vector<int> effective_columns;
    int total_columns = 0;
    bool html = false;
};

std::string Trim(std::string value) {
    auto nonspace=[](unsigned char ch){return !std::isspace(ch);};
    value.erase(value.begin(),std::find_if(value.begin(),value.end(),nonspace));
    value.erase(std::find_if(value.rbegin(),value.rend(),nonspace).base(),value.end());
    return value;
}

std::string Normalize(std::string value) {
    std::string out;
    for(unsigned char ch:value)if(!std::isspace(ch))out.push_back(static_cast<char>(std::tolower(ch)));
    return out;
}

std::string HtmlEscape(const std::string& value) {
    std::string out;
    for(char ch:value){if(ch=='&')out+="&amp;";else if(ch=='<')out+="&lt;";else if(ch=='>')out+="&gt;";else if(ch=='\"')out+="&quot;";else out.push_back(ch);}
    return out;
}

std::vector<std::string> SplitLines(const std::string& value) {
    std::vector<std::string> lines;std::istringstream input(value);std::string line;
    while(std::getline(input,line))if(!Trim(line).empty())lines.push_back(std::move(line));
    return lines;
}

std::vector<std::string> SplitGfmRow(const std::string& line) {
    std::string value=Trim(line);if(!value.empty()&&value.front()=='|')value.erase(value.begin());if(!value.empty()&&value.back()=='|')value.pop_back();
    std::vector<std::string> cells;std::string cell;bool escaped=false;
    for(char ch:value){if(escaped){cell.push_back(ch);escaped=false;continue;}if(ch=='\\'){escaped=true;cell.push_back(ch);continue;}if(ch=='|'){cells.push_back(Trim(cell));cell.clear();}else cell.push_back(ch);}cells.push_back(Trim(cell));return cells;
}

bool IsGfmSeparator(const std::string& line) {
    const auto cells=SplitGfmRow(line);if(cells.empty())return false;
    static const std::regex separator("^:?-{3,}:?$");
    for(const auto&cell:cells)if(!std::regex_match(Trim(cell),separator))return false;
    return true;
}

int XmlSpan(xmlNodePtr node,const char* name) {
    xmlChar*raw=xmlGetProp(node,BAD_CAST name);if(!raw)return 1;int value=1;try{value=std::max(1,std::stoi(reinterpret_cast<const char*>(raw)));}catch(...){value=1;}xmlFree(raw);return value;
}

void ScanTable(TableData& table) {
    std::vector<std::set<int>> occupied(table.rows.size()+32);table.effective_columns.clear();
    for(size_t row_index=0;row_index<table.rows.size();++row_index){int column=0;for(const auto&cell:table.rows[row_index].cells){while(occupied[row_index].count(column))++column;for(int row=0;row<cell.rowspan;++row){if(row_index+row>=occupied.size())occupied.resize(row_index+row+1);for(int col=0;col<cell.colspan;++col)occupied[row_index+row].insert(column+col);}column+=cell.colspan;}const int effective=occupied[row_index].empty()?0:*occupied[row_index].rbegin()+1;table.effective_columns.push_back(effective);table.total_columns=std::max(table.total_columns,effective);}
}

TableData ParseGfm(const std::string& value) {
    TableData table;const auto lines=SplitLines(value);bool skipped_separator=false;
    for(const auto&line:lines){if(IsGfmSeparator(line)){skipped_separator=true;continue;}if(line.find('|')==std::string::npos)continue;TableRow row;for(auto cell:SplitGfmRow(line)){size_t pos=0;while((pos=cell.find("\\|",pos))!=std::string::npos){cell.replace(pos,2,"|");++pos;}row.cells.push_back({std::move(cell),1,1,!skipped_separator});}if(!row.cells.empty())table.rows.push_back(std::move(row));}
    ScanTable(table);return table;
}

TableData ParseHtml(const std::string& value) {
    TableData table;table.html=true;htmlDocPtr document=htmlReadMemory(value.data(),static_cast<int>(value.size()),nullptr,nullptr,HTML_PARSE_RECOVER|HTML_PARSE_NOERROR|HTML_PARSE_NOWARNING|HTML_PARSE_NONET);if(!document)return table;
    xmlNodePtr table_node=nullptr;std::function<void(xmlNodePtr)>find_table=[&](xmlNodePtr node){for(;node&&!table_node;node=node->next){if(node->type==XML_ELEMENT_NODE&&!xmlStrcasecmp(node->name,BAD_CAST"table")){table_node=node;return;}find_table(node->children);}};find_table(xmlDocGetRootElement(document));
    std::function<void(xmlNodePtr)>read_rows=[&](xmlNodePtr node){for(;node;node=node->next){if(node->type==XML_ELEMENT_NODE&&!xmlStrcasecmp(node->name,BAD_CAST"tr")){TableRow row;for(xmlNodePtr cell=node->children;cell;cell=cell->next){if(cell->type!=XML_ELEMENT_NODE)continue;const bool td=!xmlStrcasecmp(cell->name,BAD_CAST"td"),th=!xmlStrcasecmp(cell->name,BAD_CAST"th");if(!td&&!th)continue;xmlChar*content=xmlNodeGetContent(cell);std::string text=content?reinterpret_cast<const char*>(content):"";if(content)xmlFree(content);row.cells.push_back({Trim(std::move(text)),XmlSpan(cell,"colspan"),XmlSpan(cell,"rowspan"),th});}if(!row.cells.empty())table.rows.push_back(std::move(row));}else read_rows(node->children);}};if(table_node)read_rows(table_node->children);xmlFreeDoc(document);
    ScanTable(table);return table;
}

TableData ParseTable(const std::string& value) {
    std::string prefix=value.substr(0,std::min<size_t>(value.size(),256));std::transform(prefix.begin(),prefix.end(),prefix.begin(),[](unsigned char ch){return static_cast<char>(std::tolower(ch));});return prefix.find("<table")!=std::string::npos?ParseHtml(value):ParseGfm(value);
}

bool SameRow(const TableRow& left,const TableRow& right,int left_effective,int right_effective) {
    if(left_effective!=right_effective||left.cells.size()!=right.cells.size())return false;
    for(size_t i=0;i<left.cells.size();++i){const auto&a=left.cells[i];const auto&b=right.cells[i];if(a.colspan!=b.colspan||a.rowspan!=b.rowspan||Normalize(a.text)!=Normalize(b.text))return false;}return true;
}

size_t RepeatedHeaderRows(const TableData& previous,const TableData& current) {
    const size_t limit=std::min<size_t>({5,previous.rows.size(),current.rows.size()});size_t count=0;
    while(count<limit&&SameRow(previous.rows[count],current.rows[count],previous.effective_columns[count],current.effective_columns[count]))++count;
    return count;
}

bool CompatibleTables(const TableData& previous,const TableData& current,size_t header_rows) {
    if(previous.rows.empty()||current.rows.empty())return false;
    if(previous.total_columns==current.total_columns)return true;
    if(header_rows>=current.rows.size())return false;
    const size_t previous_row=previous.rows.size()-1,current_row=header_rows;
    const auto actual=[](const TableRow&row){int count=0;for(const auto&cell:row.cells)count+=cell.colspan;return count;};
    return previous.effective_columns[previous_row]==current.effective_columns[current_row]||actual(previous.rows[previous_row])==actual(current.rows[current_row])||previous.rows[previous_row].cells.size()==current.rows[current_row].cells.size();
}

std::string RenderGfm(const std::vector<TableRow>& rows) {
    if(rows.empty())return{};
    const size_t columns=rows.front().cells.size();std::ostringstream out;
    auto render=[&](const TableRow&row){out<<"| ";for(size_t i=0;i<columns;++i){std::string text=i<row.cells.size()?row.cells[i].text:"";size_t pos=0;while((pos=text.find('|',pos))!=std::string::npos){text.insert(pos,"\\");pos+=2;}out<<text<<" | ";}out<<'\n';};
    render(rows.front());out<<"| ";for(size_t i=0;i<columns;++i)out<<"--- | ";out<<'\n';for(size_t i=1;i<rows.size();++i)render(rows[i]);return out.str();
}

std::string RenderHtml(const std::vector<TableRow>& rows) {
    std::ostringstream out;out<<"<table>\n";for(const auto&row:rows){out<<"  <tr>\n";for(const auto&cell:row.cells){const char*tag=cell.header?"th":"td";out<<"    <"<<tag;if(cell.colspan>1)out<<" colspan=\""<<cell.colspan<<"\"";if(cell.rowspan>1)out<<" rowspan=\""<<cell.rowspan<<"\"";out<<">"<<HtmlEscape(cell.text)<<"</"<<tag<<">\n";}out<<"  </tr>\n";}out<<"</table>\n";return out.str();
}

bool MergeTableBlocks(DocumentBlock& previous,DocumentBlock& current) {
    const float previous_width=previous.bbox.Width(),current_width=current.bbox.Width(),minimum=std::min(previous_width,current_width);
    if(minimum<=0||std::abs(previous_width-current_width)/minimum>=.1f)return false;
    auto previous_table=ParseTable(previous.table_markdown),current_table=ParseTable(current.table_markdown);const size_t headers=RepeatedHeaderRows(previous_table,current_table);
    if(!CompatibleTables(previous_table,current_table,headers))return false;
    std::vector<TableRow>rows=previous_table.rows;rows.insert(rows.end(),current_table.rows.begin()+static_cast<std::ptrdiff_t>(headers),current_table.rows.end());
    bool gfm=!previous_table.html&&!current_table.html;for(const auto&row:rows)for(const auto&cell:row.cells)if(cell.colspan!=1||cell.rowspan!=1)gfm=false;
    previous.table_markdown=gfm?RenderGfm(rows):RenderHtml(rows);previous.cross_page=true;current.table_markdown.clear();current.cross_page=true;return true;
}

bool MergeableText(const DocumentBlock& block) {
    return block.type=="text"||block.type=="content"||block.type=="abstract"||block.type=="aside_text"||block.type=="reference_content"||block.type=="vertical_text";
}

bool EndsParagraph(const std::string& value) {
    const auto text=Trim(value);if(text.empty())return true;const char last=text.back();if(last=='.'||last=='!'||last=='?'||last==')'||last=='\"'||last==':'||last==';')return true;
    const char*stops[]={"。","！","？","）","”","：","；"};for(const char*stop:stops){const size_t length=std::char_traits<char>::length(stop);if(text.size()>=length&&text.compare(text.size()-length,length,stop)==0)return true;}return false;
}

bool StartsNewParagraph(const std::string& value) {
    const auto text=Trim(value);if(text.empty())return true;const unsigned char first=text.front();return std::isdigit(first)||(first<128&&std::isupper(first));
}

bool LooksLikeNumberedSectionHeading(const std::string& value) {
    const auto text=Trim(value);size_t position=0;
    while(position<text.size()&&std::isdigit(static_cast<unsigned char>(text[position])))++position;
    if(position==0)return false;
    while(position<text.size()&&text[position]=='.'){
        ++position;const size_t digits=position;
        while(position<text.size()&&std::isdigit(static_cast<unsigned char>(text[position])))++position;
        if(position==digits)break;
    }
    if(position>=text.size()||!std::isspace(static_cast<unsigned char>(text[position])))return false;
    while(position<text.size()&&std::isspace(static_cast<unsigned char>(text[position])))++position;
    return text.size()-position>=4;
}

std::string JoinTextFragments(std::string left,std::string right) {
    left=Trim(std::move(left));right=Trim(std::move(right));if(left.empty())return right;if(right.empty())return left;
    const bool ascii_left=static_cast<unsigned char>(left.back())<128,ascii_right=static_cast<unsigned char>(right.front())<128;
    if(ascii_left||ascii_right){left.push_back(' ');}
    left+=right;return left;
}

bool ExtractEmbeddedSubsystemHeading(std::string& text,std::string& heading) {
    static const std::string suffix="\xE5\xAD\x90\xE7\xB3\xBB\xE7\xBB\x9F";
    for(size_t position=0;position+2<text.size();++position){
        const unsigned char digit=text[position];if(digit<'1'||digit>'9'||(position>0&&!std::isspace(static_cast<unsigned char>(text[position-1])))||text[position+1]!=' ')continue;
        const size_t payload=position+2,suffix_position=text.find(suffix,payload);if(suffix_position==std::string::npos||suffix_position-payload<6||suffix_position-payload>48)continue;
        bool valid=true;for(size_t index=payload;index<suffix_position;++index){const unsigned char ch=text[index];if(ch<128&&!std::isalnum(ch)&&ch!='-'&&ch!='_'){valid=false;break;}}
        const size_t end=suffix_position+suffix.size();if(!valid||(end<text.size()&&!std::isspace(static_cast<unsigned char>(text[end]))))continue;
        heading=Trim(text.substr(position,end-position));text=JoinTextFragments(text.substr(0,position),text.substr(end));return true;
    }
    return false;
}

void RecoverEmbeddedHeadings(PageIR& page) {
    struct Recovery{size_t source;DocumentBlock heading;};std::vector<Recovery>recoveries;
    for(size_t index=0;index<page.blocks.size();++index){auto&block=page.blocks[index];if(block.type!="text"||page.width<=0||block.bbox.x2>page.width*.55f)continue;std::string title;if(!ExtractEmbeddedSubsystemHeading(block.text,title))continue;
        DocumentBlock heading;heading.type="paragraph_title";heading.text=std::move(title);heading.heading_level=2;heading.bbox={page.width*.52f,block.bbox.y1,page.width*.95f,block.bbox.y1+std::min(48.0f,std::max(24.0f,block.bbox.Height()*.2f))};recoveries.push_back({index,std::move(heading)});
    }
    for(auto recovery=recoveries.rbegin();recovery!=recoveries.rend();++recovery){size_t insertion=recovery->source+1;for(size_t index=insertion;index<page.blocks.size();++index)if(page.blocks[index].bbox.x1>=page.width*.5f&&page.blocks[index].bbox.y1>=recovery->heading.bbox.y1-24.0f){insertion=index;break;}page.blocks.insert(page.blocks.begin()+static_cast<std::ptrdiff_t>(insertion),std::move(recovery->heading));}
    for(size_t index=0;index<page.blocks.size();++index)page.blocks[index].order=static_cast<int>(index);
}

bool AffiliationMarkerAt(const std::string& text,size_t position) {
    if(position>=text.size()||(position>0&&!std::isspace(static_cast<unsigned char>(text[position-1]))))return false;
    size_t cursor=position;
    if(text[cursor]=='*')++cursor;
    else{
        const size_t digits=cursor;
        while(cursor<text.size()&&std::isdigit(static_cast<unsigned char>(text[cursor])))++cursor;
        if(cursor==digits||cursor-digits>2)return false;
    }
    if(cursor<text.size()&&text[cursor]==':')return true;
    return cursor+2<text.size()&&
           static_cast<unsigned char>(text[cursor])==0xEF&&
           static_cast<unsigned char>(text[cursor+1])==0xBC&&
           static_cast<unsigned char>(text[cursor+2])==0x9A;
}

bool StartsWithCaseInsensitive(const std::string& value, size_t offset,
                                const char* literal) {
    for (size_t index = 0; literal[index] != '\0'; ++index) {
        if (offset + index >= value.size()) return false;
        const auto lhs = static_cast<unsigned char>(value[offset + index]);
        const auto rhs = static_cast<unsigned char>(literal[index]);
        if (std::tolower(lhs) != std::tolower(rhs)) return false;
    }
    return true;
}

size_t FindEmbeddedAffiliation(const std::string& text) {
    static constexpr const char* prefixes[] = {
        "institute", "instituto", "university", "universidad",
        "department", "faculty", "facultad", "school", "college",
        "laboratory"};
    for (size_t position = 1; position < text.size(); ++position) {
        if (!std::isspace(static_cast<unsigned char>(text[position - 1])))
            continue;
        size_t cursor = position;
        size_t digits = 0;
        while (cursor < text.size() && std::isdigit(static_cast<unsigned char>(text[cursor])) && digits < 3) {
            ++cursor;
            ++digits;
        }
        if (digits == 0 || digits > 2 || cursor >= text.size() ||
            !std::isspace(static_cast<unsigned char>(text[cursor])))
            continue;
        while (cursor < text.size() && std::isspace(static_cast<unsigned char>(text[cursor]))) ++cursor;
        for (const auto* prefix : prefixes)
            if (StartsWithCaseInsensitive(text, cursor, prefix)) return position;
    }
    return std::string::npos;
}

void StripCorrespondenceMarkers(std::string& text) {
    text = Trim(std::move(text));
    size_t leading_marker = 0;
    if (text.size() >= 1 && text[0] == '*') leading_marker = 1;
    else if (text.size() >= 2 && text[0] == '\\' && text[1] == '*') leading_marker = 2;
    if (leading_marker != 0) {
        size_t cursor = leading_marker;
        while (cursor < text.size() && std::isspace(static_cast<unsigned char>(text[cursor]))) ++cursor;
        if (StartsWithCaseInsensitive(text, cursor, "correspondence")) {
            text.erase(0, cursor);
        }
    }
    text = Trim(std::move(text));
    if (StartsWithCaseInsensitive(text, 0, "correspondence")) {
        const size_t star = text.find_last_of('*');
        if (star != std::string::npos && star > 0 &&
            text.find('*') == star) {
            size_t erase_begin = star;
            if (erase_begin > 0 && text[erase_begin - 1] == '\\') --erase_begin;
            text.erase(erase_begin);
        }
    }
    text = Trim(std::move(text));
}

void SplitAcademicAffiliations(PageIR& page) {
    std::vector<DocumentBlock> rebuilt;
    for(auto& block:page.blocks){
        if(block.type!="text"){
            rebuilt.push_back(std::move(block));
            continue;
        }
        if(block.text.find("<sup>")!=std::string::npos){
            const size_t split = FindEmbeddedAffiliation(block.text);
            if(split != std::string::npos){
                auto author=block;
                author.text=Trim(block.text.substr(0,split));
                author.bbox.y2=block.bbox.y1+block.bbox.Height()*.48f;
                auto affiliation=block;
                affiliation.text=Trim(block.text.substr(split));
                affiliation.bbox.y1=author.bbox.y2;
                if(!author.text.empty())rebuilt.push_back(std::move(author));
                block=std::move(affiliation);
            }
        }
        StripCorrespondenceMarkers(block.text);
        std::vector<size_t> starts;
        for(size_t position=0;position<block.text.size();++position)
            if(AffiliationMarkerAt(block.text,position))starts.push_back(position);
        if(starts.size()<2||starts.front()!=0){
            rebuilt.push_back(std::move(block));
            continue;
        }
        starts.push_back(block.text.size());
        const float part_height=block.bbox.Height()/static_cast<float>(starts.size()-1);
        for(size_t index=0;index+1<starts.size();++index){
            auto text=Trim(block.text.substr(starts[index],starts[index+1]-starts[index]));
            if(text.empty())continue;
            DocumentBlock part=block;
            part.text=std::move(text);
            part.bbox.y1=block.bbox.y1+part_height*index;
            part.bbox.y2=block.bbox.y1+part_height*(index+1);
            rebuilt.push_back(std::move(part));
        }
    }
    page.blocks=std::move(rebuilt);
    for(size_t index=0;index<page.blocks.size();++index)page.blocks[index].order=static_cast<int>(index);
}

void AppendContinuation(std::string& previous,const std::string& current) {
    const auto next=Trim(current);if(next.empty())return;if(!previous.empty()&&previous.back()=='-'&&!next.empty()&&static_cast<unsigned char>(next.front())<128){previous.pop_back();previous+=next;return;}const bool ascii_left=!previous.empty()&&static_cast<unsigned char>(previous.back())<128,ascii_right=static_cast<unsigned char>(next.front())<128;if(!previous.empty()&&(ascii_left||ascii_right))previous.push_back(' ');previous+=next;
}

bool MergeTextBlocks(PageIR& previous_page,DocumentBlock& previous,PageIR& current_page,DocumentBlock& current) {
    if(!MergeableText(previous)||!MergeableText(current)||EndsParagraph(previous.text)||StartsNewParagraph(current.text))return false;
    if(previous_page.height<=0||current_page.height<=0||previous.bbox.y2<previous_page.height*.72f||current.bbox.y1>current_page.height*.28f)return false;
    const float overlap=std::max(0.0f,std::min(previous.bbox.x2,current.bbox.x2)-std::max(previous.bbox.x1,current.bbox.x1)),minimum=std::min(previous.bbox.Width(),current.bbox.Width());
    if(minimum<=0||overlap/minimum<.7f||std::abs(previous.bbox.Width()-current.bbox.Width())/minimum>=1.0f)return false;
    AppendContinuation(previous.text,current.text);previous.cross_page=true;current.text.clear();return true;
}



std::string FooterSignature(const std::string&value){std::string result;for(unsigned char ch:value)if(ch<128&&std::isalpha(ch))result.push_back(static_cast<char>(std::tolower(ch)));return result;}

void NormalizeHeadingLevels(DocumentIR& document) {
    std::map<std::string,int>footer_signatures;for(const auto&page:document.pages)if(page.height>0)for(const auto&block:page.blocks)if((block.type=="text"||block.type=="footer")&&block.bbox.y1>=page.height*.88f){const auto signature=FooterSignature(block.text);if(signature.size()>=6)++footer_signatures[signature];}
    for(auto&page:document.pages)for(auto&block:page.blocks){if(block.type=="text"&&page.height>0&&block.bbox.y1>=page.height*.91f&&block.bbox.Height()<=page.height*.08f&&footer_signatures[FooterSignature(block.text)]>=2)block.type="footer";if(block.type=="figure_title"&&LooksLikeNumberedSectionHeading(block.text))block.type="paragraph_title";if(block.type=="doc_title")block.heading_level=1;else if(block.type=="paragraph_title")block.heading_level=2;}
}

bool IsContinuationCaption(const DocumentBlock& block) {
    if(block.type!="figure_title"&&block.type!="table_caption"&&block.type!="text")return false;
    std::string value=Normalize(block.text);
    value.erase(std::remove_if(value.begin(),value.end(),[](unsigned char ch){return ch=='.'||ch=='('||ch==')'||ch==':'||ch=='-';}),value.end());
    return value=="continued"||value=="tablecontinued"||value.find("continued")!=std::string::npos;
}

void RemoveEmptyBlocks(PageIR& page) {
    page.blocks.erase(std::remove_if(page.blocks.begin(),page.blocks.end(),[](const DocumentBlock&block){return !(block.type=="table"&&block.cross_page)&&block.text.empty()&&block.latex.empty()&&block.table_markdown.empty()&&block.mermaid.empty()&&block.image_path.empty();}),page.blocks.end());for(size_t i=0;i<page.blocks.size();++i)page.blocks[i].order=static_cast<int>(i);
}

}

void PostprocessDocument(DocumentIR& document) {
    if(!document.pages.empty() && std::all_of(document.pages.begin(),document.pages.end(),[](const auto &page){return page.reference_layout;})){
        FinishReferenceParagraphs(document);RemoveReferenceHeaderFooterDuplicates(document);MergeReferenceTables(document);return;
    }
    for(auto&page:document.pages){RecoverEmbeddedHeadings(page);SplitAcademicAffiliations(page);}
    NormalizeHeadingLevels(document);
    for(size_t index=document.pages.size();index>1;--index){auto&previous_page=document.pages[index-2];auto&current_page=document.pages[index-1];if(previous_page.blocks.empty()||current_page.blocks.empty())continue;DocumentBlock*previous_table=nullptr,*current_table=nullptr;for(auto it=previous_page.blocks.rbegin();it!=previous_page.blocks.rend();++it)if(it->type=="table"&&!it->table_markdown.empty()&&(previous_page.height<=0||it->bbox.y2>=previous_page.height*.65f)){previous_table=&*it;break;}for(auto&block:current_page.blocks)if(block.type=="table"&&!block.table_markdown.empty()&&(current_page.height<=0||block.bbox.y1<=current_page.height*.35f)){current_table=&block;break;}bool merged=false;if(previous_table&&current_table)merged=MergeTableBlocks(*previous_table,*current_table);if(merged&&current_table){for(auto&block:current_page.blocks){if(&block==current_table)break;if(IsContinuationCaption(block))block.text.clear();}}if(!merged){auto&previous=previous_page.blocks.back();auto&current=current_page.blocks.front();MergeTextBlocks(previous_page,previous,current_page,current);}RemoveEmptyBlocks(current_page);}
}

}
