// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "models/formula_preprocess.hpp"
#include <algorithm>
#include <functional>
#include <regex>
#include <set>
#include <tuple>
#include <vector>

namespace file2md {
namespace {
using Match=std::smatch;
std::string Replace(const std::string &s,const std::regex &pattern,const std::function<std::string(const Match &)> &fn) {
  std::string out;size_t end=0;
  for(std::sregex_iterator it(s.begin(),s.end(),pattern),last;it!=last;++it) {
    out.append(s,end,size_t(it->position())-end);out+=fn(*it);end=it->position()+it->length();
  }
  out.append(s,end,std::string::npos);return out;
}
bool Escaped(const std::string &s,size_t pos) {
  size_t count=0;while(pos>0 && s[--pos]=='\\')++count;return count%2;
}
std::string BalancedBraces(const std::string &s) {
  std::vector<size_t> stack;std::set<size_t> unmatched;
  for(size_t i=0;i<s.size();++i)if(!Escaped(s,i)) {
    if(s[i]=='{')stack.push_back(i);
    else if(s[i]=='}'){if(stack.empty())unmatched.insert(i);else stack.pop_back();}
  }
  unmatched.insert(stack.begin(),stack.end());std::string out;
  for(size_t i=0;i<s.size();++i)if(!unmatched.count(i))out+=s[i];return out;
}
std::string LeftRightPairs(std::string s) {
  std::vector<std::pair<size_t,int>> left;int depth=0;
  std::vector<std::tuple<size_t,size_t,size_t>> changes;
  for(size_t i=0;i<s.size();) {
    if(Escaped(s,i)){++i;continue;}
    if(i+5<s.size() && s.compare(i,5,"\\left")==0){left.push_back({i,depth});i+=6;continue;}
    if(i+6<s.size() && s.compare(i,6,"\\right")==0) {
      if(!left.empty()) {
        const auto [pos,wanted]=left.back();left.pop_back();
        if(wanted!=depth) {
          int current=wanted;
          for(size_t j=pos;j<s.size();++j)if(!Escaped(s,j)) {
            if(s[j]=='{')++current;
            else if(s[j]=='}' && --current<wanted){changes.emplace_back(i,i+7,j);break;}
          }
        }
      }
      i+=7;continue;
    }
    if(s[i]=='{')++depth;else if(s[i]=='}' && depth>0)--depth;++i;
  }
  std::sort(changes.rbegin(),changes.rend());
  for(const auto &[start,end,target]:changes) {
    auto right=s.substr(start,end-start);s.erase(start,end-start);s.insert(std::min(target,s.size()),right);
  }
  return s;
}
std::string FixLeftRight(std::string s) {
  static const std::set<std::string> valid={"(",")","[","]","{","}","/","|","\\{","\\}","\\lceil","\\rceil","\\lfloor","\\rfloor","\\backslash","\\uparrow","\\downarrow","\\Uparrow","\\Downarrow","\\|","\\."};
  for(const auto &command:{"left","right"})s=Replace(s,std::regex(std::string("(\\\\")+command+")(\\S*)"),[&](const Match &m){return valid.count(m[2].str())?m.str():m[1].str()+".";});
  auto count=[&](const std::string &command) {
    const std::regex pattern("\\\\"+command+"(?![a-zA-Z])");return std::distance(std::sregex_iterator(s.begin(),s.end(),pattern),std::sregex_iterator());
  };
  if(count("left")==count("right"))return LeftRightPairs(std::move(s));
  return std::regex_replace(s,std::regex(R"(\\left\.?|\\right\.?)"),"");
}
std::string FixEnvironments(std::string s) {
  for(const std::string env:{"array","matrix","pmatrix","bmatrix","vmatrix","Bmatrix","Vmatrix","cases","aligned","gathered","align","align*"}) {
    const std::regex begin("\\\\begin\\{"+env+"\\}"),end("\\\\end\\{"+env+"\\}");
    const auto nbegin=std::distance(std::sregex_iterator(s.begin(),s.end(),begin),std::sregex_iterator());
    const auto nend=std::distance(std::sregex_iterator(s.begin(),s.end(),end),std::sregex_iterator());
    if(nend>nbegin) {
      Match format;std::string fmt=env=="array"?"{c}":"";
      if(std::regex_search(s,format,std::regex("\\\\begin\\{"+env+"\\}\\{([^}]*)\\}")))fmt="{"+format[1].str()+"}";
      const std::string prefix="\\begin{"+env+"}"+fmt+" ";
      for(auto i=nbegin;i<nend;++i)s=prefix+s;
    } else for(auto i=nend;i<nbegin;++i)s+=" \\end{"+env+"}";
  }
  return s;
}
bool Letter(char c) {return (c>='a'&&c<='z')||(c>='A'&&c<='Z');}
}
std::string CleanFormulaLatex(std::string s) {
  // Match MinerU model/mfr/utils.py, including the order of repairs. Model
  // tokens alone are not the returned LaTeX: unsupported commands and damaged
  // braces/environments are normalized by the Python reference.
  s=FixEnvironments(FixLeftRight(BalancedBraces(s)));
  s=Replace(s,std::regex(R"(\\up([a-zA-Z]+))"),[](const Match &m) {
    const auto suffix=m[1].str();return suffix=="arrow"||suffix=="downarrow"||suffix=="lus"||suffix=="silon"?m.str():"\\"+suffix;
  });
  s=std::regex_replace(s,std::regex(R"(\\(?:lefteqn|boldmath|ensuremath|centering|textsubscript|sides|textsl|textcent|emph|protect|null))"),"");
  const std::pair<const char *,const char *> replacements[]={
    {"\\underbar","\\underline"},{"\\Bar","\\hat"},{"\\Hat","\\hat"},{"\\Tilde","\\tilde"},
    {"\\slash","/"},{"\\textperthousand","‰"},{"\\sun","☉"},{"\\textunderscore","\\_"},
    {"\\fint","⨏"},{"\\up ","\\ "},{"\\vline = ","\\models "},{"\\vDash ","\\models "},
    {"\\sq \\sqcup ","\\square "},{"\\copyright","©"},{"\\Dot","\\dot"}};
  for(const auto &[from,to]:replacements)for(size_t pos=0;(pos=s.find(from,pos))!=std::string::npos;pos+=std::char_traits<char>::length(to))s.replace(pos,std::char_traits<char>::length(from),to);
  const auto original=s;
  s=Replace(original,std::regex(R"(\\(.))"),[&](const Match &m) {
    const char next=m[1].str()[0];
    if(std::string("#$%&~_^|\\{} \t\n\r\v\f").find(next)!=std::string::npos)return m.str();
    const size_t pos=m.position()+2;
    if(Letter(next) && pos<original.size() && Letter(original[pos]))return m.str();
    return std::string("\\ ")+m[1].str();
  });
  s=std::regex_replace(s,std::regex(R"(\\qquad(?!\s))"),"\\qquad ");
  while(!s.empty() && s.back()=='\\')s.pop_back();return s;
}
}
