#include "pipeline/text_language.hpp"
#include "third_party/fasttext/src/fasttext.h"
#include <memory>
#include <sstream>
#include <stdexcept>

namespace file2md {
extern const unsigned char LanguageModelData[];
extern const std::size_t LanguageModelSize;

namespace {
class EmbeddedLanguageModel : public fasttext::FastText {
public:
  EmbeddedLanguageModel() {
    std::istringstream stream(std::string(reinterpret_cast<const char *>(LanguageModelData),LanguageModelSize));
    if(!checkModel(stream))throw std::runtime_error("Invalid embedded fastText language model");
    loadModel(stream);
  }
};
}

std::string DetectTextLanguage(const std::string &text) {
  if(text.empty())return {};
  std::string input;input.reserve(text.size()+1);bool kana=false;
  for(size_t i=0;i<text.size();) {
    const size_t begin=i;const auto c=static_cast<unsigned char>(text[i++]);
    uint32_t cp=c;int rest=0;
    if((c&0xe0)==0xc0){cp=c&31;rest=1;}
    else if((c&0xf0)==0xe0){cp=c&15;rest=2;}
    else if((c&0xf8)==0xf0){cp=c&7;rest=3;}
    while(rest-- && i<text.size())cp=(cp<<6)|(static_cast<unsigned char>(text[i++])&63);
    if(cp==10 || (cp>=0xd800 && cp<=0xdfff))continue;
    if(cp>0x3040 && cp<0x30ff)kana=true;
    input.append(text,begin,i-begin);
  }
  input+='\n';
  static const auto model=[] {
    return std::make_unique<EmbeddedLanguageModel>();
  }();
  std::istringstream stream(input);
  std::vector<std::pair<fasttext::real,std::string>> predictions;
  model->predictLine(stream,predictions,1,0);
  if(predictions.empty())return {};
  const auto &label=predictions.front().second;
  const std::string language=label.rfind("__label__",0)==0?label.substr(9):label;
  return language=="ja" && !kana?"zh":language;
}
}
