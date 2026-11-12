// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#pragma once
#include <stdexcept>
#include <initializer_list>
#include <string>
#include <utility>

namespace file2md {
// Keep this private mapping aligned with MinerU's ocr_language.py and
// models_config_onnx.yml. In particular, `en` selects the multilingual v6
// recognizer, just like `ch`; it does not select the older English v5 model.
inline std::pair<std::string,std::string> OcrLanguageFiles(std::string language) {
  if(language.empty() || language=="en" || language=="japan" ||
     language=="chinese_cht" || language=="latin")language="ch";
  if(language=="seal")language="seal_lite";
  const auto aliases=[&](std::initializer_list<const char *> values) {
    for(const auto *value:values)if(language==value)return true;
    return false;
  };
  if(aliases({"ru","be","uk"}))language="east_slavic";
  else if(aliases({"ar","fa","ug","ur","ps","ku","sd","bal"}))language="arabic";
  else if(aliases({"rs_cyrillic","bg","mn","abq","ady","kbd","ava","dar","inh","che","lbe","lez","tab","kk","ky","tg","mk","tt","cv","ba","mhr","mo","udm","kv","os","bua","xal","tyv","sah","kaa"}))language="cyrillic";
  else if(aliases({"hi","mr","ne","bh","mai","ang","bho","mah","sck","new","gom","sa","bgc"}))language="devanagari";
  if(language=="ch_server")return {"ch_PP-OCRv6_medium_rec_infer.onnx","ppocrv6_dict.txt"};
  if(language=="ch" || language=="seal_lite")return {"ch_PP-OCRv6_small_rec_infer.onnx","ppocrv6_dict.txt"};
  if(language=="east_slavic")return {"eslav_PP-OCRv5_rec_infer.onnx","ppocrv5_eslav_dict.txt"};
  if(language=="ka")return {"ka_PP-OCRv3_rec_infer.pth","ka_dict.txt"};
  for(const auto *key:{"korean","ta","te","arabic","cyrillic","devanagari","el","th"})
    if(language==key)return {language+"_PP-OCRv5_rec_infer.onnx","ppocrv5_"+language+"_dict.txt"};
  throw std::invalid_argument("Unsupported OCR language: "+language);
}
} // namespace file2md
