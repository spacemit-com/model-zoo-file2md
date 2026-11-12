// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "models/code_language.hpp"
#include "runtime/onnx_runtime.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>

namespace file2md {
extern const unsigned char CodeLanguageModelData[];
extern const std::size_t CodeLanguageModelSize;
extern const char CodeLanguageModelConfig[];
namespace {
const nlohmann::json &Config() {
  static const auto config=nlohmann::json::parse(CodeLanguageModelConfig);
  return config;
}
bool ByteSpace(unsigned char c) {return c==' ' || (c>=9 && c<=13);}
int CodeEpThreads(int fallback) {
  int width=fallback>0?fallback:6;
  for(const char *name:{"MINERU_EP_EXCLUSIVE_THREADS","MINERU_EP_COMPUTE_THREADS"}) {
    if(const char *value=std::getenv(name);value && *value) {
      size_t end=0;const int parsed=std::stoi(value,&end);
      if(value[end]!='\0'||parsed<=0)
        throw std::invalid_argument(std::string(name)+" must be a positive integer");
      width=std::string(name)=="MINERU_EP_EXCLUSIVE_THREADS"?parsed:std::min(width,parsed);
    }
  }
  return width;
}
struct Classifier {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"file2md-magika"};
  Ort::SessionOptions options;
  Ort::Session session;
  Classifier():session(env,CodeLanguageModelData,CodeLanguageModelSize,options){}
};
}
std::vector<int32_t> CodeLanguageFeatures(const std::string &text) {
  const auto &config=Config();
  const size_t beg_size=config["beg_size"],end_size=config["end_size"],block_size=config["block_size"];
  const size_t count=std::min(block_size,text.size());
  size_t first=0,last=text.size();
  while(first<count && ByteSpace(static_cast<unsigned char>(text[first])))++first;
  while(last>text.size()-count && ByteSpace(static_cast<unsigned char>(text[last-1])))--last;
  std::vector<int32_t> result(beg_size+end_size,config["padding_token"].get<int32_t>());
  const size_t beg_count=std::min(beg_size,count-first);
  for(size_t i=0;i<beg_count;++i)result[i]=static_cast<unsigned char>(text[first+i]);
  const size_t end_count=std::min(end_size,last-(text.size()-count));
  for(size_t i=0;i<end_count;++i)result[beg_size+end_size-end_count+i]=static_cast<unsigned char>(text[last-end_count+i]);
  return result;
}
std::string ClassifyCodeLanguage(const std::string &text) {
  return ClassifyCodeLanguage(text,SpacemiT::File2MDProvider::kCpu,0);
}
std::string ClassifyCodeLanguage(const std::string &text,
    SpacemiT::File2MDProvider provider,int threads) {
  if(text.empty())return "txt";
  try {
    const auto &config=Config();
    const size_t minimum=config["min_file_size_for_dl"];
    if(text.size()<minimum)return "txt";
    auto features=CodeLanguageFeatures(text);
    if(features.at(minimum-1)==config["padding_token"].get<int32_t>())return "txt";
    // The reference acquires a separate serial EP stage for Magika. Keep the
    // embedded model so native inference remains independent of Python paths.
    auto exclusive=provider==SpacemiT::File2MDProvider::kSpacemiT?
        std::make_unique<OnnxSession>("embedded-magika",CodeLanguageModelData,
            CodeLanguageModelSize,provider,CodeEpThreads(threads)):nullptr;
    auto cpu_session=[]()->Ort::Session&{static Classifier classifier;return classifier.session;};
    auto &session=exclusive?exclusive->Get():cpu_session();
    auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    const std::array<int64_t,2> shape={1,static_cast<int64_t>(features.size())};
    auto tensor=Ort::Value::CreateTensor<int32_t>(memory,features.data(),features.size(),shape.data(),shape.size());
    const char *input="bytes",*output="target_label";
    auto prediction=session.Run(Ort::RunOptions{},&input,&tensor,1,&output,1);
    const auto count=prediction[0].GetTensorTypeAndShapeInfo().GetElementCount();
    const auto *scores=prediction[0].GetTensorData<float>();
    const size_t index=std::max_element(scores,scores+count)-scores;
    const auto label=config["target_labels_space"].at(index).get<std::string>();
    const double threshold=config["thresholds"].value(label,config["medium_confidence_threshold"].get<double>());
    // Both generic low-confidence outputs (txt/unknown) become txt in MinerU.
    if(scores[index]<threshold)return "txt";
    const auto mapped=config["overwrite_map"].value(label,label);
    return mapped=="unknown"?"txt":mapped;
  } catch(const std::exception &) {
    if(provider==SpacemiT::File2MDProvider::kSpacemiT)throw;
    // Same non-EP exception fallback as guess_language_by_text.
    return "txt";
  }
}
}
