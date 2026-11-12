#include "models/ocr_preprocess.hpp"
#include "models/ocr_language.hpp"
#include "models/ocr_geometry.hpp"
#include "models/ocr_confidence.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <cstring>

namespace {
cv::Mat Pattern(int width,int height) {
  cv::Mat image(height,width,CV_8UC3);
  for(int y=0;y<height;++y)for(int x=0;x<width;++x)for(int c=0;c<3;++c)
    image.at<cv::Vec3b>(y,x)[c]=(x*37+y*19+c*73+x*y*11)%256;
  return image;
}
uint64_t Hash(const std::vector<float> &tensor) {
  uint64_t h=UINT64_C(14695981039346656037);
  const auto *p=reinterpret_cast<const uint8_t*>(tensor.data());
  for(size_t i=0;i<tensor.size()*sizeof(float);++i){h^=p[i];h*=UINT64_C(1099511628211);}
  return h;
}
} // namespace
int main() {
  nlohmann::json confidence_goldens;
  std::ifstream(std::filesystem::path(FILE2MD_OCR_CROP_GOLDENS).parent_path()/"ctc-confidence.json")>>confidence_goldens;
  std::vector<float> actual_model_scores;
  size_t confidence_index=0;
  for(const auto &test:confidence_goldens["cases"]) {
    const int classes=test["classes"];
    std::vector<float> row(classes);
    if(test.contains("input_hex")) {
      const auto hex=test["input_hex"].get<std::string>();
      for(int i=0;i<classes;++i) {
        uint32_t bits=0;
        for(int b=0;b<4;++b)bits|=uint32_t(std::stoul(hex.substr(i*8+b*2,2),nullptr,16))<<(8*b);
        std::memcpy(&row[i],&bits,sizeof(float));
      }
    } else {
      const int seed=test["seed"];
      for(int c=0;c<classes;++c)row[c]=((c*37+seed*23)%211-105)/16.f;
      row[(seed*7)%classes]+=8.f;
    }
    const float score=file2md::ReferenceCtcRowConfidence(row.data(),row.size(),*std::max_element(row.begin(),row.end()));
    const float expected=test["score"];
    if(std::abs(score-expected)>1e-7f || (score>.5f)!=(expected>.5f) || (score>=.5f)!=(expected>=.5f)) {
      std::cerr<<"Python CTC confidence differs at case "<<confidence_index<<": "<<score<<" versus "<<expected<<"\n";return 1;
    }
    if(test.value("actual_model_output",false))actual_model_scores.push_back(score);
    ++confidence_index;
  }
  if(std::abs(file2md::ReferenceMeanConfidence(actual_model_scores)-confidence_goldens["real_model_mean"].get<float>())>1e-7f)
    throw std::runtime_error("CTC retained-frame mean differs from Python");
  nlohmann::json crop_goldens;
  std::ifstream(FILE2MD_OCR_CROP_GOLDENS)>>crop_goldens;
  size_t crop_index=0;
  for(const auto &test:crop_goldens["cases"]) {
    const auto shape=test["source_shape"].get<std::vector<int>>();
    cv::Mat input=Pattern(shape[1],shape[0]);
    if(test.contains("input_hex")) {
      const auto hex=test["input_hex"].get<std::string>();
      for(size_t i=0;i<input.total()*input.elemSize();++i)
        input.data[i]=static_cast<unsigned char>(std::stoul(hex.substr(i*2,2),nullptr,16));
    }
    std::array<cv::Point2f,4> quad;
    for(size_t i=0;i<4;++i)quad[i]={test["quad"][i][0],test["quad"][i][1]};
    const auto crop=file2md::CropTextQuad(input,quad);
    uint64_t hash=UINT64_C(14695981039346656037);
    for(int y=0;y<crop.rows;++y)for(size_t x=0;x<crop.cols*crop.elemSize();++x) {
      hash^=crop.ptr<uint8_t>(y)[x];hash*=UINT64_C(1099511628211);
    }
    if(crop.rows!=test["shape"][0] || crop.cols!=test["shape"][1] || hash!=test["hash"].get<uint64_t>()) {
      std::cerr<<"Python OCR crop differs at case "<<crop_index<<": "<<hash<<"\n";return 1;
    }
    ++crop_index;
  }
  for(const auto *alias:{"en","latin","japan","chinese_cht","seal","seal_lite"})
    if(file2md::OcrLanguageFiles(alias)!=file2md::OcrLanguageFiles("ch"))
      throw std::runtime_error("OCR alias selects a different model/dictionary from MinerU");
  if(file2md::OcrLanguageFiles("ch_server").first!="ch_PP-OCRv6_medium_rec_infer.onnx" ||
     file2md::OcrLanguageFiles("ru")!=file2md::OcrLanguageFiles("east_slavic"))
    throw std::runtime_error("OCR language configuration differs from MinerU");
  nlohmann::json goldens;
  std::ifstream(FILE2MD_OCR_GOLDENS)>>goldens;
  for(const auto &test:goldens["detector"]) {
    const auto d=test["size"].get<std::vector<int>>();
    const auto actual=Hash(file2md::OcrDetectorTensor(Pattern(d[0],d[1]),d[2],d[3]));
    if(actual!=test["hash"].get<uint64_t>()) {
      std::cerr<<"Detector tensor differs from Python at "<<d[0]<<"x"<<d[1]<<": "<<actual<<"\n";return 1;
    }
  }
  for(const auto &test:goldens["recognizer"]) {
    std::vector<cv::Mat> crops;
    for(const auto &d:test["crops"])crops.push_back(Pattern(d[0],d[1]));
    const auto batches=file2md::PlanOcrRecognitionBatches(crops,test["minimum_width"],3000);
    if(batches.size()!=test["batches"].size())throw std::runtime_error("Recognition partition differs from Python");
    for(size_t i=0;i<batches.size();++i) {
      const auto &expected=test["batches"][i];
      if(expected.contains("indices") && batches[i].indices!=expected["indices"].get<std::vector<size_t>>())
        throw std::runtime_error("Equal-aspect OCR crop order differs from Python");
      if(batches[i].width!=expected["size"][3] || batches[i].indices.size()!=expected["size"][0] ||
         Hash(file2md::OcrRecognitionTensor(crops,batches[i]))!=expected["hash"].get<uint64_t>())
        throw std::runtime_error("Recognition tensor differs from Python");
    }
  }
  std::vector<cv::Mat> wide(16,Pattern(401,48));
  if(file2md::PlanOcrRecognitionBatches(wide,48,0).size()!=1)
    throw std::runtime_error("Disabled width budget must restore fixed batch size");
  std::cout<<"Python OCR preprocessing goldens passed\n";
}
