#include "models/formula_preprocess.hpp"
#include "models/formula_model.hpp"
#include <nlohmann/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
int main() {
  // The service now selects a different MFR bundle through these variables.
  // CPU verification must still use that selected bundle without enabling EP.
  struct EnvironmentGuard {
    std::vector<std::pair<std::string,std::string>> saved;
    std::vector<std::string> absent;
    EnvironmentGuard() {
      for(const auto *key:{"MINERU_MFR_SCHEDULING","MINERU_MFR_MODEL_DIR","MINERU_MFR_ALL_EP",
          "MINERU_USE_EP","MINERU_EP_EXCLUSIVE_THREADS","MINERU_EP_COMPUTE_THREADS",
          "MINERU_MFR_ENCODER_SIZE","FILE2MD_MFR_DECODE_EP"}) {
        if(const auto *value=std::getenv(key))saved.emplace_back(key,value);else absent.emplace_back(key);
        unsetenv(key);
      }
    }
    ~EnvironmentGuard(){for(const auto &key:absent)unsetenv(key.c_str());for(const auto &[key,value]:saved)setenv(key.c_str(),value.c_str(),1);}
  } guard;
  using Provider=SpacemiT::File2MDProvider;
  auto require=[](bool value){if(!value)throw std::runtime_error("MFR deployment settings regression");};
  auto resolve=[&](Provider provider=Provider::kSpacemiT){return file2md::ResolveFormulaModelSettings("/models",provider,4);};
  auto settings=resolve();
  require(settings.directory=="/models/MFR/mfr_onnx/unimernet_hf_small_2503" && !settings.all_ep && !settings.decode_ep);
  {
    // With the adaptive bundle installed and no MINERU_MFR_* settings, the
    // SpacemiT provider uses the validated service configuration (all-EP).
    namespace fs=std::filesystem;
    const auto root=fs::temp_directory_path()/"file2md-mfr-default";
    const auto adaptive=root/"MFR/mfr_onnx/unimernet_hf_small_2503_adaptive";
    fs::create_directories(adaptive);std::ofstream(adaptive/"encoder.dynq.onnx")<<"fixture";
    auto selected=file2md::ResolveFormulaModelSettings(root.string(),Provider::kSpacemiT,8);
    require(selected.directory==adaptive.string() && selected.all_ep && selected.decode_ep && selected.ep_threads==6);
    selected=file2md::ResolveFormulaModelSettings(root.string(),Provider::kCpu,8);
    require(selected.directory==adaptive.string() && !selected.all_ep && !selected.decode_ep);
    setenv("MINERU_MFR_SCHEDULING","cpu",1);
    selected=file2md::ResolveFormulaModelSettings(root.string(),Provider::kSpacemiT,8);
    require(selected.directory==adaptive.string() && !selected.all_ep && !selected.decode_ep);
    unsetenv("MINERU_MFR_SCHEDULING");
    setenv("MINERU_MFR_ALL_EP","0",1);
    require(!file2md::ResolveFormulaModelSettings(root.string(),Provider::kSpacemiT,8).all_ep);
    unsetenv("MINERU_MFR_ALL_EP");
    fs::remove_all(root);
  }
  setenv("MINERU_MFR_MODEL_DIR","/verified/new-bundle",1);
  require(resolve().directory==settings.directory); // Python's legacy cpu route ignores the override.
  setenv("MINERU_MFR_SCHEDULING","ep",1);
  require(resolve().directory=="/verified/new-bundle");
  setenv("MINERU_MFR_ALL_EP","1",1);
  setenv("MINERU_EP_EXCLUSIVE_THREADS","8",1);
  setenv("MINERU_EP_COMPUTE_THREADS","6",1);
  settings=resolve();require(settings.all_ep && settings.decode_ep && settings.ep_threads==6);
  settings=resolve(Provider::kCpu);
  require(settings.directory=="/verified/new-bundle" && !settings.all_ep && !settings.decode_ep);
  setenv("MINERU_USE_EP","0",1);require(!resolve().all_ep && !resolve().decode_ep);
  setenv("MINERU_MFR_ENCODER_SIZE","160x576",1);
  settings=resolve();require(settings.encoder_height==160 && settings.encoder_width==576);
  setenv("MINERU_MFR_ENCODER_SIZE"," 128,448 ",1);
  settings=resolve();require(settings.encoder_height==128 && settings.encoder_width==448);
  for(const auto *invalid:{"191x672","0x672","-32x672","160x576extra","160x576,1","garbage"}) {
    setenv("MINERU_MFR_ENCODER_SIZE",invalid,1);settings=resolve();
    require(settings.encoder_height==192 && settings.encoder_width==672);
  }
  unsetenv("MINERU_MFR_MODEL_DIR");bool missing=false;
  try{resolve();}catch(const std::invalid_argument &){missing=true;}require(missing);
  setenv("MINERU_MFR_MODEL_DIR","/nonexistent-selected-bundle",1);missing=false;
  try{file2md::FormulaModel model("/models",Provider::kCpu,4,4);}
  catch(const std::runtime_error &error){missing=std::string(error.what()).find("/nonexistent-selected-bundle/encoder")!=std::string::npos;}
  require(missing); // An incomplete selected bundle must never fall back to old weights.
  nlohmann::json fixture;std::ifstream(FILE2MD_FORMULA_GOLDENS)>>fixture;
  for(const auto &test:fixture.at("images")) {
    const int w=test.at("width"),h=test.at("height"),channels=test.at("channels"),border=test.at("border");
    cv::Mat image(h,w,channels==3?CV_8UC3:CV_8UC1);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)for(int c=0;c<channels;++c) {
      int value=(x*37+y*19+c*73+x*y*11)%256;
      if(border<0)value=217;
      else if(x<border || x>=w-border || y<border || y>=h-border)value=255;
      image.ptr<unsigned char>(y)[x*channels+c]=value;
    }
    const auto data=file2md::FormulaImageTensor(image);uint64_t hash=14695981039346656037ULL;
    const auto *bytes=reinterpret_cast<const unsigned char *>(data.data());
    for(size_t i=0;i<data.size()*sizeof(float);++i){hash^=bytes[i];hash*=1099511628211ULL;}
    if(hash!=test.at("hash").get<uint64_t>())throw std::runtime_error("Formula input differs from Python: "+test.dump()+" actual="+std::to_string(hash));
  }
  for(const auto &test:fixture.at("latex")) {
    const auto actual=file2md::CleanFormulaLatex(test.at("input").get<std::string>());
    if(actual!=test.at("output").get<std::string>())throw std::runtime_error("Formula repair differs from Python: "+test.dump()+" actual="+actual);
  }
  std::cout<<"Formula preprocessing and LaTeX repairs match Python goldens\n";
}
