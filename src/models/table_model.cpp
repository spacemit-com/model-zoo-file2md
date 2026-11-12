// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "models/table_model.hpp"
#include "models/table_structure.hpp"
#include "models/image_preprocess.hpp"
#include "models/ocr_model.hpp"
#include "runtime/onnx_runtime.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace fs=std::filesystem;
namespace {
int TableDetectionThreads() {
  // MinerU keeps the CPU RT-DETR pool separate from the OCR/classifier pool.
  // Dynamic quantization also depends on this partitioning, so the thread
  // count is part of the reference inference configuration.
  if(const char *value=std::getenv("MINERU_RTDETR_THREADS"))
    return *value?std::stoi(value):0;
  return 6;
}

int ExclusiveTableThreads(int fallback) {
  int width=fallback>0?fallback:6;
  for(const char *name:{"MINERU_EP_EXCLUSIVE_THREADS","MINERU_EP_COMPUTE_THREADS"}) {
    if(const char *value=std::getenv(name);value && *value) {
      size_t end=0;const int parsed=std::stoi(value,&end);
      if(value[end]!='\0' || parsed<=0)
        throw std::invalid_argument(std::string(name)+" must be a positive integer");
      width=std::string(name)=="MINERU_EP_EXCLUSIVE_THREADS"?parsed:std::min(width,parsed);
    }
  }
  return width;
}
}
struct TableModel::Impl {
  std::unique_ptr<OnnxSession> classifier,wired,wireless;
  fs::path classifier_path,wired_path,wireless_path;
  SpacemiT::File2MDProvider provider;
  std::string model_root;
  int threads,ep_threads;
  std::unique_ptr<OcrModel> refinement_ocr;
  size_t trace_index=0;
  Impl(const fs::path &root,SpacemiT::File2MDProvider selected,int count)
    :classifier_path(root/"TabCls/paddle_table_cls/PP-LCNet_x1_0_table_cls.onnx"),
     wired_path(root/"TabRec/RtdetrTable/rtdetr_l_wired.onnx"),
     wireless_path(root/"TabRec/RtdetrTable/rtdetr_l_wireless.onnx"),
     provider(selected),model_root(root.string()),threads(count),
     ep_threads(selected==SpacemiT::File2MDProvider::kSpacemiT?ExclusiveTableThreads(count):0) {
    if(provider==SpacemiT::File2MDProvider::kCpu) {
      classifier=std::make_unique<OnnxSession>(classifier_path.string(),provider,count);
      wired=std::make_unique<OnnxSession>(wired_path.string(),provider,TableDetectionThreads());
      wireless=std::make_unique<OnnxSession>(wireless_path.string(),provider,TableDetectionThreads());
    }
  }

  bool IsWired(const cv::Mat &rgb) {
    const double scale=256.0/std::min(rgb.rows,rgb.cols);
    const auto resized=ResizeReferenceLinear(rgb,{int(std::nearbyint(rgb.cols*scale)),int(std::nearbyint(rgb.rows*scale))});
    const auto crop=resized(cv::Rect((resized.cols-224)/2,(resized.rows-224)/2,224,224));
    const double mean[]={.485,.456,.406},sd[]={.229,.224,.225};
    std::vector<float> data(3*224*224);
    for(int c=0;c<3;++c) {
      const float alpha=float((1.0/255)/sd[c]),beta=float(-mean[c]/sd[c]);
      for(int y=0;y<224;++y)for(int x=0;x<224;++x) {
        volatile float product=float(crop.at<cv::Vec3b>(y,x)[c])*alpha;
        data[c*224*224+y*224+x]=product+beta;
      }
    }
    const std::array<int64_t,4> shape{1,3,224,224};
    auto tensor=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),4);
    // Keep only this stage's EP alive. RT-DETR and cell refinement can each
    // acquire the full device width after this local session is released.
    auto exclusive=provider==SpacemiT::File2MDProvider::kSpacemiT?
      std::make_unique<OnnxSession>(classifier_path.string(),provider,ep_threads):nullptr;
    auto &session=exclusive?*exclusive:*classifier;
    const char *in[]={"x"};const auto names=session.OutputNames();const char *out[]={names[0].c_str()};
    auto values=session.Run(in,&tensor,1,out,1);
    const float *p=values[0].GetTensorData<float>();
    double minimum=.95;if(const char *v=std::getenv("MINERU_TABLE_WIRED_MIN_SCORE"))try{minimum=std::stod(v);}catch(...){}
    const double confidence=std::nearbyint(double(p[0])*1000)/1000;
    return p[0]>=p[1] && confidence>=minimum;
  }

  std::vector<TableCell> Detect(const cv::Mat &rgb,bool is_wired) {
    const auto resized=ResizeBilinearRgb(rgb,{640,640});
    std::vector<float> data(3*640*640);
    for(int c=0;c<3;++c)for(int y=0;y<640;++y)for(int x=0;x<640;++x)
      data[c*640*640+y*640+x]=float(resized.at<cv::Vec3b>(y,x)[c])/255.0f;
    const std::array<int64_t,4> image_shape{1,3,640,640};const std::array<int64_t,2> pair_shape{1,2};
    float im_shape[]={640,640},scale_factor[]={float(640.0/rgb.rows),float(640.0/rgb.cols)};
    auto image=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),image_shape.data(),4);
    auto ishape=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),im_shape,2,pair_shape.data(),2);
    auto sf=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),scale_factor,2,pair_shape.data(),2);
    std::array<Ort::Value,3> inputs{std::move(ishape),std::move(image),std::move(sf)};
    const char *in[]={"im_shape","image","scale_factor"},*out[]={"fetch_name_0","fetch_name_1"};
    auto exclusive=provider==SpacemiT::File2MDProvider::kSpacemiT?
      std::make_unique<OnnxSession>((is_wired?wired_path:wireless_path).string(),provider,ep_threads):nullptr;
    auto &session=exclusive?exclusive->Get():(is_wired?wired->Get():wireless->Get());
    auto values=session.Run(Ort::RunOptions{nullptr},in,inputs.data(),3,out,2);
    const auto count=values[0].GetTensorTypeAndShapeInfo().GetElementCount()/6;
    const float *p=values[0].GetTensorData<float>();std::vector<TableCell> cells;
    for(size_t i=0;i<count;++i){const float *r=p+i*6;if(double(r[1])<.3)continue;cells.push_back({{r[2],r[3],r[4],r[5]},r[1],{}});}
    return cells;
  }

  void Refine(std::vector<TableCell> &cells,const cv::Mat &rgb) {
    // The pinned Python pipeline calls the single-image detector here without
    // an EP stage. Its lazy session is None and the per-cell handler skips the
    // failed attempt, leaving every matched cell unchanged. Preserve that
    // effective EP behavior; running CPU or EP refinement would change text.
    // CPU refinement remains enabled. Revisit this route with the oracle when
    // its per-cell detector acquires an EP session.
    if(provider==SpacemiT::File2MDProvider::kSpacemiT)return;
    for(auto &cell:cells) {
      if(cell.texts.empty())continue;
      const double height=std::max(cell.bbox[3]-cell.bbox[1],1.0);
      bool need=false;double old_min=1;
      for(const auto &t:cell.texts){old_min=std::min(old_min,t.score);if(t.score<.85 || t.bbox[3]-t.bbox[1]>height*1.5)need=true;}
      if(!need)continue;
      const int x1=std::max(0,int(cell.bbox[0])-2),y1=std::max(0,int(cell.bbox[1])-2);
      const int x2=std::min(rgb.cols,int(cell.bbox[2])+2),y2=std::min(rgb.rows,int(cell.bbox[3])+2);
      if(x2<=x1 || y2<=y1)continue;
      cv::Mat crop=rgb(cv::Rect(x1,y1,x2-x1,y2-y1));
      if(crop.rows<32){const double scale=32.0/crop.rows;cv::resize(crop,crop,{std::max(1,int(crop.cols*scale)),int(crop.rows*scale)},0,0,cv::INTER_CUBIC);}
      if(!refinement_ocr)refinement_ocr=std::make_unique<OcrModel>(model_root,"ch",provider,threads,false,threads,.5f,true,1.6);
      const auto recognized=refinement_ocr->Predict(crop);
      if(recognized.empty())continue;
      double sum=0;std::string text;
      for(const auto &line:recognized){if(!text.empty())text+=' ';text+=line.text;sum+=line.confidence;}
      const double average=sum/recognized.size();
      if(average>old_min)cell.texts={TableText{cell.bbox,EscapeTableText(text),average}};
    }
  }
};

TableModel::TableModel(const std::string &root,SpacemiT::File2MDProvider provider,int threads):impl_(std::make_unique<Impl>(root,provider,threads)){}
TableModel::~TableModel()=default;

std::string TableModel::Predict(const cv::Mat &rgb,const std::vector<TextLine> &lines,const cv::Mat &wired_image) {
  if(rgb.empty())return {};
  const auto &wired_rgb=wired_image.empty()?rgb:wired_image;
  const bool wired=impl_->IsWired(wired_rgb);
  const auto &structure_rgb=wired?wired_rgb:rgb;
  nlohmann::json trace;fs::path trace_path;
  if(const char *path=std::getenv("FILE2MD_PARITY_TRACE_DIR");path&&*path) {
    trace_path=fs::path(path)/("table-"+std::to_string(impl_->trace_index++));fs::create_directories(trace_path);
    cv::imwrite((trace_path/"rgb.png").string(),rgb);cv::imwrite((trace_path/"wired-rgb.png").string(),wired_rgb);
    trace["wired"]=wired;trace["shape"]={rgb.rows,rgb.cols};trace["wired_shape"]={wired_rgb.rows,wired_rgb.cols};
    for(const auto &line:lines)trace["ocr"].push_back({{"bbox",{line.bbox.x1,line.bbox.y1,line.bbox.x2,line.bbox.y2}},{"text",line.text},{"score",line.confidence}});
  }
  std::vector<TableText> texts;
  for(const auto &line:lines) {
    auto text=line.text;
    if(text=="香")text="否";else if(text=="哦樂")text="哦";
    else if(text.size()==4 && text[0]>='0' && text[0]<='9' && text.substr(1)=="號")text.resize(1);
    texts.push_back({{line.bbox.x1,line.bbox.y1,line.bbox.x2,line.bbox.y2},
                     line.type=="table_inline"?text:EscapeTableText(text),line.confidence});
  }
  const auto render=[&](const cv::Mat &image,bool use_wired) {
    auto cells=impl_->Detect(image,use_wired);
    const auto snapshot=[&](){auto result=nlohmann::json::array();for(const auto &cell:cells){auto texts=nlohmann::json::array();for(const auto &text:cell.texts)texts.push_back({{"bbox",text.bbox},{"text",text.text},{"score",text.score}});result.push_back({{"bbox",cell.bbox},{"score",cell.score},{"texts",texts}});}return result;};
    nlohmann::json record;if(!trace_path.empty()){record["wired"]=use_wired;record["detected"]=snapshot();}
    MatchTableText(cells,texts);if(!trace_path.empty())record["matched"]=snapshot();
    impl_->Refine(cells,image);auto result=RenderTableCells(cells);
    if(!trace_path.empty()){record["refined"]=snapshot();record["html"]=result;trace["stages"].push_back(std::move(record));}
    return result;
  };
  auto html=render(structure_rgb,wired);
  const char *fallback=std::getenv("MINERU_TABLE_WIRED_QUALITY_FALLBACK");
  if(wired && (!fallback || std::string(fallback)!="0")) {
    const auto coverage=TableHtmlOcrCoverage(html,texts);
    if(coverage.second>=2 && coverage.first<coverage.second) {
      auto alternative=render(rgb,false);
      if(TableHtmlOcrCoverage(alternative,texts).first>coverage.first)html=std::move(alternative);
    }
  }
  if(!trace_path.empty()){trace["html"]=html;std::ofstream(trace_path/"trace.json")<<trace.dump(2);}
  return html;
}
} // namespace file2md
