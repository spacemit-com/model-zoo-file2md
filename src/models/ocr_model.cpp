#include "models/ocr_model.hpp"
#include "models/ocr_geometry.hpp"
#include "models/ocr_preprocess.hpp"
#include "models/ocr_language.hpp"
#include "models/ocr_confidence.hpp"
#include <cstdlib>
#include "runtime/onnx_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace fs = std::filesystem;

namespace {
struct Detection { std::vector<cv::Point2f> polygon; std::array<cv::Point2f,4> quad; float score = 0; };

int PythonRoundToStride32(int value) {
    const int quotient = value / 32;
    const int remainder = value % 32;
    const bool round_up = remainder > 16 || (remainder == 16 && quotient % 2 != 0);
    return std::max(32, (quotient + (round_up ? 1 : 0)) * 32);
}

std::string RecModelFor(const std::string& language) {
    return OcrLanguageFiles(language).first;
}

std::string DictFor(const std::string& language) {
    return OcrLanguageFiles(language).second;
}

int ExclusiveOcrThreads(int fallback) {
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

struct OcrModel::Impl {
    std::unique_ptr<OnnxSession> detector,recognizer;
    fs::path detector_path,recognizer_path;
    SpacemiT::File2MDProvider detector_provider,provider;
    int detector_threads,threads;
    std::vector<std::string> dictionary{"blank"};
    float det_threshold = .3f;
    float box_threshold = .5f;
    double unclip_ratio = 1.5;
    float drop_score = .5f;
    bool is_seal = false;
    bool merge_detection_boxes = true;
    bool rgb_to_bgr = false;
    size_t detection_phase_depth = 0;

    Impl(const fs::path& root, const std::string& language,
         SpacemiT::File2MDProvider provider, int threads,bool merge_boxes,int cpu_threads,float detector_box_threshold,bool convert_rgb_to_bgr,double selected_unclip_ratio,float recognition_score_threshold)
        : detector_path(root / "ch_PP-OCRv6_small_det_infer.onnx"),
          recognizer_path(root / RecModelFor(language)),
          detector_provider(provider),provider(provider),
          detector_threads(cpu_threads>0?cpu_threads:threads),threads(threads) {
        if(provider==SpacemiT::File2MDProvider::kSpacemiT) {
            // Match the reference's independent detector/recognizer stages.
            // Holding either EP session here would reserve all AI cores while
            // another OCR object or a table/flowchart stage needs them.
            this->threads=detector_threads=ExclusiveOcrThreads(threads);
        } else {
            detector=std::make_unique<OnnxSession>(detector_path.string(),provider,detector_threads);
            recognizer=std::make_unique<OnnxSession>(recognizer_path.string(),provider,threads);
        }
        merge_detection_boxes=merge_boxes;box_threshold=detector_box_threshold;rgb_to_bgr=convert_rgb_to_bgr;unclip_ratio=selected_unclip_ratio;drop_score=recognition_score_threshold;if(language=="seal" || language=="seal_lite"){is_seal=true;merge_detection_boxes=false;det_threshold=.2f;box_threshold=.6f;unclip_ratio=.5;drop_score=0.0f;}
        std::ifstream input(root / "dict" / DictFor(language));
        std::string line;
        while (std::getline(input, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            dictionary.push_back(line);
        }
        dictionary.push_back(" ");
    }

    std::vector<Detection> Detect(const cv::Mat& rgb) {
        const int src_h = rgb.rows, src_w = rgb.cols;
        float ratio=1.0f;if(is_seal&&std::min(src_h,src_w)<736)ratio=736.0f/std::min(src_h,src_w);else if(!is_seal&&std::max(src_h,src_w)>960)ratio=960.0f/std::max(src_h,src_w);
        int scaled_h=static_cast<int>(src_h*ratio),scaled_w=static_cast<int>(src_w*ratio);
        if(std::max(scaled_h,scaled_w)>4000){const float limit_ratio=4000.0f/std::max(scaled_h,scaled_w);scaled_h=static_cast<int>(scaled_h*limit_ratio);scaled_w=static_cast<int>(scaled_w*limit_ratio);}
        // PaddleOCR truncates the scaled dimensions first and then uses
        // Python's round-to-even before aligning to 32.  std::round(.5)
        // rounds away from zero, which turned this 1080x1440 input into
        // 736x960 instead of Python's 704x960 and merged adjacent columns.
        const int h=PythonRoundToStride32(scaled_h),w=PythonRoundToStride32(scaled_w);
        cv::Mat converted;
        if(rgb_to_bgr) cv::cvtColor(rgb, converted, cv::COLOR_RGB2BGR);
        else converted = rgb;
        auto data = OcrDetectorTensor(converted, w, h);
        std::array<int64_t,4> shape{1,3,h,w};
        auto tensor = Ort::Value::CreateTensor<float>(CpuMemoryInfo(), data.data(), data.size(),
                                                       shape.data(), shape.size());
        const char* in[] = {"input"}; const char* out[] = {"output"};
        if(provider==SpacemiT::File2MDProvider::kSpacemiT && detection_phase_depth && !detector)
            detector=std::make_unique<OnnxSession>(detector_path.string(),detector_provider,detector_threads);
        auto exclusive=provider==SpacemiT::File2MDProvider::kSpacemiT && !detection_phase_depth?
            std::make_unique<OnnxSession>(detector_path.string(),detector_provider,detector_threads):nullptr;
        auto &session=exclusive?*exclusive:*detector;
        auto values = session.Run( in, &tensor, 1, out, 1);
        auto out_shape = values[0].GetTensorTypeAndShapeInfo().GetShape();
        int oh = static_cast<int>(out_shape[2]), ow = static_cast<int>(out_shape[3]);
        const float* prob = values[0].GetTensorData<float>();
        cv::Mat score(oh,ow,CV_32F,const_cast<float*>(prob));
        cv::Mat bitmap; cv::threshold(score, bitmap, det_threshold, 255, cv::THRESH_BINARY);
        bitmap.convertTo(bitmap, CV_8U);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        std::vector<Detection> result;
        const size_t candidate_count=std::min<size_t>(1000,contours.size());
        for (size_t contour_index=0;contour_index<candidate_count;++contour_index) {
            auto&contour=contours[contour_index];
            if (contour.size() < 3) continue;
            std::vector<cv::Point2f>base_polygon;
            if(is_seal){std::vector<cv::Point>approx;cv::approxPolyDP(contour,approx,.002*cv::arcLength(contour,true),true);if(approx.size()<4)continue;for(const auto&point:approx)base_polygon.emplace_back(static_cast<float>(point.x),static_cast<float>(point.y));}
            else{const auto rect=ReferenceMinimumAreaRect(contour);if(std::min(rect.size.width,rect.size.height)<3)continue;const auto raw=ReferenceRotatedRectPoints(rect);base_polygon.assign(raw.begin(),raw.end());}
            float min_x=ow-1, min_y=oh-1, max_x=0, max_y=0;
            for(const auto &point:base_polygon){
                min_x=std::min(min_x,point.x); min_y=std::min(min_y,point.y);
                max_x=std::max(max_x,point.x); max_y=std::max(max_y,point.y);
            }
            const int left=std::clamp(int(std::floor(min_x)),0,ow-1),
                      top=std::clamp(int(std::floor(min_y)),0,oh-1),
                      right=std::clamp(int(std::ceil(max_x)),0,ow-1),
                      bottom=std::clamp(int(std::ceil(max_y)),0,oh-1);
            cv::Rect bounds(left,top,right-left+1,bottom-top+1);
            cv::Mat mask = cv::Mat::zeros(bounds.size(),CV_8U);
            std::vector<cv::Point> local;
            for (auto p:base_polygon) local.emplace_back(int(p.x-bounds.x),int(p.y-bounds.y));
            cv::fillPoly(mask,std::vector<std::vector<cv::Point>>{local},1);
            float confidence = static_cast<float>(cv::mean(score(bounds),mask)[0]);
            if (confidence < box_threshold) continue;
            auto polygon=ExpandTextPolygon(base_polygon,unclip_ratio);
            if(polygon.size()<4) continue;
            const auto expanded_rect=ReferenceMinimumAreaRect(polygon);
            if(std::min(expanded_rect.size.width,expanded_rect.size.height)<5) continue;
            auto quad=MinimumAreaQuad(polygon);
            for(auto &point:quad){
                point.x=MapOcrDbCoordinate(point.x,ow,src_w);
                point.y=MapOcrDbCoordinate(point.y,oh,src_h);
            }
            if(!is_seal)quad=OrderOcrDetectorQuad(quad);
            for(auto &point:quad){
                point.x=std::clamp(point.x,0.f,float(src_w-1));
                point.y=std::clamp(point.y,0.f,float(src_h-1));
            }
            if(int(cv::norm(quad[0]-quad[1]))<=3||int(cv::norm(quad[0]-quad[3]))<=3) continue;
            if(!is_seal) polygon.assign(quad.begin(),quad.end());
            else for(auto &point:polygon){point.x=std::clamp(point.x*src_w/ow,0.0f,float(src_w-1));point.y=std::clamp(point.y*src_h/oh,0.0f,float(src_h-1));}
            result.push_back({std::move(polygon),quad,confidence});
        }
        std::stable_sort(result.begin(),result.end(),[](const Detection &a,const Detection &b){
            return a.quad[0].y!=b.quad[0].y?a.quad[0].y<b.quad[0].y:a.quad[0].x<b.quad[0].x;
        });
        for(size_t i=0;i+1<result.size();++i)
            for(int j=int(i);j>=0;--j){
                if(std::abs(result[j+1].quad[0].y-result[j].quad[0].y)<10 &&
                   result[j+1].quad[0].x<result[j].quad[0].x) std::swap(result[j],result[j+1]);
                else break;
            }
        if(merge_detection_boxes){std::vector<Detection>angled;std::vector<BBox>horizontal;for(auto&item:result){const auto&q=item.quad;const float height=((q[3].y-q[0].y)+(q[2].y-q[1].y))/2,diagonal=q[2].y-q[0].y;if(height<=0||diagonal<.8f*height||diagonal>1.2f*height)angled.push_back(std::move(item));else{horizontal.push_back(HorizontalTextQuadBBox(q));}}result.clear();for(const auto&box:MergeHorizontalTextBoxes(std::move(horizontal))){std::array<cv::Point2f,4>quad{{{box.x1,box.y1},{box.x2,box.y1},{box.x2,box.y2},{box.x1,box.y2}}};result.push_back({std::vector<cv::Point2f>(quad.begin(),quad.end()),quad,1.0f});}result.insert(result.end(),std::make_move_iterator(angled.begin()),std::make_move_iterator(angled.end()));}
        return result;
    }

    std::pair<std::string,float> Decode(const float*logits,int steps,int classes)const{
        std::string text;std::vector<float> scores;int previous=-1;
        for(int t=0;t<steps;++t){
            const float* row=logits+t*classes;int best=0;
            for(int c=1;c<classes;++c)if(row[c]>row[best])best=c;
            if(best!=0&&best!=previous&&best<(int)dictionary.size()){
                text+=dictionary[best];
                scores.push_back(ReferenceCtcRowConfidence(row,classes,row[best]));
            }
            previous=best;
        }
        // The reference CTC decoder gives an all-blank sequence confidence 1.
        // Table refinement uses this to clear spurious low-confidence glyphs.
        return {text,ReferenceMeanConfidence(scores)};
    }

    std::vector<std::pair<std::string,float>> RecognizeBatch(const std::vector<cv::Mat>&crops) {
        if(detection_phase_depth)
            throw std::logic_error("OCR detection phase must end before recognition");
        std::vector<std::pair<std::string,float>> results(crops.size());
        if(crops.empty())return results;
        auto exclusive=provider==SpacemiT::File2MDProvider::kSpacemiT?
            std::make_unique<OnnxSession>(recognizer_path.string(),provider,threads):nullptr;
        auto &session=exclusive?*exclusive:*recognizer;
        std::vector<cv::Mat> converted(crops.size());
        for(size_t i=0;i<crops.size();++i) {
            // A native-text fallback crop may be a view into the rendered
            // page. A shallow copy followed by cvtColor writes into that page
            // and changes subsequent image hashes and model inputs.
            if(rgb_to_bgr)cv::cvtColor(crops[i],converted[i],cv::COLOR_RGB2BGR);
            else converted[i]=crops[i];
        }
        auto env_int=[](const char *key,int fallback){const char *v=std::getenv(key);if(!v||!*v)return fallback;try{return std::stoi(v);}catch(...){return fallback;}};
        for(const auto &batch:PlanOcrRecognitionBatches(converted,
                env_int("MINERU_OCR_REC_MIN_WIDTH",48),
                env_int("MINERU_OCR_REC_BATCH_WIDTH_BUDGET",3000))) {
            auto data=OcrRecognitionTensor(converted,batch);
            std::array<int64_t,4> shape{int64_t(batch.indices.size()),3,48,batch.width};
            auto tensor=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),shape.size());
            const char *in[]={"input"}; const char *out[]={"output"};
            auto values=session.Run(in,&tensor,1,out,1);
            const auto dims=values[0].GetTensorTypeAndShapeInfo().GetShape();
            const int steps=int(dims[1]),classes=int(dims[2]);
            const float *logits=values[0].GetTensorData<float>();
            for(size_t item=0;item<batch.indices.size();++item)
                results[batch.indices[item]]=Decode(logits+item*steps*classes,steps,classes);
        }
        return results;
    }

};

OcrModel::OcrModel(const std::string& model_root,const std::string& language,
                   SpacemiT::File2MDProvider provider,int threads,bool merge_detection_boxes,int cpu_threads,float detector_box_threshold,bool rgb_to_bgr,double unclip_ratio,float recognition_score_threshold)
    :impl_(std::make_unique<Impl>(fs::path(model_root)/"OCR/paddleocr_onnx",language,provider,threads,merge_detection_boxes,cpu_threads,detector_box_threshold,rgb_to_bgr,unclip_ratio,recognition_score_threshold)){}
OcrModel::~OcrModel()=default;
OcrModel::DetectionPhase::DetectionPhase(OcrModel& model):model_(model) {
    ++model_.impl_->detection_phase_depth;
}
OcrModel::DetectionPhase::~DetectionPhase() {
    auto &impl=*model_.impl_;
    if(--impl.detection_phase_depth==0 && impl.provider==SpacemiT::File2MDProvider::kSpacemiT)
        impl.detector.reset();
}
OcrModel::DetectionPhase OcrModel::BeginDetectionPhase() {return DetectionPhase(*this);}

std::vector<std::array<cv::Point2f,4>> OcrModel::DetectQuads(const cv::Mat &rgb) {
    std::vector<std::array<cv::Point2f,4>> quads;
    for(const auto &detection:impl_->Detect(rgb))quads.push_back(detection.quad);
    return quads;
}

std::vector<TextLine> OcrModel::Detect(const cv::Mat &rgb) {
    std::vector<TextLine> lines;
    for(const auto &detection:impl_->Detect(rgb)){
        const auto &q=detection.quad;
        if(q[2].x-q[0].x<3) continue;
        lines.push_back({"",1.0f,TextQuadBBox(q)});
    }
    return lines;
}
std::vector<std::pair<std::string,float>> OcrModel::Recognize(const std::vector<cv::Mat> &crops) {
    return impl_->RecognizeBatch(crops);
}

std::vector<TextLine> OcrModel::Predict(const cv::Mat& rgb){
    auto results=PredictBatch({rgb});return results.empty()?std::vector<TextLine>{}:std::move(results.front());
}

std::vector<std::vector<TextLine>>OcrModel::PredictBatch(const std::vector<cv::Mat>&images){return PredictBatch(images,images);}

std::vector<std::vector<TextLine>> OcrModel::PredictBatch(
    const std::vector<cv::Mat>& detection_images,
    const std::vector<cv::Mat>& recognition_images) {
    if(detection_images.size()!=recognition_images.size())
        throw std::invalid_argument("OCR detection and recognition image counts differ");
    std::vector<std::vector<Detection>> detections(detection_images.size());
    struct CropRef {size_t image=0,detection=0;};
    std::vector<CropRef> refs;
    std::vector<cv::Mat> crops;
    {
        auto detection_phase=BeginDetectionPhase();
        for(size_t image_index=0;image_index<detection_images.size();++image_index) {
            detections[image_index]=impl_->Detect(detection_images[image_index]);
            for(size_t detection_index=0;detection_index<detections[image_index].size();++detection_index) {
                const auto& detection=detections[image_index][detection_index];
                cv::Mat crop=impl_->is_seal?
                    RectifyTextPolygon(recognition_images[image_index],detection.polygon):
                    CropTextQuad(recognition_images[image_index],detection.quad);
                if(crop.empty())continue;
                refs.push_back({image_index,detection_index});
                crops.push_back(std::move(crop));
            }
        }
    }
    const auto recognized=impl_->RecognizeBatch(crops);
    std::vector<std::vector<TextLine>> results(detection_images.size());
    for(size_t index=0;index<refs.size();++index) {
        const auto& recognition=recognized[index];
        if(recognition.second<impl_->drop_score)continue;
        const auto& detection=detections[refs[index].image][refs[index].detection];
        float x1=detection.polygon[0].x,y1=detection.polygon[0].y,x2=x1,y2=y1;
        for(const auto& point:detection.polygon) {
            x1=std::min(x1,point.x);y1=std::min(y1,point.y);
            x2=std::max(x2,point.x);y2=std::max(y2,point.y);
        }
        results[refs[index].image].push_back({recognition.first,recognition.second,{x1,y1,x2,y2}});
    }
    return results;
}
}
