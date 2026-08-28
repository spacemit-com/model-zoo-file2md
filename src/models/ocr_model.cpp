#include "models/ocr_model.hpp"
#include "models/ocr_geometry.hpp"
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
    if (language == "seal") return "ch_PP-OCRv6_medium_rec_infer.onnx";
    if (language == "en") return "en_PP-OCRv5_rec_infer.onnx";
    if (language == "korean") return "korean_PP-OCRv5_rec_infer.onnx";
    if (language == "arabic") return "arabic_PP-OCRv5_rec_infer.onnx";
    if (language == "latin") return "latin_PP-OCRv5_rec_infer.onnx";
    if (language == "cyrillic") return "cyrillic_PP-OCRv5_rec_infer.onnx";
    return "ch_PP-OCRv6_small_rec_infer.onnx";
}

std::string DictFor(const std::string& language) {
    if (language == "en") return "ppocrv5_en_dict.txt";
    if (language == "korean") return "ppocrv5_korean_dict.txt";
    if (language == "arabic") return "ppocrv5_arabic_dict.txt";
    if (language == "latin") return "ppocrv5_latin_dict.txt";
    if (language == "cyrillic") return "ppocrv5_cyrillic_dict.txt";
    return "ppocrv6_dict.txt";
}
}

struct OcrModel::Impl {
    OnnxSession detector;
    OnnxSession recognizer;
    std::vector<std::string> dictionary{"blank"};
    float det_threshold = .3f;
    float box_threshold = .5f;
    float unclip_ratio = 1.5f;
    float drop_score = .5f;
    bool is_seal = false;
    bool merge_detection_boxes = true;
    bool rgb_to_bgr = false;

    Impl(const fs::path& root, const std::string& language,
         SpacemiT::File2MDProvider provider, int threads,bool merge_boxes,int cpu_threads,float detector_box_threshold,bool convert_rgb_to_bgr)
        : detector((root / "ch_PP-OCRv6_small_det_infer.onnx").string(), provider==SpacemiT::File2MDProvider::kSpacemiT?SpacemiT::File2MDProvider::kCpu:provider, cpu_threads>0?cpu_threads:threads),
          recognizer((root / RecModelFor(language)).string(), provider, threads) {
        merge_detection_boxes=merge_boxes;box_threshold=detector_box_threshold;rgb_to_bgr=convert_rgb_to_bgr;if(language=="seal"){is_seal=true;merge_detection_boxes=false;det_threshold=.2f;box_threshold=.6f;unclip_ratio=.5f;drop_score=0.0f;}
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
        cv::Mat converted, resized, f32;
        if(rgb_to_bgr)cv::cvtColor(rgb,converted,cv::COLOR_RGB2BGR);else converted=rgb;
        cv::resize(converted, resized, {w,h});
        resized.convertTo(f32, CV_32FC3, 1.0/255.0);
        std::vector<cv::Mat> ch(3); cv::split(f32, ch);
        const float mean[] = {.485f,.456f,.406f};
        const float stdev[] = {.229f,.224f,.225f};
        std::vector<float> data(3*h*w);
        for (int c=0;c<3;++c) {
            ch[c] = (ch[c] - mean[c]) / stdev[c];
            std::copy(ch[c].begin<float>(), ch[c].end<float>(), data.begin()+c*h*w);
        }
        std::array<int64_t,4> shape{1,3,h,w};
        auto tensor = Ort::Value::CreateTensor<float>(CpuMemoryInfo(), data.data(), data.size(),
                                                       shape.data(), shape.size());
        const char* in[] = {"input"}; const char* out[] = {"output"};
        auto values = detector.Get().Run(Ort::RunOptions{nullptr}, in, &tensor, 1, out, 1);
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
            else{const auto rect=cv::minAreaRect(contour);if(std::min(rect.size.width,rect.size.height)<3)continue;cv::Point2f raw[4];rect.points(raw);base_polygon.assign(raw,raw+4);}
            std::vector<cv::Point> score_polygon;for(const auto&point:base_polygon)score_polygon.emplace_back(cvRound(point.x),cvRound(point.y));
            cv::Rect bounds = cv::boundingRect(score_polygon) & cv::Rect(0,0,ow,oh);
            if (bounds.empty()) continue;
            cv::Mat mask = cv::Mat::zeros(bounds.size(),CV_8U);
            std::vector<cv::Point> local;
            for (auto p:score_polygon) local.emplace_back(p.x-bounds.x,p.y-bounds.y);
            cv::fillPoly(mask,std::vector<std::vector<cv::Point>>{local},1);
            float confidence = static_cast<float>(cv::mean(score(bounds),mask)[0]);
            if (confidence < box_threshold) continue;
            auto polygon=ExpandTextPolygon(base_polygon,unclip_ratio);if(polygon.size()<4)continue;const auto expanded_rect=cv::minAreaRect(polygon);if(std::min(expanded_rect.size.width,expanded_rect.size.height)<5)continue;for(auto&point:polygon){point.x=std::clamp(point.x*src_w/ow,0.0f,float(src_w-1));point.y=std::clamp(point.y*src_h/oh,0.0f,float(src_h-1));}auto quad=MinimumAreaQuad(polygon);if(cv::norm(quad[0]-quad[1])<=3||cv::norm(quad[0]-quad[3])<=3)continue;if(!is_seal)polygon.assign(quad.begin(),quad.end());result.push_back({std::move(polygon),quad,confidence});
        }
        std::sort(result.begin(),result.end(),[](const Detection&a,const Detection&b){
            const auto min_y=[](const Detection&item){float value=1e30f;for(const auto&point:item.polygon)value=std::min(value,point.y);return value;};
            const auto min_x=[](const Detection&item){float value=1e30f;for(const auto&point:item.polygon)value=std::min(value,point.x);return value;};float ay=min_y(a),by=min_y(b);
            if (std::abs(ay-by)>10) return ay<by;
            return min_x(a)<min_x(b);
        });
        if(merge_detection_boxes){std::vector<Detection>angled;std::vector<BBox>horizontal;for(auto&item:result){const auto&q=item.quad;const float height=((q[3].y-q[0].y)+(q[2].y-q[1].y))/2,diagonal=q[2].y-q[0].y;if(height<=0||diagonal<.8f*height||diagonal>1.2f*height)angled.push_back(std::move(item));else{float x1=q[0].x,y1=q[0].y,x2=x1,y2=y1;for(const auto&point:q){x1=std::min(x1,point.x);y1=std::min(y1,point.y);x2=std::max(x2,point.x);y2=std::max(y2,point.y);}horizontal.push_back({x1,y1,x2,y2});}}result.clear();for(const auto&box:MergeHorizontalTextBoxes(std::move(horizontal))){std::array<cv::Point2f,4>quad{{{box.x1,box.y1},{box.x2,box.y1},{box.x2,box.y2},{box.x1,box.y2}}};result.push_back({std::vector<cv::Point2f>(quad.begin(),quad.end()),quad,1.0f});}result.insert(result.end(),std::make_move_iterator(angled.begin()),std::make_move_iterator(angled.end()));}
        return result;
    }

    std::pair<std::string,float> Decode(const float*logits,int steps,int classes)const{
        std::string text;float score_sum=0;int score_count=0;int previous=-1;
        for(int t=0;t<steps;++t){
            const float* row=logits+t*classes;int best=0;
            for(int c=1;c<classes;++c)if(row[c]>row[best])best=c;
            if(best!=0&&best!=previous&&best<(int)dictionary.size()){
                text+=dictionary[best];
                float maxv=row[best],sum=0;
                for(int c=0;c<classes;++c)sum+=std::exp(row[c]-maxv);
                score_sum+=1.0f/sum;++score_count;
            }
            previous=best;
        }
        return {text,score_count?score_sum/score_count:0};
    }

    std::vector<std::pair<std::string,float>> RecognizeBatch(const std::vector<cv::Mat>&crops){std::vector<std::pair<std::string,float>>results(crops.size());if(crops.empty())return results;std::vector<size_t>indices(crops.size());std::iota(indices.begin(),indices.end(),0);std::stable_sort(indices.begin(),indices.end(),[&](size_t a,size_t b){return crops[a].cols/static_cast<float>(std::max(1,crops[a].rows))<crops[b].cols/static_cast<float>(std::max(1,crops[b].rows));});constexpr int rec_h=48,batch_limit=16;for(size_t begin=0;begin<indices.size();begin+=batch_limit){const size_t end=std::min(indices.size(),begin+batch_limit),batch=end-begin;int input_w=320;for(size_t pos=begin;pos<end;++pos){const auto&crop=crops[indices[pos]];input_w=std::max(input_w,std::clamp(static_cast<int>(std::ceil(rec_h*crop.cols/static_cast<float>(std::max(1,crop.rows)))),16,1280));}std::vector<float>data(batch*3*rec_h*input_w,0);for(size_t item=0;item<batch;++item){const auto&crop=crops[indices[begin+item]];const int resized_w=std::clamp(static_cast<int>(std::ceil(rec_h*crop.cols/static_cast<float>(std::max(1,crop.rows)))),16,input_w);cv::Mat converted,resized,f32;if(rgb_to_bgr)cv::cvtColor(crop,converted,cv::COLOR_RGB2BGR);else converted=crop;cv::resize(converted,resized,{resized_w,rec_h});resized.convertTo(f32,CV_32FC3,1.0/127.5,-1.0);std::vector<cv::Mat>channels(3);cv::split(f32,channels);for(int channel=0;channel<3;++channel)for(int y=0;y<rec_h;++y)std::copy(channels[channel].ptr<float>(y),channels[channel].ptr<float>(y)+resized_w,data.begin()+(item*3+channel)*rec_h*input_w+y*input_w);}std::array<int64_t,4>shape{static_cast<int64_t>(batch),3,rec_h,input_w};auto tensor=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),shape.size());const char*in[]={"input"};const char*out[]={"output"};auto values=recognizer.Get().Run(Ort::RunOptions{nullptr},in,&tensor,1,out,1);const auto output_shape=values[0].GetTensorTypeAndShapeInfo().GetShape();const int steps=static_cast<int>(output_shape[1]),classes=static_cast<int>(output_shape[2]);const float*logits=values[0].GetTensorData<float>();for(size_t item=0;item<batch;++item)results[indices[begin+item]]=Decode(logits+item*steps*classes,steps,classes);}return results;}
};

OcrModel::OcrModel(const std::string& model_root,const std::string& language,
                   SpacemiT::File2MDProvider provider,int threads,bool merge_detection_boxes,int cpu_threads,float detector_box_threshold,bool rgb_to_bgr)
    :impl_(std::make_unique<Impl>(fs::path(model_root)/"OCR/paddleocr_onnx",language,provider,threads,merge_detection_boxes,cpu_threads,detector_box_threshold,rgb_to_bgr)){}
OcrModel::~OcrModel()=default;

std::vector<TextLine> OcrModel::Predict(const cv::Mat& rgb){
    auto results=PredictBatch({rgb});return results.empty()?std::vector<TextLine>{}:std::move(results.front());
}

std::vector<std::vector<TextLine>>OcrModel::PredictBatch(const std::vector<cv::Mat>&images){return PredictBatch(images,images);}

std::vector<std::vector<TextLine>>OcrModel::PredictBatch(const std::vector<cv::Mat>&detection_images,const std::vector<cv::Mat>&recognition_images){if(detection_images.size()!=recognition_images.size())throw std::invalid_argument("OCR detection and recognition image counts differ");std::vector<std::vector<Detection>>detections(detection_images.size());struct CropRef{size_t image=0,detection=0;};std::vector<CropRef>refs;std::vector<cv::Mat>crops;for(size_t image_index=0;image_index<detection_images.size();++image_index){detections[image_index]=impl_->Detect(detection_images[image_index]);for(size_t detection_index=0;detection_index<detections[image_index].size();++detection_index){const auto&detection=detections[image_index][detection_index];cv::Mat crop=impl_->is_seal?RectifyTextPolygon(recognition_images[image_index],detection.polygon):CropTextQuad(recognition_images[image_index],detection.quad);if(crop.empty())continue;refs.push_back({image_index,detection_index});crops.push_back(std::move(crop));}}const auto recognized=impl_->RecognizeBatch(crops);std::vector<std::vector<TextLine>>results(detection_images.size());for(size_t index=0;index<refs.size();++index){const auto&recognition=recognized[index];if(recognition.first.empty()||recognition.second<impl_->drop_score)continue;const auto&detection=detections[refs[index].image][refs[index].detection];float x1=detection.polygon[0].x,y1=detection.polygon[0].y,x2=x1,y2=y1;for(const auto&point:detection.polygon){x1=std::min(x1,point.x);y1=std::min(y1,point.y);x2=std::max(x2,point.x);y2=std::max(y2,point.y);}results[refs[index].image].push_back({recognition.first,recognition.second,{x1,y1,x2,y2}});}return results;}
}
