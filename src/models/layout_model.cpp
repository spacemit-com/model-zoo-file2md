#include "models/layout_model.hpp"
#include "runtime/onnx_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace file2md {
namespace fs = std::filesystem;

static const std::array<const char*, 25> kLabels = {
    "abstract", "algorithm", "aside_text", "chart", "content",
    "display_formula", "doc_title", "figure_title", "footer", "footer_image",
    "footnote", "formula_number", "header", "header_image", "image",
    "inline_formula", "number", "paragraph_title", "reference", "reference_content",
    "seal", "table", "text", "vertical_text", "vision_footnote"
};

namespace {
float IntersectionArea(const BBox&a,const BBox&b){
    return std::max(0.0f,std::min(a.x2,b.x2)-std::max(a.x1,b.x1))*
           std::max(0.0f,std::min(a.y2,b.y2)-std::max(a.y1,b.y1));
}
float Iou(const BBox&a,const BBox&b){const float intersection=IntersectionArea(a,b),sum=a.Area()+b.Area()-intersection;return sum>0?intersection/sum:0;}
float OverlapRatio(const BBox&a,const BBox&b){const float area=std::min(a.Area(),b.Area());return area>0?IntersectionArea(a,b)/area:0;}
float CoverRatio(const BBox&a,const BBox&b){return a.Area()>0?IntersectionArea(a,b)/a.Area():0;}
bool IsFormula(const LayoutRegion&r){return r.label=="display_formula"||r.label=="inline_formula";}
bool IsPageRegion(const LayoutRegion&r){return r.label=="header"||r.label=="header_image"||r.label=="footer"||r.label=="footer_image"||r.label=="footnote"||r.label=="number"||r.label=="aside_text";}
void SetLabel(LayoutRegion&r,const std::string&label){r.label=label;for(size_t i=0;i<kLabels.size();++i)if(label==kLabels[i]){r.class_id=static_cast<int>(i);break;}}

std::vector<LayoutRegion> PostProcessLayout(std::vector<LayoutRegion>regions,int width,int height){
    if(regions.empty())return regions;

    // Highest-confidence box wins for near-identical detections, while the
    // retained boxes keep the reading order produced by reading_order.onnx.
    std::vector<size_t>by_score(regions.size());std::iota(by_score.begin(),by_score.end(),0);
    std::stable_sort(by_score.begin(),by_score.end(),[&](size_t a,size_t b){return regions[a].score>regions[b].score;});
    std::vector<bool>drop(regions.size());
    for(size_t p=0;p<by_score.size();++p){const size_t i=by_score[p];if(drop[i])continue;for(size_t q=p+1;q<by_score.size();++q){const size_t j=by_score[q];if(!drop[j]&&Iou(regions[i].bbox,regions[j].bbox)>.9f)drop[j]=true;}}
    std::vector<LayoutRegion>dedup;for(size_t i=0;i<regions.size();++i)if(!drop[i])dedup.push_back(std::move(regions[i]));regions=std::move(dedup);

    bool changed=true;
    while(changed){changed=false;for(size_t i=0;i<regions.size()&&!changed;++i){if(!IsFormula(regions[i]))continue;for(size_t j=i+1;j<regions.size();++j){if(!IsFormula(regions[j])||OverlapRatio(regions[i].bbox,regions[j].bbox)<.7f)continue;size_t keep=i,discard=j;if(regions[j].bbox.Area()>regions[i].bbox.Area()||(regions[j].bbox.Area()==regions[i].bbox.Area()&&regions[j].score>regions[i].score)){keep=j;discard=i;}auto&target=regions[keep];const auto&other=regions[discard];target.bbox={std::min(target.bbox.x1,other.bbox.x1),std::min(target.bbox.y1,other.bbox.y1),std::max(target.bbox.x2,other.bbox.x2),std::max(target.bbox.y2,other.bbox.y2)};target.score=std::max(target.score,other.score);regions.erase(regions.begin()+discard);changed=true;break;}}}

    for(auto&region:regions){
        if(!IsFormula(region))continue;
        bool nested=false;for(const auto&parent:regions){if(&parent==&region||IsFormula(parent)||parent.label=="formula_number"||parent.label=="reference")continue;if(CoverRatio(region.bbox,parent.bbox)>=.7f){nested=true;break;}}
        SetLabel(region,nested?"inline_formula":"display_formula");
    }

    const float middle=height*.5f;
    for(auto&region:regions){const float center=(region.bbox.y1+region.bbox.y2)/2;if(center<middle){if(region.label=="footer")SetLabel(region,"header");else if(region.label=="footer_image")SetLabel(region,"header_image");}else{if(region.label=="header")SetLabel(region,"footer");else if(region.label=="header_image")SetLabel(region,"footer_image");}}
    auto header=std::max_element(regions.begin(),regions.end(),[](const auto&a,const auto&b){const bool ah=a.label=="header"||a.label=="header_image",bh=b.label=="header"||b.label=="header_image";if(ah!=bh)return !ah;return a.bbox.y2<b.bbox.y2;});
    if(header!=regions.end()&&(header->label=="header"||header->label=="header_image")){const float boundary=header->bbox.y2;for(auto&region:regions)if(&region!=&*header&&!IsPageRegion(region)&&region.bbox.y2<=boundary)SetLabel(region,"header");}
    auto footer=std::min_element(regions.begin(),regions.end(),[](const auto&a,const auto&b){const bool af=a.label=="footer"||a.label=="footer_image",bf=b.label=="footer"||b.label=="footer_image";if(af!=bf)return af;return a.bbox.y1<b.bbox.y1;});
    if(footer!=regions.end()&&(footer->label=="footer"||footer->label=="footer_image")){const float boundary=footer->bbox.y1;const float fw=footer->bbox.Width();for(auto&region:regions){const float xo=std::max(0.0f,std::min(region.bbox.x2,footer->bbox.x2)-std::max(region.bbox.x1,footer->bbox.x1));const float ratio=std::min(region.bbox.Width(),fw)>0?xo/std::min(region.bbox.Width(),fw):0;if(&region!=&*footer&&!IsPageRegion(region)&&region.bbox.y1>=boundary&&(fw/std::max(1,width)>=.7f||ratio>=.3f))SetLabel(region,"footer");}}

    regions.erase(std::remove_if(regions.begin(),regions.end(),[](const auto&r){return r.label=="reference"||r.bbox.Width()<6||r.bbox.Height()<6;}),regions.end());
    drop.assign(regions.size(),false);
    for(size_t i=0;i<regions.size();++i)for(size_t j=i+1;j<regions.size();++j){if(drop[i]||drop[j]||OverlapRatio(regions[i].bbox,regions[j].bbox)<=.7f)continue;const bool object_i=regions[i].label=="image"||regions[i].label=="table"||regions[i].label=="seal"||regions[i].label=="chart",object_j=regions[j].label=="image"||regions[j].label=="table"||regions[j].label=="seal"||regions[j].label=="chart";if((object_i||object_j)&&regions[i].label!=regions[j].label)continue;if(regions[i].label=="inline_formula"&&!IsFormula(regions[j]))continue;if(regions[j].label=="inline_formula"&&!IsFormula(regions[i]))continue;if(IsFormula(regions[i])){drop[i]=true;continue;}if(IsFormula(regions[j])){drop[j]=true;continue;}if(regions[i].bbox.Area()>=regions[j].bbox.Area())drop[j]=true;else drop[i]=true;}
    std::vector<LayoutRegion>result;for(size_t i=0;i<regions.size();++i)if(!drop[i]){regions[i].order=static_cast<int>(result.size());result.push_back(std::move(regions[i]));}
    return result;
}
}

struct LayoutModel::Impl {
    OnnxSession detector;
    std::unique_ptr<OnnxSession> reading_order;
    float confidence = 0.45f;
    std::vector<int64_t> class_order;
    std::vector<float> class_thresholds;
    Impl(const std::string& path,const std::string& ro_path,SpacemiT::File2MDProvider p,int t,int cpu_threads)
        : detector(path, p, t) {
        class_order.resize(kLabels.size());
        std::iota(class_order.begin(), class_order.end(), 0);
        class_thresholds.assign(kLabels.size(), confidence);

        std::ifstream config(fs::path(path).parent_path() / "config.json");
        if (config) {
            try {
                const auto value = nlohmann::json::parse(config);
                if (value.contains("class_order")) {
                    const auto loaded = value.at("class_order").get<std::vector<int64_t>>();
                    if (loaded.size() == class_order.size()) class_order = loaded;
                }
                if (value.contains("class_thresholds")) {
                    const auto loaded = value.at("class_thresholds").get<std::vector<float>>();
                    if (loaded.size() == class_thresholds.size()) class_thresholds = loaded;
                }
            } catch (const nlohmann::json::exception&) {
                // A malformed optional config must not disable layout inference.
            }
        }

        // reading_order is optional. ResolveOnnxPath also discovers the
        // quantized *.dynq.onnx variant, but throws when neither file exists.
        // Keep the documented geometric fallback instead of failing engine
        // initialization in that case.
        try {
            const auto resolved = ResolveOnnxPath(ro_path);
            reading_order = std::make_unique<OnnxSession>(
                resolved, SpacemiT::File2MDProvider::kCpu, cpu_threads);
        } catch (const std::runtime_error&) {
            reading_order.reset();
        }
    }
};

LayoutModel::LayoutModel(
    const std::string& model_root,
    SpacemiT::File2MDProvider provider,
    int threads,
    int cpu_threads)
    : impl_(std::make_unique<Impl>(
        (fs::path(model_root) / "Layout/layout_onnx/detector.onnx").string(),
        (fs::path(model_root) / "Layout/layout_onnx/reading_order.onnx").string(),
        provider, threads, cpu_threads)) {}
LayoutModel::~LayoutModel() = default;

std::vector<LayoutRegion> LayoutModel::Predict(const cv::Mat& rgb) {
    cv::Mat resized;
    cv::resize(rgb, resized, {800, 800}, 0, 0, cv::INTER_CUBIC);
    cv::Mat f32;
    resized.convertTo(f32, CV_32FC3, 1.0 / 255.0);
    std::vector<cv::Mat> channels(3);
    cv::split(f32, channels);
    std::vector<float> input(3 * 800 * 800);
    for (int c = 0; c < 3; ++c) {
        std::copy(channels[c].begin<float>(), channels[c].end<float>(),
                  input.begin() + c * 800 * 800);
    }
    std::array<int64_t,4> shape{1,3,800,800};
    auto tensor = Ort::Value::CreateTensor<float>(
        CpuMemoryInfo(), input.data(), input.size(), shape.data(), shape.size());
    const char* in[] = {"pixel_values"};
    const char* out[] = {"logits", "reference_points"};
    auto values = impl_->detector.Get().Run(
        Ort::RunOptions{nullptr}, in, &tensor, 1, out, 2);
    auto logits_shape = values[0].GetTensorTypeAndShapeInfo().GetShape();
    const int queries = static_cast<int>(logits_shape[1]);
    const int classes = static_cast<int>(logits_shape[2]);
    const float* logits = values[0].GetTensorData<float>();
    const float* refs = values[1].GetTensorData<float>();

    struct Candidate { int q, cls; float score; BBox box; };
    std::vector<Candidate> candidates;
    candidates.reserve(queries);
    for (int q = 0; q < queries; ++q) {
        int best_cls = 0;
        float best = logits[q * classes];
        for (int c = 1; c < classes; ++c) {
            if (logits[q * classes + c] > best) {
                best = logits[q * classes + c]; best_cls = c;
            }
        }
        float score = 1.0f / (1.0f + std::exp(-best));
        if (score < impl_->confidence) continue;
        const float cx = refs[q*4], cy = refs[q*4+1];
        const float w = refs[q*4+2], h = refs[q*4+3];
        BBox box{
            (cx - w/2) * rgb.cols, (cy - h/2) * rgb.rows,
            (cx + w/2) * rgb.cols, (cy + h/2) * rgb.rows};
        candidates.push_back({q, best_cls, score, box});
    }

    if(impl_->reading_order&&!candidates.empty()){
        std::vector<int>indices(queries);std::iota(indices.begin(),indices.end(),0);
        std::vector<int64_t>classes_by_query(queries);std::vector<uint8_t>valid(queries);
        for(int q=0;q<queries;++q){int best_cls=0;float best=logits[q*classes];for(int c=1;c<classes;++c)if(logits[q*classes+c]>best){best=logits[q*classes+c];best_cls=c;}classes_by_query[q]=best_cls;const float threshold=best_cls<(int)impl_->class_thresholds.size()?impl_->class_thresholds[best_cls]:impl_->confidence;valid[q]=(1.0f/(1.0f+std::exp(-best)))>=threshold;}
        std::stable_sort(indices.begin(),indices.end(),[&](int a,int b){return valid[a]>valid[b];});
        std::vector<float>boxes(queries*4);std::vector<int64_t>labels(queries);
        auto mask=std::make_unique<bool[]>(queries);
        std::vector<int>original_to_sorted(queries,-1);
        for(int pos=0;pos<queries;++pos){int q=indices[pos];original_to_sorted[q]=pos;mask[pos]=valid[q]!=0;const int cls=classes_by_query[q];const int64_t mapped=cls<(int)impl_->class_order.size()?impl_->class_order[cls]:0;labels[pos]=valid[q]?mapped:0;float cx=refs[q*4],cy=refs[q*4+1],w=refs[q*4+2],h=refs[q*4+3];boxes[pos*4]=valid[q]?std::clamp((cx-w/2)*1000,0.0f,1000.0f):0;boxes[pos*4+1]=valid[q]?std::clamp((cy-h/2)*1000,0.0f,1000.0f):0;boxes[pos*4+2]=valid[q]?std::clamp((cx+w/2)*1000,0.0f,1000.0f):0;boxes[pos*4+3]=valid[q]?std::clamp((cy+h/2)*1000,0.0f,1000.0f):0;}
        std::array<int64_t,3>box_shape{1,queries,4};std::array<int64_t,2>seq_shape{1,queries};
        auto box_tensor=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),boxes.data(),boxes.size(),box_shape.data(),3);
        auto label_tensor=Ort::Value::CreateTensor<int64_t>(CpuMemoryInfo(),labels.data(),labels.size(),seq_shape.data(),2);
        auto mask_tensor=Ort::Value::CreateTensor<bool>(CpuMemoryInfo(),mask.get(),queries,seq_shape.data(),2);
        std::array<Ort::Value,3>inputs{std::move(box_tensor),std::move(label_tensor),std::move(mask_tensor)};const char*in_names[]={"boxes","labels","mask"};const char*out_names[]={"order_logits"};
        auto order=impl_->reading_order->Get().Run(Ort::RunOptions{nullptr},in_names,inputs.data(),3,out_names,1);const float*score=order[0].GetTensorData<float>();
        // Match PPDocLayoutV2's _get_order_seqs. NumPy sum(axis=1)
        // reduces the row dimension, so each vote is a matrix column sum.
        std::vector<float>votes(queries);for(int j=0;j<queries;++j){for(int i=0;i<j;++i)votes[j]+=1.0f/(1.0f+std::exp(-std::clamp(score[i*queries+j],-50.0f,50.0f)));for(int i=j+1;i<queries;++i)votes[j]+=1.0f-1.0f/(1.0f+std::exp(-std::clamp(score[j*queries+i],-50.0f,50.0f)));}
        std::vector<int>pointer(queries);std::iota(pointer.begin(),pointer.end(),0);std::sort(pointer.begin(),pointer.end(),[&](int a,int b){return votes[a]<votes[b];});std::vector<int>rank(queries);for(int i=0;i<queries;++i)rank[pointer[i]]=i;
        std::stable_sort(candidates.begin(),candidates.end(),[&](const auto&a,const auto&b){return rank[original_to_sorted[a.q]]<rank[original_to_sorted[b.q]];});
    } else {

    // Geometric reading order: group overlapping horizontal spans into columns,
    // then read top-to-bottom within columns from left to right.
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        const float ax = (a.box.x1 + a.box.x2) / 2;
        const float bx = (b.box.x1 + b.box.x2) / 2;
        if (std::abs(ax - bx) > std::max(a.box.Width(), b.box.Width()) * .35f) return ax < bx;
        return a.box.y1 < b.box.y1;
    });
    }

    std::vector<LayoutRegion> result;
    int order = 0;
    for (const auto& item : candidates) {
        LayoutRegion r;
        r.class_id = item.cls;
        r.label = item.cls >= 0 && item.cls < static_cast<int>(kLabels.size())
            ? kLabels[item.cls] : "unknown";
        r.score = item.score;
        r.bbox = item.box;
        r.order = order++;
        result.push_back(std::move(r));
    }
    return PostProcessLayout(std::move(result),rgb.cols,rgb.rows);
}
}
