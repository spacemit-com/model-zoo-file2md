// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "models/layout_model.hpp"
#include "models/image_preprocess.hpp"
#include "models/reference_argsort.hpp"
#include "models/layout_postprocess.hpp"
#include "runtime/onnx_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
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
int LayoutEpThreads(int fallback) {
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

} // namespace

std::vector<LayoutRegion> PostProcessLayout(std::vector<LayoutRegion>regions,int width,int height){
    if(regions.empty())return regions;

    // The Python adapter filters PaddleX boxes before formula/header repairs.
    // Inline equations survive this pass even when they are small or nested.
    regions.erase(std::remove_if(regions.begin(),regions.end(),[](const auto &r){return r.label=="reference";}),regions.end());
    std::vector<bool>filtered(regions.size());
    auto visual=[](const std::string &s){return s=="image"||s=="table"||s=="seal"||s=="chart";};
    for(size_t i=0;i<regions.size();++i) {
        if(filtered[i])continue;
        if(regions[i].label!="inline_formula" && (regions[i].bbox.Width()<6 || regions[i].bbox.Height()<6)){filtered[i]=true;continue;}
        for(size_t j=i+1;j<regions.size();++j) {
            if(filtered[i]||filtered[j]||regions[i].label=="inline_formula"||regions[j].label=="inline_formula")continue;
            if(OverlapRatio(regions[i].bbox,regions[j].bbox)<=.7f)continue;
            const auto &a=regions[i].label,&b=regions[j].label;
            if(a!=b && (visual(a)||visual(b)) && ((a!="table"&&b!="table") || (visual(a)&&visual(b))))continue;
            if(regions[i].bbox.Area()>=regions[j].bbox.Area())filtered[j]=true;else filtered[i]=true;
        }
    }
    std::vector<LayoutRegion>paddlex;
    for(size_t i=0;i<regions.size();++i)if(!filtered[i])paddlex.push_back(std::move(regions[i]));
    regions=std::move(paddlex);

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

    if(regions.size()<=1){for(size_t i=0;i<regions.size();++i)regions[i].order=int(i);return regions;}
    const float middle=height*.5f;
    for(auto&region:regions){const float center=(region.bbox.y1+region.bbox.y2)/2;if(center<middle){if(region.label=="footer")SetLabel(region,"header");else if(region.label=="footer_image")SetLabel(region,"header_image");}else{if(region.label=="header")SetLabel(region,"footer");else if(region.label=="header_image")SetLabel(region,"footer_image");}}
    const size_t none=regions.size();size_t header=none,footer=none;
    std::vector<bool>boundary_anchor(regions.size());
    for(size_t i=0;i<regions.size();++i) {
        const auto &r=regions[i];const bool h=r.label=="header"||r.label=="header_image",f=r.label=="footer"||r.label=="footer_image";
        boundary_anchor[i]=h||f;
        if(h && (header==none || r.bbox.y2>=regions[header].bbox.y2))header=i;
        if(f && (footer==none || r.bbox.y1<regions[footer].bbox.y1))footer=i;
    }
    auto exempt=[](const std::string &s){return s=="aside_text"||s=="footnote"||s=="number";};
    if(header!=none)for(auto &r:regions)
        if(!exempt(r.label) && r.label!="header" && r.label!="header_image" && r.bbox.y2<=regions[header].bbox.y2)SetLabel(r,"header");
    std::vector<BBox>footnotes;
    for(const auto &r:regions)if(r.label=="footnote")footnotes.push_back(r.bbox);
    for(auto &r:regions)if(!IsPageRegion(r))for(const auto &anchor:footnotes) {
        const float overlap=std::max(0.f,std::min(r.bbox.x2,anchor.x2)-std::max(r.bbox.x1,anchor.x1));
        if(r.bbox.y1>=anchor.y1 && r.bbox.Width()>0 && overlap/r.bbox.Width()>=.7f){SetLabel(r,"footnote");break;}
    }
    if(footer!=none) {
        const auto anchor=regions[footer].bbox;
        for(auto &r:regions) {
            const float overlap=std::max(0.f,std::min(r.bbox.x2,anchor.x2)-std::max(r.bbox.x1,anchor.x1));
            const float smaller=std::min(r.bbox.Width(),anchor.Width());
            if(!exempt(r.label) && r.label!="footer" && r.label!="footer_image" && r.bbox.y1>=anchor.y1 &&
                (anchor.Width()/std::max(1,width)>=.7f || (smaller>0 && overlap/smaller>=.3f)))SetLabel(r,"footer");
        }
    }
    size_t top_number=none,bottom_number=none;
    for(size_t i=0;i<regions.size();++i)if(regions[i].label=="number") {
        const auto &b=regions[i].bbox;const float center=(b.y1+b.y2)/2;
        if(center<=height*.3f && (top_number==none || b.y2>=regions[top_number].bbox.y2))top_number=i;
        else if(center>=height*.7f && (bottom_number==none || b.y1<regions[bottom_number].bbox.y1))bottom_number=i;
    }
    if(top_number!=none)for(size_t i=0;i<regions.size();++i)
        if(!boundary_anchor[i] && !exempt(regions[i].label) && regions[i].bbox.y2<=regions[top_number].bbox.y1)SetLabel(regions[i],"header");
    if(bottom_number!=none)for(size_t i=0;i<regions.size();++i)
        if(!boundary_anchor[i] && !exempt(regions[i].label) && regions[i].bbox.y1>=regions[bottom_number].bbox.y2)SetLabel(regions[i],"footer");
    for(size_t i=0;i<regions.size();++i)regions[i].order=int(i);
    return regions;
}

struct LayoutModel::Impl {
    std::unique_ptr<OnnxSession> detector,reading_order;
    std::string detector_path,reading_order_path;
    SpacemiT::File2MDProvider provider;
    int threads;
    float confidence = 0.45f;
    std::vector<int64_t> class_order;
    std::vector<float> class_thresholds;
    Impl(const std::string& path,const std::string& ro_path,SpacemiT::File2MDProvider p,int t,int cpu_threads)
        : detector_path(ResolveOnnxPath(path)),provider(p),
          threads(p==SpacemiT::File2MDProvider::kSpacemiT?LayoutEpThreads(t):t) {
        if(provider==SpacemiT::File2MDProvider::kCpu)
            detector=std::make_unique<OnnxSession>(detector_path,provider,threads);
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
            reading_order_path=ResolveOnnxPath(ro_path);
            if(provider==SpacemiT::File2MDProvider::kCpu)
                reading_order=std::make_unique<OnnxSession>(
                    reading_order_path,provider,cpu_threads);
        } catch (const std::runtime_error&) {
            reading_order_path.clear();reading_order.reset();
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
    const cv::Mat resized = ResizeBicubicRgb(rgb, {800, 800});
    std::vector<float> input(3 * 800 * 800);
    // Keep the float32 RGB-to-CHW scaling explicit, as in NumPy preprocessing.
    constexpr float rescale = 1.0f / 255.0f;
    for (int y = 0; y < 800; ++y) {
        const auto* pixels = resized.ptr<cv::Vec3b>(y);
        for (int x = 0; x < 800; ++x)
            for (int c = 0; c < 3; ++c)
                input[c * 800 * 800 + y * 800 + x] = pixels[x][c] * rescale;
    }
    std::array<int64_t,4> shape{1,3,800,800};
    auto tensor = Ort::Value::CreateTensor<float>(
        CpuMemoryInfo(), input.data(), input.size(), shape.data(), shape.size());
    const char* in[] = {"pixel_values"};
    const char* out[] = {"logits", "reference_points"};
    // The reference releases the detector before acquiring reading order.
    // Each stage may reserve all AI cores, so their sessions must not overlap.
    auto exclusive_detector=impl_->provider==SpacemiT::File2MDProvider::kSpacemiT?
        std::make_unique<OnnxSession>(impl_->detector_path,impl_->provider,impl_->threads):nullptr;
    auto &detector=exclusive_detector?*exclusive_detector:*impl_->detector;
    auto values = detector.Run(
         in, &tensor, 1, out, 2);
    auto logits_shape = values[0].GetTensorTypeAndShapeInfo().GetShape();
    const int queries = static_cast<int>(logits_shape[1]);
    const int classes = static_cast<int>(logits_shape[2]);
    std::vector<float> logits_copy,refs_copy;
    const float* logits = values[0].GetTensorData<float>();
    const float* refs = values[1].GetTensorData<float>();
    if(exclusive_detector) {
        logits_copy.assign(logits,logits+values[0].GetTensorTypeAndShapeInfo().GetElementCount());
        refs_copy.assign(refs,refs+values[1].GetTensorTypeAndShapeInfo().GetElementCount());
        values.clear();exclusive_detector.reset();
        logits=logits_copy.data();refs=refs_copy.data();
    }

    struct Candidate { int q, cls; float score; BBox box; };
    std::vector<Candidate> candidates;
    std::vector<float> probabilities(queries*classes);
    for(size_t i=0;i<probabilities.size();++i)probabilities[i]=1.0f/(1.0f+std::exp(-logits[i]));
    // Python selects the top 300 query/class pairs before thresholding. A
    // query can contribute more than one class; max-class selection loses it.
    auto selected=ReferenceArgSort(probabilities);
    const size_t count=std::min(size_t(queries),selected.size());
    for(size_t i=0;i<count;++i) {
      const int index=selected[selected.size()-1-i],q=index/classes,cls=index%classes;
      const float score=probabilities[index];if(score<impl_->confidence)continue;
      const float cx=refs[q*4],cy=refs[q*4+1],w=refs[q*4+2],h=refs[q*4+3];
      candidates.push_back({q,cls,score,{(cx-w/2)*rgb.cols,(cy-h/2)*rgb.rows,(cx+w/2)*rgb.cols,(cy+h/2)*rgb.rows}});
    }

    if(!impl_->reading_order_path.empty()&&!candidates.empty()){
        std::vector<int>indices(queries);std::iota(indices.begin(),indices.end(),0);
        std::vector<int64_t>classes_by_query(queries);std::vector<uint8_t>valid(queries);
        for(int q=0;q<queries;++q){int best_cls=0;float best=logits[q*classes];for(int c=1;c<classes;++c)if(logits[q*classes+c]>best){best=logits[q*classes+c];best_cls=c;}classes_by_query[q]=best_cls;const float threshold=best_cls<(int)impl_->class_thresholds.size()?impl_->class_thresholds[best_cls]:impl_->confidence;valid[q]=(1.0f/(1.0f+std::exp(-best)))>=threshold;}
        std::stable_sort(indices.begin(),indices.end(),[&](int a,int b){return valid[a]>valid[b];});
        std::vector<float>boxes(queries*4);std::vector<int64_t>labels(queries);
        auto mask=std::make_unique<bool[]>(queries);
        std::vector<int>original_to_sorted(queries,-1);
        for(int pos=0;pos<queries;++pos){int q=indices[pos];original_to_sorted[q]=pos;mask[pos]=valid[q]!=0;const int cls=classes_by_query[q];const int64_t mapped=cls<(int)impl_->class_order.size()?impl_->class_order[cls]:0;labels[pos]=valid[q]?mapped:impl_->class_order[0];float cx=refs[q*4],cy=refs[q*4+1],w=refs[q*4+2],h=refs[q*4+3];boxes[pos*4]=valid[q]?std::clamp((cx-w/2)*1000,0.0f,1000.0f):0;boxes[pos*4+1]=valid[q]?std::clamp((cy-h/2)*1000,0.0f,1000.0f):0;boxes[pos*4+2]=valid[q]?std::clamp((cx+w/2)*1000,0.0f,1000.0f):0;boxes[pos*4+3]=valid[q]?std::clamp((cy+h/2)*1000,0.0f,1000.0f):0;}
        std::array<int64_t,3>box_shape{1,queries,4};std::array<int64_t,2>seq_shape{1,queries};
        auto box_tensor=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),boxes.data(),boxes.size(),box_shape.data(),3);
        auto label_tensor=Ort::Value::CreateTensor<int64_t>(CpuMemoryInfo(),labels.data(),labels.size(),seq_shape.data(),2);
        auto mask_tensor=Ort::Value::CreateTensor<bool>(CpuMemoryInfo(),mask.get(),queries,seq_shape.data(),2);
        std::array<Ort::Value,3>inputs{std::move(box_tensor),std::move(label_tensor),std::move(mask_tensor)};const char*in_names[]={"boxes","labels","mask"};const char*out_names[]={"order_logits"};
        auto exclusive_order=impl_->provider==SpacemiT::File2MDProvider::kSpacemiT?
            std::make_unique<OnnxSession>(impl_->reading_order_path,impl_->provider,impl_->threads):nullptr;
        auto &reading_order=exclusive_order?*exclusive_order:*impl_->reading_order;
        auto order=reading_order.Run(in_names,inputs.data(),3,out_names,1);const float*score=order[0].GetTensorData<float>();
        // Match PPDocLayoutV2's _get_order_seqs. NumPy sum(axis=1)
        // reduces the row dimension, so each vote is a matrix column sum.
        std::vector<float>votes(queries);
        for(int j=0;j<queries;++j) {
          float upper=0,lower=0;
          for(int i=0;i<j;++i)upper+=1.0f/(1.0f+std::exp(-std::clamp(score[i*queries+j],-50.0f,50.0f)));
          for(int i=j+1;i<queries;++i)lower+=1.0f-1.0f/(1.0f+std::exp(-std::clamp(score[j*queries+i],-50.0f,50.0f)));
          votes[j]=upper+lower;
        }
        const auto pointer=ReferenceArgSort(votes);std::vector<int>rank(queries);
        for(int i=0;i<queries;++i)rank[pointer[i]]=i;
        std::vector<int>kept_ranks;for(const auto &c:candidates)kept_ranks.push_back(rank[original_to_sorted[c.q]]);
        const auto kept_order=ReferenceArgSort(kept_ranks);
        std::vector<Candidate>ordered;for(int index:kept_order)ordered.push_back(candidates[index]);candidates=std::move(ordered);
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
        r.score = float(std::nearbyint(double(item.score)*10000)/10000);
        // MinerU encloses detections in integer pixel bounds before layout
        // filtering/cropping. Truncating the right/bottom edges loses pixels.
        r.bbox = {
            std::clamp(std::floor(item.box.x1), 0.0f, static_cast<float>(rgb.cols)),
            std::clamp(std::floor(item.box.y1), 0.0f, static_cast<float>(rgb.rows)),
            std::clamp(std::ceil(item.box.x2), 0.0f, static_cast<float>(rgb.cols)),
            std::clamp(std::ceil(item.box.y2), 0.0f, static_cast<float>(rgb.rows))};
        r.order = order++;
        result.push_back(std::move(r));
    }
    return PostProcessLayout(std::move(result),rgb.cols,rgb.rows);
}
}
