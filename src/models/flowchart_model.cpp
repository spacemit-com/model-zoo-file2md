#include "models/flowchart_model.hpp"
#include "models/flowchart_graph.hpp"
#include "models/image_preprocess.hpp"
#include "models/reference_argsort.hpp"
#include "runtime/onnx_runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace fs=std::filesystem;
namespace {
struct Detection{BBox bbox;int class_id=0;float score=0;};
struct Segment{cv::Point2f a,b;};

float Sigmoid(float value){value=std::clamp(value,-50.0f,50.0f);return 1.0f/(1.0f+std::exp(-value));}
std::string Trim(std::string value){
    auto keep=[](unsigned char c){return !std::isspace(c);};
    value.erase(value.begin(),std::find_if(value.begin(),value.end(),keep));
    value.erase(std::find_if(value.rbegin(),value.rend(),keep).base(),value.end());
    return value;
}
size_t Utf8Length(const std::string&value){size_t count=0;for(unsigned char c:value)if((c&0xc0)!=0x80)++count;return count;}

}

struct FlowchartModel::Impl{
    fs::path root;
    SpacemiT::File2MDProvider provider;
    int threads=0;
    std::unique_ptr<OnnxSession> nodes;
    std::unique_ptr<OnnxSession> lines;
    Impl(const fs::path&model_root,SpacemiT::File2MDProvider selected_provider,int selected_threads)
      :root(model_root),provider(selected_provider),threads(selected_threads){nodes=std::make_unique<OnnxSession>((root/"flowchart/node_det/fc_20250513_22classes.onnx").string(),provider,threads);if(provider==SpacemiT::File2MDProvider::kCpu)lines=std::make_unique<OnnxSession>((root/"flowchart/line_det/mobilev2_mlsd_large_512_bsize24.onnx").string(),provider,threads);}

    OnnxSession&LineSession(){if(!lines)lines=std::make_unique<OnnxSession>((root/"flowchart/line_det/mobilev2_mlsd_large_512_bsize24.onnx").string(),provider,threads);return*lines;}

    std::vector<Detection> DetectNodes(const cv::Mat&rgb){
        constexpr int size=960;const double scale=std::min(size/double(rgb.cols),size/double(rgb.rows));const int nw=std::max(1,(int)(rgb.cols*scale)),nh=std::max(1,(int)(rgb.rows*scale)),left=(size-nw)/2,top=(size-nh)/2;
        cv::Mat resized,canvas(size,size,CV_8UC3,cv::Scalar(114,114,114)),f32;resized=ResizeReferenceLinear(rgb,{nw,nh});resized.copyTo(canvas(cv::Rect(left,top,nw,nh)));canvas.convertTo(f32,CV_32FC3);std::vector<cv::Mat>channels(3);cv::split(f32,channels);std::vector<float>data(3*size*size);for(int c=0;c<3;++c)for(int y=0;y<size;++y)for(int x=0;x<size;++x)data[c*size*size+y*size+x]=float(canvas.at<cv::Vec3b>(y,x)[c])/255.0f;
        std::array<int64_t,4>shape{1,3,size,size};auto input=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),4);auto in_names=nodes->InputNames(),out_names=nodes->OutputNames();const char*in[]={in_names[0].c_str()};const char*out[]={out_names[0].c_str()};auto values=nodes->Run(in,&input,1,out,1);const auto count=values[0].GetTensorTypeAndShapeInfo().GetElementCount()/7;const float*rows=values[0].GetTensorData<float>();std::vector<Detection>result;
        for(size_t i=0;i<count;++i){const float*r=rows+i*7;if(r[6]<.25f)continue;const auto box=flowchart::DecodeFlowchartNodeBox({r[1],r[2],r[3],r[4]},scale,left,top,rgb.cols,rgb.rows);result.push_back({box,(int)r[5],r[6]});}
        return result;
    }

    std::vector<Segment> DetectLines(const cv::Mat&rgb){
        constexpr int input_size=512,map_size=256;cv::Mat resized,f32;resized=ResizeReferenceLinear(rgb,{input_size,input_size});resized.convertTo(f32,CV_32FC3);std::vector<cv::Mat>channels(3);cv::split(f32,channels);std::vector<float>data(3*input_size*input_size);for(int c=0;c<3;++c)for(int y=0;y<input_size;++y)for(int x=0;x<input_size;++x)data[c*input_size*input_size+y*input_size+x]=float(resized.at<cv::Vec3b>(y,x)[c])/255.0f;std::array<int64_t,4>shape{1,3,input_size,input_size};auto input=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),4);auto&line_session=LineSession();auto in_names=line_session.InputNames(),out_names=line_session.OutputNames();const char*in[]={in_names[0].c_str()};const char*out[]={out_names[0].c_str()};auto values=line_session.Run(in,&input,1,out,1);const float*map=values[0].GetTensorData<float>();struct Peak{int x,y;float score;};std::vector<Peak>peaks;
        auto at=[&](int channel,int y,int x){return map[(channel*map_size+y)*map_size+x];};
        for(int y=0;y<map_size;++y)for(int x=0;x<map_size;++x){const float score=Sigmoid(at(0,y,x));if(score<.10f)continue;bool maximum=true;for(int dy=-1;dy<=1&&maximum;++dy)for(int dx=-1;dx<=1;++dx){int yy=std::clamp(y+dy,0,map_size-1),xx=std::clamp(x+dx,0,map_size-1);if(Sigmoid(at(0,yy,xx))>score){maximum=false;break;}}if(maximum)peaks.push_back({x,y,score});}
        std::vector<double> negative_scores;for(const auto &peak:peaks)negative_scores.push_back(-double(peak.score));const auto order=ReferenceArgSort(negative_scores);std::vector<Peak> sorted_peaks;for(size_t i=0;i<std::min<size_t>(300,order.size());++i)sorted_peaks.push_back(peaks[order[i]]);peaks=std::move(sorted_peaks);std::vector<Segment>result;const double sx=rgb.cols/256.0,sy=rgb.rows/256.0;
        for(const auto&p:peaks){double x1=p.x+double(at(1,p.y,p.x)),y1=p.y+double(at(2,p.y,p.x)),x2=p.x+double(at(3,p.y,p.x)),y2=p.y+double(at(4,p.y,p.x));if(std::hypot(x2-x1,y2-y1)<5)continue;result.push_back({{float(int(std::clamp(x1,0.0,255.0)*sx)),float(int(std::clamp(y1,0.0,255.0)*sy))},{float(int(std::clamp(x2,0.0,255.0)*sx)),float(int(std::clamp(y2,0.0,255.0)*sy))}});}
        return result;
    }
};

FlowchartModel::FlowchartModel(const std::string&root,SpacemiT::File2MDProvider provider,int threads):impl_(std::make_unique<Impl>(fs::path(root),provider,threads)){}
FlowchartModel::~FlowchartModel()=default;

std::string FlowchartModel::Predict(const cv::Mat&rgb,const std::vector<TextLine>&text_lines){
    return PredictLazy(rgb,[&]{return text_lines;});
}

std::string FlowchartModel::PredictLazy(const cv::Mat&rgb,const std::function<std::vector<TextLine>()>&text_provider,
    const std::function<std::vector<TextLine>(const cv::Mat&)>&node_text_provider){
    double max_ratio=2.2;if(const char *value=std::getenv("MINERU_FLOWCHART_MAX_WH_RATIO"))max_ratio=std::stod(value);
    if(rgb.empty()||rgb.cols<50||rgb.rows<50||rgb.cols>rgb.rows*max_ratio)return{};
    nlohmann::json trace;fs::path trace_path;
    if(const char *directory=std::getenv("FILE2MD_PARITY_TRACE_DIR");directory && *directory) {
        static std::atomic<size_t> index{0};
        trace_path=fs::path(directory)/("flowchart-"+std::to_string(index++));fs::create_directories(trace_path);
        cv::imwrite((trace_path/"rgb.png").string(),rgb);trace["shape"]={rgb.rows,rgb.cols};
    }
    auto save_trace=[&](const std::string &status){if(!trace_path.empty()){trace["status"]=status;std::ofstream(trace_path/"trace.json")<<trace.dump(2);}};
    auto detections=impl_->DetectNodes(rgb);
    if(!trace_path.empty())for(const auto &d:detections)trace["detections"].push_back({{"bbox",{d.bbox.x1,d.bbox.y1,d.bbox.x2,d.bbox.y2}},{"class_id",d.class_id},{"score",d.score}});
    std::set<int>core;for(const auto&d:detections)if(d.class_id>=0&&d.class_id<=3)core.insert(d.class_id);if(detections.size()<5||core.size()<3){save_trace("not_flowchart");return{};}
    std::vector<Detection>nodes,arrowheads;for(auto&d:detections)(d.class_id==1?arrowheads:nodes).push_back(std::move(d));if(nodes.size()<3)return{};if(impl_->provider==SpacemiT::File2MDProvider::kSpacemiT)impl_->nodes.reset();
    const auto text_lines=text_provider?text_provider():std::vector<TextLine>{};
    if(!trace_path.empty())for(const auto &line:text_lines)trace["ocr"].push_back({{"bbox",{line.bbox.x1,line.bbox.y1,line.bbox.x2,line.bbox.y2}},{"text",line.text},{"score",line.confidence}});
    std::vector<flowchart::Node> graph_nodes;graph_nodes.reserve(nodes.size());
    for(const auto &detection:nodes){
        flowchart::Node node;node.bbox=detection.bbox;
        node.shape=detection.class_id==3?flowchart::NodeShape::Diamond:detection.class_id==4?flowchart::NodeShape::Rounded:flowchart::NodeShape::Rectangle;
        graph_nodes.push_back(std::move(node));
    }
    graph_nodes=flowchart::PrepareFlowchartNodes(std::move(graph_nodes));
    auto reference_words=text_lines;
    for(auto &word:reference_words)word.bbox={float(int(word.bbox.x1)),float(int(word.bbox.y1)),float(int(word.bbox.x2)),float(int(word.bbox.y2))};
    flowchart::AssignFlowchartWords(graph_nodes,reference_words);
    cv::Mat gray,gray_rgb;
    if(node_text_provider){cv::cvtColor(rgb,gray,cv::COLOR_RGB2GRAY);cv::cvtColor(gray,gray_rgb,cv::COLOR_GRAY2RGB);}
    for(auto &node:graph_nodes){
        if(node.text.empty()&&node_text_provider){
            const int x1=std::max(0,int(node.bbox.x1)+3),y1=std::max(0,int(node.bbox.y1)+3);
            const int x2=std::min(rgb.cols,int(node.bbox.x2)-3),y2=std::min(rgb.rows,int(node.bbox.y2)-3);
            if(x2>x1&&y2>y1)for(const auto &line:node_text_provider(gray_rgb(cv::Rect(x1,y1,x2-x1,y2-y1)))){
                if(!line.text.empty()){if(!node.text.empty())node.text+=' ';node.text+=line.text;}
            }
        }
        node.text=flowchart::CleanFlowchartText(node.text);
    }
    std::vector<std::array<float,4>> raw_lines;for(const auto&line:impl_->DetectLines(rgb))raw_lines.push_back({line.a.x,line.a.y,line.b.x,line.b.y});
    if(!trace_path.empty())trace["lines"]=raw_lines;
    std::vector<BBox> heads;for(const auto&d:arrowheads)heads.push_back(d.bbox);
    auto polylines=flowchart::RecoverPolylines(raw_lines,graph_nodes,rgb.cols,rgb.rows);
    float min_x=1e30f,max_x=-1e30f,min_y=1e30f,max_y=-1e30f,avg_w=0,avg_h=0;
    for(const auto&n:graph_nodes){const float cx=flowchart::NodeCenter(n).x,cy=flowchart::NodeCenter(n).y;min_x=std::min(min_x,cx);max_x=std::max(max_x,cx);min_y=std::min(min_y,cy);max_y=std::max(max_y,cy);avg_w+=n.bbox.Width();avg_h+=n.bbox.Height();}
    avg_w/=std::max<size_t>(1,graph_nodes.size());avg_h/=std::max<size_t>(1,graph_nodes.size());const bool axis_y=max_y-min_y>=max_x-min_x;const float near_r=std::max(avg_w,avg_h)*.9f;
    struct LabelCandidate{std::string text;float x,y;};std::vector<LabelCandidate>label_candidates;
    for(const auto&line:reference_words){std::string text=Trim(line.text);if(text.empty()||Utf8Length(text)>4||line.confidence<=.5f)continue;const float x=(line.bbox.x1+line.bbox.x2)/2,y=(line.bbox.y1+line.bbox.y2)/2;bool in_node=false;for(const auto&n:graph_nodes)if(x>=n.bbox.x1&&x<=n.bbox.x2&&y>=n.bbox.y1&&y<=n.bbox.y2){in_node=true;break;}if(!in_node)label_candidates.push_back({std::move(text),x,y});}
    auto label_fn=[&](const flowchart::Node&src,const flowchart::Node&target,const std::string&kind){
        if(src.shape!=flowchart::NodeShape::Diamond)return std::string{};
        const float sx=flowchart::NodeCenter(src).x,sy=flowchart::NodeCenter(src).y,
                    tx=flowchart::NodeCenter(target).x,ty=flowchart::NodeCenter(target).y;
        const float sa=axis_y?sy:sx,sc=axis_y?sx:sy,ta=axis_y?ty:tx,tc=axis_y?tx:ty,cspan=axis_y?src.bbox.Width():src.bbox.Height();
        const bool side=kind=="loop"||kind=="branch"||std::abs(tc-sc)>cspan*.35f||ta<sa;
        auto search=[&](cv::Point2f anchor,bool side_filter){std::string best;float bd=near_r;for(const auto&candidate:label_candidates){if(side_filter){const float main_off=axis_y?std::abs(candidate.y-sa):std::abs(candidate.x-sa),cross_off=axis_y?std::abs(candidate.x-sc):std::abs(candidate.y-sc);if(main_off>cross_off)continue;}const float d=std::hypot(candidate.x-anchor.x,candidate.y-anchor.y);if(d<bd){bd=d;best=candidate.text;}}return std::make_pair(best,bd);};
        if(!side){auto result=search(axis_y?cv::Point2f{sx,src.bbox.y2}:cv::Point2f{src.bbox.x2,sy},false);return result.first;}
        auto side_anchor=[&](float pos){return axis_y?cv::Point2f{pos<=sc?src.bbox.x1:src.bbox.x2,sy}:cv::Point2f{sx,pos<=sc?src.bbox.y1:src.bbox.y2};};
        std::vector<cv::Point2f>anchors;if(kind=="loop"||std::abs(tc-sc)<=cspan*.35f)anchors={side_anchor(sc-cspan),side_anchor(sc+cspan)};else anchors={side_anchor(tc)};
        std::string best;float bd=1e30f;for(auto anchor:anchors){auto result=search(anchor,true);if(!result.first.empty()&&result.second<bd){best=result.first;bd=result.second;}}
        if(best.empty()){std::vector<cv::Point2f>fallback;if(axis_y)fallback=ta<sa?std::vector<cv::Point2f>{{sx,src.bbox.y1},{sx,src.bbox.y2}}:std::vector<cv::Point2f>{{sx,src.bbox.y2},{sx,src.bbox.y1}};else fallback=ta<sa?std::vector<cv::Point2f>{{src.bbox.x1,sy},{src.bbox.x2,sy}}:std::vector<cv::Point2f>{{src.bbox.x2,sy},{src.bbox.x1,sy}};for(auto anchor:fallback){auto result=search(anchor,false);if(!result.first.empty()&&result.second<bd){best=result.first;bd=result.second;break;}}}
        return best;
    };
    auto graph=flowchart::BuildGraphFromPolylines(graph_nodes,polylines,heads,rgb.cols,rgb.rows,label_fn);
    if(flowchart::NeedsFlowchartInference(graph))flowchart::InferMissingConnections(graph);
    std::vector<std::string>errors;
    const bool valid=graph.Validate(&errors)&&flowchart::ValidateFlowchartQuality(graph,&errors);
    if(!trace_path.empty()) {
        for(const auto &node:graph.nodes)trace["nodes"].push_back({{"id",node.id},{"bbox",{node.bbox.x1,node.bbox.y1,node.bbox.x2,node.bbox.y2}},{"shape",int(node.shape)},{"text",node.text}});
        for(const auto &edge:graph.edges)trace["edges"].push_back({{"from",edge.from_node},{"to",edge.to_node},{"label",edge.label}});
        trace["errors"]=errors;trace["mermaid"]=graph.ToMermaid();
    }
    if(!valid){save_trace("invalid_graph");return{};}
    // The reference's syntax validator emits diagnostics. Its return value
    // does not discard a graph that passed the integration acceptance checks.
    auto mermaid=graph.ToMermaid();flowchart::ValidateMermaidSyntax(mermaid,&errors);
    if(!trace_path.empty())trace["syntax_warnings"]=errors;
    save_trace("success");return mermaid;
}
}
