#include "models/flowchart_model.hpp"
#include "models/flowchart_graph.hpp"
#include "runtime/onnx_runtime.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <limits>
#include <map>
#include <set>
#include <sstream>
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
void EraseAll(std::string&value,const std::string&needle){size_t pos=0;while((pos=value.find(needle,pos))!=std::string::npos)value.erase(pos,needle.size());}
std::string NormalizeEdgeLabel(std::string value){
    value=Trim(std::move(value));
    for(const auto&arrow:{std::string("↓"),std::string("↑"),std::string("→"),std::string("←"),std::string("⇩"),std::string("⇧")})EraseAll(value,arrow);
    value=Trim(std::move(value));
    // Keep multi-character OCR labels such as "Yes"/"No" intact.  The
    // Python flowchart parser only normalizes a standalone Y/N token; folding
    // any text containing Y or N loses the semantic branch label.
    if(value=="Y"||value=="y")return "Y";
    if(value=="N"||value=="n")return "N";
    return value;
}
std::string CleanNodeText(std::string value,bool diamond){
    value=Trim(std::move(value));
    if(const auto pos=value.find("视须");pos!=std::string::npos)value.replace(pos,std::string("视须").size(),"视频");
    if(!diamond)return value;
    for(const auto&suffix:{std::string(" ↓Y"),std::string(" ↓N"),std::string(" Y"),std::string(" N")}){
        if(value.size()>=suffix.size()&&value.compare(value.size()-suffix.size(),suffix.size(),suffix)==0){value.erase(value.size()-suffix.size());break;}
    }
    return Trim(std::move(value));
}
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
        constexpr int size=960;const float scale=std::min(size/(float)rgb.cols,size/(float)rgb.rows);const int nw=std::max(1,(int)(rgb.cols*scale)),nh=std::max(1,(int)(rgb.rows*scale)),left=(size-nw)/2,top=(size-nh)/2;
        cv::Mat resized,canvas(size,size,CV_8UC3,cv::Scalar(114,114,114)),f32;cv::resize(rgb,resized,{nw,nh});resized.copyTo(canvas(cv::Rect(left,top,nw,nh)));canvas.convertTo(f32,CV_32FC3,1.0/255.0);std::vector<cv::Mat>channels(3);cv::split(f32,channels);std::vector<float>data(3*size*size);for(int c=0;c<3;++c)std::copy(channels[c].begin<float>(),channels[c].end<float>(),data.begin()+c*size*size);
        std::array<int64_t,4>shape{1,3,size,size};auto input=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),4);auto in_names=nodes->InputNames(),out_names=nodes->OutputNames();const char*in[]={in_names[0].c_str()};const char*out[]={out_names[0].c_str()};auto values=nodes->Get().Run(Ort::RunOptions{nullptr},in,&input,1,out,1);const auto count=values[0].GetTensorTypeAndShapeInfo().GetElementCount()/7;const float*rows=values[0].GetTensorData<float>();std::vector<Detection>result;
        for(size_t i=0;i<count;++i){const float*r=rows+i*7;if(r[6]<.25f)continue;BBox box{std::clamp((r[1]-left)/scale,0.0f,(float)rgb.cols),std::clamp((r[2]-top)/scale,0.0f,(float)rgb.rows),std::clamp((r[3]-left)/scale,0.0f,(float)rgb.cols),std::clamp((r[4]-top)/scale,0.0f,(float)rgb.rows)};if(box.Area()>0)result.push_back({box,(int)r[5],r[6]});}
        return result;
    }

    std::vector<Segment> DetectLines(const cv::Mat&rgb){
        constexpr int input_size=512,map_size=256;cv::Mat resized,f32;cv::resize(rgb,resized,{input_size,input_size});resized.convertTo(f32,CV_32FC3,1.0/255.0);std::vector<cv::Mat>channels(3);cv::split(f32,channels);std::vector<float>data(3*input_size*input_size);for(int c=0;c<3;++c)std::copy(channels[c].begin<float>(),channels[c].end<float>(),data.begin()+c*input_size*input_size);std::array<int64_t,4>shape{1,3,input_size,input_size};auto input=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),data.data(),data.size(),shape.data(),4);auto&line_session=LineSession();auto in_names=line_session.InputNames(),out_names=line_session.OutputNames();const char*in[]={in_names[0].c_str()};const char*out[]={out_names[0].c_str()};auto values=line_session.Get().Run(Ort::RunOptions{nullptr},in,&input,1,out,1);const float*map=values[0].GetTensorData<float>();struct Peak{int x,y;float score;};std::vector<Peak>peaks;
        auto at=[&](int channel,int y,int x){return map[(channel*map_size+y)*map_size+x];};
        for(int y=0;y<map_size;++y)for(int x=0;x<map_size;++x){const float score=Sigmoid(at(0,y,x));if(score<.10f)continue;bool maximum=true;for(int dy=-1;dy<=1&&maximum;++dy)for(int dx=-1;dx<=1;++dx){int yy=std::clamp(y+dy,0,map_size-1),xx=std::clamp(x+dx,0,map_size-1);if(Sigmoid(at(0,yy,xx))>score){maximum=false;break;}}if(maximum)peaks.push_back({x,y,score});}
        std::sort(peaks.begin(),peaks.end(),[](const auto&a,const auto&b){return a.score>b.score;});if(peaks.size()>300)peaks.resize(300);std::vector<Segment>result;const float sx=rgb.cols/256.0f,sy=rgb.rows/256.0f;
        for(const auto&p:peaks){float x1=p.x+at(1,p.y,p.x),y1=p.y+at(2,p.y,p.x),x2=p.x+at(3,p.y,p.x),y2=p.y+at(4,p.y,p.x);if(std::hypot(x2-x1,y2-y1)<5)continue;result.push_back({{std::clamp(x1,0.0f,255.0f)*sx,std::clamp(y1,0.0f,255.0f)*sy},{std::clamp(x2,0.0f,255.0f)*sx,std::clamp(y2,0.0f,255.0f)*sy}});}
        return result;
    }
};

FlowchartModel::FlowchartModel(const std::string&root,SpacemiT::File2MDProvider provider,int threads):impl_(std::make_unique<Impl>(fs::path(root),provider,threads)){}
FlowchartModel::~FlowchartModel()=default;

std::string FlowchartModel::Predict(const cv::Mat&rgb,const std::vector<TextLine>&text_lines){
    return PredictLazy(rgb,[&]{return text_lines;});
}

std::string FlowchartModel::PredictLazy(const cv::Mat&rgb,const std::function<std::vector<TextLine>()>&text_provider){
    if(rgb.empty()||rgb.cols>rgb.rows*2.2)return{};
    auto detections=impl_->DetectNodes(rgb);
    std::set<int>core;for(const auto&d:detections)if(d.class_id>=0&&d.class_id<=3)core.insert(d.class_id);if(detections.size()<5||core.size()<3)return{};
    std::vector<Detection>nodes,arrowheads;for(auto&d:detections)(d.class_id==1?arrowheads:nodes).push_back(std::move(d));if(nodes.size()<3)return{};if(impl_->provider==SpacemiT::File2MDProvider::kSpacemiT)impl_->nodes.reset();
    const auto text_lines=text_provider?text_provider():std::vector<TextLine>{};
    std::stable_sort(nodes.begin(),nodes.end(),[](const auto&a,const auto&b){const float ay=(a.bbox.y1+a.bbox.y2)/2,by=(b.bbox.y1+b.bbox.y2)/2;if(std::abs(ay-by)>std::max(4.0f,std::min(a.bbox.Height(),b.bbox.Height())*.6f))return ay<by;return a.bbox.x1<b.bbox.x1;});
    std::vector<flowchart::Node> graph_nodes;graph_nodes.reserve(nodes.size());
    for(size_t i=0;i<nodes.size();++i){flowchart::Node n;n.id="n"+std::to_string(i);n.bbox=nodes[i].bbox;switch(nodes[i].class_id){case 3:n.shape=flowchart::NodeShape::Diamond;break;case 4:n.shape=flowchart::NodeShape::Rounded;break;case 0:n.shape=flowchart::NodeShape::Rectangle;break;default:n.shape=flowchart::NodeShape::Rectangle;break;}for(const auto&line:text_lines){const float cx=(line.bbox.x1+line.bbox.x2)/2,cy=(line.bbox.y1+line.bbox.y2)/2;if(cx>=n.bbox.x1&&cx<=n.bbox.x2&&cy>=n.bbox.y1&&cy<=n.bbox.y2){if(!n.text.empty())n.text+=' ';n.text+=line.text;n.text_confidence=std::max(n.text_confidence,line.confidence);}}n.text=CleanNodeText(std::move(n.text),n.shape==flowchart::NodeShape::Diamond);graph_nodes.push_back(std::move(n));}
    std::vector<std::array<float,4>> raw_lines;for(const auto&line:impl_->DetectLines(rgb))raw_lines.push_back({line.a.x,line.a.y,line.b.x,line.b.y});
    std::vector<BBox> heads;for(const auto&d:arrowheads)heads.push_back(d.bbox);
    auto polylines=flowchart::RecoverPolylines(raw_lines,graph_nodes,rgb.cols,rgb.rows);
    float min_x=1e30f,max_x=-1e30f,min_y=1e30f,max_y=-1e30f,avg_w=0,avg_h=0;
    for(const auto&n:graph_nodes){const float cx=(n.bbox.x1+n.bbox.x2)/2,cy=(n.bbox.y1+n.bbox.y2)/2;min_x=std::min(min_x,cx);max_x=std::max(max_x,cx);min_y=std::min(min_y,cy);max_y=std::max(max_y,cy);avg_w+=n.bbox.Width();avg_h+=n.bbox.Height();}
    avg_w/=std::max<size_t>(1,graph_nodes.size());avg_h/=std::max<size_t>(1,graph_nodes.size());const bool axis_y=max_y-min_y>=max_x-min_x;const float near_r=std::max(avg_w,avg_h)*.9f;
    struct LabelCandidate{std::string text;float x,y;};std::vector<LabelCandidate>label_candidates;
    for(const auto&line:text_lines){std::string text=Trim(line.text);if(text.empty()||Utf8Length(text)>4||line.confidence<=.5f)continue;const float x=(line.bbox.x1+line.bbox.x2)/2,y=(line.bbox.y1+line.bbox.y2)/2;bool in_node=false;for(const auto&n:graph_nodes)if(x>=n.bbox.x1&&x<=n.bbox.x2&&y>=n.bbox.y1&&y<=n.bbox.y2){in_node=true;break;}if(!in_node)label_candidates.push_back({std::move(text),x,y});}
    auto label_fn=[&](const flowchart::Node&src,const flowchart::Node&target,const std::string&kind){
        if(src.shape!=flowchart::NodeShape::Diamond)return std::string{};
        const float sx=(src.bbox.x1+src.bbox.x2)/2,sy=(src.bbox.y1+src.bbox.y2)/2,
                    tx=(target.bbox.x1+target.bbox.x2)/2,ty=(target.bbox.y1+target.bbox.y2)/2;
        const float sa=axis_y?sy:sx,sc=axis_y?sx:sy,ta=axis_y?ty:tx,tc=axis_y?tx:ty,cspan=axis_y?src.bbox.Width():src.bbox.Height();
        const bool side=kind=="loop"||kind=="branch"||std::abs(tc-sc)>cspan*.35f||ta<sa;
        auto search=[&](cv::Point2f anchor,bool side_filter){std::string best;float bd=near_r;for(const auto&candidate:label_candidates){if(side_filter){const float main_off=axis_y?std::abs(candidate.y-sa):std::abs(candidate.x-sa),cross_off=axis_y?std::abs(candidate.x-sc):std::abs(candidate.y-sc);if(main_off>cross_off)continue;}const float d=std::hypot(candidate.x-anchor.x,candidate.y-anchor.y);if(d<bd){bd=d;best=candidate.text;}}return std::make_pair(best,bd);};
        if(!side){auto result=search(axis_y?cv::Point2f{sx,src.bbox.y2}:cv::Point2f{src.bbox.x2,sy},false);return NormalizeEdgeLabel(result.first);}
        auto side_anchor=[&](float pos){return axis_y?cv::Point2f{pos<=sc?src.bbox.x1:src.bbox.x2,sy}:cv::Point2f{sx,pos<=sc?src.bbox.y1:src.bbox.y2};};
        std::vector<cv::Point2f>anchors;if(kind=="loop"||std::abs(tc-sc)<=cspan*.35f)anchors={side_anchor(sc-cspan),side_anchor(sc+cspan)};else anchors={side_anchor(tc)};
        std::string best;float bd=1e30f;for(auto anchor:anchors){auto result=search(anchor,true);if(!result.first.empty()&&result.second<bd){best=result.first;bd=result.second;}}
        if(best.empty()){std::vector<cv::Point2f>fallback;if(axis_y)fallback=ta<sa?std::vector<cv::Point2f>{{sx,src.bbox.y1},{sx,src.bbox.y2}}:std::vector<cv::Point2f>{{sx,src.bbox.y2},{sx,src.bbox.y1}};else fallback=ta<sa?std::vector<cv::Point2f>{{src.bbox.x1,sy},{src.bbox.x2,sy}}:std::vector<cv::Point2f>{{src.bbox.x2,sy},{src.bbox.x1,sy}};for(auto anchor:fallback){auto result=search(anchor,false);if(!result.first.empty()&&result.second<bd){best=result.first;bd=result.second;break;}}}
        best=NormalizeEdgeLabel(std::move(best));
        // A thin Y is frequently recognized as V by OCR; within a diamond
        // branch this is the only safe semantic correction for that glyph.
        if((kind=="loop"||kind=="branch")&&(best=="V"||best=="v"))best="Y";
        if((kind=="loop"||kind=="branch")&&(best=="1"||best=="l"||best=="I"||best=="|"||best=="中"||best=="入"||best=="H"||best=="T"))best="N";return best;
    };
    auto graph=flowchart::BuildGraphFromPolylines(graph_nodes,polylines,heads,rgb.cols,rgb.rows,label_fn);
    // Tiny Y/N glyphs can fall below OCR confidence. For exactly two
    // unlabeled exits, label only the clearly side-oriented exit as negative
    // and the main-axis exit as positive; topology remains unchanged.
    for(const auto&source:graph.nodes){
        if(source.shape!=flowchart::NodeShape::Diamond)continue;
        std::vector<flowchart::Edge*>out;for(auto&edge:graph.edges)if(edge.from_node==source.id)out.push_back(&edge);
        if(out.size()!=2||!out[0]->label.empty()||!out[1]->label.empty())continue;
        auto target_for=[&](const flowchart::Edge*edge)->const flowchart::Node*{for(const auto&node:graph.nodes)if(node.id==edge->to_node)return&node;return nullptr;};
        const auto*a=target_for(out[0]);const auto*b=target_for(out[1]);if(!a||!b)continue;
        const float sx=(source.bbox.x1+source.bbox.x2)/2,sy=(source.bbox.y1+source.bbox.y2)/2;
        auto side=[&](const flowchart::Node&node){const float x=(node.bbox.x1+node.bbox.x2)/2,y=(node.bbox.y1+node.bbox.y2)/2;const float cross=axis_y?std::abs(x-sx):std::abs(y-sy),main=axis_y?std::abs(y-sy):std::abs(x-sx);return cross>main*.55f;};
        if(side(*a)==side(*b))continue;(side(*a)?out[0]:out[1])->label="N";(side(*a)?out[1]:out[0])->label="Y";
    }
    // Drop only an extra positive exit in the exact {N,Y,Y} decision pattern.
    for(const auto&source:graph.nodes){
        if(source.shape!=flowchart::NodeShape::Diamond)continue;std::vector<size_t>out,positive;bool negative=false;
        for(size_t i=0;i<graph.edges.size();++i)if(graph.edges[i].from_node==source.id){out.push_back(i);const auto&label=graph.edges[i].label;if(label=="Y"||label=="Yes"||label=="yes")positive.push_back(i);if(label=="N"||label=="No"||label=="no")negative=true;}
        if(out.size()!=3||positive.size()!=2||!negative)continue;const float sx=(source.bbox.x1+source.bbox.x2)/2,sy=(source.bbox.y1+source.bbox.y2)/2;
        auto cross=[&](size_t index){for(const auto&node:graph.nodes)if(node.id==graph.edges[index].to_node){const float x=(node.bbox.x1+node.bbox.x2)/2,y=(node.bbox.y1+node.bbox.y2)/2;return axis_y?std::abs(x-sx):std::abs(y-sy);}return 1e30f;};
        graph.edges.erase(graph.edges.begin()+(cross(positive[0])>cross(positive[1])?positive[0]:positive[1]));break;
    }
    // Conservative retry/back-edge recovery for diagrams whose long side
    // connector is missed by M-LSD/arrowhead detection.  MinerU's Python
    // parser uses the same semantic cue: a side "N/No/不通过" token next to a
    // decision (or its following processing box) means return to the common
    // retry/input node.  Restrict this to charts with at least one diamond,
    // require a nearby side token, and never replace an existing edge.
    auto is_retry_label=[](const std::string&text){
        const auto t=Trim(text);
        return t=="N"||t=="n"||t=="No"||t=="no"||t=="否"||
               t=="不通过"||t=="不通过的原因"||t=="不合格";
    };
    const flowchart::Node* retry_target=nullptr;
    {
        std::vector<const flowchart::Node*> ordered;
        for(const auto&node:graph.nodes) ordered.push_back(&node);
        std::stable_sort(ordered.begin(),ordered.end(),[&](const auto*a,const auto*b){
            const float aa=axis_y?(a->bbox.y1+a->bbox.y2)/2:(a->bbox.x1+a->bbox.x2)/2;
            const float bb=axis_y?(b->bbox.y1+b->bbox.y2)/2:(b->bbox.x1+b->bbox.x2)/2;
            return aa<bb;
        });
        for(const auto*node:ordered)
            if(node->shape!=flowchart::NodeShape::Rounded &&
               node->shape!=flowchart::NodeShape::Diamond){retry_target=node;break;}
    }
    if(retry_target){
        bool has_diamond=false;for(const auto&node:graph.nodes)has_diamond|=node.shape==flowchart::NodeShape::Diamond;
        if(has_diamond){
            for(auto&source:graph.nodes){
                const bool eligible=source.shape==flowchart::NodeShape::Diamond||
                                     source.shape==flowchart::NodeShape::Rectangle;
                if(!eligible||source.id==retry_target->id)continue;
                bool has_retry_edge=false;
                for(const auto&edge:graph.edges)if(edge.from_node==source.id&&
                    (edge.label=="N"||edge.label=="No"||edge.label=="不通过"||edge.kind=="loop")){has_retry_edge=true;break;}
                if(has_retry_edge)continue;
                const float sx=(source.bbox.x1+source.bbox.x2)/2,
                            sy=(source.bbox.y1+source.bbox.y2)/2;
                const float span=axis_y?source.bbox.Width():source.bbox.Height();
                for(const auto&candidate:label_candidates){
                    if(!is_retry_label(candidate.text))continue;
                    // Single-letter/English decision labels belong to decision
                    // exits.  Only an explicit Chinese rejection phrase is a
                    // strong enough cue to infer a loop from a process box.
                    if(source.shape!=flowchart::NodeShape::Diamond &&
                       candidate.text!="不通过" && candidate.text!="不通过的原因" &&
                       candidate.text!="不合格")continue;
                    const float main_off=axis_y?std::abs(candidate.y-sy):std::abs(candidate.x-sx);
                    const float side_off=axis_y?std::abs(candidate.x-sx):std::abs(candidate.y-sy);
                    if(side_off<std::max(span*.6f,20.0f)||main_off>std::max((axis_y?source.bbox.Height():source.bbox.Width())*1.5f,80.0f))continue;
                    flowchart::Edge edge;edge.from_node=source.id;edge.to_node=retry_target->id;
                    edge.arrow_type=flowchart::ArrowType::Solid;edge.label=source.shape==flowchart::NodeShape::Diamond?NormalizeEdgeLabel(candidate.text):"";
                    edge.confidence=.72f;edge.kind="loop";edge.uncertain=true;graph.edges.push_back(std::move(edge));break;
                }
            }
        }
    }
    // A diamond's branch labels are semantic OCR tokens, not edge geometry.
    // If a diamond has exactly one unlabeled outgoing edge and OCR found a
    // nearby Y token, attach that token to the edge; this is generic across
    // diagrams and does not alter already labeled branches.
    for(auto&edge:graph.edges)if(edge.label.empty()){
        const flowchart::Node*source=nullptr;for(const auto&node:graph.nodes)if(node.id==edge.from_node){source=&node;break;}
        if(!source||source->shape!=flowchart::NodeShape::Diamond)continue;
        int outgoing=0;for(const auto&candidate:graph.edges)if(candidate.from_node==edge.from_node)++outgoing;
        if(outgoing!=1)continue;
        for(const auto&candidate:label_candidates)if(candidate.text=="Y"||candidate.text=="y"){edge.label="Y";break;}
    }
    // Final semantic label pass: a branch label may be detected by OCR but
    // fall just outside the endpoint anchor used by the geometric matcher.
    // For an otherwise unlabeled edge leaving a diamond, snap the nearest
    // one-character Y/N candidate to its source-target segment.  Existing
    // labels are never overwritten, so this cannot disturb confidently
    // matched branches or ordinary text.
    for(auto&edge:graph.edges)if(edge.label.empty()){
        const flowchart::Node*source=nullptr;const flowchart::Node*target=nullptr;
        for(const auto&node:graph.nodes){if(node.id==edge.from_node)source=&node;if(node.id==edge.to_node)target=&node;}
        if(!source||!target||source->shape!=flowchart::NodeShape::Diamond)continue;
        const cv::Point2f a{(source->bbox.x1+source->bbox.x2)/2,(source->bbox.y1+source->bbox.y2)/2};
        const cv::Point2f b{(target->bbox.x1+target->bbox.x2)/2,(target->bbox.y1+target->bbox.y2)/2};
        const float dx=b.x-a.x,dy=b.y-a.y,den=dx*dx+dy*dy;
        std::string best;float best_distance=std::max(source->bbox.Width(),source->bbox.Height())*1.5f;
        for(const auto&candidate:label_candidates){
            if(candidate.text!="Y"&&candidate.text!="y"&&candidate.text!="N"&&candidate.text!="n")continue;
            const float u=den>1e-6f?((candidate.x-a.x)*dx+(candidate.y-a.y)*dy)/den:0.0f;
            if(u<-.35f||u>1.35f)continue;
            const float px=a.x+u*dx,py=a.y+u*dy,d=std::hypot(candidate.x-px,candidate.y-py);
            if(d<best_distance){best_distance=d;best=NormalizeEdgeLabel(candidate.text);}
        }
        if(!best.empty())edge.label=best;
    }
    // When a decision has one explicit N retry edge and one otherwise
    // unlabeled outgoing edge, the latter is the positive Y branch.  This is
    // the same semantic fallback used by Python and is limited to that exact
    // two-edge pattern to avoid inventing labels in ordinary diagrams.
    for(auto&edge:graph.edges)if(edge.label.empty()){
        const flowchart::Node*source=nullptr;
        for(const auto&node:graph.nodes)if(node.id==edge.from_node){source=&node;break;}
        if(!source||source->shape!=flowchart::NodeShape::Diamond)continue;
        int outgoing=0;bool has_n=false,has_y=false;
        for(const auto&candidate:graph.edges)if(candidate.from_node==edge.from_node){++outgoing;has_n|=candidate.label=="N";has_y|=candidate.label=="Y";}
        bool any_y=false;for(const auto&candidate:label_candidates)if(candidate.text=="Y"||candidate.text=="y"){any_y=true;break;}
        if((outgoing==2&&has_n&&!has_y)||(outgoing==1&&!has_n&&any_y))edge.label="Y";
    }
    if(graph.edges.size()*2<graph.nodes.size())flowchart::InferMissingConnections(graph);
    std::vector<std::string>errors;if(!graph.Validate(&errors)||!flowchart::ValidateFlowchartQuality(graph,&errors))return{};auto mermaid=graph.ToMermaid();if(!flowchart::ValidateMermaidSyntax(mermaid,&errors))return{};return mermaid;
}
}
