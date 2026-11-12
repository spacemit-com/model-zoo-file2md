#include "models/flowchart_graph.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>

namespace file2md::flowchart {
namespace {
bool Space(uint32_t cp) {
    return (cp>=9&&cp<=13)||(cp>=28&&cp<=32)||cp==0x85||cp==0xa0||cp==0x1680||
           (cp>=0x2000&&cp<=0x200a)||cp==0x2028||cp==0x2029||cp==0x202f||cp==0x205f||cp==0x3000;
}
std::vector<std::string> TextWords(const std::string &text) {
    std::vector<std::string> words;std::string word;
    for(size_t i=0;i<text.size();) {
        const size_t begin=i;const auto c=static_cast<unsigned char>(text[i++]);uint32_t cp=c;int rest=0;
        if((c&0xe0)==0xc0){cp=c&31;rest=1;}else if((c&0xf0)==0xe0){cp=c&15;rest=2;}else if((c&0xf8)==0xf0){cp=c&7;rest=3;}
        while(rest--&&i<text.size())cp=(cp<<6)|(static_cast<unsigned char>(text[i++])&63);
        if(Space(cp)){if(!word.empty()){words.push_back(std::move(word));word.clear();}}
        else if(cp>=0xff10&&cp<=0xff19)word+=char('0'+cp-0xff10);
        else word+=text.substr(begin,i-begin);
    }
    if(!word.empty())words.push_back(std::move(word));
    return words;
}
using Segment=std::array<float,4>;
constexpr int H=0,V=1,D=2;
float dist(cv::Point2f a,cv::Point2f b){return std::hypot(a.x-b.x,a.y-b.y);}
float boxdist(cv::Point2f p,const BBox&b){float dx=std::max({b.x1-p.x,0.f,p.x-b.x2}),dy=std::max({b.y1-p.y,0.f,p.y-b.y2});return std::hypot(dx,dy);}
bool inside(cv::Point2f p,const BBox&b,float pad){return p.x>=b.x1-pad&&p.x<=b.x2+pad&&p.y>=b.y1-pad&&p.y<=b.y2+pad;}
float slen(const Segment&s){return std::hypot(s[2]-s[0],s[3]-s[1]);}
int sdir(const Segment&s){float a=std::atan2(std::abs(s[3]-s[1]),std::abs(s[2]-s[0]))*180.f/float(M_PI);return a<=18?H:(a>=72?V:D);}
std::vector<Segment> merge_axis(const std::vector<Segment>&in,bool horizontal,float perp_tol,float gap_tol){
    struct Item{double p,lo,hi;};std::vector<Item> items;
    for(auto value:in){
        if((horizontal&&value[0]>value[2])||(!horizontal&&value[1]>value[3])){std::swap(value[0],value[2]);std::swap(value[1],value[3]);}
        items.push_back({horizontal?(double(value[1])+value[3])/2:(double(value[0])+value[2])/2,horizontal?value[0]:value[1],horizontal?value[2]:value[3]});
    }
    std::vector<bool> used(items.size());std::vector<Segment> result;
    for(size_t i=0;i<items.size();++i)if(!used[i]){
        used[i]=true;std::vector<double> perpendicular{items[i].p};double lo=items[i].lo,hi=items[i].hi;bool changed=true;
        while(changed){
            changed=false;const double mean=std::accumulate(perpendicular.begin(),perpendicular.end(),0.0)/perpendicular.size();
            for(size_t j=0;j<items.size();++j)if(!used[j]&&std::abs(items[j].p-mean)<=perp_tol&&std::min(hi,items[j].hi)-std::max(lo,items[j].lo)>=-gap_tol){
                perpendicular.push_back(items[j].p);lo=std::min(lo,items[j].lo);hi=std::max(hi,items[j].hi);used[j]=true;changed=true;
            }
        }
        const float perpendicular_mean=float(std::nearbyint(std::accumulate(perpendicular.begin(),perpendicular.end(),0.0)/perpendicular.size()));
        if(horizontal)result.push_back({float(int(lo)),perpendicular_mean,float(int(hi)),perpendicular_mean});
        else result.push_back({perpendicular_mean,float(int(lo)),perpendicular_mean,float(int(hi))});
    }
    return result;
}
std::vector<cv::Point2f> dedup(const std::vector<cv::Point2f>&p){std::vector<cv::Point2f>o;for(auto q:p)if(o.empty()||dist(o.back(),q)>1e-6f)o.push_back({float(int(q.x)),float(int(q.y))});return o;}
bool line_box(cv::Point2f a,cv::Point2f b,const BBox&r){float dx=b.x-a.x,dy=b.y-a.y,t0=0,t1=1,P[4]={-dx,dx,-dy,dy},Q[4]={a.x-r.x1,r.x2-a.x,a.y-r.y1,r.y2-a.y};for(int i=0;i<4;++i){if(std::abs(P[i])<1e-8){if(Q[i]<0)return false;}else{float t=Q[i]/P[i];if(P[i]<0)t0=std::max(t0,t);else t1=std::min(t1,t);if(t0>t1)return false;}}return true;}
const Node* nearest(cv::Point2f p,const std::vector<Node>&ns,float*od=nullptr,const std::string*exclude=nullptr){const Node*b=nullptr;float d=1e30f;for(auto&n:ns){if(exclude&&n.id==*exclude)continue;float v=boxdist(p,n.bbox);if(v<d){d=v;b=&n;}}if(od)*od=d;return b;}
int axis(const std::vector<Node>&ns){if(ns.size()<2)return 1;float minx=1e30f,maxx=-1e30f,miny=1e30f,maxy=-1e30f;for(auto&n:ns){float x=NodeCenter(n).x,y=NodeCenter(n).y;minx=std::min(minx,x);maxx=std::max(maxx,x);miny=std::min(miny,y);maxy=std::max(maxy,y);}return maxy-miny>=maxx-minx?1:0;}
std::pair<float,std::pair<float,float>> cross(const Node&n,int ax){return ax?std::make_pair(NodeCenter(n).y,std::make_pair(n.bbox.x1,n.bbox.x2)):std::make_pair(NodeCenter(n).x,std::make_pair(n.bbox.y1,n.bbox.y2));}
std::string nid(const Node&n){std::string s;for(unsigned char c:n.id)if(std::isalnum(c))s.push_back(char(c));return s.empty()?"node":"node_"+s;}
std::string kind(const Node&s,const Node&t,int ax){if(cross(t,ax).first<cross(s,ax).first-5)return "loop";if(s.shape==NodeShape::Diamond){float off=ax?std::abs(NodeCenter(s).x-NodeCenter(t).x):std::abs(NodeCenter(s).y-NodeCenter(t).y);float span=ax?s.bbox.Width():s.bbox.Height();if(off>span*.4f)return "branch";}return "main";}
}
BBox DecodeFlowchartNodeBox(const std::array<float,4> &box,double scale,
                           int left,int top,int width,int height) {
    // NumPy 2 preserves the float32 scalar dtype when subtracting Python
    // integers and dividing by a Python float. Narrow the scale before division:
    // a double divisor perturbs tied centers and changes stable node IDs.
    const float divisor=float(scale);
    return {std::max(0.f,(box[0]-float(left))/divisor),
            std::max(0.f,(box[1]-float(top))/divisor),
            std::min(float(width),(box[2]-float(left))/divisor),
            std::min(float(height),(box[3]-float(top))/divisor)};
}
cv::Point2f NodeCenter(const Node &node) {
    return {node.bbox.x1+std::floor(node.bbox.Width()/2),node.bbox.y1+std::floor(node.bbox.Height()/2)};
}
std::string CleanFlowchartText(const std::string &text) {
    std::string result;for(const auto &word:TextWords(text)){if(!result.empty())result+=' ';result+=word;}return result;
}
std::vector<Node> PrepareFlowchartNodes(std::vector<Node> nodes) {
    std::stable_sort(nodes.begin(),nodes.end(),[](const Node &a,const Node &b){
        const double ay=(double(a.bbox.y1)+a.bbox.y2)/2,by=(double(b.bbox.y1)+b.bbox.y2)/2;
        return ay!=by?ay<by:(double(a.bbox.x1)+a.bbox.x2)<(double(b.bbox.x1)+b.bbox.x2);
    });
    for(size_t i=0;i<nodes.size();++i) {
        auto &node=nodes[i];node.id="n"+std::to_string(i);
        const int x=int(node.bbox.x1),y=int(node.bbox.y1),w=int(double(node.bbox.x2)-node.bbox.x1),h=int(double(node.bbox.y2)-node.bbox.y1);
        node.bbox={float(x),float(y),float(x+w),float(y+h)};
    }
    nodes.erase(std::remove_if(nodes.begin(),nodes.end(),[](const Node &node){return node.bbox.Width()<=0||node.bbox.Height()<=0;}),nodes.end());
    return nodes;
}
void AssignFlowchartWords(std::vector<Node> &nodes,const std::vector<TextLine> &words) {
    for(const auto &word:words) {
        const auto text=CleanFlowchartText(word.text);if(text.empty())continue;
        const float x=(word.bbox.x1+word.bbox.x2)/2,y=(word.bbox.y1+word.bbox.y2)/2;
        for(auto &node:nodes)if(inside({x,y},node.bbox,0)) {
            if(!node.text.empty())node.text+=' ';
            node.text+=text;break;
        }
    }
}
bool NeedsFlowchartInference(const Graph &graph) {
    if(graph.nodes.size()<2)return false;
    if(graph.edges.size()>=graph.nodes.size()-1)return false;
    const auto uncertain=std::count_if(graph.edges.begin(),graph.edges.end(),[](const Edge &edge){return edge.uncertain;});
    const bool success=!graph.edges.empty()&&double(graph.edges.size())/std::max<size_t>(1,graph.nodes.size()-1)>=.8&&double(uncertain)/graph.edges.size()<=.2;
    return !success;
}
cv::Point2f Polyline::First()const{return points.empty()?cv::Point2f{}:points.front();}
cv::Point2f Polyline::Last()const{return points.empty()?cv::Point2f{}:points.back();}
float Polyline::Length()const{float r=0;for(size_t i=1;i<points.size();++i)r+=dist(points[i-1],points[i]);return r;}
std::vector<Polyline> RecoverPolylines(const std::vector<std::array<float,4>>&lines,const std::vector<Node>&nodes,int w,int h){
    if(lines.empty()){return{};}
    float sh=std::max(1,std::min(w,h)),pad=std::max(2.f,float(std::nearbyint(double(sh)*.01))),col=std::max(3.f,sh*.02f),join=std::max(4.f,sh*.03f),minl=std::max(6.f,sh*.03f);std::vector<Segment>s;for(auto&x:lines){if(slen(x)<minl)continue;bool border=false;for(auto&n:nodes)if(inside({x[0],x[1]},n.bbox,pad)&&inside({x[2],x[3]},n.bbox,pad)){border=true;break;}if(!border)s.push_back(x);}if(s.empty())return{};std::vector<Segment>g[3];for(auto&x:s)g[sdir(x)].push_back(x);auto out=merge_axis(g[H],true,col,join);auto v=merge_axis(g[V],false,col,join);out.insert(out.end(),v.begin(),v.end());out.insert(out.end(),g[D].begin(),g[D].end());std::vector<std::vector<cv::Point2f>>p;for(auto&x:out)p.push_back({{x[0],x[1]},{x[2],x[3]}});auto in_node=[&](cv::Point2f q){for(auto&n:nodes)if(inside(q,n.bbox,-pad))return true;return false;};while(true){float best=join;int bi=-1,bj=-1,ei=0,ej=0;for(size_t i=0;i<p.size();++i)if(!p[i].empty())for(size_t j=i+1;j<p.size();++j)if(!p[j].empty())for(int a=0;a<2;++a)for(int b=0;b<2;++b){auto x=a?p[i].back():p[i].front(),y=b?p[j].back():p[j].front();float d=dist(x,y);if(d<best&&!in_node({float(std::floor((double(x.x)+y.x)/2)),float(std::floor((double(x.y)+y.y)/2))})){best=d;bi=i;bj=j;ei=a;ej=b;}}if(bi<0)break;auto a=p[bi],b=p[bj];if(!ei)std::reverse(a.begin(),a.end());if(ej)std::reverse(b.begin(),b.end());a.insert(a.end(),b.begin(),b.end());p[bi]=dedup(a);p[bj].clear();}std::vector<Polyline>r;for(auto&x:p){Polyline q;q.points=dedup(x);if(q.points.size()>1&&q.Length()>=minl)r.push_back(std::move(q));}return r;
}
Graph BuildGraphFromPolylines(const std::vector<Node>&nodes,const std::vector<Polyline>&pls,const std::vector<BBox>&heads,int w,int h,const LabelFn&label){
    Graph graph;graph.nodes=nodes;const int ax=axis(nodes);graph.direction=ax?"TD":"LR";if(nodes.empty())return graph;
    const float short_side=std::max(1,std::min(w,h));
    const float head_tol=std::max(12.f,short_side*.06f);
    const float snap_tol=std::max(15.f,short_side*.12f);
    struct HeadTarget{cv::Point2f center;const Node*target;};
    std::vector<HeadTarget>head_targets;
    // Match Python's _nearest_node_to_point exactly: the arrowhead target is
    // the node with the smallest distance to its bounding box.  A second
    // entry-face score can steal a head from the geometrically nearest node
    // at a junction and produces crossed/incorrect edges.
    for(const auto&box:heads){
        cv::Point2f center{(box.x1+box.x2)/2,(box.y1+box.y2)/2};
        float best_distance=1e30f;
        const Node*target=nearest(center,nodes,&best_distance);
        if(target&&best_distance<=head_tol)head_targets.push_back({center,target});
    }
    std::map<std::pair<std::string,std::string>,Edge>edges;std::vector<std::pair<std::string,std::string>>edge_order;
    auto crosses_node=[&](const Node&source,const Node&target){cv::Point2f a{NodeCenter(source).x,NodeCenter(source).y},b{NodeCenter(target).x,NodeCenter(target).y};for(const auto&node:nodes)if(node.id!=source.id&&node.id!=target.id&&line_box(a,b,node.bbox))return true;return false;};
    auto add=[&](const Node*source,const Node*target,const std::string&edge_kind,float confidence,bool uncertain=false){if(!source||!target||source->id==target->id)return;if(edge_kind!="loop"&&crosses_node(*source,*target))return;Edge edge{source->id,target->id,ArrowType::Solid,"",confidence,edge_kind,uncertain};if(label)edge.label=label(*source,*target,edge_kind);auto key=std::make_pair(source->id,target->id);auto it=edges.find(key);if(it==edges.end())edge_order.push_back(key);if(it==edges.end()||it->second.confidence<confidence)edges[key]=std::move(edge);};
    auto predecessor=[&](const Node&target){const Node*best=nullptr;float bd=1e30f;auto tc=cross(target,ax);for(const auto&node:nodes){if(node.id==target.id)continue;auto nc=cross(node,ax);if(std::min(tc.second.second,nc.second.second)-std::max(tc.second.first,nc.second.first)<=0||nc.first>=tc.first)continue;if(tc.first-nc.first<bd){bd=tc.first-nc.first;best=&node;}}return best;};
    auto point_segment_distance=[](cv::Point2f p,cv::Point2f a,cv::Point2f b){const float dx=b.x-a.x,dy=b.y-a.y,den=dx*dx+dy*dy;if(den==0)return dist(p,a);const float t=std::clamp(((p.x-a.x)*dx+(p.y-a.y)*dy)/den,0.f,1.f);return dist(p,{a.x+t*dx,a.y+t*dy});};
    auto source_along=[&](const Polyline&polyline,const std::set<std::string>&excluded){const Node*best=nullptr;float bd=snap_tol;for(const auto&node:nodes){if(excluded.count(node.id))continue;const float cx=NodeCenter(node).x,cy=NodeCenter(node).y;const std::array<cv::Point2f,4>ports{{{cx,node.bbox.y1},{cx,node.bbox.y2},{node.bbox.x1,cy},{node.bbox.x2,cy}}};for(auto port:ports)for(size_t i=1;i<polyline.points.size();++i){const float d=point_segment_distance(port,polyline.points[i-1],polyline.points[i]);if(d<bd){bd=d;best=&node;}}}return best;};
    struct Candidate{float distance;int head,polyline,near_end;cv::Point2f far;};
    std::vector<Candidate>candidates;
    for(int hi=0;hi<(int)head_targets.size();++hi)for(int pi=0;pi<(int)pls.size();++pi){const std::array<cv::Point2f,2>endpoints{{pls[pi].First(),pls[pi].Last()}};for(int near_end=0;near_end<2;++near_end){const auto near=endpoints[near_end],far=endpoints[1-near_end],head=head_targets[hi].center;const float dx=std::abs(near.x-head.x),dy=std::abs(near.y-head.y);float claim=1e30f;if(dy<=head_tol&&dx<=short_side*.25f)claim=dx;else if(dx<=head_tol&&dy<=short_side*.25f)claim=dy;else if(std::hypot(dx,dy)<=head_tol)claim=std::hypot(dx,dy);if(claim<1e30f)candidates.push_back({claim,hi,pi,near_end,far});}}
    std::stable_sort(candidates.begin(),candidates.end(),[](const auto&a,const auto&b){return a.distance<b.distance;});
    std::set<int>used_heads,used_polylines;
    std::vector<int> polyline_order;std::map<int,std::vector<std::pair<int,int>>> near_hits;
    for(const auto &candidate:candidates){
        if(!near_hits.count(candidate.polyline))polyline_order.push_back(candidate.polyline);
        auto &hits=near_hits[candidate.polyline];
        if(std::none_of(hits.begin(),hits.end(),[&](const auto &hit){return hit.first==candidate.near_end;}))hits.emplace_back(candidate.near_end,candidate.head);
    }
    for(const int pi:polyline_order){
        const auto &hits=near_hits[pi];if(hits.size()<2)continue;
        const int h0=hits[0].second,h1=hits[1].second;const Node *target0=head_targets[h0].target,*target1=head_targets[h1].target;
        if(target0->id==target1->id)continue;
        const Node *source=source_along(pls[pi],{target0->id,target1->id});if(!source)continue;
        add(source,target0,kind(*source,*target0,ax),.85f);add(source,target1,kind(*source,*target1,ax),.85f);
        used_heads.insert(h0);used_heads.insert(h1);used_polylines.insert(pi);
    }
    std::map<int,cv::Point2f>far_for_head;
    for(const auto&candidate:candidates)if(!used_heads.count(candidate.head)&&!used_polylines.count(candidate.polyline)){used_heads.insert(candidate.head);used_polylines.insert(candidate.polyline);far_for_head[candidate.head]=candidate.far;}
    for(int hi=0;hi<(int)head_targets.size();++hi){const Node*target=head_targets[hi].target,*source=nullptr;auto far=far_for_head.find(hi);if(far!=far_for_head.end()){float sd;source=nearest(far->second,nodes,&sd,&target->id);if(!source||sd>snap_tol)source=nullptr;}if(!source)source=predecessor(*target);if(source)add(source,target,kind(*source,*target,ax),.9f);}
    std::vector<const Node*>ordered;for(const auto&node:nodes)ordered.push_back(&node);std::stable_sort(ordered.begin(),ordered.end(),[&](const Node*a,const Node*b){return cross(*a,ax).first<cross(*b,ax).first;});
    for(size_t i=1;i<ordered.size();++i){const Node*source=ordered[i-1],*target=ordered[i];auto sc=cross(*source,ax),tc=cross(*target,ax);if(std::min(sc.second.second,tc.second.second)-std::max(sc.second.first,tc.second.first)<=0||edges.count({source->id,target->id})||edges.count({target->id,source->id}))continue;bool has_input=false;for(const auto&entry:edges)if(entry.second.to_node==target->id){has_input=true;break;}if(!has_input){auto key=std::make_pair(source->id,target->id);edge_order.push_back(key);edges[key]={source->id,target->id,ArrowType::Solid,label?label(*source,*target,"main"):std::string{},.55f,"main",true};}}
    for(const auto &key:edge_order)graph.edges.push_back(std::move(edges.at(key)));
    return graph;
}
void InferMissingConnections(Graph &graph) {
    std::set<std::string> connected;for(const auto &edge:graph.edges){connected.insert(edge.from_node);connected.insert(edge.to_node);}
    for(const auto &node:graph.nodes)if(!connected.count(node.id)){
        const auto center=NodeCenter(node);
        auto nearest_in_direction=[&](bool above){
            const Node *best=nullptr;double distance=200;
            for(const auto &candidate:graph.nodes){
                if(candidate.id==node.id)continue;
                const auto other=NodeCenter(candidate);
                if(above?other.y>=center.y:other.y<=center.y)continue;
                const double next=std::hypot(double(other.x)-center.x,double(other.y)-center.y);
                if(next<distance){distance=next;best=&candidate;}
            }
            return best;
        };
        if(const auto *above=nearest_in_direction(true))graph.edges.push_back({above->id,node.id,ArrowType::Solid,"",.5f});
        else if(const auto *below=nearest_in_direction(false))graph.edges.push_back({node.id,below->id,ArrowType::Solid,"",.5f});
    }
}
std::string SanitizeMermaidText(const std::string&in){std::string s;for(char c:in){if(c=='\r')continue;if(c=='\n')s+="<br/>";else if(c=='"')s+="\\\"";else s+=c;}return s;}
std::string Graph::ToMermaid()const{
    if(nodes.empty())return{};
    const std::set<std::string>valid_directions{"TD","LR","TB","RL","BT"};
    std::ostringstream out;out<<"%%{init: {\"flowchart\": {\"curve\":\"linear\",\"nodeSpacing\":35,\"rankSpacing\":45}}}%%\nflowchart "<<(valid_directions.count(direction)?direction:"TD")<<"\n";
    std::map<std::string,size_t>node_position;
    for(size_t i=0;i<nodes.size();++i){const auto&node=nodes[i];node_position[node.id]=i;out<<"    "<<nid(node);const auto text=SanitizeMermaidText(node.text);switch(node.shape){case NodeShape::Rounded:out<<"([\""<<text<<"\"])";break;case NodeShape::Diamond:out<<"{\""<<text<<"\"}";break;case NodeShape::Circle:out<<"((\""<<text<<"\"))";break;case NodeShape::Parallelogram:out<<"[/\""<<text<<"\"/]";break;case NodeShape::Hexagon:out<<"{{\""<<text<<"\"}}";break;case NodeShape::Trapezoid:out<<"[\\\""<<text<<"\"\\]";break;default:out<<"[\""<<text<<"\"]";}out<<"\n";}
    std::vector<const Edge*>ordered;for(const auto&edge:edges)ordered.push_back(&edge);
    auto kind_order=[](const std::string&kind){return kind=="main"?0:(kind=="branch"?1:2);};
    std::stable_sort(ordered.begin(),ordered.end(),[&](const Edge*a,const Edge*b){const auto ka=kind_order(a->kind),kb=kind_order(b->kind);if(ka!=kb)return ka<kb;return node_position[a->from_node]<node_position[b->from_node];});
    auto id=[&](const std::string&value){for(const auto&node:nodes)if(node.id==value)return nid(node);return std::string("node_")+value;};
    for(const Edge*edge:ordered){out<<"    "<<id(edge->from_node)<<" ";if(!edge->label.empty())out<<"-->|\""<<SanitizeMermaidText(edge->label)<<"\"| ";else{switch(edge->arrow_type){case ArrowType::Dashed:out<<"-.-> ";break;case ArrowType::Thick:out<<"==> ";break;case ArrowType::Dotted:out<<"-..-> ";break;default:out<<"--> ";}}out<<id(edge->to_node)<<"\n";}
    auto result=out.str();if(!result.empty()&&result.back()=='\n')result.pop_back();return result;
}
bool Graph::Validate(std::vector<std::string>*errors)const{std::vector<std::string>e;std::set<std::string>ids;for(auto&n:nodes)if(!ids.insert(n.id).second)e.push_back("duplicate node id");for(auto&x:edges)if(!ids.count(x.from_node)||!ids.count(x.to_node))e.push_back("edge references missing node");if(errors)*errors=e;return e.empty();}
bool ValidateFlowchartQuality(const Graph&graph,std::vector<std::string>*errors){
    std::vector<std::string>e;
    if(graph.nodes.size()<3)e.push_back("fewer than three nodes");
    if(graph.edges.size()*2<graph.nodes.size())e.push_back("edge-to-node ratio below 0.5");
    const size_t text_nodes=std::count_if(graph.nodes.begin(),graph.nodes.end(),[](const Node&node){return!node.text.empty();});
    if(text_nodes*2<graph.nodes.size())e.push_back("node text coverage below 0.5");

    if(errors)*errors=e;
    return e.empty();
}
bool ValidateMermaidSyntax(const std::string&code,std::vector<std::string>*errors){std::vector<std::string>e;std::istringstream in(code);std::string l;bool seen=false;while(std::getline(in,l)){while(!l.empty()&&std::isspace((unsigned char)l.front()))l.erase(l.begin());if(l.rfind("%%",0)==0)continue;if(!seen){if(l.rfind("flowchart ",0)!=0)e.push_back("missing flowchart declaration");seen=true;}if(std::count(l.begin(),l.end(),'"')%2)e.push_back("unbalanced quote");}if(code.empty())e.push_back("empty mermaid");if(errors)*errors=e;return e.empty();}
}
