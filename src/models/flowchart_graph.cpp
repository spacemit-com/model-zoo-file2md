#include "models/flowchart_graph.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace file2md::flowchart {
namespace {
using Segment=std::array<float,4>;
constexpr int H=0,V=1,D=2;
float dist(cv::Point2f a,cv::Point2f b){return std::hypot(a.x-b.x,a.y-b.y);}
float boxdist(cv::Point2f p,const BBox&b){float dx=std::max({b.x1-p.x,0.f,p.x-b.x2}),dy=std::max({b.y1-p.y,0.f,p.y-b.y2});return std::hypot(dx,dy);}
bool inside(cv::Point2f p,const BBox&b,float pad){return p.x>=b.x1-pad&&p.x<=b.x2+pad&&p.y>=b.y1-pad&&p.y<=b.y2+pad;}
float slen(const Segment&s){return std::hypot(s[2]-s[0],s[3]-s[1]);}
int sdir(const Segment&s){float a=std::atan2(std::abs(s[3]-s[1]),std::abs(s[2]-s[0]))*180.f/float(M_PI);return a<=18?H:(a>=72?V:D);}
std::vector<Segment> merge_axis(const std::vector<Segment>&in,bool horizontal,float perp_tol,float gap_tol){
    struct N{float p,lo,hi;}; std::vector<N>a;for(auto s:in){if(horizontal&&s[0]>s[2]){std::swap(s[0],s[2]);std::swap(s[1],s[3]);}if(!horizontal&&s[1]>s[3]){std::swap(s[0],s[2]);std::swap(s[1],s[3]);}a.push_back({horizontal?(s[1]+s[3])/2:(s[0]+s[2])/2,horizontal?s[0]:s[1],horizontal?s[2]:s[3]});}
    std::vector<bool>u(a.size());std::vector<Segment>out;for(size_t i=0;i<a.size();++i)if(!u[i]){u[i]=true;float p=a[i].p,lo=a[i].lo,hi=a[i].hi;bool changed=true;while(changed){changed=false;for(size_t j=0;j<a.size();++j)if(!u[j]&&std::abs(a[j].p-p)<=perp_tol&&std::min(hi,a[j].hi)-std::max(lo,a[j].lo)>=-gap_tol){u[j]=true;lo=std::min(lo,a[j].lo);hi=std::max(hi,a[j].hi);p=(p+a[j].p)/2;changed=true;}}if(horizontal)out.push_back({lo,p,hi,p});else out.push_back({p,lo,p,hi});}return out;
}
std::vector<cv::Point2f> dedup(const std::vector<cv::Point2f>&p){std::vector<cv::Point2f>o;for(auto q:p)if(o.empty()||dist(o.back(),q)>1e-3f)o.push_back(q);return o;}
bool line_box(cv::Point2f a,cv::Point2f b,const BBox&r){float dx=b.x-a.x,dy=b.y-a.y,t0=0,t1=1,P[4]={-dx,dx,-dy,dy},Q[4]={a.x-r.x1,r.x2-a.x,a.y-r.y1,r.y2-a.y};for(int i=0;i<4;++i){if(std::abs(P[i])<1e-8){if(Q[i]<0)return false;}else{float t=Q[i]/P[i];if(P[i]<0)t0=std::max(t0,t);else t1=std::min(t1,t);if(t0>t1)return false;}}return true;}
const Node* nearest(cv::Point2f p,const std::vector<Node>&ns,float*od=nullptr,const std::string*exclude=nullptr){const Node*b=nullptr;float d=1e30f;for(auto&n:ns){if(exclude&&n.id==*exclude)continue;float v=boxdist(p,n.bbox);if(v<d){d=v;b=&n;}}if(od)*od=d;return b;}
int axis(const std::vector<Node>&ns){if(ns.size()<2)return 1;float minx=1e30f,maxx=-1e30f,miny=1e30f,maxy=-1e30f;for(auto&n:ns){float x=(n.bbox.x1+n.bbox.x2)/2,y=(n.bbox.y1+n.bbox.y2)/2;minx=std::min(minx,x);maxx=std::max(maxx,x);miny=std::min(miny,y);maxy=std::max(maxy,y);}return maxy-miny>=maxx-minx?1:0;}
std::pair<float,std::pair<float,float>> cross(const Node&n,int ax){return ax?std::make_pair((n.bbox.y1+n.bbox.y2)/2,std::make_pair(n.bbox.x1,n.bbox.x2)):std::make_pair((n.bbox.x1+n.bbox.x2)/2,std::make_pair(n.bbox.y1,n.bbox.y2));}
std::string nid(const Node&n){std::string s;for(unsigned char c:n.id)if(std::isalnum(c))s.push_back(char(c));return s.empty()?"node":"node_"+s;}
std::string kind(const Node&s,const Node&t,int ax){if(cross(t,ax).first<cross(s,ax).first-5)return "loop";if(s.shape==NodeShape::Diamond){float off=ax?std::abs((s.bbox.x1+s.bbox.x2-t.bbox.x1-t.bbox.x2)/2):std::abs((s.bbox.y1+s.bbox.y2-t.bbox.y1-t.bbox.y2)/2);float span=ax?s.bbox.Width():s.bbox.Height();if(off>span*.4f)return "branch";}return "main";}
}
cv::Point2f Polyline::First()const{return points.empty()?cv::Point2f{}:points.front();}
cv::Point2f Polyline::Last()const{return points.empty()?cv::Point2f{}:points.back();}
float Polyline::Length()const{float r=0;for(size_t i=1;i<points.size();++i)r+=dist(points[i-1],points[i]);return r;}
std::vector<Polyline> RecoverPolylines(const std::vector<std::array<float,4>>&lines,const std::vector<Node>&nodes,int w,int h){
    if(lines.empty()){return{};}
    float sh=std::max(1,std::min(w,h)),pad=std::max(2.f,sh*.01f),col=std::max(3.f,sh*.02f),join=std::max(4.f,sh*.03f),minl=std::max(6.f,sh*.03f);std::vector<Segment>s;for(auto&x:lines){if(slen(x)<minl)continue;bool border=false;for(auto&n:nodes)if(inside({x[0],x[1]},n.bbox,pad)&&inside({x[2],x[3]},n.bbox,pad)){border=true;break;}if(!border)s.push_back(x);}if(s.empty())return{};std::vector<Segment>g[3];for(auto&x:s)g[sdir(x)].push_back(x);auto out=merge_axis(g[H],true,col,join);auto v=merge_axis(g[V],false,col,join);out.insert(out.end(),v.begin(),v.end());out.insert(out.end(),g[D].begin(),g[D].end());std::vector<std::vector<cv::Point2f>>p;for(auto&x:out)p.push_back({{x[0],x[1]},{x[2],x[3]}});auto in_node=[&](cv::Point2f q){for(auto&n:nodes)if(inside(q,n.bbox,-pad))return true;return false;};while(true){float best=join;int bi=-1,bj=-1,ei=0,ej=0;for(size_t i=0;i<p.size();++i)if(!p[i].empty())for(size_t j=i+1;j<p.size();++j)if(!p[j].empty())for(int a=0;a<2;++a)for(int b=0;b<2;++b){auto x=a?p[i].back():p[i].front(),y=b?p[j].back():p[j].front();float d=dist(x,y);if(d<best&&!in_node((x+y)*.5f)){best=d;bi=i;bj=j;ei=a;ej=b;}}if(bi<0)break;auto a=p[bi],b=p[bj];if(!ei)std::reverse(a.begin(),a.end());if(ej)std::reverse(b.begin(),b.end());a.insert(a.end(),b.begin(),b.end());p[bi]=dedup(a);p[bj].clear();}std::vector<Polyline>r;for(auto&x:p){Polyline q;q.points=dedup(x);if(q.points.size()>1&&q.Length()>=minl)r.push_back(std::move(q));}return r;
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
    std::map<std::pair<std::string,std::string>,Edge>edges;
    auto crosses_node=[&](const Node&source,const Node&target){cv::Point2f a{(source.bbox.x1+source.bbox.x2)/2,(source.bbox.y1+source.bbox.y2)/2},b{(target.bbox.x1+target.bbox.x2)/2,(target.bbox.y1+target.bbox.y2)/2};for(const auto&node:nodes)if(node.id!=source.id&&node.id!=target.id&&line_box(a,b,node.bbox))return true;return false;};
    auto add=[&](const Node*source,const Node*target,const std::string&edge_kind,float confidence,bool uncertain=false){if(!source||!target||source->id==target->id)return;if(edge_kind!="loop"&&crosses_node(*source,*target))return;Edge edge{source->id,target->id,ArrowType::Solid,"",confidence,edge_kind,uncertain};if(label)edge.label=label(*source,*target,edge_kind);auto key=std::make_pair(source->id,target->id);auto it=edges.find(key);if(it==edges.end()||it->second.confidence<confidence)edges[key]=std::move(edge);};
    auto predecessor=[&](const Node&target){const Node*best=nullptr;float bd=1e30f;auto tc=cross(target,ax);for(const auto&node:nodes){if(node.id==target.id)continue;auto nc=cross(node,ax);if(std::min(tc.second.second,nc.second.second)-std::max(tc.second.first,nc.second.first)<=0||nc.first>=tc.first)continue;if(tc.first-nc.first<bd){bd=tc.first-nc.first;best=&node;}}return best;};
    auto point_segment_distance=[](cv::Point2f p,cv::Point2f a,cv::Point2f b){const float dx=b.x-a.x,dy=b.y-a.y,den=dx*dx+dy*dy;if(den==0)return dist(p,a);const float t=std::clamp(((p.x-a.x)*dx+(p.y-a.y)*dy)/den,0.f,1.f);return dist(p,{a.x+t*dx,a.y+t*dy});};
    auto source_along=[&](const Polyline&polyline,const std::set<std::string>&excluded){const Node*best=nullptr;float bd=snap_tol;for(const auto&node:nodes){if(excluded.count(node.id))continue;const float cx=(node.bbox.x1+node.bbox.x2)/2,cy=(node.bbox.y1+node.bbox.y2)/2;const std::array<cv::Point2f,4>ports{{{cx,node.bbox.y1},{cx,node.bbox.y2},{node.bbox.x1,cy},{node.bbox.x2,cy}}};for(auto port:ports)for(size_t i=1;i<polyline.points.size();++i){const float d=point_segment_distance(port,polyline.points[i-1],polyline.points[i]);if(d<bd){bd=d;best=&node;}}}return best;};
    struct Candidate{float distance;int head,polyline,near_end;cv::Point2f far;};
    std::vector<Candidate>candidates;
    for(int hi=0;hi<(int)head_targets.size();++hi)for(int pi=0;pi<(int)pls.size();++pi){const std::array<cv::Point2f,2>endpoints{{pls[pi].First(),pls[pi].Last()}};for(int near_end=0;near_end<2;++near_end){const auto near=endpoints[near_end],far=endpoints[1-near_end],head=head_targets[hi].center;const float dx=std::abs(near.x-head.x),dy=std::abs(near.y-head.y);float claim=1e30f;if(dy<=head_tol&&dx<=short_side*.25f)claim=dx;else if(dx<=head_tol&&dy<=short_side*.25f)claim=dy;else if(std::hypot(dx,dy)<=head_tol)claim=std::hypot(dx,dy);if(claim<1e30f)candidates.push_back({claim,hi,pi,near_end,far});}}
    std::sort(candidates.begin(),candidates.end(),[](const auto&a,const auto&b){return a.distance<b.distance;});
    std::set<int>used_heads,used_polylines;
    for(int pi=0;pi<(int)pls.size();++pi){std::array<int,2>best_head{{-1,-1}};for(const auto&candidate:candidates)if(candidate.polyline==pi&&best_head[candidate.near_end]<0)best_head[candidate.near_end]=candidate.head;if(best_head[0]<0||best_head[1]<0)continue;const Node*target0=head_targets[best_head[0]].target,*target1=head_targets[best_head[1]].target;if(target0->id==target1->id)continue;std::set<std::string>excluded{target0->id,target1->id};const Node*source=source_along(pls[pi],excluded);if(!source)continue;add(source,target0,kind(*source,*target0,ax),.85f);add(source,target1,kind(*source,*target1,ax),.85f);used_heads.insert(best_head[0]);used_heads.insert(best_head[1]);used_polylines.insert(pi);}
    std::map<int,cv::Point2f>far_for_head;
    for(const auto&candidate:candidates)if(!used_heads.count(candidate.head)&&!used_polylines.count(candidate.polyline)){used_heads.insert(candidate.head);used_polylines.insert(candidate.polyline);far_for_head[candidate.head]=candidate.far;}
    for(int hi=0;hi<(int)head_targets.size();++hi){const Node*target=head_targets[hi].target,*source=nullptr;auto far=far_for_head.find(hi);if(far!=far_for_head.end()){float sd;source=nearest(far->second,nodes,&sd,&target->id);if(!source||sd>snap_tol)source=nullptr;}if(!source)source=predecessor(*target);if(source)add(source,target,kind(*source,*target,ax),.9f);}
    std::vector<const Node*>ordered;for(const auto&node:nodes)ordered.push_back(&node);std::stable_sort(ordered.begin(),ordered.end(),[&](const Node*a,const Node*b){return cross(*a,ax).first<cross(*b,ax).first;});
    for(size_t i=1;i<ordered.size();++i){const Node*source=ordered[i-1],*target=ordered[i];auto sc=cross(*source,ax),tc=cross(*target,ax);if(std::min(sc.second.second,tc.second.second)-std::max(sc.second.first,tc.second.first)<=0||edges.count({source->id,target->id})||edges.count({target->id,source->id}))continue;bool has_input=false;for(const auto&entry:edges)if(entry.second.to_node==target->id){has_input=true;break;}if(!has_input)add(source,target,"main",.55f,true);}
    // A loop branch can be represented by a side polyline whose arrowhead is
    // missed or whose line is split by OCR/model noise.  Python's topology
    // parser recovers this from the diamond's N label.  Mirror that narrow
    // semantic fallback here: only diamonds with an existing Y out-edge are
    // eligible, and a candidate is accepted only when the label callback
    // independently sees an N near the loop anchor.  The first diamond uses
    // its upstream main-chain node as the anchor; subsequent decisions in a
    // flow reuse that same anchor (the common retry/input node), matching the
    // usual flowchart convention without adding unconditional edges.
    const Node*loop_anchor=nullptr;
    for(const auto&entry:edges)if(entry.second.kind=="loop"&&!entry.second.label.empty()&&entry.second.label=="N"){
        for(const auto&node:nodes)if(node.id==entry.second.to_node){loop_anchor=&node;break;}
        if(loop_anchor)break;
    }
    std::vector<const Node*>diamonds;
    for(const auto&node:nodes)if(node.shape==NodeShape::Diamond)diamonds.push_back(&node);
    std::stable_sort(diamonds.begin(),diamonds.end(),[&](const Node*a,const Node*b){return cross(*a,ax).first<cross(*b,ax).first;});
    for(const Node*diamond:diamonds){
        bool has_y=false,has_n=false;int outgoing=0;
        for(const auto&entry:edges)if(entry.second.from_node==diamond->id){
            ++outgoing;
            if(entry.second.label=="Y")has_y=true;
            if(entry.second.label=="N")has_n=true;
        }
        // If an explicit N edge was already recovered (the normal branch
        // case), there is no missing loop to infer.  This prevents a diamond
        // such as n4 in the identity chart from acquiring a spurious retry
        // edge merely because its branch label is also "N".
        // A decision with two observed exits already has its branch topology;
        // only a single observed exit is eligible for a missing retry loop.
        if(!has_y||has_n||outgoing>1)continue;
        const Node*target=loop_anchor;
        if(!target||target->id==diamond->id){target=predecessor(*diamond);}
        if(!target||target->id==diamond->id||edges.count({diamond->id,target->id}))continue;
        std::string loop_label=label?label(*diamond,*target,"loop"):std::string{};
        if(loop_label!="N")continue;
        add(diamond,target,"loop",.82f);
        if(!loop_anchor)loop_anchor=target;
    }
    // A diamond with an explicit N branch to a separate output is not a
    // retry loop.  Geometry can occasionally classify that branch as a loop
    // when the connector bends around another node; prefer the explicit
    // branch target and discard only the contradictory loop edge.
    for(const Node*diamond:diamonds){
        bool explicit_n=false;
        for(const auto&entry:edges)if(entry.second.from_node==diamond->id&&entry.second.label=="N"&&entry.second.kind!="loop"){
            explicit_n=true;break;
        }
        if(!explicit_n)continue;
        for(auto it=edges.begin();it!=edges.end();){
            if(it->second.from_node==diamond->id&&it->second.kind=="loop"&&it->second.label=="N")it=edges.erase(it);else ++it;
        }
    }
    for(auto&entry:edges)graph.edges.push_back(std::move(entry.second));
    return graph;
}
void InferMissingConnections(Graph&g){std::set<std::string>c;for(auto&e:g.edges){c.insert(e.from_node);c.insert(e.to_node);}for(auto&n:g.nodes)if(!c.count(n.id)){const Node*b=nullptr;float d0=1e30f;for(auto&m:g.nodes)if(m.id!=n.id&&m.bbox.y2<=n.bbox.y1){float d=std::hypot((m.bbox.x1+m.bbox.x2-n.bbox.x1-n.bbox.x2)/2,m.bbox.y2-n.bbox.y1);if(d<d0){d0=d;b=&m;}}if(b)g.edges.push_back({b->id,n.id,ArrowType::Solid,"",.5f,"main",true});}}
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
    return out.str();
}
bool Graph::Validate(std::vector<std::string>*errors)const{std::vector<std::string>e;std::set<std::string>ids;for(auto&n:nodes)if(!ids.insert(n.id).second)e.push_back("duplicate node id");for(auto&x:edges)if(!ids.count(x.from_node)||!ids.count(x.to_node))e.push_back("edge references missing node");if(errors)*errors=e;return e.empty();}
bool ValidateFlowchartQuality(const Graph&graph,std::vector<std::string>*errors){
    std::vector<std::string>e;
    if(graph.nodes.size()<3)e.push_back("fewer than three nodes");
    if(graph.edges.size()*2<graph.nodes.size())e.push_back("edge-to-node ratio below 0.5");
    const size_t text_nodes=std::count_if(graph.nodes.begin(),graph.nodes.end(),[](const Node&node){return!node.text.empty();});
    if(text_nodes*2<graph.nodes.size())e.push_back("node text coverage below 0.5");

    std::map<std::string,std::set<std::string>>adjacency;
    for(const auto&node:graph.nodes)adjacency[node.id];
    for(const auto&edge:graph.edges){
        if(!adjacency.count(edge.from_node)||!adjacency.count(edge.to_node))continue;
        adjacency[edge.from_node].insert(edge.to_node);
        adjacency[edge.to_node].insert(edge.from_node);
    }
    size_t largest_component=0;
    std::set<std::string>visited;
    for(const auto&entry:adjacency){
        if(visited.count(entry.first))continue;
        std::vector<std::string>pending{entry.first};
        visited.insert(entry.first);
        size_t component_size=0;
        while(!pending.empty()){
            const auto current=std::move(pending.back());pending.pop_back();++component_size;
            for(const auto&next:adjacency[current])if(visited.insert(next).second)pending.push_back(next);
        }
        largest_component=std::max(largest_component,component_size);
    }
    if(!graph.nodes.empty()&&largest_component*5<graph.nodes.size()*4)e.push_back("largest connected component covers less than 0.8 of nodes");
    if(errors)*errors=e;
    return e.empty();
}
bool ValidateMermaidSyntax(const std::string&code,std::vector<std::string>*errors){std::vector<std::string>e;std::istringstream in(code);std::string l;bool seen=false;while(std::getline(in,l)){while(!l.empty()&&std::isspace((unsigned char)l.front()))l.erase(l.begin());if(l.rfind("%%",0)==0)continue;if(!seen){if(l.rfind("flowchart ",0)!=0)e.push_back("missing flowchart declaration");seen=true;}if(std::count(l.begin(),l.end(),'"')%2)e.push_back("unbalanced quote");}if(code.empty())e.push_back("empty mermaid");if(errors)*errors=e;return e.empty();}
}
