#include "models/formula_model.hpp"
#include "runtime/onnx_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace fs=std::filesystem;

namespace {
std::vector<uint32_t> Utf8Codepoints(const std::string&s){
    std::vector<uint32_t> out;
    for(size_t i=0;i<s.size();){
        unsigned char c=s[i];uint32_t cp=0;size_t n=1;
        if(c<0x80)cp=c;
        else if((c&0xE0)==0xC0){cp=c&0x1F;n=2;}
        else if((c&0xF0)==0xE0){cp=c&0x0F;n=3;}
        else{cp=c&0x07;n=4;}
        for(size_t j=1;j<n&&i+j<s.size();++j)cp=(cp<<6)|(s[i+j]&0x3F);
        out.push_back(cp);i+=n;
    }return out;
}

std::unordered_map<uint32_t,unsigned char> ByteDecoder(){
    std::vector<int> bs,cs;
    for(int i=33;i<=126;++i)bs.push_back(i);
    for(int i=161;i<=172;++i)bs.push_back(i);
    for(int i=174;i<=255;++i)bs.push_back(i);
    cs=bs;int n=0;
    for(int b=0;b<256;++b)if(std::find(bs.begin(),bs.end(),b)==bs.end()){
        bs.push_back(b);cs.push_back(256+n++);
    }
    std::unordered_map<uint32_t,unsigned char> m;
    for(size_t i=0;i<bs.size();++i)m[cs[i]]=static_cast<unsigned char>(bs[i]);
    return m;
}

std::string TrimLatex(std::string value){
    while(!value.empty()&&std::isspace(static_cast<unsigned char>(value.back())))value.pop_back();
    size_t start=0;while(start<value.size()&&std::isspace(static_cast<unsigned char>(value[start])))++start;
    value=value.substr(start);
    while(!value.empty()&&value.back()=='\\')value.pop_back();
    return value;
}

bool UseMfrDecodeEp(){
    const char* value=std::getenv("FILE2MD_MFR_DECODE_EP");
    if(!value)return false;
    const std::string enabled=value;
    return enabled=="1"||enabled=="true"||enabled=="TRUE"||
           enabled=="yes"||enabled=="YES";
}

Ort::Value FloatView(Ort::Value& value){
    auto info=value.GetTensorTypeAndShapeInfo();auto shape=info.GetShape();
    return Ort::Value::CreateTensor<float>(CpuMemoryInfo(),value.GetTensorMutableData<float>(),
        info.GetElementCount(),shape.data(),shape.size());
}
}

struct FormulaModel::Impl{
    OnnxSession encoder,prefill;
    std::unique_ptr<OnnxSession> decode;
    std::unique_ptr<OnnxSession> batch_decode;
    fs::path decode_path;
    SpacemiT::File2MDProvider provider;
    int threads=0;
    std::vector<std::string> id_to_token;
    std::unordered_map<uint32_t,unsigned char> byte_decoder=ByteDecoder();
    int64_t bos=0,eos=2,pad=1;
    int layers=8;

    Impl(const fs::path&root,SpacemiT::File2MDProvider selected_provider,int selected_threads,int cpu_threads)
        :encoder((root/"encoder.onnx").string(),SpacemiT::File2MDProvider::kCpu,cpu_threads,GraphOptimizationLevel::ORT_ENABLE_BASIC),
         prefill((root/"decoder_prefill.onnx").string(),SpacemiT::File2MDProvider::kCpu,cpu_threads,GraphOptimizationLevel::ORT_ENABLE_BASIC),
         decode_path(root/"decoder_decode.onnx"),
         provider(UseMfrDecodeEp()?selected_provider:SpacemiT::File2MDProvider::kCpu),
         threads(UseMfrDecodeEp()?selected_threads:cpu_threads){
        // MinerU's parallel MFR path keeps the complete encoder/decoder chain
        // on CPU.  The quantized autoregressive decoder is sensitive to small
        // EP numerical drift, which can turn t/Y into unrelated glyphs while
        // still producing syntactically valid LaTeX.  Prefer the CPU decoder
        // for recognition quality; FILE2MD_MFR_DECODE_EP=1 is an explicit
        // opt-in for deployments that accept that accuracy trade-off.
        if(provider==SpacemiT::File2MDProvider::kCpu)decode=std::make_unique<OnnxSession>(decode_path.string(),provider,threads,GraphOptimizationLevel::ORT_ENABLE_BASIC);
        std::ifstream f(root/"tokenizer.json");nlohmann::json j;f>>j;
        const auto&vocab=j["model"]["vocab"];
        size_t max_id=0;for(auto it=vocab.begin();it!=vocab.end();++it)max_id=std::max(max_id,it.value().get<size_t>());
        id_to_token.resize(max_id+1);
        for(auto it=vocab.begin();it!=vocab.end();++it)id_to_token[it.value().get<size_t>()]=it.key();
        std::ifstream g(root/"generation_config.json");nlohmann::json cfg;g>>cfg;
        bos=cfg.value("bos_token_id",0);eos=cfg.value("eos_token_id",2);pad=cfg.value("pad_token_id",1);
        layers=static_cast<int>((prefill.OutputNames().size()-1)/4);
    }

    std::string DecodeTokens(const std::vector<int64_t>&ids){
        std::string raw;
        for(auto id:ids){
            if(id==bos||id==eos||id==pad||id<0||id>=static_cast<int64_t>(id_to_token.size()))continue;
            for(auto cp:Utf8Codepoints(id_to_token[id])){
                auto it=byte_decoder.find(cp);
                if(it!=byte_decoder.end())raw.push_back(static_cast<char>(it->second));
            }
        }return TrimLatex(raw);
    }
};

FormulaModel::FormulaModel(const std::string&model_root,SpacemiT::File2MDProvider provider,int threads,int cpu_threads)
 :impl_(std::make_unique<Impl>(fs::path(model_root)/"MFR/mfr_onnx/unimernet_hf_small_2503",provider,threads,cpu_threads)){}
FormulaModel::~FormulaModel()=default;

std::string FormulaModel::Predict(const cv::Mat&rgb,int max_tokens){
    if(rgb.empty())return {};
    cv::Mat gray;if(rgb.channels()==3)cv::cvtColor(rgb,gray,cv::COLOR_RGB2GRAY);else gray=rgb;
    double minv,maxv;cv::minMaxLoc(gray,&minv,&maxv);
    cv::Mat cropped=gray;
    if(maxv>minv){
        cv::Mat norm,binary;gray.convertTo(norm,CV_8U,255.0/(maxv-minv),-minv*255.0/(maxv-minv));
        cv::threshold(norm,binary,200,255,cv::THRESH_BINARY_INV);
        std::vector<cv::Point> points;cv::findNonZero(binary,points);
        if(!points.empty())cropped=gray(cv::boundingRect(points));
    }
    constexpr int H=192,W=672;
    float scale=std::min(H/static_cast<float>(cropped.rows),W/static_cast<float>(cropped.cols));
    int nh=std::max(1,int(cropped.rows*scale)),nw=std::max(1,int(cropped.cols*scale));
    cv::Mat resized,canvas=cv::Mat::zeros(H,W,CV_8U);cv::resize(cropped,resized,{nw,nh});
    resized.copyTo(canvas(cv::Rect((W-nw)/2,(H-nh)/2,nw,nh)));
    cv::Mat f32;canvas.convertTo(f32,CV_32F,1.0/(.1738*255.0),-.7931/.1738);
    std::vector<float> pixels(3*H*W);
    for(int c=0;c<3;++c)std::copy(f32.begin<float>(),f32.end<float>(),pixels.begin()+c*H*W);
    std::array<int64_t,4> image_shape{1,3,H,W};
    auto image_tensor=Ort::Value::CreateTensor<float>(CpuMemoryInfo(),pixels.data(),pixels.size(),image_shape.data(),4);
    const char*enc_in[]={"pixel_values"};const char*enc_out[]={"encoder_hidden_states"};
    auto enc=impl_->encoder.Get().Run(Ort::RunOptions{nullptr},enc_in,&image_tensor,1,enc_out,1);

    int64_t token=impl_->bos;std::array<int64_t,2> id_shape{1,1};
    auto id_tensor=Ort::Value::CreateTensor<int64_t>(CpuMemoryInfo(),&token,1,id_shape.data(),2);
    const char*pre_in[]={"input_ids","encoder_hidden_states"};
    std::array<Ort::Value,2> pre_values{std::move(id_tensor),FloatView(enc[0])};
    auto pre_names=impl_->prefill.OutputNames();std::vector<const char*> pre_out;
    for(auto&n:pre_names)pre_out.push_back(n.c_str());
    auto pre=impl_->prefill.Get().Run(Ort::RunOptions{nullptr},pre_in,pre_values.data(),2,pre_out.data(),pre_out.size());
    auto log_shape=pre[0].GetTensorTypeAndShapeInfo().GetShape();
    int vocab=static_cast<int>(log_shape.back());const float*logits=pre[0].GetTensorData<float>();
    token=std::max_element(logits,logits+vocab)-logits;
    std::vector<int64_t> generated;if(token!=impl_->eos)generated.push_back(token);
    std::vector<Ort::Value> self_k,self_v,cross_k,cross_v;
    for(int i=0;i<impl_->layers;++i){self_k.push_back(std::move(pre[1+i*4]));self_v.push_back(std::move(pre[2+i*4]));cross_k.push_back(std::move(pre[3+i*4]));cross_v.push_back(std::move(pre[4+i*4]));}
    std::unique_ptr<OnnxSession> transient_decode;OnnxSession*decode=impl_->decode?impl_->decode.get():impl_->batch_decode.get();if(!decode){transient_decode=std::make_unique<OnnxSession>(impl_->decode_path.string(),impl_->provider,impl_->threads,GraphOptimizationLevel::ORT_ENABLE_BASIC);decode=transient_decode.get();}
    auto decode_names=decode->InputNames();std::vector<const char*> decode_in;
    for(auto&n:decode_names)decode_in.push_back(n.c_str());
    auto decode_outputs=decode->OutputNames();std::vector<const char*> decode_out;
    for(auto&n:decode_outputs)decode_out.push_back(n.c_str());
    for(int step=1;step<max_tokens&&token!=impl_->eos;++step){
        auto id=Ort::Value::CreateTensor<int64_t>(CpuMemoryInfo(),&token,1,id_shape.data(),2);
        std::vector<Ort::Value> feed;feed.reserve(1+4*impl_->layers);feed.push_back(std::move(id));
        for(int i=0;i<impl_->layers;++i){feed.push_back(FloatView(self_k[i]));feed.push_back(FloatView(self_v[i]));feed.push_back(FloatView(cross_k[i]));feed.push_back(FloatView(cross_v[i]));}
        auto out=decode->Get().Run(Ort::RunOptions{nullptr},decode_in.data(),feed.data(),feed.size(),decode_out.data(),decode_out.size());
        auto shape=out[0].GetTensorTypeAndShapeInfo().GetShape();vocab=static_cast<int>(shape.back());logits=out[0].GetTensorData<float>();token=std::max_element(logits,logits+vocab)-logits;
        for(int i=0;i<impl_->layers;++i){self_k[i]=std::move(out[1+i*2]);self_v[i]=std::move(out[2+i*2]);}
        if(token!=impl_->eos)generated.push_back(token);
    }
    return impl_->DecodeTokens(generated);
}

std::vector<std::string> FormulaModel::PredictBatch(const std::vector<cv::Mat>&images,int max_tokens){
    std::vector<std::string> results;results.reserve(images.size());bool owns_batch_decode=false;
    if(!impl_->decode&&!impl_->batch_decode){impl_->batch_decode=std::make_unique<OnnxSession>(impl_->decode_path.string(),impl_->provider,impl_->threads,GraphOptimizationLevel::ORT_ENABLE_BASIC);owns_batch_decode=true;}
    try{for(const auto&image:images)results.push_back(Predict(image,max_tokens));}
    catch(...){if(owns_batch_decode)impl_->batch_decode.reset();throw;}
    if(owns_batch_decode)impl_->batch_decode.reset();
    return results;
}
}
