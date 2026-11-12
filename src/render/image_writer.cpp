#include "render/image_writer.hpp"
#include <array>
#include <cmath>
#include <dlfcn.h>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace file2md {
namespace {
struct Digests {
  using Fn=unsigned char *(*)(const unsigned char *,size_t,unsigned char *);
  void *handle=nullptr;Fn md5=nullptr,sha256=nullptr;
  Digests() {
    for(const char *name:{"libcrypto.so.3","libcrypto.so.1.1","libcrypto.so"}) {
      handle=dlopen(name,RTLD_NOW|RTLD_LOCAL);
      if(handle)break;
    }
    if(handle){md5=reinterpret_cast<Fn>(dlsym(handle,"MD5"));sha256=reinterpret_cast<Fn>(dlsym(handle,"SHA256"));}
  }
  ~Digests(){if(handle)dlclose(handle);}
};
std::string Hex(const unsigned char *data,size_t count,bool uppercase) {
  std::ostringstream s;if(uppercase)s<<std::uppercase;
  for(size_t i=0;i<count;++i)s<<std::hex<<std::setfill('0')<<std::setw(2)<<int(data[i]);
  return s.str();
}
} // namespace
std::string SaveInlineTableImages(const std::string &html,
                                 const std::filesystem::path &output_dir) {
  if(html.find("base64,")==std::string::npos)return html;
  static Digests digest;
  if(!digest.sha256)throw std::runtime_error("SHA-256 is unavailable for inline table images");
  // libstdc++'s regex executor recurses for every payload character. Real
  // table crops can contain megabytes of base64, so scan the same grammar
  // with constant stack space.
  const std::string prefix="src=\"data:image/",separator=";base64,";
  std::string result;size_t offset=0,search=0;
  while(true) {
    const auto start=html.find(prefix,search);
    if(start==std::string::npos)break;
    const auto subtype=start+prefix.size();search=subtype;
    const auto subtype_end=html.find_first_of(";\"/",subtype);
    if(subtype_end==std::string::npos || subtype_end==subtype ||
       html.compare(subtype_end,separator.size(),separator)!=0)continue;
    const auto payload=subtype_end+separator.size(),end=html.find('"',payload);
    if(end==std::string::npos || end==payload)continue;
    const auto uri=html.substr(start+5,end-start-5),encoded=html.substr(payload,end-payload);
    std::vector<unsigned char> bytes;
    unsigned bits=0;int count=0;bool valid=true;
    for(unsigned char c:encoded) {
      if(c=='=')break;
      if(c==' ' || c=='\r' || c=='\n' || c=='\t')continue;
      int value=c>='A'&&c<='Z'?c-'A':c>='a'&&c<='z'?c-'a'+26:
                c>='0'&&c<='9'?c-'0'+52:c=='+'?62:c=='/'?63:-1;
      if(value<0){valid=false;break;}
      bits=(bits<<6)|unsigned(value);count+=6;
      if(count>=8){count-=8;bytes.push_back(static_cast<unsigned char>(bits>>count));}
    }
    if(!valid || bytes.empty())continue;
    auto extension=html.substr(subtype,subtype_end-subtype);
    if(extension=="jpeg")extension="jpg";
    std::array<unsigned char,32> hash{};
    digest.sha256(reinterpret_cast<const unsigned char*>(uri.data()),uri.size(),hash.data());
    const auto name=Hex(hash.data(),hash.size(),false)+"."+extension;
    std::filesystem::create_directories(output_dir/"images");
    const auto path=output_dir/"images"/name;
    if(!std::filesystem::exists(path)) {
      std::ofstream output(path,std::ios::binary);
      output.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
      if(!output)throw std::runtime_error("Unable to write inline table image: "+path.string());
    }
    result.append(html,offset,start-offset);
    result+="src=\"images/"+name+"\"";
    offset=end+1;search=offset;
  }
  result.append(html,offset,std::string::npos);
  return result;
}
std::string WriteReferenceImage(const cv::Mat &rgb,const BBox &bbox,double scale,
                                int page_index,const std::string &kind,
                                const std::filesystem::path &output_dir) {
  static Digests digest;
  if(!digest.md5 || !digest.sha256)return {};
  const cv::Mat packed=rgb.isContinuous()?rgb:rgb.clone();
  std::array<unsigned char,32> hash{};
  digest.md5(packed.data,packed.total()*packed.elemSize(),hash.data());
  // The pipeline has already snapped these boxes to integral PDF points.
  // Recover those integers after float storage (e.g. 2460.99993), rather
  // than truncating a second time and moving a crop edge by one point.
  const int x0=int(std::llround(bbox.x1/scale)),y0=int(std::llround(bbox.y1/scale)),
            x1=int(std::llround(bbox.x2/scale)),y1=int(std::llround(bbox.y2/scale));
  if(x1<=x0 || y1<=y0)return {};
  const auto key=kind+"/"+Hex(hash.data(),16,true)+"_"+std::to_string(page_index)+"_"+
    std::to_string(x0)+"_"+std::to_string(y0)+"_"+std::to_string(x1)+"_"+std::to_string(y1);
  digest.sha256(reinterpret_cast<const unsigned char*>(key.data()),key.size(),hash.data());
  const auto name=Hex(hash.data(),32,false)+".jpg";
  // Pillow crop returns black outside the image. Keep the same crop extent.
  const int left=int(std::floor(x0*scale)),top=int(std::floor(y0*scale)),
            right=int(std::ceil(x1*scale)),bottom=int(std::ceil(y1*scale));
  cv::Mat crop(bottom-top,right-left,rgb.type(),cv::Scalar(0,0,0));
  const auto rect=cv::Rect(left,top,right-left,bottom-top)&cv::Rect(0,0,rgb.cols,rgb.rows);
  if(!rect.empty())rgb(rect).copyTo(crop(cv::Rect(rect.x-left,rect.y-top,rect.width,rect.height)));
  cv::Mat bgr;cv::cvtColor(crop,bgr,cv::COLOR_RGB2BGR);
  std::filesystem::create_directories(output_dir/"images");
  if(!cv::imwrite((output_dir/"images"/name).string(),bgr,{cv::IMWRITE_JPEG_QUALITY,75}))return {};
  return "images/"+name;
}
} // namespace file2md
