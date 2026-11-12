#include "input/image_pdf.hpp"
#include <array>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>

namespace file2md {
std::filesystem::path PrepareReferenceImagePdf(
    const std::filesystem::path &source,
    const std::filesystem::path &work_directory,int dpi) {
  if(dpi<=0)throw std::invalid_argument("Image PDF DPI must be positive");
  const auto image=cv::imread(source.string(),cv::IMREAD_COLOR);
  if(image.empty())throw std::runtime_error("Unable to read image: "+source.string());
  std::vector<unsigned char> jpeg;
  if(!cv::imencode(".jpg",image,jpeg,{cv::IMWRITE_JPEG_QUALITY,95,
        cv::IMWRITE_JPEG_SAMPLING_FACTOR,cv::IMWRITE_JPEG_SAMPLING_FACTOR_444}))
    throw std::runtime_error("Unable to encode image PDF");
  std::ostringstream size;size.imbue(std::locale::classic());
  size<<std::setprecision(17)<<image.cols*72.0/dpi<<" "<<image.rows*72.0/dpi;
  const auto dimensions=size.str();
  const auto separator=dimensions.find(' ');
  const auto content="q "+dimensions.substr(0,separator)+" 0 0 "+
      dimensions.substr(separator+1)+" 0 0 cm /image Do Q\n";
  std::filesystem::create_directories(work_directory);
  const auto target=work_directory/"image-input.pdf";
  std::ofstream pdf(target,std::ios::binary);pdf.imbue(std::locale::classic());
  pdf<<"%PDF-1.4\n";
  std::array<std::streamoff,6> offsets{};
  auto object=[&](int id,const std::string &body){offsets[id]=pdf.tellp();pdf<<id<<" 0 obj\n"<<body<<"\nendobj\n";};
  object(1,"<< /Type /Catalog /Pages 2 0 R >>");
  object(2,"<< /Type /Pages /Count 1 /Kids [3 0 R] >>");
  object(3,"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "+dimensions+
      "] /Resources << /XObject << /image 4 0 R >> >> /Contents 5 0 R >>");
  offsets[4]=pdf.tellp();
  pdf<<"4 0 obj\n<< /Type /XObject /Subtype /Image /Width "<<image.cols<<
      " /Height "<<image.rows<<" /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length "<<jpeg.size()<<" >>\nstream\n";
  pdf.write(reinterpret_cast<const char*>(jpeg.data()),jpeg.size());pdf<<"\nendstream\nendobj\n";
  object(5,"<< /Length "+std::to_string(content.size())+" >>\nstream\n"+content+"endstream");
  const auto xref=pdf.tellp();
  pdf<<"xref\n0 6\n0000000000 65535 f \n";
  for(size_t i=1;i<offsets.size();++i)pdf<<std::setfill('0')<<std::setw(10)<<offsets[i]<<" 00000 n \n";
  pdf<<"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";
  if(!pdf)throw std::runtime_error("Unable to write image PDF: "+target.string());
  return target;
}
}
