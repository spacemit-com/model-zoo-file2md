#include "models/image_preprocess.hpp"
#include "input/image_pdf.hpp"
#include "input/pdfium_renderer.hpp"

#include <cstdint>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <fstream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
cv::Mat Pattern(int width, int height) {
  cv::Mat image(height, width, CV_8UC3);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c)
        image.at<cv::Vec3b>(y, x)[c] = (x * 37 + y * 19 + c * 73 + x * y * 11) % 256;
  return image;
}

uint64_t Hash(const cv::Mat &image) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (int y = 0; y < image.rows; ++y)
    for (int x = 0; x < image.cols * 3; ++x) {
      hash ^= image.ptr<uint8_t>(y)[x];
      hash *= UINT64_C(1099511628211);
    }
  return hash;
}
} // namespace

int main() {
  // Reference image input is JPEG/PDF/PDFium, including one-pixel axes and
  // portrait/landscape pages. A direct PNG path changes model input pixels.
  nlohmann::json pdf_cases;std::ifstream(FILE2MD_IMAGE_PDF_GOLDENS)>>pdf_cases;
  const auto temp=std::filesystem::temp_directory_path()/
      ("file2md-image-input-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(temp);
  struct Cleanup {std::filesystem::path p;~Cleanup(){std::filesystem::remove_all(p);}} cleanup{temp};
  for(const auto &test:pdf_cases.at("cases")) {
    const int width=test.at("width"),height=test.at("height");
    cv::Mat bgr;cv::cvtColor(Pattern(width,height),bgr,cv::COLOR_RGB2BGR);
    const auto image=temp/"input.png";cv::imwrite(image.string(),bgr);
    const auto pdf=file2md::PrepareReferenceImagePdf(image,temp,144);
    const auto pages=file2md::RenderPdfWithPdfium(pdf,144,0,0);
    if(pages.empty()) {
      std::cout<<"PDFium unavailable; image PDF rendering cases skipped\n";
      break;
    }
    if(pages.size()!=1 || pages[0].cols!=width || pages[0].rows!=height ||
       Hash(pages[0])!=test.at("expected_fnv1a64").get<uint64_t>())
      throw std::runtime_error("Image PDF pixels differ from installed Python: "+test.dump());
  }
  nlohmann::json rvv;std::ifstream(FILE2MD_RVV_RESIZE_GOLDENS)>>rvv;
  for(const auto &test:rvv.at("cases")) {
    const auto d=test.at("size").get<std::vector<int>>();
    if(Hash(file2md::ResizeRvvLinear(Pattern(d[0],d[1]),{d[2],d[3]}))!=test.at("hash").get<uint64_t>())
      throw std::runtime_error("RVV float32 resize differs from Python board: "+test.dump());
  }
  // Golden RGB byte hashes from Pillow 12.3.0 Image.resize(BICUBIC).
  // Include antialiasing, enlargement, identity, borders and one-pixel axes.
  struct Case { int width, height, out_width, out_height; uint64_t expected; };
  const Case cases[] = {
    {9, 7, 4, 3, UINT64_C(2962481065113545168)},
    {4, 3, 9, 7, UINT64_C(12575033421441264743)},
    {9, 7, 9, 7, UINT64_C(5713163913274229591)},
    {41, 33, 5, 4, UINT64_C(5436400552705185328)},
    {1, 7, 8, 3, UINT64_C(1968107874636739653)},
    {7, 1, 3, 8, UINT64_C(10795964621109740685)},
    {9, 7, 9, 3, UINT64_C(2861528261282845719)},
    {9, 7, 4, 7, UINT64_C(12170973639798269458)},
    {33, 41, 17, 800, UINT64_C(10754046508291842574)},
    {1191, 1684, 800, 800, UINT64_C(12588235837933485205)},
  };
  for (const auto &test : cases) {
    const auto source = Pattern(test.width, test.height);
    const auto actual = file2md::ResizeBicubicRgb(source, {test.out_width, test.out_height});
    if (Hash(actual) != test.expected) {
      std::cerr << "Pillow bicubic mismatch: " << test.width << "x" << test.height
                << " -> " << test.out_width << "x" << test.out_height << "\n";
      return 1;
    }
    // A cropped cv::Mat has a row stride larger than its pixel width.
    cv::Mat padded(test.height, test.width + 3, CV_8UC3);
    auto roi = padded(cv::Rect(1, 0, test.width, test.height));
    source.copyTo(roi);
    if (Hash(file2md::ResizeBicubicRgb(roi, {test.out_width, test.out_height})) != test.expected)
      throw std::runtime_error("strided RGB resize differs");
  }
  bool rejected = false;
  try { file2md::ResizeBicubicRgb(cv::Mat(), {800, 800}); }
  catch (const std::invalid_argument &) { rejected = true; }
  if (!rejected) throw std::runtime_error("empty input accepted");
  rejected = false;
  try { file2md::ResizeBicubicRgb(Pattern(2, 2), {0, 2}); }
  catch (const std::invalid_argument &) { rejected = true; }
  if (!rejected) throw std::runtime_error("invalid output size accepted");
  std::cout << "Pillow bicubic RGB golden cases passed\n";
}
