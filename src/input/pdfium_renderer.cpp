// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "input/pdfium_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <array>
#include <set>
#include <sstream>
#include <iomanip>

namespace file2md {
namespace fs = std::filesystem;

namespace {
using Document = void *;
using Page = void *;
using Bitmap = void *;
using TextPage = void *;
struct FloatRect { float left, top, right, bottom; };

struct PdfiumApi {
  void *handle = nullptr;
  void (*init)() = nullptr;
  void (*destroy)() = nullptr;
  Document (*load_document)(const char *, const char *) = nullptr;
  void (*close_document)(Document) = nullptr;
  int (*page_count)(Document) = nullptr;
  Page (*load_page)(Document, int) = nullptr;
  void (*close_page)(Page) = nullptr;
  float (*page_width)(Page) = nullptr;
  float (*page_height)(Page) = nullptr;
  Bitmap (*bitmap_create_ex)(int, int, int, void *, int) = nullptr;
  int (*bitmap_fill)(Bitmap, int, int, int, int, unsigned long) = nullptr;
  void (*bitmap_destroy)(Bitmap) = nullptr;
  void (*render)(Bitmap, Page, int, int, int, int, int, int) = nullptr;
  int (*page_bbox)(Page, FloatRect *) = nullptr;
  int (*page_rotation)(Page) = nullptr;
  TextPage (*text_load)(Page) = nullptr;
  void (*text_close)(TextPage) = nullptr;
  int (*text_count)(TextPage) = nullptr;
  unsigned int (*text_unicode)(TextPage, int) = nullptr;
  float (*text_angle)(TextPage, int) = nullptr;
  int (*text_loose_box)(TextPage, int, FloatRect *) = nullptr;
  int (*text_tight_box)(TextPage, int, double *, double *, double *, double *) = nullptr;
  unsigned long (*text_font)(TextPage, int, void *, unsigned long, int *) = nullptr;
  double (*text_font_size)(TextPage, int) = nullptr;
  int (*text_font_weight)(TextPage, int) = nullptr;
  int (*text_map_error)(TextPage, int) = nullptr;
  int (*text_bounded)(TextPage, double, double, double, double,
                      unsigned short *, int) = nullptr;
  int (*object_count)(Page) = nullptr;
  void *(*object_get)(Page, int) = nullptr;
  int (*object_type)(void *) = nullptr;
  int (*object_bounds)(void *, float *, float *, float *, float *) = nullptr;
  int (*form_count)(void *) = nullptr;
  void *(*form_get)(void *, int) = nullptr;

  ~PdfiumApi() {
    if (handle) {
      if (destroy)
        destroy();
      dlclose(handle);
    }
  }
};

template <typename T> bool LoadSymbol(void *handle, const char *name, T &out) {
  out = reinterpret_cast<T>(dlsym(handle, name));
  return out != nullptr;
}

std::unique_ptr<PdfiumApi> TryLoad(const std::string &path) {
  void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle)
    return {};
  auto api = std::make_unique<PdfiumApi>();
  api->handle = handle;
  const bool complete =
      LoadSymbol(handle, "FPDF_InitLibrary", api->init) &&
      LoadSymbol(handle, "FPDF_DestroyLibrary", api->destroy) &&
      LoadSymbol(handle, "FPDF_LoadDocument", api->load_document) &&
      LoadSymbol(handle, "FPDF_CloseDocument", api->close_document) &&
      LoadSymbol(handle, "FPDF_GetPageCount", api->page_count) &&
      LoadSymbol(handle, "FPDF_LoadPage", api->load_page) &&
      LoadSymbol(handle, "FPDF_ClosePage", api->close_page) &&
      LoadSymbol(handle, "FPDF_GetPageWidthF", api->page_width) &&
      LoadSymbol(handle, "FPDF_GetPageHeightF", api->page_height) &&
      LoadSymbol(handle, "FPDFBitmap_CreateEx", api->bitmap_create_ex) &&
      LoadSymbol(handle, "FPDFBitmap_FillRect", api->bitmap_fill) &&
      LoadSymbol(handle, "FPDFBitmap_Destroy", api->bitmap_destroy) &&
      LoadSymbol(handle, "FPDF_RenderPageBitmap", api->render);
  if (!complete)
    return {};
  LoadSymbol(handle, "FPDF_GetPageBoundingBox", api->page_bbox);
  LoadSymbol(handle, "FPDFPage_GetRotation", api->page_rotation);
  LoadSymbol(handle, "FPDFText_LoadPage", api->text_load);
  LoadSymbol(handle, "FPDFText_ClosePage", api->text_close);
  LoadSymbol(handle, "FPDFText_CountChars", api->text_count);
  LoadSymbol(handle, "FPDFText_GetUnicode", api->text_unicode);
  LoadSymbol(handle, "FPDFText_GetCharAngle", api->text_angle);
  LoadSymbol(handle, "FPDFText_GetLooseCharBox", api->text_loose_box);
  LoadSymbol(handle, "FPDFText_GetCharBox", api->text_tight_box);
  LoadSymbol(handle, "FPDFText_GetFontInfo", api->text_font);
  LoadSymbol(handle, "FPDFText_GetFontSize", api->text_font_size);
  LoadSymbol(handle, "FPDFText_GetFontWeight", api->text_font_weight);
  LoadSymbol(handle, "FPDFText_HasUnicodeMapError", api->text_map_error);
  LoadSymbol(handle, "FPDFText_GetBoundedText", api->text_bounded);
  LoadSymbol(handle, "FPDFPage_CountObjects", api->object_count);
  LoadSymbol(handle, "FPDFPage_GetObject", api->object_get);
  LoadSymbol(handle, "FPDFPageObj_GetType", api->object_type);
  LoadSymbol(handle, "FPDFPageObj_GetBounds", api->object_bounds);
  LoadSymbol(handle, "FPDFFormObj_CountObjects", api->form_count);
  LoadSymbol(handle, "FPDFFormObj_GetObject", api->form_get);
  api->init();
  return api;
}

PdfiumApi *GetPdfium() {
  static std::once_flag once;
  static std::unique_ptr<PdfiumApi> api;
  std::call_once(once, [] {
    std::vector<std::string> candidates;
    if (const char *configured = std::getenv("FILE2MD_PDFIUM_LIBRARY");
        configured && *configured)
      candidates.emplace_back(configured);
    // Normal distribution path: the third-party runtime cache.
    if (const char *thirdparty = std::getenv("FILE2MD_THIRDPARTY_DIR");
        thirdparty && *thirdparty)
      candidates.push_back((fs::path(thirdparty) / "libpdfium.so").string());
    if (const char *home = std::getenv("HOME"); home && *home)
      candidates.push_back((fs::path(home) / ".cache/file2md/thirdparty/libpdfium.so").string());
#ifdef FILE2MD_SYSTEM_PDFIUM_LIBRARY
    // Compatibility fallback for a system path discovered at build time.
    candidates.emplace_back(FILE2MD_SYSTEM_PDFIUM_LIBRARY);
#endif
    // Final compatibility fallback through the platform dynamic linker.
    candidates.emplace_back("libpdfium.so");
    for (const auto &candidate : candidates) {
      api = TryLoad(candidate);
      if (api)
        break;
    }
  });
  return api.get();
}

struct DocumentGuard {
  PdfiumApi *api;
  Document value;
  ~DocumentGuard() {
    if (value)
      api->close_document(value);
  }
};
struct PageGuard {
  PdfiumApi *api;
  Page value;
  ~PageGuard() {
    if (value)
      api->close_page(value);
  }
};
struct BitmapGuard {
  PdfiumApi *api;
  Bitmap value;
  ~BitmapGuard() {
    if (value)
      api->bitmap_destroy(value);
  }
};

std::string IgnoreInvalidUtf8(const std::string &value) {
  std::string result;
  for (size_t i = 0; i < value.size();) {
    const auto first = static_cast<unsigned char>(value[i]);
    const size_t count = first < 0x80 ? 1 :
        first >= 0xc2 && first <= 0xdf ? 2 :
        first >= 0xe0 && first <= 0xef ? 3 :
        first >= 0xf0 && first <= 0xf4 ? 4 : 0;
    bool valid = count && i + count <= value.size();
    for (size_t j = 1; valid && j < count; ++j) {
      const auto next = static_cast<unsigned char>(value[i+j]);
      valid = next >= 0x80 && next <= 0xbf;
    }
    if (valid && count >= 3) {
      const auto second = static_cast<unsigned char>(value[i+1]);
      valid = !((first == 0xe0 && second < 0xa0) ||
                (first == 0xed && second >= 0xa0) ||
                (first == 0xf0 && second < 0x90) ||
                (first == 0xf4 && second >= 0x90));
    }
    if (valid) { result.append(value, i, count); i += count; }
    else ++i;
  }
  return result;
}
} // namespace

std::vector<PdfClassificationSample> CollectPdfiumClassificationSamples(
    const fs::path &path, const std::vector<int> &indices) {
  auto *api = GetPdfium();
  if (!api || !api->text_load || !api->text_close || !api->text_count ||
      !api->text_unicode || !api->text_font || !api->text_map_error ||
      !api->text_bounded || !api->page_bbox || !api->object_count ||
      !api->object_get || !api->object_type || !api->object_bounds ||
      !api->form_count || !api->form_get) return {};
  DocumentGuard document{api, api->load_document(path.string().c_str(), nullptr)};
  if (!document.value) throw std::runtime_error("PDFium could not open classifier PDF");
  std::vector<PdfClassificationSample> samples;
  for (int index : indices) {
    PageGuard page{api, api->load_page(document.value, index)};
    if (!page.value) throw std::runtime_error("PDFium could not load classifier page");
    PdfClassificationSample sample;
    sample.index = index;
    sample.width = api->page_width(page.value);
    sample.height = api->page_height(page.value);
    FloatRect bounds{};
    if (!api->page_bbox(page.value, &bounds))
      throw std::runtime_error("PDFium classifier page bbox unavailable");
    struct TextGuard { PdfiumApi *api; TextPage value;
      ~TextGuard() { if (value) api->text_close(value); }
    } text{api, api->text_load(page.value)};
    if (!text.value) throw std::runtime_error("PDFium classifier text unavailable");
    sample.char_count = api->text_count(text.value);
    const int length = api->text_bounded(text.value, bounds.left, bounds.top,
        bounds.right, bounds.bottom, nullptr, 0);
    if (length > 0) {
      std::vector<unsigned short> utf16(static_cast<size_t>(length) + 1);
      api->text_bounded(text.value, bounds.left, bounds.top,
          bounds.right, bounds.bottom, utf16.data(), length);
      // pypdfium2 decodes all requested UTF-16 units with errors='ignore'.
      for (int i = 0; i < length; ++i) {
        uint32_t cp = utf16[i];
        if (cp >= 0xd800 && cp <= 0xdbff) {
          if (i + 1 >= length || utf16[i + 1] < 0xdc00 || utf16[i + 1] > 0xdfff)
            continue;
          cp = 0x10000 + ((cp - 0xd800) << 10) + (utf16[++i] - 0xdc00);
        } else if (cp >= 0xdc00 && cp <= 0xdfff) continue;
        sample.text.push_back(cp);
      }
    }
    for (int i = 0; i < sample.char_count; ++i) {
      const auto cp = api->text_unicode(text.value, i);
      if (cp == 0 || cp == 0xfffd ||
          (((cp < 32) || (cp >= 127 && cp <= 159)) && cp != 9 && cp != 10 && cp != 13) ||
          (cp >= 0xe000 && cp <= 0xf8ff)) ++sample.abnormal_chars;
      if (api->text_map_error(text.value, i)) ++sample.unicode_map_errors;
      int flags = 0;
      const auto size = api->text_font(text.value, i, nullptr, 0, &flags);
      if (size > 0) {
        std::vector<char> font(size);
        if (api->text_font(text.value, i, font.data(), size, &flags) > 0 && font[0]) {
          const auto name = IgnoreInvalidUtf8(font.data());
          if (!name.empty()) ++sample.font_counts[name];
        }
      }
    }
    double image_area = 0;
    const auto visit = [&](auto &&self, void *object, int depth) -> void {
      const int type = api->object_type(object);
      if (type == 3) {
        float l=0, b=0, r=0, t=0;
        if (api->object_bounds(object, &l, &b, &r, &t))
          image_area += std::max(0.0, double(r-l)) * std::max(0.0, double(t-b));
      } else if (type == 5 && depth < 2) {
        for (int i=0; i<api->form_count(object); ++i)
          if (auto *child = api->form_get(object, i)) self(self, child, depth+1);
      }
    };
    for (int i=0; i<api->object_count(page.value); ++i)
      if (auto *object = api->object_get(page.value, i)) visit(visit, object, 0);
    const double area = std::abs(double(bounds.right-bounds.left) * (bounds.top-bounds.bottom));
    sample.image_coverage = area > 0 ? std::min(1.0, image_area/area) : 0;
    samples.push_back(std::move(sample));
  }
  return samples;
}

std::vector<cv::Mat> RenderPdfWithPdfium(const fs::path &path, int dpi,
                                        int start, int end) {
  auto *api = GetPdfium();
  if (!api)
    return {};
  DocumentGuard document{api, api->load_document(path.string().c_str(), nullptr)};
  if (!document.value)
    throw std::runtime_error("PDFium could not open PDF: " + path.string());
  const int count = api->page_count(document.value);
  if (count <= 0)
    return {};
  start = std::max(0, start);
  end = end < 0 ? count - 1 : std::min(end, count - 1);
  std::vector<cv::Mat> pages;
  for (int index = start; index <= end; ++index) {
    PageGuard page{api, api->load_page(document.value, index)};
    if (!page.value)
      throw std::runtime_error("PDFium could not load page " +
                               std::to_string(index + 1));
    const double scale = std::min(dpi / 72.0,
        3500.0 / std::max(api->page_width(page.value), api->page_height(page.value)));
    const int width =
                  std::max(1, static_cast<int>(std::ceil(api->page_width(page.value) * scale))),
              height = std::max(
                  1, static_cast<int>(std::ceil(api->page_height(page.value) * scale)));
    cv::Mat bgr(height, width, CV_8UC3);
    // FPDFBitmap_BGR = 2. The default pypdfium2 path used by MinerU creates a
    // packed BGR bitmap, fills it white and enables annotation rendering.
    BitmapGuard bitmap{api, api->bitmap_create_ex(width, height, 2, bgr.data,
                                                   static_cast<int>(bgr.step))};
    if (!bitmap.value)
      throw std::runtime_error("PDFium bitmap allocation failed");
    api->bitmap_fill(bitmap.value, 0, 0, width, height, 0xFFFFFFFFUL);
    constexpr int kRenderAnnotations = 1;
    api->render(bitmap.value, page.value, 0, 0, width, height, 0,
                kRenderAnnotations);
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    pages.push_back(std::move(rgb));
  }
  return pages;
}

std::vector<PdfTextPage> ExtractPdfiumCharacters(const fs::path &path, int dpi,
                                               int start, int end, bool extract_text) {
  auto *api = GetPdfium();
  if (!api || !api->text_load || !api->text_close || !api->text_count ||
      !api->text_unicode || !api->text_angle || !api->text_loose_box ||
      !api->text_tight_box || !api->page_bbox || !api->page_rotation ||
      !api->text_font || !api->text_font_size || !api->text_font_weight) return {};
  DocumentGuard document{api, api->load_document(path.string().c_str(), nullptr)};
  if (!document.value) throw std::runtime_error("PDFium could not open PDF: " + path.string());
  start = std::max(0, start);
  const int count = api->page_count(document.value);
  end = end < 0 ? count - 1 : std::min(end, count - 1);
  std::vector<PdfTextPage> pages;
  for (int index = start; index <= end; ++index) {
    PageGuard page{api, api->load_page(document.value, index)};
    if (!page.value) throw std::runtime_error("PDFium could not load text page");
    PdfTextPage result;
    result.height = static_cast<int>(api->page_height(page.value));
    result.scale = std::min(dpi / 72.0,
        3500.0 / std::max(api->page_width(page.value), api->page_height(page.value)));
    // Scanned PDFs need the same pixel-to-point geometry but must never fill
    // detected OCR spans from native PDF characters.
    if(!extract_text) { pages.push_back(std::move(result)); continue; }
    struct TextGuard { PdfiumApi *api; TextPage value;
      ~TextGuard(){if(value)api->text_close(value);} } text{api, api->text_load(page.value)};
    if (!text.value) throw std::runtime_error("PDFium could not load text layer");
    FloatRect bounds{};
    if (!api->page_bbox(page.value, &bounds)) throw std::runtime_error("PDFium page bbox unavailable");
    const double width = std::ceil(std::abs(bounds.right - bounds.left));
    const double height = std::ceil(std::abs(bounds.top - bounds.bottom));
    const int rotation = api->page_rotation(page.value);
    result.char_count = api->text_count(text.value);
    std::vector<PdfTextChar> raw;
    for (int i = 0; i < result.char_count && result.char_count <= 65535; ++i) {
      PdfTextChar ch;
      ch.index = i;
      ch.codepoint = api->text_unicode(text.value, i);
      ch.rotation = api->text_angle(text.value, i);
      double l=0, r=0, b=0, t=0;
      if (ch.rotation == 0) {
        FloatRect rect{};
        if (!api->text_loose_box(text.value, i, &rect)) continue;
        l=rect.left; r=rect.right; b=rect.bottom; t=rect.top;
      } else if (!api->text_tight_box(text.value, i, &l, &r, &b, &t)) continue;
      double x0=std::min(l,r)-bounds.left, x1=std::max(l,r)-bounds.left;
      double y0=height-(std::max(t,b)-bounds.bottom), y1=height-(std::min(t,b)-bounds.bottom);
      switch (rotation) {
      case 1: ch.bbox={height-y1,x0,height-y0,x1}; break;
      case 2: ch.bbox={width-x1,height-y1,width-x0,height-y0}; break;
      case 3: ch.bbox={y0,width-x1,y1,width-x0}; break;
      default: ch.bbox={x0,y0,x1,y1};
      }
      std::array<char,256> font{}; int flags=0;
      api->text_font(text.value,i,font.data(),font.size(),&flags);
      std::ostringstream key;
      key << font.data() << ':' << flags << ':' << std::setprecision(17)
          << api->text_font_size(text.value,i) << ':' << api->text_font_weight(text.value,i);
      ch.font=key.str();
      raw.push_back(std::move(ch));
    }
    // pdftext first deduplicates words with the same font and rounded bbox.
    std::set<std::string> seen_words;
    for(size_t begin=0;begin<raw.size();) {
      size_t end_word=begin+1;
      while(end_word<raw.size() && raw[end_word-1].codepoint!=2 &&
            raw[end_word-1].codepoint!=10 && raw[end_word-1].codepoint!=32 &&
            raw[end_word].font==raw[end_word-1].font &&
            raw[end_word].rotation==raw[end_word-1].rotation) ++end_word;
      auto box=raw[begin].bbox;
      std::ostringstream key;
      for(size_t i=begin;i<end_word;++i) {
        box[0]=std::min(box[0],raw[i].bbox[0]);box[1]=std::min(box[1],raw[i].bbox[1]);
        box[2]=std::max(box[2],raw[i].bbox[2]);box[3]=std::max(box[3],raw[i].bbox[3]);
        key<<raw[i].codepoint<<',';
      }
      for(auto v:box) key<<std::nearbyint(v)<<',';
      key<<std::setprecision(17)<<raw[begin].rotation<<raw[begin].font;
      if(seen_words.insert(key.str()).second)
        result.chars.insert(result.chars.end(),raw.begin()+begin,raw.begin()+end_word);
      begin=end_word;
    }
    // Restore supplementary-plane characters before visible-char deduplication.
    std::vector<PdfTextChar> restored;
    std::set<int> consumed;
    for(auto ch:result.chars) {
      if(consumed.count(ch.index))continue;
      const auto cp=ch.codepoint;
      if(cp>=0xd800 && cp<=0xdbff && ch.index+1<result.char_count) {
        const uint32_t low=api->text_unicode(text.value,ch.index+1);
        if(low>=0xdc00 && low<=0xdfff){ch.codepoint=0x10000+((cp-0xd800)<<10)+(low-0xdc00);consumed.insert(ch.index+1);}
        else ch.codepoint=0xfffd;
      }else if(cp>=0xdc00 && cp<=0xdfff && ch.index>0) {
        const uint32_t high=api->text_unicode(text.value,ch.index-1);
        ch.codepoint=high>=0xd800 && high<=0xdbff?0x10000+((high-0xd800)<<10)+(cp-0xdc00):0xfffd;
      }
      restored.push_back(std::move(ch));
    }
    result.chars=std::move(restored);
    // MinerU also removes visible duplicates whose edges differ by <=1pt.
    std::vector<PdfTextChar> unique;
    for(auto &ch:result.chars) {
      bool duplicate=false;
      if(ch.codepoint!=32 && ch.codepoint!=10 && ch.codepoint!=13)
        for(const auto &prev:unique) {
          if(ch.codepoint!=prev.codepoint || ch.font!=prev.font || ch.rotation!=prev.rotation) continue;
          bool near=true;
          for(int k=0;k<4;++k) near=near && std::abs(ch.bbox[k]-prev.bbox[k])<=1.0;
          if(near){duplicate=true;break;}
        }
      if(!duplicate) unique.push_back(std::move(ch));
    }
    result.chars=std::move(unique);
    pages.push_back(std::move(result));
  }
  return pages;
}

} // namespace file2md
