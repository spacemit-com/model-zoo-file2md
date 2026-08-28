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

namespace file2md {
namespace fs = std::filesystem;

namespace {
using Document = void *;
using Page = void *;
using Bitmap = void *;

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
} // namespace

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
  const float scale = dpi / 72.0f;
  std::vector<cv::Mat> pages;
  for (int index = start; index <= end; ++index) {
    PageGuard page{api, api->load_page(document.value, index)};
    if (!page.value)
      throw std::runtime_error("PDFium could not load page " +
                               std::to_string(index + 1));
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

} // namespace file2md
