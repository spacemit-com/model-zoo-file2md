#pragma once
#include "file2md_service.h"
#include "file2md_types.hpp"
#include "input/pdfium_renderer.hpp"
#include <atomic>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>
namespace file2md {
class DocumentPipeline {
public:
  explicit DocumentPipeline(const SpacemiT::File2MDConfig &config);
  ~DocumentPipeline();
  bool Preload(const SpacemiT::ConvertOptions &options,
               const ModelLoadFn &model_load, std::string *error);
  bool AreModelsReady() const;
  std::vector<SpacemiT::ModelState> GetModelStates() const;
  void FinalizeNativeText(DocumentIR &document,
                          const SpacemiT::ConvertOptions &options,
                          const ModelLoadFn &model_load = {});
  DocumentIR
  Run(const std::vector<cv::Mat> &pages,
      const SpacemiT::ConvertOptions &options,
      const std::filesystem::path &output_dir,
      const PipelineProgressFn &progress, const LogFn &log = {},
      const ModelLoadFn &model_load = {},
      std::atomic<bool> *cancelled = nullptr, int page_offset = 0,
      const std::vector<std::vector<TextLine>> *text_layers = nullptr,
      const std::vector<cv::Mat> *formula_pages = nullptr,
      bool presentation = false,
      bool region_ocr = false,
      const std::vector<PdfTextPage> *native_text_pages = nullptr,
      bool reference_ocr = false);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
std::vector<cv::Mat> RenderPdf(const std::filesystem::path &path, int dpi,
                               int start, int end);
int GetPdfPageCount(const std::filesystem::path &path);
DocumentIR ExtractPdfText(const std::filesystem::path &path, int start, int end,
                          const PageProgressFn &progress = {});
std::vector<std::vector<TextLine>>
ExtractPdfTextLines(const std::filesystem::path &path, int dpi, int start,
                    int end);
std::vector<std::vector<TextLine>>
ExtractPdfTextLinesStructured(const std::filesystem::path &path, int dpi,
                              int start, int end);
void RestoreFrontMatterFields(PageIR &page,
                              const std::vector<TextLine> &lines);
void FinalizePageBlocks(PageIR &page);
void OptimizeReferenceFormulaNumbers(PageIR &page);
std::filesystem::path ConvertOfficeToPdf(const std::filesystem::path &path,
                                         const std::filesystem::path &work_dir);
} // namespace file2md
