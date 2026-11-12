#pragma once
#include "file2md_types.hpp"
#include "input/pdfium_renderer.hpp"
#include "models/ocr_model.hpp"

namespace file2md {
std::string ReconstructNativeText(const std::vector<PdfTextChar> &chars);
// Fill OCR-detected spans with the native PDF's characters, preserving scripts.
void FillNativeText(std::vector<TextLine> &spans, const PdfTextPage &page,
                    const cv::Mat &rgb, OcrModel &ocr);
void PrepareNativeText(std::vector<TextLine> &spans, const PdfTextPage &page,
                       const cv::Mat &rgb);
bool HasNativePostOcr(const DocumentIR &document);
std::vector<cv::Mat> NativePostOcrCrops(DocumentIR &document);
void ApplyNativePostOcrResults(DocumentIR &document,
    const std::vector<std::pair<std::string,float>> &values);
void RecognizeNativePostOcr(DocumentIR &document, OcrModel &ocr);
// Keep individual spans/lines until paragraph analysis and Markdown joining.
bool IsVerticalTextSpans(const std::vector<TextLine> &spans);
std::vector<TextLine> GroupTextSpans(std::vector<TextLine> spans);
std::vector<TextLine> GroupTextSpans(std::vector<TextLine> spans, bool vertical);
void AssembleTextParagraph(DocumentBlock &block, std::vector<TextLine> lines,
                           int page_width, bool classify_code = true);
void AssembleTextParagraph(DocumentBlock &block, std::vector<TextLine> lines,
    int page_width, bool classify_code, SpacemiT::File2MDProvider provider,
    int threads);
std::string RenderReferenceParagraph(const DocumentBlock &block);
void FinishReferenceParagraphs(DocumentIR &document);
void RemoveReferenceHeaderFooterDuplicates(DocumentIR &document);
} // namespace file2md
