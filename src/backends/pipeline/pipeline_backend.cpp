// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "backends/pipeline/pipeline_backend.hpp"
#include "input/direct_converter.hpp"
#include "input/input_resolver.hpp"
#include "input/pdf_classifier.hpp"
#include "input/pdfium_renderer.hpp"
#include "input/image_pdf.hpp"
#if defined(FILE2MD_ENABLE_WEB_CONVERTER)
#include "input/web_converter.hpp"
#endif
#include "pipeline/document_pipeline.hpp"
#include "pipeline/document_postprocessor.hpp"
#include "render/markdown_renderer.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <regex>
#include <unordered_map>

namespace file2md {
namespace fs = std::filesystem;

namespace {

std::string RequestId() {
  const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
  return "req_" + std::to_string(now);
}

void Write(const fs::path &path, const std::string &value) {
  fs::create_directories(path.parent_path());
  std::ofstream output(path, std::ios::binary);
  output << value;
}

bool DiscardedType(const std::string &type) {
  return type == "header" || type == "footer" || type == "page_number" ||
         type == "page_footnote" || type == "aside_text";
}

std::string ContentType(const DocumentBlock &block) {
  if (DiscardedType(block.type))
    return block.type;
  if (block.type == "table")
    return "table";
  if (block.type == "chart" && !block.mermaid.empty())
    return "mermaid";
  if (block.type == "chart")
    return "chart";
  if (!block.mermaid.empty())
    return "mermaid";
  if (!block.table_markdown.empty())
    return "table";
  if (!block.latex.empty())
    return "equation";
  if (!block.image_path.empty())
    return "image";
  return "text";
}

nlohmann::json BlockJson(const DocumentBlock &block) {
  nlohmann::json value = {
      {"type", ContentType(block)},
      {"layout_type", block.type},
      {"bbox", {block.bbox.x1, block.bbox.y1, block.bbox.x2, block.bbox.y2}},
      {"order", block.order},
      {"text", block.text},
      {"latex", block.latex},
      {"formula_number", block.formula_number},
      {"table", block.table_markdown},
      {"mermaid", block.mermaid},
      {"image_path", block.image_path},
      {"heading_level", block.heading_level},
      {"cross_page", block.cross_page}};
  if(block.type=="algorithm") {
    value["sub_type"]=block.code_language.empty()?"algorithm":"code";
    if(!block.code_language.empty())value["guess_lang"]=block.code_language;
  }
  if(!block.source_lines.empty()) {
    value["lines"]=nlohmann::json::array();
    for(const auto &line:block.source_lines) {
      nlohmann::json item{{"bbox",{line.bbox.x1,line.bbox.y1,line.bbox.x2,line.bbox.y2}},
                          {"is_list_start_line",line.list_start},
                          {"spans",nlohmann::json::array()}};
      for(const auto &span:line.fragments)
        item["spans"].push_back({{"bbox",{span.bbox.x1,span.bbox.y1,span.bbox.x2,span.bbox.y2}},
                                  {"type",span.type},{"content",span.text}});
      value["lines"].push_back(std::move(item));
    }
  }
  if(!block.visual_children.empty()) {
    value["blocks"]=nlohmann::json::array();
    for(const auto &child:block.visual_children)value["blocks"].push_back(BlockJson(child));
  }
  return value;
}

nlohmann::json MiddleJson(const BackendResult &result) {
  nlohmann::json value{{"schema_version", 1},
                       {"title",result.document.title},
                       {"pages", nlohmann::json::array()}};
  for (const auto &page : result.document.pages) {
    nlohmann::json item{{"page_idx", page.index},
                        {"reference_layout",page.reference_layout},
                        {"reference_scale",page.reference_scale},
                        {"reference_height",page.reference_height},
                        {"width", page.width},
                        {"height", page.height},
                        {"blocks", nlohmann::json::array()}};
    for (const auto &block : page.blocks)
      item["blocks"].push_back(BlockJson(block));
    value["pages"].push_back(std::move(item));
  }
  if (result.document.pages.empty() && !result.markdown.empty()) {
    value["direct_markdown"] = result.markdown;
  }
  return value;
}

nlohmann::json ContentList(const BackendResult &result) {
  nlohmann::json value = nlohmann::json::array();
  for (const auto &page : result.document.pages) {
    nlohmann::json references;
    auto flush_references = [&] {
      if (!references.is_null()) {
        value.push_back(std::move(references));
        references = nlohmann::json();
      }
    };
    for (const auto &block : page.blocks) {
      if (DiscardedType(block.type))
        continue;
      if (block.type == "reference_content") {
        if (references.is_null()) {
          references = {
              {"type", "list"},
              {"sub_type", "ref_text"},
              {"list_items", nlohmann::json::array()},
              {"bbox",
               {block.bbox.x1, block.bbox.y1, block.bbox.x2, block.bbox.y2}},
              {"page_idx", page.index}};
        }
        references["list_items"].push_back(block.text);
        continue;
      }
      flush_references();
      auto item = BlockJson(block);
      item["page_idx"] = page.index;
      value.push_back(std::move(item));
    }
    flush_references();
    for (const auto &block : page.blocks) {
      if (!DiscardedType(block.type))
        continue;
      auto item = BlockJson(block);
      item["page_idx"] = page.index;
      value.push_back(std::move(item));
    }
  }
  if (value.empty() && !result.markdown.empty()) {
    value.push_back(
        {{"type", "text"}, {"page_idx", 0}, {"text", result.markdown}});
  }
  return value;
}

nlohmann::json Manifest(const BackendResult &result) {
  nlohmann::json value{{"schema_version", 1},
                       {"request_id", result.request_id},
                       {"success", result.success},
                       {"processing_ms", result.processing_ms},
                       {"page_count", result.document.pages.size()},
                       {"route", result.route},
                       {"pages", nlohmann::json::array()}};
  if (!result.classification_reason.empty()) {
    value["classification_reason"] = result.classification_reason;
  }
  for (const auto &page : result.document.pages) {
    value["pages"].push_back({{"index", page.index},
                              {"width", page.width},
                              {"height", page.height},
                              {"blocks", page.blocks.size()},
                              {"metrics",
                               {{"layout_ms", page.metrics.layout_ms},
                                {"ocr_ms", page.metrics.ocr_ms},
                                {"formula_ms", page.metrics.formula_ms},
                                {"table_ms", page.metrics.table_ms},
                                {"flowchart_ms", page.metrics.flowchart_ms}}}});
  }
  return value;
}

struct StageSpec {
  std::string name;
  std::string display;
};

std::vector<StageSpec> BuildStages(InputKind kind,
                                   const SpacemiT::ConvertOptions &options,
                                   bool from_web) {
  std::vector<StageSpec> stages{{"input", "Input validation"}};
  if (from_web)
    stages.push_back({"web_fetch", "Web download"});
  auto add_inference = [&] {
    stages.push_back({"layout", "Layout analysis"});
    stages.push_back({"ocr", "OCR recognition"});
    if (options.formula)
      stages.push_back({"formula", "Formula recognition"});
    if (options.table)
      stages.push_back({"table", "Table recognition"});
    if (options.flowchart)
      stages.push_back({"flowchart", "Flowchart recognition"});
  };
  switch (kind) {
  case InputKind::kText:
  case InputKind::kXls:
  case InputKind::kXlsx:
    stages.push_back({"direct_read", "Direct document parsing"});
    break;
  case InputKind::kWeb:
    stages.push_back({"dom_parse", "DOM parsing"});
    stages.push_back({"image_download", "Web image download"});
    if (options.web_image_ocr)
      add_inference();
    break;
  case InputKind::kOffice:
    stages.push_back({"libreoffice", "LibreOffice conversion"});
    stages.push_back({"pdf_classify", "PDF route classification"});
    stages.push_back({"render", "PDF rendering"});
    stages.push_back({"text_extract", "Native text extraction"});
    add_inference();
    break;
  case InputKind::kPdf:
    stages.push_back({"pdf_classify", "PDF route classification"});
    stages.push_back({"render", "PDF rendering"});
    stages.push_back({"text_extract", "Native text extraction"});
    add_inference();
    break;
  case InputKind::kImage:
    stages.push_back({"image_decode", "Image decoding"});
    stages.push_back({"pdf_classify", "PDF classification"});
    stages.push_back({"render", "PDF rendering"});
    stages.push_back({"text_extract", "Native text extraction"});
    add_inference();
    break;
  }
  stages.push_back({"markdown", "Markdown rendering"});
  stages.push_back({"artifacts", "Artifact writing"});
  return stages;
}

class StageTracker {
public:
  StageTracker(std::vector<StageSpec> stages, const ProgressFn &progress,
               const LogFn &log)
      : stages_(std::move(stages)), progress_(progress), log_(log) {
    for (size_t i = 0; i < stages_.size(); ++i) {
      indexes_[stages_[i].name] = i;
      fractions_.push_back(0.0);
    }
  }

  void Report(const std::string &name, const std::string &display,
              double stage_percentage, int current_page = 0,
              int total_pages = 0) {
    const auto found = indexes_.find(name);
    if (found == indexes_.end()) {
      if (name == "page" && progress_) {
        double total = 0.0;
        for (double value : fractions_)
          total += value;
        SpacemiT::ConversionProgress event;
        event.stage = name;
        event.stage_display = display;
        event.current_page = current_page;
        event.total_pages = total_pages;
        event.stage_percentage = stage_percentage;
        event.percentage =
            stages_.empty() ? 100.0 : total * 100.0 / stages_.size();
        event.completed_stages = static_cast<int>(
            std::count_if(fractions_.begin(), fractions_.end(),
                          [](double value) { return value >= 1.0; }));
        event.total_stages = static_cast<int>(stages_.size());
        progress_(event);
      }
      return;
    }
    const size_t index = found->second;
    const double fraction = std::clamp(stage_percentage / 100.0, 0.0, 1.0);
    if (!started_[name]) {
      started_[name] = true;
      if (log_)
        log_(name, "INFO", stages_[index].display + " started");
    }
    fractions_[index] = std::max(fractions_[index], fraction);
    const int completed = static_cast<int>(
        std::count_if(fractions_.begin(), fractions_.end(),
                      [](double value) { return value >= 1.0; }));
    double total = 0.0;
    for (double value : fractions_)
      total += value;
    if (progress_) {
      SpacemiT::ConversionProgress event;
      event.stage = name;
      event.stage_display = display.empty() ? stages_[index].display : display;
      event.current_page = current_page;
      event.total_pages = total_pages;
      event.stage_percentage = fraction * 100.0;
      event.percentage =
          stages_.empty() ? 100.0 : total * 100.0 / stages_.size();
      event.completed_stages = completed;
      event.total_stages = static_cast<int>(stages_.size());
      progress_(event);
    }
    if (fraction >= 1.0 && !finished_[name]) {
      finished_[name] = true;
      if (log_)
        log_(name, "INFO", stages_[index].display + " completed");
    }
  }

  void Begin(const std::string &name) { Report(name, {}, 0.0); }
  void Complete(const std::string &name, int current_page = 0,
                int total_pages = 0) {
    Report(name, {}, 100.0, current_page, total_pages);
  }
  void Skip(const std::string &name) {
    const auto found = indexes_.find(name);
    if (found != indexes_.end())
      fractions_[found->second] = 1.0;
  }

private:
  std::vector<StageSpec> stages_;
  std::vector<double> fractions_;
  std::unordered_map<std::string, size_t> indexes_;
  std::unordered_map<std::string, bool> started_;
  std::unordered_map<std::string, bool> finished_;
  ProgressFn progress_;
  LogFn log_;
};

} // namespace

struct PipelineBackend::Impl {
  SpacemiT::File2MDConfig config;
  std::unique_ptr<DocumentPipeline> pipeline;
  bool initialized = false;
};

PipelineBackend::PipelineBackend() : impl_(std::make_unique<Impl>()) {}
PipelineBackend::~PipelineBackend() = default;

bool PipelineBackend::Initialize(const SpacemiT::File2MDConfig &config,
                                 std::string *error) {
  impl_->config = config;
  if (config.model_dir.empty()) {
    if (error)
      *error = "File2MDConfig.model_dir is empty";
    return false;
  }
  impl_->pipeline = std::make_unique<DocumentPipeline>(config);
  impl_->initialized = true;
  return true;
}

void PipelineBackend::Shutdown() {
  impl_->pipeline.reset();
  impl_->initialized = false;
}

bool PipelineBackend::IsInitialized() const { return impl_->initialized; }

bool PipelineBackend::PreloadModels(const SpacemiT::ConvertOptions &options,
                                    const ModelLoadFn &model_load,
                                    std::string *error) {
  if (!impl_->initialized || !impl_->pipeline) {
    if (error)
      *error = "File2MD backend is not initialized";
    return false;
  }
  return impl_->pipeline->Preload(options, model_load, error);
}

bool PipelineBackend::AreModelsReady() const {
  return impl_->initialized && impl_->pipeline &&
         impl_->pipeline->AreModelsReady();
}

std::vector<SpacemiT::ModelState> PipelineBackend::GetModelStates() const {
  return impl_->pipeline ? impl_->pipeline->GetModelStates()
                         : std::vector<SpacemiT::ModelState>{};
}

BackendResult PipelineBackend::Convert(const std::string &source,
                                       const SpacemiT::ConvertOptions &options,
                                       const ProgressFn &progress,
                                       const LogFn &log,
                                       const ModelLoadFn &model_load,
                                       std::atomic<bool> *cancelled) {
  BackendResult result;
  result.request_id = RequestId();
  const auto started = std::chrono::steady_clock::now();
  try {
    auto input = ResolveInput(source);
    const bool from_web = input.kind == InputKind::kWeb;
    const fs::path output_root = fs::path(impl_->config.output_dir);
    const fs::path out = output_root / input.stem / "auto";
    fs::create_directories(out);
    result.output_dir = out.string();
    std::string resolved_source = source;
    if (input.kind == InputKind::kWeb) {
#if defined(FILE2MD_ENABLE_WEB_CONVERTER)
      // TryDownloadDirectUrl also caches HTML in the shared work directory,
      // so FetchAndConvertWeb does not issue a second HTTP request.
      const auto direct = TryDownloadDirectUrl(source, out / ".work");
      if (direct) {
        const auto web_stem = input.stem;
        input = ResolveInput(direct->string());
        input.stem = web_stem;
        resolved_source = direct->string();
      }
#else
      throw std::runtime_error("Web input support is disabled in this build");
#endif
    }

    StageTracker tracker(BuildStages(input.kind, options, from_web), progress,
                         log);
    tracker.Complete("input");
    if (from_web) {
      tracker.Begin("web_fetch");
      if (input.kind != InputKind::kWeb)
        tracker.Complete("web_fetch");
    }

    if (input.kind == InputKind::kText) {
      tracker.Begin("direct_read");
      result.route = "direct-text";
      result.markdown = ConvertTextDirect(resolved_source);
      tracker.Complete("direct_read");
    } else if (input.kind == InputKind::kXls) {
      tracker.Begin("direct_read");
      result.route = "direct-xls";
      result.markdown = ConvertXlsDirect(resolved_source);
      tracker.Complete("direct_read");
    } else if (input.kind == InputKind::kXlsx) {
      tracker.Begin("direct_read");
      result.route = "direct-xlsx";
      result.markdown = ConvertXlsxDirect(resolved_source);
      tracker.Complete("direct_read");
    } else if (input.kind == InputKind::kWeb) {
#if defined(FILE2MD_ENABLE_WEB_CONVERTER)
      auto web_progress = [&](const std::string &stage, double percentage,
                              int current, int total) {
        tracker.Report(stage, {}, percentage, current, total);
      };
      auto web = FetchAndConvertWeb(source, out / ".work", web_progress);
      if (web.images.empty()) {
        result.route = "web-dom";
        result.markdown = web.markdown;
        tracker.Skip("layout");
        tracker.Skip("ocr");
        tracker.Skip("formula");
        tracker.Skip("table");
        tracker.Skip("flowchart");
      } else {
        result.route =
            options.web_image_ocr ? "web-image-inference" : "web-dom-images";
        result.markdown = web.markdown;
        std::vector<cv::Mat> web_pages;
        std::vector<size_t> web_page_images;
        std::vector<std::string> inferred(web.images.size());
        if (options.web_image_ocr) {
          web_pages.reserve(web.images.size());
          web_page_images.reserve(web.images.size());
          for (size_t i = 0; i < web.images.size(); ++i) {
            const auto &item = web.images[i];
            if (!fs::exists(item.local_path))
              continue;
            cv::Mat bgr = cv::imread(item.local_path.string());
            if (bgr.empty())
              continue;
            cv::Mat rgb;
            cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
            web_pages.push_back(std::move(rgb));
            web_page_images.push_back(i);
          }
          if (!web_pages.empty()) {
            auto image_progress = [&](const PipelineProgress &event) {
              tracker.Report(event.stage, event.stage_display,
                              event.stage_percentage, event.current_page,
                              event.total_pages);
            };
            auto image_result = impl_->pipeline->Run(
                web_pages, options, out, image_progress, log, model_load,
                cancelled, static_cast<int>(result.document.pages.size()));
            MarkdownRenderer renderer;
            const size_t count = std::min(web_page_images.size(),
                                          image_result.pages.size());
            for (size_t j = 0; j < count; ++j) {
              DocumentIR one;
              one.pages.push_back(image_result.pages[j]);
              inferred[web_page_images[j]] = renderer.Render(one);
              result.document.pages.push_back(std::move(image_result.pages[j]));
            }
          }
        }
        for (size_t i = 0; i < web.images.size(); ++i) {
          auto &item = web.images[i];
          std::string replacement;
          if (fs::exists(item.local_path)) {
            if (options.save_images) {
              fs::create_directories(out / "images");
              const auto name = "web_img_" + std::to_string(i) +
                                item.local_path.extension().string();
              fs::copy_file(item.local_path, out / "images" / name,
                            fs::copy_options::overwrite_existing);
              replacement = "![" + item.alt + "](images/" + name + ")";
            } else {
              replacement = "![" + item.alt + "](" + item.url + ")";
            }
            if (!inferred[i].empty()) {
              auto page_markdown = std::regex_replace(
                  inferred[i], std::regex("(^|\\n)#+[ \\t]+"), "$1");
              replacement += "\n\n" + page_markdown;
            }
          }
          if (replacement.empty())
            replacement = "![" + item.alt + "](" + item.url + ")";
          const std::string marker =
              "{{FILE2MD_WEB_IMAGE_" + std::to_string(i) + "}}";
          size_t position = 0;
          while ((position = result.markdown.find(marker)) !=
                 std::string::npos) {
            result.markdown.replace(position, marker.size(), replacement);
          }
        }
        if (options.web_image_ocr) {
          tracker.Complete("layout", web.images.size(), web.images.size());
          tracker.Complete("ocr", web.images.size(), web.images.size());
          if (options.formula)
            tracker.Complete("formula", web.images.size(), web.images.size());
          if (options.table)
            tracker.Complete("table", web.images.size(), web.images.size());
          if (options.flowchart)
            tracker.Complete("flowchart", web.images.size(), web.images.size());
        }
      }
#else
      throw std::runtime_error("Web input support is disabled in this build");
#endif
    } else {
      std::vector<cv::Mat> pages;
      fs::path input_path = resolved_source;
      if (input.kind == InputKind::kImage) {
        tracker.Begin("image_decode");
        input_path=PrepareReferenceImagePdf(resolved_source,out/".work",impl_->config.pdf_dpi);
        tracker.Complete("image_decode", 1, 1);
      }
      {
        if (input.kind == InputKind::kOffice) {
          tracker.Begin("libreoffice");
          input_path = ConvertOfficeToPdf(resolved_source, out / ".work");
          tracker.Complete("libreoffice");
        }
        tracker.Begin("pdf_classify");
        bool use_text = false;
        if (options.method != SpacemiT::ParseMethod::kOcr) {
          if (options.method == SpacemiT::ParseMethod::kText) {
            use_text = true;
            result.classification_reason = "forced-text";
          } else {
            const auto classification =
                ClassifyPdf(input_path, options.start_page, options.end_page);
            use_text = classification.use_text;
            result.classification_reason = classification.reason;
          }
        } else {
          result.classification_reason = "forced-ocr";
        }
        tracker.Complete("pdf_classify");
        if (!use_text)
          tracker.Skip("text_extract");
        result.route =
            std::string(input.kind == InputKind::kOffice ? "office-" :
                        input.kind == InputKind::kImage ? "image-" : "pdf-") +
            (use_text ? "text" : "ocr");
        const int page_count = GetPdfPageCount(input_path);
        const int start =
            std::clamp(options.start_page, 0, std::max(0, page_count - 1));
        const int end = options.end_page < 0
                            ? page_count - 1
                            : std::clamp(options.end_page, start,
                                         std::max(start, page_count - 1));
        const int total = end - start + 1;
        const int window = std::max(1, impl_->config.processing_window_size);
        for (int begin = start; begin <= end; begin += window) {
          const int window_end = std::min(end, begin + window - 1);
          tracker.Begin("render");
          // MinerU feeds PDFium pixels to every image-based model. Using
          // Poppler for layout/OCR while rendering only formulas with PDFium
          // changes the model input even with identical PDF/model files.
          pages = RenderPdfWithPdfium(input_path, impl_->config.pdf_dpi, begin,
                                      window_end);
          if (pages.empty())
            pages =
                RenderPdf(input_path, impl_->config.pdf_dpi, begin, window_end);
          tracker.Report("render", "PDF rendering",
                         100.0 * (window_end - start + 1) / total,
                         window_end - start + 1, total);
          auto window_progress = [&, begin](const PipelineProgress &event) {
            const int completed =
                event.current_page > 0 ? begin - start + event.current_page : 0;
            const double aggregate =
                100.0 *
                (begin - start +
                 event.stage_percentage / 100.0 * pages.size()) /
                total;
            tracker.Report(event.stage, event.stage_display, aggregate,
                           completed, total);
          };
          std::vector<std::vector<TextLine>> native_lines;
          auto native_chars = ExtractPdfiumCharacters(input_path, impl_->config.pdf_dpi,
                                                       begin, window_end, use_text);
          if (use_text) {
            tracker.Begin("text_extract");
            if(native_chars.empty()) native_lines = ExtractPdfTextLinesStructured(
                input_path, impl_->config.pdf_dpi, begin, window_end);
            tracker.Report("text_extract", "Native text extraction",
                           100.0 * (window_end - start + 1) / total,
                           window_end - start + 1, total);
          }
          auto part = impl_->pipeline->Run(pages, options, out, window_progress,
                                           log, model_load, cancelled, begin,
                                           use_text && native_chars.empty() ? &native_lines : nullptr,
                                           nullptr,
                                           input.suffix == "ppt" ||
                                               input.suffix == "pptx",
                                           false, native_chars.empty() ? nullptr : &native_chars,
                                           !use_text);
          for (auto &page : part.pages)
            result.document.pages.push_back(std::move(page));
        }
        impl_->pipeline->FinalizeNativeText(result.document,options,model_load);
        PostprocessDocument(result.document);
      }
    }

    tracker.Begin("markdown");
    if (result.markdown.empty() && !result.document.pages.empty()) {
      MarkdownRenderer renderer;
      result.markdown = renderer.Render(result.document);
    }
    tracker.Complete("markdown", result.document.pages.size(),
                     result.document.pages.size());
    tracker.Begin("artifacts");
    Write(out / (input.stem + ".md"), result.markdown);
    result.middle_json = MiddleJson(result);
    result.content_list = ContentList(result);
    Write(out / (input.stem + "_middle.json"), result.middle_json.dump(2));
    Write(out / (input.stem + "_content_list.json"),
          result.content_list.dump(2));
    result.success = true;
    result.processing_ms = ElapsedMs(started);
    result.manifest = Manifest(result);
    result.manifest["artifacts"] = {
        {"markdown", input.stem + ".md"},
        {"middle_json", input.stem + "_middle.json"},
        {"content_list", input.stem + "_content_list.json"}};
    Write(out / "manifest.json", result.manifest.dump(2));
    tracker.Complete("artifacts", result.document.pages.size(),
                     result.document.pages.size());
  } catch (const std::exception &error) {
    result.error = error.what();
    result.processing_ms = ElapsedMs(started);
    result.manifest = Manifest(result);
  }
  return result;
}

} // namespace file2md
