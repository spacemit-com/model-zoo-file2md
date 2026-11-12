// Ported from OpenDataLab MinerU (https://github.com/opendatalab/MinerU),
// revision 6d60c171. Modified and translated to C++ by SpacemiT.
// See NOTICE and docs/licenses/mineru-LICENSE.md for the upstream license.

#include "pipeline/document_pipeline.hpp"
#include "models/flowchart_model.hpp"
#include "models/formula_model.hpp"
#include "models/layout_model.hpp"
#include "models/ocr_model.hpp"
#include "models/ocr_geometry.hpp"
#include "runtime/onnx_runtime.hpp"
#include "pipeline/native_text.hpp"
#include "pipeline/visual_blocks.hpp"
#include "pipeline/table_inline.hpp"
#include "render/image_writer.hpp"
#include "models/table_model.hpp"
#include "models/table_structure.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <poppler/cpp/poppler-document.h>
#include <poppler/cpp/poppler-page-renderer.h>
#include <poppler/cpp/poppler-page.h>
#include <regex>
#include <set>
#include <stdexcept>
#include <tuple>

namespace file2md {
namespace fs = std::filesystem;

struct DocumentPipeline::Impl {
  SpacemiT::File2MDConfig config;
  OnnxSessionCache session_cache;
  std::unique_ptr<LayoutModel> layout;
  std::unique_ptr<OcrModel> ocr;
  std::unique_ptr<OcrModel> image_ocr;
  std::unique_ptr<OcrModel> flowchart_ocr;
  float flowchart_ocr_threshold = 0.f;
  std::unique_ptr<OcrModel> table_ocr;
  std::unique_ptr<OcrModel> table_orientation_ocr;
  std::unique_ptr<OcrModel> seal_ocr;
  std::unique_ptr<FormulaModel> formula;
  std::unique_ptr<TableModel> table;
  std::unique_ptr<FlowchartModel> flowchart;
  std::string ocr_language;
  float ocr_detector_box_threshold = .5f;
  std::map<std::string, SpacemiT::ModelState> model_states;

  explicit Impl(const SpacemiT::File2MDConfig &c) : config(c) {
    for (const auto *name :
         {"layout", "ocr", "image_ocr", "formula", "table", "flowchart",
          "flowchart_ocr"}) {
      model_states.emplace(name,
                           SpacemiT::ModelState{name, "unloaded", 0.0, {}});
    }
  }

  void SetState(const std::string &name, const std::string &status,
                double progress, const std::string &error = {}) {
    auto &state = model_states[name];
    state.model_name = name;
    state.status = status;
    state.progress = progress;
    state.error = error;
  }

  template <typename Model, typename Factory>
  void EnsureModel(const char *name, std::unique_ptr<Model> &model,
                   Factory factory, const ModelLoadFn &model_load) {
    if (model) {
      SetState(name, "loaded", 1.0);
      return;
    }
    SetState(name, "loading", 0.0);
    if (model_load)
      model_load(name, "loading", 0.0);
    try {
      model = factory();
      SetState(name, "loaded", 1.0);
      if (model_load)
        model_load(name, "loaded", 1.0);
    } catch (const std::exception &error) {
      SetState(name, "failed", 0.0, error.what());
      if (model_load)
        model_load(name, "failed", 0.0);
      throw;
    } catch (...) {
      SetState(name, "failed", 0.0, "unknown model loading error");
      if (model_load)
        model_load(name, "failed", 0.0);
      throw;
    }
  }

  void ConfigureStates(const SpacemiT::ConvertOptions &options) {
    auto configure = [&](const char *name, bool enabled) {
      auto &state = model_states.at(name);
      if (!enabled) {
        state.status = "disabled";
        state.progress = 1.0;
        state.error.clear();
      } else if (state.status == "disabled") {
        state.status = "unloaded";
        state.progress = 0.0;
      }
    };
    configure("layout", true);
    configure("ocr", true);
    configure("image_ocr", options.image_ocr_caption);
    configure("formula", options.formula);
    configure("table", options.table);
    configure("flowchart", options.flowchart);
    configure("flowchart_ocr", options.flowchart);
  }

  void Ensure(const SpacemiT::ConvertOptions &o,
              const ModelLoadFn &model_load) {
    ConfigureStates(o);
    if (!ocr_language.empty() && ocr_language != o.language) {
      ocr.reset();
      image_ocr.reset();
      flowchart_ocr.reset();
      table_ocr.reset();
      SetState("ocr", "unloaded", 0.0);
      SetState("image_ocr", "unloaded", 0.0);
      SetState("flowchart_ocr", "unloaded", 0.0);
    }
    ocr_language = o.language;
    if (config.provider == SpacemiT::File2MDProvider::kCpu) {
      EnsureModel(
          "layout", layout,
          [&] {
            return std::make_unique<LayoutModel>(
                config.model_dir, config.provider, config.intra_op_threads,
                config.cpu_intra_op_threads);
          },
          model_load);
      EnsureModel(
          "ocr", ocr,
          [&] {
            ocr_detector_box_threshold=.5f;
            return std::make_unique<OcrModel>(
                config.model_dir, o.language, config.provider,
                config.intra_op_threads, true, config.cpu_intra_op_threads,
                .5f, true);
          },
          model_load);
      if (o.image_ocr_caption)
        EnsureModel(
            "image_ocr", image_ocr,
            [&] {
              return std::make_unique<OcrModel>(
                  config.model_dir, o.language, config.provider,
                  config.intra_op_threads, false, config.cpu_intra_op_threads,
                  .5f, true);
            },
            model_load);
      if (o.flowchart)
        EnsureModel(
            "flowchart_ocr", flowchart_ocr,
            [&] {
              return std::make_unique<OcrModel>(
                  config.model_dir, o.language, config.provider,
                  config.intra_op_threads, false, config.cpu_intra_op_threads,
                  .5f, true);
            },
            model_load);
      if (o.formula)
        EnsureModel(
            "formula", formula,
            [&] {
              return std::make_unique<FormulaModel>(
                  config.model_dir, config.provider, config.intra_op_threads,
                  config.cpu_intra_op_threads);
            },
            model_load);
    }
    if (o.table)
      EnsureModel(
          "table", table,
          [&] {
            return std::make_unique<TableModel>(
                config.model_dir, config.provider, config.cpu_intra_op_threads);
          },
          model_load);
  }

  bool Preload(const SpacemiT::ConvertOptions &options,
               const ModelLoadFn &model_load, std::string *error) {
    ConfigureStates(options);
    ocr_language = options.language;
    const bool exclusive =
        config.provider == SpacemiT::File2MDProvider::kSpacemiT;
    try {
      EnsureModel(
          "layout", layout,
          [&] {
            return std::make_unique<LayoutModel>(
                config.model_dir, config.provider, config.intra_op_threads,
                config.cpu_intra_op_threads);
          },
          model_load);
      if (exclusive)
        layout.reset();
      EnsureModel(
          "ocr", ocr,
          [&] {
            return std::make_unique<OcrModel>(
                config.model_dir, options.language, config.provider,
                config.intra_op_threads, true, config.cpu_intra_op_threads,
                .5f, true);
          },
          model_load);
      if (exclusive)
        ocr.reset();
      if (options.image_ocr_caption) {
        EnsureModel(
            "image_ocr", image_ocr,
            [&] {
              return std::make_unique<OcrModel>(
                  config.model_dir, options.language, config.provider,
                  config.intra_op_threads, false, config.cpu_intra_op_threads,
                  .5f, true);
            },
            model_load);
        if (exclusive)
          image_ocr.reset();
      }
      if (options.formula) {
        EnsureModel(
            "formula", formula,
            [&] {
              return std::make_unique<FormulaModel>(
                  config.model_dir, config.provider, config.intra_op_threads,
                  config.cpu_intra_op_threads);
            },
            model_load);
        if (exclusive)
          formula.reset();
      }
      if (options.table)
        EnsureModel(
            "table", table,
            [&] {
              return std::make_unique<TableModel>(config.model_dir,
                                                  config.provider,
                                                  config.cpu_intra_op_threads);
            },
            model_load);
      if (options.flowchart) {
        EnsureModel(
            "flowchart", flowchart,
            [&] {
              return std::make_unique<FlowchartModel>(
                  config.model_dir, config.provider, config.intra_op_threads);
            },
            model_load);
        if (exclusive)
          flowchart.reset();
        EnsureModel(
            "flowchart_ocr", flowchart_ocr,
            [&] {
              return std::make_unique<OcrModel>(
                  config.model_dir, options.language, config.provider,
                  config.intra_op_threads, false, config.cpu_intra_op_threads,
                  .5f, false);
            },
            model_load);
        if (exclusive)
          flowchart_ocr.reset();
      }
      return true;
    } catch (const std::exception &exception) {
      if (error)
        *error = exception.what();
      return false;
    }
  }

  bool AreReady() const {
    return std::all_of(model_states.begin(), model_states.end(),
                       [](const auto &item) {
                         return item.second.status == "loaded" ||
                                item.second.status == "disabled";
                       });
  }

  std::vector<SpacemiT::ModelState> States() const {
    std::vector<SpacemiT::ModelState> result;
    for (const auto *name :
         {"layout", "ocr", "image_ocr", "formula", "table", "flowchart",
          "flowchart_ocr"})
      result.push_back(model_states.at(name));
    return result;
  }
};
DocumentPipeline::DocumentPipeline(const SpacemiT::File2MDConfig &c)
    : impl_(std::make_unique<Impl>(c)) {}
DocumentPipeline::~DocumentPipeline() = default;

bool DocumentPipeline::Preload(const SpacemiT::ConvertOptions &options,
                               const ModelLoadFn &model_load,
                               std::string *error) {
  OnnxSessionCache::Scope sessions(impl_->session_cache);
  return impl_->Preload(options, model_load, error);
}

bool DocumentPipeline::AreModelsReady() const { return impl_->AreReady(); }

std::vector<SpacemiT::ModelState> DocumentPipeline::GetModelStates() const {
  return impl_->States();
}

namespace {
bool Textual(const std::string &l) {
  return l == "abstract" || l == "algorithm" || l == "content" ||
         l == "doc_title" || l == "figure_title" || l == "formula_number" ||
         l == "paragraph_title" || l == "reference_content" || l == "text" ||
         l == "vertical_text" || l == "vision_footnote" ||
         l == "aside_text";
}
bool DiscardedText(const std::string &l) {
  return l == "header" || l == "footer" || l == "page_number" ||
         l == "page_footnote" || l == "header_image" || l == "footer_image" ||
         l == "number" || l == "footnote";
}
std::vector<TextLine> LinesInRegion(const std::vector<TextLine> &lines,
                                    const BBox &region) {
  std::vector<TextLine> result;
  for (const auto &line : lines) {
    const float cx = (line.bbox.x1 + line.bbox.x2) / 2,
                cy = (line.bbox.y1 + line.bbox.y2) / 2;
    if (cx >= region.x1 && cx <= region.x2 && cy >= region.y1 &&
        cy <= region.y2)
      result.push_back(line);
  }
  std::stable_sort(result.begin(), result.end(), [](const auto &a, const auto &b) {
    if (a.bbox.y1 != b.bbox.y1)
      return a.bbox.y1 < b.bbox.y1;
    return a.bbox.x1 < b.bbox.x1;
  });
  return result;
}
std::vector<TextLine>
LinesAssignedToRegion(const std::vector<TextLine> &lines,
                      const std::vector<LayoutRegion> &regions,
                      const LayoutRegion &target,
                      bool split_fragments = false) {
  (void)regions;
  std::vector<TextLine> result;
  for (const auto &line : lines) {
    const bool vertical_line = line.vertical;
    if (vertical_line && target.label != "vertical_text" &&
        target.label != "aside_text")
      continue;
    if (split_fragments && !line.fragments.empty()) {
      TextLine local;
      local.confidence = line.confidence;
      local.vertical = line.vertical;
      bool has_fragment = false;
      for (const auto &fragment : line.fragments) {
        const float fragment_cx =
                        (fragment.bbox.x1 + fragment.bbox.x2) / 2,
                    fragment_cy =
                        (fragment.bbox.y1 + fragment.bbox.y2) / 2;
        if (fragment_cx < target.bbox.x1 ||
            fragment_cx > target.bbox.x2 ||
            fragment_cy < target.bbox.y1 ||
            fragment_cy > target.bbox.y2)
          continue;
        if (!local.text.empty())
          local.text.push_back(' ');
        local.text += fragment.text;
        local.fragments.push_back(fragment);
        if (!has_fragment) {
          local.bbox = fragment.bbox;
          has_fragment = true;
        } else {
          local.bbox = {std::min(local.bbox.x1, fragment.bbox.x1),
                        std::min(local.bbox.y1, fragment.bbox.y1),
                        std::max(local.bbox.x2, fragment.bbox.x2),
                        std::max(local.bbox.y2, fragment.bbox.y2)};
        }
      }
      if (has_fragment)
        result.push_back(std::move(local));
      continue;
    }
    const float cx = (line.bbox.x1 + line.bbox.x2) / 2,
                cy = (line.bbox.y1 + line.bbox.y2) / 2;
    if (cx >= target.bbox.x1 && cx <= target.bbox.x2 &&
        cy >= target.bbox.y1 && cy <= target.bbox.y2)
      result.push_back(line);
  }
  if (split_fragments && !result.empty()) {
    // A presentation text box can span several visual columns.  Poppler
    // exposes each column as fragments on the same physical line (or on
    // nearby baselines), while the layout detector may return one wide text
    // region.  Split large horizontal gaps first, then emit column groups
    // left-to-right and lines top-to-bottom.  This keeps slide cards ordered
    // without changing the PDF path.
    std::vector<TextLine> expanded;
    for (auto &line : result) {
      if (line.fragments.size() < 2) {
        expanded.push_back(std::move(line));
        continue;
      }
      auto fragments = line.fragments;
      std::stable_sort(fragments.begin(), fragments.end(),
                       [](const auto &a, const auto &b) {
                         return a.bbox.x1 < b.bbox.x1;
                       });
      TextLine current;
      current.confidence = line.confidence;
      current.vertical = line.vertical;
      for (const auto &fragment : fragments) {
        const float gap = current.fragments.empty()
                              ? 0.0f
                              : fragment.bbox.x1 - current.bbox.x2;
      const float reference = current.fragments.empty()
                                    ? fragment.bbox.Height()
                                    : std::min(current.bbox.Height(),
                                               fragment.bbox.Height());
        // Slide text boxes often place adjacent cards only one line-height
        // apart.  A 1.8x threshold merged those cards into one logical line,
        // which later made the column recovery repeat the boundary text.
        const bool separate = !current.fragments.empty() &&
                              gap > std::max(18.0f, reference * .95f);
        if (separate) {
          expanded.push_back(std::move(current));
          current = TextLine{};
          current.confidence = line.confidence;
          current.vertical = line.vertical;
        }
        if (!current.text.empty())
          current.text.push_back(' ');
        current.text += fragment.text;
        current.fragments.push_back(fragment);
        if (current.fragments.size() == 1)
          current.bbox = fragment.bbox;
        else
          current.bbox = {std::min(current.bbox.x1, fragment.bbox.x1),
                          std::min(current.bbox.y1, fragment.bbox.y1),
                          std::max(current.bbox.x2, fragment.bbox.x2),
                          std::max(current.bbox.y2, fragment.bbox.y2)};
      }
      if (!current.fragments.empty())
        expanded.push_back(std::move(current));
    }
    result = std::move(expanded);

    // A wide PPT text region may contain several card columns even when the
    // layout detector returned one box.  Cluster the already split logical
    // lines, rather than rebuilding a line from each fragment.  Rebuilding
    // from fragments can emit the same text twice when Poppler exposes
    // overlapping spans for a text box.
    std::vector<float> starts;
    for (const auto &line : result)
      starts.push_back(line.bbox.x1);
    std::sort(starts.begin(), starts.end());
    starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
    std::vector<float> anchors;
    const float start_gap = std::max(80.0f, target.bbox.Width() * .12f);
    for (const float start : starts) {
      if (anchors.empty() || start - anchors.back() > start_gap)
        anchors.push_back(start);
    }
    if (anchors.size() >= 2 && anchors.size() <= 6) {
      std::vector<std::vector<TextLine>> column_lines(anchors.size());
      for (const auto &line : result) {
        const auto nearest = std::min_element(
            anchors.begin(), anchors.end(), [&](float a, float b) {
              return std::abs(line.bbox.x1 - a) <
                     std::abs(line.bbox.x1 - b);
            });
        const size_t index = static_cast<size_t>(nearest - anchors.begin());
        column_lines[index].push_back(line);
      }
      result.clear();
      for (auto &column : column_lines) {
        std::stable_sort(column.begin(), column.end(),
                         [](const auto &a, const auto &b) {
                           if (a.bbox.y1 != b.bbox.y1)
                             return a.bbox.y1 < b.bbox.y1;
                           return a.bbox.x1 < b.bbox.x1;
                         });
        for (auto &line : column)
          result.push_back(std::move(line));
      }
      return result;
    }

    // One detected card often has an indented heading.  If there is no clear
    // multi-column separation, x clustering would turn that indentation into
    // a fake second column and move the heading behind the body.
    std::stable_sort(result.begin(), result.end(), [](const auto &a,
                                                       const auto &b) {
      if (a.bbox.y1 != b.bbox.y1)
        return a.bbox.y1 < b.bbox.y1;
      return a.bbox.x1 < b.bbox.x1;
    });
    return result;
  }
  std::stable_sort(result.begin(), result.end(), [](const auto &a, const auto &b) {
    if (a.bbox.y1 != b.bbox.y1)
      return a.bbox.y1 < b.bbox.y1;
    return a.bbox.x1 < b.bbox.x1;
  });
  return result;
}
uint32_t FirstUtf8Codepoint(const std::string &value) {
  if (value.empty()) return 0;
  const auto lead = static_cast<unsigned char>(value.front());
  if (lead < 0x80) return lead;
  size_t length = (lead & 0xe0) == 0xc0 ? 2 : (lead & 0xf0) == 0xe0 ? 3 : 4;
  uint32_t codepoint = lead & (length == 2 ? 0x1f : length == 3 ? 0x0f : 0x07);
  for (size_t i = 1; i < length && i < value.size(); ++i)
    codepoint = (codepoint << 6) | (static_cast<unsigned char>(value[i]) & 0x3f);
  return codepoint;
}
uint32_t LastUtf8Codepoint(const std::string &value) {
  if (value.empty()) return 0;
  size_t start = value.size() - 1;
  while (start > 0 && (static_cast<unsigned char>(value[start]) & 0xc0) == 0x80)
    --start;
  return FirstUtf8Codepoint(value.substr(start));
}
bool CjkSpacingCodepoint(uint32_t codepoint) {
  return (codepoint >= 0x3400 && codepoint <= 0x9fff) ||
         (codepoint >= 0x20000 && codepoint <= 0x2fa1f) ||
         (codepoint >= 0x3000 && codepoint <= 0x303f) ||
         (codepoint >= 0xff00 && codepoint <= 0xffef);
}
void AppendLine(std::string &out, const std::string &text,
                 bool preserve_lines = false) {
  if (text.empty())
    return;
  if (!out.empty()) {
    const bool ascii_hyphen =
        out.back() == '-' &&
        std::islower(static_cast<unsigned char>(text.front()));
    const bool soft_hyphen =
        out.size() >= 2 && out.compare(out.size() - 2, 2, "\xC2\xAD") == 0 &&
        std::islower(static_cast<unsigned char>(text.front()));
    if (ascii_hyphen)
      out.pop_back();
    else if (soft_hyphen)
      out.erase(out.size() - 2);
    else if (!preserve_lines &&
             (CjkSpacingCodepoint(LastUtf8Codepoint(out)) ||
              CjkSpacingCodepoint(FirstUtf8Codepoint(text)))) {
      // CJK does not use an inserted word separator at a visual PDF wrap.
    } else
      out += preserve_lines ? '\n' : ' ';
  }
  out += text;
}
std::string JoinLines(const std::vector<TextLine> &lines, const BBox &region,
                      bool preserve_lines = false,
                      bool preserve_order = false) {
  std::string out;
  const auto ordered = preserve_order ? lines : LinesInRegion(lines, region);
  for (const auto &line : ordered)
    AppendLine(out, line.text, preserve_lines);
  return out;
}
std::string Strip(std::string value);
bool StartsReferenceEntry(const std::string &value) {
  static const std::regex marker(R"(^\s*\[\s*\d+\s*\])");
  return std::regex_search(value, marker);
}
std::string JoinReferenceLines(const std::vector<TextLine> &lines,
                               const BBox &region) {
  auto ordered = LinesInRegion(lines, region);
  if (ordered.empty())
    return {};

  // PDF generators often position the reference author as an independent
  // text run whose baseline is slightly below the first title line.  Pure
  // y/x sorting then emits "[1] title / author / continuation".  Build
  // physical rows using a line-height tolerance and sort each row left to
  // right, which restores "[1] author. title" without changing ordinary
  // paragraph ordering.
  std::vector<std::vector<TextLine>> rows;
  for (const auto &line : ordered) {
    const float center = (line.bbox.y1 + line.bbox.y2) * .5f;
    size_t best = rows.size();
    float distance = 1e30f;
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto &anchor = rows[i].front();
      const float anchor_center = (anchor.bbox.y1 + anchor.bbox.y2) * .5f;
      const float tolerance =
          std::max(4.0f, std::min(anchor.bbox.Height(), line.bbox.Height()) * .8f);
      const float candidate = std::abs(center - anchor_center);
      if (candidate <= tolerance && candidate < distance) {
        best = i;
        distance = candidate;
      }
    }
    if (best == rows.size())
      rows.push_back({line});
    else
      rows[best].push_back(line);
  }
  std::stable_sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) {
    return a.front().bbox.y1 < b.front().bbox.y1;
  });
  std::string out;
  for (auto &row : rows) {
    std::stable_sort(row.begin(), row.end(), [](const auto &a, const auto &b) {
      return a.bbox.x1 < b.bbox.x1;
    });
    std::string row_text;
    for (const auto &line : row)
      AppendLine(row_text, Strip(line.text));
    // A PDF line is a visual wrapping detail, not a Markdown paragraph.
    // Preserve a paragraph boundary only when a new numbered reference starts;
    // otherwise join wrapped rows (including hyphenated words) continuously.
    if (!out.empty() && StartsReferenceEntry(row_text))
      out += "\n\n";
    AppendLine(out, row_text);
  }
  return out;
}

struct FrontMatterFieldSpec {
  const char *marker;
  int rank;
};

const std::array<FrontMatterFieldSpec, 9> &FrontMatterFieldSpecs() {
  static const std::array<FrontMatterFieldSpec, 9> specs{{
      {"关键词：", 0}, {"关键词:", 0}, {"Keywords:", 0},
      {"中图分类号：", 1}, {"中图分类号:", 1},
      {"文献标志码：", 2}, {"文献标志码:", 2},
      {"文章编号：", 3}, {"文章编号:", 3}}};
  return specs;
}

std::string NormalizeFrontMatterField(std::string value, size_t marker_size) {
  value = Strip(std::move(value));
  const size_t marker_end = marker_size;
  if (marker_end <= value.size()) {
    size_t content = marker_end;
    while (content < value.size() &&
           std::isspace(static_cast<unsigned char>(value[content])))
      ++content;
    value.erase(marker_end, content - marker_end);
  }
  for (const auto *punctuation : {"；", "："}) {
    const size_t length = std::char_traits<char>::length(punctuation);
    for (size_t position = 0;
         (position = value.find(punctuation, position)) != std::string::npos;) {
      size_t whitespace = position + length;
      while (whitespace < value.size() &&
             std::isspace(static_cast<unsigned char>(value[whitespace])))
        ++whitespace;
      value.erase(position + length, whitespace - position - length);
      position += length;
    }
  }
  return value;
}

void RestoreFrontMatterFieldsImpl(PageIR &page,
                                  const std::vector<TextLine> &lines) {
  if (page.index != 0 || lines.empty())
    return;
  struct Candidate {
    bool present = false;
    std::string text;
    BBox bbox;
  };
  struct Match {
    size_t position = 0;
    size_t marker_size = 0;
    int rank = 0;
  };
  std::array<Candidate, 4> candidates;
  size_t candidate_count = 0;
  for (const auto &line : lines) {
    std::vector<Match> matches;
    for (const auto &spec : FrontMatterFieldSpecs()) {
      const size_t position = line.text.find(spec.marker);
      if (position != std::string::npos)
        matches.push_back(
            {position, std::char_traits<char>::length(spec.marker), spec.rank});
    }
    std::sort(matches.begin(), matches.end(), [](const Match &a,
                                                 const Match &b) {
      if (a.position != b.position)
        return a.position < b.position;
      return a.rank < b.rank;
    });
    matches.erase(std::unique(matches.begin(), matches.end(),
                              [](const Match &a, const Match &b) {
                                return a.position == b.position &&
                                       a.rank == b.rank;
                              }),
                  matches.end());
    for (size_t index = 0; index < matches.size(); ++index) {
      const size_t begin = matches[index].position;
      const size_t end = index + 1 < matches.size()
                             ? matches[index + 1].position
                             : line.text.size();
      auto value = NormalizeFrontMatterField(line.text.substr(begin, end - begin),
                                             matches[index].marker_size);
      if (value.empty())
        continue;
      auto &candidate = candidates[static_cast<size_t>(matches[index].rank)];
      if (!candidate.present || value.size() > candidate.text.size()) {
        if (!candidate.present)
          ++candidate_count;
        candidate = {true, std::move(value), line.bbox};
      }
    }
  }
  // A lone Keywords line is already handled by ordinary paragraph rendering.
  // Rebuild only a real metadata group so prose containing one of these words
  // cannot be split accidentally.
  if (candidate_count < 2)
    return;
  size_t insertion = page.blocks.size();
  std::vector<DocumentBlock> kept;
  kept.reserve(page.blocks.size() + candidates.size());
  for (auto &block : page.blocks) {
    bool metadata = false;
    for (const auto &spec : FrontMatterFieldSpecs())
      if (block.text.find(spec.marker) != std::string::npos) {
        metadata = true;
        break;
      }
    if (metadata) {
      insertion = std::min(insertion, kept.size());
      continue;
    }
    kept.push_back(std::move(block));
  }
  insertion = std::min(insertion, kept.size());
  std::vector<DocumentBlock> rebuilt;
  rebuilt.reserve(kept.size() + candidates.size());
  for (size_t index = 0; index <= kept.size(); ++index) {
    if (index == insertion)
      for (const auto &candidate : candidates) {
        if (!candidate.present)
          continue;
        DocumentBlock field;
        field.type = "text";
        field.bbox = candidate.bbox;
        field.text = candidate.text;
        rebuilt.push_back(std::move(field));
      }
    if (index < kept.size())
      rebuilt.push_back(std::move(kept[index]));
  }
  page.blocks = std::move(rebuilt);
  for (size_t index = 0; index < page.blocks.size(); ++index)
    page.blocks[index].order = static_cast<int>(index);
}

std::vector<DocumentBlock> SplitAbstract(const std::vector<TextLine> &lines,
                                         int order) {
  static const std::regex section(
      R"(^\s*(?:Background(?:\s+and\s+Aims)?|Objective|Purpose|Methods?|Results?|Conclusions?|Keywords?)\s*:)",
      std::regex::icase);
  std::vector<DocumentBlock> blocks;
  DocumentBlock current;
  current.type = "abstract";
  current.order = order;
  bool has_bbox = false;
  auto finish = [&] {
    if (!current.text.empty())
      blocks.push_back(std::move(current));
    current = DocumentBlock{};
    current.type = "abstract";
    current.order = order;
    has_bbox = false;
  };
  for (const auto &line : lines) {
    const auto text = Strip(line.text);
    if (text.empty())
      continue;
    if (!current.text.empty() && std::regex_search(text, section))
      finish();
    AppendLine(current.text, text);
    if (!has_bbox) {
      current.bbox = line.bbox;
      has_bbox = true;
    } else
      current.bbox = {std::min(current.bbox.x1, line.bbox.x1),
                      std::min(current.bbox.y1, line.bbox.y1),
                      std::max(current.bbox.x2, line.bbox.x2),
                      std::max(current.bbox.y2, line.bbox.y2)};
  }
  finish();
  if (blocks.size() < 2)
    blocks.clear();
  return blocks;
}
bool EndsListItem(const std::string &value) {
  const auto text = Strip(value);
  if (text.empty())
    return false;
  const char last = text.back();
  if (last == '.' || last == ';')
    return true;
  return text.size() >= 3 && (text.compare(text.size() - 3, 3, "。") == 0 ||
                              text.compare(text.size() - 3, 3, "；") == 0);
}
bool LooksLikeList(const std::vector<TextLine> &lines, const BBox &region,
                   float page_width) {
  if (lines.size() < 2)
    return false;
  static const std::regex marker(
      R"(^\s*(?:[-*]|\xE2\x80\xA2|\xE2\x97\x8F|\(?\d+[.)]|\d+、|[A-Za-z][.)])\s*)");
  size_t explicit_markers = 0, number_edges = 0, left_close = 0,
         left_indent = 0, right_short = 0, end_flags = 0, centered = 0;
  const float line_height = std::max(1.0f, lines.front().bbox.Height()),
              block_width = std::max(1.0f, region.Width()),
              mid = (region.x1 + region.x2) / 2;
  for (const auto &line : lines) {
    const auto text = Strip(line.text);
    if (std::regex_search(text, marker))
      ++explicit_markers;
    if (!text.empty() &&
        (std::isdigit(static_cast<unsigned char>(text.front())) ||
         std::isdigit(static_cast<unsigned char>(text.back()))))
      ++number_edges;
    if (std::abs(line.bbox.x1 - region.x1) < line_height / 2)
      ++left_close;
    else if (line.bbox.x1 - region.x1 > line_height)
      ++left_indent;
    if (region.x2 - line.bbox.x2 > .26f * block_width)
      ++right_short;
    if (EndsListItem(text))
      ++end_flags;
    if (std::abs((line.bbox.x1 + line.bbox.x2) / 2 - mid) < line_height / 2 &&
        line.bbox.x1 - region.x1 > .7f * line_height &&
        region.x2 - line.bbox.x2 > .7f * line_height)
      ++centered;
  }
  if (explicit_markers >= 2 || explicit_markers * 2 >= lines.size())
    return true;
  if (number_edges * 5 >= lines.size() * 4 &&
      (left_close * 5 >= lines.size() * 4))
    return true;
  if (centered >= 2 && centered * 2 >= lines.size() &&
      region.Height() / block_width > .4f)
    return true;
  (void)right_short;
  (void)end_flags;
  (void)page_width;
  return false;
}
std::string JoinListLines(const std::vector<TextLine> &lines) {
  static const std::regex item_marker(R"(^\s*\d+[.)]\s+.*$)");
  std::vector<std::string> items;
  for (const auto &line : lines) {
    const auto text = Strip(line.text);
    if (text.empty())
      continue;
    if (!items.empty() && !std::regex_match(text, item_marker)) {
      items.back() += " " + text;
      continue;
    }
    items.push_back(text);
  }
  std::string out;
  for (const auto &item : items) {
    if (!out.empty())
      out += "  \n";
    out += item;
  }
  return out;
}
std::string JoinAlgorithmLines(const std::vector<TextLine> &lines) {
  auto marker_only = [](const std::string &text) {
    size_t i = 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    const size_t begin = i;
    while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
    if (i == begin || i >= text.size() ||
        (text[i] != ':' && text[i] != '.' && text[i] != ')'))
      return false;
    ++i;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    return i == text.size();
  };
  auto starts_step = [](const std::string &text) {
    size_t i = 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    const size_t begin = i;
    while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) ++i;
    return i > begin && i < text.size() && text[i] == ':';
  };
  std::vector<std::string> items;
  std::string pending_marker;
  for (const auto &line : lines) {
    const auto text = Strip(line.text);
    if (text.empty())
      continue;
    if (marker_only(text)) {
      if (!items.empty() && !starts_step(items.back()) &&
          items.back() != "do" && items.back() != "then") {
        items.back() = text + " " + items.back();
      } else {
        pending_marker = text;
      }
      continue;
    }
    if (!pending_marker.empty()) {
      if (!starts_step(text))
        items.push_back(pending_marker + " " + text);
      else
        items.push_back(text);
      pending_marker.clear();
      continue;
    }
    if (!items.empty() && (text == "do" || text == "then")) {
      items.back() += " " + text;
      continue;
    }
    items.push_back(text);
  }
  for (size_t i = 0; i + 1 < items.size(); ++i) {
    if (!starts_step(items[i]) && items[i].find("B ") == 0 &&
        items[i].find('=') != std::string::npos &&
        items[i + 1].find("while") != std::string::npos) {
      const auto do_pos = items[i + 1].rfind(" do");
      if (do_pos == std::string::npos)
        items[i + 1] += " " + items[i];
      else
        items[i + 1].insert(do_pos, " " + items[i]);
      items.erase(items.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
  }
  std::string out;
  for (const auto &item : items) {
    if (!out.empty())
      out += "  \n";
    out += item;
  }
  return out;
}
bool NumericImageCaptionToken(const std::string &value) {
  const auto text = Strip(value);
  if (text.empty())
    return false;
  bool has_digit = false;
  for (const unsigned char ch : text) {
    if (std::isdigit(ch)) {
      has_digit = true;
      continue;
    }
    if (ch != '.' && ch != '-')
      return false;
  }
  return has_digit;
}
std::string BuildImageOcrCaption(std::vector<TextLine> lines) {
  std::stable_sort(lines.begin(), lines.end(), [](const auto &a, const auto &b) {
    if (a.bbox.y1 != b.bbox.y1)
      return a.bbox.y1 < b.bbox.y1;
    return a.bbox.x1 < b.bbox.x1;
  });
  std::string caption;
  for (const auto &line : lines) {
    const auto text = Strip(line.text);
    if (text.empty() || line.confidence <= .6f || NumericImageCaptionToken(text))
      continue;
    if (!caption.empty())
      caption += ' ';
    caption += text;
  }
  return caption;
}
bool MergeableText(const DocumentBlock &block) {
  return block.type == "text" || block.type == "content" ||
         block.type == "abstract" || block.type == "aside_text" ||
         block.type == "reference_content" || block.type == "vertical_text";
}
bool EndsSentence(const std::string &value) {
  const auto text = Strip(value);
  if (text.empty())
    return true;
  const char last = text.back();
  if (last == '.' || last == '?' || last == '!' || last == ';' || last == ':')
    return true;
  for (const auto *ending : {"\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F",
                             "\xEF\xBC\x9B", "\xEF\xBC\x9A"}) {
    const size_t size = std::char_traits<char>::length(ending);
    if (text.size() >= size && text.compare(text.size() - size, size, ending) == 0)
      return true;
  }
  return false;
}
float Intersection(const BBox &a, const BBox &b);
struct OrientedTable {
  cv::Mat image;
  cv::Mat wired_image;
  std::vector<TextLine> lines;
  std::vector<TextLine> inline_objects;
  std::vector<BBox> inline_masks;
  std::vector<BBox> formula_masks;
  int rotation = 0;
  int original_width = 0;
  int original_height = 0;
  cv::Rect source_rect;
};
void OrientTables(std::vector<OrientedTable> &tables, OcrModel &ocr) {
  struct Task { size_t table; int angle; size_t start,end; };
  std::vector<Task> tasks;std::vector<cv::Mat> crops;
  {
  auto detection_phase=ocr.BeginDetectionPhase();
  for(size_t index=0;index<tables.size();++index) {
    const auto &image=tables[index].image;
    const auto initial=ocr.DetectQuads(image);
    size_t vertical=0;
    for(const auto &q:initial){const float h=q[2].y-q[0].y,w=q[2].x-q[0].x;if(h>0 && w/h<.8f)++vertical;}
    if(vertical<3 || vertical<initial.size()*.28)continue;
    for(int angle:{0,-1,1}) {
      cv::Mat rotated;
      if(angle)cv::rotate(image,rotated,angle<0?cv::ROTATE_90_COUNTERCLOCKWISE:cv::ROTATE_90_CLOCKWISE);
      else rotated=image;
      const auto boxes=angle?ocr.DetectQuads(rotated):initial;
      std::set<size_t> samples;
      if(boxes.size()<=18){for(size_t i=0;i<boxes.size();++i)samples.insert(i);}
      else for(int i=0;i<18;++i)samples.insert(size_t(std::nearbyint(i*(boxes.size()-1)/17.0)));
      const size_t begin=crops.size();
      for(size_t i:samples) {
        float x1=rotated.cols,y1=rotated.rows,x2=0,y2=0;
        for(const auto &p:boxes[i]){x1=std::min(x1,p.x);y1=std::min(y1,p.y);x2=std::max(x2,p.x);y2=std::max(y2,p.y);}
        const int left=std::max(0,int(std::floor(x1))),top=std::max(0,int(std::floor(y1)));
        const int right=std::min(rotated.cols,int(std::ceil(x2))),bottom=std::min(rotated.rows,int(std::ceil(y2)));
        if(right>left && bottom>top)crops.push_back(rotated(cv::Rect(left,top,right-left,bottom-top)).clone());
      }
      if(crops.size()-begin<5)crops.resize(begin);
      tasks.push_back({index,angle,begin,crops.size()});
    }
  }
  }
  const auto recognized=ocr.Recognize(crops);
  struct Score { double mean=0;size_t count=0,characters=0; };
  std::vector<std::array<Score,3>> scores(tables.size());
  for(const auto &task:tasks) {
    Score score;double sum=0;
    for(size_t i=task.start;i<task.end;++i) {
      const auto &r=recognized[i];
      if(r.first.find_first_not_of(" \t\r\n")==std::string::npos)continue;
      sum+=r.second;++score.count;
      for(unsigned char c:r.first)if((c&0xc0)!=0x80)++score.characters;
    }
    score.mean=score.count>=5?sum/score.count:0;
    scores[task.table][task.angle==0?0:task.angle<0?1:2]=score;
  }
  for(size_t i=0;i<tables.size();++i) {
    const auto &s=scores[i];if(s[0].mean>=.9)continue;
    size_t best=0;
    for(size_t j=1;j<3;++j)if(std::tie(s[j].mean,s[j].count,s[j].characters)>std::tie(s[best].mean,s[best].count,s[best].characters))best=j;
    if(best==0 || s[best].mean-s[0].mean<.08)continue;
    tables[i].rotation=best==1?-1:1;
    cv::rotate(tables[i].image,tables[i].image,best==1?cv::ROTATE_90_COUNTERCLOCKWISE:cv::ROTATE_90_CLOCKWISE);
    cv::rotate(tables[i].wired_image,tables[i].wired_image,best==1?cv::ROTATE_90_COUNTERCLOCKWISE:cv::ROTATE_90_CLOCKWISE);
  }
}
BBox RotateTableBox(const BBox &box, const OrientedTable &table) {
  if (table.rotation == 0)
    return box;
  std::array<cv::Point2f, 4> corners{
      {{box.x1, box.y1}, {box.x2, box.y1}, {box.x2, box.y2}, {box.x1, box.y2}}};
  float x1 = 1e30f, y1 = 1e30f, x2 = -1e30f, y2 = -1e30f;
  for (auto point : corners) {
    cv::Point2f rotated;
    if (table.rotation > 0)
      rotated = {static_cast<float>(table.original_height - 1) - point.y,
                 point.x};
    else
      rotated = {point.y,
                 static_cast<float>(table.original_width - 1) - point.x};
    x1 = std::min(x1, rotated.x);
    y1 = std::min(y1, rotated.y);
    x2 = std::max(x2, rotated.x);
    y2 = std::max(y2, rotated.y);
  }
  return {x1, y1, x2, y2};
}
void AddEmbeddedTableContent(OrientedTable &table,
                             std::vector<TextLine> embedded) {
  for (auto &item : embedded)
    item.bbox = RotateTableBox(item.bbox, table);
  table.lines.erase(std::remove_if(table.lines.begin(), table.lines.end(),
                                   [&](const TextLine &line) {
                                     for (const auto &item : embedded)
                                       if (line.bbox.Area() > 0 &&
                                           Intersection(line.bbox, item.bbox) /
                                                   line.bbox.Area() >
                                               .35f)
                                         return true;
                                     return false;
                                   }),
                    table.lines.end());
  table.lines.insert(table.lines.end(), embedded.begin(), embedded.end());
  std::stable_sort(
      table.lines.begin(), table.lines.end(), [](const auto &a, const auto &b) {
        const float ay = (a.bbox.y1 + a.bbox.y2) / 2,
                    by = (b.bbox.y1 + b.bbox.y2) / 2;
        if (std::abs(ay - by) >
            std::max(3.0f, std::min(a.bbox.Height(), b.bbox.Height()) * .55f))
          return ay < by;
        return a.bbox.x1 < b.bbox.x1;
      });
}
bool VisualLayoutType(const std::string &type) {
  return type == "image" || type == "chart" || type == "table" ||
         type == "display_formula" || type == "inline_formula" ||
         type == "seal";
}

double EnvironmentRatio(const char *name, double fallback) {
  const char *value = std::getenv(name);
  if (!value || !*value)
    return fallback;
  try {
    return std::stod(value);
  } catch (...) {
    return fallback;
  }
}

cv::Rect FormulaCropRect(const BBox &bbox, int width, int height) {
  int x1 = std::clamp(static_cast<int>(std::floor(bbox.x1)), 0, width),
      y1 = std::clamp(static_cast<int>(std::floor(bbox.y1)), 0, height),
      x2 = std::clamp(static_cast<int>(std::ceil(bbox.x2)), 0, width),
      y2 = std::clamp(static_cast<int>(std::ceil(bbox.y2)), 0, height);
  if (x2 <= x1 || y2 <= y1)
    return {};
  // Match MinerU's UniMERNet crop policy.  Layout boxes can clip subscripts,
  // fraction denominators and summation limits; crop-margin preprocessing
  // removes harmless white padding afterwards.
  const int box_height = y2 - y1;
  const double top = EnvironmentRatio("MINERU_MFR_PAD_TOP", .1),
               bottom = EnvironmentRatio("MINERU_MFR_PAD_BOTTOM", .3);
  y1 = std::max(0, static_cast<int>(y1 - box_height * top));
  y2 = std::min(height, static_cast<int>(y2 + box_height * bottom));
  return {x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1)};
}

void RebuildSlideText(PageIR &page, const std::vector<TextLine> &lines,
                      const std::vector<LayoutRegion> &regions) {
  if (page.width <= page.height * 1.15f || lines.empty())
    return;
  auto original = page.blocks;
  page.blocks.erase(std::remove_if(page.blocks.begin(), page.blocks.end(),
                                   [](const DocumentBlock &block) {
                                     return Textual(block.type) ||
                                            DiscardedText(block.type) ||
                                            block.type == "list" ||
                                            block.type == "algorithm";
                                   }),
                    page.blocks.end());
  std::vector<float> heights;
  for (const auto &line : lines)
    if (!Strip(line.text).empty())
      heights.push_back(line.bbox.Height());
  std::sort(heights.begin(), heights.end());
  const float median = heights.empty() ? 1.0f : heights[heights.size() / 2];
  for (const auto &line : lines) {
    const auto text = Strip(line.text);
    if (text.empty())
      continue;
    const float cx = (line.bbox.x1 + line.bbox.x2) / 2,
                cy = (line.bbox.y1 + line.bbox.y2) / 2;
    const bool numeric =
        std::all_of(text.begin(), text.end(),
                    [](unsigned char c) { return std::isdigit(c); });
    if (numeric && text.size() <= 3)
      continue;
    bool visual = false;
    for (const auto &region : regions)
      if (VisualLayoutType(region.label) && cx >= region.bbox.x1 &&
          cx <= region.bbox.x2 && cy >= region.bbox.y1 &&
          cy <= region.bbox.y2) {
        visual = true;
        break;
      }
    if (visual)
      continue;
    std::string type;
    for (const auto &block : original)
      if ((Textual(block.type) || block.type == "list" ||
           block.type == "algorithm") &&
          cx >= block.bbox.x1 && cx <= block.bbox.x2 && cy >= block.bbox.y1 &&
          cy <= block.bbox.y2) {
        type = block.type;
        break;
      }
    if (type.empty()) {
      const bool prominent = line.bbox.Height() >= median * 1.08f ||
                             (cy < page.height * .22f && text.size() <= 240);
      type = prominent ? "paragraph_title" : "text";
    }
    DocumentBlock block;
    block.type = type;
    block.bbox = line.bbox;
    block.text = text;
    block.heading_level =
        type == "doc_title" ? 1 : (type == "paragraph_title" ? 2 : 0);
    page.blocks.push_back(std::move(block));
  }
  std::stable_sort(
      page.blocks.begin(), page.blocks.end(), [](const auto &a, const auto &b) {
        const float ay = (a.bbox.y1 + a.bbox.y2) / 2,
                    by = (b.bbox.y1 + b.bbox.y2) / 2;
        if (std::abs(ay - by) >
            std::max(3.0f, std::min(a.bbox.Height(), b.bbox.Height()) * .55f))
          return ay < by;
        return a.bbox.x1 < b.bbox.x1;
      });
  std::vector<DocumentBlock> merged;
  for (auto &block : page.blocks) {
    if (!merged.empty() && merged.back().type == "doc_title" &&
        block.type == "doc_title") {
      auto &previous = merged.back();
      const float overlap = std::max(
                      0.0f, std::min(previous.bbox.x2, block.bbox.x2) -
                                std::max(previous.bbox.x1, block.bbox.x1)),
                  width = std::min(previous.bbox.Width(), block.bbox.Width()),
                  gap = block.bbox.y1 - previous.bbox.y2;
      if (width > 0 && overlap / width >= .5f && gap <= median * 1.5f) {
        previous.text += ' ';
        previous.text += block.text;
        previous.bbox = {std::min(previous.bbox.x1, block.bbox.x1),
                         std::min(previous.bbox.y1, block.bbox.y1),
                         std::max(previous.bbox.x2, block.bbox.x2),
                         std::max(previous.bbox.y2, block.bbox.y2)};
        continue;
      }
    }
    merged.push_back(std::move(block));
  }
  page.blocks = std::move(merged);
  for (size_t i = 0; i < page.blocks.size(); ++i)
    page.blocks[i].order = static_cast<int>(i);
}

void RelabelPresentationHeaders(std::vector<LayoutRegion> &regions,
                                int page_height) {
  if (page_height <= 0)
    return;
  const float top_boundary = page_height * .5f;
  for (auto &region : regions) {
    if (region.label != "header")
      continue;
    const float center = (region.bbox.y1 + region.bbox.y2) / 2;
    if (center <= top_boundary)
      region.label = "paragraph_title";
  }
}

bool FormulaOnlyNativeLine(const std::string &value) {
  const auto text = Strip(value);
  if (text.empty())
    return true;
  // Native PDF text inside a detected formula region is often exposed as a
  // short ASCII equation (for example ``Yt = ...``).  Keep prose that was
  // accidentally included in that region, but do not duplicate the formula
  // block itself.
  size_t math = 0, alpha = 0;
  for (const unsigned char ch : text) {
    if (ch == '=' || ch == '+' || ch == '-' || ch == '/' || ch == '*' ||
        ch == '^' || ch == '\\' || ch == '(' || ch == ')' ||
        ch == '<' || ch == '>' || ch == '%' || ch == '|')
      ++math;
    if (std::isalpha(ch) || std::isdigit(ch))
      ++alpha;
  }
  return text.size() <= 80 && math >= 1 && math * 3 >= alpha;
}

bool FragmentCoveredByFormula(const BBox &fragment,
                              const std::vector<BBox> &formulas) {
  if (fragment.Area() <= 0)
    return false;
  const float cx = (fragment.x1 + fragment.x2) / 2,
              cy = (fragment.y1 + fragment.y2) / 2;
  for (const auto &formula : formulas) {
    const float overlap = Intersection(fragment, formula) / fragment.Area();
    if (overlap > .35f ||
        (cx >= formula.x1 && cx <= formula.x2 && cy >= formula.y1 &&
         cy <= formula.y2))
      return true;
  }
  return false;
}

std::string TextOutsideFormulas(const TextLine &line,
                                const std::vector<BBox> &formulas) {
  if (line.fragments.empty()) {
    if (FragmentCoveredByFormula(line.bbox, formulas))
      return {};
    return Strip(line.text);
  }
  std::string text;
  for (const auto &fragment : line.fragments) {
    const auto value = Strip(fragment.text);
    if (value.empty() || FragmentCoveredByFormula(fragment.bbox, formulas))
      continue;
    if (!text.empty())
      text.push_back(' ');
    text += value;
  }
  return Strip(std::move(text));
}

bool TextFragmentsAlreadyPresent(const TextLine &line,
                                 const std::vector<BBox> &formulas,
                                 const std::string &block_text) {
  if (line.fragments.empty() || block_text.empty())
    return false;
  size_t position = 0, kept = 0;
  for (const auto &fragment : line.fragments) {
    const auto value = Strip(fragment.text);
    if (value.empty() || FragmentCoveredByFormula(fragment.bbox, formulas))
      continue;
    const auto found = block_text.find(value, position);
    if (found == std::string::npos)
      return false;
    position = found + value.size();
    ++kept;
  }
  return kept > 0;
}

void RecoverUncoveredTextLayerLines(
    PageIR &page, const std::vector<TextLine> &lines,
    const std::vector<LayoutRegion> &regions, bool presentation = false,
    bool recover_visual_text = false, bool recover_unassigned = false) {
  if (lines.empty())
    return;
  std::vector<BBox> formula_boxes;
  for (const auto &region : regions)
    if (region.label == "display_formula" || region.label == "inline_formula")
      formula_boxes.push_back(region.bbox);
  std::vector<DocumentBlock> recovered_blocks;
  for (const auto &line : lines) {
    // Poppler may expose prose and native formula glyphs on the same visual
    // line.  Recover the prose fragments only; MFR is the canonical source
    // for every detected formula region.
    std::string text;
    BBox recovery_bbox = line.bbox;
    bool has_recovery_bbox = false;
    if (presentation && !line.fragments.empty()) {
      for (const auto &fragment : line.fragments) {
        const auto value = Strip(fragment.text);
        if (value.empty() || FragmentCoveredByFormula(fragment.bbox,
                                                       formula_boxes))
          continue;
        const float fragment_cx = (fragment.bbox.x1 + fragment.bbox.x2) / 2,
                    fragment_cy = (fragment.bbox.y1 + fragment.bbox.y2) / 2;
        bool present = false;
        for (const auto &block : page.blocks) {
          if ((!Textual(block.type) && block.type != "list") ||
              fragment_cx < block.bbox.x1 || fragment_cx > block.bbox.x2 ||
              fragment_cy < block.bbox.y1 || fragment_cy > block.bbox.y2)
            continue;
          if (block.text.find(value) != std::string::npos) {
            present = true;
            break;
          }
        }
        if (present)
          continue;
        if (!text.empty())
          text.push_back(' ');
        text += value;
        if (!has_recovery_bbox) {
          recovery_bbox = fragment.bbox;
          has_recovery_bbox = true;
        } else {
          recovery_bbox = {std::min(recovery_bbox.x1, fragment.bbox.x1),
                           std::min(recovery_bbox.y1, fragment.bbox.y1),
                           std::max(recovery_bbox.x2, fragment.bbox.x2),
                           std::max(recovery_bbox.y2, fragment.bbox.y2)};
        }
      }
    } else {
      text = TextOutsideFormulas(line, formula_boxes);
      has_recovery_bbox = !text.empty();
    }
    if (text.empty())
      continue;
    const bool vertical_line = line.vertical;
    const float cx = (recovery_bbox.x1 + recovery_bbox.x2) / 2,
                cy = (recovery_bbox.y1 + recovery_bbox.y2) / 2;
    // Keep the layout model's reading-order identity.  A line can be inside
    // nested regions (for example prose accidentally classified as a formula),
    // so choose the smallest containing region as its recovery anchor.
    const LayoutRegion *anchor = nullptr, *text_anchor = nullptr;
    bool textual_region = false, discarded_region = false,
         visual_region = false, dense_visual_region = false,
         formula_region = false;
    for (const auto &region : regions) {
      if (cx < region.bbox.x1 || cx > region.bbox.x2 ||
          cy < region.bbox.y1 || cy > region.bbox.y2)
        continue;
      if (!anchor || region.bbox.Area() < anchor->bbox.Area() ||
          (region.bbox.Area() == anchor->bbox.Area() &&
           region.order < anchor->order))
        anchor = &region;
      if (Textual(region.label)) {
        textual_region = true;
        if (!text_anchor || region.bbox.Area() < text_anchor->bbox.Area() ||
            (region.bbox.Area() == text_anchor->bbox.Area() &&
             region.order < text_anchor->order))
          text_anchor = &region;
      }
      if (DiscardedText(region.label))
        discarded_region = true;
      if (VisualLayoutType(region.label)) {
        visual_region = true;
        formula_region = formula_region ||
                         region.label == "display_formula" ||
                         region.label == "inline_formula";
        if (recover_visual_text && region.label != "display_formula" &&
            region.label != "inline_formula") {
          size_t substantial_lines = 0, text_bytes = 0;
          for (const auto &candidate : lines) {
            const float candidate_cx =
                            (candidate.bbox.x1 + candidate.bbox.x2) / 2,
                        candidate_cy =
                            (candidate.bbox.y1 + candidate.bbox.y2) / 2;
            if (candidate_cx < region.bbox.x1 ||
                candidate_cx > region.bbox.x2 ||
                candidate_cy < region.bbox.y1 ||
                candidate_cy > region.bbox.y2)
              continue;
            const auto candidate_text = Strip(candidate.text);
            if (candidate_text.size() >= 20)
              ++substantial_lines;
            text_bytes += candidate_text.size();
          }
          dense_visual_region = dense_visual_region ||
                                (substantial_lines >= 4 && text_bytes >= 240);
        }
      }
    }
    // Inline-formula boxes are intentionally nested inside a paragraph.  A
    // recovered native text fragment must keep the paragraph's reading-order
    // identity; inheriting the smaller formula box order can place the middle
    // of a sentence before its opening lines.  Formula-only/misclassified
    // prose still falls back to the smallest containing non-text region.
    if (text_anchor)
      anchor = text_anchor;
    if (!anchor && (regions.empty() || recover_unassigned)) {
      // Native extraction fallback: when the layout model did not provide a
      // containing region, retain the line and let text-presence checks below
      // suppress duplicates. This is important for papers whose prose is
      // embedded in mixed figure/text pages.
      static LayoutRegion fallback;
      fallback = {};
      fallback.label = "text";
      fallback.order = static_cast<int>(std::lround(cy));
      anchor = &fallback;
      textual_region = true;
    }
    if (!anchor)
      continue;
    if (vertical_line && anchor->label != "vertical_text" &&
        anchor->label != "aside_text")
      continue;
    // Lines already assigned to a text/header/footer region are handled by
    // the normal path.  Tables, images and charts have their own extractors;
    // recovering their OCR/native lines would create duplicate content.
    if (discarded_region ||
        (visual_region && !formula_region && !dense_visual_region) ||
        (!textual_region && !formula_region &&
         !(dense_visual_region && visual_region)))
      continue;
    if (formula_region && line.fragments.empty() &&
        FormulaOnlyNativeLine(text))
      continue;
    bool already_present = false;
    for (const auto &block : page.blocks) {
      if (!Textual(block.type) && block.type != "list")
        continue;
      // A layout block's bbox can be much larger than the text it actually
      // contributed (this is the failure mode that dropped the first 3.3
      // paragraph).  Treat a line as covered only when its text is present in
      // the emitted block, or when it is a tiny line inside a genuinely
      // represented block.  Never use bbox containment alone for long prose.
      const bool text_present = !block.text.empty() &&
                                block.text.find(text) != std::string::npos;
      const bool fragments_present =
          TextFragmentsAlreadyPresent(line, formula_boxes, block.text);
      const bool tiny_line = text.size() < 8 &&
                             cx >= block.bbox.x1 && cx <= block.bbox.x2 &&
                             cy >= block.bbox.y1 && cy <= block.bbox.y2;
      if (text_present || fragments_present || tiny_line) {
        already_present = true;
        break;
      }
    }
    if (already_present)
      continue;
    DocumentBlock recovered;
    recovered.type = "text";
    recovered.bbox = recovery_bbox;
    recovered.text = text;
    recovered.order = anchor->order;
    recovered_blocks.push_back(std::move(recovered));
  }
  std::stable_sort(recovered_blocks.begin(), recovered_blocks.end(),
                   [](const auto &a, const auto &b) {
                     if (a.order != b.order)
                       return a.order < b.order;
                     const float ay = (a.bbox.y1 + a.bbox.y2) / 2,
                                 by = (b.bbox.y1 + b.bbox.y2) / 2;
                     if (ay != by)
                       return ay < by;
                     if (a.bbox.x1 != b.bbox.x1)
                       return a.bbox.x1 < b.bbox.x1;
                     return a.bbox.x2 < b.bbox.x2;
                   });
  // A missed layout paragraph is commonly recovered as several native PDF
  // lines.  Keep those lines in one Markdown paragraph; otherwise every line
  // becomes a separate block with a blank line between it and the next one.
  std::vector<DocumentBlock> merged_recovered;
  BBox previous_line_bbox;
  int previous_order = -1;
  float previous_line_height = 0;
  for (auto &block : recovered_blocks) {
    bool merge = false;
    if (!merged_recovered.empty() && block.order == previous_order) {
      const float overlap =
                      std::max(0.0f, std::min(previous_line_bbox.x2,
                                             block.bbox.x2) -
                                         std::max(previous_line_bbox.x1,
                                                  block.bbox.x1)),
                  width = std::min(previous_line_bbox.Width(),
                                   block.bbox.Width()),
                   gap = block.bbox.y1 - previous_line_bbox.y2,
                   line_height = std::min(previous_line_height,
                                          block.bbox.Height());
      bool separator = false;
      for (const auto &existing : page.blocks) {
        if (existing.bbox.y1 >= previous_line_bbox.y2 &&
            existing.bbox.y2 <= block.bbox.y1 &&
            (!Textual(existing.type) || existing.heading_level > 0)) {
          separator = true;
          break;
        }
      }
      merge = !separator && width > 0 && overlap / width >= .45f &&
              gap >= -std::max(3.0f, line_height * .25f) &&
              gap <= std::max(20.0f, line_height * 1.8f);
    }
    previous_line_bbox = block.bbox;
    previous_order = block.order;
    previous_line_height = block.bbox.Height();
    if (merge) {
      auto &previous = merged_recovered.back();
      AppendLine(previous.text, block.text);
      previous.bbox = {std::min(previous.bbox.x1, block.bbox.x1),
                       std::min(previous.bbox.y1, block.bbox.y1),
                       std::max(previous.bbox.x2, block.bbox.x2),
                       std::max(previous.bbox.y2, block.bbox.y2)};
    } else {
      merged_recovered.push_back(std::move(block));
    }
  }
  page.blocks.insert(page.blocks.end(),
                     std::make_move_iterator(merged_recovered.begin()),
                     std::make_move_iterator(merged_recovered.end()));
  // Regions are emitted in reading order.  Recovered lines inherit the
  // containing region order, so sort by that order first and use coordinates
  // only as a tie-breaker within one region.  A page-wide y/x sort would turn
  // a two-column document back into row-major order.
  std::stable_sort(
       page.blocks.begin(), page.blocks.end(), [](const auto &a, const auto &b) {
         if (a.order != b.order)
           return a.order < b.order;
         const float ay = (a.bbox.y1 + a.bbox.y2) / 2,
                     by = (b.bbox.y1 + b.bbox.y2) / 2;
         if (ay != by)
           return ay < by;
         if (a.bbox.x1 != b.bbox.x1)
           return a.bbox.x1 < b.bbox.x1;
         return a.bbox.x2 < b.bbox.x2;
       });
  for (size_t i = 0; i < page.blocks.size(); ++i)
    page.blocks[i].order = static_cast<int>(i);
}

void FinalizePageBlocksImpl(PageIR &page) {
  page.blocks.erase(
      std::remove_if(page.blocks.begin(), page.blocks.end(), [](const auto &b) {
        // Region labels identify running page content. Wording such as
        // "University" or "e-mail:" is also valid body/affiliation text and
        // must not become a deletion rule for the lower part of page one.
        return b.type == "header" || b.type == "footer";
      }),
      page.blocks.end());
  for (auto &block : page.blocks) {
    if (block.type == "doc_title")
      block.heading_level = 1;
    else if (block.type == "paragraph_title")
      block.heading_level = 2;
    if (block.type == "paragraph_title") {
      // Region OCR can include the preceding line's tail in a compact heading
      // crop.  A trailing hierarchical section marker is a safe boundary:
      // keep "2.2 技术路线" from "...图2... 2.2 技术路线".
      static const std::regex numbered_suffix(
          R"((\d+(?:\.\d+)+\s+\S.*)$)");
      std::smatch match;
      if (std::regex_search(block.text, match, numbered_suffix))
        block.text = match[1].str();
    }
    // Some Chinese PDFs encode the final affiliation marker as ordinary
    // baseline text although earlier authors use real superscript runs.
    // Normalize only author-like lines that already contain superscripts.
    if (block.text.find("<sup>") != std::string::npos) {
      static const std::regex displaced_affiliations(
          R"((</sup>)\s*(\d+\s*，\s*\d+)\s*，\s*(\S+)\s*$)");
      block.text = std::regex_replace(
          block.text, displaced_affiliations, "$1 ，$3 <sup>$2</sup>");
      static const std::regex trailing_affiliations(
          R"((\S+)\s+(\d+\s*，\s*\d+)\s*$)");
      block.text = std::regex_replace(
          block.text, trailing_affiliations, "$1 <sup>$2</sup>");
    }
  }
  // A continuation marker describes the source page composition; it is not a
  // safe deletion boundary.  Keep every detected block and let reading-order
  // recovery place the inset, even when the resulting order is imperfect.
  if (page.width > page.height * 1.15f) {
    std::vector<DocumentBlock> merged;
    for (auto &block : page.blocks) {
      if (!merged.empty() && MergeableText(merged.back()) &&
          MergeableText(block)) {
        auto &previous = merged.back();
        const float overlap = std::max(
                        0.0f, std::min(previous.bbox.x2, block.bbox.x2) -
                                  std::max(previous.bbox.x1, block.bbox.x1)),
                    reference =
                        std::min(previous.bbox.Width(), block.bbox.Width()),
                    gap = block.bbox.y1 - previous.bbox.y2;
        if (reference > 0 && overlap / reference >= .5f &&
            gap <= std::max(12.0f, page.height * .015f)) {
          if (!previous.text.empty() && previous.text.back() == '-')
            previous.text.pop_back();
          else if (!previous.text.empty())
            previous.text.push_back(' ');
          previous.text += block.text;
          previous.bbox = {std::min(previous.bbox.x1, block.bbox.x1),
                           std::min(previous.bbox.y1, block.bbox.y1),
                           std::max(previous.bbox.x2, block.bbox.x2),
                           std::max(previous.bbox.y2, block.bbox.y2)};
          continue;
        }
      }
      merged.push_back(std::move(block));
    }
    page.blocks = std::move(merged);
  }
  // A paragraph containing inline formulas is occasionally split by the
  // detector into a prose block, a formula-line block and a short final line.
  // MinerU keeps those spans in one text block.  Rejoin only consecutive,
  // vertically adjacent text blocks in the same column when the preceding
  // text has no sentence terminator; ordinary paragraph boundaries remain
  // untouched.
  std::vector<DocumentBlock> joined;
  for (auto &block : page.blocks) {
    bool merge = false;
    if (!joined.empty() && MergeableText(joined.back()) &&
        MergeableText(block) && joined.back().heading_level == 0 &&
        block.heading_level == 0 && !EndsSentence(joined.back().text)) {
      const auto &previous = joined.back();
      const float overlap =
                      std::max(0.0f, std::min(previous.bbox.x2, block.bbox.x2) -
                                         std::max(previous.bbox.x1, block.bbox.x1)),
                  width = std::min(previous.bbox.Width(), block.bbox.Width()),
                  gap = block.bbox.y1 - previous.bbox.y2,
                  max_gap = std::max(24.0f, page.height * .04f);
      const bool formula_context = previous.text.find('$') != std::string::npos,
                 short_tail = block.bbox.Width() <= previous.bbox.Width() * .65f;
      merge = (formula_context || short_tail) && width > 0 &&
              overlap / width >= .5f && gap >= -3.0f && gap <= max_gap;
    }
    if (!merge) {
      joined.push_back(std::move(block));
      continue;
    }
    auto &previous = joined.back();
    AppendLine(previous.text, block.text);
    previous.bbox = {std::min(previous.bbox.x1, block.bbox.x1),
                     std::min(previous.bbox.y1, block.bbox.y1),
                     std::max(previous.bbox.x2, block.bbox.x2),
                     std::max(previous.bbox.y2, block.bbox.y2)};
  }
  page.blocks = std::move(joined);
  // Recovery is deliberately conservative so text misclassified as a formula
  // cannot disappear.  On dense two-column papers it can nevertheless emit a
  // short native-text fragment inside an already complete layout paragraph.
  // Remove only clear containment duplicates: both blocks must be ordinary
  // text, the larger box must cover almost all of the smaller box, and its
  // emitted text must be substantially more complete.
  std::vector<bool> duplicate(page.blocks.size(), false);
  auto comparable_text = [](const std::string &text) {
    std::string value;
    value.reserve(text.size());
    for (const unsigned char ch : text)
      if (std::isalnum(ch) || ch >= 0x80)
        value.push_back(static_cast<char>(std::tolower(ch)));
    return value;
  };
  for (size_t i = 0; i < page.blocks.size(); ++i) {
    if (!MergeableText(page.blocks[i]) || page.blocks[i].heading_level > 0)
      continue;
    for (size_t j = 0; j < page.blocks.size(); ++j) {
      if (i == j || !MergeableText(page.blocks[j]) ||
          page.blocks[j].heading_level > 0 ||
          page.blocks[j].bbox.Area() <= page.blocks[i].bbox.Area() * 1.05f ||
          page.blocks[j].text.size() < page.blocks[i].text.size() * 1.25f)
        continue;
      const float covered =
          page.blocks[i].bbox.Area() > 0
              ? Intersection(page.blocks[i].bbox, page.blocks[j].bbox) /
                    page.blocks[i].bbox.Area()
              : 0.0f;
      if (covered >= .82f) {
        duplicate[i] = true;
        break;
      }
      const auto small = comparable_text(page.blocks[i].text);
      const auto large = comparable_text(page.blocks[j].text);
      if (small.size() >= 24 && large.size() >= small.size() * 1.15f &&
          large.find(small) != std::string::npos) {
        duplicate[i] = true;
        break;
      }
    }
  }
  std::vector<DocumentBlock> deduplicated;
  deduplicated.reserve(page.blocks.size());
  for (size_t i = 0; i < page.blocks.size(); ++i)
    if (!duplicate[i])
      deduplicated.push_back(std::move(page.blocks[i]));
  page.blocks = std::move(deduplicated);
  for (size_t i = 0; i < page.blocks.size(); ++i)
    page.blocks[i].order = static_cast<int>(i);
}

float Intersection(const BBox &a, const BBox &b) {
  return std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1)) *
         std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
}
std::string Strip(std::string value) {
  auto keep = [](unsigned char ch) { return !std::isspace(ch); };
  value.erase(value.begin(), std::find_if(value.begin(), value.end(), keep));
  value.erase(std::find_if(value.rbegin(), value.rend(), keep).base(),
              value.end());
  return value;
}
void MergeInlineFormulas(PageIR &page, const std::vector<TextLine> &lines) {
  std::vector<bool> consumed(page.blocks.size());
  for (size_t text_index = 0; text_index < page.blocks.size(); ++text_index) {
    auto &text = page.blocks[text_index];
    if ((!Textual(text.type) && text.type != "list") ||
        text.type == "formula_number" || text.type == "algorithm")
      continue;
    std::vector<size_t> formulas;
    for (size_t formula_index = 0; formula_index < page.blocks.size();
         ++formula_index) {
      const auto &formula = page.blocks[formula_index];
      if (formula.type != "inline_formula" || formula.latex.empty())
        continue;
      const float cx = (formula.bbox.x1 + formula.bbox.x2) / 2,
                  cy = (formula.bbox.y1 + formula.bbox.y2) / 2;
      if (cx >= text.bbox.x1 && cx <= text.bbox.x2 && cy >= text.bbox.y1 &&
          cy <= text.bbox.y2)
        formulas.push_back(formula_index);
    }
    if (formulas.empty())
      continue;
    struct Piece {
      BBox bbox;
      std::string value;
    };
    std::vector<Piece> pieces;
    std::vector<BBox> formula_boxes;
    formula_boxes.reserve(formulas.size());
    for (size_t index : formulas)
      formula_boxes.push_back(page.blocks[index].bbox);
    for (const auto &line : LinesInRegion(lines, text.bbox)) {
      if (!line.fragments.empty()) {
        for (const auto &fragment : line.fragments) {
          const auto value = Strip(fragment.text);
          if (!value.empty() &&
              !FragmentCoveredByFormula(fragment.bbox, formula_boxes))
            pieces.push_back({fragment.bbox, value});
        }
      } else {
        const auto value = TextOutsideFormulas(line, formula_boxes);
        if (!value.empty())
          pieces.push_back({line.bbox, value});
      }
    }
    for (size_t index : formulas) {
      pieces.push_back(
          {page.blocks[index].bbox, "$" + page.blocks[index].latex + "$"});
      consumed[index] = true;
    }
    std::stable_sort(pieces.begin(), pieces.end(),
                     [](const Piece &a, const Piece &b) {
                       return (a.bbox.y1 + a.bbox.y2) < (b.bbox.y1 + b.bbox.y2);
                     });
    std::vector<float> heights;
    for (const auto &piece : pieces)
      heights.push_back(piece.bbox.Height());
    std::nth_element(heights.begin(), heights.begin() + heights.size() / 2,
                     heights.end());
    const float tolerance = std::max(3.0f, heights[heights.size() / 2] * .6f);
    for (size_t begin = 0; begin < pieces.size();) {
      size_t end = begin + 1;
      const float center = (pieces[begin].bbox.y1 + pieces[begin].bbox.y2) / 2;
      while (end < pieces.size() &&
             std::abs((pieces[end].bbox.y1 + pieces[end].bbox.y2) / 2 -
                      center) <= tolerance)
        ++end;
      std::stable_sort(
          pieces.begin() + begin, pieces.begin() + end,
          [](const Piece &a, const Piece &b) { return a.bbox.x1 < b.bbox.x1; });
      begin = end;
    }
    text.text.clear();
    for (const auto &piece : pieces) {
      if (!text.text.empty())
        text.text.push_back(' ');
      text.text += piece.value;
    }
  }
  std::vector<DocumentBlock> kept;
  for (size_t i = 0; i < page.blocks.size(); ++i)
    if (!consumed[i])
      kept.push_back(std::move(page.blocks[i]));
  page.blocks = std::move(kept);
}
void MergeFormulaNumbers(PageIR &page) {
  std::vector<bool> consumed(page.blocks.size());
  for (size_t number_index = 0; number_index < page.blocks.size();
       ++number_index) {
    const auto &number = page.blocks[number_index];
    if (number.type != "formula_number" || number.text.empty())
      continue;
    size_t best = page.blocks.size();
    float best_score = 0;
    for (size_t formula_index = 0; formula_index < page.blocks.size();
         ++formula_index) {
      const auto &formula = page.blocks[formula_index];
      if (formula.type != "display_formula" || formula.latex.empty())
        continue;
      const float vertical = std::max(
                      0.0f, std::min(number.bbox.y2, formula.bbox.y2) -
                                std::max(number.bbox.y1, formula.bbox.y1)),
                  reference =
                      std::min(number.bbox.Height(), formula.bbox.Height()),
                  score = reference > 0 ? vertical / reference : 0;
      if (score > best_score) {
        best_score = score;
        best = formula_index;
      }
    }
    if (best < page.blocks.size() && best_score >= .3f) {
      page.blocks[best].formula_number = Strip(number.text);
      consumed[number_index] = true;
    }
  }
  std::vector<DocumentBlock> kept;
  for (size_t i = 0; i < page.blocks.size(); ++i)
    if (!consumed[i])
      kept.push_back(std::move(page.blocks[i]));
  page.blocks = std::move(kept);
}
} // namespace

void RestoreFrontMatterFields(PageIR &page,
                              const std::vector<TextLine> &lines) {
  RestoreFrontMatterFieldsImpl(page, lines);
}

void FinalizePageBlocks(PageIR &page) { FinalizePageBlocksImpl(page); }

DocumentIR DocumentPipeline::Run(
    const std::vector<cv::Mat> &pages, const SpacemiT::ConvertOptions &options,
    const fs::path &output_dir, const PipelineProgressFn &progress,
    const LogFn &log, const ModelLoadFn &model_load,
    std::atomic<bool> *cancelled, int page_offset,
    const std::vector<std::vector<TextLine>> *text_layers,
    const std::vector<cv::Mat> *formula_pages, bool presentation, bool region_ocr,
    const std::vector<PdfTextPage> *native_text_pages, bool reference_ocr) {
  OnnxSessionCache::Scope sessions(impl_->session_cache);
  (void)log;
  impl_->Ensure(options, model_load);
  DocumentIR doc;
  fs::create_directories(output_dir / "images");
  if (pages.empty())
    return doc;
  if (text_layers && text_layers->size() != pages.size())
    throw std::invalid_argument(
        "PDF text-layer page count does not match rendered pages");
  if (native_text_pages && native_text_pages->size() != pages.size())
    throw std::invalid_argument("PDF character page count does not match rendered pages");
  if (formula_pages && formula_pages->size() != pages.size())
    throw std::invalid_argument(
        "PDF formula-render page count does not match rendered pages");
  const bool exclusive =
      impl_->config.provider == SpacemiT::File2MDProvider::kSpacemiT;
  auto report = [&](const std::string &stage, const std::string &display,
                    double percentage, int current = 0, int total = 0) {
    if (progress)
      progress({stage, display, current, total, percentage});
  };
  std::vector<std::vector<LayoutRegion>> page_regions(pages.size());
  report("layout", "Layout analysis", 0.0, 0, pages.size());
  if (!impl_->layout) {
    impl_->EnsureModel(
        "layout", impl_->layout,
        [&] {
          return std::make_unique<LayoutModel>(
              impl_->config.model_dir, impl_->config.provider,
              impl_->config.intra_op_threads,
              impl_->config.cpu_intra_op_threads);
        },
        model_load);
  }
  std::vector<double> layout_times(pages.size());
  for (size_t i = 0; i < pages.size(); ++i) {
    const auto started = std::chrono::steady_clock::now();
    page_regions[i] = impl_->layout->Predict(pages[i]);
    if (presentation)
      RelabelPresentationHeaders(page_regions[i], pages[i].rows);
    layout_times[i] = ElapsedMs(started);
    report("layout", "Layout analysis", 100.0 * (i + 1) / pages.size(), i + 1,
           pages.size());
  }
  if (exclusive)
    impl_->layout.reset();
  std::vector<std::vector<TextLine>> page_lines;
  double ocr_share = 0;
  if (native_text_pages) {
    report("ocr", reference_ocr?"OCR recognition":"Native text span detection", 0, 0, pages.size());
    // MinerU's native route detects text inside each layout crop, using 8px
    // padding and the 0.25 DB box threshold. It never merges Poppler words.
    if(impl_->ocr_detector_box_threshold!=.25f)impl_->ocr.reset();
    impl_->ocr_detector_box_threshold=.25f;
    if (!impl_->ocr) impl_->EnsureModel("ocr", impl_->ocr, [&] {
      return std::make_unique<OcrModel>(impl_->config.model_dir, options.language,
          impl_->config.provider, impl_->config.intra_op_threads, true,
          impl_->config.cpu_intra_op_threads, .25f, true);
    }, model_load);
    const auto started = std::chrono::steady_clock::now();
    page_lines.resize(pages.size());
    std::vector<cv::Mat> recognition_crops;
    std::vector<std::pair<size_t,size_t>> recognition_refs;
    {
    auto detection_phase=impl_->ocr->BeginDetectionPhase();
    for(size_t pi=0;pi<pages.size();++pi) {
      auto &regions=page_regions[pi];
      std::set<int> nested;
      for(const auto &region:regions) {
        if(!Textual(region.label) && !DiscardedText(region.label) &&
           region.label!="header_image" && region.label!="footer_image" &&
           region.label!="formula_number") continue;
        for(const auto &parent:regions) {
          if(parent.order==region.order || parent.bbox.Area()<=region.bbox.Area()*1.01f)continue;
          const float intersection=std::max(0.0f,std::min(region.bbox.x2,parent.bbox.x2)-std::max(region.bbox.x1,parent.bbox.x1))*
              std::max(0.0f,std::min(region.bbox.y2,parent.bbox.y2)-std::max(region.bbox.y1,parent.bbox.y1));
          if(intersection>=region.bbox.Area()*.8f){nested.insert(region.order);break;}
        }
      }
      regions.erase(std::remove_if(regions.begin(),regions.end(),[&](const auto &r){return nested.count(r.order);}),regions.end());
      for(const auto &region:regions) {
        if(!Textual(region.label) && !DiscardedText(region.label) &&
           region.label!="header_image" && region.label!="footer_image" &&
           region.label!="formula_number") continue;
        auto rect=region.bbox.Clip(pages[pi].cols,pages[pi].rows);
        if(rect.empty())continue;
        constexpr int pad=8;
        cv::Mat crop(rect.height+2*pad,rect.width+2*pad,pages[pi].type(),cv::Scalar(255,255,255));
        pages[pi](rect).copyTo(crop(cv::Rect(pad,pad,rect.width,rect.height)));
        const cv::Mat recognition_image=reference_ocr?crop.clone():cv::Mat{};
        std::vector<BBox> local_formulas;
        for(const auto &formula:regions)
          if(formula.label=="inline_formula" || formula.label=="display_formula") {
            BBox local{formula.bbox.x1-rect.x+pad,formula.bbox.y1-rect.y+pad,
                       formula.bbox.x2-rect.x+pad,formula.bbox.y2-rect.y+pad};
            if(local.x2>=0 && local.y2>=0 && local.x1<=crop.cols && local.y1<=crop.rows)
              local_formulas.push_back(local);
            const auto mask=local.Clip(crop.cols,crop.rows);
            if(!mask.empty())crop(mask).setTo(cv::Scalar(255,255,255));
          }
        if(reference_ocr) {
          const auto quads=SplitTextQuadsAtFormulas(impl_->ocr->DetectQuads(crop),local_formulas);
          for(const auto &quad:quads) {
            if(quad[2].x-quad[0].x<3)continue;
            auto image=CropTextQuad(recognition_image,quad);
            if(image.empty())continue;
            recognition_refs.emplace_back(pi,page_lines[pi].size());
            recognition_crops.push_back(std::move(image));
            page_lines[pi].push_back({"",1,TextQuadBBox(quad,rect.x-pad,rect.y-pad),{}});
          }
          continue;
        }
        // Preserve the quadrilateral until formula splitting: MinerU keeps
        // angled detections intact. Reducing them to an enclosing rectangle
        // first can wrongly remove native PDF characters inside a formula.
        const auto quads=SplitTextQuadsAtFormulas(impl_->ocr->DetectQuads(crop),local_formulas);
        for(const auto &quad:quads) {
          if(quad[2].x-quad[0].x<3)continue;
          page_lines[pi].push_back({"",1,TextQuadBBox(quad,rect.x-pad,rect.y-pad),{}});
        }
      }
      if(reference_ocr) {
        report("ocr","OCR recognition",50.0*(pi+1)/pages.size(),pi+1,pages.size());
        continue;
      }
      // MagicModel truncates pixel boxes to integer PDF points before native
      // character matching. Half-point edges change which punctuation fits.
      const double scale=(*native_text_pages)[pi].scale;
      for(auto &line:page_lines[pi]) {
        auto snap=[&](float v){return float(int(v/scale)*scale);};
        line.bbox={snap(line.bbox.x1),snap(line.bbox.y1),snap(line.bbox.x2),snap(line.bbox.y2)};
      }
      page_lines[pi].erase(std::remove_if(page_lines[pi].begin(),page_lines[pi].end(),[&](const auto &line){return line.bbox.Width()/scale<=2 || line.bbox.Height()/scale<=2;}),page_lines[pi].end());
      PrepareNativeText(page_lines[pi],(*native_text_pages)[pi],pages[pi]);
      report("ocr", "Native text span detection",100.0*(pi+1)/pages.size(),pi+1,pages.size());
    }
    }
    if(reference_ocr) {
      // Recognition is grouped across the whole page window, in layout/crop
      // order, before geometric filtering. Per-page batches change padding
      // widths and therefore model outputs.
      const auto recognized=impl_->ocr->Recognize(recognition_crops);
      static const std::set<std::string> vertical_noise={
        "（204号","（20","（2","（2号","（20号","号","（204",
        "(cid:)","(ci:)","(cd:1)","cd:)","c)","(cd:)","c","id:)",
        ":)","√:)","√i:)","−i:)","−:","i:)"};
      for(size_t n=0;n<recognition_refs.size();++n) {
        auto &line=page_lines[recognition_refs[n].first][recognition_refs[n].second];
        const auto &value=recognized[n];
        line.text=value.first;line.confidence=float(std::nearbyint(double(value.second)*1000)/1000);
        if(value.second<.5f || (value.second<.8f && line.bbox.Width()<line.bbox.Height() && vertical_noise.count(line.text)))
          line.text.clear();
      }
      for(size_t pi=0;pi<pages.size();++pi) {
        const double scale=(*native_text_pages)[pi].scale;
        for(auto &line:page_lines[pi]) {
          auto snap=[&](float v){return float(int(v/scale)*scale);};
          line.bbox={snap(line.bbox.x1),snap(line.bbox.y1),snap(line.bbox.x2),snap(line.bbox.y2)};
        }
        page_lines[pi].erase(std::remove_if(page_lines[pi].begin(),page_lines[pi].end(),[&](const auto &line){
          return line.text.empty() || line.text.find_first_not_of(" \t\r\n")==std::string::npos ||
                 line.bbox.Width()/scale<=2 || line.bbox.Height()/scale<=2;
        }),page_lines[pi].end());
      }
      report("ocr","OCR recognition",100,pages.size(),pages.size());
    }
    ocr_share=ElapsedMs(started)/pages.size();
  } else if (text_layers)
    page_lines = *text_layers;
  else {
    report("ocr", "OCR recognition", 0.0, 0, pages.size());
    std::vector<cv::Mat> det_pages = pages;
    bool mask_formulas = options.formula;
    const char *mask_env =
        std::getenv("MINERU_OCR_DET_MASK_INLINE_FORMULA_ENABLE");
    if (mask_env)
      mask_formulas = std::string(mask_env) != "0" &&
                      std::string(mask_env) != "false" &&
                      std::string(mask_env) != "False";
    if (mask_formulas)
      for (size_t i = 0; i < pages.size(); ++i) {
        bool copied = false;
        for (const auto &region : page_regions[i])
          if (region.label == "inline_formula" ||
              region.label == "display_formula") {
            if (!copied) {
              det_pages[i] = pages[i].clone();
              copied = true;
            }
            const auto rect =
                region.bbox.Clip(det_pages[i].cols, det_pages[i].rows);
            if (rect.area() > 0)
              det_pages[i](rect).setTo(cv::Scalar(255, 255, 255));
          }
      }
    if(impl_->ocr_detector_box_threshold!=.5f)impl_->ocr.reset();
    impl_->ocr_detector_box_threshold=.5f;
    if (!impl_->ocr) {
      impl_->EnsureModel(
          "ocr", impl_->ocr,
          [&] {
            return std::make_unique<OcrModel>(
                impl_->config.model_dir, options.language,
                impl_->config.provider, impl_->config.intra_op_threads, true,
                impl_->config.cpu_intra_op_threads, .5f, true);
          },
          model_load);
    }
    const auto ocr_started = std::chrono::steady_clock::now();
    page_lines = impl_->ocr->PredictBatch(det_pages, pages);
    // Direct camera images benefit from the same region-wise OCR fallback as
    // MinerU: the page detector can merge two columns into one oversized DB
    // box, while small paragraph titles remain valid layout regions.  Re-read
    // only title regions (and textual regions with no page-level line center)
    // so normal PDF/Office OCR is untouched and existing lines are preserved.
    if (region_ocr) {
      for (size_t pi = 0; pi < pages.size(); ++pi) {
        const auto page_fallback = page_lines[pi];
        std::vector<TextLine> regional_lines;
        for (const auto &region : page_regions[pi]) {
          std::vector<TextLine> region_lines;
          if (!Textual(region.label) && !DiscardedText(region.label)) continue;
          // Region OCR is useful for headings and substantial prose blocks;
          // small metadata boxes are more reliable in the page-level pass and
          // must not be re-read (otherwise author/DOI lines can duplicate).
          const bool substantial =
              region.label == "text" &&
              region.bbox.Height() >=
                  std::max(72.0f, pages[pi].rows * .05f);
          if (region.label != "paragraph_title" && !substantial) continue;
          auto rect = region.bbox.Clip(pages[pi].cols, pages[pi].rows);
          if (rect.area() <= 0) continue;
          constexpr int pad = 50;
          cv::Mat padded(rect.height + pad * 2, rect.width + pad * 2,
                         pages[pi].type(), cv::Scalar(255, 255, 255));
          pages[pi](rect).copyTo(padded(cv::Rect(pad, pad, rect.width, rect.height)));
          auto local = impl_->ocr->Predict(padded);
          for (auto &line : local) {
            line.bbox.x1 += rect.x - pad; line.bbox.x2 += rect.x - pad;
            line.bbox.y1 += rect.y - pad; line.bbox.y2 += rect.y - pad;
            region_lines.push_back(std::move(line));
          }
          std::vector<TextLine> fallback_lines;
          for (const auto &fallback : page_fallback) {
            const float cx = (fallback.bbox.x1 + fallback.bbox.x2) * .5f;
            const float cy = (fallback.bbox.y1 + fallback.bbox.y2) * .5f;
            if (cx < region.bbox.x1 || cx > region.bbox.x2 ||
                cy < region.bbox.y1 || cy > region.bbox.y2) continue;
            fallback_lines.push_back(fallback);
          }
          auto text_bytes = [](const std::vector<TextLine> &items) {
            size_t total = 0;
            for (const auto &item : items)
              for (unsigned char c : item.text)
                if (!std::isspace(c)) ++total;
            return total;
          };
          if (!fallback_lines.empty() &&
              (region_lines.empty() ||
               text_bytes(fallback_lines) >
                   text_bytes(region_lines) +
                       std::max<size_t>(12, text_bytes(region_lines) / 10))) {
            // Prefer the more complete page-level reading, but retain crop-only
            // boundary lines such as a short final sentence clipped by DBNet.
            float fallback_last_center = -1e30f;
            for (const auto &fallback : fallback_lines)
              fallback_last_center = std::max(
                  fallback_last_center,
                  (fallback.bbox.y1 + fallback.bbox.y2) * .5f);
            for (const auto &regional : region_lines) {
              bool represented = false;
              for (const auto &fallback : fallback_lines) {
                const float overlap = std::max(
                    0.0f, std::min(regional.bbox.y2, fallback.bbox.y2) -
                              std::max(regional.bbox.y1, fallback.bbox.y1));
                const float height =
                    std::min(regional.bbox.Height(), fallback.bbox.Height());
                if (height > 0 && overlap / height > .55f) {
                  represented = true;
                  break;
                }
              }
              const float regional_center =
                  (regional.bbox.y1 + regional.bbox.y2) * .5f;
              std::string regional_compact, fallback_compact;
              for (unsigned char c : regional.text)
                if (!std::isspace(c))
                  regional_compact.push_back(static_cast<char>(c));
              for (const auto &fallback : fallback_lines)
                for (unsigned char c : fallback.text)
                  if (!std::isspace(c))
                    fallback_compact.push_back(static_cast<char>(c));
              const bool crop_only_bottom_tail =
                  regional_center >
                      region.bbox.y1 + region.bbox.Height() * .72f &&
                  !regional_compact.empty() && regional_compact.size() <= 60 &&
                  fallback_compact.find(regional_compact) == std::string::npos;
              if (regional_center >
                      fallback_last_center +
                          std::max(2.0f, regional.bbox.Height() * .15f) ||
                  crop_only_bottom_tail)
                represented = false;
              if (!represented)
                fallback_lines.push_back(regional);
            }
            region_lines = std::move(fallback_lines);
          }
          regional_lines.insert(regional_lines.end(),
                                std::make_move_iterator(region_lines.begin()),
                                std::make_move_iterator(region_lines.end()));
        }
        // Keep page-level OCR for metadata and other small regions that were
        // intentionally excluded from the expensive regional pass.
        for (const auto &fallback : page_fallback) {
          const float cx = (fallback.bbox.x1 + fallback.bbox.x2) * .5f;
          const float cy = (fallback.bbox.y1 + fallback.bbox.y2) * .5f;
          bool assigned = false;
          for (const auto &region : page_regions[pi]) {
            const bool substantial =
                region.label == "text" &&
                region.bbox.Height() >=
                    std::max(72.0f, pages[pi].rows * .05f);
            if ((region.label == "paragraph_title" || substantial) &&
                (Textual(region.label) || DiscardedText(region.label)) &&
                cx >= region.bbox.x1 && cx <= region.bbox.x2 &&
                cy >= region.bbox.y1 && cy <= region.bbox.y2) {
              assigned = true;
              break;
            }
          }
          if (!assigned) regional_lines.push_back(fallback);
        }
        if (!regional_lines.empty()) page_lines[pi] = std::move(regional_lines);
      }
      for (auto &lines : page_lines) {
        std::vector<TextLine> unique;
        for (auto &line : lines) {
          std::string compact;
          for (unsigned char c : line.text) if (!std::isspace(c)) compact.push_back(static_cast<char>(c));
          bool duplicate = false;
          for (const auto &kept : unique) {
            std::string kept_compact;
            for (unsigned char c : kept.text) if (!std::isspace(c)) kept_compact.push_back(static_cast<char>(c));
            const float inter = Intersection(line.bbox, kept.bbox);
            const float smaller = std::min(line.bbox.Area(), kept.bbox.Area());
            if (!compact.empty() && compact == kept_compact && smaller > 0 && inter / smaller > .45f) { duplicate = true; break; }
          }
          if (!duplicate) unique.push_back(std::move(line));
        }
        lines = std::move(unique);
      }
    }
    ocr_share = ElapsedMs(ocr_started) / pages.size();
    report("ocr", "OCR recognition", 100.0, pages.size(), pages.size());
    if (exclusive)
      impl_->ocr.reset();
  }
  // The native-text branch also holds an OCR recognizer. Release it before
  // the next exclusive EP stage, including the all-EP formula encoder.
  if(exclusive)impl_->ocr.reset();
  struct FormulaTarget {
    size_t page;
    int order;
  };
  std::vector<std::map<int, std::string>> page_formula_values(pages.size());
  std::vector<double> formula_times(pages.size());
  if (options.formula) {
    report("formula", "Formula recognition", 0.0, 0, pages.size());
    std::vector<cv::Mat> formula_crops;
    std::vector<FormulaTarget> formula_targets;
    const auto &formula_source = formula_pages ? *formula_pages : pages;
    for (size_t i = 0; i < pages.size(); ++i)
      for (const auto &region : page_regions[i])
        if (region.label == "display_formula" ||
            region.label == "inline_formula") {
          const auto rect =
              FormulaCropRect(region.bbox, formula_source[i].cols,
                              formula_source[i].rows);
          if (rect.area() > 0) {
            if (const char *debug_dir =
                    std::getenv("FILE2MD_DEBUG_FORMULA_CROPS");
                debug_dir && *debug_dir) {
              fs::create_directories(debug_dir);
              cv::Mat bgr;
              cv::cvtColor(formula_source[i](rect), bgr,
                           cv::COLOR_RGB2BGR);
              cv::imwrite((fs::path(debug_dir) /
                           ("page_" + std::to_string(i) + "_formula_" +
                            std::to_string(region.order) + ".png"))
                              .string(),
                          bgr);
            }
            formula_crops.push_back(formula_source[i](rect));
            formula_targets.push_back({i, region.order});
          }
        }
    if (!formula_crops.empty()) {
      if (!impl_->formula) {
        impl_->EnsureModel(
            "formula", impl_->formula,
            [&] {
              return std::make_unique<FormulaModel>(
                  impl_->config.model_dir, impl_->config.provider,
                  impl_->config.intra_op_threads,
                  impl_->config.cpu_intra_op_threads);
            },
            model_load);
      }
      const auto started = std::chrono::steady_clock::now();
      const auto values = impl_->formula->PredictBatch(formula_crops);
      const double share = ElapsedMs(started) / formula_targets.size();
      for (size_t i = 0; i < formula_targets.size(); ++i) {
        page_formula_values[formula_targets[i].page][formula_targets[i].order] =
            values[i];
        formula_times[formula_targets[i].page] += share;
      }
    }
    report("formula", "Formula recognition", 100.0, pages.size(), pages.size());
  }
  // Table inference uses the original integer pixel boxes. MagicModel's
  // point-coordinate truncation below is only for the document layout.
  std::vector<OrientedTable> prepared_tables;
  std::vector<std::map<int,size_t>> table_indices(pages.size());
  std::vector<std::set<int>> table_embedded_orders(pages.size());
  if(options.table) {
    for(size_t pi=0;pi<pages.size();++pi)for(const auto &r:page_regions[pi])if(r.label=="table") {
      const auto rect=r.bbox.Clip(pages[pi].cols,pages[pi].rows);if(rect.empty())continue;
      table_indices[pi][r.order]=prepared_tables.size();
      OrientedTable table;table.image=pages[pi](rect);table.source_rect=rect;
      // The wired adapter encloses the box after / (10/3), then encloses
      // again after multiplying. Integer rounding makes this crop distinct.
      constexpr double wired_scale=10.0/3.0;
      BBox wired_box{float(std::floor(std::floor(double(r.bbox.x1)/wired_scale)*wired_scale)),
                    float(std::floor(std::floor(double(r.bbox.y1)/wired_scale)*wired_scale)),
                    float(std::ceil(std::ceil(double(r.bbox.x2)/wired_scale)*wired_scale)),
                    float(std::ceil(std::ceil(double(r.bbox.y2)/wired_scale)*wired_scale))};
      table.wired_image=pages[pi](wired_box.Clip(pages[pi].cols,pages[pi].rows));
      table.original_width=rect.width;table.original_height=rect.height;
      prepared_tables.push_back(std::move(table));
    }
    // Extract both images and formulas before point-coordinate truncation.
    // Images mask their full overlap, but use a small virtual token for cell
    // matching. Only formulas split OCR boxes that cross an inline object.
    for(size_t pi=0;pi<pages.size();++pi)
      for(auto &object:ExtractReferenceTableInlineObjects(pages[pi],page_regions[pi],
                                                         page_formula_values[pi],options.formula)) {
        auto &table=prepared_tables[table_indices[pi].at(object.table_order)];
        table.inline_masks.push_back(object.mask_bbox);
        if(object.formula)table.formula_masks.push_back(object.mask_bbox);
        table.inline_objects.push_back(std::move(object.token));
        table_embedded_orders[pi].insert(object.region_order);
      }
    if(!prepared_tables.empty()) {
      if(!impl_->table_orientation_ocr)impl_->table_orientation_ocr=std::make_unique<OcrModel>(
          impl_->config.model_dir,"ch",impl_->config.provider,
          impl_->config.cpu_intra_op_threads,false,impl_->config.cpu_intra_op_threads,.5f,true,1.6,0.0f);
      OrientTables(prepared_tables,*impl_->table_orientation_ocr);
      if(!impl_->table_ocr)impl_->table_ocr=std::make_unique<OcrModel>(
          impl_->config.model_dir,options.language,impl_->config.provider,
          impl_->config.cpu_intra_op_threads,false,impl_->config.cpu_intra_op_threads,.5f,true,1.6,0.0f);
      std::vector<cv::Mat> crops;
      std::vector<std::pair<size_t,size_t>> targets;
      {
      auto detection_phase=impl_->table_ocr->BeginDetectionPhase();
      for(size_t j=0;j<prepared_tables.size();++j) {
        auto &table=prepared_tables[j];cv::Mat detection=table.image;
        std::vector<BBox> masks;
        if(table.rotation==0 && !table.inline_objects.empty()) {
          detection=table.image.clone();
          masks=table.formula_masks;
          for(const auto &mask:table.inline_masks) {
            const auto rect=mask.Clip(detection.cols,detection.rows);
            if(!rect.empty())detection(rect).setTo(cv::Scalar(255,255,255));
          }
        }
        auto quads=SplitTextQuadsAtFormulas(impl_->table_ocr->DetectQuads(detection),masks);
        std::stable_sort(quads.begin(),quads.end(),[](const auto &a,const auto &b){
          return a[0].y!=b[0].y?a[0].y<b[0].y:a[0].x<b[0].x;
        });
        for(size_t n=0;n+1<quads.size();++n)for(int k=int(n);k>=0;--k) {
          if(std::abs(quads[k+1][0].y-quads[k][0].y)<10 && quads[k+1][0].x<quads[k][0].x)
            std::swap(quads[k],quads[k+1]);
          else break;
        }
        for(const auto &quad:quads) {
          auto crop=CropTextQuad(table.image,quad);if(crop.empty())continue;
          float x1=quad[0].x,y1=quad[0].y,x2=x1,y2=y1;
          for(const auto &point:quad){x1=std::min(x1,point.x);y1=std::min(y1,point.y);x2=std::max(x2,point.x);y2=std::max(y2,point.y);}
          targets.emplace_back(j,table.lines.size());crops.push_back(std::move(crop));
          table.lines.push_back({"",1,{x1,y1,x2,y2}});
        }
      }
      }
      const auto results=impl_->table_ocr->Recognize(crops);
      for(size_t j=0;j<targets.size();++j) {
        auto &line=prepared_tables[targets[j].first].lines[targets[j].second];
        line.text=results[j].first;line.confidence=results[j].second;
      }
      for(auto &table:prepared_tables)if(table.rotation==0 && !table.inline_objects.empty()) {
        table.lines.insert(table.lines.end(),table.inline_objects.begin(),table.inline_objects.end());
        std::stable_sort(table.lines.begin(),table.lines.end(),[](const auto &a,const auto &b){
          return a.bbox.y1!=b.bbox.y1?a.bbox.y1<b.bbox.y1:a.bbox.x1<b.bbox.x1;
        });
        for(size_t n=0;n+1<table.lines.size();++n)for(int k=int(n);k>=0;--k) {
          if(std::abs(table.lines[k+1].bbox.y1-table.lines[k].bbox.y1)<10 &&
              table.lines[k+1].bbox.x1<table.lines[k].bbox.x1)
            std::swap(table.lines[k],table.lines[k+1]);
          else break;
        }
      }
    }
    report("table", "Table recognition", 0.0, 0, pages.size());
  }
  if (options.flowchart)
    report("flowchart", "Flowchart recognition", 0.0, 0, pages.size());
  for (size_t i = 0; i < pages.size(); ++i) {
    if (cancelled && cancelled->load())
      throw std::runtime_error("Conversion cancelled");
    const cv::Mat &rgb = pages[i];
    const int page_index = page_offset + static_cast<int>(i);
    PageIR page;
    page.index = page_index;
    page.width = rgb.cols;
    page.height = rgb.rows;
    page.metrics.page_index = page_index;
    page.reference_layout = native_text_pages != nullptr;
    if(native_text_pages) {
      page.reference_scale=(*native_text_pages)[i].scale;
      page.reference_height=(*native_text_pages)[i].height;
    }
    auto t = std::chrono::steady_clock::now();
    auto &regions = page_regions[i];
    auto &lines = page_lines[i];
    page.metrics.layout_ms = layout_times[i];
    page.metrics.ocr_ms = ocr_share;
    page.metrics.formula_ms = formula_times[i];
    auto &formula_values = page_formula_values[i];
    if(native_text_pages) {
      const double scale=(*native_text_pages)[i].scale;
      for(auto &region:regions) {
        auto snap=[&](float v){return float(int(v/scale)*scale);};
        region.bbox={snap(region.bbox.x1),snap(region.bbox.y1),snap(region.bbox.x2),snap(region.bbox.y2)};
      }
      regions.erase(std::remove_if(regions.begin(),regions.end(),[&](const auto &r){return r.bbox.Width()/scale<=2 || r.bbox.Height()/scale<=2;}),regions.end());
      if(options.formula) {
        // Inline equations participate in the same first-consumer span matcher
        // as native text. Keep their line geometry through paragraph joining.
        std::vector<TextLine> formulas;
        for(const auto &region:regions)if(region.label=="inline_formula" && !table_embedded_orders[i].count(region.order)) {
          TextLine span;span.text=formula_values[region.order];span.bbox=region.bbox;
          span.confidence=region.score;span.type="inline_equation";formulas.push_back(std::move(span));
        }
        lines.insert(lines.begin(),formulas.begin(),formulas.end());
      }
    }
    std::map<int, std::vector<TextLine>> table_embedded;
    std::set<int> embedded_region_orders=table_embedded_orders[i];
    std::set<size_t> consumed_text_spans;
    if (options.table && options.save_images) {
      for (const auto &region : regions)
        if (region.label == "image" || region.label == "chart") {
          const float cx = (region.bbox.x1 + region.bbox.x2) / 2,
                      cy = (region.bbox.y1 + region.bbox.y2) / 2;
          for (const auto &table : regions)
            if (table.label == "table" && cx >= table.bbox.x1 &&
                cx <= table.bbox.x2 && cy >= table.bbox.y1 &&
                cy <= table.bbox.y2) {
              const auto rect = region.bbox.Clip(rgb.cols, rgb.rows);
              if (rect.area() > 0) {
                const auto name = "page_" + std::to_string(page_index + 1) +
                                  "_table_inline_" +
                                  std::to_string(region.order) + ".png";
                cv::Mat bgr;
                cv::cvtColor(rgb(rect), bgr, cv::COLOR_RGB2BGR);
                cv::imwrite((output_dir / "images" / name).string(), bgr);
                table_embedded[table.order].push_back(
                    {"![](images/" + name + ")", 1.0f, region.bbox, {}});
                embedded_region_orders.insert(region.order);
              }
              break;
            }
        }
    }
    for (auto r : regions) {
      DocumentBlock b;
      b.type = r.label;
      b.bbox = r.bbox;
      b.order = r.order;
      if(native_text_pages) {
        if(r.label=="header_image")b.type="header";
        else if(r.label=="footer_image")b.type="footer";
        else if(r.label=="number")b.type="page_number";
        else if(r.label=="footnote")b.type="page_footnote";
      }
      if(native_text_pages && options.save_images &&
         (r.label=="chart" || r.label=="image" || r.label=="table" || r.label=="display_formula")) {
        // MinerU numbers the selected PDF slice from zero when naming images.
        const int image_page=page_index-std::clamp(options.start_page,0,page_index);
        b.image_path=WriteReferenceImage(rgb,r.bbox,(*native_text_pages)[i].scale,image_page,
            r.label=="display_formula"?"interline_equation":r.label,output_dir);
      } else if (r.label == "chart" || r.label == "image") {
        const float pad =
            std::max(4.0f, std::min(r.bbox.Width(), r.bbox.Height()) * .025f);
        r.bbox = {r.bbox.x1 - pad, r.bbox.y1 - pad, r.bbox.x2 + pad,
                  r.bbox.y2 + pad};
        if (options.save_images && !embedded_region_orders.count(r.order)) {
          const auto rect = r.bbox.Clip(rgb.cols, rgb.rows);
          if (rect.area() > 0) {
            const auto name = "page_" + std::to_string(page_index + 1) +
                              "_block_" + std::to_string(r.order) + ".png";
            cv::Mat bgr;
            cv::cvtColor(rgb(rect), bgr, cv::COLOR_RGB2BGR);
            cv::imwrite((output_dir / "images" / name).string(), bgr);
            b.image_path = "images/" + name;
          }
        }
      }
      if (native_text_pages && (Textual(r.label) || DiscardedText(r.label))) {
        std::vector<TextLine> spans;
        for(size_t si=0;si<lines.size();++si) {
          if(consumed_text_spans.count(si))continue;
          const auto &box=lines[si].bbox;
          const float intersection=std::max(0.0f,std::min(box.x2,r.bbox.x2)-std::max(box.x1,r.bbox.x1))*
            std::max(0.0f,std::min(box.y2,r.bbox.y2)-std::max(box.y1,r.bbox.y1));
          if(intersection>box.Area()*.5f){spans.push_back(lines[si]);consumed_text_spans.insert(si);}
        }
        const bool vertical=b.type=="vertical_text" || (b.type=="text" && IsVerticalTextSpans(spans));
        if(vertical)b.type="vertical_text";
        AssembleTextParagraph(b,GroupTextSpans(std::move(spans),vertical),page.width,true,
            impl_->config.provider,impl_->config.intra_op_threads);
        if(r.label=="doc_title")b.heading_level=1;
        else if(r.label=="paragraph_title")b.heading_level=2;
      } else if (Textual(r.label) || DiscardedText(r.label)) {
        const float rcx = (r.bbox.x1 + r.bbox.x2) / 2,
                    rcy = (r.bbox.y1 + r.bbox.y2) / 2;
        bool nested_visual = false;
        for (const auto &container : regions)
          if (container.order != r.order && VisualLayoutType(container.label) &&
              rcx >= container.bbox.x1 && rcx <= container.bbox.x2 &&
              rcy >= container.bbox.y1 && rcy <= container.bbox.y2) {
            nested_visual = true;
            break;
          }
        if (nested_visual)
          continue;
        // Match each native/OCR line to one best layout block.  Re-reading the
        // same line independently for every overlapping bbox duplicates page
        // margins, formulas and nested content into the main paragraph.
        auto region_lines =
            LinesAssignedToRegion(lines, regions, r, presentation);
        // A wide prose region can overlap the smaller paragraph-title box.
        // MinerU assigns that OCR line to the title only; excluding it here
        // prevents camera-image output such as "## 1 ... 1 ..." while
        // leaving the title block itself untouched.
        if (r.label != "paragraph_title") {
          region_lines.erase(
              std::remove_if(region_lines.begin(), region_lines.end(),
                             [&](const TextLine &line) {
                               const float cx = (line.bbox.x1 + line.bbox.x2) * .5f,
                                           cy = (line.bbox.y1 + line.bbox.y2) * .5f;
                               for (const auto &title : regions)
                                 if (title.label == "paragraph_title" &&
                                     title.order != r.order &&
                                     cx >= title.bbox.x1 && cx <= title.bbox.x2 &&
                                     cy >= title.bbox.y1 && cy <= title.bbox.y2)
                                   return true;
                               return false;
                             }),
              region_lines.end());
        }
        if (DiscardedText(r.label)) {
          b.text = JoinLines(region_lines, r.bbox, false, presentation);
          if (!region_ocr &&
              ((r.label == "footer" && r.bbox.y1 < page.height * .905f) ||
               (r.label == "header" && r.bbox.y2 > page.height * .12f)))
            b.type = "text";
        } else if (r.label == "abstract") {
          auto abstract_blocks = SplitAbstract(region_lines, r.order);
          if (!abstract_blocks.empty()) {
            page.blocks.insert(page.blocks.end(),
                               std::make_move_iterator(abstract_blocks.begin()),
                               std::make_move_iterator(abstract_blocks.end()));
            continue;
          }
          b.text = JoinLines(region_lines, r.bbox, false, presentation);
        } else if (r.label == "text" &&
                   LooksLikeList(region_lines, r.bbox, page.width)) {
          b.type = "list";
          b.text = JoinListLines(region_lines);
        } else if (r.label == "reference_content")
          b.text = JoinReferenceLines(region_lines, r.bbox);
        else
          b.text = r.label == "algorithm"
                       ? JoinAlgorithmLines(region_lines)
                       : JoinLines(region_lines, r.bbox,
                                  r.label == "content",
                                  presentation);
      } else if ((r.label == "display_formula" ||
                  (r.label == "inline_formula" && !native_text_pages)) &&
                 options.formula && !embedded_region_orders.count(r.order))
        b.latex = formula_values[r.order];
      else if ((r.label == "chart" || r.label == "image") &&
               !embedded_region_orders.count(r.order)) {
        auto rect = r.bbox.Clip(rgb.cols, rgb.rows);
        if (rect.area() > 0) {
          if (options.flowchart) {
            if (!impl_->flowchart) {
              impl_->EnsureModel(
                  "flowchart", impl_->flowchart,
                  [&] {
                    return std::make_unique<FlowchartModel>(
                        impl_->config.model_dir, impl_->config.provider,
                        impl_->config.intra_op_threads);
                  },
                  model_load);
            }
            auto recognize_chart=[&](const cv::Mat &image){
              // Oracle uses the Chinese model with DB .25 and box merging regardless
              // of provider; a model created by Ensure()/Preload() differs, so replace it.
              if(impl_->flowchart_ocr&&impl_->flowchart_ocr_threshold!=.25f)impl_->flowchart_ocr.reset();
              impl_->flowchart_ocr_threshold=.25f;
              if(!impl_->flowchart_ocr)impl_->EnsureModel(
                  "flowchart_ocr",impl_->flowchart_ocr,[&]{
                    return std::make_unique<OcrModel>(impl_->config.model_dir,"ch",
                        impl_->config.provider,impl_->config.intra_op_threads,true,
                        impl_->config.cpu_intra_op_threads,.25f,true);
                  },model_load);
              auto result=impl_->flowchart_ocr->Predict(image);
              if(exclusive)impl_->flowchart_ocr.reset();
              return result;
            };
            t=std::chrono::steady_clock::now();
            b.mermaid=impl_->flowchart->PredictLazy(rgb(rect),[&]{
              cv::Mat gray,gray_rgb;cv::cvtColor(rgb(rect),gray,cv::COLOR_RGB2GRAY);
              cv::cvtColor(gray,gray_rgb,cv::COLOR_GRAY2RGB);
              return recognize_chart(gray_rgb);
            },recognize_chart);
            page.metrics.flowchart_ms += ElapsedMs(t);
            if (exclusive)
              impl_->flowchart.reset();
          }
          if (b.mermaid.empty() && r.label == "image" &&
              options.image_ocr_caption && rect.width >= 120 &&
              rect.height >= 80 && rect.area() >= 200 * 200) {
            try {
              if (!impl_->image_ocr)
                impl_->EnsureModel(
                    "image_ocr", impl_->image_ocr,
                    [&] {
                      return std::make_unique<OcrModel>(
                          impl_->config.model_dir, options.language,
                          impl_->config.provider,
                          impl_->config.intra_op_threads, false,
                          impl_->config.cpu_intra_op_threads, .5f, true);
                    },
                    model_load);
              t = std::chrono::steady_clock::now();
              b.text = BuildImageOcrCaption(impl_->image_ocr->Predict(rgb(rect)));
              page.metrics.ocr_ms += ElapsedMs(t);
              if (exclusive)
                impl_->image_ocr.reset();
            } catch (const std::exception &error) {
              if (exclusive)
                impl_->image_ocr.reset();
              if (log)
                log("image_ocr_caption", "WARN",
                    std::string("Image OCR caption skipped: ") + error.what());
            }
          }
          if (b.mermaid.empty() && options.save_images && b.image_path.empty()) {
            auto name = "page_" + std::to_string(page_index + 1) + "_block_" +
                        std::to_string(r.order) + ".png";
            cv::Mat bgr;
            cv::cvtColor(rgb(rect), bgr, cv::COLOR_RGB2BGR);
            cv::imwrite((output_dir / "images" / name).string(), bgr);
            b.image_path = "images/" + name;
          }
        }
      } else if (r.label == "table" && options.table) {
        const auto found=table_indices[i].find(r.order);
        if(found!=table_indices[i].end()) {
          t=std::chrono::steady_clock::now();
          auto &oriented=prepared_tables[found->second];
          const auto rect=oriented.source_rect;
          auto embedded=table_embedded[r.order];
          for(auto &item:embedded){item.bbox.x1-=rect.x;item.bbox.x2-=rect.x;item.bbox.y1-=rect.y;item.bbox.y2-=rect.y;}
          if(!embedded.empty())AddEmbeddedTableContent(oriented,std::move(embedded));
          b.table_markdown=impl_->table->Predict(oriented.image,oriented.lines,oriented.wired_image);
          if(options.save_images)b.table_markdown=SaveInlineTableImages(b.table_markdown,output_dir);
          page.metrics.table_ms+=ElapsedMs(t);
        }
      } else if (r.label == "seal") {
        auto rect = r.bbox.Clip(rgb.cols, rgb.rows);
        if (rect.area() > 0) {
          if (!impl_->seal_ocr)
            impl_->seal_ocr = std::make_unique<OcrModel>(
                impl_->config.model_dir, "seal",
                SpacemiT::File2MDProvider::kCpu,
                impl_->config.cpu_intra_op_threads, true,
                impl_->config.cpu_intra_op_threads);
          t = std::chrono::steady_clock::now();
          auto seal_lines = impl_->seal_ocr->Predict(rgb(rect));
          page.metrics.ocr_ms += ElapsedMs(t);
          for (const auto &line : seal_lines) {
            if (!b.text.empty())
              b.text += '\n';
            b.text += line.text;
          }
          if (options.save_images) {
            auto name = "page_" + std::to_string(page_index + 1) + "_seal_" +
                        std::to_string(r.order) + ".png";
            cv::Mat bgr;
            cv::cvtColor(rgb(rect), bgr, cv::COLOR_RGB2BGR);
            cv::imwrite((output_dir / "images" / name).string(), bgr);
            b.image_path = "images/" + name;
          }
        }
      }
      // Python groups visual parents before filtering blocks with no spans.
      // Empty headers/numbers/text still constrain visual adjacency and must
      // remain in that ordered sequence. Inline equations are spans instead.
      if ((native_text_pages && r.label != "inline_formula") ||
          !b.text.empty() || !b.latex.empty() || !b.table_markdown.empty() ||
          !b.mermaid.empty() || !b.image_path.empty() || !b.source_lines.empty())
        page.blocks.push_back(std::move(b));
    }
    // Layout detectors can occasionally classify a prose paragraph as a
    // formula/unknown region.  Preserve native/OCR lines that are not covered
    // by any textual region so a whole paragraph cannot silently disappear.
    if(!native_text_pages) RecoverUncoveredTextLayerLines(page, lines, regions, presentation);
    // Native-text layouts can leave genuine prose outside every detected
    // region. Keep the real region list so lines inside headers, footers,
    // images and tables remain excluded; only truly unassigned text receives
    // a fallback reading-order anchor.
    if (text_layers && !presentation)
      RecoverUncoveredTextLayerLines(page, lines, regions, presentation,
                                     false, true);
    if (text_layers && !presentation) {
      RebuildSlideText(page, lines, regions);
    }
    if(!native_text_pages)MergeInlineFormulas(page, lines);
    if(!native_text_pages)MergeFormulaNumbers(page);
    // If layout found no usable region, preserve OCR output instead of
    // returning empty Markdown.
    if (page.blocks.empty()) {
      int order = 0;
      for (auto &line : lines) {
        DocumentBlock block;
        block.type = "text";
        block.bbox = line.bbox;
        block.order = order++;
        block.text = line.text;
        page.blocks.push_back(std::move(block));
      }
    }
    if(!native_text_pages) {
      FinalizePageBlocks(page);
      RestoreFrontMatterFields(page, lines);
    }
    if(native_text_pages) {
      GroupReferenceVisualBlocks(page,(*native_text_pages)[i].scale);
    }
    doc.pages.push_back(std::move(page));
    if (options.table)
      report("table", "Table recognition", 100.0 * (i + 1) / pages.size(),
             i + 1, pages.size());
    if (options.flowchart)
      report("flowchart", "Flowchart recognition",
             100.0 * (i + 1) / pages.size(), i + 1, pages.size());
    report("page", "Page completed", 100.0 * (i + 1) / pages.size(), i + 1,
           pages.size());
  }
  return doc;
}

void DocumentPipeline::FinalizeNativeText(DocumentIR &document,
    const SpacemiT::ConvertOptions &options,const ModelLoadFn &model_load) {
  OnnxSessionCache::Scope sessions(impl_->session_cache);
  if(HasNativePostOcr(document)) {
    // The cached model below uses .3f; record it so the next conversion resets
    // (guards at the .25f / .5f call sites otherwise keep the wrong threshold).
    if(impl_->ocr_detector_box_threshold!=.3f)impl_->ocr.reset();
    impl_->ocr_detector_box_threshold=.3f;
    impl_->EnsureModel("ocr",impl_->ocr,[&]{
      return std::make_unique<OcrModel>(impl_->config.model_dir,options.language,
        impl_->config.provider,impl_->config.intra_op_threads,true,
        impl_->config.cpu_intra_op_threads,.3f,true);
    },model_load);
    RecognizeNativePostOcr(document,*impl_->ocr);
  }
  for(auto &page:document.pages)if(page.reference_layout)OptimizeReferenceFormulaNumbers(page);
}

int GetPdfPageCount(const fs::path &path) {
  std::unique_ptr<poppler::document> doc(
      poppler::document::load_from_file(path.string()));
  if (!doc)
    throw std::runtime_error("Unable to open PDF: " + path.string());
  return doc->pages();
}

std::vector<cv::Mat> RenderPdf(const fs::path &path, int dpi, int start,
                               int end) {
  std::unique_ptr<poppler::document> doc(
      poppler::document::load_from_file(path.string()));
  if (!doc)
    throw std::runtime_error("Unable to open PDF: " + path.string());
  int count = doc->pages();
  start = std::max(0, start);
  end = end < 0 ? count - 1 : std::min(end, count - 1);
  poppler::page_renderer renderer;
  renderer.set_image_format(poppler::image::format_bgr24);
  std::vector<cv::Mat> pages;
  for (int i = start; i <= end; ++i) {
    std::unique_ptr<poppler::page> page(doc->create_page(i));
    auto image = renderer.render_page(page.get(), dpi, dpi);
    if (!image.is_valid())
      continue;
    cv::Mat bgr(image.height(), image.width(), CV_8UC3,
                (void *)image.const_data(), image.bytes_per_row());
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    pages.push_back(rgb.clone());
  }
  return pages;
}

namespace {
struct PdfTextRun {
  std::string text;
  BBox bbox;
  double font_size = 0.0;
  int rotation = 0;
  bool vertical = false;
};

std::vector<TextLine> MergePdfTextRuns(std::vector<PdfTextRun> words,
                                       bool limit_horizontal_gap) {
  if (words.empty())
    return {};

  std::vector<float> heights;
  heights.reserve(words.size());
  for (const auto &word : words)
    if (word.bbox.Height() > 0)
      heights.push_back(word.bbox.Height());
  std::sort(heights.begin(), heights.end());
  const float median_height =
      heights.empty() ? 1.0f : heights[heights.size() / 2];

  const auto is_script_marker = [](const PdfTextRun &word) {
    if (word.text.empty() || word.text.size() > 6 ||
        word.text.find_first_of(" \t\r\n") != std::string::npos)
      return false;
    return std::all_of(word.text.begin(), word.text.end(),
                       [](unsigned char ch) {
                         return std::isdigit(ch) || ch == '*' || ch == ',' ||
                                ch == '-' || ch == '.';
                       });
  };

  struct LineGroup {
    std::vector<PdfTextRun> words;
    BBox bbox;
    float center = 0;
    float reference_height = 1;
    bool vertical = false;
  };

  std::vector<PdfTextRun> horizontal_words, vertical_words;
  horizontal_words.reserve(words.size());
  vertical_words.reserve(words.size());
  for (auto &word : words) {
    const bool vertical =
        word.vertical || (std::abs(word.rotation) % 180) != 0;
    (vertical ? vertical_words : horizontal_words).push_back(std::move(word));
  }
  std::stable_sort(horizontal_words.begin(), horizontal_words.end(),
                   [](const auto &a, const auto &b) {
                     if (a.bbox.y1 != b.bbox.y1)
                       return a.bbox.y1 < b.bbox.y1;
                     if (a.bbox.x1 != b.bbox.x1)
                       return a.bbox.x1 < b.bbox.x1;
                     return a.bbox.y2 < b.bbox.y2;
                   });

  // MinerU forms a physical row only when adjacent spans substantially
  // overlap on the y axis.  A center-distance tolerance can cascade across a
  // two-column page: right-column line N overlaps a left-column line between
  // them, which in turn overlaps right-column line N+1.  The three boxes then
  // become one row and x sorting reverses the two right-column lines.  Compare
  // against the last span in each active row, require 60% overlap relative to
  // the shorter span, and choose the nearest compatible row.  Boxes on an
  // effectively identical baseline may span a large label/body or column gap
  // and are split horizontally in the next phase; vertically offset boxes
  // must also be horizontally adjacent so they cannot bridge two rows.
  // Python naturally gets this isolation by grouping spans inside a layout
  // block; the native PDF layer is page-wide, so it must be explicit.
  std::vector<LineGroup> rows;
  for (auto &word : horizontal_words) {
    const float word_center = (word.bbox.y1 + word.bbox.y2) / 2,
                word_height = std::max(1.0f, word.bbox.Height());
    size_t matched_row = rows.size();
    float best_match_distance = 1e30f;
    for (size_t row_index = 0; row_index < rows.size(); ++row_index) {
      auto &group = rows[row_index];
      const PdfTextRun *previous_ptr = &group.words.back();
      const auto &previous = *previous_ptr;
      const float previous_height = std::max(1.0f, previous.bbox.Height());
      // A short number is not automatically a superscript.  Years, counts,
      // percentages and section numbers are common in Chinese prose, and
      // treating every compact numeric run as a script marker can pull the
      // number onto the previous physical line.  Require a real font-size
      // signal before allowing the relaxed superscript/subscript attachment.
      const bool marker_attachment =
          (is_script_marker(word) &&
           word_height < previous_height * .82f) ||
          (is_script_marker(previous) &&
           previous_height < word_height * .82f);
      const float overlap =
          std::max(0.0f, std::min(previous.bbox.y2, word.bbox.y2) -
                             std::max(previous.bbox.y1, word.bbox.y1));
      const float reference_height = std::min(previous_height, word_height),
                  previous_center =
                      (previous.bbox.y1 + previous.bbox.y2) / 2,
                  center_distance = std::abs(previous_center - word_center),
                  right_gap =
                      word.bbox.x1 -
                      (marker_attachment ? previous.bbox.x2 : group.bbox.x2),
                  left_gap =
                      (marker_attachment ? previous.bbox.x1 : group.bbox.x1) -
                      word.bbox.x2,
                  max_gap = std::max(10.0f, reference_height * 1.25f);
      if (overlap / reference_height <= .60f)
        continue;
      float horizontal_distance = 1e30f;
      if (right_gap <= max_gap && right_gap >= -max_gap)
        horizontal_distance = std::abs(right_gap);
      // A superscript can be encountered before the body word and needs one
      // small prepend.  Once a row already contains multiple words, an x reset
      // at a lower baseline is the next physical line, not another prepend.
      const bool compact_word = word.text.size() <= 8 &&
                                word.bbox.Width() <= reference_height * .90f;
      if ((group.words.size() == 1 || compact_word) && left_gap <= max_gap &&
          left_gap >= -max_gap)
        horizontal_distance = std::min(horizontal_distance, std::abs(left_gap));
      const bool both_small = previous_height < median_height * .78f &&
                              word_height < median_height * .78f;
      const bool same_baseline =
          center_distance <= reference_height * .18f && !both_small;
      if (!same_baseline && horizontal_distance == 1e30f)
        continue;
      const float match_distance =
          marker_attachment
              ? horizontal_distance - 100000.0f
              : center_distance * 1000.0f +
                    (same_baseline ? 0.0f : horizontal_distance);
      if (match_distance < best_match_distance) {
        best_match_distance = match_distance;
        matched_row = row_index;
      }
    }
    if (matched_row == rows.size()) {
      LineGroup group;
      group.center = word_center;
      group.reference_height = std::min(
          std::max(median_height, word_height), median_height * 2.5f);
      group.bbox = word.bbox;
      group.words.push_back(std::move(word));
      rows.push_back(std::move(group));
      continue;
    }
    auto &group = rows[matched_row];
    if (word_height > group.reference_height) {
      group.reference_height = std::min(word_height, median_height * 2.5f);
      group.center = word_center;
    }
    group.bbox = {std::min(group.bbox.x1, word.bbox.x1),
                  std::min(group.bbox.y1, word.bbox.y1),
                  std::max(group.bbox.x2, word.bbox.x2),
                  std::max(group.bbox.y2, word.bbox.y2)};
    group.words.push_back(std::move(word));
  }

  // Then split each row at a real horizontal discontinuity.  This is where
  // two columns are separated; row construction itself never joins columns.
  std::vector<LineGroup> groups;
  for (auto &row : rows) {
    std::stable_sort(row.words.begin(), row.words.end(),
                     [](const auto &a, const auto &b) {
                       return a.bbox.x1 < b.bbox.x1;
                     });
    LineGroup current;
    for (auto &word : row.words) {
      const float word_height = std::max(1.0f, word.bbox.Height());
      bool append = !current.words.empty();
      if (append && limit_horizontal_gap) {
        const float gap = word.bbox.x1 - current.bbox.x2;
        const float max_gap = std::max(
            10.0f, std::min(current.reference_height, word_height) * 1.25f);
        append = gap <= max_gap;
      }
      if (!append) {
        if (!current.words.empty())
          groups.push_back(std::move(current));
        current = LineGroup{};
        current.center = row.center;
        current.reference_height = row.reference_height;
        current.bbox = word.bbox;
        current.words.push_back(std::move(word));
        continue;
      }
      current.bbox = {std::min(current.bbox.x1, word.bbox.x1),
                      std::min(current.bbox.y1, word.bbox.y1),
                      std::max(current.bbox.x2, word.bbox.x2),
                      std::max(current.bbox.y2, word.bbox.y2)};
      current.words.push_back(std::move(word));
    }
    if (!current.words.empty())
      groups.push_back(std::move(current));
  }
  for (auto &word : vertical_words) {
    LineGroup group;
    group.center = (word.bbox.y1 + word.bbox.y2) / 2;
    group.reference_height = median_height;
    group.vertical = true;
    group.bbox = word.bbox;
    group.words.push_back(std::move(word));
    groups.push_back(std::move(group));
  }

  std::stable_sort(groups.begin(), groups.end(), [](const auto &a, const auto &b) {
    if (a.center != b.center)
      return a.center < b.center;
    if (a.bbox.x1 != b.bbox.x1)
      return a.bbox.x1 < b.bbox.x1;
    return a.bbox.y1 < b.bbox.y1;
  });
  std::vector<TextLine> lines;
  for (size_t line_index = 0; line_index < groups.size(); ++line_index) {
    auto &line_words = groups[line_index].words;
    std::stable_sort(line_words.begin(), line_words.end(),
                     [](const auto &a, const auto &b) {
                       return a.bbox.x1 < b.bbox.x1;
                     });
    float max_height = 0;
    for (const auto &word : line_words)
      max_height = std::max(max_height, word.bbox.Height());
    std::vector<float> body_centers;
    for (const auto &word : line_words)
      if (word.bbox.Height() >= max_height * .85f)
        body_centers.push_back((word.bbox.y1 + word.bbox.y2) / 2);
    std::sort(body_centers.begin(), body_centers.end());
    const float body_center = body_centers.empty()
                                  ? (groups[line_index].bbox.y1 +
                                     groups[line_index].bbox.y2) /
                                         2
                                  : body_centers[body_centers.size() / 2];
    std::string text;
    std::vector<TextLine::Fragment> fragments;
    for (size_t word_index = 0; word_index < line_words.size(); ++word_index) {
      const auto &word = line_words[word_index];
      std::string value = word.text;
      const float height = word.bbox.Height(),
                  center = (word.bbox.y1 + word.bbox.y2) / 2;
      // A PDF text box can contain a whole small-font sentence (footers,
      // slide annotations, two-column metadata).  Treating every short box
      // as a script corrupts ordinary prose into giant <sub>/<sup> runs.
      // Script markup is reserved for compact, whitespace-free glyph runs
      // such as author markers ("1*"), equation indices and short symbols.
      const bool no_space = value.find_first_of(" \t\r\n") ==
                            std::string::npos;
      auto marker_value = value;
      for (const auto *punctuation : {"，", "、"})
        for (size_t pos = 0;
             (pos = marker_value.find(punctuation, pos)) != std::string::npos;)
          marker_value.erase(pos, std::char_traits<char>::length(punctuation));
      const bool marker_characters =
          !marker_value.empty() &&
          std::all_of(marker_value.begin(), marker_value.end(), [](unsigned char ch) {
            return std::isdigit(ch) || ch == '*' || ch == ',' || ch == '-' ||
                   ch == '.';
          });
      const bool single_letter =
          value.size() == 1 &&
          std::isalpha(static_cast<unsigned char>(value.front()));
      float neighbor_gap = 1e30f;
      if (word_index > 0)
        neighbor_gap = std::min(
            neighbor_gap,
            std::abs(word.bbox.x1 - line_words[word_index - 1].bbox.x2));
      if (word_index + 1 < line_words.size())
        neighbor_gap = std::min(
            neighbor_gap,
            std::abs(line_words[word_index + 1].bbox.x1 - word.bbox.x2));
      const bool compact_script = value.size() <= 6 && no_space &&
                                  (marker_characters || single_letter);
      const bool attached_to_body =
          neighbor_gap <= std::max(4.0f, max_height * .85f);
      if (compact_script && attached_to_body && max_height > 0 &&
          height < max_height * .75f) {
        if (center < body_center - max_height * .18f)
          value = "<sup>" + value + "</sup>";
        else if (center > body_center + max_height * .18f)
          value = "<sub>" + value + "</sub>";
      }
      if (!text.empty())
        text.push_back(' ');
      text += value;
      fragments.push_back({std::move(value), word.bbox});
    }
    if (!text.empty())
      lines.push_back({std::move(text), 1.0f, groups[line_index].bbox,
                       std::move(fragments), groups[line_index].vertical});
  }
  // Poppler frequently emits author superscripts as standalone physical
  // lines because their baseline is above the author names.  Attach compact
  // marker-only lines to the nearest overlapping prose line using geometry,
  // then rebuild the target line in x order.  This mirrors MinerU/pdftext's
  // span-level script assignment without relying on author names or files.
  std::vector<bool> consumed(lines.size(), false);
  for (size_t marker_index = 0; marker_index < lines.size(); ++marker_index) {
    auto &marker = lines[marker_index];
    auto marker_text = Strip(marker.text);
    if (marker_text.empty() || marker_text.size() > 12)
      continue;
    auto marker_value = marker_text;
    for (const auto *punctuation : {"，", "、"})
      for (size_t pos = 0;
           (pos = marker_value.find(punctuation, pos)) != std::string::npos;)
        marker_value.erase(pos, std::char_traits<char>::length(punctuation));
    const bool marker_only =
        !marker_value.empty() &&
        std::all_of(marker_value.begin(), marker_value.end(),
                    [](unsigned char ch) {
                      return std::isdigit(ch) || ch == '*' || ch == ',' ||
                             ch == '-' || ch == '.';
                    });
    if (!marker_only || marker.bbox.Width() > marker.bbox.Height() * 3.2f)
      continue;
    size_t target_index = lines.size();
    float best_score = 1e30f;
    for (size_t index = 0; index < lines.size(); ++index) {
      if (index == marker_index || consumed[index])
        continue;
      const auto &target = lines[index];
      const auto target_text = Strip(target.text);
      if (target_text.empty())
        continue;
      const float marker_height = std::max(1.0f, marker.bbox.Height()),
                  target_height = std::max(1.0f, target.bbox.Height());
      if (marker_height >= target_height * .92f)
        continue;
      const float overlap =
          std::max(0.0f, std::min(marker.bbox.y2, target.bbox.y2) -
                             std::max(marker.bbox.y1, target.bbox.y1));
      if (overlap / std::min(marker_height, target_height) < .42f)
        continue;
      const float horizontal_gap =
          marker.bbox.x2 < target.bbox.x1
              ? target.bbox.x1 - marker.bbox.x2
              : target.bbox.x2 < marker.bbox.x1
                    ? marker.bbox.x1 - target.bbox.x2
                    : 0.0f;
      if (horizontal_gap > std::max(28.0f, target_height * 1.6f))
        continue;
      const float marker_center = (marker.bbox.y1 + marker.bbox.y2) * .5f,
                  target_center = (target.bbox.y1 + target.bbox.y2) * .5f,
                  score = horizontal_gap * 10.0f +
                          std::abs(marker_center - target_center);
      if (score < best_score) {
        best_score = score;
        target_index = index;
      }
    }
    if (target_index == lines.size())
      continue;
    auto &target = lines[target_index];
    float max_height = target.bbox.Height();
    std::vector<float> body_centers;
    for (const auto &fragment : target.fragments) {
      max_height = std::max(max_height, fragment.bbox.Height());
      body_centers.push_back((fragment.bbox.y1 + fragment.bbox.y2) * .5f);
    }
    std::sort(body_centers.begin(), body_centers.end());
    const float body_center =
        body_centers.empty()
            ? (target.bbox.y1 + target.bbox.y2) * .5f
            : body_centers[body_centers.size() / 2];
    const float horizontal_gap =
        marker.bbox.x2 < target.bbox.x1
            ? target.bbox.x1 - marker.bbox.x2
            : target.bbox.x2 < marker.bbox.x1
                  ? marker.bbox.x1 - target.bbox.x2
                  : 0.0f;
    const float marker_center = (marker.bbox.y1 + marker.bbox.y2) * .5f;
    const bool attached_script =
        horizontal_gap <= std::max(5.0f, max_height * .5f);
    if (attached_script && marker.bbox.Height() < max_height * .82f) {
      if (marker_center < body_center - max_height * .12f)
        marker_text = "<sup>" + marker_text + "</sup>";
      else if (marker_center > body_center + max_height * .12f)
        marker_text = "<sub>" + marker_text + "</sub>";
    }
    target.fragments.push_back({std::move(marker_text), marker.bbox});
    std::stable_sort(target.fragments.begin(), target.fragments.end(),
                     [](const auto &a, const auto &b) {
                       return a.bbox.x1 < b.bbox.x1;
                     });
    target.text.clear();
    for (const auto &fragment : target.fragments) {
      if (!target.text.empty())
        target.text.push_back(' ');
      target.text += fragment.text;
    }
    target.bbox = {std::min(target.bbox.x1, marker.bbox.x1),
                   std::min(target.bbox.y1, marker.bbox.y1),
                   std::max(target.bbox.x2, marker.bbox.x2),
                   std::max(target.bbox.y2, marker.bbox.y2)};
    consumed[marker_index] = true;
  }
  std::vector<TextLine> attached;
  attached.reserve(lines.size());
  for (size_t index = 0; index < lines.size(); ++index)
    if (!consumed[index])
      attached.push_back(std::move(lines[index]));
  std::stable_sort(attached.begin(), attached.end(), [](const auto &a,
                                                         const auto &b) {
    const float ay = (a.bbox.y1 + a.bbox.y2) * .5f,
                by = (b.bbox.y1 + b.bbox.y2) * .5f;
    if (ay != by)
      return ay < by;
    return a.bbox.x1 < b.bbox.x1;
  });
  return attached;
}

std::string PopplerUtf8(const poppler::ustring &value) {
  const auto bytes = value.to_utf8();
  return {bytes.begin(), bytes.end()};
}

std::string CollapseWhitespace(std::string value) {
  std::string out;
  bool pending_space = false;
  for (char ch : value) {
    if (std::isspace(static_cast<unsigned char>(ch))) {
      pending_space = !out.empty();
      continue;
    }
    if (pending_space && !out.empty())
      out.push_back(' ');
    pending_space = false;
    out.push_back(ch);
  }
  return out;
}

} // namespace

std::vector<std::vector<TextLine>>
ExtractPdfTextLines(const fs::path &path, int dpi, int start, int end) {
  std::unique_ptr<poppler::document> document(
      poppler::document::load_from_file(path.string()));
  if (!document)
    throw std::runtime_error("Unable to open PDF: " + path.string());
  const int count = document->pages();
  std::vector<std::vector<TextLine>> result;
  if (count <= 0)
    return result;
  start = std::max(0, start);
  end = end < 0 ? count - 1 : std::min(end, count - 1);
  const float scale = dpi / 72.0f;
  for (int page_index = start; page_index <= end; ++page_index) {
    std::unique_ptr<poppler::page> page(document->create_page(page_index));
    std::vector<TextLine> runs;
    if (page) {
      std::vector<TextLine> words;
      for (auto &box : page->text_list()) {
        const auto rect = box.bbox();
        auto text = CollapseWhitespace(PopplerUtf8(box.text()));
        if (!text.empty())
          words.push_back({std::move(text),
                           1.0f,
                           {static_cast<float>(rect.left()) * scale,
                            static_cast<float>(rect.top()) * scale,
                            static_cast<float>(rect.right()) * scale,
                            static_cast<float>(rect.bottom()) * scale},
                           {}});
      }
      std::stable_sort(
          words.begin(), words.end(), [](const auto &a, const auto &b) {
            const float ay = (a.bbox.y1 + a.bbox.y2) / 2,
                        by = (b.bbox.y1 + b.bbox.y2) / 2;
            if (std::abs(ay - by) >
                std::max(3.0f,
                         std::min(a.bbox.Height(), b.bbox.Height()) * .55f))
              return ay < by;
            return a.bbox.x1 < b.bbox.x1;
          });
      for (const auto &word : words) {
        if (runs.empty()) {
          runs.push_back(word);
          continue;
        }
        auto &line = runs.back();
        const float center = (line.bbox.y1 + line.bbox.y2) / 2,
                    word_center = (word.bbox.y1 + word.bbox.y2) / 2;
        const float tolerance = std::max(
            3.0f, std::min(line.bbox.Height(), word.bbox.Height()) * .6f);
        if (std::abs(center - word_center) <= tolerance) {
          if (!line.text.empty())
            line.text.push_back(' ');
          line.text += word.text;
          line.bbox.x1 = std::min(line.bbox.x1, word.bbox.x1);
          line.bbox.y1 = std::min(line.bbox.y1, word.bbox.y1);
          line.bbox.x2 = std::max(line.bbox.x2, word.bbox.x2);
          line.bbox.y2 = std::max(line.bbox.y2, word.bbox.y2);
        } else
          runs.push_back(word);
      }
    }
    result.push_back(std::move(runs));
  }
  return result;
}

std::vector<std::vector<TextLine>>
ExtractPdfTextLinesStructured(const fs::path &path, int dpi, int start,
                              int end) {
  std::unique_ptr<poppler::document> document(
      poppler::document::load_from_file(path.string()));
  if (!document)
    throw std::runtime_error("Unable to open PDF: " + path.string());
  const int count = document->pages();
  std::vector<std::vector<TextLine>> result;
  if (count <= 0)
    return result;
  start = std::max(0, start);
  end = end < 0 ? count - 1 : std::min(end, count - 1);
  const float scale = dpi / 72.0f;
  for (int page_index = start; page_index <= end; ++page_index) {
    std::unique_ptr<poppler::page> page(document->create_page(page_index));
    std::vector<PdfTextRun> words;
    if (page)
      for (auto &box :
           page->text_list(poppler::page::text_list_include_font)) {
        const auto rect = box.bbox();
        auto text = CollapseWhitespace(PopplerUtf8(box.text()));
        if (!text.empty())
          words.push_back({std::move(text),
                           {static_cast<float>(rect.left()) * scale,
                            static_cast<float>(rect.top()) * scale,
                            static_cast<float>(rect.right()) * scale,
                            static_cast<float>(rect.bottom()) * scale},
                           box.has_font_info() ? box.get_font_size() : 0.0,
                           box.rotation(),
                           box.get_wmode() ==
                               poppler::text_box::vertical_wmode});
      }
    result.push_back(MergePdfTextRuns(std::move(words), true));
  }
  return result;
}

DocumentIR ExtractPdfText(const fs::path &path, int start, int end,
                          const PageProgressFn &progress) {
  std::unique_ptr<poppler::document> doc(
      poppler::document::load_from_file(path.string()));
  if (!doc)
    throw std::runtime_error("Unable to open PDF: " + path.string());
  const int count = doc->pages();
  DocumentIR result;
  if (count <= 0)
    return result;
  start = std::max(0, start);
  end = end < 0 ? count - 1 : std::min(end, count - 1);
  for (int page_index = start; page_index <= end; ++page_index) {
    std::unique_ptr<poppler::page> page(doc->create_page(page_index));
    if (!page)
      continue;
    const auto page_rect = page->page_rect();
    PageIR page_ir;
    page_ir.index = page_index;
    page_ir.width = std::max(1, (int)std::round(page_rect.width()));
    page_ir.height = std::max(1, (int)std::round(page_rect.height()));
    page_ir.metrics.page_index = page_index;
    std::vector<PdfTextRun> runs;
    for (auto &box : page->text_list(poppler::page::text_list_include_font)) {
      std::string text = CollapseWhitespace(PopplerUtf8(box.text()));
      if (text.empty())
        continue;
      const auto rect = box.bbox();
      runs.push_back({std::move(text),
                      {(float)rect.left(), (float)rect.top(),
                       (float)rect.right(), (float)rect.bottom()},
                      box.get_font_size(), box.rotation(),
                      box.get_wmode() == poppler::text_box::vertical_wmode});
    }
    std::stable_sort(
        runs.begin(), runs.end(), [](const auto &a, const auto &b) {
          const float ay = (a.bbox.y1 + a.bbox.y2) / 2.0f,
                      by = (b.bbox.y1 + b.bbox.y2) / 2.0f;
          if (std::abs(ay - by) >
              std::max(2.0f, std::min(a.bbox.Height(), b.bbox.Height()) * .45f))
            return ay < by;
          return a.bbox.x1 < b.bbox.x1;
        });
    std::vector<PdfTextRun> lines;
    for (auto &run : runs) {
      PdfTextRun *line = nullptr;
      const float center = (run.bbox.y1 + run.bbox.y2) / 2.0f;
      for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        const float line_center = (it->bbox.y1 + it->bbox.y2) / 2.0f;
        const float tolerance = std::max(
            3.0f, std::min(run.bbox.Height(), it->bbox.Height()) * .65f);
        if (std::abs(center - line_center) <= tolerance) {
          line = &*it;
          break;
        }
        if (line_center < center - tolerance)
          break;
      }
      if (!line) {
        lines.push_back(std::move(run));
        continue;
      }
      if (!line->text.empty())
        line->text.push_back(' ');
      line->text += run.text;
      line->bbox.x1 = std::min(line->bbox.x1, run.bbox.x1);
      line->bbox.y1 = std::min(line->bbox.y1, run.bbox.y1);
      line->bbox.x2 = std::max(line->bbox.x2, run.bbox.x2);
      line->bbox.y2 = std::max(line->bbox.y2, run.bbox.y2);
      line->font_size = std::max(line->font_size, run.font_size);
    }
    std::vector<double> font_sizes;
    for (const auto &line : lines)
      if (line.font_size > 0)
        font_sizes.push_back(line.font_size);
    const double median_font =
        font_sizes.empty() ? 0.0 : font_sizes[font_sizes.size() / 2];
    int order = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
      auto &line = lines[i];
      DocumentBlock block;
      block.bbox = line.bbox;
      block.order = order++;
      block.text = CollapseWhitespace(line.text);
      const bool prominent =
          line.font_size >= 18.0 ||
          (median_font > 0 && line.font_size >= median_font * 1.35);
      block.type = (i == 0 && prominent)
                       ? "doc_title"
                       : (prominent ? "paragraph_title" : "text");
      if (!block.text.empty())
        page_ir.blocks.push_back(std::move(block));
    }
    result.pages.push_back(std::move(page_ir));
    if (progress)
      progress(page_index - start + 1, end - start + 1);
  }
  return result;
}

fs::path ConvertOfficeToPdf(const fs::path &path, const fs::path &work_dir) {
  fs::create_directories(work_dir);
  fs::path log = work_dir / "libreoffice.log";
  std::string cmd = "SAL_USE_VCLPLUGIN=svp QT_QPA_PLATFORM=offscreen "
                    "libreoffice --headless --convert-to pdf --outdir '" +
                    work_dir.string() + "' '" + path.string() + "' >'" +
                    log.string() + "' 2>&1";
  if (std::system(cmd.c_str()) != 0) {
    std::ifstream input(log);
    std::string details((std::istreambuf_iterator<char>(input)), {});
    throw std::runtime_error("LibreOffice conversion failed: " + details);
  }
  auto result = work_dir / (path.stem().string() + ".pdf");
  if (!fs::exists(result))
    throw std::runtime_error("LibreOffice produced no PDF");
  return result;
}
} // namespace file2md
