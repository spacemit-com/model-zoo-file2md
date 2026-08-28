/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FILE2MD_SERVICE_H
#define FILE2MD_SERVICE_H

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace SpacemiT {

enum class File2MDBackendType { kPipeline };
enum class File2MDProvider { kCpu, kSpacemiT };
enum class ParseMethod { kAuto, kText, kOcr };

struct File2MDConfig {
  File2MDBackendType backend = File2MDBackendType::kPipeline;
  File2MDProvider provider = File2MDProvider::kCpu;
  std::string model_dir;
  std::string output_dir = "output";
  int intra_op_threads = 4;
  int cpu_intra_op_threads = 8;
  int pdf_dpi = 144;
  int processing_window_size = 8;

  static File2MDConfig Preset(const std::string &name);
};

struct ConvertOptions {
  ParseMethod method = ParseMethod::kAuto;
  std::string language = "ch";
  bool formula = true;
  bool table = true;
  bool flowchart = true;
  bool image_ocr_caption = false;
  bool web_image_ocr = true;
  bool save_images = true;
  int start_page = 0;
  int end_page = -1;
};

struct PageMetrics {
  int page_index = 0;
  double layout_ms = 0.0;
  double ocr_ms = 0.0;
  double formula_ms = 0.0;
  double table_ms = 0.0;
  double flowchart_ms = 0.0;
};

struct ModelState {
  std::string model_name;
  std::string status;    // unloaded, loading, loaded, disabled, failed
  double progress = 0.0; // 0.0 - 1.0
  std::string error;
};

struct ModelLoadProgress {
  std::string model_name;
  std::string status;    // loading, loaded, failed
  double progress = 0.0; // 0.0 - 1.0
  int completed_models = 0;
  int total_models = 0;
  double overall_percentage = 0.0;
  std::string timestamp;
};

struct ConversionProgress {
  std::string stage;
  std::string stage_display;
  int current_page = 0;
  int total_pages = 0;
  double stage_percentage = 0.0;
  double percentage = 0.0;
  int completed_stages = 0;
  int total_stages = 0;
  std::string timestamp;
};

struct LogMessage {
  std::string timestamp;
  std::string level;
  std::string message;
  std::string stage;
};

class DocumentResult {
public:
  DocumentResult();
  ~DocumentResult();
  DocumentResult(DocumentResult &&) noexcept;
  DocumentResult &operator=(DocumentResult &&) noexcept;
  DocumentResult(const DocumentResult &) = delete;
  DocumentResult &operator=(const DocumentResult &) = delete;

  bool IsSuccess() const;
  bool IsEmpty() const;
  std::string GetRequestId() const;
  std::string GetMarkdown() const;
  std::string GetOutputDirectory() const;
  std::string GetManifestJson() const;
  std::string GetMiddleJson() const;
  std::string GetContentListJson() const;
  std::string GetError() const;
  int GetPageCount() const;
  double GetProcessingTime() const;
  std::vector<PageMetrics> GetPageMetrics() const;

private:
  friend class File2MDEngine;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class File2MDCallback {
public:
  virtual ~File2MDCallback() = default;
  virtual void OnStart(const std::string &) {}
  virtual void OnModelLoad(const ModelLoadProgress &) {}
  virtual void OnProgress(const ConversionProgress &) {}
  virtual void OnLog(const LogMessage &) {}
  virtual void OnPageComplete(int, int) {}
  virtual void OnComplete(std::shared_ptr<DocumentResult>) {}
  virtual void OnError(const std::string &) {}
};

class File2MDEngine {
public:
  explicit File2MDEngine(
      const File2MDConfig &config = File2MDConfig::Preset("k3-int8"));
  ~File2MDEngine();
  File2MDEngine(const File2MDEngine &) = delete;
  File2MDEngine &operator=(const File2MDEngine &) = delete;

  std::shared_ptr<DocumentResult> Call(const std::string &path_or_url,
                                       const ConvertOptions &options = {});
  std::vector<std::shared_ptr<DocumentResult>>
  CallBatch(const std::vector<std::string> &paths_or_urls,
            const ConvertOptions &options = {});
  std::vector<std::shared_ptr<DocumentResult>>
  CallDirectory(const std::string &directory,
                const ConvertOptions &options = {}, bool recursive = true);
  void CallAsync(const std::string &path_or_url,
                 const ConvertOptions &options = {});
  void SetCallback(std::shared_ptr<File2MDCallback> callback);
  bool PreloadModels(const ConvertOptions &options = {});
  bool AreModelsReady() const;
  std::vector<ModelState> GetModelStates() const;
  void Cancel();
  void Shutdown();

  bool IsInitialized() const;
  std::string GetBackendName() const;
  File2MDConfig GetConfig() const;
  static std::string GetVersion();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

namespace file2md {
std::string ConvertToMarkdown(
    const std::string &path_or_url,
    const File2MDConfig &config = File2MDConfig::Preset("k3-int8"));
}

} // namespace SpacemiT
#endif
