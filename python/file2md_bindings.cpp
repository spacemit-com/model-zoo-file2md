#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "file2md_service.h"

#include <mutex>
#include <stdexcept>
#include <utility>

namespace py = pybind11;
using namespace SpacemiT;

namespace {

class PyFile2MDCallback final : public File2MDCallback {
public:
  void SetOnStart(py::object callback) { Set(callback, on_start_); }
  void SetOnModelLoad(py::object callback) { Set(callback, on_model_load_); }
  void SetOnProgress(py::object callback) { Set(callback, on_progress_); }
  void SetOnLog(py::object callback) { Set(callback, on_log_); }
  void SetOnPageComplete(py::object callback) {
    Set(callback, on_page_complete_);
  }
  void SetOnComplete(py::object callback) { Set(callback, on_complete_); }
  void SetOnError(py::object callback) { Set(callback, on_error_); }

  void OnStart(const std::string &source) override {
    Invoke(on_start_, source);
  }

  void OnModelLoad(const ModelLoadProgress &event) override {
    Invoke(on_model_load_, event);
  }

  void OnProgress(const ConversionProgress &event) override {
    Invoke(on_progress_, event);
  }

  void OnLog(const LogMessage &event) override { Invoke(on_log_, event); }

  void OnPageComplete(int current, int total) override {
    Invoke(on_page_complete_, current, total);
  }

  void OnComplete(std::shared_ptr<DocumentResult> result) override {
    Invoke(on_complete_, std::move(result));
  }

  void OnError(const std::string &error) override { Invoke(on_error_, error); }

private:
  static void Set(py::object callback, py::object &target, std::mutex &mutex) {
    if (!callback.is_none() && !PyCallable_Check(callback.ptr())) {
      throw std::invalid_argument("callback must be callable or None");
    }
    std::lock_guard<std::mutex> lock(mutex);
    target = std::move(callback);
  }

  void Set(py::object callback, py::object &target) {
    Set(std::move(callback), target, mutex_);
  }

  template <typename... Args> void Invoke(py::object &target, Args &&...args) {
    py::gil_scoped_acquire acquire;
    py::object callback;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      callback = target;
    }
    if (!callback.is_none())
      callback(std::forward<Args>(args)...);
  }

  std::mutex mutex_;
  py::object on_start_ = py::none();
  py::object on_model_load_ = py::none();
  py::object on_progress_ = py::none();
  py::object on_log_ = py::none();
  py::object on_page_complete_ = py::none();
  py::object on_complete_ = py::none();
  py::object on_error_ = py::none();
};

} // namespace

PYBIND11_MODULE(_spacemit_file2md, m) {
  m.doc() = "File2MD native document-to-Markdown bindings";
  m.attr("__version__") = File2MDEngine::GetVersion();
  m.attr("__author__") = "SpacemiT";

  py::enum_<File2MDBackendType>(m, "File2MDBackendType")
      .value("PIPELINE", File2MDBackendType::kPipeline)
      .export_values();
  py::enum_<File2MDProvider>(m, "File2MDProvider")
      .value("CPU", File2MDProvider::kCpu)
      .value("SPACEMIT", File2MDProvider::kSpacemiT)
      .export_values();
  py::enum_<ParseMethod>(m, "ParseMethod")
      .value("AUTO", ParseMethod::kAuto)
      .value("TEXT", ParseMethod::kText)
      .value("OCR", ParseMethod::kOcr)
      .export_values();
  m.attr("Provider") = m.attr("File2MDProvider");

  py::class_<File2MDConfig>(m, "File2MDConfig")
      .def(py::init<>())
      .def_readwrite("backend", &File2MDConfig::backend)
      .def_readwrite("provider", &File2MDConfig::provider)
      .def_readwrite("model_dir", &File2MDConfig::model_dir)
      .def_readwrite("output_dir", &File2MDConfig::output_dir)
      .def_readwrite("intra_op_threads", &File2MDConfig::intra_op_threads)
      .def_readwrite("cpu_intra_op_threads",
                     &File2MDConfig::cpu_intra_op_threads)
      .def_readwrite("pdf_dpi", &File2MDConfig::pdf_dpi)
      .def_readwrite("processing_window_size",
                     &File2MDConfig::processing_window_size)
      .def_static("preset", &File2MDConfig::Preset, py::arg("name"));

  py::class_<ConvertOptions>(m, "ConvertOptions")
      .def(py::init<>())
      .def_readwrite("method", &ConvertOptions::method)
      .def_readwrite("language", &ConvertOptions::language)
      .def_readwrite("formula", &ConvertOptions::formula)
      .def_readwrite("table", &ConvertOptions::table)
      .def_readwrite("flowchart", &ConvertOptions::flowchart)
      .def_readwrite("image_ocr_caption", &ConvertOptions::image_ocr_caption)
      .def_readwrite("web_image_ocr", &ConvertOptions::web_image_ocr)
      .def_readwrite("save_images", &ConvertOptions::save_images)
      .def_readwrite("start_page", &ConvertOptions::start_page)
      .def_readwrite("end_page", &ConvertOptions::end_page);

  py::class_<PageMetrics>(m, "PageMetrics")
      .def_readonly("page_index", &PageMetrics::page_index)
      .def_readonly("layout_ms", &PageMetrics::layout_ms)
      .def_readonly("ocr_ms", &PageMetrics::ocr_ms)
      .def_readonly("formula_ms", &PageMetrics::formula_ms)
      .def_readonly("table_ms", &PageMetrics::table_ms)
      .def_readonly("flowchart_ms", &PageMetrics::flowchart_ms);

  py::class_<ModelState>(m, "ModelState")
      .def_readonly("model_name", &ModelState::model_name)
      .def_readonly("status", &ModelState::status)
      .def_readonly("progress", &ModelState::progress)
      .def_readonly("error", &ModelState::error);

  py::class_<ModelLoadProgress>(m, "ModelLoadProgress")
      .def_readonly("model_name", &ModelLoadProgress::model_name)
      .def_readonly("status", &ModelLoadProgress::status)
      .def_readonly("progress", &ModelLoadProgress::progress)
      .def_readonly("completed_models", &ModelLoadProgress::completed_models)
      .def_readonly("total_models", &ModelLoadProgress::total_models)
      .def_readonly("overall_percentage",
                    &ModelLoadProgress::overall_percentage)
      .def_readonly("timestamp", &ModelLoadProgress::timestamp);

  py::class_<ConversionProgress>(m, "ConversionProgress")
      .def_readonly("stage", &ConversionProgress::stage)
      .def_readonly("stage_display", &ConversionProgress::stage_display)
      .def_readonly("current_page", &ConversionProgress::current_page)
      .def_readonly("total_pages", &ConversionProgress::total_pages)
      .def_readonly("stage_percentage", &ConversionProgress::stage_percentage)
      .def_readonly("percentage", &ConversionProgress::percentage)
      .def_readonly("completed_stages", &ConversionProgress::completed_stages)
      .def_readonly("total_stages", &ConversionProgress::total_stages)
      .def_readonly("timestamp", &ConversionProgress::timestamp);

  py::class_<LogMessage>(m, "LogMessage")
      .def_readonly("timestamp", &LogMessage::timestamp)
      .def_readonly("level", &LogMessage::level)
      .def_readonly("message", &LogMessage::message)
      .def_readonly("stage", &LogMessage::stage);

  py::class_<DocumentResult, std::shared_ptr<DocumentResult>>(m,
                                                              "DocumentResult")
      .def("is_success", &DocumentResult::IsSuccess)
      .def("is_empty", &DocumentResult::IsEmpty)
      .def("get_request_id", &DocumentResult::GetRequestId)
      .def("get_markdown", &DocumentResult::GetMarkdown)
      .def("get_output_directory", &DocumentResult::GetOutputDirectory)
      .def("get_manifest_json", &DocumentResult::GetManifestJson)
      .def("get_middle_json", &DocumentResult::GetMiddleJson)
      .def("get_content_list_json", &DocumentResult::GetContentListJson)
      .def("get_error", &DocumentResult::GetError)
      .def("get_page_count", &DocumentResult::GetPageCount)
      .def("get_processing_time", &DocumentResult::GetProcessingTime)
      .def("get_page_metrics", &DocumentResult::GetPageMetrics)
      .def_property_readonly("success", &DocumentResult::IsSuccess)
      .def_property_readonly("empty", &DocumentResult::IsEmpty)
      .def_property_readonly("request_id", &DocumentResult::GetRequestId)
      .def_property_readonly("markdown", &DocumentResult::GetMarkdown)
      .def_property_readonly("output_directory",
                             &DocumentResult::GetOutputDirectory)
      .def_property_readonly("manifest_json", &DocumentResult::GetManifestJson)
      .def_property_readonly("middle_json", &DocumentResult::GetMiddleJson)
      .def_property_readonly("content_list_json",
                             &DocumentResult::GetContentListJson)
      .def_property_readonly("error", &DocumentResult::GetError)
      .def_property_readonly("page_count", &DocumentResult::GetPageCount)
      .def_property_readonly("processing_time",
                             &DocumentResult::GetProcessingTime)
      .def_property_readonly("page_metrics", &DocumentResult::GetPageMetrics)
      .def("__bool__", &DocumentResult::IsSuccess)
      .def("__str__", &DocumentResult::GetMarkdown)
      .def("__repr__", [](const DocumentResult &result) {
        return "<DocumentResult success=" +
               std::string(result.IsSuccess() ? "True" : "False") +
               " pages=" + std::to_string(result.GetPageCount()) + ">";
      });

  py::class_<PyFile2MDCallback, std::shared_ptr<PyFile2MDCallback>> callback(
      m, "File2MDCallback");
  callback.def(py::init<>())
      .def("on_start", &PyFile2MDCallback::SetOnStart, py::arg("callback"))
      .def("on_model_load", &PyFile2MDCallback::SetOnModelLoad,
           py::arg("callback"))
      .def("on_progress", &PyFile2MDCallback::SetOnProgress,
           py::arg("callback"))
      .def("on_log", &PyFile2MDCallback::SetOnLog, py::arg("callback"))
      .def("on_page_complete", &PyFile2MDCallback::SetOnPageComplete,
           py::arg("callback"))
      .def("on_complete", &PyFile2MDCallback::SetOnComplete,
           py::arg("callback"))
      .def("on_error", &PyFile2MDCallback::SetOnError, py::arg("callback"));

  py::class_<File2MDEngine>(m, "File2MDEngine")
      .def(py::init<const File2MDConfig &>(), py::arg("config"))
      .def(py::init([] {
        return std::make_unique<File2MDEngine>(
            File2MDConfig::Preset("k3-int8"));
      }))
      .def(
          "convert",
          [](File2MDEngine &engine, const std::string &path_or_url,
             const ConvertOptions &options) {
            py::gil_scoped_release release;
            return engine.Call(path_or_url, options);
          },
          py::arg("path_or_url"), py::arg("options") = ConvertOptions{})
      .def(
          "convert_batch",
          [](File2MDEngine &engine,
             const std::vector<std::string> &paths_or_urls,
             const ConvertOptions &options) {
            py::gil_scoped_release release;
            return engine.CallBatch(paths_or_urls, options);
          },
          py::arg("paths_or_urls"), py::arg("options") = ConvertOptions{})
      .def(
          "convert_directory",
          [](File2MDEngine &engine, const std::string &directory,
             const ConvertOptions &options, bool recursive) {
            py::gil_scoped_release release;
            return engine.CallDirectory(directory, options, recursive);
          },
          py::arg("directory"), py::arg("options") = ConvertOptions{},
          py::arg("recursive") = true)
      .def(
          "convert_async",
          [](File2MDEngine &engine, const std::string &path_or_url,
             const ConvertOptions &options) {
            py::gil_scoped_release release;
            engine.CallAsync(path_or_url, options);
          },
          py::arg("path_or_url"), py::arg("options") = ConvertOptions{})
      .def(
          "set_callback",
          [](File2MDEngine &engine,
             std::shared_ptr<PyFile2MDCallback> callback) {
            engine.SetCallback(std::move(callback));
          },
          py::arg("callback"))
      .def(
          "preload_models",
          [](File2MDEngine &engine, const ConvertOptions &options) {
            py::gil_scoped_release release;
            return engine.PreloadModels(options);
          },
          py::arg("options") = ConvertOptions{})
      .def("are_models_ready", &File2MDEngine::AreModelsReady)
      .def("get_model_states", &File2MDEngine::GetModelStates)
      .def("cancel", &File2MDEngine::Cancel)
      .def("shutdown",
           [](File2MDEngine &engine) {
             py::gil_scoped_release release;
             engine.Shutdown();
           })
      .def("is_initialized", &File2MDEngine::IsInitialized)
      .def("get_backend_name", &File2MDEngine::GetBackendName)
      .def("get_config", &File2MDEngine::GetConfig)
      .def_static("get_version", &File2MDEngine::GetVersion);

  m.def(
      "convert",
      [](const std::string &path_or_url, const File2MDConfig &config) {
        py::gil_scoped_release release;
        return file2md::ConvertToMarkdown(path_or_url, config);
      },
      py::arg("path_or_url"),
      py::arg("config") = File2MDConfig::Preset("k3-int8"));
}
