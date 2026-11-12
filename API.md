# File2MD API

## 运行时依赖

PDFium 是可选的 PDF 增强依赖，负责公式识别所需的 PDF 页面渲染，不包含在 Python
Wheel 中。源码构建时按以下顺序处理：

1. 使用 `FILE2MD_PDFIUM_LIBRARY` 指定的库；
2. 使用系统 `libpdfium.so`；
3. 从 File2MD 第三方归档下载并校验到 `~/.cache/file2md/thirdparty/`；
4. 无网络或下载失败时，使用 Poppler 完成基础 PDF 渲染。

手动下载：

```bash
./scripts/download_pdfium.sh
```

指定自定义路径：

```bash
export FILE2MD_PDFIUM_LIBRARY=/opt/spacemit/lib/libpdfium.so
```

需要在构建阶段强制要求 PDFium 时：

```bash
cmake -S . -B build -DFILE2MD_REQUIRE_PDFIUM=ON
```

模型不包含在 Wheel 中，默认目录为 `~/.cache/models/file2md`，可通过
`scripts/download_models.sh` 下载，或使用 `FILE2MD_MODEL_DIR` 指定已有模型目录。

File2MD 是文档转 Markdown 组件，提供 C++ 与 Python API。C++ 公共入口为
`include/file2md_service.h`，Python 包名为 `spacemit_file2md`。

## 功能特性

- 单文件、批量和目录转换；
- 同步调用和回调式异步调用；
- PDF 原生文本/OCR 自动分流；
- Layout、OCR、公式、表格和流程图识别；
- TXT、XLS、XLSX 直接转换；
- Office 文档经 LibreOffice 转换；
- 网页 DOM 与正文图片转换；
- 模型预加载、状态查询、进度、日志和取消接口；
- Markdown、结构化 JSON、图片和逐页性能数据。

---

## C++ API

### 1. 配置

```cpp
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

    static File2MDConfig Preset(const std::string& name);
};

}
```

预设：

| 名称 | Provider | 用途 |
| --- | --- | --- |
| `k3-int8` | `kSpacemiT` | SpacemiT K3 端侧推理；EP 阶段 8 核（`intra_op_threads=8`），公式默认全 EP |
| `cpu` | `kCpu` | CPU 开发和回归测试 |

`model_dir` 默认读取 `FILE2MD_MODEL_DIR`；未设置时使用
`~/.cache/models/file2md`。

### 2. 转换选项

```cpp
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
```

| 字段 | 说明 |
| --- | --- |
| `method` | PDF 解析方式；`kAuto` 自动选择，`kText` 强制原生文本，`kOcr` 强制 OCR |
| `language` | OCR 语言，中文默认使用 `ch` |
| `formula` | 是否启用公式识别 |
| `table` | 是否启用表格识别 |
| `flowchart` | 是否启用流程图识别 |
| `image_ocr_caption` | 是否对普通文档图片执行独立裁剪 OCR，并在图片下方输出虚线框图注；默认关闭 |
| `web_image_ocr` | 是否识别网页正文图片；关闭时仍保留 DOM 正文和图片链接 |
| `save_images` | 是否保存提取的图片工件 |
| `start_page/end_page` | PDF 页码范围，页码从 0 开始，`end_page=-1` 表示最后一页 |

### 3. File2MDEngine

```cpp
class File2MDEngine {
public:
    explicit File2MDEngine(
        const File2MDConfig& config = File2MDConfig::Preset("k3-int8"));

    std::shared_ptr<DocumentResult>
    Call(const std::string& path_or_url,
         const ConvertOptions& options = {});

    std::vector<std::shared_ptr<DocumentResult>>
    CallBatch(const std::vector<std::string>& paths_or_urls,
              const ConvertOptions& options = {});

    std::vector<std::shared_ptr<DocumentResult>>
    CallDirectory(const std::string& directory,
                  const ConvertOptions& options = {},
                  bool recursive = true);

    void CallAsync(const std::string& path_or_url,
                   const ConvertOptions& options = {});
    void SetCallback(std::shared_ptr<File2MDCallback> callback);

    bool PreloadModels(const ConvertOptions& options = {});
    bool AreModelsReady() const;
    std::vector<ModelState> GetModelStates() const;

    void Cancel();
    void Shutdown();
    bool IsInitialized() const;
    std::string GetBackendName() const;
    File2MDConfig GetConfig() const;
    static std::string GetVersion();
};
```

### 4. 同步转换示例

```cpp
#include "file2md_service.h"
#include <iostream>
#include <stdexcept>

using namespace SpacemiT;

int main() {
    auto config = File2MDConfig::Preset("k3-int8");
    config.output_dir = "/tmp/file2md-output";

    ConvertOptions options;
    options.method = ParseMethod::kAuto;

    File2MDEngine engine(config);
    auto result = engine.Call("/data/report.pdf", options);
    if (!result->IsSuccess()) {
        throw std::runtime_error(result->GetError());
    }

    std::cout << result->GetMarkdown() << std::endl;
    std::cout << "输出目录: " << result->GetOutputDirectory() << std::endl;
    std::cout << "耗时: " << result->GetProcessingTime() << " ms" << std::endl;
    return 0;
}
```

批量和目录：

```cpp
auto batch = engine.CallBatch({"a.pdf", "b.xlsx"}, options);
auto directory = engine.CallDirectory("/data/documents", options, true);
```

网页：

```cpp
options.web_image_ocr = false;
auto page = engine.Call("https://example.com/article", options);
```

PDF、Word、PPT 普通图片 OCR 图注：

```cpp
options.image_ocr_caption = true;
```

开启后只处理未生成 Mermaid 的普通 `image` 块。识别结果以
`<div style="border:1px dashed ...">图注：...</div>` 追加在图片下方；正文、
图题、表格、公式和流程图结果不参与改写。

上层服务必须对 URL 做协议、域名、内网地址和重定向校验，防止 SSRF。

### 5. 回调接口

```cpp
class File2MDCallback {
public:
    virtual ~File2MDCallback() = default;
    virtual void OnStart(const std::string& source) {}
    virtual void OnModelLoad(const ModelLoadProgress& event) {}
    virtual void OnProgress(const ConversionProgress& event) {}
    virtual void OnLog(const LogMessage& event) {}
    virtual void OnPageComplete(int current, int total) {}
    virtual void OnComplete(std::shared_ptr<DocumentResult> result) {}
    virtual void OnError(const std::string& error) {}
};
```

```cpp
class MyCallback : public File2MDCallback {
public:
    void OnModelLoad(const ModelLoadProgress& e) override {
        std::cout << e.model_name << " " << e.overall_percentage << "%\n";
    }

    void OnProgress(const ConversionProgress& e) override {
        std::cout << e.stage << " " << e.percentage << "% "
                  << e.current_page << "/" << e.total_pages << "\n";
    }

    void OnLog(const LogMessage& e) override {
        std::cout << "[" << e.level << "] " << e.message << "\n";
    }
};

engine.SetCallback(std::make_shared<MyCallback>());
engine.CallAsync("/data/report.pdf", options);
```

同一个 engine 同时只运行一个异步任务。`Cancel()` 是协作式取消，流水线会在安全的
阶段或页面边界检查取消状态。

### 6. 进度事件

```cpp
struct ConversionProgress {
    std::string stage;
    std::string stage_display;
    int current_page;
    int total_pages;
    double stage_percentage;
    double percentage;
    int completed_stages;
    int total_stages;
    std::string timestamp;
};
```

常见阶段包括 `input`、`web_fetch`、`dom_parse`、`image_download`、
`libreoffice`、`render`、`layout`、`ocr`、`formula`、`table`、`flowchart`、
`markdown` 和 `artifacts`。不同输入只报告实际经过的阶段。

### 7. 模型加载事件和状态

```cpp
struct ModelLoadProgress {
    std::string model_name;
    std::string status;       // loading, loaded, failed
    double progress;          // 当前模型 0.0 - 1.0
    int completed_models;
    int total_models;
    double overall_percentage;
    std::string timestamp;
};

struct ModelState {
    std::string model_name;
    std::string status;       // unloaded, loading, loaded, disabled, failed
    double progress;
    std::string error;
};
```

服务启动时可以预加载并检查模型：

```cpp
if (!engine.PreloadModels(options)) {
    for (const auto& state : engine.GetModelStates()) {
        if (!state.error.empty()) {
            std::cerr << state.model_name << ": " << state.error << std::endl;
        }
    }
}
```

### 8. DocumentResult

```cpp
class DocumentResult {
public:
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
};
```

`GetMarkdown()` 返回完整 Markdown。`GetManifestJson()` 包含输入路由、页数、处理
时间和各页指标；`route` 常见值包括 `pdf-text`、`pdf-ocr`、`image-inference`、
`direct-xlsx`、`web-dom` 和 `web-image-inference`。

---

## Python API

### 1. 导入和配置

```python
import spacemit_file2md as file2md

config = file2md.File2MDConfig.preset("k3-int8")
config.model_dir = "/data/models/file2md"
config.output_dir = "/tmp/file2md-output"
config.intra_op_threads = 8
config.cpu_intra_op_threads = 8
config.pdf_dpi = 144
config.processing_window_size = 32
```

Python 枚举：

```python
file2md.File2MDProvider.CPU
file2md.File2MDProvider.SPACEMIT
file2md.ParseMethod.AUTO
file2md.ParseMethod.TEXT
file2md.ParseMethod.OCR
file2md.File2MDBackendType.PIPELINE
```

### 2. 转换

```python
engine = file2md.File2MDEngine(config)

options = file2md.ConvertOptions()
options.method = file2md.ParseMethod.AUTO
options.language = "ch"
options.formula = True
options.table = True
options.flowchart = True
options.web_image_ocr = False
options.save_images = True

result = engine.convert("/data/report.pdf", options)
if not result.success:
    raise RuntimeError(result.error)

print(result.markdown)
engine.shutdown()
```

批量、目录和网页：

```python
results = engine.convert_batch(["a.pdf", "b.xlsx"], options)
results = engine.convert_directory("/data/documents", options, recursive=True)
page = engine.convert("https://example.com/article", options)
```

便捷函数只返回 Markdown 字符串：

```python
markdown = file2md.convert("/data/report.pdf", config)
```

### 3. Python 回调

```python
callback = file2md.File2MDCallback()
callback.on_start(lambda source: print("start", source))
callback.on_model_load(lambda e: print(
    "model", e.model_name, e.status, e.overall_percentage))
callback.on_progress(lambda e: print(
    e.stage, e.percentage, e.current_page, e.total_pages))
callback.on_log(lambda e: print(e.level, e.stage, e.message))
callback.on_page_complete(lambda current, total: print(current, total))
callback.on_complete(lambda result: print("complete", result.success))
callback.on_error(lambda error: print("error", error))

engine.set_callback(callback)
engine.convert_async("/data/report.pdf", options)
```

转换执行期间 pybind11 会释放 Python GIL，回调执行时重新获取 GIL。回调函数应保持
短小；需要写数据库或发送 WebSocket 时应将事件投递到应用自己的队列。

### 4. Python 方法

| 方法 | 说明 |
| --- | --- |
| `convert(path_or_url, options)` | 同步转换单个文件或网页 |
| `convert_batch(paths_or_urls, options)` | 按顺序转换多个输入 |
| `convert_directory(directory, options, recursive=True)` | 转换目录中的支持文件 |
| `convert_async(path_or_url, options)` | 启动回调式异步转换 |
| `set_callback(callback)` | 设置回调对象 |
| `preload_models(options)` | 预加载启用的模型 |
| `are_models_ready()` | 查询模型是否就绪 |
| `get_model_states()` | 查询逐模型状态和错误 |
| `cancel()` | 请求取消当前任务 |
| `shutdown()` | 释放引擎资源 |
| `is_initialized()` | 查询引擎是否初始化 |
| `get_backend_name()` | 返回后端名称，目前为 `pipeline` |
| `get_config()` | 返回当前配置 |
| `get_version()` | 返回组件版本 |

### 5. Python 结果字段

`DocumentResult` 同时提供属性和 `get_*` 方法：

| 属性 | 说明 |
| --- | --- |
| `success` | 是否成功 |
| `empty` | 结果是否为空 |
| `request_id` | 请求 ID |
| `markdown` | 完整 Markdown |
| `output_directory` | 输出目录 |
| `manifest_json` | manifest JSON 字符串 |
| `middle_json` | 中间结构 JSON 字符串 |
| `content_list_json` | 内容列表 JSON 字符串 |
| `error` | 错误信息 |
| `page_count` | 页数或网页图片推理页数 |
| `processing_time` | 总处理时间，单位毫秒 |
| `page_metrics` | 逐页阶段耗时 |

### 6. FastAPI 中使用

`engine.convert()` 是同步调用，应放入线程池：

```python
result = await asyncio.to_thread(engine.convert, local_path, options)
```

进度回调从工作线程触发，可安全投递回事件循环：

```python
loop = asyncio.get_running_loop()
events: asyncio.Queue[dict] = asyncio.Queue()

callback.on_progress(lambda e: loop.call_soon_threadsafe(
    events.put_nowait,
    {
        "type": "progress",
        "stage": e.stage,
        "percentage": e.percentage,
        "current_page": e.current_page,
        "total_pages": e.total_pages,
    },
))
```

File2MD 不接收 `UploadFile`。FastAPI 需要先保存文件，再把本地路径传给
`engine.convert()`。

---

## 输入路由与输出

| 输入 | 典型路由 |
| --- | --- |
| TXT | `direct-text` |
| XLS | `direct-xls` |
| XLSX | `direct-xlsx` |
| PDF 原生文本 | `pdf-text` |
| PDF OCR | `pdf-ocr` |
| 图片 | `image-inference` |
| Office | `office-text` 或 `office-ocr` |
| 纯 DOM 网页 | `web-dom` |
| 带图片推理网页 | `web-image-inference` |

输出目录：

```text
<output_dir>/<输入名称>/auto/
├── <输入名称>.md
├── <输入名称>_middle.json
├── <输入名称>_content_list.json
├── manifest.json
└── images/
```

`save_images=false` 时不保存提取图片。网页远程图片仍会以原 URL 保留在 Markdown
中。
