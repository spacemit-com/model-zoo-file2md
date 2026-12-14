# File2MD 组件

## 1. 项目简介

File2MD 是面向 SpacemiT 端侧平台的文档转 Markdown 组件，提供统一的 C++ 接口
和 Python 绑定，可集成到 AI Lab、知识库导入、文档问答等应用中。

组件通过 ONNX Runtime 执行版面分析、OCR、公式识别、表格识别和流程图识别，
同时为文本、电子表格和网页提供直接转换路径。

| 类别 | 支持能力 |
| --- | --- |
| 输入格式 | PDF、TXT、XLS/XLSX、DOC/DOCX、PPT/PPTX、PNG/JPG/WebP 等图片 |
| 网页 | HTTP/HTTPS 网页正文、代码块、表格、公式和正文图片 |
| 文档理解 | Layout、OCR、Formula、Table、Flowchart |
| 输出 | Markdown、`manifest.json`、`middle.json`、`content_list.json`、图片工件 |
| 加速 | SpacemiT EP；也支持 CPU ONNX Runtime |
| 接口 | C++（`include/file2md_service.h`）、Python（`spacemit_file2md`） |

File2MD 是可被上层应用调用的组件，不提供 HTTP Server。文件上传、身份认证、任务
管理和 WebSocket 由 FastAPI 等应用层实现。File2MD 的网页能力是主动抓取并转换
网页 URL，与对外提供 HTTP 服务无关。

## 2. 验证模型

按以下顺序安装依赖、准备模型并运行示例。

### 2.1 安装依赖

- 编译环境：CMake ≥ 3.18、C++17 编译器、pkg-config；
- 推理与图像：ONNX Runtime、OpenCV ≥ 4.7；
- 文档处理：Poppler、libarchive、LibreOffice；
- PDF 渲染：可选 PDFium（`libpdfium.so`）；没有 PDFium 时使用 Poppler；
- 网页处理：libcurl、libxml2、Chromium；
- Python 绑定：Python ≥ 3.10、pybind11、setuptools、wheel。

在 SpacemiT 端侧系统安装：

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config \
  libopencv-dev libpoppler-cpp-dev libarchive-dev \
  libxml2-dev libcurl4-openssl-dev nlohmann-json3-dev \
  spacemit-onnxruntime python3-spacemit-ort \
  libreoffice chromium python3-xlrd python3-pybind11
```

图像转 PDF 需要 OpenCV 的 JPEG 4:4:4 编码参数。Bianbu 系统 OpenCV 低于 4.7 时，
安装 `opencv-spacemit`，CMake 会查找 `/opt/opencv-spacemit` 下的 OpenCV 4 或 5。
已有构建目录若缓存了旧版本，可用 CMake 参数 `-UOpenCV_DIR` 重新查找。

主要 CMake 选项：

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `FILE2MD_ENABLE_WEB_CONVERTER` | ON | 启用网页 URL 转换，需要 libcurl、libxml2 和可选 Chromium |
| `FILE2MD_BUILD_EXAMPLES` | ON | 构建 `file2md_demo` |
| `FILE2MD_BUILD_TESTS` | ON | 构建 C++ 测试 |
| `BUILD_PYTHON_BINDINGS` | OFF | 构建 pybind11 扩展 |
| `FILE2MD_ORT_ROOT` | 空 | 指定 ONNX Runtime 安装前缀；设置后不下载 EP 运行库 |
| `FILE2MD_SPACEMIT_EP_FETCH` | riscv64 上 ON | 下载经过校验的 SpacemiT EP 运行库（含配套 ONNX Runtime） |
| `FILE2MD_PDFIUM_FETCH` | ON | 系统没有 PDFium 时下载经过校验的运行库 |
| `FILE2MD_REQUIRE_PDFIUM` | OFF | 找不到或无法下载 PDFium 时终止配置 |
| `FILE2MD_MODEL_FETCH_OFF` | ON | 默认关闭 CMake 配置阶段的模型下载 |

SpacemiT EP 运行库包含 `libspacemit_ep.so.2`（EP 2.0.8-a0）、它依赖的
`libspert.so.1`（SpeRT 0.7.0）、经过验证的 ONNX Runtime `1.24.2+spacemit.a1`
及其头文件。EP 在运行时直接使用进程内 ONNX Runtime 的内部符号，必须与同一套
ONNX Runtime 一起使用。未通过 `FILE2MD_ORT_ROOT`/`FILE2MD_ORT_LIBRARY` 指定
ONNX Runtime 时，CMake 会把这套运行库下载到：

```text
~/.cache/file2md/thirdparty/spacemit-ep-2.0.8-a0-file2md/
```

并用其中的 ONNX Runtime 构建；运行时自动加载同目录下的 EP，无需设置
`LD_LIBRARY_PATH`。下载地址和手动下载方式：

```text
https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/thirdparty/spacemit-ep-2.0.8-a0-file2md.tar.gz
```

```bash
./scripts/download_ep.sh
```

下载文件使用固定 SHA-256 校验。TCM 由系统软件包 `spacemit-tcm` 提供（随
`python3-spacemit-ort`/`spacemit-runtime` 安装），不包含在运行库中。需要使用其他
EP 文件时，设置 `FILE2MD_SPACEMIT_EP_LIBRARY`；它必须与程序链接的 ONNX Runtime
配套。

PDFium 是 PDF 公式渲染的增强依赖，不打包进 Wheel。构建源码时，CMake 会查找系统
`libpdfium.so`；找不到时从 File2MD 第三方归档下载到：

```text
~/.cache/file2md/thirdparty/libpdfium.so
```

下载地址：

```text
https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/thirdparty/libpdfium.so
```

下载文件会使用固定 SHA-256 校验。也可以手动下载：

```bash
./scripts/download_pdfium.sh
```

如果无网络或未提供 PDFium，仍可完成构建，PDF 渲染自动使用 Poppler。需要在构建
阶段强制要求 PDFium 时：

```bash
cmake -S . -B build -DFILE2MD_REQUIRE_PDFIUM=ON
```

运行时也可以通过 `FILE2MD_PDFIUM_LIBRARY` 指定自定义路径：

```bash
export FILE2MD_PDFIUM_LIBRARY=/opt/spacemit/lib/libpdfium.so
```

### 2.2 下载模型

`scripts/download_models.sh --check` 可只检查本地模型完整性。检查包含 Layout、
OCR、公式 encoder/prefill/decode、tokenizer、表格和流程图组件；支持 `.dynq.onnx`
和 `.onnx` 文件。指定新公式模型时，缺失的组件会报错，不会改用旧目录的模型。

公式模型 `_adaptive` bundle 随模型归档一起分发
（`MFR/mfr_onnx/unimernet_hf_small_2503_adaptive`），下载脚本和构建都会优先使用它。
使用 SpacemiT provider（`k3-int8` 预设或 demo 的 `--spacemit`）且未设置任何
`MINERU_MFR_*` 变量时，File2MD 默认采用与当前 MinerU 服务相同的配置：公式
全部阶段走 EP（MFR 最多 6 核），版面、OCR、表格等 EP 阶段使用 8 核。等价的
显式写法如下，`<模型目录>` 为 `FILE2MD_MODEL_DIR`（默认 `~/.cache/models/file2md`）：

```bash
export MINERU_MFR_SCHEDULING=ep
export MINERU_MFR_MODEL_DIR=<模型目录>/MFR/mfr_onnx/unimernet_hf_small_2503_adaptive
export MINERU_MFR_ALL_EP=1
export MINERU_PARALLEL_MFR=0
export MINERU_EP_EXCLUSIVE_THREADS=8
export MINERU_EP_COMPUTE_THREADS=8
```

需要公式改走 CPU 时设置 `MINERU_MFR_SCHEDULING=cpu`；也可以通过
`MINERU_MFR_MODEL_DIR` 指向服务方另外提供的公式模型。

使用 SpacemiT provider 时，公式识别按整批 encoder、整批 prefill、逐公式 decode
分阶段持有 EP 会话，每阶段结束后释放。CPU provider 可以加载同一 bundle 做独立
对照。`MINERU_MFR_ENCODER_SIZE` 支持 `192x672` 或 `192,672` 格式，尺寸须为 32
的正整数倍；默认仍为 `192x672`。这里的 `_adaptive` 是模型目录名；
`MINERU_MFR_SCHEDULING=adaptive` 的按面积调度尚未移植，当前支持 `cpu` 和 `ep`。
`MINERU_PARALLEL_MFR=0` 与当前 Python 服务的串行全 EP 配置一致；Python 的并行
MFR 模式会强制公式走 CPU，使用相同模型也可能得到不同的 LaTeX。C++ 当前按上述
全 EP 配置逐阶段串行执行。

构建时与下载脚本均支持 `FILE2MD_MODEL_URL` 覆盖模型归档地址。归档内的
`MFR/mfr_onnx/unimernet_hf_small_2503_adaptive` 会作为默认公式目录；如果要从
别处取公式模型，用 `MINERU_MFR_MODEL_DIR` 显式指定，下载脚本不会用归档里的
模型去补全这个独立目录。

模型地址：

```text
https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/PDF-Extract-Kit-onnx-1.tar.gz
```

推荐使用组件脚本下载并校验：

```bash
cd file2md
./scripts/download_models.sh
```

模型默认安装到：

```text
~/.cache/models/file2md
```

也可以指定其他位置：

```bash
export FILE2MD_MODEL_DIR=/data/models/file2md
./scripts/download_models.sh
```

模型目录中应至少包含 Layout、OCR、MFR、TabRec 和 flowchart 等子目录。模型不完整
时，`PreloadModels()`/`preload_models()` 会返回失败，具体错误可通过模型状态查询。

### 2.3 C++ 构建与测试

```bash
cd file2md
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFILE2MD_ENABLE_WEB_CONVERTER=ON \
  -DFILE2MD_BUILD_TESTS=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

转换本地文档：

```bash
./build/file2md_demo /data/report.pdf \
  --model-dir ~/.cache/models/file2md \
  --spacemit \
  -o /tmp/file2md-output
```

转换网页并识别正文图片：

```bash
./build/file2md_demo \
  'https://www.cnblogs.com/hazy-star/p/22098783' \
  --spacemit --web-img-ocr \
  -o /tmp/file2md-output
```

### 2.4 Python wheel 构建与测试

```bash
cd file2md/python
python3 -m build --wheel --no-isolation
python3 -m pip install dist/spacemit_file2md-*.whl
python3 -c 'import spacemit_file2md as f; print(f.__version__)'
```

Wheel 只包含 Python 接口和 C++ 扩展，不包含模型、PDFium 和系统软件包。通过源码仓库
或 AI SDK 安装时，先运行 `scripts/download_models.sh` 和
`scripts/download_pdfium.sh`。如果用户只拿到 Wheel，需要由上层安装器完成这两项
准备工作，或者另行获取组件源码中的下载脚本；仅执行 `pip install` 不会自动下载模型。

运行示例：

```bash
python3 examples/convert_local.py /data/report.pdf \
  --output-dir /tmp/file2md-output

python3 examples/convert_local.py \
  'https://www.cnblogs.com/hazy-star/p/22098783' \
  --output-dir /tmp/file2md-output
```

wheel 与 Python ABI、CPU 架构绑定。例如
`spacemit_file2md-0.1.2-cp314-cp314-linux_riscv64.whl` 只能安装到 Linux
RISC-V 64 的 CPython 3.14 环境。

## 3. 应用开发

### 3.1 构建与集成产物

完成构建后，应用开发需要的接口和产物如下：

| 产物 | 说明 |
| --- | --- |
| `include/file2md_service.h` | 公开 C++ API 头文件 |
| `build/libfile2md.a` | C++ 核心静态库 |
| `python/dist/spacemit_file2md-*.whl` | Python 安装包 |
| `~/.cache/models/file2md/` | 默认模型目录 |

`file2md_demo` 是验证程序，不是应用运行的必选组件。

### 3.2 C++ API 使用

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
    options.formula = true;
    options.table = true;
    options.flowchart = true;
    options.image_ocr_caption = false;

    File2MDEngine engine(config);
    auto result = engine.Call("/data/report.pdf", options);
    if (!result->IsSuccess()) {
        throw std::runtime_error(result->GetError());
    }

    std::cout << result->GetMarkdown() << std::endl;
    return 0;
}
```

### 3.3 Python API 使用

```python
import spacemit_file2md as file2md

config = file2md.File2MDConfig.preset("k3-int8")
config.output_dir = "/tmp/file2md-output"

options = file2md.ConvertOptions()
options.method = file2md.ParseMethod.AUTO
options.formula = True
options.table = True
options.flowchart = True
options.image_ocr_caption = False

engine = file2md.File2MDEngine(config)
result = engine.convert("/data/report.pdf", options)

if not result.success:
    raise RuntimeError(result.error)

print(result.markdown)
print(result.output_directory)
engine.shutdown()
```

网页文章通常直接使用 DOM 文本即可，关闭图片 OCR 可以显著降低耗时：

```python
options.web_image_ocr = False
result = engine.convert("https://example.com/article", options)
```

如果网页正文图片包含截图、公式、表格或需要识别的文字，则开启：

```python
options.web_image_ocr = True
result = engine.convert("https://example.com/article", options)
```

普通 PDF、Word、PPT 中的图片默认只保留图片本身。需要独立 OCR 图片内文字并在
图片下方生成虚线框图注时开启：

```python
options.image_ocr_caption = True
```

该开关只处理未成功转换为 Mermaid 的普通图片块，不修改正文 OCR、表格、公式、
流程图或已有图题。小图标、低置信度文字和纯数字坐标标签会被过滤。

### 3.4 进度和日志回调

```python
callback = file2md.File2MDCallback()
callback.on_model_load(lambda e: print(
    "model", e.model_name, e.status, e.overall_percentage))
callback.on_progress(lambda e: print(
    e.stage, e.percentage, e.current_page, "/", e.total_pages))
callback.on_log(lambda e: print(
    f"[{e.level}] {e.stage}: {e.message}"))
callback.on_error(lambda message: print("error", message))

engine.set_callback(callback)
result = engine.convert("/data/report.pdf", options)
```

回调会在转换工作线程中触发。FastAPI 应通过 `asyncio.Queue` 和
`loop.call_soon_threadsafe()` 将事件转发给 WebSocket，不要在回调中执行耗时操作。

### 3.5 FastAPI 调用

File2MD 不处理上传协议。FastAPI 保存上传文件后，将本地路径交给 wheel：

```python
import asyncio
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
import spacemit_file2md as file2md

app = FastAPI()
engine = file2md.File2MDEngine(
    file2md.File2MDConfig.preset("k3-int8")
)

@app.post("/convert")
async def convert(file: UploadFile = File(...)):
    source = Path("/tmp/file2md-input") / (file.filename or "upload.bin")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(await file.read())

    result = await asyncio.to_thread(engine.convert, str(source))
    return {
        "success": result.success,
        "markdown": result.markdown if result.success else "",
        "error": result.error,
        "page_count": result.page_count,
        "output_directory": result.output_directory,
    }
```

同一个 `File2MDEngine` 会串行使用内部状态。需要多个并发转换任务时，应由应用层
限制并发，或为任务分配独立 engine，并结合设备内存确定并发上限。

完整接口定义见 [API.md](API.md)。

## 4. 常见问题

| 现象 | 可能原因 | 处理方法 |
| --- | --- | --- |
| 首次转换明显更慢 | 首次加载模型和初始化 ONNX Runtime | 启动服务时调用 `preload_models()`，性能评估同时报告冷启动和稳态结果 |
| 报模型文件不存在 | 模型未下载或目录不正确 | 运行 `scripts/download_models.sh`，或设置 `FILE2MD_MODEL_DIR` |
| `libspacemit_ep.so.2` 加载失败 | EP 运行库未下载，或与程序链接的 ONNX Runtime 不配套 | 运行 `scripts/download_ep.sh` 后重新配置构建，必要时设置 `FILE2MD_SPACEMIT_EP_LIBRARY` |
| DOC/PPT 转换失败 | LibreOffice 未安装或无法启动 | 安装 LibreOffice，并确认 `soffice` 可执行 |
| 网页正文为空 | 页面是 JS 空壳、WAF 挑战页或网络不可达 | 安装 Chromium，检查 DNS/代理；不要把挑战页当作正文 |
| 网页转换很慢 | 开启了网页图片 OCR，或 Chromium 网络超时 | 普通文章设置 `web_image_ocr=False`，仅对必要图片启用 |
| wheel 无法安装 | Python ABI 或 CPU 架构不匹配 | 在目标 Python 和目标设备上重新构建 wheel |
| FastAPI 请求阻塞 | 在事件循环中直接执行同步转换 | 使用 `asyncio.to_thread()` 或任务队列 |

## 5. 版本与发布

| 版本 | 说明 |
| --- | --- |
| 0.1.0 | 提供 C++/Python 接口，支持常见文档、图片和网页转 Markdown，以及进度、日志和模型加载回调 |
| 0.1.1 | 修复 PDF 版面分析、跨栏阅读顺序和正文衔接问题 |
| 0.1.2 | 增加图片输入、代码语言检测、公式/表格/流程图解析增强；支持 SpacemiT EP 端侧推理 |

发布到 PyPI 前，应同步更新 `pyproject.toml`、`setup.py` 和
`python/spacemit_file2md/__init__.py` 中的版本号。PyPI 不允许覆盖已发布的同版本
wheel。

## 6. 贡献方式

欢迎通过 Issue 反馈问题，或通过 Pull Request 提交改进。提交前请运行 C++ 测试和
Python wheel 冒烟测试。

## 7. License

### 7.1 项目来源与许可

File2MD 的文档解析实现基于 OpenDataLab 的 [MinerU](https://github.com/opendatalab/MinerU)
项目，经过修改并移植为 C++，由 SpacemiT 开发和维护。

- 上游项目：<https://github.com/opendatalab/MinerU>
- 对齐的上游版本：`6d60c171`（Markdown 输出逐字节对照的基准版本）
- MinerU 原有代码及其衍生部分遵循该版本的上游许可证
  [MinerU Open Source License](docs/licenses/mineru-LICENSE.md)（Apache-2.0 + 附加条款），
  并保留原作者版权声明；
- SpacemiT 原创贡献采用 Apache-2.0，全文见 [LICENSE](LICENSE)。

MinerU 许可证的附加条款主要包括：

- 月活跃用户超过 1 亿或月总收入超过 2000 万美元时，需另行取得商业许可；
- 基于 MinerU 向第三方提供在线服务时，须在产品界面或公开文档的显著位置注明使用了 MinerU。

File2MD 本身是可被调用的组件，不提供 HTTP Server；如果上层应用基于 File2MD
向第三方提供在线转换服务，应由该应用履行上述署名义务。

### 7.2 模型权重

模型来自 ModelScope 的 [OpenDataLab/PDF-Extract-Kit-1.0](https://www.modelscope.cn/models/OpenDataLab/PDF-Extract-Kit-1.0)，
该模型仓库声明采用 Apache-2.0。本项目分发的 ONNX 模型是该模型的转换/量化派生版本。

### 7.3 第三方组件

PDFium、Clipper 6.4.2、NumPy、OpenCV 5.0、fastText、Magika 等第三方组件的版权和许可
声明见 `NOTICE`、`docs/licenses/` 以及 `src/third_party/` 下各组件目录。最终以仓库许可证
文件为准。

SpacemiT EP、SpeRT 和 ONNX Runtime 不包含在本仓库中，构建时从 File2MD 第三方
归档下载；ONNX Runtime（MIT）的许可证和第三方声明随运行库一起分发，位于
`spacemit-ep-2.0.8-a0-file2md/licenses/`。
