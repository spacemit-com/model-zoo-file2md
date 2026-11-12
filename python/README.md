# spacemit_file2md

`spacemit_file2md` 是 File2MD 的 Python 绑定，提供 PDF、Office、图片、表格和网页
转 Markdown 能力。它不提供 HTTP Server、文件上传、鉴权或 WebSocket。

## 安装前提

当前 Wheel 适用于 Linux RISC-V 64、CPython 3.14：

```bash
python3.14 -m pip install \
  spacemit_file2md-0.1.2-cp314-cp314-linux_riscv64.whl
```

模型和 PDFium 不包含在 Wheel 中。使用源码仓库提供的脚本准备运行依赖：

```bash
./scripts/download_models.sh
./scripts/download_pdfium.sh
```

模型默认保存到 `~/.cache/models/file2md`，PDFium 默认保存到
`~/.cache/file2md/thirdparty/libpdfium.so`。也可以分别使用
`FILE2MD_MODEL_DIR` 和 `FILE2MD_PDFIUM_LIBRARY` 指定已有路径。

## 基本用法

```python
import spacemit_file2md as file2md

config = file2md.File2MDConfig.preset("k3-int8")
config.model_dir = "/home/user/.cache/models/file2md"
config.output_dir = "/tmp/file2md-output"
engine = file2md.File2MDEngine(config)
result = engine.convert("/data/report.pdf")

if not result.success:
    raise RuntimeError(result.error)
print(result.markdown)
engine.shutdown()
```

网页 URL 可以直接作为 `engine.convert()` 的输入。上层 FastAPI 应先保存上传文件，
再把本地路径传给 File2MD；同步转换应放在线程池中执行。完整接口见仓库根目录的
`API.md`。
