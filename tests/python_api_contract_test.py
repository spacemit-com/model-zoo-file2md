#!/usr/bin/env python3
"""Static Python/pybind API contract test used by the ai-sdk build."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
bindings = (ROOT / "python" / "file2md_bindings.cpp").read_text(encoding="utf-8")
init = (ROOT / "python" / "spacemit_file2md" / "__init__.py").read_text(
    encoding="utf-8"
)

required_bindings = (
    '.def_readwrite("image_ocr_caption", &ConvertOptions::image_ocr_caption)',
    '"preload_models"',
    '"get_model_states"',
    '"is_initialized"',
    '"shutdown"',
)
for item in required_bindings:
    if item not in bindings:
        raise AssertionError(f"missing binding contract: {item}")

for item in ("ConvertOptions", "File2MDEngine", "DocumentResult", "File2MDCallback"):
    if f'"{item}"' not in init:
        raise AssertionError(f"missing Python export: {item}")

print("PASS --python-api-contract")
