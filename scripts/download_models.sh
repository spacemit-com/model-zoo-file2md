#!/usr/bin/env bash
set -euo pipefail

MODEL_URL="${FILE2MD_MODEL_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/PDF-Extract-Kit-onnx.tar.gz}"
MODEL_DIR="${FILE2MD_MODEL_DIR:-${HOME}/.cache/models/file2md}"
ARCHIVE="${MODEL_DIR}.tar.gz"

required_files=(
  "Layout/layout_onnx/detector.dynq.onnx"
  "OCR/paddleocr_onnx/ch_PP-OCRv6_small_det_infer.dynq.onnx"
  "MFR/mfr_onnx/unimernet_hf_small_2503/encoder.dynq.onnx"
  "TabRec/RtdetrTable/rtdetr_l_wired.dynq.onnx"
  "flowchart/node_det/fc_20250513_22classes.dynq.onnx"
)

models_ready() {
  local relative
  for relative in "${required_files[@]}"; do
    [[ -s "${MODEL_DIR}/${relative}" ]] || return 1
  done
}

if models_ready; then
  echo "File2MD models are ready: ${MODEL_DIR}"
  exit 0
fi

mkdir -p "$(dirname "${MODEL_DIR}")"
temp_dir="$(mktemp -d "${MODEL_DIR}.extract.XXXXXX")"
trap 'rm -rf "${temp_dir}"' EXIT

echo "Downloading ${MODEL_URL}"
curl --fail --location --retry 3 --continue-at - --output "${ARCHIVE}" "${MODEL_URL}"
echo "Extracting models"
tar -xzf "${ARCHIVE}" -C "${temp_dir}"

marker="$(find "${temp_dir}" -type f -path '*/Layout/layout_onnx/detector.dynq.onnx' -print -quit)"
if [[ -z "${marker}" ]]; then
  echo "Model archive does not contain the expected File2MD layout model" >&2
  exit 1
fi
source_root="${marker%/Layout/layout_onnx/detector.dynq.onnx}"
mkdir -p "${MODEL_DIR}"
cp -a "${source_root}/." "${MODEL_DIR}/"

if ! models_ready; then
  echo "Model extraction completed but required files are missing" >&2
  exit 1
fi

rm -f "${ARCHIVE}"
echo "File2MD models are ready: ${MODEL_DIR}"
