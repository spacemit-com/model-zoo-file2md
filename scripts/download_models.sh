#!/usr/bin/env bash
set -euo pipefail

MODEL_URL="${FILE2MD_MODEL_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/PDF-Extract-Kit-onnx-1.tar.gz}"
MODEL_DIR="${FILE2MD_MODEL_DIR:-${HOME}/.cache/models/file2md}"
ARCHIVE="${MODEL_DIR}.tar.gz"

file2md_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
file2md_manifest="${file2md_script_dir}/../cmake/File2MDModelFiles.txt"
file2md_mfr_override=""
if [[ "${MINERU_MFR_SCHEDULING:-cpu}" == ep || "${MINERU_MFR_SCHEDULING:-cpu}" == adaptive ]]; then
  : "${MINERU_MFR_MODEL_DIR:?MINERU_MFR_MODEL_DIR must identify the verified MFR bundle}"
  file2md_mfr_override="${MINERU_MFR_MODEL_DIR}"
fi

# The public archive ships the adaptive bundle as MFR/mfr_onnx/
# unimernet_hf_small_2503_adaptive and no longer carries the legacy
# unimernet_hf_small_2503 directory. Prefer whichever bundle is present so an
# existing legacy cache keeps working.
file2md_mfr_dir() {
  if [[ -n "${file2md_mfr_override}" ]]; then
    printf '%s\n' "${file2md_mfr_override}"
    return 0
  fi
  local adaptive="${MODEL_DIR}/MFR/mfr_onnx/unimernet_hf_small_2503_adaptive"
  if [[ -s "${adaptive}/encoder.dynq.onnx" || -s "${adaptive}/encoder.onnx" ]]; then
    printf '%s\n' "${adaptive}"
  else
    printf '%s\n' "${MODEL_DIR}/MFR/mfr_onnx/unimernet_hf_small_2503"
  fi
}

artifact_ready() {
  local group="$1" candidate mfr_dir
  local -a candidates
  mfr_dir="$(file2md_mfr_dir)"
  IFS='|' read -r -a candidates <<< "${group}"
  for candidate in "${candidates[@]}"; do
    if [[ "${candidate}" == '@MFR@/'* ]]; then
      candidate="${mfr_dir}/${candidate#@MFR@/}"
    else
      candidate="${MODEL_DIR}/${candidate}"
    fi
    [[ -s "${candidate}" && -f "${candidate}" ]] && return 0
  done
  return 1
}

models_ready() {
  local group
  while IFS= read -r group || [[ -n "${group}" ]]; do
    group="${group%$'\r'}"
    [[ -z "${group}" || "${group}" == '#'* ]] && continue
    if ! artifact_ready "${group}"; then
      echo "Missing model artifact: ${group//@MFR@/$(file2md_mfr_dir)}" >&2
      return 1
    fi
  done < "${file2md_manifest}"
}

if [[ "${1:-}" == --check ]]; then
  models_ready
  exit $?
fi

if models_ready; then
  echo "File2MD models are ready: ${MODEL_DIR}"
  exit 0
fi

# The archive contains its own default bundle. It cannot repair a separately
# selected directory, and must never make the runtime silently use old weights.
if [[ "${MINERU_MFR_SCHEDULING:-cpu}" == ep || "${MINERU_MFR_SCHEDULING:-cpu}" == adaptive ]]; then
  while IFS= read -r group || [[ -n "${group}" ]]; do
    group="${group%$'\r'}"
    [[ "${group}" == '@MFR@/'* ]] || continue
    if ! artifact_ready "${group}"; then
      echo "Selected MFR bundle is incomplete: $(file2md_mfr_dir)" >&2
      exit 1
    fi
  done < "${file2md_manifest}"
fi

mkdir -p "$(dirname "${MODEL_DIR}")"
temp_dir="$(mktemp -d "${MODEL_DIR}.extract.XXXXXX")"
trap 'rm -rf "${temp_dir}"' EXIT

echo "Downloading ${MODEL_URL}"
curl --fail --location --retry 3 --continue-at - --output "${ARCHIVE}" "${MODEL_URL}"
echo "Extracting models"
tar -xzf "${ARCHIVE}" -C "${temp_dir}"

marker="$(find "${temp_dir}" -type f \( -path '*/Layout/layout_onnx/detector.dynq.onnx' -o -path '*/Layout/layout_onnx/detector.onnx' \) -print -quit)"
if [[ -z "${marker}" ]]; then
  echo "Model archive does not contain the expected File2MD layout model" >&2
  exit 1
fi
source_root="$(dirname -- "$(dirname -- "$(dirname -- "${marker}")")")"
mkdir -p "${MODEL_DIR}"
cp -a "${source_root}/." "${MODEL_DIR}/"

if ! models_ready; then
  echo "Model extraction completed but required files are missing" >&2
  exit 1
fi

rm -f "${ARCHIVE}"
echo "File2MD models are ready: ${MODEL_DIR}"
