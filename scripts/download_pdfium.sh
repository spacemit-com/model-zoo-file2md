#!/usr/bin/env bash
set -euo pipefail
url="${FILE2MD_PDFIUM_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/thirdparty/libpdfium.so}"
dir="${FILE2MD_THIRDPARTY_DIR:-${HOME}/.cache/file2md/thirdparty}"
sha="e175210492697355f95241ca94ebb7fc20d153f48a0aa806f69f5345ab80a069"
mkdir -p "$dir"
tmp="$dir/.libpdfium.so.tmp.$$"
trap 'rm -f "$tmp"' EXIT
curl --fail --location --retry 3 --output "$tmp" "$url"
printf '%s  %s\n' "$sha" "$tmp" | sha256sum --check --status
mv -f "$tmp" "$dir/libpdfium.so"
chmod 0755 "$dir/libpdfium.so"
printf 'PDFium installed at %s\n' "$dir/libpdfium.so"
