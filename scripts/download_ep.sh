#!/usr/bin/env bash
# Download the validated SpacemiT EP runtime set (EP, SpeRT, matching ONNX
# Runtime and headers) to the File2MD third-party cache. CMake does the same
# at configure time on riscv64 (FILE2MD_SPACEMIT_EP_FETCH).
set -euo pipefail
name="spacemit-ep-2.0.8-a0-file2md"
url="${FILE2MD_SPACEMIT_EP_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/file2md/thirdparty/${name}.tar.gz}"
dir="${FILE2MD_THIRDPARTY_DIR:-${HOME}/.cache/file2md/thirdparty}"
sha="98661a1db2e6912f266bad1a5bb35d5818f87ad33f9f22631d42a3f7d65bfff6"
mkdir -p "$dir"
work="$(mktemp -d "$dir/.${name}.XXXXXX")"
trap 'rm -rf "$work"' EXIT
curl --fail --location --retry 3 --output "$work/archive.tar.gz" "$url"
printf '%s  %s\n' "$sha" "$work/archive.tar.gz" | sha256sum --check --status
mkdir "$work/x"
tar --no-same-owner -xzf "$work/archive.tar.gz" -C "$work/x"
(cd "$work/x/$name" && sha256sum --check --quiet SHA256SUMS)
rm -rf "${dir:?}/$name"
mv "$work/x/$name" "$dir/$name"
printf 'SpacemiT EP runtime installed at %s\n' "$dir/$name"
