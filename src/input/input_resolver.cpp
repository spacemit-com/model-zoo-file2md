#include "input/input_resolver.hpp"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>

namespace file2md {
namespace fs = std::filesystem;
bool IsUrl(const std::string &value) {
  return value.rfind("http://", 0) == 0 || value.rfind("https://", 0) == 0;
}

std::string UrlStem(const std::string &source) {
  const auto scheme = source.find("://");
  const auto begin = scheme == std::string::npos ? 0 : scheme + 3;
  const auto end = source.find_first_of("?#", begin);
  std::string raw = source.substr(
      begin, end == std::string::npos ? std::string::npos : end - begin);
  while (!raw.empty() && raw.back() == '/')
    raw.pop_back();
  std::string stem;
  bool separator = false;
  for (unsigned char ch : raw) {
    const bool keep =
        ch >= 128 || std::isalnum(ch) || ch == '.' || ch == '_' || ch == '-';
    if (keep) {
      stem.push_back(static_cast<char>(ch));
      separator = false;
    } else if (!separator && !stem.empty()) {
      stem.push_back('_');
      separator = true;
    }
  }
  while (!stem.empty() && (stem.front() == '.' || stem.front() == '_'))
    stem.erase(stem.begin());
  while (!stem.empty() && (stem.back() == '.' || stem.back() == '_'))
    stem.pop_back();
  if (stem.size() > 100)
    stem.resize(100);
  return stem.empty() ? "webpage" : stem;
}

InputDocument ResolveInput(const std::string &source) {
  InputDocument d;
  d.source = source;
  d.is_url = IsUrl(source);
  if (d.is_url) {
    d.kind = InputKind::kWeb;
    d.stem = UrlStem(source);
    d.suffix = "web";
    return d;
  }
  const fs::path p(source);
  if (!fs::exists(p))
    throw std::runtime_error("Input does not exist: " + source);
  if (fs::is_directory(p))
    throw std::runtime_error(
        "Directory input is not supported by this API yet: " + source);
  d.stem = p.stem().string();
  d.suffix = p.extension().string();
  if (!d.suffix.empty() && d.suffix[0] == '.')
    d.suffix.erase(0, 1);
  std::transform(d.suffix.begin(), d.suffix.end(), d.suffix.begin(), ::tolower);
  if (d.suffix == "txt")
    d.kind = InputKind::kText;
  else if (d.suffix == "xls")
    d.kind = InputKind::kXls;
  else if (d.suffix == "xlsx")
    d.kind = InputKind::kXlsx;
  else if (d.suffix == "pdf")
    d.kind = InputKind::kPdf;
  else if (d.suffix == "png" || d.suffix == "jpg" || d.suffix == "jpeg" ||
           d.suffix == "jp2" || d.suffix == "webp" || d.suffix == "gif" ||
           d.suffix == "bmp" || d.suffix == "tif" || d.suffix == "tiff")
    d.kind = InputKind::kImage;
  else if (d.suffix == "doc" || d.suffix == "docx" || d.suffix == "ppt" ||
           d.suffix == "pptx")
    d.kind = InputKind::kOffice;
  else
    throw std::runtime_error("Unsupported input type: ." + d.suffix +
                             " (TXT, XLS, and XLSX use direct conversion)");
  return d;
}
} // namespace file2md
